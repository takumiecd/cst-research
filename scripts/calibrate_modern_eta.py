"""First-principles initial-response calibration for Modern All-CST Attention and SwiGLU FFN.

Directly implements Section 13 of cst-paper: measures the first-step RMS branch output
change of matched Dense vs CST Attention and SwiGLU FFN blocks on the same inputs and
gradients to derive exact width- and count-dependent eta_match = tau / H without tuning.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.modern_cst_llm import (
    ModelConfig,
    ModernAllCSTLLM,
    apply_rope,
    transfer_h,
    transfer_product,
)


def _eval_attn_branch(blk, h_in: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    b, t, d = h_in.shape
    q = blk._linear(blk.q, h_in).view(b, t, blk.num_heads, blk.head_dim)
    k = blk._linear(blk.k, h_in).view(b, t, blk.num_kv_heads, blk.head_dim)
    v = blk._linear(blk.v, h_in).view(b, t, blk.num_kv_heads, blk.head_dim)
    if blk.q_norm is not None:
        q = blk.q_norm(q)
        k = blk.k_norm(k)
    q = apply_rope(q.transpose(1, 2), cos, sin)
    k = apply_rope(k.transpose(1, 2), cos, sin)
    v = v.transpose(1, 2)
    if blk.kv_repeat > 1:
        k = k.repeat_interleave(blk.kv_repeat, dim=1)
        v = v.repeat_interleave(blk.kv_repeat, dim=1)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_out = attn.transpose(1, 2).contiguous().view(b, t, d)
    return blk._linear(blk.o, attn_out).float()


def _eval_ffn_branch(blk, h_in: torch.Tensor) -> torch.Tensor:
    if blk.mlp_type == "swiglu":
        mlp_hidden = F.silu(blk._linear(blk.gate, h_in)) * blk._linear(blk.up, h_in)
    else:
        mlp_hidden = F.gelu(blk._linear(blk.up, h_in))
    return blk._linear(blk.down, mlp_hidden).float()


def _capture_branch_inputs_and_outputs(
    model: ModernAllCSTLLM, x_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Capture fixed per-layer normalized inputs and baseline outputs for Attention & FFN."""
    b, t = x_ids.shape
    cos, sin = model.rope(t)
    cos = cos.to(x_ids.device)
    sin = sin.to(x_ids.device)
    x = model.embed(x_ids).to(model.act_dtype)
    attn_ins, ffn_ins, attn_outs, ffn_outs = [], [], [], []
    for blk in model.blocks:
        h1 = blk.norm1(x)
        attn_ins.append(h1)
        a = _eval_attn_branch(blk, h1, cos, sin)
        attn_outs.append(a)
        x = x + a.to(x.dtype)
        h2 = blk.norm2(x)
        ffn_ins.append(h2)
        f = _eval_ffn_branch(blk, h2)
        ffn_outs.append(f)
        x = x + f.to(x.dtype)
    return cos, sin, attn_ins, ffn_ins, attn_outs, ffn_outs


def _first_step_direction_dense(params: list[torch.nn.Parameter], eps: float = 1e-8) -> list[torch.Tensor]:
    """Normalized first-step Adam proposal s = -g / (|g| + eps) (unit lr=1)."""
    out = []
    for p in params:
        g = p.grad.float()
        out.append(-g / (g.abs() + eps))
    return out


def _first_step_direction_cst(
    model: ModernAllCSTLLM,
    params: list[torch.nn.Parameter],
    k_prod: float,
    eps: float = 1e-8,
) -> list[torch.Tensor]:
    """Exact first-step CSTAdam proposal s = -g / (|g| + eps + K * P_diag) (unit eta=1)."""
    from torchcst._backends.torch.updates.fourier_power import diagonal

    id_to_widths: dict[int, tuple[int, int]] = {}
    for mod in model.modules():
        if hasattr(mod, "atoms") and hasattr(mod.atoms, "p") and hasattr(mod, "out_features"):
            id_to_widths[id(mod.atoms.p)] = (int(mod.out_features), int(mod.in_features))

    out = []
    for p in params:
        g = p.grad.float()
        no, ni = id_to_widths[id(p)]
        pdiag = diagonal(p.detach().float(), no, ni)
        out.append(-g / (g.abs() + eps + k_prod * pdiag))
    return out


def _measure_branch_rms(
    model: ModernAllCSTLLM,
    x_ids: torch.Tensor,
    params: list[torch.nn.Parameter],
    dirs: list[torch.Tensor],
    step_scale: float,
    branch: str,
) -> float:
    """Measure mean per-layer RMS output change of branch ('attn' or 'ffn') at fixed block inputs."""
    with torch.no_grad():
        cos, sin, a_ins, f_ins, a0, f0 = _capture_branch_inputs_and_outputs(model, x_ids)
        base = a0 if branch == "attn" else f0
        saved = [p.detach().clone() for p in params]
        for p, d in zip(params, dirs):
            p.add_(d.to(p.dtype), alpha=step_scale)
        moved = (
            [_eval_attn_branch(blk, h1, cos, sin) for blk, h1 in zip(model.blocks, a_ins)]
            if branch == "attn"
            else [_eval_ffn_branch(blk, h2) for blk, h2 in zip(model.blocks, f_ins)]
        )
        for p, s in zip(params, saved):
            p.copy_(s)
        rms_vals = [(y1 - y0).pow(2).mean().sqrt().item() for y0, y1 in zip(base, moved)]
        return float(sum(rms_vals) / len(rms_vals))


def _role_params(model: ModernAllCSTLLM, branch: str, cst: bool) -> list[torch.nn.Parameter]:
    roles = ("q", "k", "v", "o") if branch == "attn" else ("gate", "up", "down")
    params: list[torch.nn.Parameter] = []
    for blk in model.blocks:
        for r in roles:
            mod = getattr(blk, r, None)
            if mod is None:
                continue
            if cst and hasattr(mod, "atoms"):
                params.append(mod.atoms.p)
            elif not cst and hasattr(mod, "weight"):
                params.append(mod.weight)
    return params


def calibrate_one(
    d_model: int,
    d_ff: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    qk_mult: int,
    vo_mult: int,
    ffn_mult: int,
    base_lr: float,
    x_ids: torch.Tensor,
    y_ids: torch.Tensor,
    device: str,
    kernel_plan: str,
    residual_init_scale: bool,
    mlp_type: str,
) -> dict:
    common = dict(
        preset="custom",
        vocab_size=50304,
        d_model=d_model,
        d_ff=d_ff,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_seq_len=max(1024, int(x_ids.size(1))),
        mlp_type=mlp_type,
        qk_mult=qk_mult,
        vo_mult=vo_mult,
        ffn_mult=ffn_mult,
        kernel_plan=kernel_plan,
        activation_dtype="float32" if (device == "cpu" or kernel_plan.endswith("fp32")) else "bfloat16",
        residual_init_scale=residual_init_scale,
        seed=42,
    )

    # 1. Dense reference
    m_dense = ModernAllCSTLLM(ModelConfig(arm="dense", **common), device=device).to(device)
    m_dense.zero_grad(set_to_none=True)
    _, loss_d = m_dense(x_ids, y_ids)
    loss_d.backward()
    p_d_attn = _role_params(m_dense, "attn", cst=False)
    p_d_ffn = _role_params(m_dense, "ffn", cst=False)
    s_d_attn = _first_step_direction_dense(p_d_attn)
    s_d_ffn = _first_step_direction_dense(p_d_ffn)
    tau_attn = _measure_branch_rms(m_dense, x_ids, p_d_attn, s_d_attn, base_lr, "attn")
    tau_ffn = _measure_branch_rms(m_dense, x_ids, p_d_ffn, s_d_ffn, base_lr, "ffn")
    del m_dense
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. CST response (unit direction probed with small finite diff eps_fd = 1e-4)
    eps_fd = 1e-4
    m_cst = ModernAllCSTLLM(ModelConfig(arm="all", **common), device=device).to(device)
    m_cst.zero_grad(set_to_none=True)
    _, loss_c = m_cst(x_ids, y_ids)
    loss_c.backward()
    p_c_attn = _role_params(m_cst, "attn", cst=True)
    p_c_ffn = _role_params(m_cst, "ffn", cst=True)
    k_attn = transfer_product(d_model, 0.5 * (qk_mult + vo_mult))
    k_ffn = transfer_product(d_model, ffn_mult)
    s_c_attn = _first_step_direction_cst(m_cst, p_c_attn, k_attn)
    s_c_ffn = _first_step_direction_cst(m_cst, p_c_ffn, k_ffn)
    h_attn = _measure_branch_rms(m_cst, x_ids, p_c_attn, s_c_attn, eps_fd, "attn") / eps_fd
    h_ffn = _measure_branch_rms(m_cst, x_ids, p_c_ffn, s_c_ffn, eps_fd, "ffn") / eps_fd
    del m_cst
    if device == "cuda":
        torch.cuda.empty_cache()

    eta_attn_match = tau_attn / max(h_attn, 1e-12)
    eta_ffn_match = tau_ffn / max(h_ffn, 1e-12)
    old_eta_attn = 0.13571109374364215 / transfer_h(0.5 * (qk_mult + vo_mult))
    old_eta_ffn = 0.13571109374364215 / transfer_h(ffn_mult)

    return {
        "D": d_model,
        "d_ff": d_ff,
        "L": num_layers,
        "qk_m": qk_mult,
        "vo_m": vo_mult,
        "ffn_m": ffn_mult,
        "base_lr": base_lr,
        "tau_attn": tau_attn,
        "H_attn": h_attn,
        "eta_attn_match": eta_attn_match,
        "ratio_attn_vs_old": eta_attn_match / old_eta_attn,
        "tau_ffn": tau_ffn,
        "H_ffn": h_ffn,
        "eta_ffn_match": eta_ffn_match,
        "ratio_ffn_vs_old": eta_ffn_match / old_eta_ffn,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--kernel-plan", default="packed_bf16")
    p.add_argument("--mlp-type", default="swiglu")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--no-residual-init-scale", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    import numpy as np

    shard = sorted(args.data_dir.glob("train_*.bin"))[0]
    arr = np.memmap(shard, dtype=np.uint16, mode="r")
    B, T = 4, 256
    toks = torch.from_numpy(np.asarray(arr[: B * (T + 1)], dtype=np.int64)).view(B, T + 1)
    x_ids = toks[:, :-1].to(args.device)
    y_ids = toks[:, 1:].to(args.device)

    # Probe widths from 512 to 4096 at matched base_lr scaling (0.0006 * (512 / D)^0.5 or fixed 6e-4)
    grid = [
        # (D, d_ff, H, H_kv, base_lr, qk_m, vo_m, ffn_m)
        (512, 1536, 8, 8, 6e-4, 28, 28, 112),
        (512, 1536, 8, 8, 6e-4, 14, 14, 56),
        (512, 1536, 8, 8, 6e-4, 56, 56, 112),
        (512, 1536, 8, 8, 6e-4, 112, 112, 112),
        (1024, 3072, 16, 8, 6e-4, 28, 28, 112),
        (2048, 6144, 16, 8, 3e-4, 28, 28, 112),
        (3072, 8192, 24, 8, 2e-4, 28, 28, 112),
        (4096, 12288, 32, 8, 1.5e-4, 28, 28, 112),
    ]
    rows = []
    print(
        f"{'D':>5s} {'qk/vo/ffn':>11s} {'lr_d':>8s} | "
        f"{'tau_a':>7s} {'H_a':>7s} {'eta_a':>8s} {'a/old':>6s} | "
        f"{'tau_f':>7s} {'H_f':>7s} {'eta_f':>8s} {'f/old':>6s}",
        flush=True,
    )
    for D, d_ff, H, H_kv, lr_d, qkm, vom, ffnm in grid:
        r = calibrate_one(
            D, d_ff, args.layers, H, H_kv, qkm, vom, ffnm, lr_d,
            x_ids, y_ids, args.device, args.kernel_plan,
            not args.no_residual_init_scale, args.mlp_type,
        )
        rows.append(r)
        tag = f"{qkm}/{vom}/{ffnm}"
        print(
            f"{D:5d} {tag:>11s} {lr_d:8.5f} | "
            f"{r['tau_attn']:7.4f} {r['H_attn']:7.2f} {r['eta_attn_match']:8.5f} {r['ratio_attn_vs_old']:6.3f} | "
            f"{r['tau_ffn']:7.4f} {r['H_ffn']:7.2f} {r['eta_ffn_match']:8.5f} {r['ratio_ffn_vs_old']:6.3f}",
            flush=True,
        )
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

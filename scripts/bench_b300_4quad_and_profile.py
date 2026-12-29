"""Honest 4-Quadrant ({CST, Dense} x {BF16, FP8}) B300 Benchmark & Stage Micro-Profiler.

Compares Modern All-CST vs Dense Transformers at matched widths (e.g. ladder4b, flagship8b)
under identical harness settings (RMSNorm, native GQA SDPA, RoPE, chunked LM-head CE,
optional selective SDPA checkpointing, optional torch.compile op fusion, fused AdamW /
consolidated single-CSTAdamW orthonormal tangent-frame K=0).

For Dense FP8, supports both ``per_tensor`` and ``rowwise`` dynamic E4M3 quantization via
``torch._scaled_mm`` (with an exact mathematical fallback on CPU for unit testing).

Measurements are strictly separated into:
  1. Steady-state E2E throughput & peak VRAM (outer CUDA events only, zero hook overhead).
  2. CUDA-Event stage micro-profiler (forward RMSNorm / QKV / RoPE+SDPA / O / MLP / LMHead+CE,
     backward, clip_grad_norm_, ordinary AdamW vs CST optimizer step).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.modern_cst_llm import (
    PRESETS,
    ModelConfig,
    ModernAllCSTLLM,
    ModernCSTBlock,
    _sdpa_causal,
    build_optimizers,
    chunked_linear_cross_entropy,
    parameter_summary,
)
from scripts.train_modern_cst_llm import ShardStream

_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
_FP8_MAX = float(torch.finfo(_FP8_DTYPE).max) if _FP8_DTYPE is not None else 448.0
_COMPILED_FP8_CACHE: dict[str, Any] = {}


def quantize_fp8_per_tensor(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-tensor E4M3 quantization returning (q [M, K], dequant_scale [1])."""
    amax = x_2d.detach().abs().amax().to(torch.float32).clamp_min(1e-12)
    scale = (amax / _FP8_MAX).reshape(1)
    inv_scale = _FP8_MAX / amax
    q = (x_2d.to(torch.float32) * inv_scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
    return q.contiguous(), scale


def quantize_fp8_rowwise(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic rowwise E4M3 quantization returning (q [M, K], dequant_scale [M, 1])."""
    amax = x_2d.detach().abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_min(1e-12)
    scale = (amax / _FP8_MAX).contiguous()
    inv_scale = _FP8_MAX / amax
    q = (x_2d.to(torch.float32) * inv_scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
    return q.contiguous(), scale


def _get_fp8_quantizer(mode: str, compile_ops: bool, dtype: torch.dtype):
    fn = quantize_fp8_per_tensor if mode == "per_tensor" else quantize_fp8_rowwise
    if not compile_ops:
        return fn
    key = f"fp8_q_{mode}_{dtype}"
    cached = _COMPILED_FP8_CACHE.get(key)
    if cached is None:
        cached = torch.compile(fn, dynamic=True) if hasattr(torch, "compile") else fn
        _COMPILED_FP8_CACHE[key] = cached
    return cached


def _scaled_mm_e4m3(
    a_q: torch.Tensor,
    b_q_col: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    mode: str,
) -> torch.Tensor:
    """Execute FP8 GEMM via torch._scaled_mm on CUDA, or exact dequant fallback on CPU."""
    m, k = a_q.shape
    k2, n = b_q_col.shape
    if k != k2:
        raise ValueError(f"inner dim mismatch: {a_q.shape} vs {b_q_col.shape}")
    if (
        a_q.is_cuda
        and hasattr(torch, "_scaled_mm")
        and (m % 16 == 0)
        and (k % 16 == 0)
        and (n % 16 == 0)
    ):
        gemm_out_dtype = torch.bfloat16 if out_dtype in (torch.bfloat16, torch.float32) else out_dtype
        use_fast_accum = mode == "per_tensor"
        out = torch._scaled_mm(
            a_q,
            b_q_col,
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=gemm_out_dtype,
            use_fast_accum=use_fast_accum,
        )
        return out if out.dtype == out_dtype else out.to(out_dtype)
    # Exact mathematical emulation for CPU / non-16-aligned unit tests
    a_f32 = a_q.to(torch.float32) * scale_a
    b_f32 = b_q_col.to(torch.float32) * scale_b
    return torch.mm(a_f32, b_f32).to(out_dtype)


class _DenseFP8LinearFn(torch.autograd.Function):
    """Autograd FP8 linear layer using torch._scaled_mm (per_tensor or rowwise)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        mode: str,
        compile_ops: bool,
    ) -> torch.Tensor:
        if _FP8_DTYPE is None:
            raise RuntimeError("torch.float8_e4m3fn is unavailable in this PyTorch build")
        orig_shape = x.shape
        k = orig_shape[-1]
        n = weight.shape[0]
        x_2d = x.reshape(-1, k).contiguous()
        w_2d = weight.contiguous()
        qx = _get_fp8_quantizer(mode, compile_ops, x_2d.dtype)
        qw = _get_fp8_quantizer(mode, compile_ops, w_2d.dtype)

        x_q, s_x = qx(x_2d)
        w_q, s_w = qw(w_2d)
        s_b = s_w if mode == "per_tensor" else s_w.view(1, n)
        out = _scaled_mm_e4m3(
            x_q, w_q.t(), s_x, s_b, out_dtype=x.dtype, mode=mode
        )
        if mode == "per_tensor":
            # Save 1-byte quantized FP8 tensors + scales (exact parity with CST packed_retain_fp8)
            ctx.save_for_backward(x_q, s_x, w_q, s_w)
            ctx.orig_shape = orig_shape
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
        else:
            ctx.save_for_backward(x, weight)
        ctx.mode = mode
        ctx.compile_ops = compile_ops
        return out.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mode: str = ctx.mode
        compile_ops: bool = ctx.compile_ops
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not need_dx and not need_dw:
            return None, None, None, None

        if mode == "per_tensor":
            x_q, s_x, w_q, s_w = ctx.saved_tensors
            orig_shape = ctx.orig_shape
            n = w_q.shape[0]
            dy_2d = grad_output.reshape(-1, n).contiguous()
            qdy = _get_fp8_quantizer(mode, compile_ops, dy_2d.dtype)
            dy_q, s_dy = qdy(dy_2d)

            grad_x = None
            if need_dx:
                # TN layout for _scaled_mm: dy_q [M, N] row-major, w_q_col [N, K] col-major
                w_col = w_q.t().contiguous().t()
                dx_2d = _scaled_mm_e4m3(
                    dy_q, w_col, s_dy, s_w, out_dtype=ctx.x_dtype, mode=mode
                )
                grad_x = dx_2d.view(*orig_shape)

            grad_w = None
            if need_dw:
                # TN layout: dy_q.t() [N, M] row-major, x_q [M, K] col-major
                dyt_row = dy_q.t().contiguous()
                x_col = x_q.t().contiguous().t()
                grad_w = _scaled_mm_e4m3(
                    dyt_row, x_col, s_dy, s_x, out_dtype=ctx.w_dtype, mode=mode
                )
            return grad_x, grad_w, None, None

        x, weight = ctx.saved_tensors
        k = x.shape[-1]
        n = weight.shape[0]
        dy_2d = grad_output.reshape(-1, n).contiguous()
        qdy = _get_fp8_quantizer(mode, compile_ops, dy_2d.dtype)
        qw = _get_fp8_quantizer(mode, compile_ops, weight.dtype)
        qx = _get_fp8_quantizer(mode, compile_ops, x.dtype)

        grad_x = None
        if need_dx:
            dy_q, s_dy = qdy(dy_2d)
            wt_q, s_wt = qw(weight.t().contiguous())
            dx_2d = _scaled_mm_e4m3(
                dy_q, wt_q.t(), s_dy, s_wt.view(1, k), out_dtype=x.dtype, mode=mode
            )
            grad_x = dx_2d.view_as(x)

        grad_w = None
        if need_dw:
            x_2d = x.reshape(-1, k).contiguous()
            dyt_q, s_dyt = qdy(dy_2d.t().contiguous())
            xt_q, s_xt = qx(x_2d.t().contiguous())
            grad_w = _scaled_mm_e4m3(
                dyt_q, xt_q.t(), s_dyt, s_xt.view(1, k), out_dtype=weight.dtype, mode=mode
            )

        return grad_x, grad_w, None, None


class DenseFP8Linear(nn.Module):
    """Drop-in bias-free FP8 linear wrapper over an nn.Linear weight Parameter."""

    def __init__(
        self,
        weight: nn.Parameter,
        *,
        mode: str = "per_tensor",
        compile_ops: bool = False,
    ):
        super().__init__()
        if mode not in ("per_tensor", "rowwise"):
            raise ValueError(f"unsupported dense FP8 mode {mode!r}; expected 'per_tensor' or 'rowwise'")
        self.out_features = int(weight.shape[0])
        self.in_features = int(weight.shape[1])
        self.mode = mode
        self.compile_ops = bool(compile_ops)
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _DenseFP8LinearFn.apply(x, self.weight, self.mode, self.compile_ops)


def convert_dense_to_fp8(
    model: ModernAllCSTLLM,
    *,
    mode: str = "per_tensor",
    compile_ops: bool = False,
) -> int:
    """Replace transformer block nn.Linear projections with DenseFP8Linear in-place."""
    replaced = 0
    for blk in model.blocks:
        for role in ("q", "k", "v", "o", "gate", "up", "down"):
            mod = getattr(blk, role, None)
            if isinstance(mod, nn.Linear):
                setattr(
                    blk,
                    role,
                    DenseFP8Linear(mod.weight, mode=mode, compile_ops=compile_ops),
                )
                replaced += 1
    return replaced


class StageRecorder:
    """Zero-sync-in-step CUDA-Event (or CPU perf_counter) stage timing accumulator."""

    def __init__(self, *, is_cuda: bool):
        self.is_cuda = bool(is_cuda)
        self.enabled = True
        self._cuda_pairs: list[tuple[str, Any, Any]] = []
        self._cpu_totals: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        if self.is_cuda:
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            try:
                yield
            finally:
                e_ev.record()
                self._cuda_pairs.append((name, s_ev, e_ev))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                dt_ms = (time.perf_counter() - t0) * 1e3
                self._cpu_totals[name] = self._cpu_totals.get(name, 0.0) + dt_ms

    def finish_step(self) -> dict[str, float]:
        if self.is_cuda:
            torch.cuda.synchronize()
            totals: dict[str, float] = {}
            for name, s_ev, e_ev in self._cuda_pairs:
                totals[name] = totals.get(name, 0.0) + float(s_ev.elapsed_time(e_ev))
            self._cuda_pairs.clear()
            return totals
        totals = dict(self._cpu_totals)
        self._cpu_totals.clear()
        return totals


def _profiled_block_forward(
    blk: ModernCSTBlock,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rec: StageRecorder,
) -> torch.Tensor:
    b, t, _ = x.shape
    with rec.stage("fwd_rmsnorm"):
        h = blk._norm_cast_op(
            x, blk.norm1.weight, blk.norm1.eps, blk.fp32_residual, blk.act_dtype
        )
    with rec.stage("fwd_qkv"):
        q = blk._linear(blk.q, h).view(b, t, blk.num_heads, blk.head_dim)
        k = blk._linear(blk.k, h).view(b, t, blk.num_kv_heads, blk.head_dim)
        v = blk._linear(blk.v, h).view(b, t, blk.num_kv_heads, blk.head_dim)

    q_w = blk.q_norm.weight if blk.q_norm is not None else None
    k_w = blk.k_norm.weight if blk.k_norm is not None else None
    with rec.stage("fwd_rope_sdpa"):
        if (
            blk.selective_sdpa_checkpoint
            and not blk.cfg.grad_checkpoint
            and blk.training
        ):
            attn_out = checkpoint(
                blk._qknorm_rope_sdpa,
                q,
                k,
                v,
                cos,
                sin,
                q_w,
                k_w,
                use_reentrant=False,
            )
        else:
            q_rot, k_rot = blk._qknorm_rope_op(
                q, k, cos, sin, q_w, k_w, blk.cfg.rms_norm_eps
            )
            attn = _sdpa_causal(
                q_rot.transpose(1, 2),
                k_rot.transpose(1, 2),
                v.transpose(1, 2),
                blk.kv_repeat,
            )
            attn_out = attn.transpose(1, 2).contiguous().view(b, t, blk.num_heads * blk.head_dim)

    with rec.stage("fwd_o"):
        o_out = blk._linear(blk.o, attn_out)

    with rec.stage("fwd_rmsnorm"):
        x, h2 = blk._res_norm_cast_op(
            x,
            o_out,
            blk.norm2.weight,
            blk.norm2.eps,
            blk.branch_scale,
            blk.fp32_residual,
            blk.act_dtype,
        )

    with rec.stage("fwd_mlp"):
        if blk.mlp_type == "swiglu":
            mlp_hidden = blk._swiglu_op(
                blk._linear(blk.gate, h2), blk._linear(blk.up, h2)
            )
        else:
            mlp_hidden = blk._gelu_op(blk._linear(blk.up, h2))
        d_out = blk._linear(blk.down, mlp_hidden)

    with rec.stage("fwd_rmsnorm"):
        x = blk._res_add_op(x, d_out, blk.branch_scale, blk.fp32_residual)
    return x


def _profiled_model_forward(
    model: ModernAllCSTLLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    rec: StageRecorder,
) -> torch.Tensor:
    _, t = input_ids.shape
    with rec.stage("fwd_embed"):
        x = model.embed(input_ids).to(model.act_dtype)
        cos, sin = model.rope(t)

    for blk in model.blocks:
        if model.cfg.grad_checkpoint and model.training:
            x = checkpoint(
                _profiled_block_forward, blk, x, cos, sin, rec, use_reentrant=False
            )
        else:
            x = _profiled_block_forward(blk, x, cos, sin, rec)

    with rec.stage("fwd_rmsnorm"):
        x = model.final_norm(x)
        if model.cfg.fp32_residual and x.dtype != model.act_dtype:
            x = x.to(model.act_dtype)

    head_w = model.embed.weight if model.lm_head is None else model.lm_head.weight
    logit_scale = (
        float(model.cfg.mup_base_width) / float(model.cfg.d_model)
        if model.cfg.mup_base_width is not None
        else 1.0
    )

    with rec.stage("fwd_lm_head_ce"):
        if model.chunked_ce_size > 0:
            loss = chunked_linear_cross_entropy(
                x,
                head_w,
                targets,
                logit_scale=logit_scale,
                chunk_size=model.chunked_ce_size,
            )
        else:
            if (
                x.is_cuda
                and x.dtype in (torch.bfloat16, torch.float16)
                and head_w.dtype == torch.float32
            ):
                with torch.amp.autocast("cuda", dtype=x.dtype):
                    logits = F.linear(x, head_w)
            else:
                w = head_w if head_w.dtype == x.dtype else head_w.to(x.dtype)
                logits = F.linear(x, w)
            if logit_scale != 1.0:
                logits = logits * logit_scale
            loss = F.cross_entropy(
                logits.float().view(-1, model.cfg.vocab_size), targets.view(-1)
            )
    return loss


def _cleanup_device(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_quadrant_benchmark(
    *,
    preset: str,
    quadrant: str,
    dense_fp8_mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run steady-state E2E benchmark + optional stage profiler for one quadrant."""
    device = args.device
    is_cuda = device == "cuda"
    _cleanup_device(device)

    is_cst = quadrant.startswith("cst_")
    is_fp8 = quadrant.endswith("_fp8")
    arm = "all" if is_cst else "dense"
    kernel_plan = "packed_fp8" if is_fp8 else "packed_bf16"
    act_dtype = "bfloat16" if is_cuda else "float32"

    preset_seq = int(PRESETS[preset]["max_seq_len"])
    seq_len = int(args.seq_len) if args.seq_len is not None else preset_seq
    overrides: dict[str, Any] = {
        "arm": arm,
        "kernel_plan": kernel_plan,
        "activation_dtype": act_dtype,
        "max_seq_len": max(preset_seq, seq_len),
        "grad_checkpoint": bool(args.grad_checkpoint),
        "selective_sdpa_checkpoint": bool(args.selective_sdpa_checkpoint),
        "compile_ops": bool(args.compile_ops),
        "chunked_ce_size": args.chunked_ce_size,
        "fp32_residual": bool(args.fp32_residual),
        "residual_branch_scale": bool(args.residual_branch_scale),
        "seed": int(args.seed),
    }
    if args.layers is not None:
        overrides["num_layers"] = int(args.layers)
    if args.mup_base_width is not None:
        overrides["mup_base_width"] = int(args.mup_base_width)

    cfg = ModelConfig.from_preset(preset, **overrides)
    label = f"{quadrant}_{dense_fp8_mode}" if (not is_cst and is_fp8) else quadrant
    tok_per_step = int(args.micro_batch) * seq_len * int(args.grad_accum)

    model: ModernAllCSTLLM | None = None
    opt: Any = None
    stream: ShardStream | None = None
    try:
        model = ModernAllCSTLLM(cfg, device=device).to(device)
        if (not is_cst) and args.dense_param_dtype == "bfloat16":
            model = model.to(dtype=torch.bfloat16)
        fp8_layers_replaced = 0
        if (not is_cst) and is_fp8:
            fp8_layers_replaced = convert_dense_to_fp8(
                model, mode=dense_fp8_mode, compile_ops=bool(args.compile_ops)
            )

        params_info = parameter_summary(cfg, model)
        opt, opt_meta = build_optimizers(
            model,
            base_lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            lr_rule="density",
            orthonormal_frame=True,
            penalty_scale=0.0,
            cst_matched_wd=not bool(args.no_cst_matched_wd),
            ordinary_optimizer=args.ordinary_optimizer,
        )

        stream = ShardStream(
            None,
            seq_len,
            int(args.micro_batch),
            vocab_size=cfg.vocab_size,
            seed=cfg.seed,
            synthetic_tokens=(seq_len + 1) * int(args.micro_batch) * max(16, int(args.grad_accum) * 8),
        )
        inv_accum = 1.0 / float(args.grad_accum)

        # ---- Phase A: Steady-State E2E Timing (Zero Profiler Hook Overhead) ----
        total_e2e_steps = int(args.warmup_steps) + int(args.timed_steps)
        e2e_events: list[tuple[Any, Any]] = []
        e2e_times_ms: list[float] = []
        last_loss_t = torch.zeros((), device=device, dtype=torch.float32)

        model.train()
        for step in range(total_e2e_steps):
            is_timed = step >= int(args.warmup_steps)
            if is_timed and step == int(args.warmup_steps) and is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            if is_timed:
                if is_cuda:
                    s_ev = torch.cuda.Event(enable_timing=True)
                    e_ev = torch.cuda.Event(enable_timing=True)
                    s_ev.record()
                else:
                    t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device, dtype=torch.float32)
            for micro in range(int(args.grad_accum)):
                x, y = stream.batch(step, micro, int(args.grad_accum), device)
                _, loss = model(x, y)
                (loss * inv_accum).backward()
                loss_acc.add_(loss.detach(), alpha=inv_accum)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            last_loss_t = loss_acc

            if is_timed:
                if is_cuda:
                    e_ev.record()
                    e2e_events.append((s_ev, e_ev))
                else:
                    e2e_times_ms.append((time.perf_counter() - t0) * 1e3)

        if is_cuda:
            torch.cuda.synchronize()
            e2e_times_ms = [float(s.elapsed_time(e)) for s, e in e2e_events]
            peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            peak_res_mib = round(torch.cuda.max_memory_reserved() / (1024**2), 1)
        else:
            peak_alloc_mib = None
            peak_res_mib = None

        last_loss = float(last_loss_t.item())
        if not math.isfinite(last_loss):
            raise FloatingPointError(f"non-finite loss={last_loss} in {preset}/{label}")

        median_step_ms = float(np.median(e2e_times_ms)) if e2e_times_ms else 0.0
        mean_step_ms = float(np.mean(e2e_times_ms)) if e2e_times_ms else 0.0
        median_tok_s = tok_per_step / max(median_step_ms * 1e-3, 1e-9)

        # ---- Phase B: CUDA-Event Stage Micro-Profiler ----
        stage_summary: dict[str, Any] = {}
        if int(args.profile_steps) > 0:
            rec = StageRecorder(is_cuda=is_cuda)
            per_step_stages: list[dict[str, float]] = []
            for p_idx in range(int(args.profile_steps)):
                step_id = total_e2e_steps + p_idx
                if is_cuda:
                    outer_s = torch.cuda.Event(enable_timing=True)
                    outer_e = torch.cuda.Event(enable_timing=True)
                    outer_s.record()
                else:
                    outer_t0 = time.perf_counter()

                opt.zero_grad(set_to_none=True)
                for micro in range(int(args.grad_accum)):
                    x, y = stream.batch(step_id, micro, int(args.grad_accum), device)
                    rec.enabled = True
                    loss = _profiled_model_forward(model, x, y, rec)
                    # Disable block-internal forward stage events during checkpoint recompute
                    rec.enabled = False
                    scaled = loss * inv_accum
                    rec.enabled = True
                    with rec.stage("backward"):
                        rec.enabled = False
                        try:
                            scaled.backward()
                        finally:
                            rec.enabled = True

                with rec.stage("clip_grad_norm"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))

                for entry_name, sub_opt, _ in opt.entries:
                    bucket = "opt_cst" if entry_name.startswith("cst") else "opt_ordinary"
                    with rec.stage(bucket):
                        sub_opt.step()

                if is_cuda:
                    outer_e.record()
                step_totals = rec.finish_step()
                outer_ms = (
                    float(outer_s.elapsed_time(outer_e))
                    if is_cuda
                    else (time.perf_counter() - outer_t0) * 1e3
                )
                fwd_keys = (
                    "fwd_embed",
                    "fwd_rmsnorm",
                    "fwd_qkv",
                    "fwd_rope_sdpa",
                    "fwd_o",
                    "fwd_mlp",
                    "fwd_lm_head_ce",
                )
                step_totals["fwd_total"] = sum(step_totals.get(k, 0.0) for k in fwd_keys)
                step_totals["opt_total"] = step_totals.get("opt_ordinary", 0.0) + step_totals.get("opt_cst", 0.0)
                step_totals["step_total"] = outer_ms
                per_step_stages.append(step_totals)

            all_keys = sorted({k for row in per_step_stages for k in row})
            stage_ms = {
                k: round(float(np.median([row.get(k, 0.0) for row in per_step_stages])), 3)
                for k in all_keys
            }
            denom_ms = max(stage_ms.get("step_total", 0.0), 1e-9)
            stage_pct = {
                k: round(100.0 * v / denom_ms, 2)
                for k, v in stage_ms.items()
                if k != "step_total"
            }
            stage_summary = {"median_ms": stage_ms, "pct_of_step": stage_pct}

        result: dict[str, Any] = {
            "status": "ok",
            "preset": preset,
            "quadrant": quadrant,
            "label": label,
            "arm": arm,
            "precision": "fp8" if is_fp8 else "bf16",
            "dense_fp8_mode": dense_fp8_mode if (not is_cst and is_fp8) else None,
            "fp8_layers_replaced": fp8_layers_replaced,
            "seq_len": seq_len,
            "micro_batch": int(args.micro_batch),
            "grad_accum": int(args.grad_accum),
            "tokens_per_step": tok_per_step,
            "effective_chunked_ce_size": model.chunked_ce_size,
            "grad_checkpoint": bool(cfg.grad_checkpoint),
            "selective_sdpa_checkpoint": bool(cfg.selective_sdpa_checkpoint),
            "compile_ops": bool(cfg.compile_ops),
            "params": params_info,
            "optimizer": opt_meta,
            "last_train_ce": round(last_loss, 4),
            "e2e_step_ms_all": [round(x, 3) for x in e2e_times_ms],
            "median_step_ms": round(median_step_ms, 3),
            "mean_step_ms": round(mean_step_ms, 3),
            "median_tok_per_s": round(median_tok_s, 1),
            "peak_alloc_mib": peak_alloc_mib,
            "peak_res_mib": peak_res_mib,
            "stages": stage_summary,
        }
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
            result = {
                "status": "oom",
                "preset": preset,
                "quadrant": quadrant,
                "label": label,
                "error": str(exc),
            }
        else:
            raise
    finally:
        model = None
        opt = None
        stream = None
        _cleanup_device(device)
    return result


def format_summary_table(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Preset':<12s} {'Label':<22s} {'Status':<6s} "
        f"{'Step(ms)':>9s} {'Tok/s':>10s} {'Alloc(GiB)':>10s} {'Res(GiB)':>9s} "
        f"{'Fwd%':>6s} {'Bwd%':>6s} {'Opt%':>6s}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        if r.get("status") != "ok":
            lines.append(
                f"{r['preset']:<12s} {r['label']:<22s} {r['status']:<6s} "
                f"{'-':>9s} {'-':>10s} {'-':>10s} {'-':>9s} {'-':>6s} {'-':>6s} {'-':>6s}"
            )
            continue
        alloc_gib = f"{r['peak_alloc_mib'] / 1024.0:.2f}" if r["peak_alloc_mib"] is not None else "n/a"
        res_gib = f"{r['peak_res_mib'] / 1024.0:.2f}" if r["peak_res_mib"] is not None else "n/a"
        pct = r.get("stages", {}).get("pct_of_step", {})
        fwd_p = f"{pct['fwd_total']:.1f}" if "fwd_total" in pct else "-"
        bwd_p = f"{pct['backward']:.1f}" if "backward" in pct else "-"
        opt_p = f"{pct['opt_total']:.1f}" if "opt_total" in pct else "-"
        lines.append(
            f"{r['preset']:<12s} {r['label']:<22s} {'ok':<6s} "
            f"{r['median_step_ms']:9.2f} {r['median_tok_per_s']:10.1f} "
            f"{alloc_gib:>10s} {res_gib:>9s} {fwd_p:>6s} {bwd_p:>6s} {opt_p:>6s}"
        )

    profiled = [r for r in results if r.get("status") == "ok" and r.get("stages", {}).get("median_ms")]
    if profiled:
        lines.append("")
        s_hdr = (
            f"{'Preset':<12s} {'Label':<22s} "
            f"{'RMS':>7s} {'QKV':>7s} {'SDPA':>7s} {'O':>7s} {'MLP':>7s} {'LMCE':>7s} "
            f"{'Bwd':>8s} {'Clip':>6s} {'OptOrd':>7s} {'OptCST':>7s}"
        )
        lines.append(s_hdr + "  (stage median ms)")
        lines.append("-" * len(s_hdr))
        for r in profiled:
            ms = r["stages"]["median_ms"]
            lines.append(
                f"{r['preset']:<12s} {r['label']:<22s} "
                f"{ms.get('fwd_rmsnorm', 0.0):7.2f} "
                f"{ms.get('fwd_qkv', 0.0):7.2f} "
                f"{ms.get('fwd_rope_sdpa', 0.0):7.2f} "
                f"{ms.get('fwd_o', 0.0):7.2f} "
                f"{ms.get('fwd_mlp', 0.0):7.2f} "
                f"{ms.get('fwd_lm_head_ce', 0.0):7.2f} "
                f"{ms.get('backward', 0.0):8.2f} "
                f"{ms.get('clip_grad_norm', 0.0):6.2f} "
                f"{ms.get('opt_ordinary', 0.0):7.2f} "
                f"{ms.get('opt_cst', 0.0):7.2f}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--presets",
        nargs="+",
        choices=sorted(PRESETS),
        default=["ladder4b", "flagship8b"],
    )
    p.add_argument(
        "--quadrants",
        nargs="+",
        choices=["cst_bf16", "cst_fp8", "dense_bf16", "dense_fp8"],
        default=["cst_bf16", "cst_fp8", "dense_bf16", "dense_fp8"],
    )
    p.add_argument(
        "--dense-fp8-mode",
        choices=["per_tensor", "rowwise", "both"],
        default="per_tensor",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--selective-sdpa-checkpoint", action="store_true")
    p.add_argument("--compile-ops", action="store_true")
    p.add_argument("--chunked-ce-size", type=int, default=None)
    p.add_argument("--dense-param-dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument(
        "--ordinary-optimizer",
        choices=["adamw", "adamw8bit", "cpu_fp32_adamw"],
        default="adamw",
    )
    p.add_argument("--fp32-residual", action="store_true")
    p.add_argument("--residual-branch-scale", action="store_true")
    p.add_argument("--mup-base-width", type=int, default=None)
    p.add_argument("--no-cst-matched-wd", action="store_true")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--timed-steps", type=int, default=5)
    p.add_argument("--profile-steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=846007)
    p.add_argument("--out", type=Path, default=None)
    return p


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    fp8_modes = (
        ["per_tensor", "rowwise"]
        if args.dense_fp8_mode == "both"
        else [args.dense_fp8_mode]
    )

    results: list[dict[str, Any]] = []
    for preset in args.presets:
        for quadrant in args.quadrants:
            modes = fp8_modes if quadrant == "dense_fp8" else [fp8_modes[0]]
            for mode in modes:
                res = run_quadrant_benchmark(
                    preset=preset,
                    quadrant=quadrant,
                    dense_fp8_mode=mode,
                    args=args,
                )
                results.append(res)
                print(
                    f"[BENCH] preset={preset} label={res['label']} status={res['status']}"
                    + (
                        f" step_ms={res['median_step_ms']} tok_s={res['median_tok_per_s']}"
                        f" alloc_mib={res['peak_alloc_mib']}"
                        if res["status"] == "ok"
                        else f" err={res.get('error', '')}"
                    ),
                    flush=True,
                )

    payload: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "device_name": (
            torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
        ),
        "capability": (
            list(torch.cuda.get_device_capability(0))
            if args.device == "cuda"
            else None
        ),
        "args": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
        "results": results,
    }
    print("\n" + format_summary_table(results), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    args = build_parser().parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()

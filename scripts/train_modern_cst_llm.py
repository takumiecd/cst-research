"""Full-Scratch training and evaluation runner for Modern All-CST LLMs.

Supports:
  - Matched Dense vs FFN-CST vs All-CST training on identical token streams
    (memory-mapped uint16 .bin shards from FineWeb-Edu, or deterministic synthetic smoke data).
  - Native BF16 activation I/O with FP8 (E4M3) / BF16 Split Fourier packed kernels
    and full FP32 Atom parameters / CSTAdam states.
  - Cosine LR schedule with linear warmup, joint global gradient clipping,
    periodic held-out validation, checkpoint save/resume, and JSONL telemetry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchcst

from scripts.modern_cst_llm import (
    PRESETS,
    ModelConfig,
    ModernAllCSTLLM,
    build_optimizers,
    parameter_summary,
)


def _source_digest() -> str:
    lib = Path(torchcst.__file__).resolve().parent
    files = sorted(
        f for f in lib.rglob("*") if f.suffix in {".py", ".cpp", ".cu", ".h", ".cuh", ".hpp"}
    )
    items = [
        (str(f.relative_to(lib)), hashlib.sha256(f.read_bytes()).hexdigest())
        for f in files
    ]
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def cosine_lr_multiplier(
    step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr_ratio
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class ShardStream:
    """Deterministic sequential/sharded token stream over uint16 .bin shards or synthetic data."""

    def __init__(
        self,
        shards: list[Path] | None,
        seq_len: int,
        micro_batch: int,
        *,
        vocab_size: int = 50304,
        seed: int = 846007,
        synthetic_tokens: int = 0,
    ):
        self.seq_len = seq_len
        self.micro_batch = micro_batch
        self.vocab_size = vocab_size
        self.seed = seed
        self.synthetic = shards is None
        if self.synthetic:
            rng = np.random.default_rng(seed)
            n = max(synthetic_tokens, (seq_len + 1) * micro_batch * 8)
            self._arrays = [rng.integers(0, vocab_size, size=n, dtype=np.int64)]
        else:
            if not shards:
                raise ValueError("no .bin shards found")
            self._arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in shards]
        self._lengths = [len(a) for a in self._arrays]
        self._total = sum(self._lengths)
        self._offsets = np.cumsum([0, *self._lengths])

    def _slice_contiguous(self, start: int, length: int) -> np.ndarray:
        start = start % self._total
        out = np.empty(length, dtype=np.int64)
        written = 0
        pos = start
        while written < length:
            shard_i = int(np.searchsorted(self._offsets, pos, side="right")) - 1
            local = pos - int(self._offsets[shard_i])
            avail = self._lengths[shard_i] - local
            take = min(avail, length - written)
            out[written : written + take] = self._arrays[shard_i][local : local + take]
            written += take
            pos = (pos + take) % self._total
        return out

    def batch(self, step_idx: int, micro_idx: int, grad_accum: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        span = self.micro_batch * self.seq_len
        global_micro = step_idx * grad_accum + micro_idx
        raw = self._slice_contiguous(global_micro * span, span + 1)
        raw_t = torch.from_numpy(raw)
        if device == "cuda":
            raw_dev = raw_t.pin_memory().to(device, non_blocking=True)
        else:
            raw_dev = raw_t.to(device)
        x = raw_dev[:-1].view(self.micro_batch, self.seq_len)
        y = raw_dev[1:].view(self.micro_batch, self.seq_len)
        return x, y


@torch.no_grad()
def evaluate_stream(
    model: ModernAllCSTLLM,
    val_stream: ShardStream,
    eval_batches: int,
    device: str,
) -> dict[str, float]:
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_tokens = 0
    for i in range(eval_batches):
        x, y = val_stream.batch(i, 0, 1, device)
        _, loss = model(x, y)
        n = y.numel()
        total_loss.add_(loss.detach(), alpha=float(n))
        total_tokens += n
    model.train()
    ce = float(total_loss.item()) / max(1, total_tokens)
    return {
        "val_ce": ce,
        "val_ppl": math.exp(min(ce, 20.0)),
        "val_tokens": total_tokens,
    }


def _atom_health(model: ModernAllCSTLLM) -> dict[str, float]:
    amps = [p[:, 0].detach().abs().mean().item() for n, p in model.named_parameters() if n.endswith(".atoms.p")]
    if not amps:
        return {}
    return {
        "atom_abs_amp_mean": float(sum(amps) / len(amps)),
        "atom_abs_amp_max": float(max(amps)),
    }


def save_checkpoint(
    path: Path,
    model: ModernAllCSTLLM,
    opt,
    step: int,
    tokens_seen: int,
    cfg: ModelConfig,
    meta: dict[str, Any],
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    overrides: dict[str, Any] = {
        "arm": args.arm,
        "mlp_type": args.mlp_type,
        "kernel_plan": args.kernel_plan,
        "activation_dtype": args.activation_dtype,
        "grad_checkpoint": args.grad_checkpoint,
        "selective_sdpa_checkpoint": bool(getattr(args, "selective_sdpa_checkpoint", False)),
        "compile_ops": bool(getattr(args, "compile_ops", False)),
        "chunked_ce_size": getattr(args, "chunked_ce_size", None),
        "kv_atom_rule": args.kv_atom_rule,
        "seed": args.seed,
    }
    if args.seq_len is not None:
        overrides["max_seq_len"] = max(PRESETS[args.preset]["max_seq_len"], args.seq_len)
    if args.qk_mult is not None:
        overrides["qk_mult"] = args.qk_mult
    if args.vo_mult is not None:
        overrides["vo_mult"] = args.vo_mult
    if args.ffn_mult is not None:
        overrides["ffn_mult"] = args.ffn_mult
    if args.layers is not None:
        overrides["num_layers"] = args.layers
    if args.no_qk_norm:
        overrides["qk_norm"] = False
    if getattr(args, "no_residual_init_scale", False):
        overrides["residual_init_scale"] = False
    if getattr(args, "residual_branch_scale", False):
        overrides["residual_branch_scale"] = True
    if getattr(args, "residual_branch_alpha", None) is not None:
        overrides["residual_branch_alpha"] = float(args.residual_branch_alpha)
    if getattr(args, "residual_ref_layers", None) is not None:
        overrides["residual_ref_layers"] = int(args.residual_ref_layers)
    if getattr(args, "fp32_residual", False):
        overrides["fp32_residual"] = True
    if getattr(args, "mup_base_width", None) is not None:
        overrides["mup_base_width"] = int(args.mup_base_width)

    cfg = ModelConfig.from_preset(args.preset, **overrides)
    seq_len = args.seq_len or min(cfg.max_seq_len, 1024)

    args.out.mkdir(parents=True, exist_ok=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if args.synthetic:
        train_stream = ShardStream(
            None, seq_len, args.micro_batch, vocab_size=cfg.vocab_size, seed=cfg.seed
        )
        val_stream = ShardStream(
            None, seq_len, args.micro_batch, vocab_size=cfg.vocab_size, seed=cfg.seed + 1000
        )
        data_meta = {"mode": "synthetic"}
    else:
        data_dir = Path(args.data_dir)
        train_shards = sorted(data_dir.glob("train_*.bin"))
        val_shards = sorted(data_dir.glob("val_*.bin"))
        train_stream = ShardStream(train_shards, seq_len, args.micro_batch, vocab_size=cfg.vocab_size)
        val_stream = ShardStream(val_shards, seq_len, args.micro_batch, vocab_size=cfg.vocab_size)
        manifest_path = data_dir / "manifest.json"
        data_meta = {
            "mode": "shards",
            "train_shards": [p.name for p in train_shards],
            "val_shards": [p.name for p in val_shards],
            "manifest_sha256": (
                hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                if manifest_path.is_file()
                else None
            ),
        }

    model = ModernAllCSTLLM(cfg, device=device).to(device)
    if getattr(args, "dense_param_dtype", "float32") == "bfloat16":
        if cfg.arm != "dense":
            raise ValueError("--dense-param-dtype bfloat16 is only for dense controls (keep CST params FP32)")
        model = model.to(dtype=torch.bfloat16)
    params_info = parameter_summary(cfg, model)
    opt, opt_meta = build_optimizers(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        cst_beta2=getattr(args, "cst_beta2", None),
        lr_rule=getattr(args, "lr_rule", "density"),
        cst_lr_scale=getattr(args, "cst_lr_scale", 1.0),
        geom_gamma=getattr(args, "geom_gamma", None),
        orthonormal_frame=getattr(args, "orthonormal_frame", False),
        cst_matched_wd=getattr(args, "cst_matched_wd", False),
        cst_wd_scale=getattr(args, "cst_wd_scale", 1.0),
        cst_wd_fix_kappa=getattr(args, "cst_wd_fix_kappa", False),
        ffn_lr_scale=args.ffn_lr_scale,
        attn_lr_scale=args.attn_lr_scale,
        penalty_scale=args.penalty_scale,
        ordinary_optimizer=getattr(args, "ordinary_optimizer", "adamw"),
    )

    start_step = 0
    tokens_seen = 0
    if args.resume is not None:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])

    run_meta = {
        "config": cfg.to_dict(),
        "params": params_info,
        "optimizer": opt_meta,
        "data": data_meta,
        "seq_len": seq_len,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "tokens_per_step": args.micro_batch * seq_len * args.grad_accum,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "capability": list(torch.cuda.get_device_capability(0)) if device == "cuda" else None,
        "effective_chunked_ce_size": model.chunked_ce_size,
        "freeze_xi": bool(getattr(args, "freeze_xi", False)),
        "cst_wd_fix_kappa": bool(getattr(args, "cst_wd_fix_kappa", False)),
        "cst_cool_mode": str(getattr(args, "cst_cool_mode", "none")),
        "cst_cool_t0": float(getattr(args, "cst_cool_t0", 500.0)),
        "torchcst_sha256": _source_digest(),
    }
    (args.out / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    print("[START]", json.dumps({"params": params_info, "optimizer": opt_meta}), flush=True)

    metrics_path = args.out / "metrics.jsonl"
    init_eval = evaluate_stream(model, val_stream, args.eval_batches, device)
    print(f"[EVAL step={start_step}] {json.dumps(init_eval)}", flush=True)

    is_cuda = device == "cuda"
    tok_per_step = args.micro_batch * seq_len * args.grad_accum
    inv_accum = 1.0 / float(args.grad_accum)
    warmup_timing_step = start_step + min(2, args.max_steps // 4)
    step_times: list[float] = []
    pending_events: list[tuple[int, Any, Any]] = []
    last_eval = init_eval

    cst_cool_mode = str(getattr(args, "cst_cool_mode", "none"))
    cst_cool_t0 = float(getattr(args, "cst_cool_t0", 500.0))
    cst_groups = opt.cst_param_groups()
    cst_a0_rms: dict[int, float] = {}
    if cst_cool_mode == "norm_sqrt":
        with torch.no_grad():
            for grp in cst_groups:
                sq_sum = 0.0
                n_atoms = 0
                for p in grp["params"]:
                    a = p[:, 0].detach().float()
                    sq_sum += float((a * a).sum().item())
                    n_atoms += int(a.numel())
                cst_a0_rms[id(grp)] = math.sqrt(sq_sum / max(1, n_atoms))
    cst_cool_mults: dict[int, float] = {id(grp): 1.0 for grp in cst_groups}

    for step in range(start_step, args.max_steps):
        lr_mult = cosine_lr_multiplier(step, args.warmup_steps, args.max_steps, args.min_lr_ratio)
        if cst_cool_mode == "norm_sqrt" and cst_groups:
            if step > 0 and (step % 10 == 0):
                with torch.no_grad():
                    for grp in cst_groups:
                        sq_sum = 0.0
                        n_atoms = 0
                        for p in grp["params"]:
                            a = p[:, 0].detach().float()
                            sq_sum += float((a * a).sum().item())
                            n_atoms += int(a.numel())
                        rms = math.sqrt(sq_sum / max(1, n_atoms))
                        a0 = cst_a0_rms[id(grp)]
                        cst_cool_mults[id(grp)] = min(1.0, math.sqrt(a0 / max(rms, 1e-12)))
            opt.set_lr_multiplier(lr_mult, cst_cool_mults)
        elif cst_cool_mode == "cool_t" and cst_groups:
            dt_post = max(0, step - args.warmup_steps)
            raw_cool = 1.0 / math.sqrt(1.0 + dt_post / max(cst_cool_t0, 1.0))
            for grp in cst_groups:
                kappa = float(grp.get("cst_kappa", 1.0))
                floor = 1.0 / math.sqrt(max(kappa, 1.0))
                cst_cool_mults[id(grp)] = max(floor, raw_cool)
            opt.set_lr_multiplier(lr_mult, cst_cool_mults)
        else:
            opt.set_lr_multiplier(lr_mult)

        if is_cuda:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
        else:
            t0 = time.monotonic()

        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(args.grad_accum):
            x, y = train_stream.batch(step, micro, args.grad_accum, device)
            _, loss = model(x, y)
            (loss * inv_accum).backward()
            loss_acc.add_(loss.detach(), alpha=inv_accum)

        if getattr(args, "freeze_xi", False):
            for _n, _p in model.named_parameters():
                if _n.endswith(".atoms.p") and _p.grad is not None:
                    _p.grad[:, 1:].zero_()
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        step_num = step + 1
        should_log = (step_num == 1) or (step_num % args.log_every == 0) or (step_num == args.max_steps)
        should_eval = (step_num % args.eval_every == 0) or (step_num == args.max_steps)
        should_save = args.save_every > 0 and ((step_num % args.save_every == 0) or (step_num == args.max_steps))
        need_host_stats = should_log or should_eval

        if not is_cuda:
            loss_val = float(loss_acc.item())
            grad_norm_val = float(grad_norm_t.item())
            if not math.isfinite(loss_val) or not math.isfinite(grad_norm_val):
                raise FloatingPointError(
                    f"non-finite step={step} loss={loss_val} grad_norm={grad_norm_val}"
                )

        opt.step()
        tokens_seen += tok_per_step

        if is_cuda:
            end_ev.record()
            pending_events.append((step, start_ev, end_ev))
            if need_host_stats:
                end_ev.synchronize()
                dt = 0.0
                for ev_step, s_ev, e_ev in pending_events:
                    ev_dt = float(s_ev.elapsed_time(e_ev)) * 1e-3
                    if ev_step >= warmup_timing_step:
                        step_times.append(ev_dt)
                    dt = ev_dt
                pending_events.clear()
                loss_val = float(loss_acc.item())
                grad_norm_val = float(grad_norm_t.item())
                if not math.isfinite(loss_val) or not math.isfinite(grad_norm_val):
                    raise FloatingPointError(
                        f"non-finite step={step} loss={loss_val} grad_norm={grad_norm_val}"
                    )
        else:
            dt = time.monotonic() - t0
            if step >= warmup_timing_step:
                step_times.append(dt)

        if need_host_stats:
            record: dict[str, Any] = {
                "step": step_num,
                "tokens_seen": tokens_seen,
                "train_ce": loss_val,
                "grad_norm": grad_norm_val,
                "lr_mult": lr_mult,
                "cst_cool_mean": (
                    round(sum(cst_cool_mults.values()) / len(cst_cool_mults), 4)
                    if cst_cool_mults
                    else 1.0
                ),
                "step_ms": round(dt * 1000.0, 2),
                "tok_per_s": round(tok_per_step / max(dt, 1e-9), 1),
            }
            if is_cuda:
                record["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                record["peak_res_mib"] = round(torch.cuda.max_memory_reserved() / (1024**2), 1)
            if should_eval:
                last_eval = evaluate_stream(model, val_stream, args.eval_batches, device)
                record.update(last_eval)
                record.update(_atom_health(model))
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            print(f"[STEP {step_num:06d}] {json.dumps(record)}", flush=True)
        if should_save:
            save_checkpoint(args.out / "latest.pt", model, opt, step_num, tokens_seen, cfg, run_meta)

    summary = {
        **run_meta,
        "initial_eval": init_eval,
        "final_eval": last_eval,
        "tokens_seen": tokens_seen,
        "median_step_ms": round(float(np.median(step_times)) * 1000.0, 2) if step_times else None,
        "median_tok_per_s": round(tok_per_step / float(np.median(step_times)), 1) if step_times else None,
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else None,
        "peak_res_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 1) if device == "cuda" else None,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[SUMMARY]", json.dumps(summary["final_eval"]), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), default="pilot512")
    p.add_argument("--arm", choices=["dense", "ffn", "all", "lowrank"], default="all")
    p.add_argument("--mlp-type", choices=["swiglu", "gelu"], default="swiglu")
    p.add_argument("--kernel-plan", default="packed_fp8")
    p.add_argument("--activation-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--kv-atom-rule", choices=["d", "d_kv"], default="d")
    p.add_argument("--qk-mult", type=int, default=None)
    p.add_argument("--vo-mult", type=int, default=None)
    p.add_argument("--ffn-mult", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--no-qk-norm", action="store_true")
    p.add_argument("--no-residual-init-scale", action="store_true")
    p.add_argument("--residual-branch-scale", action="store_true")
    p.add_argument("--residual-branch-alpha", type=float, default=0.5)
    p.add_argument("--residual-ref-layers", type=int, default=8)
    p.add_argument("--fp32-residual", action="store_true")
    p.add_argument("--mup-base-width", type=int, default=None)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--selective-sdpa-checkpoint", action="store_true")
    p.add_argument("--compile-ops", action="store_true")
    p.add_argument("--chunked-ce-size", type=int, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=846007)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--ordinary-optimizer", choices=["adamw", "adamw8bit", "cpu_fp32_adamw"], default="adamw")
    p.add_argument("--dense-param-dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--lr-rule", choices=["density", "legacy_ffn"], default="density")
    p.add_argument("--cst-lr-scale", type=float, default=1.0)
    p.add_argument("--cst-wd-scale", type=float, default=1.0)
    p.add_argument("--cst-wd-fix-kappa", action="store_true")
    p.add_argument("--cst-cool-mode", choices=["none", "norm_sqrt", "cool_t"], default="none")
    p.add_argument("--cst-cool-t0", type=float, default=500.0)
    p.add_argument("--geom-gamma", type=float, default=None)
    p.add_argument("--cst-beta2", type=float, default=None)
    p.add_argument("--ffn-lr-scale", type=float, default=1.0)
    p.add_argument("--attn-lr-scale", type=float, default=1.0)
    p.add_argument("--penalty-scale", type=float, default=1.0)
    p.add_argument("--orthonormal-frame", action="store_true")
    p.add_argument("--cst-matched-wd", action="store_true")
    p.add_argument("--freeze-xi", action="store_true")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--save-every", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.synthetic and args.data_dir is None:
        raise SystemExit("specify either --data-dir or --synthetic")
    run_training(args)


if __name__ == "__main__":
    main()

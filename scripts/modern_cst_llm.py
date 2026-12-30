"""Modern Full-Scratch All-CST Transformer (RoPE + RMSNorm + QK-Norm + SwiGLU + GQA).

Designed for matched O(D) vs O(D^2) scaling studies across Pilot (512/1024),
2B (D=2048), 4B (D=3072), and Flagship 8B (D=4096) widths with native BF16
activation I/O and opt-in FP8 (E4M3) / BF16 Split Fourier packed kernels.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from dataclasses import asdict, dataclass
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
except ImportError:  # pragma: no cover - stdlib-only CI check path
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    checkpoint = None  # type: ignore[assignment]

# Frozen two-point calibration constants from split-ffn-transfer-20261226 / fw26.
TRANSFER_TARGET = 0.13571109374364215
TRANSFER_B = 0.7056169864999123
TRANSFER_C = 0.017175278189466237
TRANSFER_ANCHOR = 112 * 256
TRANSFER_K0 = 0.008 / 64.0
# Universal density-law penalty constant anchored to fw26: K = KAPPA_0 * sqrt(rho).
KAPPA_0 = TRANSFER_K0 / math.sqrt(112.0 / (4.0 * 256.0))

# Ladder presets: every projection dimension >= 512 and divisible by 64,
# hitting 1-pass SMEM pruned FFTs on Ada (SM89) and Blackwell (SM120a).
PRESETS: dict[str, dict[str, Any]] = {
    "tiny_cpu": {
        "vocab_size": 256,
        "d_model": 64,
        "d_ff": 192,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "max_seq_len": 64,
        "qk_mult": 4,
        "vo_mult": 4,
        "ffn_mult": 8,
    },
    "pilot512": {
        "vocab_size": 50304,
        "d_model": 512,
        "d_ff": 1536,
        "num_layers": 8,
        "num_heads": 8,
        "num_kv_heads": 8,
        "max_seq_len": 1024,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "pilot512_thin": {
        "vocab_size": 50304,
        "d_model": 512,
        "d_ff": 320,
        "num_layers": 8,
        "num_heads": 8,
        "num_kv_heads": 2,
        "max_seq_len": 1024,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "pilot1024": {
        "vocab_size": 50304,
        "d_model": 1024,
        "d_ff": 3072,
        "num_layers": 12,
        "num_heads": 16,
        "num_kv_heads": 8,
        "max_seq_len": 1024,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "pilot1024_thin": {
        "vocab_size": 50304,
        "d_model": 512,
        "d_ff": 896,
        "num_layers": 12,
        "num_heads": 8,
        "num_kv_heads": 4,
        "max_seq_len": 1024,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "ladder2b": {
        "vocab_size": 50304,
        "d_model": 2048,
        "d_ff": 6144,
        "num_layers": 28,
        "num_heads": 16,
        "num_kv_heads": 8,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "ladder2b_thin_bb": {
        "vocab_size": 50304,
        "d_model": 640,
        "d_ff": 1600,
        "num_layers": 28,
        "num_heads": 10,
        "num_kv_heads": 5,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "ladder2b_thin_tot": {
        "vocab_size": 50304,
        "d_model": 768,
        "d_ff": 2112,
        "num_layers": 28,
        "num_heads": 12,
        "num_kv_heads": 6,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "ladder4b": {
        "vocab_size": 50304,
        "d_model": 3072,
        "d_ff": 8192,
        "num_layers": 32,
        "num_heads": 24,
        "num_kv_heads": 8,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "ladder4b_thin_bb": {
        "vocab_size": 50304,
        "d_model": 768,
        "d_ff": 2048,
        "num_layers": 32,
        "num_heads": 12,
        "num_kv_heads": 4,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "flagship8b": {
        "vocab_size": 50304,
        "d_model": 4096,
        "d_ff": 12288,
        "num_layers": 32,
        "num_heads": 32,
        "num_kv_heads": 8,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
    "flagship8b_thin_bb": {
        "vocab_size": 50304,
        "d_model": 1024,
        "d_ff": 2304,
        "num_layers": 32,
        "num_heads": 16,
        "num_kv_heads": 4,
        "max_seq_len": 2048,
        "qk_mult": 28,
        "vo_mult": 28,
        "ffn_mult": 112,
    },
}


@dataclass(frozen=True)
class ModelConfig:
    preset: str = "pilot512"
    vocab_size: int = 50304
    d_model: int = 512
    d_ff: int = 1536
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: int = 8
    max_seq_len: int = 1024
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    mlp_type: str = "swiglu"  # "swiglu" or "gelu"
    tie_embeddings: bool = True
    arm: str = "all"  # "dense", "ffn", "all", "lowrank"
    qk_mult: int = 28
    vo_mult: int = 28
    ffn_mult: int = 112
    kv_atom_rule: str = "d"  # "d" (mult * d_model) or "d_kv" (mult * d_kv)
    kernel_plan: str = "packed_fp8"  # packed_fp8|packed_bf16|packed_retain_fp8|packed_retain_bf16|packed_fp32|auto_fp32
    activation_dtype: str = "bfloat16"  # "bfloat16" or "float32"
    grad_checkpoint: bool = False
    selective_sdpa_checkpoint: bool = False
    compile_ops: bool = False
    chunked_ce_size: int | None = None
    residual_init_scale: bool = True
    residual_branch_scale: bool = False
    residual_branch_alpha: float = 0.5
    residual_ref_layers: int = 8
    fp32_residual: bool = False
    mup_base_width: int | None = None
    seed: int = 846007

    @property
    def head_dim(self) -> int:
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        return self.d_model // self.num_heads

    @property
    def d_kv(self) -> int:
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        return self.num_kv_heads * self.head_dim

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> ModelConfig:
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; expected one of {tuple(PRESETS)}")
        fields = dict(PRESETS[name], preset=name)
        fields.update(overrides)
        return cls(**fields)


def transfer_h(m: float) -> float:
    """Two-point initial response scale H(m) from split-ffn-transfer-20261226."""
    if m <= 0:
        raise ValueError("atom multiplier m must be positive")
    return math.sqrt(TRANSFER_B * m + TRANSFER_C * m * m)


def transfer_product(d: int, m: float) -> float:
    """Target eta * movement_penalty product from split-ffn-grid-probe."""
    if d <= 0 or m <= 0:
        raise ValueError("width d and multiplier m must be positive")
    return TRANSFER_K0 * math.sqrt(m * d / TRANSFER_ANCHOR) / (d / 256.0)


def atom_hyperparams(d: int, m: float, lr_scale: float = 1.0) -> tuple[float, float]:
    """Legacy FFN-anchored (eta_atom, movement_penalty) from split-ffn-transfer-20261226."""
    base_eta = TRANSFER_TARGET / transfer_h(m)
    eta = base_eta * lr_scale
    penalty = transfer_product(d, m) / eta
    return eta, penalty


def density_layer_hyperparams(
    out_features: int,
    in_features: int,
    atoms: int,
    mean_abs_amp: float,
    base_lr: float,
    *,
    lr_scale: float = 1.0,
    penalty_scale: float = 1.0,
    geom_gamma: float | None = None,
    orthonormal_frame: bool = False,
) -> tuple[float, float, float, float]:
    """Zero-free-parameter, role-agnostic CSTAdam transfer law.

    Under Orthonormal Tangent-Frame CSTAdam (Algorithm 1', orthonormal_frame=True),
    Theorem 3 yields the exact compression-ratio law independent of |a_0|:
      kappa = (out_features * in_features) / (5 * atoms) = 1 / (5 * rho)
      eta   = kappa * base_lr * lr_scale
      lam   = 0.0 (when penalty_scale == 0.0; canonical K = 0).

    For legacy coordinate-space CSTAdam (orthonormal_frame=False), preserves the
    historical Proposition 7 amplitude-dependent law.
    Returns (eta_a, lam, rho, eta_g).
    """
    if out_features <= 0 or in_features <= 0 or atoms <= 0:
        raise ValueError("out_features, in_features, and atoms must be positive")
    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    rho = float(atoms) / float(out_features * in_features)
    amp = float(mean_abs_amp)
    if orthonormal_frame:
        eta_a = (float(base_lr) / (5.0 * rho)) * float(lr_scale)
        eta_g = eta_a
    elif geom_gamma is None:
        eta_a = (float(base_lr) / (rho * (1.0 + 4.0 * amp))) * float(lr_scale)
        eta_g = eta_a
    else:
        g = float(geom_gamma)
        if g < 0.0:
            raise ValueError("geom_gamma must be non-negative")
        eta_a = (float(base_lr) / (rho * (1.0 + 4.0 * g))) * float(lr_scale)
        eta_g = eta_a * (g / max(amp, 1e-3))
    k_prod = KAPPA_0 * math.sqrt(rho) * float(penalty_scale)
    lam = k_prod / eta_a
    return eta_a, lam, rho, eta_g


def resolve_selector(plan_name: str, no: int, ni: int, device: str):
    """Resolve a torchcst FixedSelector for (no, ni) on CUDA, or None on CPU."""
    if device != "cuda":
        return None
    from torchcst import FixedSelector
    from torchcst._backends.catalog import get_registry
    from torchcst._backends.cuda.algorithms.linear import split_fourier as sf

    reduced_ok = no >= 512 and ni >= 512 and no % 64 == 0 and ni % 64 == 0
    mapping = {
        "packed_fp8": sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8,
        "packed_retain_fp8": sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8,
        "packed_bf16": sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,
        "packed_retain_bf16": sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16,
        "packed_fp32": sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32,
        "auto_fp32": sf.SPLIT_FOURIER_CUDA_AUTO_FP32,
    }
    if plan_name not in mapping:
        raise ValueError(f"unsupported kernel_plan {plan_name!r}")
    if plan_name.startswith("packed_") and not reduced_ok:
        fallback = (
            sf.SPLIT_FOURIER_CUDA_AUTO_BF16
            if ("bf16" in plan_name or "fp8" in plan_name)
            else sf.SPLIT_FOURIER_CUDA_AUTO_FP32
        )
        return FixedSelector(fallback, registry=get_registry())
    return FixedSelector(mapping[plan_name], registry=get_registry())


_ModuleBase = nn.Module if nn is not None else object
_HAS_F_RMS_NORM = hasattr(F, "rms_norm") if F is not None else False
_SDPA_SUPPORTS_ENABLE_GQA: bool | None = None
_COMPILED_OPS_CACHE: dict[str, Any] = {}


def _sdpa_supports_enable_gqa() -> bool:
    """Lazily detect whether PyTorch's SDPA supports native enable_gqa."""
    global _SDPA_SUPPORTS_ENABLE_GQA
    if _SDPA_SUPPORTS_ENABLE_GQA is None:
        try:
            q = torch.empty((1, 2, 1, 2), dtype=torch.float32)
            k = torch.empty((1, 1, 1, 2), dtype=torch.float32)
            v = torch.empty((1, 1, 1, 2), dtype=torch.float32)
            F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            _SDPA_SUPPORTS_ENABLE_GQA = True
        except TypeError:
            _SDPA_SUPPORTS_ENABLE_GQA = False
    return _SDPA_SUPPORTS_ENABLE_GQA


def _get_compiled_op(name: str, fn: Any) -> Any:
    """Return a lazily cached torch.compile wrapper for a pure-PyTorch helper."""
    op = _COMPILED_OPS_CACHE.get(name)
    if op is None:
        if torch is not None and hasattr(torch, "compile"):
            op = torch.compile(fn)
        else:
            op = fn
        _COMPILED_OPS_CACHE[name] = op
    return op


def _rms_norm_tensor(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Functional RMSNorm using F.rms_norm when available, with exact FP32 fallback."""
    if _HAS_F_RMS_NORM:
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        return F.rms_norm(x, (weight.shape[0],), w, eps)
    dtype = x.dtype
    x_f32 = x.float()
    norm = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (norm * weight.float()).to(dtype)


def _norm_cast_impl(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    fp32_residual: bool,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    h = _rms_norm_tensor(x, norm_weight, eps)
    if fp32_residual and h.dtype != act_dtype:
        h = h.to(act_dtype)
    return h


def _res_add_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    branch_scale: float,
    fp32_residual: bool,
) -> torch.Tensor:
    if fp32_residual:
        xf = x.float()
        df = delta.float()
        return xf + (df * branch_scale if branch_scale != 1.0 else df)
    return x + (delta * branch_scale if branch_scale != 1.0 else delta)


def _res_norm_cast_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    branch_scale: float,
    fp32_residual: bool,
    act_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_next = _res_add_impl(x, delta, branch_scale, fp32_residual)
    h_next = _norm_cast_impl(x_next, norm_weight, eps, fp32_residual, act_dtype)
    return x_next, h_next


def _swiglu_impl(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _gelu_impl(up: torch.Tensor) -> torch.Tensor:
    return F.gelu(up)


def _sdpa_causal(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_repeat: int
) -> torch.Tensor:
    if kv_repeat > 1:
        if _sdpa_supports_enable_gqa():
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )
        k = k.repeat_interleave(kv_repeat, dim=1)
        v = v.repeat_interleave(kv_repeat, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class RMSNorm(_ModuleBase):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm_tensor(x, self.weight, self.eps)


class RotaryEmbedding(_ModuleBase):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 500000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires even head_dim")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.size(0):
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.cos_cached.size(0)}")
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def apply_rope_bthd(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding directly to contiguous x [B, T, H, D_h] in FP32."""
    dtype = x.dtype
    xf = x.float()
    x1 = xf[..., ::2]
    x2 = xf[..., 1::2]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(dtype)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    layout: str = "bhtd",
) -> torch.Tensor:
    """Apply rotary position embedding in FP32 and cast back.

    Supports ``layout="bhtd"`` (default, ``[B, H, T, D_h]``) and
    ``layout="bthd"`` (``[B, T, H, D_h]``) to avoid transpose copies.
    """
    if layout == "bthd":
        return apply_rope_bthd(x, cos, sin)
    if layout != "bhtd":
        raise ValueError(f"unsupported RoPE layout {layout!r}; expected 'bhtd' or 'bthd'")
    dtype = x.dtype
    xf = x.float()
    x1 = xf[..., ::2]
    x2 = xf[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(dtype)


def _qknorm_rope_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q_norm_weight is not None:
        q = _rms_norm_tensor(q, q_norm_weight, eps)
    if k_norm_weight is not None:
        k = _rms_norm_tensor(k, k_norm_weight, eps)
    q = apply_rope_bthd(q, cos, sin)
    k = apply_rope_bthd(k, cos, sin)
    return q, k


class _ChunkedLinearCrossEntropy(
    torch.autograd.Function if torch is not None else object
):
    """Exact memory-efficient chunked LM-head linear projection + cross-entropy.

    Processes ``chunk_size`` tokens at a time without materializing the full
    ``[B * T, V]`` logits tensor or retaining it between forward and backward.
    CUDA-Graph-safe (zero host-device syncs).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        logit_scale: float,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        d = x.shape[-1]
        x_flat = x.reshape(-1, d)
        t_flat = targets.reshape(-1)
        n_tokens = x_flat.shape[0]
        w_cast = weight if weight.dtype == x_flat.dtype else weight.to(x_flat.dtype)

        loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            logits_c = F.linear(x_flat[start:end], w_cast)
            if logit_scale != 1.0:
                logits_c = logits_c * logit_scale
            loss_sum = loss_sum + F.cross_entropy(
                logits_c.float(),
                t_flat[start:end],
                ignore_index=ignore_index,
                reduction="sum",
            )

        valid_count = (t_flat != ignore_index).sum()
        denom = valid_count.clamp_min(1).to(torch.float32)
        loss = torch.where(valid_count > 0, loss_sum / denom, torch.zeros_like(loss_sum))

        ctx.save_for_backward(x, weight, targets, valid_count)
        ctx.logit_scale = float(logit_scale)
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, targets, valid_count = ctx.saved_tensors
        logit_scale: float = ctx.logit_scale
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]

        if not need_dx and not need_dw:
            return None, None, None, None, None, None

        d = x.shape[-1]
        x_flat = x.reshape(-1, d)
        t_flat = targets.reshape(-1)
        n_tokens = x_flat.shape[0]
        w_cast = weight if weight.dtype == x_flat.dtype else weight.to(x_flat.dtype)

        grad_x_flat = torch.empty_like(x_flat) if need_dx else None
        grad_w = torch.zeros_like(weight) if need_dw else None

        denom = valid_count.clamp_min(1).to(torch.float32)
        scale = torch.where(
            valid_count > 0,
            grad_output.float() * (logit_scale / denom),
            torch.zeros((), device=x.device, dtype=torch.float32),
        )
        same_w_dtype = weight.dtype == x_flat.dtype

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            x_c = x_flat[start:end]
            t_c = t_flat[start:end]

            logits_c = F.linear(x_c, w_cast)
            if logit_scale != 1.0:
                logits_c = logits_c * logit_scale

            probs_c = torch.softmax(logits_c.float(), dim=-1)
            del logits_c
            valid = t_c != ignore_index
            safe_t = t_c.clamp_min(0)
            valid_f = valid.to(probs_c.dtype)
            probs_c.scatter_add_(1, safe_t.unsqueeze(1), (-valid_f).unsqueeze(1))
            probs_c.mul_((valid_f * scale).unsqueeze(1))

            d_logits = probs_c if probs_c.dtype == x_flat.dtype else probs_c.to(x_flat.dtype)
            del probs_c
            if need_dx:
                grad_x_flat[start:end] = torch.mm(d_logits, w_cast)
            if need_dw:
                if same_w_dtype:
                    grad_w.addmm_(d_logits.t(), x_c)
                else:
                    grad_w.add_(torch.mm(d_logits.t(), x_c))
            del d_logits

        grad_x = grad_x_flat.view_as(x) if need_dx else None
        return grad_x, grad_w, None, None, None, None


def chunked_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    logit_scale: float = 1.0,
    chunk_size: int = 2048,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Exact chunked LM-head linear + cross-entropy loss with bounded peak VRAM."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return _ChunkedLinearCrossEntropy.apply(
        x, weight, targets, float(logit_scale), int(chunk_size), int(ignore_index)
    )


def _deterministic_site_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return base_seed + int.from_bytes(digest[:4], "little")


class LowRankLinear(_ModuleBase):
    """Exact parameter-matched low-rank linear layer y = (x A^T) B^T (no bias)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.down = nn.Parameter(torch.empty(self.rank, self.in_features, dtype=torch.float32))
        self.up = nn.Parameter(torch.empty(self.out_features, self.rank, dtype=torch.float32))
        nn.init.normal_(self.down, mean=0.0, std=1.0 / math.sqrt(self.in_features))
        nn.init.normal_(self.up, mean=0.0, std=residual_scale / math.sqrt(3.0 * self.rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.down.to(x.dtype))
        return F.linear(h, self.up.to(x.dtype))


def _make_linear(
    cfg: ModelConfig,
    role: str,
    site_name: str,
    out_features: int,
    in_features: int,
    device: str,
) -> tuple[nn.Module, int]:
    """Create CSTLinear, LowRankLinear, or Dense nn.Linear for a projection site."""
    use_cst = (cfg.arm == "all") or (
        cfg.arm == "ffn" and role in ("gate", "up", "down")
    )
    torch.manual_seed(_deterministic_site_seed(cfg.seed, site_name))
    residual_scale = (
        1.0 / math.sqrt(2.0 * cfg.num_layers)
        if (cfg.residual_init_scale and (not cfg.residual_branch_scale) and role in ("o", "down"))
        else 1.0
    )

    if cfg.arm == "lowrank":
        if role in ("gate", "up", "down"):
            target_atoms = cfg.ffn_mult * cfg.d_model
        elif role == "q":
            target_atoms = cfg.qk_mult * cfg.d_model
        elif role == "k":
            base = cfg.d_model if cfg.kv_atom_rule == "d" else cfg.d_kv
            target_atoms = cfg.qk_mult * base
        elif role == "v":
            base = cfg.d_model if cfg.kv_atom_rule == "d" else cfg.d_kv
            target_atoms = cfg.vo_mult * base
        elif role == "o":
            target_atoms = cfg.vo_mult * cfg.d_model
        else:
            raise ValueError(f"unknown role {role!r}")
        rank = max(1, round((5.0 * target_atoms) / float(out_features + in_features)))
        layer = LowRankLinear(in_features, out_features, rank, residual_scale=residual_scale)
        return layer, 0

    if not use_cst:
        layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
        # Match CSTLinear's width-consistent Frobenius norm ||W||_F^2 = n_o / 3
        # (std = 1 / sqrt(3 * in_features)) so Dense controls stay muP-stable through 8B.
        fan_in_std = 1.0 / math.sqrt(3.0 * in_features)
        nn.init.normal_(layer.weight, mean=0.0, std=fan_in_std * residual_scale)
        return layer, 0

    from torchcst import CSTLinear, chart_presets, kernels

    if role in ("gate", "up", "down"):
        atoms = cfg.ffn_mult * cfg.d_model
    elif role == "q":
        atoms = cfg.qk_mult * cfg.d_model
    elif role == "k":
        base = cfg.d_model if cfg.kv_atom_rule == "d" else cfg.d_kv
        atoms = cfg.qk_mult * base
    elif role == "v":
        base = cfg.d_model if cfg.kv_atom_rule == "d" else cfg.d_kv
        atoms = cfg.vo_mult * base
    elif role == "o":
        atoms = cfg.vo_mult * cfg.d_model
    else:
        raise ValueError(f"unknown role {role!r}")

    layer = CSTLinear(
        chart_presets.regular_grid(out_features),
        chart_presets.regular_grid(in_features),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        selector=resolve_selector(cfg.kernel_plan, out_features, in_features, device),
        dtype=torch.float32,
    )
    if residual_scale != 1.0:
        with torch.no_grad():
            layer.atoms.p[:, 0].mul_(residual_scale)
    return layer, atoms


class ModernCSTBlock(_ModuleBase):
    def __init__(self, cfg: ModelConfig, layer_idx: int, device: str):
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_repeat = cfg.num_heads // cfg.num_kv_heads
        self.mlp_type = cfg.mlp_type
        self.branch_scale = (
            (1.0 / math.sqrt(2.0 * cfg.residual_ref_layers))
            * ((float(cfg.residual_ref_layers) / float(cfg.num_layers)) ** float(cfg.residual_branch_alpha))
            if cfg.residual_branch_scale
            else 1.0
        )
        self.fp32_residual = bool(cfg.fp32_residual)
        self.selective_sdpa_checkpoint = bool(cfg.selective_sdpa_checkpoint)
        self.compile_ops = bool(cfg.compile_ops)
        self.act_dtype = (
            torch.bfloat16 if (cfg.activation_dtype == "bfloat16" and device == "cuda") else torch.float32
        )
        self.sites: dict[str, int] = {}

        if self.compile_ops:
            self._norm_cast_op = _get_compiled_op("norm_cast", _norm_cast_impl)
            self._res_norm_cast_op = _get_compiled_op("res_norm_cast", _res_norm_cast_impl)
            self._res_add_op = _get_compiled_op("res_add", _res_add_impl)
            self._qknorm_rope_op = _get_compiled_op("qknorm_rope", _qknorm_rope_impl)
            self._swiglu_op = _get_compiled_op("swiglu", _swiglu_impl)
            self._gelu_op = _get_compiled_op("gelu", _gelu_impl)
        else:
            self._norm_cast_op = _norm_cast_impl
            self._res_norm_cast_op = _res_norm_cast_impl
            self._res_add_op = _res_add_impl
            self._qknorm_rope_op = _qknorm_rope_impl
            self._swiglu_op = _swiglu_impl
            self._gelu_op = _gelu_impl

        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None

        prefix = f"blocks.{layer_idx}"
        self.q, nq = _make_linear(cfg, "q", f"{prefix}.q", cfg.d_model, cfg.d_model, device)
        self.k, nk = _make_linear(cfg, "k", f"{prefix}.k", cfg.d_kv, cfg.d_model, device)
        self.v, nv = _make_linear(cfg, "v", f"{prefix}.v", cfg.d_kv, cfg.d_model, device)
        self.o, no = _make_linear(cfg, "o", f"{prefix}.o", cfg.d_model, cfg.d_model, device)

        for name, count in (("q", nq), ("k", nk), ("v", nv), ("o", no)):
            if count > 0:
                self.sites[f"{prefix}.{name}"] = count

        if cfg.mlp_type == "swiglu":
            self.gate, ng = _make_linear(cfg, "gate", f"{prefix}.gate", cfg.d_ff, cfg.d_model, device)
            self.up, nu = _make_linear(cfg, "up", f"{prefix}.up", cfg.d_ff, cfg.d_model, device)
            self.down, nd = _make_linear(cfg, "down", f"{prefix}.down", cfg.d_model, cfg.d_ff, device)
            for name, count in (("gate", ng), ("up", nu), ("down", nd)):
                if count > 0:
                    self.sites[f"{prefix}.{name}"] = count
        elif cfg.mlp_type == "gelu":
            self.gate = None
            self.up, nu = _make_linear(cfg, "up", f"{prefix}.up", cfg.d_ff, cfg.d_model, device)
            self.down, nd = _make_linear(cfg, "down", f"{prefix}.down", cfg.d_model, cfg.d_ff, device)
            for name, count in (("up", nu), ("down", nd)):
                if count > 0:
                    self.sites[f"{prefix}.{name}"] = count
        else:
            raise ValueError(f"unsupported mlp_type {cfg.mlp_type!r}")

    def _linear(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if isinstance(mod, nn.Linear) and mod.weight.dtype != x.dtype:
            if (
                x.is_cuda
                and x.dtype in (torch.bfloat16, torch.float16)
                and mod.weight.dtype == torch.float32
            ):
                with torch.amp.autocast("cuda", dtype=x.dtype):
                    return mod(x)
            return F.linear(x, mod.weight.to(x.dtype))
        return mod(x)

    def _qknorm_rope_sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_norm_weight: torch.Tensor | None,
        k_norm_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        b, t = q.shape[0], q.shape[1]
        q, k = self._qknorm_rope_op(
            q, k, cos, sin, q_norm_weight, k_norm_weight, self.cfg.rms_norm_eps
        )
        attn = _sdpa_causal(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.kv_repeat
        )
        return attn.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = self._norm_cast_op(
            x, self.norm1.weight, self.norm1.eps, self.fp32_residual, self.act_dtype
        )
        q = self._linear(self.q, h).view(b, t, self.num_heads, self.head_dim)
        k = self._linear(self.k, h).view(b, t, self.num_kv_heads, self.head_dim)
        v = self._linear(self.v, h).view(b, t, self.num_kv_heads, self.head_dim)

        q_w = self.q_norm.weight if self.q_norm is not None else None
        k_w = self.k_norm.weight if self.k_norm is not None else None
        if (
            self.selective_sdpa_checkpoint
            and not self.cfg.grad_checkpoint
            and self.training
        ):
            attn_out = checkpoint(
                self._qknorm_rope_sdpa,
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
            attn_out = self._qknorm_rope_sdpa(q, k, v, cos, sin, q_w, k_w)

        o_out = self._linear(self.o, attn_out)
        x, h2 = self._res_norm_cast_op(
            x,
            o_out,
            self.norm2.weight,
            self.norm2.eps,
            self.branch_scale,
            self.fp32_residual,
            self.act_dtype,
        )
        if self.mlp_type == "swiglu":
            mlp_hidden = self._swiglu_op(
                self._linear(self.gate, h2), self._linear(self.up, h2)
            )
        else:
            mlp_hidden = self._gelu_op(self._linear(self.up, h2))
        d_out = self._linear(self.down, mlp_hidden)
        return self._res_add_op(x, d_out, self.branch_scale, self.fp32_residual)


class ModernAllCSTLLM(_ModuleBase):
    def __init__(self, cfg: ModelConfig, device: str = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.act_dtype = (
            torch.bfloat16 if (cfg.activation_dtype == "bfloat16" and device == "cuda") else torch.float32
        )
        self.chunked_ce_size = (
            (2048 if device == "cuda" else 0)
            if cfg.chunked_ce_size is None
            else int(cfg.chunked_ce_size)
        )
        torch.manual_seed(cfg.seed)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        self.blocks = nn.ModuleList(
            [ModernCSTBlock(cfg, i, device) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        self.sites: dict[str, int] = {}
        for blk in self.blocks:
            self.sites.update(blk.sites)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        _, t = input_ids.shape
        x = self.embed(input_ids).to(self.act_dtype)
        cos, sin = self.rope(t)
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.final_norm(x)
        if self.cfg.fp32_residual and x.dtype != self.act_dtype:
            x = x.to(self.act_dtype)
        head_w = self.embed.weight if self.lm_head is None else self.lm_head.weight
        logit_scale = (
            float(self.cfg.mup_base_width) / float(self.cfg.d_model)
            if self.cfg.mup_base_width is not None
            else 1.0
        )

        if targets is not None and not return_logits:
            if self.chunked_ce_size > 0:
                loss = chunked_linear_cross_entropy(
                    x,
                    head_w,
                    targets,
                    logit_scale=logit_scale,
                    chunk_size=self.chunked_ce_size,
                )
                return None, loss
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
                logits.float().view(-1, self.cfg.vocab_size), targets.view(-1)
            )
            return None, loss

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
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.float().view(-1, self.cfg.vocab_size), targets.view(-1)
        )
        return logits, loss


def parameter_summary(cfg: ModelConfig, model: ModernAllCSTLLM | None = None) -> dict[str, Any]:
    """Compute exact Dense-equivalent vs actual CST parameter breakdown."""
    d, d_ff, d_kv, L = cfg.d_model, cfg.d_ff, cfg.d_kv, cfg.num_layers
    mlp_mats = 3 if cfg.mlp_type == "swiglu" else 2
    dense_attn_per_layer = 2 * d * d + 2 * d * d_kv
    dense_ffn_per_layer = mlp_mats * d * d_ff
    dense_backbone = L * (dense_attn_per_layer + dense_ffn_per_layer)
    emb_params = cfg.vocab_size * d * (1 if cfg.tie_embeddings else 2)
    norm_params = L * (2 * d + (2 * cfg.head_dim if cfg.qk_norm else 0)) + d

    if model is not None:
        actual_total = sum(p.numel() for p in model.parameters())
        atom_params = sum(model.sites.values()) * 5
        actual_backbone = actual_total - emb_params - norm_params
    else:
        if cfg.arm == "dense":
            atom_params = 0
            actual_backbone = dense_backbone
        else:
            ffn_atoms_l = mlp_mats * cfg.ffn_mult * d
            if cfg.arm == "all":
                kv_base = d if cfg.kv_atom_rule == "d" else d_kv
                attn_atoms_l = cfg.qk_mult * (d + kv_base) + cfg.vo_mult * (kv_base + d)
                atom_params = L * (ffn_atoms_l + attn_atoms_l) * 5
                actual_backbone = atom_params
            else:
                atom_params = L * ffn_atoms_l * 5
                actual_backbone = L * dense_attn_per_layer + atom_params
        actual_total = actual_backbone + emb_params + norm_params

    return {
        "preset": cfg.preset,
        "arm": cfg.arm,
        "d_model": d,
        "d_ff": d_ff,
        "d_kv": d_kv,
        "num_layers": L,
        "dense_equiv_backbone": dense_backbone,
        "dense_equiv_total": dense_backbone + emb_params + norm_params,
        "actual_backbone": actual_backbone,
        "actual_total": actual_total,
        "atom_params": atom_params,
        "embedding_params": emb_params,
        "backbone_compression_x": round(dense_backbone / max(1, actual_backbone), 3),
        "total_compression_x": round((dense_backbone + emb_params + norm_params) / max(1, actual_total), 3),
    }


class OffloadFP32AdamW:
    """CPU-offloaded exact FP32 master-weight AdamW for large BF16 Dense controls.

    Keeps FP32 master weights and (m, v) moments in host RAM while executing
    forward/backward on GPU in BF16, updating one tensor at a time to avoid
    simultaneous full-model FP32 gradient allocation.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        self.betas = betas
        self.eps = eps
        self.param_groups: list[dict[str, Any]] = []
        self._state: dict[int, dict[str, Any]] = {}
        for g in param_groups:
            group = {
                "params": list(g["params"]),
                "lr": float(g["lr"]),
                "weight_decay": float(g.get("weight_decay", 0.0)),
            }
            self.param_groups.append(group)
            for p in group["params"]:
                self._state[id(p)] = {
                    "step": 0,
                    "master": p.detach().to(device="cpu", dtype=torch.float32).clone(),
                    "m": torch.zeros(p.shape, device="cpu", dtype=torch.float32),
                    "v": torch.zeros(p.shape, device="cpu", dtype=torch.float32),
                }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def step(self) -> None:
        with torch.no_grad():
            b1, b2 = self.betas
            eps = self.eps
            for group in self.param_groups:
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self._state[id(p)]
                    st["step"] += 1
                    t = st["step"]
                    grad = p.grad.detach().to(device="cpu", dtype=torch.float32)
                    p.grad = None
                    master = st["master"]
                    m = st["m"]
                    v = st["v"]
                    if wd != 0.0:
                        master.mul_(1.0 - lr * wd)
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    bc1 = 1.0 - b1**t
                    bc2 = 1.0 - b2**t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    master.addcdiv_(m, denom, value=-step_size)
                    p.data.copy_(master.to(dtype=p.dtype), non_blocking=False)

    def state_dict(self) -> dict[str, Any]:
        groups_out = []
        states_out = []
        for g in self.param_groups:
            groups_out.append({"lr": g["lr"], "weight_decay": g["weight_decay"], "count": len(g["params"])})
            for p in g["params"]:
                st = self._state[id(p)]
                states_out.append({
                    "step": st["step"],
                    "master": st["master"],
                    "m": st["m"],
                    "v": st["v"],
                })
        return {"betas": self.betas, "eps": self.eps, "groups": groups_out, "states": states_out}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        idx = 0
        for g, gs in zip(self.param_groups, state["groups"], strict=True):
            g["lr"] = float(gs["lr"])
            g["weight_decay"] = float(gs["weight_decay"])
            for p in g["params"]:
                src = state["states"][idx]
                st = self._state[id(p)]
                st["step"] = int(src["step"])
                st["master"].copy_(src["master"])
                st["m"].copy_(src["m"])
                st["v"].copy_(src["v"])
                p.data.copy_(st["master"].to(dtype=p.dtype))
                idx += 1


class MultiOptimizer:
    """Coordinated AdamW (dense/embed/norm) + per-role CSTAdam (FFN / Attention)."""

    def __init__(self, entries: list[tuple[str, torch.optim.Optimizer, list[float]]]):
        self.entries = entries

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, opt, _ in self.entries:
            opt.zero_grad(set_to_none=set_to_none)

    def set_lr_multiplier(
        self,
        mult: float,
        cst_group_mults: dict[int, float] | None = None,
    ) -> None:
        for name, opt, base_lrs in self.entries:
            is_cst = name != "ordinary"
            for idx, (group, base_lr) in enumerate(zip(opt.param_groups, base_lrs, strict=True)):
                extra = (
                    float(cst_group_mults.get(id(group), 1.0))
                    if (is_cst and cst_group_mults is not None)
                    else 1.0
                )
                new_lr = base_lr * mult * extra
                if group["lr"] != new_lr:
                    group["lr"] = new_lr

    def cst_param_groups(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, opt, _ in self.entries:
            if name != "ordinary":
                out.extend(opt.param_groups)
        return out

    def step(self) -> None:
        for _, opt, _ in self.entries:
            opt.step()

    def current_lrs(self) -> dict[str, list[float]]:
        return {
            name: [float(g["lr"]) for g in opt.param_groups]
            for name, opt, _ in self.entries
        }

    def state_dict(self) -> dict[str, Any]:
        return {name: opt.state_dict() for name, opt, _ in self.entries}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, opt, _ in self.entries:
            opt.load_state_dict(state[name])


def _all_cuda_params(groups: list[dict[str, Any]]) -> bool:
    has_any = False
    for g in groups:
        for p in g["params"]:
            has_any = True
            if not p.is_cuda:
                return False
    return has_any


def _adamw_fused_kwargs(groups: list[dict[str, Any]]) -> dict[str, Any]:
    if not _all_cuda_params(groups):
        return {}
    try:
        sig = inspect.signature(torch.optim.AdamW.__init__)
    except (TypeError, ValueError):
        return {}
    return {"fused": True} if "fused" in sig.parameters else {}


def _cst_fused_kwargs(opt_cls: Any, groups: list[dict[str, Any]]) -> dict[str, Any]:
    if not _all_cuda_params(groups):
        return {}
    try:
        sig = inspect.signature(opt_cls.__init__)
        params = sig.parameters
        accepts_fused = ("fused" in params) or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_fused = False
    if not accepts_fused:
        return {}
    base_cls = (
        torch.optim.AdamW
        if isinstance(opt_cls, type) and issubclass(opt_cls, torch.optim.AdamW)
        else torch.optim.Adam
    )
    try:
        base_sig = inspect.signature(base_cls.__init__)
        if "fused" not in base_sig.parameters:
            return {}
    except (TypeError, ValueError):
        return {}
    return {"fused": True}


def build_optimizers(
    model: ModernAllCSTLLM,
    *,
    base_lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    cst_beta2: float | None = None,
    lr_rule: str = "density",
    cst_lr_scale: float = 1.0,
    geom_gamma: float | None = None,
    orthonormal_frame: bool = False,
    cst_matched_wd: bool = False,
    cst_wd_scale: float = 1.0,
    cst_wd_fix_kappa: bool = False,
    ffn_lr_scale: float = 1.0,
    attn_lr_scale: float = 1.0,
    penalty_scale: float = 1.0,
    ordinary_optimizer: str = "adamw",
) -> tuple[MultiOptimizer, dict[str, Any]]:
    """Build decoupled AdamW (ordinary) + CSTAdam/CSTAdamW optimizers.

    Supports Theorem 3/6 CompleteP + muP boundary scaling (via cfg.mup_base_width)
    and native Orthonormal Tangent-Frame CSTAdam (orthonormal_frame=True, K=0).
    """
    from torchcst import CSTAdam, CSTAdamW

    cfg = model.cfg
    cst_betas = (betas[0], betas[1] if cst_beta2 is None else cst_beta2)
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []

    cst_param_to_mod: dict[int, nn.Module] = {}
    for mod in model.modules():
        if hasattr(mod, "atoms") and hasattr(mod.atoms, "p") and hasattr(mod, "out_features"):
            cst_param_to_mod[id(mod.atoms.p)] = mod

    entries: list[tuple[str, torch.optim.Optimizer, list[float]]] = []
    meta: dict[str, Any] = {
        "base_lr": base_lr,
        "weight_decay": weight_decay,
        "ordinary_optimizer": ordinary_optimizer,
        "lr_rule": lr_rule,
    }

    if lr_rule == "density":
        # Purely shape-local grouping: zero knowledge of layer roles.
        buckets: dict[tuple[int, int, int, float], list[nn.Parameter]] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            mod = cst_param_to_mod.get(id(p))
            if mod is not None:
                no, ni = int(mod.out_features), int(mod.in_features)
                atoms = int(p.shape[0])
                mean_amp = round(float(p[:, 0].detach().abs().mean().item()), 5)
                buckets.setdefault((no, ni, atoms, mean_amp), []).append(p)
            elif p.ndim >= 2 and "embed" not in name and "lm_head" not in name:
                decay_params.append(p)
            else:
                nodecay_params.append(p)

        m_w = (
            float(cfg.d_model) / float(cfg.mup_base_width)
            if cfg.mup_base_width is not None
            else 1.0
        )
        hidden_lr = float(base_lr) / m_w
        hidden_wd = float(weight_decay) * m_w
        boundary_lr = float(base_lr)
        meta["mup_base_width"] = cfg.mup_base_width
        meta["mup_width_mult"] = m_w
        meta["hidden_lr"] = hidden_lr
        meta["hidden_weight_decay"] = hidden_wd
        meta["boundary_lr"] = boundary_lr

        ordinary_groups = []
        ordinary_base_lrs = []
        if decay_params:
            ordinary_groups.append({"params": decay_params, "lr": hidden_lr, "weight_decay": hidden_wd})
            ordinary_base_lrs.append(hidden_lr)
        if nodecay_params:
            ordinary_groups.append({"params": nodecay_params, "lr": boundary_lr, "weight_decay": 0.0})
            ordinary_base_lrs.append(boundary_lr)
        if ordinary_groups:
            if ordinary_optimizer == "adamw":
                fused_kw = _adamw_fused_kwargs(ordinary_groups)
                opt_ord = torch.optim.AdamW(ordinary_groups, betas=betas, **fused_kw)
                meta["ordinary_fused"] = bool(fused_kw.get("fused", False))
            elif ordinary_optimizer == "adamw8bit":
                import bitsandbytes as bnb

                opt_ord = bnb.optim.AdamW8bit(ordinary_groups, betas=betas)
                meta["ordinary_fused"] = False
            elif ordinary_optimizer == "cpu_fp32_adamw":
                opt_ord = OffloadFP32AdamW(ordinary_groups, betas=betas)
                meta["ordinary_fused"] = False
            else:
                raise ValueError(f"unknown ordinary_optimizer {ordinary_optimizer!r}")
            entries.append(("ordinary", opt_ord, ordinary_base_lrs))

        if orthonormal_frame:
            merged: dict[tuple[int, int, int, float], list[nn.Parameter]] = {}
            for (no, ni, atoms, _amp), params in buckets.items():
                merged.setdefault((no, ni, atoms, 0.0), []).extend(params)
            buckets = merged

        cst_groups_meta: dict[str, Any] = {}
        sorted_buckets = sorted(buckets.items())
        bucket_specs: list[dict[str, Any]] = []
        for idx, ((no, ni, atoms, mean_amp), params) in enumerate(sorted_buckets):
            eta, lam, rho, eta_geom = density_layer_hyperparams(
                no, ni, atoms, mean_amp, hidden_lr,
                lr_scale=cst_lr_scale,
                penalty_scale=penalty_scale,
                geom_gamma=None if orthonormal_frame else geom_gamma,
                orthonormal_frame=orthonormal_frame,
            )
            key = f"cst_{no}x{ni}_a{atoms}_g{idx}"
            field_lrs = None
            if (not orthonormal_frame) and (geom_gamma is not None):
                field_lrs = {
                    "amplitude": eta,
                    "output_center": eta_geom,
                    "output_shape": eta_geom,
                    "input_center": eta_geom,
                    "input_shape": eta_geom,
                }
            if cst_matched_wd:
                if cst_wd_fix_kappa:
                    amp_wd = (5.0 * float(rho)) * float(hidden_wd) * float(cst_wd_scale)
                else:
                    amp_wd = (float(hidden_lr) / float(eta)) * float(hidden_wd) * float(cst_wd_scale)
            else:
                amp_wd = 0.0
            bucket_specs.append({
                "key": key,
                "params": params,
                "eta": eta,
                "lam": lam,
                "amp_wd": amp_wd,
                "field_lrs": field_lrs,
                "kappa": 1.0 / (5.0 * float(rho)),
            })
            cst_groups_meta[key] = {
                "shape": [no, ni],
                "atoms": atoms,
                "rho": rho,
                "mean_abs_amp": mean_amp,
                "eta": eta,
                "eta_geom": eta_geom,
                "geom_gamma": geom_gamma,
                "orthonormal_frame": bool(orthonormal_frame),
                "amplitude_weight_decay": amp_wd,
                "movement_penalty": lam,
                "tensors": len(params),
                "beta2": cst_betas[1],
            }

        consolidate_cst = bool(
            bucket_specs and orthonormal_frame and float(penalty_scale) == 0.0
        )
        if consolidate_cst:
            any_amp_wd = any(spec["amp_wd"] > 0.0 for spec in bucket_specs)
            cst_param_groups: list[dict[str, Any]] = []
            cst_base_lrs: list[float] = []
            for spec in bucket_specs:
                grp: dict[str, Any] = {
                    "params": spec["params"],
                    "lr": spec["eta"],
                    "weight_decay": 0.0,
                    "cst_kappa": spec["kappa"],
                }
                if any_amp_wd:
                    grp["amplitude_weight_decay"] = spec["amp_wd"]
                cst_param_groups.append(grp)
                cst_base_lrs.append(spec["eta"])
            opt_cls = CSTAdamW if any_amp_wd else CSTAdam
            cst_fused_kw = _cst_fused_kwargs(opt_cls, cst_param_groups)
            if any_amp_wd:
                opt_cst = CSTAdamW(
                    cst_param_groups,
                    model=model,
                    lr=cst_base_lrs[0],
                    betas=cst_betas,
                    amplitude_weight_decay=0.0,
                    movement_penalty=0.0,
                    transport_first=True,
                    transport_second=False,
                    orthonormal_frame=True,
                    field_lrs=None,
                    **cst_fused_kw,
                )
            else:
                opt_cst = CSTAdam(
                    cst_param_groups,
                    model=model,
                    lr=cst_base_lrs[0],
                    betas=cst_betas,
                    movement_penalty=0.0,
                    transport_first=True,
                    transport_second=False,
                    orthonormal_frame=True,
                    field_lrs=None,
                    **cst_fused_kw,
                )
            entries.append(("cst_all", opt_cst, cst_base_lrs))
            meta["cst_consolidated"] = True
            meta["cst_optimizer_count"] = 1
            meta["cst_fused"] = bool(cst_fused_kw.get("fused", False))
        else:
            any_cst_fused = False
            for spec in bucket_specs:
                eta = spec["eta"]
                lam = spec["lam"]
                amp_wd = spec["amp_wd"]
                field_lrs = spec["field_lrs"]
                params = spec["params"]
                if amp_wd > 0.0:
                    grp = [{"params": params, "lr": eta, "weight_decay": 0.0, "amplitude_weight_decay": amp_wd}]
                    cst_fused_kw = _cst_fused_kwargs(CSTAdamW, grp)
                    opt_cst = CSTAdamW(
                        grp,
                        model=model,
                        lr=eta,
                        betas=cst_betas,
                        amplitude_weight_decay=amp_wd,
                        movement_penalty=lam,
                        transport_first=True,
                        transport_second=False,
                        orthonormal_frame=bool(orthonormal_frame),
                        field_lrs=field_lrs,
                        **cst_fused_kw,
                    )
                else:
                    grp = [{"params": params, "lr": eta, "weight_decay": 0.0}]
                    cst_fused_kw = _cst_fused_kwargs(CSTAdam, grp)
                    opt_cst = CSTAdam(
                        grp,
                        model=model,
                        lr=eta,
                        betas=cst_betas,
                        movement_penalty=lam,
                        transport_first=True,
                        transport_second=False,
                        orthonormal_frame=bool(orthonormal_frame),
                        field_lrs=field_lrs,
                        **cst_fused_kw,
                    )
                any_cst_fused = any_cst_fused or bool(cst_fused_kw.get("fused", False))
                entries.append((spec["key"], opt_cst, [eta]))
            if bucket_specs:
                meta["cst_consolidated"] = False
                meta["cst_optimizer_count"] = len(bucket_specs)
                meta["cst_fused"] = any_cst_fused

        if cst_groups_meta:
            meta["cst_groups"] = cst_groups_meta
            meta["cst_tensors"] = sum(g["tensors"] for g in cst_groups_meta.values())
        return MultiOptimizer(entries), meta

    if lr_rule != "legacy_ffn":
        raise ValueError(f"unknown lr_rule {lr_rule!r}")

    ffn_atom_params: list[nn.Parameter] = []
    qk_atom_params: list[nn.Parameter] = []
    vo_atom_params: list[nn.Parameter] = []

    ffn_atom_ids: set[int] = set()
    qk_atom_ids: set[int] = set()
    vo_atom_ids: set[int] = set()
    for blk in model.blocks:
        for role in ("gate", "up", "down"):
            mod = getattr(blk, role, None)
            if mod is not None and hasattr(mod, "atoms") and hasattr(mod.atoms, "p"):
                ffn_atom_ids.add(id(mod.atoms.p))
        for role in ("q", "k"):
            mod = getattr(blk, role, None)
            if mod is not None and hasattr(mod, "atoms") and hasattr(mod.atoms, "p"):
                qk_atom_ids.add(id(mod.atoms.p))
        for role in ("v", "o"):
            mod = getattr(blk, role, None)
            if mod is not None and hasattr(mod, "atoms") and hasattr(mod.atoms, "p"):
                vo_atom_ids.add(id(mod.atoms.p))

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in ffn_atom_ids:
            ffn_atom_params.append(p)
        elif id(p) in qk_atom_ids:
            qk_atom_params.append(p)
        elif id(p) in vo_atom_ids:
            vo_atom_params.append(p)
        elif p.ndim >= 2 and "embed" not in name and "lm_head" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    ordinary_groups = []
    ordinary_base_lrs = []
    if decay_params:
        ordinary_groups.append({"params": decay_params, "lr": base_lr, "weight_decay": weight_decay})
        ordinary_base_lrs.append(base_lr)
    if nodecay_params:
        ordinary_groups.append({"params": nodecay_params, "lr": base_lr, "weight_decay": 0.0})
        ordinary_base_lrs.append(base_lr)
    if ordinary_groups:
        if ordinary_optimizer == "adamw":
            fused_kw = _adamw_fused_kwargs(ordinary_groups)
            opt_ord = torch.optim.AdamW(ordinary_groups, betas=betas, **fused_kw)
            meta["ordinary_fused"] = bool(fused_kw.get("fused", False))
        elif ordinary_optimizer == "adamw8bit":
            import bitsandbytes as bnb

            opt_ord = bnb.optim.AdamW8bit(ordinary_groups, betas=betas)
            meta["ordinary_fused"] = False
        else:
            raise ValueError(f"unknown ordinary_optimizer {ordinary_optimizer!r}")
        entries.append(("ordinary", opt_ord, ordinary_base_lrs))

    if ffn_atom_params:
        eta_ffn, pen_ffn = atom_hyperparams(cfg.d_model, cfg.ffn_mult, lr_scale=ffn_lr_scale)
        pen_ffn *= penalty_scale
        opt_ffn = CSTAdam(
            [{"params": ffn_atom_params, "lr": eta_ffn, "weight_decay": 0.0}],
            model=model,
            lr=eta_ffn,
            betas=cst_betas,
            movement_penalty=pen_ffn,
            transport_first=True,
            transport_second=False,
        )
        entries.append(("cst_ffn", opt_ffn, [eta_ffn]))
        meta["cst_ffn"] = {"eta": eta_ffn, "movement_penalty": pen_ffn, "tensors": len(ffn_atom_params), "beta2": cst_betas[1]}

    if qk_atom_params or vo_atom_params:
        if cfg.qk_mult == cfg.vo_mult:
            attn_atom_params = qk_atom_params + vo_atom_params
            eta_attn, pen_attn = atom_hyperparams(cfg.d_model, cfg.qk_mult, lr_scale=attn_lr_scale)
            pen_attn *= penalty_scale
            opt_attn = CSTAdam(
                [{"params": attn_atom_params, "lr": eta_attn, "weight_decay": 0.0}],
                model=model,
                lr=eta_attn,
                betas=cst_betas,
                movement_penalty=pen_attn,
                transport_first=True,
                transport_second=False,
            )
            entries.append(("cst_attn", opt_attn, [eta_attn]))
            meta["cst_attn"] = {"eta": eta_attn, "movement_penalty": pen_attn, "tensors": len(attn_atom_params), "beta2": cst_betas[1]}
        else:
            if qk_atom_params:
                eta_qk, pen_qk = atom_hyperparams(cfg.d_model, cfg.qk_mult, lr_scale=attn_lr_scale)
                pen_qk *= penalty_scale
                opt_qk = CSTAdam(
                    [{"params": qk_atom_params, "lr": eta_qk, "weight_decay": 0.0}],
                    model=model,
                    lr=eta_qk,
                    betas=cst_betas,
                    movement_penalty=pen_qk,
                    transport_first=True,
                    transport_second=False,
                )
                entries.append(("cst_qk", opt_qk, [eta_qk]))
                meta["cst_qk"] = {"eta": eta_qk, "movement_penalty": pen_qk, "tensors": len(qk_atom_params), "beta2": cst_betas[1]}
            if vo_atom_params:
                eta_vo, pen_vo = atom_hyperparams(cfg.d_model, cfg.vo_mult, lr_scale=attn_lr_scale)
                pen_vo *= penalty_scale
                opt_vo = CSTAdam(
                    [{"params": vo_atom_params, "lr": eta_vo, "weight_decay": 0.0}],
                    model=model,
                    lr=eta_vo,
                    betas=cst_betas,
                    movement_penalty=pen_vo,
                    transport_first=True,
                    transport_second=False,
                )
                entries.append(("cst_vo", opt_vo, [eta_vo]))
                meta["cst_vo"] = {"eta": eta_vo, "movement_penalty": pen_vo, "tensors": len(vo_atom_params), "beta2": cst_betas[1]}

    return MultiOptimizer(entries), meta

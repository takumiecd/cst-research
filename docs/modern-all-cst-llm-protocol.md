# Full-Scratch Modern All-CST Transformer Ladder (2B / 4B / 8B) Protocol

English (canonical) | [日本語](modern-all-cst-llm-protocol.ja.md)

This document defines the pre-registered architecture, training runner, and empirical scaling protocol for testing whether full-scratch modern subword language models with **All-CST** projections (Attention $Q,K,V,O$ and SwiGLU FFN `gate/up/down`) scale trainable backbone parameters linearly as $O(D)$ rather than quadratically as $O(D^2)$.

## Motivation and architecture

Previous audited studies (`fg26`, `fj26`, `fw26`, `px26`, `tf26`, `tp26`) validated fixed-$112D$ FFN transfer through $D=2048$ on a 3-layer WikiText-103 byte decoder. To test $O(D)$ vs $O(D^2)$ scaling in modern LLMs, `scripts/modern_cst_llm.py` implements a Llama/Qwen-class decoder-only Transformer:

- **Modern components**: Rotary Position Embeddings (`RoPE`, $\theta=500{,}000$), pre-norm `RMSNorm`, per-head `QK-Norm`, Grouped-Query Attention (`GQA`, causal SDPA), bias-free `SwiGLU` FFN (with optional `GELU` ablation), and tied GPT-2 BPE token embeddings (`vocab = 50,304`, padded to a multiple of 64).
- **All-CST parameterization**: Every linear projection inside every block ($Q, K, V, O, \text{gate}, \text{up}, \text{down}$) uses `torchcst.CSTLinear` with `kernels.split_fourier()` and the Blackwell/Ada `nufft_weight_packed` (`noretain`) spectral path (`--kernel-plan packed_bf16` or `packed_fp8` on `SM >= 8.9`).
- **Frozen width-invariant Atom LR law**: Atom counts stay linear in width (`qk_mult = vo_mult = 28`, `ffn_mult = 112`), using the frozen two-point transfer rule from `split-ffn-transfer-20261226`:
  - FFN (`m = 112`): $\eta_{\rm Atom} = 0.0079084$, $\lambda = K(D, 112)/\eta_{\rm Atom} \propto D^{-1/2}$.
  - Attention (`m = 28`): $\eta_{\rm Atom} = 0.0235450$, $\lambda = K(D, 28)/\eta_{\rm Atom} \propto D^{-1/2}$.
  - Non-CST parameters (embeddings, LM head, RMSNorms, and Dense-arm matrices) use decoupled `AdamW` with cosine decay and linear warmup.
  - Output projections ($O$, `down`) receive depth-scaled initial amplitudes ($1/\sqrt{2L}$).

## Model ladder presets (`scripts/modern_cst_llm.py`)

| Preset | $D$ | $d_{\rm ff}$ | $L$ | Heads ($H / H_{\rm kv}$) | Dense backbone | All-CST backbone (`d`) | Backbone ratio (`d`) | All-CST backbone (`d_kv`) | Backbone ratio (`d_kv`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `pilot512` | 512 | 1,536 | 8 | 8 / 8 | `27.3M` | `9.2M` | `2.97×` | `9.2M` | `2.97×` |
| `pilot1024` | 1,024 | 3,072 | 12 | 16 / 8 | `151.0M` | `27.5M` | `5.49×` | `25.8M` | `5.85×` |
| `ladder2b` | 2,048 | 6,144 | 28 | 16 / 8 | `1.41B` | `128.5M` | **`10.97×`** | `120.4M` | **`11.70×`** |
| `ladder4b` | 3,072 | 8,192 | 32 | 24 / 8 | `3.22B` | `220.2M` | **`14.63×`** | `201.9M` | **`15.96×`** |
| `flagship8b` | 4,096 | 12,288 | 32 | 32 / 8 | `6.17B` | `293.6M` | **`21.03×`** | `266.1M` | **`23.20×`** |

Tied GPT-2 embeddings (`50,304 × D`) add `103.0M` (`ladder2b`), `154.5M` (`ladder4b`), and `206.0M` (`flagship8b`) dense scalars identically to both arms.

## Staged execution plan

1. **Dataset preparation (`scripts/prepare_fineweb_edu.py`)**:
   - Stream `HuggingFaceFW/fineweb-edu` (`sample-10BT`), tokenize with `tiktoken` `gpt2` (`uint16`), write a strictly document-disjoint `val_000000.bin` (`10M` tokens) plus `train_*.bin` (`100M` tokens/shard) and SHA256 `manifest.json`.
   - Every paired Dense vs All-CST run consumes the exact same token stream (`ShardStream`) and evaluates on the exact same held-out validation windows.
2. **Phase 1 — Pilot (`pilot512` & `pilot1024`, `100M–300M` tokens)**:
   - Compare `dense` (BF16) vs `all` (`noretain` BF16-IO) vs `all` (`noretain` FP8 `E4M3`), plus `SwiGLU` vs `GELU` and `kv_atom_rule=d` vs `d_kv`.
   - Gate before scaling: verify FP8 spectral GEMM matches BF16-IO training/val CE without divergence and confirms healthy Atom amplitude/gradient dynamics under RoPE + QK-Norm + SwiGLU.
3. **Phase 2 — $O(D)$ vs $O(D^2)$ Scaling Ladder (`ladder2b`, `ladder4b`, `flagship8b`)**:
   - Train matched `dense` vs `all` (FP8 `noretain`, full FP32 `CSTAdam`) pairs on identical FineWeb-Edu token budgets on an idle RTX PRO 6000 (`96 GB`, `SM120a`).
   - Primary readout: held-out validation CE / perplexity versus trainable backbone parameters across `2B → 4B → 8B` (`11× → 15× → 21–23×` backbone compression).
4. **Phase 3 — Flagship 8B Full-Scratch Continuation**:
   - Resume the `flagship8b` All-CST checkpoint (`--resume latest.pt`, verified bit-exact resume in `tests/test_modern_cst_llm.py`) to extended token horizons for open-weights release and `cst-paper` v1.0.

## Reproduction and tests

```bash
# Stdlib-only repository CI (no torch required)
python -m unittest discover -s tests
python -m cst_research validate --json

# Runner & checkpoint-resume CPU tests (requires torch + torchcst)
PYTHONPATH="$PWD:$TORCHCST_ROOT/src" python -m unittest tests/test_modern_cst_llm.py -v
```

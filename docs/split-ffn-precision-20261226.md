# FFN training with three matrix multiplication precisions

English (canonical) | [日本語](split-ffn-precision-20261226.ja.md)

Width and precision pairs that met both mean validation criteria were **512 / TF32, 512 / BF16, 1024 / TF32, 1024 / BF16**. The two criteria answer different questions, so all differences are shown below.

We trained four fresh models for each width and seed, following the [112D rule](split-ffn-fast-20261226.md). All 24 used the same 7,680-update recipe and WikiText-103 raw training order per seed (846007–846009). The four runs are full Dense with FP32 Adam and CST with FP32, TF32 or BF16 GEMMs in only the six FFN projections. The rest of the decoder stays FP32. Within CST we matched the initial Atom tables by hash. Non-FFN weights match across all four runs. Full Dense retains the original fourfold expansion.

The NUFFT grid and adjoint operate in FP32. BF16 rounds the final spatial weight and GEMM operands to BF16. Output, gradients and optimizer states remain FP32. We did not enable general autocast or global TF32. The internal plans explicitly choose the GEMM arithmetic. Each model uses zero weight decay. CSTAdam transports the first moment only and keeps the movement penalty.

## Validation and speed

| D | CST | Reference | Margin | Prefix | Tail | Mean pass | Seeds | Ref / CST time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | FP32 | DENSE | 0.02 | +0.01939 | +0.01798 | 1 | 1/3 | 0.740× |
| 512 | TF32 | DENSE | 0.02 | +0.01574 | +0.01701 | 1 | 1/3 | 1.022× |
| 512 | BF16 | DENSE | 0.02 | +0.01535 | +0.01671 | 1 | 2/3 | 1.074× |
| 512 | TF32 | FP32 | 0.005 | -0.00365 | -0.00097 | 1 | 3/3 | 1.373× |
| 512 | BF16 | FP32 | 0.005 | -0.00404 | -0.00127 | 1 | 3/3 | 1.437× |
| 1024 | FP32 | DENSE | 0.02 | +0.01688 | +0.01803 | 1 | 2/3 | 0.763× |
| 1024 | TF32 | DENSE | 0.02 | +0.01768 | +0.01686 | 1 | 2/3 | 1.029× |
| 1024 | BF16 | DENSE | 0.02 | +0.01820 | +0.01861 | 1 | 1/3 | 1.087× |
| 1024 | TF32 | FP32 | 0.005 | +0.00080 | -0.00117 | 1 | 2/3 | 1.347× |
| 1024 | BF16 | FP32 | 0.005 | +0.00131 | +0.00057 | 1 | 3/3 | 1.427× |

The prefix and tail columns subtract the paired reference from the candidate, in nats per predicted byte. These nonoverlapping validation segments have 131,072 and 1,015,808 predictions. A pass requires both three-seed means to lie at or below the margin for that reference. The time ratios are medians across the paired model update times, so a value above one indicates faster CST. We used no prior fits or test set. Three seeds and repeated validation support only a limited comparison.

[24 trainings](split-ffn-precision-20261226-measures.csv) · [Paired measurements](split-ffn-precision-20261226-pairs.csv) · [Ten comparisons](split-ffn-precision-20261226-summary.csv)

| D | Precision | Median ms | Median setup s | Max allocated MiB | Max reserved MiB |
| --- | --- | --- | --- | --- | --- |
| 512 | dense | 5.962 | 0.640 | 317.3 | 390.0 |
| 512 | fp32 | 7.999 | 1.054 | 335.5 | 394.0 |
| 512 | tf32 | 5.832 | 0.918 | 335.5 | 394.0 |
| 512 | bf16 | 5.568 | 0.948 | 323.0 | 410.0 |
| 1024 | dense | 20.689 | 1.123 | 880.9 | 1066.0 |
| 1024 | fp32 | 26.946 | 1.774 | 795.0 | 938.0 |
| 1024 | tf32 | 20.007 | 1.410 | 795.0 | 938.0 |
| 1024 | bf16 | 19.078 | 1.322 | 748.5 | 898.0 |

Across fits, setup took 0.62–3.03 s and updates took 5.512–27.219 ms. Allocator peaks spanned 317.3–880.9 MiB allocated and 390.0–1066.0 MiB reserved. Step timing synchronizes the interval from batch sampling through the optimizer update after 10 warmup steps. It excludes validation. Peaks include setup and in-training evaluation and are measured before checkpoint reload.

For an independent four-update check at all eight shapes and settings, the largest absolute validation CE and accuracy differences in three reloads were 4.77e-07 and 2.29e-05. These short runs are excluded from all comparisons.

## Verification and reproduction

Job `px26` used explicit precision plans for retained NUFFT weights at torchcst `d3a36fd5899214cae829ba0fc4308166f5f8414d` with global TF32 disabled. The [registration](../src/cst_research/studies/split-ffn-precision-20261226.json) records the data, runtime and analysis hashes. The host was an RTX 6000 Ada Generation, 49,140 MiB, driver 570.86.15, SM 8.9, PyTorch 2.9.1+cu128 and Triton 3.5.1.

| Archive | SHA256 |
| --- | --- |
| Launch | `1013acbcc3ef97eac94df5b336beac1bad5d715f051470c158344f9b45e1dc17` |
| Metadata | `72cdc54ed37b5cc07ea025da6aa8cddd8bbe2c94484ecdc4afbcf19694ba8ee1` |

From the research repository root with the evidence directory mounted, check the inputs and rebuild the comparisons. The registration records the exact entrypoint and order for a new run.

```bash
export RESEARCH="$PWD" PYTHONPATH="$PWD/src:$PWD"
cd "$CST_RESEARCH_EVIDENCE_ROOT/split-screen-20261225/ada/scale/ffn-precision-20261226"
shasum -a 256 -c freeze.sha256
python verify.py 72cdc54ed37b5cc07ea025da6aa8cddd8bbe2c94484ecdc4afbcf19694ba8ee1 --out "$RESEARCH/docs"
```

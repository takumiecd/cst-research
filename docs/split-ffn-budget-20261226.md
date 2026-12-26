# FFN Atom counts across widths — stopped after 21 of 45 fits

English (canonical) | [日本語](split-ffn-budget-20261226.ja.md)

**STOPPED.** Job `fb26` completed and verified fits `000` through `020`. Fits `021` through `044` never started. No condition has all three training seeds, so the planned comparison of means, Atom thresholds and scaling exponent remains unresolved.

| Width | Dense replays | 4,096 | 28D | 56D | 112D | Verified / planned |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2 | 2 | 2 | 2 | 2 | 10 / 15 |
| 512 | 2 | 1 | 2 | 1 | 1 | 7 / 15 |
| 1024 | 2 | 2 | 0 | 0 | 0 | 4 / 15 |

The [21 measurements](split-ffn-budget-20261226-partial-measures.csv) include six Dense replays and 15 CST fits. The [15 per-seed differences](split-ffn-budget-20261226-partial-gaps.csv) use the [historical Dense control](split-4096-20261226-reference.csv) at matching width, seed, ordinary learning rate and batch order. Each Dense replay reproduced all five recorded cross-entropies exactly. Replays provide timing controls and add no independent seeds.

## Why the study stopped

On 2026-12-26, training began at 06:57:24 UTC. At 08:16:11 UTC, the owner prioritized speeding up large-Atom training. The launcher paused while fit `020` finished. The partial archive was retrieved and verified before launcher termination was confirmed at 08:42:42 UTC. The shell's `EXIT` trap wrote `0` on `SIGTERM`. This marker falls outside the archive. The 109 verified files comprise four job records and five metadata files per completed fit. All 21 checkpoints remained at their original locations.

The independent `split-ffn-fast-20261226` study (`fg26`) plans to retrain all 45 configurations from initialization using a retained FP32 NUFFT weight. Keep the two studies separate. No `fg26` results enter these tables.

## Frozen comparison

The [registration](../src/cst_research/studies/split-ffn-budget-20261226.json) preserves the original 45-fit protocol. Each WikiText-103 byte decoder ran for 7,680 updates with batches of 24 sequences of length 64. The CST arm replaced the six FFN projections using explicit FP32 spectral weights, the registered Atom learning rate and movement penalty, first-moment transport and zero weight decay. Seeds were 846007, 846008 and 846009. Validation reused a prefix of 131,072 targets and a disjoint tail of 1,015,808 targets. No test split was used.

The frozen rule requires the three-seed **mean** CST minus Dense cross-entropy to be at most +0.02 nats per byte on **each** segment. The CSV `pass` field checks both differences for a single training seed. No complete-panel thresholds or exponent estimates are reported.

## Verification

The job used torchcst `f3cac41d50d5336900792eda7d6dc58d57a840c7` on an NVIDIA RTX 6000 Ada Generation, driver 570.86.15, PyTorch 2.9.1+cu128, CUDA 12.8 and Triton 3.5.1. TF32 was disabled. Each measurement records setup seconds, synchronized milliseconds per step from sampling through update after ten warmup steps, and peak allocated and reserved MiB. Step time excludes validation. Peaks include setup and in-training validation through the final evaluation before checkpoint reload.

The registry's `execution` section records SHA256 digests for the frozen protocol, launch archive, partial metadata archive and both CSV files. Run the table checks from the research repository root. The second block requires the original evidence directory with its input arrays.

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -p test_split_ffn_budget.py
PYTHONPATH=src:. python -m cst_research validate --json
```

```bash
export PYTHONPATH="$PWD/src:$PWD"
cd "$CST_RESEARCH_EVIDENCE_ROOT/split-screen-20261225/ada/scale/ffn-budget-20261226"
shasum -a 256 -c partial.sha256
python partial.py fb26 b8f4c59a6398b73d919cca984b47a33820d403a8f7012ac7f99adc252c6f731d
```

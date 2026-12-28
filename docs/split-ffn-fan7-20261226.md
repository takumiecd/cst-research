# Seven Atoms per FFN output at a fixed budget

English (canonical) | [日本語](split-ffn-fan7-20261226.ja.md)

**Neither allocation won on both validation slices in the three-seed mean.** Seven Atoms per output led on both slices in two seeds. Its larger loss on the remaining seed reversed the mean on the longer slice. Both allocations exceeded the +0.02 gap to Dense.

## Allocation and initialization

We tested the [initial amplitude hypothesis](split-ffn-start-scale-20261226.md) at D = 256. For a balanced projection with b outputs and A Atoms, the initial magnitude is √(b/(3A)). The FFN maps 256 → 1,024 → 256. Setting A = 7b gives 1/√21 on both sides. We chose equal counts per matrix as the matched control.

| Allocation | Atoms up / down | Mean per output | Initial magnitudes |
|---|---:|---:|---:|
| 28D / 7D (fan7) | 7,168 / 1,792 | 7 / 7 | 0.21822 / 0.21822 |
| 17.5D / 17.5D (equal) | 4,480 / 4,480 | 4.375 / 17.5 | 0.27603 / 0.13801 |

Each block has 8,960 Atoms. With three blocks and five scalars per Atom, both FFNs use 134,400 trainable scalars across six projections (8.54% of Dense). Each model has 1,071,872 parameters (42.70% of Dense). These are initialization counts. Centers and phases can move.

## Validation after 7,680 updates

Each pair reports CE in nats per predicted byte on the prefix (131,072 targets) / remaining slice (1,015,808 disjoint targets). Lower is better. Differences use unrounded [measurements](split-ffn-fan7-20261226-measures.csv). The last two rows give mean gaps to the matched [Dense reference](split-ffn-count-20261226.md) and a descriptive target-weighted average across the two slices.

| Seed | 28D / 7D | 17.5D / 17.5D | fan7 − equal |
|---|---:|---:|---:|
| 846007 | 1.520409 / 1.509235 | 1.517905 / 1.506327 | +0.002504 / +0.002908 |
| 846008 | 1.520826 / 1.506148 | 1.522463 / 1.507830 | −0.001637 / −0.001681 |
| 846009 | 1.518503 / 1.511340 | 1.522694 / 1.511431 | −0.004191 / −0.000091 |
| Mean | 1.519913 / 1.508908 | 1.521021 / 1.508529 | −0.001108 / +0.000379 |
| Gap to Dense | +0.064946 / +0.062556 | +0.066054 / +0.062178 | — |
| Weighted CE | 1.510166 | 1.509957 | +0.000209 |

Mean prefix differences at steps 1,920, 3,840, 5,760 and 7,680 were −0.00884, −0.00919, −0.00327 and −0.00111. The early lead narrowed. On the second slice fan7 had lower seed-averaged CE in 15 of 31 consecutive segments of 32,768 targets. Segments are correlated. These data support no general preference or statistical equivalence.

In an exploratory comparison with the earlier count26 runs, moving from 7D / 7D to 28D / 7D reduced mean CE by 0.01522 / 0.01777. Moving from there to 28D / 28D reduced it by another 0.01241 / 0.00888. Each step added 5,376 Atoms per block to one side. Every seed improved on both slices at both steps. Count and amplitude changed together. These comparisons depend on the order of additions and do not identify an optimal ratio or scaling exponent.

## Which side contributed to the first update?

After launch we [replayed](../scripts/split_ffn_fan7_probe.py) the first training batch on CPU. We held other parameters fixed and applied just the expansion, just the contraction, or both parts of the same joint FFN proposal. Gains are CE reductions on the next disjoint training batch relative to the same initial model. The two effects need not add. [Per-seed records](split-ffn-fan7-20261226-initial.csv) also include the change in branch output at fixed inputs.

| Allocation | Initial RMS | Change RMS | Up gain | Down gain | Joint gain |
|---|---:|---:|---:|---:|---:|
| 28D / 7D | 0.19797 | 0.05042 | 0.20469 | 0.13297 | 0.33413 |
| 17.5D / 17.5D | 0.19836 | 0.05986 | 0.14743 | 0.27327 | 0.41491 |

All three seeds agreed on each first-step ranking. With similar initial output RMS, fan7 gained more from expansion and less from contraction. The larger joint gain for equal counts failed to predict a consistent validation winner after training.

## Protocol and reproduction

Job `fan7pair` ran six independent fits in pairs on one RTX 6000 Ada (48 GB, SM 8.9, driver 570.86.15) with Python 3.13.11, PyTorch 2.9.1+cu128, Triton 3.5.1, eager FP32 and TF32 off. We reversed the order for the middle seed. WikiText-103 raw v1 supplied 24 × 64 byte targets per update, 11,796,480 per fit. Validation informed earlier choices. We used no test data.

The [registry](../src/cst_research/studies/split-ffn-fan7-20261226.json) records the pinned torchcst commit, source, data and result digests, evidence location and comparison rule. Only FFN counts changed. We kept CSTAdam with Atom rate 0.016, movement penalty 1/64 and first-moment transport only. Other parameters used Adam at 0.001. We checked matching batch orders and common initial parameters within the GPU host against count26, verified the six Atom tables and optimizer histories, and reproduced each prefix CE exactly after checkpoint reload. A temporary Hub timeout interrupted monitoring. The job completed once with exit code zero.

Mean synchronized step time was 4.724 ms for fan7 and 4.846 ms for equal. This includes sampling through the optimizer and excludes setup (0.772–0.843 s including initial validation), the first ten updates and validation. Timings varied across pairs. CUDA allocated peaks were 141.10 / 147.01 MiB and reserved peaks were 172 MiB for both, through in-training evaluation before reload.

Use the [pinned runtime and data](split-width-ada-20261226.md) with `train.npy`, `validation.npy` and `tail.npy` in `data/`. Use fresh output paths. The smoke run performs three CPU updates. Normal training requires the recorded GPU environment.

```bash
python -m scripts.split_ffn_fan7
python -m scripts.split_ffn_fan7 --index 0 --smoke --out evidence/smoke
for i in 0 1 2 3 4 5
do
  python -m scripts.split_ffn_fan7 --index "$i" --out evidence/fan7pair/runs || exit 1
done
python -m scripts.split_ffn_fan7_probe --output evidence/initial.csv
python -m unittest scripts.test_split_ffn_fan7 -v
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
```

Both CPU smoke runs and 15 model checks passed. The registry validated. Standard library tests passed (239, 79 skipped), as did the suite with the legacy pinned `ffn` runtime (259, 61 skipped). With the training runtime the full historical suite reproduced the same 23 errors as before at `CSTLinear(backend=...)`.

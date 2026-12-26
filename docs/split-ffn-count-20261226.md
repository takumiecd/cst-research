# Split Fourier FFN Atom count and the gap to Dense

English (canonical) | [日本語](split-ffn-count-20261226.ja.md)

**At width 256 the mean loss gap shrank at every doubling.** With the optimizer held fixed, 56D closed 60.5% of the 7D gap on the prefix and 61.9% on the other slice. The 56D gap remained above +0.02 on both slices. Moving from 28D to 56D gave the largest absolute improvement per doubling, at the highest step cost.

## Main comparison

Each cell with a pair gives the mean for the validation prefix / second slice. A positive gap means CST had higher CE in nats per predicted byte. The range covers the three individual prefix gaps. The last column counts seeds within +0.02 of Dense on both slices.

| Count | Atoms per matrix | Final CE | Gap to Dense | Prefix range | Within margin |
|---|---:|---:|---:|---:|---:|
| Dense | — | 1.45497 / 1.44635 | 0 / 0 | — | — |
| 7D | 1792 | 1.53513 / 1.52668 | +0.08016 / +0.08033 | +0.07451 … +0.08637 | 0/3 |
| 14D | 3584 | 1.52137 / 1.51250 | +0.06641 / +0.06615 | +0.04794 … +0.08367 | 0/3 |
| 28D | 7168 | 1.50750 / 1.50003 | +0.05253 / +0.05368 | +0.04844 … +0.05831 | 0/3 |
| 56D | 14336 | 1.48663 / 1.47695 | +0.03167 / +0.03059 | +0.02776 … +0.03392 | 0/3 |

The three doublings reduced mean prefix CE by 0.01376, 0.01388 and 0.02087. For the middle doubling one seed (846007) got slightly worse on the prefix, by 0.00050. The other eight paired changes improved both slices. As an additional consistency check, we divided the second slice into 31 consecutive segments of 32,768 targets each. At each doubling the average across seeds improved on all 31 segments. Dense still led 56D in every segment on this measure. Adjacent segments and the two validation slices are dependent observations.

### Gap during training

| Count | 1,920 | 3,840 | 5,760 | 7,680 |
|---|---:|---:|---:|---:|
| 7D | +0.10493 | +0.09456 | +0.08943 | +0.08016 |
| 14D | +0.08167 | +0.07548 | +0.07263 | +0.06641 |
| 28D | +0.06887 | +0.05886 | +0.05413 | +0.05253 |
| 56D | +0.05522 | +0.04116 | +0.03920 | +0.03167 |

These are prefix gaps at matching update counts. At 56D the gap was still decreasing at the final observation. This comparison does not determine the outcome of a longer run.

### Parameter and update costs

The percentages express trainable scalars retained relative to the same part of Dense. The last three columns give mean complete update time, its ratio to the Dense mean and the mean CUDA allocator peak including setup and in-training validation.

| Count | FFN scalars | FFN share | Model scalars | Model share | ms | Time ratio | Allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1572864 | 100.00% | 2510336 | 100.00% | 1.734 | 1.00× | 147.37 |
| 7D | 53760 | 3.42% | 991232 | 39.49% | 3.171 | 1.83× | 136.24 |
| 14D | 107520 | 6.84% | 1044992 | 41.63% | 4.318 | 2.49× | 146.50 |
| 28D | 215040 | 13.67% | 1152512 | 45.91% | 6.825 | 3.94× | 148.54 |
| 56D | 430080 | 27.34% | 1367552 | 54.48% | 11.674 | 6.73× | 152.62 |

With 56D the FFN parameters fell to 27.34% of Dense. The whole model retained 54.48% because 937,472 scalars are shared by every architecture. Measured peak allocation at 56D exceeded Dense. All four CST settings took longer per complete update in this implementation.

## Sensitivity to optimizer settings

Mean paired CE gaps on the prefix / second slice, holding the other settings fixed.

| Count | Reference | λ = 1/16 | Atom rate 0.004 |
|---|---:|---:|---:|
| 7D | +0.08016 / +0.08033 | +0.09320 / +0.08809 | +0.09079 / +0.08863 |
| 14D | +0.06641 / +0.06615 | +0.07577 / +0.07400 | +0.08198 / +0.08198 |
| 28D | +0.05253 / +0.05368 | +0.05904 / +0.05854 | +0.06558 / +0.06211 |
| 56D | +0.03167 / +0.03059 | +0.03784 / +0.03594 | +0.04663 / +0.04625 |

At each count the reference had the lowest mean CE on both slices. At 56D the stronger penalty increased CE by 0.00617 / 0.00535 and the smaller rate increased it by 0.01497 / 0.01566. Both changes hurt all three seeds there. There were exceptions at smaller counts. The stronger penalty improved both scores at 14D for seed 846009 and the secondary score at 28D for seed 846007.

The mean gap fell with each doubling under all three settings. None of the 12 settings met the +0.02 criterion. These results give a curve at a single width. Estimating the exponent α in A ∝ D^α requires finding comparable count thresholds at multiple widths. The present observations give no passing count at D = 256 and do not establish a minimum.

## Conditions

This follow-up to the [learning-rate and penalty study](split-ffn-lambda-20261226.md) keeps the width at D = 256. A multiple m means **mD Atoms in each matrix**. Each of the three pre-LN blocks has two bias-free FFN matrices (256 → 1,024 → 256 with GELU). Only these six matrices use Split Fourier. The embedding, attention, normalization and readout stay dense. All parameters learn. Dense uses the same model with its original FFNs.

We use the same WikiText-103 raw v1 training bytes, 24 contexts of 64 predictions per update, 7,680 updates, and seeds 846007, 846008 and 846009. Within each seed the batch order and ordinary initial parameters match. We measure final cross entropy in nats per predicted byte on a prefix of 131,072 validation predictions and a disjoint slice of 1,015,808. The different slices use the same models and corpus. We did not use the test split.

- **Main comparison.** Rerun Dense and all four counts for all seeds. Ordinary Adam uses 0.001. For CST use the previous best standard 7D setting, Atom learning rate 0.016 and movement penalty λ = 1/64. Hold balanced initialization, first-moment transport on, second-moment transport off, the objective and training budget fixed. We use public CSTAdam and the original internal AUTO FP32 selector.
- **Two controls.** At each count, change only λ to 1/16 or only the Atom learning rate to 0.004. The larger counts add 18 fits. The corresponding six 7D controls were already measured under the same conditions and are reused from the parent. 33 fresh fits and 6 prior controls give 39 rows. The controls examine sensitivity to those settings. They do not optimize every count separately.
- **Screening criterion.** Subtract the paired Dense CE and average over seeds. Require a gap of at most +0.02 on both slices. Also count individual seeds satisfying both bounds. The criterion and comparisons were fixed before the run. The earlier 7D tuning used these validation data. This analysis is exploratory, with three seeds and no formal equivalence test.

## Initial scale and motion

For an FFN matrix with output width b and A = mD Atoms the initial amplitude magnitude is √(b/(3A)). The balanced grid starts at distinct cells. The initial squared Frobenius norm is b/3 up to numerical precision. This sets the scale of the initial weights. The first Adam proposal for position coordinates also depends on amplitude through the local metric. At these initial phases its diagonal entry is the amplitude squared, so doubling A halves that entry at the same λ. Both the raw gradients and the number of contributing Atoms change too.

A separate CPU measurement added after launch updated only the FFN parameters on the first training batch. We fixed the input to each FFN and measured the RMS of the resulting output difference, then measured the CE reduction on the next disjoint training batch. We also materialized the expansion and contraction matrices before and after the step and computed ‖ΔW‖_F / ‖W₀‖_F. Each diagnostic averages across blocks, then across seeds. No training decision depends on this diagnostic.

We checked the initial grid in all six matrices for all seeds and counts. The hidden layer has 4D units, so each unit initially receives m/4 Atoms on average in the expansion and contributes m/4 on average in the contraction. For each projection at 7D, 256 of the 1,024 hidden units have one Atom and 768 have two. At 14D the counts are three or four. At 28D and 56D each unit has exactly seven and fourteen, respectively. These are the assigned cells at initialization. Split Fourier positions and phases can subsequently move away from this grid.

The main settings give the following three-seed means. The first two numeric columns measure the residual branch output at startup and the change at fixed input. The next column is the CE gain on a different training batch. The last two are relative matrix displacements.

| Count | Initial RMS | Change RMS | Next batch gain | Expansion | Contraction |
|---|---:|---:|---:|---:|---:|
| 7D | 0.19900 | 0.03327 | 0.21801 | 0.03261 | 0.05932 |
| 14D | 0.19848 | 0.05123 | 0.35262 | 0.03989 | 0.07962 |
| 28D | 0.19871 | 0.08453 | 0.58869 | 0.05090 | 0.10967 |
| 56D | 0.19663 | 0.14474 | 0.95400 | 0.06769 | 0.15277 |

From 7D to 56D, initial output RMS stayed close to 0.20 while the first output change grew by a factor of 4.35. Increasing the count thus changed both capacity and the update realized in the FFN. The paired main comparison measures their combined effect.

An exploratory comparison tests whether a larger first output change is necessary for the observed improvement. We compared 7D at rate 0.016 with 28D at rate 0.004, both at λ = 1/64. Mean initial change fell from 0.03327 to 0.02382, and the next-batch gain fell from 0.21801 to 0.17188. Yet at 7,680 steps the larger count had lower CE by 0.01459 / 0.01821. All three seeds showed both reversals. A larger first change alone is therefore an unreliable way to rank these fits. Both rate and count changed, so the comparison cannot isolate capacity or later motion.

## Evidence and reproduction

The [registration](../src/cst_research/studies/split-ffn-count-20261226.json) records the pinned source, schedule, launcher identities, evidence location and table digest. The [per-fit measurements](split-ffn-count-20261226-measures.csv) identify the original job and trial. A zero count denotes Dense. The `delta_` columns subtract the corresponding Dense score. All intermediate scores use the prefix. The CPU-only diagnostic columns are empty for Dense.

Use the pinned runtime from the [width study](split-width-ada-20261226.md) on the Python path, with the prepared `train.npy`, `validation.npy` and `tail.npy` in one directory. The [training entrypoint](../scripts/split_ffn_count.py) lists 33 rows in launch order. Index 4 is the 56D main fit for the first seed. Use a new directory per execution. The smoke option performs three CPU steps, stores its state and omits tail scoring. Normal execution requires the measured GPU environment. The [diagnostic](../scripts/split_ffn_count_probe.py) needs only the training bytes.

```bash
python -m scripts.split_ffn_count
python -m scripts.split_ffn_count --index 4 --smoke --out evidence/smoke
python -m scripts.split_ffn_count --index 4 --data data --out evidence/count26
python -m scripts.split_ffn_count_probe --output evidence/first.csv
python -m unittest scripts.test_split_ffn_count
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
```

### Execution and checks

All 33 new fits in `count26` finished on a single RTX 6000 Ada 48 GB (SM 8.9, driver 570.86.15). We used Python 3.13.11, PyTorch 2.9.1+cu128, Triton 3.5.1, eager FP32 and disabled TF32. Synchronized timing windows include batch selection, clearing gradients, forward, backward and the optimizer. They exclude setup, the first 10 updates and validation. Setup including initial validation took 0.510–0.839 s. CUDA allocator peaks including setup and in-training validation, before reload, ranged from 136.24–152.62 MiB allocated and 170–180 MiB reserved.

We checked data and source hashes, sampling order, model and optimizer states, full update counts and the two validation slices. All new prefix CEs reproduced exactly after checkpoint reload. Across all seeds both Dense and 7D at the reference setting reproduced the previous validation history and secondary scores exactly. Seven CPU smoke runs covered all main cases and both controls. CPU tests also checked the initial grid, common parameters, the first 56D update against its diagonal formula and the sampling order.

The 13 model and optimizer checks passed with the training runtime. The registry validated. The standard library suite passed with 79 skips out of 229 and the older pinned `ffn` dependency passed with 61 skips out of 249. Running the full historical suite against the training runtime still raises 23 errors in calls using `CSTLinear(backend=...)`. These are the same test names and unsupported keyword as before this study.

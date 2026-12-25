# Split Fourier width study results

English (canonical) | [日本語](split-width-ada-20261226-results.ja.md)

The [protocol](split-width-ada-20261226.md) compares the final cross-entropy of CST to Dense at the same width, seed and learning rate. The gap is CST minus Dense in nats per byte, with smaller values preferred. We verified all 106 adjusted trials and replayed the final weights on a second, disjoint portion of the same validation split.

## Paired 7D results

The range and pass count refer to individual training seeds on the original prefix. The model column is the percentage of total Dense trainable parameters retained. Time is the mean ratio of complete-step times.

| Width, sites | Seeds | Prefix Δ | Tail Δ | Prefix range | ≤ 0.02 | Model | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 Q/K | 3 | +0.0132 | +0.0095 | +0.0091 … +0.0189 | 3/3 | 89.3% | 1.94× |
| 128 V/O | 3 | -0.0009 | -0.0025 | -0.0048 … +0.0055 | 3/3 | 89.3% | 1.93× |
| 128 FFN | 3 | +0.1638 | +0.1578 | +0.1565 … +0.1689 | 0/3 | 44.9% | 1.94× |
| 256 Q/K | 3 | +0.0200 | +0.0209 | +0.0164 … +0.0271 | 2/3 | 86.5% | 1.82× |
| 256 V/O | 3 | +0.0358 | +0.0330 | +0.0196 … +0.0462 | 1/3 | 86.5% | 1.81× |
| 256 FFN | 3 | +0.1495 | +0.1466 | +0.1416 … +0.1546 | 0/3 | 39.5% | 1.85× |
| 512 Q/K | 3 | +0.0118 | +0.0118 | +0.0041 … +0.0202 | 2/3 | 85.0% | 1.38× |
| 512 V/O | 3 | +0.0592 | +0.0595 | +0.0536 … +0.0687 | 0/3 | 85.0% | 1.39× |
| 512 FFN | 3 | +0.1103 | +0.1080 | +0.1053 … +0.1133 | 0/3 | 36.5% | 2.52× |
| 1024 Q/K | 3 | +0.0075 | +0.0098 | -0.0016 … +0.0174 | 3/3 | 84.2% | 1.92× |
| 1024 V/O | 3 | +0.0743 | +0.0739 | +0.0685 … +0.0844 | 0/3 | 84.2% | 1.93× |
| 1024 FFN | 1 | +0.0983 | +0.0965 | — | 0/1 | 34.9% | 4.31× |

At D = 1024 all three Q/K trials were within 0.02 on the prefix and two of the three met the same margin on the second slice. The V/O gap exceeded 0.05 on all six trials at widths 512 and 1024. At width 1024 only one FFN seed was run. The three seeds share validation examples and give limited precision.

## What the six Atom budgets imply

Use the [72 paired gaps](split-width-ada-20261226-grid.csv) as `GRID` for the analysis commands in the protocol. These measurements use seed 846007. At 15.625% retained within the replaced projections, the comparison goes from 4D at width 128 to 32D at width 1024. The prefix gap moved from +0.0212 to −0.0028 for Q/K and from +0.0083 to +0.0757 for V/O. Thus the smaller retained fraction at fixed 7D cannot by itself account for the V/O gap. The rate and the number of tokens per parameter also change with width.

At margin 0.02 a common power law cannot satisfy all four prefix intervals for either Q/K or V/O. For V/O, widths 128 and 256 imply α < 2.8074 while 256 and 512 imply α > 3.1926. The 256×7D cell is only 0.000414 below the cutoff. At the same 1,024 Atoms, Q/K fails at width 256 and passes at width 512. No FFN budget reached 0.05 on the prefix. These one-seed boundaries are sensitive to noise and the optimizer.

## Sensitivity near the decision boundary

After observing the gaps, we kept cells with gaps at most 0.015 on both slices or above 0.025 on both. The buffer of 0.005 is a sensitivity check. It has no associated confidence level. Counts refer to fitted models.

| Sites | Pass | Fail | Unknown |
|---|---:|---:|---:|
| Q/K | 17 | 2 | 5 |
| V/O | 5 | 12 | 7 |
| FFN | 0 | 24 | 0 |

For Q/K, 512 Atoms at width 256 failed while 2,048 at width 1024 passed. A fourfold increase in width would therefore require less than a fourfold increase in the minimum budget, implying α < 1 under the exact power law. For V/O, 512 Atoms at width 128 passed while 16,384 at width 512 failed. The same width ratio would require more than 32 times as many Atoms, implying α > 2.5. Neither group fits D log D under this rule. FFN has no passes and cannot bound α. These conclusions apply only to the retained observations from one training seed under a monotone threshold assumption.

## Predicting an omitted width

Mean absolute errors on the four width holdouts. Tail errors use unchanged prefix predictions. All 24 cells per row have the same weight. The last column is the number of predictions clamped to a training endpoint for D, D log D, D^1.5 and D² respectively.

| Sites, slice | D | D log D | D^1.5 | D² | Clamped |
|---|---:|---:|---:|---:|---:|
| Q/K prefix | 0.00800 | 0.00867 | 0.01069 | 0.01141 | 0/2/2/3 |
| Q/K tail | 0.00677 | 0.00743 | 0.00922 | 0.01033 | 0/2/2/3 |
| V/O prefix | 0.03209 | 0.02828 | 0.02660 | 0.02073 | 0/2/2/3 |
| V/O tail | 0.03255 | 0.02884 | 0.02704 | 0.02056 | 0/2/2/3 |
| FFN prefix | 0.02798 | 0.02866 | 0.02934 | 0.02846 | 0/2/2/3 |
| FFN tail | 0.02528 | 0.02595 | 0.02657 | 0.02595 | 0/2/2/3 |

As a secondary diagnostic, minimizing the same prefix prediction error over α in [0, 3] gave the following values. Ranges describe omitting one width from the study and refitting. A boundary optimum does not locate the minimum. These are curve alignment diagnostics and cannot determine the power required for a specified gap.

- Q/K　0.4 (0–0.525)
- V/O　3 (3–3)
- FFN　0 (0–0)

## Resource check at width 1024

Seed 846007 on one RTX 6000 Ada. The 2D Q/K trial retained 0.977% of trainable scalars in the replaced matrices and 83.76% in the entire model. Even that trial took longer per step than Dense.

| Sites | Parameters | Prefix CE | Setup s | Step ms | Allocated MiB | Reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 38352896 | 1.4240 | 1.14 | 21.37 | 880.9 | 1066.0 |
| FFN 2D | 13248512 | 1.5173 | 1.52 | 42.30 | 563.4 | 720.0 |
| FFN 7D | 13402112 | 1.5223 | 1.79 | 92.11 | 566.3 | 724.0 |
| FFN 32D | 14170112 | 1.5230 | 3.25 | 335.31 | 580.9 | 758.0 |
| Q/K 2D | 32122880 | 1.4297 | 1.38 | 26.76 | 786.3 | 980.0 |
| Q/K 7D | 32276480 | 1.4307 | 1.52 | 41.04 | 789.7 | 984.0 |
| Q/K 32D | 33044480 | 1.4212 | 2.03 | 111.75 | 806.7 | 1002.0 |
| V/O 2D | 32122880 | 1.5057 | 1.39 | 26.94 | 786.3 | 956.0 |
| V/O 7D | 32276480 | 1.4926 | 1.53 | 41.10 | 789.7 | 960.0 |
| V/O 32D | 33044480 | 1.4997 | 2.05 | 111.12 | 806.7 | 978.0 |


## Evidence

In the evidence locator for this study, the files below identify the original jobs in protocol order. The archive contains lightweight records only. It includes additional runs outside the adjusted comparison. Raw data and model weights are excluded from Git.

- `snap124.tar.gz` SHA-256 `e6b20c2f07416c626eff6f7d05e06613b0622db8c67ca58674ef4f4bb05cd1cf`
- `snap124/protocol-index.csv` SHA-256 `bc092caba72ee6455705449fb3e2644b81f00679c72b2e676037a9841b1537c2`
- `split-width-ada-20261226-grid.csv` SHA-256 `6d480a1c1a0c03d6782a2d8568ab86d2f2db8cbbf00877e6c9113adcf253704d`

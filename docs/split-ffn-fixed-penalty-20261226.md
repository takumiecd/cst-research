# Choosing an FFN Atom count with a fixed penalty

English (canonical) | [日本語](split-ffn-fixed-penalty-20261226.ja.md)

Specifying λ and the initial change target gives a unique positive continuous solution for count and rate under the proposed rule. The finite update passed the mean error guide. At the largest tested count the formula overshot the actual response, which fell 15.17% short of the target. The exponent derived here applies only to the initial response.

## Two equations can determine two unknowns

We keep the balanced Split Fourier initialization, first-moment transport and the displacement regularizer. The [first-step calibration](split-ffn-transfer-20261226.md) specifies a product and an initial movement target. Each of the six FFN projections has $A=mD$ Atoms. Write $s=D/256$, $K_0=0.000125$, $b=0.7056169865$, $c=0.01717527819$, and $\tau=0.1357110937$ for the target change RMS at fixed block inputs. The target describes the first update. It differs from the RMS of the initial signal itself.

$$
\eta\lambda=K_0\sqrt{\frac{m}{112s}},\qquad
\eta\sqrt{bm+cm^2}=\tau.
$$

The [inverse-rate check](split-ffn-inverse-20261226.md) specifies $\eta$ first. With $\lambda>0$ fixed instead, eliminating $\eta$ gives

$$
\boxed{bm^2+cm^3=112s\left(\frac{\tau\lambda}{K_0}\right)^2}.
$$

The left side is continuous and strictly increasing from zero to infinity for positive $m$. This defines a unique positive real candidate. We solve it by bisection, round $m$ to the nearest integer, then use $\eta=K_0\sqrt{m/(112s)}/\lambda$. This preserves the product after rounding. The small difference in target response from rounding is included in the error. An arbitrary triple of rate, penalty and target can still be inconsistent.

## What varies with width

Differentiating the continuous relation at fixed $\tau,\lambda$ gives

$$
\alpha_{\rm init}=\frac{d\log A}{d\log D}
=1+\frac{b+cm}{2b+3cm}.
$$

The local slope approaches $3/2$ at small $m$ and $4/3$ at large $m$. If $\eta$ and $\tau$ are fixed and $\lambda$ can change, the second equation instead keeps $m$ fixed and the slope is 1. These are consequences of two choices about what to hold constant. The coefficient fit was made at 14D and 112D. Its asymptotes are mathematical extrapolations. It cannot identify the growth rate of the minimum count at a given final loss.

## Candidate feasibility and measured first updates

Distinct integer locations in a $D$ by $4D$ matrix require $m\leq 4D$. Five learned scalars per Atom give a parameter fraction $5m/(4D)$. To stay within the parameter count of the full FFN, we kept only rounded solutions satisfying $5m\leq 4D$. If the continuous solution must satisfy that limit before rounding, its largest admissible penalty is

$$
\lambda_{\rm budget}=\frac{K_0}{\tau}\sqrt{\frac{b(4D/5)^2+c(4D/5)^3}{112s}}.
$$

It is approximately 0.0366, 0.0701 and 0.1370 at the three widths. For λ=1 the first two solutions exceed the number of distinct sites. At width 1024 the solution fits the site limit but would take 3.81 times as many FFN scalars as Dense. These conditional calculations extend far beyond the calibration. They do not rule out training with λ=1 under a different response target or product rule.

[All proposed counts](split-ffn-fixed-penalty-20261226-candidates.csv) · [Paired first updates](split-ffn-fixed-penalty-20261226-finite.csv). The sites column checks the geometric limit alone. Dashes denote cases omitted by the scalar limit. We did not clip the counts. CPU is the analytical linear change at ideal integer positions. GPU is the finite FP32 change. The last column averages the absolute fractional error from $\tau$ across seeds 846081–846083.

| D | λ | m | A | FFN share | η | α init | Sites | CPU | GPU | Error |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| 256 | 0.001 | 12 | 3,072 | 5.9% | 0.0409159 | 1.4491 | ✓ | 0.13656 | 0.13734 | 1.67% |
| 256 | 0.01 | 80 | 20,480 | 39.1% | 0.0105644 | 1.3759 | ✓ | 0.14135 | 0.14196 | 4.61% |
| 256 | 0.015625 | 111 | 28,416 | 54.2% | 0.0079642 | 1.3663 | ✓ | 0.13925 | 0.13997 | 3.14% |
| 256 | 0.03125 | 183 | 46,848 | 89.4% | 0.0051130 | 1.3550 | ✓ | 0.13452 | 0.13487 | 0.79% |
| 256 | 0.125 | 480 | 122,880 | 234.4% | — | 1.3423 | ✓ | — | — | — |
| 256 | 1 | 1960 | 501,760 | 957.0% | — | 1.3356 | × | — | — | — |
| 512 | 0.001 | 16 | 8,192 | 3.9% | 0.0334077 | 1.4377 | ✓ | 0.13468 | 0.13587 | 0.24% |
| 512 | 0.01 | 103 | 52,736 | 25.1% | 0.0084763 | 1.3683 | ✓ | 0.13864 | 0.13961 | 2.88% |
| 512 | 0.015625 | 143 | 73,216 | 34.9% | 0.0063920 | 1.3601 | ✓ | 0.13623 | 0.13728 | 1.16% |
| 512 | 0.03125 | 234 | 119,808 | 57.1% | 0.0040883 | 1.3508 | ✓ | 0.13198 | 0.13282 | 2.13% |
| 512 | 0.125 | 608 | 311,296 | 148.4% | — | 1.3405 | ✓ | — | — | — |
| 512 | 1 | 2473 | 1,266,176 | 603.8% | — | 1.3352 | × | — | — | — |
| 1024 | 0.001 | 22 | 22,528 | 2.7% | 0.0277002 | 1.4256 | ✓ | 0.13718 | 0.13833 | 1.93% |
| 1024 | 0.01 | 133 | 136,192 | 16.2% | 0.0068108 | 1.3618 | ✓ | 0.13576 | 0.13646 | 0.55% |
| 1024 | 0.015625 | 183 | 187,392 | 22.3% | 0.0051130 | 1.3550 | ✓ | 0.13259 | 0.13309 | 1.93% |
| 1024 | 0.03125 | 298 | 305,152 | 36.4% | 0.0032623 | 1.3474 | ✓ | 0.12755 | 0.12825 | 5.50% |
| 1024 | 0.125 | 770 | 788,480 | 94.0% | 0.0013110 | 1.3391 | ✓ | 0.11469 | 0.11513 | 15.17% |
| 1024 | 1 | 3119 | 3,193,856 | 380.7% | — | 1.3348 | ✓ | — | — | — |

### Error breakdown

The declared guide is 5% mean absolute error against the fixed target across the 39 measured CST cases. Here 140D was the upper end of earlier first-step checks. The GPU/Dense column compares with the movement of the corresponding Dense control. CPU/GPU includes the finite-step effect and precision and implementation differences. All error columns use the absolute deviation of a ratio from one. The last column counts individual cases with GPU/target error at most 5%.

| m | n | GPU/target | Max | GPU/Dense | CPU/target | CPU/GPU | ≤5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12–770 | 39 | 3.21% | 15.81% | 3.31% | 3.14% | 0.57% | 34 |
| ≤140 | 21 | 2.14% | 4.97% | 1.45% | 1.81% | 0.63% | 21 |
| >140 | 18 | 4.45% | 15.81% | 5.49% | 4.69% | 0.50% | 13 |

The overall mean absolute error was 3.21%. All 21 checks up to 140D were within 5%. At width 1024 and 770D the mean change was 0.11513 against 0.13571. The CPU estimate from the actual Jacobian was 0.11469. The shortfall is already visible in the local sensitivity. The seed-wise median center retention was 0.955–0.961 for expansion and 0.989–0.990 for contraction across all measured cases. Matching this statistic leaves room for differences in the overall displacement.

## Scope and reproduction

[Registration and hashes](../src/cst_research/studies/split-ffn-fixed-penalty-20261226.json). We used the training data of WikiText-103 raw v1 with three decoder blocks, expansion 4 and a batch of 24 × 64 predictions. We changed only the FFNs at the first update and measured RMS displacement at the original inputs of each block, then averaged the three RMS values. A separate training batch supplied the CE gain. The nine Dense controls used Adam at $0.001/s$. No weight decay. No validation set or long training in this check. The CPU derivative table was reproduced byte-for-byte with single-threaded PyTorch 2.13.0.

Job lv26 took 72 s including startup on one RTX 6000 Ada 48 GB, SM 8.9, driver 570.86.15, PyTorch 2.9.1+cu128 and Triton 3.5.1, using explicit FP32 spectral weights with TF32 disabled. Per-case durations including setup were 0.015–11.598 s, peak allocation 118.8–1,790.0 MiB and peak reservation 168–2,096 MiB. The final parameter values matched the direct step formula with absolute and relative tolerances of 2 × 10⁻⁶. The maximum absolute discrepancy was 0.0004883. Up to 0.139% of the centers remained numerically unchanged. Neither the latency nor memory numbers estimate steady-state training costs.

Set TORCHCST_ROOT to the recorded source checkout, use data/train.npy and an unused output directory. Run the ideal derivative calculation on CPU and the finite update on the recorded GPU. The count and penalty queries and CSV audit use the standard library.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/lv26-replay
mkdir -p "$out"
python -S -m scripts.split_ffn_fixed_penalty --width 512 --penalty 0.01
python -S -m scripts.split_ffn_fixed_penalty --candidates
python -m scripts.split_ffn_fixed_penalty --ideal "$out/ideal.csv"
python -m scripts.split_ffn_fixed_penalty --out "$out/runs"
python -S -m scripts.split_ffn_fixed_penalty_report --ideal "$out/ideal.csv" --runs "$out/runs" --out "$out"
python -S -m scripts.split_ffn_fixed_penalty_report
PYTHONPATH=src python -S -m unittest discover -s tests -p test_split_ffn_fixed_penalty.py -v
python -m cst_research validate --json
~~~

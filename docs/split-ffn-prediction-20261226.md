# Predicting the first FFN update with the original Q/K settings

English (canonical) | [日本語](split-ffn-prediction-20261226.ja.md)

**The model predicted the first output change within 5% for 21D and 84D. The center-retention criterion did not identify which models approached Dense.** This study used CPU first steps and past validation scores. There were no new training trajectories.

## Fixed settings and observations

We verified the recorded configurations of all 106 adjusted [width trials](split-width-ada-20261226-results.md). Q/K, V/O and FFN shared λ = 1. The rates were 0.001 at D = 128 and 256, 0.0005 at 512 and 0.00025 at 1,024. The primary follow-up fixes D = 256, η = 0.001 and λ = 1. Each of the six FFN projections has A = mD Atoms.

| Atoms per matrix | Predicted change RMS | Observed mean | Absolute relative error |
|---|---:|---:|---:|
| 21D | 0.003155 | 0.003139 | 0.50% |
| 84D | 0.009587 | 0.009172 | 4.52% |
| 204D | 0.021545 | 0.019624 | 9.79% |
| Dense | — | 0.138207 | — |

The [two forecasts](split-ffn-prediction-20261226-fixed-plan.csv) were saved before observing these first steps at the original settings. The [three new seeds](split-ffn-prediction-20261226-fixed.csv) were 846013–846015, shared with an earlier sensitivity check. Only FFN weights were updated on the first WikiText-103 training batch, 24 × 64 targets. We measured each block’s output change at its own fixed input and averaged the three RMS values, then the three seeds. Separate optimizers received identical starting weights and gradients within a count and seed.

The [204D check](split-ffn-prediction-20261226-target.csv) was added after measuring [Dense](split-ffn-prediction-20261226-dense.csv). Initial branch RMS was 0.19731 vs 0.19677 for Dense. The change was only 14.2% of Dense. Matching the Dense change by extrapolation would require 1,379.4D, beyond the 1,024D distinct cells and far outside the data. This number has no predictive validation. With five scalars per Atom, 204D is the largest integer multiple within the Dense scalar budget of 204.8D. Matching the initial change is a diagnostic, with no demonstrated requirement for equal final loss.

## Two different predictions

For a balanced grid with b outputs the initial absolute amplitude is $a=\sqrt{b/(3A)}$. For a center coordinate let $u=|g|/a$, $k=\eta\lambda$ and $\epsilon=10^{-8}$. Holding u fixed, the retained first coefficient is $R=(au+\epsilon)/(au+\epsilon+ka^2)$. For a chosen target r,

$$
t=k\frac{r}{1-r},\qquad a_{\mathrm{init,max}}(r)=\frac{u+\sqrt{u^2+4t\epsilon}}{2t},\qquad
A_{\min}(r)=\left\lceil\frac{b}{3a_{\mathrm{init,max}}(r)^2}\right\rceil .
$$

This bound applies to the chosen statistic at initialization. We estimated median and lower-decile u separately by projection from 7D, seeds 846007–846009. In the fixed 21D and 84D runs we compared the forecasts with actual center displacements divided by the unregularized proposal magnitude. Across four role and count combinations, mean absolute errors were 0.92 and 1.15 percentage points respectively. The lower bound ignores connectivity requirements.

A separate empirical curve predicts branch output change. For x = m/7,

$$
\widehat{\mathrm{RMS}}(\Delta F)=\eta B(k)\sqrt{(1-c)x+c x^2},\qquad c=0.205052.
$$

B(k) averages change RMS divided by η at the same product k in the earlier 7D stock panel. The 28D mean at η = 0.016 and λ = 1/64 sets c. The two powers allow for contributions with different correlations. This is a fitted hypothesis. Holding η and λ fixed for the new checks still uses that historical coefficient. For 21D and 84D the two-point mean absolute percentage error was 2.51%, vs 28.72% for square-root scaling and 73.63% for linear scaling with the same 7D anchor. Both simple alternatives have one fewer fitted coefficient.

## Can retention predict validation quality?

We estimated each projection’s median u at 7D with a separate training batch and seed 846016. For each of the [72 earlier grid points](split-ffn-prediction-20261226-grid.csv) we predicted both roles would clear the weaker of the two successful D = 128 Q/K medians (32.91%) if the count met both calculated minima. Success meant a CE gap no larger than +0.02 nat per byte vs matched Dense on both validation slices after 7,680 steps. All 72 historical points use seed 846007. This is retrospective and the reference itself used that seed.

| Site | Predicted passes | Actual passes | Both |
|---|---:|---:|---:|
| Q/K | 13/24 | 20/24 | 13/24 |
| V/O | 24/24 | 9/24 | 9/24 |
| FFN | 22/24 | 0/24 | 0/24 |

At D = 256, 7D Q/K was below the predicted 14.71D minimum and still passed. The 7D FFN exceeded the corresponding 4.02D criterion and missed by a wide margin. Replacing the cutoff with the V median (79.35%) flagged just 6 of 29 successes and 9 failures. Neither cutoff works as a general quality rule.

Supplementary records include [motion errors](split-ffn-prediction-20261226-rms.csv), [retention errors](split-ffn-prediction-20261226-retention.csv) and [37 distinct D = 256 conditions](split-ffn-prediction-20261226-quality.csv) covering three seeds each. Six earlier sensitivity forecasts used different settings before we fixed the Q/K schedule. The older 11 motion comparisons share calibration seeds and are retrospective. No test data or new GPU fits were used.

## How width changes the count

The [width calculation](split-ffn-prediction-20261226-scaling.csv) uses the first training batch at 7D, seeds 846016–846018. The table gives the median of the larger count required by the two projections at the 32.91% Q/K criterion. Each cell shows the recorded schedule / the same calculation at constant η = 0.001. λ = 1 throughout. Constant η at widths 512 and 1,024 is a calculation on the same frozen gradients.

| D | η | Q/K | V/O | FFN |
|---:|---:|---:|---:|---:|
| 128 | 0.001 | 762 / 762 | 13 / 13 | 198 / 198 |
| 256 | 0.001 | 3,767 / 3,767 | 54 / 54 | 881 / 881 |
| 512 | 0.0005 | 3,201 / 12,784 | 64 / 254 | 871 / 3,481 |
| 1,024 | 0.00025 | 3,321 / 52,873 | 62 / 981 | 842 / 13,458 |

Ignoring ε at fixed r, the count scales as $D(\eta\lambda/u)^2$ with fixed initial signal gain and expansion ratio. From D = 256 to 1,024, the limiting normalized FFN gradient (expansion u divided by two) dropped from 0.0001527 to 0.0000781. At fixed η this gives 15.3× as many Atoms. With the logged fourfold rate reduction the effects almost cancel. These raw estimates can fall below one Atom per output, e.g. 842 vs 4,096 expansion outputs. A separate coverage rule would require at least 4D per FFN matrix to cover all rows and columns. No training-quality exponent follows from the table.

## Reproduction

Use the [registered](../src/cst_research/studies/split-ffn-prediction-20261226.json) runtime on the Python path and a clean output directory. All additional measurements used single-thread CPU and the training bytes only. The original training timing and GPU information are in the source studies. The initial probe stopped on a second optimizer binding and was repeated from scratch with separate identical models. The saved predictions stayed unchanged.

```bash
mkdir -p evidence/predict
out=evidence/predict
python -m scripts.split_ffn_prediction --output "$out/plan.csv"
python -m scripts.split_ffn_prediction_probe --output "$out/cpu.csv"
python -m scripts.split_ffn_fixed plan --output "$out/fixed-plan.csv"
python -m scripts.split_ffn_fixed widths --output "$out/widths.csv"
python -m scripts.split_ffn_fixed measure --output "$out/fixed.csv"
python -m scripts.split_ffn_motion_target dense --output "$out/dense.csv"
python -m scripts.split_ffn_motion_target target --output "$out/target.csv"
python -m scripts.split_ffn_prediction_scaling --output "$out/scaling.csv"
PYTHONPATH=src python -S -m scripts.split_ffn_backtest --out "$out"
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
```

The backtest uses the published CSVs in docs. Compare regenerated measurements with their published counterparts before changing inputs. The tests regenerate the tables and verify the inputs, analytical inverses, paired initialization and the split between calibration and new seeds.

# When the initial FFN response bends at high Atom counts

English (canonical) | [日本語](split-ffn-response-20261226.ja.md)

On 81 new first-step derivative checks the mean absolute fractional error fell from 6.07% to 1.82%. The new maximum was 4.56%. Above 140D the corresponding means were 9.17% and 1.95%. This refines how to select an initial FFN update. It does not establish a learning rate for best validation loss. All calculations in this note use training data and an ideal integer initialization on CPU.

## Amplitude and position respond differently

The [fixed-penalty check](split-ffn-fixed-penalty-20261226.md) found a 15.17% average shortfall from the first-step target at 770D and width 1024. The ideal derivative already predicted the shortfall. We separated contributions from amplitude, the two positions and the two angles at each Atom. For $A=mD$ Atoms per FFN matrix and the established product rule, the first Adam update equals $\eta q$ with

$$
K=\eta\lambda=0.000125\sqrt{\frac{m}{112(D/256)}},\qquad
q_i=\frac{-g_i}{|g_i|+\epsilon+K G_i},\qquad \epsilon=10^{-8}.
$$

Here $G_i$ is the diagonal of $J_W^\top J_W$. With zero starting angles and the normalized coordinates, $G_a=1$ for amplitude and $G_z=a^2$ for positions and angles. For expansion $|a|=\sqrt{4/(3m)}$, for contraction $|a|=\sqrt{1/(3m)}$. The fraction of the unregularized coordinate update retained in the denominator is

$$
r_a=\frac{|g_a|+\epsilon}{|g_a|+\epsilon+K},
\qquad
r_z=\frac{|a|u_z+\epsilon}{|a|u_z+\epsilon+K a^2},
\qquad u_z=\frac{|g_z|}{|a|}.
$$

At fixed width $K|a|$ is constant while $K$ grows as $\sqrt m$. Position retention can stay nearly constant when $u_z$ is stable. Amplitude retention can decline because $K$ itself appears in its denominator.

For each FFN we fixed its actual inputs and computed the output directional derivative for each coordinate group. Let $Z$ be the output derivative of the Dense Adam direction from the **same effective weights and gradients**, scaled to unit RMS. Multiplication in the following mean is elementwise.

$$
Y=Y_a+Y_{\rm pos}+Y_{\rm angle},\qquad
P_i=\operatorname{mean}\!\left(Y_i Z\right),\qquad
\operatorname{RMS}(Y_i)^2=P_i^2+\operatorname{RMS}(Y_i-P_i Z)^2.
$$

We also removed only the amplitude penalty in a local calculation, keeping the other directions fixed. The superscript 0 refers to that calculation. $P_g$ sums the position and angle projections. $H$ is the mean of three blocks' RMS derivatives for one model. The two tables use three-seed means. Retention is the mean of the nine per-projection medians for each role. The geometry columns in the retention section use the two positions. The CSV includes angle diagnostics separately.

[Previously measured cases](split-ffn-response-20261226-parts.csv), shown at width 1024. The first five rows use the original grid seeds. The last three use the fixed-penalty study seeds. Each within-row comparison uses exactly the same initial state.

| m | Up position | Down position | Up amp | Down amp | Pg/√m | Pa⁰/m | Pa/m | H⁰ | H |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.9586 | 0.9894 | 0.9627 | 0.9688 | 0.3543 | 0.1911 | 0.1859 | 1.862 | 1.822 |
| 14 | 0.9578 | 0.9894 | 0.8925 | 0.9430 | 0.3571 | 0.1471 | 0.1398 | 3.786 | 3.645 |
| 28 | 0.9580 | 0.9895 | 0.8402 | 0.9222 | 0.3577 | 0.1396 | 0.1300 | 6.209 | 5.885 |
| 56 | 0.9580 | 0.9895 | 0.7786 | 0.8929 | 0.3580 | 0.1354 | 0.1228 | 10.695 | 9.913 |
| 112 | 0.9578 | 0.9895 | 0.7076 | 0.8549 | 0.3584 | 0.1336 | 0.1170 | 19.209 | 17.263 |
| 183 | 0.9577 | 0.9894 | 0.6505 | 0.8219 | 0.3583 | 0.1331 | 0.1132 | 29.670 | 25.932 |
| 298 | 0.9575 | 0.9894 | 0.5909 | 0.7837 | 0.3588 | 0.1330 | 0.1091 | 46.305 | 39.099 |
| 770 | 0.9575 | 0.9895 | 0.4706 | 0.6943 | 0.3599 | 0.1331 | 0.0999 | 112.932 | 87.481 |

The new, paired width and count checks repeat the effect within seeds. In particular at D=1184, changing from 128D to 896D moved expansion amplitude retention from 0.688 to 0.451, while expansion position retention stayed near 0.957. The unregularized amplitude projection per unit of $m$ stayed around 0.132. The regularized projection declined from 0.115 to 0.097. Removing only amplitude damping at 896D changed the mean sensitivity from 98.09 to 129.08. This is a local diagnostic. We did not remove any penalty from the training optimizer.

| D | m | Up position | Down position | Up amp | Down amp | Pg/√m | Pa⁰/m | Pa/m | H⁰ | H |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 352 | 10 | 0.9571 | 0.9891 | 0.9133 | 0.9500 | 0.3590 | 0.1536 | 0.1470 | 3.055 | 2.956 |
| 352 | 128 | 0.9565 | 0.9891 | 0.6855 | 0.8461 | 0.3562 | 0.1337 | 0.1159 | 21.575 | 19.209 |
| 352 | 256 | 0.9564 | 0.9890 | 0.6031 | 0.7918 | 0.3559 | 0.1318 | 0.1087 | 39.850 | 33.883 |
| 704 | 10 | 0.9572 | 0.9894 | 0.9143 | 0.9508 | 0.3562 | 0.1539 | 0.1474 | 3.049 | 2.951 |
| 704 | 128 | 0.9566 | 0.9894 | 0.6874 | 0.8455 | 0.3571 | 0.1334 | 0.1157 | 21.566 | 19.221 |
| 704 | 512 | 0.9569 | 0.9895 | 0.5201 | 0.7327 | 0.3571 | 0.1319 | 0.1028 | 76.021 | 61.167 |
| 1184 | 10 | 0.9571 | 0.9893 | 0.9137 | 0.9505 | 0.3554 | 0.1531 | 0.1467 | 3.047 | 2.949 |
| 1184 | 128 | 0.9572 | 0.9893 | 0.6884 | 0.8443 | 0.3565 | 0.1329 | 0.1152 | 21.496 | 19.145 |
| 1184 | 896 | 0.9573 | 0.9893 | 0.4513 | 0.6740 | 0.3556 | 0.1317 | 0.0969 | 129.080 | 98.089 |

## An estimate with a closed-form inverse

The projection suggests a geometry contribution proportional to $\sqrt m$ and an amplitude contribution roughly proportional to $m/(1+t\sqrt m)$. The orthogonal components and changes in the sampled gradients also matter. We used a positive empirical curve for the whole RMS, with an intercept for the finite range.

$$
x=\sqrt m,\qquad
t=\frac{\overline{P^{(0)}_a}/\overline{P_a}-1}{\sqrt{112}},\qquad
\widehat H(m)=\frac{u+vx+wx^2}{1+tx}.
$$

We determined $t$ at 112D and width 256 from the two mean projections, then interpolated the quadratic numerator through $(1+tx)H$ at 4D, 14D and 112D. These nine cases use seeds 846031–846033. The rounded constants are

$$
(u,v,w,t)=(0.65629683,\ 0.33002635,\ 0.13791621,\ 0.01340961).
$$

The formula is empirical. We considered several forms after inspecting the original measurements and the larger fixed-penalty examples. We froze the choice, constants and evaluation grid before collecting the new measurements. An ablation set $t=0$ and refit the numerator at the same three anchors. The earlier [two-point curve](split-ffn-transfer-20261226.md) is the baseline.

With a count specified, set $\eta=\tau/\widehat H$ and $\lambda=K/\eta$, with $\tau=0.1357110937$ here. With a specified rate, put $y=\tau/\eta$. For $y>u$ the following quadratic has exactly one positive root.

$$
w x^2+(v-y t)x+(u-y)=0,\qquad A=D\,\operatorname{round}(x^2).
$$

With only λ specified we solve $x\widehat H(x^2)=\tau\lambda\sqrt{112(D/256)}/0.000125$. Positivity and $v-tu>0$ give a positive derivative of the curve in $x$. After rounding we recompute the unspecified member of $(\eta,\lambda)$ from the product rule. The calculator flags a count above the FFN scalar budget or site limit. Do not rely on the nonzero intercept at zero Atoms or asymptotic extrapolations. The [earlier local exponent](split-ffn-fixed-penalty-20261226.md) is specific to the earlier curve.

## New derivatives

[Raw block measurements](split-ffn-response-20261226-extra.csv) · [All 81 comparisons](split-ffn-response-20261226-scores.csv). The new cases use widths 352, 704 and 1184 and seeds 846091–846093. Each of 12 new multipliers was measured wherever $5m\leq4D$, for 27 width-count combinations. A row is one model, with three blocks averaged before scoring. We compare $|H/\widehat H-1|$, the relative error when using $\tau/\widehat H$ as a learning rate for the linearized change. The main comparison, above 140D, required a reduction from the old mean and at most 5% mean error. The smaller cases were reported separately.

| Range | n | Two points | Three, t=0 | New | New max | New ≤5% | Old inverse | New inverse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10–896 | 81 | 6.07% | 3.70% | 1.82% | 4.56% | 81 | 6.64% | 2.31% |
| ≤140 | 36 | 2.20% | 1.79% | 1.65% | 4.02% | 36 | 2.94% | 2.25% |
| >140 | 45 | 9.17% | 5.23% | 1.95% | 4.56% | 45 | 9.60% | 2.36% |
| D=352 | 18 | 3.47% | 2.60% | 2.10% | 3.52% | 18 | 4.22% | 2.78% |
| D=704 | 27 | 5.40% | 3.31% | 1.89% | 4.56% | 27 | 5.97% | 2.38% |
| D=1184 | 36 | 7.88% | 4.55% | 1.63% | 4.20% | 36 | 8.35% | 2.02% |

The new estimate reduced error relative to the old one in 40 of 45 large and 24 of 36 smaller cases. The inverse columns use the measured rate $\tau/H$ to recover a continuous count. They report absolute relative count errors. The measured derivatives already depend on the true count through the product rule, so this is a consistency check. A prospective use of the formula must pick the setting before measuring a step.

| m | n | Measured H | Two points | Three, t=0 | New H | Old error | t=0 error | New error | New max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9 | 2.9523 | 2.9620 | 2.9608 | 2.9538 | 1.38% | 1.37% | 1.35% | 2.77% |
| 32 | 9 | 6.5110 | 6.3378 | 6.4008 | 6.4474 | 2.84% | 2.04% | 1.68% | 3.40% |
| 64 | 9 | 11.0243 | 10.7475 | 10.8619 | 10.9486 | 2.58% | 1.79% | 1.65% | 3.52% |
| 128 | 9 | 19.1919 | 19.2800 | 19.2048 | 19.1397 | 2.00% | 1.97% | 1.93% | 4.02% |
| 192 | 9 | 26.7510 | 27.7241 | 27.2222 | 26.7406 | 3.51% | 2.38% | 1.82% | 3.38% |
| 256 | 9 | 34.0667 | 36.1419 | 35.0712 | 33.9575 | 5.74% | 3.17% | 1.81% | 4.28% |
| 320 | 6 | 41.1360 | 44.5482 | 42.8126 | 40.8856 | 7.66% | 3.92% | 2.08% | 3.71% |
| 416 | 6 | 51.3207 | 57.1474 | 54.2873 | 50.8524 | 10.20% | 5.46% | 1.84% | 3.95% |
| 512 | 6 | 61.1438 | 69.7400 | 65.6455 | 60.4078 | 12.33% | 6.86% | 2.01% | 4.56% |
| 640 | 3 | 73.8007 | 86.5251 | 80.6613 | 72.6321 | 14.71% | 8.51% | 1.70% | 3.54% |
| 768 | 3 | 86.3029 | 103.3068 | 95.5689 | 84.3689 | 16.46% | 9.70% | 2.29% | 4.13% |
| 896 | 3 | 98.0893 | 120.0867 | 110.3947 | 95.6962 | 18.32% | 11.15% | 2.50% | 4.20% |

At width 256 and η=0.008 the continuous solutions straddle a rounding boundary. The earlier curve gives 110.520D, which rounds to 111D. This estimate gives 110.429D, which rounds to 110D. The [7,680-update result](split-ffn-inverse-20261226.md) belongs to 111D and its recorded λ. It does not transfer automatically to 110D.

## Reproduction

[Study registration](../src/cst_research/studies/split-ffn-response-20261226.json). WikiText-103 raw v1 training bytes, a three-block decoder with expansion 4, 24 × 64 predictions per update, single-thread CPU PyTorch 2.13.0, FP32 gradients, FP64 projections and ideal integer-grid derivatives. The maximum relative reconstruction error for the 639 block derivatives was below $9\times10^{-7}$. Both tables reproduced byte-for-byte on a second run. We made no change to the public optimizer or to the scheduled training comparisons.

Set TORCHCST_ROOT to the registered source. Use data/train.npy and an unused output path. The three calculator queries and the report command need only the standard library.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/rd26-replay
mkdir -p "$out"
name=split-ffn-response-20261226
python -m scripts.split_ffn_components --output "$out/$name-parts.csv"
python -m scripts.split_ffn_response --calibration "$out/$name-parts.csv" --output "$out/$name-extra.csv"
python -S -m scripts.split_ffn_response_report --out "$out"
python -S -m scripts.split_ffn_response --width 512 --eta 0.010
python -S -m scripts.split_ffn_response --width 512 --penalty 0.01
python -S -m scripts.split_ffn_response --width 512 --mult 112
PYTHONPATH=src python -S -m unittest discover -s tests -p test_split_ffn_response.py -v
python -m cst_research validate --json
~~~

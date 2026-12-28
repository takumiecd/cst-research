# Predicting the first FFN update from width and Atom count

English (canonical) | [日本語](split-ffn-transfer-20261226.ja.md)

The two-point rule brought the first FFN output change within 2.17% of the paired Dense step on average across 45 fresh width, count and seed combinations on the GPU. The largest error was 6.54%. These numbers measure update size at initialization. The same response can give different loss reductions.

## A candidate rule for initialization

Let $A$ be the number of Atoms in **each** of the six FFN matrices, and $D$ the model width. Keep the usual Adam rate $0.001/s$ for the rest of the model. Apply the same rate and movement penalty to all six Atom tables. Compute the settings once for the given width and count, then hold them constant during that fit.

$$
m=\frac{A}{D},\quad s=\frac D{256},\quad
K=\eta\lambda=0.000125\sqrt{\frac{m}{112s}},
\quad \widehat H(m)=\sqrt{0.7056169865\,m+0.01717527819\,m^2}
$$

$$
\boxed{\eta_{\rm Atom}=\frac{0.1357110937}{\widehat H(m)},\qquad
\lambda=\frac K{\eta_{\rm Atom}}}
$$

The coefficients came from the mean Jacobian responses at width 256 and counts 14D and 112D. The numerator is the mean first output change under Dense Adam at width 256. The product uses the [earlier 112D setting](split-ffn-112d-20261226.md) as its anchor. These constants depend on this model, data and optimizer. They do not identify the best learning rate after training.

## Two independent choices

**Choose the relative size of the movement penalty.** At balanced initialization each Atom has absolute amplitude $|a|$ and zero angles. For either center coordinate $z$ the column squared norm is $a^2$. Let $c=4$ in the expansion and $c=1$ in the contraction. Write $u$ for the absolute center gradient divided by $|a|$. Define $r$ as the fraction of an unpenalized nonzero step retained by the penalized denominator, extended continuously to zero gradient.

$$
|a|=\sqrt{\frac{c}{3m}},\quad |g_z|=|a|u,\quad
r=\frac{|a|u+\epsilon}{|a|u+\epsilon+K a^2},
\quad u=K|a|\,\frac{r}{1-r}-\frac{\epsilon}{|a|}.
$$

Here $\epsilon=10^{-8}$. When it is negligible, the suppression is set by $K|a|/u$. If $u$ scales as $D^{-1/2}$, holding that ratio constant gives $K\propto\sqrt{m/D}$. As a check we recovered the lower median of $u$ from that of $r$ within each projection type. The transformation is monotone at fixed amplitude. From 256 to 1024 the mean log-ratio exponent was −0.512 for expansion and −0.522 for contraction, over six counts and three seeds. Mean median retention was near 0.958 and 0.989. The rule covers typical center coordinates. It does not constrain the smallest gradients, all amplitudes or the total weight displacement.

### Where the width exponent enters

A [supplementary check](split-ffn-transfer-20261226-shape.csv) used three new training seeds 846041–846043, $m$ in 4, 28, 112 and widths 192, 256, 384, 512, 768, 1024 and 1280. For each projection, stack the $N=1536$ input vectors as rows of $X$ and the gradients of the loss at the projection outputs as rows of $Z$. Let $n_{\rm out}$ be the output width. Then

$$
G_W=Z^\top X,\qquad
\rho=\frac{\lVert G_W\rVert_F}{\lVert Z\rVert_F \lVert X\rVert_F},\qquad
\nu=\frac{\operatorname{median}(u)}{\operatorname{RMS}(G_W)}
$$

$$
\operatorname{median}(u)=
\sqrt{\frac{N}{n_{\rm out}}}\,\operatorname{RMS}(X)\,
\lVert Z\rVert_F \,\rho\,\nu .
$$

This is a factorization. The gradient alignment factor $\rho$ and the conversion $\nu$ from matrix gradient RMS to the typical center derivative could themselves depend on width. We estimated each exponent by a log-log regression over seven widths within each block, count and seed, then averaged the 27 slopes per role. The middle columns add to the measured exponent after adding −0.5 from the explicit dimension factor.

| Role | Input RMS | Gradient norm | ρ | ν | Exponent of median u |
|---|---:|---:|---:|---:|---:|
| Expansion | +0.0000 | +0.0021 | −0.0099 | +0.0032 | −0.5046 |
| Contraction | −0.0010 | +0.0031 | −0.0074 | −0.0012 | −0.5064 |

The 27 slopes ranged from −0.534 to −0.469 and from −0.532 to −0.481. At initialization, the other factors varied little with width in this set. Geometry, sampling and the median-to-RMS conversion are recorded separately. The matrix gradient agreed with autograd on all 378 projections. FP32 vector-norm reductions in the first version missed the identity by up to 0.093%. We reran with FP64 norm reductions and unchanged FP32 gradients. Every median was unchanged and the largest relative identity error fell below $1.4\times10^{-7}$.

**Choose the output change.** The first FFN proposal is $\eta q$. Let $W$ denote the effective weight, $g$ the table gradient and $F_j=V_j\,\mathrm{GELU}(U_j X_j)$ the FFN branch at fixed input. Use the arithmetic mean of the three within-block RMS values throughout.

$$
q_i=-\frac{g_i}{|g_i|+\epsilon+K G_i},\quad
G_i=(J_W^\top J_W)_{ii},\quad
H=\frac13\sum_{j=1}^3 \operatorname{RMS}\left(J_{F_j}q\right),\quad
\eta_{\rm match}=\frac{\operatorname{RMS}_{\rm blocks}(\Delta F_{\rm Dense})}{H}.
$$

At fixed $K$, changing the rate scales the first proposal without rotating it. The linear estimate for the FFN change is $\eta H$. The tables below test the model $\widehat H^2=b m+c' m^2$. For fixed $m$ this gives a constant Atom rate and $\lambda\propto D^{-1/2}$. At fixed $A$ and small $m$ where the linear term dominates, it gives the exponents $+1/2$ and $-3/2$ from the [previous study](split-ffn-lr-20261226.md). The scale is different. For larger $m$ where the quadratic term dominates those exponents approach $+1$ and $-2$. These are conditional limits of the fitted expression.

## CPU estimates from training data

The [initial exploration](split-ffn-transfer-20261226-grid.csv) used seeds 846031–846033 at widths 256, 384, 512, 768 and 1024. There were also three 16D cases at width 256. Rows below average equal numbers of runs at each width. The last two columns compare with an unconstrained Dense Adam direction at the **same effective initial FFN weights**. Cosine is computed in the space of branch outputs. The slope ratio is the first-order CE decrease on a disjoint second training batch per unit output change, relative to the Dense direction. A value below one means a smaller gain per unit movement in this comparison. This direction differs from the independently initialized Dense model used for the magnitude target.

| A/D | Measured H | Fitted H | Atom rate | Cosine | Next slope ratio |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.8226 | 1.7599 | 0.077113 | 0.798 | 0.784 |
| 8 | 2.5794 | 2.5970 | 0.052258 | 0.865 | 0.861 |
| 14 | 3.6347 | 3.6394 | 0.037290 | 0.904 | 0.906 |
| 28 | 5.8652 | 5.7639 | 0.023545 | 0.940 | 0.945 |
| 56 | 9.8812 | 9.6631 | 0.014044 | 0.964 | 0.969 |
| 112 | 17.1956 | 17.1603 | 0.007908 | 0.979 | 0.986 |

After the initial exploration we froze the two coefficients, the target and comparison rules. The [45 new cases](split-ffn-transfer-20261226-holdout.csv) used widths 320, 640 and 896, counts 7D, 21D, 42D, 84D and 140D, and seeds 846034–846036. The metric is the absolute fractional error of the forecast rate relative to the measured $\eta_{\rm match}$. All alternatives use the same product rule and 112D anchor. The fitted power uses the same two points. The 45 cases share three data orders.

| Model of H | Mean error | Maximum |
|---|---:|---:|
| Square root of two terms | 1.66% | 5.91% |
| Power 0.74577 | 4.11% | 12.22% |
| Square root of m | 23.84% | 44.95% |
| Linear in m | 41.52% | 127.09% |

The CPU approximation starts at exact distinct integer locations. It evaluates both Fourier derivatives at the integer limit, then includes the GELU derivative. Against the [direct Fourier reference](split-ffn-lr-20261226-jacobian.csv), maximum relative error in $H$ was 0.00020% across nine checks at 4,096 Atoms. Against the [previous finite 112D updates](split-ffn-112d-20261226-first.csv), linearization error was at most 1.42% across three checks. [Calibration rows](split-ffn-transfer-20261226-calibration.csv).

## Inverting the response

This is a supplementary analysis after viewing the responses. Under the prescribed $K(m,D)$, the positive root for $m$ is unique since $b,c'>0$. For a target change $\tau$, the two conditions independently require

$$
m_\tau=\frac{2(\tau/\eta)^2}{b+\sqrt{b^2+4c'(\tau/\eta)^2}},
\qquad m_K=112s\left(\frac{\eta\lambda}{0.000125}\right)^2,\qquad
A=Dm .
$$

They must agree to satisfy both conditions exactly. With $D=512$, $\eta=0.0140442062$, $\lambda=0.0044502337$ and $\tau=0.1357110937$, both give $m\simeq56$ and $A\simeq28672$. A continuous estimate must be rounded to a supported integer count and checked. If the product rule is relaxed, $H$ depends on $K$ independently. The fitted root then need not apply.

For the 45 new CPU rows, we inserted the observed Dense change and the locally measured matching rate into the first inverse. Relative error against the actual count averaged 2.58%, with median 2.26% and maximum 8.53%. This checks the inverse of the measured **initial sensitivity** along the product schedule. Those measurements already used the actual count to set $K$. The second inverse returns the count by construction. Neither inverse determines the minimum count for a final CE target.

## Finite FP32 steps on the RTX 6000 Ada

The [90 measurements](split-ffn-transfer-20261226-finite.csv) include 18 Dense controls and 72 CST cases. The second panel uses 28D, 56D and 112D at widths 256, 512 and 1024 on the original exploration seeds. Each pair shares the first two training batches. Only the FFN takes a step. The GPU plan was fixed after the CPU measurements. Before running it, we set a descriptive target of 5% mean absolute error in the actual change divided by the matched Dense change on the 45 new cases. Linearization error is the mean absolute relative difference of $\eta H$ from the finite CST change. Gain difference is CST minus Dense CE reduction on the next training batch, in nats per byte.

| Panel | Cases | Mean error | Maximum | Ratio range | Linearization error | Gain difference |
|---|---:|---:|---:|---:|---:|---:|
| New | 45 | 2.17% | 6.54% | 0.979–1.065 | 0.65% | -0.03669 |
| Original widths | 27 | 2.32% | 5.14% | 0.984–1.051 | 0.59% | -0.01191 |

The mean met the 5% target. Of the 45 holdout cases, 44 were within 5% individually. At 7D the mean change was 1.009 times Dense, yet the CE reduction on the next training batch was smaller by 0.146 nats per byte. At 140D the ratios averaged 1.000 with a gain difference of −0.0039. At most 0.023% of center entries stayed numerically unchanged in any of the 72 CST cases. We compared the actual parameter updates to the independent formula in FP32 and verified the two optimizer moments were finite. Job tp26 took 32 seconds including startup. Diagnostic times were 0.013–1.765 s per case including model construction and evaluation. Allocated peaks were 144.9–1195.7 MiB and reserved peaks 172–1498 MiB. These include initialization and diagnostic work and are unsuitable for steady-state throughput comparisons.

## What causes the curvature?

In an [exploratory decomposition](split-ffn-transfer-20261226-energy.csv), split each projection into $m$ groups of $D$ Atoms and combine the corresponding up and down contributions. For a single block let $Y_i$ be group $i$'s contribution to the directional derivative. Its squared RMS is averaged over groups to form $S$, and the mean inner product per output element over distinct ordered pairs is $C$. Exactly,

$$
\operatorname{RMS}\left(\sum_i Y_i\right)^2 = m S + m(m-1) C .
$$

The second term accounted for 55.1% of the total at 4D and 95.6% at 112D. With shuffled assignments it accounted for 53.0% and 95.2%. The reconstruction error was below $10^{-6}$ across 324 block and grouping records. Contributions align. Both $S$ and $C$ vary with $m$ and the identity is per block. The fitted coefficients for the squared mean RMS remain empirical.

## Can the initial FFN output RMS replace the two amplitudes?

A [training-only sensitivity check](split-ffn-transfer-20261226-rms.csv) used 27 new combinations of seeds 846051–846053, widths 256, 512 and 1024 and counts 4D, 28D and 112D. For each block we scaled the expansion, then multiplied the contraction by a scalar so that the actual branch RMS reached the target on the first batch. We propagated the calibrated output to the next block. All cases shared the baseline centers, signs, ordinary weights and $K$ within a pair. Columns show median ratios to baseline across the 27 cases. The last two columns show the product each projection would need to recover its own baseline median center retention $r_*$, using the new median $u$. Compute this separately for each table before averaging the three products per role.

$$
K_{\rm match}=\frac{1-r_*}{r_*}\left(\frac{u}{|a|}+\frac{\epsilon}{a^2}\right).
$$

| Up amplitude | Target RMS | Down amplitude | Second-batch RMS | H | K up | K down |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 0.5 | 1 | 2.218 | 1.000 | 0.914 | 3.971 | 0.197 |
| 2 | 1 | 0.447 | 1.000 | 1.856 | 0.248 | 5.443 |
| 1 | 0.5 | 0.500 | 0.500 | 0.734 | 0.512 | 2.055 |
| 1 | 2 | 2.001 | 2.000 | 1.577 | 1.849 | 0.457 |

Doubling the expansion amplitude and restoring branch RMS left the second-batch RMS within 0.05% of the control in every case. Yet the $H$ ratio ranged from 1.445 to 2.158. The expansion and contraction would require changes to $K$ in opposite directions. A shared $K$ cannot generally match both targets after repartitioning signal strength. These are local estimates at initialization. The GPU plan kept the balanced initialization and shared penalty throughout.

For a single projection initialized at distinct integer cells with equal absolute amplitudes, $\lVert W\rVert_F^2=A a^2$ in the ideal limit. With isotropic input of RMS $\sigma_x$ this gives $\sigma_y^2=\sigma_x^2 A a^2/n_{\rm out}$ in expectation. In an FFN the second matrix receives GELU outputs. The sensitivity check calibrated the actual signal and did not assume isotropy.

## Reproduction

[Registration and hashes](../src/cst_research/studies/split-ffn-transfer-20261226.json). The three-block byte decoder uses WikiText-103 raw v1, batch 24 × 64, expansion 4, balanced Split Fourier and FP32. The explicit spectral GPU path uses PyTorch 2.9.1+cu128 and Triton 3.5.1 with TF32 disabled on RTX 6000 Ada 48 GB, driver 570.86.15. CPU probes used PyTorch 2.13.0. These diagnostics use training data only. The 112D anchor was selected in an earlier validation experiment. The separate training study evaluates the final CE.

Set TORCHCST_ROOT to the recorded source revision. Place train.npy in data/ and choose an empty output folder. Run CPU and GPU parts in their respective environments. The analysis compares the new results with the recorded CPU tables.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/tp26-replay
mkdir -p "$out"
python -m scripts.split_ffn_grid_probe --calibrate --output "$out/calibration.csv"
for s in 846031 846032 846033
do
    python -m scripts.split_ffn_grid_probe --seed "$s" --output "$out/grid$s.csv"
    for d in 256 512 1024
    do
        python -m scripts.split_ffn_energy --width "$d" --seed "$s" --output "$out/energy$d-$s.csv"
    done
done
for s in 846041 846042 846043
do
    python -m scripts.split_ffn_shape --seed "$s" --output "$out/shape$s.csv"
done
python -S -m scripts.split_ffn_shape --merge "$out" --out "$out"
for s in 846051 846052 846053
do
    python -m scripts.split_ffn_rms --seed "$s" --output "$out/rms$s.csv"
done
python -S -m scripts.split_ffn_rms --merge "$out" --out "$out"
python -m scripts.split_ffn_transfer --output "$out/holdout.csv"
python -S -m scripts.split_ffn_transfer --merge "$out" --out "$out"
python -m scripts.split_ffn_transfer_step --out "$out/runs"
python -S -m scripts.split_ffn_transfer_report --runs "$out/runs" --energy "$out" --out "$out"
python -S -m scripts.split_ffn_transfer
python -S -m scripts.split_ffn_transfer_report
python -m unittest discover -s tests -p test_split_ffn_transfer.py -v
python -m cst_research validate --json
~~~

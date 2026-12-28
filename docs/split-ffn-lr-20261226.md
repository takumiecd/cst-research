# Width scaling of the first FFN update and its learning rate

English (canonical) | [日本語](split-ffn-lr-20261226.ja.md)

With 4,096 Atoms per matrix, the first FFN output change was nearly constant from width 256 to 1024. The paired rule derived from initialization and the movement penalty beat both the baseline and the rate-only control on both validation segments after 7,680 updates at width 1024. At 512 the ranking differed between segments. Large gaps to Dense remain at both widths. The optimal training rates are still open.

## Rescaling the step along a fixed direction

Let $D$ be the width, $A=4096$ the Atom count per matrix and $s=D/256$. The baseline uses $\eta_b=10^{-3}/s$ and $\lambda_b=1$. Ordinary parameters retain $\eta_b$ in all cases. Only the six Atom tables in the three FFN expansion and contraction pairs change rates.

For effective weight Jacobian $J_W$, write $G$ for the diagonal of its Gram matrix. The elementwise CSTAdam proposal uses the current absolute gradient as $v_{\rm rms}$ on the first update and the previous bias-corrected RMS thereafter for the positive penalties here.

$$
q=\frac{-\hat m}{v_{\rm rms}+\epsilon+\eta\lambda G},
\qquad \delta\theta=\eta q,\qquad G=\operatorname{diag}(J_W^\top J_W).
$$

Holding state and gradient fixed, $\eta'=k\eta$ and $\lambda'=\lambda/k$ give $q'=q$ and $\delta\theta'=k\delta\theta$ exactly in real arithmetic. This identity applies before rounding. Separate training trajectories acquire different states and histories.

For the rate-only control, write $B_i=v_{{\rm rms},i}+\epsilon$ and $P_i=\eta\lambda G_i$ at baseline. For $k>1$, the multiplier for a nonzero coordinate update is

$$
\frac{\delta\theta'_i}{\delta\theta_i}
 = k\frac{B_i+P_i}{B_i+kP_i}\in[1,k].
$$

It approaches one when the penalty dominates. Different multipliers across coordinates can also rotate the proposal.

## A second derivation from initialization

We developed this explanation after choosing the rule from the earlier first-step measurements. It gives sufficient design conditions for the exponents.

At balanced initialization the output dimension is $b=cD$ with $c=4$ for expansion and $c=1$ for contraction. Each Atom has $|a_0|=\sqrt{cD/(3A)}$ and the two angles start at zero. The Split Fourier metric diagonal for amplitude, center, angle, center and angle is then $(1,a_0^2,a_0^2,a_0^2,a_0^2)$.

On the first update $|\delta a|=\eta |g_a|/(|g_a|+\epsilon+\eta\lambda)\leq\eta$. Consider keeping two quantities fixed within each projection type at fixed $A$.

- $\eta/|a_0|$ bounds the relative amplitude change on that update.
- $\eta\lambda a_0^2$ is the additive term in the four geometry denominators at initialization.

Relative to width 256, $|a_0|$ scales as $\sqrt{s}$. The first condition gives $\eta/\eta_0=\sqrt{s}$. The second then gives $(\eta/\eta_0)(\lambda/\lambda_0)s=1$, hence $\lambda/\lambda_0=s^{-3/2}$. The baseline already satisfies the second condition. The paired rule adds the first while preserving the same $\eta\lambda$ as the baseline **at each width**.

These are choices of quantities to preserve. The data can still change the fraction of the bound actually used. In the baseline CPU probe, the average table RMS of the amplitude step divided by its rate rose from 0.406 to 0.584 between widths 256 and 1024. The output calculation below tests the combined effect of all coordinates.

## Checking the exponent with the FFN Jacobian

For fixed block input $X$, write $F=V\,\mathrm{GELU}(UX)$ with FFN expansion $U$ and contraction $V$. Let $\dot U=J_U q_U$ and $\dot V=J_V q_V$. Then

$$
J_Fq=\dot V\,\mathrm{GELU}(UX)
+V\left[\mathrm{GELU}'(UX)\odot(\dot U X)\right].
$$

Let $H_D$ denote the mean over blocks of $\mathrm{RMS}(J_F q)$. The first-order change in output is $\eta H_D$. A target change $\tau$ gives $\eta_{\rm Atom}\simeq\tau/H_D$. Computing $H_D$ requires inputs and gradients at each width.

We checked the hypothesis from the first update of seed 846007 in the [previous setup](split-4096-20261226.md) on CPU seeds 846024–846026. The two additional widths were 384 and 768. Using the first training batch and FP32 gradients, we computed directional derivatives of both Split Fourier wave factors and GELU in FP64. Log-log slopes of $H_D$ across five widths were −0.494, −0.470 and −0.502 by seed. Block-averaged cosine similarity between the expansion and contraction terms ranged from 0.717 to 0.836.

Approximating $H_D\propto D^{-1/2}$ over this range gives a baseline output change proportional to $D^{-3/2}$. The compensating candidate has $k=s^{3/2}$.

$$
\eta_{\rm Atom}=10^{-3}\sqrt{s},\qquad
\lambda=s^{-3/2}.
$$

| Width | $H_D$ | Base change | Rate only | Paired | Paired next-batch CE drop |
|---:|---:|---:|---:|---:|---:|
| 256 | 2.6714 | 0.0026718 | 0.0026718 | 0.0026718 | 0.02012 |
| 384 | 2.1259 | 0.0014169 | 0.0021568 | 0.0026041 | 0.02376 |
| 512 | 1.8229 | 0.0009141 | 0.0018235 | 0.0025772 | 0.02561 |
| 768 | 1.5253 | 0.0005117 | 0.0014750 | 0.0026414 | 0.03041 |
| 1024 | 1.3536 | 0.0003286 | 0.0012274 | 0.0027091 | 0.03568 |

These are three-seed means. For one FFN-only update the output change averages RMS displacements over three blocks, keeping each block input fixed. The next training batch shares no bytes with the first. Rate-only uses the same $\eta_{\rm Atom}$ with $\lambda=1$. The three rules coincide at width 256.

At 1024 the proposed rate is eight times baseline. Relative to the baseline mean, the measured output change grew by 3.74× with the rate alone and 8.24× with paired scaling. FP32 storage and the nonlinear output map can change the ratio from its value for the unrounded parameter proposal. Paired scaling gave a larger next-batch CE drop than the rate alone in all 12 fixed-count comparisons above width 256.

- Predicting from the width-256 change alone at widths 384 and 768 gave 2.35% mean absolute relative error for the baseline power law and 2.46% for paired scaling (six comparisons each).
- The first-order Jacobian prediction using the actual gradients at each width had 0.033% mean absolute relative error for paired scaling (12 cases excluding 256). This is a local check conducted after observing the finite steps.
- Mean $H_D\sqrt{D/A}$ by width ranged from 0.644 to 0.677 at 4,096 Atoms. At width 512 this quantity was 0.614, 0.644 and 0.716 for counts 2,048, 4,096 and 8,192. These results leave the count dependence and optimal training rate open.

[First updates](split-ffn-lr-20261226-probe.csv) · [Directional derivatives](split-ffn-lr-20261226-jacobian.csv)

## Validation after 7,680 updates

[Historical controls](split-ffn-lr-20261226-controls.csv) and [four new fits](split-ffn-lr-20261226-measures.csv) use seed 846007 and matched batch order. A win requires lower final validation CE in nats per byte on both prefix and tail. The target is at most +0.02 above Dense on both. The two rightmost columns show the increase in prefix CE after resetting all six FFN matrices to initialization or zeroing the FFN residual outputs. We restored the weights and checked the original scores after intervention.

| Width | Rule | Atom rate | λ | Prefix CE | Tail CE | Reset effect | Removal effect |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | Dense | — | — | 1.44013 | 1.43704 | +1.13697 | +1.13999 |
| 512 | Base | 0.0005 | 1 | 1.54952 | 1.53951 | +0.00318 | +0.02450 |
| 512 | Rate only | 0.0014142 | 1 | 1.55089 | 1.54309 | +0.04801 | +0.08842 |
| 512 | Paired | 0.0014142 | 0.353553 | 1.55094 | 1.53946 | +0.16727 | +0.23694 |
| 1024 | Dense | — | — | 1.42403 | 1.41942 | +1.03812 | +1.03875 |
| 1024 | Base | 0.00025 | 1 | 1.53127 | 1.52114 | -0.00061 | +0.00649 |
| 1024 | Rate only | 0.002 | 1 | 1.52949 | 1.52163 | -0.00148 | +0.00409 |
| 1024 | Paired | 0.002 | 0.125 | 1.52561 | 1.51438 | +0.20684 | +0.27614 |

- At width 1024, paired scaling reduced prefix and tail CE by 0.00566 and 0.00676 against baseline and by 0.00388 and 0.00725 against rate only. Rate only improved the prefix by 0.00178 and worsened the tail by 0.00049 against baseline. At a matched rate of 0.002, resetting the FFN changed prefix CE by −0.00148 at λ=1 and +0.20684 at λ=0.125. We did not vary λ alone at the original rate.
- At width 512, paired scaling increased reliance on the FFN, with a prefix regression of 0.00143 and a tail improvement of just 0.00005 against baseline. Both widths missed the Dense target.
- In an additional check, paired scaling beat rate only on 84 of 124 tail blocks of 8,192 targets each at width 512 and 97 of 124 at 1024. Median paired minus rate-only differences were −0.00365 and −0.00781, respectively. These blocks partition one evaluation per fit and cannot estimate variation across training seeds.

The width-256 anchor already trailed Dense by +0.13193 on the prefix. Matching this initial change across widths leaves the appropriate target magnitude, direction quality, capacity and subsequent dynamics unresolved. Degradation after removing an FFN measures dependence on the branch. It cannot establish a gain in validation quality.

## Conditions and reproduction

[Registration and source, data and result digests](../src/cst_research/studies/split-ffn-lr-20261226.json). WikiText-103 raw v1 from the [parent experiment](split-width-ada-20261226.md). Each update uses 24 × 64 targets. The disjoint validation segments contain 131,072 and 1,015,808 targets. These exploratory comparisons reuse validation data and do not touch test data. CSTAdam transports the first moment only. All arms have zero weight decay. The explicit FP32 spectral-weight selector was used for the new training runs. Separate CPU probes use training data from other seeds. Training uses one seed per condition.

Job flr26 used an RTX 6000 Ada, PyTorch 2.9.1+cu128 and Triton 3.5.1. The four new fits took 16.35–62.16 ms per update with 1.01–1.69 s setup, 257.8–564.6 MiB peak allocated and 344.0–722.0 MiB peak reserved. Synchronized complete-step timing excludes the first ten updates and evaluation. Peak memory includes setup and in-training evaluation, before checkpoint reload. Historical timings are descriptive.

Set TORCHCST_ROOT to the registered source and provide train.npy, validation.npy and tail.npy in data/. Use an empty output directory. CPU probes used PyTorch 2.13.0. The report reads committed tables when invoked without arguments.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/replay-flr26
mkdir -p "$out"
for i in 0 1 2 3
do
    python -m scripts.split_ffn_lr --index "$i" --out "$out/runs"
done
for seed in 846024 846025 846026
do
    python -m scripts.split_ffn_lr_probe --seed "$seed" --out "$out/probe$seed.csv"
    python -m scripts.split_ffn_lr_probe --seed "$seed" --jacobian --out "$out/jac$seed.csv"
done
python -m scripts.split_ffn_lr_report --cpu "$out" --runs "$out/runs" --out "$out"
PYTHONPATH=src python -S -m scripts.split_ffn_lr_report
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
~~~

# Inverting the FFN response before training

English (canonical) | [日本語](split-ffn-inverse-20261226.ja.md)

At width 256, choosing an Atom rate of 0.008 first gave 28,416 Atoms per matrix. This met the prespecified mean validation margin in 7,680 updates on three fresh seeds. Both segments were within +0.02 nats per byte on two seeds. On the other seed the tail gap was +0.02180. Dense still achieved lower CE on both segments for every seed.

## Predict the integer count first

The [first-step analysis](split-ffn-transfer-20261226.md) asked how to pick a rate for a given count. Here we fixed round Atom learning rates and a target FFN branch displacement $\tau=0.1357110937$ before observing the new seeds. For width $D$ and fixed rate $\eta$, the fitted coefficients $b=0.7056169865$ and $c=0.01717527819$ give

$$
m_*=\frac{2(\tau/\eta)^2}{b+\sqrt{b^2+4c(\tau/\eta)^2}},\qquad
m=\operatorname{round}(m_*),\qquad
A=mD,\qquad
\lambda=\frac{0.000125}{\eta}\sqrt{\frac{m}{112(D/256)}}.
$$

$A$ applies to each of six FFN matrices. Select $m$ first and set λ from the rounded count. A rate and penalty that are specified independently might require different counts. The rounded candidate is conditional on this product rule and the balanced initialization. The other weights use Adam with rate $0.001(256/D)$. Both rates and λ remain constant throughout each fit.

## Finite first updates

For each of the [54 CST cases and nine Dense controls](split-ffn-inverse-20261226-first.csv) we isolated an FFN update and measured the average of the three RMS branch displacements at fixed inputs. The table averages the three widths 256, 512 and 1024 and three fresh seeds 846071–846073. Rounding error is the fractional change of the prediction from rounding $m_*$. Mean and maximum errors compare finite FP32 steps with the fixed target. The last column is CE reduction on a second disjoint training batch, in nats per byte. A greater reduction is favorable on that batch.

| η | Continuous m | Used m | Rounding error | Mean change | Mean error | Maximum | CE gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.008 | 110.520 | 111 | 0.38% | 0.13633 | 1.18% | 2.51% | 1.2953 |
| 0.010 | 85.029 | 85 | 0.03% | 0.13704 | 1.42% | 3.30% | 1.2962 |
| 0.016 | 47.361 | 47 | 0.58% | 0.13770 | 1.50% | 3.73% | 1.2840 |
| 0.024 | 27.246 | 27 | 0.63% | 0.13696 | 1.14% | 2.55% | 1.2622 |
| 0.032 | 17.788 | 18 | 0.78% | 0.13773 | 1.58% | 2.86% | 1.2534 |
| 0.064 | 5.607 | 6 | 3.88% | 0.14232 | 4.87% | 5.91% | 1.1619 |

The mean absolute error against the target was 1.95%, below the declared 5% guide. The maximum was 5.91%. Individually 49 of 54 fell within 5%. The corresponding mean error against the paired Dense step was 2.69%. The largest rounding effect came from rounding 5.607D to 6D. Dense reduced next-batch CE by 1.2963 on average.

## After 7,680 full updates at width 256

We also fixed three rates for full fits before viewing these measurements. The primary rate 0.008 is close to the [earlier success at 112D](split-ffn-112d-20261226.md) used to set the product scale. Width 256 was used for calibration. The seeds, integer counts and fitted models are new. Each CE is a three-seed mean. Gaps subtract Dense with the same seed, non-FFN initialization and batch order. The declared target requires **both mean gaps** to be at most +0.02. The right column counts seeds meeting both thresholds individually.

| Count | A | η | λ | Prefix CE | Tail CE | Prefix gap | Tail gap | Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | — | — | — | 1.45369 | 1.44735 | — | — | — |
| 111D | 28,416 | 0.008 | 0.0155551 | 1.46876 | 1.46118 | +0.01507 | +0.01383 | 2/3 |
| 85D | 21,760 | 0.01 | 0.0108896 | 1.47791 | 1.46874 | +0.02423 | +0.02139 | 0/3 |
| 47D | 12,032 | 0.016 | 0.0050609 | 1.50463 | 1.49421 | +0.05094 | +0.04686 | 0/3 |

Only 111D met the mean criterion. This is a tested sufficient setting under the declared rule. It does not identify a minimum. The smaller counts also use larger rates and different penalties. The contrast measures complete settings and does not isolate a causal effect of count. As a descriptive sensitivity check, dropping any one seed left the mean decision unchanged at all three counts.

The next table shows absolute CE for Dense and paired gaps for CST in prefix / tail order. [All fits](split-ffn-inverse-20261226-measures.csv) · [Paired differences](split-ffn-inverse-20261226-gaps.csv).

| Seed | Dense CE | 111D gap | 85D gap | 47D gap |
|---:|---:|---:|---:|---:|
| 846071 | 1.46155 / 1.45484 | +0.01248 / +0.00891 | +0.02124 / +0.01853 | +0.04432 / +0.03915 |
| 846072 | 1.44545 / 1.43868 | +0.01994 / +0.02180 | +0.03098 / +0.02975 | +0.05791 / +0.05708 |
| 846073 | 1.45405 / 1.44852 | +0.01280 / +0.01080 | +0.02046 / +0.01590 | +0.05058 / +0.04436 |

## Measurement scope

[Registration and hashes](../src/cst_research/studies/split-ffn-inverse-20261226.json). Job iv26 ran on a single RTX 6000 Ada 48 GB, SM 8.9, driver 570.86.15, PyTorch 2.9.1+cu128 and Triton 3.5.1. The three-block byte decoder uses expansion 4, WikiText-103 raw v1, 24 × 64 predictions per update, no weight decay, first-moment transport only, FP32 explicit spectral weights and no TF32. We checked the initial parameter identities, histories, saved Adam steps, rates, checkpoint hashes and reload. The two validation segments have 131,072 and 1,015,808 predicted bytes. They are disjoint but repeatedly used for research. Neither segment is a fresh test set.

Times below compare complete synchronized updates within the same job after ten warm-up updates, excluding evaluation. Setup includes initial validation. CUDA allocator peaks include setup and training validation, before final reload. All columns are three-seed means.

| Count | Parameters | ms/step | Setup s | Allocated MiB | Reserved MiB |
|---|---:|---:|---:|---:|---:|
| Dense | 2,510,336 | 1.77 | 0.51 | 147.37 | 178.00 |
| 111D | 1,789,952 | 21.55 | 0.89 | 160.62 | 190.00 |
| 85D | 1,590,272 | 16.97 | 0.87 | 156.83 | 184.00 |
| 47D | 1,298,432 | 10.14 | 0.81 | 151.31 | 178.00 |

111D used 54.2% of Dense FFN parameters and 71.3% of the full model parameters. It took 12.14 times as long per step on this explicit spectral path. Each standalone diagnostic took 0.015–1.712 s including initialization. Peak allocation was 118.8–969.2 MiB and peak reservation 168–1,244 MiB.

## Reproduction

Set TORCHCST_ROOT to the registered package checkout. Use train.npy, validation.npy and tail.npy under data/ and an unused output path. The first command calculates a count and penalty without running training. For example, width 512 with η=0.010 gives 43,520 Atoms per projection. That calculation does not establish a final validation gap at width 512.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
python -S -m scripts.split_ffn_inverse --width 512 --eta 0.010
out=evidence/iv26-replay
mkdir -p "$out"
study=split-ffn-inverse-20261226
python -m scripts.split_ffn_inverse --out "$out/first"
for i in $(seq 0 11)
do
    python -m scripts.split_ffn_matrix --study "$study" --index "$i" --out "$out/runs"
done
python -S -m scripts.split_ffn_matrix_report --study "$study" --runs "$out/runs" --out "$out"
python -S -m scripts.split_ffn_inverse_report --first "$out/first" --out "$out"
python -S -m scripts.split_ffn_inverse_report
PYTHONPATH=src python -S -m unittest discover -s tests -p test_split_ffn_inverse.py -v
python -m cst_research validate --json
~~~

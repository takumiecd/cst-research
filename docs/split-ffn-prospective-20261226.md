# Do counts chosen from a target produce the intended finite update?

English (canonical) | [日本語](split-ffn-prospective-20261226.ja.md)

**For the 36 paired cases above 140D, mean absolute relative error fell from 5.29% to 2.06%.** The revised count met both predeclared criteria. It landed within 5% of the target on 34 of those 36 pairs and on 74 of all 81. This measures the change in FFN output on the first update. Validation loss after training is a separate question.

## Selecting counts without gradients from the new seeds

We fixed 11 Atom learning rates, the target $\tau=0.1357110937$ and the two inverse formulas before using seeds 846101–846103 on the GPU. For each rate, solve for the positive continuous multiplier $m$ satisfying $\eta\widehat H(m)=\tau$ with the [two-point rule](split-ffn-inverse-20261226.md) and the [three-point response with measured amplitude damping](split-ffn-response-20261226.md). Round each multiplier to the nearest integer. Set $A=mD$ Atoms per FFN matrix. Each method sets $\lambda=0.000125\sqrt{m/(112(D/256))}/\eta$ at its own rounded count. We compare whole settings. Rates and the target are common. The penalties need not match.

Keep all width-rate pairs where both settings fit the full FFN parameter budget $5m\leq4D$. Of 33 pairs, 27 were eligible. Each used three seeds. On nine of those 81 paired cases the counts and penalties coincided. The two sides share one measurement there. Together with nine Dense controls the job measured 162 finite first updates. The comparison uses actual training batches, with the non-FFN parameters held fixed, and averages the three FFN output-change RMS values at the original block inputs. No new validation data or long trajectories are included.

## Paired errors

For the 36 large-count pairs both predicted multipliers exceed 140. We required a lower mean absolute fractional error from $\tau$ than the old curve and a mean at most 5%. We also report smaller counts and all pairs. Counts in the last column are paired outcomes for the new method. Ties include exact reuse.

| m | n | Old | New | Old max | New max | Old ≤5% | New ≤5% | Better / tie / worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5–773 | 81 | 4.02% | 2.26% | 16.19% | 6.51% | 55 | 74 | 52 / 9 / 20 |
| >140 | 36 | 5.29% | 2.06% | 16.19% | 5.94% | 20 | 34 | 27 / 0 / 9 |
| ≤140 | 45 | 3.01% | 2.42% | 7.87% | 6.51% | 35 | 40 | 25 / 9 / 11 |

The largest reduction occurred at η = 0.0016, where only width 1024 was eligible. The new rule used 773D instead of 627D, or 791,552 instead of 642,048 Atoms per projection. Mean error fell from 13.95% to 2.90%. At η = 0.0064 the error rose slightly, from 1.90% to 2.02%. Each pair compares settings with identical input order. Multiple rates share one seed and its batches.

## Rounding and counts

Rounding error is the absolute relative error of each prediction at its rounded multiplier. The measured errors in the last columns include this effect. The counts apply to each of the six matrices. At width $D$, multiply the listed multipliers by $D$.

| η | Widths | Old m | New m | Old rounding | New rounding | Old error | New error | New max |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0016 | 1024 | 627 | 773 | 0.00% | 0.00% | 13.95% | 2.90% | 5.74% |
| 0.002 | 1024 | 498 | 589 | 0.07% | 0.04% | 11.48% | 2.40% | 4.47% |
| 0.003 | 512 / 1024 | 325 | 361 | 0.07% | 0.08% | 7.34% | 1.85% | 3.73% |
| 0.004 | 512 / 1024 | 239 | 256 | 0.06% | 0.09% | 4.85% | 1.57% | 3.36% |
| 0.005 | 256 / 512 / 1024 | 188 | 195 | 0.20% | 0.21% | 2.67% | 2.19% | 5.94% |
| 0.0064 | 256 / 512 / 1024 | 143 | 145 | 0.27% | 0.00% | 1.90% | 2.02% | 4.67% |
| 0.008 | 256 / 512 / 1024 | 111 | 110 | 0.38% | 0.32% | 1.90% | 1.80% | 4.10% |
| 0.01 | 256 / 512 / 1024 | 85 | 84 | 0.03% | 0.18% | 2.79% | 2.19% | 5.46% |
| 0.016 | 256 / 512 / 1024 | 47 | 46 | 0.58% | 0.16% | 2.90% | 1.79% | 3.98% |
| 0.032 | 256 / 512 / 1024 | 18 | 18 | 0.78% | 1.27% | 2.37% | 2.37% | 5.61% |
| 0.064 | 256 / 512 / 1024 | 6 | 5 | 3.88% | 4.59% | 5.09% | 3.96% | 6.51% |

At η = 0.064 the new rule rounds to 5D. Its predicted rounding error alone was 4.59%. All three widths at seed 846101 missed the 5% target here. The largest new error was 6.51% at width 512 for that seed and rate. At η = 0.008, the new estimate of 110D gave 1.80% mean error and a maximum of 4.10% over nine cases.

## Other measurements

Dense errors use the corresponding Dense update as denominator for the observed change ratio. Gains are mean CE reductions in nats per byte on the second training batch following the isolated FFN update.

| m | Old rounding | New rounding | Old Dense error | New Dense error | Old gain | New gain | Gain difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5–773 | 0.69% | 0.76% | 3.73% | 1.77% | 1.30868 | 1.31563 | +0.00695 |
| >140 | 0.15% | 0.08% | 4.90% | 1.46% | 1.37329 | 1.42067 | +0.04738 |
| ≤140 | 1.13% | 1.30% | 2.79% | 2.02% | 1.25700 | 1.23160 | -0.02540 |

| Width | m | n | Old target error | New target error | Old Dense error | New Dense error | New target max |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | >140 | 6 | 2.66% | 3.31% | 1.49% | 1.49% | 5.94% |
| 256 | ≤140 | 15 | 3.21% | 2.72% | 2.33% | 1.92% | 6.02% |
| 512 | >140 | 12 | 4.31% | 1.11% | 4.08% | 1.17% | 3.40% |
| 512 | ≤140 | 15 | 2.50% | 2.08% | 2.73% | 1.94% | 6.51% |
| 1024 | >140 | 18 | 6.83% | 2.29% | 6.58% | 1.65% | 5.74% |
| 1024 | ≤140 | 15 | 3.32% | 2.46% | 3.30% | 2.19% | 5.21% |

The large-count subgroup at width 256 worsened from 2.66% to 3.31%. The parameter filter admits different rates by width. Restricting this subgroup to the two rates present at all widths, 0.005 and 0.0064, gives 2.17% to 1.03% at width 512 and 2.02% to 1.97% at 1024. This last restriction is descriptive. The mean second-batch gain increased by 0.04738 for large counts and decreased by 0.02540 for small counts. Neither result identifies the best count for a full fit.

## Execution and reproduction

[All finite measurements](split-ffn-prospective-20261226-finite.csv) · [All pairs](split-ffn-prospective-20261226-pairs.csv) · [Registration and hashes](../src/cst_research/studies/split-ffn-prospective-20261226.json). We kept the three-block byte decoder, WikiText-103 raw v1 training data, 24 × 64 predictions, fourfold expansion, balanced Split Fourier initialization, first-moment transport and zero weight decay. The Dense step used Adam with learning rate $0.001(256/D)$.

The complete run used explicit FP32 spectral weights on one RTX 6000 Ada, TF32 disabled. The first launch stopped during CUDA compilation after one Dense probe. We retained that attempt separately and restarted the same plan from row zero. All 162 updates passed the parameter check with both absolute and relative tolerances of 2 × 10⁻⁶. At most 0.115% of center coordinates stayed unchanged within any one CST case. Peak allocated and reserved memory reached 2,866 and 3,136 MiB, respectively. The median diagnostic took 0.423 s. The first CST case took 46.27 s including startup. These timings include checks.

Set TORCHCST_ROOT to the registered source, supply data/train.npy and use an unused output path.

~~~bash
export PYTHONPATH="$PWD:$PWD/src:$TORCHCST_ROOT/src"
out=evidence/pv26-replay
mkdir -p "$out"
python -S -m scripts.split_ffn_prospective
python -m scripts.split_ffn_prospective --out "$out/runs"
python -S -m scripts.split_ffn_prospective_report --runs "$out/runs" --out "$out"
python -S -m scripts.split_ffn_prospective_report
PYTHONPATH=src python -S -m unittest discover -s tests -p test_split_ffn_prospective.py -v
python -m cst_research validate --json
~~~

# Split Fourier FFN amplitude at initialization

English (canonical) | [日本語](split-ffn-amplitude-20261226.ja.md)

**With D = 256, 8D expansion and 4D contraction cleared the exploratory 80% target on three additional seeds.** For a 90% target, 32D and 4D cleared it. These are checks of initial motion and signal scale. We have no trained loss for those asymmetric models.

## How much motion is retained?

We measured the fraction of position coordinates retaining at least half of the first Adam update coefficient with the movement penalty applied. This threshold and the 80% target are diagnostic choices. The first four rows reproduce the initial states from the [count comparison](split-ffn-count-20261226.md). The remaining rows use different seeds. Numbers are means over seeds. RMS is the output of the FFN branch before the residual addition.

| Expansion / contraction | Expansion amplitude | Contraction amplitude | Expansion fraction | Contraction fraction | Output RMS |
|---|---:|---:|---:|---:|---:|
| 7D / 7D | 0.4364 | 0.2182 | 80.17% | 94.89% | 0.1990 |
| 14D / 14D | 0.3086 | 0.1543 | 85.85% | 96.45% | 0.1986 |
| 28D / 28D | 0.2182 | 0.1091 | 90.00% | 97.50% | 0.1988 |
| 56D / 56D | 0.1543 | 0.0772 | 92.88% | 98.23% | 0.1966 |
| 4D / 4D | 0.5774 | 0.2887 | 74.42% | 93.33% | 0.1983 |
| 8D / 4D | 0.4082 | 0.2887 | 81.90% | 93.46% | 0.1985 |
| 12D / 4D | 0.3333 | 0.2887 | 85.21% | 93.36% | 0.1993 |
| 32D / 4D | 0.2041 | 0.2887 | 90.91% | 93.48% | 0.1979 |

## Estimating a conditional ceiling

At balanced initialization the local metric diagonal for each center coordinate is a². Holding the effective weight gradient and the Atom directions fixed, the position derivative scales linearly with amplitude. Write uᵢ = |gᵢ| / |a| at the measured nonzero amplitude. With Atom rate η = 0.016, λ = 1/64 and Adam ε = 1e−8, the coefficient ratio to the same initial gradient without the added term is

$$
R_i(a)=\frac{|a|u_i+\epsilon}{|a|u_i+\epsilon+\eta\lambda a^2},
\qquad
R_i(a)\geq \tfrac12
\iff
|a|\leq\frac{u_i+\sqrt{u_i^2+4\eta\lambda\epsilon}}{2\eta\lambda}.
$$

This holds for the first update with bias-corrected second moment gᵢ². Changing the forward pass can change uᵢ. A zero gradient gives no movement whatever the coefficient. The two center coordinates are counted separately from phase. This ratio is local to a coordinate and cannot bound the total change in effective weights.

Each of 12 initializations uses 8 training batches at unchanged parameters. Pool the two centers, 3 blocks and batches within each projection and initialization. For target fraction p take the (1−p) quantile of the ceilings. Take the median across the 12 estimates, giving each model equal weight. The target changes the estimates substantially.

| Target | Expansion ceiling | Contraction ceiling |
|---|---:|---:|
| 70% | 0.676 | 1.367 |
| 80% | 0.440 | 0.887 |
| 90% | 0.216 | 0.435 |

With A Atoms on distinct initial cells and b outputs, a² = b/(3A). For equal row energy of 1/3 the required whole fan-in is at least `ceil(1/(3 a_max²))`. This gives 2 and 1 per row at 80%, and 8 and 2 at 90%. Multiplying by the two output widths 4D and D gives the counts. We also impose a separate floor of 4D on contraction to cover all hidden units at initialization. Its amplitude at that floor is already 0.289. The larger extrapolated contraction ceiling of 0.887 is outside the range of this balanced grid with every row covered. Real inputs need not be isotropic, so we measured the actual branch RMS in the table.

## Limits during training

The [7D study](split-ffn-lambda-20261226.md) provides late evidence. At step 7,680, fixing the numerator and stored second moment for the next proposal, the fractions retaining half were 37.38% and 51.10% at λ = 1/64. At λ = 1/256 they rose to 85.58% and 86.39%, yet mean validation CE increased from 1.53513 to 1.54915 on the prefix and from 1.52668 to 1.53702 on the second slice. These fractions include both phases as well as centers. They come from 1 minus the fraction above half penalty share in the archived geometry summaries. After the first update the positive-penalty denominator uses the previous second moment and the center metric depends on phase. There is no late amplitude cutoff here. A motion screen alone cannot select the best model or identify a minimum count for matching Dense.

## Reproduction

Use the pinned [parent runtime](split-ffn-count-20261226.md) on the Python path. Single-thread CPU, WikiText-103 training bytes only, 24 contexts of 64 predictions. Seeds 846007–846009 reproduce the 12 initialization hashes, batch orders and first branch RMS values. Seeds 846010–846012 check the neighboring plans at 80%. The 90% check was added after examining the reference gradients. No optimizer steps or new validation or test evaluations were performed. The late comparison uses the existing 7D summary because the checkpoint host was unavailable. Full late statistics at other counts remain unverified.

```bash
python -m scripts.split_ffn_amplitude --train data/train.npy --output evidence/frozen-ffn.csv
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
```

The [registration](../src/cst_research/studies/split-ffn-amplitude-20261226.json) includes hashes of the original and replay scripts. The [measurements](split-ffn-amplitude-20261226-measures.csv) combine 42 rows from the original script with 6 from the 90% check. The replay script adds input checks and includes both stages. Two cases at 7D / 7D and 8D / 4D reproduced every recorded value in the original rows for their respective first seed.

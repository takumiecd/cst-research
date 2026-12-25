# Learning rate and movement penalty in Split Fourier FFNs

English (canonical) | [日本語](split-ffn-lambda-20261226.ja.md)

**At a fixed Atom learning rate, a weaker λ improved the standard FFN. The effect of the learning rate itself depended strongly on λ.** In the [previous comparison](split-ffn-init-20261226.md) both changed together. We kept the objective and initial signal fixed within each contrast and varied the two settings separately. Halving λ from each previous setting improved both validation slices for all nine standard pairs. The result depended on the start when we tried the same change on two ways of preserving post-GELU RMS.

## Standard balanced initialization

Entries are final validation CE on the prefix / second slice, in nats per byte, averaged over three seeds. Lower is better. η affects only the Atom tables. λ penalizes movement of the effective matrix.

| λ | η = 0.001 | η = 0.004 | η = 0.016 |
|---:|---:|---:|---:|
| 1 | 1.60442 / 1.59292 | 1.60422 / 1.59095 | 1.60053 / 1.58625 |
| 1/2 | 1.59625 / 1.58654 | 1.59117 / 1.57830 | 1.58569 / 1.57368 |
| 1/4 | 1.59169 / 1.58013 | 1.57502 / 1.56305 | 1.56999 / 1.55826 |
| 1/8 | 1.58533 / 1.57252 | 1.56232 / 1.55025 | 1.55897 / 1.54448 |
| 1/16 | 1.58207 / 1.56831 | 1.55345 / 1.54107 | 1.54817 / 1.53444 |
| 1/32 | 1.57439 / 1.56676 | 1.55167 / 1.53856 | 1.54184 / 1.53028 |
| 1/64 | 1.57637 / 1.56576 | 1.54576 / 1.53498 | 1.53513 / 1.52668 |
| 1/256 | 1.57144 / 1.56028 | 1.54392 / 1.53040 | 1.54915 / 1.53702 |

**How much can λ alone recover?** Starting at η = 0.001 and λ = 1, raising just η to 0.016 reduced mean prefix CE by 0.00389. The two validation slices agreed on an improvement for two seeds. Reducing just λ to 1/16 cut CE by 0.02235, with all three seeds improving on both slices. Changing both reduced CE by 0.05625. Once λ was 1/16, the same increase in η gained 0.03390. The difference in rate effects was −0.03001 on the prefix and −0.02720 on the second slice. All three paired differences had the same sign on both slices. Assigning the joint gain to the rate alone would overstate its effect at λ = 1.

**Where did the gains stop?** For η = 0.001 and 0.004 the lowest means in this grid occurred at the weakest λ tested. The optimum is unresolved there. For η = 0.016, each seed gave its lowest CE on both slices at λ = 1/64. Weakening further to 1/256 raised the mean by 0.01402 / 0.01034. Even the best of these 24 settings, 1.53513 / 1.52668, left a gap to the [Dense reference](split-width-ada-20261226.md), 1.45497 / 1.44635.

**Why run to the end?** At η = 0.016 the first FFN-only update reduced CE on the next training batch by 0.21801 at λ = 1/64 and 0.24371 at 1/256. The weaker setting also led at 1,920 updates on validation (1.77529 vs 1.78509). The order reversed by 3,840 updates and stayed reversed through 7,680. A larger first move does not by itself select a better setting.

## Halving the penalty at fixed learning rate

Each row pairs the same seed, initial tables, data order and η. The last column counts seeds with lower final loss on both validation slices. The first three contrasts were specified before the grid ran. The four GELU contrasts are a separate follow-up.

| Start | η | λ | Original CE | Half-λ CE | Change | Improved |
|---|---:|---:|---:|---:|---:|---:|
| `stock` | 0.001 | 1 → 1/2 | 1.60442 / 1.59292 | 1.59625 / 1.58654 | -0.00817 / -0.00638 | 3/3 |
| `stock` | 0.004 | 1/4 → 1/8 | 1.57502 / 1.56305 | 1.56232 / 1.55025 | -0.01270 / -0.01281 | 3/3 |
| `stock` | 0.016 | 1/16 → 1/32 | 1.54817 / 1.53444 | 1.54184 / 1.53028 | -0.00633 / -0.00416 | 3/3 |
| `gelu` | 0.001 | 1 → 1/2 | 1.59054 / 1.57846 | 1.58216 / 1.57339 | -0.00839 / -0.00507 | 2/3 |
| `gelu` | 0.016 | 1/16 → 1/32 | 1.53582 / 1.52834 | 1.53991 / 1.53067 | +0.00409 / +0.00233 | 1/3 |
| `gelu_fan` | 0.001 | 1 → 1/2 | 1.58924 / 1.57819 | 1.58270 / 1.57224 | -0.00654 / -0.00595 | 3/3 |
| `gelu_fan` | 0.016 | 1/16 → 1/32 | 1.54019 / 1.52925 | 1.54102 / 1.53019 | +0.00083 / +0.00094 | 1/3 |

At η = 0.001 both GELU starts improved on average. At η = 0.016 both got worse on average. For calibration, two seeds got worse on both slices and one got better. For the analytic start, one improved on both, one got worse on both and one was mixed. The analytic mean change is small relative to seed variation. The standard start at λ = 1/64 and calibrated start at 1/16 were close, differing by only 0.00069 / 0.00166 in their means. These results support separate comparisons for each start.

The start changes how much the FFN can already move. At η = 0.016 and λ = 1/16, the standard and calibrated starts had similar residual branch RMS (0.1990 and 0.1976). Under the same optimizer settings, their first FFN output changes had RMS 0.02455 and 0.05640, respectively. A similar initial output scale permits quite different first updates. For a position coordinate the initial diagonal is the squared Atom amplitude. Calibration increases the amplitudes of the expansion and decreases those of the contraction. This changes the cost of those movements in opposite directions. It also changes the gradients. The measurements do not isolate which change explains the final CE.

## How the settings differ

In a fixed optimizer state the implemented diagonal proposal for coordinate i is

$$
 \delta_i=-\frac{\eta\hat m_i}{v_i^{1/2}+\epsilon_{\rm Adam}+\eta\lambda D_i}
          =-\frac{\hat m_i}{(v_i^{1/2}+\epsilon_{\rm Adam})/\eta+\lambda D_i}.
$$

Here v is the bias-corrected second moment used in the denominator, and D is the per-Atom diagonal of the local matrix metric. With positive λ, step one uses the current second moment and later steps use the previous one. In this grid λ is strictly positive. The optimizer retains first-moment transport and does not transport the second moment.

At a fixed state, shrinking λ has the largest relative effect where the movement term dominates. Raising η has the largest relative effect where the Adam term dominates. Halving λ alone multiplies the magnitude by a factor between one and two for a nonzero update. Scaling η and λ inversely keeps the relative shrinkage unchanged at the same state. It does not make the resulting training trajectories proportional.

On the first step with finite gradients and zero initial history, every coordinate magnitude is at most η. This bound need not hold on subsequent steps. The direct λ formulation has no fixed global budget for the Frobenius norm of the matrix change.

Write $s_i = \eta\lambda D_i/(\sqrt{v_i}+\epsilon_{\rm Adam}+\eta\lambda D_i)$ for the share of the denominator due to the penalty. At the same state and with the same next gradient, the multipliers of the update coefficient are

$$
  R_i(\lambda/2)=\frac{1}{1-s_i/2},\qquad
  R_i(2\eta)=\frac{2}{1+s_i}.
$$

We computed the share from all 72 final states on CPU, verified the optimizer settings, and averaged the ratios over all 53,760 scalar coordinates and three seeds, giving each coordinate equal weight. The next gradient was not needed. A CPU test checked both ratios and the joint change against complete CSTAdam updates. At η = 0.016 and λ = 1 the mean share was 95.2%. The factors were 1.91× and 1.03×. At η = 0.001 and λ = 1/16 the share was 11.3%, with factors 1.06× and 1.81× respectively. These are local sensitivities of the update coefficient. Neither a norm ratio nor a loss gain can be inferred from their unweighted averages.

## Design and interpretation

We used the [same byte decoder and data](split-ffn-init-20261226.md) for both comparisons. Three pre-LN blocks, D = 256, eight heads, FFNs 256 → 1,024 → 256, 1,792 Split Fourier Atoms per matrix, six tables, 53,760 Atom scalars. Ordinary parameters used Adam at 0.001 throughout. There were 7,680 updates of 24 × 64 targets per fit on WikiText-103 raw v1. Seeds 846007, 846008 and 846009 had the same training order across settings within seed. We report mean cross entropy in nats per predicted byte on a validation prefix (131,072 targets) and a disjoint second slice (1,015,808 targets). Lower is better. The same three trained models per setting contribute to both slices. No test split was used.

- **Standard start.** Set η = 0.001 × k and λ = 1/d. The grid crosses k ∈ {1, 4, 16} with d ∈ {1, 2, 4, 8, 16, 32, 64, 256}. The nine d = k fits come from `init26` for k = 1 and 16, and `atom01` for k = 4. The other 63 fits ran in `cross26`. The primary contrasts specified before these runs were halving λ from 1/k at each rate and crossing the extremes of the learning rate with λ = 1 and 1/16. The other comparisons, including minima, are exploratory.
- **Post-GELU starts.** We chose this supplement after observing the three standard half-penalty contrasts. `gelu` calibrates the post-GELU RMS to the block input after layer normalization and the residual branch RMS to a Dense reference on the first 256 training bytes. `gelu_fan` uses Gaussian moments and fan counts, without calibration. For each method and k ∈ {1, 16} we compared λ = 1/k and 1/(2k). Twelve controls came from `init26` and `fan26`. Twelve new fits ran in `half26`. We did not select a separate best λ for either start.

The grids overlap in seeds and data. Counting paired wins describes consistency across these trials. It is not a test of statistical significance. This experiment cannot identify a universal optimum, the width exponent for Atom count or the outcome in attention layers. We kept the optimizer formula, first-moment transport, model size and public defaults unchanged.

## Evidence and replay

The [96 rows](split-ffn-lambda-20261226-measures.csv) list 72 standard fits followed by 24 supplementary fits. `index` restarts for the supplement. Use `job` and `trial` for measured run identity. `delta_prefix` and `delta_tail` subtract the same method, k and seed at d = k. Mid-training CE columns refer to the prefix. For `first_change` we average the RMS change of three FFN outputs at fixed inputs. `first_next_gain` is the reduction in CE on the next disjoint training batch after the isolated first FFN update. These CPU probes skip the ordinary parameters. The main fits update all parameters. Denominator statistics are available only for standard starts. The four projection and parameter columns are means of the penalty share.

The [registration](../src/cst_research/studies/split-ffn-lambda-20261226.json) identifies the runtime, frozen training launchers and hashes. The [replay](../scripts/split_ffn_lambda.py) uses the parent study's pinned source and `data/train.npy`, `data/validation.npy` and, for tail scoring, `data/tail.npy`. Use the parent's measured source checkout on the Python path. The first commands list rows, the next two perform CPU checks. The training and tail commands require CUDA. Measured checkpoints can also be inspected on CPU using [the sensitivity script](../scripts/split_ffn_sensitivity.py).

```bash
python -m scripts.split_ffn_lambda
python -m scripts.split_ffn_lambda --gelu
python -m scripts.split_ffn_lambda --index 66 --data data --first-step
python -m scripts.split_ffn_lambda --gelu --index 9 --data data
python -m scripts.split_ffn_lambda --index 66 --data data --train
python -m scripts.split_ffn_lambda --index 66 --data data --score-tail
python -m unittest scripts.test_split_ffn_init scripts.test_split_ffn_lambda
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
```

### Checks and measurement scope

We checked run identities, input order, initial state records, optimizer configuration, four validation checkpoints and both final slices. All 96 final weights reproduced the prefix CE exactly on reload. All 72 standard final states gave four disjoint parameter groups for sensitivity, covering every scalar once. The independent local CPU replay reproduced both first-step metrics exactly for all 96 rows. Three additional short CPU comparisons (standard η = 0.001 at λ = 1/16 and both GELU methods at η = 0.016 and λ = 1/32) matched the pilot model tensors, optimizer states and histories after three updates. We also verified scoring the complete second validation slice for the standard CPU pilot. Full training used the original launchers. The individual replay checks cover a subset of the full training procedure.

We used one NVIDIA RTX 6000 Ada 48 GB (SM 8.9), driver 570.86.15, PyTorch 2.9.1+cu128 and Triton 3.5.1, eager FP32, TF32 disabled. Setup including the first validation took 0.762–1.657 s. Synchronized complete updates including sampling, clearing gradients, forward, backward and optimizer took 3.083–3.237 ms on average per fit, excluding the first ten updates and validation. CUDA allocator peaks were 136.24–136.39 MiB allocated and 158–170 MiB reserved, including setup and in-training evaluation and excluding post-fit replay. These ranges span different jobs and serve only as resource records.

### Validation environments

With the study runtime the ten model and optimizer tests passed. The standard-library suite passed with 227 tests including 79 skips. With the older `ffn` dependency pinned by the project, 247 tests ran including 61 skips and the suite passed. If the research runtime is used for the entire historical suite, 23 old tests still call `CSTLinear(backend=...)` and encounter a TypeError. Their names match the baseline before this study. A separate check of the parent CSV originally treated `1.0` and `1` as different strings. It now checks exact numeric equality. This required no change to the measurements.

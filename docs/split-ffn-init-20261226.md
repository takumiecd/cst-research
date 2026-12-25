# Preserving the FFN signal while letting Split Fourier Atoms move

English (canonical) | [日本語](split-ffn-init-20261226.ja.md)

**The strongest signal-preserving result in this comparison came from setting the expansion and contraction scales separately.** Keep the residual branch at roughly the Dense scale, set the post-GELU RMS near one and let every Atom learn. Both training-data calibration and a calculation requiring no data improved on the standard start in all six seed and rate pairs on both validation slices. The calibrated result at the higher Atom rate was 1.53582 / 1.52834, still above the Dense result of 1.45497 / 1.44635.

## Final validation loss

Each cell is the mean over three seeds on the prefix / second slice. The unit is nat per byte. Lower is better. The first six rows are the main comparison, the rest are follow-ups. In this panel k scales the Atom learning rate and divides the movement penalty λ. Compare initializations **within a column**. A [paired grid](split-ffn-lambda-20261226.md) separates the two optimizer settings.

| Initialization or control | k = 1, λ = 1 | k = 16, λ = 1/16 |
|---|---:|---:|
| `stock` | 1.60442 / 1.59292 | 1.54817 / 1.53444 |
| `train_rms` | 1.60447 / 1.59048 | 1.54603 / 1.53502 |
| `xavier` | 1.58452 / 1.56977 | 1.54031 / 1.53035 |
| `he` | 1.56821 / 1.55734 | 1.54078 / 1.52897 |
| `gelu` | 1.59054 / 1.57846 | 1.53582 / 1.52834 |
| `per_unit` | 1.59937 / 1.59053 | 1.54352 / 1.53406 |
| `he_up` | 1.57146 / 1.56230 | 1.54176 / 1.53005 |
| `he_down` | 1.58077 / 1.56784 | 1.53785 / 1.52983 |
| `unique_pairs` | 1.60164 / 1.59124 | 1.54390 / 1.53351 |
| `mix` | 1.60151 / 1.58887 | 1.54189 / 1.53444 |
| `stock_locked` | 1.60654 / 1.59453 | 1.56382 / 1.55268 |
| `mix_locked` | 1.60580 / 1.59244 | 1.56298 / 1.55210 |
| `gelu_fan` | 1.58924 / 1.57819 | 1.54019 / 1.52925 |

The lowest main-panel mean at k = 1 used He scaling in both projections. It raised the initial branch RMS to 1.3481, far above the standard 0.1990. Applying it to the expansion alone gave 0.5530 and to the contraction alone 0.4859. With post-GELU calibration the RMS was 0.1976, and the formula-only variant gave 0.1981. The two post-GELU methods traded places across rates and seeds. Our CPU signal check across widths 128, 256, 512 and 1,024 found post-GELU RMS 0.978–1.007 and branch RMS 0.193–0.199 with the formula, using per-seed averages over three blocks. We measured learning outcomes for this formula only at width 256.

## Is a small-amplitude group freer?

Yes in coordinate space. For these initializations, a larger displacement of the small Atoms in coordinate space came with **a smaller change in their effective matrix**. Both comparisons below train all Atoms. After 7,680 updates, the last 3D group gave these means across six projections and three seeds.

| Atom rate | Amplitudes | Coordinate RMS | Matrix change from geometry | Total matrix change | CE increase on resetting 3D |
|---:|---|---:|---:|---:|---:|
| 0.001 | Standard | 0.0561 | 0.0735 | 0.1118 | 0.0101 |
| 0.001 | Split | 0.0760 | 0.0496 | 0.0882 | 0.0025 |
| 0.016 | Standard | 0.4428 | 0.5160 | 1.3081 | 0.6106 |
| 0.016 | Split | 0.5602 | 0.3113 | 1.2062 | 0.3193 |

The coordinate column is the RMS of the four non-amplitude fields minus their initial values. The matrix columns use the Frobenius norm of the difference for this 3D group divided by the initial norm of the entire 7D matrix. For geometry alone we replace only the coordinates, leaving the amplitudes at their initial values. For total change we use both final coordinates and final amplitudes. We used [FP64 materialization](../scripts/split_ffn_displacement.py) on CPU from the actual FP32 checkpoints. These are endpoint differences. They do not measure distance traveled along the trajectory or a sum of regularization terms.

The split reduced initial branch RMS from 0.1990 to 0.1975. At k = 16 the prefix gain of 0.0063 nat did not carry over to the second slice. At each k, just one of three seeds improved on both slices. When we held the first 4D fixed, the mixed model lost 0.0043 and 0.0211 nat on the prefix at k = 1 and 16 compared with the same mixed initialization trained in full. **All six paired comparisons worsened on both slices.** The fixed weights alone cannot hold the signal constant as the inputs evolve. This test also removes 30,720 moving scalars.

## What the optimizer can move

For this first step, let a be the signed amplitude and z one of the four remaining coordinates. In the balanced initialization the corresponding diagonal entry of the per-Atom metric is a². At a fixed effective-weight gradient let u be its contraction with the unit-amplitude derivative. Then g_z = au, and the first-step diagonal update obeys

\[
\delta z = \frac{-\eta au}{|au|+\epsilon_{\rm Adam}+\eta\lambda a^2}.
\]

A smaller amplitude can allow larger coordinate changes. Its effect on the matrix also depends on a. At fixed u, for positive λ, aδz approaches −u/λ as |a| grows. This is a single tangent coefficient at the first step. The full matrix change also involves other coordinates, amplitude updates and cross-Atom overlap. Treating the implemented diagonal penalty as a hard constraint on the total change would be incorrect.

At the same gradient of each up matrix, changing the stock amplitude by a factor √6 reduced the mean RMS of δz from 0.000455 to 0.000287. The RMS of aδz **increased** from 0.000199 to 0.000307. Here and in the group diagnostics, RMS values are averaged over projections and seeds. These are separate CPU probes.

### What the initial signal tells us

In earlier [HIGGS experiments](higgs-initialization-results.md), a chain of Polar/ReLU layers lost signal and responded well to calibration. In this residual decoder the stock FFN already gave a branch RMS of 0.1990, close to the Dense 0.1982. In a CPU probe, the RMS of the derivative at the normalized FFN input was 4.59 × 10⁻⁶ for both. Matching pre-GELU and branch RMS alone gave mixed final results. Matching **post-GELU** RMS to the input gave a more consistent improvement.

In separate first-step probes only the FFNs updated. With the stock effective weight and all other parameters frozen, the next training batch improved by 0.0103 nat under k = 1, by 0.1642 under k = 16, and by 0.9382 under unrestricted Dense Adam. Masking Dense gradients to the original 7D sites gave 0.0084. Calibrating after GELU at k = 1 gave 0.0216 with branch RMS 0.1976. None of the one-step scores is a validation result.

A separate end-to-end Dense fit starting at the stock CST effective matrices reached 1.4638 / 1.4526, close to the original Dense 1.4550 / 1.4464. This changes the degrees of freedom and optimizer together. We cannot attribute the remaining gap to a single cause.

### Two other controls

At k = 1, 1,428 of 1,685 pairs of initially identical signed up rows retained cosine similarity above 0.99 after training. The pairs were selected at initialization, pooled across three seeds and three blocks. At k = 16 none stayed above 0.99. Eliminating repeated supports reduced mean prefix CE by 0.0028 and 0.0043 respectively. The improvements were smaller on the second slice. Counting repeated rows alone does not explain the loss gap.

With stock initialization, changing λ from 1 to 10⁻¹⁰ at k = 1 reduced prefix CE from 1.6044 to 1.5698. At k = 16, changing λ from 1/16 to 10⁻¹⁰/16 increased it from 1.5482 to 1.5717. Setting λ to zero gave 1.5747 and 1.5705. The sign of the near-zero effect was consistent across seeds and both slices within each k. The separate [positive-penalty grid](split-ffn-lambda-20261226.md) varies one setting at a time.

## Execution and verification

All 111 fits finished. The [seed measurements](split-ffn-init-20261226-measures.csv) contain the validation curves, paired differences, group changes and resource measurements. The [motion table](split-ffn-init-20261226-motion.csv) contains the group means used above. In the first table, `reset_delta` and `remove_delta` are the increases in prefix CE after resetting the FFN weights to their initial values or zeroing the branch. Group columns `dz`, `da` and `undo` refer to coordinate displacement, amplitude displacement and the group-specific reset. Blank group fields indicate unmeasured quantities. `setup` is in seconds, `ms` is the synchronized time per complete update, and allocator peaks are in MiB. Dense has no Atom fields. Its differences use the k = 1 stock baseline.

| Job | Fits | Purpose |
|---|---:|---|
| `init26` | 36 | Six initializations at both settings |
| `pen26` | 30 | Near-zero, zero and He-specific penalty |
| `dense26` | 3 | Same initial effective weights in Dense |
| `roles26` | 12 | Scale one projection per block |
| `wire26` | 6 | Distinct hidden supports |
| `mix26` | 18 | Split amplitudes and freeze controls |
| `fan26` | 6 | Formula-only GELU initialization |

On one RTX 6000 Ada 48 GB, driver 570.86.15, PyTorch 2.9.1+cu128 and Triton 3.5.1, training used eager FP32 without TF32. Setup including initial validation took 0.974–1.783 s. Sampling, zeroing, forward, backward and optimizer after ten warmup updates took 1.784–3.313 ms per update, excluding evaluation. CUDA peak allocated and reserved were 136.39–147.37 and 158–180 MiB respectively, including setup and in-fit evaluation, excluding checkpoint replay. These are measurement ranges across different jobs and models. We did not use them to rank throughput.

We checked the data order, hashes, schedules and validation scores at four training steps. All final weights reloaded strictly with zero change in prefix CE. The stock trajectories reproduced the earlier scores at all four evaluations. On the training host the independent initialization replay matched all 666 matrix or Atom-table fingerprints. On a second CPU host with PyTorch 2.13.0 it matched 624. The differences involved data-calibrated and materialized matrices. Exact replay depends on the numerical environment. An initial displacement audit rejected a tuple serialized as a list. Comparing the complete metadata in the same JSON representation resolved it. All 24 checkpoint hashes for the group analysis matched. No training was repeated for that correction.

The registry gives hashes for the original archives, the separate replay and the two derived tables. The original runner came from cst-research `08662c0a` with the grouped optimizer and launchers identified there. The pinned torchcst runtime uses the same source as the merged `e5805484` on the measured paths.

## How the comparisons were run

This extends the [width study](split-width-ada-20261226.md) on WikiText-103 raw v1. The byte decoder has three pre-LN blocks, D = 256, eight attention heads, FFN width 1,024 and no FFN bias. Each of the six FFN matrices uses 1,792 Split Fourier Atoms. Attention, embedding and readout are Dense. A fit has 7,680 updates of 24 × 64 targets with seeds 846007–846009. All rows use the same byte sampling order within a seed. Neither calibration nor evaluation used the test set.

We compare end-of-run cross-entropy in nats per predicted byte. Lower is better. We reload each final checkpoint and evaluate a prefix of 131,072 predictions and a disjoint slice of 1,015,808 predictions from the same validation corpus. They are development measurements on the same models. They do not double the seed count.

Regular parameters use Adam at 0.001. In the main panel the Atom rate is 0.001 × k and the movement penalty is 1/k, with k equal to 1 or 16. First-moment transport is on and second-moment transport is off. Within each k, every initialization comparison keeps the optimizer fixed. Changing k changes both settings. The product of learning rate and penalty is constant at the same parameter state.

### Initial conditions

The balanced product grid covers distinct sites. Ideally each initial Atom selects one matrix entry. The signed amplitude magnitude in a matrix with A Atoms and m outputs is √(m/(3A)). Its squared Frobenius norm is m/3 up to floating-point error. This matches the mean energy of the bias-free reference Linear. It does not fix the output on any specific batch.

We fixed the six main conditions before fitting, after examining training signals. The first 256 TRAIN bytes, four nonoverlapping 64-byte contexts, supply scales only for the two calibrated methods. A separate 1,536-byte TRAIN window measures the resulting signal. Each calibration advances through the three blocks in forward order. There is no added gain during training.

| Name | Modification at initialization |
|---|---|
| `stock` | Balanced Split Fourier amplitudes |
| `train_rms` | Match the same-seed Dense pre-GELU and residual branch RMS, separately in each block |
| `xavier` | Multiply magnitude by √(6n/(n+m)) for input width n and output width m |
| `he` | Multiply both projections by √6 |
| `gelu` | Match post-GELU RMS to the input of the expansion, then match branch RMS to Dense |
| `per_unit` | Give each up row of degree h a magnitude 1/√(3h) per incoming Atom |

He and Xavier refer to the energy targets. All signs and centers remain unchanged. We did not call the Polar or rational cell-mass initialization API on Split Fourier. The activation remains GELU.

### Follow-up controls

- `he_up` and `he_down` change only one projection per block. `unique_pairs` changes the input centers of 512 Atoms per expansion, preserving signs and degrees. `materialized` starts a full Dense Adam fit from the stock effective matrices. It has 2,510,336 trainable parameters versus 991,232 for the unfrozen 7D decoder.
- `off` sets λ to zero. `tiny` uses λ = 10⁻¹⁰/k, retaining the previous second moment in the denominator from step two. Zero uses the current second moment. For He we also tested λ = 1/(6k). This restores the original initial penalty on positional entries but also lowers the amplitude penalty.
- `mix` gives the full 4D cycle a 1.25 multiplier and the last 3D a 0.5 multiplier. The identity 4 × 1.25² + 3 × 0.5² = 7 preserves total squared amplitude. `stock_locked` and `mix_locked` mask all gradients of the first 4D Atoms. The masked entries retain their storage and 30,720 fewer scalars can move. Group reset diagnostics replace just the selected rows at the end of training. These measure sensitivity in the trained network and are not additive contributions.
- `gelu_fan` uses a Gaussian calculation without a Dense calibration model. Let K(t) = E[GELU(tZ)²] for standard normal Z. A quarter of the expansion rows receive one Atom and three quarters receive two. For independent standard normal inputs, solve [K(a) + 3K(√2a)]/4 = 1. Seven incoming signed Atoms per output give b = √(K(1/√3)/21) as the contraction magnitude, targeting the reference branch second moment in expectation over signs. This gives a ≈ 1.10926 and b ≈ 0.07473. The input assumption is approximate.

For r = t²/(1+t²), integration by parts gives K(t) = t²[1/4 + asin(r)/(2π) + r/(π√(1+2t²))]. The replay checks this rule against independent numerical integration. The constants are specific to this geometry, activation and target.

### Replay and scope

The [registry](../src/cst_research/studies/split-ffn-init-20261226.json) identifies the runtime, measured consumers and evidence. The [replay](../scripts/split_ffn_init.py) reconstructs initial tables, groups and training conditions in a research script. Use the parent study's prepared arrays and pinned runtime. No public optimizer or default changed. List rows first. Index 87 denotes mixed amplitudes with all Atoms trainable at k = 1, seed 846007.

```bash
python -m scripts.split_ffn_init
python -m scripts.split_ffn_init --index 87 --data data
python -m scripts.split_ffn_init --index 87 --data data --train
python -m scripts.split_ffn_init --index 87 --data data --score-tail
python -m unittest scripts.test_split_ffn_init
PYTHONPATH=src python -S -m unittest discover -s tests -v
python -m cst_research validate --json
```

The replay indexes differ from launch order. The CPU tests use the study runtime. Historical optional FFN tests require the earlier runtime pinned in the project. The follow-ups were motivated by the first results, including the first seed, and are exploratory. These data cannot establish a universal optimum or a width law.

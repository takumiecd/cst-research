# How many Split Fourier Atoms does each projection need?

English (canonical) | [日本語](split-width-ada-20261226.ja.md)

[Results and measurements](split-width-ada-20261226-results.md)

We compare the validation loss of one group of CST projections at a time to a
Dense decoder of the **same width**. The loss gap is CST minus Dense, in nats
per predicted byte. A positive gap favors Dense. The models train on the same
number of sampled bytes. Their elapsed time and parameter budgets differ.

## Experiment

We use the [Split Fourier screen](split-screen.md) language task. The decoder
has three blocks, context 64, head dimension 32 and a GELU FFN with expansion
four. Each trial takes 7,680 Adam updates on batches of 24, totaling 11,796,480
next-byte targets sampled with replacement. The data come from WikiText-103
raw v1. We use the first 16,777,217 training bytes and no test data.

- At each width D in {128, 256, 512, 1024}, train Dense and replace Q/K, V/O
  or both FFN projections in all three blocks. Each arm changes six matrices.
  It retains the other layers and their initial weights. Each replaced matrix
  gets N = mD Atoms with m in {2, 4, 7, 12, 20, 32}. Use the balanced Split
  Fourier initializer, with a fixed seed per site. Replaced matrices use their
  native initializations.
- Each Atom has five trainable scalars. The retained fraction of the replaced
  weights is 5m/D in Q/K or V/O and 5m/(4D) in FFN. Thus a fixed m gives an
  increasingly small fraction at larger widths. Some small-width settings even
  exceed the Dense parameter count. These fractions do not measure the number
  of nonzero weights, allocated memory or arithmetic cost.
- Seed 846007 covers the 76-cell grid. Seeds 846008 and 846009 repeat Dense
  and 7D at every width except FFN at 1024, for 30 more trials. Each seed fixes
  the data stream across widths and arms. The 7D comparison checks repeatability.
  It does not estimate the minimum N.
- Use Adam for Dense and CSTAdam for the mixed model, movement penalty 1,
  first-moment transport on and second-moment transport off. Use eager FP32
  without TF32. Each width uses the same rate for all arms.

### Calibration and execution

The initial fixed rate 0.001 gave Dense losses of 1.5188, 1.4622, 1.5618 and
2.3861 in order of width. We stopped that sweep between trials. After seeing
this degradation we chose 0.001 × min(1, 256/D). Dense at 512 and 1024 then
reached 1.4401 and 1.4240 on seed 846007. Seven original, high-rate runs at
these widths stay outside the adjusted comparison. This is an exploratory
change. Relative performance can also depend on optimizer tuning, number of
heads and training tokens per parameter.

We used an RTX 6000 Ada 48 GB (SM 8.9), PyTorch 2.9.1+cu128, driver 570.86.15
and Python 3.13.11. The training implementation comes from cst-research
`08662c0ac65648cddf981798545634de7e45b7e6`. The torchcst archive is
[`f3cac41d`](https://github.com/takumiecd/torchcst/commit/f3cac41d50d5336900792eda7d6dc58d57a840c7).
The runtime sources match the merged `e5805484`. The
[registry](../src/cst_research/studies/split-width-ada-20261226.json) records
the original protocol hash and both runner hashes.

For the adjusted comparison, AUTO chooses spectral weight through 512² matrix
elements. Above that we request the exact spectral-weight FP32 implementation
explicitly. On 18 shapes and budgets we checked both plans against an FP64
reference for outputs, input gradients and Atom gradients. The largest relative
L2 error was below 2.7 × 10⁻⁶. Original AUTO runs on large shapes can also
differ in backend. Only the Dense comparison cleanly isolates the rate change.
Complete-step time includes batch sampling, forward, backward and optimizer
after ten warmup steps, excluding validation. Setup includes the initial
evaluation. CUDA allocator peaks include evaluation.

### Validation

The original validation prefix has 131,072 predictions. A second, fixed slice
of the same validation corpus uses zero-based byte offsets [131073, 1146882),
yielding 124 contiguous blocks of 8,192 predictions. We reload final weights
strictly and check prefix agreement within 10⁻⁵ nat and 10⁻⁴ accuracy before
scoring the 1,015,808 additional predictions. The slices do not overlap. They
share a corpus and the same fitted models. Neither the blocks nor the two
slices provide independent training replications.

## Interpreting scaling

For each arm and margin ε in {0.01, 0.02, 0.05}, mark a cell as passing when
its terminal gap is at most ε. Under a monotone response, the minimum Atom
budget lies in (largest failing N, smallest passing N]. A missing endpoint is
censored. If a larger budget fails after a smaller one passes we flag that
width as nonmonotone and decline to infer an exponent for that arm and margin.
For consistent data we ask whether **one** constant c > 0 can satisfy all four
intervals with N = cD^α, cD or cD log D. Endpoints on α are open. These are
compatibility constraints for one seed, with no statistical confidence level.

After inspecting both validation slices we added a sensitivity check. With
`--joint-buffer b`, a cell passes when both gaps are at most ε − b and fails
when both exceed ε + b. All other cells are left unclassified. Each fitted
model contributes at most one inequality. We tried b of 0, 0.001, 0.002,
0.005 and 0.01. These choices illustrate sensitivity to the margin. They are
unrelated to uncertainty in the training seeds, which remains largely unknown.

We also use a descriptive check added after the first 7D results. Divide N by
each proposed scaling function and take the base-two logarithm. Fit a
non-increasing loss-gap curve by isotonic regression on three widths, with
equal weight per cell. Interpolate linearly between knots, clamp outside the
observed range and count those queries. Predict the omitted width and rotate
through all four. Compare mean absolute errors for D, D log D, D^1.5 and D².
The reported minimum over α from 0 through 3 in steps of 0.025 uses those
same errors for selection. Delete one width at a time to check stability.
The secondary slice uses the original predictions unchanged. An exponent that
best aligns curves can differ from the exponent of the required Atom count.

## Reproduction

Use Python 3.11+, NumPy, PyArrow, PyTorch and the pinned torchcst sources.
From the repository root, set `WIKI_ARROW` to the cached raw Arrow directory
and `TORCHCST_ROOT` to the pinned checkout. Prepare into a fresh directory.
Listing rows and checking source identity do not train a model.

```bash
export PYTHONPATH="src:$TORCHCST_ROOT/src"
python -m scripts.prepare_split_width "$WIKI_ARROW" data-width
python -m scripts.split_width
python -m scripts.split_width --index 60 --verify-only
```

On an allocated CUDA device, run one index per process. The example is Q/K at
width 1024 and 7D. Supply a fresh output root for a new replay. The second
command scores the checkpoint from the first.

```bash
python -m scripts.split_width --index 60 --data data-width --out evidence/replay
python -m scripts.split_width --index 60 --data data-width --out evidence/replay --score-tail
```

The replay uses indices 0–105 in protocol order. Original job order differs.
For the scaling tools, use only the 72 non-Dense cells of seed 846007. Pair
each loss with the Dense run at the same width, rate and seed. Provide CSV
columns `seed,width,arm,mult,delta_ce,tail_delta_ce`. Never fill missing cells.

```bash
python -m scripts.split_width_limits "$GRID"
python -m scripts.split_width_limits "$GRID" --column tail_delta_ce
python -m scripts.split_width_limits "$GRID" --joint-buffer 0.005
python -m scripts.split_width_profile "$GRID" --tail
```

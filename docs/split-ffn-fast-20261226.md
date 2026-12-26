# FFN Atom counts across three decoder widths with a retained NUFFT weight

English (canonical) | [日本語](split-ffn-fast-20261226.ja.md)

**At 112D, 3 of the three widths met the mean loss criterion.** Widths within the margin were 256, 512, 1024. 6 of nine seed pairs met both individual cutoffs. These are differences from matched full Dense training, with a positive value favoring Dense.

| D | Atoms / projection | Prefix gap | Tail gap | Seeds | FFN share | Model share | ms / step | CST / Dense |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 4096 | +0.10151 | +0.09755 | 0/3 | 7.8% | 42.2% | 3.21 | 1.80× |
| 256 | 28D | +0.07545 | +0.07254 | 0/3 | 13.7% | 45.9% | 3.21 | 1.79× |
| 256 | 56D | +0.03972 | +0.03773 | 0/3 | 27.3% | 54.5% | 3.23 | 1.81× |
| 256 | 112D | +0.01817 | +0.01720 | 2/3 | 54.7% | 71.6% | 3.24 | 1.81× |
| 512 | 4096 | +0.09774 | +0.09958 | 0/3 | 2.0% | 36.7% | 7.14 | 1.12× |
| 512 | 28D | +0.06394 | +0.06418 | 0/3 | 6.8% | 39.8% | 7.35 | 1.15× |
| 512 | 56D | +0.03724 | +0.03934 | 0/3 | 13.7% | 44.2% | 7.54 | 1.18× |
| 512 | 112D | +0.01452 | +0.01511 | 2/3 | 27.3% | 53.1% | 8.34 | 1.31× |
| 1024 | 4096 | +0.11630 | +0.11566 | 0/3 | 0.5% | 34.7% | 24.63 | 1.17× |
| 1024 | 28D | +0.05510 | +0.05561 | 0/3 | 3.4% | 36.6% | 25.35 | 1.20× |
| 1024 | 56D | +0.02930 | +0.03321 | 0/3 | 6.8% | 38.9% | 25.96 | 1.23× |
| 1024 | 112D | +0.01548 | +0.01797 | 2/3 | 13.7% | 43.4% | 27.67 | 1.31× |

Times are median full-model update times. The last column is the median ratio of paired times against the Dense replays. Fractions refer to trainable scalars. CE gaps are in nats per predicted byte.

[45 fits](split-ffn-fast-20261226-measures.csv) · [36 paired gaps](split-ffn-fast-20261226-gaps.csv) · [Cell means and costs](split-ffn-fast-20261226-summary.csv) · [Threshold sensitivity](split-ffn-fast-20261226-thresholds.csv) · [21 cross-runtime pairs](split-ffn-fast-20261226-runtime.csv)

## Question and protocol

Will the same number of Atoms per unit width keep the FFN within a specified loss gap to a full Dense model? Job `fg26` restarts all 45 fits from initialization. It uses the [original budget design](split-ffn-budget-20261226.md) with one change to CST execution. The Split Fourier layer now synthesizes a weight using an approximate NUFFT and keeps it for the input gradient. The earlier spectral job stopped after 21 fits. Its overlapping scores are a separate runtime check. They do not increase the number of seeds.

Each decoder has three blocks, model width $D$, head width 32 and FFN width $4D$. Only the six FFN projections use CST. For each of $D=256,512,1024$ and seeds 846007, 846008, 846009, train full Dense, 4,096 Atoms per projection, $28D$, $56D$ and $112D$. With five scalars per Atom and $A=mD$, the FFN parameter fraction is $5m/(4D)$. Total model size includes the remaining Dense layers. The Dense and CST arms share non-FFN initialization and training draws. They have different FFN parameterizations.

Use 7,680 updates with 24 byte sequences of length 64 per batch on WikiText-103 raw v1. Rates stay fixed within each fit. The ordinary rate is $0.001(256/D)$. For Atoms use the [two-point initial displacement model](split-ffn-transfer-20261226.md)

$$
H(m)^2 = 0.7056169864999123m + 0.017175278189466237m^2,
\qquad
\eta = 0.13571109374364215/H(m),
\qquad
\eta\lambda = 0.000125\sqrt{(m/112)(256/D)}.
$$

CSTAdam uses the effective-weight movement penalty and transports only the first moment. Weight decay is zero. Changing $m$ also changes the Atom rate and penalty. This tests the combined recipe. The initial displacement equation by itself supplies no accuracy threshold.

## Decision rule

For each width subtract the same-seed historical Dense cross-entropy from each trained CST result. Average separately on 131,072 prefix targets and 1,015,808 disjoint tail targets. Mark a cell within the margin only when **both** means are at most +0.02 nats per predicted byte. Count how many individual seeds meet both conditions. A rule transfers only if it passes at all three widths. Rerun Dense once per pair of width and seed to check the histories and compare times. No early stopping or choice between checkpoints. Repeated validation use makes this exploratory. The test set is unused.

## Bounds from four counts per width

| Margin | Monotone | Compatible α | Compatible shapes |
| --- | --- | --- | --- |
| 0.02 | 1 | (0.5000, 1.5000) | D, D log D |
| 0.01 | 1 | (−∞, ∞) | D, D log D, D^1.5, D² |
| 0.03 | 1 | (0.5000, 1.5000) | D, D log D |
| 0.04 | 1 | (0.5000, 1.5000) | D, D log D |
| 0.05 | 1 | (0.5000, 1.5000) | D, D log D |

At each width, a monotone threshold must exceed the largest failed count and be at most the smallest passing count. An unobserved upper endpoint is infinite. For a common threshold $A_*(D)=cD^\alpha$, all width pairs jointly constrain $c$ and $\alpha$. The endpoints are open. These conditional ranges are not confidence intervals. A reversal can rule out the monotone model on these observations. See the sensitivity table for the three leave-one-seed comparisons.

## What changed in runtime

The same 15 CST fits took an estimated **71.72 to 14.42 minutes** of update time (4.97× speedup). Each estimate multiplies the measured post-warmup step time by 7,680. The six Dense pairs gave 7.47 and 7.45 minutes. The D=512, 112D pair at seed 846007 changed from 157.907 to 8.282 ms. These are cross-job descriptions on one device. The old job did not run the large-count D=1024 fits.

The nine Dense replays matched every historical CE entry. The 21 pairs matched initialization and draw order. CST final CE changed by at most 0.00743 and 0.00592 in absolute value on the two slices. Approximate synthesis, summation order and trajectory changes can all matter. This does not establish pointwise equivalence.

The 4,096-Atom recipe also changes the rates relative to [earlier controls](split-ffn-factorial-20261226.md). Differences below are the new recipe minus each historical control. They combine recipe and execution changes.

| D | Prior control | Prefix | Tail |
| --- | --- | --- | --- |
| 512 | base | -0.01337 | -0.00829 |
| 512 | paired | -0.00711 | -0.00343 |
| 1024 | base | +0.01568 | +0.01695 |
| 1024 | paired | +0.02387 | +0.02367 |

Across fits, setup took 0.52–1.51 s and updates took 1.784–27.690 ms. Allocator peaks spanned 144.6–880.9 MiB allocated and 156.0–1066.0 MiB reserved. Step timing synchronizes the interval from batch sampling through the optimizer update after 10 warmup steps. It excludes validation. Peaks include setup and in-training evaluation and are measured before checkpoint reload.

## Verification and reproduction

Job `fg26` used the retained FP32 NUFFT weight at torchcst `6ee2858e460a61999913146c0bae96c5e0edb0a2` with TF32 disabled. The [registration](../src/cst_research/studies/split-ffn-fast-20261226.json) records the data, runtime and analysis hashes. The host was an RTX 6000 Ada Generation, 49,140 MiB, driver 570.86.15, SM 8.9, PyTorch 2.9.1+cu128 and Triton 3.5.1.

| Archive | SHA256 |
| --- | --- |
| Launch | `fd5fe0a52ecfdb1439b1003450321709ee781beabd83e073cc2fbb5efc057b1f` |
| Metadata | `342cd0d4778e5886e3141786ba8e2111cc3e059ff6ee0bb4c7ae71740edd1434` |

From the research repository root with the evidence directory mounted, check the inputs and rebuild the comparisons. The registration records the exact entrypoint and order for a new run.

```bash
export RESEARCH="$PWD" PYTHONPATH="$PWD/src:$PWD"
cd "$CST_RESEARCH_EVIDENCE_ROOT/split-screen-20261225/ada/scale/ffn-fast-20261226"
shasum -a 256 -c freeze.sha256
python verify.py fg26 342cd0d4778e5886e3141786ba8e2111cc3e059ff6ee0bb4c7ae71740edd1434
python -m scripts.split_ffn_fast $(cat cli.txt) --audit --runs evidence/fg26/runs
python -m scripts.split_ffn_fast_report
```

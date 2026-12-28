# Refining the FFN Atom counts

English (canonical) | [日本語](split-ffn-refine-20261226.ja.md)

After seeing the first 17 [parent fits](split-ffn-fast-20261226.md), we fixed a refinement of the range between 56D and 112D. The largest planned subset adds 72D, 80D, 90D and 100D at D=256, and 90D and 100D at D=512. It also adds a supplementary D=128 Dense fit and seven CST counts per seed. A $D\log D$ law maps 90D at D=256 to 112.5D at D=1024, which motivates the 90D point. The 42 new fits are combined with the 45 parent fits once each.

All fits use the parent recipe for 7,680 updates with seeds 846007–846009. Only the six FFN projections use CST. Ordinary Adam uses $0.001\min(1,256/D)$, CSTAdam transports the first moment only and weight decay is zero. Atom learning rate and movement penalty vary with the count and width according to the original rule and stay fixed during each fit. Report the difference in nats per predicted byte against the same-seed full Dense on the validation prefix and the disjoint tail. A cell passes when both three-seed means are at most +0.02. No fit was selected by early stopping. Reusing validation makes the analysis exploratory.

## Observed counts and conditional bounds

| D | Largest failure | First pass | Interval for A*/D | FFN share at first pass | Mean passes | All seeds pass |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 10,240 | 11,520 | (80, 90] | 87.9% | 90D, 100D, 112D | 100D, 112D |
| 256 | 25,600 | 28,672 | (100, 112] | 54.7% | 112D | — |
| 512 | 46,080 | 51,200 | (90, 100] | 24.4% | 100D, 112D | — |
| 1024 | 57,344 | 114,688 | (56, 112] | 13.7% | 112D | — |

The first pass is the smallest count tested that met the two-slice mean criterion. The interval assumes a monotone pass threshold at this width. An empty set (∅) flags an observed failure at or above a passing count. A missing lower endpoint uses the trivial bound of zero. FFN share compares the number of trainable parameters, using $5A/(4D^2)$. Width 128 is a separate sensitivity check. Its ordinary learning rate is capped, and some counts exceed the full Dense FFN in parameters.

## Does one count rule separate the outcomes?

| Data | Margin | Monotone | Compatible α | Compatible shapes |
| --- | --- | --- | --- | --- |
| Main | 0.02 | 1 | (0.6845, 1.0000) | — |
| Main | 0.01 | 1 | (−∞, ∞) | D, D log D, D^1.5, D² |
| Main | 0.03 | 1 | (0.7427, 1.3187) | D, D log D |
| Main | 0.04 | 1 | (0.5000, 1.5000) | D, D log D |
| Main | 0.05 | 1 | (0.5000, 1.5000) | D, D log D |
| With 128 | 0.02 | 1 | ∅ | — |
| Omit 846007 | 0.02 | 1 | (0.0000, 1.0000) | — |
| Omit 846008 | 0.02 | 1 | ∅ | — |
| Omit 846009 | 0.02 | 1 | (1.0000, 1.1578) | — |

Write $L_D$ for the largest failed count and $U_D$ for the smallest passing count. For $A_*(D)=c f(D)$, a positive $c$ exists when $\max_D L_D/f(D)<\min_D U_D/f(D)$. The open intervals use $f(D)=D^\alpha$. An empty interval rules out this exact model for the observed classifications. The margin and seed checks describe sensitivity. They do not supply confidence limits.

## How closely can the whole curves align?

| Data | Tolerance | Cells | Compatible α | D | D log D | D^1.5 | D² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main | 0.0025 | 15 | (0.6845, 1.0000) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| Main | 0.005 | 15 | (0.5817, 1.0000) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| Main | 0.01 | 15 | (0.3187, 1.5000) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| Main | 0.02 | 15 | (-0.8365, 1.5000) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| With 128 | 0.005 | 22 | ∅ | 0.00992 | 0.00992 | 0.02112 | 0.02939 |
| Omit 846007 | 0.005 | 15 | (0.5000, 1.0000) | 0.01043 | 0.01043 | 0.02126 | 0.02845 |
| Omit 846008 | 0.005 | 15 | (0.6578, 1.0000) | 0.01028 | 0.01028 | 0.02130 | 0.02954 |
| Omit 846009 | 0.005 | 15 | (0.6845, 1.0000) | 0.00928 | 0.00928 | 0.02120 | 0.02861 |

Use $g=\max(\overline{\Delta L_{prefix}},\overline{\Delta L_{tail}})$ across regular counts only, excluding fixed 4,096. The last four columns give the smallest uniform vertical tolerance $e$ permitting one nonincreasing curve against $x=A/f(D)$. It equals half the largest positive $g_j-g_i$ for $x_i\le x_j$, or zero if none. Each pair with $g_i>g_j+2e$ forces $x_i<x_j$. These orderings give the open exponent range. This criterion constrains all regular losses, while the cutoff table uses only their classification.

## All paired means

| D | Budget | Atoms | Prefix | Tail | Seeds passing |
| --- | --- | --- | --- | --- | --- |
| 128 | 28D | 3584 | +0.07389 | +0.06842 | 0/3 |
| 128 | 56D | 7168 | +0.03984 | +0.03494 | 0/3 |
| 128 | 72D | 9216 | +0.02584 | +0.02375 | 0/3 |
| 128 | 80D | 10240 | +0.02226 | +0.01851 | 1/3 |
| 128 | 90D | 11520 | +0.01409 | +0.01196 | 2/3 |
| 128 | 100D | 12800 | +0.01306 | +0.01062 | 3/3 |
| 128 | 112D | 14336 | +0.00843 | +0.00781 | 3/3 |
| 256 | 4096 | 4096 | +0.10151 | +0.09755 | 0/3 |
| 256 | 28D | 7168 | +0.07545 | +0.07254 | 0/3 |
| 256 | 56D | 14336 | +0.03972 | +0.03773 | 0/3 |
| 256 | 72D | 18432 | +0.03397 | +0.03074 | 0/3 |
| 256 | 80D | 20480 | +0.02828 | +0.02658 | 0/3 |
| 256 | 90D | 23040 | +0.02467 | +0.02334 | 1/3 |
| 256 | 100D | 25600 | +0.02170 | +0.01864 | 1/3 |
| 256 | 112D | 28672 | +0.01817 | +0.01720 | 2/3 |
| 512 | 4096 | 4096 | +0.09774 | +0.09958 | 0/3 |
| 512 | 28D | 14336 | +0.06394 | +0.06418 | 0/3 |
| 512 | 56D | 28672 | +0.03724 | +0.03934 | 0/3 |
| 512 | 90D | 46080 | +0.02300 | +0.02464 | 0/3 |
| 512 | 100D | 51200 | +0.01792 | +0.01975 | 2/3 |
| 512 | 112D | 57344 | +0.01452 | +0.01511 | 2/3 |
| 1024 | 4096 | 4096 | +0.11630 | +0.11566 | 0/3 |
| 1024 | 28D | 28672 | +0.05510 | +0.05561 | 0/3 |
| 1024 | 56D | 57344 | +0.02930 | +0.03321 | 0/3 |
| 1024 | 112D | 114688 | +0.01548 | +0.01797 | 2/3 |

[New fits](split-ffn-refine-20261226-measures.csv) · [All seed pairs](split-ffn-refine-20261226-gaps.csv) · [Cell means](split-ffn-refine-20261226-grid.csv) · [Thresholds](split-ffn-refine-20261226-crossings.csv) · [Curve sensitivity](split-ffn-refine-20261226-curve.csv)

## Cost of new fits

Across fits, setup took 0.49–71.05 s and updates took 1.615–8.007 ms. Allocator peaks spanned 84.4–324.6 MiB allocated and 112.0–388.0 MiB reserved. Step timing synchronizes the interval from batch sampling through the optimizer update after 10 warmup steps. It excludes validation. Peaks include setup and in-training evaluation and are measured before checkpoint reload.

## Verification and reproduction

Job `fh26` used the retained FP32 NUFFT weight at torchcst `6ee2858e460a61999913146c0bae96c5e0edb0a2` with TF32 disabled. The [registration](../src/cst_research/studies/split-ffn-refine-20261226.json) records the data, runtime and analysis hashes. The host was an RTX 6000 Ada Generation, 49,140 MiB, driver 570.86.15, SM 8.9, PyTorch 2.9.1+cu128 and Triton 3.5.1.

| Archive | SHA256 |
| --- | --- |
| Launch | `124ccf42825bd83070f750ab7daf1aa489af7e657f14b90bbf2c50d589160e49` |
| Metadata | `6bc495f4fcc609031ab3751cb1746212c0573087a2799b8b1b156b7c9cc7b169` |

From the research repository root with the evidence directory mounted, check the inputs and rebuild the comparisons. The registration records the exact entrypoint and order for a new run.

```bash
export RESEARCH="$PWD" PYTHONPATH="$PWD/src:$PWD"
cd "$CST_RESEARCH_EVIDENCE_ROOT/split-screen-20261225/ada/scale/ffn-refine-20261226"
shasum -a 256 -c freeze.sha256
python verify.py fh26 6bc495f4fcc609031ab3751cb1746212c0573087a2799b8b1b156b7c9cc7b169
python -m scripts.split_ffn_refine $(cat cli.txt) --audit --runs evidence/fh26/runs --parent-runs ../ffn-fast-20261226/evidence/fg26/runs
```

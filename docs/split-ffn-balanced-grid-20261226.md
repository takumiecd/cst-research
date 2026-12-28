# Comparing a balanced grid of FFN Atom counts

English (canonical) | [日本語](split-ffn-balanced-grid-20261226.ja.md)

We added 45 fits to the 45 [parent](split-ffn-fast-20261226.md) and 42 [refinement](split-ffn-refine-20261226.md) fits. These additions were fixed after seeing partial results at D=512, before the D=1024 regular-count results and all refinement results. All 132 fits enter once. Each main width now has the same ten regular counts, a 4,096-Atom control and the full Dense model across three seeds.

All fits use the parent recipe for 7,680 updates with seeds 846007–846009. Only the six FFN projections use CST. Ordinary Adam uses $0.001\min(1,256/D)$, CSTAdam transports the first moment only and weight decay is zero. Atom learning rate and movement penalty vary with the count and width according to the original rule and stay fixed during each fit. Report the difference in nats per predicted byte against the same-seed full Dense on the validation prefix and the disjoint tail. A cell passes when both three-seed means are at most +0.02. No fit was selected by early stopping. Reusing validation makes the analysis exploratory.

## Observed counts and conditional bounds

| D | Largest failure | First pass | Interval for A*/D | FFN share at first pass | Mean passes | All seeds pass |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 10,240 | 11,520 | (80, 90] | 87.9% | 90D, 100D, 112D | 100D, 112D |
| 256 | 32,768 | 28,672 | ∅ | 54.7% | 112D, 160D | — |
| 512 | 46,080 | 51,200 | (90, 100] | 24.4% | 100D, 112D, 128D, 160D | — |
| 1024 | 92,160 | 102,400 | (90, 100] | 12.2% | 100D, 112D, 128D, 160D | — |

The first pass is the smallest count tested that met the two-slice mean criterion. The interval assumes a monotone pass threshold at this width. An empty set (∅) flags an observed failure at or above a passing count. A missing lower endpoint uses the trivial bound of zero. FFN share compares the number of trainable parameters, using $5A/(4D^2)$. Width 128 is a separate sensitivity check. Its ordinary learning rate is capped, and some counts exceed the full Dense FFN in parameters.

## Does one count rule separate the outcomes?

| Data | Margin | Monotone | Compatible α | Compatible shapes |
| --- | --- | --- | --- | --- |
| Main | 0.02 | 0 | ∅ | — |
| Main | 0.01 | 1 | (−∞, ∞) | D, D log D, D^1.5, D² |
| Main | 0.03 | 1 | ∅ | — |
| Main | 0.04 | 1 | (0.5000, 1.5000) | D, D log D |
| Main | 0.05 | 1 | (0.5000, 1.5000) | D, D log D |
| With 128 | 0.02 | 0 | ∅ | — |
| Omit 846007 | 0.02 | 0 | ∅ | — |
| Omit 846008 | 0.02 | 0 | ∅ | — |
| Omit 846009 | 0.02 | 1 | ∅ | — |

Write $L_D$ for the largest failed count and $U_D$ for the smallest passing count. For $A_*(D)=c f(D)$, a positive $c$ exists when $\max_D L_D/f(D)<\min_D U_D/f(D)$. The open intervals use $f(D)=D^\alpha$. An empty interval rules out this exact model for the observed classifications. The margin and seed checks describe sensitivity. They do not supply confidence limits.

## How closely can the whole curves align?

| Data | Tolerance | Cells | Compatible α | D | D log D | D^1.5 | D² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main | 0.0025 | 30 | ∅ | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| Main | 0.005 | 30 | (0.5817, 0.9150) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| Main | 0.01 | 30 | (0.3187, 1.3219) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| Main | 0.02 | 30 | (-0.2573, 1.5000) | 0.00992 | 0.00992 | 0.02112 | 0.02874 |
| With 128 | 0.005 | 37 | ∅ | 0.00992 | 0.00992 | 0.02507 | 0.02939 |
| Omit 846007 | 0.005 | 30 | (0.5000, 0.8074) | 0.01043 | 0.01096 | 0.02126 | 0.02845 |
| Omit 846008 | 0.005 | 30 | ∅ | 0.01028 | 0.01028 | 0.02130 | 0.03005 |
| Omit 846009 | 0.005 | 30 | ∅ | 0.00928 | 0.00928 | 0.02120 | 0.02861 |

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
| 256 | 64D | 16384 | +0.03912 | +0.03511 | 0/3 |
| 256 | 72D | 18432 | +0.03397 | +0.03074 | 0/3 |
| 256 | 80D | 20480 | +0.02828 | +0.02658 | 0/3 |
| 256 | 90D | 23040 | +0.02467 | +0.02334 | 1/3 |
| 256 | 100D | 25600 | +0.02170 | +0.01864 | 1/3 |
| 256 | 112D | 28672 | +0.01817 | +0.01720 | 2/3 |
| 256 | 128D | 32768 | +0.02199 | +0.02182 | 1/3 |
| 256 | 160D | 40960 | +0.01313 | +0.01392 | 2/3 |
| 512 | 4096 | 4096 | +0.09774 | +0.09958 | 0/3 |
| 512 | 28D | 14336 | +0.06394 | +0.06418 | 0/3 |
| 512 | 56D | 28672 | +0.03724 | +0.03934 | 0/3 |
| 512 | 64D | 32768 | +0.03460 | +0.03517 | 0/3 |
| 512 | 72D | 36864 | +0.03158 | +0.03144 | 0/3 |
| 512 | 80D | 40960 | +0.02875 | +0.03006 | 0/3 |
| 512 | 90D | 46080 | +0.02300 | +0.02464 | 0/3 |
| 512 | 100D | 51200 | +0.01792 | +0.01975 | 2/3 |
| 512 | 112D | 57344 | +0.01452 | +0.01511 | 2/3 |
| 512 | 128D | 65536 | +0.01977 | +0.01777 | 1/3 |
| 512 | 160D | 81920 | +0.01846 | +0.01510 | 2/3 |
| 1024 | 4096 | 4096 | +0.11630 | +0.11566 | 0/3 |
| 1024 | 28D | 28672 | +0.05510 | +0.05561 | 0/3 |
| 1024 | 56D | 57344 | +0.02930 | +0.03321 | 0/3 |
| 1024 | 64D | 65536 | +0.02374 | +0.02373 | 0/3 |
| 1024 | 72D | 73728 | +0.02651 | +0.02658 | 0/3 |
| 1024 | 80D | 81920 | +0.02174 | +0.02108 | 0/3 |
| 1024 | 90D | 92160 | +0.02167 | +0.02263 | 1/3 |
| 1024 | 100D | 102400 | +0.01767 | +0.01826 | 2/3 |
| 1024 | 112D | 114688 | +0.01548 | +0.01797 | 2/3 |
| 1024 | 128D | 131072 | +0.01635 | +0.01553 | 2/3 |
| 1024 | 160D | 163840 | +0.01653 | +0.01706 | 2/3 |

[New fits](split-ffn-balanced-grid-20261226-measures.csv) · [All seed pairs](split-ffn-balanced-grid-20261226-gaps.csv) · [Cell means](split-ffn-balanced-grid-20261226-grid.csv) · [Thresholds](split-ffn-balanced-grid-20261226-crossings.csv) · [Curve sensitivity](split-ffn-balanced-grid-20261226-curve.csv)

## Cost of new fits

Across fits, setup took 0.79–1.64 s and updates took 3.119–28.803 ms. Allocator peaks spanned 151.4–826.6 MiB allocated and 164.0–958.0 MiB reserved. Step timing synchronizes the interval from batch sampling through the optimizer update after 10 warmup steps. It excludes validation. Peaks include setup and in-training evaluation and are measured before checkpoint reload.

## Verification and reproduction

Job `fj26` used the retained FP32 NUFFT weight at torchcst `6ee2858e460a61999913146c0bae96c5e0edb0a2` with TF32 disabled. The [registration](../src/cst_research/studies/split-ffn-balanced-grid-20261226.json) records the data, runtime and analysis hashes. The host was an RTX 6000 Ada Generation, 49,140 MiB, driver 570.86.15, SM 8.9, PyTorch 2.9.1+cu128 and Triton 3.5.1.

| Archive | SHA256 |
| --- | --- |
| Launch | `b33278baadc6a7ed113b8c76fcde9f68d3c7194c6995d1bbb21a9b5cf6a95761` |
| Metadata | `a8dc5c1af4ee9592d9e16c0b3ae9a91b348641af59d59092cc94536412b3f66e` |

From the research repository root with the evidence directory mounted, check the inputs and rebuild the comparisons. The registration records the exact entrypoint and order for a new run.

```bash
export RESEARCH="$PWD" PYTHONPATH="$PWD/src:$PWD"
cd "$CST_RESEARCH_EVIDENCE_ROOT/split-screen-20261225/ada/scale/ffn-balanced-grid-20261226"
shasum -a 256 -c freeze.sha256
python verify.py fj26 a8dc5c1af4ee9592d9e16c0b3ae9a91b348641af59d59092cc94536412b3f66e
python -m scripts.split_ffn_panel $(cat cli.txt) --audit --runs evidence/fj26/runs
```

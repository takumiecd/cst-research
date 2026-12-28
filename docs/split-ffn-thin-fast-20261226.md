# FFN comparisons at equal trainable parameter count

English (canonical) | [日本語](split-ffn-thin-fast-20261226.ja.md)

**CST had lower mean losses on both validation segments in 7 of 12 cells.** Narrow Dense FFNs led in 4, while 1 were mixed. Of the 36 seed pairs, 26 favored CST and 10 favored narrow Dense on both slices.

For each [CST model](split-ffn-fast-20261226.md) with $A=mD$ Atoms per projection, train a bias-free Dense FFN of hidden width $h=5m$. The six CST tables contain $30mD$ trainable scalars. The six narrow matrices contain $6hD=30mD$. The full Dense reference uses $h=4D$. Sequence length, batch size, non-FFN initialization, sample order, widths and seeds (846007–846009) match. Train 7,680 updates with Adam at $0.001(256/D)$ and zero decay for Dense. CST uses the parent Atom rate, movement cost and first-moment transport.

## Mean differences in nats per predicted byte

| D | Count | h | CST − thin, prefix | CST − thin, tail | Lower mean | CST seeds | Thin seeds | Thin − full, prefix | Thin − full, tail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 4096 | 80 | +0.00636 | +0.00460 | Thin Dense | 1 | 2 | +0.09515 | +0.09295 |
| 256 | 28D | 140 | +0.00155 | -0.00483 | Mixed | 2 | 1 | +0.07390 | +0.07738 |
| 256 | 56D | 280 | -0.01012 | -0.01284 | CST | 3 | 0 | +0.04984 | +0.05057 |
| 256 | 112D | 560 | -0.01309 | -0.01196 | CST | 3 | 0 | +0.03126 | +0.02916 |
| 512 | 4096 | 40 | +0.01001 | +0.01409 | Thin Dense | 0 | 3 | +0.08773 | +0.08549 |
| 512 | 28D | 140 | +0.00016 | +0.00152 | Thin Dense | 2 | 1 | +0.06377 | +0.06266 |
| 512 | 56D | 280 | -0.01145 | -0.01047 | CST | 3 | 0 | +0.04870 | +0.04981 |
| 512 | 112D | 560 | -0.02011 | -0.01842 | CST | 3 | 0 | +0.03464 | +0.03353 |
| 1024 | 4096 | 20 | +0.02742 | +0.02872 | Thin Dense | 0 | 3 | +0.08888 | +0.08693 |
| 1024 | 28D | 140 | -0.01277 | -0.01232 | CST | 3 | 0 | +0.06787 | +0.06794 |
| 1024 | 56D | 280 | -0.02256 | -0.01926 | CST | 3 | 0 | +0.05186 | +0.05246 |
| 1024 | 112D | 560 | -0.02610 | -0.02338 | CST | 3 | 0 | +0.04158 | +0.04135 |

Lower means must agree strictly across both segments. Ties count as mixed. The separate full Dense target allows +0.02 on each segment. The validation prefix and tail contain 131,072 and 1,015,808 predictions respectively.

| Budget | Lower at all three widths | Widths in margin, CST | Widths in margin, thin |
| --- | --- | --- | --- |
| 4096 | Thin Dense | — | — |
| 28D | Mixed | — | — |
| 56D | CST | — | — |
| 112D | CST | 256, 512, 1024 | — |

The inputs to the comparisons share validation data. Hidden width, representation, FFN initialization and optimizer treatment change together. Only three seeds were used. No early stopping or test selection was performed.

[36 Dense fits](split-ffn-thin-fast-20261226-measures.csv) · [Seed pairs](split-ffn-thin-fast-20261226-contrasts.csv) · [Means](split-ffn-thin-fast-20261226-summary.csv) · [Directions](split-ffn-thin-fast-20261226-directions.csv)

## Training cost

Across fits, setup took 0.51–0.85 s and updates took 1.535–9.928 ms. Allocator peaks spanned 95.9–453.8 MiB allocated and 120.0–588.0 MiB reserved. Step timing synchronizes the interval from batch sampling through the optimizer update after 10 warmup steps. It excludes validation. Peaks include setup and in-training evaluation and are measured before checkpoint reload.

| D | Count | Thin ms | CST ms | CST / thin |
| --- | --- | --- | --- | --- |
| 256 | 4096 | 1.559 | 3.215 | 2.06× |
| 256 | 28D | 1.594 | 3.206 | 2.01× |
| 256 | 56D | 1.573 | 3.232 | 2.05× |
| 256 | 112D | 1.601 | 3.241 | 2.02× |
| 512 | 4096 | 2.571 | 7.141 | 2.78× |
| 512 | 28D | 2.733 | 7.348 | 2.69× |
| 512 | 56D | 2.984 | 7.538 | 2.53× |
| 512 | 112D | 3.540 | 8.341 | 2.36× |
| 1024 | 4096 | 7.980 | 24.629 | 3.09× |
| 1024 | 28D | 8.464 | 25.351 | 3.00× |
| 1024 | 56D | 8.862 | 25.965 | 2.93× |
| 1024 | 112D | 9.916 | 27.673 | 2.79× |

Each duration is the median whole-model update time. The jobs ran separately on the same device, so the time ratios are descriptive.

## Verification and reproduction

Job `tf26` trained the thin Dense controls in FP32 using the environment of torchcst `6ee2858e460a61999913146c0bae96c5e0edb0a2` with TF32 disabled. The [registration](../src/cst_research/studies/split-ffn-thin-fast-20261226.json) records the data, runtime and analysis hashes. The host was an RTX 6000 Ada Generation, 49,140 MiB, driver 570.86.15, SM 8.9, PyTorch 2.9.1+cu128 and Triton 3.5.1.

| Archive | SHA256 |
| --- | --- |
| Launch | `370f9c54762a3ea5ea11966515ad0c734464dadc9e5bb07913ee3ba3ff4b8ef8` |
| Metadata | `0ec4c56c31879882d84216b75758b15e7cd629ef1c5d5e8e689b48ffcd7a20c6` |

From the research repository root with the evidence directory mounted, check the inputs and rebuild the comparisons. The registration records the exact entrypoint and order for a new run.

```bash
export RESEARCH="$PWD" PYTHONPATH="$PWD/src:$PWD"
cd "$CST_RESEARCH_EVIDENCE_ROOT/split-screen-20261225/ada/scale/ffn-thin-fast-20261226"
shasum -a 256 -c freeze.sha256
python verify.py 0ec4c56c31879882d84216b75758b15e7cd629ef1c5d5e8e689b48ffcd7a20c6 --out "$RESEARCH/docs"
```

# Transfer of the fixed 112D FFN prescription to wider decoders

English (canonical) | [日本語](split-ffn-wide-20261226.ja.md)

The primary **112D** FFN prescription met both three-seed mean validation criteria (`<= +0.02` nats per byte against paired full Dense on both prefix and tail) at **all three wider widths: D = 768, 1536, and 2048** (9/9 individual seeds passed both slices). Moreover, the three-seed mean gap shrank monotonically with width from `+0.01762 / +0.01646` at `D = 768` (`18.23%` FFN parameter share) to `+0.01354 / +0.01433` at `D = 1536` (`9.11%` share) and `+0.01122 / +0.01054` at `D = 2048` (`6.84%` share, a `14.6x` FFN parameter reduction).

We trained 45 fresh three-layer decoders across widths `D = 768, 1536, 2048` and seeds `846007–846009` using the unchanged `kg11` retained FP32 NUFFT implementation (global TF32 disabled) and the `fg26` 7,680-update WikiText-103 raw training recipe (`batch = 24`, `context = 64`, `heads = D / 32`, `expand = 4`, `lr = 0.001 * 256 / D`, zero weight decay). For each width and seed, we ran one fresh full Dense control with Adam and four FFN-only CST decoders (`56D`, `90D`, `112D`, `160D`) with grouped `CSTAdam` (first-moment transport only) using the frozen width-invariant Atom learning-rate formula from `split-ffn-transfer-20261226` without retuning.

## Validation transfer results

| D | Rule | Role | Atoms / site | FFN share | Prefix gap | Tail gap | Max gap (`g`) | Seeds <= +0.02 | Mean pass |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 56D | exploratory | 43,008 | 9.11% | +0.03501 | +0.03265 | +0.03501 | 0/3 | 0 |
| 768 | 90D | exploratory | 69,120 | 14.65% | +0.02171 | +0.02195 | +0.02195 | 0/3 | 0 |
| **768** | **112D** | **primary** | **86,016** | **18.23%** | **+0.01762** | **+0.01646** | **+0.01762** | **3/3** | **1** |
| 768 | 160D | exploratory | 122,880 | 26.04% | +0.01175 | +0.01285 | +0.01285 | 3/3 | 1 |
| 1536 | 56D | exploratory | 86,016 | 4.56% | +0.02733 | +0.02622 | +0.02733 | 0/3 | 0 |
| 1536 | 90D | exploratory | 138,240 | 7.32% | +0.01263 | +0.01799 | +0.01799 | 1/3 | 1 |
| **1536** | **112D** | **primary** | **172,032** | **9.11%** | **+0.01354** | **+0.01433** | **+0.01433** | **3/3** | **1** |
| 1536 | 160D | exploratory | 245,760 | 13.02% | +0.01373 | +0.01472 | +0.01472 | 3/3 | 1 |
| 2048 | 56D | exploratory | 114,688 | 3.42% | +0.01525 | +0.01739 | +0.01739 | 2/3 | 1 |
| 2048 | 90D | exploratory | 184,320 | 5.49% | +0.01142 | +0.01384 | +0.01384 | 3/3 | 1 |
| **2048** | **112D** | **primary** | **229,376** | **6.84%** | **+0.01122** | **+0.01054** | **+0.01122** | **3/3** | **1** |
| 2048 | 160D | exploratory | 327,680 | 9.77% | +0.01408 | +0.01336 | +0.01408 | 3/3 | 1 |

Prefix and tail gaps subtract the paired full Dense control at the same width and seed (in nats per predicted byte) across the disjoint 131,072-target prefix and 1,015,808-target tail validation slices. Under the exploratory descriptive rule, `90D` also met the `+0.02` three-seed mean margin at `D = 1536` and `D = 2048` (`3/3` seeds at `2048`), and `56D` (`3.42%` FFN parameter share, `29.3x` compression) met the `+0.02` mean margin at `D = 2048` (`2/3` seeds; the remaining seed was `+0.01856 / +0.02201`). All FFN ablation checks confirmed substantial learned FFN contribution (mean reset/removal CE increases `+1.45` to `+2.06` nats/byte across CST arms vs `+0.88` to `+1.15` for Dense). Because the same three seeds and validation slices are reused from earlier studies and no test split was touched, these results verify transfer under the frozen validation protocol rather than independent test generalization.

[45 trainings](split-ffn-wide-20261226-measures.csv) · [36 paired gaps](split-ffn-wide-20261226-gaps.csv) · [12-cell summary grid](split-ffn-wide-20261226-grid.csv)

## Timing and memory (descriptive, FP32 kg11 runner)

| D | Arm | Total params | Mean prefix CE | Mean tail CE | Median ms | Median setup s | Max allocated MiB | Max reserved MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | dense | 21,686,784 | 1.43287 | 1.42487 | 11.824 | 0.843 | 571.7 | 694.0 |
| 768 | 56D | 8,821,248 | 1.46788 | 1.45752 | 14.501 | 1.247 | 512.7 | 614.0 |
| 768 | 90D | 9,604,608 | 1.45458 | 1.44682 | 15.307 | 1.197 | 529.6 | 618.0 |
| 768 | 112D | 10,111,488 | 1.45048 | 1.44133 | 15.746 | 1.224 | 540.4 | 626.0 |
| 768 | 160D | 11,217,408 | 1.44461 | 1.43773 | 16.743 | 1.222 | 559.6 | 640.0 |
| 1536 | dense | 85,840,896 | 1.42946 | 1.41914 | 45.736 | 1.973 | 1737.0 | 2094.0 |
| 1536 | 56D | 31,798,272 | 1.45680 | 1.44536 | 62.167 | 2.503 | 1403.4 | 1544.0 |
| 1536 | 90D | 33,364,992 | 1.44209 | 1.43713 | 64.909 | 2.564 | 1442.7 | 1600.0 |
| 1536 | 112D | 34,378,752 | 1.44300 | 1.43347 | 66.586 | 2.641 | 1454.7 | 1624.0 |
| 1536 | 160D | 36,590,592 | 1.44319 | 1.43386 | 69.941 | 2.651 | 1491.0 | 1686.0 |
| 2048 | dense | 152,203,264 | 1.43374 | 1.42394 | 75.311 | 2.878 | 2940.3 | 3356.0 |
| 2048 | 56D | 54,980,608 | 1.44898 | 1.44133 | 107.812 | 3.723 | 2336.6 | 2622.0 |
| 2048 | 90D | 57,069,568 | 1.44516 | 1.43778 | 111.772 | 3.716 | 2378.4 | 2642.0 |
| 2048 | 112D | 58,421,248 | 1.44496 | 1.43448 | 114.496 | 3.811 | 2401.6 | 2648.0 |
| 2048 | 160D | 61,370,368 | 1.44782 | 1.43730 | 119.959 | 6.210 | 2455.6 | 2688.0 |

Across all 45 runs, setup spanned `0.81–64.33 s` (the upper outlier reflects cold CUDA extension compilation after a container restart between runs 25 and 26), step updates spanned `11.799–123.231 ms`, peak allocated memory spanned `512.7–2940.3 MiB`, and peak reserved memory spanned `614.0–3356.0 MiB`. Even with the older retained FP32 `kg11` kernel, `112D` reduced peak reserved memory relative to full Dense by `68 MiB` at `D = 768`, `470 MiB` at `D = 1536`, and `708 MiB` at `D = 2048`.

## Verification and reproduction

Job `fw26` ran on an NVIDIA RTX 6000 Ada Generation (`49,140 MiB`, driver `570.86.15`, SM `8.9`, PyTorch `2.9.1+cu128`, Triton `3.5.1`) using the frozen `kg11` kernel at torchcst `6ee2858e460a61999913146c0bae96c5e0edb0a2`. The [registration](../src/cst_research/studies/split-ffn-wide-20261226.json) pins all data, runtime, runner, source, and analysis SHA256 digests. A container restart interrupted run `026` right after `start.json` was written; the partial directory was preserved separately and runs `026–044` were resumed cleanly under the identical pinned runtime and runner without modifying completed runs `000–025`. All 45 runs passed `scripts/split_ffn_wide.py --audit` with zero drift.

| Archive | SHA256 |
| --- | --- |
| Launch (`fw26.tar.gz`) | `2a74b3a631f127c2b0de96321127014de009bb4b55ebdd8637e5d6f99f186601` |
| Metadata (`fw26results.tar.gz`, excludes `final.pt`) | `4fea2859521b40e9870bfc8a034c4184bd19f8ed23ca6e60614311aa243154a6` |

To re-verify the CSV tables from the extracted metadata archive:

```bash
python -m scripts.split_ffn_wide --audit \
  --runtime f66a042598eba1c7101e1ff5eaca7832ccef1e5966c30fec8695de92bcf2341a \
  --runner eb9368da29ca29336611e2e33f1130ba0d3e2a09594a78c1c367649d48bd3723 \
  --runs /path/to/evidence/fw26/runs \
  --out docs
```

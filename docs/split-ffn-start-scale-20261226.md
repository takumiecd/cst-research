# Estimating FFN initialization from a smaller model

English (canonical) | [日本語](split-ffn-start-scale-20261226.ja.md)

## Transfer the initial amplitude

With b outputs, the balanced grid places A Atoms with magnitude a = √(b/(3A)). Matching a across widths sets A = b/(3a²). With a fixed expansion ratio this assumes linear scaling. It provides a starting count and cannot measure a scaling exponent.

We looked back at the [width grid](split-width-ada-20261226-grid.csv), seed 846007, 7,680 updates, λ = 1, learning rate 0.001 × min(1, 256/D). Of 2D, 4D, 7D, 12D, 20D and 32D, the last had the lowest FFN loss on both validation slices at D = 128. The initial magnitudes were 0.20412 and 0.10206. We verified both on CPU at all four widths. Holding them fixed selects 32D at every width.

| D | Prefix gap | Second gap | Rank out of six, prefix / second |
|---|---:|---:|---:|
| 128 | +0.12534 | +0.11819 | 1 / 1 |
| 256 | +0.12681 | +0.11723 | 1 / 1 |
| 512 | +0.09889 | +0.09846 | 1 / 1 |
| 1024 | +0.09899 | +0.09332 | 3 / 1 |

Positive gaps denote higher cross entropy than Dense in nats per byte. This is a single-seed retrospective comparison and 32D was the largest count. No FFN here reached +0.02. In a separate [tuned study](split-ffn-count-20261226.md) at D = 256, 56D was also the largest count and gave the best mean gap at +0.03167 / +0.03059. That study changed both the Atom rate and penalty.

## An equal-amplitude candidate

Both Q/K and V/O at 7D and D = 128 came within +0.02 on the two slices of the same width grid. Seven Atoms per output means a = 1/√21. Transferring this value to both FFN projections suggests 28D for expansion and 7D for contraction. This cross-projection hypothesis is distinct from the FFN result above.

We [measured](./split-ffn-start-scale-20261226-initial.csv) 28D / 7D at D = 256 with the same seeds 846010–846012 and eight training batches as the [32D / 4D check](split-ffn-amplitude-20261226.md). No parameters changed. At Atom rate 0.016 and λ = 1/64, the percentages are position coordinates retaining at least half the first coefficient. The last column is the RMS of the residual branch output. Neither asymmetric model has a trained score here.

| Counts | Magnitudes | Expansion | Contraction | RMS |
|---|---|---:|---:|---:|
| 28D / 7D | 0.2182 / 0.2182 | 89.96% | 95.06% | 0.1981 |
| 32D / 4D | 0.2041 / 0.2887 | 90.91% | 93.48% | 0.1979 |

## What the final checkpoint can tell us

We read [30 archived CST fits](./split-ffn-start-scale-20261226-centers.csv) from count26 on CPU, checked hashes and used the phase-dependent diagonal and stored bias-corrected second moment. At fixed numerator and denominator history, a center meets the screen if its coefficient retains at least half the value without the penalty term. Count each Atom once when both centers pass, then separately when either passes. The following counts are means per matrix over three blocks and three seeds, rounded to integers. Fixed uses 0.016 and 1/64. Rate changes only the Atom rate to 0.004. Penalty changes only λ to 1/16.

| Count | Setting | Both up | Both down | Either up | Either down | CE gap, prefix / second |
|---|---|---:|---:|---:|---:|---:|
| 7D | fixed | 438 | 684 | 984 | 1,137 | +0.08016 / +0.08033 |
| 14D | fixed | 685 | 1,014 | 1,714 | 1,899 | +0.06641 / +0.06615 |
| 14D | rate | 3,584 | 3,584 | 3,584 | 3,584 | +0.08198 / +0.08198 |
| 14D | penalty | 186 | 456 | 619 | 1,041 | +0.07577 / +0.07400 |
| 28D | fixed | 1,112 | 1,499 | 2,877 | 3,057 | +0.05253 / +0.05368 |
| 28D | rate | 7,168 | 7,168 | 7,168 | 7,168 | +0.06558 / +0.06211 |
| 28D | penalty | 441 | 869 | 1,291 | 1,931 | +0.05904 / +0.05854 |
| 56D | fixed | 2,043 | 2,023 | 5,094 | 4,577 | +0.03167 / +0.03059 |
| 56D | rate | 14,336 | 14,334 | 14,336 | 14,336 | +0.04663 / +0.04625 |
| 56D | penalty | 1,030 | 1,609 | 2,740 | 3,559 | +0.03784 / +0.03594 |

Lowering the rate increased both counts in each of nine paired fits at 14D, 28D and 56D, while validation CE worsened on both slices in all nine. The relative coefficient can increase while the absolute step shrinks. This count cannot identify useful Atoms or select the best rate. These measurements use no new training or test examples.

## Reproduction

Use the [registered](../src/cst_research/studies/split-ffn-start-scale-20261226.json) pinned runtime on the Python path and the original train bytes and checkpoints. The two checks can be run independently. The second requires the count26 checkpoint directory.

```bash
python - <<'PY'
import csv, json, pathlib, subprocess, sys
import numpy as np
import torch
from scripts import split_ffn_amplitude as probe
torch.set_num_threads(1)
train = pathlib.Path('data/train.npy')
spec = json.loads((probe.width.REPO / probe.width.ORIGINAL).read_text())
assert probe.count.sha(train) == spec["protocol"]["sha256"]["train"]
tokens = torch.from_numpy(np.load(train, allow_pickle=False))
for seed in probe.FRESH:
    print(list(probe.measure("equal7", 28, 7, seed, tokens)))
with open("docs/split-ffn-start-scale-20261226-centers.csv") as f:
    hashes = {r["trial"]: r["checkpoint"] for r in csv.DictReader(f)}
subprocess.run([sys.executable, "-m", "scripts.split_ffn_centers",
                "evidence/count26/runs", "7680", json.dumps(hashes)], check=True)
PY
PYTHONPATH=src python -S -m unittest tests.test_split_ffn_centers -v
```

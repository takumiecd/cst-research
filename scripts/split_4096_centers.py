"""Check first-batch center retention at both Atom budgets, without validation."""

import argparse
import csv
import json
from pathlib import Path

from scripts.split_4096 import SEEDS, WIDTHS


def cases():
    for d in WIDTHS:
        for arm in ("qk", "ffn"):
            for seed in SEEDS if arm == "qk" else SEEDS[:1]:
                for mult in sorted({4, 4096 // d}):
                    yield d, arm, seed, mult


def main():
    import numpy as np
    import torch

    from scripts import run_split as core
    from scripts.split_ffn_count import sha
    from scripts.split_ffn_initial_transfer import observe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if (
        sha(args.train)
        != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
    ):
        raise ValueError("unexpected training data")
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    rows = []
    for d, arm, seed, mult in cases():
        base = next(
            r
            for r in core.plan("scale", "wiki")
            if r["width"] == d and r["arm"] == arm and r["mult"] == 7
        )
        cfg = dict(base, seed=seed, lr=0.001 * 256 / d, mult=mult)
        pair = list(observe(cfg, train))
        if len(pair) != 2 or cfg["penalty"] != 1:
            raise ValueError("unexpected pair or movement penalty")
        rows.extend(pair)
        print(d, arm, seed, mult * d, min(r["r50"] for r in pair), flush=True)
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

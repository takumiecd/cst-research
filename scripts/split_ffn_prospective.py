"""Choose integer counts from specified rates, then run independent finite first steps."""

import argparse
import json
from pathlib import Path

from scripts import split_ffn_inverse as old
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_response as corrected
from scripts import split_ffn_transfer_step as finite
from scripts import split_width as width

STUDY = "split-ffn-prospective-20261226"
WIDTHS = (256, 512, 1024)
SEEDS = (846101, 846102, 846103)
RATES = (0.0016, 0.002, 0.003, 0.004, 0.005, 0.0064, 0.008, 0.010, 0.016, 0.032, 0.064)
TARGET = old.theory.TARGET


def choices(d, eta):
    left = old.predict(d, eta)
    right = corrected.predict(d, eta=eta)
    return left, right


def pairs():
    for d in WIDTHS:
        for eta in RATES:
            a, b = choices(d, eta)
            yield {
                "width": d,
                "eta": eta,
                "old_m": a["mult"],
                "new_m": b["mult"],
                "retain": int(5 * max(a["mult"], b["mult"]) <= 4 * d),
                "same": int(a["mult"] == b["mult"]),
            }


def schedule():
    rows = []
    for i, s in enumerate(SEEDS):
        for d in WIDTHS:
            rows.append(fits.row(d, s, "dense", 0, 0.001 * 256 / d, 0))
            for c in pairs():
                if c["width"] != d or not c["retain"]:
                    continue
                left, right = choices(d, c["eta"])
                if c["same"]:
                    if left["penalty"] != right["penalty"]:
                        raise ValueError("coincident counts require the same penalty")
                    trials = (("both", left),)
                else:
                    trials = (("old", left), ("new", right))[:: (-1 if i % 2 else 1)]
                for label, x in trials:
                    rows.append(
                        fits.row(d, s, label, x["mult"], x["eta"], x["penalty"])
                    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/train.npy"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = schedule()
    if a.out is None:
        print(json.dumps(rows))
        return
    spec = json.loads((width.REPO / width.REGISTRY / (STUDY + ".json")).read_text())[
        "protocol"
    ]
    if spec["plan"] != rows or spec["pairs"] != list(pairs()):
        raise ValueError("changed pair selection")
    for k, v in spec["source_hashes"].items():
        if fits.digest(width.REPO / k) != v:
            raise ValueError("changed source")
    finite.run(rows, a.train, a.out, "cuda")


if __name__ == "__main__":
    main()

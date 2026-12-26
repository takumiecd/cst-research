"""Freeze a two-point estimate and test it on held-out widths, counts and seeds."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_grid_probe as probe
from scripts import split_ffn_matrix as fits
from scripts import split_width as width
from scripts.split_4096_report import read, write

STUDY = "split-ffn-transfer-20261226"
EXTRA = (846034, 846035, 846036)
UNSEEN_D = (320, 640, 896)
UNSEEN_M = (7, 21, 42, 84, 140)
TARGET = 0.13571109374364215
B = 0.7056169864999123
C = 0.017175278189466237


def h(m):
    if m <= 0:
        raise ValueError("positive count required")
    return math.sqrt(B * m + C * m * m)


def rates(d, m):
    eta = TARGET / h(m)
    return eta, probe.product(d, m) / eta


def validate_calibration(rows):
    def mean(m, key):
        xs = [x for x in rows if int(x["width"]) == 256 and int(x["mult"]) == m]
        if sorted(int(x["seed"]) for x in xs) != list(probe.SEEDS):
            raise ValueError("missing calibration")
        return st.mean(float(x[key]) for x in xs)

    for m in (14, 112):
        if not (
            math.isclose(mean(m, "H"), h(m), rel_tol=1e-10)
            and math.isclose(mean(m, "dense_actual"), TARGET, rel_tol=1e-10)
        ):
            raise ValueError("different calibration values")


def approaches(m):
    slope = math.log(h(112) / h(14)) / math.log(8)
    p = TARGET / h(112)
    return {
        "quadratic": TARGET / h(m),
        "sqrt": p * math.sqrt(112 / m),
        "linear": p * (112 / m),
        "power": p * (112 / m) ** slope,
    }


def errors(rows):
    keys = {(int(x["seed"]), int(x["width"]), int(x["mult"])) for x in rows}
    if len(keys) != len(rows) or keys != {
        (s, d, m) for s in EXTRA for d in UNSEEN_D for m in UNSEEN_M
    }:
        raise ValueError("unmatched holdout")
    for tag in approaches(112):
        e = [
            abs(approaches(int(x["mult"]))[tag] / float(x["eta_match"]) - 1)
            for x in rows
        ]
        yield {"method": tag, "mean": st.mean(e), "max": max(e)}


def observe(train):
    for s in EXTRA:
        for d in UNSEEN_D:
            ref = probe.dense(d, s, train)
            for m in UNSEEN_M:
                yield probe.measure(d, m, s, train, ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge", type=Path)
    parser.add_argument("--out", type=Path, default=width.REPO / "docs")
    args = parser.parse_args()
    if args.output:
        import numpy as np
        import torch

        from scripts import run_split as core

        if (
            fits.digest(args.train)
            != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
            or core.source()["torchcst"] != width.protocol()["source_hashes"]["runtime"]
        ):
            raise ValueError("wrong data or runtime")
        torch.set_num_threads(1)
        train = torch.from_numpy(np.load(args.train, allow_pickle=False))
        with args.output.open("x", newline="") as f:
            writer = None
            for v in observe(train):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(v), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(v)
                f.flush()
                print(v["seed"], v["width"], v["mult"], v["eta_match"], flush=True)
        return

    def path(s):
        return args.out / f"{STUDY}-{s}.csv"

    if args.merge:
        rows = [r for s in probe.SEEDS for r in read(args.merge / f"grid{s}.csv")]
        validate_calibration(rows)
        holdout = read(args.merge / "holdout.csv")
        list(errors(holdout))
        write(path("grid"), rows)
        write(path("calibration"), read(args.merge / "calibration.csv"))
        write(path("holdout"), holdout)
    else:
        validate_calibration(read(path("grid")))
        holdout = read(path("holdout"))
    for v in errors(holdout):
        print(json.dumps(v))


if __name__ == "__main__":
    main()

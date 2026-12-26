"""Test first-step count forecasts when the regularization coefficient is fixed."""

import argparse
import json
import math
from pathlib import Path

from scripts import split_ffn_matrix as fits
from scripts import split_ffn_transfer as theory
from scripts import split_ffn_transfer_step as probe
from scripts import split_width as width

STUDY = "split-ffn-fixed-penalty-20261226"
SEEDS = (846081, 846082, 846083)
WIDTHS = (256, 512, 1024)
PENALTIES = (0.001, 0.01, 1 / 64, 1 / 32, 1 / 8, 1.0)
K0 = theory.probe.K0


def solve(d, penalty, target=theory.TARGET):
    """Solve m sqrt(b+c m) = rhs on the positive half-line."""
    if not all(math.isfinite(x) and x > 0 for x in (d, penalty, target)):
        raise ValueError("positive finite width, penalty and response target required")
    rhs = math.sqrt(112 * (d / 256)) * target * penalty / K0
    if not math.isfinite(rhs) or rhs <= 0:
        raise ValueError("unrepresentable target")
    b, c = theory.B, theory.C
    upper = min(
        rhs / math.sqrt(b), math.exp((math.log(rhs) - 0.5 * math.log(c)) * 2 / 3)
    )
    lower = 0.0
    for _ in range(64):
        m = (lower + upper) * 0.5
        if m * math.sqrt(b + c * m) < rhs:
            lower = m
        else:
            upper = m
    m = (lower + upper) * 0.5
    if m <= 0 or not math.isclose(
        m * math.sqrt(b + c * m), rhs, rel_tol=1e-12, abs_tol=0.0
    ):
        raise ArithmeticError("unresolved initial response equation")
    return m


def elasticity(m):
    """Log derivative of A=Dm with respect to width for fixed target and penalty."""
    b, c = theory.B, theory.C
    if not math.isfinite(m) or m <= 0:
        raise ValueError("positive finite multiplier required")
    return 1 + (b + c * m) / (2 * b + 3 * c * m)


def candidate(d, penalty, target=theory.TARGET):
    if not isinstance(d, int) or d < 32 or d % 32:
        raise ValueError("width must be a multiple of 32")
    root = solve(d, penalty, target)
    m = round(root)
    if m < 1:
        raise ValueError("nearest multiple gives zero Atoms")
    eta = theory.probe.product(d, m) / penalty
    return {
        "width": d,
        "penalty": penalty,
        "continuous_mult": root,
        "mult": m,
        "atoms": m * d,
        "eta": eta,
        "estimated": eta * theory.h(m),
        "power": elasticity(root),
        "ffn_share": 5 * m / (4 * d),
        "sites": int(m <= 4 * d),
        "within": int(5 * m <= 4 * d),
    }


def candidates():
    return [candidate(d, p) for d in WIDTHS for p in PENALTIES]


def schedule():
    result = []
    for s in SEEDS:
        for d in WIDTHS:
            result.append(fits.row(d, s, "dense", 0, 0.001 * 256 / d, 0))
            for p in PENALTIES:
                a = candidate(d, p)
                if a["within"]:
                    result.append(fits.row(d, s, "fixed", a["mult"], a["eta"], p))
    return result


def check():
    spec = json.loads((width.REPO / width.REGISTRY / (STUDY + ".json")).read_text())[
        "protocol"
    ]
    if spec["plan"] != schedule() or spec["candidates"] != candidates():
        raise ValueError("changed plan or candidate count")
    for name, h in spec["source_hashes"].items():
        if fits.digest(width.REPO / name) != h:
            raise ValueError("wrong code")
    return spec


def ideal(train, out):
    import numpy as np
    import torch

    from scripts import run_split as core
    from scripts.split_4096_report import write

    spec = check()
    if fits.digest(train) != spec["train_sha256"] or core.source() != {
        "runner": spec["original"]["auto"],
        "torchcst": spec["original"]["runtime"],
        "protocol": spec["original"]["original"],
    }:
        raise ValueError("unexpected training data or source")
    torch.set_num_threads(1)
    data = torch.from_numpy(np.load(train, allow_pickle=False))
    rows = []
    for x in schedule():
        d, s, m = x["width"], x["seed"], x["mult"]
        if not m:
            ref = theory.probe.dense(d, s, data)
            continue
        z = theory.probe.measure(d, m, s, data, ref)
        if not math.isclose(z["product"], x["eta"] * x["penalty"]):
            raise ValueError("penalty product mismatch")
        rows.append({**x, **z, "linear_change": x["eta"] * z["H"]})
        print("IDEAL", d, s, m, rows[-1]["linear_change"], flush=True)
    write(out, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/train.npy"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path)
    group.add_argument("--ideal", type=Path)
    group.add_argument("--candidates", action="store_true")
    group.add_argument("--width", type=int)
    p.add_argument("--penalty", type=float)
    p.add_argument("--target", type=float)
    a = p.parse_args()
    if a.width is not None or a.penalty is not None or a.target is not None:
        if a.width is None or a.penalty is None:
            p.error("supply both --width and --penalty")
        print(
            json.dumps(
                candidate(
                    a.width, a.penalty, theory.TARGET if a.target is None else a.target
                )
            )
        )
    elif a.candidates:
        print(json.dumps(candidates()))
    elif a.ideal:
        ideal(a.train, a.ideal)
    elif a.out:
        check()
        probe.run(schedule(), a.train, a.out, "cuda")
    else:
        print(json.dumps(schedule()))


if __name__ == "__main__":
    main()

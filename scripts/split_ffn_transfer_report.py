"""Pair actual FP32 first updates with Dense and the ideal-grid Jacobian under the frozen rates."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_transfer as theory
from scripts import split_ffn_transfer_step as steps
from scripts.split_4096_report import DOCS, write
from scripts.split_ffn_matrix import digest
from scripts.split_ffn_matrix_report import spec, table

NAME = theory.STUDY


def count_from_change(d, eta, change):
    """Return a continuous count on the fitted K schedule, without rounding."""
    if not all(math.isfinite(v) and v > 0 for v in (d, eta, change)):
        raise ValueError("positive finite inputs required")
    h = change / eta
    return (
        d * 2 * h * h / (theory.B + math.hypot(theory.B, 2 * math.sqrt(theory.C) * h))
    )


def count_from_product(d, eta, penalty):
    """Independently invert the imposed K schedule as a compatibility check."""
    if not all(math.isfinite(v) and v > 0 for v in (d, eta, penalty)):
        raise ValueError("positive finite inputs required")
    return d * 112 * (d / 256) * (eta * penalty / theory.probe.K0) ** 2


def inverse_errors(rows):
    errors = []
    for v in rows:
        d = int(v["width"])
        a = int(v["atoms"])
        eta = float(v["eta_match"])
        target = float(v["dense_actual"])
        if not math.isclose(count_from_product(d, eta, float(v["lambda_match"])), a):
            raise ValueError("wrong product")
        errors.append(abs(count_from_change(d, eta, target) / a - 1))
    return {
        "n": len(rows),
        "mean_absolute_count_error": st.mean(errors),
        "median": st.median(errors),
        "max": max(errors),
    }


def median_u(row, role):
    """Invert the monotone retention map at the lower median for equal |a|."""
    c = {"up": 4, "down": 1}[role]
    a = math.sqrt(c / (3 * int(row["mult"])))
    r = float(row["r_" + role])
    if not 0 < r < 1:
        raise ValueError("cannot invert a saturated value")
    return float(row["product"]) * a * r / (1 - r) - theory.probe.EPS / a


def exponents(rows):
    for role in ("up", "down"):
        slopes = []
        for seed in theory.probe.SEEDS:
            for m in (4, 8, 14, 28, 56, 112):
                pair = sorted(
                    (int(x["width"]), median_u(x, role))
                    for x in rows
                    if int(x["mult"]) == m
                    and int(x["seed"]) == seed
                    and int(x["width"]) in (256, 1024)
                )
                if [d for d, _ in pair] != [256, 1024]:
                    raise ValueError("unmatched width endpoints")
                slopes.append(math.log(pair[1][1] / pair[0][1]) / math.log(4))
        yield {
            "role": role,
            "n": len(slopes),
            "mean_exponent": st.mean(slopes),
            "min": min(slopes),
            "max": max(slopes),
        }


def verified(folder):
    raw = json.loads((folder / "verified.json").read_text())
    s = spec(NAME)
    orig = s["original"]
    if raw != {
        "source": {
            "runner": orig["explicit"],
            "torchcst": orig["runtime"],
            "protocol": orig["original"],
        },
        "train": s["train_sha256"],
        "torch": "2.9.1+cu128",
        "cuda": "12.8",
        "device": "NVIDIA RTX 6000 Ada Generation",
    }:
        raise ValueError("wrong run identity")
    plan = steps.schedule()
    if plan != s["plan"]:
        raise ValueError("unregistered diagnostic")
    anchors = {}
    refs = {
        (int(x["seed"]), int(x["width"]), int(x["mult"])): x
        for kind in ("holdout", "grid")
        for x in table(NAME, kind)
    }
    for i, item in enumerate(plan):
        path = folder / f"{i:03d}.json"
        v = json.loads(path.read_text())
        d, m, seed = item["width"], item["mult"], item["seed"]
        if not (
            all(v[k] == field for k, field in item.items())
            and all(
                math.isfinite(v[k])
                for k in (
                    "initial",
                    "change",
                    "next_before",
                    "next_gain",
                    "max_step_error",
                )
            )
            and v["initial"] > 0
            and v["change"] > 0
            and v["diagnostic_seconds"] > 0
            and v["peak_reserved"] >= v["peak_allocated"] > 0
        ):
            raise ValueError("wrong GPU measurement")
        if not m:
            anchors[d, seed] = v
            if v["center_unchanged"] is not None:
                raise ValueError("centers in Dense model")
        else:
            dense = anchors[d, seed]
            x = refs[seed, d, m]
            if not (
                dense["order"] == x["order"] == v["order"]
                and 0 <= v["center_unchanged"] <= 1
                and abs(float(x["dense_actual"]) - dense["change"]) < 5e-4
                and math.isclose(float(x["product"]), item["eta"] * item["penalty"])
            ):
                raise ValueError("unpaired first step")
        yield {
            "job": f"{s['job']}-{i:03d}",
            **v,
            "ratio": v["change"] / dense["change"] if m else 1.0,
            "ratio_predicted": item["eta"] * float(x["H"]) / dense["change"]
            if m
            else "",
            "delta_gain": v["next_gain"] - dense["next_gain"] if m else 0,
            "file_sha256": digest(path),
        }


def accuracy(rows):
    if len(rows) != len(steps.schedule()):
        raise ValueError("missing first steps")
    for tag in ("holdout", "grid"):
        g = [r for r in rows if r["rule"] == tag and int(r["mult"])]
        err = [abs(float(r["ratio"]) - 1) for r in g]
        yield {
            "panel": tag,
            "n": len(g),
            "mean_error": st.mean(err),
            "max_error": max(err),
            "linearization_error": st.mean(
                abs(float(r["ratio_predicted"]) / float(r["ratio"]) - 1) for r in g
            ),
            "min_ratio": min(float(r["ratio"]) for r in g),
            "max_ratio": max(float(r["ratio"]) for r in g),
            "mean_delta_gain": st.mean(float(r["delta_gain"]) for r in g),
        }


def merge_energy(folder):
    from scripts.split_4096_report import read

    grid = table(NAME, "grid")
    for d in (256, 512, 1024):
        for seed in theory.probe.SEEDS:
            rows = read(folder / f"energy{d}-{seed}.csv")
            if len(rows) != 36:
                raise ValueError("incomplete groups")
            for m in (4, 8, 14, 28, 56, 112):
                (ref,) = [
                    r
                    for r in grid
                    if (int(r["width"]), int(r["seed"]), int(r["mult"])) == (d, seed, m)
                ]
                for sh in (0, 1):
                    g = [
                        x
                        for x in rows
                        if int(x["mult"]) == m and int(x["shuffle"]) == sh
                    ]
                    if [int(x["block"]) for x in g] != [0, 1, 2] or not math.isclose(
                        st.mean(float(x["H"]) for x in g), float(ref["H"]), rel_tol=1e-5
                    ):
                        raise ValueError("inconsistent branch or derivative")
                    for x in g:
                        if (
                            x["order"] != ref["order"]
                            or int(x["width"]) != d
                            or int(x["seed"]) != seed
                            or abs(
                                float(x["mean_self"]) * m
                                + float(x["mean_pair"]) * m * (m - 1)
                                - float(x["energy"])
                            )
                            > 1e-5
                            or float(x["reconstruction_error"]) > 1e-5
                        ):
                            raise ValueError("group decomposition failed")
                        yield {
                            k: v
                            for k, v in x.items()
                            if k not in ("elapsed_s", "order")
                        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    p.add_argument("--energy", type=Path)
    p.add_argument("--out", type=Path, default=DOCS)
    args = p.parse_args()
    if args.energy:
        write(args.out / f"{NAME}-energy.csv", list(merge_energy(args.energy)))
        if not args.runs:
            return
    if args.runs:
        rows = list(verified(args.runs))
        write(args.out / f"{NAME}-finite.csv", rows)
    else:
        rows = table(NAME, "finite")
    for x in accuracy(rows):
        print(json.dumps(x))
    for x in exponents(table(NAME, "grid")):
        print(json.dumps(x))
    print(json.dumps(inverse_errors(table(NAME, "holdout"))))


if __name__ == "__main__":
    main()

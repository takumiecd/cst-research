"""Audit preregistered count forecasts and their measured step and training errors."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_inverse as iv
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts.split_4096_report import DOCS, read, write


def first_rows(folder):
    p = audit.spec(iv.STUDY)
    meta = json.loads((folder / "verified.json").read_text())
    orig = p["original"]
    if meta != {
        "source": {
            "runner": orig["explicit"],
            "torchcst": orig["runtime"],
            "protocol": orig["original"],
        },
        "train": p["train_sha256"],
        "torch": "2.9.1+cu128",
        "cuda": "12.8",
        "device": "NVIDIA RTX 6000 Ada Generation",
    }:
        raise ValueError("invalid finite step identity")
    if p["first_plan"] != iv.first_plan():
        raise ValueError("changed step forecasts")
    ref = {}
    for i, x in enumerate(iv.first_plan()):
        path = folder / f"{i:03d}.json"
        v = json.loads(path.read_text())
        if not (
            all(v[k] == val for k, val in x.items())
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
            and min(v["initial"], v["change"], v["diagnostic_seconds"]) > 0
            and v["peak_reserved"] >= v["peak_allocated"] > 0
        ):
            raise ValueError("invalid step")
        key = x["width"], x["seed"]
        if not x["mult"]:
            ref[key] = v
        a = iv.predict(x["width"], x["eta"]) if x["mult"] else None
        yield {
            "job": f"{p['job']}-step-{i:03d}",
            **v,
            "continuous": a["continuous"] if a else "",
            "atoms": a["atoms"] if a else 0,
            "predicted": a["predicted"] if a else "",
            "ratio_to_target": v["change"] / iv.theory.TARGET,
            "ratio_to_dense": v["change"] / ref[key]["change"],
            "sha256": fits.digest(path),
        }


def check_steps(rows):
    if len(rows) != 63:
        raise ValueError("incomplete first-step study")
    refs = {}
    orders = {}
    for r, item in zip(rows, iv.first_plan(), strict=True):
        if not all(str(r[t]) == str(k) for t, k in item.items()):
            raise ValueError("step was not planned")
        d, s, m = item["width"], item["seed"], item["mult"]
        if not m:
            refs[d, s] = float(r["change"])
        else:
            pred = iv.predict(d, item["eta"])
            if not (
                all(
                    float(r[k]) == pred[k]
                    for k in ("continuous", "atoms", "predicted", "eta", "penalty")
                )
                and 0 <= float(r["center_unchanged"]) <= 1
            ):
                raise ValueError("count mismatch")
        if not (
            math.isclose(
                float(r["change"]) / iv.theory.TARGET, float(r["ratio_to_target"])
            )
            and math.isclose(
                float(r["change"]) / refs[d, s], float(r["ratio_to_dense"])
            )
            and orders.setdefault(s, r["order"]) == r["order"]
        ):
            raise ValueError("invalid step pairing")
    return orders


def step_summary(rows):
    check_steps(rows)
    for eta in (None, *iv.RATES):
        g = [
            r
            for r in rows
            if int(r["mult"]) and (eta is None or float(r["eta"]) == eta)
        ]
        err = [abs(float(x["ratio_to_target"]) - 1) for x in g]
        yield {
            "rate": eta,
            "n": len(g),
            "mean": st.mean(err),
            "max": max(err),
            "rounding_error": st.mean(
                abs(float(x["predicted"]) / iv.theory.TARGET - 1) for x in g
            ),
            "vs_dense": st.mean(abs(float(x["ratio_to_dense"]) - 1) for x in g),
            "next_gain": st.mean(float(x["next_gain"]) for x in g),
        }


def paired(rows, steps):
    audit.verify_pairs(rows, iv.schedule())
    orders = check_steps(steps)
    refs = {int(x["seed"]): x for x in rows if x["rule"] == "dense"}
    for r in rows:
        s = int(r["seed"])
        dense = refs[s]
        if orders[s] != r["order"] or float(r["lr"]) != float(dense["lr"]):
            raise ValueError("different orders or ordinary rates")
        if r["rule"] == "dense":
            continue
        err = {t: float(r[t]) - float(dense[t]) for t in audit.HISTORY}
        yield {
            "job": r["job"],
            "reference": dense["job"],
            "seed": s,
            "eta": r["eta"],
            "atoms": r["atoms"],
            **err,
            "pass": int(max(err[t] for t in audit.FINAL) <= iv.MARGIN),
        }


def training_summary(rows, steps):
    diffs = list(paired(rows, steps))
    for eta in iv.TRAJECTORIES:
        g = [x for x in diffs if float(x["eta"]) == eta]
        if sorted(v["seed"] for v in g) != list(iv.SEEDS):
            raise ValueError("missing paired row")
        means = {t: st.mean(x[t] for x in g) for t in audit.HISTORY}
        yield {
            "eta": eta,
            "atoms": int(g[0]["atoms"]),
            **means,
            "seeds": sum(x["pass"] for x in g),
            "pass": int(max(means[k] for k in audit.FINAL) <= iv.MARGIN),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DOCS)
    p.add_argument("--first", type=Path)
    a = p.parse_args()
    dst = a.out / f"{iv.STUDY}-first.csv"
    gaps = a.out / f"{iv.STUDY}-gaps.csv"
    rows = read(a.out / f"{iv.STUDY}-measures.csv")
    if a.first:
        first = list(first_rows(a.first))
        differences = list(paired(rows, first))
        write(dst, first)
        write(gaps, differences)
    data = read(dst)
    if read(gaps) != [{k: str(v) for k, v in r.items()} for r in paired(rows, data)]:
        raise ValueError("unverified pair differences")
    for r in step_summary(data):
        print(json.dumps(r))
    for r in training_summary(rows, data):
        print(json.dumps(r))


if __name__ == "__main__":
    main()

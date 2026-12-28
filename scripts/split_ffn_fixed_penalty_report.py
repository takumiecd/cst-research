"""Audit finite and linearized responses for the fixed-penalty experiment."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_fixed_penalty as study
from scripts.split_4096_report import DOCS, read, write
from scripts.split_ffn_matrix import digest


def raw(folder, ideal):
    reg = study.check()
    original = reg["original"]
    verified = json.loads((folder / "verified.json").read_text())
    if verified != {
        "source": {
            "runner": original["explicit"],
            "torchcst": original["runtime"],
            "protocol": original["original"],
        },
        "train": reg["train_sha256"],
        "torch": "2.9.1+cu128",
        "cuda": "12.8",
        "device": "NVIDIA RTX 6000 Ada Generation",
    }:
        raise ValueError("unverified hardware or data")
    theory = iter(read(ideal))
    refs = {}
    for i, item in enumerate(study.schedule()):
        file = folder / f"{i:03d}.json"
        v = json.loads(file.read_text())
        if (
            any(
                not math.isfinite(v[k])
                for k in (
                    "next_before",
                    "next_gain",
                    "initial",
                    "change",
                    "max_step_error",
                    "diagnostic_seconds",
                )
            )
            or min(v["initial"], v["change"], v["diagnostic_seconds"]) <= 0
            or not v["peak_reserved"] >= v["peak_allocated"] > 0
            or any(v[k] != x for k, x in item.items())
        ):
            raise ValueError("invalid finite update")
        key = item["width"], item["seed"]
        if item["mult"]:
            t = next(theory)
            if (
                any(t[k] != str(val) for k, val in item.items())
                or t["order"] != v["order"]
                or not math.isclose(float(t["dense_actual"]), refs[key], rel_tol=1e-3)
            ):
                raise ValueError("linearization mismatch")
        else:
            refs[key] = v["change"]
            t = {}
        yield {
            "job": f"lv26-{i:03d}",
            **v,
            "atoms": t.get("atoms", 0),
            "linear_change": t.get("linear_change", ""),
            "sensitivity": t.get("H", ""),
            "cosine": t.get("cosine", ""),
            "center_up": t.get("r_up", ""),
            "center_down": t.get("r_down", ""),
            "ratio_to_target": v["change"] / study.theory.TARGET,
            "ratio_to_dense": v["change"] / refs[key],
            "sha256": digest(file),
        }
    if next(theory, None) is not None:
        raise ValueError("extra CPU estimates")


def audit(rows):
    refs = {}
    orders = {}
    for r, item in zip(rows, study.schedule(), strict=True):
        if any(r[k] != str(x) for k, x in item.items()):
            raise ValueError("mismatched settings")
        d, s = item["width"], item["seed"]
        move = float(r["change"])
        if move <= 0 or orders.setdefault(s, r["order"]) != r["order"]:
            raise ValueError("invalid measurement or order")
        if item["mult"]:
            if (
                int(r["atoms"]) != item["mult"] * d
                or not math.isclose(
                    float(r["linear_change"]), item["eta"] * float(r["sensitivity"])
                )
                or not 0 <= float(r["center_unchanged"]) <= 1
            ):
                raise ValueError("invalid linear measurement")
        else:
            refs[d, s] = move
        if not (
            math.isclose(float(r["ratio_to_target"]), move / study.theory.TARGET)
            and math.isclose(float(r["ratio_to_dense"]), move / refs[d, s])
        ):
            raise ValueError("invalid response ratio")


def summary(rows):
    audit(rows)
    cases = [r for r in rows if int(r["mult"])]
    for key, group in [
        ("all", cases),
        ("up_to_140", [x for x in cases if int(x["mult"]) <= 140]),
        ("above_140", [x for x in cases if int(x["mult"]) > 140]),
    ]:
        errors = [abs(float(x["ratio_to_target"]) - 1) for x in group]
        yield {
            "group": key,
            "n": len(group),
            "mean": st.mean(errors),
            "max": max(errors),
            "within5": sum(e <= 0.05 for e in errors),
            "vs_dense": st.mean(abs(float(x["ratio_to_dense"]) - 1) for x in group),
            "ideal_target": st.mean(
                abs(float(x["linear_change"]) / study.theory.TARGET - 1) for x in group
            ),
            "ideal_actual": st.mean(
                abs(float(x["linear_change"]) / float(x["change"]) - 1) for x in group
            ),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DOCS)
    p.add_argument("--runs", type=Path)
    p.add_argument("--ideal", type=Path)
    a = p.parse_args()
    if bool(a.ideal) != bool(a.runs):
        p.error("provide --ideal and --runs together")
    scores = a.out / f"{study.STUDY}-finite.csv"
    counts = a.out / f"{study.STUDY}-candidates.csv"
    expected = study.candidates()
    if a.runs:
        items = list(raw(a.runs, a.ideal))
        audit([{k: str(v) for k, v in x.items()} for x in items])
        write(scores, items)
        write(counts, expected)
    if read(counts) != [{k: str(v) for k, v in r.items()} for r in expected]:
        raise ValueError("changed forecast")
    for entry in summary(read(scores)):
        print(json.dumps(entry))


if __name__ == "__main__":
    main()

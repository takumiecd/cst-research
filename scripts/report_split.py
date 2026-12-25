"""Compare a complete paired cohort. Reject missing or mixed trials."""

import argparse
import csv
import json
import sys
from pathlib import Path

from scripts.run_split import SPEC, plan


def report(folder, phase, task):
    runs = {}
    pair = {}
    cohort = None
    for index, cfg in enumerate(plan(phase, task)):
        trial = folder / phase / task / f"{index:03d}"
        row = json.loads((trial / "result.json").read_text())
        if row["config"] != cfg or row["final"]["step"] != cfg["steps"]:
            raise ValueError(f"unexpected or incomplete trial {index}")
        if row["data"] != json.loads(SPEC.read_text())["protocol"]["sha256"]:
            raise ValueError("data changed")
        contract = [row[k] for k in ["device", "torch", "cuda", "source", "data"]]
        if cohort and contract != cohort:
            raise ValueError("mixed runtime or source")
        cohort = contract
        seed = cfg["seed"]
        if pair.setdefault(seed, row["order"]) != row["order"]:
            raise ValueError("unpaired data")
        runs[seed, cfg["width"], cfg["arm"], cfg["mult"]] = row
    for (seed, width, arm, mult), r in runs.items():
        base = runs[seed, width, "dense", 0]
        yield {
            "phase": phase,
            "task": task,
            "seed": seed,
            "width": width,
            "arm": arm,
            "mult": mult,
            "params": r["params"],
            "atoms": sum(r["sites"].values()),
            "params_ratio": r["params"] / base["params"],
            "val_ce": r["final"]["val_ce"],
            "delta_ce": r["final"]["val_ce"] - base["final"]["val_ce"],
            "accuracy": r["final"]["accuracy"],
            "delta_accuracy": r["final"]["accuracy"] - base["final"]["accuracy"],
            **{k: r[k] for k in ["ms_per_step", "peak_allocated", "peak_reserved"]},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["smoke", "pilot", "confirm", "scale"])
    p.add_argument("task", choices=["wiki", "cifar"])
    p.add_argument("--out", type=Path, default=Path("evidence"))
    a = p.parse_args()
    rows = list(report(a.out, a.phase, a.task))
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

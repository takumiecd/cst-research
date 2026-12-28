"""Contrast two executions of one FFN training panel without pooling seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts import split_ffn_fast as parent
from scripts import split_width as width
from scripts.split_4096_report import read, write
from scripts.split_ffn_matrix import digest

STUDY = "split-ffn-replay-20261227"
JOB = "fr27"
SLICES = ("prefix", "tail")
LOSSES = ("initial", "ce1920", "ce3840", "ce5760", *SLICES)
IDENTITY = (
    "width",
    "seed",
    "rule",
    "mult",
    "eta",
    "penalty",
    "atoms",
    "params",
    "lr",
    "order",
    "ordinary",
    "ffn",
    "start_sha256",
)


def _pair(a, b):
    for key in IDENTITY:
        if str(a[key]) != str(b[key]):
            raise ValueError(f"{a['job']} changed {key}")
    for x in (a, b):
        if (
            not all(math.isfinite(float(x[k])) for k in (*LOSSES, "ms"))
            or float(x["ms"]) <= 0
        ):
            raise ValueError("invalid timing or loss")
    return {
        "original": a["job"],
        "replay": b["job"],
        "width": int(a["width"]),
        "seed": int(a["seed"]),
        "rule": a["rule"],
        **{k: float(b[k]) - float(a[k]) for k in LOSSES},
        "same_history": int(a["history_sha256"] == b["history_sha256"]),
        "time_ratio": float(b["ms"]) / float(a["ms"]),
    }


def compare(original, replica):
    changes = []
    refs = {}
    for i, (a, b) in enumerate(zip(original, replica, strict=True)):
        if a["job"] != f"{parent.JOB}-{i:03d}" or b["job"] != f"{JOB}-{i:03d}":
            raise ValueError("wrong sequence")
        change = _pair(a, b)
        changes.append(change)
        if change["rule"] == "dense":
            key = change["width"], change["seed"]
            if key in refs:
                raise ValueError("duplicate Dense")
            refs[key] = (a, b)
    groups = defaultdict(list)
    seen = set()
    for change, a, b in zip(changes, original, replica, strict=True):
        w, s, r = change["width"], change["seed"], change["rule"]
        if (w, s, r) in seen or (w, s) not in refs:
            raise ValueError("unmatched pair")
        seen.add((w, s, r))
        ar, br = refs[w, s]
        if any(str(a[k]) != str(ar[k]) for k in ("order", "ordinary")):
            raise ValueError("different data or ordinary parameters within a pair")
        for j, run, ref in (("original", a, ar), ("replay", b, br)):
            gaps = [float(run[k]) - float(ref[k]) for k in SLICES]
            for k, v in zip(SLICES, gaps, strict=True):
                change[j + "_" + k] = v
            change[j + "_pass"] = int(max(gaps) <= 0.02)
        groups[w, r].append(change)
    summary = []
    for (w, r), group in groups.items():
        if {v["seed"] for v in group} != {s for width_, s in refs if width_ == w}:
            raise ValueError("incomplete seed panel")
        q = {"width": w, "rule": r, "seeds": len(group)}
        for run in ("original", "replay"):
            gaps = [mean(v[run + "_" + k] for v in group) for k in SLICES]
            for k, gap in zip(SLICES, gaps, strict=True):
                q[run + "_" + k] = gap
            q[run + "_pass"] = int(max(gaps) <= 0.02)
        q["seed_decisions_changed"] = sum(
            v["original_pass"] != v["replay_pass"] for v in group
        )
        q["mean_decision_changed"] = int(q["original_pass"] != q["replay_pass"])
        summary.append(q)
    return changes, summary


def audit(runs, out):
    reg = width.REPO / width.REGISTRY
    study = json.loads((reg / (STUDY + ".json")).read_text())
    origin = json.loads((reg / (parent.STUDY + ".json")).read_text())
    p = study["protocol"]
    lock = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    ref = width.REPO / "docs" / (parent.STUDY + "-measures.csv")
    if not (
        study["id"] == STUDY
        and p["job"] == JOB
        and lock == "50d99ded011ae9479e76d2e4332cc9b90cb1b6a65c1f7adf58a28cdd38513d4c"
        and origin["execution"]["archives"]["measurements"]
        == p["original_measurements"]
        and digest(ref) == p["source_table_sha256"]
        and parent.registered(p["runtime"], p["runner"], audit=True) == p["plan"]
    ):
        raise ValueError("changed replication protocol or input")
    results = parent.audit_rows(runs, p["plan"], JOB, p["runtime"], p["runner"])
    original = read(ref)
    changes, summary = compare(original, results)
    if (len(changes), len(summary)) != (45, 15):
        raise ValueError("wrong replay size")
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in (
        ("measures", results),
        ("changes", changes),
        ("summary", summary),
    ):
        f = out / f"{STUDY}-{label}.csv"
        if not f.exists():
            write(f, rows)
        if read(f) != [{k: str(v) for k, v in entry.items()} for entry in rows]:
            raise ValueError("different archived " + label)
        print(f.name, len(rows), digest(f))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=width.REPO / "docs")
    opts = cli.parse_args()
    audit(opts.runs, opts.out)

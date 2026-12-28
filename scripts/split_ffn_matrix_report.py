"""Verify and pair the two FFN learning rates and penalties on a matched width grid."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_matrix as fits
from scripts import split_width as width
from scripts.split_4096_report import DOCS, read, write

FINAL = ("prefix", "tail")
HISTORY = ("ce1920", "ce3840", "ce5760", *FINAL)
CELLS = ("base", "eta_only", "lambda_only", "paired")
STEPS = (1920, 3840, 5760, 7680)


def spec(name):
    return json.loads((width.REPO / width.REGISTRY / (name + ".json")).read_text())[
        "protocol"
    ]


def table(name, label):
    return read(DOCS / f"{name}-{label}.csv")


def historical():
    return {
        (int(x["width"]), int(x["seed"])): x
        for x in table("split-4096-20261226", "reference")
        if x["arm"] == "dense"
    }


def parameters(d, m):
    return 12 * d * d + 590 * d + (30 * m * d if m else 24 * d * d)


def audit(folder, i, item, job):
    path = folder / f"{i:03d}"
    files = {
        key: path / f"{key}.json"
        for key in ("start", "result", "history", "tail", "checked")
    }
    b, r, h, t, c = (json.loads(p.read_text()) for p in files.values())
    d, seed, m = item["width"], item["seed"], item["mult"]
    lr = 0.001 * min(1, 256 / d)
    eta = item["eta"]
    a = m * d
    cfg = {
        "width": d,
        "seed": seed,
        "task": "wiki",
        "phase": "scale",
        "arm": "ffn" if m else "dense",
        "mult": m,
        "layers": 3,
        "expand": 4,
        "heads": d // 32,
        "lr": lr,
        "penalty": item["penalty"],
        "steps": 7680,
        "batch": 24,
        "transport_first": True,
        "transport_second": False,
        "atom_scale": eta / lr,
        "rule": item["rule"],
    }
    origin = width.protocol()
    hashes = origin["source_hashes"]
    sites = (
        {f"blocks.{j}.{s}": a for j in range(3) for s in ("up", "down")} if m else {}
    )
    src = {
        "torchcst": hashes["runtime"],
        "runner": hashes["explicit"],
        "protocol": hashes["original"],
    }
    if not (
        r["config"] == cfg == t["config"]
        and r["data"]
        == json.loads((width.REPO / width.ORIGINAL).read_text())["protocol"]["sha256"]
        and r["source"] == t["source"] == src
        and all(r[k] == v for k, v in b.items())
        and r["device"] == "NVIDIA RTX 6000 Ada Generation"
        and r["capability"] == [8, 9]
        and r["torch"] == "2.9.1+cu128"
        and r["cuda"] == "12.8"
        and r["warmup"] == 10
        and r["order"] == t["order"]
        and r["params"] == parameters(d, m)
        and r["atom_params"] == 30 * a
        and r["sites"] == sites
        and c["steps"] == 7680
        and c["penalty"] == item["penalty"]
        and c["rates"] == ([lr, lr * (eta / lr)] if m else [lr])
        and all(
            len(bytes.fromhex(x)) == 32
            for x in (c["checkpoint"], c["ordinary"], c["ffn"], r["order"])
        )
    ):
        raise ValueError(f"unexpected source, training condition or optimizer at {i}")
    v = r["final"]["val_ce"]
    tail = t["tail"]
    if not (
        tuple(x["step"] for x in h) == STEPS
        and r["final"] == h[-1]
        and all(
            x["targets"] == 131072
            and math.isfinite(x["val_ce"])
            and math.isfinite(x["train_ce"])
            for x in h
        )
        and abs(t["prefix"]["val_ce"] - v) <= 1e-5
        and t["prefix"]["targets"] == 131072
        and abs(c["restored"] - v) <= 1e-5
        and math.isfinite(c["reset"] + c["removed"] + r["initial"]["val_ce"])
        and t["tail_sha256"] == origin["supplement"]["tail_npy_sha256"]
        and tail["targets"] == 1015808
        and len(tail["block_ce"]) == len(tail["block_correct"]) == 124
        and abs(st.mean(tail["block_ce"]) - tail["val_ce"]) < 1e-10
        and abs(sum(tail["block_correct"]) / tail["targets"] - tail["accuracy"]) < 1e-10
        and 0 < r["ms_per_step"] < math.inf
        and 0 < r["setup_s"] < math.inf
        and 0 < r["peak_allocated"] <= r["peak_reserved"]
    ):
        raise ValueError(f"unexpected measurements at {i}")
    return {
        "job": f"{job}-{i:03d}",
        **item,
        "atoms": a,
        "params": r["params"],
        "lr": lr,
        "order": r["order"],
        "ordinary": c["ordinary"],
        "ffn": c["ffn"],
        "initial": r["initial"]["val_ce"],
        **{f"ce{x['step']}": x["val_ce"] for x in h[:-1]},
        "prefix": v,
        "tail": tail["val_ce"],
        "reset_gap": c["reset"] - v,
        "removed_gap": c["removed"] - v,
        "prefix_accuracy": r["final"]["accuracy"],
        "tail_accuracy": tail["accuracy"],
        "ms": r["ms_per_step"],
        "setup_s": r["setup_s"],
        "allocated_mib": r["peak_allocated"] / 2**20,
        "reserved_mib": r["peak_reserved"] / 2**20,
        "checkpoint_sha256": c["checkpoint"],
        **{key + "_sha256": fits.digest(path) for key, path in files.items()},
    }


def verify_pairs(rows, plan):
    if len(rows) != len(plan) or len({r["checkpoint_sha256"] for r in rows}) != len(
        rows
    ):
        raise ValueError("missing or duplicate fit")
    reference = historical()
    orders, ordinary, ffn = {}, {}, {}
    for r, x in zip(rows, plan, strict=True):
        d, s, m = x["width"], x["seed"], x["mult"]
        if (
            r["rule"] != x["rule"]
            or int(r["width"]) != d
            or int(r["mult"]) != m
            or int(r["seed"]) != s
            or float(r["eta"]) != x["eta"]
            or float(r["penalty"]) != x["penalty"]
        ):
            raise ValueError("plan mismatch")
        if (d, s) in reference and reference[d, s]["order"] != r["order"]:
            raise ValueError("historical order mismatch")
        for book, key, val in (
            (orders, s, r["order"]),
            (ordinary, (d, s), r["ordinary"]),
            (ffn, (d, s, m), (r["ffn"], float(r["initial"]))),
        ):
            if book.setdefault(key, val) != val:
                raise ValueError("unpaired initialization or batches")


def matched(rows):
    """Complete seed 846007 from prior, immutable measurement tables, without duplication."""
    prior = historical()
    items = table("split-4096-20261226", "measures")
    abl = table(fits.rate.STUDY, "controls")
    past = table(fits.rate.STUDY, "measures")
    full = {}

    def insert(x):
        d, s = int(x["width"]), int(x["seed"])
        cell = x["rule"]
        if (d, s, cell) in full or x["order"] != prior[d, s]["order"]:
            raise ValueError("duplicate or unmatched cell")
        full[d, s, cell] = x

    for r in items:
        if r["arm"] == "ffn" and int(r["width"]) in (512, 1024):
            (z,) = [a for a in abl if a["arm"] == "ffn" and a["width"] == r["width"]]
            if r["result_sha256"] != z["result_sha256"]:
                raise ValueError("unmatched prior")
            insert({**r, **z, "rule": "base"})
    for x in past:
        insert(x)
    for x in rows:
        if x["rule"] != "dense":
            insert(x)
    if len(full) != 24:
        raise ValueError("incomplete factorial")
    for d in (512, 1024):
        for s in fits.SEEDS:
            g = [full[d, s, k] for k in CELLS]
            if (
                max(float(r["initial"]) for r in g)
                - min(float(r["initial"]) for r in g)
                > 1e-5
            ):
                raise ValueError("unequal initial losses")
    return full


def comparisons(rows):
    full = matched(rows)
    ref = historical()
    weights = {
        "rate_at_original_penalty": (-1, 1, 0, 0),
        "penalty_at_original_rate": (-1, 0, 1, 0),
        "joint_minus_base": (-1, 0, 0, 1),
        "joint_minus_rate": (0, -1, 0, 1),
        "joint_minus_penalty": (0, 0, -1, 1),
        "interaction": (1, -1, -1, 1),
        "joint_minus_dense": (0, 0, 0, 1),
    }
    for d in (512, 1024):
        for s in fits.SEEDS:
            for key, coeff in weights.items():
                v = {}
                for metric in HISTORY:
                    v[metric] = sum(
                        c * float(full[d, s, t][metric])
                        for c, t in zip(coeff, CELLS, strict=True)
                    )
                    if key == "joint_minus_dense":
                        v[metric] -= float(ref[d, s][metric])
                yield {"width": d, "seed": s, "contrast": key, **v}


def analyze(rows):
    data = list(comparisons(rows))
    for d in (1024, 512):
        for view, seeds in (("replication", fits.SEEDS[1:]), ("all", fits.SEEDS)):
            for name in dict.fromkeys(x["contrast"] for x in data):
                group = [
                    r
                    for r in data
                    if r["width"] == d and r["seed"] in seeds and r["contrast"] == name
                ]
                dense = name == "joint_minus_dense"

                def success(r, dense=dense):
                    return (
                        max(r[k] for k in FINAL) <= 0.02
                        if dense
                        else max(r[k] for k in FINAL) < 0
                    )

                means = {k: st.mean(r[k] for r in group) for k in FINAL}
                yield {
                    "width": d,
                    "view": view,
                    "contrast": name,
                    **means,
                    "both": sum(success(r) for r in group),
                    "n": len(group),
                    "mean_pass": success(means),
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", default=fits.STUDY)
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
    protocol = spec(a.study)
    plan = protocol["plan"]
    if a.runs:
        rows = [audit(a.runs, i, x, protocol["job"]) for i, x in enumerate(plan)]
    else:
        rows = table(a.study, "measures")
    verify_pairs(rows, plan)
    if a.runs:
        write(a.out / f"{a.study}-measures.csv", rows)
    if a.study == fits.STUDY:
        if a.runs:
            write(a.out / f"{a.study}-contrasts.csv", list(comparisons(rows)))
        for v in analyze(rows):
            print(json.dumps(v))


if __name__ == "__main__":
    main()

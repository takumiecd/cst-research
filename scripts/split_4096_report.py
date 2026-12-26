"""Audit completed runs and pair each constant budget with Dense and 4D."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_width as width
from scripts.split_4096 import SEEDS, WIDTHS, schedule
from scripts.split_ffn_count import sha
from scripts.split_ffn_prediction import retain

NAME = "split-4096-20261226"
DOCS = width.REPO / "docs"
ROLES = {"dense": (), "qk": ("q", "k"), "ffn": ("up", "down")}
STEPS = (1920, 3840, 5760, 7680)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(folder, tail, job, seed, d, arm, mult):
    """Validate provenance, training history, reload and second-slice totals."""
    files = {
        "result": folder / "result.json",
        "history": folder / "history.json",
        "tail": tail,
    }
    r, h, t = (json.loads(f.read_text()) for f in files.values())
    a, lr = mult * d, 0.001 * 256 / d
    cfg = {
        "phase": "scale",
        "task": "wiki",
        "seed": seed,
        "width": d,
        "heads": d // 32,
        "layers": 3,
        "expand": 4,
        "arm": arm,
        "mult": mult,
        "steps": 7680,
        "batch": 24,
        "lr": lr,
        "penalty": 1.0,
        "transport_first": True,
        "transport_second": False,
    }
    sites = {f"blocks.{i}.{role}": a for i in range(3) for role in ROLES[arm]}
    hashes = width.protocol()["source_hashes"]
    area = d * d * (4 if arm == "ffn" else 1)
    runner = "explicit" if sites and area > 512**2 else "auto"
    source = {
        "torchcst": hashes["runtime"],
        "runner": hashes[runner],
        "protocol": hashes["original"],
    }
    data = json.loads((width.REPO / width.ORIGINAL).read_text())["protocol"]["sha256"]
    if not (
        r["config"] == cfg == t["config"]
        and r["source"] == source == t["source"]
        and r["data"] == data
        and r["order"] == t["order"]
        and r["sites"] == sites
        and r["atom_params"] == 30 * a
        and r["warmup"] == 10
        and r["device"] == "NVIDIA RTX 6000 Ada Generation"
        and r["capability"] == [8, 9]
        and r["torch"] == "2.9.1+cu128"
    ):
        raise ValueError(f"{job} source, order or model mismatch")
    y = t["tail"]
    if not (
        tuple(x["step"] for x in h) == STEPS
        and h[-1] == r["final"]
        and all(math.isfinite(x["val_ce"]) and x["targets"] == 131072 for x in h)
        and t["prefix"]["targets"] == 131072
        and abs(t["prefix"]["val_ce"] - h[-1]["val_ce"]) <= 1e-5
        and t["tail_sha256"] == width.protocol()["supplement"]["tail_npy_sha256"]
        and y["targets"] == 1015808
        and len(y["block_ce"]) == len(y["block_correct"]) == 124
        and abs(st.mean(y["block_ce"]) - y["val_ce"]) < 1e-10
        and abs(sum(y["block_correct"]) / y["targets"] - y["accuracy"]) < 1e-10
    ):
        raise ValueError(f"{job} metric mismatch")
    digest = ""
    if job.startswith("a4096-"):
        start = json.loads((folder / "start.json").read_text())
        check = json.loads((folder / "checked.json").read_text())
        digest = check.pop("checkpoint")
        if (
            len(bytes.fromhex(digest)) != 32
            or check != {"steps": 7680, "lr": lr, "penalty": 1}
            or any(r[k] != v for k, v in start.items())
        ):
            raise ValueError(f"{job} checkpoint mismatch")
    return dict(
        job=job,
        seed=seed,
        width=d,
        arm=arm,
        mult=mult,
        atoms=a,
        params=r["params"],
        lr=lr,
        penalty=1 if sites else 0,
        order=r["order"],
        **{f"ce{x['step']}": x["val_ce"] for x in h[:-1]},
        prefix=h[-1]["val_ce"],
        tail=y["val_ce"],
        ms=r["ms_per_step"],
        setup_s=r["setup_s"],
        allocated_mib=r["peak_allocated"] / 2**20,
        reserved_mib=r["peak_reserved"] / 2**20,
        **{k + "_sha256": sha(v) for k, v in files.items()},
        checkpoint_sha256=digest,
    )


def historical(root):
    for index in ("protocol-index", "anchor-extra"):
        for row in read(root / (index + ".csv")):
            d, seed, arm, m = (
                int(row["width"]),
                int(row["seed"]),
                row["arm"],
                int(row["mult"]),
            )
            if d not in WIDTHS or arm not in ROLES or m != (0 if arm == "dense" else 4):
                continue
            if index == "protocol-index":
                job = row["job_id"]
                folder = (root / row["result_path"]).parent
                tail = root / "evidence/tail02/scores" / (job + ".json")
                z = audit(folder, tail, job, seed, d, arm, m)
                if any(
                    z[k] != row[k]
                    for k in ("result_sha256", "history_sha256", "tail_sha256", "order")
                ):
                    raise ValueError(job)
            else:
                num = f"{int(row['index']):03d}"
                folder = root / "evidence" / row["job"] / "runs" / num
                z = audit(
                    folder,
                    folder / "tail.json",
                    row["job"] + "-" + num,
                    seed,
                    d,
                    arm,
                    m,
                )
                if z["prefix"] != float(row["val_ce"]) or z["tail"] != float(
                    row["tail_ce"]
                ):
                    raise ValueError(num)
            yield z


def comparisons(ref, runs, centers):
    if len(ref) != 19 or len(runs) != 10 or len(centers) != 40:
        raise ValueError("incomplete input")
    fit = {
        (int(r["width"]), r["arm"], int(r["seed"]), int(r["atoms"])): r
        for r in ref + runs
    }
    if len(fit) != 29:
        raise ValueError("duplicate run")

    def retention(d, arm, seed, atoms, order):
        pair = [
            r
            for r in centers
            if int(r["width"]) == d
            and r["arm"] == arm
            and int(r["seed"]) == seed
            and int(r["mult"]) * d == atoms
            and r["order"] == order
        ]
        if len(pair) != 2 or {r["role"] for r in pair} != set(ROLES[arm]):
            raise ValueError("center pair mismatch")
        return min(float(r["r50"]) for r in pair)

    for d in WIDTHS:
        for arm in ("qk", "ffn"):
            for seed in SEEDS if arm == "qk" else SEEDS[:1]:
                base = fit[d, "dense", seed, 0]
                fixed = fit[d, arm, seed, 4096]
                linear = fit[d, arm, seed, 4 * d]
                if any(
                    r["order"] != base["order"] or float(r["lr"]) != 0.001 * 256 / d
                    for r in (fixed, linear, base)
                ):
                    raise ValueError("unpaired comparison")
                gap = {}
                for metric in ("prefix", "tail"):
                    dense = float(base[metric])
                    gap[metric + "_gap"] = float(fixed[metric]) - dense
                    gap[metric + "_gap_4d"] = float(linear[metric]) - dense
                yield dict(
                    **fixed,
                    dense_job=base["job"],
                    linear_job=linear["job"],
                    r=retention(d, arm, seed, 4096, base["order"]),
                    r_4d=retention(d, arm, seed, 4 * d, base["order"]),
                    **gap,
                )


def forecast(prior, d, arm, atoms):
    """Plug pre-existing 7D gradients into the retention equation for each seed."""
    g = [r for r in prior if int(r["width"]) == d and r["arm"] == arm]
    if len(g) != 3 or {int(r["seed"]) for r in g} != {846016, 846017, 846018}:
        raise ValueError("missing prior gradient data")

    def role(r, i):
        b = d * (4 if r[f"role{i}"] == "up" else 1)
        a = math.sqrt(b / (3 * atoms))
        return retain(a, float(r[f"u{i}"]), float(r["eta"]) * float(r["penalty"]))

    return st.median(min(role(r, 1), role(r, 2)) for r in g)


def summary(rows):
    prior = read(DOCS / "split-ffn-prediction-20261226-scaling.csv")
    for d in WIDTHS:
        for arm in ("qk", "ffn"):
            g = [r for r in rows if int(r["width"]) == d and r["arm"] == arm]
            for suffix in ("_4d", ""):
                atoms = 4 * d if suffix else 4096
                x, y = (
                    st.mean(float(r[k + "_gap" + suffix]) for r in g)
                    for k in ("prefix", "tail")
                )
                yield {
                    "width": d,
                    "arm": arm,
                    "atoms": atoms,
                    "n": len(g),
                    "forecast": forecast(prior, d, arm, atoms),
                    "retention": st.median(float(r["r" + suffix]) for r in g),
                    "prefix_gap": x,
                    "tail_gap": y,
                    "within": max(x, y) <= 0.02,
                }
                if d == 1024:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="parent evidence snapshot")
    parser.add_argument("--runs", type=Path, help="ten completed training directories")
    parser.add_argument("--output", type=Path, default=DOCS)
    args = parser.parse_args()
    if args.history:
        ref = list(historical(args.history))
        if len(ref) != 19:
            raise ValueError("expected 19 historical controls")
        write(args.output / (NAME + "-reference.csv"), ref)
    else:
        ref = read(DOCS / (NAME + "-reference.csv"))
    if args.runs:
        runs = []
        for i, r in enumerate(schedule()):
            folder = args.runs / f"{i:03d}"
            runs.append(
                audit(
                    folder,
                    folder / "tail.json",
                    f"a4096-{i:03d}",
                    r["seed"],
                    r["width"],
                    r["arm"],
                    4096 // r["width"],
                )
            )
        measures = list(comparisons(ref, runs, read(DOCS / (NAME + "-centers.csv"))))
        write(args.output / (NAME + "-measures.csv"), measures)
    elif args.history:
        return
    else:
        measures = read(DOCS / (NAME + "-measures.csv"))
    for row in summary(measures):
        print(json.dumps(row))


if __name__ == "__main__":
    main()

"""Audit parameter-matched Dense controls and compare them with both references."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_budget as budget
from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_thin as thin
from scripts import split_width as width
from scripts.split_4096_report import DOCS, read, write


def measure(folder, i, item, spec):
    p = folder / f"{i:03d}"
    files = {
        name: p / (name + ".json")
        for name in ("start", "result", "history", "tail", "checked")
    }
    b, r, h, t, c = (json.loads(f.read_text()) for f in files.values())
    d = item["width"]
    lr = 0.001 * 256 / d
    expected = {
        "phase": "scale",
        "task": "wiki",
        "seed": item["seed"],
        "width": d,
        "heads": d // 32,
        "layers": 3,
        "expand": item["hidden"] / d,
        "arm": "dense",
        "mult": 0,
        "steps": 7680,
        "batch": 24,
        "lr": lr,
        "penalty": 0,
        "transport_first": True,
        "transport_second": False,
        "atom_scale": 0,
        "rule": "thin_" + item["rule"],
        "hidden": item["hidden"],
    }
    src = {
        "runner": spec["runner"],
        "protocol": spec["original"]["original"],
        "torchcst": spec["runtime"],
    }
    if not (
        r["config"] == t["config"] == expected
        and r["source"] == t["source"] == src
        and r["data"]
        == json.loads((width.REPO / width.ORIGINAL).read_text())["protocol"]["sha256"]
        and r["order"] == t["order"]
        and r["sites"] == {}
        and r["atom_params"] == 0
        and r["params"] == audit.parameters(d, item["atoms_matched"] // d)
        and b
        == {
            k: r[k]
            for k in (
                "config",
                "source",
                "data",
                "torch",
                "cuda",
                "device",
                "capability",
            )
        }
        and r["device"] == "NVIDIA RTX 6000 Ada Generation"
        and r["capability"] == [8, 9]
        and r["torch"] == "2.9.1+cu128"
        and r["cuda"] == "12.8"
        and r["warmup"] == 10
        and c["rates"] == [lr]
        and c["steps"] == 7680
        and c["penalty"] == 0
        and all(
            len(bytes.fromhex(v)) == 32
            for v in (c["checkpoint"], c["ffn"], c["ordinary"], r["order"])
        )
    ):
        raise ValueError("source, architecture or optimizer identity")
    prefix = r["final"]["val_ce"]
    tail = t["tail"]
    if not (
        tuple(v["step"] for v in h) == audit.STEPS
        and r["final"] == h[-1]
        and all(
            v["targets"] == 131072 and math.isfinite(v["val_ce"] + v["train_ce"])
            for v in h
        )
        and r["initial"]["targets"] == t["prefix"]["targets"] == 131072
        and abs(t["prefix"]["val_ce"] - prefix) <= 1e-5
        and abs(t["prefix"]["accuracy"] - r["final"]["accuracy"]) <= 1e-4
        and abs(c["restored"] - prefix) <= 1e-5
        and math.isfinite(c["removed"] + c["reset"] + r["initial"]["val_ce"])
        and t["tail_sha256"] == spec["tail_sha256"]
        and tail["targets"] == 1015808
        and len(tail["block_ce"]) == len(tail["block_correct"]) == 124
        and abs(st.mean(tail["block_ce"]) - tail["val_ce"]) < 1e-10
        and abs(sum(tail["block_correct"]) / tail["targets"] - tail["accuracy"]) < 1e-10
        and 0 < r["ms_per_step"] < math.inf
        and 0 < r["setup_s"] < math.inf
        and 0 < r["peak_allocated"] <= r["peak_reserved"] < math.inf
    ):
        raise ValueError("validation, timing or reload inconsistency")
    return {
        "job": f"{thin.JOB}-{i:03d}",
        **item,
        "params": r["params"],
        "lr": lr,
        "order": r["order"],
        "ordinary": c["ordinary"],
        "ffn": c["ffn"],
        "initial": r["initial"]["val_ce"],
        **{f"ce{v['step']}": v["val_ce"] for v in h[:-1]},
        "prefix": prefix,
        "tail": tail["val_ce"],
        "reset_gap": c["reset"] - prefix,
        "removed_gap": c["removed"] - prefix,
        "ms": r["ms_per_step"],
        "setup_s": r["setup_s"],
        "allocated_mib": r["peak_allocated"] / 2**20,
        "reserved_mib": r["peak_reserved"] / 2**20,
        "checkpoint_sha256": c["checkpoint"],
        **{k + "_sha256": fits.digest(v) for k, v in files.items()},
    }


def comparisons(rows, panel):
    """Compare against the complete optimized panel in its original row order."""
    audit.verify_pairs(panel, budget.schedule())
    if any(r["job"] != f"{fast.JOB}-{i:03d}" for i, r in enumerate(panel)):
        raise ValueError("wrong parent panel")
    baseline = audit.historical()
    ref = {(int(x["width"]), int(x["seed"]), x["rule"]): x for x in panel}
    if len(rows) != len(thin.schedule()) or len(
        {x["checkpoint_sha256"] for x in rows}
    ) != len(rows):
        raise ValueError("missing model")
    for i, (item, r) in enumerate(zip(thin.schedule(), rows, strict=True)):
        d, s, name = item["width"], item["seed"], item["rule"]
        x = ref[d, s, name]
        base = baseline[d, s]
        if not (
            r["job"] == f"{thin.JOB}-{i:03d}"
            and all(str(r[k]) == str(v) for k, v in item.items())
            and int(r["params"])
            == int(x["params"])
            == 12 * d * d + 590 * d + 6 * d * int(r["hidden"])
            and int(x["atoms"]) == int(r["atoms_matched"])
            and all(str(x[k]) == str(r[k]) for k in ("order", "ordinary"))
            and float(r["lr"]) == float(x["lr"]) == float(base["lr"]) == 0.001 * 256 / d
            and r["order"] == base["order"]
            and r["ffn"] != x["ffn"]
            and all(
                math.isfinite(float(v[k])) for v in (r, x, base) for k in audit.HISTORY
            )
        ):
            raise ValueError("parameter count, initialization or sampler mismatch")
        yield {
            "width": d,
            "rule": name,
            "seed": s,
            "job": r["job"],
            "cst": x["job"],
            "reference": base["job"],
            **{"cst_minus_thin_" + k: float(x[k]) - float(r[k]) for k in audit.HISTORY},
            **{
                "thin_minus_dense_" + k: float(r[k]) - float(base[k])
                for k in audit.FINAL
            },
        }


def winner(r):
    x, y = (float(r["cst_minus_thin_" + k]) for k in audit.FINAL)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("nonfinite gap")
    return "cst" if max(x, y) < 0 else ("thin" if min(x, y) > 0 else "mixed")


def summary(diffs):
    for d in thin.WIDTHS:
        for rule in thin.LABELS:
            g = [v for v in diffs if v["width"] == d and v["rule"] == rule]
            if sorted(v["seed"] for v in g) != list(fits.SEEDS):
                raise ValueError("incomplete means")
            means = {k: st.mean(x[k] for x in g) for k in g[0] if "_minus_" in k}
            yield {
                "width": d,
                "rule": rule,
                **means,
                "winner": winner(means),
                "cst_seeds": sum(winner(x) == "cst" for x in g),
                "thin_seeds": sum(winner(x) == "thin" for x in g),
                "thin_pass": int(
                    max(means["thin_minus_dense_" + k] for k in audit.FINAL)
                    <= budget.MARGIN
                ),
            }


def across_widths(means):
    for rule in thin.LABELS:
        group = [r for r in means if r["rule"] == rule]
        if sorted(r["width"] for r in group) != list(thin.WIDTHS):
            raise ValueError("missing width")
        names = {r["winner"] for r in group}
        yield {
            "rule": rule,
            "winner": next(iter(names)) if len(names) == 1 else "mixed",
        }


def analyze(runs, out, runtime, runner):
    spec = thin.registered(runtime, runner, audit=True)
    if fast.registered(runtime, runner, audit=True) != budget.schedule():
        raise ValueError("parent registration drift")
    parent = audit.spec(fast.STUDY)
    if any(
        spec[k] != parent[k]
        for k in (
            "kernel",
            "original",
            "train_sha256",
            "validation_sha256",
            "tail_sha256",
        )
    ):
        raise ValueError("training or validation source changed")
    panel = audit.table(fast.STUDY, "measures")
    if runs is None:
        rows = read(out / f"{thin.STUDY}-measures.csv")
    else:
        rows = [measure(runs, i, item, spec) for i, item in enumerate(thin.schedule())]
    diffs = list(comparisons(rows, panel))
    means = list(summary(diffs))
    directions = list(across_widths(means))
    if runs is not None:
        out.mkdir(parents=True, exist_ok=True)
    for label, records in (
        ("measures", rows),
        ("contrasts", diffs),
        ("summary", means),
        ("directions", directions),
    ):
        path = out / f"{thin.STUDY}-{label}.csv"
        if runs is not None and not path.exists():
            write(path, records)
        if read(path) != [{k: str(v) for k, v in row.items()} for row in records]:
            raise ValueError("inconsistent stored " + label)
    return means, directions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", required=True)
    p.add_argument("--runner", required=True)
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
    means, directions = analyze(a.runs, a.out, a.runtime, a.runner)
    for row in [*means, *directions]:
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()

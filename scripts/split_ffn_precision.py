"""Paired 112D FFN precision trials. Run one registered fit per interpreter."""

import argparse
import hashlib
import json
import math
import re
import statistics as st
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_width as width
from scripts.split_width import score_tail as _score_tail

STUDY = "split-ffn-precision-20261226"
JOB = "px26"
REG = width.REGISTRY / f"{STUDY}.json"
WIDTHS = (512, 1024)
ARMS = ("dense", "fp32", "tf32", "bf16")
MARGINS = {"dense": 0.02, "fp32": 0.005}
SELECTOR = "SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_"
# Exact 112D settings from the fg26 plan, checked again at registration.
ETA = 0.007908435033574385
PENALTY = {512: 0.01117646503677093, 1024: 0.00790295421719508}
TRAINING = (
    "scripts/run_split.py",
    "scripts/split_models.py",
    "scripts/split_width.py",
    "scripts/split_ffn_init.py",
    "scripts/split_ffn_lr.py",
    "scripts/split_ffn_matrix.py",
    str(width.ORIGINAL),
    str(width.STUDY),
    "scripts/split_ffn_fast.py",
    "scripts/split_ffn_precision.py",
)
ANALYSIS = (
    "scripts/split_ffn_matrix_report.py",
    "scripts/split_4096_report.py",
    "scripts/split_4096.py",
    "scripts/split_ffn_count.py",
    "scripts/split_ffn_prediction.py",
)


def schedule():
    """Alternate widths and rotate all four arms within each width and seed."""
    rows = []
    for j, seed in enumerate(fits.SEEDS):
        for d in reversed(WIDTHS) if j % 2 else WIDTHS:
            k = (j + 2 * WIDTHS.index(d)) % len(ARMS)
            for rule in ARMS[k:] + ARMS[:k]:
                args = (0, 0, 0) if rule == "dense" else (112, ETA, PENALTY[d])
                rows.append(fits.row(d, seed, rule, *args))
    return rows


def stage(folder, rule):
    """Stage the checked fg26 runner and change only the FFN selector token."""
    original = fast.stage(folder)
    if rule not in ARMS:
        raise ValueError("unknown arm")
    model = folder / "scripts/split_models.py"
    data = model.read_bytes()
    token = (SELECTOR + "FP32").encode()
    if data.count(token) != 2:
        raise ValueError("unexpected retained selector")
    if rule in ("tf32", "bf16"):
        model.write_bytes(data.replace(token, (SELECTOR + rule.upper()).encode()))
    identity = [
        (p.name, fits.digest(p)) for p in (model.with_name("run_split.py"), model)
    ]
    runner = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return {"protocol": original, "runner": runner}


def runners():
    out = {}
    for rule in ARMS:
        with tempfile.TemporaryDirectory() as tmp:
            out[rule] = stage(Path(tmp), rule)["runner"]
    return out


def hashes():
    """Preflight the actual imported runtime and all three explicit plans on CPU."""
    from torchcst import FixedSelector
    from torchcst._backends.catalog import get_registry
    from torchcst._backends.cuda.algorithms.linear import split_fourier

    for rule in ARMS[1:]:
        plan = getattr(split_fourier, SELECTOR + rule.upper())
        recipe = plan.recipe
        if (
            recipe.mode != "nufft_weight"
            or not recipe.retain_weight
            or recipe.precision != ("fp32_exact" if rule == "fp32" else rule)
        ):
            raise ValueError("wrong precision plan")
        FixedSelector(plan, registry=get_registry())
    pins = fast.hashes()
    identities = runners()
    if pins["runner"] != identities["fp32"]:
        raise ValueError("changed FP32 runner")
    return {"runtime": pins["runtime"], "runners": identities}


def registered(runtime, audit=False, check=False):
    doc = json.loads((width.REPO / REG).read_text())
    spec = doc["protocol"]
    kernel = spec["kernel"]
    if (
        doc["id"] != STUDY
        or spec["job"] != JOB
        or doc["status"] not in (("PLANNED",) if check else ("RUNNING", "COMPLETED"))
        or spec["template"] != fast.STUDY
        or spec["steps"] != 7680
        or spec["seeds"] != list(fits.SEEDS)
        or spec["margins"] != MARGINS
        or kernel["job"] != "kp14"
        or doc["source_commit"] != kernel["revision"]
        or not re.fullmatch("[0-9a-f]{40}", kernel["revision"])
        or not re.fullmatch("[0-9a-f]{64}", kernel["sha256"])
        or not re.fullmatch("[0-9a-f]{64}", runtime)
        or runtime != spec["runtime"]
        or spec["plan"] != schedule()
        or spec["runners"] != runners()
        or set(spec["source_hashes"]) != set(TRAINING)
        or set(spec["analysis_hashes"]) != set(ANALYSIS)
    ):
        raise ValueError("unexpected precision plan or source")
    for group in ("source_hashes", "analysis_hashes") if audit else ("source_hashes",):
        for name, digest in spec[group].items():
            if fits.digest(width.REPO / name) != digest:
                raise ValueError("source drift: " + name)
    return spec


def _gpu_reload(cfg, data, dest, expected, device):
    """Observe three consecutive evaluations of one reloaded checkpoint in smoke only."""
    from scripts import run_split as core

    final = json.loads((dest / "result.json").read_text())["final"]
    evaluate = core.evaluate

    def repeat(*args):
        metrics = [evaluate(*args) for _ in range(3)]
        diffs = [
            {k: row[k] - final[k] for k in ("val_ce", "accuracy")} for row in metrics
        ]
        core.write(dest / "reload.json", {"final": final, "differences": diffs})
        print("RELOAD", json.dumps(diffs), flush=True)
        if any(abs(d["val_ce"]) > 1e-5 or abs(d["accuracy"]) > 1e-4 for d in diffs):
            raise ValueError("checkpoint replay outside original tolerance")
        return metrics[0]

    with patch.object(core, "evaluate", repeat):
        _score_tail(cfg, data, dest, expected, device)


def run(item, data, dest, spec, check=None):
    """Keep the original trainer, hardware, optimizer, timing and reload checks."""
    rule = item["rule"]

    def pinned(folder, explicit):
        source = stage(folder, rule)
        if not explicit or source["runner"] != spec["runners"][rule]:
            raise ValueError("wrong staged selector")
        return dict(source, torchcst=spec["runtime"])

    config = fits.config

    def short(row, plan, smoke):
        return dict(config(row, plan, smoke), steps=4)

    with patch.object(width, "stage", pinned):
        if check == "gpu":
            with (
                patch.object(fits, "config", short),
                patch.object(width, "score_tail", _gpu_reload),
            ):
                fits.run(item, data, dest)
        else:
            fits.run(item, data, dest, check == "cpu")


def audit_rows(runs, spec):
    """Per-arm source checks. Mixed precision need not preserve initial CE exactly."""
    from scripts import split_ffn_matrix_report as report

    rows = []
    origin = width.protocol()
    for i, item in enumerate(spec["plan"]):
        origin["source_hashes"].update(
            runtime=spec["runtime"], explicit=spec["runners"][item["rule"]]
        )
        with patch.object(width, "protocol", return_value=origin):
            row = report.audit(runs, i, item, JOB)
        start = json.loads((runs / f"{i:03d}/start.json").read_text())
        if set(start) != {
            "config",
            "source",
            "data",
            "torch",
            "cuda",
            "device",
            "capability",
        }:
            raise ValueError("incomplete start metadata")
        rows.append(row)
    return rows


def tables(rows):
    """Compare fresh, order-matched runs only. Split precision and Dense decisions."""
    plan = schedule()
    if len(rows) != len(plan) or len({r["checkpoint_sha256"] for r in rows}) != len(
        plan
    ):
        raise ValueError("missing or duplicate checkpoint")
    orders, ordinary, ffn, cells = {}, {}, {}, {}
    for i, (item, r) in enumerate(zip(plan, rows, strict=True)):
        d, seed, rule = (item[k] for k in ("width", "seed", "rule"))
        if (
            any(item[k] != r[k] for k in item)
            or r["job"] != f"{JOB}-{i:03d}"
            or orders.setdefault(seed, r["order"]) != r["order"]
            or ordinary.setdefault((d, seed), r["ordinary"]) != r["ordinary"]
            or ffn.setdefault((d, seed, item["mult"]), r["ffn"]) != r["ffn"]
            or not 0 < r["ms"] < math.inf
            or not all(math.isfinite(r[k]) for k in ("initial", "prefix", "tail"))
        ):
            raise ValueError("unpaired source, initialization, batches or measures")
        cells[d, seed, rule] = r

    pairs, summary = [], []
    for d in WIDTHS:
        for ref, margin in MARGINS.items():
            for arm in ARMS[1:]:
                if arm == ref:
                    continue
                key = {"width": d, "arm": arm, "reference": ref, "margin": margin}
                group = []
                for seed in fits.SEEDS:
                    x, y = cells[d, seed, arm], cells[d, seed, ref]
                    gap = {k: x[k] - y[k] for k in ("initial", "prefix", "tail")}
                    group.append(
                        {
                            **key,
                            "seed": seed,
                            "job": x["job"],
                            "ref_job": y["job"],
                            **gap,
                            "both": int(max(gap["prefix"], gap["tail"]) <= margin),
                            "ms": x["ms"],
                            "ref_ms": y["ms"],
                            "speedup": y["ms"] / x["ms"],
                        }
                    )
                pairs.extend(group)
                means = {k: st.mean(r[k] for r in group) for k in ("prefix", "tail")}
                summary.append(
                    {
                        **key,
                        **means,
                        "mean_pass": int(max(means.values()) <= margin),
                        "seeds_pass": sum(r["both"] for r in group),
                        "median_speedup": st.median(r["speedup"] for r in group),
                    }
                )
    return {"measures": rows, "pairs": pairs, "summary": summary}


def audit(runs, out, spec):
    from scripts.split_4096_report import read, write

    series = tables(audit_rows(runs, spec))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in series.items():
        path = out / f"{STUDY}-{name}.csv"
        if not path.exists():
            write(path, rows)
        if read(path) != [{k: str(v) for k, v in x.items()} for x in rows]:
            raise ValueError("inconsistent " + name)
    return series["summary"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--hashes", action="store_true")
    mode.add_argument("--index", type=int)
    mode.add_argument("--audit", action="store_true")
    cli.add_argument("--runtime")
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--runs", type=Path)
    cli.add_argument("--out", type=Path, default=Path(f"evidence/{JOB}/tables"))
    cli.add_argument("--check", choices=("cpu", "gpu"))
    args = cli.parse_args()
    if args.hashes:
        print(json.dumps(hashes()))
        return
    if not args.runtime:
        cli.error("expected --runtime")
    if args.check and (args.audit or (args.index is not None and not args.runs)):
        cli.error("rehearsals require their own --runs directory and cannot be audited")
    spec = registered(args.runtime, args.audit, bool(args.check))
    plan = spec["plan"][:8] if args.check else spec["plan"]
    runs = args.runs or Path(f"evidence/{JOB}/runs")
    if args.audit:
        print(json.dumps(audit(runs, args.out, spec), allow_nan=False))
    elif args.index is None:
        print(json.dumps(plan))
    elif 0 <= args.index < len(plan):
        run(plan[args.index], args.data, runs / f"{args.index:03d}", spec, args.check)
    else:
        cli.error("invalid row")


if __name__ == "__main__":
    main()

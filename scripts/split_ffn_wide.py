"""Validate the fixed FFN count rule at three new training widths on the kg11 runner."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_width as width
from scripts.split_ffn_matrix import config as template_config

STUDY = "split-ffn-wide-20261226"
JOB = "fw26"
WIDTHS = (2048, 768, 1536)
PRIMARY = 112
MULTS = (PRIMARY, 160, 90, 56)
MARGIN = 0.02
# The launch needs only the training sources and this digest of schedule().
PLAN_SHA256 = "992ba225a253a1d119dc5393b447fdabc19951e993bee60739ae0b2126035a5a"
RUNTIME = "f66a042598eba1c7101e1ff5eaca7832ccef1e5966c30fec8695de92bcf2341a"
RUNNER = "eb9368da29ca29336611e2e33f1130ba0d3e2a09594a78c1c367649d48bd3723"


def schedule():
    """Rotate widths and CST counts across seeds. Run a fresh Dense for every pair."""
    from scripts import split_ffn_transfer as theory

    rows = []
    for i, seed in enumerate(fits.SEEDS):
        for d in WIDTHS[i:] + WIDTHS[:i]:
            rows.append(fits.row(d, seed, "dense", 0, 0, 0))
            k = (i + WIDTHS.index(d)) % len(MULTS)
            rows.extend(
                fits.row(d, seed, f"{m}D", m, *theory.rates(d, m))
                for m in MULTS[k:] + MULTS[:k]
            )
    return rows


def check_plan(plan):
    if (
        hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        != PLAN_SHA256
    ):
        raise ValueError("changed wide plan")


def registered(runtime, runner, audit=False):
    record = json.loads((width.REPO / width.REGISTRY / f"{STUDY}.json").read_text())
    spec = record["protocol"]
    if (
        record["id"] != STUDY
        or spec["job"] != JOB
        or spec["template"] != fast.STUDY
        or spec["primary_mult"] != PRIMARY
        or spec["margin"] != MARGIN
        or spec["kernel"]["job"] != "kg11"
        or not (runtime == RUNTIME == spec["runtime"])
        or not (runner == RUNNER == spec["runner"])
        or "scripts/split_ffn_wide.py" not in spec["source_hashes"]
        or "scripts/split_ffn_fast.py" not in spec["source_hashes"]
        or "scripts/split_ffn_threshold.py" not in spec["analysis_hashes"]
    ):
        raise ValueError("unexpected wide protocol or source")
    check_plan(spec["plan"])
    for group in ("source_hashes", "analysis_hashes") if audit else ("source_hashes",):
        for name, sha in spec[group].items():
            if fits.digest(width.REPO / name) != sha:
                raise ValueError("source drift: " + name)
    return spec["plan"]


def config(item, plan, smoke=False):
    """Keep the 1024 schedule and model recipe. Change only width-dependent fields."""
    d, m = item["width"], item["mult"]
    if (
        type(d) is not int
        or d not in WIDTHS
        or m not in (0, *MULTS)
        or item["seed"] not in fits.SEEDS
        or item["rule"] != (f"{m}D" if m else "dense")
        or (not m and (item["eta"] or item["penalty"]))
    ):
        raise ValueError("unknown wide condition")
    cfg = template_config(dict(item, width=1024), plan, smoke)
    if cfg["layers"] != 3 or cfg["expand"] != 4:
        raise ValueError("unexpected decoder template")
    lr = 0.001 * min(1.0, 256 / d)
    cfg.update(lr=lr, atom_scale=item["eta"] / lr)
    if not smoke:
        cfg.update(width=d, heads=d // 32)
    return cfg


def run(item, data, dest, runtime, runner, cpu_check=False):
    with patch.object(fits, "config", config):
        fast.run(item, data, dest, runtime, runner, cpu_check)


def tables(runs, plan, runtime, runner):
    from scripts import split_ffn_budget as budget
    from scripts import split_ffn_matrix_report as report
    from scripts import split_ffn_threshold as threshold

    check_plan(plan)
    if (
        plan != schedule()
        or MARGIN != budget.MARGIN
        or set(WIDTHS).intersection(budget.WIDTHS)
        or (runtime, runner) != (RUNTIME, RUNNER)
    ):
        raise ValueError("wide plan, comparator or source drift")
    # No historical controls exist at these widths. Do not read any prior measurements.
    # The original pair checks still require matched order, initialization and rates.
    with patch.object(report, "historical", return_value={}):
        rows = fast.audit_rows(runs, plan, JOB, runtime, runner)
        if any(r["job"] != f"{JOB}-{i:03d}" for i, r in enumerate(rows)):
            raise ValueError("unexpected job")
        gaps = list(threshold.paired(rows, plan))
    grid = [
        {
            **cell,
            "role": "primary" if cell["mult"] == PRIMARY else "exploratory",
            "within_margin": int(cell["g"] <= MARGIN),
        }
        for cell in threshold.grid(gaps)
    ]
    if len(gaps) != 36 or len(grid) != 12:
        raise ValueError("incomplete wide comparison")
    return {"measures": rows, "gaps": gaps, "grid": grid}


def audit(runs, out, plan, runtime, runner):
    from scripts.split_4096_report import read, write

    series = tables(runs, plan, runtime, runner)
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in series.items():
        path = out / f"{STUDY}-{label}.csv"
        if not path.exists():
            write(path, rows)
        if read(path) != [{k: str(v) for k, v in x.items()} for x in rows]:
            raise ValueError("inconsistent " + label)
    primary = [row for row in series["grid"] if row["mult"] == PRIMARY]
    if {row["width"] for row in primary} != set(WIDTHS):
        raise ValueError("incomplete 112D comparison")
    return {
        "counts": {k: len(rows) for k, rows in series.items()},
        "primary": primary,
        "all_widths_within_margin": all(r["within_margin"] for r in primary),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--index", type=int)
    mode.add_argument("--audit", action="store_true")
    cli.add_argument("--runtime", required=True)
    cli.add_argument("--runner", required=True)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--runs", type=Path, default=Path(f"evidence/{JOB}/runs"))
    cli.add_argument("--out", type=Path, default=width.REPO / "docs")
    cli.add_argument("--cpu-check", action="store_true")
    args = cli.parse_args()
    if args.cpu_check and args.index is None:
        cli.error("--cpu-check requires --index")
    plan = registered(args.runtime, args.runner, args.audit)
    if args.audit:
        result = audit(args.runs, args.out, plan, args.runtime, args.runner)
        print(json.dumps(result, allow_nan=False))
    elif args.index is None:
        print(json.dumps(plan))
    elif 0 <= args.index < len(plan):
        run(
            plan[args.index],
            args.data,
            args.runs / f"{args.index:03d}",
            args.runtime,
            args.runner,
            args.cpu_check,
        )
    else:
        cli.error("invalid index")


if __name__ == "__main__":
    main()

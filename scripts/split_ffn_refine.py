"""Run the frozen extra FFN counts or audit the full grid against the fast panel."""

import argparse
import hashlib
import io
import json
import re
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from scripts import split_ffn_fast as fast
from scripts import split_width as width
from scripts.split_ffn_matrix import digest

STUDY = "split-ffn-refine-20261226"
JOB = "fh26"
LEVEL = 3
PLAN_SHA256 = "1ce774bbb0c7b901f16adefc336c7bb99eafa9c76d8c750191ab55a62fea134d"


def registered(runtime, runner, analysis=False):
    record = json.loads((width.REPO / width.REGISTRY / f"{STUDY}.json").read_text())
    spec = record["protocol"]
    if (
        record["id"] != STUDY
        or spec["job"] != JOB
        or spec["parent"] != fast.STUDY
        or spec["level"] != LEVEL
        or "scripts/split_ffn_refine.py" not in spec["source_hashes"]
    ):
        raise ValueError("unexpected study, source, parent or level")
    for key, value in (("runtime", runtime), ("runner", runner)):
        if not re.fullmatch("[0-9a-f]{64}", value) or spec[key] != value:
            raise ValueError("wrong " + key)
    if (
        hashlib.sha256(json.dumps(spec["plan"], sort_keys=True).encode()).hexdigest()
        != PLAN_SHA256
    ):
        raise ValueError("changed refinement plan")
    groups = (
        ("source_hashes", "analysis_hashes", "historical")
        if analysis
        else ("source_hashes",)
    )
    for key in groups:
        for name, sha in spec[key].items():
            if digest(width.REPO / name) != sha:
                raise ValueError("source drift: " + name)
    return spec


def checked_parent(parent_runs, runtime, runner):
    """Rebuild the primary measurements and verify exact Dense replay before pooling."""
    from scripts import split_ffn_matrix_report as report
    from scripts.split_4096_report import read

    plan = fast.registered(runtime, runner, audit=True)
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        fast.audit(parent_runs, Path(tmp), plan, runtime, runner)
        table = Path(tmp) / f"{fast.STUDY}-measures.csv"
        prior, sha = read(table), digest(table)
    refs = report.historical()
    for row in prior:
        if row["rule"] == "dense":
            ref = refs[int(row["width"]), int(row["seed"])]
            if any(float(row[k]) != float(ref[k]) for k in report.HISTORY):
                raise ValueError(f"Dense reference mismatch at {row['job']}")
    return prior, sha


def tables(prior, extra):
    from scripts import split_ffn_budget as budget
    from scripts import split_ffn_threshold as th

    gaps = list(th.paired(prior + extra, budget.schedule() + th.schedule(LEVEL)))
    return {
        "measures": extra,
        "gaps": gaps,
        "grid": list(th.grid(gaps)),
        "crossings": list(th.views(gaps, True, False)),
        "curve": list(th.views(gaps, True, True)),
    }


def audit(spec, parent_runs, runs, out):
    from scripts import split_ffn_threshold as th
    from scripts.split_4096_report import read, write

    runtime, runner = spec["runtime"], spec["runner"]
    prior, sha = checked_parent(parent_runs, runtime, runner)
    if spec["parent_measures_sha256"] != sha or spec["plan"] != th.schedule(LEVEL):
        raise ValueError("parent evidence or plan drift")
    raw = fast.audit_rows(runs, spec["plan"], JOB, runtime, runner)
    extra = [{k: str(v) for k, v in x.items()} for x in raw]
    series = tables(prior, extra)
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in series.items():
        path = out / f"{STUDY}-{label}.csv"
        if not path.exists():
            write(path, rows)
        if read(path) != [{k: str(v) for k, v in x.items()} for x in rows]:
            raise ValueError("inconsistent " + label)
    return {name: len(rows) for name, rows in series.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--index", type=int)
    mode.add_argument("--audit", action="store_true")
    cli.add_argument("--runtime", required=True)
    cli.add_argument("--runner", required=True)
    cli.add_argument("--parent-runs", type=Path)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--runs", type=Path, default=Path(f"evidence/{JOB}/runs"))
    cli.add_argument("--out", type=Path, default=width.REPO / "docs")
    cli.add_argument("--cpu-check", action="store_true")
    args = cli.parse_args()
    if args.cpu_check and args.index is None:
        cli.error("--cpu-check requires --index")
    if args.audit and not args.parent_runs:
        cli.error("--audit requires --parent-runs")
    spec = registered(args.runtime, args.runner, args.audit)
    if args.audit:
        print(json.dumps(audit(spec, args.parent_runs, args.runs, args.out)))
    elif args.index is None:
        print(json.dumps(spec["plan"]))
    elif 0 <= args.index < len(spec["plan"]):
        fast.run(
            spec["plan"][args.index],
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

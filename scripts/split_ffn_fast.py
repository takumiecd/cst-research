"""Run one matched FFN fit per process with the retained FP32 NUFFT weight.

Use --hashes in the target runtime before registration. Then supply --runtime
and --runner to print the registered plan, run --index N or --audit all fits.
"""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_matrix as fits
from scripts import split_width as width
from scripts.split_width import stage as spectral_stage

STUDY = "split-ffn-fast-20261226"
JOB = "fg26"
# sha256(json.dumps(split_ffn_budget.schedule(), sort_keys=True).encode()).
# Keep the training archive independent of analysis modules and historical CSVs.
PLAN_SHA256 = "e6dfa04be6a3375b886d93635b7da88101cd367ed3ffaed1f7dcfae51878f0ef"


def stage(folder):
    """Check the frozen spectral copy first, then change its two selector tokens."""
    source = spectral_stage(folder, True)
    path = folder / "scripts/split_models.py"
    data = path.read_bytes()
    old = b"SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32"
    if data.count(old) != 2:
        raise ValueError("unexpected staged selector")
    path.write_bytes(data.replace(old, b"SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32"))
    return source["protocol"]


def hashes():
    """Use the original runner's exact source identity algorithm."""
    import scripts

    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        original = stage(root)
        with patch.object(scripts, "__path__", [str(root / "scripts")]):
            from scripts import run_split, split_models

            split_models.selector(False)  # Fail before launch on an older runtime.
            source = run_split.source()
            if source["protocol"] != original:
                raise ValueError("wrong original protocol")
            return {"runtime": source["torchcst"], "runner": source["runner"]}


def registered(runtime, runner, audit=False):
    doc = json.loads((width.REPO / width.REGISTRY / f"{STUDY}.json").read_text())
    spec = doc["protocol"]
    if doc["id"] != STUDY or spec["job"] != JOB:
        raise ValueError("wrong study or job")
    for key, digest in (("runtime", runtime), ("runner", runner)):
        if not re.fullmatch("[0-9a-f]{64}", digest) or spec[key] != digest:
            raise ValueError(f"wrong {key} hash")
    plan = spec["plan"]
    if (
        hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        != PLAN_SHA256
    ):
        raise ValueError("changed budget plan")
    if "scripts/split_ffn_fast.py" not in spec["source_hashes"]:
        raise ValueError("unregistered wrapper")
    groups = ["source_hashes"]
    if audit:
        groups.extend(["historical", "analysis_hashes"])
    for group in groups:
        for name, expected in spec.get(group, {}).items():
            if fits.digest(width.REPO / name) != expected:
                raise ValueError("source drift: " + name)
    return plan


def run(item, data, dest, runtime, runner, cpu_check=False):
    def pinned_stage(folder, explicit):
        if not explicit:
            raise ValueError("expected explicit selector")
        return {"protocol": stage(folder), "torchcst": runtime, "runner": runner}

    # fits.run compares the staged source against these *requested* identities
    # before any training and retains its full hardware, reload and state checks.
    with patch.object(width, "stage", pinned_stage):
        fits.run(item, data, dest, cpu_check)


def audit_rows(runs, plan, job, runtime, runner):
    from scripts import split_ffn_matrix_report as report

    # Only the two expected source digests differ from the spectral study.
    origin = width.protocol()
    origin["source_hashes"].update(runtime=runtime, explicit=runner)
    with patch.object(width, "protocol", return_value=origin):
        rows = [report.audit(runs, i, item, job) for i, item in enumerate(plan)]
    report.verify_pairs(rows, plan)
    return rows


def audit(runs, out, plan, runtime, runner):
    from scripts import split_ffn_brackets as brackets
    from scripts import split_ffn_budget as budget
    from scripts.split_4096_report import read, write

    if plan != budget.schedule():
        raise ValueError("budget schedule drift")
    rows = audit_rows(runs, plan, JOB, runtime, runner)
    gaps = list(budget.paired(rows))
    means = list(budget.summary(rows))
    compact = list(budget.compare_compact(rows))
    thresholds = list(brackets.sensitivity(gaps))
    out.mkdir(parents=True, exist_ok=True)
    for label, records in (
        ("measures", rows),
        ("gaps", gaps),
        ("thresholds", thresholds),
    ):
        path = out / f"{STUDY}-{label}.csv"
        if not path.exists():
            write(path, records)
        if read(path) != [{k: str(v) for k, v in x.items()} for x in records]:
            raise ValueError("incorrect stored " + label)
    for entry in [*means, *compact]:
        print(json.dumps(entry, allow_nan=False))
    print("Brackets", list(budget.thresholds(means)))
    print("Conditional power law", budget.conditional_alpha(means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hashes", action="store_true")
    mode.add_argument("--index", type=int)
    mode.add_argument("--audit", action="store_true")
    parser.add_argument("--runtime")
    parser.add_argument("--runner")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path(f"evidence/{JOB}/runs"))
    parser.add_argument("--out", type=Path, default=width.REPO / "docs")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check and args.index is None:
        parser.error("--cpu-check requires --index")
    if args.hashes:
        print(json.dumps(hashes()))
        return
    if not args.runtime or not args.runner:
        parser.error("supply both --runtime and --runner")
    plan = registered(args.runtime, args.runner, args.audit)
    if args.audit:
        audit(args.runs, args.out, plan, args.runtime, args.runner)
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
        parser.error("invalid row")


if __name__ == "__main__":
    main()

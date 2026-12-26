"""Complete the FFN count grid or compare matched rates at 4096 Atoms.

The two registered jobs have distinct plans. The rate scan never enters the
count analysis. Training calls the retained-grid runner unchanged in both.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_width as width

GRID = "split-ffn-balanced-grid-20261226"
RATES = "split-ffn-compact-control-20261226"
PLANS = {
    GRID: ("fj26", "bba7c329079bc838754f329de8f9a679ffcd8370dd90a536a929f836bafd7528"),
    RATES: ("rh26", "b0dc90d439c35a7580a583071cfb11169e9b6184a0f534a8666e6afa9cd55d3e"),
}


def schedule(study):
    if study == RATES:
        from scripts import split_ffn_range as rates

        return rates.schedule(3)
    if study != GRID:
        raise ValueError("unknown study")
    from scripts import split_ffn_transfer as theory

    missing = {
        256: (64, 128, 160),
        512: (64, 72, 80, 128, 160),
        1024: (64, 72, 80, 90, 100, 128, 160),
    }

    def rotate(xs, j):
        return xs[j:] + xs[:j]

    return [
        fits.row(d, s, f"{m}D", m, *theory.rates(d, m))
        for j, s in enumerate(fits.SEEDS)
        for d in rotate(tuple(missing), j)
        for m in rotate(missing[d], j)
    ]


def check_plan(study, plan):
    sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if study not in PLANS or sha != PLANS[study][1]:
        raise ValueError("wrong panel or configuration")


def registered(study, runtime, runner, analysis=False):
    rec = json.loads((width.REPO / width.REGISTRY / f"{study}.json").read_text())
    spec = rec["protocol"]
    if (
        rec["id"] != study
        or spec["job"] != PLANS[study][0]
        or spec["kernel"]["job"] != "kg11"
        or rec["source_commit"] != spec["kernel"]["revision"]
        or (runtime, runner) != (spec["runtime"], spec["runner"])
        or not {"scripts/split_ffn_panel.py", "scripts/split_ffn_fast.py"}
        <= spec["source_hashes"].keys()
    ):
        raise ValueError("wrong source, panel or runtime")
    check_plan(study, spec["plan"])
    groups = (
        ("source_hashes", "analysis_hashes", "historical")
        if analysis
        else ("source_hashes",)
    )
    for group in groups:
        for name, expected in spec[group].items():
            if fits.digest(width.REPO / name) != expected:
                raise ValueError("drift in " + name)
    if analysis:
        fast.registered(runtime, runner, audit=True)
        if spec["plan"] != schedule(study):
            raise ValueError("altered study")
    return spec


def verify_rate_pairs(rows, plan, verify):
    """Require bitwise parameter identity but allow a 1e-5 range in initial CE."""
    values = {}
    for row in rows:
        key = int(row["width"]), int(row["seed"]), int(row["mult"])
        initial = float(row["initial"])
        if not math.isfinite(initial):
            raise ValueError("nonfinite initial loss")
        values.setdefault(key, []).append(initial)
    if any(max(v) - min(v) > 1e-5 for v in values.values()):
        raise ValueError("initial losses differ")
    # Only the original verifier's exact CE-equality comparison changes.
    # Retain the original CE in the raw and exported measurements.
    aligned = [
        dict(
            row,
            initial=values[int(row["width"]), int(row["seed"]), int(row["mult"])][0],
        )
        for row in rows
    ]
    verify(aligned, plan)


def controls(rows, prior):
    """Match rates by exact initialization hashes. CE alone is an insufficient check."""
    from scripts import split_ffn_budget as budget
    from scripts import split_ffn_matrix_report as report
    from scripts import split_ffn_range as rates

    report.verify_pairs(prior, budget.schedule())
    verify_rate_pairs(rows, schedule(RATES), report.verify_pairs)
    anchors = [r for r in prior if r["rule"] == "4096"]
    if len(anchors) != 9:
        raise ValueError("full-rate anchors missing")
    matched = {}
    for row in anchors + rows:
        d, s = int(row["width"]), int(row["seed"])
        name = "weak1" if row["rule"] == "4096" else row["rule"]
        expected = rates.setting(d, s, name)
        ref = matched.get((d, s, "weak1"), row)
        if (
            (d, s, name) in matched
            or int(row["atoms"]) != 4096
            or any(row[k] != ref[k] for k in ("ordinary", "order", "ffn", "lr"))
            or not abs(float(row["initial"]) - float(ref["initial"])) <= 1e-5
            or any(float(row[k]) != expected[k] for k in ("eta", "penalty"))
        ):
            raise ValueError("unmatched initial state or rates")
        matched[d, s, name] = row
    if len({r["checkpoint_sha256"] for r in matched.values()}) != 72:
        raise ValueError("duplicate checkpoint")
    return matched


def tables(study, rows):
    from scripts import split_ffn_budget as budget
    from scripts import split_ffn_matrix_report as report
    from scripts import split_ffn_range as rates
    from scripts import split_ffn_refine as refine
    from scripts import split_ffn_threshold as th

    prior = report.table(fast.STUDY, "measures")
    if study == RATES:
        rates.check_first(report.table(RATES, "first"))
        data = controls(rows, prior)
        return {
            "measures": rows,
            "contrasts": list(rates.contrasts(data)),
            "summary": list(rates.summary(data)),
        }
    supplement = report.table(refine.STUDY, "measures")
    plan = budget.schedule() + th.schedule(refine.LEVEL) + schedule(study)
    gaps = list(th.paired(prior + supplement + rows, plan))
    grid = list(th.grid(gaps))
    for d in budget.WIDTHS:
        counts = [r["mult"] for r in grid if r["width"] == d and r["rule"] != "4096"]
        if counts != [28, 56, 64, 72, 80, 90, 100, 112, 128, 160]:
            raise ValueError("incomplete regular grid")
    return {
        "measures": rows,
        "gaps": gaps,
        "grid": grid,
        "crossings": list(th.views(gaps, True, False)),
        "curve": list(th.views(gaps, True, True)),
    }


def audit(study, spec, runs, out):
    from scripts import split_ffn_matrix_report as report
    from scripts.split_4096_report import read, write

    exact = report.verify_pairs

    def paired(rows, plan):
        if study == RATES:
            verify_rate_pairs(rows, plan, exact)
        else:
            exact(rows, plan)

    with patch.object(report, "verify_pairs", paired):
        raw = fast.audit_rows(
            runs, spec["plan"], spec["job"], spec["runtime"], spec["runner"]
        )
    series = tables(study, [{k: str(v) for k, v in x.items()} for x in raw])
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in series.items():
        path = out / f"{study}-{name}.csv"
        if not path.exists():
            write(path, rows)
        if read(path) != [{k: str(v) for k, v in x.items()} for x in rows]:
            raise ValueError("inconsistent " + name)
    return {name: len(rows) for name, rows in series.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--index", type=int)
    mode.add_argument("--audit", action="store_true")
    p.add_argument("--study", choices=PLANS, required=True)
    p.add_argument("--runtime", required=True)
    p.add_argument("--runner", required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, default=width.REPO / "docs")
    a = p.parse_args()
    spec = registered(a.study, a.runtime, a.runner, a.audit)
    runs = a.runs or Path("evidence") / spec["job"] / "runs"
    if a.audit:
        print(json.dumps(audit(a.study, spec, runs, a.out)))
    elif a.index is None:
        print(json.dumps(spec["plan"]))
    elif 0 <= a.index < len(spec["plan"]):
        fast.run(
            spec["plan"][a.index], a.data, runs / f"{a.index:03d}", a.runtime, a.runner
        )
    else:
        p.error("bad index")


if __name__ == "__main__":
    main()

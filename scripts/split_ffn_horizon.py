"""Compare the same FFN Atom budgets at four observed training horizons."""

import itertools
import json
import math
import statistics as st

from scripts import split_ffn_scaling as scaling
from scripts import split_ffn_threshold as th
from scripts import split_width as width
from scripts.split_4096_report import DOCS, STEPS, read, write
from scripts.split_ffn_budget import MARGIN
from scripts.split_ffn_matrix import SEEDS, digest
from scripts.split_ffn_matrix_report import HISTORY

STUDY = "split-ffn-horizon-20261227"
DIMS = tuple(sorted(scaling.BASE + scaling.TARGET))
COUNTS = (56, 90, 112, 160)
CHECKS = tuple(zip(STEPS, HISTORY[:-1], strict=True))


def common(gaps):
    """Select the balanced grid, keeping only the original run for each seed."""
    selected = {}
    for r in gaps:
        d, m, s = (r[k] for k in ("width", "mult", "seed"))
        if d not in DIMS or m not in COUNTS:
            continue
        if (
            s not in SEEDS
            or r["atoms"] != d * m
            or r["rule"] != f"{m}D"
            or (d, m, s) in selected
            or not all(math.isfinite(r[k]) for k in HISTORY)
        ):
            raise ValueError("invalid observation")
        selected[d, m, s] = r
    if len(selected) != len(DIMS) * len(COUNTS) * len(SEEDS):
        raise ValueError("incomplete common grid")
    return selected


def summarize(gaps):
    """Prefix-only histories keep evaluation targets fixed across all steps."""
    data = common(gaps)
    trajectories, changes, bounds = [], [], []
    for label, seeds in scaling.views():
        by_time = {step: [] for step in STEPS}
        by_time["both_final"] = []
        for d in DIMS:
            for m in COUNTS:
                cohort = [data[d, m, s] for s in seeds]
                key = {"seeds": label, "width": d, "mult": m, "atoms": d * m}
                means = {k: st.mean(x[k] for x in cohort) for k in HISTORY}
                passed = []
                for step, k in CHECKS:
                    rec = {
                        **key,
                        "step": step,
                        "g": means[k],
                        "within": int(means[k] <= MARGIN),
                        "seeds_within": sum(x[k] <= MARGIN for x in cohort),
                    }
                    passed.append(rec["within"])
                    trajectories.append(rec)
                    by_time[step].append(rec)
                final = max(means["prefix"], means["tail"])
                by_time["both_final"].append({**key, "g": final})
                changes.append(
                    {
                        **key,
                        "prefix_final_minus_first": means["prefix"] - means["ce1920"],
                        "prefix_final_minus_previous": means["prefix"]
                        - means["ce5760"],
                        "prefix_path": "".join("Y" if flag else "N" for flag in passed),
                        "prefix_switches": sum(
                            a != b for a, b in itertools.pairwise(passed)
                        ),
                        "tail": means["tail"],
                        "both_final": int(final <= MARGIN),
                    }
                )
        for step, cells in by_time.items():
            bounds.append(
                {
                    "seeds": label,
                    "metric": step,
                    "passes": sum(x["g"] <= MARGIN for x in cells),
                    "passes112": sum(
                        x["mult"] == 112 and x["g"] <= MARGIN for x in cells
                    ),
                    **{
                        k: v
                        for k, v in th.crossing(cells, MARGIN).items()
                        if k not in ("upper_128", "lower_128")
                    },
                }
            )
    return {"trajectory": trajectories, "changes": changes, "bounds": bounds}


def registered():
    rec = json.loads((width.REPO / width.REGISTRY / (STUDY + ".json")).read_text())
    p = rec["protocol"]
    if (
        rec["id"] != STUDY
        or tuple(p["dimensions"]) != DIMS
        or tuple(p["multiples"]) != COUNTS
        or p["margin"] != MARGIN
        or tuple(p["seeds"]) != SEEDS
        or tuple(p["prefix_steps"]) != STEPS
        or p["parent"] != scaling.STUDY
        or "scripts/split_ffn_horizon.py" not in p["analysis_hashes"]
    ):
        raise ValueError("wrong horizon design")
    for name, expected in p["analysis_hashes"].items():
        if digest(width.REPO / name) != expected:
            raise ValueError("source changed " + name)
    scaling.registered()


def main():
    registered()
    parent = json.loads(
        (width.REPO / width.REGISTRY / (scaling.STUDY + ".json")).read_text()
    )
    if parent["status"] != "COMPLETED":
        raise ValueError("score the original forecasts first")
    data = scaling.inputs(True)
    if len(data) != 156:
        raise ValueError("wrong parent gap count")
    for name, rows in summarize(data).items():
        p = DOCS / f"{STUDY}-{name}.csv"
        if not p.exists():
            write(p, rows)
        if read(p) != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError("stored horizon results differ")
        print(name, len(rows))


if __name__ == "__main__":
    main()

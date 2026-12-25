"""Describe the scale panel's threshold brackets. Never extrapolate missing widths."""

import argparse
import csv
import sys
from itertools import groupby
from pathlib import Path

from scripts.report_split import report


def brackets(rows):
    subset = [r for r in rows if r["arm"] != "dense"]
    for eps in (0.01, 0.02, 0.05):
        for (arm, d), group in groupby(subset, key=lambda r: (r["arm"], r["width"])):
            grid = sorted((r["mult"] * d, r["delta_ce"] <= eps) for r in group)
            passes = [a for a, ok in grid if ok]
            fails = [a for a, ok in grid if not ok]
            status = (
                "bracket"
                if passes and fails
                else "above-grid"
                if fails
                else "below-or-at-min"
            )
            if passes and fails and max(fails) > min(passes):
                status = "nonmonotone"
            yield {
                "epsilon": eps,
                "arm": arm,
                "width": d,
                "last_fail_atoms": max(fails, default=None),
                "first_pass_atoms": min(passes, default=None),
                "status": status,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("evidence"))
    rows = list(brackets(report(p.parse_args().out, "scale", "wiki")))
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

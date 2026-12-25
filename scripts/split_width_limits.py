"""Check exact threshold compatibility across widths on a complete single-seed grid."""

import argparse
import csv
import math
import sys
from itertools import combinations
from pathlib import Path

from scripts.split_width import protocol, schedule


def constraints(intervals):
    """Each row (D, l, u) requires l < c * D**alpha <= u, for a common c > 0."""
    if len(intervals) < 2 or any(
        d <= 1 or lo < 0 or hi <= 0 for d, lo, hi in intervals
    ):
        raise ValueError("need valid bounds on two or more widths greater than one")
    if any(lo >= hi for _, lo, hi in intervals):
        return {"status": "nonmonotone"}
    lo_exp = -math.inf
    hi_exp = math.inf
    for (d, left, right), (e, low, high) in combinations(sorted(intervals), 2):
        if d >= e:
            raise ValueError("widths must be distinct and positive")
        scale = math.log(e / d)
        if low and math.isfinite(right):
            lo_exp = max(lo_exp, math.log(low / right) / scale)
        if left and math.isfinite(high):
            hi_exp = min(hi_exp, math.log(high / left) / scale)

    def feasible(fn):
        return max(l / fn(d) for d, l, _ in intervals) < min(
            u / fn(d) for d, _, u in intervals
        )

    return {
        "status": "compatible"
        if lo_exp < hi_exp
        and not math.isclose(lo_exp, hi_exp, rel_tol=1e-13, abs_tol=1e-13)
        else "inconsistent",
        "lower_open": lo_exp,
        "upper_open": hi_exp,
        "linear": feasible(float),
        "dlogd": feasible(lambda d: d * math.log(d)),
        "quadratic": feasible(lambda d: d * d),
    }


def read_grid(records, column):
    """Only accept measured, paired gaps for each cell of the first seed."""
    seed = protocol()["seeds"][0]
    expected = {
        (row["arm"], row["width"], row["mult"])
        for row in schedule()
        if row["seed"] == seed and row["arm"] != "dense"
    }
    grid = {}
    for row in records:
        key = row["arm"], int(row["width"]), int(row["mult"])
        if key not in expected or key in grid or int(row["seed"]) != seed:
            raise ValueError(f"unexpected or repeated cell {key}")
        value = float(row[column])
        if not math.isfinite(value):
            raise ValueError(f"invalid gap for {key}")
        grid[key] = value
    if set(grid) != expected:
        raise ValueError(f"missing {len(expected - set(grid))} cells")
    return grid


def describe(grid):
    p = protocol()
    for arm in ("qk", "vo", "ffn"):
        for eps in p["ce_margins"]:
            intervals = []
            labels = {}
            for d in p["widths"]:
                vals = [(d * m, grid[arm, d, m] <= eps) for m in p["multiples"]]
                low = max((n for n, ok in vals if not ok), default=0)
                high = min((n for n, ok in vals if ok), default=math.inf)
                intervals.append((d, low, high))
                labels[str(d)] = (
                    "nonmonotone"
                    if high <= low
                    else f">{low}"
                    if math.isinf(high)
                    else f"({low},{high}]"
                )
            yield dict(arm=arm, epsilon=eps, **labels, **constraints(intervals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument(
        "--column", choices=["delta_ce", "tail_delta_ce"], default="delta_ce"
    )
    args = parser.parse_args()
    with args.grid.open(newline="") as f:
        data = read_grid(csv.DictReader(f), args.column)
    out = csv.DictWriter(
        sys.stdout,
        fieldnames=[
            "arm",
            "epsilon",
            *map(str, protocol()["widths"]),
            "status",
            "lower_open",
            "upper_open",
            "linear",
            "dlogd",
            "quadratic",
        ],
    )
    out.writeheader()
    out.writerows(describe(data))


if __name__ == "__main__":
    main()

"""Descriptive width holdouts for the complete primary grid, separate from CE thresholds."""

import argparse
import csv
import math
import statistics
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from scripts.split_width import protocol
from scripts.split_width_limits import read_grid


def coordinate(width, mult, exponent):
    """Log2 of the Atom count divided by the proposed scaling function."""
    if exponent == "dlogd":
        return math.log2(mult) - math.log2(math.log2(width))
    return math.log2(mult) + (1.0 - exponent) * math.log2(width)


def fit(points):
    """Equal weight per observed cell, including repeated normalized budgets."""
    grouped = defaultdict(list)
    for x, y in points:
        grouped[round(x, 12)].append(y)
    if not grouped:
        raise ValueError("empty fit")
    knots = sorted(grouped)
    blocks = []
    for key in knots:
        values = grouped[key]
        blocks.append((sum(values), len(values), 1))
        while len(blocks) > 1:
            left, right = blocks[-2:]
            if left[0] * right[1] >= right[0] * left[1]:
                break
            blocks[-2:] = [tuple(a + b for a, b in zip(left, right, strict=True))]
    fitted = [total / n for total, n, length in blocks for _ in range(length)]
    return knots, fitted


def predict(curve, value):
    """Linearly interpolate in log budget. Keep the edge value beyond the knots."""
    knots, y = curve
    x = round(value, 12)
    if x <= knots[0]:
        return y[0], x < knots[0]
    if x >= knots[-1]:
        return y[-1], x > knots[-1]
    j = bisect_right(knots, x)
    i = j - 1
    t = (x - knots[i]) / (knots[j] - knots[i])
    return (1 - t) * y[i] + t * y[j], False


def holdouts(rows, exponent):
    """Map (D,multiple) to a prediction using only the other widths."""
    widths = sorted({d for d, _ in rows})
    if len(widths) < 2:
        raise ValueError("at least two widths required")
    xs = {k: coordinate(*k, exponent) for k in rows}
    result = {}
    for test in widths:
        curve = fit((xs[k], v) for k, v in rows.items() if k[0] != test)
        for key in rows:
            if key[0] == test:
                result[key] = predict(curve, xs[key])
    return result


def evaluate(rows, exponent, tail=None):
    pred = holdouts(rows, exponent)
    residual = [abs(pred[k][0] - v) for k, v in rows.items()]
    extra = None
    if tail is not None:
        if rows.keys() != tail.keys():
            raise ValueError("unpaired supplemental cells")
        extra = statistics.mean(abs(pred[k][0] - v) for k, v in tail.items())
    return {
        "n": len(rows),
        "outside": sum(outside for _, outside in pred.values()),
        "mae": statistics.mean(residual),
        "rmse": math.sqrt(statistics.mean(e * e for e in residual)),
        "tail_mae": extra,
    }


def select(rows):
    # Resolve exact ties in favor of a smaller exponent. No secondary data in tuning.
    scores = [(evaluate(rows, i / 40)["mae"], i / 40) for i in range(121)]
    return min(scores)[1]


def report(grid, tail=None):
    for arm in ("qk", "vo", "ffn"):

        def subset(source, arm=arm):
            return {(d, m): v for (a, d, m), v in source.items() if a == arm}

        base = subset(grid)
        extra = subset(tail) if tail is not None else None
        for label, exponent in (
            ("linear", 1.0),
            ("dlogd", "dlogd"),
            ("power1.5", 1.5),
            ("quadratic", 2.0),
            ("profile_min", select(base)),
        ):
            yield {
                "arm": arm,
                "rule": label,
                "exponent": exponent,
                **evaluate(base, exponent, extra),
            }
        for width in protocol()["widths"]:
            reduced = {k: v for k, v in base.items() if k[0] != width}
            exponent = select(reduced)
            yield {
                "arm": arm,
                "rule": f"drop_{width}",
                "exponent": exponent,
                **evaluate(reduced, exponent),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--tail", action="store_true")
    args = parser.parse_args()
    with args.grid.open(newline="") as f:
        rows = list(csv.DictReader(f))
    grid = read_grid(rows, "delta_ce")
    extra = read_grid(rows, "tail_delta_ce") if args.tail else None
    data = list(report(grid, extra))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)


if __name__ == "__main__":
    main()

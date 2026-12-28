"""Predict initial center retention and FFN motion from earlier balanced fits."""

import argparse
import csv
import math
import statistics as stats
from pathlib import Path

from scripts import split_width

STUDY = "split-ffn-prediction-20261226"
DOCS = split_width.REPO / "docs"
SEEDS = (846013, 846014, 846015)
BUDGETS = (21, 84)
SETTINGS = ((0.016, 1 / 64), (0.008, 1 / 64), (0.008, 1 / 32))
EPS = 1e-8


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def history(tag, table="measures"):
    return read(DOCS / f"split-ffn-{tag}-20261226-{table}.csv")


def save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def amplitude(m, role):
    if role not in ("up", "down") or m <= 0:
        raise ValueError("invalid projection")
    return math.sqrt((4 if role == "up" else 1) / (3 * m))


def retain(a, u, k):
    return (a * u + EPS) / (a * u + EPS + k * a * a)


def ceiling(u, k, r):
    if not (u >= 0 and k > 0 and 0 < r < 1):
        raise ValueError("invalid inversion")
    t = k * r / (1 - r)
    return (u + math.sqrt(u * u + 4 * t * EPS)) / (2 * t)


def small_gradients():
    rows = history("112d", "gradients")

    def median(role, field):
        group = [
            float(r[field]) for r in rows if r["role"] == role and int(r["mult"]) == 7
        ]
        if len(group) != 3:
            raise ValueError("expected three seeds")
        return stats.median(group)

    return {
        (role, q): median(role, "u" + str(q))
        for role in ("up", "down")
        for q in (10, 50)
    }, median("v", "r50")


def calibration():
    # For each eta*lambda use the 7D scale per unit eta. No extrapolation in k.
    grid = [r for r in history("lambda") if r["method"] == "stock"]
    products = {}
    for r in grid:
        eta = float(r["atom_lr"])
        k = eta * float(r["movement_penalty"])
        products.setdefault(k, []).append(float(r["first_change"]) / eta)
    scale = {k: stats.mean(group) for k, group in products.items()}
    anchors = [
        float(r["first_change"])
        for r in history("count")
        if r["setting"] == "fixed" and int(r["mult"]) == 28
    ]
    if len(anchors) != 3 or len(grid) != 72:
        raise ValueError("unexpected calibration data")
    ratio = stats.mean(anchors) / (0.016 * scale[0.016 / 64])
    # At x=4, ratio² = (1-c)*4 + c*16. c is a fitted coefficient.
    c = (ratio**2 - 4) / 12
    if not 0 <= c <= 1:
        raise ValueError("motion model outside range")
    return scale, c


def predict(m, eta, penalty, cal, grad):
    scale, c = cal
    u, ref = grad
    k = eta * penalty
    x = m / 7
    base = eta * scale[k]
    row = {
        "mult": m,
        "eta": eta,
        "penalty": penalty,
        "predicted": base * math.sqrt((1 - c) * x + c * x * x),
        "sqrt_only": base * math.sqrt(x),
        "linear_only": base * x,
    }
    for role in ("up", "down"):
        a = amplitude(m, role)
        row[role + "_a"] = a
        for q in (10, 50):
            row[f"{role}_r{q}"] = retain(a, u[role, q], k)
        row[role + "_limit"] = ceiling(u[role, 50], k, ref)
    return row


def forecast():
    cal = calibration()
    grad = small_gradients()
    return [predict(m, eta, lam, cal, grad) for m in BUDGETS for eta, lam in SETTINGS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    save(parser.parse_args().output, forecast())

"""First-step response estimates from the observed amplitude and geometry contributions."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_components as parts
from scripts import split_ffn_transfer as original
from scripts.split_4096_report import read, write

STUDY = parts.STUDY
SEEDS = (846091, 846092, 846093)
WIDTHS = (352, 704, 1184)
MULTS = (10, 32, 64, 128, 192, 256, 320, 416, 512, 640, 768, 896)
ANCHORS = (4, 14, 112)
CURVE = (
    0.656296828594775,
    0.33002634820541454,
    0.1379162122583031,
    0.013409613960095098,
)
UNDAMPED = (0.5410668963218905, 0.4220705160969317, 0.1085040643604852, 0.0)


def plan():
    return [(d, m, s) for s in SEEDS for d in WIDTHS for m in MULTS if 5 * m <= 4 * d]


def calibrate(rows, damp=True):
    groups = []
    for m in ANCHORS:
        group = [
            r
            for r in rows
            if r["series"] == "grid" and int(r["width"]) == 256 and int(r["mult"]) == m
        ]
        cases = [(int(r["seed"]), int(r["block"])) for r in group]
        if sorted(cases) != [(s, b) for s in original.probe.SEEDS for b in range(3)]:
            raise ValueError("missing calibration case")
        groups.append(group)

    def avg(g, name):
        return st.mean(float(x[name]) for x in g)

    x = [math.sqrt(m) for m in ANCHORS]
    t = (
        (avg(groups[-1], "raw_amp_along") / avg(groups[-1], "amplitude_along") - 1)
        / x[-1]
        if damp
        else 0.0
    )
    y = [avg(g, "total") * (1 + t * r) for g, r in zip(groups, x, strict=True)]
    left = (y[1] - y[0]) / (x[1] - x[0])
    right = (y[2] - y[1]) / (x[2] - x[1])
    w = (right - left) / (x[2] - x[0])
    v = left - w * (x[0] + x[1])
    u = y[0] - w * x[0] ** 2 - v * x[0]
    if min(u, v, w, v - t * u) <= 0 or t < 0:
        raise ValueError("invalid interpolant")
    return u, v, w, t


def verify_fit(rows):
    for flag, constants in [(True, CURVE), (False, UNDAMPED)]:
        params = calibrate(rows, flag)
        if not all(
            math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
            for a, b in zip(params, constants, strict=True)
        ):
            raise ValueError("coefficients differ from fixed calibration")


def h(m, coeffs=CURVE):
    if not math.isfinite(m) or m <= 0:
        raise ValueError("positive finite multiplier required")
    u, v, w, t = coeffs
    x = math.sqrt(m)
    return (u + v * x + w * m) / (1 + t * x)


def invert(needed, coeffs=CURVE):
    """Numerically stable positive root of the quadratic in sqrt(m)."""
    u, v, w, t = coeffs
    if not math.isfinite(needed) or needed <= u:
        raise ValueError("requested response below the intercept")
    p = v - t * needed
    delta = needed - u
    r = math.hypot(p, 2 * math.sqrt(w * delta))
    x = 2 * delta / (r + p) if p >= 0 else (r - p) / (2 * w)
    m = x * x
    if (
        not m > 0
        or not math.isfinite(m)
        or not math.isclose(h(m, coeffs), needed, rel_tol=1e-12)
    ):
        raise ValueError("unstable response inverse")
    return m


def from_penalty(d, penalty, target=original.TARGET):
    """Solve x H(x^2) = target * penalty * sqrt(112s) / K0 for x>0."""
    if not all(math.isfinite(v) and v > 0 for v in (d, penalty, target)):
        raise ValueError("positive finite inputs required")
    r = target * penalty * math.sqrt(112 * (d / 256)) / original.probe.K0
    if not math.isfinite(r) or r <= 0:
        raise ValueError("unrepresentable request")
    lo, hi = 0.0, 1.0
    while hi * h(hi * hi) < r:
        hi *= 2
    for _ in range(80):
        x = (lo + hi) / 2
        if x * h(x * x) < r:
            lo = x
        else:
            hi = x
    m = hi * hi
    if not math.isclose(hi * h(m), r, rel_tol=1e-12):
        raise ValueError("unstable fixed-penalty solution")
    return m


def predict(d, *, eta=None, penalty=None, mult=None, target=original.TARGET):
    if not isinstance(d, int) or d < 32 or d % 32:
        raise ValueError("width must be a positive multiple of 32")
    choices = [v for v in (eta, penalty, mult) if v is not None]
    if len(choices) != 1 or not all(
        math.isfinite(x) and x > 0 for x in (target, *choices)
    ):
        raise ValueError(
            "specify one positive rate, penalty or multiplier and one target"
        )
    if eta is not None:
        root = invert(target / eta)
    elif penalty is not None:
        root = from_penalty(d, penalty, target)
    else:
        if not isinstance(mult, int):
            raise ValueError("fixed multiplier must be integral")
        root = float(mult)
    m = round(root)
    if m < 1:
        raise ValueError("nearest count is zero")
    k = original.probe.product(d, m)
    if eta is None:
        eta = k / penalty if penalty is not None else target / h(m)
    if penalty is None:
        penalty = k / eta
    return {
        "width": d,
        "continuous_mult": root,
        "mult": m,
        "atoms": d * m,
        "eta": eta,
        "penalty": penalty,
        "predicted": eta * h(m),
        "target": target,
        "ffn_share": 5 * m / (4 * d),
        "sites": m <= 4 * d,
        "within_budget": 5 * m <= 4 * d,
        "outside_count_range": not 4 <= m <= max(MULTS),
        "outside_width_range": not 256 <= d <= max(WIDTHS),
    }


def collect(train, output):
    data = parts.inputs(train)
    results = []
    for d, m, s in plan():
        block = list(parts.split_measure(d, m, s, data))
        if len(block) != 3:
            raise ValueError("incorrect block count")
        print("MEASURED", d, m, s, st.mean(r["total"] for r in block), flush=True)
        results.extend({"series": "extra", **r} for r in block)
    write(output, results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/train.npy"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path)
    group.add_argument("--width", type=int)
    p.add_argument("--calibration", type=Path)
    picks = p.add_mutually_exclusive_group()
    picks.add_argument("--eta", type=float)
    picks.add_argument("--penalty", type=float)
    picks.add_argument("--mult", type=int)
    p.add_argument("--target", type=float, default=original.TARGET)
    a = p.parse_args()
    if a.width is not None:
        print(
            json.dumps(
                predict(
                    a.width, eta=a.eta, penalty=a.penalty, mult=a.mult, target=a.target
                )
            )
        )
        return
    if (
        a.eta is not None
        or a.penalty is not None
        or a.mult is not None
        or a.target != original.TARGET
    ):
        p.error("forecasts need --width")
    if a.calibration:
        verify_fit(read(a.calibration))
    if a.output:
        if not a.calibration:
            p.error("supply --calibration")
        collect(a.train, a.output)
    else:
        print(json.dumps(plan()))


if __name__ == "__main__":
    main()

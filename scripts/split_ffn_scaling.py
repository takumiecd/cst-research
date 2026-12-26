"""Forecast FFN loss gaps at three new widths using four count scaling rules."""

import argparse
import bisect
import hashlib
import itertools
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_budget as budget
from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_panel as panel
from scripts import split_ffn_refine as refine
from scripts import split_ffn_threshold as th
from scripts import split_ffn_wide as wide
from scripts import split_width as width
from scripts.split_4096_report import DOCS, read, write

STUDY = "split-ffn-scaling-20261226"
BASE = budget.WIDTHS
TARGET = tuple(sorted(wide.WIDTHS))
COUNTS = (28, 56, 64, 72, 80, 90, 100, 112, 128, 160)
TEST_COUNTS = tuple(sorted(wide.MULTS))
PARENTS = (fast.STUDY, refine.STUDY, panel.GRID, wide.STUDY)
TOL = 1e-12


def coordinate(d, m, exponent):
    """log(A / f(D)) with a constant normalization making D=512 use log m."""
    if d <= 1 or m <= 0:
        raise ValueError("nonpositive count or small width")
    x = math.log(m)
    if exponent is None:
        return x - math.log(math.log(d) / math.log(512))
    return x + (1 - exponent) * math.log(d / 512)


def decreasing(points):
    """Unweighted isotonic least squares, merging tied x and retaining each knot."""
    seq = sorted(points)
    if not seq or not all(math.isfinite(x) and math.isfinite(y) for x, y in seq):
        raise ValueError("require a nonempty finite sample")
    xs = []
    groups = []
    for x, y in seq:
        if not xs or x - xs[-1] > TOL:
            xs.append(x)
            groups.append([])
        groups[-1].append(y)
    blocks = []
    for i, group in enumerate(groups):
        blocks.append((i, i + 1, math.fsum(group), len(group)))
        while len(blocks) >= 2:
            a, _, u, n = blocks[-2]
            _, b, v, m = blocks[-1]
            if u / n >= v / m:
                break
            blocks[-2:] = [(a, b, u + v, n + m)]
    return [(xs[i], u / n) for a, b, u, n in blocks for i in range(a, b)]


def estimate(curve, x):
    """Interpolate in log budget. Flag predictions clipped at a boundary."""
    if not math.isfinite(x) or not curve:
        raise ValueError("invalid coordinate or empty curve")
    i = bisect.bisect_left(curve, (x,))
    if i == 0:
        return curve[0][1], "left" if x < curve[0][0] - TOL else "inside"
    if i == len(curve):
        return curve[-1][1], "right" if x > curve[-1][0] + TOL else "inside"
    a, u = curve[i - 1]
    b, v = curve[i]
    if x - a <= TOL:
        return u, "inside"
    if b - x <= TOL:
        return v, "inside"
    return u + (v - u) * ((x - a) / (b - a)), "inside"


def fitted(rows, exponent):
    return decreasing(
        (coordinate(r["width"], r["mult"], exponent), r["g"]) for r in rows
    )


def checked(rows, dims, counts):
    table = {}
    for r in rows:
        key = r["width"], r["mult"]
        if key in table or not math.isfinite(r["g"]):
            raise ValueError("duplicate or invalid cell")
        table[key] = r
    if set(table) != set(itertools.product(dims, counts)):
        raise ValueError("incomplete or contaminated grid")
    return [table[k] for k in sorted(table)]


def cv_errors(rows, exponent):
    """Refit all knots without the held width, including any equal transformed budgets."""
    for d in BASE:
        curve = fitted([r for r in rows if r["width"] != d], exponent)
        for r in rows:
            if r["width"] == d:
                pred, _ = estimate(curve, coordinate(d, r["mult"], exponent))
                yield abs(pred - r["g"])


def forecasts(calibration):
    """Select using the 30 calibration cells only, never a target loss."""
    rows = checked(calibration, BASE, COUNTS)
    scores = []
    for i in range(201):
        alpha = i / 100
        scores.append({"alpha": alpha, "mae": st.mean(cv_errors(rows, alpha))})
    best = min(x["mae"] for x in scores)
    tied = [i for i, x in enumerate(scores) if x["mae"] <= best + TOL]
    j = min(tied, key=lambda k: (abs(k - 100), k))
    variants = [
        ("linear", 1.0, scores[100]["mae"]),
        ("d_log_d", None, st.mean(cv_errors(rows, None))),
        ("power", j / 100, scores[j]["mae"]),
        ("square", 2.0, scores[200]["mae"]),
    ]
    preds = []
    for name, alpha, cv in variants:
        curve = fitted(rows, alpha)
        for d, m in itertools.product(TARGET, TEST_COUNTS):
            pred, edge = estimate(curve, coordinate(d, m, alpha))
            preds.append(
                {
                    "family": name,
                    "alpha": "" if alpha is None else alpha,
                    "cv_mae": cv,
                    "width": d,
                    "mult": m,
                    "atoms": d * m,
                    "predicted": pred,
                    "pred_pass": int(pred <= budget.MARGIN),
                    "region": edge,
                }
            )
    return scores, preds


def validate_inputs(gaps, wide_only=False):
    dims, counts = (TARGET, TEST_COUNTS) if wide_only else (BASE, COUNTS)
    rows = []
    for r in gaps:
        d, m = int(r["width"]), int(r["mult"])
        if not wide_only and (d == 128 or r["rule"] == "4096"):
            continue
        if (
            d not in dims
            or m not in counts
            or r["rule"] != f"{m}D"
            or int(r["seed"]) not in fits.SEEDS
            or int(r["atoms"]) != m * d
        ):
            raise ValueError("unexpected gap")
        t = {k: float(r[k]) for k in audit.FINAL}
        if not all(map(math.isfinite, t.values())) or int(r["pass"]) != int(
            max(t.values()) <= budget.MARGIN
        ):
            raise ValueError("inconsistent seed result")
        rows.append(
            {
                **r,
                **t,
                "width": d,
                "mult": m,
                "seed": int(r["seed"]),
                "pass": int(r["pass"]),
            }
        )
    checked(th.grid(rows), dims, counts)
    return rows


def views():
    for leave in (None, *fits.SEEDS):
        seeds = tuple(x for x in fits.SEEDS if x != leave)
        yield "+".join(map(str, seeds)), seeds


def predict(gaps):
    inputs = validate_inputs(gaps)
    profile, forecast = [], []
    for key, seeds in views():
        a, b = forecasts(th.grid(inputs, seeds))
        profile.extend({"seeds": key, **r} for r in a)
        forecast.extend({"seeds": key, **r} for r in b)
    return {"profile": profile, "forecast": forecast}


def score(predictions, held):
    inputs = validate_inputs(held, True)
    diagnostics = []
    summary = []
    for key, seeds in views():
        actual = {(r["width"], r["mult"]): r for r in th.grid(inputs, seeds)}
        for family in ("linear", "d_log_d", "power", "square"):
            candidates = [
                r for r in predictions if r["family"] == family and r["seeds"] == key
            ]
            if (
                len(candidates) != len(actual)
                or {(r["width"], r["mult"]) for r in candidates} != actual.keys()
            ):
                raise ValueError("missing or duplicate predictions")
            rows = []
            for r in candidates:
                t = actual[r["width"], r["mult"]]
                rows.append(
                    {
                        **r,
                        **{k: t[k] for k in (*audit.FINAL, "g", "passes")},
                        "pass": int(t["g"] <= budget.MARGIN),
                        "error": r["predicted"] - t["g"],
                    }
                )
            diagnostics.extend(rows)
            for d in (0, *TARGET):
                sub = [r for r in rows if not d or r["width"] == d]
                errors = [r["error"] for r in sub]
                summary.append(
                    {
                        **{
                            k: sub[0][k] for k in ("seeds", "family", "alpha", "cv_mae")
                        },
                        "width": d or "all",
                        "cells": len(sub),
                        "mae": st.mean(map(abs, errors)),
                        "rmse": math.sqrt(st.mean(x * x for x in errors)),
                        "bias": st.mean(errors),
                        "max_error": max(map(abs, errors)),
                        "clipped": sum(r["region"] != "inside" for r in sub),
                        "false_pass": sum(r["pred_pass"] > r["pass"] for r in sub),
                        "false_fail": sum(r["pred_pass"] < r["pass"] for r in sub),
                    }
                )
    return {"scores": summary, "errors": diagnostics}


def registered():
    r = json.loads((width.REPO / width.REGISTRY / (STUDY + ".json")).read_text())
    p = r["protocol"]
    if (
        r["id"] != STUDY
        or tuple(p["parents"]) != PARENTS
        or "scripts/split_ffn_scaling.py" not in p["analysis_hashes"]
        or tuple(p["base"]) != BASE
        or tuple(p["target"]) != TARGET
        or tuple(p["counts"]) != COUNTS
        or tuple(p["future_counts"]) != TEST_COUNTS
        or p["margin"] != budget.MARGIN
        or tuple(p["seeds"]) != fits.SEEDS
        or (p["runtime"], p["runner"]) != (wide.RUNTIME, wide.RUNNER)
    ):
        raise ValueError("wrong protocol")
    for path, h in p["analysis_hashes"].items():
        if fits.digest(width.REPO / path) != h:
            raise ValueError("changed analysis " + path)


def inputs(final):
    records = []
    plan = []
    expected = (
        budget.schedule(),
        th.schedule(refine.LEVEL),
        panel.schedule(panel.GRID),
    )
    if final:
        expected += (wide.schedule(),)
    design_fields = (
        "kernel",
        "seeds",
        "train_sha256",
        "validation_sha256",
        "tail_sha256",
        "steps",
        "formula",
    )
    protocol = audit.spec(STUDY)
    for study, design in zip(PARENTS[: len(expected)], expected, strict=True):
        r = json.loads((width.REPO / width.REGISTRY / (study + ".json")).read_text())
        p = r["protocol"]
        e = r["execution"]
        if (
            r["id"] != study
            or r["status"] != "COMPLETED"
            or any(p[k] != protocol[k] for k in design_fields)
            or r["source_commit"] != p["kernel"]["revision"]
            or (p["runtime"], p["runner"]) != (wide.RUNTIME, wide.RUNNER)
            or p["plan"] != design
            or hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
            != e["frozen_protocol_sha256"]
        ):
            raise ValueError("wrong parent " + study)
        path = DOCS / (study + "-measures.csv")
        if e["files"]["docs/" + path.name] != fits.digest(path):
            raise ValueError("changed parent measures")
        group = read(path)
        if len(group) != len(design) or any(
            x["job"] != f"{p['job']}-{i:03d}" for i, x in enumerate(group)
        ):
            raise ValueError("incorrect ordering")
        records.extend(group)
        plan.extend(design)
    return list(th.paired(records, plan))


def export(tables, folder, require_old=False):
    for k, rows in tables.items():
        path = folder / f"{STUDY}-{k}.csv"
        if not require_old and not path.exists():
            write(path, rows)
        if read(path) != [{n: str(v) for n, v in r.items()} for r in rows]:
            raise ValueError("stored results differ for " + k)
        print(k, len(rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--score", action="store_true")
    cli.add_argument("--out", type=Path, default=DOCS)
    args = cli.parse_args()
    registered()
    base = inputs(False)
    tables = predict(base)
    export(tables, args.out, require_old=args.score)
    if args.score:
        all_gaps = inputs(True)
        if all_gaps[: len(base)] != base:
            raise ValueError("calibration drift")
        tested = all_gaps[len(base) :]
        tables = score(tables["forecast"], tested)
        tables.update(
            grid=list(th.grid(all_gaps)),
            crossings=list(th.views(all_gaps, True, False)),
            curve=list(th.views(all_gaps, True, True)),
        )
        export(tables, args.out)


if __name__ == "__main__":
    main()

"""Tighten empirical FFN count brackets and test a common monotone response curve."""

import itertools
import math
import statistics as st

from scripts import split_ffn_brackets as brackets
from scripts import split_ffn_budget as budget
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_transfer as theory


def schedule(level):
    if type(level) is not int or level not in range(4):
        raise ValueError("unknown panel")
    grid = {256: [80, 90, 100]}
    if level >= 1:
        grid[256].insert(0, 72)
        grid[128] = [0, 28, 56, 72, 80, 90, 100, 112]
    if level >= 2:
        grid[512] = [90] if level == 2 else [90, 100]
    return [
        fits.row(d, s, f"{m}D", m, *theory.rates(d, m))
        if m
        else fits.row(d, s, "dense", 0, 0, 0)
        for i, s in enumerate(fits.SEEDS)
        for d, ms in grid.items()
        for m in ms[i % len(ms) :] + ms[: i % len(ms)]
    ]


def paired(records, plan):
    """Form one gap per CST fit after checking all planned pairs together."""
    audit.verify_pairs(records, plan)
    dense = {
        (int(x["width"]), int(x["seed"])): x for x in records if x["rule"] == "dense"
    }
    reference = audit.historical()
    for k, x in dense.items():
        if k[0] in budget.WIDTHS and any(
            float(x[t]) != float(reference[k][t]) for t in audit.HISTORY
        ):
            raise ValueError("Dense replay and historical control differ")
    seen = set()
    for r in records:
        d, m, s = map(int, (r["width"], r["mult"], r["seed"]))
        if (d, m, s) in seen:
            raise ValueError("duplicate condition")
        seen.add((d, m, s))
        if (d, s) not in dense:
            raise ValueError("missing Dense match")
        base = dense[d, s]
        if any(base[k] != r[k] for k in ("ordinary", "order", "lr")):
            raise ValueError("unmatched source")
        if not m:
            continue
        delta = {k: float(r[k]) - float(base[k]) for k in audit.HISTORY}
        if not all(math.isfinite(v) for v in delta.values()):
            raise ValueError("nonfinite gap")
        yield {
            "job": r["job"],
            "reference": base["job"],
            "width": d,
            "seed": s,
            "mult": m,
            "rule": r["rule"],
            "atoms": d * m,
            "ffn_share": 5 * m / (4 * d),
            "model_share": int(r["params"]) / int(base["params"]),
            **delta,
            "pass": int(max(delta[t] for t in audit.FINAL) <= budget.MARGIN),
        }


def grid(rows, seeds=fits.SEEDS):
    groups = {}
    for r in rows:
        if r["seed"] in seeds:
            groups.setdefault((r["width"], r["mult"]), []).append(r)
    for (d, m), items in sorted(groups.items()):
        if (
            sorted(v["seed"] for v in items) != list(seeds)
            or len({v["rule"] for v in items}) != 1
        ):
            raise ValueError("incomplete cell")
        delta = {k: st.mean(r[k] for r in items) for k in audit.FINAL}
        yield {
            "width": d,
            "mult": m,
            "atoms": d * m,
            "rule": items[0]["rule"],
            **delta,
            "g": max(delta.values()),
            "passes": sum(r["pass"] for r in items),
        }


def exponent(pairs):
    """Intersect A_i / D_i**alpha < A_j / D_j**alpha for all directed pairs."""
    lower, upper = -math.inf, math.inf
    for (di, ai), (dj, aj) in pairs:
        if not ai or math.isinf(aj):
            continue
        if di == dj:
            if ai >= aj:
                return None
            continue
        limit = math.log(ai / aj) / math.log(di / dj)
        if di > dj:
            lower = max(lower, limit)
        else:
            upper = min(upper, limit)
    if not lower < upper or math.isclose(lower, upper, rel_tol=1e-12, abs_tol=1e-12):
        return None
    return lower, upper


def interval(a):
    return {"alpha_min_open": a[0] if a else "", "alpha_max_open": a[1] if a else ""}


def crossing(cells, margin):
    if not cells or any(not math.isfinite(x["g"]) for x in cells):
        raise ValueError("require finite, nonempty measurements")
    result = []
    dims = sorted({x["width"] for x in cells})
    for d in dims:
        g = [(r["atoms"], r["g"]) for r in cells if r["width"] == d]
        lo = max((a for a, v in g if v > margin), default=0)
        hi = min((a for a, v in g if v <= margin), default=math.inf)
        result.append((d, lo, hi))
    a = exponent(((di, lo), (dj, hi)) for di, lo, _ in result for dj, _, hi in result)
    return {
        "monotone": int(all(lo < hi for _, lo, hi in result)),
        **interval(a),
        **{
            f"lower_{d}": {v: lo for v, lo, _ in result}.get(d, "")
            for d in sorted({128, *budget.WIDTHS, *dims})
        },
        **{
            f"upper_{d}": {v: hi for v, _, hi in result}.get(d, "")
            for d in sorted({128, *budget.WIDTHS, *dims})
        },
        **{
            k: int(brackets.compatible(brackets.coefficients(result, f)))
            for k, f in brackets.FAMILIES.items()
        },
    }


def min_error(cells, f):
    """Smallest uniform vertical correction allowing a single nonincreasing curve."""
    points = [(r["atoms"] / f(r["width"]), r["g"]) for r in cells]
    return max(
        (b - a) / 2
        for (x, a), (y, b) in itertools.product(points, repeat=2)
        if x <= y or math.isclose(x, y, rel_tol=1e-13)
    )


def curve(cells, error):
    data = [r for r in cells if r["mult"] >= 28 and r["rule"] != "4096"]
    if (
        not data
        or error < 0
        or not math.isfinite(error)
        or any(not math.isfinite(x["g"]) for x in data)
    ):
        raise ValueError("need observations and a nonnegative curve tolerance")
    bounds = exponent(
        ((x["width"], x["atoms"]), (y["width"], y["atoms"]))
        for x, y in itertools.permutations(data, 2)
        if x["g"] - y["g"] > 2 * error + 1e-14
    )
    return {
        "count": len(data),
        **interval(bounds),
        **{k: min_error(data, f) for k, f in brackets.FAMILIES.items()},
    }


def views(data, small, whole_curve):
    for exclude in (None, *fits.SEEDS):
        seeds = tuple(s for s in fits.SEEDS if s != exclude)
        rows = list(grid(data, seeds))
        for group in ("main", "extended") if small else ("main",):
            selected = [x for x in rows if x["width"] >= 256 or group == "extended"]
            if whole_curve:
                cuts = (0.005,) if exclude else (0.0025, 0.005, 0.010, 0.020)
            else:
                cuts = (
                    (budget.MARGIN,)
                    if exclude
                    else (budget.MARGIN, 0.01, 0.03, 0.04, 0.05)
                )
            for cut in cuts:
                yield {
                    "group": group,
                    "seeds": "+".join(map(str, seeds)),
                    "cut": cut,
                    **(curve if whole_curve else crossing)(selected, cut),
                }

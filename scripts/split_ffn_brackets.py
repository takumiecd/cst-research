"""Conditional Atom threshold compatibility for a sparse, censored grid of trained FFNs."""

import argparse
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_budget as budget
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts.split_4096_report import DOCS, read, write

FAMILIES = {
    "linear": lambda d: d,
    "d_log_d": lambda d: d * math.log(d),
    "power_15": lambda d: d**1.5,
    "square": lambda d: d**2,
}


def grid(gaps, seeds, tol):
    for d in budget.WIDTHS:
        for name in budget.LABELS:
            items = [
                x
                for x in gaps
                if int(x["width"]) == d
                and x["rule"] == name
                and int(x["seed"]) in seeds
            ]
            if (
                sorted(int(x["seed"]) for x in items) != list(seeds)
                or len({int(x["atoms"]) for x in items}) != 1
            ):
                raise ValueError("incomplete or mismatched threshold data")
            error = max(st.mean(float(r[k]) for r in items) for k in audit.FINAL)
            if not math.isfinite(error):
                raise ValueError("invalid mean")
            yield {
                "width": d,
                "rule": name,
                "atoms": int(items[0]["atoms"]),
                "pass": error <= tol,
            }


def coefficients(bounds, f):
    """Allow c strictly above the lower limit, up to and including the upper limit."""
    if not all(f(d) > 0 for d, _, _ in bounds):
        raise ValueError("nonpositive shape")
    return max(lo / f(d) for d, lo, _ in bounds), min(hi / f(d) for d, _, hi in bounds)


def compatible(limits):
    lo, hi = limits
    return lo < hi and not math.isclose(lo, hi, rel_tol=1e-12, abs_tol=0.0)


def sensitivity(gaps):
    views = [(fits.SEEDS, t) for t in (budget.MARGIN, 0.01, 0.03, 0.04, 0.05)]
    views.extend(
        (tuple(v for v in fits.SEEDS if v != s), budget.MARGIN) for s in fits.SEEDS
    )
    for seeds, tol in views:
        rows = list(grid(gaps, seeds, tol))
        bounds = list(budget.thresholds(rows))
        monotone = all(lo < hi for _, lo, hi in bounds)
        alpha = budget.conditional_alpha(rows)
        result = {
            "margin": tol,
            "seeds": "+".join(map(str, seeds)),
            "monotone": int(monotone),
            **{f"lower_{d}": lo for d, lo, _ in bounds},
            **{f"upper_{d}": hi for d, _, hi in bounds},
            "alpha_min_open": alpha[0] if alpha else "",
            "alpha_max_open": alpha[1] if alpha else "",
        }
        for k, f in FAMILIES.items():
            limits = coefficients(bounds, f)
            result.update(
                {
                    k: int(compatible(limits)),
                    k + "_min_open": limits[0],
                    k + "_max_closed": limits[1],
                }
            )
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
    gaps = read(a.out / f"{budget.STUDY}-gaps.csv")
    rows = list(sensitivity(gaps))
    path = a.out / f"{budget.STUDY}-thresholds.csv"
    if not path.exists():
        write(path, rows)
    if read(path) != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("inconsistent summary")
    for x in rows:
        print(
            x["margin"],
            x["seeds"],
            "brackets",
            [(x[f"lower_{d}"], x[f"upper_{d}"]) for d in budget.WIDTHS],
            "open alpha range",
            x["alpha_min_open"],
            x["alpha_max_open"],
            "compatible",
            [k for k in FAMILIES if x[k]],
        )


if __name__ == "__main__":
    main()

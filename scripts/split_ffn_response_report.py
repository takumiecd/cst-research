"""Verify, tabulate and compare FFN derivatives at unseen widths and Atom counts."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_response as response
from scripts.split_4096_report import DOCS, read, write
from scripts.split_ffn_transfer_report import count_from_change

STUDY = response.STUDY
ORIGINAL = response.original
TERMS = ("amplitude", "raw_amp", "position", "angle", "geometry", "total", "raw")
INNER = (
    ("geometry", "position", "angle"),
    ("total", "amplitude", "geometry"),
    ("raw", "raw_amp", "geometry"),
)


def verify_row(row):
    numeric = {k: float(v) for k, v in row.items() if k not in ("order", "series")}
    if not all(math.isfinite(x) for x in numeric.values()):
        raise ValueError("nonfinite value")
    if not 0 <= numeric["relative_residual"] <= 2e-5 or numeric["dense_same"] <= 0:
        raise ValueError("invalid reference or sum")
    for role in ("up", "down"):
        for k in ("a", "x", "t"):
            if not 0 <= numeric[f"{role}_ret_{k}"] <= 1:
                raise ValueError("retention out of bounds")
    for k in TERMS:
        size = numeric[k]
        a = numeric[k + "_along"]
        z = numeric[k + "_across"]
        if (
            z < 0
            or size <= 0
            or not math.isclose(size, math.hypot(a, z), rel_tol=1e-10)
        ):
            raise ValueError("bad norm decomposition")
    for whole, p, q in INNER:
        err = (
            numeric[whole] ** 2
            - numeric[p] ** 2
            - numeric[q] ** 2
            - 2 * numeric[p + "_" + q]
        )
        if abs(err) > 4e-5 * numeric[whole] ** 2:
            raise ValueError("bad signed contribution")
        if (
            abs(
                numeric[whole + "_along"]
                - numeric[p + "_along"]
                - numeric[q + "_along"]
            )
            > 2e-5 * numeric[whole]
        ):
            raise ValueError("bad projection sum")


def verify(rows, extra):
    if extra:
        plan = [("extra", d, m, s, None, None) for d, m, s in response.plan()]
    else:
        plan = list(response.parts.known_cases())
    if len(rows) != 3 * len(plan):
        raise ValueError("incomplete block measurements")
    orders = {}
    for i, (tag, d, m, s, val, expected_order) in enumerate(plan):
        group = rows[3 * i : 3 * (i + 1)]
        for j, row in enumerate(group):
            key = (
                row["series"],
                int(row["width"]),
                int(row["mult"]),
                int(row["seed"]),
                int(row["block"]),
            )
            if (
                key != (tag, d, m, s, j)
                or (expected_order and expected_order != row["order"])
                or orders.setdefault(s, row["order"]) != row["order"]
                or float(row["product"]) != ORIGINAL.probe.product(d, m)
            ):
                raise ValueError("mismatched case or order")
            verify_row(row)
        if val is not None and not math.isclose(
            st.mean(float(r["total"]) for r in group), val, rel_tol=5e-6
        ):
            raise ValueError("historical measurement mismatch")


def scores(first, extra):
    verify(first, False)
    verify(extra, True)
    response.verify_fit(first)
    tau = ORIGINAL.TARGET
    for i, (d, m, s) in enumerate(response.plan()):
        g = extra[3 * i : 3 * i + 3]
        exact = st.mean(float(x["total"]) for x in g)
        raw = st.mean(float(x["raw"]) for x in g)
        old = ORIGINAL.h(m)
        plain = response.h(m, response.UNDAMPED)
        new = response.h(m)
        chosen = response.predict(d, mult=m)
        y = {
            "width": d,
            "mult": m,
            "atoms": m * d,
            "seed": s,
            "order": g[0]["order"],
            "actual": exact,
            "raw": raw,
            "old": old,
            "plain": plain,
            "new": new,
            "eta": chosen["eta"],
            "penalty": chosen["penalty"],
            "old_change": tau * exact / old,
            "new_change": tau * exact / new,
            "old_error": abs(exact / old - 1),
            "plain_error": abs(exact / plain - 1),
            "new_error": abs(exact / new - 1),
            "inverted_old": count_from_change(d, tau / exact, tau) / d,
            "inverted_new": response.invert(exact),
        }
        yield y


def summary(rows):
    if len(rows) != len(response.plan()):
        raise ValueError("incomplete table")
    for d in (0, *response.WIDTHS):
        for group in ("all", "small", "large"):
            g = [
                x
                for x in rows
                if (not d or int(x["width"]) == d)
                and (group == "all" or (int(x["mult"]) <= 140) == (group == "small"))
            ]
            summary = {"width": d, "range": group, "n": len(g)}
            for k in ("old", "plain", "new"):
                error = [float(x[k + "_error"]) for x in g]
                summary[k + "_mean"] = st.mean(error)
                summary[k + "_max"] = max(error)
                summary[k + "_5"] = sum(x <= 0.05 for x in error)
            for k in ("old", "new"):
                err = [abs(float(x["inverted_" + k]) / float(x["mult"]) - 1) for x in g]
                summary[k + "_inverse"] = st.mean(err)
                summary[k + "_inverse_max"] = max(err)
            yield summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
    data = read(a.out / f"{STUDY}-parts.csv")
    extra = read(a.out / f"{STUDY}-extra.csv")
    expected = list(scores(data, extra))
    target = a.out / f"{STUDY}-scores.csv"
    if not target.exists():
        write(target, expected)
    if read(target) != [{k: str(v) for k, v in x.items()} for x in expected]:
        raise ValueError("inconsistent results")
    for r in summary(expected):
        print(json.dumps(r))


if __name__ == "__main__":
    main()

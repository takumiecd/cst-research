"""Apply the fixed first-step rule to the entire FFN count panel, including all misses."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_transfer as theory
from scripts.split_4096_report import DOCS, read, write

STUDY = "split-ffn-budget-20261226"
WIDTHS = (256, 512, 1024)
LABELS = ("4096", "28D", "56D", "112D")
MARGIN = 0.02


def setting(d, s, name):
    if name == "dense":
        return fits.row(d, s, name, 0, 0, 0)
    if name not in LABELS:
        raise ValueError("unknown rule")
    m = 4096 // d if name == "4096" else int(name[:-1])
    return fits.row(d, s, name, m, *theory.rates(d, m))


def schedule():
    """Complete the two smaller widths and 4096 first. Rotate count order."""
    rows = []
    for j, s in enumerate(fits.SEEDS):
        for d in (512, 256, 1024) if j != 1 else (256, 1024, 512):
            rows.append(setting(d, s, "dense"))
            names = list(LABELS) if d < 1024 else ["4096"]
            if j == 0:
                names.reverse()
            else:
                names = names[j:] + names[:j]
            rows.extend(setting(d, s, k) for k in names)
    for j, s in enumerate(fits.SEEDS):
        names = ["28D", "112D", "56D"]
        for k in names[j:] + names[:j]:
            rows.append(setting(1024, s, k))
    return rows


def cell_ok(x):
    return max(float(x[key]) for key in audit.FINAL) <= MARGIN


def paired(rows):
    previous = audit.historical()
    for x in rows:
        d, s, k = int(x["width"]), int(x["seed"]), x["rule"]
        dense = previous[d, s]
        if x["order"] != dense["order"] or float(x["lr"]) != float(dense["lr"]):
            raise ValueError("wrong Dense control")
        if k == "dense":
            continue
        delta = {t: float(x[t]) - float(dense[t]) for t in audit.HISTORY}
        a = int(x["atoms"])
        yield {
            "width": d,
            "seed": s,
            "rule": k,
            "job": x["job"],
            "reference": dense["job"],
            "atoms": a,
            "ffn_share": 5 * a / (4 * d * d),
            "model_share": int(x["params"]) / int(dense["params"]),
            **delta,
            "pass": int(cell_ok(delta)),
        }


def summary(rows):
    pairs = list(paired(rows))
    for d in WIDTHS:
        for name in LABELS:
            g = [v for v in pairs if v["width"] == d and v["rule"] == name]
            if sorted(x["seed"] for x in g) != list(fits.SEEDS):
                raise ValueError("missing or duplicate seed")
            delta = {k: st.mean(x[k] for x in g) for k in audit.HISTORY}
            yield {
                "width": d,
                "rule": name,
                "atoms": g[0]["atoms"],
                "model_share": g[0]["model_share"],
                "ffn_share": g[0]["ffn_share"],
                **delta,
                "min_prefix": min(x["prefix"] for x in g),
                "max_prefix": max(x["prefix"] for x in g),
                "min_tail": min(x["tail"] for x in g),
                "max_tail": max(x["tail"] for x in g),
                "seeds": sum(x["pass"] for x in g),
                "pass": int(cell_ok(delta)),
            }


def thresholds(means):
    """Conditional brackets for a monotone count threshold, including censoring."""
    for d in WIDTHS:
        points = sorted((x["atoms"], bool(x["pass"])) for x in means if x["width"] == d)
        if len(points) != len(LABELS):
            raise ValueError("missing width")
        low = max((n for n, ok in points if not ok), default=0)
        high = min((n for n, ok in points if ok), default=math.inf)
        yield d, low, high


def conditional_alpha(means):
    bounds = list(thresholds(means))
    if any(low >= high for _, low, high in bounds):
        return None
    # For A*=c D**alpha, require lower_i / D_i**alpha < upper_j / D_j**alpha for every i,j.
    smallest, largest = -math.inf, math.inf
    for di, lo, _ in bounds:
        if not lo:
            continue
        for dj, _, hi in bounds:
            if not math.isfinite(hi) or di == dj:
                continue
            boundary = math.log(lo / hi) / math.log(di / dj)
            if di > dj:
                smallest = max(smallest, boundary)
            else:
                largest = min(largest, boundary)
    if smallest >= largest:
        return None
    return smallest, largest


def compare_compact(rows):
    controls = audit.matched(audit.table(fits.STUDY, "measures"))
    for r in rows:
        if r["rule"] != "4096" or int(r["width"]) == 256:
            continue
        d, s = int(r["width"]), int(r["seed"])
        for label in ("base", "paired"):
            v = controls[d, s, label]
            if (
                r["order"] != v["order"]
                or abs(float(r["initial"]) - float(v["initial"])) > 1e-5
            ):
                raise ValueError("unmatched compact reference")
            yield {
                "width": d,
                "seed": s,
                "reference": label,
                **{k: float(r[k]) - float(v[k]) for k in audit.FINAL},
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
    rows = read(a.out / f"{STUDY}-measures.csv")
    audit.verify_pairs(rows, schedule())
    means = list(summary(rows))
    if not (a.out / f"{STUDY}-gaps.csv").exists():
        write(a.out / f"{STUDY}-gaps.csv", list(paired(rows)))
    if read(a.out / f"{STUDY}-gaps.csv") != [
        {k: str(v) for k, v in r.items()} for r in paired(rows)
    ]:
        raise ValueError("incorrect gaps")
    for x in means:
        print(json.dumps(x))
    print("Brackets", list(thresholds(means)))
    print("Conditional power law", conditional_alpha(means))
    for x in compare_compact(rows):
        print(json.dumps(x))


if __name__ == "__main__":
    main()

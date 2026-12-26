"""Summarize displacements and tile occupancy without pooling Atoms across FFN roles."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median

from scripts import split_ffn_budget as budget
from scripts import split_ffn_geometry as geo
from scripts.split_4096_report import DOCS, read, write

STUDY = "split-ffn-geometry-20261226"


def classify(rows):
    items = {}
    ids = set()
    for r in rows:
        key = r["source"], r["site"]
        if key in ids:
            raise ValueError("repeated projection")
        ids.add(key)
        items.setdefault(r["source"], []).append(r)
    expected = {
        f"fg26-{i:03d}": x for i, x in enumerate(budget.schedule()) if x["mult"]
    }
    if set(items) != set(expected):
        raise ValueError("incomplete CST set")
    groups = {}
    for job, item in expected.items():
        sub = items[job]
        d, m = item["width"], item["mult"]
        if len({row["checkpoint"] for row in sub}) != 1 or {
            row["site"] for row in sub
        } != set(geo.SITES):
            raise ValueError("misaligned projections")
        for row in sub:
            role = row["site"].split(".")[-1]
            sizes = (4 * d, d) if role == "up" else (d, 4 * d)
            a = sqrt((4 if role == "up" else 1) / (3 * m))
            if (
                any(str(v) != row[k] for k, v in item.items())
                or row["role"] != role
                or (int(row["no"]), int(row["ni"])) != sizes
                or int(row["atoms"]) != m * d
                or any(
                    not isclose(float(row["amplitude_initial_" + k]), a, rel_tol=2e-6)
                    for k in ("rms", "max_abs")
                )
            ):
                raise ValueError("wrong shape, amplitude or assignment")
            groups.setdefault((d, m, role), []).append(row)
    if len({r["checkpoint"] for r in rows}) != len(expected):
        raise ValueError("repeated checkpoint")
    return groups


def table(rows):
    for (d, m, role), group in sorted(classify(rows).items()):

        def values(name, group=group):
            vec = [float(v[name]) for v in group]
            if not all(map(isfinite, vec)):
                raise ValueError("nonfinite " + name)
            return vec

        row = {
            "width": d,
            "mult": m,
            "role": role,
            "rule": group[0]["rule"],
            "projections": len(group),
            "atoms": d * m,
            "eta": group[0]["eta"],
            "penalty": group[0]["penalty"],
        }
        if Counter(x["layer"] for x in group) != Counter({"0": 3, "1": 3, "2": 3}):
            raise ValueError("require three layers and three seeds")
        for field in (
            "amplitude_initial_rms",
            "amplitude_final_rms",
            "amplitude_final_max_abs",
        ):
            row[field] = mean(values(field))
        for metric in (
            "move_distance",
            "move_out",
            "move_in",
            *("multiplier_" + name for name in geo.ROLES),
        ):
            for pct in geo.LEVELS:
                key = f"{metric}_{pct}"
                row[key] = median(values(key))
        for grid in ("kg11", "compact_forecast"):
            missing = grid == "compact_forecast" and d < 512
            for metric, op in (
                ("entries", sum),
                ("max", max),
                ("overflow_entries", sum),
                ("overflow_tiles", sum),
                ("serial_spilled_atoms", sum),
                ("serial_fp32_adds", sum),
            ):
                name = grid + "_" + metric
                if missing and any(x.get(name) not in ("", None) for x in group):
                    raise ValueError("unsupported compact grid")
                row[name] = "" if missing else int(op(values(name)))
            row[grid + "_overflow_fraction"] = (
                ""
                if missing
                else row[grid + "_overflow_entries"] / row[grid + "_entries"]
            )
        yield row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=Path, default=DOCS / (STUDY + "-sites.csv"))
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args()
    rows = read(args.sites)
    summary = list(table(rows))
    for label, records in (("sites", rows), ("summary", summary)):
        target = args.out / (STUDY + "-" + label + ".csv")
        if not target.exists():
            write(target, records)
        if read(target) != [{k: str(v) for k, v in r.items()} for r in records]:
            raise ValueError("changed table")
        print(label, len(records))


if __name__ == "__main__":
    main()

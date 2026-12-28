"""Replicate the revised rate-to-count rule at width 256 on three new training seeds."""

import argparse
import json
import statistics as st
from pathlib import Path

from scripts import split_ffn_matrix as f
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_response as response
from scripts.split_4096_report import DOCS, read, write

STUDY = "split-ffn-replication-20261226"
SEEDS = (846111, 846112, 846113)
D = 256
ETA = 0.008
MARGIN = 0.02


def schedule():
    x = response.predict(D, eta=ETA)
    result = []
    for s in SEEDS:
        result.append(f.row(D, s, "dense", 0, 0, 0))
        result.append(f.row(D, s, "revised", x["mult"], ETA, x["penalty"]))
    return result


def gaps(rows):
    audit.verify_pairs(rows, schedule())
    for dense, cst in zip(rows[::2], rows[1::2], strict=True):
        if not all(
            dense[k] == cst[k] for k in ("width", "seed", "ordinary", "order", "lr")
        ):
            raise ValueError("mismatched Dense pair")
        delta = {key: float(cst[key]) - float(dense[key]) for key in audit.HISTORY}
        yield {
            "seed": int(cst["seed"]),
            "job": cst["job"],
            "reference": dense["job"],
            **delta,
            "pass": int(max(delta[k] for k in audit.FINAL) <= MARGIN),
        }


def summaries(values):
    if tuple(v["seed"] for v in values) != SEEDS:
        raise ValueError("incomplete replication")
    for s in (None, *SEEDS):
        g = [v for v in values if v["seed"] != s]
        means = {k: st.mean(x[k] for x in g) for k in audit.HISTORY}
        yield {
            "omit": s,
            **means,
            "passes": sum(x["pass"] for x in g),
            "mean_pass": max(means[k] for k in audit.FINAL) <= MARGIN,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
    rows = read(a.out / f"{STUDY}-measures.csv")
    results = list(gaps(rows))
    dst = a.out / f"{STUDY}-gaps.csv"
    if not dst.exists():
        write(dst, results)
    if read(dst) != [{k: str(v) for k, v in r.items()} for r in results]:
        raise ValueError("incorrect stored gaps")
    for r in summaries(results):
        print(json.dumps(r))


if __name__ == "__main__":
    main()

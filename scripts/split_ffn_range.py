"""Compact-FFN response sweep, varying both product and target at fixed Atom count."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_budget as budget
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_transfer as theory
from scripts.split_4096_report import DOCS, read, write

STUDY = "split-ffn-range-20261226"
WIDTHS = budget.WIDTHS
FAMILIES = ("weak", "strong")
DENOMS = (1, 2, 4, 8)
STAGES = (("weak4", "strong4", "strong1"), ("weak2", "strong2"), ("weak8", "strong8"))


def setting(d, s, name):
    family, div = name[:-1], int(name[-1])
    if d not in WIDTHS or family not in FAMILIES or div not in DENOMS:
        raise ValueError("invalid response control")
    m = 4096 // d
    if family == "weak":
        eta, _ = theory.rates(d, m)
        k = theory.probe.product(d, m)
    else:
        refs = [
            x
            for x in audit.table(fits.rate.STUDY, "jacobian")
            if int(x["width"]) == d and int(x["atoms"]) == 4096
        ]
        if sorted(int(x["seed"]) for x in refs) != [846024, 846025, 846026]:
            raise ValueError("missing strong product controls")
        h = st.mean(float(x["response"]) for x in refs)
        eta = theory.TARGET / h
        k = 0.001 * 256 / d
    eta /= div
    return fits.row(d, s, name, m, eta, k / eta)


def cpu_plan():
    return [
        setting(d, s, family + str(div))
        for s in theory.probe.SEEDS
        for d in WIDTHS
        for family in ("strong", "weak")
        for div in reversed(DENOMS)
    ]


def cpu_measurements(path):
    import numpy as np
    import torch

    from scripts import run_split as core
    from scripts import split_ffn_transfer_step as finite
    from scripts import split_width as width

    torch.set_num_threads(1)
    if (
        fits.digest(path)
        != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
        or core.source()["torchcst"] != width.protocol()["source_hashes"]["runtime"]
    ):
        raise ValueError("wrong runtime or training data")
    train = torch.from_numpy(np.load(path, allow_pickle=False))
    for item in cpu_plan():
        yield finite.measure(item, core, train, "cpu")


def check_first(rows):
    orders = {}
    for row, item in zip(rows, cpu_plan(), strict=True):
        if (
            not all(str(v) == str(row[k]) for k, v in item.items())
            or not all(
                math.isfinite(float(row[k]))
                for k in (
                    "initial",
                    "change",
                    "next_gain",
                    "max_step_error",
                    "center_unchanged",
                )
            )
            or float(row["change"]) <= 0
            or orders.setdefault(item["seed"], row["order"]) != row["order"]
        ):
            raise ValueError("unmatched finite measurement")


def schedule(stages=3):
    if stages not in (1, 2, 3):
        raise ValueError("unplanned stage")
    rows = []
    for names in STAGES[:stages]:
        for j, seed in enumerate(fits.SEEDS):
            for d in WIDTHS[j:] + WIDTHS[:j]:
                rows.extend(setting(d, seed, rule) for rule in names[j:] + names[:j])
    return rows


def matched(rows, stages):
    audit.verify_pairs(rows, schedule(stages))
    refs = audit.table(budget.STUDY, "measures")
    audit.verify_pairs(refs, budget.schedule())
    primary = [x for x in refs if x["rule"] == "4096"]
    if len(primary) != 9:
        raise ValueError("missing forecast controls")
    out = {}
    for r in [*primary, *rows]:
        d, seed = int(r["width"]), int(r["seed"])
        name = "weak1" if r["rule"] == "4096" else r["rule"]
        key = d, seed, name
        item = setting(d, seed, name)
        base = out.get((d, seed, "weak1"), r)
        if (
            key in out
            or int(r["atoms"]) != 4096
            or not all(
                r[k] == base[k] for k in ("order", "ordinary", "ffn", "initial", "lr")
            )
            or float(r["eta"]) != item["eta"]
            or float(r["penalty"]) != item["penalty"]
        ):
            raise ValueError("unmatched initial state")
        out[key] = r
    return out


def contrasts(data):
    for d in WIDTHS:
        for s in fits.SEEDS:
            for div in DENOMS:
                if (d, s, "weak" + str(div)) not in data:
                    continue
                for fam in FAMILIES:
                    name = fam + str(div)
                    r = data[d, s, name]
                    ref = data[d, s, fam + "1"]
                    weak = data[d, s, "weak" + str(div)]
                    dense = audit.historical()[d, s]
                    yield {
                        "width": d,
                        "seed": s,
                        "rule": name,
                        "job": r["job"],
                        "reference": dense["job"],
                        **{
                            "vs_dense_" + k: float(r[k]) - float(dense[k])
                            for k in audit.FINAL
                        },
                        **{
                            "vs_full_" + k: float(r[k]) - float(ref[k])
                            for k in audit.FINAL
                        },
                        **{
                            "vs_weak_" + k: float(r[k]) - float(weak[k])
                            for k in audit.FINAL
                        },
                    }


def summary(data):
    pairs = list(contrasts(data))
    for d in WIDTHS:
        for family in FAMILIES:
            for div in DENOMS:
                name = family + str(div)
                g = [x for x in pairs if x["width"] == d and x["rule"] == name]
                if not g:
                    continue
                if [x["seed"] for x in g] != list(fits.SEEDS):
                    raise ValueError("unpaired comparison")
                means = {
                    k: st.mean(x[k] for x in g) for k in g[0] if k.startswith("vs_")
                }
                yield {
                    "width": d,
                    "rule": name,
                    **means,
                    "seeds": sum(
                        max(x["vs_dense_" + k] for k in audit.FINAL) <= budget.MARGIN
                        for x in g
                    ),
                    "pass": int(
                        max(means["vs_dense_" + k] for k in audit.FINAL)
                        <= budget.MARGIN
                    ),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--out", type=Path, default=DOCS)
    a = parser.parse_args()
    if a.cpu:
        with a.cpu.open("x", newline="") as f:
            for i, row in enumerate(cpu_measurements(a.train)):
                if not i:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
        check_first(read(a.cpu))
        return
    check_first(audit.table(STUDY, "first"))
    n = audit.spec(STUDY)["stages"]
    data = matched(read(a.out / f"{STUDY}-measures.csv"), n)
    path = a.out / f"{STUDY}-contrasts.csv"
    if not path.exists():
        write(path, list(contrasts(data)))
    if read(path) != [{k: str(v) for k, v in x.items()} for x in contrasts(data)]:
        raise ValueError("incorrect differences")
    for r in summary(data):
        print(json.dumps(r))


if __name__ == "__main__":
    main()

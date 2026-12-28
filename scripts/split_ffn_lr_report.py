"""Audit the FFN width study and report the predeclared paired CE contrasts."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_lr as trial
from scripts import split_width as width
from scripts.split_4096_report import DOCS, read, write
from scripts.split_ffn_count import sha
from scripts.split_ffn_lr_probe import SEEDS, cases, rules

NAME = trial.STUDY


def table(label):
    return read(DOCS / f"{NAME}-{label}.csv")


def merge_probes(directory):
    for tag, stem in (("probe", "probe"), ("jacobian", "jac")):
        rows = [r for s in SEEDS for r in read(directory / f"{stem}{s}.csv")]
        expected = [
            (s, d, a, rule)
            for s in SEEDS
            for d, a in cases()
            for rule in ([k for k, _, _ in rules(d)] if tag == "probe" else ["jac"])
        ]
        keys = [
            (int(r["seed"]), int(r["width"]), int(r["atoms"]), r.get("rule", "jac"))
            for r in rows
        ]
        if expected != keys:
            raise ValueError("incomplete CPU replay")
        yield tag, rows


def probe_summary(probes, jac):
    def key(r):
        return (int(r["width"]), int(r["atoms"]), int(r["seed"]))

    j = {key(r): r for r in jac}
    p = {(*key(r), r["rule"]): r for r in probes}
    if len(j) != len(jac) or len(p) != len(probes):
        raise ValueError("duplicate measurement")

    def avg(k, g):
        return st.mean(float(x[k]) for x in g)

    for d, a in cases():
        base = [p[d, a, s, "base"] for s in SEEDS]
        adjusted = [p[d, a, s, "paired"] for s in SEEDS] if d != 256 else base
        controls = [p[d, a, s, "eta_only"] for s in SEEDS] if d != 256 else base
        products = [j[d, a, s] for s in SEEDS]
        for b, v, c, u in zip(base, adjusted, controls, products, strict=True):
            if (
                len({r["order"] for r in (b, v, c, u)}) != 1
                or len({r["next_before"] for r in (b, v, c)}) != 1
            ):
                raise ValueError("unpaired probe")
        yield {
            "width": d,
            "atoms": a,
            "C": avg("C", products),
            "base": avg("change", base),
            "paired": avg("change", adjusted),
            "lr_only": avg("change", controls),
            "gain_base": avg("next_gain", base),
            "gain_paired": avg("next_gain", adjusted),
            "gain_lr_only": avg("next_gain", controls),
            "jvp_relative_error": st.mean(
                abs(float(v["change"]) - float(u["paired"])) / float(v["change"])
                for u, v in zip(products, adjusted, strict=True)
            ),
        }


def prior():
    rows = []
    for suffix, arm in (("reference", "dense"), ("measures", "ffn")):
        rows.extend(
            r
            for r in read(DOCS / f"split-4096-20261226-{suffix}.csv")
            if int(r["seed"]) == trial.SEED and r["arm"] == arm
        )
    return {(int(r["width"]), r["arm"]): r for r in rows}


def audit(folder, i, case):
    d, rule = case["width"], case["rule"]
    lr, k, penalty = trial.rates(d, rule)
    base = prior()[d, "ffn"]
    path = folder / f"{i:03d}"
    r, h, t, c, b = [
        json.loads((path / (tag + ".json")).read_text())
        for tag in ("result", "history", "tail", "checked", "start")
    ]
    hashes = width.protocol()["source_hashes"]
    cfg = {
        "width": d,
        "arm": "ffn",
        "seed": trial.SEED,
        "mult": 4096 // d,
        "lr": lr,
        "penalty": penalty,
        "atom_scale": k,
        "rule": rule,
        "layers": 3,
        "heads": d // 32,
        "expand": 4,
        "batch": 24,
        "transport_first": True,
        "transport_second": False,
        "steps": 7680,
        "phase": "scale",
        "task": "wiki",
    }
    if not (
        r["config"] == cfg == t["config"]
        and all(r[key] == x for key, x in b.items())
        and r["source"]
        == t["source"]
        == {
            "runner": hashes["explicit"],
            "torchcst": hashes["runtime"],
            "protocol": hashes["original"],
        }
        and r["data"]
        == json.loads((width.REPO / width.ORIGINAL).read_text())["protocol"]["sha256"]
        and r["device"] == "NVIDIA RTX 6000 Ada Generation"
        and r["capability"] == [8, 9]
        and r["torch"] == "2.9.1+cu128"
        and r["warmup"] == 10
        and r["order"] == t["order"] == base["order"] == prior()[d, "dense"]["order"]
        and r["params"] == int(base["params"])
        and r["atom_params"] == 122880
        and r["sites"]
        == {f"blocks.{i}.{role}": 4096 for i in range(3) for role in ("up", "down")}
        and c["rates"] == [lr, lr * k]
        and c["penalty"] == penalty
        and c["steps"] == 7680
        and len(bytes.fromhex(c["checkpoint"])) == 32
    ):
        raise ValueError("source, layout or optimizer mismatch")
    v = r["final"]["val_ce"]
    y = t["tail"]
    if not (
        [z["step"] for z in h] == [1920, 3840, 5760, 7680]
        and h[-1] == r["final"]
        and all(z["targets"] == 131072 and math.isfinite(z["val_ce"]) for z in h)
        and abs(t["prefix"]["val_ce"] - v) <= 1e-5
        and abs(c["restored"] - v) <= 1e-5
        and math.isfinite(c["reset"] + c["removed"])
        and t["tail_sha256"] == width.protocol()["supplement"]["tail_npy_sha256"]
        and y["targets"] == 1015808
        and len(y["block_ce"]) == 124
        and abs(st.mean(y["block_ce"]) - y["val_ce"]) < 1e-10
    ):
        raise ValueError("training or replay mismatch")
    return {
        "width": d,
        "rule": rule,
        "job": f"flr26-{i:03d}",
        "seed": trial.SEED,
        "order": r["order"],
        "lr": lr,
        "atom_lr": lr * k,
        "penalty": penalty,
        "initial": r["initial"]["val_ce"],
        **{f"ce{z['step']}": z["val_ce"] for z in h[:-1]},
        "prefix": v,
        "tail": y["val_ce"],
        "reset_gap": c["reset"] - v,
        "removed_gap": c["removed"] - v,
        "ms": r["ms_per_step"],
        "setup_s": r["setup_s"],
        "allocated_mib": r["peak_allocated"] / 2**20,
        "reserved_mib": r["peak_reserved"] / 2**20,
        "checkpoint_sha256": c["checkpoint"],
        **{
            s + "_sha256": sha(path / (s + ".json"))
            for s in ("result", "history", "tail", "checked")
        },
    }


def contrasts(rows):
    anchors = prior()
    for d in (512, 1024):
        group = {r["rule"]: r for r in rows if int(r["width"]) == d}
        if group["paired"]["initial"] != group["eta_only"]["initial"]:
            raise ValueError("unequal initialization")
        for label, reference in (
            ("base", anchors[d, "ffn"]),
            ("eta_only", group["eta_only"]),
            ("dense", anchors[d, "dense"]),
        ):
            test = group["paired"]
            if any(
                test["order"] != r["order"] or int(r["seed"]) != trial.SEED
                for r in (test, reference)
            ):
                raise ValueError("unmatched training")
            x, y = [float(test[k]) - float(reference[k]) for k in ("prefix", "tail")]
            yield {
                "width": d,
                "reference": label,
                "prefix": x,
                "tail": y,
                "pass": max(x, y) <= 0.02 if label == "dense" else max(x, y) < 0,
            }


def tail_differences(folder, rows):
    """Describe paired minus rate-only CE on the same validation blocks."""
    data = {}
    for i, row in enumerate(rows):
        path = folder / f"{i:03d}" / "tail.json"
        if sha(path) != row["tail_sha256"]:
            raise ValueError("mismatched tail file")
        data[int(row["width"]), row["rule"]] = json.loads(path.read_text())["tail"][
            "block_ce"
        ]
    for d in (512, 1024):
        delta = [
            a - b for a, b in zip(data[d, "paired"], data[d, "eta_only"], strict=True)
        ]
        yield {
            "width": d,
            "blocks": len(delta),
            "paired_lower": sum(x < 0 for x in delta),
            "paired_minus_rate_only_median": st.median(delta),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args()
    if args.cpu:
        for tag, data in merge_probes(args.cpu):
            write(args.out / f"{NAME}-{tag}.csv", data)
    if args.runs:
        measurements = [
            audit(args.runs, i, case) for i, case in enumerate(trial.schedule())
        ]
        for contrast in tail_differences(args.runs, measurements):
            print(json.dumps(contrast))
        write(args.out / f"{NAME}-measures.csv", measurements)
    if not args.cpu and not args.runs:
        for row in [
            *probe_summary(table("probe"), table("jacobian")),
            *contrasts(table("measures")),
        ]:
            print(json.dumps(row))


if __name__ == "__main__":
    main()

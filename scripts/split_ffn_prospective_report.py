"""Score prospective rate-to-count forecasts including exact ties and rounding effects."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_prospective as p
from scripts.split_4096_report import DOCS, read, write
from scripts.split_ffn_matrix import digest
from scripts.split_ffn_matrix_report import spec


def raw(folder):
    z = spec(p.STUDY)
    source = z["original"]
    if json.loads((folder / "verified.json").read_text()) != {
        "source": {
            "runner": source["explicit"],
            "torchcst": source["runtime"],
            "protocol": source["original"],
        },
        "train": z["train_sha256"],
        "torch": "2.9.1+cu128",
        "cuda": "12.8",
        "device": "NVIDIA RTX 6000 Ada Generation",
    }:
        raise ValueError("wrong source or hardware")
    if p.schedule() != z["plan"] or list(p.pairs()) != z["pairs"]:
        raise ValueError("changed registration")
    for i, item in enumerate(p.schedule()):
        path = folder / f"{i:03d}.json"
        x = json.loads(path.read_text())
        if (
            any(x[k] != v for k, v in item.items())
            or min(x["initial"], x["change"], x["diagnostic_seconds"]) <= 0
            or not x["peak_reserved"] >= x["peak_allocated"] > 0
            or not all(
                math.isfinite(x[k])
                for k in (
                    "initial",
                    "change",
                    "next_before",
                    "next_gain",
                    "max_step_error",
                    "diagnostic_seconds",
                )
            )
        ):
            raise ValueError("unmatched finite step")
        yield {
            "job": f"pv26-{i:03d}",
            **x,
            "atoms": x["width"] * x["mult"],
            "sha256": digest(path),
        }


def score(rows):
    controls, observed, orders = {}, {}, {}
    for x, expected in zip(rows, p.schedule(), strict=True):
        if any(str(x[k]) != str(v) for k, v in expected.items()):
            raise ValueError("changed order or setting")
        d, s, eta = expected["width"], expected["seed"], expected["eta"]
        if orders.setdefault(s, x["order"]) != x["order"] or not float(x["change"]) > 0:
            raise ValueError("invalid order or response")
        if int(x["atoms"]) != d * expected["mult"]:
            raise ValueError("wrong count")
        if expected["rule"] == "dense":
            controls[d, s] = x
            continue
        if not 0 <= float(x["center_unchanged"]) <= 1:
            raise ValueError("invalid coordinate fraction")
        for key in ("old", "new"):
            if expected["rule"] in ("both", key):
                observed[d, s, eta, key] = x
    for item in p.pairs():
        if not item["retain"]:
            continue
        d, eta = item["width"], item["eta"]
        small = max(item["old_m"], item["new_m"]) <= 140
        if not small and min(item["old_m"], item["new_m"]) <= 140:
            raise ValueError("ambiguous subgroup")
        for s in p.SEEDS:
            ref = controls[d, s]
            result = {
                **item,
                "seed": s,
                "range": "small" if small else "large",
                "reference": ref["job"],
                "order": ref["order"],
            }
            for k, rule in zip(("old", "new"), p.choices(d, eta), strict=True):
                r = observed[d, s, eta, k]
                if (
                    int(r["mult"]) != rule["mult"]
                    or float(r["penalty"]) != rule["penalty"]
                ):
                    raise ValueError("wrong count or penalty")
                value = float(r["change"])
                result.update(
                    {
                        k + "_job": r["job"],
                        k + "_change": value,
                        k + "_error": abs(value / p.TARGET - 1),
                        k + "_rounding": abs(rule["predicted"] / p.TARGET - 1),
                        k + "_dense": abs(value / float(ref["change"]) - 1),
                        k + "_gain": float(r["next_gain"]),
                    }
                )
            if (result["old_job"] == result["new_job"]) != bool(item["same"]):
                raise ValueError("wrong reuse")
            result["difference"] = result["new_error"] - result["old_error"]
            yield result


def summary(rows):
    for label in ("all", "large", "small", *p.RATES):
        g = [x for x in rows if label in ("all", x["range"], float(x["eta"]))]
        if not g:
            raise ValueError("empty group")
        entry = {
            "group": label,
            "n": len(g),
            "wins": sum(float(y["difference"]) < 0 for y in g),
            "ties": sum(float(y["difference"]) == 0 for y in g),
        }
        for k in ("old", "new"):
            for q in ("error", "dense", "rounding", "gain"):
                name = k + "_" + q
                entry[name] = st.mean(float(x[name]) for x in g)
            errors = [float(x[k + "_error"]) for x in g]
            entry[k + "_max"] = max(errors)
            entry[k + "_5"] = sum(u <= 0.05 for u in errors)
        yield entry


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--runs", type=Path)
    a = cli.parse_args()
    left = a.out / f"{p.STUDY}-finite.csv"
    right = a.out / f"{p.STUDY}-pairs.csv"
    if a.runs:
        rows = list(raw(a.runs))
        paired = list(score(rows))
        write(left, rows)
        write(right, paired)
    pairs = list(score(read(left)))
    if read(right) != [{k: str(v) for k, v in x.items()} for x in pairs]:
        raise ValueError("wrong recorded results")
    for entry in summary(pairs):
        print(json.dumps(entry))


if __name__ == "__main__":
    main()

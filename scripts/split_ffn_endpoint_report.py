"""Audit endpoint interventions and early replays against the complete budget panel."""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_budget as budget
from scripts import split_ffn_endpoint as ep
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts.split_4096_report import DOCS, read, write

PROBES = (1, 2, 3, 4, 8, 16, 32, 64)
BASE = ("relative_W",)
CST = (
    "diag_ratio",
    "relative_diag",
    "centroid_stay",
    "amplitude_rms",
    "center_rms",
    "p_old_now",
    "penalty_mean",
    "proposal_err",
    "largest",
)
EARLY = ("step", "loss", "branch", "after", "change", "next_ce")
LATE = (
    "at",
    "offset",
    "next_offset",
    "train_ce",
    "next_ce",
    "next_gain",
    "rms",
    "change",
    "next_rms",
    "next_change",
)


def fields(early):
    return BASE + (EARLY if early else LATE), CST + (
        ("reconstructed", "current") if early else ("amplitude_initial",)
    )


def check_measurement(r, is_cst, early):
    base, extra = fields(early)
    keys = base + (extra if is_cst else ())
    if set(r) != set(keys) or not all(math.isfinite(r[k]) for k in keys):
        raise ValueError("invalid fields or nonfinite measurement")
    if min(r["change"], r["relative_W"], r["next_ce"]) <= 0:
        raise ValueError("invalid update")
    if is_cst:
        if not (
            0 <= r["centroid_stay"] <= 1
            and 0 <= r["penalty_mean"] <= 1
            and r["p_old_now"] > 0
            and r["proposal_err"] >= 0
            and r["relative_diag"] > 0
            and math.isclose(
                r["diag_ratio"] * r["relative_diag"], r["relative_W"], rel_tol=2e-6
            )
        ):
            raise ValueError("invalid CST diagnostics")
        if (r["step"] == 1 if early else r["at"] == 0) and r["p_old_now"] != 1:
            raise ValueError("first denominator is not the current one")
        if early and r["step"] == 1 and abs(r["current"] - r["reconstructed"]) > 1e-6:
            raise ValueError("inconsistent first-step interventions")
    return {k: r.get(k, "") for k in base + extra}


def plan_records():
    records = audit.table(budget.STUDY, "measures")
    audit.verify_pairs(records, budget.schedule())
    protocol = audit.spec(ep.STUDY)
    if len(records) != 45 or protocol["record_steps"] != list(PROBES):
        raise ValueError("incomplete panel")
    for i, (r, x, t) in enumerate(
        zip(records, budget.schedule(), protocol["plan"], strict=True)
    ):
        if (
            t
            != {
                "seed": x["seed"],
                "folder": f"{i:03d}",
                "checkpoint": r["checkpoint_sha256"],
            }
            or r["job"] != f"fb26-{i:03d}"
        ):
            raise ValueError("checkpoint or schedule mismatch")
        yield i, r, x


def verify_gpu(folder):
    p = audit.spec(ep.STUDY)
    raw = json.loads((folder / "verified.json").read_text())
    orig = p["original"]
    if raw != {
        "source": {
            "runner": orig["explicit"],
            "torchcst": orig["runtime"],
            "protocol": orig["original"],
        },
        "train": p["train_sha256"],
        "torch": "2.9.1+cu128",
        "cuda": "12.8",
        "device": "NVIDIA RTX 6000 Ada Generation",
    }:
        raise ValueError("device, data or source mismatch")
    interventions = []
    traces = []
    for i, r, x in plan_records():
        path = folder / f"{i:03d}.json"
        result = json.loads(path.read_text())
        cfg = result["config"]
        is_cst = bool(x["mult"])
        if not (
            result["checkpoint"] == r["checkpoint_sha256"]
            and result["order"] == r["order"]
            and cfg["lr"] == float(r["lr"])
            and cfg["atom_scale"] == x["eta"] / cfg["lr"]
            and cfg["steps"] == 7680
            and cfg["layers"] == 3
            and cfg["batch"] == 24
            and cfg["arm"] == ("ffn" if is_cst else "dense")
            and cfg["transport_first"]
            and not cfg["transport_second"]
            and all(
                cfg[k] == x[k] for k in ("width", "rule", "mult", "seed", "penalty")
            )
            and 0 < result["peak_allocated"] <= result["peak_reserved"]
            and 0 < result["diagnostic_seconds"] < math.inf
        ):
            raise ValueError("diagnostic source mismatch")
        info = {
            "source": r["job"],
            "width": x["width"],
            "rule": x["rule"],
            "seed": x["seed"],
            "atoms": int(r["atoms"]),
        }
        record = {
            "sha256": fits.digest(path),
            **{
                key: result[key]
                for key in ("peak_allocated", "peak_reserved", "diagnostic_seconds")
            },
        }
        for j, v in enumerate(result["measurements"]):
            interventions.append(
                {**info, "pair": j % 3, **check_measurement(v, is_cst, False), **record}
            )
        for v in result["trace"]:
            traces.append({**info, **check_measurement(v, is_cst, True), **record})
    return interventions, traces


def verify_tables(endpoints, traces):
    paired_offsets = {}
    for rows, early in ((endpoints, False), (traces, True)):
        if len(rows) != 45 * (len(PROBES) if early else 6):
            raise ValueError("row count")
        for _i, r, x in plan_records():
            g = [z for z in rows if z["source"] == r["job"]]
            if early:
                if [int(k["step"]) for k in g] != list(PROBES):
                    raise ValueError("missing replay steps")
            else:
                pairs = [(int(z["offset"]), int(z["next_offset"])) for z in g]
                offsets = [i for a in pairs[:3] for i in a]
                if not (
                    [(int(k["at"]), int(k["pair"])) for k in g]
                    == [(s, i) for s in (0, 7680) for i in range(3)]
                    and pairs[3:] == pairs[:3]
                    and sorted(set(offsets)) == offsets
                    and len(set(offsets)) == 6
                    and paired_offsets.setdefault(x["seed"], pairs) == pairs
                ):
                    raise ValueError("unpaired training batches")
            for z in g:
                if not (
                    int(z["atoms"]) == int(r["atoms"])
                    and z["rule"] == x["rule"]
                    and int(z["width"]) == x["width"]
                    and int(z["seed"]) == x["seed"]
                    and len(bytes.fromhex(z["sha256"])) == 32
                ):
                    raise ValueError("changed metadata")
                base, extra = fields(early)
                check_measurement(
                    {k: float(z[k]) for k in base + extra if z[k] != ""},
                    bool(x["mult"]),
                    early,
                )
    if {z["source"]: z["sha256"] for z in traces} != {
        z["source"]: z["sha256"] for z in endpoints
    }:
        raise ValueError("source mismatch")


def mean(rows, k):
    return st.mean(float(x[k]) for x in rows)


def summarize(rows):
    for d in budget.WIDTHS:
        for at in (0, 7680):
            panel = [x for x in rows if int(x["width"]) == d and int(x["at"]) == at]
            for rule in ("dense", *budget.LABELS):
                g = [x for x in panel if x["rule"] == rule]
                ratios = []
                for seed in fits.SEEDS:
                    a, b = (
                        [x for x in panel if int(x["seed"]) == seed and x["rule"] == k]
                        for k in (rule, "dense")
                    )
                    if len(a) != 3 or len(b) != 3:
                        raise ValueError("incomplete pair")
                    ratios.append(mean(a, "change") / mean(b, "change"))
                yield {
                    "width": d,
                    "at": at,
                    "rule": rule,
                    **{
                        k: mean(g, k)
                        for k in (
                            "rms",
                            "change",
                            "next_change",
                            "next_gain",
                            "relative_W",
                        )
                    },
                    "relative_to_branch": mean(g, "change") / mean(g, "rms"),
                    "relative_to_dense": st.mean(ratios),
                    "min_ratio": min(ratios),
                    "max_ratio": max(ratios),
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, default=DOCS)
    args = p.parse_args()
    dst = [args.out / f"{ep.STUDY}-{k}.csv" for k in ("pairs", "trace")]
    if args.runs:
        records = verify_gpu(args.runs)
        verify_tables(*records)
        for path, rows in zip(dst, records, strict=True):
            write(path, rows)
    pairs, trace = map(read, dst)
    verify_tables(pairs, trace)
    for x in summarize(pairs):
        print(json.dumps(x))
    print(
        "Largest normalized reconstruction residual",
        max(float(z["proposal_err"]) for z in pairs + trace if z["proposal_err"]),
    )
    print(
        "Largest CE reconstruction residual",
        max(
            abs(float(z["reconstructed"]) - float(z["next_ce"]))
            for z in trace
            if z["reconstructed"]
        ),
    )


if __name__ == "__main__":
    main()

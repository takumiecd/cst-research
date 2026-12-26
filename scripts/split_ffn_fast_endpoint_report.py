"""Audit fg26 checkpoints, matched FFN probes, and their separate early trajectories."""

import argparse
import json
import math
import re
from pathlib import Path

from scripts import split_ffn_budget as budget
from scripts import split_ffn_endpoint_report as prior
from scripts import split_ffn_fast_endpoint as ef
from scripts import split_ffn_matrix_report as audit
from scripts.split_4096_report import DOCS, read, write

RESOURCES = ("peak_allocated", "peak_reserved", "diagnostic_seconds")
EXTRA = ("sha256", *RESOURCES)


def build_plan(rows):
    """Attach each observed checkpoint to its registered training configuration."""
    items = budget.schedule()
    audit.verify_pairs(rows, items)
    plan = []
    for i, (r, x) in enumerate(zip(rows, items, strict=True)):
        if int(r["atoms"]) != x["mult"] * x["width"]:
            raise ValueError("incorrect Atom count")
        plan.append(
            {
                "source": r["job"],
                "folder": f"{i:03d}",
                "fit": x,
                "checkpoint": r["checkpoint_sha256"],
                **{k: r[k] for k in ef.HASHES if k != "checkpoint"},
            }
        )
    ef.check_plan(plan)
    return plan


def registered():
    spec = ef.registered()
    for group in ("historical", "analysis_hashes"):
        for name, expected in spec[group].items():
            if ef.fits.digest(ef.width.REPO / name) != expected:
                raise ValueError("reference drift: " + name)
    rows = audit.table(ef.fast.STUDY, "measures")
    if spec["plan"] != build_plan(rows):
        raise ValueError("registered checkpoints differ from fg26")
    return spec


def config(x):
    """Full decoder configuration, independently of PyTorch and the staged runner."""
    d = x["width"]
    lr = 0.001 * 256 / d
    return {
        "phase": "scale",
        "task": "wiki",
        "seed": x["seed"],
        "width": d,
        "heads": d // 32,
        "layers": 3,
        "expand": 4,
        "arm": "ffn" if x["mult"] else "dense",
        "mult": x["mult"],
        "steps": ef.STEPS,
        "batch": 24,
        "lr": lr,
        "penalty": x["penalty"],
        "transport_first": True,
        "transport_second": False,
        "atom_scale": x["eta"] / lr,
        "rule": x["rule"],
    }


def identity(row):
    x = row["fit"]
    return {
        "source": row["source"],
        "checkpoint": row["checkpoint"],
        "order": row["order"],
        **{k: x[k] for k in ("width", "rule", "seed")},
        "atoms": x["width"] * x["mult"],
    }


def check_values(r, cst, early):
    if any(type(v) not in (int, float) for v in r.values()):
        raise ValueError("invalid numeric field")
    point = prior.check_measurement(r, cst, early)
    positive = (
        ("branch", "after", "loss")
        if early
        else ("rms", "next_rms", "next_change", "train_ce")
    )
    if min(r[k] for k in positive) <= 0:
        raise ValueError("invalid activation, loss or displacement")
    return point


def verify_tables(spec, pairs, traces):
    """Validate each serialized row including source identity, batch pairing and shifts."""
    ef.check_plan(spec["plan"])
    if len(pairs) != 270 or len(traces) != 360:
        raise ValueError("incomplete diagnostic panel")
    files = set()
    for i, rec in enumerate(spec["plan"]):
        info = identity(rec)
        offsets = spec["offsets"][str(info["seed"])]
        if (
            len(offsets) != 6
            or offsets != sorted(set(offsets))
            or any(type(j) is not int or j not in range(100) for j in offsets)
        ):
            raise ValueError("invalid registered offsets")
        values = {k: str(pairs[6 * i][k]) for k in EXTRA}
        if not (
            re.fullmatch("[0-9a-f]{64}", values["sha256"])
            and 0 < int(values["peak_allocated"]) <= int(values["peak_reserved"])
            and 0 < float(values["diagnostic_seconds"]) < math.inf
        ):
            raise ValueError("bad file or resource metadata")
        files.add(values["sha256"])
        for early, rows, length in ((False, pairs, 6), (True, traces, 8)):
            fields = sum(prior.fields(early), ())
            for j, row in enumerate(rows[i * length : (i + 1) * length]):
                expected = dict(info, **values)
                if early:
                    expected.update(step=ef.PROBES[j])
                else:
                    k = j % 3
                    expected.update(
                        pair=k,
                        at=ef.STEPS if j >= 3 else 0,
                        offset=offsets[2 * k],
                        next_offset=offsets[2 * k + 1],
                    )
                if set(row) != set(expected).union(fields) or any(
                    str(row.get(key)) != str(v) for key, v in expected.items()
                ):
                    raise ValueError("unpaired, reordered, or inconsistent row")
                check_values(
                    {k: float(row[k]) for k in fields if row[k] != ""},
                    bool(info["atoms"]),
                    early,
                )
    if len(files) != 45:
        raise ValueError("repeated diagnostic source")


def verify_gpu(folder, spec):
    wanted = {"verified.json", *(r["folder"] + ".json" for r in spec["plan"])}
    if {p.name for p in folder.iterdir()} != wanted or json.loads(
        (folder / "verified.json").read_text()
    ) != ef.RUNTIME:
        raise ValueError("unexpected files or runtime")
    pairs, traces = [], []
    for rec in spec["plan"]:
        path = folder / (rec["folder"] + ".json")
        raw = json.loads(path.read_text())
        if (
            set(raw) != {"input", "config", "measurements", "trace", *RESOURCES}
            or raw["input"] != rec
            or raw["config"] != config(rec["fit"])
            or len(raw["measurements"]) != 6
            or len(raw["trace"]) != 8
        ):
            raise ValueError("mismatched diagnostic input or incomplete result")
        info = {
            **identity(rec),
            "sha256": ef.fits.digest(path),
            **{k: raw[k] for k in RESOURCES},
        }
        cst = bool(info["atoms"])
        for j, row in enumerate(raw["measurements"]):
            pairs.append({**info, "pair": j % 3, **check_values(row, cst, False)})
        for row in raw["trace"]:
            traces.append({**info, **check_values(row, cst, True)})
    verify_tables(spec, pairs, traces)
    return pairs, traces


def report(spec, folder, dest):
    paths = {t: dest / f"{ef.STUDY}-{t}.csv" for t in ("pairs", "trace", "summary")}
    if folder is None:
        pairs, traces = read(paths["pairs"]), read(paths["trace"])
        verify_tables(spec, pairs, traces)
    else:
        pairs, traces = verify_gpu(folder, spec)
    summary = list(prior.summarize(pairs))
    if folder is not None:
        dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs", pairs), ("trace", traces), ("summary", summary)):
        path = paths[name]
        if folder is not None and not path.exists():
            write(path, rows)
        if read(path) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError("changed " + name + " table")
    for row in summary:
        print(json.dumps(row, allow_nan=False))
    print(
        "Largest normalized reconstruction residual",
        max(
            float(z["proposal_err"]) for z in pairs + traces if z["proposal_err"] != ""
        ),
    )
    print(
        "Largest CE reconstruction residual",
        max(
            abs(float(z["reconstructed"]) - float(z["next_ce"]))
            for z in traces
            if z["reconstructed"] != ""
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args()
    report(registered(), args.runs, args.out)


if __name__ == "__main__":
    main()

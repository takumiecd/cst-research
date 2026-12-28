"""Rebuild forecast errors and fixed-rate validation checks without training."""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from scripts import split_ffn_count as count
from scripts import split_ffn_fixed as fixed
from scripts import split_ffn_prediction as p
from scripts import split_width as width


def reference():
    rows = p.history("112d", "gradients")

    def role(key):
        return st.median(float(r["r50"]) for r in rows if r["role"] == key)

    return {"qk": min(role("q"), role("k")), "v": role("v")}


def screen(d, eta, lam, roles, grad, mults):
    """Counts for the median center condition only. No coverage floor."""
    values = {}
    for role, m in zip(roles, mults, strict=True):
        # Square attention and FFN contraction each have D outputs.
        magnitude = math.sqrt((4 if role == "up" else 1) / (3 * m))
        values[role + "_retained"] = p.retain(magnitude, grad[role], eta * lam)
    for label, r in reference().items():
        limits = [p.ceiling(grad[role], eta * lam, r) for role in roles]
        need = [
            math.ceil((4 if role == "up" else 1) * d / (3 * a * a))
            for role, a in zip(roles, limits, strict=True)
        ]
        for role, n in zip(roles, need, strict=True):
            values[label + "_" + role] = n
        values[label + "_pass"] = int(
            all(m * d >= n for m, n in zip(mults, need, strict=True))
        )
    return values


def fixed_grid(observed):
    calibration = {(int(x["width"]), x["role"]): float(x["u50"]) for x in observed}
    rates = {(d, a): eta for d, a, eta in fixed.schedule()}
    groups = {"qk": ("q", "k"), "vo": ("v", "o"), "ffn": ("up", "down")}
    for row in p.read(p.DOCS / "split-width-ada-20261226-grid.csv"):
        d, m, arm = int(row["width"]), int(row["mult"]), row["arm"]
        roles = groups[arm]
        eta = rates[d, arm]
        u = {r: calibration[d, r] for r in roles}
        z = screen(d, eta, 1.0, roles, u, (m, m))
        out = {
            "width": d,
            "arm": arm,
            "mult": m,
            "eta": eta,
            "penalty": 1.0,
            "seed": int(row["seed"]),
        }
        out["min_retained"] = min(z[r + "_retained"] for r in roles)
        for label in reference():
            out[label + "_min_atoms"] = max(z[label + "_" + r] for r in roles)
            out[label + "_pass"] = z[label + "_pass"]
        out["delta_prefix"] = float(row["delta_ce"])
        out["delta_tail"] = float(row["tail_delta_ce"])
        out["within"] = int(max(out["delta_prefix"], out["delta_tail"]) <= 0.02)
        yield out


def avg(rows, k):
    return st.mean(float(r[k]) for r in rows)


def quality():
    """One row per distinct balanced D=256 training condition."""
    counts = p.history("count")
    dense = {r["seed"]: r for r in counts if r["setting"] == "dense"}
    groups = defaultdict(list)
    for r in p.history("lambda"):
        if r["method"] == "stock":
            groups[7, 7, float(r["atom_lr"]), float(r["movement_penalty"])].append(r)
    for r in counts + p.history("112d"):
        m = int(r["mult"])
        if m <= 7:
            continue
        groups[m, m, float(r["atom_lr"]), float(r["movement_penalty"])].append(r)
    for r in p.history("fan7"):
        groups[int(r["up"]) / 256, int(r["down"]) / 256, 0.016, 1 / 64].append(r)
    u, _ = p.small_gradients()
    for (up, down, eta, lam), rows in sorted(groups.items()):
        if len(rows) != 3 or {r["seed"] for r in rows} != set(dense):
            raise ValueError("unpaired quality panel")
        z = screen(
            256,
            eta,
            lam,
            ("up", "down"),
            {r: u[r, 50] for r in ("up", "down")},
            (up, down),
        )
        gaps = {k: avg(rows, k) - avg(dense.values(), k) for k in ("prefix", "tail")}
        yield {
            "up": up,
            "down": down,
            "eta": eta,
            "penalty": lam,
            "product": eta * lam,
            **z,
            "delta_prefix": gaps["prefix"],
            "delta_tail": gaps["tail"],
            "within": int(max(gaps.values()) <= 0.02),
        }


def key(r):
    return int(r["mult"]), float(r["eta"]), float(r["penalty"])


def error_row(panel, f, obs):
    y = st.mean(obs)
    return {
        "panel": panel,
        **{
            k: f[k]
            for k in ("mult", "eta", "penalty", "predicted", "sqrt_only", "linear_only")
        },
        "observed": y,
        "min": min(obs),
        "max": max(obs),
        **{
            k + "_ape": abs(float(f[k]) / y - 1)
            for k in ("predicted", "sqrt_only", "linear_only")
        },
    }


def compare(plans, measurements):
    rms = []
    retention = []

    def add(panel, f, rows):
        for role in ("up", "down"):
            for q in (10, 50):
                col = f"{role}_r{q}"
                observed = st.median(float(r[col]) for r in rows)
                expected = float(f[col])
                retention.append(
                    {
                        "panel": panel,
                        "mult": f["mult"],
                        "eta": f["eta"],
                        "penalty": f["penalty"],
                        "role": role,
                        "percentile": q,
                        "predicted": expected,
                        "observed": observed,
                        "error": expected - observed,
                    }
                )

    for f in plans:
        group = [r for r in measurements if key(r) == key(f)]
        if len(group) != 3 or {int(r["seed"]) for r in group} != set(p.SEEDS):
            raise ValueError("incomplete CPU condition")
        panel = "fixed" if float(f["penalty"]) == 1 else "earlier"
        rms.append(error_row(panel, f, [float(r["change"]) for r in group]))
        add(panel, f, group)
    cal, grad = p.calibration(), p.small_gradients()
    hist = defaultdict(list)
    for row in p.history("count"):
        m = int(row["mult"])
        if m <= 7 or (m == 28 and row["setting"] == "fixed"):
            continue
        hist[m, float(row["atom_lr"]), float(row["movement_penalty"])].append(
            float(row["first_change"])
        )
    for row in p.history("112d", "first"):
        eta, lam = {
            "fixed": (0.016, 1 / 64),
            "half": (0.008, 1 / 64),
            "iso": (0.008, 1 / 32),
        }[row["setting"]]
        hist[112, eta, lam].append(float(row["first_change"]))
    for (m, eta, lam), values in sorted(hist.items()):
        if len(values) != 3:
            raise ValueError("expected three seeds")
        rms.append(error_row("history", p.predict(m, eta, lam, cal, grad), values))
    prev = p.history("112d", "gradients")
    for m in (14, 28, 56, 112):
        f = p.predict(m, 0.016, 1 / 64, cal, grad)
        group = [r for r in prev if int(r["mult"]) == m and r["arm"] == "ffn"]
        by_seed = defaultdict(dict)
        for r in group:
            for k in ("r10", "r50"):
                by_seed[r["seed"]][r["role"] + "_" + k] = r[k]
        add("history", f, list(by_seed.values()))
    return rms, retention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(
        (width.REPO / width.REGISTRY / (p.STUDY + ".json")).read_text()
    )["protocol"]
    for path, sha in protocol["inputs"].items():
        if count.sha(width.REPO / path) != sha:
            raise ValueError(path)

    def read(tag):
        return p.read(p.DOCS / f"{p.STUDY}-{tag}.csv")

    rms, ret = compare(read("fixed-plan") + read("plan"), read("fixed") + read("cpu"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("rms", rms),
        ("retention", ret),
        ("quality", list(quality())),
        ("grid", list(fixed_grid(read("widths")))),
    ]:
        p.save(args.out / f"{p.STUDY}-{name}.csv", rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()

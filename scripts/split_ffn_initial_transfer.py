"""Replay the first training batch and compare initial center updates by role."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import run_split as core
from scripts import split_ffn_count as count
from scripts import split_ffn_count_probe as probe

EPS = 1e-8


def equivalent(u, strength, retention):
    """Largest amplitude retaining the requested fraction at fixed |g|/a."""
    if not (0 < retention < 1 and strength > 0 and u >= 0):
        raise ValueError("invalid first-step target")
    t = strength * retention / (1 - retention)
    return (u + math.sqrt(u * u + 4 * t * EPS)) / (2 * t)


def observe(cfg, train):
    batch, order = probe.training_batches(cfg, train)
    model, sites = core.build(cfg, "cpu")
    x, y = batch(0)
    F.cross_entropy(model(x).view(-1, 256), y.flatten()).backward()
    strength = cfg["lr"] * cfg.get("atom_scale", 1) * cfg["penalty"]
    for role in sorted({n.split(".")[-1] for n in sites}):
        tables = [
            model.get_submodule(n).atoms.p for n in sites if n.endswith("." + role)
        ]
        p = torch.cat([t.detach() for t in tables])
        a = float(p[0, 0].abs())
        if (
            len(tables) != 3
            or (p[:, 0].abs() != a).any()
            or p[:, [2, 4]].count_nonzero()
        ):
            raise ValueError("unexpected initial grid")
        g = (
            torch.cat([t.grad[:, [1, 3]].detach().abs() for t in tables])
            .double()
            .flatten()
        )
        u = g / a
        r = (g + EPS) / (g + EPS + strength * a * a)
        if not torch.isfinite(r).all():
            raise ValueError("non-finite gradient")
        row = {
            "seed": cfg["seed"],
            "arm": cfg["arm"],
            "role": role,
            "width": cfg["width"],
            "mult": cfg["mult"],
            "order": order,
            "n": g.numel(),
            "amplitude": a,
            "strength": strength,
            "half": float((r >= 0.5).double().mean()),
        }
        for k in (10, 50):
            q = float(u.quantile(k / 100))
            v = (a * q + EPS) / (a * q + EPS + strength * a * a)
            if not math.isclose(a, equivalent(q, strength, v), rel_tol=1e-8):
                raise ValueError("local inversion failed")
            row[f"u{k}"] = q
            row[f"r{k}"] = v
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if (
        count.sha(args.train)
        != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
    ):
        raise ValueError("unexpected training data")
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    rows = []
    for arm in ("qk", "vo"):
        base = next(
            r
            for r in core.plan("scale", "wiki")
            if r["width"] == 128 and r["arm"] == arm and r["mult"] == 7
        )
        for seed in count.SEEDS:
            rows.extend(observe(dict(base, seed=seed), train))
    for m in (7, 14, 28, 56, 112):
        for seed in count.SEEDS:
            cfg = count.configuration({"mult": m, "setting": "fixed", "seed": seed})
            rows.extend(observe(cfg, train))
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

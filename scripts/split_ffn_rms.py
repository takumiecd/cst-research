"""Change internal amplitude allocation independently of the branch-output RMS at initialization."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_grid_probe as grid
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_transfer as theory
from scripts import split_width as width
from scripts.split_4096_report import DOCS, read, write

STUDY = theory.STUDY
SEEDS = (846051, 846052, 846053)
WIDTHS = (256, 512, 1024)
MULTS = (4, 28, 112)
SCALES = {
    "base": (1, 1),
    "up_half": (0.5, 1),
    "up_double": (2, 1),
    "branch_half": (1, 0.5),
    "branch_double": (1, 2),
}


def matched_product(r, u, a):
    """Choose K to attain retention r at center gradient magnitude |a|u."""
    if not (0 < r < 1 and u >= 0 and a > 0):
        raise ValueError("invalid retention inputs")
    return (1 - r) / r * (a * u + grid.EPS) / (a * a)


def run(d, m, seed, train, name, dense, ref=None):
    import torch
    from torch.nn import functional as F

    from scripts import run_split as core
    from scripts.split_ffn_count_probe import training_batches

    cfg = {
        "task": "wiki",
        "width": d,
        "layers": 3,
        "heads": d // 32,
        "expand": 4,
        "arm": "ffn",
        "mult": m,
        "steps": 7680,
        "batch": 24,
        "seed": seed,
    }
    batch, order = training_batches(cfg, train)
    if order != dense[0] or (name == "base") != (ref is None):
        raise ValueError("invalid comparison")
    model, sites = core.build(cfg, "cpu")
    if len(sites) != 6 or set(sites.values()) != {d * m}:
        raise ValueError("wrong model")
    model.requires_grad_(False)
    up, scale = SCALES[name]
    params, coords = [], []
    for b in model.blocks:
        for role, no, ni in (("up", 4 * d, d), ("down", d, 4 * d)):
            p = getattr(b, role).atoms.p.detach()
            a, r, c = grid.coordinates(p, no, ni)
            a = a.clone() * (up if role == "up" else 1)
            z = torch.zeros(no, ni)
            z[r, c] = a
            op = torch.nn.Linear(ni, no, bias=False, device="meta")
            op.weight = torch.nn.Parameter(z)
            setattr(b, role, op)
            params.append(op.weight)
            coords.append((a, r, c))
    x, y = batch(0)
    # Fit one scalar per contraction, propagating the calibrated signal downstream.
    with torch.no_grad():
        if ref is not None:
            hidden = model.token(x) + model.pos[: x.size(1)]
            for j, b in enumerate(model.blocks):
                branch = []

                def capture(buf):
                    def hook(_m, _x, z):
                        buf.append(grid.rms(z))

                    return hook

                handle = b.down.register_forward_hook(capture(branch))
                try:
                    b(hidden)
                finally:
                    handle.remove()
                factor = scale * ref[j]["branch"] / branch[0]
                b.down.weight.mul_(factor)
                coords[2 * j + 1][0].mul_(factor)
                hidden = b(hidden)

    def forward(inp):
        values, outputs, hooks = [], [], []

        def capture(buf):
            def collect(_m, _x, z):
                buf.append(z.detach().reshape(-1, d))

            return collect

        for b in model.blocks:
            hooks.extend(
                [
                    b.ln2.register_forward_hook(capture(values)),
                    b.down.register_forward_hook(capture(outputs)),
                ]
            )
        try:
            result = model(inp)
        finally:
            for hook in hooks:
                hook.remove()
        return result, values, [grid.rms(z) for z in outputs]

    with torch.no_grad():
        _, _, on_second = forward(batch(1)[0])
    scores, xs, branches = forward(x)
    grads = torch.autograd.grad(
        F.cross_entropy(scores.reshape(-1, 256), y.flatten()), params
    )
    k = grid.product(d, m)
    rows = []
    with torch.no_grad():
        for j, block in enumerate(model.blocks):
            row = {
                "width": d,
                "mult": m,
                "seed": seed,
                "setting": name,
                "block": j,
                "order": order,
                "product": k,
                "branch": branches[j],
                "second": on_second[j],
                "dense": dense[2],
            }
            ds = []
            for col, role in enumerate(("up", "down")):
                i = 2 * j + col
                dw, ret, grad = grid.direction(grads[i], coords[i], k)
                a = float(coords[i][0][0].abs())
                u = float(grad[:, [1, 3]].abs().median()) / a
                r = float(ret.median())
                q = ref[j][role + "_r"] if ref is not None else r
                row.update(
                    {
                        role + "_a": a,
                        role + "_u": u,
                        role + "_r": r,
                        role + "_target_k": matched_product(q, u, a),
                    }
                )
                ds.append(dw)
            row["H"] = grid.rms(
                grid.response(xs[j], block.up.weight, block.down.weight, *ds)
            )
            rows.append(row)
    return rows


def probe(seed, train):
    for d in WIDTHS:
        dense = grid.dense(d, seed, train)
        for m in MULTS:
            ref = run(d, m, seed, train, "base", dense)
            yield from ref
            for name in SCALES:
                if name != "base":
                    yield from run(d, m, seed, train, name, dense, ref)


def analyze(records):
    data = {}
    for x in records:
        key = (
            int(x["seed"]),
            int(x["width"]),
            int(x["mult"]),
            x["setting"],
            int(x["block"]),
        )
        if key in data:
            raise ValueError("duplicate measurement")
        data[key] = x
    rows = []
    orders = {}
    for seed in SEEDS:
        for d in WIDTHS:
            for m in MULTS:
                k = grid.product(d, m)
                for name, (up, branch) in SCALES.items():
                    g = [data.pop((seed, d, m, name, j)) for j in range(3)]
                    if name == "base":
                        ref = g

                    def mean(records, key):
                        return st.mean(float(x[key]) for x in records)

                    for z, a in zip(g, ref, strict=True):
                        if not (
                            math.isclose(
                                float(z["branch"]) / float(a["branch"]),
                                branch,
                                rel_tol=3e-6,
                            )
                            and math.isclose(
                                float(z["up_a"]), up * float(a["up_a"]), rel_tol=1e-6
                            )
                            and z["dense"] == a["dense"]
                            and math.isclose(float(z["product"]), k)
                            and orders.setdefault(seed, z["order"]) == z["order"]
                            and float(z["H"]) > 0
                        ):
                            raise ValueError("failed to match design")
                        for role in ("up", "down"):
                            u, b, r = [
                                float(z[role + "_" + t]) for t in ("u", "a", "r")
                            ]
                            expected = matched_product(float(a[role + "_r"]), u, b)
                            if not math.isclose(
                                float(z[role + "_target_k"]), expected, rel_tol=1e-6
                            ) or not math.isclose(
                                (u * b + grid.EPS) / (u * b + grid.EPS + k * b * b),
                                r,
                                rel_tol=1e-6,
                            ):
                                raise ValueError("inconsistent gradient statistics")
                    rows.append(
                        {
                            "seed": seed,
                            "width": d,
                            "mult": m,
                            "setting": name,
                            "second": mean(g, "second") / mean(ref, "second"),
                            "response": mean(g, "H") / mean(ref, "H"),
                            "rate_error": abs(
                                theory.rates(d, m)[0] * mean(g, "H") / mean(g, "dense")
                                - 1
                            ),
                            "k_up": mean(g, "up_target_k") / k,
                            "k_down": mean(g, "down_target_k") / k,
                            "down_a": mean(g, "down_a") / mean(ref, "down_a"),
                        }
                    )
    if data:
        raise ValueError("unexpected measurements")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge", type=Path)
    parser.add_argument("--out", type=Path, default=DOCS)
    a = parser.parse_args()
    if a.output:
        import numpy as np
        import torch

        from scripts import run_split as core

        if (
            a.seed is None
            or core.source()["torchcst"] != width.protocol()["source_hashes"]["runtime"]
            or fits.digest(a.train)
            != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
        ):
            raise ValueError("data or source drift")
        torch.set_num_threads(1)
        train = torch.from_numpy(np.load(a.train, allow_pickle=False))
        with a.output.open("x", newline="") as f:
            for i, row in enumerate(probe(a.seed, train)):
                if i == 0:
                    w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    w.writeheader()
                w.writerow(row)
                if row["block"] == 2:
                    f.flush()
                    print(a.seed, row["width"], row["mult"], row["setting"], flush=True)
        return
    out = a.out / f"{STUDY}-rms.csv"
    if a.merge:
        records = [x for s in SEEDS for x in read(a.merge / f"rms{s}.csv")]
        analyze(records)
        write(out, records)
    rows = analyze(read(out))
    for name in SCALES:
        print(name)
        for key in ("response", "second", "rate_error", "k_up", "k_down", "down_a"):
            vals = [x[key] for x in rows if x["setting"] == name]
            print(key, *[round(op(vals), 6) for op in (min, st.median, max, st.mean)])


if __name__ == "__main__":
    main()

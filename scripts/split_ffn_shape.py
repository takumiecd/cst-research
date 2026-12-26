"""Trace the width exponent of the initial center gradients through each projection."""

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

from scripts import split_ffn_grid_probe as grid
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_transfer as theory
from scripts import split_width as width
from scripts.split_4096_report import DOCS, read, write

SEEDS = (846041, 846042, 846043)
WIDTHS = (192, 256, 384, 512, 768, 1024, 1280)
MULTS = (4, 28, 112)
STUDY = theory.STUDY


def parts(x, z, g, coords):
    """Measure the factors without materializing an Atom Jacobian."""
    import torch

    no, ni = g.shape
    x, z = x.reshape(-1, ni), z.reshape(-1, no)
    n = len(x)

    def norm(t):
        return float(torch.linalg.vector_norm(t, dtype=torch.float64))

    g_norm = norm(g)
    err = norm(g - z.T @ x) / g_norm
    if err > 1e-5:
        raise ValueError("autograd gradient mismatch")
    a, r, c = coords
    left = grid.basis(no)[0].T @ g
    right = g @ grid.basis(ni)[0]
    center = torch.stack((left[r, c], right[r, c]), 1)
    # Verify both the raw parameterization and the cancellation of |a|.
    grad = center * a[:, None]
    u = (grad / a.abs()[:, None]).abs()
    torch.testing.assert_close(u, center.abs(), rtol=1e-5, atol=1e-9)
    med = float(u.median())
    x_rms = grid.rms(x)
    z_norm = norm(z)
    g_rms = grid.rms(g)
    rho = g_norm / (norm(x) * z_norm)
    factor = med / g_rms
    all_rms = math.hypot(grid.rms(left), grid.rms(right)) / math.sqrt(2)
    sample_rms = grid.rms(center)
    return {
        "n": n,
        "out": no,
        "in": ni,
        "u": med,
        "x_rms": x_rms,
        "z_norm": z_norm,
        "g_rms": g_rms,
        "rho": rho,
        "nu": factor,
        "basis": all_rms / g_rms,
        "sample": sample_rms / all_rms,
        "shape": med / sample_rms,
        "gradient_error": err,
    }


def measure(seed, d, m, train):
    import torch
    from torch.nn import functional as F

    from scripts import run_split as core

    gen = torch.Generator().manual_seed(63000 + seed)
    starts = torch.randint(len(train) - 64, (7680, 24), generator=gen)
    order = hashlib.sha256(starts.numpy().tobytes()).hexdigest()
    z = train[starts[0, :, None] + torch.arange(65)].long()
    cfg = {
        "task": "wiki",
        "width": d,
        "seed": seed,
        "arm": "ffn",
        "heads": d // 32,
        "layers": 3,
        "expand": 4,
        "mult": m,
    }
    model, sites = core.build(cfg, "cpu")
    if len(sites) != 6 or set(sites.values()) != {m * d}:
        raise ValueError("changed model layout")
    model.requires_grad_(False)
    inputs, outputs, weights, coords, handles = [], [], [], [], []

    def capture(mod, args, y):
        inputs.append(args[0].detach())
        outputs.append(y)

    for block in model.blocks:
        for role, no, ni in (("up", 4 * d, d), ("down", d, 4 * d)):
            table = getattr(block, role).atoms.p.detach()
            co = grid.coordinates(table, no, ni)
            a, r, c = co
            w = torch.zeros(no, ni)
            w[r, c] = a
            layer = torch.nn.Linear(ni, no, bias=False, device="meta")
            layer.weight = torch.nn.Parameter(w)
            handles.append(layer.register_forward_hook(capture))
            setattr(block, role, layer)
            weights.append(layer.weight)
            coords.append(co)
    try:
        logits = model(z[:, :64].contiguous())
    finally:
        for h in handles:
            h.remove()
    ce = F.cross_entropy(logits.reshape(-1, 256), z[:, 1:].reshape(-1))
    gradients = torch.autograd.grad(ce, outputs + weights)
    if len(gradients) != 12:
        raise ValueError("missing projection gradient")
    for j, (x, delta, g, co) in enumerate(
        zip(inputs, gradients[:6], gradients[6:], coords, strict=True)
    ):
        yield {
            "width": d,
            "mult": m,
            "seed": seed,
            "block": j // 2,
            "role": ("up", "down")[j % 2],
            "order": order,
            **parts(x, delta, g, co),
        }


def validate(rows):
    ids = {
        (s, d, m, j, k)
        for s in SEEDS
        for d in WIDTHS
        for m in MULTS
        for j in range(3)
        for k in ("up", "down")
    }
    orders = {}
    for r in rows:
        s, d, m, j = [int(r[k]) for k in ("seed", "width", "mult", "block")]
        role = r["role"]
        key = s, d, m, j, role
        if key not in ids or orders.setdefault(s, r["order"]) != r["order"]:
            raise ValueError("wrong seed, case or order")
        ids.remove(key)
        no, ni = (4 * d, d) if role == "up" else (d, 4 * d)
        a, b, v, u, nu = [float(r[k]) for k in ("x_rms", "z_norm", "rho", "u", "nu")]
        if not (
            int(r["out"]) == no
            and int(r["in"]) == ni
            and int(r["n"]) == 1536
            and 0 <= float(r["gradient_error"]) <= 1e-5
            and min(a, b, v, nu, u) > 0
            and v <= 1
            and math.isclose(math.sqrt(1536 / no) * a * b * v * nu, u, rel_tol=2e-5)
            and math.isclose(
                math.prod(float(r[k]) for k in ("basis", "sample", "shape")),
                nu,
                rel_tol=1e-6,
            )
        ):
            raise ValueError("gradient factorization failed")
    if ids:
        raise ValueError("missing rows")


def slope(rows, k):
    x = [math.log(int(r["width"])) for r in rows]
    y = [math.log(float(r[k])) for r in rows]
    return st.linear_regression(x, y).slope


def slopes(rows, widths=WIDTHS):
    validate(rows)
    for role in ("up", "down"):
        for seed in SEEDS:
            for m in MULTS:
                for j in range(3):
                    g = [
                        x
                        for x in rows
                        if x["role"] == role
                        and int(x["width"]) in widths
                        and int(x["seed"]) == seed
                        and int(x["mult"]) == m
                        and int(x["block"]) == j
                    ]
                    yield {
                        "role": role,
                        "seed": seed,
                        "mult": m,
                        "block": j,
                        **{
                            k: slope(g, k)
                            for k in (
                                "u",
                                "x_rms",
                                "z_norm",
                                "rho",
                                "nu",
                                "basis",
                                "sample",
                                "shape",
                            )
                        },
                    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--train", type=Path, default=Path("data/train.npy"))
    p.add_argument("--output", type=Path)
    p.add_argument("--merge", type=Path)
    p.add_argument("--out", type=Path, default=DOCS)
    a = p.parse_args()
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
            raise ValueError("seed, runtime or data mismatch")
        torch.set_num_threads(1)
        train = torch.from_numpy(np.load(a.train, allow_pickle=False))
        with a.output.open("x", newline="") as f:
            w = None
            for d in WIDTHS:
                for m in MULTS:
                    for row in measure(a.seed, d, m, train):
                        if w is None:
                            w = csv.DictWriter(
                                f, fieldnames=list(row), lineterminator="\n"
                            )
                            w.writeheader()
                        w.writerow(row)
                    f.flush()
                    print(a.seed, d, m, flush=True)
        return
    out = a.out / f"{STUDY}-shape.csv"
    if a.merge:
        data = [x for s in SEEDS for x in read(a.merge / f"shape{s}.csv")]
        validate(data)
        write(out, data)
    data = read(out)
    for widths in (WIDTHS, (256, 512, 1024), (256, 1024)):
        v = list(slopes(data, widths))
        for role in ("up", "down"):
            g = [x for x in v if x["role"] == role]
            print(
                widths,
                role,
                json.dumps({k: st.mean(r[k] for r in g) for k in list(g[0])[4:]}),
            )


if __name__ == "__main__":
    main()

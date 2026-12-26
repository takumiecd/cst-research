"""Analytic FFN directional derivatives at balanced initialization, using training data."""

import argparse
import csv
import json
import math
import statistics as st
from functools import lru_cache
from pathlib import Path

from scripts import split_ffn_matrix as fits
from scripts import split_width as width

SEEDS = (846031, 846032, 846033)
WIDTHS = (256, 384, 512, 768, 1024)
ANCHOR = 112 * 256
K0 = 0.008 / 64
EPS = 1e-8


def product(d, m):
    if d <= 0 or m <= 0:
        raise ValueError("width and count must be positive")
    return K0 * math.sqrt(m * d / ANCHOR) / (d / 256)


def cases():
    for d in WIDTHS:
        for m in (4, 8, 14, 28, 56, 112):
            yield d, m
        if d == 256:
            yield d, 16


@lru_cache(maxsize=2)
def basis(n):
    """Columns are center and angle derivatives at unrounded integer positions."""
    import torch

    if n % 4 or n < 8:
        raise ValueError("invalid Fourier dimension")
    # Use a length 2n-1 anti-periodic table rather than an n x n x n spectrum.
    t = torch.arange(1 - n, n, dtype=torch.float64)
    den = n * torch.sin(math.pi * t / n)
    den[n - 1] = 1
    speed = math.pi * math.sqrt((1 - 1 / n**2) / 3)
    center = math.pi * torch.where(t.remainder(2) == 0, 1, -1) / (speed * den)
    angle = 2 * torch.tensor([0, 1, 0, -1], dtype=torch.float64)[t.long() % 4] / den
    center[n - 1] = 0
    pos = torch.arange(n, dtype=torch.int32)
    idx = pos[None, :] - pos[:, None] + n - 1
    return center.float()[idx], angle.float()[idx]


def coordinates(p, no, ni):
    import torch

    ri, ci = [
        (p[:, j] / (math.pi * math.sqrt((1 - 1 / n**2) / 3))).round().long()
        for j, n in ((1, no), (3, ni))
    ]
    if (
        p[:, [2, 4]].count_nonzero()
        or (ri < 0).any()
        or (ri >= no).any()
        or (ci < 0).any()
        or (ci >= ni).any()
    ):
        raise ValueError("wrong Atom locations")
    a = p[:, 0]
    if (ri * ni + ci).unique().numel() != len(p):
        raise ValueError("non-distinct initialization")
    torch.testing.assert_close(
        a.abs(), torch.full_like(a, math.sqrt(no / (3 * len(p)))), atol=1e-7, rtol=1e-6
    )
    return a, ri, ci


def direction(g, coords, k):
    """Compute -J diag(1/(|J^T g|+eps+kG)) J^T g without materializing J."""
    import torch

    a, r, c = coords
    no, ni = g.shape
    grads = [g[r, c]]
    for op in basis(no):
        grads.append((op.T @ g)[r, c] * a)
    for op in basis(ni):
        grads.append((g @ op)[r, c] * a)
    grad = torch.stack(grads, 1)
    metric = a[:, None].square().expand_as(grad).clone()
    metric[:, 0] = 1
    retention = (grad.abs() + EPS) / (grad.abs() + EPS + k * metric)
    q = -grad / (grad.abs() + EPS + k * metric)
    dw = torch.zeros_like(g)
    dw[r, c] = q[:, 0]
    tmp = torch.zeros_like(g)
    for i, op in enumerate(basis(no)):
        tmp[r, c] = q[:, i + 1] * a
        dw.addmm_(op, tmp)
    for i, op in enumerate(basis(ni)):
        tmp[r, c] = q[:, i + 3] * a
        dw.addmm_(tmp, op.T)
    # Independent bilinear identity for the complete direction.
    torch.testing.assert_close((dw * g).sum(), (grad * q).sum(), rtol=2e-5, atol=2e-6)
    return dw, retention[:, [1, 3]], grad


def rms(z):
    return float(z.square().mean().sqrt())


def response(x, u, v, du, dv):
    import torch
    from torch.nn import functional as F

    h = x @ u.T
    dp = 0.5 * (1 + torch.erf(h / math.sqrt(2))) + h * torch.exp(
        -0.5 * h.square()
    ) / math.sqrt(2 * math.pi)
    return F.gelu(h) @ dv.T + (dp * (x @ du.T)) @ v.T


def setup(d, m, seed, train):
    import torch
    from torch.nn import functional as F

    from scripts import run_split as core
    from scripts.split_ffn_count_probe import training_batches

    cfg = {
        "width": d,
        "seed": seed,
        "layers": 3,
        "heads": d // 32,
        "expand": 4,
        "arm": "ffn" if m else "dense",
        "mult": m,
        "task": "wiki",
        "steps": 7680,
        "batch": 24,
    }
    batch, order = training_batches(cfg, train)
    model, sites = core.build(cfg, "cpu")
    coords = []
    if m:
        if len(sites) != 6 or set(sites.values()) != {m * d}:
            raise ValueError("site count")
        for b in model.blocks:
            for role, no, ni in (("up", 4 * d, d), ("down", d, 4 * d)):
                p = getattr(b, role).atoms.p.detach()
                a, r, c = coordinates(p, no, ni)
                coords.append((a, r, c))
                weight = torch.zeros(no, ni)
                weight[r, c] = a
                op = torch.nn.Linear(ni, no, bias=False, device="meta")
                op.weight = torch.nn.Parameter(weight)
                setattr(b, role, op)
    params = [op.weight for b in model.blocks for op in [b.up, b.down]]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    xs = []

    def capture(_m, _x, y):
        xs.append(y.detach().reshape(-1, d))

    hooks = [b.ln2.register_forward_hook(capture) for b in model.blocks]

    def gradients(i):
        x, y = batch(i)
        scores = model(x).reshape(-1, 256)
        return torch.autograd.grad(F.cross_entropy(scores, y.flatten()), params)

    try:
        g0 = gradients(0)
    finally:
        for hook in hooks:
            hook.remove()
    g1 = gradients(1)
    if len(xs) != 3:
        raise ValueError("block inputs")
    return [p.detach() for p in params], xs, coords, g0, g1, order


def dense(d, seed, train):
    from torch.nn import functional as F

    params, xs, _, g0, _g1, order = setup(d, 0, seed, train)
    eta = 0.001 * 256 / d
    initial, actual, linear = [], [], []
    for i, x in enumerate(xs):
        u, v = params[2 * i : 2 * i + 2]
        du, dv = [-eta * g / (g.abs() + EPS) for g in g0[2 * i : 2 * i + 2]]
        before = F.gelu(x @ u.T) @ v.T
        after = F.gelu(x @ (u + du).T) @ (v + dv).T
        initial.append(rms(before))
        actual.append(rms(after - before))
        linear.append(rms(response(x, u, v, du, dv)))
    return order, st.mean(initial), st.mean(actual), st.mean(linear)


def measure(d, m, seed, train, ref, k=None):
    import torch
    from torch.nn import functional as F

    if k is None:
        k = product(d, m)
    params, xs, coords, g0, g1, order = setup(d, m, seed, train)
    if order != ref[0]:
        raise ValueError("batch order mismatch")
    movements = []
    r_up = []
    r_down = []
    for i, (g, co) in enumerate(zip(g0, coords, strict=True)):
        dw, r, _ = direction(g, co, k)
        movements.append(dw)
        (r_up if i % 2 == 0 else r_down).append(r)
    initial, hs, hs_dense, cos = [], [], [], []
    inner0 = inner1 = adam0 = adam1 = 0.0
    for i, x in enumerate(xs):
        sl = slice(2 * i, 2 * i + 2)
        u, v = params[sl]
        du, dv = movements[sl]
        initial.append(rms(F.gelu(x @ u.T) @ v.T))
        y = response(x, u, v, du, dv)
        hs.append(rms(y))
        q = [-g / (g.abs() + EPS) for g in g0[sl]]
        z = response(x, u, v, *q)
        hs_dense.append(rms(z))
        cos.append(float((z * y).mean()) / (hs[-1] * hs_dense[-1]))
        for dw, f, a, b in zip(movements[sl], q, g0[sl], g1[sl], strict=True):
            inner0 -= float((dw * a).sum())
            inner1 -= float((dw * b).sum())
            adam0 -= float((f * a).sum())
            adam1 -= float((f * b).sum())
    h = st.mean(hs)
    hd = st.mean(hs_dense)
    return {
        "width": d,
        "mult": m,
        "atoms": m * d,
        "seed": seed,
        "order": order,
        "product": k,
        "dense_initial": ref[1],
        "dense_actual": ref[2],
        "dense_linear": ref[3],
        "initial": st.mean(initial),
        "r_up": float(torch.cat(r_up).median()),
        "r_down": float(torch.cat(r_down).median()),
        "H": h,
        "H_dense_same": hd,
        "cosine": st.mean(cos),
        "eta_match": ref[2] / h,
        "lambda_match": k * h / ref[2],
        "ratio_sqrt": 0.008 * math.sqrt(112 / m) * h / ref[2],
        "ratio_linear": 0.008 * (112 / m) * h / ref[2],
        "same_slope": inner0 / h,
        "next_slope": inner1 / h,
        "dense_same_slope": adam0 / hd,
        "dense_next_slope": adam1 / hd,
        "relative_same": (inner0 / h) / (adam0 / hd),
        "relative_next": (inner1 / h) / (adam1 / hd),
    }


def main():
    import numpy as np
    import torch

    from scripts import run_split as core

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    a = parser.parse_args()
    if (a.seed is None) != a.calibrate:
        parser.error("choose one seed or --calibrate")
    expected = json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
    if (
        fits.digest(a.train) != expected
        or core.source()["torchcst"] != width.protocol()["source_hashes"]["runtime"]
    ):
        raise ValueError("unexpected inputs")
    torch.set_num_threads(1)
    train = torch.from_numpy(np.load(a.train, allow_pickle=False))
    if a.calibrate:
        plan = [
            (d, 4096 // d, s, 0.001 * 256 / d)
            for s in (846024, 846025, 846026)
            for d in (256, 512, 1024)
        ]
        plan.extend((256, 112, s, K0) for s in fits.SEEDS)
    else:
        plan = [(d, m, a.seed, None) for d, m in cases()]
    refs = {}
    with a.output.open("x", newline="") as out:
        writer = None
        for d, m, seed, k in plan:
            if (d, seed) not in refs:
                refs[d, seed] = dense(d, seed, train)
            r = measure(d, m, seed, train, refs[d, seed], k)
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(r), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            out.flush()
            print(
                d,
                m,
                seed,
                round(r["H"], 5),
                round(r["eta_match"], 6),
                round(r["relative_next"], 4),
                flush=True,
            )


if __name__ == "__main__":
    main()

"""First FFN update on CPU with a fixed per-matrix Atom budget."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path
from unittest.mock import patch

from scripts import split_width as width
from scripts.split_ffn_count import sha
from scripts.split_ffn_lr import STUDY

SEEDS = (846024, 846025, 846026)
WIDTHS = (256, 384, 512, 768, 1024)


def cases():
    return [(d, 4096) for d in WIDTHS] + [(512, 2048), (512, 8192), (1024, 8192)]


def rules(d):
    r = d / 256
    yield "base", 0.001 / r, 1.0
    if d > 256:
        yield "paired", 0.001 * r**0.5, r ** (-1.5)
        yield "eta_only", 0.001 * r**0.5, 1.0


def tangent(d, a, before, grad, ins, order, seed):
    """Compute J_F q in double precision with the original first-batch gradient."""
    import torch
    from torch.nn import functional as F
    from torchcst._backends.torch.kernels.split_fourier import _wave

    eta = 0.001 * 256 / d

    def matrix(name, no, ni):
        p = before[name].double()
        g = grad[name].double()
        diag = p[:, :1].square().expand_as(p).clone()
        diag[:, 0] = 1
        q = -g / (g.abs() + 1e-8 + eta * diag)
        weights = torch.zeros(no, ni, dtype=torch.float64)
        delta = torch.zeros_like(weights)
        # Populate the Fourier basis cache outside of torch.func.jvp.
        for n in (no, ni):
            _wave(p[:1, 1:3], n)

        def chunk(z):
            return (_wave(z[:, 1:3], no) * z[:, :1]).T @ _wave(z[:, 3:5], ni)

        for v, w in zip(p.split(256), q.split(256), strict=True):
            value, j = torch.func.jvp(chunk, (v,), (w,))
            weights += value
            delta += j
        return weights, delta

    def rms(z):
        return float(z.square().mean().sqrt())

    rows = []
    for i, x in enumerate(ins):
        up, du = matrix(f"blocks.{i}.up", 4 * d, d)
        down, dv = matrix(f"blocks.{i}.down", d, 4 * d)
        z = x.double().reshape(-1, d)
        h, dh = torch.func.jvp(F.gelu, (z @ up.T,), (z @ du.T,))
        left = dh @ down.T
        right = h @ dv.T
        total = left + right
        if not torch.isfinite(total).all():
            raise ValueError("invalid Jacobian product")
        rows.append(
            (
                rms(total),
                rms(left),
                rms(right),
                float((left * right).sum() / (left.norm() * right.norm())),
            )
        )
    full, up_rms, down_rms, cos = [st.mean(t) for t in zip(*rows, strict=True)]
    return {
        "width": d,
        "atoms": a,
        "seed": seed,
        "order": order,
        "response": full,
        "up": up_rms,
        "down": down_rms,
        "cos": cos,
        "C": full * math.sqrt(d / a),
        "base": eta * full,
        "paired": eta * (d / 256) ** 1.5 * full,
    }


def probe(d, a, seed, train, jacobian=False):
    import torch
    import torchcst
    from torch.nn import functional as F

    from scripts import run_split as core
    from scripts import split_models as models
    from scripts.split_ffn_count_probe import training_batches

    base = next(
        r
        for r in core.plan("scale", "wiki")
        if r["width"] == 512 and r["arm"] == "ffn" and r["mult"] == 7
    )
    cfg = dict(base, width=d, heads=d // 32, seed=seed, mult=a / d)
    batch, order = training_batches(cfg, train)

    def build():
        cls = models.CSTLinear

        def linear(*args, **kwargs):
            if kwargs["atoms"] != a:
                raise ValueError("fractional count")
            kwargs["atoms"] = a
            return cls(*args, **kwargs)

        with patch.object(models, "CSTLinear", linear):
            model, sites = core.build(cfg, "cpu")
        if len(sites) != 6 or set(sites.values()) != {a}:
            raise ValueError("unexpected FFN")
        return model, {k: model.get_submodule(k).atoms.p for k in sites}

    def ce(m, i):
        x, y = batch(i)
        return F.cross_entropy(m(x).reshape(-1, 256), y.flatten())

    model, params = build()
    ins, outs, handles = [], [], []

    def capture(buf):
        def hook(_m, _x, z):
            buf.append(z.detach())

        return hook

    for b in model.blocks:
        handles.extend(
            [
                b.ln2.register_forward_hook(capture(ins)),
                b.down.register_forward_hook(capture(outs)),
            ]
        )
    try:
        ce(model, 0).backward()
    finally:
        for h in handles:
            h.remove()
    with torch.no_grad():
        first = float(ce(model, 1))
    before = {n: p.detach().clone() for n, p in params.items()}
    grad = {n: p.grad.detach().clone() for n, p in params.items()}
    if len(outs) != 3 or any(p[:, [2, 4]].count_nonzero() for p in before.values()):
        raise ValueError("expected zero initial angles")
    del model, params
    if jacobian:
        yield tangent(d, a, before, grad, ins, order, seed)
        return

    def rms(z):
        return float(z.square().mean().sqrt())

    def response(m):
        return [
            b.down(F.gelu(b.up(v))) - z
            for b, v, z in zip(m.blocks, ins, outs, strict=True)
        ]

    for rule, eta, lam in rules(d):
        model, params = build()
        for n, p in params.items():
            if not torch.equal(before[n], p):
                raise ValueError("unpaired initial state")
            p.grad = grad[n].clone()
        opt = torchcst.CSTAdam(
            model.parameters(), model=model, lr=eta, movement_penalty=lam
        )
        opt.step()
        if len(opt.state) != 6:
            raise ValueError("only six Atom tables should update")
        with torch.no_grad():
            for n, p in params.items():
                table = before[n]
                metric = table[:, 0:1].square().expand_as(table).clone()
                metric[:, 0] = 1.0
                g = grad[n]
                expected = table - eta * g / (g.abs() + 1e-8 + eta * lam * metric)
                torch.testing.assert_close(p, expected, rtol=2e-6, atol=2e-6)
            all_delta = response(model)
            delta = st.mean(map(rms, all_delta))
            after = float(ce(model, 1))
            result = {
                "width": d,
                "atoms": a,
                "seed": seed,
                "rule": rule,
                "order": order,
                "eta": eta,
                "lambda": lam,
                "initial": st.mean(map(rms, outs)),
                "change": delta,
                "normalized": delta / (eta * math.sqrt(a / d)),
                "next_before": first,
                "next_gain": first - after,
                "amplitude": "",
                "geometry": "",
                "interaction": "",
                "amp_step_over_lr": "",
            }
            if rule == "base":
                saved = {n: p.clone() for n, p in params.items()}
                for n, p in params.items():
                    p[:, 1:].copy_(before[n][:, 1:])
                amplitude = response(model)
                for n, p in params.items():
                    p[:, 0].copy_(before[n][:, 0])
                    p[:, 1:].copy_(saved[n][:, 1:])
                geometry = response(model)
                residual = [
                    t - u - v
                    for t, u, v in zip(all_delta, amplitude, geometry, strict=True)
                ]
                result.update(
                    amplitude=st.mean(map(rms, amplitude)),
                    geometry=st.mean(map(rms, geometry)),
                    interaction=st.mean(map(rms, residual)),
                    amp_step_over_lr=st.mean(
                        rms(saved[n][:, 0] - before[n][:, 0]) for n in before
                    )
                    / eta,
                )
        del opt, model, params
        yield result


def main():
    import numpy as np
    import torch

    from scripts import run_split as core

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jacobian", action="store_true")
    args = parser.parse_args()
    spec = json.loads((width.REPO / width.REGISTRY / (STUDY + ".json")).read_text())[
        "protocol"
    ]
    if (
        sha(args.train) != spec["train_sha256"]
        or core.source()["torchcst"] != spec["original"]["runtime"]
    ):
        raise ValueError("unexpected source or train array")
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    torch.set_num_threads(1)
    with args.out.open("x", newline="") as f:
        w = None
        for d, a in cases():
            for r in probe(d, a, args.seed, train, args.jacobian):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
                    w.writeheader()
                w.writerow(r)
                f.flush()
                print(
                    d,
                    a,
                    r.get("rule", "jacobian"),
                    r.get("change", r.get("C")),
                    flush=True,
                )


if __name__ == "__main__":
    main()

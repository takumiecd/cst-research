"""Decompose the first FFN tangent into equal-size groups of D Atoms per matrix."""

import argparse
import csv
import json
import time
from pathlib import Path

from scripts import split_ffn_grid_probe as probe
from scripts import split_ffn_matrix as fits
from scripts import split_width as width


def atoms(shape, co, q, idx):
    import torch

    r, c = (u[idx] for u in co[1:])
    a = co[0][idx]
    v = q[idx]
    dw = torch.zeros(shape)
    dw[r, c] = v[:, 0]
    for j, op in enumerate(probe.basis(shape[0])):
        dw.index_add_(1, c, op[:, r] * (a * v[:, j + 1]))
    for j, op in enumerate(probe.basis(shape[1])):
        dw.index_add_(0, r, (op[:, c] * (a * v[:, j + 3])).T)
    return dw


def measure(d, m, seed, train, shuffle):
    import math

    import torch
    from torch.nn import functional as F

    start = time.monotonic()
    params, xs, coords, grads, _, order = probe.setup(d, m, seed, train)
    k = probe.product(d, m)
    rng = torch.Generator().manual_seed(123456 + seed)
    for i, x in enumerate(xs):
        sl = slice(2 * i, 2 * i + 2)
        u, v = params[sl]
        h = x @ u.T
        y = F.gelu(h)
        dp = 0.5 * (1 + torch.erf(h / math.sqrt(2))) + h * torch.exp(
            -0.5 * h.square()
        ) / math.sqrt(2 * math.pi)
        info = []
        for g, co in zip(grads[sl], coords[sl], strict=True):
            full, _, grad = probe.direction(g, co, k)
            diag = co[0][:, None].square().expand_as(grad).clone()
            diag[:, 0] = 1
            q = -grad / (grad.abs() + probe.EPS + k * diag)
            idx = (
                torch.randperm(d * m, generator=rng) if shuffle else torch.arange(d * m)
            )
            info.append((full, co, q, idx.reshape(m, d)))

        def response(a, b, dp=dp, x=x, y=y, v=v):
            return (dp * (x @ a.T)) @ v.T + y @ b.T

        ref = response(info[0][0], info[1][0])
        total = torch.zeros_like(ref)
        self_term = 0.0
        for j in range(m):
            group = [atoms(w.shape, co, q, ids[j]) for w, co, q, ids in info]
            z = response(*group)
            total += z
            self_term += float(z.square().mean())
        err = float((total - ref).norm() / ref.norm())
        if err > 1e-5:
            raise ValueError("groups do not reconstruct the FFN derivative")
        energy = float(ref.square().mean())
        cross = energy - self_term
        yield {
            "seed": seed,
            "order": order,
            "width": d,
            "mult": m,
            "block": i,
            "shuffle": int(shuffle),
            "H": math.sqrt(energy),
            "energy": energy,
            "self": self_term,
            "cross": cross,
            "mean_self": self_term / m,
            "mean_pair": cross / (m * (m - 1)),
            "cross_share": cross / energy,
            "reconstruction_error": err,
            "elapsed_s": time.monotonic() - start,
        }


def main():
    import numpy as np
    import torch

    from scripts import run_split as core

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=probe.SEEDS, required=True)
    parser.add_argument("--width", type=int, choices=[256, 512, 1024], required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if (
        fits.digest(a.train)
        != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
        or core.source()["torchcst"] != width.protocol()["source_hashes"]["runtime"]
    ):
        raise ValueError("different train array or runtime")
    torch.set_num_threads(1)
    train = torch.from_numpy(np.load(a.train, allow_pickle=False))
    with a.output.open("x", newline="") as f:
        writer = None
        for m in [4, 8, 14, 28, 56, 112]:
            for shuffle in [False, True]:
                for row in measure(a.width, m, a.seed, train, shuffle):
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                print(
                    a.width,
                    m,
                    int(shuffle),
                    round(row["cross_share"], 4),
                    round(row["elapsed_s"], 3),
                    flush=True,
                )


if __name__ == "__main__":
    main()

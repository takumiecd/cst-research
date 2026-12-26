"""Decompose the initial FFN tangent by coordinate type on the same effective weights."""

import argparse
import json
import math
from pathlib import Path

from scripts import split_ffn_fixed_penalty as fixed
from scripts import split_ffn_grid_probe as grid
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_transfer as base
from scripts import split_width as width
from scripts.split_4096_report import write

STUDY = "split-ffn-response-20261226"


def known_cases():
    for row in audit.table(base.STUDY, "grid"):
        yield (
            "grid",
            int(row["width"]),
            int(row["mult"]),
            int(row["seed"]),
            float(row["H"]),
            row["order"],
        )
    for row in audit.table(fixed.STUDY, "finite"):
        if int(row["mult"]):
            yield (
                "fixed",
                int(row["width"]),
                int(row["mult"]),
                int(row["seed"]),
                float(row["sensitivity"]),
                row["order"],
            )


def inputs(path):
    import numpy as np
    import torch

    from scripts import run_split as core

    if (
        fits.digest(path)
        != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
        or core.source()["torchcst"] != width.protocol()["source_hashes"]["runtime"]
    ):
        raise ValueError("wrong model or training data")
    torch.set_num_threads(1)
    return torch.from_numpy(np.load(path, allow_pickle=False))


def components(g, co, k):
    """Use the same denominator as the first diagonal regularized Adam update."""
    import torch

    a, ri, ci = co
    no, ni = g.shape
    total, _, grad = grid.direction(g, co, k)
    geom = grad[:, 1:]
    diag = a[:, None].square()
    shift = -geom / (geom.abs() + grid.EPS + k * diag)
    qa = -grad[:, 0] / (grad[:, 0].abs() + grid.EPS + k)
    amp = torch.zeros_like(g)
    amp[ri, ci] = qa
    dense = -g / (g.abs() + grid.EPS)
    raw = torch.zeros_like(g)
    raw[ri, ci] = dense[ri, ci]
    parts = []
    temp = torch.zeros_like(g)
    for j in (0, 1):
        temp[ri, ci] = a * shift[:, j]
        piece = grid.basis(no)[j] @ temp
        temp[ri, ci] = a * shift[:, j + 2]
        piece.addmm_(temp, grid.basis(ni)[j].T)
        parts.append(piece)
    check = amp + parts[0] + parts[1]
    if float((total - check).norm() / total.norm()) > 2e-6:
        raise ValueError("weight-space contributions did not sum")
    ratio = (grad.abs() + grid.EPS) / (
        grad.abs()
        + grid.EPS
        + k * torch.cat((torch.ones_like(diag), diag.expand_as(geom)), 1)
    )
    info = {
        "ret_a": float(ratio[:, 0].median()),
        "ret_x": float(ratio[:, [1, 3]].median()),
        "ret_t": float(ratio[:, [2, 4]].median()),
        "grad_a": float(grad[:, 0].abs().median()),
        "angle_norm": float(parts[1].norm()),
        "center_norm": float(parts[0].norm()),
    }
    return {
        "amplitude": amp,
        "raw_amp": raw,
        "position": parts[0],
        "angle": parts[1],
        "total": total,
        "dense": dense,
    }, info


def split_measure(d, m, seed, train):
    import torch
    from torch.nn import functional as func

    params, xs, coords, gs, _, order = grid.setup(d, m, seed, train)
    k = grid.product(d, m)
    for i, x in enumerate(xs):
        j = 2 * i
        u, v = params[j : j + 2]
        up, up_stats = components(gs[j], coords[j], k)
        down, down_stats = components(gs[j + 1], coords[j + 1], k)
        h = x @ u.T
        act = func.gelu(h)
        dp = 0.5 * (1 + torch.erf(h / math.sqrt(2))) + h * torch.exp(
            -0.5 * h.square()
        ) / math.sqrt(2 * math.pi)
        terms = {k: ((x @ val.T) * dp) @ v.T + act @ down[k].T for k, val in up.items()}
        terms["geometry"] = terms["position"] + terms["angle"]
        terms["raw"] = terms["geometry"] + terms["raw_amp"]
        total = terms["total"]
        err = float(
            (total - terms["geometry"] - terms["amplitude"]).norm() / total.norm()
        )
        if not 0 <= err <= 2e-5:
            raise ValueError("FFN contributions did not sum")
        ref = terms.pop("dense").double()
        z = ref / ref.square().mean().sqrt()
        result = {
            "width": d,
            "mult": m,
            "seed": seed,
            "order": order,
            "block": i,
            "product": k,
            "dense_same": grid.rms(ref),
            "relative_residual": err,
            **{"up_" + key: val for key, val in up_stats.items()},
            **{"down_" + key: val for key, val in down_stats.items()},
        }
        for name, t in terms.items():
            data = t.double()
            scalar = (data * z).mean()
            orth = grid.rms(data - scalar * z)
            size = grid.rms(data)
            if not math.isclose(size**2, orth**2 + float(scalar) ** 2, rel_tol=1e-10):
                raise ValueError("projection check")
            result.update(
                {name: size, name + "_along": float(scalar), name + "_across": orth}
            )
        for a, b in (
            ("position", "angle"),
            ("amplitude", "geometry"),
            ("raw_amp", "geometry"),
        ):
            result[a + "_" + b] = float((terms[a].double() * terms[b]).mean())
        yield result


def known(data):
    for label, d, m, seed, h, order in known_cases():
        block_rows = list(split_measure(d, m, seed, data))
        avg = sum(v["total"] for v in block_rows) / 3
        if any(v["order"] != order for v in block_rows) or not math.isclose(
            h, avg, rel_tol=5e-6
        ):
            raise ValueError("mismatched first step")
        print(label, d, m, seed, avg, flush=True)
        for r in block_rows:
            yield {"series": label, **r}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/train.npy"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    write(a.output, list(known(inputs(a.train))))


if __name__ == "__main__":
    main()

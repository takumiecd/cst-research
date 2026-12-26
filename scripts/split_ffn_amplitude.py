"""Frozen Split Fourier FFNs. Use training inputs only, with no parameter update."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from scripts import split_ffn_count as count
from scripts import split_width as width

BATCHES = 8
FRESH = (846010, 846011, 846012)
ETA, LAM, EPS = 0.016, 1 / 64, 1e-8
PARENT = "split-ffn-count-20261226"


def cap(u, strength=ETA * LAM, eps=EPS):
    """Largest magnitude retaining half at fixed dL/dW and geometry."""
    return (u + (u * u + 4 * strength * eps) ** 0.5) / (2 * strength)


def recommend(rows, level=80):
    """Return whole average fan-in per output, screening each projection."""
    fan = []
    for role in ("up", "down"):
        ceilings = [
            float(r[f"a{level}"])
            for r in rows
            if r["role"] == role and r["case"] == "original"
        ]
        if len(ceilings) != 12 or min(ceilings) <= 0:
            raise ValueError("need twelve positive references per role")
        a = statistics.median(ceilings)
        fan.append(math.ceil(1 / (3 * a * a)))
    return tuple(fan)


def checks(fan):
    """Adjacent plans around the estimate. Keep all hidden units covered."""
    for label, scale in (("lower", 0.75), ("center", 1), ("higher", 1.25)):
        up, down = fan
        fn = math.floor if scale < 1 else math.ceil
        yield label, 4 * max(1, fn(up * scale)), max(4, fn(down * scale))


def grid_values(net, sites, train, cfg):
    import torch
    from torch.nn import functional as F

    generator = torch.Generator().manual_seed(63000 + cfg["seed"])
    order = torch.randint(
        len(train) - 64, (cfg["steps"], cfg["batch"]), generator=generator
    )
    activations = []

    def record(module, inputs, y):
        activations.append(float(y.detach().square().mean().sqrt()))

    hooks = [b.down.register_forward_hook(record) for b in net.blocks]
    samples = {"up": [], "down": []}
    for i in range(BATCHES):
        tokens = train[order[i, :, None] + torch.arange(65)].long()
        net.zero_grad(set_to_none=True)
        loss = F.cross_entropy(
            net(tokens[:, :64].contiguous()).view(-1, 256), tokens[:, 1:].flatten()
        )
        loss.backward()
        for role, gradients in samples.items():
            # Keep centers separate from the two phase derivatives.
            ps = [
                net.get_submodule(name).atoms.p
                for name in sites
                if name.endswith("." + role)
            ]
            g = torch.cat([p.grad for p in ps])
            gradients.append(g[:, 1:].abs())
    for h in hooks:
        h.remove()
    if len(activations) != 3 * BATCHES:
        raise ValueError("missing block observations")
    return samples, activations, hashlib.sha256(order.numpy().tobytes()).hexdigest()


def measure(label, up, down, seed, train):
    import torch

    from scripts import split_ffn_init as init
    from scripts.split_models import build

    cfg = count.configuration({"mult": up, "seed": seed, "setting": "fixed"})
    model, sites = build(cfg, "cpu")
    if up != down:
        other, _ = build(dict(cfg, mult=down), "cpu")
        for b, t in zip(model.blocks, other.blocks, strict=True):
            b.down = t.down
    initial = init.fingerprints(model, sites)
    observations, act, order = grid_values(model, sites, train, cfg)
    if initial != init.fingerprints(model, sites):
        raise ValueError("parameters changed")
    fingerprint = hashlib.sha256(
        json.dumps(initial, sort_keys=True).encode()
    ).hexdigest()
    for role, m, num in (("up", up, 4), ("down", down, 1)):
        amp = math.sqrt(num / (3 * m))
        points = [
            model.get_submodule(name).atoms.p.detach()
            for name in sites
            if name.endswith("." + role)
        ]
        if len(points) != 3 or any(p.shape != (256 * m, 5) for p in points):
            raise ValueError("unexpected projection dimensions")
        p = torch.cat(points)
        a = float(p[0, 0].abs())
        if (
            not math.isclose(a, amp, rel_tol=1e-6)
            or p[:, [2, 4]].count_nonzero()
            or (p[:, 0].abs() != a).any()
        ):
            raise ValueError("unexpected balanced grid")
        g = torch.stack(observations[role]).double()
        h = g[:, :, [0, 2]]
        r = (h + EPS) / (h + EPS + ETA * LAM * a * a)
        ceiling = cap(h / a)
        if not torch.isfinite(g).all() or not torch.equal(r >= 0.5, ceiling >= a):
            raise ValueError("threshold disagreement")
        coord = (r >= 0.5).double()
        geometry = (g + EPS >= ETA * LAM * a * a).double()
        quant = ceiling.flatten().quantile(
            torch.tensor([0.30, 0.20, 0.10], dtype=torch.float64)
        )
        rates = coord.mean(dim=(1, 2))
        yield {
            "case": label,
            "up": up,
            "down": down,
            "seed": seed,
            "role": role,
            "amplitude": a,
            "n": h.numel(),
            "coverage": float(coord.mean()),
            "first": float(rates[0]),
            "batch_min": float(rates.min()),
            "batch_max": float(rates.max()),
            "out_center": float(coord[:, :, 0].mean()),
            "in_center": float(coord[:, :, 1].mean()),
            "mean_ratio": float(r.mean()),
            "geometry_coverage": float(geometry.mean()),
            "a70": float(quant[0]),
            "a80": float(quant[1]),
            "a90": float(quant[2]),
            "branch_rms": statistics.mean(act),
            "first_rms": statistics.mean(act[:3]),
            "order": order,
            "initial": fingerprint,
        }


def main():
    import numpy as np
    import torch

    from scripts import run_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    parent = json.loads((width.REPO / width.REGISTRY / (PARENT + ".json")).read_text())[
        "protocol"
    ]
    s = parent["source_hashes"]
    target = json.loads((width.REPO / width.ORIGINAL).read_text())["protocol"][
        "sha256"
    ]["train"]
    if (
        count.sha(args.train) != target
        or count.sha(count.__file__) != s["consumer"]
        or run_split.source()
        != {"torchcst": s["runtime"], "runner": s["runner"], "protocol": s["protocol"]}
    ):
        raise ValueError("wrong source or train bytes")
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    rows = []

    def append(case, up, down, seed):
        nonlocal writer
        pair = list(measure(case, up, down, seed, train))
        if not rows:
            writer = csv.DictWriter(
                handle, fieldnames=list(pair[0]), lineterminator="\n"
            )
            writer.writeheader()
        rows.extend(pair)
        writer.writerows(pair)
        handle.flush()
        print(
            case,
            up,
            down,
            seed,
            [(round(r["coverage"], 4), round(r["a80"], 4)) for r in pair],
            flush=True,
        )

    writer = None
    with args.output.open("x", newline="") as handle:
        for m in count.MULTIPLES:
            for seed in count.SEEDS:
                append("original", m, m, seed)
        fan = recommend(rows)
        print("Estimated fan-in", fan, flush=True)
        for case, up, down in checks(fan):
            for seed in FRESH:
                append(case, up, down, seed)
        # Post-hoc sensitivity check using the same additional seeds.
        up, down = recommend(rows, 90)
        for seed in FRESH:
            append("strict", 4 * up, max(4, down), seed)


if __name__ == "__main__":
    main()

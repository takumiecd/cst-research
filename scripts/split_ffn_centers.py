"""Read the two center coordinates from completed count26 fits, entirely on CPU."""

import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import torch
from torchcst._backends.torch.updates.fourier_power import diagonal


def read(path):
    return json.loads(path.read_text())


def measure(p, v, shape, t, g, penalty):
    # For positive movement penalty this is the next proposal's denominator.
    vscale = -math.expm1(t * math.log(g["betas"][1]))
    h = (v.double() / vscale).sqrt() + g["eps"]
    a = p[:, 0].double().abs()
    d = diagonal(p.double(), *shape)
    q = g["lr"] * penalty
    ratio = h / (h + q * d)
    factors = diagonal(
        torch.cat((torch.ones_like(p[:, :1]), p[:, 1:]), 1).double(), *shape
    )[:, [1, 3]]
    centers = ratio[:, [1, 3]]
    boundary = (h[:, [1, 3]] / (q * factors)).sqrt()
    kept = centers >= 0.5
    if not (torch.isfinite(ratio).all() and torch.equal(kept, a[:, None] <= boundary)):
        raise ValueError("invalid metric or boundary")
    n = centers.numel()
    row = {
        "n": n,
        "a50": a.median().item(),
        "a_rms": a.square().mean().sqrt().item(),
        "a90": a.quantile(0.90).item(),
        "kept": int(kept.sum()),
        "both": int(kept.all(dim=1).sum()),
        "either": int(kept.any(dim=1).sum()),
        "ratio": centers.mean().item(),
        "geometry": (ratio[:, 1:] >= 0.5).double().mean().item(),
        "cap20": boundary.flatten().quantile(0.2).item(),
    }
    for label, lo, hi in (
        ("small", 0, 0.1),
        ("medium", 0.1, 0.2),
        ("large", 0.2, 0.4),
        ("high", 0.4, math.inf),
    ):
        vals = kept[(a >= lo) & (a < hi)]
        row[label + "_n"] = vals.numel()
        row[label + "_kept"] = int(vals.sum())
    return row


def inspect_run(path, digest, steps):
    observed = hashlib.sha256((path / "final.pt").read_bytes()).hexdigest()
    if digest != observed or observed != read(path / "checked.json")["checkpoint"]:
        raise ValueError("checkpoint mismatch")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        x = torch.load(
            path / "final.pt", map_location="cpu", weights_only=True, mmap=True
        )
    if json.loads(json.dumps(x["metadata"], allow_nan=False)) != read(
        path / "result.json"
    ):
        raise ValueError("metadata mismatch")
    c = x["metadata"]["config"]
    opt = x["optimizer"]
    group = opt["param_groups"][1]
    mult = c["mult"]
    if (
        c["setting"] not in ("fixed", "rate", "penalty")
        or c["width"] != 256
        or mult not in (7, 14, 28, 56)
        or c["arm"] != "ffn"
        or c["seed"] not in (846007, 846008, 846009)
        or c["steps"] != steps
        or group["lr"] != (0.004 if c["setting"] == "rate" else 0.016)
        or c["penalty"] != (1 / 16 if c["setting"] == "penalty" else 1 / 64)
        or group["eps"] != 1e-8
        or opt["cst"]["split_fourier"]
        != {
            "transport_first": True,
            "transport_second": False,
            "movement_penalty": c["penalty"],
        }
    ):
        raise ValueError("wrong fit")
    mapping = dict(
        zip((e[0] for e in opt["cst"]["groups"][1]), group["params"], strict=True)
    )
    for role, widths in [("up", (1024, 256)), ("down", (256, 1024))]:
        ps = []
        vs = []
        for i in range(3):
            name = f"blocks.{i}.{role}.atom_state.atoms.p"
            state = opt["state"][mapping[name]]
            p = x["model"][name]
            v = state["exp_avg_sq"]
            if (
                int(state["step"]) != steps
                or p.shape != v.shape
                or p.shape != (mult * 256, 5)
            ):
                raise ValueError("wrong tensor")
            ps.append(p)
            vs.append(v)
        yield {
            "trial": int(path.name),
            "seed": c["seed"],
            "mult": mult,
            "role": role,
            "setting": c["setting"],
            **measure(torch.cat(ps), torch.cat(vs), widths, steps, group, c["penalty"]),
            "checkpoint": observed,
        }


def main():
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    steps = int(sys.argv[2])
    expected = json.loads(sys.argv[3])
    rows = [
        r
        for key, digest in expected.items()
        for r in inspect_run(root / f"{int(key):03d}", digest, steps)
    ]
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = s.getvalue()
    print("BEGIN-MEASUREMENTS")
    print(data, end="")
    print("END-MEASUREMENTS", hashlib.sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    main()

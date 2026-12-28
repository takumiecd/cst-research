"""Test FFN-only rate scaling on the pinned 4096-Atom decoder."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import split_width as width
from scripts.split_ffn_init import grouped_adam

STUDY = "split-ffn-lr-20261226"
SEED = 846007


def schedule():
    return [
        {"width": d, "rule": rule}
        for d in (512, 1024)
        for rule in ("paired", "eta_only")
    ]


def rates(d, rule):
    if rule not in ("base", "paired", "eta_only") or d not in (256, 512, 1024):
        raise ValueError("unregistered rate")
    s = d / 256
    k = 1.0 if rule == "base" else s**1.5
    return 0.001 / s, k, 1 / k if rule == "paired" else 1.0


def config(row, plan):
    d = row["width"]
    lr, factor, penalty = rates(d, row["rule"])
    cfg = next(
        r
        for r in plan("scale", "wiki")
        if r["width"] == d and r["arm"] == "ffn" and r["mult"] == 7
    )
    if (
        cfg["steps"] != 7680
        or not cfg["transport_first"]
        or cfg["transport_second"]
        or cfg["batch"] != 24
    ):
        raise ValueError("different training protocol")
    return dict(
        cfg,
        seed=SEED,
        lr=lr,
        penalty=penalty,
        mult=4096 // d,
        atom_scale=factor,
        rule=row["rule"],
    )


def train(core, cfg, data, out, device):
    def make(*args, **kwargs):
        return grouped_adam(*args, **kwargs, factor=cfg["atom_scale"])

    adapter = SimpleNamespace(__file__=core.torchcst.__file__, CSTAdam=make)
    with patch.object(core, "torchcst", adapter):
        core.train(cfg, data, out, device)


def ablate(core, ck, cfg, data, device):
    import numpy as np
    import torch

    m, sites = core.build(cfg, device)
    if len(sites) != 6 or set(sites.values()) != {4096}:
        raise ValueError("wrong Atom budget")
    atoms = {name: m.get_submodule(name).atoms.p for name in sites}
    initial = {k: v.detach().clone() for k, v in atoms.items()}
    m.load_state_dict(ck["model"], strict=True)
    saved = {k: v.detach().clone() for k, v in atoms.items()}
    x = torch.tensor(
        np.load(data / "validation.npy", allow_pickle=False),
        device=device,
        dtype=torch.long,
    )

    def ce():
        return core.evaluate(m, x[:-1].view(-1, 64), x[1:].view(-1, 64))["val_ce"]

    hits = [0] * 3

    def remove(i):
        def zero(_m, _x, y):
            hits[i] += 1
            return torch.zeros_like(y)

        return zero

    with torch.no_grad():
        for k, v in atoms.items():
            v.copy_(initial[k])
        reset = ce()
        for k, v in atoms.items():
            v.copy_(saved[k])
        handles = [
            b.down.register_forward_hook(remove(i)) for i, b in enumerate(m.blocks)
        ]
        try:
            removed = ce()
        finally:
            for h in handles:
                h.remove()
        restored = ce()
    if hits != [32] * 3 or abs(restored - ck["metadata"]["final"]["val_ce"]) > 1e-5:
        raise ValueError("restoration failed")
    return {"reset": reset, "removed": removed, "restored": restored}


def check(core, cfg, data, out, device):
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(
            out / "final.pt", weights_only=True, map_location="cpu", mmap=True
        )
    result = ck["metadata"]
    state = ck["optimizer"]
    groups = state["param_groups"]
    lrs = [cfg["lr"], cfg["lr"] * cfg["atom_scale"]]
    if (
        [g["lr"] for g in groups] != lrs
        or len(groups[1]["params"]) != 6
        or any(g["weight_decay"] != 0 for g in groups)
        or any(int(t["step"]) != cfg["steps"] for t in state["state"].values())
        or any(
            tuple(state["state"][p]["exp_avg"].shape) != (4096, 5)
            for p in groups[1]["params"]
        )
        or state["cst"]["split_fourier"]
        != {
            "movement_penalty": cfg["penalty"],
            "transport_first": True,
            "transport_second": False,
        }
    ):
        raise ValueError("invalid optimizer checkpoint")
    stats = ablate(core, ck, cfg, data, device)
    with (out / "final.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    core.write(
        out / "checked.json",
        {
            "rates": lrs,
            "checkpoint": digest,
            "steps": cfg["steps"],
            "penalty": cfg["penalty"],
            **stats,
        },
    )
    tail = json.loads((out / "tail.json").read_text())
    print(
        "VERIFIED",
        cfg["width"],
        cfg["rule"],
        result["final"]["val_ce"],
        tail["tail"]["val_ce"],
        stats["removed"],
        flush=True,
    )


def run(row, data, out, cpu_check=False):
    import torch

    import scripts

    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter")
    device = "cpu" if cpu_check else "cuda"
    if not cpu_check and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("unexpected GPU")
    with tempfile.TemporaryDirectory() as tmp:
        expected = width.stage(Path(tmp), True)
        scripts.__path__ = [str(Path(tmp) / "scripts"), *scripts.__path__]
        from scripts import run_split as core

        if core.source() != expected:
            raise ValueError("wrong runner")
        cfg = config(row, core.plan)
        if cpu_check:
            cfg["steps"] = 4
            cfg["width"] = 128
            cfg["heads"] = 4
            cfg["mult"] = 32
        train(core, cfg, data, out, device)
        width.score_tail(cfg, data, out, expected, device)
        check(core, cfg, data, out, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, choices=range(len(schedule())))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("evidence/flr26/runs"))
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.index is None:
        print(json.dumps(schedule()))
    else:
        run(
            schedule()[args.index],
            args.data,
            args.out / f"{args.index:03d}",
            args.cpu_check,
        )


if __name__ == "__main__":
    main()

"""Matched FFN trials on the unchanged explicit FP32 width runner."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

from scripts import split_ffn_lr as rate
from scripts import split_width as width

STUDY = "split-ffn-factorial-20261226"
SEEDS = (846007, 846008, 846009)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def row(d, seed, name, mult, eta, penalty):
    return {
        "width": d,
        "seed": seed,
        "rule": name,
        "mult": mult,
        "eta": eta,
        "penalty": penalty,
    }


def factorial(d, seed, name):
    if d not in (512, 1024) or name not in (
        "base",
        "eta_only",
        "lambda_only",
        "paired",
        "dense",
    ):
        raise ValueError("unknown factorial cell")
    lr, k, penalty = rate.rates(d, "paired")
    if name == "dense":
        return row(d, seed, name, 0, 0, 0)
    return row(
        d,
        seed,
        name,
        4096 // d,
        lr * k if name in ("paired", "eta_only") else lr,
        penalty if name in ("paired", "lambda_only") else 1.0,
    )


def schedule():
    rows = []
    for d in (1024, 512):
        rows.append(factorial(d, SEEDS[0], "lambda_only"))
        rows.append(factorial(d, SEEDS[1], "dense"))
    for j, seed in enumerate(SEEDS[1:]):
        for d in (1024, 512) if j == 0 else (512, 1024):
            names = ("paired", "base", "eta_only", "lambda_only")
            for name in names if j == 0 else reversed(names):
                rows.append(factorial(d, seed, name))
    return rows


def config(item, plan, smoke=False):
    d, m = item["width"], item["mult"]
    if d not in (128, 256, 512, 1024) or type(m) is not int or not 0 <= m <= 4 * d:
        raise ValueError("invalid width or count")
    arm = "ffn" if m else "dense"
    if m and not (0 < item["eta"] < 1 and 0 <= item["penalty"] <= 10):
        raise ValueError("invalid Atom setting")
    lr = 0.001 * min(1.0, 256 / d)
    cfg = next(
        v
        for v in plan("scale", "wiki")
        if v["arm"] == arm and v["width"] == d and v["mult"] == (7 if m else 0)
    )
    if (
        cfg["steps"] != 7680
        or cfg["batch"] != 24
        or not cfg["transport_first"]
        or cfg["transport_second"]
    ):
        raise ValueError("unexpected schedule")
    cfg.update(
        lr=lr,
        seed=item["seed"],
        mult=m,
        penalty=item["penalty"],
        atom_scale=item["eta"] / lr,
        rule=item["rule"],
    )
    if smoke:
        cfg.update(steps=4, width=128, heads=4, mult=min(m, 32))
    return cfg


def verify(core, cfg, data, out, device):
    import numpy as np
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(
            out / "final.pt", weights_only=True, mmap=True, map_location="cpu"
        )
    result = ck["metadata"]
    opt = ck["optimizer"]
    groups = opt["param_groups"]
    n = cfg["mult"] * cfg["width"]
    rates = [cfg["lr"]] + ([cfg["lr"] * cfg["atom_scale"]] if n else [])
    model, sites = core.build(cfg, device)
    if (
        sites != result["sites"]
        or len(sites) != (6 if n else 0)
        or any(k != n for k in sites.values())
        or result["atom_params"] != 30 * n
        or [g["lr"] for g in groups] != rates
        or any(g["weight_decay"] != 0 for g in groups)
        or len(opt["state"]) != len(list(model.parameters()))
        or any(int(h["step"]) != cfg["steps"] for h in opt["state"].values())
    ):
        raise ValueError("wrong tables, state, decay or rates")
    if n and (
        opt["cst"]["split_fourier"]
        != {
            "movement_penalty": cfg["penalty"],
            "transport_first": True,
            "transport_second": False,
        }
        or len(groups[1]["params"]) != 6
        or any(
            tuple(opt["state"][i][k].shape) != (n, 5)
            for i in groups[1]["params"]
            for k in ("exp_avg", "exp_avg_sq")
        )
    ):
        raise ValueError("wrong Atom optimizer")
    ordinary, ffn = hashlib.sha256(), hashlib.sha256()
    for name, p in model.named_parameters():
        target = ffn if ".up." in name or ".down." in name else ordinary
        target.update(name.encode())
        target.update(p.detach().cpu().numpy().tobytes())
    params = {
        name: p
        for name, p in model.named_parameters()
        if ".up." in name or ".down." in name
    }
    initial = {k: p.detach().clone() for k, p in params.items()}
    if len(params) != 6:
        raise ValueError("wrong FFN sites")
    model.load_state_dict(ck["model"], strict=True)
    final = {k: p.detach().clone() for k, p in params.items()}
    x = torch.tensor(
        np.load(data / "validation.npy", allow_pickle=False),
        device=device,
        dtype=torch.long,
    )

    def ce():
        return core.evaluate(model, x[:-1].view(-1, 64), x[1:].view(-1, 64))["val_ce"]

    with torch.no_grad():
        for k, p in params.items():
            p.copy_(initial[k])
        reset = ce()
        for k, p in params.items():
            p.copy_(final[k])
        hooks = [
            b.down.register_forward_hook(lambda _m, _x, y: torch.zeros_like(y))
            for b in model.blocks
        ]
        try:
            removed = ce()
        finally:
            for hook in hooks:
                hook.remove()
        restored = ce()
    prefix = result["final"]["val_ce"]
    if not math.isfinite(reset + removed + restored) or abs(restored - prefix) > 1e-5:
        raise ValueError("ablation restoration failed")
    tail = json.loads((out / "tail.json").read_text())["tail"]["val_ce"]
    metrics = {
        "checkpoint": digest(out / "final.pt"),
        "rates": rates,
        "steps": cfg["steps"],
        "penalty": cfg["penalty"],
        "reset": reset,
        "removed": removed,
        "restored": restored,
        "ordinary": ordinary.hexdigest(),
        "ffn": ffn.hexdigest(),
    }
    core.write(out / "checked.json", metrics)
    print(
        "VERIFIED",
        cfg["width"],
        cfg["seed"],
        cfg["rule"],
        n,
        prefix,
        tail,
        reset - prefix,
        removed - prefix,
        flush=True,
    )


def run(item, data, out, smoke=False):
    import torch

    import scripts

    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter")
    device = "cpu" if smoke else "cuda"
    if not smoke and (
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
            raise ValueError("runtime verification failed")
        cfg = config(item, core.plan, smoke)
        rate.train(core, cfg, data, out, device)
        width.score_tail(cfg, data, out, expected, device)
        verify(core, cfg, data, out, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--index", type=int)
    parser.add_argument("--out", type=Path, default=Path("evidence/fc26/runs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if not all(c.isalnum() or c == "-" for c in args.study):
        parser.error("invalid study")
    spec = json.loads(
        (width.REPO / width.REGISTRY / (args.study + ".json")).read_text()
    )["protocol"]
    for p, h in spec["source_hashes"].items():
        if digest(width.REPO / p) != h:
            raise ValueError("source drift: " + p)
    rows = spec["plan"]
    if args.study == STUDY and rows != schedule():
        raise ValueError("unexpected factorial plan")
    if args.index is None:
        print(json.dumps(rows))
        return
    if not 0 <= args.index < len(rows):
        parser.error("invalid row")
    run(rows[args.index], args.data, args.out / f"{args.index:03d}", args.cpu_check)


if __name__ == "__main__":
    main()

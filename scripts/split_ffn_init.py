"""Reproduce step-zero FFN tables or a single paired D=256 Split Fourier fit.

The measured jobs used separate frozen launchers. This research-only replay
keeps the original training source immutable and records its own digest.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import split_width

PRIMARY = ("stock", "train_rms", "xavier", "he", "gelu", "per_unit")
FOLLOWUP = ("he_up", "he_down", "unique_pairs")
SPLIT = ("mix", "stock_locked", "mix_locked", "gelu_fan")
PENALTIES = {"off": 0.0, "tiny": 1e-10, "sixth": 1.0 / 6.0}


def schedule():
    """Stable replay index independent of the measured process order."""
    for seed in split_width.protocol()["seeds"]:
        for method in PRIMARY + FOLLOWUP:
            for factor in (1, 16):
                yield {"method": method, "factor": factor, "seed": seed}
    for seed in split_width.protocol()["seeds"]:
        yield {"method": "materialized", "factor": 1, "seed": seed}
        for method in ("stock", "he"):
            for label, strength in PENALTIES.items():
                if label == "sixth" and method == "stock":
                    continue
                for k in (1, 16):
                    yield {
                        "method": method,
                        "factor": k,
                        "seed": seed,
                        "penalty_variant": label,
                        "strength": strength,
                    }
    for seed in split_width.protocol()["seeds"]:
        for method in SPLIT:
            for factor in (1, 16):
                yield {"method": method, "factor": factor, "seed": seed}


def config(row):
    from scripts.run_split import plan

    cfg = next(
        r
        for r in plan("scale", "wiki")
        if r["width"] == 256 and r["arm"] == "ffn" and r["mult"] == 7
    )
    k = row["factor"]
    cfg.update(
        seed=row["seed"],
        atom_scale=k,
        penalty=row.get("strength", 1.0) / k,
        init_name=row["method"],
        replay_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if row["method"] == "materialized":
        cfg.update(arm="dense", mult=0)
    return cfg


def rms(t):
    return float(t.square().mean().sqrt())


def gelu_second(t):
    """E[GELU(t Z)^2] for a standard normal Z and exact GELU."""
    v = t * t
    r = v / (1.0 + v)
    return v * (
        0.25 + math.asin(r) / (2 * math.pi) + r / (math.pi * math.sqrt(1 + 2 * v))
    )


def gelu_amplitudes():
    """Match post-GELU RMS to one and residual RMS to the reference, at 7D."""
    lo, hi = 0.0, 4.0
    for _ in range(60):
        a = (lo + hi) / 2
        # One quarter of 4D hidden rows have one input, the rest have two.
        if (gelu_second(a) + 3 * gelu_second(math.sqrt(2) * a)) / 4 < 1:
            lo = a
        else:
            hi = a
    return (lo + hi) / 2, math.sqrt(gelu_second(1 / math.sqrt(3)) / 21)


def unique_pairs(p, d, seed):
    """Preserve degrees and signs, changing the last two cycles of input indices."""
    import torch

    cycle = p[:d, 3].clone()
    if (
        len(cycle.unique()) != d
        or p.shape != (7 * d, 5)
        or not torch.equal(p[: 3 * d, 1], p[4 * d :, 1])
        or any(not torch.equal(cycle, p[j * d : (j + 1) * d, 3]) for j in range(4))
    ):
        raise ValueError("expected the balanced 7D expansion")
    current = int((cycle == p[4 * d, 3]).nonzero().item())
    if any(
        not torch.equal(cycle.roll(-current), p[j * d : (j + 1) * d, 3])
        for j in (4, 5, 6)
    ):
        raise ValueError("second cycle changed")
    # Neither an offset nor its inverse can occur twice if each unordered
    # input pair should appear once. A half-cycle would be self-inverse.
    shifts = []
    gen = torch.Generator().manual_seed(seed)
    for offset in [current] + torch.randperm(d, generator=gen).tolist():
        if (
            offset
            and 2 * offset != d
            and offset not in shifts
            and d - offset not in shifts
        ):
            shifts.append(offset)
        if len(shifts) == 3:
            break
    if len(shifts) != 3:
        raise ValueError("insufficient distinct offsets")
    for j, shift in enumerate(shifts, 4):
        p[j * d : (j + 1) * d, 3].copy_(cycle.roll(-shift))


def calibrate(model, reference, tokens, method):
    """Calibrate in forward order and remove all hooks before training."""
    from torch.nn import functional as F

    targets = {}

    def observe(name):
        def capture(layer, args, out):
            targets[name] = rms(out)

        return capture

    def rescale(name):
        def adjust(layer, args, out):
            if method == "gelu" and name.endswith(".up"):
                lo, hi = 0.0, 8.0
                wanted = rms(args[0])
                for _ in range(25):
                    mid = (lo + hi) / 2
                    if rms(F.gelu(out * mid)) < wanted:
                        lo = mid
                    else:
                        hi = mid
                scale = (lo + hi) / 2
                error = abs(rms(F.gelu(out * scale)) / wanted - 1.0)
            else:
                scale = targets[name] / rms(out)
                error = abs(rms(out * scale) / targets[name] - 1.0)
            if not math.isfinite(error) or error > 1e-4:
                raise ValueError("calibration failed")
            layer.atoms.p[:, 0].mul_(scale)
            return out * scale

        return adjust

    for net, action in [(reference, observe), (model, rescale)]:
        handles = []
        try:
            for name, layer in net.named_modules():
                if name.endswith((".up", ".down")):
                    handles.append(layer.register_forward_hook(action(name)))
            net(tokens)
        finally:
            for h in handles:
                h.remove()


def lock_first_cycle(model, sites):
    """Freeze all five coordinates of the first 4D Atoms before Adam sees gradients."""

    def mask(gradient):
        result = gradient.clone()
        result[:1024].zero_()
        return result

    for name in sites:
        model.get_submodule(name).atoms.p.register_hook(mask)


def construct(cfg, tokens=None):
    """Use only the first four 64-byte TRAIN contexts for the two calibrated methods."""
    import torch
    from torchcst._backends.torch.kernels.split_fourier import speed

    from scripts.split_models import build

    method = cfg["init_name"]
    if method == "materialized":
        if (cfg["arm"], cfg["mult"]) != ("dense", 0):
            raise ValueError("a materialized control is a Dense model")
        origin, names = construct(dict(cfg, init_name="stock", arm="ffn", mult=7))
        dense, sites = build(cfg, "cpu")
        with torch.no_grad():
            for n in names:
                dense.get_submodule(n).weight.copy_(
                    origin.get_submodule(n).dense_weight()
                )
        return dense, sites
    if method not in PRIMARY + FOLLOWUP + SPLIT:
        raise ValueError("unknown initialization")
    if (cfg["arm"], cfg["width"], cfg["expand"], cfg["mult"], cfg["layers"]) != (
        "ffn",
        256,
        4,
        7,
        3,
    ):
        raise ValueError("outside the measured FFN design")
    model, sites = build(cfg, "cpu")
    with torch.no_grad():
        if method in ("train_rms", "gelu"):
            if tokens is None or tokens.shape != (4, 64):
                raise ValueError("calibration requires four TRAIN contexts")
            ref, _ = build(dict(cfg, arm="dense", mult=0), "cpu")
            calibrate(model, ref, tokens, method)
        for i, name in enumerate(sites):
            layer = model.get_submodule(name)
            p = layer.atoms.p
            up = name.endswith(".up")
            if method == "he" or method == ("he_up" if up else "he_down"):
                p[:, 0].mul_(math.sqrt(6))
            elif method == "xavier":
                p[:, 0].mul_(
                    math.sqrt(
                        6 * layer.in_features / (layer.in_features + layer.out_features)
                    )
                )
            elif method == "per_unit" and up:
                rows = (p[:, 1] / speed(layer.out_features)).round().long()
                degree = torch.bincount(rows, minlength=layer.out_features)
                p[:, 0].copy_(p[:, 0].sign() / torch.sqrt(3.0 * degree[rows]))
            elif method == "unique_pairs" and up:
                unique_pairs(p, cfg["width"], 912062 + cfg["seed"] + i)
            elif method in ("mix", "mix_locked"):
                p[:1024, 0].mul_(1.25)
                p[1024:, 0].mul_(0.5)
            elif method == "gelu_fan":
                a, b = gelu_amplitudes()
                p[:, 0].copy_(p[:, 0].sign() * (a if up else b))
    if method.endswith("_locked"):
        lock_first_cycle(model, sites)
    return model, sites


def prepare(cfg, data):
    """Validate the training bytes. No labels or validation arrays enter initialization."""
    if cfg["init_name"] not in ("train_rms", "gelu"):
        return None
    import numpy as np
    import torch

    path = data / "train.npy"
    expected = json.loads((split_width.REPO / split_width.ORIGINAL).read_text())
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != expected["protocol"]["sha256"]["train"]
    ):
        raise ValueError("unexpected training data")
    return torch.from_numpy(np.load(path, allow_pickle=False)[:256]).long().view(4, 64)


def grouped_adam(params, *, model, lr, factor, **options):
    import torchcst

    atoms = [p for n, p in model.named_parameters() if n.endswith(".atoms.p")]
    ids = {id(p) for p in atoms}
    ordinary = [p for p in params if id(p) not in ids]
    if len(ids) != 6 or len(ordinary) + 6 != len(list(model.parameters())):
        raise ValueError("unexpected parameter partition")
    return torchcst.CSTAdam(
        [{"params": ordinary, "lr": lr}, {"params": atoms, "lr": lr * factor}],
        model=model,
        lr=lr,
        **options,
    )


def train_one(cfg, data, out, device):
    """Only the local consumer's two factory bindings are replaced for the fit."""
    from scripts import run_split as run
    from scripts.split_models import build

    def initialized(c, dev):
        model, sites = construct(c, prepare(c, data))
        if dev == "cpu":
            return model, sites
        cuda, actual = build(c, dev)
        if sites != actual:
            raise ValueError("site mismatch")
        cuda.load_state_dict(model.state_dict(), strict=True)
        if c["init_name"].endswith("_locked"):
            lock_first_cycle(cuda, actual)
        return cuda, sites

    def optimizer(*args, **kw):
        return grouped_adam(*args, factor=cfg["atom_scale"], **kw)

    adapter = SimpleNamespace(__file__=run.torchcst.__file__, CSTAdam=optimizer)
    with (
        patch.object(run, "build", initialized),
        patch.object(run, "torchcst", adapter),
    ):
        run.train(cfg, data, out, device)


def fingerprints(model, sites):
    if not sites:
        return {
            n: hashlib.sha256(m.weight.detach().cpu().numpy().tobytes()).hexdigest()
            for n, m in model.named_modules()
            if n.endswith((".up", ".down"))
        }
    return {
        n: hashlib.sha256(
            model.get_submodule(n).atoms.p.detach().cpu().numpy().tobytes()
        ).hexdigest()
        for n in sites
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("evidence/init-replay"))
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--train", action="store_true", help="Run one fit on CUDA.")
    task.add_argument(
        "--score-tail",
        action="store_true",
        help="Reload this replay on CUDA and evaluate both slices.",
    )
    a = parser.parse_args()
    rows = list(schedule())
    if a.index is None:
        if a.train or a.score_tail:
            parser.error("select one --index")
        for i, row in enumerate(rows):
            print(json.dumps(dict(index=i, **row)))
        return
    if not 0 <= a.index < len(rows):
        parser.error("invalid index")

    import torch

    from scripts.run_split import source

    torch.set_num_threads(1)
    hashes = split_width.protocol()["source_hashes"]
    expected = {
        "protocol": hashes["original"],
        "runner": hashes["auto"],
        "torchcst": hashes["runtime"],
    }
    if source() != expected:
        raise ValueError("unexpected runner, protocol or runtime")
    cfg = config(rows[a.index])
    dest = a.out / f"{a.index:03d}"
    if a.train:
        train_one(cfg, a.data, dest, "cuda")
    elif a.score_tail:
        split_width.score_tail(cfg, a.data, dest, expected)
    else:
        model, sites = construct(cfg, prepare(cfg, a.data))
        print(json.dumps({"config": cfg, "tables": fingerprints(model, sites)}))


if __name__ == "__main__":
    main()

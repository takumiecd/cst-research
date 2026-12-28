"""Paired FFN-only steps from initialization and a saved Adam state, without changing a checkpoint."""

import argparse
import copy
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

from scripts import split_ffn_dynamics as early
from scripts import split_ffn_matrix as fits
from scripts import split_width as width
from scripts.split_ffn_init import grouped_adam

STUDY = "split-ffn-endpoint-20261226"
REPEATS = 3


def pairs(train, steps, seed, order, batch=24):
    """Continue the original sampler and verify the exact consumed prefix."""
    import torch

    generator = torch.Generator().manual_seed(63000 + seed)
    sample = torch.randint(len(train) - 64, (steps, batch), generator=generator)
    if hashlib.sha256(sample.numpy().tobytes()).hexdigest() != order:
        raise ValueError("earlier sampler did not match")
    seen = set()
    result = []
    for offset in range(100):
        starts = torch.randint(len(train) - 64, (batch,), generator=generator)
        idx = starts[:, None] + torch.arange(65)
        ids = set(idx.flatten().tolist())
        if len(ids) != batch * 65 or not ids.isdisjoint(seen):
            continue
        seen.update(ids)
        z = train[idx].long()
        result.append((offset, z[:, :64].contiguous(), z[:, 1:].contiguous()))
        if len(result) == 2 * REPEATS:
            return list(zip(result[::2], result[1::2], strict=True))
    raise ValueError("could not find disjoint train windows")


def state(core, cfg, ck, device):
    import torch

    model, sites = core.build(cfg, device)
    if sites:
        opt = grouped_adam(
            model.parameters(),
            model=model,
            lr=cfg["lr"],
            factor=cfg["atom_scale"],
            movement_penalty=cfg["penalty"],
            transport_first=cfg["transport_first"],
            transport_second=cfg["transport_second"],
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    if ck is not None:
        model.load_state_dict(ck["model"], strict=True)
        # Some Adam step tensors stay on the CPU even when the model is on CUDA.
        # A fresh copy keeps all three probes at the very same saved step.
        opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
        stored = ck["optimizer"]
        current = opt.state_dict()
        if (
            set(current["state"]) != set(stored["state"])
            or current.get("cst") != stored.get("cst")
            or [g["lr"] for g in opt.param_groups]
            != [g["lr"] for g in stored["param_groups"]]
        ):
            raise ValueError("state reload failed")
        for i, h in current["state"].items():
            if int(h["step"]) != cfg["steps"] or any(
                not torch.equal(h[k].cpu(), stored["state"][i][k].cpu())
                for k in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("optimizer moment or step changed")
    return model, opt


def step(core, cfg, ck, device, pair):
    import torch
    from torch.nn import functional as F

    model, opt = state(core, cfg, ck, device)
    adam_step = cfg["steps"] if ck is not None else 0
    tables = {n: p for n, p in model.named_parameters() if ".up." in n or ".down." in n}
    if len(tables) != 6:
        raise ValueError("wrong FFN layout")
    before = {n: p.detach().clone() for n, p in tables.items()}

    def forward(x, y):
        ins, outs, handles = [], [], []

        def save(buf):
            def hook(_m, _x, v):
                buf.append(v.detach())

            return hook

        for b in model.blocks:
            handles.extend(
                (
                    b.ln2.register_forward_hook(save(ins)),
                    b.down.register_forward_hook(save(outs)),
                )
            )
        try:
            ce = F.cross_entropy(model(x).reshape(-1, 256), y.flatten())
        finally:
            for h in handles:
                h.remove()
        if len(ins) != 3 or len(outs) != 3:
            raise ValueError("capture failed")
        return ce, ins, outs

    (i, x, y), (j, a, b) = pair
    x, y, a, b = (v.to(device) for v in (x, y, a, b))
    with torch.no_grad():
        second, ins2, outs2 = forward(a, b)
    first, ins, outs = forward(x, y)
    first.backward()
    for n, p in model.named_parameters():
        if n not in tables:
            p.grad = None
    with torch.no_grad():
        estimates = early.proposal(opt, tables, cfg, adam_step + 1)
        weights = early.weight(model, tables, cfg["width"])
    opt.step()

    def rms(z):
        return z.square().mean().sqrt()

    def mean(zs):
        return float(torch.stack(list(zs)).mean())

    def changes(inputs, outputs):
        return mean(
            rms(block.down(F.gelu(block.up(v))) - z)
            for block, v, z in zip(model.blocks, inputs, outputs, strict=True)
        )

    with torch.no_grad():
        for n, p in model.named_parameters():
            if int(opt.state.get(p, {}).get("step", 0)) != adam_step + int(n in tables):
                raise ValueError("unexpected optimizer step")
        second_after = F.cross_entropy(model(a).reshape(-1, 256), b.flatten())
        stats = {
            "at": adam_step,
            "offset": i,
            "next_offset": j,
            "train_ce": float(first.detach()),
            "next_ce": float(second),
            "next_gain": float(second - second_after),
            "rms": mean(rms(z) for z in outs),
            "change": changes(ins, outs),
            "next_rms": mean(rms(z) for z in outs2),
            "next_change": changes(ins2, outs2),
        }
        stats.update(
            early.statistics(
                before,
                tables,
                estimates,
                weights,
                early.weight(model, tables, cfg["width"]),
            )
        )
        if cfg["arm"] == "ffn":
            stats.update(
                amplitude_initial=mean(rms(before[n][:, 0]) for n in tables),
            )
    if not all(map(math.isfinite, stats.values())):
        raise ValueError("nonfinite probe")
    return stats


def observe(core, train, path, digest, device):
    import torch

    start = time.monotonic()
    if fits.digest(path) != digest:
        raise ValueError("checkpoint hash mismatch")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = ck["metadata"]
    cfg = meta["config"]
    if (
        meta["source"] != core.source()
        or cfg["steps"] != (7680 if device == "cuda" else 4)
        or cfg["batch"] != 24
    ):
        raise ValueError("unexpected checkpoint")
    batches = pairs(train, cfg["steps"], cfg["seed"], meta["order"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = [
        step(core, cfg, state, device, batch)
        for state in (None, ck)
        for batch in batches
    ]
    trace = early.trace(
        core,
        cfg,
        device,
        train,
        meta["order"],
        **({"points": (1, 2, 3)} if device == "cpu" else {}),
    )
    if fits.digest(path) != digest:
        raise ValueError("checkpoint changed")
    return {
        "checkpoint": digest,
        "config": cfg,
        "order": meta["order"],
        "measurements": rows,
        "trace": trace,
        "peak_allocated": torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
        "peak_reserved": torch.cuda.max_memory_reserved() if device == "cuda" else None,
        "diagnostic_seconds": time.monotonic() - start,
    }


def run(train, folder, out, smoke=False):
    import numpy as np
    import torch

    import scripts

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter")
    device = "cpu" if smoke else "cuda"
    if not smoke and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("unexpected GPU")
    if smoke:
        plan = [
            {
                "folder": k,
                "checkpoint": json.loads((folder / k / "checked.json").read_text())[
                    "checkpoint"
                ],
            }
            for k in ("0", "1")
        ]
    else:
        spec = json.loads(
            (width.REPO / width.REGISTRY / (STUDY + ".json")).read_text()
        )["protocol"]
        for p, h in spec["source_hashes"].items():
            if fits.digest(width.REPO / p) != h:
                raise ValueError("diagnostic source drift")
        plan = spec["plan"]
    with tempfile.TemporaryDirectory() as tmp:
        expected = width.stage(Path(tmp), True)
        scripts.__path__ = [str(Path(tmp) / "scripts"), *scripts.__path__]
        from scripts import run_split as core

        if (
            core.source() != expected
            or fits.digest(train)
            != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
        ):
            raise ValueError("wrong runtime or train set")
        data = torch.from_numpy(np.load(train, allow_pickle=False))
        out.mkdir(parents=True, exist_ok=False)
        core.write(
            out / "verified.json",
            {
                "source": expected,
                "train": fits.digest(train),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name() if device == "cuda" else device,
            },
        )
        for i, row in enumerate(plan):
            result = observe(
                core,
                data,
                folder / row["folder"] / "final.pt",
                row["checkpoint"],
                device,
            )
            core.write(out / f"{i:03d}.json", result)
            print(
                "VERIFIED",
                i,
                row["folder"],
                result["config"]["width"],
                result["config"]["rule"],
                result["measurements"][-1]["change"],
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/train.npy"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu-check", action="store_true")
    a = p.parse_args()
    run(a.train, a.folder, a.out, a.cpu_check)


if __name__ == "__main__":
    main()

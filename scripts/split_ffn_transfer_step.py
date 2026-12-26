"""Check the finite FFN-only Adam step against a frozen first-order prediction."""

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

from scripts import split_ffn_grid_probe as probe
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_transfer as predict
from scripts import split_width as width


def schedule():
    rows = []
    for tag, seeds, widths, mults in (
        ("holdout", predict.EXTRA, predict.UNSEEN_D, predict.UNSEEN_M),
        ("grid", probe.SEEDS, (256, 512, 1024), (28, 56, 112)),
    ):
        for seed in seeds:
            for d in widths:
                for m in (0, *mults):
                    eta, penalty = predict.rates(d, m) if m else (0.001 * 256 / d, 0)
                    rows.append(fits.row(d, seed, tag, m, eta, penalty))
    return rows


def measure(item, core, train, device):
    import torch
    from torch.nn import functional as F

    from scripts.split_ffn_count_probe import training_batches
    from scripts.split_ffn_init import grouped_adam

    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    d, m, seed, eta, k = [item[t] for t in ("width", "mult", "seed", "eta", "penalty")]
    cfg = {
        "task": "wiki",
        "steps": 7680,
        "batch": 24,
        "seed": seed,
        "width": d,
        "mult": m,
        "arm": "ffn" if m else "dense",
        "heads": d // 32,
        "layers": 3,
        "expand": 4,
    }
    batch, order = training_batches(cfg, train)
    rows = [tuple(z.to(device) for z in batch(i)) for i in range(2)]
    model, sites = core.build(cfg, device)
    if (m and (len(sites) != 6 or set(sites.values()) != {m * d})) or (not m and sites):
        raise ValueError("sites")

    def ce(i):
        x, y = rows[i]
        return F.cross_entropy(model(x).reshape(-1, 256), y.flatten())

    params = [p for n, p in model.named_parameters() if ".up." in n or ".down." in n]
    if len(params) != 6:
        raise ValueError("expected 6 FFN tables")
    old = [p.detach().clone() for p in params]
    if m:
        lr = 0.001 * 256 / d
        opt = grouped_adam(
            model.parameters(),
            model=model,
            lr=lr,
            factor=eta / lr,
            movement_penalty=k,
            transport_first=True,
            transport_second=False,
        )
    else:
        opt = torch.optim.Adam(params, lr=eta)
    with torch.no_grad():
        before = float(ce(1))
    ins, outs, handles = [], [], []

    def store(buf):
        def capture(_m, _x, y):
            buf.append(y.detach())

        return capture

    for block in model.blocks:
        handles.append(block.ln2.register_forward_hook(store(ins)))
        handles.append(block.down.register_forward_hook(store(outs)))
    try:
        raw = ce(0)
        raw.backward()
    finally:
        for h in handles:
            h.remove()
    for n, p in model.named_parameters():
        if ".up." not in n and ".down." not in n:
            p.grad = None
    if len(ins) != 3 or len(outs) != 3:
        raise ValueError("expected 3 FFNs")
    grads = [p.grad.detach().clone() for p in params]
    opt.step()
    if len(opt.state) != 6:
        raise ValueError("only FFN parameters may change")
    with torch.no_grad():
        errs = []
        same = []
        for p, x, g in zip(params, old, grads, strict=True):
            denom = g.abs() + 1e-8
            if m:
                if x[:, [2, 4]].count_nonzero():
                    raise ValueError("nonzero initial angle")
                metric = x[:, :1].square().expand_as(g).clone()
                metric[:, 0] = 1
                denom = denom + eta * k * metric
                same.append((p[:, [1, 3]] == x[:, [1, 3]]).float().mean())
            ref = x - eta * g / denom
            torch.testing.assert_close(p, ref, atol=2e-6, rtol=2e-6)
            errs.append((p - ref).abs().max())
            state = opt.state[p]
            if int(state["step"]) != 1 or any(
                not z.isfinite().all()
                for z in (p, state["exp_avg"], state["exp_avg_sq"])
            ):
                raise ValueError("invalid Adam state")
        delta = [
            b.down(F.gelu(b.up(v))) - z
            for b, v, z in zip(model.blocks, ins, outs, strict=True)
        ]
        initial = float(torch.stack([z.square().mean().sqrt() for z in outs]).mean())
        change = float(torch.stack([z.square().mean().sqrt() for z in delta]).mean())
        after = float(ce(1))
        sync()
    if not math.isfinite(change + before + after + initial):
        raise ValueError("measurement not finite")
    return {
        **item,
        "order": order,
        "initial": initial,
        "change": change,
        "next_before": before,
        "next_gain": before - after,
        "max_step_error": float(torch.stack(errs).max()),
        "center_unchanged": float(torch.stack(same).mean()) if m else None,
        "peak_allocated": torch.cuda.max_memory_allocated() if cuda else None,
        "peak_reserved": torch.cuda.max_memory_reserved() if cuda else None,
    }


def run(rows, train, out, device):
    import numpy as np
    import torch

    import scripts

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("unexpected GPU")
    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("fresh interpreter required")
    with tempfile.TemporaryDirectory() as tmp:
        expected = width.stage(Path(tmp), True)
        scripts.__path__ = [str(Path(tmp) / "scripts"), *scripts.__path__]
        from scripts import run_split as core

        if (
            core.source() != expected
            or fits.digest(train)
            != json.loads(core.SPEC.read_text())["protocol"]["sha256"]["train"]
        ):
            raise ValueError("wrong data or code")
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
        for i, x in enumerate(rows):
            t = time.monotonic()
            v = measure(x, core, data, device)
            v["diagnostic_seconds"] = time.monotonic() - t
            core.write(out / f"{i:03d}.json", v)
            print(
                "VERIFIED",
                i,
                x["width"],
                x["seed"],
                x["mult"],
                v["change"],
                v["next_gain"],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    a = parser.parse_args()
    if a.out is None:
        print(json.dumps(schedule()))
        return
    if a.cpu_check:
        rows = [
            x
            for x in schedule()
            if x["width"] == 256
            and x["seed"] == probe.SEEDS[0]
            and x["mult"] in (0, 28, 112)
        ]
    else:
        spec = json.loads(
            (width.REPO / width.REGISTRY / (predict.STUDY + ".json")).read_text()
        )["protocol"]
        for p, h in spec["source_hashes"].items():
            if fits.digest(width.REPO / p) != h:
                raise ValueError("training source drift")
        rows = spec["plan"]
        if rows != schedule():
            raise ValueError("different diagnostic settings")
    run(rows, a.train, a.out, "cpu" if a.cpu_check else "cuda")


if __name__ == "__main__":
    main()

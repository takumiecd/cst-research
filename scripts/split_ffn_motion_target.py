"""Invert the empirical first-motion curve for a Dense-derived target."""

import argparse
import json
import math
import statistics as st
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_count as count
from scripts import split_ffn_fixed as fixed
from scripts import split_ffn_prediction as p
from scripts import split_width as width


def inverse(target):
    if not math.isfinite(target) or target <= 0:
        raise ValueError("invalid positive RMS")
    scale, c = p.calibration()
    eta, lam = fixed.FIXED[0]
    y = (target / (eta * scale[eta * lam])) ** 2
    return 7 * 2 * y / ((1 - c) + math.sqrt((1 - c) ** 2 + 4 * c * y))


def dense(seed, train):
    import torch
    from torch.nn import functional as F

    from scripts import run_split as core
    from scripts import split_ffn_count_probe as probe
    from scripts import split_ffn_init as init

    cfg = count.configuration({"mult": 0, "seed": seed, "setting": "dense"})
    model, sites = core.build(cfg, "cpu")
    if sites or cfg["lr"] != 0.001:
        raise ValueError("unexpected Dense model")
    batch, order = probe.training_batches(cfg, train)
    x, y = batch(0)
    ins, outs, hooks = [], [], []

    def capture(store):
        def put(module, args, out):
            store.append(out.detach())

        return put

    for b in model.blocks:
        hooks.extend(
            [
                b.ln2.register_forward_hook(capture(ins)),
                b.down.register_forward_hook(capture(outs)),
            ]
        )
    try:
        F.cross_entropy(model(x).reshape(-1, 256), y.flatten()).backward()
    finally:
        for h in hooks:
            h.remove()
    params = [layer.weight for b in model.blocks for layer in (b.up, b.down)]
    if len(params) != 6:
        raise ValueError("wrong parameter set")
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    opt.step()
    with torch.no_grad():
        changes = [
            init.rms(b.down(F.gelu(b.up(v))) - z)
            for b, v, z in zip(model.blocks, ins, outs, strict=True)
        ]
        return {
            "seed": seed,
            "order": order,
            "initial": st.mean(init.rms(z) for z in outs),
            "change": st.mean(changes),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("dense", "target"))
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch

    from scripts import run_split as core
    from scripts import split_ffn_prediction_probe as probe

    spec = json.loads((width.REPO / width.REGISTRY / (p.STUDY + ".json")).read_text())[
        "protocol"
    ]
    if (
        count.sha(args.train) != spec["train_sha256"]
        or core.source() != spec["runtime"]
    ):
        raise ValueError("wrong training source")
    torch.set_num_threads(1)
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    if args.task == "dense":
        rows = [dense(s, train) for s in p.SEEDS]
        pred = inverse(st.mean(r["change"] for r in rows))
        print("Dense target in multiples of D", pred, "rounded", math.ceil(pred))
    else:
        ref = p.read(p.DOCS / (p.STUDY + "-dense.csv"))
        raw = math.ceil(inverse(st.mean(float(r["change"]) for r in ref)))
        # Largest integer multiple fitting the Dense FFN scalar budget.
        m = min(raw, 4 * 256 // 5)
        if raw != spec["dense_target_mult"] or m != spec["budget_mult"]:
            raise ValueError("unregistered target")
        rows = []
        with patch.object(p, "SETTINGS", fixed.FIXED):
            for s in p.SEEDS:
                rows.extend(probe.measure(m, s, train))
                print(m, s, rows[-1]["change"], flush=True)
    p.save(args.output, rows)


if __name__ == "__main__":
    main()

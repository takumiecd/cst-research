"""Isolate first-step decay on the training batch after the width runs started."""

import argparse
import json
from pathlib import Path

from scripts import split_4096 as study
from scripts.split_ffn_count import sha


def main():
    import numpy as np
    import torch
    import torchcst

    from scripts import run_split as core
    from scripts.split_ffn_count_probe import training_batches

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = json.loads(core.SPEC.read_text())["protocol"]
    if sha(args.train) != spec["sha256"]["train"]:
        raise ValueError("wrong training array")
    cfg = study.config(next(study.schedule()), core.plan)
    batch, order = training_batches(
        cfg, torch.from_numpy(np.load(args.train, allow_pickle=False))
    )
    x, y = batch(0)

    def step(optimizer, split=False, **options):
        model, sites = core.build(cfg, "cpu")
        tables = [model.get_submodule(n).atoms.p for n in sites]

        def values():
            return torch.cat([p.detach() for p in tables]), model.blocks[
                0
            ].v.weight.detach().clone()

        a, w = values()
        params = model.parameters()
        if split:
            ids = {id(t) for t in tables}
            params = [
                {"params": tables},
                {"params": [p for p in params if id(p) not in ids]},
            ]
        opt = optimizer(
            params,
            model=model,
            lr=cfg["lr"],
            movement_penalty=cfg["penalty"],
            **options,
        )
        loss = torch.nn.functional.cross_entropy(model(x).reshape(-1, 256), y.flatten())
        loss.backward()
        opt.step()
        p, v = values()
        groups = [
            (g["weight_decay"], g.get("amplitude_weight_decay"))
            for g in opt.param_groups
        ]
        print(optimizer.__name__, groups)
        return a, w, p, v

    print(order)
    a, w, p, v = step(torchcst.CSTAdam)
    for split in (False, True):
        for decay in (0, 0.01):
            opts = {"amplitude_weight_decay": decay} if decay else {}
            b, z, q, u = step(torchcst.CSTAdamW, split, **opts)
            if not torch.equal(a, b) or not torch.equal(w, z):
                raise ValueError("mismatched initial values")
            target = -cfg["lr"] * decay * a[:, 0]
            target_v = -cfg["lr"] * (0.01 if split else 0) * w
            torch.testing.assert_close(q[:, 1:], p[:, 1:], rtol=0, atol=1e-8)
            torch.testing.assert_close(q[:, 0] - p[:, 0], target, rtol=0, atol=4e-8)
            torch.testing.assert_close(u - v, target_v, rtol=0, atol=1e-8)
            print(
                "median relative amplitude difference",
                float(((q[:, 0] - p[:, 0]) / a[:, 0]).median()),
            )
            print(
                "max abs geometry and V differences",
                float((p[:, 1:] - q[:, 1:]).abs().max()),
                float((v - u).abs().max()),
            )


if __name__ == "__main__":
    main()

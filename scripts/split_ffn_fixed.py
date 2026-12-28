"""Check the previously used width-specific settings with no rate search."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_count as count
from scripts import split_ffn_prediction as pred
from scripts import split_width as width

FIXED = ((0.001, 1.0),)
WIDTH_SEED = 846016


def schedule():
    cfg = width.protocol()
    for d, eta in zip(cfg["widths"], cfg["rates"], strict=True):
        for arm in ("qk", "vo", "ffn"):
            yield d, arm, eta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("plan", "widths", "measure"))
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "plan":
        cal, grad = pred.calibration(), pred.small_gradients()
        pred.save(
            args.output, [pred.predict(m, *FIXED[0], cal, grad) for m in pred.BUDGETS]
        )
        return
    import numpy as np
    import torch

    from scripts import run_split as core
    from scripts import split_ffn_initial_transfer as transfer
    from scripts import split_ffn_prediction_probe as probe

    spec = json.loads(
        (width.REPO / width.REGISTRY / (pred.STUDY + ".json")).read_text()
    )["protocol"]
    if (
        count.sha(args.train) != spec["train_sha256"]
        or core.source() != spec["runtime"]
    ):
        raise ValueError("incorrect data or source")
    torch.set_num_threads(1)
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    rows = []
    if args.task == "widths":
        base = core.plan("scale", "wiki")
        for d, arm, eta in schedule():
            cfg = next(
                r
                for r in base
                if r["width"] == d and r["arm"] == arm and r["mult"] == 7
            )
            if cfg["penalty"] != 1:
                raise ValueError("unexpected movement cost")
            rows.extend(transfer.observe(dict(cfg, seed=WIDTH_SEED, lr=eta), train))
            print(d, arm, eta, flush=True)
    else:
        if (
            count.sha(pred.DOCS / (pred.STUDY + "-fixed-plan.csv"))
            != spec["fixed_plan_sha256"]
        ):
            raise ValueError("fixed forecast mismatch")
        with patch.object(pred, "SETTINGS", FIXED):
            for m in pred.BUDGETS:
                for seed in pred.SEEDS:
                    rows.extend(probe.measure(m, seed, train))
                    print(m, seed, rows[-1]["change"], flush=True)
    pred.save(args.output, rows)


if __name__ == "__main__":
    main()

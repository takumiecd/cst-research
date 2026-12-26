"""Raw paired count thresholds across widths, using frozen training gradients."""

import argparse
import json
from pathlib import Path

from scripts import split_ffn_backtest as bt
from scripts import split_ffn_count as count
from scripts import split_ffn_fixed as fixed
from scripts import split_ffn_prediction as pred
from scripts import split_width as width

ROLES = {"qk": ("q", "k"), "vo": ("v", "o"), "ffn": ("up", "down")}
SEEDS = (846016, 846017, 846018)


def counts(d, arm, rate, values):
    pair = ROLES[arm]
    result = {}
    for name, eta in (("logged", rate), ("constant", 0.001)):
        z = bt.screen(d, eta, 1.0, pair, values, (7, 7))
        result[name] = max(z["qk_" + role] for role in pair)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch

    from scripts import run_split as core
    from scripts import split_ffn_initial_transfer as transfer

    spec = json.loads(
        (width.REPO / width.REGISTRY / (pred.STUDY + ".json")).read_text()
    )["protocol"]
    if (
        count.sha(args.train) != spec["train_sha256"]
        or core.source() != spec["runtime"]
    ):
        raise ValueError("wrong training data or source")
    torch.set_num_threads(1)
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    prior = pred.read(pred.DOCS / (pred.STUDY + "-widths.csv"))
    base = core.plan("scale", "wiki")
    rows = []
    for seed in SEEDS:
        for d, arm, eta in fixed.schedule():
            if seed == fixed.WIDTH_SEED:
                g = [r for r in prior if r["arm"] == arm and int(r["width"]) == d]
            else:
                cfg = next(
                    r
                    for r in base
                    if r["width"] == d and r["arm"] == arm and r["mult"] == 7
                )
                g = list(transfer.observe(dict(cfg, seed=seed, lr=eta), train))
            u = {r["role"]: float(r["u50"]) for r in g}
            a, b = ROLES[arm]
            rows.append(
                {
                    "seed": seed,
                    "width": d,
                    "arm": arm,
                    "eta": eta,
                    "penalty": 1,
                    "role1": a,
                    "role2": b,
                    "u1": u[a],
                    "u2": u[b],
                    **counts(d, arm, eta, u),
                }
            )
        print(seed, flush=True)
    pred.save(args.output, rows)


if __name__ == "__main__":
    main()

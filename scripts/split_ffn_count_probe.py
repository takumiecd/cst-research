"""Measure FFN-only first moves at fixed inputs from two training batches."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from scripts import split_ffn_count as count
from scripts import split_ffn_init as init
from scripts import split_ffn_lambda as grid
from scripts.split_models import build
from scripts.split_width import ORIGINAL, REPO


def training_batches(cfg, train):
    """Regenerate the exact starts without reading either validation slice."""
    generator = torch.Generator().manual_seed(63000 + cfg["seed"])
    order = torch.randint(
        len(train) - 64, (cfg["steps"], cfg["batch"]), generator=generator
    )
    spans = order[:2, :, None] + torch.arange(65)
    if torch.isin(spans[0], spans[1]).any():
        raise ValueError("first and next batch share training bytes")
    values = train[spans].long()

    def batch(i):
        z = values[i]
        return z[:, :-1].contiguous(), z[:, 1:].contiguous()

    return batch, hashlib.sha256(order.numpy().tobytes()).hexdigest()


def measure(row, train):
    cfg = count.configuration(row)
    batch, order = training_batches(cfg, train)
    model, sites = build(cfg, "cpu")
    if len(sites) != 6:
        raise ValueError("expected three paired FFNs")
    tables = init.fingerprints(model, sites)
    before = {n: model.get_submodule(n).atoms.p.detach().clone() for n in sites}
    out_rms = []

    def capture(_, __, y):
        out_rms.append(init.rms(y.detach()))

    hooks = [block.down.register_forward_hook(capture) for block in model.blocks]
    try:
        with torch.no_grad():
            model(batch(0)[0])
            weights = {n: model.get_submodule(n).dense_weight() for n in sites}
    finally:
        for h in hooks:
            h.remove()
    stats = grid.first_metrics(cfg, model, batch)
    metrics = {}
    with torch.no_grad():
        for role in ("up", "down"):
            names = [n for n in sites if n.endswith("." + role)]
            a = torch.cat([before[n] for n in names])
            b = torch.cat([model.get_submodule(n).atoms.p for n in names])
            changes = [
                float(
                    (model.get_submodule(n).dense_weight() - weights[n]).norm()
                    / weights[n].norm()
                )
                for n in names
            ]
            metrics[role + "_amplitude"] = init.rms(a[:, 0])
            metrics[role + "_position_rms"] = init.rms((a - b)[:, 1:])
            metrics[role + "_relative_weight_change"] = statistics.mean(changes)
    return {
        **row,
        "order": order,
        "initial": hashlib.sha256(
            json.dumps(tables, sort_keys=True).encode()
        ).hexdigest(),
        "branch_rms": statistics.mean(out_rms),
        **stats,
        **metrics,
    }


def schedule():
    for row in count.schedule():
        if row["mult"]:
            yield row
    for key in ("penalty", "rate"):
        for seed in count.SEEDS:
            yield {"seed": seed, "mult": 7, "setting": key}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    expected = json.loads((REPO / ORIGINAL).read_text())["protocol"]["sha256"]
    if count.sha(args.train) != expected["train"]:
        raise ValueError("unexpected training bytes")
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    with args.output.open("x", newline="") as handle:
        for i, row in enumerate(schedule()):
            v = measure(row, train)
            if i == 0:
                writer = csv.DictWriter(handle, fieldnames=list(v), lineterminator="\n")
                writer.writeheader()
            writer.writerow(v)
            handle.flush()
            print(
                i,
                row,
                round(v["first_change"], 6),
                round(v["first_next_gain"], 6),
                flush=True,
            )


if __name__ == "__main__":
    main()

"""Score isolated first updates on the following disjoint training batch."""

import argparse
import csv
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from scripts import split_ffn_count_probe as probe
from scripts import split_ffn_fan7 as run


def measure(row, train):
    # First replay the same probe used in the count sweep.
    with patch.object(probe, "count", run), patch.object(probe, "build", run.build):
        result = probe.measure(row, train)

    cfg = run.configuration(row)
    batch, order = probe.training_batches(cfg, train)
    if order != result["order"]:
        raise ValueError("inconsistent sampling order")
    model, sites = run.build(cfg, "cpu")
    params = {n: model.get_submodule(n).atoms.p for n in sites}
    old = {n: p.detach().clone() for n, p in params.items()}
    # Compute one joint proposal, then replay subsets of that proposal.
    check = probe.grid.first_metrics(cfg, model, batch)
    new = {n: p.detach().clone() for n, p in params.items()}
    x, y = batch(1)

    @torch.no_grad()
    def ce(roles):
        for name, p in params.items():
            p.copy_(new[name] if name.rsplit(".", 1)[-1] in roles else old[name])
        return float(F.cross_entropy(model(x).reshape(-1, 256), y.flatten()))

    before = ce(())
    result["next_ce_before"] = before
    for role in ("up", "down"):
        result[role + "_gain"] = before - ce((role,))
    joint = before - ce(("up", "down"))
    if not all(
        math.isclose(joint, v, rel_tol=0, abs_tol=1e-6)
        for v in (check["first_next_gain"], result["first_next_gain"])
    ):
        raise ValueError("joint replay changed the gain")
    result["interaction"] = joint - result["up_gain"] - result["down_gain"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = json.loads((probe.REPO / probe.ORIGINAL).read_text())
    if run.count.sha(args.train) != spec["protocol"]["sha256"]["train"]:
        raise ValueError("unexpected training bytes")
    tokens = torch.from_numpy(np.load(args.train, allow_pickle=False))
    rows = [measure(r, tokens) for r in run.schedule()]
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

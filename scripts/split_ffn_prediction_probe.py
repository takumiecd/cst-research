"""First-step checks on new counts and seeds using only training bytes."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import run_split as core
from scripts import split_ffn_count as count
from scripts import split_ffn_count_probe as probe
from scripts import split_ffn_init as init
from scripts import split_ffn_prediction as pred
from scripts import split_width as width


def measure(m, seed, train):
    cfg = count.configuration({"mult": m, "seed": seed, "setting": "fixed"})
    model, sites = core.build(cfg, "cpu")
    params = {n: model.get_submodule(n).atoms.p for n in sites}
    before = {n: p.detach().clone() for n, p in params.items()}
    batch, order = probe.training_batches(cfg, train)
    x, y = batch(0)
    inputs, outputs, hooks = [], [], []

    def capture(buf):
        def record(module, args, value):
            buf.append(value.detach())

        return record

    for b in model.blocks:
        hooks.extend(
            [
                b.ln2.register_forward_hook(capture(inputs)),
                b.down.register_forward_hook(capture(outputs)),
            ]
        )
    try:
        F.cross_entropy(model(x).reshape(-1, 256), y.flatten()).backward()
    finally:
        for h in hooks:
            h.remove()
    if len(params) != 6 or len(inputs) != 3 or len(outputs) != 3:
        raise ValueError("expected three blocks")
    grad = {n: p.grad.detach().clone() for n, p in params.items()}
    for p in model.parameters():
        p.grad = None
    fingerprint = hashlib.sha256(
        json.dumps(init.fingerprints(model, sites), sort_keys=True).encode()
    ).hexdigest()
    for eta, lam in pred.SETTINGS:
        # Each AtomState can be owned by exactly one optimizer.
        model, new_sites = core.build(cfg, "cpu")
        if sites != new_sites:
            raise ValueError("site layout changed")
        params = {n: model.get_submodule(n).atoms.p for n in sites}
        for n, p in params.items():
            if not torch.equal(p, before[n]):
                raise ValueError("initial parameters changed")
            p.grad = grad[n].clone()
        opt = init.grouped_adam(
            model.parameters(),
            model=model,
            lr=0.001,
            factor=eta / 0.001,
            movement_penalty=lam,
            transport_first=True,
            transport_second=False,
        )
        opt.step()
        if len(opt.state) != 6:
            raise ValueError("only FFN should move")
        row = {
            "mult": m,
            "seed": seed,
            "eta": eta,
            "penalty": lam,
            "order": order,
            "initial": fingerprint,
            "branch_rms": statistics.mean(init.rms(v) for v in outputs),
        }
        with torch.no_grad():
            changes = [
                init.rms(b.down(F.gelu(b.up(v))) - z)
                for b, v, z in zip(model.blocks, inputs, outputs, strict=True)
            ]
            row["change"] = statistics.mean(changes)
            for role in ("up", "down"):
                names = [n for n in sites if n.endswith("." + role)]
                a = torch.cat([before[n] for n in names])
                g = torch.cat([grad[n] for n in names])
                after = torch.cat([params[n] for n in names])
                if a.shape != (3 * m * 256, 5) or a[:, [2, 4]].count_nonzero():
                    raise ValueError("unexpected Atom table")
                torch.testing.assert_close(
                    a[:, 0].abs(), torch.full_like(a[:, 0], pred.amplitude(m, role))
                )
                metric = a[:, 0:1].square().expand_as(a).clone()
                metric[:, 0] = 1
                expected = a - eta * g / (g.abs() + 1e-8 + eta * lam * metric)
                torch.testing.assert_close(after, expected, atol=2e-6, rtol=2e-6)
                # Directly measure the retained center motion from the optimizer.
                center = g[:, [1, 3]].double().abs()
                base = eta * center / (center + 1e-8)
                valid = base > 0
                ratio = (after[:, [1, 3]].double() - a[:, [1, 3]].double()).abs()[
                    valid
                ] / base[valid]
                row[f"{role}_valid"] = int(valid.sum())
                row[f"{role}_r10"] = float(ratio.quantile(0.1))
                row[f"{role}_r50"] = float(ratio.quantile(0.5))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = json.loads(
        (width.REPO / width.REGISTRY / (pred.STUDY + ".json")).read_text()
    )["protocol"]
    plan = pred.DOCS / (pred.STUDY + "-plan.csv")
    if (
        count.sha(plan) != spec["plan_sha256"]
        or count.sha(args.train) != spec["train_sha256"]
        or core.source() != spec["runtime"]
    ):
        raise ValueError("training source, input or forecast changed")
    train = torch.from_numpy(np.load(args.train, allow_pickle=False))
    rows = []
    for m in pred.BUDGETS:
        for s in pred.SEEDS:
            rows.extend(measure(m, s, train))
            print(m, s, [round(r["change"], 6) for r in rows[-3:]], flush=True)
    pred.save(args.output, rows)


if __name__ == "__main__":
    main()

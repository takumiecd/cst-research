"""Replay fixed-rate, positive-penalty contrasts in the standard 7D FFN."""

import argparse
import json
from pathlib import Path

from scripts import split_ffn_init as ffn
from scripts import split_width

FACTORS = (1, 4, 16)
DIVISORS = (1, 2, 4, 8, 16, 32, 64, 256)


def schedule():
    """Use the multiplier of the ordinary rate and the reciprocal of lambda."""
    for k in FACTORS:
        for d in DIVISORS:
            for seed in split_width.protocol()["seeds"]:
                yield {
                    "method": "stock",
                    "factor": k,
                    "divisor": d,
                    "seed": seed,
                    "strength": k / d,
                }


def transfer_schedule():
    """Supplement, keeping the positive control and half-penalty fits paired."""
    for method in ("gelu", "gelu_fan"):
        for k in (1, 16):
            for d in (k, 2 * k):
                for seed in split_width.protocol()["seeds"]:
                    yield {
                        "method": method,
                        "factor": k,
                        "divisor": d,
                        "seed": seed,
                        "strength": k / d,
                    }


def first_metrics(cfg, model, batch):
    """Measure one isolated FFN update on two consecutive training batches."""
    import statistics

    import torch
    from torch.nn import functional as F

    opt = ffn.grouped_adam(
        model.parameters(),
        model=model,
        lr=cfg["lr"],
        factor=cfg["atom_scale"],
        movement_penalty=cfg["penalty"],
        transport_first=cfg["transport_first"],
        transport_second=cfg["transport_second"],
    )

    def loss(i):
        x, y = batch(i)
        return F.cross_entropy(model(x).reshape(-1, 256), y.flatten())

    with torch.no_grad():
        before = float(loss(1))
    # Keep each block's input fixed when measuring its own output change.
    inputs, outputs, hooks = [], [], []

    def record(target):
        def take(module, args, value):
            target.append(value.detach())

        return take

    try:
        for block in model.blocks:
            hooks.append(block.ln2.register_forward_hook(record(inputs)))
            hooks.append(block.down.register_forward_hook(record(outputs)))
        loss(0).backward()
    finally:
        for handle in hooks:
            handle.remove()
    for name, p in model.named_parameters():
        if not name.endswith(".atoms.p"):
            p.grad = None
    opt.step()
    if len(opt.state) != 6:
        raise RuntimeError("expected exactly six updated Atom tables")
    with torch.no_grad():
        changes = [
            ffn.rms(block.down(F.gelu(block.up(x))) - y)
            for block, x, y in zip(model.blocks, inputs, outputs, strict=True)
        ]
        return {
            "first_change": statistics.mean(changes),
            "first_next_gain": before - float(loss(1)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument(
        "--gelu", action="store_true", help="Select the separate post-GELU comparison."
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("evidence/lambda-replay"))
    task = parser.add_mutually_exclusive_group()
    task.add_argument(
        "--first-step", action="store_true", help="Replay the CPU FFN-only probe."
    )
    task.add_argument("--train", action="store_true", help="Train one fit on CUDA.")
    task.add_argument(
        "--score-tail", action="store_true", help="Score a saved replay on CUDA."
    )
    args = parser.parse_args()
    rows = list(transfer_schedule() if args.gelu else schedule())
    if args.index is None:
        if args.train or args.score_tail or args.first_step:
            parser.error("select one --index")
        for i, spec in enumerate(rows):
            print(json.dumps(dict(index=i, **spec)))
        return
    if not 0 <= args.index < len(rows):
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
    row = rows[args.index]
    cfg = ffn.config(row)
    if cfg["penalty"] != 1 / row["divisor"]:
        raise ValueError("movement penalty changed")
    dest = args.out / ("gelu" if args.gelu else "stock") / f"{args.index:03d}"
    if args.train:
        ffn.train_one(cfg, args.data, dest, "cuda")
    elif args.score_tail:
        split_width.score_tail(cfg, args.data, dest, expected)
    elif args.first_step:
        from scripts import run_split

        hashes = json.loads(run_split.SPEC.read_text())["protocol"]["sha256"]
        batch, _, _, _ = run_split.data(args.data, cfg, "cpu", hashes)
        model, _ = ffn.construct(cfg, ffn.prepare(cfg, args.data))
        print(json.dumps(first_metrics(cfg, model, batch)))
    else:
        model, sites = ffn.construct(cfg, ffn.prepare(cfg, args.data))
        print(json.dumps({"config": cfg, "tables": ffn.fingerprints(model, sites)}))


if __name__ == "__main__":
    main()

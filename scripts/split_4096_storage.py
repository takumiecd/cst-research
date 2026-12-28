"""Replay the first step to inspect FP32 center storage, separate from training."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts import split_width as width
from scripts.split_4096 import SEEDS, WIDTHS


def measure(core, cfg, folder, device):
    import torch
    import torchcst

    expected = json.loads(core.SPEC.read_text())["protocol"]["sha256"]
    batch, _, _, order = core.data(folder, cfg, device, expected)
    model, sites = core.build(cfg, device)
    lr = cfg["lr"]
    opt = torchcst.CSTAdam(
        model.parameters(),
        model=model,
        lr=lr,
        movement_penalty=cfg["penalty"],
        transport_first=cfg["transport_first"],
        transport_second=cfg["transport_second"],
    )
    x, y = batch(0)
    torch.nn.functional.cross_entropy(model(x).reshape(-1, 256), y.flatten()).backward()
    tables = {n: model.get_submodule(n).atoms.p for n in sites}
    old = {n: p.detach().cpu().clone() for n, p in tables.items()}
    grad = {n: p.grad.detach().cpu().clone() for n, p in tables.items()}
    opt.step()
    for role in sorted({n.split(".")[-1] for n in sites}):
        names = [n for n in sites if n.endswith("." + role)]
        p = torch.cat([old[n] for n in names]).double()
        before = p[:, [1, 3]]
        after = torch.cat([tables[n].detach().cpu() for n in names])[:, [1, 3]]
        g = torch.cat([grad[n] for n in names])[:, [1, 3]].double()
        h = g.abs() + 1e-8
        denom = h + lr * cfg["penalty"] * p[:, 0:1].square()
        proposal = lr * g.abs() / h
        valid = proposal > 0
        projected = before - lr * g / denom
        predicted = projected.float()
        actual = (after.double() - before).abs()
        if not (
            after.dtype == torch.float32 and torch.isfinite(after).all() and valid.any()
        ):
            raise ValueError("invalid center values")
        yield {
            "seed": cfg["seed"],
            "width": cfg["width"],
            "arm": cfg["arm"],
            "role": role,
            "mult": cfg["mult"],
            "order": order,
            "valid": int(valid.sum()),
            "r50": float((h / denom).quantile(0.5)),
            "actual_r50": float((actual[valid] / proposal[valid]).quantile(0.5)),
            "absolute50": float(actual[valid].quantile(0.5)),
            "unchanged": float((actual[valid] == 0).double().mean()),
            "round_to_zero": float((predicted[valid] == before[valid]).double().mean()),
            "fp32_match": float((after[valid] == predicted[valid]).double().mean()),
        }


def replay(args):
    import torch

    import scripts

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda" and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("unexpected GPU runtime")
    explicit = args.part == "explicit"
    with tempfile.TemporaryDirectory() as tmp:
        expected = width.stage(Path(tmp), explicit)
        scripts.__path__ = [str(Path(tmp) / "scripts"), *scripts.__path__]
        from scripts import run_split as core

        if core.source() != expected:
            raise ValueError("runtime mismatch")
        for d in WIDTHS:
            for arm in ("qk", "ffn"):
                if explicit != (d * d * (4 if arm == "ffn" else 1) > 512**2):
                    continue
                base = next(
                    r
                    for r in core.plan("scale", "wiki")
                    if r["width"] == d and r["arm"] == arm and r["mult"] == 7
                )
                for seed in SEEDS if arm == "qk" else SEEDS[:1]:
                    for mult in sorted({4, 4096 // d}):
                        cfg = dict(base, seed=seed, lr=0.001 * 256 / d, mult=mult)
                        yield from measure(core, cfg, args.data, args.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--part", choices=("auto", "explicit"))
    args = parser.parse_args()
    if args.part:
        with args.output.open("x") as f:
            json.dump(list(replay(args)), f, allow_nan=False)
        return
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for part in ("auto", "explicit"):
            path = Path(tmp) / (part + ".json")
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--part",
                    part,
                    "--output",
                    str(path),
                    "--data",
                    str(args.data),
                    "--device",
                    args.device,
                ],
                check=True,
            )
            rows.extend(json.loads(path.read_text()))
    if len(rows) != 40:
        raise ValueError("incomplete replay")
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

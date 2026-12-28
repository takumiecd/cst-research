"""Replay a 4,096-Atom width comparison on the pinned width runner."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from scripts import split_width as width

SEEDS = (846007, 846008, 846009)
WIDTHS = (256, 512, 1024)


def schedule():
    # Seed 846007 already has the 4D fits at 1,024. Reuse them once.
    for i, seed in enumerate(SEEDS):
        for d in (256, 512) if i != 1 else (512, 256):
            for arm in ("qk", "ffn") if i == 0 else ("qk",):
                yield {"width": d, "arm": arm, "seed": seed}
    for seed in SEEDS[1:]:
        yield {"width": 1024, "arm": "qk", "seed": seed}


def config(row, plan):
    d = row["width"]
    if row not in list(schedule()):
        raise ValueError("unknown training row")
    cfg = next(
        r
        for r in plan("scale", "wiki")
        if r["width"] == d and r["arm"] == row["arm"] and r["mult"] == 7
    )
    cfg.update(mult=4096 // d, seed=row["seed"], lr=0.001 * 256 / d)
    if (
        cfg["steps"] != 7680
        or cfg["penalty"] != 1
        or not cfg["transport_first"]
        or cfg["transport_second"]
    ):
        raise ValueError("change to original optimizer")
    return cfg


def run(row, data, dest):
    import torch

    import scripts

    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter for each fit")
    if (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("unexpected GPU")
    explicit = row["width"] ** 2 * (4 if row["arm"] == "ffn" else 1) > 512**2
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        expected = width.stage(root, explicit)
        scripts.__path__ = [str(root / "scripts"), *scripts.__path__]
        from scripts import run_split as core

        if core.source() != expected:
            raise ValueError("source mismatch")
        cfg = config(row, core.plan)
        core.train(cfg, data, dest, "cuda")
        width.score_tail(cfg, data, dest, expected)
        result = json.loads((dest / "result.json").read_text())
        tail = json.loads((dest / "tail.json").read_text())
        if (
            len(result["sites"]) != 6
            or set(result["sites"].values()) != {4096}
            or result["atom_params"] != 122880
            or result["order"] != tail["order"]
        ):
            raise ValueError("inconsistent layout")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck = torch.load(
                dest / "final.pt", weights_only=True, map_location="cpu", mmap=True
            )
        state = ck["optimizer"]
        if any(g["lr"] != cfg["lr"] for g in state["param_groups"]) or state["cst"][
            "split_fourier"
        ] != {
            "movement_penalty": 1.0,
            "transport_first": True,
            "transport_second": False,
        }:
            raise ValueError("optimizer mismatch")
        if any(int(item["step"]) != 7680 for item in state["state"].values()):
            raise ValueError("short fit")
        with (dest / "final.pt").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        core.write(
            dest / "checked.json",
            {"checkpoint": digest, "steps": 7680, "lr": cfg["lr"], "penalty": 1.0},
        )
        print(
            "VERIFIED",
            row["seed"],
            row["width"],
            row["arm"],
            result["final"]["val_ce"],
            tail["tail"]["val_ce"],
            result["ms_per_step"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, choices=range(10))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("evidence/a4096/runs"))
    args = parser.parse_args()
    plan = list(schedule())
    if args.index is None:
        print(json.dumps(plan))
    else:
        run(plan[args.index], args.data, args.out / f"{args.index:03d}")


if __name__ == "__main__":
    main()

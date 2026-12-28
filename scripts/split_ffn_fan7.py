"""Run one D=256 FFN allocation at exactly 8,960 Atoms per block."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import split_ffn_count as count
from scripts import split_width

COUNTS = {"fan7": (7168, 1792), "equal": (4480, 4480)}


def schedule():
    for i, seed in enumerate(count.SEEDS):
        for mode in ("equal", "fan7") if i == 1 else ("fan7", "equal"):
            yield {"seed": seed, "allocation": mode}


def configuration(row, smoke=False):
    up, down = COUNTS[row["allocation"]]
    cfg = count.configuration(
        {"seed": row["seed"], "setting": "fixed", "mult": 28}, smoke
    )
    cfg.update(
        allocation=row["allocation"],
        up_atoms=up,
        down_atoms=down,
        mult=up / 256,
        down_mult=down / 256,
        allocation_code=count.sha(__file__),
    )
    return cfg


def build(cfg, device):
    """Preserve the original per-site seed, selector and parameter order."""
    from scripts import split_models as base

    up, down = COUNTS[cfg["allocation"]]
    if (cfg["up_atoms"], cfg["down_atoms"], cfg["width"], cfg["arm"]) != (
        up,
        down,
        256,
        "ffn",
    ):
        raise ValueError("unexpected projection layout")
    linear = base.CSTLinear
    sizes = {(1024, 256): up, (256, 1024): down}

    def project(out_grid, in_grid, **kwargs):
        kwargs["atoms"] = sizes[out_grid.shape[0], in_grid.shape[0]]
        return linear(out_grid, in_grid, **kwargs)

    with patch.object(base, "CSTLinear", project):
        model, sites = base.build(cfg, device)
    actual = {n: len(model.get_submodule(n).atoms.p) for n in sites}
    expected = {
        f"blocks.{i}.{role}": size
        for i in range(3)
        for role, size in (("up", up), ("down", down))
    }
    if actual != expected:
        raise ValueError("unpaired projection")
    return model, actual


def run(row, data, dest, smoke=False):
    import torch

    from scripts import run_split as core
    from scripts import split_ffn_init as init

    torch.set_num_threads(1)
    cfg = configuration(row, smoke)
    h = split_width.protocol()["source_hashes"]
    expected = {
        "runner": h["auto"],
        "torchcst": h["runtime"],
        "protocol": h["original"],
    }
    if core.source() != expected:
        raise ValueError("unexpected training source")
    device = "cpu" if smoke else "cuda"
    if not smoke and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("unexpected GPU environment")

    def optimizer(*args, **kwargs):
        return init.grouped_adam(*args, factor=cfg["atom_scale"], **kwargs)

    adapter = SimpleNamespace(__file__=core.torchcst.__file__, CSTAdam=optimizer)
    with patch.object(core, "build", build):
        with patch.object(core, "torchcst", adapter):
            core.train(cfg, data, dest, device)
        if not smoke:
            split_width.score_tail(cfg, data, dest, expected, device)

    info = json.loads((dest / "result.json").read_text())
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(
            dest / "final.pt", map_location="cpu", weights_only=True, mmap=True
        )
    model, sites = build(cfg, "cpu")
    if (
        json.loads(json.dumps(ck["metadata"])) != info
        or info["config"] != cfg
        or info["source"] != expected
        or info["sites"] != sites
        or info["atom_params"] != 134400
        or info["params"] != 1071872
    ):
        raise ValueError("metadata or parameter count")
    ordinary = hashlib.sha256()
    for name, p in model.named_parameters():
        if not name.endswith(".atoms.p"):
            ordinary.update(name.encode())
            ordinary.update(p.detach().numpy().tobytes())
    initial = init.fingerprints(model, sites)
    model.load_state_dict(ck["model"], strict=True)
    state = ck["optimizer"]
    groups = state["param_groups"]
    rates = [g["lr"] for g in groups]
    if (
        rates != [0.001, 0.016]
        or len(state["state"]) != len(list(model.parameters()))
        or any(int(v["step"]) != cfg["steps"] for v in state["state"].values())
        or state["cst"]["split_fourier"]
        != {
            "movement_penalty": 1 / 64,
            "transport_first": True,
            "transport_second": False,
        }
    ):
        raise ValueError("optimizer history or settings")
    tables = state["cst"]["groups"][1]
    wanted = {n + ".atom_state.atoms.p": (size, 5) for n, size in sites.items()}
    if dict(tables) != wanted:
        raise ValueError("optimizer table names")
    for pid, (name, shape) in zip(groups[1]["params"], tables, strict=True):
        moment = state["state"][pid]
        if any(tuple(moment[k].shape) != shape for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError(name)
    core.write(
        dest / "checked.json",
        {
            "checkpoint": count.sha(dest / "final.pt"),
            "initial": initial,
            "ordinary": ordinary.hexdigest(),
            "rates": rates,
            "steps": cfg["steps"],
            "grouped_adam": count.sha(init.__file__),
            "tail_code": count.sha(split_width.__file__),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, choices=range(6))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("evidence/fan7pair/runs"))
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Three CPU steps, omit secondary evaluation.",
    )
    args = p.parse_args()
    rows = list(schedule())
    if args.index is None:
        print(json.dumps(rows))
        return
    run(rows[args.index], args.data, args.out / f"{args.index:03d}", args.smoke)


if __name__ == "__main__":
    main()

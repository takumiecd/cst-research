"""Run a single D=256 paired FFN trial with a fixed Atom count."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import split_width

MULTIPLES = (7, 14, 28, 56)
SEEDS = (846007, 846008, 846009)
SETTINGS = {"fixed": (16, 64), "penalty": (16, 16), "rate": (4, 64)}


def schedule():
    """Counterbalance the order. Secondary 7D controls already exist."""
    for j, seed in enumerate(SEEDS):
        counts = ((0, 7, 14, 28, 56), (28, 56, 0, 7, 14), (14, 7, 56, 28, 0))[j]
        for m in counts:
            yield {"seed": seed, "mult": m, "setting": "fixed" if m else "dense"}
    for j, seed in enumerate(SEEDS):
        counts = MULTIPLES[1:]
        for m in counts[j:] + counts[:j]:
            for setting in ("rate", "penalty") if j == 1 else ("penalty", "rate"):
                yield {"seed": seed, "mult": m, "setting": setting}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(row, smoke=False):
    from scripts.run_split import plan

    k, d = (1, 1) if row["setting"] == "dense" else SETTINGS[row["setting"]]
    m = row["mult"]
    if bool(m) != (row["setting"] != "dense"):
        raise ValueError("inconsistent Dense control")
    cfg = next(
        r
        for r in plan("scale", "wiki")
        if r["width"] == 256
        and r["arm"] == ("ffn" if m else "dense")
        and r["mult"] == (7 if m else 0)
    )
    cfg.update(
        seed=row["seed"],
        mult=m,
        atom_scale=k,
        penalty=1 / d,
        setting=row["setting"],
        count_code=sha(__file__),
    )
    if smoke:
        cfg["steps"] = 3
    return cfg


def run_one(row, data, dest, smoke=False, score=True):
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
        raise ValueError("unexpected training source, runtime or protocol")
    device = "cpu" if smoke else "cuda"
    if not smoke and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
    ):
        raise ValueError("wrong training environment")

    def optimizer(*args, **kwargs):
        return init.grouped_adam(*args, factor=cfg["atom_scale"], **kwargs)

    adapter = SimpleNamespace(__file__=core.torchcst.__file__, CSTAdam=optimizer)
    with patch.object(core, "torchcst", adapter):
        core.train(cfg, data, dest, device)

    result = json.loads((dest / "result.json").read_text())
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(
            dest / "final.pt", map_location="cpu", weights_only=True, mmap=True
        )
    if (
        json.loads(json.dumps(ck["metadata"])) != result
        or result["config"] != cfg
        or result["source"] != expected
    ):
        raise ValueError("checkpoint metadata or source mismatch")
    model, sites = core.build(cfg, "cpu")
    n = cfg["mult"] * cfg["width"]
    atom_scalars = 30 * n
    if (
        result["atom_params"] != atom_scalars
        or result["params"] != (937472 + atom_scalars if n else 2510336)
        or sites != result["sites"]
        or len(sites) != (6 if n else 0)
        or any(size != n for size in sites.values())
    ):
        raise ValueError("unexpected FFN size")
    ordinary = hashlib.sha256()
    for name, p in model.named_parameters():
        if not name.endswith(".atoms.p"):
            ordinary.update(name.encode())
            ordinary.update(p.detach().numpy().tobytes())
    initial = init.fingerprints(model, sites)
    model.load_state_dict(ck["model"], strict=True)
    state = ck["optimizer"]
    groups = state["param_groups"]
    if len(state["state"]) != len(list(model.parameters())) or any(
        int(v["step"]) != cfg["steps"] for v in state["state"].values()
    ):
        raise ValueError("incomplete optimizer history")
    rates = [cfg["lr"]] + ([cfg["lr"] * cfg["atom_scale"]] if n else [])
    if [g["lr"] for g in groups] != rates:
        raise ValueError("incorrect group rates")
    if n:
        options = state["cst"]["split_fourier"]
        if (
            options
            != {
                "movement_penalty": cfg["penalty"],
                "transport_first": True,
                "transport_second": False,
            }
            or len(groups[1]["params"]) != 6
        ):
            raise ValueError("incorrect Atom optimizer")
        for pid in groups[1]["params"]:
            for name in ("exp_avg", "exp_avg_sq"):
                if state["state"][pid][name].shape != (n, 5):
                    raise ValueError("incorrect moment shape")
    if score:
        split_width.score_tail(cfg, data, dest, expected, device)
    core.write(
        dest / "checked.json",
        {
            "checkpoint": sha(dest / "final.pt"),
            "initial": initial,
            "ordinary": ordinary.hexdigest(),
            "rates": rates,
            "steps": cfg["steps"],
            "tables": len(sites),
            "grouped_adam": sha(init.__file__),
            "tail_code": sha(split_width.__file__),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("evidence/count26"))
    parser.add_argument(
        "--smoke", action="store_true", help="Three CPU steps without tail scoring."
    )
    args = parser.parse_args()
    rows = list(schedule())
    if args.index is None:
        print(json.dumps(rows))
        return
    if not 0 <= args.index < len(rows):
        parser.error("invalid index")
    run_one(
        rows[args.index],
        args.data,
        args.out / f"{args.index:03d}",
        smoke=args.smoke,
        score=not args.smoke,
    )


if __name__ == "__main__":
    main()

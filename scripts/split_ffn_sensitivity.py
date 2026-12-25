"""Read the final denominator of measured 7D FFNs, with CPU only and no step.

Calculate the local change of a future proposal's coefficient at a fixed
state and identical numerator. This is not an estimate of the loss change.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torchcst._backends.torch.updates.fourier_power import diagonal


def read(path):
    return json.loads(path.read_text())


def profile(point, v, *, shape, eta, penalty, eps, beta, step):
    """Return the penalty share of the next positive-lambda denominator."""
    if not (eta > 0 and penalty > 0 and eps > 0 and 0 < beta < 1 and step > 0):
        raise ValueError("Expected a positive penalty and an initialized Adam state")
    metric = diagonal(point.double(), *shape)
    rms = (v.double() / (-math.expm1(step * math.log(beta)))).sqrt()
    regularizer = eta * penalty * metric
    share = regularizer / (rms + eps + regularizer)
    if not torch.all((share >= 0) & (share < 1)):
        raise ValueError("Invalid denominator share")
    return share


def summarize(values):
    """Aggregate scalar ratios, without weighting by the next unknown gradient."""
    return {
        "n": values.numel(),
        "mean_share": float(values.mean()),
        "median_share": float(values.quantile(0.5)),
        "fraction_over_half": float((values > 0.5).double().mean()),
        "halve_lambda": float((1 / (1 - values / 2)).mean()),
        "double_eta": float((2 / (1 + values)).mean()),
    }


@torch.no_grad()
def one(path):
    result = read(path / "result.json")
    cfg = result["config"]
    k, penalty = cfg["atom_scale"], cfg["penalty"]
    d = round(1 / penalty)
    if (
        cfg["arm"] != "ffn"
        or cfg["width"] != 256
        or cfg["mult"] != 7
        or cfg["expand"] != 4
        or cfg["lr"] != 0.001
        or k not in (1, 4, 16)
        or penalty != 1 / d
        or cfg.get("init_name", "stock") not in ("stock", f"stock_l{d}")
    ):
        raise ValueError("Not a stock FFN rate trial")
    checkpoint = path / "final.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    check = path / "checks.json"
    if check.exists() and read(check)["checkpoint"] != digest:
        raise ValueError("Wrong checkpoint hash")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if json.loads(json.dumps(saved["metadata"], allow_nan=False)) != result:
        raise ValueError("Wrong checkpoint metadata")
    opt = saved["optimizer"]
    base, atoms = opt["param_groups"]
    options = opt["cst"]["split_fourier"]
    if (
        options
        != {
            "movement_penalty": penalty,
            "transport_first": True,
            "transport_second": False,
        }
        or atoms["lr"] != k * cfg["lr"]
        or base["lr"] != cfg["lr"]
        or len(atoms["params"]) != 6
        or atoms["weight_decay"] != 0
        or atoms["amsgrad"]
    ):
        raise ValueError("Unexpected optimizer state")
    groups = {"up": [], "down": []}
    for pid, (name, shape) in zip(
        atoms["params"], opt["cst"]["groups"][1], strict=True
    ):
        part = name.split(".")[2]
        width = (1024, 256) if part == "up" else (256, 1024)
        point = saved["model"][name]
        state = opt["state"][pid]
        step = int(state["step"])
        if shape != (1792, 5) or point.shape != shape or step != cfg["steps"]:
            raise ValueError("Unexpected Atom table")
        share = profile(
            point,
            state["exp_avg_sq"],
            shape=width,
            step=step,
            eta=atoms["lr"],
            penalty=penalty,
            eps=atoms["eps"],
            beta=atoms["betas"][1],
        )
        groups[part].append(share)
    for part, sites in groups.items():
        if len(sites) != 3:
            raise ValueError("Missing projection")
        for field, j in (("amplitude", slice(0, 1)), ("geometry", slice(1, 5))):
            readings = torch.cat(sites)[:, j].reshape(-1)
            yield {
                "job": path.parent.parent.name,
                "trial": int(path.name),
                "seed": cfg["seed"],
                "k": k,
                "d": d,
                "step": step,
                "projection": part,
                "field": field,
                **summarize(readings),
                "sha256": digest,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = [row for path in args.runs for row in one(path)]
    keys = {(r["seed"], r["k"], r["d"], r["projection"], r["field"]) for r in results}
    if len(keys) != len(results):
        raise ValueError("Duplicate condition")
    with args.out.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(
        len(args.runs),
        "fits",
        len(results),
        "rows",
        hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()

"""Measure displacement in actual Split Fourier FFN matrices, on CPU.

With --runs, pass measured trial folders with final.pt and checks.json.
Without it, replay the first update of the amplitude-split comparison.
The output contains scalar summaries only. No checkpoints are modified.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import run_split
from scripts import split_ffn_init as study

METHODS = ("stock", "mix", "stock_locked", "mix_locked")


def read(p):
    return json.loads(p.read_text())


def fro(x):
    return float(torch.linalg.vector_norm(x))


@torch.no_grad()
def displacement(layer, before, after):
    """Materialize exact group differences from FP32 tables in FP64 arithmetic."""
    from torchcst._backends.torch.kernels.split_fourier import _axes

    if before.shape != (1792, 5) or after.shape != before.shape:
        raise ValueError("Expected 7D atoms at width 256")
    p, q = before.double(), after.double()
    x, y = _axes(*layer.cst_charts(), p)
    u, v = _axes(*layer.cst_charts(), q)
    ref = fro((x * p[:, :1]).T @ y)
    parts = {}
    for name, sel in (("4D", slice(1024)), ("3D", slice(1024, None))):
        w0 = (x[sel] * p[sel, :1]).T @ y[sel]
        wz = (u[sel] * p[sel, :1]).T @ v[sel]
        w1 = (u[sel] * q[sel, :1]).T @ v[sel]
        d = q[sel, 1:] - p[sel, 1:]
        parts[name] = (wz - w0, w1 - w0)
        yield {
            "part": name,
            "dz": study.rms(d),
            "adz": study.rms(d * p[sel, :1]),
            "geometry": fro(wz - w0) / ref,
            "total": fro(w1 - w0) / ref,
        }
    yield {
        "part": "7D",
        "dz": study.rms(q[:, 1:] - p[:, 1:]),
        "adz": study.rms((q[:, 1:] - p[:, 1:]) * p[:, :1]),
        "geometry": fro(parts["4D"][0] + parts["3D"][0]) / ref,
        "total": fro(parts["4D"][1] + parts["3D"][1]) / ref,
    }


def first_step(model, cfg, data):
    hashes = read(run_split.SPEC)["protocol"]["sha256"]
    batch, _, _, _ = run_split.data(data, cfg, "cpu", hashes)
    x, y = batch(0)
    optimizer = study.grouped_adam(
        model.parameters(),
        model=model,
        lr=cfg["lr"],
        factor=cfg["atom_scale"],
        movement_penalty=cfg["penalty"],
        transport_first=cfg["transport_first"],
        transport_second=cfg["transport_second"],
    )
    loss = F.cross_entropy(model(x).reshape(-1, 256), y.flatten())
    loss.backward()
    for key, value in model.named_parameters():
        if not key.endswith(".atoms.p"):
            value.grad = None
    optimizer.step()


def trial(cfg, data, folder=None):
    model, sites = study.construct(cfg, study.prepare(cfg, data))
    if cfg["init_name"] not in METHODS or len(sites) != 6:
        raise ValueError("Expected a measured two-group FFN condition")
    start = {n: model.get_submodule(n).atoms.p.detach().clone() for n in sites}
    if folder is None:
        first_step(model, cfg, data)
        step = 1
    else:
        init = read(folder / "init.json")
        if study.fingerprints(model, sites) != {
            name: r["changed"] for name, r in init["changes"].items()
        }:
            raise ValueError("Different initial tables")
        file = folder / "final.pt"
        if (
            hashlib.sha256(file.read_bytes()).hexdigest()
            != read(folder / "checks.json")["checkpoint"]
        ):
            raise ValueError("Different checkpoint")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            saved = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        result = read(folder / "result.json")
        # A CUDA capability tuple is stored as a list in result.json.
        if (
            json.loads(json.dumps(saved["metadata"], allow_nan=False)) != result
            or result["config"] != cfg
            or result["sites"] != sites
        ):
            raise ValueError("Different checkpoint metadata")
        model.load_state_dict(saved["model"], strict=True)
        step = result["final"]["step"]
        if step != cfg["steps"]:
            raise ValueError("Incomplete training")
    for name in sites:
        layer = model.get_submodule(name)
        for value in displacement(layer, start[name], layer.atoms.p.detach()):
            fixed = cfg["init_name"].endswith("_locked") and value["part"] == "4D"
            if fixed != (value["dz"] == value["total"] == 0.0):
                raise ValueError("Unexpected group movement")
            yield dict(
                step=step,
                seed=cfg["seed"],
                k=cfg["atom_scale"],
                arm=cfg["init_name"],
                layer=name,
                **value,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.runs:
        trials = [(read(f / "result.json")["config"], f) for f in args.runs]
    else:
        trials = [
            (study.config(r), None)
            for r in study.schedule()
            if r["method"] in METHODS and "strength" not in r
        ]
    results = []
    seen = set()
    for cfg, folder in trials:
        key = (cfg["seed"], cfg["atom_scale"], cfg["init_name"])
        if key in seen:
            raise ValueError("Repeated condition")
        seen.add(key)
        results.extend(trial(cfg, args.data, folder))
    with args.out.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(
        len(seen),
        "conditions",
        len(results),
        "rows",
        hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()

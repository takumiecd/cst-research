"""Read-only CPU geometry of the 36 retained-grid fg26 CST checkpoints."""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast_endpoint as ef

JOB = "gd26"
FILES = (*ef.FILES, "scripts/split_ffn_geometry.py")
ROLES = ("a", "z_out", "theta_out", "z_in", "theta_in")
SITES = tuple(f"blocks.{i}.{role}" for i in range(3) for role in ("up", "down"))
SUFFIX = ".atom_state.atoms.p"
LEVELS = (10, 50, 90)
NOTE = (
    "Post hoc geometry of trained FFN tables. Movement is net unwrapped displacement "
    "in grid sites. The multiplier describes the current G and bias-corrected stored "
    "v before any new moment update. Past updates are unobserved. Overflow entries "
    "are invariant. Serial spill estimates assume Atom row order. Actual GPU order "
    "can differ. Compact is an exploratory forecast on the same points."
)


def speed(n):
    return math.pi * math.sqrt((1 - 1 / (n * n)) / 3)


def occupancy(p, no, ni, compact=False):
    """Count kg11 bin_atoms entries, one per intersected tile, including zero amplitudes."""
    import numpy as np

    if compact and (min(no, ni) < 512 or no % 64 or ni % 64):
        return None

    def axis(z, n, tile, slots):
        m = 3 * (n // 8) if compact else n // 2
        if m < 8 or m % tile:
            raise ValueError("shape not tiled")
        # Match the double-precision order in axis() and window<false>().
        turns = z.astype(np.float64) * ((1 / speed(n)) / n)
        start = (np.floor((turns - np.floor(turns)) * m).astype(np.int64) - 3) % m
        delta = tile * np.arange(slots) - start[:, None] % tile
        index = (start[:, None] + delta) % m // tile
        cells = np.minimum(8, delta + tile) - np.maximum(0, delta)
        return m // tile, index, cells

    nr, r, h = axis(p[:, 1], no, 4, 3)
    nc, c, w = axis(p[:, 3], ni, 8, 2)
    area = (h[:, :, None] * w[:, None, :]).ravel()
    keep = np.flatnonzero(area)
    keys = (r[:, :, None] * nc + c[:, None, :]).ravel()[keep]
    counts = np.bincount(keys, minlength=nr * nc)
    excess = np.maximum(counts - 64, 0)
    spilled = 0
    cells = 0
    if excess.any():
        # Stable ordering only models which portions of overflowing stencils spill.
        rank = np.arange(len(keys)) - np.repeat(counts.cumsum() - counts, counts)
        ids = keep[np.argsort(keys, kind="stable")[rank >= 64]]
        spilled = np.unique(ids // 6).size
        cells = int(area[ids].sum())
    return {
        "tiles": nr * nc,
        "entries": len(keys),
        "max": int(counts.max()),
        "overflow_tiles": int(np.count_nonzero(excess)),
        "overflow_entries": int(excess.sum()),
        "serial_spilled_atoms": spilled,
        "serial_fp32_adds": cells * 16,
    }


def multiplier(p, v, group, step, penalty, no, ni):
    """Fraction of the same numerator's unpenalized movement at the stored state."""
    from torchcst._backends.torch.updates.fourier_power import diagonal

    beta = group["betas"][1]
    bc2 = -math.expm1(step * math.log(beta)) if beta else 1.0
    base = (v.double() / bc2).sqrt() + group["eps"]
    return base / (base + group["lr"] * penalty * diagonal(p.double(), no, ni))


def describe(initial, final, v, group, cfg, site):
    import numpy as np

    d = cfg["width"]
    no, ni = (4 * d, d) if site.endswith(".up") else (d, 4 * d)
    before, p = (x.detach().double().numpy() for x in (initial, final))
    result = {"site": site, "no": no, "ni": ni, "atoms": len(p)}

    def quantiles(key, values):
        points = np.percentile(values, LEVELS)
        result[key] = dict(zip(map(str, LEVELS), map(float, points), strict=True))

    for label, values in (("initial", before), ("final", p)):
        a = values[:, 0]
        result["amplitude_" + label] = {
            "rms": float(np.sqrt(np.mean(a * a))),
            "max_abs": float(abs(a).max()),
        }
    delta = (p[:, (1, 3)] - before[:, (1, 3)]) / [speed(no), speed(ni)]
    for key, values in (
        ("move_out", abs(delta[:, 0])),
        ("move_in", abs(delta[:, 1])),
        ("move_distance", np.linalg.norm(delta, axis=1)),
    ):
        quantiles(key, values)
        result[key].update(
            rms=float(np.sqrt(np.mean(values**2))), maximum=float(values.max())
        )
    ratio = multiplier(final, v, group, cfg["steps"], cfg["penalty"], no, ni)
    for key, values in zip(ROLES, ratio.T.numpy(), strict=True):
        quantiles("multiplier_" + key, values)
    result["kg11"] = occupancy(p, no, ni)
    result["compact_forecast"] = occupancy(p, no, ni, compact=True)
    return result


def validate_state(model, cfg, ck):
    """Verify the full model and both ordered groups without constructing an optimizer."""
    import torch
    from torchcst.optim._checkpoint import kernel_manifest

    params = dict(model.named_parameters())
    atoms = [name + SUFFIX for name in SITES]
    names = [[n for n in params if n not in atoms], atoms]
    opt = ck["optimizer"]
    manifest = opt["cst"]
    groups = opt["param_groups"]
    if not (
        set(opt) == {"param_groups", "state", "cst"}
        and len(groups) == 2
        and set(opt["state"]) == set(range(len(params)))
        and manifest["version"] == 3
        and manifest["optimizer_type"] == "torch.optim.adam.Adam"
        and manifest["state_adapter_type"]
        == "torchcst.optim.state.OptimizerStateAdapter"
        and manifest["state_specs"]
        == {"exp_avg": 0, "exp_avg_sq": 0, "max_exp_avg_sq": 0, "step": None}
        and manifest["vector_keys"] == ("exp_avg",)
        and manifest["groups"]
        == [[(n, tuple(params[n].shape)) for n in ns] for ns in names]
        and manifest["split_fourier"]
        == {
            "movement_penalty": cfg["penalty"],
            "transport_first": True,
            "transport_second": False,
        }
        and len(manifest["sites"]) == 6
    ):
        raise ValueError("different optimizer contract")
    offset = 0
    for g, ns, lr in zip(
        groups, names, (cfg["lr"], cfg["lr"] * cfg["atom_scale"]), strict=True
    ):
        if not (
            g["params"] == list(range(offset, offset + len(ns)))
            and g["lr"] == lr
            and g["weight_decay"] == 0
            and g["betas"] == (0.9, 0.999)
            and g["eps"] == 1e-8
            and not any(
                g.get(k)
                for k in ("field_lrs", "amplitude_weight_decay", "amsgrad", "maximize")
            )
        ):
            raise ValueError("unexpected Adam group")
        for i, name in zip(g["params"], ns, strict=True):
            s = opt["state"][i]
            if not (
                set(s) == {"step", "exp_avg", "exp_avg_sq"}
                and s["step"].ndim == 0
                and float(s["step"]) == cfg["steps"]
                and all(
                    t.shape == params[name].shape
                    and t.dtype == torch.float32
                    and t.device.type == "cpu"
                    and torch.isfinite(t).all()
                    for t in (ck["model"][name], s["exp_avg"], s["exp_avg_sq"])
                )
                and (s["exp_avg_sq"] >= 0).all()
            ):
                raise ValueError("invalid parameter or Adam state: " + name)
        offset += len(ns)

    initial = {n: params[n].detach().clone() for n in atoms}
    model.load_state_dict(ck["model"], strict=True)
    for name, module, entry, index in zip(
        atoms, SITES, manifest["sites"], groups[1]["params"], strict=True
    ):
        site = model.get_submodule(module)
        state = site.atom_state
        saved = opt["state"][index]
        fields = state.optimizer_state.fields
        if not (
            entry
            == (
                name,
                kernel_manifest(site.kernel.declaration()),
                tuple(range(len(params[name]))),
            )
            and torch.equal(state.row_to_id, torch.arange(len(params[name])))
            and state.optimizer_state.contract == manifest["optimizer_type"]
            and {k: s.atom_axis for k, s in state.optimizer_state.field_specs.items()}
            == manifest["state_specs"]
            and fields.keys() == saved.keys()
            and all(torch.equal(fields[k], saved[k]) for k in fields)
        ):
            raise ValueError("Atom identity or owner state drift")
    return [
        describe(
            initial[n],
            ck["model"][n],
            opt["state"][i]["exp_avg_sq"],
            groups[1],
            cfg,
            site,
        )
        for site, n, i in zip(SITES, atoms, groups[1]["params"], strict=True)
    ]


def observe(core, folder, record):
    import torch

    cfg = ef.fits.config(record["fit"], core.plan)
    for key in ("result", "checked"):
        if ef.fits.digest(folder / f"{key}.json") != record[key + "_sha256"]:
            raise ValueError("metadata drift")
    path = folder / "final.pt"
    checked = json.loads((folder / "checked.json").read_bytes())
    if (
        path.is_symlink()
        or ef.fits.digest(path) != record["checkpoint"]
        or any(checked[k] != record[k] for k in ("checkpoint", "ordinary", "ffn"))
    ):
        raise ValueError("checkpoint hash mismatch")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    meta = ck["metadata"]
    with patch.object(torch, "manual_seed", torch.default_generator.manual_seed):
        model, sites = core.build(cfg, "cpu")
    if not (
        set(ck) == {"metadata", "model", "optimizer"}
        and json.loads(json.dumps(meta))
        == json.loads((folder / "result.json").read_bytes())
        and meta["config"] == cfg
        and cfg["arm"] == "ffn"
        and meta["source"] == ef.SOURCE
        and meta["order"] == record["order"]
        and meta["data"]["train"] == ef.TRAIN
        and meta["final"]["step"] == ef.STEPS
        and meta["sites"] == sites == dict.fromkeys(SITES, cfg["mult"] * cfg["width"])
        and all(record[k] == v for k, v in ef.initial_hashes(model).items())
    ):
        raise ValueError("original configuration or initialization mismatch")
    rows = validate_state(model, cfg, ck)
    if ef.fits.digest(path) != record["checkpoint"]:
        raise ValueError("checkpoint changed during inspection")
    return {"input": record, "projections": rows}


def run(spec, folder, out):
    import torch

    import scripts

    ef.check_plan(spec["plan"])
    if (
        torch.cuda.is_initialized()
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or torch.__version__ != ef.RUNTIME["torch"]
        or torch.version.cuda != ef.RUNTIME["cuda"]
        or "scripts.run_split" in sys.modules
        or "scripts.split_models" in sys.modules
    ):
        raise RuntimeError("require a fresh CPU-only process on the original fg26 host")
    if (
        spec["job"] != JOB
        or spec["parent_launch"] != ef.FG_LAUNCH
        or spec["kernel"] != ef.KERNEL
        or spec["note"] != NOTE
        or set(spec["source_hashes"]) != set(FILES)
        or any(
            ef.fits.digest(ef.width.REPO / n) != h
            for n, h in spec["source_hashes"].items()
        )
    ):
        raise ValueError("source drift")
    torch.set_num_threads(1)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(
            torch.cuda, "_lazy_init", side_effect=RuntimeError("CUDA prohibited")
        ),
        torch.no_grad(),
    ):
        if ef.fast.stage(Path(tmp)) != ef.SOURCE["protocol"]:
            raise ValueError("protocol mismatch")
        with patch.object(
            scripts, "__path__", [str(Path(tmp) / "scripts"), *scripts.__path__]
        ):
            from scripts import run_split as core

            if core.source() != ef.SOURCE:
                raise ValueError("requires the original kg11 and staged fg26 runner")
            records = []
            for r in spec["plan"]:
                if r["fit"]["mult"]:
                    records.append(observe(core, folder / r["folder"], r))
                    print("VERIFIED", r["source"], flush=True)
            if (
                len(records) != 36
                or torch.cuda.is_initialized()
                or core.source() != ef.SOURCE
            ):
                raise ValueError("incomplete or changed runtime")
    result = {
        "job": JOB,
        "note": NOTE,
        "source": ef.SOURCE,
        "torch": str(torch.__version__),
        "cuda_initialized": False,
        "records": records,
    }
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("evidence/fg26/runs"))
    parser.add_argument("--out", type=Path, default=Path("evidence/gd26/geometry.json"))
    args = parser.parse_args()
    run(json.loads((ef.width.REPO / "gd26.json").read_bytes()), args.folder, args.out)

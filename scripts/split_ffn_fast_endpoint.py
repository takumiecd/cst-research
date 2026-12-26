"""Replay isolated FFN updates and early full-model trajectories on the fg26 checkpoints."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_dynamics as dynamics
from scripts import split_ffn_endpoint as probes
from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_width as width

STUDY = "split-ffn-fast-endpoint-20261226"
JOB = "ef26"
PROBES = (1, 2, 3, 4, 8, 16, 32, 64)
STEPS = 7680
KERNEL = {
    "job": "kg11",
    "revision": "6ee2858e460a61999913146c0bae96c5e0edb0a2",
    "sha256": "295a09f830219a036486c360730122ce4f492e9c122071eaed37741284857db8",
    "precision": "FP32, TF32 off",
}
FG_LAUNCH = "fd5fe0a52ecfdb1439b1003450321709ee781beabd83e073cc2fbb5efc057b1f"
SOURCE = {
    "torchcst": "f66a042598eba1c7101e1ff5eaca7832ccef1e5966c30fec8695de92bcf2341a",
    "runner": "eb9368da29ca29336611e2e33f1130ba0d3e2a09594a78c1c367649d48bd3723",
    "protocol": "7d229c9d21b63d7b138115a7b8ec7426ae2ae02c01937e0b06bfa175a3d98ce2",
}
TRAIN = "37fec4155cbd4591bf4155af89aa2caebf5b73e4e86e83bce13e90a4ae18b174"
RUNTIME = {
    "source": SOURCE,
    "train": TRAIN,
    "device": "NVIDIA RTX 6000 Ada Generation",
    "torch": "2.9.1+cu128",
    "cuda": "12.8",
    "tf32": False,
    "job": JOB,
    "kernel": KERNEL,
}
FILES = (
    "scripts/run_split.py",
    "scripts/split_models.py",
    "scripts/split_width.py",
    "scripts/split_ffn_init.py",
    "scripts/split_ffn_lr.py",
    "scripts/split_ffn_matrix.py",
    "scripts/split_ffn_fast.py",
    "scripts/split_ffn_dynamics.py",
    "scripts/split_ffn_endpoint.py",
    "scripts/split_ffn_fast_endpoint.py",
    str(width.ORIGINAL),
    str(width.STUDY),
)
HASHES = ("checkpoint", "order", "ordinary", "ffn", "result_sha256", "checked_sha256")


def check_plan(plan):
    """Bind aliases and hashes to the entire original fit order, including Dense."""
    items = [r["fit"] for r in plan]
    if (
        len(plan) != 45
        or hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
        != fast.PLAN_SHA256
        or len({r["checkpoint"] for r in plan}) != len(plan)
    ):
        raise ValueError("missing, repeated or reordered fg26 fit")
    orders, ordinary = {}, {}
    for i, r in enumerate(plan):
        x = r["fit"]
        seed = x["seed"]
        if not (
            set(r) == {"folder", "source", "fit", *HASHES}
            and r["folder"] == f"{i:03d}"
            and r["source"] == f"{fast.JOB}-{i:03d}"
            and all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in HASHES)
            and orders.setdefault(seed, r["order"]) == r["order"]
            and ordinary.setdefault((seed, x["width"]), r["ordinary"]) == r["ordinary"]
        ):
            raise ValueError(f"unmatched fg26 fit {i}")


def registered():
    doc = json.loads((width.REPO / width.REGISTRY / f"{STUDY}.json").read_text())
    p = doc["protocol"]
    if not (
        doc["id"] == STUDY
        and doc["source_commit"] == KERNEL["revision"]
        and p["job"] == JOB
        and p["parent"] == fast.STUDY
        and p["parent_job"] == fast.JOB
        and p["parent_launch"] == FG_LAUNCH
        and p["runtime"] == RUNTIME
        and p["train_sha256"] == TRAIN
        and p["record_steps"] == list(PROBES)
        and p["replay_steps"] == PROBES[-1]
        and p["checkpoints_per_model"] == [0, STEPS]
        and p["endpoint_pairs"] == probes.REPEATS == 3
        and set(p["source_hashes"]) == set(FILES)
    ):
        raise ValueError("wrong diagnostic protocol")
    for name, expected in p["source_hashes"].items():
        if fits.digest(width.REPO / name) != expected:
            raise ValueError("source drift: " + name)
    check_plan(p["plan"])
    return p


def initial_hashes(model):
    """Use the exact fit verifier's named parameter order and FP32 bytes."""
    h = {k: hashlib.sha256() for k in ("ordinary", "ffn")}
    for name, param in model.named_parameters():
        group = "ffn" if ".up." in name or ".down." in name else "ordinary"
        h[group].update(name.encode())
        h[group].update(param.detach().cpu().numpy().tobytes())
    return {k: v.hexdigest() for k, v in h.items()}


def check_state(model, opt, record, ck, steps):
    """Reject incomplete state and group drift before the original per-probe reload."""
    import torch

    if any(record[k] != h for k, h in initial_hashes(model).items()):
        raise ValueError("initial model mismatch")
    stored = ck["optimizer"]
    fresh = opt.state_dict()
    if (
        stored["param_groups"] != fresh["param_groups"]
        or stored.get("cst") != fresh.get("cst")
        or set(stored["state"]) != set(range(len(list(model.parameters()))))
    ):
        raise ValueError("optimizer parameter groups or transport changed")
    for group, saved in zip(opt.param_groups, fresh["param_groups"], strict=True):
        for param, i in zip(group["params"], saved["params"], strict=True):
            state = stored["state"][i]
            if float(state["step"]) != steps or any(
                state[k].shape != param.shape or state[k].dtype != param.dtype
                for k in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("optimizer step or moment mismatch")
    model.load_state_dict(ck["model"], strict=True)
    for name, param in model.named_parameters():
        if not torch.equal(ck["model"][name], param.detach().cpu()):
            raise ValueError("trained parameter mismatch")


def observe(core, train, folder, record, device):
    """Load a parent checkpoint read-only. Each intervention starts from fresh state."""
    import torch

    start = time.monotonic()
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    path = folder / "final.pt"
    for name in ("result", "checked"):
        if fits.digest(folder / f"{name}.json") != record[name + "_sha256"]:
            raise ValueError("fit metadata drift")
    checked = json.loads((folder / "checked.json").read_text())
    if fits.digest(path) != record["checkpoint"] or any(
        checked[k] != record[k] for k in ("checkpoint", "ordinary", "ffn")
    ):
        raise ValueError("checkpoint hash mismatch")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = ck["metadata"]
    cfg = fits.config(record["fit"], core.plan, smoke=not gpu)
    if not (
        json.loads(json.dumps(meta)) == json.loads((folder / "result.json").read_text())
        and meta["config"] == cfg
        and meta["order"] == record["order"]
        and meta["source"] == SOURCE
        and meta["data"]["train"] == TRAIN
        and meta["final"]["step"] == cfg["steps"]
    ):
        raise ValueError("unexpected fg26 checkpoint")
    model, opt = probes.state(core, cfg, None, device)
    check_state(model, opt, record, ck, cfg["steps"])
    del model, opt
    pairs = probes.pairs(train, cfg["steps"], cfg["seed"], record["order"])
    measurements = [
        probes.step(core, cfg, state, device, pair)
        for state in (None, ck)
        for pair in pairs
    ]
    trace = dynamics.trace(
        core, cfg, device, train, record["order"], points=PROBES if gpu else (1, 2, 3)
    )
    if fits.digest(path) != record["checkpoint"]:
        raise ValueError("checkpoint changed")
    return {
        "input": record,
        "config": cfg,
        "measurements": measurements,
        "trace": trace,
        "peak_allocated": torch.cuda.max_memory_allocated() if gpu else None,
        "peak_reserved": torch.cuda.max_memory_reserved() if gpu else None,
        "diagnostic_seconds": time.monotonic() - start,
    }


def run(spec, train, folder, out):
    import numpy as np
    import torch

    import scripts

    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if (
        torch.cuda.get_device_name() != RUNTIME["device"]
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != RUNTIME["torch"]
        or torch.version.cuda != RUNTIME["cuda"]
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or fits.digest(train) != TRAIN
    ):
        raise ValueError("unexpected hardware, runtime or train set")
    data = torch.from_numpy(np.load(train, allow_pickle=False))
    plan = spec["plan"]
    for seed, order in {r["fit"]["seed"]: r["order"] for r in plan}.items():
        pairs = probes.pairs(data, STEPS, seed, order)
        if [b[0] for p in pairs for b in p] != spec["offsets"][str(seed)]:
            raise ValueError("registered training windows differ")
    with tempfile.TemporaryDirectory() as tmp:
        if fast.stage(Path(tmp)) != SOURCE["protocol"]:
            raise ValueError("unexpected protocol")
        with patch.object(
            scripts, "__path__", [str(Path(tmp) / "scripts"), *scripts.__path__]
        ):
            from scripts import run_split as core

            if core.source() != SOURCE:
                raise ValueError("expected kg11 with fg26 selector")
            out.mkdir(parents=True, exist_ok=False)
            core.write(out / "verified.json", RUNTIME)
            for r in plan:
                result = observe(core, data, folder / r["folder"], r, "cuda")
                core.write(out / (r["folder"] + ".json"), result)
                print("VERIFIED", r["source"], result["diagnostic_seconds"], flush=True)
            if core.source() != SOURCE:
                raise ValueError("source changed during diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--folder", type=Path, default=Path("evidence/fg26/runs"))
    parser.add_argument("--out", type=Path, default=Path("evidence/ef26/runs"))
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    spec = registered()
    if args.plan:
        print(json.dumps(spec["plan"], allow_nan=False))
    else:
        run(spec, args.train, args.folder, args.out)


if __name__ == "__main__":
    main()

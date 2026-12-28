"""Independent FP32 split-Fourier trials, one output directory per row."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torchcst
from torch.nn import functional as F

from scripts.split_models import CNN, LM, build

SPEC = (
    Path(__file__).resolve().parents[1]
    / "src/cst_research/studies/split-screen-20261225.json"
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def plan(phase, task):
    small = phase == "smoke"
    rows = []
    wiki = task == "wiki"
    if phase == "scale" and not wiki:
        raise ValueError("scale is a Transformer panel")
    for seed in [846007, 846008, 846009] if phase == "confirm" else [846007]:
        widths = [128, 256, 512, 1024] if phase == "scale" else [128 if wiki else 32]
        for d in widths:
            arms = (
                (LM if wiki else CNN)
                if phase != "scale"
                else ["dense", "qk", "vo", "ffn"]
            )
            for arm in arms:
                for mult in (
                    [0]
                    if arm == "dense"
                    else [2, 4, 7, 12, 20, 32]
                    if phase == "scale"
                    else [7]
                ):
                    rows.append(
                        {
                            "phase": phase,
                            "task": task,
                            "seed": seed,
                            "width": d,
                            "heads": d // 32 if wiki else None,
                            "layers": 3,
                            "expand": 4 if wiki else None,
                            "arm": arm,
                            "mult": mult,
                            "steps": 2
                            if small
                            else (7680 if phase in ["pilot", "scale"] else 30720)
                            if wiki
                            else (3500 if phase != "confirm" else 17500),
                            "batch": 4 if small else (24 if wiki else 128),
                            "lr": 0.001,
                            "penalty": 1.0,
                            "transport_first": True,
                            "transport_second": False,
                        }
                    )
    return rows


def data(folder, cfg, device, expected):
    def get(name):
        f = folder / (name + ".npy")
        if sha(f.read_bytes()) != expected[name]:
            raise ValueError("bad input " + name)
        return torch.from_numpy(np.load(f, allow_pickle=False)).to(device)

    small = cfg["phase"] == "smoke"
    g = torch.Generator().manual_seed(63000 + cfg["seed"])
    shape = (cfg["steps"], cfg["batch"])
    if cfg["task"] == "wiki":
        tr = get("train")
        v = get("validation").long()
        if small:
            v = v[:257]
        vx, vy = v[:-1].view(-1, 64), v[1:].view(-1, 64)
        ids = torch.randint(len(tr) - 64, shape, generator=g)
        off = torch.arange(65, device=device)

        def batch(i):
            z = tr[order[i, :, None] + off].long()
            return z[:, :64].contiguous(), z[:, 1:].contiguous()
    else:
        images = get("images")
        labels = get("labels")

        def norm(x):
            return x.float().div(127.5).sub(1.0)

        end = 45004 if small else 50000
        vx, vy = norm(images[45000:end]), labels[45000:end]
        ids = torch.randint(45000, shape, generator=g)

        def batch(i):
            idx = order[i]
            return norm(images[idx]), labels[idx]

    order = ids.to(device)
    return batch, vx, vy, sha(ids.numpy().tobytes())


def evaluate(model, x, y):
    model.eval()
    correct = nll = 0
    with torch.no_grad():
        for xx, yy in zip(x.split(64), y.split(64), strict=True):
            z = model(xx).reshape(-1, model_dim(yy))
            correct += (z.argmax(-1) == yy.flatten()).sum()
            nll += F.cross_entropy(z, yy.flatten(), reduction="sum")
    model.train()
    return {
        "val_ce": float(nll) / y.numel(),
        "accuracy": float(correct) / y.numel(),
        "targets": y.numel(),
    }


def model_dim(y):
    return 256 if y.ndim == 2 else 10


def source():
    lib = Path(torchcst.__file__).resolve().parent

    def identity(root, files):
        return sha(
            json.dumps(
                [(str(f.relative_to(root)), sha(f.read_bytes())) for f in sorted(files)]
            ).encode()
        )

    scripts = Path(__file__).resolve().parent
    return {
        "torchcst": identity(
            lib,
            (
                f
                for f in lib.rglob("*")
                if f.suffix in {".py", ".cpp", ".cu", ".h", ".cuh", ".hpp"}
            ),
        ),
        "runner": identity(
            scripts, [scripts / "run_split.py", scripts / "split_models.py"]
        ),
        "protocol": sha(SPEC.read_bytes()),
    }


def train(cfg, folder, out, device):
    torch.set_num_threads(1)
    cuda = device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sync = torch.cuda.synchronize if cuda else lambda: None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    expected = json.loads(SPEC.read_text())["protocol"]["sha256"]
    info = {
        "config": cfg,
        "source": source(),
        "data": expected,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "capability": torch.cuda.get_device_capability() if cuda else None,
    }
    out.mkdir(parents=True, exist_ok=False)
    write(out / "start.json", info)
    start = time.monotonic()
    batch, vx, vy, order = data(folder, cfg, device, expected)
    model, sites = build(cfg, device)
    if sites:
        opt = torchcst.CSTAdam(
            model.parameters(),
            model=model,
            lr=cfg["lr"],
            movement_penalty=cfg["penalty"],
            transport_first=cfg["transport_first"],
            transport_second=cfg["transport_second"],
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    info.update(
        order=order,
        sites=sites,
        params=sum(p.numel() for p in model.parameters()),
        atom_params=sum(sites.values()) * 5,
    )
    first = evaluate(model, vx, vy)
    info.update(initial=first, setup_s=time.monotonic() - start)
    steps = cfg["steps"]
    warm = 0 if steps <= 10 else 10
    measured = 0.0
    history = []
    begin = time.monotonic()
    for i in range(steps):
        if i == warm:
            sync()
            t = time.monotonic()
        x, y = batch(i)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, model_dim(y)), y.flatten())
        loss.backward()
        opt.step()
        if i + 1 in {steps // 4, steps // 2, 3 * steps // 4, steps} and i + 1 >= max(
            1, warm
        ):
            sync()
            measured += time.monotonic() - t
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError(i)
            row = dict(
                step=i + 1, train_ce=float(loss.detach()), **evaluate(model, vx, vy)
            )
            history.append(row)
            write(out / "history.json", history)
            print(json.dumps(row), flush=True)
            t = time.monotonic()
    info.update(
        wall_s=time.monotonic() - begin,
        ms_per_step=1e3 * measured / (steps - warm),
        warmup=warm,
        peak_allocated=torch.cuda.max_memory_allocated() if cuda else None,
        peak_reserved=torch.cuda.max_memory_reserved() if cuda else None,
    )
    for name, p in model.named_parameters():
        state = opt.state.get(p, {})
        if int(state.get("step", -1)) != steps or not all(
            torch.isfinite(v).all() for v in (p, state["exp_avg"], state["exp_avg_sq"])
        ):
            raise ValueError(f"invalid final state: {name}")
    info.update(final=history[-1])
    if cfg["phase"] != "smoke":
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "metadata": info,
            },
            out / "final.pt",
        )
    write(out / "result.json", info)
    print(json.dumps(info), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["smoke", "pilot", "scale", "confirm"])
    p.add_argument("task", choices=["wiki", "cifar"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("evidence"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    rows = plan(a.phase, a.task)
    if a.index is None:
        for i, row in enumerate(rows):
            print(json.dumps(dict(index=i, **row)))
        return
    if not 0 <= a.index < len(rows):
        p.error("index outside plan")
    cfg = rows[a.index]
    dest = a.out / a.phase / a.task / f"{a.index:03d}"
    train(cfg, a.data, dest, a.device)


if __name__ == "__main__":
    main()

"""List or replay the adjusted Split Fourier width screen, one row per process."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REGISTRY = Path("src/cst_research/studies")
ORIGINAL = REGISTRY / "split-screen-20261225.json"
STUDY = REGISTRY / "split-width-ada-20261226.json"


def protocol():
    return json.loads((REPO / STUDY).read_text())["protocol"]


def schedule():
    """Index the adjusted cases only, independently of historical job order."""
    p = protocol()
    for seed in p["seeds"]:
        for width, lr in zip(p["widths"], p["rates"], strict=True):
            for arm in ("dense", "qk", "vo", "ffn"):
                repeated = seed != p["seeds"][0]
                if repeated and width == 1024 and arm == "ffn":
                    continue
                multiples = (
                    [0] if arm == "dense" else [7] if repeated else p["multiples"]
                )
                area = width**2 * (4 if arm == "ffn" else 1)
                explicit = arm != "dense" and area > 512**2
                for mult in multiples:
                    yield {
                        "width": width,
                        "arm": arm,
                        "mult": mult,
                        "seed": seed,
                        "lr": lr,
                        "explicit_spectral": explicit,
                    }


def stage(folder, explicit):
    """Reconstruct the measured source fingerprint without editing the runner."""
    dst = folder / "scripts"
    dst.mkdir()
    (dst / "__init__.py").touch()
    shutil.copyfile(REPO / "scripts/run_split.py", dst / "run_split.py")
    src = (REPO / "scripts/split_models.py").read_bytes()
    if explicit:
        old = b"SPLIT_FOURIER_CUDA_AUTO_FP32"
        if src.count(old) != 2:
            raise ValueError("selector source changed")
        src = src.replace(old, b"SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32")
    (dst / "split_models.py").write_bytes(src)
    (folder / REGISTRY).mkdir(parents=True)
    shutil.copyfile(REPO / ORIGINAL, folder / ORIGINAL)
    shutil.copyfile(REPO / STUDY, folder / STUDY)
    identity = [
        (f.name, hashlib.sha256(f.read_bytes()).hexdigest())
        for f in (dst / "run_split.py", dst / "split_models.py")
    ]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    hashes = protocol()["source_hashes"]
    runner = hashes["explicit" if explicit else "auto"]
    if (
        digest != runner
        or hashlib.sha256((folder / ORIGINAL).read_bytes()).hexdigest()
        != hashes["original"]
    ):
        raise ValueError("unexpected training source")
    return {
        "runner": runner,
        "torchcst": hashes["runtime"],
        "protocol": hashes["original"],
    }


def score_tail(cfg, data, dest, expected, device="cuda"):
    """Recreate the frozen validation protocol from one completed train directory."""
    import numpy as np
    import torch
    from torch.nn import functional as F

    from scripts.run_split import build, evaluate, write

    if (dest / "tail.json").exists():
        raise FileExistsError(dest / "tail.json")
    extra = protocol()["supplement"]
    prefix_hash = json.loads((REPO / ORIGINAL).read_text())["protocol"]["sha256"][
        "validation"
    ]

    def batches(name, digest):
        path = data / (name + ".npy")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong {name} data")
        values = torch.tensor(
            np.load(path, allow_pickle=False), dtype=torch.long, device=device
        )
        return values[:-1].view(-1, 64), values[1:].view(-1, 64)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads((dest / "result.json").read_text())
    if (
        meta["config"] != cfg
        or meta["source"] != expected
        or meta["final"]["step"] != cfg["steps"]
    ):
        raise ValueError("wrong checkpoint run")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(
            dest / "final.pt", map_location="cpu", weights_only=True, mmap=True
        )
    if json.loads(json.dumps(checkpoint["metadata"])) != meta:
        raise ValueError("checkpoint metadata mismatch")
    model, sites = build(cfg, device)
    if meta["sites"] != sites:
        raise ValueError("CST sites changed")
    model.load_state_dict(checkpoint["model"], strict=True)
    prefix = evaluate(model, *batches("validation", prefix_hash))
    if (
        prefix["targets"] != 131072
        or abs(prefix["val_ce"] - meta["final"]["val_ce"]) > 1e-5
        or abs(prefix["accuracy"] - meta["final"]["accuracy"]) > 1e-4
    ):
        raise ValueError("could not reproduce primary validation")
    x, y = batches("tail", extra["tail_npy_sha256"])
    model.eval()
    loss, hits = [], []
    with torch.no_grad():
        for u, v in zip(x.split(64), y.split(64), strict=True):
            z = model(u).reshape(-1, 256)
            loss.append(F.cross_entropy(z, v.flatten(), reduction="sum"))
            hits.append((z.argmax(-1) == v.flatten()).sum())
    n = extra["blocks"]
    if y.numel() != n * extra["block_targets"]:
        raise ValueError("unexpected secondary length")
    ce = torch.stack(loss).double().view(n, -1).sum(1) / extra["block_targets"]
    correct = torch.stack(hits).view(n, -1).sum(1)
    tail = {
        "val_ce": ce.mean().item(),
        "accuracy": correct.sum().item() / y.numel(),
        "targets": y.numel(),
        "block_ce": ce.tolist(),
        "block_correct": correct.tolist(),
    }
    write(
        dest / "tail.json",
        {
            "config": cfg,
            "source": expected,
            "order": meta["order"],
            "prefix": prefix,
            "tail": tail,
            "tail_sha256": extra["tail_npy_sha256"],
        },
    )


def execute(row, data, dest, expected, verify_only=False, score=False):
    # Import only after staging. The training path consumes the external runtime.
    from scripts.run_split import plan, source, train

    if source() != expected:
        raise ValueError("wrong torchcst runtime or runner")
    cfg = next(
        c
        for c in plan("scale", "wiki")
        if all(c[k] == row[k] for k in ("width", "arm", "mult"))
    )
    cfg.update(seed=row["seed"], lr=row["lr"])
    if verify_only:
        print(json.dumps(cfg))
        return
    if score:
        score_tail(cfg, Path(data), Path(dest), expected)
        return
    train(cfg, Path(data), Path(dest), "cuda")


def replay(index, row, data, out, verify_only=False, score=False):
    # A clean interpreter ensures that no cached scripts module shadows the copy.
    data = data.resolve()
    dest = (out / f"{index:03d}").resolve()
    if not verify_only and not score and dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        hashes = stage(root, row["explicit_spectral"])
        shutil.copyfile(Path(__file__), root / "width_entry.py")
        args = json.dumps([row, str(data), str(dest), hashes, verify_only, score])
        # A relative torchcst/src still refers to the caller's checkout after
        # the child switches to its isolated scripts directory.
        env = os.environ.copy()
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = os.pathsep.join(
                str(Path(p).resolve()) for p in env["PYTHONPATH"].split(os.pathsep)
            )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import json,sys,width_entry; width_entry.execute(*json.loads(sys.argv[1]))",
                args,
            ],
            cwd=root,
            env=env,
            check=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, help="Run this zero-based trial on CUDA.")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("evidence/width-replay"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Check source and print the training config without training.",
    )
    mode.add_argument(
        "--score-tail",
        action="store_true",
        help="Reload an existing trial and score the disjoint validation slice on CUDA.",
    )
    args = p.parse_args()
    rows = list(schedule())
    if args.index is None:
        if args.verify_only or args.score_tail:
            p.error("--verify-only and --score-tail require --index")
        for i, row in enumerate(rows):
            print(json.dumps(dict(index=i, **row)))
    elif 0 <= args.index < len(rows):
        replay(
            args.index,
            rows[args.index],
            args.data,
            args.out,
            args.verify_only,
            args.score_tail,
        )
    else:
        p.error("invalid trial index")


if __name__ == "__main__":
    main()

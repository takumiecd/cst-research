"""Train a bias-free Dense FFN matched to a registered fg26 parameter budget."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_width as width

STUDY = "split-ffn-thin-fast-20261226"
JOB = "tf26"
WIDTHS = (256, 512, 1024)
LABELS = ("4096", "28D", "56D", "112D")


def setting(d, seed, name):
    if name not in LABELS or d not in WIDTHS or seed not in fits.SEEDS:
        raise ValueError("unplanned thin model")
    m = 4096 // d if name == "4096" else int(name[:-1])
    return {
        "width": d,
        "seed": seed,
        "rule": name,
        "hidden": 5 * m,
        "atoms_matched": m * d,
    }


def schedule():
    rows = []
    for j, seed in enumerate(fits.SEEDS):
        for d in WIDTHS[j:] + WIDTHS[:j]:
            rows.extend(setting(d, seed, name) for name in LABELS[j:] + LABELS[:j])
    return rows


def config(item, plan, smoke=False):
    d, seed, label = (item[k] for k in ("width", "seed", "rule"))
    if item != setting(d, seed, label):
        raise ValueError("unknown comparison")
    cfg = fits.config(fits.row(d, seed, "thin_" + label, 0, 0, 0), plan, smoke)
    cfg.update(hidden=item["hidden"], expand=item["hidden"] / cfg["width"])
    return cfg


def builder(original):
    def thin(cfg, device):
        import torch

        d, h = cfg["width"], cfg["hidden"]
        model, sites = original({**cfg, "expand": 4}, "cpu")
        if cfg["arm"] != "dense" or cfg["mult"] or sites:
            raise ValueError("not a standard dense model")
        for i, b in enumerate(model.blocks):
            for name, no, ni in (("up", h, d), ("down", d, h)):
                path = f"blocks.{i}.{name}"
                salt = int.from_bytes(
                    hashlib.sha256(path.encode()).digest()[:4], "little"
                )
                torch.manual_seed(cfg["seed"] + salt)
                setattr(b, name, torch.nn.Linear(ni, no, bias=False))
        if (
            sum(p.numel() for p in model.parameters())
            != 12 * d * d + 590 * d + 6 * h * d
        ):
            raise ValueError("unexpected trainable parameter count")
        return model.to(device), {}

    return thin


def registered(runtime, runner, *, audit=False):
    doc = json.loads((width.REPO / width.REGISTRY / f"{STUDY}.json").read_text())
    spec = doc["protocol"]
    if (
        doc["id"] != STUDY
        or spec["job"] != JOB
        or spec["parent"] != fast.STUDY
        or spec["plan"] != schedule()
        or spec["runtime"] != runtime
        or spec["runner"] != runner
        or not all(re.fullmatch("[0-9a-f]{64}", value) for value in (runtime, runner))
        or doc["source_commit"] != spec["kernel"]["revision"]
        or spec["original"] != width.protocol()["source_hashes"]
        or spec["steps"] != 7680
        or spec["seeds"] != list(fits.SEEDS)
        or "scripts/split_ffn_thin.py" not in spec["source_hashes"]
        or "scripts/split_ffn_fast.py" not in spec["source_hashes"]
        or f"docs/{fast.STUDY}-measures.csv" not in spec["historical"]
    ):
        raise ValueError("unexpected study, plan or source identity")
    groups = (
        ("source_hashes", "historical", "analysis_hashes")
        if audit
        else ("source_hashes",)
    )
    for group in groups:
        for path, sha in spec[group].items():
            if fits.digest(width.REPO / path) != sha:
                raise ValueError("source hash mismatch: " + path)
    return spec


def run(item, data, out, runtime, runner, *, smoke=False):
    import torch

    import scripts

    if "scripts.run_split" in sys.modules or "scripts.split_models" in sys.modules:
        raise RuntimeError("use a fresh interpreter")
    device = "cpu" if smoke else "cuda"
    if not smoke and (
        torch.cuda.get_device_name() != "NVIDIA RTX 6000 Ada Generation"
        or torch.cuda.get_device_capability() != (8, 9)
        or torch.__version__ != "2.9.1+cu128"
        or torch.version.cuda != "12.8"
    ):
        raise ValueError("wrong GPU or runtime")
    with tempfile.TemporaryDirectory() as tmp:
        # Use the exact fg26 source pair, including its staged selector. This
        # model instantiates no CST sites. The factory is pinned independently.
        expected = {
            "protocol": fast.stage(Path(tmp)),
            "runner": runner,
            "torchcst": runtime,
        }
        scripts.__path__ = [str(Path(tmp) / "scripts"), *scripts.__path__]
        from scripts import run_split as core

        if core.source() != expected:
            raise ValueError("source boundary drift")
        cfg = config(item, core.plan, smoke)
        with patch.object(core, "build", builder(core.build)):
            core.train(cfg, data, out, device)
            width.score_tail(cfg, data, out, expected, device)
            fits.verify(core, cfg, data, out, device)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--runner", required=True)
    ap.add_argument("--index", type=int)
    ap.add_argument("--runs", "--out", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--cpu-check", action="store_true")
    a = ap.parse_args()
    if a.cpu_check:
        if a.index is None or not a.runs:
            ap.error("CPU smoke requires --index and a separate --runs directory")
        fast.registered(a.runtime, a.runner)
        plan = schedule()
    else:
        plan = registered(a.runtime, a.runner)["plan"]
    if a.index is None:
        print(json.dumps(plan))
        return
    if not 0 <= a.index < len(plan):
        ap.error("invalid plan row")
    runs = a.runs or Path(f"evidence/{JOB}/runs")
    run(
        plan[a.index],
        a.data,
        runs / f"{a.index:03d}",
        a.runtime,
        a.runner,
        smoke=a.cpu_check,
    )


if __name__ == "__main__":
    main()

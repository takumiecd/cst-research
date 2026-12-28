"""Stdlib checks of FFN precision staging, source pinning, and paired decisions."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scripts
from scripts import split_ffn_precision as px
from scripts import split_width as width


def synthetic():
    losses = {
        "dense": (1, 1),
        "fp32": (1.017, 1.012),
        "tf32": (1.021, 1.016),
        "bf16": (1.019, 1.018),
    }
    for i, item in enumerate(px.schedule()):
        d, s, m, rule = (item[k] for k in ("width", "seed", "mult", "rule"))
        v, t = losses[rule]
        if rule == "tf32":
            v += (s - 846008) * 0.01
        yield {
            **item,
            "job": f"px26-{i:03d}",
            "order": str(s),
            "ordinary": str((d, s)),
            "ffn": str((d, s, m)),
            "initial": 5 + i / 1000,
            "prefix": v,
            "tail": t,
            "ms": {"dense": 2, "fp32": 4, "tf32": 2, "bf16": 1}[rule],
            "checkpoint_sha256": f"{i:064x}",
        }


class TestPrecision(unittest.TestCase):
    def test_schedule_matches_existing_112d_and_dense_settings(self):
        path = width.REPO / width.REGISTRY / (px.fast.STUDY + ".json")
        reference = json.loads(path.read_text())["protocol"]["plan"]
        rows = px.schedule()
        self.assertEqual(len(rows), 24)
        self.assertEqual({r["seed"] for r in rows[:8]}, {846007})
        for row in rows:
            rule = "112D" if row["mult"] else "dense"
            self.assertIn(dict(row, rule=rule), reference)
        for d in (512, 1024):
            orders = set()
            for seed in (846007, 846008, 846009):
                seq = tuple(
                    r["rule"] for r in rows if r["width"] == d and r["seed"] == seed
                )
                self.assertCountEqual(seq, ("dense", "fp32", "tf32", "bf16"))
                orders.add(seq)
            self.assertEqual(len(orders), 3)

    def test_only_two_selector_tokens_change(self):
        runners = px.runners()
        self.assertEqual(len(set(runners.values())), 3)
        self.assertEqual(runners["fp32"], runners["dense"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            px.fast.stage(root)
            original = (root / "scripts/split_models.py").read_bytes()
            for arm in px.ARMS:
                with tempfile.TemporaryDirectory() as tmp2:
                    path = Path(tmp2)
                    source = px.stage(path, arm)
                    self.assertEqual(source["runner"], runners[arm])
                    name = "FP32" if arm == "dense" else arm.upper()
                    new = (path / "scripts/split_models.py").read_bytes()
                    needle = (px.SELECTOR + name).encode()
                    self.assertEqual(new.count(needle), 2)
                    self.assertEqual(
                        new.replace(needle, (px.SELECTOR + "FP32").encode()), original
                    )
                    self.assertEqual(
                        (path / "scripts/run_split.py").read_bytes(),
                        (root / "scripts/run_split.py").read_bytes(),
                    )

    def test_smoke_cannot_launch_training_or_accept_source_drift(self):
        runtime, revision = "a" * 64, "b" * 40
        spec = {
            "job": px.JOB,
            "template": px.fast.STUDY,
            "steps": 7680,
            "seeds": list(px.fits.SEEDS),
            "plan": px.schedule(),
            "runtime": runtime,
            "runners": px.runners(),
            "margins": px.MARGINS,
            "kernel": {"job": "kp14", "sha256": "c" * 64, "revision": revision},
            "source_hashes": {n: px.fits.digest(width.REPO / n) for n in px.TRAINING},
            "analysis_hashes": {n: px.fits.digest(width.REPO / n) for n in px.ANALYSIS},
        }
        doc = {
            "id": px.STUDY,
            "source_commit": revision,
            "status": "PLANNED",
            "protocol": spec,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(px, "REG", Path(tmp) / "plan.json"),
        ):
            px.REG.write_text(json.dumps(doc))
            self.assertEqual(px.registered(runtime, check=True), spec)
            with self.assertRaises(ValueError):
                px.registered(runtime)
            doc["status"] = "RUNNING"
            px.REG.write_text(json.dumps(doc))
            self.assertEqual(px.registered(runtime, audit=True), spec)
            with self.assertRaises(ValueError):
                px.registered(runtime, check=True)
            with self.assertRaises(ValueError):
                px.registered("0" * 64)
            spec["runners"]["bf16"] = spec["runners"]["fp32"]
            px.REG.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                px.registered(runtime)
            spec["runners"] = px.runners()
            spec["source_hashes"][px.TRAINING[-1]] = "0" * 64
            px.REG.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "source drift"):
                px.registered(runtime)

    def test_decisions_use_both_slices_and_separate_references(self):
        series = px.tables(list(synthetic()))
        self.assertEqual(
            {k: len(v) for k, v in series.items()},
            {"measures": 24, "pairs": 30, "summary": 10},
        )
        cells = {
            (x["arm"], x["reference"]): x
            for x in series["summary"]
            if x["width"] == 512
        }
        self.assertEqual(cells["tf32", "fp32"]["mean_pass"], 1)
        self.assertEqual(cells["tf32", "fp32"]["seeds_pass"], 2)
        self.assertEqual(cells["tf32", "fp32"]["median_speedup"], 2)
        self.assertEqual(cells["tf32", "dense"]["mean_pass"], 0)
        self.assertEqual(cells["bf16", "dense"]["mean_pass"], 1)
        self.assertEqual(cells["bf16", "fp32"]["mean_pass"], 0)
        self.assertNotIn(("fp32", "fp32"), cells)

    def test_reject_unpaired_or_partial_runs(self):
        rows = list(synthetic())
        for key, value in (
            ("order", "different"),
            ("ffn", "different"),
            ("ordinary", "different"),
            ("job", "fg26-000"),
            ("checkpoint_sha256", rows[0]["checkpoint_sha256"]),
            ("ms", 0),
            ("prefix", float("nan")),
            ("penalty", 1.0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                px.tables([*rows[:2], dict(rows[2], **{key: value}), *rows[3:]])
        with self.assertRaises(ValueError):
            px.tables(rows[:-1])

    def test_replay_records_all_three_observations_and_never_selects(self):
        final = {"val_ce": 2.0, "accuracy": 0.4}
        observations = iter([final, dict(final, val_ce=2.00003), final])

        def write(path, data):
            path.write_text(json.dumps(data))

        core = SimpleNamespace(evaluate=lambda: next(observations), write=write)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(scripts, "run_split", core, create=True),
            patch.object(px, "_score_tail", lambda *args: core.evaluate()),
            redirect_stdout(io.StringIO()),
        ):
            dest = Path(tmp)
            write(dest / "result.json", {"final": final})
            with self.assertRaisesRegex(ValueError, "tolerance"):
                px._gpu_reload({}, None, dest, {}, "cuda")
            values = json.loads((dest / "reload.json").read_text())["differences"]
            self.assertEqual(len(values), 3)
            self.assertGreater(values[1]["val_ce"], 1e-5)

"""Synthetic full-panel checks. No real fg26 checkpoint or GPU is required."""

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast_endpoint as ef
from scripts import split_ffn_fast_endpoint_report as report


def token(*values):
    return hashlib.sha256(repr(values).encode()).hexdigest()


def training_rows():
    history = report.audit.historical()
    for i, fit in enumerate(report.budget.schedule()):
        d, seed = fit["width"], fit["seed"]
        yield {
            **fit,
            "job": f"fg26-{i:03d}",
            "order": history[d, seed]["order"],
            "atoms": d * fit["mult"],
            "ordinary": token(d, seed),
            "ffn": token(d, seed, fit["mult"]),
            "initial": 6.0,
            "checkpoint_sha256": token("checkpoint", i),
            "result_sha256": token("result", i),
            "checked_sha256": token("checked", i),
        }


def protocol():
    return {
        "job": ef.JOB,
        "parent": ef.fast.STUDY,
        "parent_job": ef.fast.JOB,
        "runtime": copy.deepcopy(ef.RUNTIME),
        "parent_launch": ef.FG_LAUNCH,
        "record_steps": list(ef.PROBES),
        "replay_steps": 64,
        "checkpoints_per_model": [0, 7680],
        "endpoint_pairs": 3,
        "train_sha256": ef.TRAIN,
        "source_hashes": {
            name: ef.fits.digest(ef.width.REPO / name) for name in ef.FILES
        },
        "offsets": {str(s): [0, 1, 2, 3, 4, 6] for s in ef.fits.SEEDS},
        "plan": report.build_plan(list(training_rows())),
    }


def observations(rec):
    cfg = report.config(rec["fit"])
    cst = cfg["arm"] == "ffn"

    def point(early):
        common, extra = report.prior.fields(early)
        r = dict.fromkeys(common, 1.0)
        if cst:
            r.update(dict.fromkeys(extra, 1.0))
            r.update(change=2.0, centroid_stay=0.25, proposal_err=0.0)
        return r

    return {
        "input": rec,
        "config": cfg,
        "measurements": [
            dict(point(False), at=at, offset=i, next_offset=j)
            for at in (0, 7680)
            for i, j in ((0, 1), (2, 3), (4, 6))
        ],
        "trace": [dict(point(True), step=i) for i in ef.PROBES],
        "peak_allocated": 128,
        "peak_reserved": 256,
        "diagnostic_seconds": 1.25,
    }


class FastEndpointTest(unittest.TestCase):
    def test_registration_and_full_parent_binding(self):
        spec = protocol()

        def check(p):
            doc = {
                "id": ef.STUDY,
                "source_commit": ef.KERNEL["revision"],
                "protocol": p,
            }
            with patch.object(Path, "read_text", return_value=json.dumps(doc)):
                return ef.registered()

        self.assertEqual(check(spec), spec)
        for key, value in (
            ("parent_job", "fb26"),
            ("endpoint_pairs", 2),
            ("record_steps", [1, 2]),
            ("train_sha256", "0" * 64),
            ("runtime", dict(ef.RUNTIME, tf32=True)),
            ("source_hashes", {}),
            ("plan", spec["plan"][:-1]),
            ("plan", spec["plan"][::-1]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**spec, key: value})
        for key in (
            "source",
            "checkpoint",
            "ordinary",
            "order",
            "folder",
            "result_sha256",
        ):
            plan = copy.deepcopy(spec["plan"])
            plan[1][key] = {
                "source": "fb26-001",
                "checkpoint": plan[0]["checkpoint"],
                "folder": "../",
                "result_sha256": "bad",
            }.get(key, token("drift"))
            with self.subTest(key=key), self.assertRaises(ValueError):
                ef.check_plan(plan)

    def test_selector_staging_and_no_fb26_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(ef.fast.stage(root), ef.SOURCE["protocol"])
            scripts = root / "scripts"
            files = [
                (name, ef.fits.digest(scripts / name))
                for name in ("run_split.py", "split_models.py")
            ]
            self.assertEqual(
                hashlib.sha256(json.dumps(files).encode()).hexdigest(),
                ef.SOURCE["runner"],
            )
        rows = list(training_rows())
        rows[0]["job"] = "fb26-000"
        with self.assertRaises(ValueError):
            report.build_plan(rows)

    def test_raw_evidence_and_csv_roundtrip(self):
        spec = protocol()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp) / "runs"
            folder.mkdir()
            (folder / "verified.json").write_text(json.dumps(ef.RUNTIME))
            for rec in spec["plan"]:
                (folder / (rec["folder"] + ".json")).write_text(
                    json.dumps(observations(rec))
                )
            pairs, traces = report.verify_gpu(folder, spec)
            self.assertEqual((len(pairs), len(traces)), (270, 360))
            dest = Path(tmp) / "tables"
            report.report(spec, folder, dest)
            report.report(spec, None, dest)
            summary = report.read(dest / f"{ef.STUDY}-summary.csv")
            self.assertEqual(len(summary), 30)
            for row in summary:
                self.assertEqual(
                    float(row["relative_to_dense"]),
                    1.0 if row["rule"] == "dense" else 2.0,
                )
            for lines, pos, field, change in (
                (pairs, -1, "next_offset", 5),
                (pairs, 0, "at", 7680),
                (pairs, 1, "pair", 0),
                (pairs, 1, "peak_allocated", 1000),
                (pairs, 4, "source", "fb26-000"),
                (pairs, 5, "next_gain", float("nan")),
                (traces, 4, "step", 2),
                (traces, 3, "sha256", token("elsewhere")),
                (traces, 8, "relative_diag", 0.2),
            ):
                with (
                    self.subTest(field=field),
                    patch.dict(lines[pos], {field: change}),
                    self.assertRaises(ValueError),
                ):
                    report.verify_tables(spec, pairs, traces)
            with self.assertRaises(ValueError):
                report.verify_tables(spec, pairs[:-1], traces)
            row = observations(spec["plan"][1])
            row["config"]["transport_second"] = True
            (folder / "001.json").write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                report.verify_gpu(folder, spec)
            (folder / "001.json").unlink()
            with self.assertRaises(ValueError):
                report.verify_gpu(folder, spec)

    def test_optimizer_identity_and_moments(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        model = torch.nn.Linear(2, 4, bias=False)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        initial = ef.initial_hashes(model)
        start = copy.deepcopy(model.state_dict())
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        ck = {
            "model": copy.deepcopy(model.state_dict()),
            "optimizer": copy.deepcopy(opt.state_dict()),
        }

        def check():
            current = torch.nn.Linear(2, 4, bias=False)
            current.load_state_dict(start)
            ef.check_state(
                current,
                torch.optim.Adam(current.parameters(), lr=0.001),
                initial,
                ck,
                1,
            )

        check()
        with (
            patch.dict(initial, ordinary=token("other")),
            self.assertRaises(ValueError),
        ):
            check()
        state = ck["optimizer"]["state"][0]
        for k, v in (
            ("step", 0),
            ("exp_avg", torch.zeros(1)),
            ("exp_avg_sq", torch.zeros(1)),
        ):
            with patch.dict(state, {k: v}), self.assertRaises(ValueError):
                check()
        with (
            patch.dict(ck["optimizer"]["param_groups"][0], weight_decay=0.1),
            self.assertRaises(ValueError),
        ):
            check()

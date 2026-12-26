"""CPU checks for the isolated wide FFN experiment. All measurements here are synthetic."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as report
from scripts import split_ffn_wide as wide
from scripts import split_width as width
from scripts.split_4096_report import read

PINS = (wide.RUNTIME, wide.RUNNER)


def template(phase, task):
    return [
        {
            "phase": phase,
            "task": task,
            "arm": arm,
            "width": 1024,
            "heads": 32,
            "mult": m,
            "layers": 3,
            "expand": 4,
            "batch": 24,
            "steps": 7680,
            "transport_first": True,
            "transport_second": False,
        }
        for arm, m in (("ffn", 7), ("dense", 0))
    ]


class WideTest(unittest.TestCase):
    def test_schedule_and_all_configs(self):
        plan = wide.schedule()
        wide.check_plan(plan)
        self.assertEqual(len(plan), 45)
        self.assertEqual(
            {(r["width"], r["seed"], r["mult"]) for r in plan},
            {
                (d, s, m)
                for d in (768, 1536, 2048)
                for s in (846007, 846008, 846009)
                for m in (0, 56, 90, 112, 160)
            },
        )
        for r in plan:
            d, m = r["width"], r["mult"]
            lr = 0.001 * (256 / d)
            cfg = wide.config(r, template)
            expected = fits.config(dict(r, width=1024), template)
            expected.update(width=d, heads=d // 32, lr=lr, atom_scale=r["eta"] / lr)
            self.assertEqual(cfg, expected)
            self.assertEqual(cfg["rule"], f"{m}D" if m else "dense")
            if m:
                eta = 0.13571109374364215 / math.sqrt(
                    0.7056169864999123 * m + 0.017175278189466237 * m**2
                )
                k = 0.000125 * math.sqrt(m / 112) / math.sqrt(d / 256)
                self.assertAlmostEqual(lr * cfg["atom_scale"], eta, places=15)
                self.assertAlmostEqual(cfg["penalty"] * eta, k, places=15)
            else:
                self.assertEqual((cfg["atom_scale"], cfg["penalty"]), (0, 0))
        for change in (
            {"width": 1024},
            {"mult": 28},
            {"rule": "dense"},
            {"seed": 0},
        ):
            with self.assertRaises(ValueError):
                wide.config({**plan[1], **change}, template)
        with self.assertRaises(ValueError):
            wide.check_plan(plan[::-1])

    def test_config_scoped_to_one_run(self):
        original = fits.config

        def fit(item, data, dest, runtime, runner, cpu_check):
            self.assertEqual((runtime, runner), PINS)
            self.assertTrue(cpu_check)
            cfg = fits.config(item, template, cpu_check)
            self.assertEqual(
                [cfg[k] for k in ("width", "heads", "steps", "mult", "lr")],
                [128, 4, 4, 32, 0.000125],
            )
            self.assertEqual(cfg["atom_scale"], item["eta"] / cfg["lr"])
            raise RuntimeError("stop")

        with (
            patch.object(fast, "run", fit),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            wide.run(wide.schedule()[1], Path("data"), Path("unused"), *PINS, True)
        self.assertIs(fits.config, original)

    def test_local_registration_and_pins(self):
        parent = report.spec(fast.STUDY)
        self.assertEqual((parent["runtime"], parent["runner"]), PINS)
        key = "scripts/split_ffn_wide.py"
        th = "scripts/split_ffn_threshold.py"
        spec = {
            "job": wide.JOB,
            "template": fast.STUDY,
            "kernel": parent["kernel"],
            "runtime": PINS[0],
            "runner": PINS[1],
            "primary_mult": 112,
            "margin": 0.02,
            "plan": wide.schedule(),
            "source_hashes": {
                **parent["source_hashes"],
                key: fits.digest(width.REPO / key),
            },
            "analysis_hashes": {th: fits.digest(width.REPO / th)},
        }

        def check(**changes):
            record = {"id": wide.STUDY, "protocol": {**spec, **changes}}
            with patch.object(Path, "read_text", return_value=json.dumps(record)):
                return wide.registered(*PINS, audit=True)

        self.assertEqual(check(), wide.schedule())
        for change in (
            {"job": fast.JOB},
            {"plan": spec["plan"][:-1]},
            {"runtime": PINS[1]},
            {"runner": PINS[0]},
            {"primary_mult": 90},
            {"margin": 0.03},
            {"source_hashes": {**spec["source_hashes"], key: "0" * 64}},
            {"analysis_hashes": {th: "0" * 64}},
        ):
            with self.assertRaises(ValueError):
                check(**change)
        for flags in (["--runtime", PINS[0]], ["--runner", PINS[1]]):
            with (
                patch("sys.argv", ["wide", *flags]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                wide.main()

    def test_matched_control_and_two_slice_rule(self):
        plan = wide.schedule()

        def trial(runs, i, item, job):
            hashes = width.protocol()["source_hashes"]
            self.assertEqual((hashes["runtime"], hashes["explicit"]), PINS)
            d, s, m = item["width"], item["seed"], item["mult"]
            # The 112D condition passes on average at 768 despite an individual miss.
            # At 2048 it fails only on the tail. Other counts cannot rescue it.
            tail = (
                0.03 if m == 112 and (d == 2048 or (d == 768 and s == 846007)) else 0.0
            )
            return {
                **item,
                "job": f"{job}-{i:03d}",
                "params": report.parameters(d, m),
                "lr": 0.001 * (256 / d),
                "order": str(s),
                "ordinary": f"{d}-{s}",
                "ffn": str(i),
                "initial": 5.0,
                "checkpoint_sha256": f"{i:064x}",
                **{k: 1.5 + (tail if k == "tail" else 0.0) for k in report.HISTORY},
            }

        historical = report.historical
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                report, "table", side_effect=AssertionError("prior measurements")
            ),
            patch.object(report, "audit", trial),
        ):
            root = Path(tmp)
            result = wide.audit(root, root, plan, *PINS)
            self.assertEqual(wide.audit(root, root, plan, *PINS), result)
            self.assertIs(report.historical, historical)
            self.assertEqual(result["counts"], {"measures": 45, "gaps": 36, "grid": 12})
            self.assertFalse(result["all_widths_within_margin"])
            self.assertEqual(
                [
                    (r["width"], r["within_margin"], r["passes"])
                    for r in result["primary"]
                ],
                [(768, 1, 2), (1536, 1, 3), (2048, 0, 0)],
            )
            grid = root / f"{wide.STUDY}-grid.csv"
            self.assertEqual(sum(r["role"] == "exploratory" for r in read(grid)), 9)
            gaps = read(root / f"{wide.STUDY}-gaps.csv")
            for row in gaps:
                reference = row["reference"]
                self.assertTrue(reference.startswith("fw26-"))
                dense = plan[int(reference.split("-")[-1])]
                self.assertEqual(dense["rule"], "dense")
                self.assertEqual(
                    (dense["width"], dense["seed"]),
                    (int(row["width"]), int(row["seed"])),
                )
            grid.write_text("altered\n")
            with self.assertRaisesRegex(ValueError, "inconsistent grid"):
                wide.audit(root, root, plan, *PINS)
            for key in ("job", "lr", "ordinary", "order", "checkpoint_sha256"):

                def corrupt(*args, key=key):
                    row = trial(*args)
                    if args[1] == 1:
                        row[key] = "0" * 64
                    return row

                with (
                    patch.object(report, "audit", corrupt),
                    self.assertRaises(ValueError),
                ):
                    wide.tables(root, plan, *PINS)
        self.assertIs(report.historical, historical)


if __name__ == "__main__":
    unittest.main()

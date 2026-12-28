"""Check identifiability, input integrity and paired summaries with synthetic fits."""

import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_refine as app
from scripts import split_ffn_threshold as th

RUNTIME = "a" * 64
RUNNER = "b" * 64


class FollowupTest(unittest.TestCase):
    def test_identifiability_of_one_threshold(self):
        """Every current D log D threshold pattern admits some power exponent."""
        items = th.budget.schedule() + th.schedule(3)

        def scaled(d, m):
            # All observed widths are powers of two.
            return Fraction(m, d.bit_length() - 1)

        def crossing(points, c):
            rows = [
                {"width": d, "atoms": d * m, "g": 0.01 if scaled(d, m) >= c else 0.03}
                for d, m in points
            ]
            return th.crossing(rows, 0.02)

        for smallest, count in ((256, 18), (128, 25)):
            points = {
                (x["width"], x["mult"])
                for x in items
                if x["width"] >= smallest and x["mult"]
            }
            cuts = {scaled(d, m) for d, m in points}
            cuts.add(max(cuts) + 1)
            self.assertEqual(len(cuts), count)
            for cut in cuts:
                result = crossing(points, cut)
                self.assertEqual(result["d_log_d"], 1)
                self.assertNotEqual(result["alpha_min_open"], "")
            if smallest == 256:
                # A hypothetical extra cell can distinguish the two families.
                # It is not part of the frozen training schedule.
                self.assertNotIn((256, 89), points)
                result = crossing(points | {(256, 89)}, Fraction(89, 8))
                self.assertEqual(result["d_log_d"], 1)
                self.assertEqual(result["alpha_min_open"], "")

    def test_plan_and_eligibility(self):
        items = th.budget.schedule() + th.schedule(3)
        self.assertEqual(len({(x["width"], x["mult"], x["seed"]) for x in items}), 87)
        self.assertEqual([len(th.schedule(k)) for k in range(4)], [9, 36, 39, 42])
        self.assertEqual(
            [
                sum(x["width"] == d for x in th.schedule(3))
                for d in (128, 256, 512, 1024)
            ],
            [24, 12, 6, 0],
        )
        self.assertGreater(5 * (112 * 128), 4 * 128**2)

    def test_crossing_and_common_response_have_different_requirements(self):
        cells = [
            {
                "width": d,
                "mult": m,
                "rule": f"{m}D",
                "atoms": d * m,
                "g": 0.04 if m < 100 else 0.01,
            }
            for d in (256, 512, 1024)
            for m in (56, 112)
        ]
        cells.append(
            {"width": 256, "mult": 90, "rule": "90D", "atoms": 90 * 256, "g": 0.021}
        )
        crossed = th.crossing(cells, 0.02)
        self.assertEqual((crossed["linear"], crossed["d_log_d"]), (1, 0))
        self.assertAlmostEqual(
            crossed["alpha_max_open"], math.log(112 * 1024 / (90 * 256)) / math.log(4)
        )
        self.assertGreater(th.curve(cells, 0.005)["d_log_d"], 0.005)
        # At the same threshold the log law can fit the boundary despite a
        # reversal of the full response at two passing counts.
        cells[-1]["g"] = 0.02
        cells[5]["g"] = 0.0  # 112 / log2(1024) < 90 / log2(256)
        self.assertEqual(th.crossing(cells, 0.02)["d_log_d"], 1)
        self.assertGreater(th.curve(cells, 0.005)["d_log_d"], 0.005)

    def test_combined_audit(self):
        base, extra = th.budget.schedule(), th.schedule(3)
        refs = th.audit.historical()
        controls = th.audit.matched(th.audit.table(th.fits.STUDY, "measures"))

        def fixture(_runs, plan, job, runtime, runner):
            self.assertEqual((runtime, runner), (RUNTIME, RUNNER))
            rows = []
            for i, x in enumerate(plan):
                d, s, m = x["width"], x["seed"], x["mult"]
                ref = refs[max(256, d), s]
                gap = 0 if not m else 0.03 if m < 100 else 0.01
                initial = (
                    controls[d, s, "base"]["initial"]
                    if d > 256 and m * d == 4096
                    else 6
                )
                rows.append(
                    {
                        **x,
                        "job": f"{job}-{i:03d}",
                        "order": ref["order"],
                        "ordinary": f"{s}-{d}",
                        "ffn": f"{s}-{d}-{m}",
                        "lr": float(ref["lr"]),
                        "initial": initial,
                        "params": th.audit.parameters(d, m),
                        "atoms": d * m,
                        "checkpoint_sha256": f"{job}-{i}",
                        **{k: float(ref[k]) + gap for k in th.audit.HISTORY},
                    }
                )
            return rows

        spec = {
            "runtime": RUNTIME,
            "runner": RUNNER,
            "plan": extra,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(app.fast, "registered", return_value=base),
            patch.object(app.fast, "audit_rows", fixture),
        ):
            root = Path(tmp)
            parent, spec["parent_measures_sha256"] = app.checked_parent(
                root, RUNTIME, RUNNER
            )
            counts = app.audit(spec, root, root, root)
            self.assertEqual(
                counts,
                {"measures": 42, "gaps": 75, "grid": 25, "crossings": 16, "curve": 14},
            )
            main = th.audit.read(root / f"{app.STUDY}-crossings.csv")[0]
            self.assertEqual(
                (main["group"], main["lower_128"], main["cut"]), ("main", "", "0.02")
            )
            self.assertEqual((main["d_log_d"], main["linear"]), ("0", "1"))
            self.assertEqual(app.audit(spec, root, root, root), counts)
            with self.assertRaisesRegex(ValueError, "parent evidence"):
                app.audit(dict(spec, parent_measures_sha256="bad"), root, root, root)
            (root / f"{app.STUDY}-grid.csv").write_text("broken")
            with self.assertRaisesRegex(ValueError, "inconsistent grid"):
                app.audit(spec, root, root, root)
            extra_rows = th.audit.read(root / f"{app.STUDY}-measures.csv")
            with self.assertRaises(ValueError):
                app.tables(parent, extra_rows[:-1])
            parent[0]["ce1920"] = "0"
            with self.assertRaisesRegex(ValueError, "Dense replay"):
                app.tables(parent, extra_rows)

    def test_registration(self):
        script = "scripts/split_ffn_refine.py"
        spec = {
            "job": app.JOB,
            "runtime": RUNTIME,
            "runner": RUNNER,
            "level": app.LEVEL,
            "parent": app.fast.STUDY,
            "plan": th.schedule(app.LEVEL),
            "analysis_hashes": {},
            "historical": {},
            "source_hashes": {script: app.digest(app.width.REPO / script)},
        }

        def check(**changes):
            doc = {"id": app.STUDY, "protocol": {**spec, **changes}}
            with patch.object(Path, "read_text", return_value=json.dumps(doc)):
                return app.registered(RUNTIME, RUNNER, True)

        self.assertEqual(check(), spec)
        for change in (
            {"job": "fg26"},
            {"level": 1},
            {"parent": "wrong"},
            {"runner": RUNTIME},
            {"runtime": RUNNER},
            {"source_hashes": {}},
            {"analysis_hashes": {script: RUNTIME}},
            {"historical": {script: RUNNER}},
            {"plan": th.schedule(2)},
        ):
            with self.assertRaises(ValueError):
                check(**change)

    def test_published_tables_if_present(self):
        root = app.width.REPO
        if not (root / "docs" / f"{app.STUDY}-measures.csv").is_file():
            self.skipTest("awaiting full execution and audit")
        spec = th.audit.spec(app.STUDY)
        app.registered(spec["runtime"], spec["runner"], True)
        tables = app.tables(
            th.audit.table(app.fast.STUDY, "measures"),
            th.audit.table(app.STUDY, "measures"),
        )
        for key, rows in tables.items():
            self.assertEqual(
                th.audit.table(app.STUDY, key),
                [{k: str(v) for k, v in x.items()} for x in rows],
            )

"""Prediction identities, disjoint calibration, and measured evidence."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts import split_ffn_backtest as bt
from scripts import split_ffn_count as count
from scripts import split_ffn_fixed as fixed
from scripts import split_ffn_motion_target as motion
from scripts import split_ffn_prediction as p
from scripts import split_width as width


def read(tag):
    return p.read(p.DOCS / (p.STUDY + "-" + tag + ".csv"))


class PredictionTest(unittest.TestCase):
    def test_provenance(self):
        study = json.loads(
            (width.REPO / width.REGISTRY / (p.STUDY + ".json")).read_text()
        )
        self.assertEqual(study["status"], "COMPLETED")
        spec = study["protocol"]
        for section in ("source_hashes", "inputs", "results"):
            for file, digest in spec[section].items():
                self.assertEqual(count.sha(width.REPO / file), digest, file)
        self.assertFalse(set(spec["old_seeds"]) & set(p.SEEDS))
        self.assertNotIn(fixed.WIDTH_SEED, (*p.SEEDS, *count.SEEDS))
        self.assertEqual(fixed.FIXED, ((0.001, 1.0),))
        self.assertEqual(len(read("widths")), 24)
        for row in read("widths"):
            self.assertEqual(int(row["seed"]), fixed.WIDTH_SEED)
            self.assertEqual(
                float(row["strength"]), 0.001 * min(1, 256 / int(row["width"]))
            )

    def test_inversion_and_calibration(self):
        cal, grad = p.calibration(), p.small_gradients()
        self.assertTrue(0 < cal[1] < 1)
        for r in (0.3, 0.5, 0.8):
            for u in (0.0, 1e-7, 0.001):
                a = p.ceiling(u, 0.001, r)
                self.assertAlmostEqual(p.retain(a, u, 0.001), r)
                self.assertLess(p.retain(1.01 * a, u, 0.001), r)
        for m in (7, 21, 28, 84, 204):
            change = p.predict(m, 0.001, 1, cal, grad)["predicted"]
            self.assertAlmostEqual(motion.inverse(change), m, places=9)
        self.assertEqual(
            [(d, v) for d, a, v in fixed.schedule() if a == "qk"],
            [(128, 0.001), (256, 0.001), (512, 0.0005), (1024, 0.00025)],
        )

    def test_forecasts(self):
        cal, grad = p.calibration(), p.small_gradients()
        with tempfile.TemporaryDirectory() as folder:

            def check(tag, rows):
                f = Path(folder) / (tag + ".csv")
                p.save(f, rows)
                self.assertEqual(p.read(f), read(tag))

            check("plan", p.forecast())
            check(
                "fixed-plan", [p.predict(m, 0.001, 1.0, cal, grad) for m in p.BUDGETS]
            )
            rms, ret = bt.compare(
                read("fixed-plan") + read("plan"), read("fixed") + read("cpu")
            )
            self.assertEqual((len(rms), len(ret)), (19, 48))
            check("rms", rms)
            check("retention", ret)
            check("quality", list(bt.quality()))
            check("grid", list(bt.fixed_grid(read("widths"))))

    def test_fixed_conditions(self):
        grid = read("grid")
        self.assertEqual(len({(r["width"], r["arm"], r["mult"]) for r in grid}), 72)
        for r in grid:
            self.assertEqual(float(r["penalty"]), 1.0)
            self.assertEqual(float(r["eta"]), 0.001 * min(1, 256 / int(r["width"])))
            self.assertEqual(
                int(r["within"]),
                int(max(float(r["delta_prefix"]), float(r["delta_tail"])) <= 0.02),
            )
        for seed in p.SEEDS:
            rows = [
                r
                for tag in ("fixed", "cpu", "target")
                for r in read(tag)
                if int(r["seed"]) == seed
            ]
            self.assertEqual(len(rows), 9)
            (dense,) = [r for r in read("dense") if int(r["seed"]) == seed]
            self.assertEqual({r["order"] for r in rows}, {dense["order"]})
            for m in p.BUDGETS:
                same = [r for r in rows if int(r["mult"]) == m]
                self.assertEqual(len({r["initial"] for r in same}), 1)
                self.assertEqual(len({r["branch_rms"] for r in same}), 1)
            for r in rows:
                self.assertGreater(float(r["change"]), 0)
                for role in ("up", "down"):
                    self.assertEqual(int(r[role + "_valid"]), 6 * 256 * int(r["mult"]))

    def test_width_scaling(self):
        from scripts import split_ffn_prediction_scaling as scaling

        rows = read("scaling")
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({(r["width"], r["seed"], r["arm"]) for r in rows}), 36)
        for r in rows:
            d = int(r["width"])
            self.assertIn(int(r["seed"]), scaling.SEEDS)
            self.assertEqual(float(r["eta"]), 0.001 * min(1, 256 / d))
            self.assertEqual(float(r["penalty"]), 1)
            u = {r["role1"]: float(r["u1"]), r["role2"]: float(r["u2"])}
            counts = scaling.counts(d, r["arm"], float(r["eta"]), u)
            self.assertEqual(counts, {k: int(r[k]) for k in ("logged", "constant")})
            if d <= 256:
                self.assertEqual(counts["logged"], counts["constant"])
            else:
                self.assertGreater(counts["constant"], counts["logged"])

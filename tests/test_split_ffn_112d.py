"""Audit both the paired count extension and initial center coefficients."""

import csv
import json
import math
import statistics
import unittest

from scripts import split_ffn_count as trial
from scripts import split_width as base

NAME = "split-ffn-112d-20261226"


class CountExtension(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = base.REPO / base.REGISTRY / (NAME + ".json")
        cls.study = json.loads(path.read_text())
        cls.plan = cls.study["protocol"]

    def table(self, name, key):
        path = base.REPO / "docs" / (name + ".csv")
        self.assertEqual(trial.sha(path), self.plan[key])
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    def test_measurements(self):
        self.assertEqual(self.study["status"], "COMPLETED")
        self.assertEqual(
            trial.sha(trial.__file__), self.plan["source_hashes"]["consumer"]
        )
        self.assertEqual(self.plan["mult"], 112)
        self.assertEqual(self.plan["steps"], 7680)
        self.assertEqual(tuple(self.plan["seeds"]), trial.SEEDS)
        self.assertEqual(self.plan["total_fits"], 3)
        ref = self.table(
            self.plan["reference"] + "-measures", "reference_measures_sha256"
        )
        ctrls = {
            (int(r["seed"]), int(r["mult"])): r
            for r in ref
            if r["job"] == "count26" and r["setting"] in ("fixed", "dense")
        }
        rows = self.table(NAME + "-measures", "measurements_sha256")
        self.assertEqual(len({r["checkpoint"] for r in rows}), 6)
        for i, (s, r) in enumerate(zip(trial.SEEDS * 2, rows, strict=True)):
            job, rate = ("count112", 0.016) if i < 3 else ("count112h", 0.008)
            self.assertEqual(float(r["atom_lr"]), rate)
            self.assertEqual(float(r["movement_penalty"]), 1 / 64)
            if i >= 3:
                self.assertEqual(r["initial"], rows[i - 3]["initial"])
            self.assertEqual(
                (r["job"], int(r["trial"]), int(r["seed"])), (job, i % 3, s)
            )
            n = 112 * 256
            self.assertEqual((int(r["mult"]), int(r["atoms"])), (112, n))
            self.assertEqual(int(r["params"]), 937472 + 30 * n)
            self.assertEqual(int(r["ffn_params"]), 30 * n)
            for role, b in (("up", 1024), ("down", 256)):
                self.assertAlmostEqual(
                    float(r[role + "_init_max"]), math.sqrt(b / (3 * n)), places=7
                )
            self.assertRegex(r["checkpoint"], r"^[0-9a-f]{64}$")
            self.assertTrue(0 <= float(r["reload_diff"]) <= 1e-5)
            self.assertGreaterEqual(float(r["reserved_mib"]), float(r["allocated_mib"]))
            for key in (
                "ms",
                "setup_s",
                "allocated_mib",
                "initial",
                "ce1920",
                "ce3840",
                "ce5760",
                "prefix",
                "tail",
            ):
                self.assertTrue(0 < float(r[key]) < math.inf)
            for k in ("prefix", "tail"):
                for col, m in (("delta_", 0), ("vs56_", 56)):
                    self.assertAlmostEqual(
                        float(r[col + k]),
                        float(r[k]) - float(ctrls[s, m][k]),
                        places=10,
                    )

    def test_local_coefficient(self):
        self.assertEqual(
            trial.sha(base.REPO / "scripts/split_ffn_initial_transfer.py"),
            self.plan["probe_code_sha256"],
        )
        rows = self.table(NAME + "-gradients", "probe_sha256")
        expected = {
            (s, role, m)
            for s in trial.SEEDS
            for role in ("up", "down")
            for m in (7, 14, 28, 56, 112)
        }
        expected.update(
            (s, role, 7) for s in trial.SEEDS for role in ("q", "k", "v", "o")
        )
        self.assertEqual(len(rows), len(expected))
        for r in rows:
            role = r["role"]
            seed, m = int(r["seed"]), int(r["mult"])
            expected.remove((seed, role, m))
            ffn = role in ("up", "down")
            d = 256 if ffn else 128
            self.assertEqual(int(r["width"]), d)
            self.assertEqual(int(r["n"]), 6 * d * m)
            a = float(r["amplitude"])
            strength = float(r["strength"])
            self.assertAlmostEqual(
                a, math.sqrt((4 if role == "up" else 1) / (3 * m)), places=7
            )
            self.assertEqual(strength, 0.00025 if ffn else 0.001)
            self.assertLessEqual(float(r["u10"]), float(r["u50"]))
            self.assertTrue(0 <= float(r["half"]) <= 1)
            for q in ("10", "50"):
                grad = a * float(r["u" + q])
                value = (grad + 1e-8) / (grad + 1e-8 + strength * a * a)
                self.assertAlmostEqual(float(r["r" + q]), value, places=12)
        self.assertFalse(expected)

        def median(k, role):
            return statistics.median(
                float(r[k]) for r in rows if r["role"] == role and int(r["mult"]) == 7
            )

        for ref in ("v", "o"):
            retention = median("r50", ref)
            for role, expected_cap in (("up", 0.32), ("down", 0.66)):
                u = median("u50", role)
                factor = 0.00025 * retention / (1 - retention)
                bound = (u + math.sqrt(u**2 + 4 * factor * 1e-8)) / (2 * factor)
                self.assertAlmostEqual(bound, expected_cap, delta=0.01)
                self.assertAlmostEqual(
                    (bound * u + 1e-8) / (bound * u + 1e-8 + 0.00025 * bound**2),
                    retention,
                )

    def test_matched_first_update(self):
        rows = self.table(NAME + "-first", "first_sha256")
        self.assertEqual(len(rows), 9)
        order = set()
        for seed in trial.SEEDS:
            cur = {r["setting"]: r for r in rows if int(r["seed"]) == seed}
            self.assertEqual(set(cur), {"fixed", "half", "iso"})
            for key in (
                "order",
                "initial",
                "mult",
                "branch_rms",
                "up_amplitude",
                "down_amplitude",
            ):
                self.assertEqual(len({r[key] for r in cur.values()}), 1)
            order.add(cur["fixed"]["order"])
            for r in cur.values():
                self.assertEqual(int(r["mult"]), 112)
                self.assertTrue(math.isfinite(float(r["first_next_gain"])))
                self.assertGreater(float(r["first_change"]), 0)
            for k in ("up_position_rms", "down_position_rms"):
                self.assertAlmostEqual(
                    float(cur["iso"][k]) / float(cur["fixed"][k]), 0.5, delta=1e-4
                )
        self.assertEqual(len(order), len(trial.SEEDS))

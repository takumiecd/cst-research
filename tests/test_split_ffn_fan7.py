"""Verify allocation, matching and the reported differences to Dense."""

import csv
import json
import math
import unittest

from scripts import split_ffn_fan7 as trial
from scripts import split_width as base

NAME = "split-ffn-fan7-20261226"


class AllocationStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = base.REPO / base.REGISTRY / (NAME + ".json")
        cls.study = json.loads(path.read_text())
        cls.plan = cls.study["protocol"]

    def test_schedule_and_budget(self):
        self.assertEqual(self.plan["width"], 256)
        self.assertEqual(self.plan["steps"], 7680)
        self.assertEqual(tuple(self.plan["seeds"]), trial.count.SEEDS)
        self.assertEqual(self.plan["total_fits"], 6)
        self.assertEqual(
            trial.count.sha(trial.__file__), self.plan["source_hashes"]["allocation"]
        )
        expected = []
        for i, seed in enumerate(trial.count.SEEDS):
            pair = ("fan7", "equal") if i % 2 == 0 else ("equal", "fan7")
            expected.extend({"seed": seed, "allocation": k} for k in pair)
        self.assertEqual(list(trial.schedule()), expected)
        self.assertEqual(
            trial.COUNTS, {"fan7": (28 * 256, 7 * 256), "equal": (4480, 4480)}
        )
        for k, (up, down) in trial.COUNTS.items():
            self.assertEqual(self.plan["cases"][k], [up, down])
            self.assertEqual(up + down, 8960)
        self.assertEqual(trial.COUNTS["fan7"], (1024 * 7, 256 * 7))

    def read_table(self, name, key):
        path = base.REPO / "docs" / (name + "-measures.csv")
        self.assertEqual(trial.count.sha(path), self.plan[key])
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    def test_measured_pairs(self):
        self.assertEqual(self.study["status"], "COMPLETED")
        reference = self.read_table(self.plan["reference"], "reference_measures_sha256")
        dense = {
            int(r["seed"]): r
            for r in reference
            if r["job"] == "count26" and r["setting"] == "dense"
        }
        self.assertEqual(set(dense), set(trial.count.SEEDS))
        rows = self.read_table(NAME, "measurements_sha256")
        self.assertEqual(len(rows), self.plan["total_fits"])
        self.assertEqual(len({r["checkpoint"] for r in rows}), len(rows))
        for i, (row, spec) in enumerate(zip(rows, trial.schedule(), strict=True)):
            seed, arm = int(row["seed"]), row["allocation"]
            self.assertEqual((row["job"], int(row["trial"])), ("fan7pair", i))
            self.assertEqual({"seed": seed, "allocation": arm}, spec)
            counts = int(row["up"]), int(row["down"])
            self.assertEqual(counts, trial.COUNTS[arm])
            self.assertEqual(int(row["ffn_params"]), sum(counts) * 5 * 3)
            ctrl = dense[seed]
            self.assertEqual(
                int(row["params"]) - int(row["ffn_params"]),
                int(ctrl["params"]) - int(ctrl["ffn_params"]),
            )
            self.assertRegex(row["checkpoint"], r"^[0-9a-f]{64}$")
            for field in (
                "initial",
                "ce1920",
                "ce3840",
                "ce5760",
                "prefix",
                "tail",
                "ms",
                "setup_s",
                "allocated_mib",
                "reserved_mib",
            ):
                self.assertTrue(0 < float(row[field]) < math.inf)
            self.assertGreaterEqual(
                float(row["reserved_mib"]), float(row["allocated_mib"])
            )
            self.assertTrue(0 <= float(row["reload_diff"]) <= 1e-5)
            for k in ("prefix", "tail"):
                self.assertTrue(0 <= float(row[k + "_accuracy"]) <= 1)
                self.assertAlmostEqual(
                    float(row["delta_" + k]), float(row[k]) - float(ctrl[k]), places=10
                )

    def test_first_update_probe(self):
        path = base.REPO / "docs" / (NAME + "-initial.csv")
        self.assertEqual(trial.count.sha(path), self.plan["probe_sha256"])
        self.assertEqual(
            trial.count.sha(base.REPO / "scripts/split_ffn_fan7_probe.py"),
            self.plan["probe_code_sha256"],
        )
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        orders = {}
        for r, spec in zip(rows, trial.schedule(), strict=True):
            seed = int(r["seed"])
            self.assertEqual({"seed": seed, "allocation": r["allocation"]}, spec)
            self.assertEqual(orders.setdefault(seed, r["order"]), r["order"])
            for field in ("initial", "order"):
                self.assertRegex(r[field], r"^[0-9a-f]{64}$")
            for role, b, n in zip(
                ("up", "down"), (1024, 256), trial.COUNTS[r["allocation"]], strict=True
            ):
                self.assertAlmostEqual(
                    float(r[role + "_amplitude"]), math.sqrt(b / (3 * n)), places=6
                )
            self.assertAlmostEqual(
                float(r["first_next_gain"]),
                sum(float(r[k]) for k in ("up_gain", "down_gain", "interaction")),
                places=6,
            )
        self.assertEqual(len(set(orders.values())), 3)

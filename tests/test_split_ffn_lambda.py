"""Independent checks on the positive-penalty grid and the paired supplement."""

import csv
import hashlib
import itertools
import json
import math
import unittest
from collections import Counter

from scripts import split_ffn_lambda as trial
from scripts import split_width

NAME = "split-ffn-lambda-20261226"


class LambdaGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = split_width.REPO / split_width.REGISTRY / (NAME + ".json")
        cls.study = json.loads(path.read_text())
        cls.spec = cls.study["protocol"]

    def test_grid(self):
        p = self.spec
        self.assertEqual(p["factors"], list(trial.FACTORS))
        self.assertEqual(p["divisors"], list(trial.DIVISORS))
        self.assertEqual(p["seeds"], split_width.protocol()["seeds"])
        rows = list(trial.schedule())
        self.assertEqual(len(rows), p["total_fits"])
        self.assertEqual(
            [(r["factor"], r["divisor"], r["seed"]) for r in rows],
            list(itertools.product(p["factors"], p["divisors"], p["seeds"])),
        )
        self.assertEqual(sum(r["factor"] != r["divisor"] for r in rows), p["new_fits"])
        for r in rows:
            self.assertEqual(r["method"], "stock")
            self.assertGreater(r["strength"], 0)
            self.assertEqual(r["strength"] / r["factor"], 1 / r["divisor"])
        for k in p["factors"]:
            self.assertIn(2 * k, p["divisors"])

    def test_separate_supplement(self):
        rows = list(trial.transfer_schedule())
        extra = self.spec["supplement"]
        self.assertEqual(len(rows), extra["total_fits"])
        by_key = Counter(
            (r["method"], r["factor"], r["seed"], r["strength"]) for r in rows
        )
        self.assertEqual(
            by_key,
            Counter(
                itertools.product(
                    extra["methods"], extra["factors"], self.spec["seeds"], (1.0, 0.5)
                )
            ),
        )
        self.assertEqual(sum(r["strength"] == 0.5 for r in rows), extra["new_fits"])

    def test_verified_rows(self):
        table = split_width.REPO / "docs" / (NAME + "-measures.csv")
        self.assertEqual(self.study["status"], "COMPLETED")
        self.assertEqual(
            hashlib.sha256(table.read_bytes()).hexdigest(),
            self.spec["measurements_sha256"],
        )
        with table.open(newline="") as f:
            measured = list(csv.DictReader(f))
        parent = table.with_name(self.spec["parent"] + "-measures.csv")
        with parent.open(newline="") as f:
            earlier = {(r["job"], r["trial"]): r for r in csv.DictReader(f)}
        reused = [r for r in measured if r["job"] in ("init26", "fan26")]
        self.assertEqual(len(reused), 18)
        for row in reused:
            old = earlier[row["job"], row["trial"]]
            self.assertEqual(row["method"], old["arm"])
            self.assertEqual(row["k"], row["d"])
            self.assertEqual(row["seed"], old["seed"])
            self.assertEqual(row["k"], old["k"])
            for field in ("movement_penalty", "prefix", "tail"):
                self.assertEqual(float(row[field]), float(old[field]))
        n = self.spec["total_fits"]
        self.assertEqual(len(measured), n + self.spec["supplement"]["total_fits"])
        self.assertEqual(len({(r["job"], r["trial"]) for r in measured}), len(measured))
        self.assertEqual(
            sum(r["job"] == "cross26" for r in measured), self.spec["new_fits"]
        )
        self.assertEqual(
            sum(r["job"] == "half26" for r in measured),
            self.spec["supplement"]["new_fits"],
        )
        for panel, data in (
            (trial.schedule(), measured[:n]),
            (trial.transfer_schedule(), measured[n:]),
        ):
            controls = {
                (r["method"], r["k"], r["seed"]): r for r in data if r["k"] == r["d"]
            }
            for i, (spec, r) in enumerate(zip(panel, data, strict=True)):
                self.assertEqual(int(r["index"]), i)
                self.assertEqual(r["method"], spec["method"])
                k, d = spec["factor"], spec["divisor"]
                self.assertEqual(
                    (int(r["k"]), int(r["d"]), int(r["seed"])), (k, d, spec["seed"])
                )
                self.assertEqual(float(r["atom_lr"]), 0.001 * k)
                self.assertEqual(float(r["movement_penalty"]), 1 / d)
                ref = controls[r["method"], r["k"], r["seed"]]
                for field in ("prefix", "tail"):
                    self.assertGreater(float(r[field]), 0)
                    self.assertAlmostEqual(
                        float(r[field]) - float(ref[field]),
                        float(r["delta_" + field]),
                        places=8,
                    )
                if spec["method"] == "stock":
                    share = float(r["mean_share"])
                    self.assertTrue(0 <= share < 1)
                    by_coord = (
                        sum(
                            float(r[part + "_amplitude"])
                            + 4 * float(r[part + "_geometry"])
                            for part in ("up", "down")
                        )
                        / 10
                    )
                    self.assertAlmostEqual(share, by_coord, places=8)
                    self.assertTrue(0 <= float(r["fraction_over_half"]) <= 1)
                    # The averages are of convex functions of per-coordinate shares.
                    self.assertGreaterEqual(
                        float(r["halve_lambda"]) + 1e-8, 1 / (1 - share / 2)
                    )
                    self.assertGreaterEqual(
                        float(r["double_eta"]) + 1e-8, 2 / (1 + share)
                    )
                    self.assertLessEqual(float(r["halve_lambda"]), 2)
                    self.assertLessEqual(float(r["double_eta"]), 2)
                else:
                    self.assertFalse(r["mean_share"])
                for key in ("first_change", "first_next_gain", "setup_s", "ms"):
                    self.assertTrue(math.isfinite(float(r[key])))
                self.assertGreaterEqual(
                    float(r["reserved_mib"]), float(r["allocated_mib"])
                )


if __name__ == "__main__":
    unittest.main()

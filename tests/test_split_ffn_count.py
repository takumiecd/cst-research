"""Check the registered design and the published paired FFN observations."""

import csv
import hashlib
import itertools
import json
import math
import unittest

from scripts import split_ffn_count as trial
from scripts import split_width as base

NAME = "split-ffn-count-20261226"


def table(name):
    path = base.REPO / "docs" / (name + "-measures.csv")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class CountDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = base.REPO / base.REGISTRY / (NAME + ".json")
        cls.study = json.loads(path.read_text())
        cls.plan = cls.study["protocol"]

    def test_paired_schedule(self):
        rows = list(trial.schedule())
        self.assertEqual(self.plan["width"], 256)
        self.assertEqual(self.plan["steps"], 7680)
        self.assertEqual(self.plan["multiples"], [7, 14, 28, 56])
        self.assertEqual(tuple(self.plan["multiples"]), trial.MULTIPLES)
        self.assertEqual(tuple(self.plan["seeds"]), trial.SEEDS)
        self.assertEqual(len(rows), self.plan["total_fits"])
        self.assertEqual(len(rows), 33)
        keys = [(r["seed"], r["mult"], r["setting"]) for r in rows]
        self.assertCountEqual(
            keys[:15],
            [(s, 0, "dense") for s in trial.SEEDS]
            + list(itertools.product(trial.SEEDS, trial.MULTIPLES, ["fixed"])),
        )
        self.assertCountEqual(
            keys[15:],
            itertools.product(trial.SEEDS, trial.MULTIPLES[1:], ["penalty", "rate"]),
        )
        self.assertEqual(
            trial.SETTINGS, {"fixed": (16, 64), "rate": (4, 64), "penalty": (16, 16)}
        )

    def test_released_rows(self):
        self.assertEqual(self.study["status"], "COMPLETED")
        path = base.REPO / "docs" / (NAME + "-measures.csv")
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            self.plan["measurements_sha256"],
        )
        rows = table(NAME)
        new = self.plan["total_fits"]
        self.assertEqual(len(rows), new + self.plan["reused"])
        self.assertEqual(len({(r["job"], r["trial"]) for r in rows}), len(rows))
        parent = {(r["job"], r["trial"]): r for r in table(self.plan["parent"])}
        paired = {(r["setting"], int(r["mult"]), int(r["seed"])): r for r in rows}
        controls = {s: paired["dense", 0, s] for s in trial.SEEDS}
        self.assertEqual(len(paired), 39)
        expected = list(trial.schedule())
        for i, r in enumerate(rows):
            s, m, a = int(r["seed"]), int(r["mult"]), r["setting"]
            if i < new:
                self.assertEqual((r["job"], int(r["trial"])), ("count26", i))
                self.assertEqual(expected[i], {"seed": s, "mult": m, "setting": a})
            else:
                self.assertEqual(m, 7)
                self.assertIn(a, ("penalty", "rate"))
                anchor = parent[r["job"], r["trial"]]
                self.assertEqual(anchor["method"], "stock")
                for f in ("prefix", "tail", "movement_penalty", "seed", "atom_lr"):
                    self.assertAlmostEqual(float(r[f]), float(anchor[f]), places=8)
            self.assertEqual(int(r["atoms"]), m * 256)
            ffn = 6 * (5 * m * 256 if m else 256 * 1024)
            self.assertEqual(int(r["ffn_params"]), ffn)
            self.assertEqual(int(r["params"]), 2510336 - 6 * 256 * 1024 + ffn)
            self.assertGreater(float(r["ms"]), 0)
            self.assertGreaterEqual(float(r["reserved_mib"]), float(r["allocated_mib"]))
            self.assertLessEqual(abs(float(r["reload_diff"])), 1e-5)
            for f in ("ce1920", "ce3840", "ce5760", "prefix", "tail"):
                self.assertGreater(float(r[f]), 0)
                self.assertAlmostEqual(
                    float(r[f]) - float(controls[s][f]),
                    float(r["delta_" + f]),
                    places=8,
                )
            if not m:
                self.assertEqual(a, "dense")
                self.assertFalse(
                    r["atom_lr"] or r["movement_penalty"] or r["first_change"]
                )
                continue
            k, d = trial.SETTINGS[a]
            self.assertEqual(float(r["atom_lr"]), k * 0.001)
            self.assertEqual(float(r["movement_penalty"]), 1 / d)
            self.assertAlmostEqual(
                float(r["initial"]), float(paired["fixed", m, s]["initial"]), places=7
            )
            self.assertAlmostEqual(
                float(r["up_amplitude"]), math.sqrt(4 / (3 * m)), places=6
            )
            self.assertAlmostEqual(
                float(r["down_amplitude"]), math.sqrt(1 / (3 * m)), places=6
            )
            self.assertEqual(r["branch_rms"], paired["fixed", m, s]["branch_rms"])
            for col in (
                "first_change",
                "up_relative_weight_change",
                "down_relative_weight_change",
            ):
                self.assertGreater(float(r[col]), 0)


if __name__ == "__main__":
    unittest.main()

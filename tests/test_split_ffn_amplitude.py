"""Verify the attenuation boundary and the independent seed split."""

import csv
import hashlib
import itertools
import json
import math
import unittest

from scripts import split_ffn_amplitude as screen
from scripts import split_width as w

NAME = "split-ffn-amplitude-20261226"


class AmplitudeTests(unittest.TestCase):
    def test_half_boundary(self):
        for strength in (1e-6, 0.016 / 64, 0.016):
            for u in (0.0, 1e-10, 1e-5, 1e-3):
                c = screen.cap(u, strength)
                for factor in (0.99, 1.0, 1.01):
                    a = factor * c
                    observed = abs(-a * u) + screen.EPS
                    ratio = observed / (observed + strength * a * a)
                    if factor == 1.0:
                        self.assertAlmostEqual(ratio, 0.5, places=13)
                    else:
                        self.assertEqual(ratio > 0.5, factor < 1)

    def test_balanced_recommendation(self):
        rows = [
            {"case": "original", "role": role, "a80": a}
            for role, a in [("up", 0.44), ("down", 0.88)]
            for _ in range(12)
        ]
        self.assertEqual(screen.recommend(rows), (2, 1))
        self.assertEqual(
            list(screen.checks((2, 1))),
            [("lower", 4, 4), ("center", 8, 4), ("higher", 12, 4)],
        )
        with self.assertRaises(ValueError):
            screen.recommend(rows[1:])

    def test_observations(self):
        study = json.loads((w.REPO / w.REGISTRY / (NAME + ".json")).read_text())
        spec = study["protocol"]
        path = w.REPO / "docs" / (NAME + "-measures.csv")
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(), spec["measurements_sha256"]
        )
        self.assertEqual(
            screen.count.sha(screen.__file__), spec["source_hashes"]["replay"]
        )
        self.assertEqual(spec["batches"], screen.BATCHES)
        self.assertEqual(tuple(spec["initial_seeds"]), screen.count.SEEDS)
        self.assertEqual(tuple(spec["fresh_seeds"]), screen.FRESH)
        self.assertFalse(set(screen.count.SEEDS) & set(screen.FRESH))
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        expected = [
            ("original", m, m, s)
            for m in screen.count.MULTIPLES
            for s in screen.count.SEEDS
        ]
        up, down = screen.recommend(rows, 90)
        plans = [
            *screen.checks(screen.recommend(rows)),
            ("strict", up * 4, max(4, down)),
        ]
        expected.extend((k, a, b, s) for k, a, b in plans for s in screen.FRESH)
        pairs = itertools.product(expected, ("up", "down"))
        orders = {}
        for r, ((k, a, b, s), role) in zip(rows, pairs, strict=True):
            self.assertEqual(
                (r["case"], int(r["up"]), int(r["down"]), int(r["seed"]), r["role"]),
                (k, a, b, s, role),
            )
            self.assertEqual(r["order"], orders.setdefault(s, r["order"]))
            m = a if role == "up" else b
            self.assertEqual(int(r["n"]), screen.BATCHES * 3 * 2 * 256 * m)
            self.assertAlmostEqual(
                float(r["amplitude"]),
                math.sqrt((4 if role == "up" else 1) / (3 * m)),
                places=6,
            )
            c = float(r["coverage"])
            self.assertAlmostEqual(
                c, (float(r["in_center"]) + float(r["out_center"])) / 2
            )
            self.assertTrue(
                0 <= float(r["batch_min"]) <= c <= float(r["batch_max"]) <= 1
            )
            self.assertGreater(float(r["branch_rms"]), 0)
            self.assertGreater(float(r["a70"]), float(r["a80"]))
            self.assertGreater(float(r["a80"]), float(r["a90"]))
            for target in (70, 80, 90):
                self.assertEqual(
                    c >= target / 100, float(r["amplitude"]) <= float(r[f"a{target}"])
                )


if __name__ == "__main__":
    unittest.main()

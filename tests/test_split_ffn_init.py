"""Check pairings and registration without requiring a Tensor framework."""

import csv
import hashlib
import json
import math
import unittest
from collections import Counter

from scripts import split_ffn_init as ffn
from scripts import split_width


class FfnDesign(unittest.TestCase):
    def test_analytic_gelu_against_independent_quadrature(self):
        # Midpoint rule for the defining integral, without the closed form.
        def numerical(t):
            h = 0.002
            z = ((i + 0.5) * h for i in range(-5000, 5000))
            return (
                h
                / math.sqrt(2 * math.pi)
                * math.fsum(
                    math.exp(-x * x / 2)
                    * (t * x * math.erfc(-t * x / math.sqrt(2)) / 2) ** 2
                    for x in z
                )
            )

        up, down = ffn.gelu_amplitudes()
        self.assertAlmostEqual(
            (numerical(up) + 3 * numerical(math.sqrt(2) * up)) / 4, 1, places=10
        )
        self.assertAlmostEqual(7 * down**2, numerical(1 / math.sqrt(3)) / 3, places=10)

    def test_grid(self):
        rows = list(ffn.schedule())

        def key(r):
            return r["seed"], r["method"], r["factor"], r.get("strength", 1.0)

        self.assertEqual(len(rows), 111)
        self.assertEqual(len({key(r) for r in rows}), len(rows))
        self.assertEqual(
            Counter(r["seed"] for r in rows), {846007: 37, 846008: 37, 846009: 37}
        )
        for r in rows:
            if "strength" in r:
                self.assertIn(r["method"], ("stock", "he"))
                self.assertEqual(r["strength"], ffn.PENALTIES[r["penalty_variant"]])
                if r["penalty_variant"] == "sixth":
                    self.assertEqual(r["method"], "he")
            if r["method"] == "materialized":
                self.assertEqual(r["factor"], 1)
        paths = split_width.REPO / split_width.REGISTRY
        spec = json.loads((paths / "split-ffn-init-20261226.json").read_text())
        protocol = spec["protocol"]
        self.assertEqual(protocol["seeds"], split_width.protocol()["seeds"])
        self.assertEqual(protocol["primary_methods"], list(ffn.PRIMARY))
        self.assertEqual(protocol["post_hoc_methods"], list(ffn.FOLLOWUP))
        self.assertEqual(
            protocol["source_hashes"]["runtime"],
            split_width.protocol()["source_hashes"]["runtime"],
        )
        self.assertEqual(protocol["mix_methods"], list(ffn.SPLIT))
        self.assertEqual(protocol["total_fits"], len(rows))

    def test_published_pairs(self):
        folder = split_width.REPO
        name = "split-ffn-init-20261226"
        registry = json.loads(
            (folder / split_width.REGISTRY / (name + ".json")).read_text()
        )
        table = folder / "docs" / (name + "-measures.csv")
        self.assertEqual(registry["status"], "COMPLETED")
        self.assertEqual(
            hashlib.sha256(table.read_bytes()).hexdigest(),
            registry["protocol"]["measurements_sha256"],
        )
        with table.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        controls = {(r["k"], r["seed"]): r for r in rows if r["arm"] == "stock"}
        self.assertEqual(len(controls), 6)
        self.assertEqual(len({(r["job"], r["trial"]) for r in rows}), len(rows))
        for i, (r, spec) in enumerate(zip(rows, ffn.schedule(), strict=True)):
            self.assertEqual(int(r["index"]), i)
            self.assertEqual(int(r["seed"]), spec["seed"])
            expected = spec["method"]
            if "penalty_variant" in spec:
                expected += "_" + spec["penalty_variant"]
            self.assertEqual(r["arm"], expected)
            k = spec["factor"]
            if expected == "materialized":
                self.assertEqual((r["k"], r["movement_penalty"]), ("", ""))
            else:
                self.assertEqual(int(r["k"]), k)
                self.assertTrue(
                    math.isclose(
                        float(r["movement_penalty"]), spec.get("strength", 1.0) / k
                    )
                )
            stock = controls[str(k), r["seed"]]
            for value, delta in (
                ("prefix", "delta_stock"),
                ("tail", "delta_stock_tail"),
            ):
                self.assertAlmostEqual(
                    float(r[value]) - float(stock[value]), float(r[delta]), places=8
                )
                self.assertEqual(r["dense_" + value], stock["dense_" + value])
            locked = expected.endswith("_locked")
            self.assertEqual(int(r["fixed_scalars"]), 30720 if locked else 0)
            if locked:
                for key in ("4d_da", "4d_dz", "4d_undo"):
                    self.assertEqual(float(r[key]), 0.0)
                self.assertGreater(float(r["3d_dz"]), 0.0)
                self.assertAlmostEqual(
                    float(r["3d_undo"]), float(r["reset_delta"]), places=6
                )


if __name__ == "__main__":
    unittest.main()

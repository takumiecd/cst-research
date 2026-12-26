"""Functional checks for the two coupled constraints and the budget screen."""

import math
import unittest

from scripts import split_ffn_fixed_penalty as f
from scripts import split_ffn_fixed_penalty_report as audit
from scripts import split_ffn_inverse as inverse
from scripts import split_ffn_matrix_report as report


class FixedPenaltyTest(unittest.TestCase):
    def test_constraints(self):
        for v in f.candidates():
            d, p, m = v["width"], v["penalty"], v["continuous_mult"]
            self.assertAlmostEqual(
                f.theory.probe.product(d, m) * f.theory.h(m) / p,
                f.theory.TARGET,
                places=12,
            )
            self.assertEqual(v["mult"], round(m))
            self.assertAlmostEqual(
                v["eta"] * p, f.theory.probe.product(d, v["mult"]), places=14
            )
            self.assertEqual(bool(v["within"]), v["ffn_share"] <= 1)
            self.assertEqual(bool(v["sites"]), v["atoms"] <= 4 * d * d)
            delta = 1e-5

            def log_a(u, d=d, p=p):
                w = d * math.exp(u)
                return math.log(w * f.solve(w, p))

            alpha = (log_a(delta) - log_a(-delta)) / (2 * delta)
            self.assertAlmostEqual(alpha, v["power"], places=8)
            self.assertTrue(4 / 3 < alpha < 1.5)
        for d in f.WIDTHS:
            for m in (4, 28, 56, 112):
                eta, p = f.theory.rates(d, m)
                x = f.candidate(d, p)
                self.assertEqual(x["mult"], m)
                self.assertAlmostEqual(x["eta"], eta, places=10)
                self.assertEqual(inverse.predict(d, eta)["atoms"], x["atoms"])

    def test_domain_and_limits(self):
        for p in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                f.solve(256, p)
            with self.assertRaises(ValueError):
                f.solve(256, 0.1, p)
            with self.assertRaises(ValueError):
                f.elasticity(p)
        for d in (0, 257, -64):
            with self.assertRaises(ValueError):
                f.candidate(d, 0.1)
        with self.assertRaises(ValueError):
            f.candidate(256, 1e-8)
        self.assertFalse(f.candidate(256, 1)["sites"])
        self.assertFalse(f.candidate(512, 1)["sites"])
        self.assertTrue(f.candidate(1024, 1)["sites"])
        self.assertFalse(f.candidate(1024, 1)["within"])

    def test_results(self):
        self.assertEqual(len(f.candidates()), 18)
        self.assertEqual(sum(v["within"] for v in f.candidates()), 13)
        self.assertEqual(len(f.schedule()), 48)
        self.assertFalse(set(f.SEEDS) & set(inverse.SEEDS))
        spec = f.check()
        self.assertEqual(len(spec["plan"]), 48)
        for key in ("analysis_hashes", "historical"):
            for path, expected in spec[key].items():
                self.assertEqual(f.fits.digest(f.width.REPO / path), expected, path)
        self.assertEqual(
            report.table(f.STUDY, "candidates"),
            [{k: str(v) for k, v in row.items()} for row in f.candidates()],
        )
        rows = report.table(f.STUDY, "finite")
        self.assertEqual(len(rows), 48)
        values = list(audit.summary(rows))
        self.assertEqual(values[0]["n"], 39)
        self.assertEqual(sum(r["n"] for r in values[1:]), 39)
        for changes in (
            {"atoms": 0},
            {"width": 640},
            {"ratio_to_target": 1.1},
            {"order": "broken"},
            {"linear_change": 0},
        ):
            amended = rows.copy()
            amended[1] = {**rows[1], **changes}
            with self.assertRaises(ValueError):
                audit.audit(amended)


if __name__ == "__main__":
    unittest.main()

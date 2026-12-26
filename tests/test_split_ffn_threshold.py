"""Tests for sparse crossing brackets and uniform monotone-curve error."""

import itertools
import math
import unittest

from scripts import split_ffn_budget as budget
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_threshold as th


def point(d, m, g):
    return {"width": d, "mult": m, "atoms": m * d, "g": g, "rule": f"{m}D"}


class ThresholdTest(unittest.TestCase):
    def test_predeclared_panels(self):
        previous = set()
        base = {(v["width"], v["mult"], v["seed"]) for v in budget.schedule()}
        for level, want in enumerate([9, 36, 39, 42]):
            rows = th.schedule(level)
            keys = {(r["width"], r["mult"], r["seed"]) for r in rows}
            self.assertEqual(len(rows), want)
            self.assertEqual(len(keys), want)
            self.assertTrue(previous < keys and not keys & base)
            self.assertEqual({r["seed"] for r in rows}, set(fits.SEEDS))
            self.assertEqual(
                sum(r["width"] == 512 for r in rows), max(0, level - 1) * 3
            )
            previous = keys
        with self.assertRaises(ValueError):
            th.schedule(4)

    def test_linear_vs_log(self):
        rows = [
            point(d, m, v)
            for d in budget.WIDTHS
            for m, v in ((56, 0.041), (112, 0.019))
        ]
        x = th.crossing(rows, 0.02)
        self.assertAlmostEqual(x["alpha_min_open"], 0.5)
        self.assertAlmostEqual(x["alpha_max_open"], 1.5)
        self.assertEqual(
            [x[k] for k in ("linear", "d_log_d", "power_15", "square")], [1, 1, 0, 0]
        )
        x = th.crossing([*rows, point(256, 90, 0.021)], 0.02)
        self.assertEqual((x["linear"], x["d_log_d"]), (1, 0))
        x = th.crossing([*rows, point(256, 90, 0.020)], 0.02)
        self.assertEqual(x["upper_256"], 256 * 90)

    def test_reversal_and_open_bounds(self):
        rows = [
            point(d, m, g)
            for d in budget.WIDTHS
            for m, g in ((56, 0.015), (112, 0.019))
        ]
        x = th.crossing(rows, 0.02)
        self.assertEqual(
            (x["alpha_min_open"], x["alpha_max_open"]), (-math.inf, math.inf)
        )
        x = th.crossing([*rows, point(512, 80, 0.023)], 0.02)
        self.assertEqual(x["monotone"], 0)
        self.assertEqual(x["alpha_min_open"], "")
        self.assertEqual(x["alpha_max_open"], "")
        self.assertFalse(any(x[k] for k in th.brackets.FAMILIES))
        self.assertIsNone(
            th.exponent([((256, 100), (512, 200)), ((1024, 200), (512, 100))])
        )
        self.assertIsNone(th.exponent([((256, 120), (256, 120))]))

    def test_minimax(self):
        rows = [point(256, 56, 0.05), point(512, 56, 0.067), point(512, 112, 0.04)]
        a = th.curve(rows, 0.005)
        self.assertAlmostEqual(a["linear"], 0.0085)
        self.assertAlmostEqual(a["alpha_min_open"], 1)
        self.assertEqual(a["alpha_max_open"], math.inf)
        b = th.curve(rows, 0.003)
        self.assertAlmostEqual(b["alpha_max_open"], 2)
        self.assertEqual(b["power_15"], 0)
        self.assertAlmostEqual(b["square"], 0.005)
        with self.assertRaises(ValueError):
            th.curve([], 0)

    def test_power_conditions_match_error(self):
        pts = [
            point(d, m, g)
            for d, m, g in [
                (256, 28, 0.072),
                (256, 56, 0.049),
                (256, 100, 0.021),
                (512, 28, 0.074),
                (512, 56, 0.047),
                (512, 112, 0.014),
                (1024, 28, 0.079),
                (1024, 56, 0.052),
                (1024, 112, 0.022),
            ]
        ]
        for err, alpha in itertools.product(
            [0.001, 0.0025, 0.006, 0.013, 0.5], [0.4, 0.7, 1, 1.1, 1.25, 1.5, 1.7, 2]
        ):
            row = th.curve(pts, err)
            feasible = (
                row["alpha_min_open"] != ""
                and row["alpha_min_open"] < alpha < row["alpha_max_open"]
            )
            residual = th.min_error(pts, lambda d, e=alpha: d**e)
            self.assertEqual(feasible, residual <= err + 1e-13, (err, alpha))

    def test_legacy_brackets(self):
        items = [
            point(d, m, 0.03 if m < 112 else 0.014)
            for d in budget.WIDTHS
            for m in (4096 // d, 28, 56, 112)
        ]
        for x in items:
            x["pass"] = int(x["g"] <= budget.MARGIN)
        a = budget.conditional_alpha(items)
        b = th.crossing(items, budget.MARGIN)
        self.assertEqual(a, (b["alpha_min_open"], b["alpha_max_open"]))

    def test_invalid_observations(self):
        for cells in ([], [point(256, 56, math.nan)]):
            with self.assertRaises(ValueError):
                th.crossing(cells, 0.02)
            with self.assertRaises(ValueError):
                th.curve(cells, 0.005)

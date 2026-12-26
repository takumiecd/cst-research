"""Tests for derivative projections, conditional forecasts and report integrity."""

import math
import unittest

from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_response as response
from scripts import split_ffn_response_report as report
from scripts import split_width as width


class ResponseTests(unittest.TestCase):
    def test_round_trip(self):
        for d in (256, 352, 704, 1024, 1184):
            for m in (4, 7, 10, 47, 111, 112, 416, 770, 896):
                eta = response.original.TARGET / response.h(m)
                p = response.original.probe.product(d, m) / eta
                for kwargs in ({"mult": m}, {"eta": eta}, {"penalty": p}):
                    row = response.predict(d, **kwargs)
                    self.assertAlmostEqual(row["continuous_mult"], m, places=9)
                    self.assertEqual(row["atoms"], m * d)
                    self.assertEqual(row["within_budget"], 5 * m <= 4 * d)
                    self.assertEqual(row["sites"], m <= 4 * d)
                    self.assertAlmostEqual(row["eta"], eta, places=12)
                    self.assertAlmostEqual(row["penalty"], p, places=12)
                    self.assertAlmostEqual(row["predicted"], response.original.TARGET)
        for a in (response.CURVE, response.UNDAMPED):
            u, v, w, t = a
            self.assertGreater(min(w, v - u * t), 0)
            for m in (0.25, 1, 112, 5000, 100000):
                root = response.invert(response.h(m, a), a)
                self.assertTrue(math.isclose(root, m))

    def test_domain(self):
        for v in (-1, 0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                response.h(v)
            with self.assertRaises(ValueError):
                response.invert(v)
            with self.assertRaises(ValueError):
                response.from_penalty(256, v)
        for args in (
            {},
            {"mult": 5.5},
            {"eta": 0.01, "penalty": 0.03},
            {"penalty": 1e-10},
            {"eta": 1},
            {"eta": 0.01, "target": -1},
        ):
            with self.assertRaises(ValueError):
                response.predict(256, **args)
        with self.assertRaises(ValueError):
            response.predict(225, eta=0.01)
        x = response.predict(256, eta=1e-5)
        self.assertFalse(x["sites"])
        self.assertFalse(x["within_budget"])
        self.assertTrue(x["outside_count_range"])
        self.assertAlmostEqual(x["eta"], 1e-5)
        fixed = response.predict(352, penalty=0.01)
        self.assertEqual(fixed["penalty"], 0.01)
        self.assertAlmostEqual(
            fixed["eta"] * 0.01, response.original.probe.product(352, fixed["mult"])
        )

    def test_experiment(self):
        name = response.STUDY
        spec = audit.spec(name)
        for key in ("source_hashes", "historical", "analysis_hashes"):
            for path, checksum in spec[key].items():
                self.assertEqual(fits.digest(width.REPO / path), checksum, path)
        self.assertEqual(spec["plan"], [list(x) for x in response.plan()])
        self.assertEqual(tuple(spec["coefficients"]), response.CURVE)
        self.assertEqual(tuple(spec["ablation"]), response.UNDAMPED)
        parts = audit.table(name, "parts")
        extra = audit.table(name, "extra")
        self.assertEqual(len(parts), 396)
        self.assertEqual(len(extra), 243)
        for k in ("width", "mult", "seed"):
            self.assertTrue({v[k] for v in parts}.isdisjoint(v[k] for v in extra))
        scores = list(report.scores(parts, extra))
        self.assertEqual(
            audit.table(name, "scores"),
            [{k: str(v) for k, v in x.items()} for x in scores],
        )
        self.assertEqual(
            [x["n"] for x in report.summary(scores) if not x["width"]], [81, 36, 45]
        )
        with self.assertRaises(ValueError):
            report.verify(extra[:-1], True)
        for key in (
            "total",
            "total_along",
            "position_angle",
            "up_ret_a",
            "seed",
            "order",
            "product",
        ):
            changed = extra.copy()
            changed[0] = {**changed[0], key: "-1"}
            with self.assertRaises(ValueError):
                report.verify(changed, True)
        with self.assertRaises(ValueError):
            response.verify_fit(parts[1:])


if __name__ == "__main__":
    unittest.main()

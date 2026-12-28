"""Independent small checks of the held-width count forecast and its boundaries."""

import itertools
import math
import random
import tempfile
import unittest
from pathlib import Path

from scripts import split_ffn_scaling as sf


def sample(wide=False, offset=0.0):
    ds, ms = (sf.TARGET, sf.TEST_COUNTS) if wide else (sf.BASE, sf.COUNTS)
    result = []
    for d, m, s in itertools.product(ds, ms, sf.fits.SEEDS):
        g = 0.02 + 0.01 * math.log(90 / m) + offset + 0.001 * (s - sf.fits.SEEDS[1])
        r = {
            "rule": f"{m}D",
            "width": d,
            "mult": m,
            "seed": s,
            "atoms": d * m,
            "prefix": g,
            "tail": g - 0.001,
        }
        result.append({**r, "pass": int(g <= 0.02)})
    return result


class Fit(unittest.TestCase):
    def test_equal_inputs_keep_multiplicity(self):
        data = [(5, 0), (2, 1), (3, 6), (2, 2), (1, 8)]
        self.assertEqual(sf.decreasing(data), [(1, 8), (2, 3), (3, 3), (5, 0)])
        with self.assertRaises(ValueError):
            sf.decreasing([])
        with self.assertRaises(ValueError):
            sf.decreasing([(1, math.inf)])

    def test_partitions_against_least_squares(self):
        gen = random.Random(99)
        for _ in range(25):
            y = [gen.randrange(-6, 7) for _ in range(6)]
            curve = [v for _, v in sf.decreasing(enumerate(y))]
            self.assertEqual(curve, sorted(curve, reverse=True))

            def loss(values, y=y):
                return sum((a - b) ** 2 for a, b in zip(y, values, strict=True))

            costs = []
            for flags in itertools.product((False, True), repeat=5):
                out = []
                for i, cut in enumerate((*flags, True), 1):
                    if cut:
                        chunk = y[len(out) : i]
                        out += [sum(chunk) / len(chunk)] * len(chunk)
                if out == sorted(out, reverse=True):
                    costs.append(loss(out))
            self.assertAlmostEqual(loss(curve), min(costs))

    def test_normalization_and_interpolation(self):
        for a in (None, 1, 1.5, 2):
            self.assertEqual(sf.coordinate(512, 112, a), math.log(112))
        self.assertAlmostEqual(
            sf.coordinate(256, 80, None), sf.coordinate(1024, 100, None)
        )
        self.assertAlmostEqual(
            sf.coordinate(256, 80, 1.5), sf.coordinate(1024, 160, 1.5)
        )
        curve = [(1, 10), (4, 4)]
        for x, expected in (
            (0, (10, "left")),
            (1, (10, "inside")),
            (3, (6, "inside")),
            (4, (4, "inside")),
            (7, (4, "right")),
        ):
            self.assertEqual(sf.estimate(curve, x), expected)

    def test_entire_width_excluded(self):
        # A synthetic high gap at exactly one width must not enter its own predictions.
        data = [
            {"width": d, "mult": m, "g": float(d == 512)}
            for d in sf.BASE
            for m in sf.COUNTS
        ]
        self.assertEqual(
            list(sf.cv_errors(data, 1)), [0.5] * 10 + [1] * 10 + [0.5] * 10
        )
        _, pred = sf.forecasts([{**r, "g": 0.02} for r in data])
        self.assertEqual({r["alpha"] for r in pred if r["family"] == "power"}, {1})
        self.assertTrue(all(r["pred_pass"] for r in pred))

    def test_predict_score_controls(self):
        rows = sample()
        inputs = sf.validate_inputs(rows)
        score, pred = sf.forecasts(sf.th.grid(inputs))
        self.assertEqual(len(score), 201)
        self.assertEqual(len(pred), 48)
        self.assertEqual({r["alpha"] for r in pred if r["family"] == "power"}, {1})
        self.assertAlmostEqual(score[100]["mae"], 0)
        forecasts = [{"seeds": key, **r} for key, _ in sf.views() for r in pred]
        results = sf.score(forecasts, sample(True))
        self.assertEqual(len(results["scores"]), 64)
        self.assertEqual(len(results["errors"]), 192)
        cell = next(r for r in results["scores"] if r["family"] == "linear")
        self.assertAlmostEqual(cell["mae"], 0)
        self.assertEqual(
            (cell["cells"], cell["width"], cell["clipped"]), (12, "all", 0)
        )
        other = sf.score(forecasts, sample(True, 0.1))["scores"][0]
        self.assertAlmostEqual(other["bias"], -0.1)
        self.assertEqual(other["false_pass"], 9)
        with self.assertRaises(ValueError):
            sf.score(forecasts[:-1], sample(True))

    def test_refuse_row_corruption(self):
        x = sample()
        for bad in (
            x[:-1],
            x + x[:1],
            x + sample(True),
            [{**x[0], "pass": 1}, *x[1:]],
            [{**x[0], "tail": "nan"}, *x[1:]],
        ):
            with self.assertRaises(ValueError):
                sf.validate_inputs(bad)
        with self.assertRaises(ValueError):
            sf.forecasts(sf.th.grid(sf.validate_inputs(sample(True), True)))

    def test_existing_forecast_is_required_and_checked(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            with self.assertRaises(FileNotFoundError):
                sf.export({"forecast": [{"g": 0.01}]}, p, True)
            sf.export({"forecast": [{"g": 0.01}]}, p)
            with self.assertRaises(ValueError):
                sf.export({"forecast": [{"g": 0.02}]}, p, True)

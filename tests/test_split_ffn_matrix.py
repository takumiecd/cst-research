"""Checks for matched comparisons on the frozen 4096-Atom factorial."""

import math
import unittest

from scripts import split_ffn_matrix as matrix
from scripts import split_ffn_matrix_report as report
from scripts import split_width as width


class FactorialTest(unittest.TestCase):
    def test_registered_rows(self):
        plan = matrix.schedule()
        spec = report.spec(matrix.STUDY)
        self.assertEqual(spec["plan"], plan)
        self.assertEqual(len(plan), 20)
        self.assertEqual(spec["steps"], 7680)
        self.assertEqual(spec["seeds"], list(matrix.SEEDS))
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for p, h in spec.get(group, {}).items():
                self.assertEqual(matrix.digest(width.REPO / p), h, p)
        for d in (512, 1024):
            for j, seed in enumerate(matrix.SEEDS):
                v = {x["rule"] for x in plan if x["width"] == d and x["seed"] == seed}
                self.assertSetEqual(
                    v,
                    ({"lambda_only"}, set(report.CELLS) | {"dense"}, set(report.CELLS))[
                        j
                    ],
                )
            rows = [matrix.factorial(d, matrix.SEEDS[0], k) for k in report.CELLS]
            s = d / 256
            for i, r in enumerate(rows):
                self.assertEqual(d * r["mult"], 4096)
                self.assertAlmostEqual(
                    r["eta"], 0.001 * (math.sqrt(s) if i % 2 else 1 / s)
                )
                self.assertAlmostEqual(r["penalty"], 1 if i < 2 else s**-1.5)
            self.assertEqual(rows[0]["eta"], rows[3]["eta"] * rows[3]["penalty"])
        with self.assertRaises(ValueError):
            matrix.factorial(256, 846007, "base")
        with self.assertRaises(ValueError):
            matrix.factorial(1024, 846007, "other")

    def test_parameters(self):
        for r in report.historical().values():
            self.assertEqual(int(r["params"]), report.parameters(int(r["width"]), 0))
        self.assertEqual(report.parameters(1024, 4), 13309952)

    def test_factorial_evidence(self):
        rows = report.table(matrix.STUDY, "measures")
        plan = matrix.schedule()
        report.verify_pairs(rows, plan)
        for k in ("order", "ordinary", "ffn", "checkpoint_sha256"):
            corrupted = [dict(r) for r in rows]
            corrupted[4][k] = rows[0][k]
            with self.assertRaises(ValueError):
                report.verify_pairs(corrupted, plan)
        with self.assertRaises(ValueError):
            report.matched(rows[1:])
        self.assertEqual(len(report.matched(rows)), 24)
        actual = list(report.comparisons(rows))
        expected = report.table(matrix.STUDY, "contrasts")
        self.assertEqual(len(actual), 42)
        for x, y in zip(actual, expected, strict=True):
            self.assertEqual({k: str(v) for k, v in x.items()}, y)
        for d in (512, 1024):
            for s in matrix.SEEDS:
                data = {
                    x["contrast"]: x
                    for x in actual
                    if x["width"] == d and x["seed"] == s
                }
                for k in report.HISTORY:
                    self.assertAlmostEqual(
                        data["interaction"][k],
                        data["joint_minus_penalty"][k]
                        - data["rate_at_original_penalty"][k],
                    )
                    self.assertAlmostEqual(
                        data["interaction"][k],
                        data["joint_minus_rate"][k]
                        - data["penalty_at_original_rate"][k],
                    )
        summary = list(report.analyze(rows))
        self.assertEqual(len(summary), 28)
        for x in summary:
            self.assertEqual(x["n"], 2 if x["view"] == "replication" else 3)
            self.assertLessEqual(x["both"], x["n"])
            worst = max(x[k] for k in report.FINAL)
            self.assertEqual(
                x["mean_pass"],
                worst <= 0.02 if x["contrast"] == "joint_minus_dense" else worst < 0,
            )

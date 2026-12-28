"""Check unseen count choices and pairing across both parts of the experiment."""

import unittest

from scripts import split_ffn_inverse as iv
from scripts import split_ffn_inverse_report as report
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_width as width


class InverseStudyTest(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(len(iv.first_plan()), 63)
        self.assertEqual(len(iv.schedule()), 12)
        self.assertTrue(
            set(iv.SEEDS).isdisjoint(
                fits.SEEDS + iv.theory.probe.SEEDS + iv.theory.EXTRA
            )
        )
        for d in iv.WIDTHS:
            for eta, m in zip(iv.RATES, (111, 85, 47, 27, 18, 6), strict=True):
                p = iv.predict(d, eta)
                self.assertEqual(p["mult"], m)
                self.assertEqual(p["atoms"], m * d)
                self.assertLess(abs(p["continuous"] - m * d), d / 2)
                self.assertAlmostEqual(
                    p["penalty"] * p["eta"], iv.theory.probe.product(d, m)
                )
                self.assertAlmostEqual(
                    iv.inverse.count_from_change(d, eta, p["predicted"]), m * d
                )
        for args in ((256, 1e-6), (256, 2), (255, 0.01), (0, 0.01)):
            with self.assertRaises(ValueError):
                iv.predict(*args)

    def test_archive(self):
        spec = audit.spec(iv.STUDY)
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for p, h in spec[group].items():
                self.assertEqual(fits.digest(width.REPO / p), h, p)
        self.assertEqual(spec["first_plan"], iv.first_plan())
        self.assertEqual(spec["plan"], iv.schedule())
        first = audit.table(iv.STUDY, "first")
        self.assertEqual([r["n"] for r in report.step_summary(first)], [54] + [9] * 6)
        rows = audit.table(iv.STUDY, "measures")
        self.assertEqual(
            audit.table(iv.STUDY, "gaps"),
            [{k: str(v) for k, v in z.items()} for z in report.paired(rows, first)],
        )
        self.assertEqual(len(list(report.training_summary(rows, first))), 3)
        with self.assertRaises(ValueError):
            report.check_steps(first[:-1])
        with self.assertRaises(ValueError):
            report.check_steps([first[0], dict(first[1], atoms="1"), *first[2:]])
        with self.assertRaises(ValueError):
            list(report.paired(rows[:-1], first))

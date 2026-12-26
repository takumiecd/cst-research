"""Control pairing and completeness for the response scan."""

import math
import unittest

from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix as fit
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_panel as panel
from scripts import split_ffn_range as study
from scripts import split_width as width


class RangeTest(unittest.TestCase):
    def test_stages(self):
        prev = []
        for i, n in enumerate((27, 45, 63), 1):
            rows = study.schedule(i)
            self.assertEqual(len(rows), n)
            self.assertEqual(rows[: len(prev)], prev)
            self.assertNotIn("weak1", {x["rule"] for x in rows})
            self.assertEqual(len({(x["seed"], x["width"], x["rule"]) for x in rows}), n)
            prev = rows
        with self.assertRaises(ValueError):
            study.schedule(4)

    def test_product(self):
        for d in study.WIDTHS:
            for fam in study.FAMILIES:
                ref = study.setting(d, fit.SEEDS[0], fam + "1")
                for div in study.DENOMS:
                    cur = study.setting(d, fit.SEEDS[0], fam + str(div))
                    self.assertEqual(cur["width"] * cur["mult"], 4096)
                    self.assertAlmostEqual(cur["eta"] * div, ref["eta"])
                    self.assertAlmostEqual(cur["penalty"] / div, ref["penalty"])
                    target = (
                        0.001 * 256 / d
                        if fam == "strong"
                        else study.theory.probe.product(d, 4096 // d)
                    )
                    self.assertTrue(math.isclose(cur["eta"] * cur["penalty"], target))
                self.assertLess(
                    study.setting(d, fit.SEEDS[0], "weak1")["penalty"],
                    study.setting(d, fit.SEEDS[0], "strong1")["penalty"],
                )
        with self.assertRaises(ValueError):
            study.setting(1024, fit.SEEDS[0], "weak3")

    def test_all_rows(self):
        if not (width.REPO / width.REGISTRY / (panel.RATES + ".json")).is_file():
            self.skipTest("requires the new 4096 control archive")
        s = audit.spec(panel.RATES)
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for p, h in s[group].items():
                self.assertEqual(fit.digest(width.REPO / p), h, p)
        cpu = audit.table(panel.RATES, "first")
        study.check_first(cpu)
        self.assertEqual(len(cpu), 72)
        with self.assertRaises(ValueError):
            study.check_first(cpu[1:])
        n = s["stages"]
        self.assertEqual(s["plan"], study.schedule(n))
        rows = audit.table(panel.RATES, "measures")
        prior = audit.table(fast.STUDY, "measures")
        paired = panel.controls(rows, prior)
        with self.assertRaises(ValueError):
            panel.controls([dict(rows[0], initial="0.0"), *rows[1:]], prior)
        contrasts = audit.table(panel.RATES, "contrasts")
        self.assertEqual(
            [{k: str(v) for k, v in row.items()} for row in study.contrasts(paired)],
            contrasts,
        )
        self.assertEqual(len(contrasts), len(rows) + 9)
        self.assertEqual(len(list(study.summary(paired))) * 3, len(contrasts))
        for r in contrasts:
            for k in audit.FINAL:
                if r["rule"].startswith("weak"):
                    self.assertEqual(float(r["vs_weak_" + k]), 0)
                if r["rule"].endswith("1"):
                    self.assertEqual(float(r["vs_full_" + k]), 0)

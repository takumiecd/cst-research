"""Check full and reused conditions, integer rounding and reproducible diagnostics."""

import unittest

from scripts import split_ffn_matrix_report as reports
from scripts import split_ffn_prospective as p
from scripts import split_ffn_prospective_report as r


class ProspectiveTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(p.schedule()), 162)
        self.assertEqual(len(list(p.pairs())), 33)
        self.assertEqual(sum(x["retain"] for x in p.pairs()), 27)
        self.assertEqual(sum(x["retain"] * x["same"] for x in p.pairs()), 3)
        self.assertFalse(set(p.SEEDS) & set(p.corrected.SEEDS))
        fixtures = []
        for i, x in enumerate(p.schedule()):
            row = {
                **x,
                "order": str(x["seed"]),
                "job": str(i),
                "atoms": x["mult"] * x["width"],
                "change": p.TARGET,
                "next_gain": 1,
                "center_unchanged": 0,
            }
            fixtures.append(row)
            self.assertLessEqual(5 * x["mult"], 4 * x["width"])
        results = list(r.score(fixtures))
        self.assertEqual(len(results), 81)
        self.assertEqual(sum(x["range"] == "large" for x in results), 36)
        self.assertEqual(sum(x["old_job"] == x["new_job"] for x in results), 9)
        self.assertTrue(all(v["new_5"] == v["n"] for v in r.summary(results)))
        for bad in ({"eta": -1.0}, {"order": "wrong"}, {"atoms": 1}, {"change": 0}):
            mod = fixtures.copy()
            mod[1] = {**mod[1], **bad}
            with self.assertRaises(ValueError):
                list(r.score(mod))

    def test_record(self):
        spec = reports.spec(p.STUDY)
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for name, h in spec[group].items():
                self.assertEqual(p.fits.digest(p.width.REPO / name), h, name)
        self.assertEqual(spec["plan"], p.schedule())
        self.assertEqual(spec["pairs"], list(p.pairs()))
        pairs = list(r.score(reports.table(p.STUDY, "finite")))
        self.assertEqual(
            reports.table(p.STUDY, "pairs"),
            [{k: str(v) for k, v in row.items()} for row in pairs],
        )
        self.assertEqual([v["n"] for v in r.summary(pairs)][:3], [81, 36, 45])


if __name__ == "__main__":
    unittest.main()

"""Tests of horizon selection, sensitivity and threshold logic without a GPU."""

import unittest

from scripts import split_ffn_horizon as h


def fixture():
    return [
        {
            "width": d,
            "mult": m,
            "rule": f"{m}D",
            "atoms": m * d,
            "seed": s,
            "ce1920": 0.021,
            "ce3840": 0.019,
            "ce5760": 0.023,
            "prefix": 0.02 if m >= 112 else 0.03,
            "tail": 0.015 if m == 160 else 0.03,
        }
        for d in h.DIMS
        for m in h.COUNTS
        for s in h.SEEDS
    ]


class TestHorizon(unittest.TestCase):
    def test_fixed_method(self):
        h.registered()
        self.assertEqual(
            h.CHECKS,
            ((1920, "ce1920"), (3840, "ce3840"), (5760, "ce5760"), (7680, "prefix")),
        )
        self.assertEqual(h.DIMS, (256, 512, 768, 1024, 1536, 2048))
        self.assertEqual(h.COUNTS, (56, 90, 112, 160))
        self.assertEqual(len(fixture()), 72)

    def test_cells_use_one_shared_slice_and_separate_the_final_tail(self):
        a = h.summarize(fixture())
        self.assertEqual(
            [len(a[k]) for k in ("trajectory", "changes", "bounds")], [384, 96, 20]
        )
        self.assertEqual([x["passes"] for x in a["bounds"][:5]], [0, 24, 0, 12, 6])
        last, both = a["bounds"][3:5]
        self.assertEqual(last["linear"], 1)
        self.assertEqual(last["lower_512"], 90 * 512)
        self.assertEqual(last["upper_512"], 112 * 512)
        self.assertEqual(both["lower_512"], 112 * 512)
        self.assertEqual(both["upper_512"], 160 * 512)
        x = next(x for x in a["changes"] if x["mult"] == 112)
        self.assertEqual(
            (x["prefix_path"], x["prefix_switches"], x["both_final"]), ("NYNY", 3, 0)
        )
        self.assertAlmostEqual(x["prefix_final_minus_first"], -0.001)
        self.assertAlmostEqual(x["prefix_final_minus_previous"], -0.003)

    def test_incomplete_duplicate_and_nonfinite(self):
        g = fixture()
        for bad in (
            g[:-1],
            g + [g[0]],
            [*g[:-1], {**g[-1], "ce5760": float("nan")}],
            [*g[:-1], {**g[-1], "rule": "4096"}],
        ):
            with self.assertRaises(ValueError):
                h.summarize(bad)
        extra = dict(g[0], width=128)
        self.assertEqual(len(h.common(g + [extra])), 72)

    def test_seed_omission_and_nonmonotone_prefix(self):
        g = fixture()
        g[0]["prefix"] = -0.1
        a = h.summarize(g)
        self.assertEqual(a["bounds"][3]["monotone"], 0)
        self.assertEqual(a["bounds"][8]["monotone"], 1)
        self.assertEqual(a["trajectory"][3]["seeds_within"], 1)
        self.assertEqual(a["trajectory"][3]["within"], 1)
        self.assertEqual(a["trajectory"][99]["within"], 0)
        self.assertEqual(a["bounds"][4]["passes"], 6)

"""Check that the re-execution cannot change the original seed population."""

from unittest import TestCase

from scripts import split_ffn_replay as replay
from scripts.split_4096_report import read


class ReplayTest(TestCase):
    def setUp(self):
        path = replay.width.REPO / "docs" / (replay.parent.STUDY + "-measures.csv")
        self.a = read(path)
        self.b = [dict(r, job=f"fr27-{i:03d}") for i, r in enumerate(self.a)]

    def test_no_seed_inflation(self):
        rows, cells = replay.compare(self.a, self.b)
        self.assertEqual(len(rows), 45)
        self.assertEqual(len(cells), 15)
        self.assertTrue(
            all(x["seeds"] == 3 and not x["mean_decision_changed"] for x in cells)
        )
        self.assertTrue(
            all(x["time_ratio"] == 1 and x["prefix"] == x["tail"] == 0 for x in rows)
        )

    def test_tail_decision_and_unrounded_losses(self):
        c = self.b[1]
        self.assertEqual((c["width"], c["rule"]), ("512", "112D"))
        c["tail"] = float(c["tail"]) + 0.1
        c["ms"] = float(c["ms"]) * 2
        rows, cells = replay.compare(self.a, self.b)
        self.assertAlmostEqual(rows[1]["tail"], 0.1)
        self.assertEqual(rows[1]["time_ratio"], 2)
        pair = next(x for x in cells if x["width"] == 512 and x["rule"] == "112D")
        self.assertEqual(pair["mean_decision_changed"], 1)
        self.assertEqual(pair["seed_decisions_changed"], 1)

    def test_reject_changed_replication(self):
        for k in ("seed", "order", "ffn", "start_sha256", "job", "tail", "ms"):
            with self.subTest(k), self.assertRaises(ValueError):
                replay.compare(self.a, [{**self.b[0], k: "inf"}, *self.b[1:]])
        with self.assertRaises(ValueError):
            replay.compare(self.a, self.b[:-1])
        with self.assertRaises(ValueError):
            replay.compare(self.a[:-1], self.b[:-1])

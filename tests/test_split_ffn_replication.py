"""Reproduce rate-to-count training comparisons without recycling previous seeds."""

import unittest

from scripts import split_ffn_inverse as earlier
from scripts import split_ffn_replication as r
from scripts import split_width as width


class ReplicationTest(unittest.TestCase):
    def test_design(self):
        settings = r.schedule()
        self.assertEqual(len(settings), 6)
        self.assertFalse(
            set(r.SEEDS) & set(earlier.SEEDS + r.f.SEEDS + r.response.SEEDS)
        )
        for x in settings[1::2]:
            self.assertEqual(x["mult"] * r.D, 28160)
            self.assertEqual(x["eta"], 0.008)
            self.assertEqual(
                x["penalty"], r.response.predict(r.D, eta=r.ETA)["penalty"]
            )
        mock = [
            {
                **x,
                "ordinary": "abc",
                "order": str(x["seed"]),
                "ffn": str(i),
                "initial": 1,
                "lr": 0.001,
                "checkpoint_sha256": str(i),
                "job": str(i),
                **{k: 1.0 + 0.01 * (i % 2) for k in r.audit.HISTORY},
            }
            for i, x in enumerate(settings)
        ]
        v = list(r.gaps(mock))
        self.assertTrue(all(x["mean_pass"] for x in r.summaries(v)))
        mock[1]["tail"] = 1.2
        self.assertFalse(next(r.summaries(list(r.gaps(mock))))["mean_pass"])
        mock[1]["ordinary"] = "zzz"
        with self.assertRaises(ValueError):
            list(r.gaps(mock))

    def test_saved(self):
        spec = r.audit.spec(r.STUDY)
        for k in ("historical", "source_hashes", "analysis_hashes"):
            for f, h in spec[k].items():
                self.assertEqual(r.f.digest(width.REPO / f), h, f)
        self.assertEqual(spec["plan"], r.schedule())
        gaps = list(r.gaps(r.audit.table(r.STUDY, "measures")))
        self.assertEqual(
            r.audit.table(r.STUDY, "gaps"),
            [{k: str(v) for k, v in x.items()} for x in gaps],
        )
        self.assertEqual(len(list(r.summaries(gaps))), 4)


if __name__ == "__main__":
    unittest.main()

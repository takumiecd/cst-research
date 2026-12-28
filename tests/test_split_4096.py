"""Check the registered width comparison and replay its paired statistics."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts import split_4096 as run
from scripts import split_4096_centers as centers
from scripts import split_4096_report as report
from scripts import split_width as width
from scripts.split_ffn_count import sha
from scripts.split_ffn_prediction import retain


def table(name):
    return report.read(report.DOCS / f"{report.NAME}-{name}.csv")


class WidthComparisonTest(unittest.TestCase):
    def test_frozen_plan(self):
        study = json.loads(
            (width.REPO / width.REGISTRY / (report.NAME + ".json")).read_text()
        )
        spec = study["protocol"]
        self.assertEqual(study["status"], "COMPLETED")
        self.assertEqual(list(run.schedule()), spec["plan"])
        self.assertEqual(sha(run.__file__), spec["wrapper_sha256"])
        self.assertEqual(sha(width.__file__), spec["staging_sha256"])
        self.assertEqual(spec["source_hashes"], width.protocol()["source_hashes"])
        self.assertEqual(
            sha(report.DOCS / "split-ffn-prediction-20261226-scaling.csv"),
            spec["prediction_sha256"],
        )
        for file, digest in spec["analysis_hashes"].items():
            self.assertEqual(sha(width.REPO / file), digest, file)
        scheduled = {(r["width"], r["arm"], r["seed"]) for r in run.schedule()}
        reuse = {(1024, a, 846007) for a in ("qk", "ffn")}
        self.assertFalse(scheduled & reuse)
        self.assertEqual(len(scheduled), 10)
        self.assertEqual(
            scheduled | reuse,
            {(d, a, s) for d, a, s, m in centers.cases() if d * m == 4096},
        )
        with self.assertRaises(ValueError):
            run.config({"width": 1024, "arm": "ffn", "seed": 846007}, None)

    def test_order_and_gradients(self):
        data = table("centers")
        self.assertEqual(len(data), 40)
        self.assertEqual(
            {(int(r["width"]), r["arm"], int(r["seed"]), int(r["mult"])) for r in data},
            set(centers.cases()),
        )
        for row in data:
            d, m = int(row["width"]), int(row["mult"])
            a = float(row["amplitude"])
            self.assertAlmostEqual(
                a, math.sqrt((4 if row["role"] == "up" else 1) / (3 * m))
            )
            self.assertEqual(float(row["strength"]), 0.001 * 256 / d)
            self.assertEqual(int(row["n"]), 6 * d * m)
            self.assertAlmostEqual(
                retain(a, float(row["u50"]), float(row["strength"])), float(row["r50"])
            )

        def key(r):
            return tuple(
                r[k] for k in ("seed", "width", "mult", "arm", "role", "order")
            )

        gpu = table("storage")
        self.assertEqual(len(gpu), 40)
        self.assertEqual({key(r) for r in gpu}, {key(r) for r in data})
        for row in gpu:
            self.assertTrue(
                0 < int(row["valid"]) <= 6 * int(row["mult"]) * int(row["width"])
            )
            for k in ("r50", "unchanged", "round_to_zero", "fp32_match"):
                self.assertTrue(0 <= float(row[k]) <= 1)
            self.assertLessEqual(
                abs(float(row["unchanged"]) - float(row["round_to_zero"])),
                1 - float(row["fp32_match"]) + 1e-10,
            )

    def test_pairing(self):
        ref, measures, probe = table("reference"), table("measures"), table("centers")
        self.assertEqual(len(ref), 19)
        self.assertEqual(len(measures), 12)
        self.assertEqual(sum(r["arm"] == "dense" for r in ref), 9)
        new = [
            {k: r[k] for k in ref[0]} for r in measures if r["job"].startswith("a4096-")
        ]
        self.assertEqual(len({r["checkpoint_sha256"] for r in new}), 10)
        self.assertEqual(len({r["job"] for r in ref + new}), 29)
        self.assertTrue(
            all(r["job"] == r["linear_job"] for r in measures if r["width"] == "1024")
        )
        for i, r in enumerate(run.schedule()):
            (fit,) = [q for q in new if q["job"] == f"a4096-{i:03d}"]
            for k, v in r.items():
                self.assertEqual(str(v), fit[k])
            self.assertEqual(int(fit["atoms"]), 4096)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "replay.csv"
            report.write(out, list(report.comparisons(ref, new, probe)))
            self.assertEqual(measures, report.read(out))
        with self.assertRaises(ValueError):
            list(
                report.comparisons(ref, [dict(new[0], order="wrong"), *new[1:]], probe)
            )
        with self.assertRaises(ValueError):
            list(report.comparisons(ref, [new[-1], *new[1:]], probe))

    def test_summaries(self):
        summary = list(report.summary(table("measures")))
        self.assertEqual(len(summary), 10)
        for r in summary:
            self.assertEqual(r["n"], 3 if r["arm"] == "qk" else 1)
            self.assertEqual(r["within"], max(r["prefix_gap"], r["tail_gap"]) <= 0.02)
            self.assertLess(abs(r["retention"] - r["forecast"]), 0.016)
        self.assertAlmostEqual(summary[1]["prefix_gap"], 0.020550131797790527)
        self.assertFalse(summary[1]["within"])


if __name__ == "__main__":
    unittest.main()

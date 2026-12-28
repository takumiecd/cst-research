"""Check observed counts, the width comparison and the equal-amplitude candidate."""

import csv
import hashlib
import json
import math
import unittest

from scripts import split_width as width

NAME = "split-ffn-start-scale-20261226"


def read(file):
    with (width.REPO / "docs" / file).open(newline="") as f:
        return list(csv.DictReader(f))


class StartScaleTests(unittest.TestCase):
    def test_sources(self):
        spec = json.loads((width.REPO / width.REGISTRY / (NAME + ".json")).read_text())[
            "protocol"
        ]
        for path, h in spec["digests"].items():
            self.assertEqual(
                hashlib.sha256((width.REPO / path).read_bytes()).hexdigest(), h
            )

    def test_paired_counts(self):
        fits = {
            r["trial"]: r
            for r in read("split-ffn-count-20261226-measures.csv")
            if r["job"] == "count26" and r["setting"] != "dense"
        }
        self.assertEqual(len(fits), 30)
        rows = read(NAME + "-centers.csv")
        seen = {}
        for row in rows:
            key = row["trial"]
            ref = fits[key]
            for field in ("mult", "seed", "setting"):
                self.assertEqual(row[field], ref[field])
            n = int(row["n"])
            self.assertEqual(n, int(ref["atoms"]) * 3 * 2)
            both, either = map(int, (row["both"], row["either"]))
            self.assertTrue(0 <= both <= either <= n // 2)
            self.assertEqual(both + either, int(row["kept"]))
            for suffix, col in (("_n", "n"), ("_kept", "kept")):
                self.assertEqual(
                    sum(
                        int(row[k + suffix])
                        for k in ("small", "medium", "large", "high")
                    ),
                    int(row[col]),
                )
            self.assertEqual(seen.setdefault(key, row["checkpoint"]), row["checkpoint"])
        self.assertCountEqual(
            [(r["trial"], r["role"]) for r in rows],
            [(k, s) for k in fits for s in ("up", "down")],
        )

    def test_small_width(self):
        grid = read("split-width-ada-20261226-grid.csv")
        for role in ("qk", "vo"):
            (r,) = [
                x
                for x in grid
                if (x["width"], x["arm"], x["mult"]) == ("128", role, "7")
            ]
            self.assertLess(max(float(r["delta_ce"]), float(r["tail_delta_ce"])), 0.02)
        for d in ("128", "256", "512"):
            g = [x for x in grid if x["width"] == d and x["arm"] == "ffn"]
            self.assertEqual(len(g), 6)
            for col in ("delta_ce", "tail_delta_ce"):
                self.assertEqual(min(g, key=lambda r: float(r[col]))["mult"], "32")

    def test_equal_fan(self):
        rows = read(NAME + "-initial.csv")
        ref = {
            (r["seed"], r["role"]): r
            for r in read("split-ffn-amplitude-20261226-measures.csv")
            if r["case"] == "strict"
        }
        self.assertCountEqual([(r["seed"], r["role"]) for r in rows], list(ref))
        for row in rows:
            self.assertEqual(row["order"], ref[row["seed"], row["role"]]["order"])
            self.assertEqual((int(row["up"]), int(row["down"])), (28, 7))
            self.assertAlmostEqual(float(row["amplitude"]), math.sqrt(1 / 21), places=6)
            m = int(row[row["role"]])
            self.assertEqual(int(row["n"]), 3 * 8 * 256 * m * 2)
            self.assertTrue(
                float(row["batch_min"])
                <= float(row["coverage"])
                <= float(row["batch_max"])
            )

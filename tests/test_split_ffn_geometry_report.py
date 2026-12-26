"""Small deterministic fixtures for projection-level summaries."""

import math
import unittest

from scripts import split_ffn_geometry_report as report


def sample():
    for i, item in enumerate(report.budget.schedule()):
        d, m = item["width"], item["mult"]
        if not m:
            continue
        for site in report.geo.SITES:
            layer, role = site.split(".")[1:]
            no, ni = (d, 4 * d) if role == "down" else (4 * d, d)
            a = math.sqrt(no / (3 * m * d))
            base = {
                "source": f"fg26-{i:03d}",
                "checkpoint": str(i),
                "site": site,
                "role": role,
                "layer": layer,
                **item,
                "atoms": m * d,
                "no": no,
                "ni": ni,
                "amplitude_initial_rms": a,
                "amplitude_initial_max_abs": a,
                "amplitude_final_rms": 2 * a,
                "amplitude_final_max_abs": 3 * a,
            }
            for metric in (
                "move_in",
                "move_out",
                "move_distance",
                *("multiplier_" + name for name in report.geo.ROLES),
            ):
                for p in (10, 50, 90):
                    base[f"{metric}_{p}"] = int(layer) * 0.05 + p / 100
            for prefix in ("kg11", "compact_forecast"):
                if prefix == "compact_forecast" and d == 256:
                    continue
                for k, v in {
                    "max": 65,
                    "entries": 4 * d * m,
                    "overflow_entries": 1,
                    "overflow_tiles": 1,
                    "serial_spilled_atoms": 1,
                    "serial_fp32_adds": 64,
                }.items():
                    base[prefix + "_" + k] = v
            yield {k: str(v) for k, v in base.items()}


class Tables(unittest.TestCase):
    def test_projection_summary_and_absent_compact(self):
        rows = list(report.table(list(sample())))
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(r["projections"] for r in rows), 216)
        for r in rows:
            self.assertEqual(r["move_distance_50"], 0.55)
            self.assertEqual(r["kg11_max"], 65)
            self.assertEqual(r["kg11_overflow_entries"], 9)
            self.assertAlmostEqual(r["kg11_overflow_fraction"], 1 / (4 * r["atoms"]))
            self.assertEqual(r["compact_forecast_max"] == "", r["width"] == 256)
            self.assertAlmostEqual(
                r["amplitude_final_rms"], 2 * r["amplitude_initial_rms"]
            )

    def test_reject_missing_wrong_or_repeated(self):
        rows = list(sample())
        for bad in (
            rows[:-1],
            rows + rows[:1],
            [{**rows[0], "amplitude_initial_rms": "0"}, *rows[1:]],
            [{**rows[0], "move_distance_10": "nan"}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                list(report.table(bad))

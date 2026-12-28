"""Check the frozen budget rule and the verified prefix of the stopped study."""

import hashlib
import json
import math
import unittest

from scripts import split_ffn_brackets as brackets
from scripts import split_ffn_budget as study
from scripts import split_ffn_grid_probe as grid
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_transfer as theory
from scripts import split_width as width


class BudgetTest(unittest.TestCase):
    def test_candidate_shapes(self):
        bounds = [(256, 50, 100), (512, 200, 400), (1024, 800, 1600)]
        for name, f in brackets.FAMILIES.items():
            self.assertEqual(
                brackets.compatible(brackets.coefficients(bounds, f)), name == "square"
            )
        self.assertFalse(brackets.compatible((2, 2)))
        self.assertTrue(brackets.compatible((42, math.inf)))
        with self.assertRaises(ValueError):
            brackets.coefficients(bounds, lambda _d: 0)
        gaps = [
            {
                **r,
                "atoms": r["width"] * r["mult"],
                "prefix": 0.01 if r["mult"] >= 56 else 0.03,
                "tail": 0.0,
            }
            for r in study.schedule()
            if r["mult"]
        ]
        rows = list(brackets.sensitivity(gaps))
        self.assertEqual(len(rows), 8)
        self.assertAlmostEqual(rows[0]["alpha_min_open"], 0.5)
        self.assertAlmostEqual(rows[0]["alpha_max_open"], 1.5)
        self.assertEqual(rows[0]["power_15"], 0)
        self.assertEqual(rows[0]["d_log_d"], 1)
        self.assertEqual(rows[0]["linear"], 1)
        with self.assertRaises(ValueError):
            list(brackets.sensitivity(gaps[1:]))

    def test_conditions(self):
        rows = study.schedule()
        self.assertEqual(len(rows), 45)
        self.assertEqual(sum(x["rule"] == "dense" for x in rows), 9)
        for d in study.WIDTHS:
            for label in study.LABELS:
                g = [r for r in rows if r["width"] == d and r["rule"] == label]
                self.assertEqual(sorted(x["seed"] for x in g), list(fits.SEEDS))
                for r in g:
                    m = r["mult"]
                    self.assertEqual(
                        m * d, 4096 if label == "4096" else d * int(label[:-1])
                    )
                    self.assertAlmostEqual(r["eta"] * r["penalty"], grid.product(d, m))
                    self.assertAlmostEqual(r["eta"] * theory.h(m), theory.TARGET)
                    self.assertLess(audit.parameters(d, m), audit.parameters(d, 0))
        with self.assertRaises(ValueError):
            study.setting(256, 846007, "wrong")

    def test_censored_bounds(self):
        def grid_rows(thresholds):
            return [
                {"width": d, "atoms": a, "pass": a >= s}
                for d, s in zip(study.WIDTHS, thresholds, strict=True)
                for a in (100, 200, 400, 800)
            ]

        self.assertEqual(
            study.conditional_alpha(grid_rows([150, 350, 700])), (0.5, 1.5)
        )
        self.assertIsNone(study.conditional_alpha(grid_rows([150, 700, 150])))
        self.assertEqual(
            study.conditional_alpha(grid_rows([1000] * 3)), (-math.inf, math.inf)
        )
        self.assertEqual(
            study.conditional_alpha(grid_rows([50] * 3)), (-math.inf, math.inf)
        )
        rows = grid_rows([150] * 3)
        rows[2]["pass"] = False
        self.assertIsNone(study.conditional_alpha(rows))
        self.assertFalse(study.cell_ok({"prefix": 0.01, "tail": 0.0201}))
        self.assertTrue(study.cell_ok({"prefix": 0.02, "tail": 0.02}))

    def test_stopped_budget_record(self):
        record = width.REPO / width.REGISTRY / f"{study.STUDY}.json"
        doc = json.loads(record.read_text())
        self.assertEqual(doc["status"], "STOPPED")
        protocol = doc["protocol"]
        run = doc["execution"]
        self.assertEqual(run["launcher_stop_verified_at"], "2026-12-26T08:42:42Z")
        self.assertEqual(run["shell_exit_marker"], 0)
        self.assertIs(run["archive_precedes_marker"], True)
        self.assertEqual(
            run["protocol_sha256"],
            "a29c4acfada9d155c3b4eed42d7b6b47713d0d8796066dc97e2388114b161b56",
        )
        self.assertEqual(
            hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
            run["protocol_sha256"],
        )
        plan = study.schedule()
        self.assertEqual(protocol["plan"], plan)
        self.assertEqual(run["planned_fits"], len(plan))
        self.assertEqual(run["verified_fits"], 21)
        self.assertEqual(run["first_unattempted_index"], run["verified_fits"])
        self.assertEqual(run["unattempted_fits"], len(plan) - run["verified_fits"])
        self.assertEqual(run["verified_metadata_files"], 4 + 5 * run["verified_fits"])
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for p, h in protocol.get(group, {}).items():
                self.assertEqual(fits.digest(width.REPO / p), h, p)
        self.assertEqual(
            set(run["partial_tables"]),
            {f"docs/{study.STUDY}-partial-{k}.csv" for k in ("measures", "gaps")},
        )
        for path, digest in run["partial_tables"].items():
            self.assertEqual(fits.digest(width.REPO / path), digest)
        rows = audit.table(study.STUDY, "partial-measures")
        audit.verify_pairs(rows, plan[: run["verified_fits"]])
        self.assertEqual([x["job"] for x in rows], [f"fb26-{i:03d}" for i in range(21)])
        dense = [r for r in rows if r["rule"] == "dense"]
        self.assertEqual(len(dense), run["verified_dense"])
        refs = audit.historical()
        for r in dense:
            ref = refs[int(r["width"]), int(r["seed"])]
            for key in audit.HISTORY:
                self.assertEqual(float(r[key]), float(ref[key]))
        expected = audit.table(study.STUDY, "partial-gaps")
        self.assertEqual(len(expected), run["verified_cst"])
        self.assertEqual((len(dense), len(expected)), (6, 15))
        for row, match in zip(study.paired(rows), expected, strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, match)
        self.assertEqual(len(list(study.compare_compact(rows))), 6)

    def test_partial_evidence_cannot_establish_a_full_result(self):
        rows = audit.table(study.STUDY, "partial-measures")
        gaps = audit.table(study.STUDY, "partial-gaps")
        with self.assertRaisesRegex(ValueError, "missing or duplicate fit"):
            audit.verify_pairs(rows, study.schedule())
        with self.assertRaisesRegex(ValueError, "missing or duplicate seed"):
            list(study.summary(rows))
        with self.assertRaisesRegex(ValueError, "incomplete or mismatched"):
            list(brackets.sensitivity(gaps))
        for label in ("measures", "gaps", "thresholds"):
            self.assertFalse((audit.DOCS / f"{study.STUDY}-{label}.csv").exists())

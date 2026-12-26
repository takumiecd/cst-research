"""Separate changes in count and changes of target at constant Atom count."""

import unittest
from unittest.mock import patch

from scripts import split_ffn_budget as budget
from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix_report as report
from scripts import split_ffn_panel as panel
from scripts import split_ffn_refine as refine
from scripts import split_ffn_threshold as th


def trials(plan, job):
    refs = report.historical()
    rows = []
    for i, x in enumerate(plan):
        d, s, m = x["width"], x["seed"], x["mult"]
        ref = refs[max(256, d), s]
        gap = 0 if not m else 0.01 if m >= 100 else 0.03
        rows.append(
            {
                **x,
                "job": f"{job}-{i:03d}",
                "order": ref["order"],
                "ordinary": f"{d}-{s}",
                "ffn": f"{d}-{s}-{m}",
                "initial": 5.5,
                "lr": ref["lr"],
                "atoms": m * d,
                "params": report.parameters(d, m),
                "checkpoint_sha256": f"{job}-{i}",
                **{k: float(ref[k]) + gap for k in report.HISTORY},
            }
        )
    return rows


class Panels(unittest.TestCase):
    def test_design(self):
        additions = panel.schedule(panel.GRID)
        plan = budget.schedule() + th.schedule(refine.LEVEL) + additions
        self.assertEqual((len(additions), len(plan)), (45, 132))
        self.assertEqual(len({(x["width"], x["seed"], x["mult"]) for x in plan}), 132)
        for study in panel.PLANS:
            rows = panel.schedule(study)
            panel.check_plan(study, rows)
            for changed in (
                rows[:-1],
                rows[::-1],
                [dict(rows[0], eta=0.00213)] + rows[1:],
            ):
                with self.assertRaises(ValueError):
                    panel.check_plan(study, changed)
        with self.assertRaises(ValueError):
            panel.check_plan(panel.RATES, additions)
        with self.assertRaises(ValueError):
            panel.schedule("unregistered")

    def test_grid(self):
        data = {
            fast.STUDY: trials(budget.schedule(), fast.JOB),
            refine.STUDY: trials(th.schedule(refine.LEVEL), refine.JOB),
        }
        lookup = report.table

        def get(x, y):
            if x in data and y == "measures":
                return data[x]
            return lookup(x, y)

        rows = trials(panel.schedule(panel.GRID), "fj26")
        with patch.object(report, "table", get):
            series = panel.tables(panel.GRID, rows)
            self.assertEqual(
                {k: len(r) for k, r in series.items()},
                {"measures": 45, "gaps": 120, "grid": 40, "crossings": 16, "curve": 14},
            )
            for d in budget.WIDTHS:
                self.assertEqual(series["crossings"][0][f"lower_{d}"], 90 * d)
                self.assertEqual(series["crossings"][0][f"upper_{d}"], 100 * d)
            with self.assertRaisesRegex(ValueError, "unpaired initialization"):
                panel.tables(panel.GRID, [dict(rows[0], ordinary="bad"), *rows[1:]])
            with self.assertRaisesRegex(ValueError, "duplicate fit"):
                panel.tables(
                    panel.GRID, [dict(rows[0], checkpoint_sha256="fg26-0"), *rows[1:]]
                )

    def test_control_pairing(self):
        prior = trials(budget.schedule(), fast.JOB)
        rows = trials(panel.schedule(panel.RATES), "rh26")
        changed = [dict(rows[0], initial=5.500009), *rows[1:]]
        self.assertEqual(len(panel.controls(changed, prior)), 72)
        for key, value in (
            ("initial", 5.500011),
            ("initial", float("nan")),
            ("ffn", "bad"),
            ("ordinary", "bad"),
            ("lr", 0.003),
            ("atoms", 4095),
            ("checkpoint_sha256", rows[1]["checkpoint_sha256"]),
        ):
            with self.assertRaises(ValueError):
                panel.controls([{**rows[0], key: value}, *rows[1:]], prior)

    def test_stored_panels(self):
        for study in panel.PLANS:
            file = panel.width.REPO / panel.width.REGISTRY / (study + ".json")
            if not file.is_file():
                continue
            spec = report.spec(study)
            panel.registered(study, spec["runtime"], spec["runner"], True)
            series = panel.tables(study, report.table(study, "measures"))
            for name, rows in series.items():
                self.assertEqual(
                    report.table(study, name),
                    [{k: str(v) for k, v in x.items()} for x in rows],
                )

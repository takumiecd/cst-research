"""The replay schedule and staging checks must also run without a GPU or torch."""

import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts import split_width as width
from scripts import split_width_limits as limits
from scripts import split_width_profile as profile


class WidthReplayTests(unittest.TestCase):
    def test_adjusted_design(self):
        rows = list(width.schedule())
        keys = {(r["seed"], r["width"], r["arm"], r["mult"]) for r in rows}
        self.assertEqual(len(rows), len(keys))
        self.assertEqual(
            Counter(r["seed"] for r in rows), {846007: 76, 846008: 15, 846009: 15}
        )
        for r in rows:
            seed, d, arm, m = (r[k] for k in ("seed", "width", "arm", "mult"))
            self.assertEqual(r["lr"], 0.001 * min(1, 256 / d))
            self.assertIn((seed, d, "dense", 0), keys)
            if arm == "dense":
                self.assertEqual(m, 0)
            elif seed == 846007:
                self.assertIn(m, (2, 4, 7, 12, 20, 32))
            else:
                self.assertEqual(m, 7)
                self.assertFalse(arm == "ffn" and d == 1024)
            expected = (d == 1024 and arm in ("qk", "vo")) or (
                d >= 512 and arm == "ffn"
            )
            self.assertEqual(r["explicit_spectral"], expected)

    def test_staging_reproduces_both_fingerprints_without_source_changes(self):
        model = width.REPO / "scripts/split_models.py"
        before = model.read_bytes()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            auto = width.stage(Path(a), False)
            explicit = width.stage(Path(b), True)
            self.assertEqual(auto["protocol"], explicit["protocol"])
            self.assertEqual(auto["torchcst"], explicit["torchcst"])
            self.assertNotEqual(auto["runner"], explicit["runner"])
            self.assertEqual((Path(a) / "scripts/split_models.py").read_bytes(), before)
            self.assertEqual(
                (Path(b) / "scripts/split_models.py").read_bytes(),
                before.replace(
                    b"SPLIT_FOURIER_CUDA_AUTO_FP32",
                    b"SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32",
                ),
            )
            with self.assertRaises(FileExistsError):
                width.stage(Path(b), True)
        self.assertEqual(model.read_bytes(), before)

    def test_replay_preserves_output(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            dest = parent / "000"
            dest.mkdir()
            with self.assertRaises(FileExistsError):
                width.replay(0, next(width.schedule()), parent, parent)

    def test_invalid_indices_and_no_implicit_training(self):
        for args in (["--index", "-1"], ["--index", "106"], ["--verify-only"]):
            with patch("sys.argv", ["split_width"] + args), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as failed:
                    width.main()
                self.assertEqual(failed.exception.code, 2)

    def test_relative_import_paths_follow_the_caller(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", {"PYTHONPATH": "src"}),
        ):
            with patch("subprocess.run") as run:
                width.replay(
                    0, next(width.schedule()), Path(folder), Path(folder), True
                )
            self.assertEqual(
                run.call_args.kwargs["env"]["PYTHONPATH"], str(Path("src").resolve())
            )


class WidthLimitsTests(unittest.TestCase):
    def setUp(self):
        self.cells = [
            dict(row, delta_ce=0.02 if row["mult"] >= 7 else 0.021)
            for row in width.schedule()
            if row["seed"] == 846007 and row["arm"] != "dense"
        ]

    def test_complete_grid_and_closed_ce_margin(self):
        grid = limits.read_grid(self.cells, "delta_ce")
        rows = list(limits.describe(grid))
        self.assertEqual(len(rows), 9)
        r = rows[1]
        self.assertEqual(r["128"], "(512,896]")
        self.assertTrue(r["linear"])
        self.assertTrue(r["dlogd"])
        self.assertFalse(r["quadratic"])
        self.assertEqual(rows[0]["128"], ">4096")
        self.assertEqual(rows[2]["128"], "(0,256]")
        self.assertEqual(rows[0]["lower_open"], -math.inf)
        self.assertEqual(rows[0]["upper_open"], math.inf)

    def test_reject_partial_duplicate_nonfinite_wrong_seed(self):
        for rows in (
            self.cells[:-1],
            self.cells + self.cells[:1],
            self.cells[1:] + [dict(self.cells[0], delta_ce=math.nan)],
            self.cells[1:] + [dict(self.cells[0], seed=846008)],
        ):
            with self.assertRaises(ValueError):
                limits.read_grid(rows, "delta_ce")

    def test_nonmonotone_no_curve(self):
        self.cells[0]["delta_ce"] = 0
        rows = list(limits.describe(limits.read_grid(self.cells, "delta_ce")))
        self.assertEqual(rows[1]["status"], "nonmonotone")
        self.assertNotIn("linear", rows[1])

    def test_joint_buffer_uses_both_slices_and_one_fitted_cell(self):
        first = dict.fromkeys(limits.read_grid(self.cells, "delta_ce"), 0.02)
        second = first.copy()
        first["vo", 128, 4] = second["vo", 128, 4] = 0.015
        first["vo", 512, 32] = second["vo", 512, 32] = 0.03
        # Cross-slice disagreement and equality at the upper edge stay unknown.
        first["vo", 256, 2], second["vo", 256, 2] = 0.01, 0.03
        first["vo", 256, 7], second["vo", 256, 7] = 0.025, 0.035
        rows = list(limits.describe(first, second, 0.005))
        self.assertEqual(rows, list(limits.describe(second, first, 0.005)))
        r = rows[4]
        self.assertEqual((r["passed"], r["failed"], r["unknown"]), (1, 1, 22))
        self.assertEqual((r["128"], r["512"]), ("(0,512]", ">16384"))
        self.assertAlmostEqual(r["lower_open"], 2.5)
        self.assertEqual(r["upper_open"], math.inf)
        self.assertFalse(r["quadratic"])
        self.assertEqual(rows[1]["unknown"], 24)

    def test_joint_zero_buffer_matches_single_slice_and_rejects_bad_input(self):
        grid = limits.read_grid(self.cells, "delta_ce")
        for a, b in zip(
            limits.describe(grid), limits.describe(grid, grid), strict=True
        ):
            self.assertEqual(a, {key: b[key] for key in a})
            self.assertEqual(b["unknown"], 0)
        for other, buffer in (({}, 0), (None, 0.1), (grid, -1), (grid, math.nan)):
            with self.assertRaises(ValueError):
                list(limits.describe(grid, other, buffer))

    def test_open_bounds_exclude_touching_endpoints(self):
        r = limits.constraints([(128, 128, 256), (256, 256, 512)])
        self.assertEqual((r["lower_open"], r["upper_open"]), (0.0, 2.0))
        self.assertFalse(r["quadratic"])
        self.assertEqual(
            limits.constraints([(2, 1, 2), (4, 1, 2), (8, 5, 6)])["status"],
            "inconsistent",
        )
        with self.assertRaises(ValueError):
            limits.constraints([(128, 1, 2), (128, 2, 3)])


class WidthProfileTests(unittest.TestCase):
    def test_isotonic_ties_interpolation_and_clamping(self):
        curve = profile.fit([(1, 0), (1, 1), (2, 4), (4, 0)])
        self.assertEqual(curve[0], [1, 2, 4])
        self.assertEqual(curve[1], [5 / 3, 5 / 3, 0])
        self.assertEqual(profile.predict(curve, 0), (5 / 3, True))
        self.assertEqual(profile.predict(curve, 2), (5 / 3, False))
        self.assertEqual(profile.predict(curve, 3), (5 / 6, False))
        self.assertEqual(profile.predict(curve, 8), (0, True))

    def test_held_out_width_cannot_influence_own_prediction(self):
        data = {
            (d, m): 1 / m for d in (128, 256, 512, 1024) for m in (2, 4, 7, 12, 20, 32)
        }
        pred = profile.holdouts(data, 1.5)
        altered = {k: v + 5 if k[0] == 512 else v for k, v in data.items()}
        new = profile.holdouts(altered, 1.5)
        for k in data:
            if k[0] == 512:
                self.assertEqual(pred[k], new[k])
        self.assertEqual(profile.select(data), 1.0)
        ref = profile.evaluate(data, 1.0, altered)
        self.assertEqual(ref["outside"], 0)
        self.assertAlmostEqual(ref["mae"], 0.0)
        self.assertAlmostEqual(ref["tail_mae"], 1.25)

    def test_extrapolation_count_and_secondary_pairing(self):
        rows = {(128, 4): 1, (256, 4): 0.5}
        self.assertEqual(profile.evaluate(rows, "dlogd")["outside"], 2)
        with self.assertRaises(ValueError):
            profile.evaluate(rows, 1.0, {(128, 4): 0})
        with self.assertRaises(ValueError):
            profile.holdouts({(128, 4): 1}, 1.0)

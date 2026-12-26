"""Tests for the CPU forecast and finite GPU comparisons."""

import math
import unittest

from scripts import split_ffn_grid_probe as probe
from scripts import split_ffn_matrix as fit
from scripts import split_ffn_matrix_report as report
from scripts import split_ffn_rms as signal
from scripts import split_ffn_shape as shape
from scripts import split_ffn_transfer as theory
from scripts import split_ffn_transfer_report as finite
from scripts import split_ffn_transfer_step as gpu
from scripts import split_width as width


class TransferTest(unittest.TestCase):
    def test_inverse_counts(self):
        for d in (256, 320, 512, 896, 1024):
            for m in (4, 14, 28, 56, 112, 140):
                eta, lam = theory.rates(d, m)
                self.assertAlmostEqual(finite.count_from_product(d, eta, lam), d * m)
                self.assertAlmostEqual(
                    finite.count_from_change(d, eta, theory.TARGET), d * m
                )
                self.assertAlmostEqual(
                    finite.count_from_product(d, eta, lam / 2), d * m / 4
                )
        for f in (finite.count_from_change, finite.count_from_product):
            with self.assertRaises(ValueError):
                f(256, 0, 0.1)
        rows = report.table(theory.STUDY, "holdout")
        result = finite.inverse_errors(rows)
        self.assertEqual(result["n"], 45)
        self.assertGreaterEqual(result["max"], result["mean_absolute_count_error"])
        with self.assertRaises(ValueError):
            finite.inverse_errors([{**rows[0], "lambda_match": 1}])

    def test_matched_branch(self):
        for a in (0.02, 0.1, 1):
            for u in (0, 0.0001, 1):
                for target in (0.1, 0.5, 0.98):
                    k = signal.matched_product(target, u, a)
                    b = a * u + probe.EPS
                    self.assertAlmostEqual(b / (b + k * a * a), target)
        with self.assertRaises(ValueError):
            signal.matched_product(1, 1, 1)
        data = report.table(theory.STUDY, "rms")
        self.assertEqual(len(data), 405)
        rows = signal.analyze(data)
        self.assertEqual(len(rows), 135)
        for r in rows:
            if r["setting"] == "base":
                self.assertEqual(r["response"], 1)
                self.assertAlmostEqual(r["k_down"], 1, places=4)
                self.assertAlmostEqual(r["k_up"], 1, places=4)
        with self.assertRaises(ValueError):
            signal.analyze([dict(data[0], up_a=0.09), *data[1:]])

    def test_gradient_factors(self):
        rows = report.table(theory.STUDY, "shape")
        self.assertEqual(len(rows), 378)
        self.assertFalse(
            set(shape.SEEDS).intersection(theory.EXTRA + probe.SEEDS + fit.SEEDS)
        )
        slopes = list(shape.slopes(rows))
        self.assertEqual(len(slopes), 54)
        for x in slopes:
            self.assertAlmostEqual(
                x["u"],
                -0.5 + sum(x[t] for t in ("x_rms", "z_norm", "rho", "nu")),
                places=5,
            )
            self.assertAlmostEqual(
                x["nu"], sum(x[t] for t in ("basis", "sample", "shape")), places=5
            )
        with self.assertRaises(ValueError):
            shape.validate(rows[1:])
        with self.assertRaises(ValueError):
            shape.validate([{**rows[0], "rho": 0}, *rows[1:]])

    def test_retention_inversion(self):
        grid = report.table(theory.STUDY, "grid")
        for r in grid:
            for role, c in (("up", 4), ("down", 1)):
                u = finite.median_u(r, role)
                a = math.sqrt(c / (3 * int(r["mult"])))
                b = a * u + probe.EPS
                self.assertGreater(u, 0)
                self.assertAlmostEqual(
                    b / (b + float(r["product"]) * a * a), float(r["r_" + role])
                )
        self.assertEqual([x["n"] for x in finite.exponents(grid)], [18, 18])
        with self.assertRaises(ValueError):
            list(finite.exponents(grid + grid))
        with self.assertRaises(ValueError):
            finite.median_u(dict(grid[0], r_up=1), "up")

    def test_calibration_design(self):
        rows = report.table(theory.STUDY, "grid")
        self.assertEqual(len(rows), 93)
        theory.validate_calibration(rows)
        self.assertEqual(theory.rates(256, 112)[0], theory.rates(1024, 112)[0])
        self.assertAlmostEqual(probe.product(512, 56), probe.K0 / 2)
        self.assertEqual(len(set(theory.EXTRA).intersection(probe.SEEDS)), 0)
        for r in rows + report.table(theory.STUDY, "holdout"):
            d, m = int(r["width"]), int(r["mult"])
            k = float(r["product"])
            self.assertEqual(int(r["atoms"]), d * m)
            self.assertAlmostEqual(probe.product(d, m), k)
            self.assertAlmostEqual(
                float(r["eta_match"]) * float(r["H"]), float(r["dense_actual"])
            )
            self.assertAlmostEqual(float(r["lambda_match"]) * float(r["eta_match"]), k)
            eta, lam = theory.rates(d, m)
            self.assertAlmostEqual(eta * lam, k)
            self.assertTrue(0 <= float(r["r_up"]) <= 1 and 0 <= float(r["r_down"]) <= 1)
        with self.assertRaises(ValueError):
            theory.h(0)
        with self.assertRaises(ValueError):
            probe.product(-1, 7)
        extra = report.table(theory.STUDY, "holdout")
        errors = list(theory.errors(extra))
        self.assertEqual(len(errors), 4)
        for x in errors:
            self.assertTrue(0 <= x["mean"] <= x["max"])
        with self.assertRaises(ValueError):
            list(theory.errors(extra[1:] + [extra[-1]]))

    def test_jacobian_comparison(self):
        analytic = report.table(theory.STUDY, "calibration")
        ref = report.table(fit.rate.STUDY, "jacobian")
        self.assertEqual(len(analytic), 12)
        for r in analytic:
            if r["atoms"] != "4096":
                continue
            (a,) = [
                x
                for x in ref
                if all(x[k] == r[k] for k in ("width", "atoms", "seed", "order"))
            ]
            self.assertTrue(
                math.isclose(float(a["response"]), float(r["H"]), rel_tol=1e-5)
            )

    def test_fourier_basis(self):
        try:
            import torch
            from torchcst._backends.torch.kernels.split_fourier import _wave, speed
        except ImportError:
            self.skipTest("requires PyTorch and pinned Split Fourier")
        for n in (8, 12, 32, 64):
            centers = torch.arange(n, dtype=torch.float64) * speed(n)
            p = torch.stack((centers, torch.zeros_like(centers)), dim=1)
            _wave(p[:1], n)
            for j, op in enumerate(probe.basis(n)):
                q = torch.zeros_like(p)
                q[:, j] = 1
                w, derivative = torch.func.jvp(lambda z, n=n: _wave(z, n), (p,), (q,))
                torch.testing.assert_close(
                    w, torch.eye(n, dtype=torch.float64), rtol=0, atol=1e-12
                )
                torch.testing.assert_close(op.double(), derivative.T, rtol=0, atol=1e-7)

    def test_atom_product(self):
        try:
            import torch
            from torchcst._backends.torch.kernels.split_fourier import _wave, speed
        except ImportError:
            self.skipTest("requires PyTorch and pinned Split Fourier")
        no, ni = 32, 16
        idx = torch.arange(32, dtype=torch.float64)
        a = (-1) ** idx * math.sqrt(1 / 3)
        z = torch.zeros_like(idx)
        point = torch.stack(
            (a, idx * speed(no), z, idx.remainder(ni) * speed(ni), z), dim=1
        ).requires_grad_()
        g = torch.sin(torch.arange(no * ni, dtype=torch.float64)).reshape(no, ni)

        def matrix(p):
            return (_wave(p[:, 1:3], no) * p[:, :1]).T @ _wave(p[:, 3:5], ni)

        (grad,) = torch.autograd.grad(matrix(point), point, g)
        diag = a[:, None].square().expand_as(grad).clone()
        diag[:, 0] = 1
        for k in (0.000125, 0.1):
            step = -grad / (grad.abs() + probe.EPS + k * diag)
            _, oracle = torch.func.jvp(matrix, (point,), (step,))
            actual, _, pullback = probe.direction(
                g.float(), probe.coordinates(point.detach().float(), no, ni), k
            )
            torch.testing.assert_close(pullback.double(), grad, rtol=1e-5, atol=2e-6)
            torch.testing.assert_close(actual.double(), oracle, rtol=2e-4, atol=2e-4)

    def test_energy(self):
        rows = report.table(theory.STUDY, "energy")
        self.assertEqual(len(rows), 324)
        self.assertEqual(
            len(
                {
                    tuple(r[k] for k in ("seed", "width", "mult", "block", "shuffle"))
                    for r in rows
                }
            ),
            len(rows),
        )
        for r in rows:
            m = int(r["mult"])
            self.assertAlmostEqual(
                float(r["H"]) ** 2,
                m * float(r["mean_self"]) + m * (m - 1) * float(r["mean_pair"]),
            )
            self.assertAlmostEqual(
                float(r["cross_share"]), float(r["cross"]) / float(r["energy"])
            )
            self.assertLess(float(r["reconstruction_error"]), 1e-5)

    def test_finite_rows(self):
        s = report.spec(theory.STUDY)
        self.assertEqual(s["plan"], gpu.schedule())
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for p, h in s.get(group, {}).items():
                self.assertEqual(fit.digest(width.REPO / p), h, p)
        rows = report.table(theory.STUDY, "finite")
        self.assertEqual(len(rows), 90)
        anchor = {}
        for x, r in zip(s["plan"], rows, strict=True):
            self.assertTrue(all(str(v) == r[k] for k, v in x.items()))
            k = (r["order"], r["width"])
            if not x["mult"]:
                anchor[k] = float(r["change"])
            self.assertAlmostEqual(float(r["ratio"]), float(r["change"]) / anchor[k])
        self.assertEqual(len(anchor), 18)
        self.assertEqual([z["n"] for z in finite.accuracy(rows)], [45, 27])
        with self.assertRaises(ValueError):
            list(finite.accuracy(rows[:-1]))

"""Tests for the fixed-input updates, trajectory diagnostics and archived rows."""

import hashlib
import json
import unittest

from scripts import split_ffn_dynamics as dyn
from scripts import split_ffn_endpoint as ep
from scripts import split_ffn_endpoint_report as report
from scripts import split_ffn_fast_endpoint as fast
from scripts import split_ffn_fast_endpoint_report as diagnostics
from scripts import split_ffn_matrix as fit
from scripts import split_ffn_matrix_report as audit
from scripts import split_width as width


class EndpointTest(unittest.TestCase):
    def test_origin_and_offsets(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        seed = fit.SEEDS[0]
        train = torch.arange(5000000, dtype=torch.int32)
        starts = torch.randint(
            len(train) - 64,
            (7680, 24),
            generator=torch.Generator().manual_seed(63000 + seed),
        )
        h = hashlib.sha256(starts.numpy().tobytes()).hexdigest()
        pairs = ep.pairs(train, 7680, seed, h)
        replay = list(
            dyn.batches(train, {"batch": 24, "seed": seed, "steps": 7680}, h, 8)
        )
        torch.testing.assert_close(replay[4][0][:, 0], starts[4])
        self.assertEqual(len(pairs), 3)
        ids = set()
        for pair in pairs:
            for _, x, y in pair:
                torch.testing.assert_close(x + 1, y)
                idx = set(x.flatten().tolist() + y.flatten().tolist())
                self.assertEqual(len(idx), 65 * 24)
                self.assertTrue(ids.isdisjoint(idx))
                ids.update(idx)
        with self.assertRaises(ValueError):
            ep.pairs(train, 7680, seed, "other")
        with self.assertRaises(ValueError):
            list(
                dyn.batches(
                    train, {"batch": 24, "seed": seed, "steps": 7680}, "other", 2
                )
            )

    def test_general_angle_metric(self):
        try:
            import torch
            from torchcst._backends.torch.kernels.split_fourier import _wave
        except ImportError:
            self.skipTest("requires PyTorch and Split Fourier")
        x = torch.tensor(
            [[0.71, 3.1, 0.13, 8.4, -0.22], [-0.64, -5.1, 0.6, 2.0, 0.45]],
            dtype=torch.float64,
        )

        def matrix(p):
            return (_wave(p[:, 1:3], 12) * p[:, :1]).T @ _wave(p[:, 3:5], 8)

        jac = torch.autograd.functional.jacobian(matrix, x)
        torch.testing.assert_close(
            dyn.diagonal(x, 12, 8), jac.square().sum((0, 1)), rtol=1e-9, atol=1e-10
        )
        full = jac.flatten(0, 1).flatten(1)
        gram = full.T @ full
        self.assertGreater(float((gram - torch.diag(gram.diag())).abs().max()), 1e-5)

    def test_interventions_restore(self):
        try:
            import torch
            from torch.nn import functional as F
        except ImportError:
            self.skipTest("requires PyTorch")
        model = torch.nn.Linear(4, 256, bias=False)
        p = model.weight
        x = torch.arange(24, dtype=torch.float32).reshape(-1, 4)
        y = torch.arange(6, dtype=torch.long)
        with torch.no_grad():
            p.copy_(torch.arange(p.numel()).reshape_as(p) / 1024)
            steady = p.clone()
            estimates = torch.stack((p, -p), dim=-1)
            actual = dyn.counterfactual(
                model, (x, y), {"w": p}, {"w": p * 0}, {"w": estimates}
            )
            self.assertTrue(torch.equal(p, steady))
            self.assertEqual(actual["next_ce"], actual["reconstructed"])
            self.assertAlmostEqual(
                actual["current"], float(F.cross_entropy(F.linear(x, -p), y))
            )
            self.assertNotEqual(actual["current"], actual["next_ce"])

    def test_step_ratios(self):
        sample = {
            "relative_W": 0.25,
            "step": 1,
            "loss": 4.1,
            "branch": 0.2,
            "after": 0.25,
            "change": 0.1,
            "next_ce": 3.9,
        }
        self.assertEqual(report.check_measurement(sample, False, True)["largest"], "")
        sample.update(dict.fromkeys(report.CST, 0.1))
        sample.update(
            current=3.9,
            reconstructed=3.9,
            diag_ratio=1.25,
            relative_diag=0.2,
            p_old_now=1,
        )
        self.assertEqual(report.check_measurement(sample, True, True), sample)
        for k, v in (
            ("relative_W", 0.7),
            ("p_old_now", 1.1),
            ("next_ce", float("nan")),
            ("centroid_stay", -1),
        ):
            with self.assertRaises(ValueError):
                report.check_measurement({**sample, k: v}, True, True)

    def test_retained_grid_archive(self):
        reg = width.REPO / width.REGISTRY / (fast.STUDY + ".json")
        if not reg.is_file():
            self.skipTest("paired parent fits still pending")
        s = diagnostics.registered()
        for group in ("source_hashes", "historical", "analysis_hashes"):
            for p, h in s[group].items():
                self.assertEqual(fit.digest(width.REPO / p), h, p)
        record = json.loads(reg.read_text())
        if record["status"] == "STOPPED":
            # ef26 was stopped before launch. A repeat has its own digests.
            self.assertEqual(s["job"], "ef26")
            self.assertNotIn("execution", record)
            self.assertEqual(len(s["plan"]), 45)
            for table in ("pairs", "trace", "summary"):
                name = f"{fast.STUDY}-{table}.csv"
                self.assertFalse((width.REPO / "docs" / name).exists())
            return
        endpoints = audit.table(fast.STUDY, "pairs")
        traces = audit.table(fast.STUDY, "trace")
        diagnostics.verify_tables(s, endpoints, traces)
        with self.assertRaises(ValueError):
            diagnostics.verify_tables(s, endpoints, [traces[1]] + traces[1:])
        with self.assertRaises(ValueError):
            diagnostics.verify_tables(s, endpoints[:-1], traces)
        summary = list(report.summarize(endpoints))
        self.assertEqual(len(summary), 30)
        self.assertEqual(
            [{k: str(v) for k, v in r.items()} for r in summary],
            audit.table(fast.STUDY, "summary"),
        )
        for r in summary:
            self.assertTrue(r["min_ratio"] <= r["relative_to_dense"] <= r["max_ratio"])
            if r["rule"] == "dense":
                self.assertEqual(r["relative_to_dense"], 1)

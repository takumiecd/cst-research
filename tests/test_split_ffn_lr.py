"""Verify the matched-penalty rate rule, directional derivative and trial contracts."""

import json
import math
import statistics as st
import unittest

from scripts import split_ffn_lr as fit
from scripts import split_ffn_lr_probe as cpu
from scripts import split_ffn_lr_report as report
from scripts import split_width as width
from scripts.split_ffn_count import sha


class ScalingTest(unittest.TestCase):
    def test_initial_amplitude_and_geometry(self):
        for expansion in (4, 1):
            reference = math.sqrt(expansion * 256 / (3 * 4096))
            for d in (256, 512, 1024):
                magnitude = math.sqrt(expansion * d / (3 * 4096))
                lr, k, penalty = fit.rates(d, "paired")
                eta = lr * k
                self.assertAlmostEqual(eta / magnitude, 0.001 / reference)
                self.assertAlmostEqual(
                    eta * penalty * magnitude**2, 0.001 * reference**2
                )
                for g in (0, 1e-9, 1e-4, 1, 10):
                    step = eta * g / (g + 1e-8 + eta * penalty)
                    self.assertLessEqual(step, eta)

    def test_exact_proposal(self):
        for d in (256, 512, 1024):
            lr, k, lam = fit.rates(d, "paired")
            self.assertAlmostEqual(lr * k, 0.001 * math.sqrt(d / 256))
            self.assertAlmostEqual(lr * k * lam, lr)
            self.assertEqual(fit.rates(d, "eta_only"), (lr, k, 1.0))
            for numerator, rms, diag in (
                (1.0, 0.0, 1),
                (-0.3, 0.0002, 0.3),
                (1e-6, 1e-6, 0.0),
            ):

                def proposal(eta, penalty, numerator=numerator, rms=rms, diag=diag):
                    return -eta * numerator / (rms + 1e-8 + eta * penalty * diag)

                self.assertAlmostEqual(proposal(lr * k, lam), k * proposal(lr, 1))
        with self.assertRaises(ValueError):
            fit.rates(512, "wrong")

    def test_directional_prediction(self):
        probes = report.table("probe")
        jac = report.table("jacobian")
        self.assertEqual(len(jac), len(cpu.SEEDS) * len(cpu.cases()))
        self.assertEqual(
            len(probes),
            len(cpu.SEEDS) * sum(len(list(cpu.rules(d))) for d, _ in cpu.cases()),
        )
        summaries = list(report.probe_summary(probes, jac))
        self.assertEqual(len(summaries), 8)
        keys = {
            (int(x["width"]), int(x["atoms"]), int(x["seed"]), x["rule"]): x
            for x in probes
        }
        for x in jac:
            d, a, s = map(int, (x["width"], x["atoms"], x["seed"]))
            self.assertIn((d, a), cpu.cases())
            self.assertIn(s, cpu.SEEDS)
            h = float(x["response"])
            self.assertAlmostEqual(h * math.sqrt(d / a), float(x["C"]))
            self.assertTrue(-1 <= float(x["cos"]) <= 1)
            for rule, rate, lam in cpu.rules(d):
                q = keys[d, a, s, rule]
                self.assertEqual(q["order"], x["order"])
                self.assertAlmostEqual(float(q["eta"]), rate)
                self.assertAlmostEqual(float(q["lambda"]), lam)
                self.assertAlmostEqual(
                    float(q["normalized"]),
                    float(q["change"]) / (rate * math.sqrt(a / d)),
                )
                if rule != "eta_only":
                    self.assertAlmostEqual(h * rate, float(x[rule]))
        for seed in cpu.SEEDS:
            g = [x for x in jac if x["atoms"] == "4096" and int(x["seed"]) == seed]
            slope = st.linear_regression(
                [math.log(float(x["width"])) for x in g],
                [math.log(float(x["response"])) for x in g],
            ).slope
            self.assertAlmostEqual(slope, -0.5, delta=0.04)
        with self.assertRaises(ValueError):
            list(report.probe_summary(probes + [probes[0]], jac))

    def test_registration(self):
        meta = json.loads(
            (width.REPO / width.REGISTRY / (fit.STUDY + ".json")).read_text()
        )
        spec = meta["protocol"]
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(spec["plan"], fit.schedule())
        for section in ("source_hashes", "analysis_hashes"):
            for p, digest in spec[section].items():
                self.assertEqual(sha(width.REPO / p), digest, p)
        self.assertNotIn(spec["seed"], cpu.SEEDS)
        self.assertEqual(spec["original"], width.protocol()["source_hashes"])

    def test_controls_and_fits(self):
        prior = report.prior()
        controls = report.table("controls")
        self.assertEqual(len(controls), 6)
        for x in controls:
            row = prior[int(x["width"]), x["arm"]]
            for key in ("result_sha256", "prefix", "tail", "order", "job"):
                self.assertEqual(x[key], row[key])
        rows = report.table("measures")
        self.assertEqual(len({r["checkpoint_sha256"] for r in rows}), 4)
        for row, case in zip(rows, fit.schedule(), strict=True):
            d = case["width"]
            self.assertEqual((int(row["width"]), row["rule"]), (d, case["rule"]))
            lr, k, penalty = fit.rates(d, row["rule"])
            self.assertEqual(
                [float(row[t]) for t in ("lr", "atom_lr", "penalty")],
                [lr, lr * k, penalty],
            )
            (initial,) = [
                float(x["initial"])
                for x in controls
                if x["arm"] == "ffn" and int(x["width"]) == d
            ]
            self.assertAlmostEqual(float(row["initial"]), initial, delta=1e-5)
        result = list(report.contrasts(rows))
        self.assertEqual(len(result), 6)
        for r in result:
            margin = 0.02 if r["reference"] == "dense" else 0.0
            self.assertEqual(
                r["pass"],
                max(r["prefix"], r["tail"]) < margin
                if margin == 0
                else max(r["prefix"], r["tail"]) <= margin,
            )
        with self.assertRaises(ValueError):
            list(report.contrasts([dict(rows[0], order="wrong"), *rows[1:]]))

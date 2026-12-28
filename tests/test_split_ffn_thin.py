"""Check parameter matching, controls and the closed comparison rule."""

import hashlib
import json
import unittest

from scripts import split_ffn_budget as budget
from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix_report as audit
from scripts import split_ffn_thin as thin
from scripts import split_ffn_thin_report as report
from scripts import split_width as width


class ThinTest(unittest.TestCase):
    def test_counts(self):
        rows = thin.schedule()
        self.assertEqual(len(rows), 36)
        self.assertEqual(
            hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            "47d01e67107f1a2e52263bf317c943dc75d14899d5623513fb058cf52aba68cb",
        )
        parent = audit.spec(fast.STUDY)
        self.assertEqual(parent["plan"], budget.schedule())
        self.assertEqual(
            {(x["width"], x["seed"], x["rule"]) for x in rows},
            {
                (x["width"], x["seed"], x["rule"])
                for x in budget.schedule()
                if x["mult"]
            },
        )
        for x in rows:
            d = x["width"]
            self.assertEqual(d * x["hidden"], 5 * x["atoms_matched"])
            self.assertLess(x["hidden"], 4 * d)
            self.assertEqual(
                12 * d * d + 590 * d + 6 * d * x["hidden"],
                audit.parameters(d, x["atoms_matched"] // d),
            )
        with self.assertRaises(ValueError):
            thin.setting(512, 846007, "dense")
        with self.assertRaises(ValueError):
            thin.setting(512, 123, "112D")

    def test_winner(self):
        for a, b, name in (
            (-1, -0.1, "cst"),
            (0.1, 1, "thin"),
            (1, -1, "mixed"),
            (0, -1, "mixed"),
        ):
            self.assertEqual(
                report.winner({"cst_minus_thin_prefix": a, "cst_minus_thin_tail": b}),
                name,
            )
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            report.winner(
                {"cst_minus_thin_prefix": float("nan"), "cst_minus_thin_tail": 0.1}
            )

    def test_builder(self):
        try:
            import torch

            from scripts import run_split as core
        except ImportError:
            self.skipTest("requires PyTorch and the study runtime")
        for k in ("4096", "112D"):
            x = thin.setting(256, 846007, k)
            cfg = thin.config(x, core.plan)
            m0, sites = core.build({**cfg, "expand": 4}, "cpu")
            m1, sites1 = thin.builder(core.build)(cfg, "cpu")
            self.assertEqual(sites, sites1)
            old = dict(m0.named_parameters())
            self.assertEqual(len(old), len(list(m1.parameters())))
            for n, p in m1.named_parameters():
                if ".up." in n or ".down." in n:
                    self.assertEqual(p.numel(), 5 * x["atoms_matched"])
                    self.assertTrue(p.requires_grad)
                    self.assertNotEqual(p.shape, old[n].shape)
                    path = n.removesuffix(".weight")
                    salt = int.from_bytes(
                        hashlib.sha256(path.encode()).digest()[:4], "little"
                    )
                    torch.manual_seed(x["seed"] + salt)
                    expected = torch.nn.Linear(p.shape[1], p.shape[0], bias=False)
                    self.assertTrue(torch.equal(p, expected.weight))
                else:
                    self.assertTrue(torch.equal(p, old[n]))
            self.assertEqual(
                m1(torch.zeros((2, 64), dtype=torch.long)).shape, (2, 64, 256)
            )

    def test_paired_controls(self):
        refs = audit.historical()

        def mock(item, i, job):
            d, seed = item["width"], item["seed"]
            m = item["mult"] if job == fast.JOB else item["atoms_matched"] // d
            ref = refs[d, seed]
            return {
                **item,
                "job": f"{job}-{i:03d}",
                "lr": float(ref["lr"]),
                "order": ref["order"],
                "ordinary": f"{d}-{seed}",
                "ffn": f"{job}-{i}",
                "checkpoint_sha256": f"{job}-{i}",
                "initial": 6.0,
                "atoms": m * d,
                "params": audit.parameters(d, m),
                **{
                    k: float(ref[k]) + (0.01 if job == thin.JOB else 0.0)
                    for k in audit.HISTORY
                },
            }

        parent = [mock(v, i, fast.JOB) for i, v in enumerate(budget.schedule())]
        rows = [mock(v, i, thin.JOB) for i, v in enumerate(thin.schedule())]
        diffs = list(report.comparisons(rows, parent))
        self.assertEqual(len(diffs), 36)
        self.assertEqual(len({x["cst"] for x in diffs}), 36)
        means = list(report.summary(diffs))
        self.assertEqual(len(means), 12)
        self.assertTrue(all(x["cst_seeds"] == 3 and x["thin_pass"] for x in means))
        directions = list(report.across_widths(means))
        self.assertEqual([x["winner"] for x in directions], ["cst"] * 4)
        means[0]["winner"] = "thin"
        self.assertEqual(next(report.across_widths(means))["winner"], "mixed")
        for data, control in (
            (rows[1:], parent),
            (rows, parent[:-1]),
            (rows, [dict(parent[0], job="fb26-000"), *parent[1:]]),
            (
                [
                    dict(rows[0], checkpoint_sha256=rows[1]["checkpoint_sha256"]),
                    *rows[1:],
                ],
                parent,
            ),
        ):
            with self.assertRaises(ValueError):
                list(report.comparisons(data, control))
        for key in (
            "job",
            "ordinary",
            "order",
            "params",
            "atoms_matched",
            "hidden",
            "lr",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(report.comparisons([{**rows[0], key: "0"}, *rows[1:]], parent))

    def test_archive(self):
        path = width.REPO / width.REGISTRY / f"{thin.STUDY}.json"
        if not path.exists():
            self.skipTest("waiting for the complete, verified fg26 panel")
        doc = json.loads(path.read_text())
        parent = audit.spec(fast.STUDY)
        pins = {key: parent[key] for key in ("runtime", "runner")}
        spec = thin.registered(**pins, audit=True)
        self.assertEqual(spec["plan"], thin.schedule())
        self.assertEqual(spec["kernel"], parent["kernel"])
        if (
            doc["status"] != "COMPLETED"
            and not (report.DOCS / f"{thin.STUDY}-measures.csv").exists()
        ):
            self.skipTest("registered with no complete measurements yet")
        means, directions = report.analyze(None, report.DOCS, **pins)
        self.assertEqual((len(means), len(directions)), (12, 4))

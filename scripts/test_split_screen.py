"""Optional model tests requiring the study's runtime and PyTorch."""

import unittest

import torch
from torch.nn import functional as F
from torchcst import CSTAdam

from scripts.run_split import plan
from scripts.split_models import build, selector


class Screen(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(plan("scale", "wiki")), 76)
        for task in ("wiki", "cifar"):
            cases = plan("confirm", task)
            self.assertEqual(len(cases), 3 * len(plan("pilot", task)))
            self.assertEqual(len({(c["seed"], c["arm"]) for c in cases}), len(cases))
        self.assertIsNotNone(selector(False))

    def test_pair(self):
        def case(arm):
            c = next(c for c in plan("smoke", "wiki") if c["arm"] == arm)
            return build(c, "cpu")[0]

        dense, qk, all_sites = map(case, ("dense", "qk", "all"))
        torch.testing.assert_close(
            dense.blocks[1].v.weight, qk.blocks[1].v.weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            qk.blocks[1].q.atoms.p, all_sites.blocks[1].q.atoms.p, rtol=0, atol=0
        )
        self.assertEqual(sum(p.numel() for p in all_sites.parameters()), 156160)

    def test_oracle(self):
        for task, arm in [("wiki", "all"), ("cifar", "body")]:
            cfg = next(c for c in plan("smoke", task) if c["arm"] == arm)
            cfg.update(width=16, mult=2, layers=1, heads=2)
            m, sites = build(cfg, "cpu")
            self.assertEqual(len(sites), 6)
            layer = m.blocks[0].up if task == "wiki" else m.stage2[0].a
            x = torch.randn(
                (3, 16) if task == "wiki" else (2, 16, 8, 8), requires_grad=True
            )
            y = layer(x)
            w = layer.dense_weight()
            ref = (
                F.linear(x, w)
                if task == "wiki"
                else F.conv2d(x, w, stride=2, padding=1)
            )
            torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-5)
            grads = [
                torch.autograd.grad(z.square().mean(), (x, layer.atoms.p))
                for z in (y, ref)
            ]
            torch.testing.assert_close(*grads, rtol=1e-4, atol=1e-5)
            opt = CSTAdam(m.parameters(), model=m)
            z = (
                torch.randint(256, (2, 64))
                if task == "wiki"
                else torch.randn(2, 3, 32, 32)
            )
            prev = layer.atoms.p.detach().clone()
            for _ in range(2):
                opt.zero_grad()
                m(z).square().mean().backward()
                opt.step()
            self.assertFalse(torch.equal(prev, layer.atoms.p))
            for p in m.parameters():
                self.assertEqual(int(opt.state[p]["step"]), 2)
                self.assertTrue(torch.isfinite(opt.state[p]["exp_avg_sq"]).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

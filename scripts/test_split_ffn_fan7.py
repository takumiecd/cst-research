"""Validate the two FFN allocations without a GPU or data files."""

import unittest

import torch
from torch.nn import functional as F
from torchcst._backends.torch.kernels.split_fourier import speed

from scripts import split_ffn_fan7 as runner
from scripts import split_ffn_init as init
from scripts import split_models


class AllocationContract(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)

    def test_common_parameters_and_grid(self):
        for seed in runner.count.SEEDS:
            cfg = runner.configuration({"seed": seed, "allocation": "fan7"})
            dense, _ = split_models.build(dict(cfg, arm="dense"), "cpu")
            refs = {m: split_models.build(dict(cfg, mult=m), "cpu")[0] for m in (7, 28)}
            for allocation in ("fan7", "equal"):
                cfg = runner.configuration({"seed": seed, "allocation": allocation})
                net, sites = runner.build(cfg, "cpu")
                self.assertEqual(6, len(sites))
                self.assertEqual(sum(p.numel() for p in net.parameters()), 1071872)
                for name, p in net.named_parameters():
                    if not name.endswith(".atoms.p"):
                        self.assertTrue(torch.equal(dense.get_parameter(name), p))
                for name, n in sites.items():
                    layer = net.get_submodule(name)
                    b = layer.out_features
                    p = layer.atoms.p.detach()
                    self.assertEqual(tuple(p.shape), (n, 5))
                    self.assertAlmostEqual(
                        float(p[:, 0].double().square().sum()) / b, 1 / 3, places=6
                    )
                    self.assertEqual(int(p[:, [2, 4]].count_nonzero()), 0)
                    idx = (p[:, 1] / speed(b)).round().long()
                    degrees = torch.bincount(idx, minlength=b)
                    self.assertEqual(len(degrees), b)
                    self.assertGreater(int(degrees.min()), 0)
                    self.assertLessEqual(int(degrees.max() - degrees.min()), 1)
                    if allocation == "fan7":
                        m = 28 if name.endswith(".up") else 7
                        self.assertTrue(
                            torch.equal(refs[m].get_submodule(name).atoms.p, p)
                        )
                        self.assertEqual(int(degrees.min()), 7)
                        self.assertEqual(int(degrees.max()), 7)

    def test_first_update(self):
        x = torch.randint(256, (2, 17), generator=torch.Generator().manual_seed(37))
        for row in list(runner.schedule())[:2]:
            cfg = runner.configuration(row)
            net, sites = runner.build(cfg, "cpu")
            opt = init.grouped_adam(
                net.parameters(),
                model=net,
                lr=0.001,
                factor=16,
                movement_penalty=1 / 64,
                transport_first=True,
                transport_second=False,
            )
            loss = F.cross_entropy(net(x[:, :-1]).reshape(-1, 256), x[:, 1:].flatten())
            loss.backward()
            expected = {}
            for name in sites:
                p = net.get_submodule(name).atoms.p
                d = p[:, 0:1].detach().square().expand_as(p).clone()
                d[:, 0] = 1
                g = p.grad.detach()
                expected[name] = p.detach() - 0.016 * g / (
                    g.abs() + 1e-8 + 0.016 / 64 * d
                )
            opt.step()
            for name, n in sites.items():
                p = net.get_submodule(name).atoms.p
                torch.testing.assert_close(
                    p.detach(), expected[name], atol=2e-6, rtol=2e-6
                )
                self.assertEqual(tuple(opt.state[p]["exp_avg_sq"].shape), (n, 5))

"""CPU checks of FFN count changes and the measurement replay."""

import unittest

import torch
from torch.nn import functional as F
from torchcst._backends.torch.kernels.split_fourier import speed

from scripts import split_ffn_count as study
from scripts import split_ffn_count_probe as probe
from scripts import split_ffn_init as ffn
from scripts.split_models import build


class CountContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.rows = list(study.schedule())

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_matching_controls_and_unique_grid(self):
        controls = {
            r["seed"]: build(study.configuration(r), "cpu")[0]
            for r in self.rows
            if r["setting"] == "dense"
        }
        for row in self.rows:
            if row["setting"] != "fixed":
                continue
            dense = controls[row["seed"]]
            cfg = study.configuration(row)
            n = row["mult"] * 256
            model, sites = build(cfg, "cpu")
            self.assertEqual(len(sites), 6)
            for name, p in model.named_parameters():
                if not name.endswith(".atoms.p"):
                    self.assertTrue(torch.equal(p, dense.get_parameter(name)))
            for name, size in sites.items():
                layer = model.get_submodule(name)
                p = layer.atoms.p.detach()
                self.assertEqual(size, n)
                self.assertEqual(tuple(p.shape), (n, 5))
                self.assertEqual(int(torch.count_nonzero(p[:, [2, 4]])), 0)
                r = (p[:, 1] / speed(layer.out_features)).round().long()
                c = (p[:, 3] / speed(layer.in_features)).round().long()
                cells = r * layer.in_features + c
                self.assertEqual(int(cells.unique().numel()), n)
                self.assertGreaterEqual(int(cells.min()), 0)
                self.assertLess(int(cells.max()), 256 * 1024)
                for idx, width in ((r, layer.out_features), (c, layer.in_features)):
                    degrees = torch.bincount(idx, minlength=width)
                    base, extra = divmod(n, width)
                    self.assertEqual(len(degrees), width)
                    self.assertEqual(int((degrees == base).sum()), width - extra)
                    self.assertEqual(int((degrees == base + 1).sum()), extra)
                self.assertAlmostEqual(
                    float(p[:, 0].double().square().sum()) / layer.out_features,
                    1 / 3,
                    places=6,
                )

    def test_56d_first_update(self):
        cfg = study.configuration(self.rows[4])
        net, sites = build(cfg, "cpu")
        opt = ffn.grouped_adam(
            net.parameters(),
            model=net,
            lr=cfg["lr"],
            factor=cfg["atom_scale"],
            movement_penalty=cfg["penalty"],
            transport_first=True,
            transport_second=False,
        )
        inputs = torch.randint(
            256, (2, 16), generator=torch.Generator().manual_seed(44)
        )
        loss = F.cross_entropy(
            net(inputs[:, :-1]).reshape(-1, 256), inputs[:, 1:].flatten()
        )
        loss.backward()
        eta = 0.016
        expected = {}
        for name in sites:
            p = net.get_submodule(name).atoms.p
            diag = p[:, 0:1].detach().square().expand_as(p).clone()
            diag[:, 0] = 1
            g = p.grad
            expected[name] = p.detach() - eta * g / (g.abs() + 1e-8 + eta / 64 * diag)
        opt.step()
        for name in sites:
            p = net.get_submodule(name).atoms.p
            self.assertEqual(int(opt.state[p]["step"]), 1)
            self.assertEqual(opt.state[p]["exp_avg_sq"].shape, p.shape)
            torch.testing.assert_close(p.detach(), expected[name], rtol=2e-6, atol=2e-6)

    def test_first_batches_and_order(self):
        cfg = study.configuration(self.rows[1])
        v = torch.arange(16777217, dtype=torch.uint8)
        batch, order = probe.training_batches(cfg, v)
        self.assertEqual(
            order, "8a845ff569faff4a2e6a625e9a94dda3d908e92b985a891edeb58ac7647c3c04"
        )
        for j in (0, 1):
            x, y = batch(j)
            self.assertEqual(x.shape, (24, 64))
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))


if __name__ == "__main__":
    unittest.main()

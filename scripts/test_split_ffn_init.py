"""Optional CPU tests of the initialization replay using torchcst."""

import unittest

import torch
from torch.nn import functional as F

from scripts import split_ffn_displacement as motion
from scripts import split_ffn_init as trial
from scripts.split_models import build


def config(method):
    return trial.config({"method": method, "seed": 846007, "factor": 1})


def inputs():
    return torch.randint(256, (4, 64), generator=torch.Generator().manual_seed(9))


def signals(model):
    values = []

    def record(module, args, result):
        values.append((trial.rms(args[0]), trial.rms(result)))

    hooks = [
        m.register_forward_hook(record)
        for n, m in model.named_modules()
        if n.endswith((".up", ".down"))
    ]
    try:
        model(inputs())
    finally:
        for handle in hooks:
            handle.remove()
    return values


class InitReplay(unittest.TestCase):
    @torch.no_grad()
    def test_exact_effective_displacement(self):
        model, _ = trial.construct(config("mix"))
        for name in ("blocks.0.up", "blocks.1.down"):
            layer = model.get_submodule(name).double()
            p = layer.atoms.p.detach().clone()
            q = p.clone()
            q[1024:, 0] *= 1.06
            q[1024:, 1:] += 0.025
            metrics = {r["part"]: r for r in motion.displacement(layer, p, q)}
            ref = layer.dense_weight()
            for key, weight in (
                ("total", q),
                ("geometry", torch.cat((p[:, :1], q[:, 1:]), dim=1)),
            ):
                layer.atoms.p.copy_(weight)
                observed = float((layer.dense_weight() - ref).norm() / ref.norm())
                self.assertGreater(observed, 0.0)
                self.assertEqual(metrics["4D"][key], 0.0)
                for part in ("3D", "7D"):
                    self.assertAlmostEqual(metrics[part][key], observed, places=11)

    @torch.no_grad()
    def test_unchanged_geometry_and_nominal_energy(self):
        reference, sites = trial.construct(config("stock"))
        for method in (
            "stock",
            "he",
            "xavier",
            "he_up",
            "he_down",
            "per_unit",
            "mix",
            "gelu_fan",
        ):
            with self.subTest(method=method):
                net, names = trial.construct(config(method))
                self.assertEqual(names, sites)
                for n in sites:
                    op = net.get_submodule(n)
                    old = reference.get_submodule(n).atoms.p
                    up = n.endswith(".up")
                    p = op.atoms.p
                    self.assertTrue(torch.equal(p[:, 1:], old[:, 1:]))
                    self.assertTrue(torch.equal(p[:, 0].sign(), old[:, 0].sign()))
                    weight = op.dense_weight()
                    no, ni = weight.shape
                    energy = no / 3
                    if method == "xavier":
                        energy = 2 * no * ni / (no + ni)
                    if method in ("he", "he_up" if up else "he_down"):
                        energy = 2 * no
                    if method == "gelu_fan":
                        a, b = trial.gelu_amplitudes()
                        energy = p.shape[0] * (a if up else b) ** 2
                    self.assertAlmostEqual(
                        float(weight.square().sum()) / energy, 1.0, places=5
                    )
                    if method == "per_unit" and up:
                        self.assertLess(
                            float((3 * weight.square().sum(1) - 1).abs().max()), 1e-4
                        )
                    if method == "mix":
                        torch.testing.assert_close(
                            p[:1024, 0], old[:1024, 0] * 1.25, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            p[1024:, 0], old[1024:, 0] * 0.5, rtol=0, atol=0
                        )

    @torch.no_grad()
    def test_materialization_and_rewiring(self):
        base, sites = trial.construct(config("stock"))
        dense, none = trial.construct(config("materialized"))
        self.assertFalse(none)
        torch.testing.assert_close(
            base(inputs()), dense(inputs()), rtol=1e-5, atol=1e-5
        )
        other, _ = trial.construct(config("unique_pairs"))
        for n in sites:
            first = base.get_submodule(n)
            second = other.get_submodule(n)
            if n.endswith(".down"):
                self.assertTrue(torch.equal(first.atoms.p, second.atoms.p))
                continue
            one, two = first.dense_weight(), second.dense_weight()
            a, b = one.abs() > 0.1, two.abs() > 0.1
            for axis in (0, 1):
                self.assertTrue(torch.equal(a.sum(axis), b.sum(axis)))
            self.assertEqual(torch.unique(b, dim=0).shape[0], 1024)
            self.assertLess(torch.unique(a, dim=0).shape[0], 1024)

    @torch.no_grad()
    def test_train_only_calibrations(self):
        ref, _ = build(dict(config("stock"), arm="dense", mult=0), "cpu")
        target = signals(ref)
        for name in ("train_rms", "gelu"):
            with self.assertRaises(ValueError):
                trial.construct(config(name), inputs()[:2])
            net, _ = trial.construct(config(name), inputs())
            current = signals(net)
            self.assertEqual(len(current), 6)
            for i in range(3):
                a = 2 * i
                self.assertAlmostEqual(
                    current[a + 1][1] / target[a + 1][1], 1.0, places=4
                )
                if name == "gelu":
                    self.assertAlmostEqual(
                        current[a + 1][0] / current[a][0], 1.0, places=4
                    )
                else:
                    self.assertAlmostEqual(current[a][1] / target[a][1], 1.0, places=4)

    def test_frozen_rows_and_learning_with_nonzero_gradients(self):
        for mode in ("stock_locked", "mix_locked", "mix"):
            m, sites = trial.construct(config(mode))
            initial = {n: m.get_submodule(n).atoms.p.detach().clone() for n in sites}
            opt = trial.grouped_adam(
                m.parameters(),
                model=m,
                lr=0.001,
                factor=1,
                movement_penalty=1.0,
                transport_first=True,
                transport_second=False,
            )
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(
                    m(inputs()).reshape(-1, 256), inputs().roll(-1, 1).flatten()
                )
                loss.backward()
                opt.step()
            for name, p in initial.items():
                q = m.get_submodule(name).atoms.p
                self.assertEqual(
                    torch.equal(p[:1024], q[:1024]), mode.endswith("_locked")
                )
                self.assertFalse(torch.equal(p[1024:], q[1024:]))
                self.assertEqual(int(opt.state[q]["step"]), 2)
                if mode.endswith("_locked"):
                    for key in ("exp_avg", "exp_avg_sq"):
                        self.assertEqual(
                            int(torch.count_nonzero(opt.state[q][key][:1024])), 0
                        )


if __name__ == "__main__":
    unittest.main()

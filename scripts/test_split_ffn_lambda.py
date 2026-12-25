"""Check the fixed-state formulas against complete CPU CSTAdam steps."""

import unittest

import torch

from scripts import split_ffn_init as ffn
from scripts import split_ffn_lambda as grid
from scripts import split_ffn_sensitivity as sensitivity


class PenaltyResponse(unittest.TestCase):
    def test_fixed_history_coefficients(self):
        """At identical moments, halve lambda, double eta, and change both."""
        cfg = ffn.config(next(grid.schedule()))

        def update(k, penalty):
            net, _ = ffn.construct(cfg)
            net.double()
            opt = ffn.grouped_adam(
                net.parameters(),
                model=net,
                lr=0.001,
                factor=k,
                movement_penalty=penalty,
                transport_first=True,
                transport_second=False,
            )
            p = net.get_submodule("blocks.0.up").atoms.p
            spread = torch.linspace(1.0e-5, 0.002, p.numel(), dtype=p.dtype).view_as(p)
            with torch.no_grad():
                p[:, 2] += 0.17
                p[:, 4] -= 0.37
            before = p.detach().clone()
            state = opt.state[p]
            state.update(
                step=torch.tensor(16.0),
                exp_avg=spread / 2,
                exp_avg_sq=spread.square() * (1 - 0.999**16),
            )
            p.grad = spread * 1.3
            s = sensitivity.profile(
                before,
                state["exp_avg_sq"],
                shape=(1024, 256),
                eta=0.001 * k,
                penalty=penalty,
                eps=1e-8,
                beta=0.999,
                step=16,
            )
            opt.step()
            self.assertEqual(int(state["step"]), 17)
            return p.detach() - before, s

        ref, share = update(1, 1.0)
        self.assertTrue(torch.all(ref != 0))
        for k, penalty, expected in (
            (1, 0.5, 1 / (1 - share / 2)),
            (2, 1.0, 2 / (1 + share)),
            (2, 0.5, torch.full_like(ref, 2.0)),
        ):
            with self.subTest(k=k, penalty=penalty):
                delta, _ = update(k, penalty)
                torch.testing.assert_close(delta / ref, expected, rtol=1e-6, atol=1e-7)

    def test_lambda_grid_in_optimizer(self):
        for schedule in (grid.schedule, grid.transfer_schedule):
            for row in schedule():
                cfg = ffn.config(row)
                self.assertEqual(cfg["penalty"], 1 / row["divisor"])
                self.assertEqual(cfg["lr"] * row["factor"], 0.001 * row["factor"])
                self.assertTrue(cfg["transport_first"])
                self.assertFalse(cfg["transport_second"])


if __name__ == "__main__":
    unittest.main()

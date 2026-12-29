"""CPU unit tests for the Modern All-CST LLM architecture, transfer law, and trainer."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from scripts import modern_cst_llm as llm
from scripts import split_ffn_transfer as transfer


class ModernCSTLLMFormulaTests(unittest.TestCase):
    def test_transfer_formula_matches_frozen_study(self) -> None:
        for d in (256, 512, 1024, 2048, 3072, 4096):
            for m in (28, 56, 112, 160):
                ref_eta, ref_pen = transfer.rates(d, m)
                eta, pen = llm.atom_hyperparams(d, m)
                self.assertAlmostEqual(eta, ref_eta, places=12)
                self.assertAlmostEqual(pen, ref_pen, places=12)

    def test_density_law_width_invariance_and_dense_limit(self) -> None:
        # 1. Under muP (base_lr = lr0 / D) and linear atoms A = m * D on (c_o*D x c_i*D),
        #    eta_CST is strictly invariant to width D and role-free!
        lr0 = 0.3072
        for c_o, c_i, m in ((1, 1, 28), (3, 1, 112), (4, 1, 112), (1, 4, 112)):
            etas = []
            for d in (512, 1024, 2048, 4096):
                no, ni, atoms = c_o * d, c_i * d, m * d
                a0 = math.sqrt(no / (3.0 * atoms))
                eta, lam, rho, eta_g = llm.density_layer_hyperparams(no, ni, atoms, a0, lr0 / d)
                self.assertAlmostEqual(eta, eta_g, places=14)
                self.assertAlmostEqual(eta * lam, llm.KAPPA_0 * math.sqrt(rho), places=14)
                etas.append(eta)
                # Riemannian P^{1/2}R symmetry (geom_gamma=1.0): eta_a = base_lr/(5*rho), eta_g = eta_a/|a|
                ea_r, lam_r, rho_r, eg_r = llm.density_layer_hyperparams(
                    no, ni, atoms, a0, lr0 / d, geom_gamma=1.0
                )
                self.assertAlmostEqual(ea_r * 5.0 * rho_r, lr0 / d, places=14)
                self.assertAlmostEqual(eg_r * a0, ea_r, places=14)
                self.assertAlmostEqual(ea_r * lam_r, llm.KAPPA_0 * math.sqrt(rho_r), places=14)
            for e in etas[1:]:
                self.assertAlmostEqual(e, etas[0], places=12)
        # 2. Full-dense limit rho -> 1, |a0| -> 0 recovers ordinary Dense base_lr.
        eta_dense_lim, _, rho_lim, _ = llm.density_layer_hyperparams(4096, 4096, 4096 * 4096, 1e-4, 3e-4)
        self.assertAlmostEqual(rho_lim, 1.0, places=12)
        self.assertAlmostEqual(eta_dense_lim, 3e-4, places=6)

    def test_ladder_presets_show_linear_vs_quadratic_scaling(self) -> None:
        summaries = {}
        for preset in ("pilot1024", "ladder2b", "ladder4b", "flagship8b"):
            cfg = llm.ModelConfig.from_preset(preset, arm="all")
            self.assertGreaterEqual(cfg.d_model, 512)
            self.assertEqual(cfg.d_model % 64, 0)
            self.assertEqual(cfg.d_ff % 64, 0)
            self.assertGreaterEqual(cfg.d_kv, 512)
            self.assertEqual(cfg.d_kv % 64, 0)
            summaries[preset] = llm.parameter_summary(cfg)

        # Backbone compression ratio grows monotonically with width D (O(D) vs O(D^2)).
        self.assertLess(
            summaries["pilot1024"]["backbone_compression_x"],
            summaries["ladder2b"]["backbone_compression_x"],
        )
        self.assertLess(
            summaries["ladder2b"]["backbone_compression_x"],
            summaries["ladder4b"]["backbone_compression_x"],
        )
        self.assertLess(
            summaries["ladder4b"]["backbone_compression_x"],
            summaries["flagship8b"]["backbone_compression_x"],
        )
        self.assertGreater(summaries["flagship8b"]["backbone_compression_x"], 20.0)
        cfg_dkv = llm.ModelConfig.from_preset("flagship8b", arm="all", kv_atom_rule="d_kv")
        self.assertGreater(llm.parameter_summary(cfg_dkv)["backbone_compression_x"], 23.0)


class ModernCSTLLMRuntimeTests(unittest.TestCase):
    def test_cpu_forward_backward_and_checkpoint_resume(self) -> None:
        try:
            import torch  # noqa: F401
            import torchcst  # noqa: F401
        except ImportError:
            self.skipTest("requires torch and torchcst")

        from scripts.train_modern_cst_llm import build_parser, run_training

        for arm in ("dense", "ffn", "all"):
            for mlp_type in ("swiglu", "gelu"):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / f"{arm}_{mlp_type}"
                    args = build_parser().parse_args(
                        [
                            "--preset",
                            "tiny_cpu",
                            "--arm",
                            arm,
                            "--mlp-type",
                            mlp_type,
                            "--activation-dtype",
                            "float32",
                            "--device",
                            "cpu",
                            "--synthetic",
                            "--seq-len",
                            "16",
                            "--micro-batch",
                            "2",
                            "--grad-accum",
                            "2",
                            "--max-steps",
                            "3",
                            "--warmup-steps",
                            "1",
                            "--eval-every",
                            "3",
                            "--eval-batches",
                            "2",
                            "--save-every",
                            "3",
                            "--out",
                            str(out),
                        ]
                    )
                    summary = run_training(args)
                    self.assertTrue(math.isfinite(summary["final_eval"]["val_ce"]))
                    self.assertEqual(summary["tokens_seen"], 3 * 2 * 16 * 2)
                    opt_meta = summary["optimizer"]
                    mlp_sites = 3 if mlp_type == "swiglu" else 2
                    if arm == "dense":
                        self.assertNotIn("cst_groups", opt_meta)
                    elif arm == "ffn":
                        self.assertEqual(opt_meta["cst_tensors"], 2 * mlp_sites)
                    else:
                        self.assertEqual(opt_meta["cst_tensors"], 2 * (mlp_sites + 4))
                    ckpt = out / "latest.pt"
                    self.assertTrue(ckpt.is_file())

                    if arm == "all" and mlp_type == "swiglu":
                        # Verify clean resume from checkpoint for 2 more steps.
                        args2 = build_parser().parse_args(
                            [
                                "--preset",
                                "tiny_cpu",
                                "--arm",
                                "all",
                                "--mlp-type",
                                "swiglu",
                                "--activation-dtype",
                                "float32",
                                "--device",
                                "cpu",
                                "--synthetic",
                                "--seq-len",
                                "16",
                                "--micro-batch",
                                "2",
                                "--grad-accum",
                                "2",
                                "--max-steps",
                                "5",
                                "--warmup-steps",
                                "1",
                                "--eval-every",
                                "5",
                                "--eval-batches",
                                "2",
                                "--resume",
                                str(ckpt),
                                "--out",
                                str(out),
                            ]
                        )
                        summary2 = run_training(args2)
                        self.assertEqual(summary2["tokens_seen"], 5 * 2 * 16 * 2)
                        self.assertTrue(math.isfinite(summary2["final_eval"]["val_ce"]))

    def test_orthonormal_completep_mup_lowrank_and_freeze_xi(self) -> None:
        try:
            import torch  # noqa: F401
            import torchcst  # noqa: F401
        except ImportError:
            self.skipTest("requires torch and torchcst")

        from scripts.modern_cst_llm import ModelConfig, ModernAllCSTLLM, parameter_summary
        from scripts.train_modern_cst_llm import build_parser, run_training

        # Exact backbone parameter parity between All-CST and LowRankLinear at pilot512
        c_all = ModelConfig.from_preset("pilot512", arm="all", num_layers=1)
        c_lr = ModelConfig.from_preset("pilot512", arm="lowrank", num_layers=1)
        m_all = ModernAllCSTLLM(c_all, device="cpu")
        m_lr = ModernAllCSTLLM(c_lr, device="cpu")
        self.assertEqual(
            parameter_summary(c_all, m_all)["actual_backbone"],
            parameter_summary(c_lr, m_lr)["actual_backbone"],
        )

        # CompleteP (alpha=1, FP32 residual) + muP boundary + native orthonormal_frame + resume
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ortho_cp1"
            common = [
                "--preset", "tiny_cpu", "--arm", "all", "--mlp-type", "swiglu",
                "--activation-dtype", "float32", "--device", "cpu", "--synthetic",
                "--seq-len", "16", "--micro-batch", "2", "--grad-accum", "1",
                "--lr", "1.8e-3", "--weight-decay", "0.1",
                "--residual-branch-scale", "--residual-branch-alpha", "1.0",
                "--residual-ref-layers", "2", "--fp32-residual", "--mup-base-width", "32",
                "--orthonormal-frame", "--penalty-scale", "0.0", "--cst-matched-wd",
                "--warmup-steps", "1", "--eval-batches", "2", "--out", str(out),
            ]
            s1 = run_training(build_parser().parse_args(common + ["--max-steps", "2", "--eval-every", "2", "--save-every", "2"]))
            self.assertTrue(math.isfinite(s1["final_eval"]["val_ce"]))
            self.assertEqual(s1["optimizer"]["mup_width_mult"], 2.0)
            self.assertAlmostEqual(s1["optimizer"]["hidden_lr"], 9.0e-4, places=12)
            self.assertAlmostEqual(s1["optimizer"]["boundary_lr"], 1.8e-3, places=12)
            for g in s1["optimizer"]["cst_groups"].values():
                self.assertTrue(g["orthonormal_frame"])
                self.assertEqual(g["movement_penalty"], 0.0)
                self.assertAlmostEqual(g["eta"] * g["amplitude_weight_decay"], 1.8e-4, places=12)

            s2 = run_training(build_parser().parse_args(common + ["--max-steps", "4", "--eval-every", "4", "--resume", str(out / "latest.pt")]))
            self.assertEqual(s2["tokens_seen"], 4 * 2 * 16)
            self.assertTrue(math.isfinite(s2["final_eval"]["val_ce"]))

            # Low-rank and freeze-xi CPU smoke
            out_lr = Path(tmp) / "lowrank"
            s_lr = run_training(build_parser().parse_args([
                "--preset", "tiny_cpu", "--arm", "lowrank", "--mlp-type", "swiglu",
                "--activation-dtype", "float32", "--device", "cpu", "--synthetic",
                "--seq-len", "16", "--micro-batch", "2", "--grad-accum", "1",
                "--max-steps", "2", "--warmup-steps", "1", "--eval-every", "2",
                "--eval-batches", "2", "--out", str(out_lr),
            ]))
            self.assertTrue(math.isfinite(s_lr["final_eval"]["val_ce"]))

            out_fz = Path(tmp) / "freeze_xi"
            s_fz = run_training(build_parser().parse_args(
                [a if a != str(out) else str(out_fz) for a in common]
                + ["--freeze-xi", "--max-steps", "2", "--eval-every", "2"]
            ))
            self.assertTrue(s_fz["freeze_xi"])
            self.assertTrue(math.isfinite(s_fz["final_eval"]["val_ce"]))


if __name__ == "__main__":
    unittest.main()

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

        from scripts.modern_cst_llm import (
            ModelConfig,
            ModernAllCSTLLM,
            parameter_summary,
        )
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

    def test_rmsnorm_parity_fp32_bf16_and_fallback(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")

        torch.manual_seed(17)
        for dtype, atol in ((torch.float32, 1e-6), (torch.bfloat16, 5e-2)):
            x_base = torch.randn(2, 12, 64, dtype=dtype)
            w_base = torch.randn(64, dtype=torch.float32)
            g_out = torch.randn_like(x_base)

            # Manual FP32 accumulation reference (with weight cast to x.dtype for exact BF16 match)
            x_ref = x_base.clone().requires_grad_(True)
            w_ref = w_base.clone().requires_grad_(True)
            xf = x_ref.float()
            w_eff = w_ref.to(dtype).float() if dtype == torch.bfloat16 else w_ref.float()
            y_ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_eff).to(dtype)
            y_ref.backward(g_out)

            norm = llm.RMSNorm(64, eps=1e-6)
            with torch.no_grad():
                norm.weight.copy_(w_base)
            x_mod = x_base.clone().requires_grad_(True)
            y_mod = norm(x_mod)
            y_mod.backward(g_out)

            self.assertEqual(y_mod.dtype, dtype)
            self.assertLessEqual((y_mod - y_ref).abs().max().item(), atol)
            self.assertLessEqual((x_mod.grad - x_ref.grad).abs().max().item(), atol)
            self.assertLessEqual((norm.weight.grad - w_ref.grad).abs().max().item(), atol)

        # Verify fallback path when F.rms_norm is disabled
        orig_flag = llm._HAS_F_RMS_NORM
        try:
            llm._HAS_F_RMS_NORM = False
            x = torch.randn(2, 8, 32, dtype=torch.float32)
            norm = llm.RMSNorm(32, eps=1e-6)
            y_fb = norm(x)
            llm._HAS_F_RMS_NORM = orig_flag
            y_native = norm(x)
            self.assertLessEqual((y_fb - y_native).abs().max().item(), 1e-6)
        finally:
            llm._HAS_F_RMS_NORM = orig_flag

    def test_apply_rope_bthd_vs_bhtd_parity(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")

        torch.manual_seed(23)
        rope = llm.RotaryEmbedding(head_dim=16, max_seq_len=32, theta=500000.0)
        cos, sin = rope(16)
        for dtype in (torch.float32, torch.bfloat16):
            x_bthd = torch.randn(2, 16, 4, 16, dtype=dtype)
            g = torch.randn(2, 4, 16, 16, dtype=dtype)

            x1 = x_bthd.clone().requires_grad_(True)
            y1 = llm.apply_rope(x1.transpose(1, 2), cos, sin, layout="bhtd")
            y1.backward(g)

            x2 = x_bthd.clone().requires_grad_(True)
            y2 = llm.apply_rope(x2, cos, sin, layout="bthd").transpose(1, 2)
            y2.backward(g)

            self.assertEqual(y1.shape, y2.shape)
            self.assertEqual(y1.dtype, y2.dtype)
            self.assertEqual((y1 - y2).abs().max().item(), 0.0)
            self.assertLessEqual((x1.grad - x2.grad).abs().max().item(), 1e-6 if dtype == torch.float32 else 1e-2)

    def test_sdpa_enable_gqa_parity(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("requires torch")

        torch.manual_seed(31)
        for num_heads, num_kv_heads in ((4, 4), (4, 2), (8, 2)):
            kv_repeat = num_heads // num_kv_heads
            q_base = torch.randn(2, 16, num_heads, 16).transpose(1, 2)
            k_base = torch.randn(2, 16, num_kv_heads, 16).transpose(1, 2)
            v_base = torch.randn(2, 16, num_kv_heads, 16).transpose(1, 2)
            g = torch.randn(2, num_heads, 16, 16)

            q1, k1, v1 = (
                q_base.clone().detach().requires_grad_(True),
                k_base.clone().detach().requires_grad_(True),
                v_base.clone().detach().requires_grad_(True),
            )
            k_rep = k1.repeat_interleave(kv_repeat, dim=1) if kv_repeat > 1 else k1
            v_rep = v1.repeat_interleave(kv_repeat, dim=1) if kv_repeat > 1 else v1
            y_ref = F.scaled_dot_product_attention(q1, k_rep, v_rep, is_causal=True)
            y_ref.backward(g)

            q2, k2, v2 = (
                q_base.clone().detach().requires_grad_(True),
                k_base.clone().detach().requires_grad_(True),
                v_base.clone().detach().requires_grad_(True),
            )
            y_gqa = llm._sdpa_causal(q2, k2, v2, kv_repeat)
            y_gqa.backward(g)

            self.assertLessEqual((y_gqa - y_ref).abs().max().item(), 1e-5)
            self.assertLessEqual((q2.grad - q1.grad).abs().max().item(), 1e-5)
            self.assertLessEqual((k2.grad - k1.grad).abs().max().item(), 1e-5)
            self.assertLessEqual((v2.grad - v1.grad).abs().max().item(), 1e-5)

    def test_chunked_ce_fwd_bwd_parity_and_no_pinned_logits(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
            import torchcst  # noqa: F401
        except ImportError:
            self.skipTest("requires torch and torchcst")

        torch.manual_seed(41)
        b, t, d, v = 2, 16, 64, 256
        for logit_scale in (1.0, 0.25):
            for chunk_size in (7, 16, 64):
                x0 = torch.randn(b, t, d, dtype=torch.float32)
                w0 = torch.randn(v, d, dtype=torch.float32) * 0.05
                targets = torch.randint(0, v, (b, t), dtype=torch.long)
                targets[0, 3] = -100  # test ignore_index handling

                x_ref = x0.clone().requires_grad_(True)
                w_ref = w0.clone().requires_grad_(True)
                logits_ref = F.linear(x_ref, w_ref) * logit_scale
                loss_ref = F.cross_entropy(logits_ref.view(-1, v), targets.view(-1), ignore_index=-100)
                loss_ref.backward()

                x_chk = x0.clone().requires_grad_(True)
                w_chk = w0.clone().requires_grad_(True)
                loss_chk = llm.chunked_linear_cross_entropy(
                    x_chk, w_chk, targets, logit_scale=logit_scale, chunk_size=chunk_size
                )
                loss_chk.backward()

                self.assertLessEqual((loss_chk - loss_ref).abs().item(), 1e-5)
                self.assertLessEqual((x_chk.grad - x_ref.grad).abs().max().item(), 1e-5)
                self.assertLessEqual((w_chk.grad - w_ref.grad).abs().max().item(), 1e-5)

        # All-ignored edge case: zero loss and zero finite gradients
        x_ign = torch.randn(2, 4, 16, requires_grad=True)
        w_ign = torch.randn(32, 16, requires_grad=True)
        t_ign = torch.full((2, 4), -100, dtype=torch.long)
        loss_ign = llm.chunked_linear_cross_entropy(x_ign, w_ign, t_ign, chunk_size=3)
        loss_ign.backward()
        self.assertEqual(loss_ign.item(), 0.0)
        self.assertEqual(x_ign.grad.abs().max().item(), 0.0)
        self.assertEqual(w_ign.grad.abs().max().item(), 0.0)

        # End-to-end ModernAllCSTLLM parity: chunked vs standard & default (None, loss) return
        cfg_std = llm.ModelConfig.from_preset(
            "tiny_cpu", arm="all", activation_dtype="float32", mup_base_width=32, chunked_ce_size=0
        )
        cfg_chk = llm.ModelConfig.from_preset(
            "tiny_cpu", arm="all", activation_dtype="float32", mup_base_width=32, chunked_ce_size=7
        )
        m_std = llm.ModernAllCSTLLM(cfg_std, device="cpu")
        m_chk = llm.ModernAllCSTLLM(cfg_chk, device="cpu")
        x_ids = torch.randint(0, 256, (2, 16))
        y_ids = torch.randint(0, 256, (2, 16))

        logits_none, loss_std = m_std(x_ids, y_ids)
        self.assertIsNone(logits_none)
        logits_none_c, loss_chk = m_chk(x_ids, y_ids)
        self.assertIsNone(logits_none_c)

        loss_std.backward()
        loss_chk.backward()
        self.assertLessEqual((loss_std - loss_chk).abs().item(), 1e-5)
        for (n1, p1), (_, p2) in zip(m_std.named_parameters(), m_chk.named_parameters(), strict=True):
            self.assertLessEqual(
                (p1.grad - p2.grad).abs().max().item(),
                1e-5,
                msg=f"grad mismatch on {n1}",
            )

        # Explicit return_logits=True still returns [B, T, V] logits
        logits_ret, loss_ret = m_std(x_ids, y_ids, return_logits=True)
        self.assertIsNotNone(logits_ret)
        self.assertEqual(tuple(logits_ret.shape), (2, 16, 256))
        self.assertLessEqual((loss_ret - loss_std).abs().item(), 1e-6)
        logits_inf, loss_none = m_std(x_ids)
        self.assertIsNotNone(logits_inf)
        self.assertIsNone(loss_none)

    def test_selective_sdpa_checkpoint_parity_and_zero_cst_recompute(self) -> None:
        try:
            import torch
            import torchcst
        except ImportError:
            self.skipTest("requires torch and torchcst")

        torch.manual_seed(53)
        x_ids = torch.randint(0, 256, (2, 16))
        y_ids = torch.randint(0, 256, (2, 16))

        for qk_norm in (True, False):
            cfg_base = llm.ModelConfig.from_preset(
                "tiny_cpu", arm="all", activation_dtype="float32", qk_norm=qk_norm, selective_sdpa_checkpoint=False
            )
            cfg_sel = llm.ModelConfig.from_preset(
                "tiny_cpu", arm="all", activation_dtype="float32", qk_norm=qk_norm, selective_sdpa_checkpoint=True
            )
            m_base = llm.ModernAllCSTLLM(cfg_base, device="cpu")
            m_sel = llm.ModernAllCSTLLM(cfg_sel, device="cpu")

            cst_calls_sel = 0

            def _count_cst(_mod, _inp, _out):
                nonlocal cst_calls_sel
                cst_calls_sel += 1

            handles = [
                mod.register_forward_hook(_count_cst)
                for mod in m_sel.modules()
                if isinstance(mod, torchcst.CSTLinear)
            ]
            n_cst_layers = len(handles)
            self.assertGreater(n_cst_layers, 0)
            try:
                _, l_base = m_base(x_ids, y_ids)
                l_base.backward()
                _, l_sel = m_sel(x_ids, y_ids)
                l_sel.backward()
            finally:
                for h in handles:
                    h.remove()

            # Selective SDPA checkpointing must execute every CSTLinear EXACTLY once (0 recompute)
            self.assertEqual(cst_calls_sel, n_cst_layers)
            self.assertLessEqual((l_base - l_sel).abs().item(), 1e-6)
            for (n1, p1), (_, p2) in zip(m_base.named_parameters(), m_sel.named_parameters(), strict=True):
                self.assertIsNotNone(p2.grad, msg=f"missing grad on {n1}")
                self.assertLessEqual(
                    (p1.grad - p2.grad).abs().max().item(),
                    1e-5,
                    msg=f"selective_sdpa_checkpoint grad mismatch on {n1}",
                )

    def test_single_cst_optimizer_consolidation_for_orthonormal_k0(self) -> None:
        try:
            import torch
            import torchcst
        except ImportError:
            self.skipTest("requires torch and torchcst")

        torch.manual_seed(61)
        x_ids = torch.randint(0, 256, (2, 16))
        y_ids = torch.randint(0, 256, (2, 16))

        for cst_matched_wd in (True, False):
            cfg = llm.ModelConfig.from_preset(
                "tiny_cpu", arm="all", activation_dtype="float32", mup_base_width=32
            )
            m_single = llm.ModernAllCSTLLM(cfg, device="cpu")
            opt_single, meta_single = llm.build_optimizers(
                m_single,
                base_lr=1.8e-3,
                weight_decay=0.1,
                lr_rule="density",
                orthonormal_frame=True,
                penalty_scale=0.0,
                cst_matched_wd=cst_matched_wd,
            )

            # Must consolidate all shape buckets into a SINGLE CSTAdamW / CSTAdam instance!
            cst_entries = [(n, o, lrs) for n, o, lrs in opt_single.entries if n.startswith("cst")]
            self.assertEqual(len(cst_entries), 1)
            self.assertTrue(meta_single["cst_consolidated"])
            self.assertEqual(meta_single["cst_optimizer_count"], 1)
            cst_name, cst_opt, cst_base_lrs = cst_entries[0]
            self.assertEqual(cst_name, "cst_all")
            expected_cls = torchcst.CSTAdamW if cst_matched_wd else torchcst.CSTAdam
            self.assertIsInstance(cst_opt, expected_cls)
            self.assertGreater(len(cst_opt.param_groups), 1)
            self.assertEqual(len(cst_opt.param_groups), len(meta_single["cst_groups"]))
            self.assertEqual(len(cst_base_lrs), len(cst_opt.param_groups))

            # Verify exact multi-step parity against separate per-group CST optimizers
            m_multi = llm.ModernAllCSTLLM(cfg, device="cpu")
            separate_entries = []
            # Build ordinary optimizer identically
            ord_opt = opt_single.entries[0][1]
            m_multi_by_name = dict(m_multi.named_parameters())
            m_single_id_to_name = {id(p): n for n, p in m_single.named_parameters()}
            ord_groups = [
                {
                    "params": [m_multi_by_name[m_single_id_to_name[id(p)]] for p in g["params"]],
                    "lr": g["lr"],
                    "weight_decay": g["weight_decay"],
                }
                for g in ord_opt.param_groups
            ]
            separate_entries.append(("ordinary", torch.optim.AdamW(ord_groups, betas=(0.9, 0.95)), [g["lr"] for g in ord_groups]))
            for g_idx, g in enumerate(cst_opt.param_groups):
                m_params = [m_multi_by_name[m_single_id_to_name[id(p)]] for p in g["params"]]
                if cst_matched_wd:
                    sub = torchcst.CSTAdamW(
                        [{"params": m_params, "lr": g["lr"], "weight_decay": 0.0, "amplitude_weight_decay": g["amplitude_weight_decay"]}],
                        model=m_multi,
                        lr=g["lr"],
                        betas=(0.9, 0.95),
                        amplitude_weight_decay=g["amplitude_weight_decay"],
                        movement_penalty=0.0,
                        transport_first=True,
                        transport_second=False,
                        orthonormal_frame=True,
                    )
                else:
                    sub = torchcst.CSTAdam(
                        [{"params": m_params, "lr": g["lr"], "weight_decay": 0.0}],
                        model=m_multi,
                        lr=g["lr"],
                        betas=(0.9, 0.95),
                        movement_penalty=0.0,
                        transport_first=True,
                        transport_second=False,
                        orthonormal_frame=True,
                    )
                separate_entries.append((f"cst_{g_idx}", sub, [g["lr"]]))
            opt_multi = llm.MultiOptimizer(separate_entries)

            for mult in (0.5, 1.0, 0.75):
                opt_single.set_lr_multiplier(mult)
                opt_multi.set_lr_multiplier(mult)
                opt_single.zero_grad(set_to_none=True)
                opt_multi.zero_grad(set_to_none=True)
                _, ls = m_single(x_ids, y_ids)
                _, lm = m_multi(x_ids, y_ids)
                ls.backward()
                lm.backward()
                opt_single.step()
                opt_multi.step()

            for (n1, p1), (_, p2) in zip(m_single.named_parameters(), m_multi.named_parameters(), strict=True):
                self.assertLessEqual(
                    (p1 - p2).abs().max().item(),
                    1e-6,
                    msg=f"consolidated CST optimizer parity mismatch on {n1}",
                )

            # Verify state_dict / load_state_dict round-trip
            sd = opt_single.state_dict()
            opt_single.load_state_dict(sd)

        # Non-zero penalty_scale keeps multi-optimizer fallback (different lambda per shape)
        cfg_p = llm.ModelConfig.from_preset("tiny_cpu", arm="all", activation_dtype="float32")
        m_p = llm.ModernAllCSTLLM(cfg_p, device="cpu")
        opt_p, meta_p = llm.build_optimizers(
            m_p, base_lr=3e-4, lr_rule="density", orthonormal_frame=False, penalty_scale=1.0
        )
        self.assertFalse(meta_p["cst_consolidated"])
        self.assertGreater(meta_p["cst_optimizer_count"], 1)
        self.assertGreater(len([n for n, _, _ in opt_p.entries if n.startswith("cst")]), 1)

    def test_dense_fp8_linear_and_4quad_bench_smoke(self) -> None:
        try:
            import json

            import torch
            import torch.nn.functional as F
            import torchcst  # noqa: F401
        except ImportError:
            self.skipTest("requires torch and torchcst")

        from scripts import bench_b300_4quad_and_profile as bench

        torch.manual_seed(71)
        for mode in ("per_tensor", "rowwise"):
            x0 = torch.randn(2, 16, 64, dtype=torch.float32)
            w0 = torch.randn(48, 64, dtype=torch.float32) * 0.1
            g = torch.randn(2, 16, 48, dtype=torch.float32)

            x_ref = x0.clone().requires_grad_(True)
            w_ref = w0.clone().requires_grad_(True)
            y_ref = F.linear(x_ref, w_ref)
            y_ref.backward(g)

            x_fp8 = x0.clone().requires_grad_(True)
            lin_fp8 = bench.DenseFP8Linear(torch.nn.Parameter(w0.clone()), mode=mode)
            y_fp8 = lin_fp8(x_fp8)
            y_fp8.backward(g)

            # FP8 E4M3 has 3 mantissa bits (~12.5% worst-case ULP, ~1-3% RMS rel err)
            rel_y = (y_fp8 - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8)
            rel_dx = (x_fp8.grad - x_ref.grad).norm().item() / max(x_ref.grad.norm().item(), 1e-8)
            rel_dw = (lin_fp8.weight.grad - w_ref.grad).norm().item() / max(w_ref.grad.norm().item(), 1e-8)
            self.assertLess(rel_y, 0.08, msg=f"FP8 {mode} fwd rel err too high: {rel_y}")
            self.assertLess(rel_dx, 0.08, msg=f"FP8 {mode} dx rel err too high: {rel_dx}")
            self.assertLess(rel_dw, 0.08, msg=f"FP8 {mode} dw rel err too high: {rel_dw}")

        # Full 4-quadrant + stage profiler JSON output smoke on tiny_cpu
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "bench_4quad.json"
            args = bench.build_parser().parse_args(
                [
                    "--presets", "tiny_cpu",
                    "--device", "cpu",
                    "--micro-batch", "2",
                    "--seq-len", "16",
                    "--grad-accum", "1",
                    "--dense-fp8-mode", "both",
                    "--selective-sdpa-checkpoint",
                    "--chunked-ce-size", "8",
                    "--warmup-steps", "1",
                    "--timed-steps", "1",
                    "--profile-steps", "1",
                    "--out", str(out_json),
                ]
            )
            payload = bench.run_benchmark(args)
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["results"]), 5)  # cst_bf16, cst_fp8, dense_bf16, dense_fp8 x2
            for row in loaded["results"]:
                self.assertEqual(row["status"], "ok")
                ms = row["stages"]["median_ms"]
                for key in (
                    "fwd_rmsnorm",
                    "fwd_qkv",
                    "fwd_rope_sdpa",
                    "fwd_o",
                    "fwd_mlp",
                    "fwd_lm_head_ce",
                    "backward",
                    "clip_grad_norm",
                    "opt_ordinary",
                ):
                    self.assertIn(key, ms)
                if row["arm"] == "all":
                    self.assertIn("opt_cst", ms)
                    self.assertTrue(row["optimizer"]["cst_consolidated"])
            self.assertEqual(len(payload["results"]), 5)

    def test_compile_ops_fullgraph_and_trainer_new_cli_flags(self) -> None:
        try:
            import torch
            import torchcst  # noqa: F401
        except ImportError:
            self.skipTest("requires torch and torchcst")

        from scripts.train_modern_cst_llm import build_parser, run_training

        # Verify pure-PyTorch sub-regions trace cleanly with fullgraph=True (zero graph breaks)
        saved_cache = dict(llm._COMPILED_OPS_CACHE)
        try:
            llm._COMPILED_OPS_CACHE.clear()
            for name, fn in (
                ("norm_cast", llm._norm_cast_impl),
                ("res_norm_cast", llm._res_norm_cast_impl),
                ("res_add", llm._res_add_impl),
                ("qknorm_rope", llm._qknorm_rope_impl),
                ("swiglu", llm._swiglu_impl),
                ("gelu", llm._gelu_impl),
            ):
                llm._COMPILED_OPS_CACHE[name] = torch.compile(
                    fn, backend="aot_eager", fullgraph=True
                )

            cfg_e = llm.ModelConfig.from_preset(
                "tiny_cpu",
                arm="all",
                activation_dtype="float32",
                fp32_residual=True,
                selective_sdpa_checkpoint=True,
                compile_ops=False,
            )
            cfg_c = llm.ModelConfig.from_preset(
                "tiny_cpu",
                arm="all",
                activation_dtype="float32",
                fp32_residual=True,
                selective_sdpa_checkpoint=True,
                compile_ops=True,
            )
            m_e = llm.ModernAllCSTLLM(cfg_e, device="cpu")
            m_c = llm.ModernAllCSTLLM(cfg_c, device="cpu")
            x = torch.randint(0, 256, (2, 16))
            y = torch.randint(0, 256, (2, 16))
            _, l_e = m_e(x, y)
            _, l_c = m_c(x, y)
            l_e.backward()
            l_c.backward()
            self.assertLessEqual((l_e - l_c).abs().item(), 1e-6)
            for (n1, p1), (_, p2) in zip(m_e.named_parameters(), m_c.named_parameters(), strict=True):
                self.assertLessEqual((p1.grad - p2.grad).abs().max().item(), 1e-5, msg=n1)
        finally:
            llm._COMPILED_OPS_CACHE.clear()
            llm._COMPILED_OPS_CACHE.update(saved_cache)

        # Verify train_modern_cst_llm.py CLI with --selective-sdpa-checkpoint and --chunked-ce-size
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cli_new_flags"
            args = build_parser().parse_args(
                [
                    "--preset", "tiny_cpu",
                    "--arm", "all",
                    "--activation-dtype", "float32",
                    "--device", "cpu",
                    "--synthetic",
                    "--seq-len", "16",
                    "--micro-batch", "2",
                    "--grad-accum", "2",
                    "--max-steps", "3",
                    "--warmup-steps", "1",
                    "--log-every", "2",
                    "--eval-every", "3",
                    "--eval-batches", "2",
                    "--orthonormal-frame",
                    "--penalty-scale", "0.0",
                    "--cst-matched-wd",
                    "--selective-sdpa-checkpoint",
                    "--chunked-ce-size", "8",
                    "--out", str(out),
                ]
            )
            summary = run_training(args)
            self.assertEqual(summary["effective_chunked_ce_size"], 8)
            self.assertTrue(summary["config"]["selective_sdpa_checkpoint"])
            self.assertTrue(summary["optimizer"]["cst_consolidated"])
            self.assertEqual(summary["optimizer"]["cst_optimizer_count"], 1)
            self.assertTrue(math.isfinite(summary["final_eval"]["val_ce"]))


if __name__ == "__main__":
    unittest.main()

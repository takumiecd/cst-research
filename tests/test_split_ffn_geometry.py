"""CPU-only checks of W8 bins, center units and synthetic checkpoint identity."""

import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_geometry as geo

try:
    import numpy as np
    import torch
    from torchcst import kernels
    from torchcst.optim._checkpoint import kernel_manifest
except ImportError:
    torch = None

HAS_SPLIT_FOURIER = torch is not None and hasattr(kernels, "split_fourier")


@unittest.skipIf(torch is None, "requires NumPy, torch, and pinned torchcst")
class Geometry(unittest.TestCase):
    def test_zero_amplitude_still_spills(self):
        for n, compact in ((64, False), (512, True)):
            p = np.zeros((65, 5), np.float32)
            stats = geo.occupancy(p, n, n * 4, compact)
            self.assertEqual(stats["max"], 65)
            self.assertEqual(stats["entries"], 390)
            self.assertEqual(stats["overflow_tiles"], 6)
            self.assertEqual(stats["overflow_entries"], 6)
            self.assertEqual(stats["serial_spilled_atoms"], 1)
            self.assertEqual(stats["serial_fp32_adds"], 1024)
        self.assertIsNone(geo.occupancy(p, 256, 1024, True))

    def test_oracle_wrap_and_partially_overflowing_tiles(self):
        for no, ni, compact in ((128, 32, False), (512, 2048, True)):
            p = np.zeros((201, 5), np.float32)
            mo, mi = (int(n * (0.375 if compact else 0.5)) for n in (no, ni))
            rng = np.random.default_rng(3141)
            for axis, n in ((1, no), (3, ni)):
                p[:, axis] = geo.speed(n) * (
                    rng.uniform(-8, 8, len(p)) + n * rng.integers(-2, 3, len(p))
                )
            counts = Counter()
            atoms = cells = entries = 0
            for point in p:
                a = math.floor(float(point[1]) * mo / (no * geo.speed(no))) - 3
                b = math.floor(float(point[3]) * mi / (ni * geo.speed(ni))) - 3
                tiles = Counter(
                    (((a + u) % mo) // 4, ((b + v) % mi) // 8)
                    for u in range(8)
                    for v in range(8)
                )
                spill = [area for key, area in tiles.items() if counts[key] >= 64]
                atoms += bool(spill)
                cells += sum(spill)
                entries += len(spill)
                counts.update(tiles.keys())
            stats = geo.occupancy(p, no, ni, compact)
            self.assertGreater(entries, 0)
            self.assertEqual(stats["max"], max(counts.values()))
            self.assertEqual(stats["entries"], sum(counts.values()))
            self.assertEqual(stats["overflow_entries"], entries)
            self.assertEqual(stats["serial_spilled_atoms"], atoms)
            self.assertEqual(stats["serial_fp32_adds"], cells * 16)

    @unittest.skipUnless(HAS_SPLIT_FOURIER, "predates the Split Fourier API")
    def test_saved_denominator_and_displacement(self):
        p = torch.tensor(
            [[2, 3 * geo.speed(128), math.pi / 4, -4 * geo.speed(32), 0]],
            dtype=torch.float64,
        )
        g = {"lr": 0.5, "eps": 0.125, "betas": (0.9, 0.5)}
        v = torch.full_like(p, 3.0)
        cfg = {"width": 32, "steps": 2, "penalty": 2.0}
        row = geo.describe(torch.zeros_like(p), p, v, g, cfg, geo.SITES[0])
        self.assertAlmostEqual(row["move_distance"]["50"], 5)
        self.assertAlmostEqual(row["amplitude_final"]["rms"], 2)
        diag = [1, 4 * (1 - 0.75 * 128**2 / (128**2 - 1)), 4, 4, 4]
        for role, d in zip(geo.ROLES, diag, strict=True):
            self.assertAlmostEqual(row["multiplier_" + role]["50"], 2.125 / (2.125 + d))
        self.assertTrue((geo.multiplier(p, v, g, 2, 0, 128, 32) == 1).all())

    @unittest.skipUnless(HAS_SPLIT_FOURIER, "predates the Split Fourier API")
    def test_full_read_only_checkpoint(self):
        from scripts import run_split as core

        registry = (
            geo.ef.width.REPO / geo.ef.width.REGISTRY / (geo.ef.fast.STUDY + ".json")
        )
        fit = next(
            r
            for r in json.loads(registry.read_bytes())["protocol"]["plan"]
            if r["width"] == 256 and r["rule"] == "4096"
        )
        cfg = geo.ef.fits.config(fit, core.plan)
        model, sites = core.build(cfg, "cpu")
        state = model.state_dict()
        params = dict(model.named_parameters())
        atoms = [n for n in params if n.endswith(geo.SUFFIX)]
        normal = [n for n in params if n not in atoms]
        names = normal + atoms
        values = {
            i: {
                "step": torch.tensor(7680.0),
                "exp_avg": torch.zeros_like(params[n]),
                "exp_avg_sq": torch.ones_like(params[n]),
            }
            for i, n in enumerate(names)
        }
        groups = [
            {
                "params": list(ids),
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0,
                "lr": lr,
            }
            for ids, lr in (
                (range(len(normal)), cfg["lr"]),
                (range(len(normal), len(names)), cfg["lr"] * cfg["atom_scale"]),
            )
        ]
        cst = {
            "version": 3,
            "optimizer_type": "torch.optim.adam.Adam",
            "vector_keys": ("exp_avg",),
            "state_adapter_type": "torchcst.optim.state.OptimizerStateAdapter",
            "state_specs": {
                "step": None,
                "exp_avg": 0,
                "exp_avg_sq": 0,
                "max_exp_avg_sq": 0,
            },
            "split_fourier": {
                "movement_penalty": cfg["penalty"],
                "transport_first": True,
                "transport_second": False,
            },
            "groups": [
                [(n, tuple(params[n].shape)) for n in ns] for ns in (normal, atoms)
            ],
            "sites": [],
        }
        record = dict(fit=fit, order="a" * 64, **geo.ef.initial_hashes(model))
        for site, n in zip(sites, atoms, strict=True):
            mod = model.get_submodule(site)
            state[site + ".atom_state.optimizer_state._extra_state"].update(
                contract=cst["optimizer_type"],
                field_specs=cst["state_specs"],
                fields=values[names.index(n)],
            )
            cst["sites"].append(
                (
                    n,
                    kernel_manifest(mod.kernel.declaration()),
                    tuple(range(len(params[n]))),
                )
            )
            state[n] = state[n].clone()
            state[n][:, 0] *= 2
        ck = {
            "model": state,
            "optimizer": {"state": values, "param_groups": groups, "cst": cst},
            "metadata": {
                "config": cfg,
                "source": geo.ef.SOURCE,
                "order": record["order"],
                "sites": sites,
                "data": {"train": geo.ef.TRAIN},
                "final": {"step": geo.ef.STEPS},
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError),
            patch.object(torch.optim, "Adam", side_effect=AssertionError),
        ):
            root = Path(tmp)
            path = root / "final.pt"
            torch.save(ck, path)
            record["checkpoint"] = geo.ef.fits.digest(path)
            for key, obj in (("result", ck["metadata"]), ("checked", record)):
                file = root / f"{key}.json"
                file.write_text(json.dumps(obj))
                record[key + "_sha256"] = geo.ef.fits.digest(file)
            rows = geo.observe(core, root, record)["projections"]
            self.assertEqual(len(rows), 6)
            self.assertTrue(
                all(
                    r["amplitude_initial"]["rms"] * 2 == r["amplitude_final"]["rms"]
                    for r in rows
                )
            )
            self.assertTrue(all(r["move_distance"]["maximum"] == 0 for r in rows))
            self.assertEqual(geo.ef.fits.digest(path), record["checkpoint"])
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                geo.observe(core, root, dict(record, ffn="x"))
            values[0]["exp_avg_sq"].fill_(-1.0)
            with self.assertRaisesRegex(ValueError, "Adam state"):
                geo.validate_state(model, cfg, ck)

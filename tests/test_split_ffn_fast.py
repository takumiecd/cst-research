"""CPU-only checks of the fast FFN plan, immutable staging, and strict audit."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import split_ffn_budget as budget
from scripts import split_ffn_fast as fast
from scripts import split_ffn_fast_report as comparison
from scripts import split_ffn_matrix as fits
from scripts import split_ffn_matrix_report as report
from scripts import split_width as width
from scripts.split_4096_report import read

RUNTIME = "a" * 64
RUNNER = "eb9368da29ca29336611e2e33f1130ba0d3e2a09594a78c1c367649d48bd3723"


class FastTest(unittest.TestCase):
    def test_staged_selector_is_the_only_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(
                fast.stage(root), width.protocol()["source_hashes"]["original"]
            )
            scripts = root / "scripts"
            self.assertEqual(
                (scripts / "run_split.py").read_bytes(),
                (width.REPO / "scripts/run_split.py").read_bytes(),
            )
            original = (width.REPO / "scripts/split_models.py").read_bytes()
            self.assertEqual(
                (scripts / "split_models.py").read_bytes(),
                original.replace(
                    b"SPLIT_FOURIER_CUDA_AUTO_FP32",
                    b"SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32",
                ),
            )
            files = [
                (f, fits.digest(scripts / f))
                for f in ("run_split.py", "split_models.py")
            ]
            self.assertEqual(
                hashlib.sha256(json.dumps(files).encode()).hexdigest(), RUNNER
            )

    def test_registration_and_required_hashes(self):
        original = report.spec(budget.STUDY)
        script = "scripts/split_ffn_fast.py"
        spec = dict(original, job=fast.JOB, runtime=RUNTIME, runner=RUNNER)
        spec["source_hashes"][script] = fits.digest(width.REPO / script)

        def check(**changes):
            doc = {"id": fast.STUDY, "protocol": {**spec, **changes}}
            with patch.object(Path, "read_text", return_value=json.dumps(doc)):
                return fast.registered(RUNTIME, RUNNER, audit=True)

        self.assertEqual(check(), budget.schedule())
        for change in (
            {"job": "fb26"},
            {"runner": RUNTIME},
            {"runtime": RUNNER},
            {"source_hashes": {script: RUNTIME}},
            {"plan": spec["plan"][1:]},
            {"historical": {script: RUNTIME}},
        ):
            with self.assertRaises(ValueError):
                check(**change)
        for args in (
            ["--index", "0", "--runner", RUNNER],
            ["--audit", "--runtime", RUNTIME],
        ):
            with (
                patch("sys.argv", ["fast", *args]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                fast.main()

    def test_source_binding_and_restore(self):
        original = width.stage
        row = budget.schedule()[1]

        def fit(item, data, dest, smoke):
            self.assertEqual(item, row)
            self.assertFalse(smoke)
            with tempfile.TemporaryDirectory() as tmp:
                source = width.stage(Path(tmp), True)
                self.assertEqual(source["runner"], RUNNER)
                self.assertEqual(source["torchcst"], RUNTIME)
            raise RuntimeError("stop")

        with (
            patch.object(fits, "run", fit),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            fast.run(row, Path("data"), Path("unused"), RUNTIME, RUNNER)
        self.assertIs(width.stage, original)

    def test_matched_audit_and_strict_controls(self):
        # Synthetic rows exercise the original pairing, compact controls and both
        # validation slices. They are not training evidence.
        plan = budget.schedule()
        ref = report.historical()
        controls = report.matched(report.table(fits.STUDY, "measures"))
        origin = width.protocol()

        def trial(runs, i, item, job):
            hashes = width.protocol()["source_hashes"]
            self.assertEqual((hashes["runtime"], hashes["explicit"]), (RUNTIME, RUNNER))
            d, s, m = (item[k] for k in ("width", "seed", "mult"))
            historic = ref[d, s]
            initial = (
                controls[d, s, "base"]["initial"] if d > 256 and m * d == 4096 else 6
            )
            return {
                **item,
                "job": f"{job}-{i:03d}",
                "atoms": m * d,
                "params": report.parameters(d, m),
                "lr": historic["lr"],
                "order": historic["order"],
                "ordinary": f"{d}-{s}",
                "ffn": f"{d}-{s}-{m}",
                "initial": initial,
                "ms": 2 if m else 1,
                "setup_s": 1.5,
                "allocated_mib": 80,
                "reserved_mib": 96,
                "checkpoint_sha256": f"{i:064x}",
                **{
                    k: float(historic[k]) + (0.03 if k == "tail" else 0.01)
                    for k in report.HISTORY
                },
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(report, "audit", trial),
            redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            fast.audit(root, root, plan, RUNTIME, RUNNER)
            rows = read(root / f"{fast.STUDY}-measures.csv")
            summary = list(comparison.summary(rows))
            self.assertEqual(len(summary), 12)
            self.assertTrue(all(c["median_cost"] == 2.0 for c in summary))
            self.assertTrue(all(c["vs_replay_tail"] == 0.0 for c in summary))
            prior = [dict(r, ms=10 * float(r["ms"])) for r in rows[:21]]
            values = list(comparison.compare_runtimes(rows, prior))
            self.assertEqual(len(values), 21)
            self.assertTrue(all(r["speedup"] == 10 for r in values))
            prior[0]["ffn"] = "wrong"
            with self.assertRaisesRegex(ValueError, "mismatched initialization"):
                list(comparison.compare_runtimes(rows, prior))
            gaps = read(root / f"{fast.STUDY}-gaps.csv")
            self.assertEqual(len(gaps), 36)
            self.assertEqual(len(read(root / f"{fast.STUDY}-thresholds.csv")), 8)
            self.assertTrue(all(x["pass"] == "0" for x in gaps))
            self.assertEqual(gaps[0]["reference"], ref[512, fits.SEEDS[0]]["job"])
            self.assertEqual(width.protocol(), origin)
            with (
                patch.object(
                    report, "audit", lambda *args: dict(trial(*args), order="bad")
                ),
                self.assertRaisesRegex(ValueError, "historical order"),
            ):
                fast.audit_rows(root, plan, fast.JOB, RUNTIME, RUNNER)
            with (
                patch.object(
                    report, "audit", lambda *args: dict(trial(*args), initial=0)
                ),
                self.assertRaisesRegex(ValueError, "compact reference"),
            ):
                fast.audit(root, root, plan, RUNTIME, RUNNER)
            (root / f"{fast.STUDY}-gaps.csv").write_text("bad\n")
            with self.assertRaisesRegex(ValueError, "stored gaps"):
                fast.audit(root, root, plan, RUNTIME, RUNNER)

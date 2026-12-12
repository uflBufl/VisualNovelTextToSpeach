import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from scripts.smoke_speech_runtime import ROOT, check_runtime, main
from tests.cuda_fixtures import FakeTorch


class RuntimeSmokeTest(unittest.TestCase):
    def test_uses_production_worker_probe_and_rejects_wrong_environment(self):
        runtime = ROOT / "backends/pocket-tts/.venv"
        with (
            patch("sys.prefix", str(runtime)),
            patch(
                "vntts.speech_worker.resolve_speech_runtime_paths",
                return_value=(runtime,),
            ),
            patch(
                "vntts.speech_worker.probe_speech_runtime", return_value={"modules": {}}
            ) as probe,
        ):
            self.assertEqual(
                check_runtime("pocket-tts")["worker_dependencies"], {"modules": {}}
            )
            probe.assert_called_once_with("pocket-tts", (runtime,))
        with patch("sys.prefix", str(ROOT)):
            with self.assertRaisesRegex(RuntimeError, "isolated"):
                check_runtime("pocket-tts")

    def test_cuda_candidates_exercise_production_refusal_without_model_loading(self):
        for backend in ("moss-tts-delay", "moss-soundeffect-v2"):
            torch = FakeTorch(available=False)
            tensor_operation = Mock(
                side_effect=AssertionError("The CUDA refusal must precede synthesis")
            )
            torch.bfloat16 = "bfloat16"
            torch.float32 = "float32"
            torch.manual_seed = tensor_operation
            torch.no_grad = tensor_operation
            torch.cuda.manual_seed_all = tensor_operation
            with (
                self.subTest(backend=backend),
                patch("sys.prefix", str(ROOT / "backends" / backend / ".venv")),
                patch("scripts.smoke_speech_runtime.version", return_value="0.1.0"),
                patch(
                    "vntts.speech_worker.resolve_speech_runtime_paths", return_value=()
                ),
                patch("vntts.speech_worker.probe_speech_runtime", return_value={}),
                patch.dict("sys.modules", {"torch": torch}),
                patch("scripts.smoke_speech_runtime._forbid_model_loading") as loading,
                patch(
                    "scripts.smoke_speech_runtime._check_sound_effect_text_encoder"
                ) as encoder,
            ):
                report = check_runtime(backend)
                self.assertIn("no_cuda", report)
                if backend == "moss-soundeffect-v2":
                    self.assertEqual(report["text_encoder_transformers"], "0.1.0")
                    encoder.assert_called_once()
                else:
                    encoder.assert_not_called()
                loading.assert_not_called()
                tensor_operation.assert_not_called()
                for torch in (
                    FakeTorch(),
                    FakeTorch(available=False, cuda_runtime=None),
                ):
                    with patch.dict("sys.modules", {"torch": torch}):
                        with self.assertRaises(RuntimeError):
                            check_runtime(backend)
                with (
                    patch("vntts.moss_delay_backend.MossTTSDelayVoiceRouterBackend"),
                    patch(
                        "vntts.authoring.sound_effect_benchmark.benchmark_sound_effects"
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "failed to refuse"):
                        check_runtime(backend)

    def test_cli_records_failures_and_forces_offline_mode(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ),
            patch("builtins.print"),
        ):
            output = Path(directory) / "report.json"
            for failure in (None, ImportError("missing dependency")):
                with patch(
                    "scripts.smoke_speech_runtime.check_runtime",
                    return_value={},
                    side_effect=failure,
                ):
                    code = main(["pocket-tts", "--output", str(output)])
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(code, 1 if failure else 0)
                self.assertEqual(report["status"], "failed" if failure else "passed")
                self.assertFalse(report["model_rendered"])
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                if failure:
                    self.assertEqual(report["error_type"], "ImportError")

    def test_windows_fish_checks_dlls_and_requires_explicit_hardware_opt_in(self):
        runtime = ROOT / "backends/fish-s2-pro/.venv"
        with (
            patch("sys.prefix", str(runtime)),
            patch("scripts.smoke_speech_runtime.is_windows_x64", return_value=True),
            patch("scripts.smoke_speech_runtime.version", return_value="0.32.5"),
            patch("vntts.fish_cuda.prepare_fish_cuda", return_value=False) as prepare,
            patch(
                "vntts.fish_cuda.fish_module_origins",
                return_value={"mlx.core": "mlx/core.pyd"},
            ) as origins,
            patch("vntts.speech_worker.probe_speech_runtime") as probe,
        ):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA CUDA driver"):
                check_runtime("fish-s2-pro")
            report = check_runtime("fish-s2-pro", allow_unavailable_cuda=True)
            self.assertIn("unavailable_cuda", report)
            origins.assert_called_once_with()
            self.assertIn("mlx.core", report["worker_dependencies"])
            self.assertEqual(report["package_version"], "0.32.5")
            probe.assert_not_called()
            for error in (ImportError("CUDA DLL is missing"), OSError("bad CUDA DLL")):
                with self.subTest(error=type(error).__name__):
                    prepare.side_effect = error
                    with self.assertRaises(type(error)):
                        check_runtime("fish-s2-pro", allow_unavailable_cuda=True)

    def test_windows_fish_with_driver_runs_production_import_gate(self):
        runtime = ROOT / "backends/fish-s2-pro/.venv"
        with (
            patch("sys.prefix", str(runtime)),
            patch("scripts.smoke_speech_runtime.is_windows_x64", return_value=True),
            patch("scripts.smoke_speech_runtime.version", return_value="0.32.5"),
            patch("vntts.fish_cuda.prepare_fish_cuda", return_value=True),
            patch("vntts.speech_worker.resolve_speech_runtime_paths", return_value=()),
            patch("vntts.speech_worker.probe_speech_runtime", return_value={}) as probe,
        ):
            report = check_runtime("fish-s2-pro", allow_unavailable_cuda=True)
            self.assertEqual(report["worker_dependencies"], {})
            self.assertNotIn("unavailable_cuda", report)
            probe.assert_called_once_with("fish-s2-pro", ())

    def test_cli_records_unavailable_cuda_as_incomplete(self):
        with (
            TemporaryDirectory() as directory,
            patch("builtins.print"),
            patch(
                "scripts.smoke_speech_runtime.check_runtime",
                return_value={"unavailable_cuda": "no driver"},
            ) as check,
        ):
            output = Path(directory) / "report.json"
            self.assertEqual(
                main(
                    ["fish-s2-pro", "--allow-unavailable-cuda", "--output", str(output)]
                ),
                0,
            )
            self.assertEqual(
                json.loads(output.read_text())["status"], "hardware-unavailable"
            )
            self.assertTrue(check.call_args.kwargs["allow_unavailable_cuda"])

    def test_metal_absence_requires_explicit_opt_in_and_does_not_hide_other_errors(
        self,
    ):
        from vntts.services.tts_engine import TTSConfigurationError

        for backend in ("moss-tts", "fish-s2-pro", "zonos3-mini"):
            with (
                self.subTest(backend=backend),
                patch("sys.prefix", str(ROOT / "backends" / backend / ".venv")),
                patch(
                    "scripts.smoke_speech_runtime.is_windows_x64", return_value=False
                ),
                patch(
                    "vntts.speech_worker.resolve_speech_runtime_paths", return_value=()
                ),
                patch("vntts.speech_worker.probe_speech_runtime") as probe,
            ):
                probe.side_effect = TTSConfigurationError(
                    "[metal::load_device] No Metal device available."
                )
                with self.assertRaises(TTSConfigurationError):
                    check_runtime(backend)
                self.assertIn(
                    "unavailable_metal",
                    check_runtime(backend, allow_unavailable_metal=True),
                )
                probe.side_effect = TTSConfigurationError("bad transformer import")
                with self.assertRaises(TTSConfigurationError):
                    check_runtime(backend, allow_unavailable_metal=True)
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ),
            patch("builtins.print"),
            patch(
                "scripts.smoke_speech_runtime.check_runtime",
                return_value={"unavailable_metal": "no GPU"},
            ),
        ):
            output = Path(directory) / "report.json"
            self.assertEqual(
                main(
                    ["moss-tts", "--allow-unavailable-metal", "--output", str(output)]
                ),
                0,
            )
            self.assertEqual(
                json.loads(output.read_text())["status"], "hardware-unavailable"
            )

    def test_ci_covers_all_runtime_projects_and_keeps_reports(self):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        )
        job = workflow["jobs"]["speech-runtime-smoke"]
        rows = job["strategy"]["matrix"]["include"]
        self.assertEqual(
            {row.get("project", row["backend"]) for row in rows},
            {path.parent.name for path in (ROOT / "backends").glob("*/pyproject.toml")},
        )
        self.assertEqual(
            {row["os"] for row in rows if row["backend"] == "pocket-tts"},
            {"macos-15", "windows-latest", "ubuntu-latest"},
        )
        self.assertEqual(
            {row["os"] for row in rows if row["backend"] == "zonos3-mini"},
            {"macos-15"},
        )
        self.assertEqual(
            {row["os"] for row in rows if row["backend"] == "fish-s2-pro"},
            {"macos-15", "windows-latest"},
        )
        setup_uv = next(
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("astral-sh/setup-uv")
        )
        self.assertEqual(
            setup_uv["with"]["python-version"], "${{ matrix.python || '3.14' }}"
        )
        mlx = next(row for row in rows if row.get("project") == "chatterbox-nano-mlx")
        self.assertEqual(
            (mlx["backend"], mlx["python"], mlx["os"]),
            ("chatterbox-nano", "3.12", "macos-15"),
        )
        self.assertNotIn(
            "python", next(row for row in rows if row["backend"] == "qwen-tts")
        )
        self.assertFalse(job["strategy"]["fail-fast"])
        self.assertGreater(job["timeout-minutes"], 0)
        install = next(
            step for step in job["steps"] if "uv sync" in step.get("run", "")
        )
        self.assertIn("--locked", install["run"])
        smoke = next(
            step
            for step in job["steps"]
            if "scripts.smoke_speech_runtime" in step.get("run", "")
        )
        self.assertGreater(smoke["timeout-minutes"], 0)
        self.assertEqual(smoke["env"]["HF_HUB_OFFLINE"], "1")
        upload = job["steps"][-1]
        self.assertEqual(upload["if"], "always()")
        self.assertEqual(upload["with"]["path"], "runtime-smoke.json")

    def test_apple_chatterbox_smoke_uses_the_python312_worker(self):
        runtime = ROOT / "backends/chatterbox-nano-mlx/.venv"
        with (
            patch("sys.prefix", str(runtime)),
            patch("vntts.runtime_platform.sys.platform", "darwin"),
            patch("vntts.runtime_platform.platform.machine", return_value="arm64"),
            patch(
                "vntts.chatterbox_mlx_worker.runtime_health",
                return_value={"device": "metal"},
            ) as health,
        ):
            self.assertEqual(
                check_runtime("chatterbox-nano")["worker_dependencies"],
                {"device": "metal"},
            )
            health.assert_called_once_with(runtime / "lib/python3.12/site-packages")

    def test_dependency_audit_cannot_skip_quality_checks_or_hide_failures(self):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        )
        quality = workflow["jobs"]["quality"]
        audit = workflow["jobs"]["dependency-audit"]
        self.assertNotIn("needs", quality)
        self.assertNotIn("continue-on-error", audit)
        audit_steps = [
            step
            for step in audit["steps"]
            if "scripts/dependency_audit.py" in step.get("run", "")
        ]
        self.assertEqual(len(audit_steps), 1)
        self.assertNotIn("continue-on-error", audit_steps[0])
        self.assertNotIn("if", audit_steps[0])
        self.assertFalse(
            any(
                "scripts/dependency_audit.py" in step.get("run", "")
                for step in quality["steps"]
            )
        )


if __name__ == "__main__":
    unittest.main()

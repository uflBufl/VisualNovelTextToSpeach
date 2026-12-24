import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from scripts import smoke_macos_speech_runtimes as macos
from scripts.smoke_speech_runtime import ROOT, check_runtime, main
from tests.cuda_fixtures import FakeTorch
from vntts.speech.runtime.platform import runtime_project_name


class RuntimeSmokeTest(unittest.TestCase):
    def test_uses_production_worker_probe_and_rejects_wrong_environment(self):
        runtime = ROOT / "backends/pocket-tts/.venv"
        with (
            patch("sys.prefix", str(runtime)),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=(runtime,),
            ),
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime",
                return_value={"modules": {}},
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
        # Import both subjects before patch.dict restores sys.modules between
        # cases. Otherwise it unloads NumPy's native modules after the first one.
        from vntts.authoring import sound_effect_benchmark
        from vntts.speech.backends.moss import delay_backend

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
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=(),
                ),
                patch(
                    "vntts.speech.worker.runtime.probe_speech_runtime", return_value={}
                ),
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
                    patch.object(delay_backend, "MossTTSDelayVoiceRouterBackend"),
                    patch.object(sound_effect_benchmark, "benchmark_sound_effects"),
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

    def test_metal_absence_requires_explicit_opt_in_and_does_not_hide_other_errors(
        self,
    ):
        from vntts.speech.errors import TTSConfigurationError

        for backend in ("moss-tts", "fish-s2-pro", "zonos3-mini"):
            with (
                self.subTest(backend=backend),
                patch("sys.prefix", str(ROOT / "backends" / backend / ".venv")),
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=(),
                ),
                patch("vntts.speech.worker.runtime.probe_speech_runtime") as probe,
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
        mac_job = workflow["jobs"]["macos-speech-runtime-smoke"]
        self.assertIn(
            "python -m scripts.smoke_macos_speech_runtimes",
            [step.get("run") for step in mac_job["steps"]],
        )
        self.assertEqual(mac_job["steps"][-1]["if"], "always()")
        self.assertEqual(
            mac_job["steps"][-1]["with"]["path"],
            "${{ runner.temp }}/runtime-smoke/*.json",
        )
        rows = list(job["strategy"]["matrix"]["include"])
        with patch(
            "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=True
        ):
            rows.extend(
                {
                    "backend": name,
                    "project": runtime_project_name(name),
                    "os": mac_job["runs-on"],
                }
                for name in macos.BACKENDS
            )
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
            {"macos-15"},
        )
        setup_uv = next(
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("astral-sh/setup-uv")
        )
        self.assertEqual(setup_uv["with"]["python-version"], "3.14")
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

    def test_macos_smokes_keep_isolated_versions_reports_and_failures(self):
        with (
            patch(
                "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=True
            ),
            patch("builtins.print"),
            patch.object(macos.subprocess, "run") as run,
        ):
            run.side_effect = [None, subprocess.CalledProcessError(1, "uv")] + [
                None
            ] * (2 * (len(macos.BACKENDS) - 1))
            self.assertEqual(macos.main(), 1)
        self.assertEqual(run.call_count, len(macos.BACKENDS) * 2)
        for index, name in enumerate(macos.BACKENDS):
            install, smoke = run.call_args_list[index * 2 : index * 2 + 2]
            mlx = name == "chatterbox-nano"
            project = "chatterbox-nano-mlx" if mlx else name
            environment = [
                "--project",
                f"backends/{project}",
                "--python",
                "3.12" if mlx else "3.14",
            ]
            self.assertEqual(
                install.args[0], ["uv", "sync", *environment, "--locked", "--no-dev"]
            )
            self.assertTrue(install.kwargs["check"])
            command = smoke.args[0]
            self.assertEqual(command[:6], ["uv", "run", *environment])
            self.assertIn("--no-sync", command)
            self.assertEqual(
                command[command.index("scripts.smoke_speech_runtime") + 1], name
            )
            self.assertEqual(
                Path(command[command.index("--output") + 1]).name, f"{name}.json"
            )
            self.assertEqual(
                "--allow-unavailable-metal" in command, name != "pocket-tts"
            )
            self.assertTrue(smoke.kwargs["check"])
            self.assertGreater(smoke.kwargs["timeout"], 0)
            self.assertEqual(smoke.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(smoke.kwargs["env"]["TRANSFORMERS_OFFLINE"], "1")

    def test_apple_chatterbox_smoke_uses_the_python312_worker(self):
        runtime = ROOT / "backends/chatterbox-nano-mlx/.venv"
        with (
            patch("sys.prefix", str(runtime)),
            patch("vntts.speech.runtime.platform.sys.platform", "darwin"),
            patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="arm64"
            ),
            patch(
                "vntts.speech.backends.chatterbox.mlx_worker.runtime_health",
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

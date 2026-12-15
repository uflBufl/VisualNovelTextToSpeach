import json
import os
import sys
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytesseract

from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts import runtime_paths
from vntts.package_self_test import (
    probe_bundled_capture_worker,
    probe_bundled_pocket_render,
    probe_bundled_pocket_runtime,
    required_modules,
    run_package_ocr_self_test,
    run_package_self_test,
)
from vntts.runtime_paths import (
    configure_bundled_dependencies,
    find_bundled_espeak,
    find_bundled_speech_runtime,
    get_bundle_root,
)
from vntts.speech.synthesis import SynthesisCompletion


class RuntimePathsTest(unittest.TestCase):
    def test_apple_chatterbox_uses_separate_recipe_and_preserves_legacy_venv(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.runtime_platform.sys.platform", "darwin"),
            patch("vntts.runtime_platform.platform.machine", return_value="arm64"),
            patch("vntts.runtime_paths.get_bundle_root", return_value=None),
        ):
            root = Path(directory).resolve()
            with patch.object(
                runtime_paths, "__file__", str(root / "vntts/runtime_paths.py")
            ):
                legacy = root / "backends/chatterbox-nano/.venv"
                legacy.mkdir(parents=True)
                project = root / "backends/chatterbox-nano-mlx"
                project.mkdir()
                for name in ("pyproject.toml", "uv.lock"):
                    (project / name).write_text("recipe")
                self.assertEqual(
                    runtime_paths.source_runtime_project("chatterbox-nano"), project
                )
                self.assertEqual(
                    runtime_paths.default_source_speech_runtime("chatterbox-nano"),
                    project / ".venv",
                )
                self.assertTrue(legacy.is_dir())
                (project / ".venv").mkdir()
                self.assertEqual(
                    runtime_paths.default_source_speech_runtime("chatterbox-nano"),
                    project / ".venv",
                )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_runtime_recipe_capture_refuses_fifo_without_creating_runtime_and_recovers(
        self,
    ):
        for role in ("pyproject.toml", "uv.lock"):
            with self.subTest(role=role), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                project = root / "project"
                project.mkdir()
                payloads = {
                    "pyproject.toml": b"project recipe",
                    "uv.lock": b"locked sources",
                }
                for name, payload in payloads.items():
                    (project / name).write_bytes(payload)
                selected = project / role
                selected.chmod(0o444)
                mode = selected.stat().st_mode
                original = runtime_paths.read_regular_bytes
                refused = []

                def capture(candidate):
                    if candidate != selected:
                        return original(candidate)
                    gate: RegularFileGate = {"path": selected, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original(candidate)
                    refused.append(caught.exception)
                    raise caught.exception

                with (
                    patch.object(
                        runtime_paths, "source_runtime_project", return_value=project
                    ),
                    patch(
                        "vntts.application_directories.get_local_data_directory",
                        return_value=root / "data",
                    ),
                ):
                    expected = runtime_paths.managed_runtime_location("pocket-tts")
                    with (
                        patch.object(runtime_paths, "read_regular_bytes", capture),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        runtime_paths.managed_runtime_location("pocket-tts")
                    self.assertEqual(len(refused), 1)
                    self.assertIs(caught.exception, refused[0])
                    self.assertFalse((root / "data").exists())
                    self.assertEqual(selected.stat().st_mode, mode)
                    self.assertEqual(
                        {path.name: path.read_bytes() for path in project.iterdir()},
                        payloads,
                    )
                    self.assertEqual(
                        runtime_paths.managed_runtime_location("pocket-tts"), expected
                    )
                    self.assertFalse((root / "data").exists())

    @staticmethod
    def _speech_runtime_report():
        return {"executable": "python", "modules": {}}

    @staticmethod
    def _speech_render_report():
        return {"samples": 42, "sample_rate": 24_000, "artifacts": []}

    def test_finds_allowlisted_speech_runtime_in_bundle(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            runtime = bundle_root / "speech-runtimes" / "pocket-tts"
            runtime.mkdir(parents=True)

            self.assertEqual(
                find_bundled_speech_runtime("pocket-tts", bundle_root),
                runtime.resolve(),
            )
            self.assertIsNone(
                find_bundled_speech_runtime("unknown-backend", bundle_root)
            )

    def test_bundled_dependency_lookup_rejects_paths_outside_bundle(self):
        with (
            TemporaryDirectory() as bundle_directory,
            TemporaryDirectory() as outside_directory,
        ):
            bundle_root = Path(bundle_directory)
            outside = Path(outside_directory)
            runtime = outside / "runtime"
            runtime.mkdir()
            runtime_link = bundle_root / "speech-runtimes/pocket-tts"
            runtime_link.parent.mkdir(parents=True)
            symlink_or_skip(runtime_link, runtime, target_is_directory=True)

            espeak = outside / "espeak-ng"
            espeak.write_bytes(b"executable")
            espeak_data = outside / "espeak-ng-data"
            espeak_data.mkdir()
            espeak_root = bundle_root / "espeak-ng"
            espeak_root.mkdir()
            symlink_or_skip(espeak_root / "espeak-ng", espeak)
            symlink_or_skip(
                espeak_root / "espeak-ng-data",
                espeak_data,
                target_is_directory=True,
            )

            tesseract = outside / "tesseract"
            tesseract.write_bytes(b"executable")
            tessdata = outside / "tessdata"
            tessdata.mkdir()
            (tessdata / "eng.traineddata").write_bytes(b"language")
            tesseract_root = bundle_root / "tesseract"
            tesseract_root.mkdir()
            symlink_or_skip(tesseract_root / "tesseract", tesseract)
            symlink_or_skip(
                tesseract_root / "tessdata", tessdata, target_is_directory=True
            )

            self.assertIsNone(find_bundled_speech_runtime("pocket-tts", bundle_root))
            self.assertIsNone(find_bundled_espeak(bundle_root))
            self.assertIsNone(configure_bundled_dependencies(bundle_root))

    def test_configures_tesseract_from_frozen_bundle(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            tesseract = bundle_root / "tesseract" / "tesseract.exe"
            language_data = bundle_root / "tesseract" / "tessdata" / "eng.traineddata"
            language_data.parent.mkdir(parents=True)
            tesseract.write_bytes(b"exe")
            language_data.write_bytes(b"language")

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", temporary_directory, create=True),
                patch.object(pytesseract.pytesseract, "tesseract_cmd", "tesseract"),
                patch.dict(os.environ, {}, clear=True),
            ):
                configured = configure_bundled_dependencies()

                self.assertEqual(get_bundle_root(), bundle_root.resolve())
                self.assertEqual(configured, tesseract.resolve())
                self.assertEqual(
                    pytesseract.pytesseract.tesseract_cmd,
                    str(tesseract.resolve()),
                )
                self.assertEqual(
                    os.environ["TESSDATA_PREFIX"],
                    str(language_data.parent.resolve()),
                )

    def test_relative_bundle_configuration_retains_absolute_dependency_paths(self):
        with TemporaryDirectory() as directory, chdir(directory):
            bundle = Path("package")
            executable = bundle / "espeak-ng" / "bin" / "espeak-ng"
            data = bundle / "espeak-ng" / "share" / "espeak-ng-data"
            tesseract = bundle / "tesseract" / "tesseract"
            tessdata = bundle / "tesseract" / "tessdata"
            executable.parent.mkdir(parents=True)
            data.mkdir(parents=True)
            tessdata.mkdir(parents=True)
            executable.write_bytes(b"exe")
            tesseract.write_bytes(b"exe")
            (tessdata / "eng.traineddata").write_bytes(b"language")

            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(
                    pytesseract.pytesseract, "tesseract_cmd", "system-tesseract"
                ),
            ):
                configured = configure_bundled_dependencies(bundle)
                self.assertEqual(configured, tesseract.absolute())
                self.assertEqual(
                    find_bundled_espeak(bundle),
                    (executable.absolute(), data.absolute()),
                )
                self.assertEqual(
                    pytesseract.pytesseract.tesseract_cmd, str(tesseract.absolute())
                )
                self.assertEqual(os.environ["PATH"], str(executable.parent.absolute()))
                self.assertEqual(os.environ["ESPEAK_DATA_PATH"], str(data.absolute()))
                self.assertEqual(
                    os.environ["TESSDATA_PREFIX"], str(tessdata.absolute())
                )

    def test_incomplete_bundle_does_not_override_system_tesseract(self):
        with TemporaryDirectory() as temporary_directory:
            with patch.object(
                pytesseract.pytesseract,
                "tesseract_cmd",
                "system-tesseract",
            ):
                configured = configure_bundled_dependencies(temporary_directory)

                self.assertIsNone(configured)
                self.assertEqual(
                    pytesseract.pytesseract.tesseract_cmd,
                    "system-tesseract",
                )

    def test_configures_macos_tesseract_from_frozen_bundle(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            tesseract = bundle_root / "tesseract" / "tesseract"
            language_data = bundle_root / "tesseract" / "tessdata" / "eng.traineddata"
            language_data.parent.mkdir(parents=True)
            tesseract.write_bytes(b"executable")
            language_data.write_bytes(b"language")

            with (
                patch.object(pytesseract.pytesseract, "tesseract_cmd", "tesseract"),
                patch.dict(os.environ, {}),
            ):
                configured = configure_bundled_dependencies(bundle_root)

                self.assertEqual(configured, tesseract)
                self.assertEqual(pytesseract.pytesseract.tesseract_cmd, str(tesseract))

    def test_macos_bundle_accepts_sibling_resources_and_rejects_external_data(self):
        with TemporaryDirectory() as directory:
            contents = Path(directory) / "Reader.app" / "Contents"
            frameworks = contents / "Frameworks"
            executable = frameworks / "tesseract" / "tesseract"
            executable.parent.mkdir(parents=True)
            executable.touch()
            data = contents / "Resources" / "tesseract" / "tessdata"
            data.mkdir(parents=True)
            (data / "eng.traineddata").touch()
            link = executable.parent / "tessdata"
            symlink_or_skip(link, data, target_is_directory=True)
            with (
                patch.object(sys, "platform", "darwin"),
                patch.dict(os.environ, {}),
                patch.object(pytesseract.pytesseract, "tesseract_cmd", "tesseract"),
            ):
                self.assertEqual(configure_bundled_dependencies(frameworks), executable)
                data.rename(Path(directory) / "external")
                symlink_or_skip(
                    data, Path(directory) / "external", target_is_directory=True
                )
                self.assertIsNone(configure_bundled_dependencies(frameworks))

    def test_configures_espeak_path_and_voice_data_from_frozen_bundle(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            espeak = bundle_root / "espeak-ng" / "bin" / "espeak-ng.exe"
            espeak_data = bundle_root / "espeak-ng" / "share" / "espeak-ng-data"
            espeak.parent.mkdir(parents=True)
            espeak_data.mkdir(parents=True)
            espeak.write_bytes(b"exe")

            with patch.dict(os.environ, {"PATH": "system-path"}, clear=True):
                configure_bundled_dependencies(bundle_root)

                self.assertEqual(
                    find_bundled_espeak(bundle_root),
                    (espeak, espeak_data),
                )
                self.assertEqual(
                    os.environ["PATH"].split(os.pathsep),
                    [str(espeak.parent), "system-path"],
                )
                self.assertEqual(os.environ["ESPEAK_DATA_PATH"], str(espeak_data))

    def test_frozen_package_self_test_requires_bundled_espeak(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            tesseract = bundle_root / "tesseract" / "tesseract.exe"
            language_data = bundle_root / "tesseract" / "tessdata" / "eng.traineddata"
            language_data.parent.mkdir(parents=True)
            tesseract.write_bytes(b"exe")
            language_data.write_bytes(b"language")
            report_path = bundle_root / "report.json"

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", temporary_directory, create=True),
                patch.object(
                    pytesseract.pytesseract,
                    "tesseract_cmd",
                    "tesseract",
                ),
                patch.dict(os.environ, {}, clear=True),
            ):
                successful, _ = run_package_self_test(
                    report_path,
                    capture_worker_probe=Mock(return_value="bundled capture worker"),
                    import_module=Mock(),
                    tesseract_probe=Mock(return_value="5.5.0"),
                    speech_runtime_probe=Mock(
                        return_value=self._speech_runtime_report()
                    ),
                    speech_render_probe=Mock(return_value=self._speech_render_report()),
                )

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(successful)
            self.assertIn(
                "Bundled eSpeak-NG",
                [
                    check["name"]
                    for check in report["checks"]
                    if check["status"] == "error"
                ],
            )

    def test_finds_macos_espeak_and_voice_data(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            espeak = bundle_root / "espeak-ng" / "espeak-ng"
            espeak_data = bundle_root / "espeak-ng" / "espeak-ng-data"
            espeak.parent.mkdir(parents=True)
            espeak_data.mkdir(parents=True)
            espeak.write_bytes(b"executable")

            self.assertEqual(
                find_bundled_espeak(bundle_root),
                (espeak, espeak_data),
            )

    def test_frozen_package_self_test_executes_bundled_espeak_probe(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            tesseract = bundle_root / "tesseract" / "tesseract.exe"
            language_data = bundle_root / "tesseract" / "tessdata" / "eng.traineddata"
            espeak = bundle_root / "espeak-ng" / "espeak-ng.exe"
            espeak_data = bundle_root / "espeak-ng" / "espeak-ng-data"
            language_data.parent.mkdir(parents=True)
            espeak_data.mkdir(parents=True)
            tesseract.write_bytes(b"exe")
            language_data.write_bytes(b"language")
            espeak.write_bytes(b"exe")
            report_path = bundle_root / "report.json"
            espeak_probe = Mock(return_value="eSpeak NG 1.52.0")

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", temporary_directory, create=True),
                patch.object(
                    pytesseract.pytesseract,
                    "tesseract_cmd",
                    "tesseract",
                ),
                patch.dict(os.environ, {}, clear=True),
            ):
                successful, _ = run_package_self_test(
                    report_path,
                    capture_worker_probe=Mock(return_value="bundled capture worker"),
                    import_module=Mock(),
                    tesseract_probe=Mock(return_value="5.5.0"),
                    espeak_probe=espeak_probe,
                    game_decoder_probe=Mock(return_value="bundled vgmstream"),
                    speech_runtime_probe=Mock(
                        return_value=self._speech_runtime_report()
                    ),
                    speech_render_probe=Mock(return_value=self._speech_render_report()),
                )

            self.assertTrue(successful)
            espeak_probe.assert_called_once_with(espeak.resolve())

    def test_pocket_runtime_probe_rejects_module_outside_bundle(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory).resolve()
            runtime = bundle_root / "speech-runtimes/pocket-tts"
            interpreter = runtime / "bin/python"
            site = runtime / "lib/python3.14/site-packages"
            site.mkdir(parents=True)
            interpreter.parent.mkdir(parents=True)
            interpreter.write_bytes(b"python")
            report = {
                "executable": str(interpreter),
                "prefix": str(runtime),
                "base_prefix": str(bundle_root / "speech-runtimes/_python"),
                "modules": {
                    name: str(site / name / "__init__.py")
                    for name in (
                        "durable_file",
                        "numpy",
                        "platformdirs",
                        "pocket_tts",
                        "safetensors",
                        "scipy",
                        "torch",
                        "tokenizers",
                        "vntts",
                        "vntts_artifacts",
                    )
                },
            }
            for origin in ("/developer/.venv/torch/__init__.py", None, "", 42):
                with self.subTest(origin=origin):
                    report["modules"]["torch"] = origin
                    runner = Mock(return_value=Mock(stdout=json.dumps(report)))
                    with (
                        patch(
                            "vntts.package_self_test.resolve_speech_runtime_paths",
                            return_value=(runtime, interpreter, site),
                        ),
                        self.assertRaisesRegex(RuntimeError, "module:torch"),
                    ):
                        probe_bundled_pocket_runtime(bundle_root, runner)
                    self.assertIn("-B", runner.call_args.args[0])

    def test_pocket_render_probe_records_only_pinned_public_assets(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            class FakeBackend:
                def __init__(self, *_args, **_options):
                    self.health = {"backend": "pocket-tts"}
                    cache = Path(os.environ["HF_HOME"]) / "hub"
                    if (
                        Path(os.environ["XDG_CACHE_HOME"]) / "huggingface"
                        != cache.parent
                    ):
                        raise AssertionError("Standard Pocket cache is not isolated")
                    files = (
                        (
                            "a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
                            "languages/english/model.safetensors",
                            b"model",
                        ),
                        (
                            "00eac05ed3d16bdc3f6b5d598874019c34a89214",
                            "languages/english/tokenizer.json",
                            b"tokenizer",
                        ),
                        (
                            "a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
                            "languages/english/embeddings/alba.safetensors",
                            b"voice",
                        ),
                    )
                    for revision, relative, content in files:
                        path = (
                            cache
                            / "models--kyutai--pocket-tts-without-voice-cloning"
                            / "snapshots"
                            / revision
                            / relative
                        )
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(content)

                def render(self, _request):
                    result = SimpleNamespace(
                        pcm=SimpleNamespace(size=42),
                        sample_rate=24_000,
                        completion=SynthesisCompletion.COMPLETE,
                    )
                    return SimpleNamespace(collect=lambda: result)

                def shutdown(self):
                    return None

            report = probe_bundled_pocket_render(
                root / "bundle",
                backend_factory=FakeBackend,
                temporary_directory_factory=lambda **_options: TemporaryDirectory(
                    dir=root
                ),
            )

        self.assertEqual(report["samples"], 42)
        self.assertEqual(
            {item["role"] for item in report["artifacts"]},
            {"model", "tokenizer", "voice"},
        )
        self.assertTrue(all(item["sha256"] for item in report["artifacts"]))

    def test_package_render_keeps_primary_during_backend_and_cache_cleanup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary = RuntimeError("packaged render failed")
            backend = Mock()
            backend.render.side_effect = primary
            backend.shutdown.side_effect = KeyboardInterrupt("backend cleanup failed")
            original_cleanup = TemporaryDirectory.cleanup

            def remove_then_fail(temporary):
                original_cleanup(temporary)
                if Path(temporary.name).name.startswith("package-self-test-"):
                    raise OSError("cache cleanup failed")

            with (
                patch(
                    "vntts.package_self_test.get_local_data_directory",
                    return_value=root,
                ),
                patch.object(TemporaryDirectory, "cleanup", new=remove_then_fail),
                self.assertRaises(RuntimeError) as caught,
            ):
                probe_bundled_pocket_render(
                    root / "bundle", backend_factory=Mock(return_value=backend)
                )
            self.assertIs(caught.exception, primary)
            backend.shutdown.assert_called_once_with()
            self.assertEqual(
                primary.__notes__,
                [
                    "Package render backend cleanup failed: backend cleanup failed",
                    "Temporary directory cleanup failed: cache cleanup failed",
                ],
            )
            self.assertEqual(list(root.iterdir()), [])

    def test_invalid_probe_details_do_not_abort_package_report(self):
        for failed_check in (
            "Bundled Pocket TTS runtime",
            "Bundled Pocket TTS clean-cache render",
        ):
            with self.subTest(check=failed_check), TemporaryDirectory() as directory:
                root = Path(directory)
                report_path = root / "report.json"
                with (
                    patch.object(sys, "frozen", True, create=True),
                    patch(
                        "vntts.package_self_test.configure_bundled_dependencies",
                        return_value=root / "tesseract",
                    ),
                    patch(
                        "vntts.package_self_test.find_bundled_espeak",
                        return_value=(root / "espeak", root / "voices"),
                    ),
                ):
                    result = run_package_self_test(
                        report_path,
                        capture_worker_probe=Mock(
                            return_value="bundled capture worker"
                        ),
                        import_module=Mock(),
                        tesseract_probe=Mock(return_value="5.5.0"),
                        espeak_probe=Mock(return_value="1.52.0"),
                        game_decoder_probe=Mock(return_value="available"),
                        speech_runtime_probe=Mock(
                            return_value=(
                                {}
                                if failed_check == "Bundled Pocket TTS runtime"
                                else self._speech_runtime_report()
                            )
                        ),
                        speech_render_probe=Mock(
                            return_value=(
                                {}
                                if failed_check
                                == "Bundled Pocket TTS clean-cache render"
                                else self._speech_render_report()
                            )
                        ),
                    )
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertFalse(result.successful)
                self.assertFalse(report["success"])
                failed = [
                    check for check in report["checks"] if check["status"] == "error"
                ]
                self.assertEqual([check["name"] for check in failed], [failed_check])
                self.assertNotIn("details", failed[0])
                self.assertTrue(failed[0]["message"])
                self.assertEqual(
                    report["checks"][-1]["name"],
                    "Bundled Pocket TTS clean-cache render",
                )

    def test_failed_probes_preserve_all_errors_in_package_report(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "report.json"
            failed_probe = Mock(side_effect=RuntimeError("probe failed"))
            with (
                patch.object(sys, "frozen", True, create=True),
                patch(
                    "vntts.package_self_test.configure_bundled_dependencies",
                    return_value=root / "tesseract",
                ),
                patch(
                    "vntts.package_self_test.find_bundled_espeak",
                    return_value=(root / "espeak", root / "voices"),
                ),
            ):
                result = run_package_self_test(
                    report_path,
                    capture_worker_probe=failed_probe,
                    import_module=failed_probe,
                    tesseract_probe=failed_probe,
                    espeak_probe=failed_probe,
                    game_decoder_probe=failed_probe,
                    speech_runtime_probe=failed_probe,
                    speech_render_probe=failed_probe,
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertFalse(result.successful)
        errors = [check for check in report["checks"] if check["status"] == "error"]
        self.assertEqual(
            {check["name"] for check in errors},
            {f"Import {module}" for module in required_modules}
            | {
                "Tesseract OCR",
                "Bundled native capture worker",
                "Bundled eSpeak-NG",
                "Bundled game-audio decoder",
                "Bundled Pocket TTS runtime",
                "Bundled Pocket TTS clean-cache render",
            },
        )
        self.assertTrue(all(check["message"] == "probe failed" for check in errors))
        self.assertTrue(
            all(
                ("traceback" in check) == check["name"].startswith("Import ")
                for check in errors
            )
        )
        self.assertEqual(
            report["checks"][-1]["name"], "Bundled Pocket TTS clean-cache render"
        )

    def test_bundled_capture_probe_rejects_external_worker_before_launch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runner = Mock()
            with (
                patch("vntts.package_self_test.get_bundle_root", return_value=root),
                patch(
                    "vntts.package_self_test.worker_command",
                    return_value=[str(root / "external")],
                ),
                patch("vntts.package_self_test.sys.platform", "darwin"),
            ):
                with self.assertRaisesRegex(RuntimeError, "outside the frozen bundle"):
                    probe_bundled_capture_worker(runner)
            runner.assert_not_called()

    def test_bundled_capture_probe_checks_protocol_without_opening_capture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            command = [str(root / "native-capture/vntts-capture-worker")]
            for code in ("protocol_version", "unsupported_version"):
                with (
                    self.subTest(code=code),
                    patch("vntts.package_self_test.get_bundle_root", return_value=root),
                    patch(
                        "vntts.package_self_test.worker_command", return_value=command
                    ),
                    patch("vntts.package_self_test.sys.platform", "darwin"),
                ):
                    response = {
                        "version": 2,
                        "ok": False,
                        "frame_bytes": 0,
                        "error": {"code": code},
                    }
                    runner = Mock(
                        return_value=SimpleNamespace(stdout=json.dumps(response))
                    )
                    self.assertEqual(
                        probe_bundled_capture_worker(runner),
                        str(Path(command[0]).resolve()),
                    )
                    self.assertEqual(
                        json.loads(runner.call_args.kwargs["input"])["op"], "close"
                    )
                    runner.assert_called_once()
                    response["ok"] = True
                    runner.return_value.stdout = json.dumps(response)
                    with self.assertRaisesRegex(RuntimeError, "did not reject"):
                        probe_bundled_capture_worker(runner)

    def test_bundled_x11_capture_probe_uses_only_frozen_worker_command(self):
        runner = Mock(
            return_value=SimpleNamespace(
                stdout=json.dumps(
                    {
                        "version": 2,
                        "ok": False,
                        "frame_bytes": 0,
                        "error": {"code": "protocol_version"},
                    }
                )
            )
        )
        with (
            patch(
                "vntts.package_self_test.get_bundle_root", return_value=Path("bundle")
            ),
            patch("vntts.package_self_test.sys.platform", "linux"),
            patch(
                "vntts.package_self_test.worker_command",
                return_value=[sys.executable, "--x11-capture-worker"],
            ) as command,
        ):
            probe_bundled_capture_worker(runner)
            self.assertEqual(
                runner.call_args.args[0], [sys.executable, "--x11-capture-worker"]
            )
            command.return_value = [sys.executable, "-m", "vntts.capture.x11_worker"]
            with self.assertRaisesRegex(RuntimeError, "must use the frozen executable"):
                probe_bundled_capture_worker(runner)
        self.assertEqual(runner.call_count, 1)

    def test_package_self_test_writes_machine_readable_report(self):
        with TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "report.json"
            importer = Mock()

            result = run_package_self_test(
                report_path,
                import_module=importer,
                tesseract_probe=Mock(return_value="5.5.0"),
            )
            successful, written_path = result

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(successful)
            self.assertEqual(result.exit_code, 0)
            self.assertEqual(written_path, report_path)
            self.assertTrue(report["success"])
            self.assertEqual(
                report["python_executable"],
                str(Path(sys.executable).resolve()),
            )
            self.assertTrue(
                any(check["name"] == "Tesseract OCR" for check in report["checks"])
            )
            importer.assert_any_call("r1999extractor.whisper_beam_cache")

    def test_ocr_report_fails_when_only_dialogue_is_recognized(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "ocr.json"
            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", directory, create=True),
                patch(
                    "vntts.package_self_test.configure_bundled_dependencies",
                    return_value=root / "tesseract",
                ),
                patch(
                    "vntts.package_self_test.probe_dialogue_ocr",
                    return_value={"text": "The package is ready."},
                ),
                patch(
                    "vntts.package_self_test.probe_caption_ocr",
                    side_effect=RuntimeError("Missing caption model"),
                ),
            ):
                result = run_package_ocr_self_test(path)
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(report["success"])
        self.assertEqual(
            [(check["name"], check["message"]) for check in report["checks"]],
            [
                ("Dialogue OCR", "The package is ready."),
                ("Caption OCR", "Missing caption model"),
            ],
        )

    def test_package_self_test_reports_source_asr_import_failure(self):
        module_name = "r1999extractor.whisper_beam_cache"

        def importer(name):
            if name == module_name:
                raise ImportError("incompatible ASR dependency")
            return Mock()

        with TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            result = run_package_self_test(
                report_path,
                import_module=importer,
                tesseract_probe=Mock(return_value="5.5.0"),
            )
            self.assertFalse(result.successful)
            self.assertNotEqual(result.exit_code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            check = next(
                check
                for check in report["checks"]
                if check["name"] == f"Import {module_name}"
            )
            self.assertEqual(check["status"], "error")
            self.assertEqual(check["message"], "incompatible ASR dependency")
            self.assertIn("ImportError", check["traceback"])


if __name__ == "__main__":
    unittest.main()

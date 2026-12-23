import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QFont, QKeySequence  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from tests.pocket_model_fixtures import (  # noqa: E402
    installed_speech_models,
    pocket_model_readiness,
)
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from tests.story_fixtures import write_synthetic_game_pack  # noqa: E402
from vntts.calibration import DialogRegionOverlay  # noqa: E402
from vntts.capture.native import CaptureError  # noqa: E402
from vntts.capture.targets import WindowCaptureTarget  # noqa: E402
from vntts.capture.window import WindowGeometry, WindowInfo  # noqa: E402
from vntts.diagnostics import DiagnosticSnapshot  # noqa: E402
from vntts.diagnostics_ui import DiagnosticsDialog  # noqa: E402
from vntts.game_pack import (  # noqa: E402
    GamePackError,
    apply_game_pack,
    game_pack_component_paths,
)
from vntts.model_assets import ModelAssetManager  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.onboarding import DiagnosticResult, OnboardingDiagnostics  # noqa: E402
from vntts.onboarding_ui import OnboardingWizard, ReadingTestPhase  # noqa: E402
from vntts.profiles import GameProfile, GameProfileStore  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.settings import (  # noqa: E402
    AppSettings,
    content_path_setting_names,
    load_app_settings,
)
from vntts.speech.backends.coqui.models import COQUI_MODEL_SOURCES  # noqa: E402
from vntts.speech.backends.moss.cpp_installation import (
    MossCppInstallRequired,  # noqa: E402
)
from vntts.speech.errors import TTSSynthesisError  # noqa: E402
from vntts.ui_text import plain_label_text  # noqa: E402


def granted_permissions():
    return {"screen_capture": True, "accessibility": True}


class OnboardingDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.window_target = self.enterContext(
            patch("vntts.onboarding.WindowCaptureTarget")
        )
        self.display_target = self.enterContext(
            patch("vntts.onboarding.DisplayCaptureTarget")
        )
        self.capture_worker_probe = self.enterContext(
            patch(
                "vntts.onboarding.probe_capture_worker", return_value="capture-worker"
            )
        )

    def test_full_checks_and_capture_retry_keep_the_queued_native_window(self):
        application = QApplication.instance() or QApplication([])
        windows = (
            WindowInfo(1, "Game", os.getpid()),
            WindowInfo(2, "Game", os.getpid()),
        )
        backend = Mock()
        backend.list_windows.return_value = windows
        backend.get_window.side_effect = lambda handle: next(
            window for window in windows if window.handle == handle
        )
        captured = []

        def create_target(title):
            target = WindowCaptureTarget(title, backend)

            def capture(*, cancel):
                captured.append(target._native_target())
                if len(captured) == 1:
                    raise CaptureError("No frame", code="frame_timeout")

            target.capture_native = Mock(side_effect=capture)
            return target

        self.window_target.side_effect = create_target
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            permission_status_provider=granted_permissions,
        )
        diagnostics._check_model = Mock(
            return_value=DiagnosticResult("Speech model", "ok", "Ready")
        )
        wizard = OnboardingWizard(
            AppSettings(
                capture_mode="window",
                game_window_title="Game",
                speech_backend="coqui-xtts",
                auto_advance_enabled=False,
            ),
            diagnostics=diagnostics,
            initial_window=windows[1],
            auto_discover_windows=False,
        )
        self.addCleanup(flush_deferred_deletes)
        self.addCleanup(wizard.deleteLater)
        page = wizard.diagnostics_page
        pool = ManualThreadPool()
        page.runner.thread_pool = pool

        page.start_checks()
        wizard.draft_window = windows[0]
        with self.assertLogs("vntts.onboarding", level="ERROR"):
            pool.run_next()
            application.processEvents()
        self.assertEqual(page.remediation_button.text(), "Retry capture")

        wizard.draft_window = windows[1]
        page.remediation_button.click()
        wizard.draft_window = windows[0]
        pool.run_next()
        application.processEvents()
        self.assertEqual(
            captured,
            [{"kind": "window", "window_id": 2, "pid": os.getpid()}] * 2,
        )
        self.capture_worker_probe.assert_called_once_with(
            check_cancelled=unittest.mock.ANY
        )
        self.assertEqual(
            next(
                result.status
                for result in page.diagnostic_results
                if result.name == "Capture source"
            ),
            "ok",
        )

    def test_component_readiness_is_independent_from_source_selection(self):
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            permission_status_provider=granted_permissions,
        )
        results = {
            result.name: result
            for result in diagnostics.run(AppSettings(capture_mode="window"))
        }
        self.assertEqual(results["Capture component"].status, "ok")
        self.assertEqual(results["Capture source"].status, "error")
        self.capture_worker_probe.assert_called_once_with(
            check_cancelled=unittest.mock.ANY
        )
        self.assertIsNone(
            self.capture_worker_probe.call_args.kwargs["check_cancelled"]()
        )
        self.window_target.assert_not_called()

    def test_readiness_checks_configured_ocr_language(self):
        diagnostics = OnboardingDiagnostics(
            audio_probe=lambda: "Speakers",
            permission_status_provider=granted_permissions,
        )
        failure = RuntimeError("Missing language data: jpn")
        with (
            patch(
                "vntts.ocr.worker.probe_native_ocr", side_effect=failure
            ) as recognize,
            self.assertLogs("vntts.onboarding", level="ERROR"),
        ):
            results = diagnostics.run(AppSettings(ocr_language="jpn"))
        result = next(result for result in results if result.name == "Tesseract OCR")
        self.assertEqual((result.status, result.message), ("error", str(failure)))
        self.assertEqual(recognize.call_args.kwargs["language"], "jpn")

    def test_native_ocr_is_ready_without_the_command_line_executable(self):
        with (
            patch(
                "pytesseract.get_tesseract_version", side_effect=FileNotFoundError
            ) as cli,
            patch("vntts.ocr.worker.probe_native_ocr", return_value="5.5.1") as native,
        ):
            result = OnboardingDiagnostics()._check_tesseract(
                AppSettings(ocr_language="eng+rus")
            )
        self.assertEqual((result.status, result.message), ("ok", "Version 5.5.1"))
        native.assert_called_once_with(language="eng+rus", cancelled=None)
        cli.assert_not_called()

    def test_missing_or_incompatible_component_has_build_guidance_and_can_recover(self):
        build_command = "uv run --no-project python scripts/build.py"
        for error in (
            OSError("Missing worker"),
            RuntimeError("Incompatible protocol"),
            RuntimeError(f"Missing worker. Run: {build_command}"),
        ):
            with self.subTest(error=error):
                self.capture_worker_probe.side_effect = error
                with self.assertLogs("vntts.onboarding", level="ERROR"):
                    result = OnboardingDiagnostics()._check_capture_worker()
                self.assertEqual(result.status, "error")
                self.assertEqual(result.remediation, "external-capture-runtime")
                self.assertIn(str(error), result.message)
                self.assertEqual(result.message.count(build_command), 1)
                self.assertIn("automatically", result.message)
        self.capture_worker_probe.side_effect = None
        self.assertEqual(OnboardingDiagnostics()._check_capture_worker().status, "ok")

    def test_source_is_only_probed_when_the_capture_component_is_ready(self):
        for failure in (RuntimeError("Capture worker timed out"), None):
            with self.subTest(component_ready=failure is None):
                self.window_target.reset_mock()
                self.capture_worker_probe.side_effect = failure
                diagnostics = OnboardingDiagnostics(
                    tesseract_probe=lambda: "5.5.0",
                    audio_probe=lambda: "Speakers",
                    permission_status_provider=granted_permissions,
                )
                results = diagnostics.run(
                    AppSettings(capture_mode="window", game_window_title="Game")
                )
                self.assertEqual(
                    [result.name for result in results[:3]],
                    ["Hotkeys", "Capture component", "Capture source"],
                )
                source = results[2]
                if failure is None:
                    self.assertEqual(source.status, "ok")
                    self.window_target.return_value.capture_native.assert_called_once_with(
                        cancel=None
                    )
                else:
                    self.assertEqual(source.status, "warning")
                    self.assertIn("Not checked", source.message)
                    self.window_target.assert_not_called()
                    self.window_target.return_value.capture_native.assert_not_called()

    def test_capture_readiness_probes_native_source_and_always_closes(self):
        for mode, factory in (
            ("window", self.window_target),
            ("screen", self.display_target),
        ):
            with self.subTest(mode=mode):
                target = factory.return_value
                for error in (
                    None,
                    RuntimeError("Screen Recording denied"),
                    RuntimeError("Capture helper missing"),
                ):
                    target.reset_mock()
                    target.capture_native.side_effect = error
                    result = OnboardingDiagnostics()._check_capture_source(
                        AppSettings(capture_mode=mode, game_window_title="Game")
                    )
                    self.assertEqual(result.status, "error" if error else "ok")
                    target.capture_native.assert_called_once_with(cancel=None)
                    target.close.assert_called_once_with()
                    if error:
                        self.assertEqual(result.message, str(error))
                        self.assertEqual(result.remediation, "settings")

    def test_capture_readiness_honors_cancellation_before_and_during_native_probe(self):
        from vntts.speech.runtime.preparation import RuntimePreparationCancelled

        for kind in ("event", "callback"):
            for phase in ("before", "during"):
                with self.subTest(kind=kind, phase=phase):
                    event = Event()
                    cancellation = event if kind == "event" else event.is_set
                    target = self.window_target.return_value
                    target.reset_mock()
                    target.capture_native.side_effect = lambda **_kwargs: event.set()
                    if phase == "before":
                        event.set()
                    with self.assertRaises(RuntimePreparationCancelled):
                        OnboardingDiagnostics()._check_capture_source(
                            AppSettings(
                                capture_mode="window", game_window_title="Game"
                            ),
                            cancellation=cancellation,
                        )
                    if phase == "before":
                        target.capture_native.assert_not_called()
                        target.close.assert_not_called()
                    else:
                        probe_cancel = target.capture_native.call_args.kwargs["cancel"]
                        self.assertTrue(probe_cancel())
                        target.close.assert_called_once_with()

    def test_window_capture_timeout_explains_how_to_retry_same_window(self):
        diagnostics = OnboardingDiagnostics()
        for failure in (
            CaptureError("Response timed out", code="timeout"),
            CaptureError("Native capture deadline expired", code="frame_timeout"),
            CaptureError("No frame before deadline", code="capture_timeout"),
            TimeoutError(),
        ):
            with self.subTest(failure=failure):
                self.window_target.return_value.capture_native.side_effect = failure
                result = diagnostics._check_capture_source(
                    AppSettings(capture_mode="window", game_window_title="Game")
                )
                self.assertEqual(result.remediation, "retry-capture")
                self.assertIn("screen is unlocked", result.message)
                self.assertIn("game window is open", result.message)
                self.assertIn("same window", result.message)
        self.display_target.return_value.capture_native.side_effect = CaptureError(
            "Response timed out", code="timeout"
        )
        result = diagnostics._check_capture_source(AppSettings(capture_mode="screen"))
        self.assertEqual(result.remediation, "settings")

    def test_hotkey_readiness_validates_shortcuts_on_both_platforms(self):
        for platform in ("darwin", "win32"):
            with (
                self.subTest(platform=platform),
                patch("vntts.onboarding.sys.platform", platform),
            ):
                result = OnboardingDiagnostics()._check_hotkeys(AppSettings())
                self.assertEqual(result.status, "ok")
                self.assertIsNone(result.remediation)

    def test_failed_readiness_probe_logs_the_original_exception_chain(self):
        cause = OSError("device disconnected")
        failure = RuntimeError("audio probe failed")
        failure.__cause__ = cause
        diagnostics = OnboardingDiagnostics(audio_probe=Mock(side_effect=failure))
        with self.assertLogs("vntts.onboarding", level="ERROR") as logged:
            result = diagnostics._check_audio()
        self.assertEqual(result.status, "error")
        self.assertEqual(result.message, "audio probe failed")
        self.assertIs(logged.records[0].exc_info[1], failure)
        self.assertIn("device disconnected", logged.output[0])
        with self.assertLogs("vntts.onboarding", level="ERROR") as logged:
            result = diagnostics._check_capture_source(
                AppSettings(capture_mode="window")
            )
        self.assertEqual(result.status, "error")
        self.assertIn("no game window selected", logged.output[0])

    def test_missing_audio_runtime_has_installation_remediation_and_can_recover(self):
        from vntts.audio.runtime import AudioRuntimeUnavailable

        probe = Mock(side_effect=AudioRuntimeUnavailable("Run cargo build"))
        diagnostics = OnboardingDiagnostics(audio_probe=probe)
        result = diagnostics._check_audio()
        self.assertEqual(result.status, "error")
        self.assertEqual(result.remediation, "external-audio-runtime")
        self.assertIn("cargo build", result.message)
        probe.side_effect = None
        probe.return_value = {"name": "Speakers"}
        self.assertEqual(diagnostics._check_audio().status, "ok")

    def test_cancelled_setup_skips_subsequent_preparation_and_probes(self):
        for token_kind in ("event", "callable"):
            for phase in ("before", "prepared", "progress"):
                with self.subTest(token_kind=token_kind, phase=phase):
                    cancelled = Event()
                    token = cancelled if token_kind == "event" else cancelled.is_set
                    if phase == "before":
                        cancelled.set()
                    diagnostics = OnboardingDiagnostics()
                    progress = Mock(
                        side_effect=lambda _message: (
                            cancelled.set() if phase == "progress" else None
                        )
                    )
                    with (
                        patch(
                            "vntts.speech.runtime.installation.ensure_speech_runtime",
                            side_effect=lambda *_args, **_kwargs: (
                                cancelled.set() if phase == "prepared" else None
                            ),
                        ) as prepare,
                        patch.object(diagnostics, "run") as run,
                        self.assertRaisesRegex(TTSSynthesisError, "cancelled"),
                    ):
                        diagnostics.prepare_and_run(
                            AppSettings(speech_backend="pocket-tts"),
                            cancellation=token,
                            progress=progress,
                        )
                    self.assertEqual(prepare.call_count, 0 if phase == "before" else 1)
                    run.assert_not_called()

    def test_fish_gguf_diagnostics_verify_native_files_without_python_or_download(self):
        from vntts.release_backends import SPEECH_MODEL_LABELS
        from vntts.speech.backends.fish.model import MODEL_GGUF, MODEL_GGUF_Q8
        from vntts.speech.errors import TTSConfigurationError

        diagnostics = OnboardingDiagnostics()
        for source, model in ((None, MODEL_GGUF), (MODEL_GGUF_Q8, MODEL_GGUF_Q8)):
            with (
                self.subTest(source=source),
                patch("sys.platform", "win32"),
                patch("platform.machine", return_value="AMD64"),
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime"
                ) as prepare,
                patch("vntts.onboarding.resolve_speech_runtime_paths") as resolve,
                patch(
                    "vntts.speech.backends.fish.gguf_installation.fish_gguf_paths"
                ) as paths,
                patch.object(diagnostics, "run", return_value=()),
            ):
                settings = AppSettings(speech_backend="fish-s2-pro", tts_model=source)
                diagnostics.prepare_and_run(
                    settings, cancellation=None, progress=Mock()
                )
                result = diagnostics._check_model(settings)
                self.assertEqual(
                    (result.name, result.status), (SPEECH_MODEL_LABELS[model], "ok")
                )
                paths.assert_called_once_with(model, cancellation=None)
                paths.side_effect = TTSConfigurationError("Missing GGUF")
                result = diagnostics._check_model(settings)
                self.assertEqual(
                    (result.status, result.remediation), ("error", "settings")
                )
                prepare.assert_not_called()
                resolve.assert_not_called()

    def test_qwen_setup_and_diagnostics_select_the_same_runtime(self):
        settings = AppSettings(speech_backend="qwen-tts")
        diagnostics = OnboardingDiagnostics()
        progress = Mock()
        paths = (Path("/runtime"), Path("/runtime/python"), Path("/site"))
        for platform, expected in (("darwin", "moss-tts"), ("win32", "qwen-tts")):
            with (
                self.subTest(platform=platform),
                patch("vntts.onboarding.sys.platform", platform),
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime"
                ) as prepare,
                patch.object(diagnostics, "run", return_value=()),
                patch(
                    "vntts.onboarding.packaged_speech_backend_available",
                    return_value=True,
                ),
                patch(
                    "vntts.onboarding.resolve_speech_runtime_paths",
                    return_value=paths,
                ) as resolve,
            ):
                diagnostics.prepare_and_run(
                    settings, cancellation=None, progress=progress
                )
                self.assertEqual(diagnostics._check_model(settings).status, "ok")
                self.assertEqual(prepare.call_args.args, (expected,))
                self.assertEqual(resolve.call_args.args, (expected,))

    def test_windows_fish_drama_is_unavailable_without_preparing_a_runtime(self):
        from vntts.speech.backends.fish.model import DRAMA_REPO

        diagnostics = OnboardingDiagnostics()
        with (
            patch("sys.platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as prepare,
            patch("vntts.onboarding.resolve_speech_runtime_paths") as resolve,
            patch(
                "vntts.speech.backends.fish.gguf_installation.fish_gguf_paths"
            ) as paths,
            patch.object(diagnostics, "run", return_value=()),
        ):
            settings = AppSettings(speech_backend="fish-s2-pro", tts_model=DRAMA_REPO)
            diagnostics.prepare_and_run(settings, cancellation=None, progress=Mock())
            result = diagnostics._check_model(settings)
            self.assertEqual((result.status, result.remediation), ("error", "settings"))
            self.assertIn("Fish Drama 3 (3-bit) is unavailable", result.message)
            prepare.assert_not_called()
            resolve.assert_not_called()
            paths.assert_not_called()

    def test_ready_environment_passes_with_valid_voice_pack(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_path = root / "model"
            model_path.mkdir()
            reference = root / "marcus.wav"
            reference.touch()
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Marcus",
                                "speaker": "reverse-1999-marcus",
                                "reference": reference.name,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            settings = AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                speech_backend="coqui-xtts",
                tts_model="xtts_v2",
                voice_manifest=str(manifest),
            )
            profile = GameProfile.from_settings(
                "Calibrated game", settings, region=DialogRegion(0.1, 0.7, 0.8, 0.2)
            )
            store = GameProfileStore(
                root / "profiles.json",
                [replace(profile, story_region=DialogRegion(0.05, 0.1, 0.9, 0.85))],
            )
            diagnostics = OnboardingDiagnostics(
                tesseract_probe=lambda: "5.5.0",
                audio_probe=lambda: "Speakers",
                model_path_resolver=lambda _model: model_path,
                permission_status_provider=granted_permissions,
                profile_store_loader=lambda: store,
            )
            with (
                patch("vntts.onboarding.sys.platform", "win32"),
                patch.dict(os.environ, {"VNTTS_DIALOG_REGION": ""}),
            ):
                results = diagnostics.run(
                    settings.updated(active_profile_id=profile.id)
                )

        self.assertIn("Character voices", [result.name for result in results])
        self.assertEqual([result for result in results if result.status != "ok"], [])

    def test_missing_external_components_are_actionable_errors(self):
        def fail_tesseract():
            raise RuntimeError("Tesseract library was not found")

        def fail_audio():
            raise RuntimeError("No output device")

        diagnostics = OnboardingDiagnostics(
            tesseract_probe=fail_tesseract,
            audio_probe=fail_audio,
            model_path_resolver=lambda _model: Path("missing-model"),
            permission_status_provider=granted_permissions,
        )

        results = diagnostics.run(
            AppSettings(speech_backend="coqui-xtts", tts_model="xtts_v2")
        )
        errors = {result.name: result for result in results if not result.passed}

        self.assertIn("Tesseract library", errors["Tesseract OCR"].message)
        self.assertIn("No output device", errors["Audio output"].message)
        self.assertEqual(errors["Tesseract OCR"].remediation, "external-ocr")
        self.assertEqual(errors["Audio output"].remediation, "external-audio")
        model_result = next(
            result for result in results if result.name == "Speech model"
        )
        self.assertEqual(model_result.status, "warning")

    def test_xtts_readiness_distinguishes_partial_valid_and_damaged_models(self):
        model = "tts_models/multilingual/multi-dataset/xtts_v2"
        settings = AppSettings(speech_backend="coqui-xtts", tts_model=model)
        with TemporaryDirectory() as directory:
            assets = ModelAssetManager(storage_root=Path(directory))
            path = assets.model_path(model)
            path.mkdir(parents=True)
            (path / "model.pth.part").write_bytes(b"partial download")
            diagnostics = OnboardingDiagnostics()
            with patch("vntts.onboarding.ModelAssetManager", return_value=assets):
                result = diagnostics._check_model(settings)
                self.assertEqual(result.status, "warning")
                self.assertIn("incomplete", result.message)

                for filename in COQUI_MODEL_SOURCES[model].files:
                    (path / filename).write_bytes(b"downloaded data")
                self.assertEqual(diagnostics._check_model(settings).status, "ok")

                (path / "model.pth").write_bytes(b"same size data!")
                self.assertEqual(diagnostics._check_model(settings).status, "warning")

    def test_missing_voice_reference_is_an_error(self):
        with TemporaryDirectory() as temporary_directory:
            manifest = Path(temporary_directory) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Marcus",
                                "speaker": "marcus",
                                "reference": "missing.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            diagnostics = OnboardingDiagnostics(
                tesseract_probe=lambda: "5.5.0",
                audio_probe=lambda: "Speakers",
                model_path_resolver=lambda _model: Path(temporary_directory),
                permission_status_provider=granted_permissions,
            )

            results = diagnostics.run(
                AppSettings(tts_model="xtts_v2", voice_manifest=str(manifest))
            )

        voice_result = next(
            result for result in results if result.name == "Character voices"
        )
        self.assertEqual(voice_result.status, "error")
        self.assertIn("missing.wav", voice_result.message)
        self.assertEqual(voice_result.remediation, "voices")

    def test_xtts_without_voice_pack_does_not_require_explicit_narrator(self):
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            model_path_resolver=lambda _model: Path("missing-model"),
            permission_status_provider=granted_permissions,
        )

        results = diagnostics.run(
            AppSettings(speech_backend="coqui-xtts", tts_model="xtts_v2")
        )

        voice_result = next(
            result for result in results if result.name == "Character voices"
        )
        self.assertEqual(voice_result.status, "warning")
        self.assertEqual(voice_result.remediation, "voices")

    def test_pocket_ignores_stale_xtts_model_when_using_default_narrator(self):
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            permission_status_provider=granted_permissions,
        )

        results = diagnostics.run(
            AppSettings(speech_backend="pocket-tts", tts_model="xtts_v2")
        )

        voice_result = next(
            result for result in results if result.name == "Character voices"
        )
        self.assertEqual(voice_result.status, "ok")
        self.assertIn("built-in Alba", voice_result.message)

    def test_missing_macos_permissions_block_setup_with_actionable_guidance(self):
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            model_path_resolver=lambda _model: Path("missing-model"),
            permission_status_provider=lambda: {
                "screen_capture": False,
                "accessibility": False,
            },
        )

        results = diagnostics.run(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                tts_model="xtts_v2",
                narrator_speaker="Narrator",
                auto_advance_enabled=True,
                story_index="story-index.jsonl",
                live_sequence_plan="live-sequence.json",
            )
        )

        permission = next(
            result for result in results if result.name == "macOS permissions"
        )
        self.assertEqual(permission.status, "error")
        self.assertIn("Screen Recording", permission.message)
        self.assertIn("Accessibility", permission.message)
        self.assertIn("System Settings", permission.message)
        self.assertEqual(permission.remediation, "permissions")

    def test_accessibility_is_optional_without_auto_advance(self):
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            model_path_resolver=lambda _model: Path("missing-model"),
            permission_status_provider=lambda: {
                "screen_capture": True,
                "accessibility": False,
            },
        )

        results = diagnostics.run(
            AppSettings(
                game_window_title="Reverse: 1999",
                tts_model="xtts_v2",
                narrator_speaker="Narrator",
                auto_advance_enabled=False,
            )
        )

        permission = next(
            result for result in results if result.name == "macOS permissions"
        )
        self.assertEqual(permission.status, "ok")
        self.assertNotIn("Accessibility", permission.message)

    def test_accessibility_is_optional_for_dormant_default_sequence(self):
        diagnostics = OnboardingDiagnostics(
            tesseract_probe=lambda: "5.5.0",
            audio_probe=lambda: "Speakers",
            model_path_resolver=lambda _model: Path("missing-model"),
            permission_status_provider=lambda: {
                "screen_capture": True,
                "accessibility": False,
            },
        )

        results = diagnostics.run(
            AppSettings(
                game_window_title="Reverse: 1999",
                narrator_speaker="Narrator",
            )
        )

        permission = next(
            result for result in results if result.name == "macOS permissions"
        )
        self.assertEqual(permission.status, "ok")
        self.assertNotIn("Accessibility", permission.message)


class OnboardingWizardTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(installed_speech_models())

    def test_reading_setup_names_start_only_when_explicitly_requested(self):
        for start_live in (False, True):
            with self.subTest(start_live=start_live):
                wizard = OnboardingWizard(
                    AppSettings(), reading_setup=True, start_live=start_live
                )
                self.addCleanup(wizard.deleteLater)
                wizard.test_page.set_result(True, "Recognized dialogue.")
                if start_live:
                    self.assertEqual(
                        wizard.finish_button.text(), "Save and start reading"
                    )
                    self.assertIn(
                        "Save and start reading", wizard.test_page.status.text()
                    )
                    self.assertNotIn(
                        "then choose Start reading", wizard.test_page.status.text()
                    )
                else:
                    self.assertEqual(wizard.finish_button.text(), "Save setup")
                    self.assertIn(
                        "Save setup to return to Reading",
                        wizard.test_page.status.text(),
                    )

    def test_manual_managed_content_paths_are_rejected_without_blocking_existing_paths(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            managed, *_ = write_synthetic_game_pack(
                root / "pregeneration" / "jobs" / "job"
            )
            external, *_ = write_synthetic_game_pack(root / "exported")
            settings = AppSettings(game_window_title="Game")
            with patch("vntts.settings.get_local_data_directory", return_value=root):
                wizard = OnboardingWizard(settings)
                page = wizard.configuration_page
                for name in ("game_pack", "voice_manifest"):
                    getattr(page, name).setText(str(managed))
                self.assertFalse(page.validatePage())
                errors = page.validation_errors()
                for name in ("game_pack", "voice_manifest"):
                    self.assertTrue(
                        any(
                            widget is getattr(page, name)
                            and "managed in Stories" in message
                            for widget, message in errors
                        ),
                        name,
                    )
                    getattr(page, name).setText(str(external))
                page.voice_manifest.setText(str(managed))
                self.assertTrue(page.validatePage())
                page.game_pack.setText("~unknown-vntts-user/pack.json")
                self.assertIn(
                    page.game_pack, [widget for widget, _ in page.validation_errors()]
                )
                wizard.deleteLater()

                wizard = OnboardingWizard(apply_game_pack(settings, str(managed)))
                self.assertTrue(wizard.configuration_page.validatePage())
                wizard.deleteLater()

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_incomplete_onboarding_preserves_saved_auto_advance_opt_out(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                settings = AppSettings(
                    capture_mode="window",
                    onboarding_completed=False,
                    auto_advance_enabled=False,
                    game_window_title="Game",
                )
                wizard = OnboardingWizard(settings, reading_setup=reading_setup)
                try:
                    self.assertFalse(wizard.configuration_page.auto_advance.isChecked())
                    self.assertFalse(
                        wizard.configuration_page.settings().auto_advance_enabled
                    )
                    wizard.reject()
                    self.assertFalse(settings.auto_advance_enabled)
                finally:
                    wizard.deleteLater()

    def test_contextual_reading_setup_keeps_selected_voices_and_discovers_windows(self):
        settings = AppSettings(
            capture_mode="window",
            tts_model=None,
            narrator_speaker=None,
            tts_profile="default",
        )
        wizard = OnboardingWizard(
            settings,
            reading_setup=True,
            auto_discover_windows=True,
            window_loader=lambda: (WindowInfo(2, "Reverse: 1999", 42),),
        )
        wizard.show()
        self.application.processEvents()
        page = wizard.configuration_page

        self.assertEqual(wizard.windowTitle(), "Set up Reading")
        self.assertEqual(wizard.stack.currentWidget(), page)
        self.assertEqual(
            wizard.pages,
            [
                page,
                wizard.calibration_page,
                wizard.test_page,
            ],
        )
        self.assertTrue(page.game_window.isVisibleTo(wizard))
        self.assertTrue(page.speech_backend.isVisibleTo(wizard))
        self.assertFalse(page.tts_model.isVisibleTo(wizard))
        self.assertFalse(page.advanced_toggle.isVisibleTo(wizard))
        self.assertIn("Alba", page.speech_summary.text())
        page.game_window.setCurrentText("Reverse: 1999")
        self.assertTrue(page.validatePage())
        self.assertEqual(
            wizard.draft_settings,
            settings.updated(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                auto_advance_enabled=True,
            ),
        )
        font = QFont(wizard.font())
        font.setPointSizeF(max(12, font.pointSizeF()) * 2)
        wizard.setFont(font)
        wizard.resize(520, 420)
        wizard.show_page(wizard.pages.index(wizard.test_page))
        wizard.test_page.set_result(True, "Read the visible dialogue.")
        self.application.processEvents()
        self.assertTrue(wizard.test_page.change_voice.isVisibleTo(wizard))
        self.assertEqual(wizard.test_page.button.text(), "Play again")
        self.assertFalse(page.speech_controls.isVisibleTo(wizard))
        self.assertTrue(wizard.finish_button.isVisibleTo(wizard))
        self.assertIn("Save setup to return to Reading", wizard.test_page.status.text())
        wizard.show_page(wizard.pages.index(wizard.test_page))
        requested = []
        wizard.voices_requested.connect(lambda: requested.append(True))
        with patch("vntts.game_narrator_ui.GameNarratorDialog") as picker:
            wizard.test_page.change_voice.click()
        picker.assert_not_called()
        self.assertEqual(requested, [True])
        self.assertFalse(wizard.isVisible())
        self.assertFalse(settings.onboarding_completed)
        wizard.deleteLater()

    def test_reading_requires_xtts_license_at_playback_only(self):
        wizard = OnboardingWizard(
            AppSettings(speech_backend="coqui-xtts", game_window_title="Game"),
            reading_setup=True,
        )
        self.addCleanup(wizard.deleteLater)
        wizard.show_page(wizard.pages.index(wizard.test_page))
        wizard.show()
        page = wizard.configuration_page
        self.assertTrue(page.terms.isVisibleTo(wizard))
        self.assertTrue(page.license_label.isVisibleTo(wizard))
        requested = Mock()
        wizard.test_requested.connect(requested)
        self.assertFalse(wizard.test_page.button.isEnabled())
        wizard.test_page.run_test()
        requested.assert_not_called()
        page.terms.setChecked(True)
        wizard.test_page.button.click()
        requested.assert_called_once()
        self.assertTrue(requested.call_args.args[0].xtts_terms_accepted)

    def test_reading_setup_keeps_capture_draft_after_visiting_voices(self):
        wizard = OnboardingWizard(
            AppSettings(game_window_title="Original"), reading_setup=True
        )
        wizard.show()
        page = wizard.configuration_page
        page.game_window.setCurrentText("Manually chosen")
        wizard.next_page()
        wizard.show_page(wizard.pages.index(wizard.test_page))
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.test_page)
        wizard.request_voices()
        self.assertFalse(wizard.isVisible())

        wizard.resume_after_editor(
            AppSettings(game_window_title="Original", speech_backend="pocket-tts")
        )

        self.assertTrue(wizard.isVisible())
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.test_page)
        self.assertEqual(page.game_window.currentText(), "Manually chosen")
        self.assertEqual(wizard.draft_settings.game_window_title, "Manually chosen")
        self.assertEqual(wizard.draft_settings.speech_backend, "pocket-tts")
        wizard.close()
        wizard.deleteLater()

    def test_saved_settings_override_only_the_capture_fields_they_change(self):
        original = AppSettings(
            capture_mode="window",
            game_window_title="Original",
            auto_advance_enabled=True,
        )
        wizard = OnboardingWizard(original, reading_setup=True)
        page = wizard.configuration_page
        page.game_window.setCurrentText("Unsaved game")

        wizard.resume_after_editor(
            original.updated(
                capture_mode="screen",
                auto_advance_enabled=False,
                ocr_language="jpn",
            )
        )

        self.assertEqual(wizard.draft_settings.capture_mode, "screen")
        self.assertFalse(wizard.draft_settings.auto_advance_enabled)
        self.assertEqual(wizard.draft_settings.game_window_title, "Unsaved game")
        self.assertEqual(wizard.draft_settings.ocr_language, "jpn")
        wizard.close()
        wizard.deleteLater()

    def test_reading_setup_preserves_content_draft_and_accepts_activated_profile(self):
        original = AppSettings(
            capture_mode="window",
            game_window_title="Original",
            story_index="first.jsonl",
        )
        second = original.updated(
            game_window_title="Second", story_index="second.jsonl"
        )
        wizard = OnboardingWizard(
            original,
            reading_setup=True,
            remembered_game_content=lambda _mode, _title: second.game_content(),
        )
        page = wizard.configuration_page
        page.game_window.setCurrentText("Second")
        wizard.select_live_model("qwen-tts")
        wizard.resume_after_editor(original.updated(speech_backend="pocket-tts"))
        self.assertEqual(wizard.draft_settings.story_index, "second.jsonl")
        self.assertEqual(wizard.draft_settings.speech_backend, "qwen-tts")
        self.assertTrue(wizard.draft_settings.live_model_selected)
        wizard.resume_after_editor(
            second.updated(active_profile_id="selected", story_index="profile.jsonl")
        )
        self.assertEqual(wizard.draft_settings.story_index, "profile.jsonl")
        self.assertEqual(wizard.draft_settings.active_profile_id, "selected")
        wizard.close()
        wizard.deleteLater()

    def test_reading_ocr_language_is_visible_and_keeps_validated_draft(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="screen", ocr_language="eng"),
            reading_setup=True,
        )
        self.addCleanup(wizard.deleteLater)
        wizard.show()
        page = wizard.configuration_page
        self.assertTrue(page.ocr_language.isVisibleTo(wizard))
        self.assertEqual(page.ocr_language.currentText(), "English")
        self.assertTrue(page.advanced_toggle.isHidden())
        page.ocr_language.setCurrentIndex(page.ocr_language.findText("Japanese"))
        self.assertTrue(page.validatePage())
        self.assertEqual(wizard.draft_settings.ocr_language, "jpn")
        wizard.resume_after_editor(
            page.original_settings.updated(output_volume_percent=80)
        )
        self.assertEqual(page.ocr_language.currentText(), "Japanese")
        self.assertEqual(wizard.draft_settings.ocr_language, "jpn")
        page.ocr_language.clearEditText()
        self.assertFalse(page.validatePage())
        self.assertIn("OCR language", page.validation_summary.text())
        self.assertEqual(wizard.draft_settings.ocr_language, "jpn")
        page.ocr_language.setEditText("eng+jpn")
        self.assertTrue(page.validatePage())
        self.assertEqual(wizard.draft_settings.ocr_language, "eng+jpn")
        wizard.close()

    def test_reading_screen_region_hides_window_and_explains_auto_advance(self):
        windows = Mock()
        wizard = OnboardingWizard(
            AppSettings(capture_mode="screen", onboarding_completed=False),
            reading_setup=True,
            auto_discover_windows=True,
            window_loader=windows,
        )
        wizard.show()
        page = wizard.configuration_page
        windows.assert_not_called()

        self.assertEqual(page.title(), "Set up reading")
        self.assertFalse(page.game_window.isVisibleTo(wizard))
        self.assertFalse(page.auto_advance.isVisibleTo(wizard))
        page.options_toggle.click()
        self.assertTrue(page.auto_advance.isVisibleTo(wizard))
        self.assertFalse(page.auto_advance.isEnabled())
        self.assertTrue(page.auto_advance_reason.isVisibleTo(wizard))
        self.assertIn("selected game window", page.auto_advance_reason.text())
        self.assertIn("Open the game on the screen", page.subTitle())
        self.assertTrue(page.validatePage())
        wizard.close()
        wizard.deleteLater()

    def test_back_navigation_preserves_valid_calibration_and_test(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", game_window_title="Game"),
            diagnostics=Mock(),
            reading_setup=True,
        )
        self.assertIsNone(wizard.diagnostics_page)
        wizard.next_page()
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.calibration_page)
        self.assertTrue(wizard.calibration_page.capture_timer.isActive())
        wizard.previous_page()
        self.assertFalse(wizard.calibration_page.capture_timer.isActive())
        wizard.next_page()
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.2, 0.4, 0.16),
                DialogRegion(0.05, 0.1, 0.9, 0.8),
                True,
            )
        )
        wizard.next_page()
        wizard.test_page.set_result(True, "Spoke one line")
        wizard.previous_page()
        self.assertTrue(wizard.calibration_page.calibrated)
        wizard.next_page()
        self.assertTrue(wizard.test_page.successful)
        self.assertTrue(wizard.finish_button.isEnabled())

        wizard.previous_page()
        wizard.previous_page()
        wizard.configuration_page.game_window.setCurrentText("Another game")
        wizard.next_page()
        self.assertFalse(wizard.calibration_page.calibrated)
        self.assertFalse(wizard.test_page.successful)
        wizard.deleteLater()

    def test_preference_edit_keeps_confirmed_areas_but_invalidates_preview(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", game_window_title="Game"),
            reading_setup=True,
        )
        self.addCleanup(wizard.deleteLater)
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        wizard.calibration_page.finish_calibration(ReadingAreas(dialogue, story, True))
        wizard.test_page.set_result(True, "Read the dialogue")
        wizard.configuration_page.auto_advance.toggle()

        wizard.next_page()

        self.assertTrue(wizard.calibration_page.isComplete())
        self.assertEqual(wizard.capture_regions(), (dialogue, story))
        self.assertFalse(wizard.test_page.successful)

    def test_calibration_capture_failure_restores_context_and_allows_retry(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="screen"), reading_setup=True
        )
        page = wizard.calibration_page
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        wizard.show()
        with patch(
            "vntts.onboarding_ui.capture_calibration_preview",
            side_effect=RuntimeError("Screen Recording permission denied"),
        ):
            page.calibrate()
            page.open_overlay()
            pool.run_next()
            self.application.processEvents()

        self.assertTrue(wizard.isVisible())
        self.assertFalse(page.isComplete())
        self.assertIn("permission denied", page.status.text())
        self.assertEqual(page.summary.edit_button.text(), "Retry capture")
        self.assertTrue(page.summary.edit_button.isEnabled())
        wizard.close()
        wizard.deleteLater()

    @pocket_model_readiness(True)
    def test_setup_narrator_picker_updates_draft_without_file_or_save(self):
        original = AppSettings(speech_backend="moss-tts")
        wizard = OnboardingWizard(original)
        page = wizard.configuration_page
        candidate = original.updated(
            voice_manifest="chosen-voices.json",
            speaker_announcement_mode="all-speakers",
            announce_speaker_changes=False,
            speech_backend="pocket-tts",
            tts_model=None,
            tts_profile="default",
        )
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog") as picker,
            patch.object(AppSettings, "save") as save,
        ):
            picker.return_value.exec.return_value = QDialog.DialogCode.Accepted
            picker.return_value.result_settings = candidate
            page.choose_narrator_button.click()
            save.assert_not_called()
        self.assertEqual(
            page._base_settings().speaker_announcement_mode, "all-speakers"
        )
        self.assertFalse(page._base_settings().announce_speaker_changes)
        self.assertEqual(page.narrator_reference.text(), "")
        self.assertEqual(page._base_settings().speech_backend, "pocket-tts")
        self.assertIsNone(page._base_settings().tts_model)
        self.assertEqual(page._base_settings().tts_profile, "default")
        self.assertEqual(page.speech_backend.currentData(), "pocket-tts")
        self.assertIn("Alba", page.speech_summary.text())
        self.assertNotIn("Model", page.speech_summary.text())
        self.assertFalse(
            any(
                widget is page.choose_narrator_button
                for widget, _ in page.validation_errors()
            )
        )
        before = page._base_settings()
        with patch("vntts.game_narrator_ui.GameNarratorDialog") as picker:
            picker.return_value.exec.return_value = QDialog.DialogCode.Rejected
            page.choose_narrator_button.click()
        self.assertEqual(page._base_settings(), before)
        page.speech_backend.setCurrentIndex(page.speech_backend.findData("moss-tts"))
        self.assertEqual(page._base_settings().tts_profile, "stable")
        wizard.deleteLater()

    def test_character_choice_keeps_manual_narrator_reference_in_setup(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "narrator.wav"
            reference.touch()
            original = AppSettings(
                tts_speaker_wav=str(reference),
            )
            candidate = original
            wizard = OnboardingWizard(original)
            with patch("vntts.game_narrator_ui.GameNarratorDialog") as picker:
                picker.return_value.exec.return_value = QDialog.DialogCode.Accepted
                picker.return_value.result_settings = candidate
                wizard.configuration_page.choose_narrator_button.click()
            draft = wizard.configuration_page._base_settings()
            self.assertEqual(draft.tts_speaker_wav, str(reference))
            wizard.deleteLater()

    def test_qwen_accepts_manual_narrator_without_transcript(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "narrator.wav"
            reference.touch()
            wizard = OnboardingWizard(
                AppSettings(speech_backend="qwen-tts", tts_speaker_wav=str(reference))
            )
            page = wizard.configuration_page
            self.assertFalse(
                any(
                    widget is page.choose_narrator_button
                    for widget, _ in page.validation_errors()
                )
            )
            wizard.deleteLater()

    def test_new_setup_defaults_to_window_capture_and_prompts_among_ready_models(self):
        with TemporaryDirectory() as directory:
            settings = load_app_settings(
                Path(directory) / "settings.json",
                environment={},
                default_capture_mode="window",
            )
        wizard = OnboardingWizard(settings)
        self.addCleanup(wizard.deleteLater)

        self.assertEqual(wizard.configuration_page.capture_mode.currentData(), "window")
        self.assertGreater(wizard.configuration_page.speech_backend.count(), 1)
        self.assertIsNone(wizard.configuration_page.speech_backend.currentData())
        self.assertIn("xtts", wizard.configuration_page.tts_model.text())
        self.assertEqual(wizard.configuration_page.tts_language.text(), "en")
        self.assertEqual(
            wizard.configuration_page.narrator_speaker.text(),
            "Claribel Dervla",
        )

    def test_macos_setup_can_change_shortcuts(self):
        with patch("vntts.onboarding_ui.sys.platform", "darwin"):
            wizard = OnboardingWizard(AppSettings())
            page = wizard.configuration_page
            self.assertTrue(page.read_hotkey.isEnabled())
            self.assertTrue(page.live_hotkey.isEnabled())
            page.read_hotkey.set_hotkey("<cmd>+j")
            self.assertEqual(page.hotkey_assignments()["Read once"], "<cmd>+j")
            wizard.deleteLater()

    def test_reading_allows_optional_captions_before_running_first_line(self):
        wizard = OnboardingWizard(AppSettings(), reading_setup=True)
        self.addCleanup(wizard.deleteLater)
        wizard.show_page(wizard.pages.index(wizard.calibration_page))
        requests = []
        wizard.test_requested.connect(requests.append)
        self.assertFalse(wizard.next_button.isEnabled())
        region = DialogRegion(0.1, 0.7, 0.8, 0.2)

        wizard.next_page(read_line=True)
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.calibration_page)
        self.assertEqual(requests, [])
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        wizard.calibration_page.finish_calibration(ReadingAreas(region, story, True))
        self.assertTrue(wizard.draft_settings.discover_text_layouts)

        self.assertTrue(wizard.calibration_page.isComplete())
        self.assertEqual(wizard.next_button.text(), "Read this line")
        self.assertTrue(wizard.next_button.isDefault())
        wizard.next_button.click()
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.test_page)
        self.assertEqual(requests, [wizard.draft_settings])
        self.assertTrue(requests[0].discover_text_layouts)
        self.assertTrue(wizard.test_page.running)
        self.assertFalse(wizard.finish_button.isEnabled())
        wizard.reject()
        self.assertTrue(wizard.test_page.cancelling)
        wizard.test_page.set_result(True, "Late preview result")
        self.assertFalse(wizard.test_page.successful)
        self.assertFalse(wizard.finish_button.isEnabled())
        wizard.test_page.button.click()
        self.assertEqual(requests, [wizard.draft_settings, wizard.draft_settings])
        wizard.test_page.set_result(True, "Read the dialogue")
        wizard.accept()
        self.assertTrue(wizard.settings().onboarding_completed)
        self.assertEqual(wizard.capture_regions(), (region, story))

    def test_new_setup_requires_confirmation_of_suggested_areas(self):
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        wizard = OnboardingWizard(
            AppSettings(),
            reading_setup=True,
            capture_region=dialogue,
            story_region=story,
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.calibration_page

        self.assertFalse(page.isComplete())
        self.assertEqual(wizard.capture_regions(), (None, None))
        wizard.test_page.set_result(True, "Old result")
        wizard.accept()
        self.assertIsNone(wizard.completed_settings)
        page.finish_calibration(ReadingAreas(dialogue, story, True))
        self.assertTrue(page.isComplete())
        self.assertFalse(wizard.test_page.successful)

    def test_setup_reuses_confirmed_areas_for_remembered_source(self):
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        wizard = OnboardingWizard(
            AppSettings(),
            reading_setup=True,
            remembered_capture_areas=lambda _mode, _title: (dialogue, story),
        )
        self.addCleanup(wizard.deleteLater)

        wizard._restore_capture_areas()

        self.assertTrue(wizard.calibration_page.isComplete())
        self.assertEqual(wizard.capture_regions(), (dialogue, story))

    def test_one_area_editor_and_summary_in_both_flows(self):
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                wizard = OnboardingWizard(AppSettings(), reading_setup=reading_setup)
                self.addCleanup(wizard.deleteLater)
                page = wizard.calibration_page
                wizard.show_page(wizard.pages.index(page))
                wizard.show()
                self.application.processEvents()

                self.assertFalse(page.status.isVisibleTo(wizard))
                self.assertIn("dialogue", page.summary.hint.text().lower())
                edit = page.summary.edit_button
                self.assertEqual(edit.text(), "Set reading areas…")
                self.assertEqual(page.findChildren(QPushButton), [edit])
                self.assertEqual(page.findChildren(QCheckBox), [])
                self.assertTrue(edit.isVisibleTo(wizard))
                self.assertTrue(edit.isDefault())
                self.assertFalse(page.summary.diagram.isVisibleTo(wizard))
                areas = ReadingAreas(dialogue, story, True)
                page.finish_calibration(areas)
                self.assertTrue(page.summary.diagram.isVisibleTo(wizard))
                self.assertEqual(page.summary.diagram.areas, areas)
                self.assertEqual(edit.text(), "Edit reading areas…")
                self.assertTrue(page.isComplete())
                self.assertFalse(page.status.isVisibleTo(wizard))
                self.assertFalse(edit.isDefault())
                self.assertTrue(wizard.next_button.isDefault())
                wizard.close()

    def test_area_summary_returns_after_cancel_and_source_change(self):
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                wizard = OnboardingWizard(
                    AppSettings(),
                    reading_setup=reading_setup,
                    remembered_capture_areas=lambda *_: (dialogue, story),
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.calibration_page
                wizard.show_page(wizard.pages.index(page))
                wizard.show()
                overlay = Mock()
                page.overlay = overlay
                page._overlay_closed(overlay)
                self.assertIn("dialogue", page.summary.hint.text().lower())
                self.assertFalse(page.status.isVisibleTo(wizard))
                self.assertFalse(page.summary.diagram.isVisibleTo(wizard))
                wizard._restore_capture_areas()
                self.assertTrue(page.isComplete())
                self.assertTrue(page.summary.diagram.isVisibleTo(wizard))
                wizard._restore_capture_areas(use_remembered=False)
                self.assertFalse(page.isComplete())
                self.assertIn("dialogue", page.summary.hint.text().lower())
                self.assertFalse(page.status.isVisibleTo(wizard))
                self.assertFalse(page.summary.diagram.isVisibleTo(wizard))
                wizard.close()

    def test_finish_requires_successful_end_to_end_test(self):
        wizard = OnboardingWizard(AppSettings(discover_text_layouts=True))
        self.addCleanup(wizard.deleteLater)

        wizard.accept()
        self.assertFalse(wizard.settings().onboarding_completed)

        wizard.test_page.set_result(True, "Read the dialogue")
        wizard.accept()
        self.assertFalse(wizard.settings().onboarding_completed)
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.7, 0.8, 0.2), DialogRegion(0.1, 0.2, 0.8, 0.7), True
            )
        )
        wizard.accept()
        self.assertFalse(wizard.settings().onboarding_completed)
        wizard.test_page.set_result(True, "Success")
        wizard.accept()

        self.assertTrue(wizard.settings().onboarding_completed)
        self.assertTrue(wizard.settings().discover_text_layouts)

    def test_running_end_to_end_test_guards_navigation_and_cancels_truthfully(self):
        wizard = OnboardingWizard(AppSettings())
        wizard.show_page(len(wizard.pages) - 1)
        cancelled = []
        wizard.cancel_requested.connect(lambda: cancelled.append(True))

        wizard.test_page.run_test()

        self.assertTrue(wizard.test_page.running)
        self.assertEqual(wizard.test_page.button.text(), "Cancel test")
        self.assertFalse(wizard.back_button.isEnabled())
        self.assertFalse(wizard.cancel_button.isEnabled())
        wizard.reject()
        self.assertEqual(cancelled, [True])
        self.assertTrue(wizard.test_page.running)
        self.assertEqual(wizard.test_page.button.text(), "Cancelling...")
        self.assertIn("Cancelling", wizard.test_page.status.text())

        wizard.test_page.set_result(False, "OCR-to-speech test cancelled.")
        self.assertFalse(wizard.test_page.running)
        self.assertTrue(wizard.back_button.isEnabled())
        self.assertTrue(wizard.cancel_button.isEnabled())
        wizard.deleteLater()

    def test_failed_test_can_be_retried_and_late_progress_cannot_replace_result(self):
        wizard = OnboardingWizard(AppSettings(), reading_setup=True)
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.7, 0.8, 0.2),
                DialogRegion(0.05, 0.1, 0.9, 0.8),
                True,
            )
        )
        wizard.show_page(len(wizard.pages) - 1)
        page = wizard.test_page
        for successful, message in ((False, "No dialogue"), (True, "Read a line")):
            page.button.click()
            self.assertTrue(page.running)
            self.assertTrue(page.error_notice.isHidden())
            page.set_phase(ReadingTestPhase.PLAYING)
            page.set_result(successful, message)
            self.assertTrue(page.progress.isHidden())
            self.assertTrue(page.button.isEnabled())
            self.assertEqual(wizard.finish_button.isEnabled(), successful)
            label = page.sample_text if successful else page.error_notice.label
            self.assertEqual(page.error_notice.isHidden(), successful)
            final_text = label.text()
            self.assertIn(message, final_text)
            page.set_phase(ReadingTestPhase.PLAYING)
            self.assertEqual(label.text(), final_text)
        wizard.deleteLater()

    def test_completed_line_is_literal_and_clears_when_retrying(self):
        wizard = OnboardingWizard(AppSettings(), reading_setup=True)
        self.addCleanup(wizard.deleteLater)
        wizard.show_page(len(wizard.pages) - 1)
        page = wizard.test_page
        message = "<b>Marcus</b>: Is this it?\nAudio: Prepared recording"
        page.set_result(True, message)
        self.assertFalse(page.sample.isHidden())
        self.assertEqual(page.sample_text.textFormat(), Qt.TextFormat.PlainText)
        self.assertEqual(page.sample_text.text(), message)
        self.assertNotIn(message, page.status.text())
        page.run_test()
        self.assertTrue(page.running)
        self.assertTrue(page.sample.isHidden())
        self.assertEqual(page.sample_text.text(), "")
        page.request_cancel()
        page.set_result(True, "Late line")
        self.assertTrue(page.sample.isHidden())
        self.assertEqual(page.sample_text.text(), "")

    def test_cancelled_test_ignores_late_updates_and_allows_retry(self):
        wizard = OnboardingWizard(AppSettings(), reading_setup=True)
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.7, 0.8, 0.2),
                DialogRegion(0.05, 0.1, 0.9, 0.8),
                True,
            )
        )
        wizard.show_page(len(wizard.pages) - 1)
        requests = []
        wizard.cancel_requested.connect(lambda: requests.append(True))
        page = wizard.test_page
        page.run_test()
        page.request_cancel()
        page.set_phase(ReadingTestPhase.PLAYING)
        page.request_cancel()
        self.assertEqual(requests, [True])
        self.assertIn("Cancelling", page.status.text())
        self.assertTrue(page.running)
        page.set_result(True, "A late completed recording")
        self.assertTrue(page.error_notice.isHidden())
        self.assertIn("cancelled", page.status.text())
        self.assertFalse(page.successful)
        self.assertFalse(wizard.finish_button.isEnabled())
        self.assertTrue(page.progress.isHidden())
        page.button.click()
        page.set_phase(ReadingTestPhase.PLAYING)
        self.assertIn("Playing", page.status.text())
        page.set_result(True, "Read on retry")
        self.assertTrue(wizard.finish_button.isEnabled())
        wizard.deleteLater()

    def test_primary_test_button_prepares_then_plays_and_cancels(self):
        wizard = OnboardingWizard(AppSettings(), reading_setup=True)
        wizard.show_page(len(wizard.pages) - 1)
        page = wizard.test_page
        caption = page.button.text()
        size = page.button.sizeHint()
        cancellations = []
        wizard.cancel_requested.connect(lambda: cancellations.append(True))
        page.button.click()
        self.assertEqual(page.button.property("playbackState"), "preparing")
        self.assertEqual(page.button.text(), "Cancel test")
        page.set_phase(ReadingTestPhase.PLAYING)
        self.assertEqual(page.button.property("playbackState"), "playing")
        self.assertEqual(page.button.text(), "Stop")
        self.assertEqual(page.button.accessibleName(), "Stop")
        page.button.click()
        self.assertEqual(cancellations, [True])
        self.assertEqual(page.button.property("playbackState"), "preparing")
        page.set_phase(ReadingTestPhase.PLAYING)
        self.assertEqual(page.button.property("playbackState"), "preparing")
        self.assertEqual(page.button.text(), "Cancelling...")
        self.assertFalse(page.button.isEnabled())
        page.set_result(False, "Cancelled")
        self.assertEqual(page.button.property("playbackState"), "idle")
        self.assertEqual(page.button.text(), caption)
        self.assertEqual(page.button.sizeHint(), size)
        page.set_phase(ReadingTestPhase.PLAYING)
        self.assertEqual(page.button.property("playbackState"), "idle")
        wizard.deleteLater()

    def test_new_calibration_invalidates_previous_test_and_reuses_selected_region(self):
        wizard = OnboardingWizard(AppSettings(), reading_setup=True)
        first = DialogRegion(0.1, 0.2, 0.4, 0.16)
        changed = DialogRegion(0.1, 0.4, 0.4, 0.2)
        scene = DialogRegion(0.05, 0.1, 0.9, 0.8)
        wizard.calibration_page.finish_calibration(ReadingAreas(first, scene, True))
        wizard.show_page(len(wizard.pages) - 1)
        wizard.test_page.set_result(True, "Spoke from first area")
        wizard.previous_page()
        wizard.calibration_page.finish_calibration(ReadingAreas(changed, scene, True))
        self.assertEqual(wizard.calibration_page.capture_region, changed)
        wizard.next_page()
        self.assertFalse(wizard.test_page.successful)
        self.assertFalse(wizard.finish_button.isEnabled())
        self.assertEqual(wizard.test_page.status.text(), "")
        self.assertTrue(wizard.test_page.sample.isHidden())
        self.assertEqual(wizard.test_page.sample_text.text(), "")
        self.assertEqual(wizard.test_page.button.text(), "Read this line")
        wizard.test_page.set_result(True, "Spoke from changed area")
        wizard.previous_page()
        wizard.calibration_page.finish_calibration(ReadingAreas(changed, scene, True))
        wizard.next_page()
        self.assertTrue(wizard.finish_button.isEnabled())
        wizard.deleteLater()

    def test_long_test_error_remains_reachable_without_covering_navigation(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                wizard = OnboardingWizard(AppSettings(), reading_setup=reading_setup)
                wizard.show_page(len(wizard.pages) - 1)
                font = QFont(wizard.font())
                font.setPointSize(22)
                wizard.setFont(font)
                wizard.resize(560, 440)
                message = "<b>Missing voice</b> " + "long/path/" * 100 + " END"
                wizard.test_page.set_result(False, message)
                wizard.show()
                self.application.processEvents()
                scroll = wizard.stack.currentWidget()
                self.assertIsInstance(scroll, QScrollArea)
                self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
                self.assertEqual(
                    wizard.test_page.error_notice.label.textFormat(),
                    Qt.TextFormat.PlainText,
                )
                self.assertEqual(wizard.test_page.error_notice.label.text(), message)
                for button in (
                    wizard.back_button,
                    wizard.cancel_button,
                    wizard.finish_button,
                ):
                    self.assertTrue(button.isVisibleTo(wizard))
                    self.assertTrue(
                        wizard.rect().contains(
                            button.mapTo(wizard, button.rect().bottomRight())
                        )
                    )
                scroll.ensureWidgetVisible(wizard.test_page.button)
                self.application.processEvents()
                self.assertTrue(
                    scroll.viewport()
                    .rect()
                    .contains(
                        wizard.test_page.button.mapTo(
                            scroll.viewport(), wizard.test_page.button.rect().center()
                        )
                    )
                )
                wizard.close()
                wizard.deleteLater()

    def test_setup_messages_keep_literal_text_and_keyboard_copy(self):
        message = "<b>Voice</b> & missing.wav\n" + "long/path/" * 100 + "END"
        for reading_setup in (False, True):
            for page_name in (
                ("calibration_page", "test_page")
                if reading_setup
                else ("diagnostics_page", "test_page")
            ):
                with self.subTest(reading_setup=reading_setup, page=page_name):
                    wizard = OnboardingWizard(
                        AppSettings(), reading_setup=reading_setup
                    )
                    if wizard.diagnostics_page is not None:
                        wizard.diagnostics_page.runner.start = Mock()
                    page = getattr(wizard, page_name)
                    wizard.show_page(wizard.pages.index(page))
                    page.status.setText(message)
                    wizard.show()
                    label = page.status
                    label.setFocus()
                    QTest.keySequence(
                        label, QKeySequence(QKeySequence.StandardKey.SelectAll)
                    )
                    QTest.keySequence(
                        label, QKeySequence(QKeySequence.StandardKey.Copy)
                    )
                    self.assertEqual(self.application.clipboard().text(), message)
                    for other in (
                        *(
                            (
                                wizard.diagnostics_page.status,
                                wizard.diagnostics_page.remediation_reason,
                            )
                            if wizard.diagnostics_page
                            else ()
                        ),
                        wizard.calibration_page.status,
                        wizard.test_page.status,
                        wizard.configuration_page.validation_summary,
                    ):
                        self.assertEqual(other.textFormat(), Qt.TextFormat.PlainText)
                    wizard.close()
                    wizard.deleteLater()

    def test_incomplete_game_selection_disables_next_and_highlights_refresh(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", game_window_title="Game"),
            reading_setup=True,
        )
        wizard.show()
        self.assertTrue(wizard.next_button.isEnabled())
        wizard.configuration_page.game_window.setCurrentText("")
        self.assertFalse(wizard.next_button.isEnabled())
        self.assertFalse(wizard.next_button.isDefault())
        self.assertTrue(wizard.configuration_page.refresh_button.isDefault())
        font = QFont(wizard.font())
        font.setPointSize(22)
        wizard.setFont(font)
        self.assertEqual(
            wizard.configuration_page.validation_summary.font().pointSize(), 22
        )
        self.assertTrue(
            wizard.configuration_page.configuration_scroll.isAncestorOf(
                wizard.configuration_page.validation_summary
            )
        )
        wizard.configuration_page.game_window.setCurrentText("Another game")
        self.assertTrue(wizard.next_button.isEnabled())
        self.assertTrue(wizard.next_button.isDefault())
        wizard.close()
        wizard.deleteLater()

    def test_default_action_follows_current_step_without_bypassing_test(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", game_window_title="Game"),
            reading_setup=True,
        )
        self.enterContext(patch.object(wizard.calibration_page, "calibrate"))
        wizard.show()
        self.assertTrue(wizard.next_button.isDefault())
        QTest.keyClick(wizard, Qt.Key.Key_Return)
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.calibration_page)
        self.assertTrue(wizard.calibration_page.summary.edit_button.isDefault())
        wizard.calibration_page.finish_calibration(
            ReadingAreas(DialogRegion(0.1, 0.2, 0.4, 0.16), None, False)
        )
        self.assertFalse(wizard.calibration_page.summary.edit_button.isDefault())
        self.assertTrue(wizard.next_button.isEnabled())
        self.assertTrue(wizard.next_button.isDefault())
        self.assertEqual(wizard.next_button.text(), "Read this line")
        requests = []
        wizard.test_requested.connect(requests.append)
        QTest.keyClick(wizard, Qt.Key.Key_Return)
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.test_page)
        self.assertEqual(len(requests), 1)
        self.assertFalse(wizard.test_page.button.isDefault())
        QTest.keyClick(wizard, Qt.Key.Key_Return)
        self.assertEqual(len(requests), 1)
        wizard.test_page.set_result(False, "Try again")
        self.assertTrue(wizard.test_page.button.isDefault())
        wizard.test_page.run_test()
        wizard.test_page.set_result(True, "Read one line")
        self.assertTrue(wizard.finish_button.isDefault())
        self.assertFalse(wizard.test_page.button.isDefault())
        QTest.keyClick(wizard, Qt.Key.Key_Return)
        self.assertEqual(wizard.result(), QDialog.DialogCode.Accepted)
        wizard.deleteLater()

    def test_configuration_gives_text_fields_room_to_expand(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.configuration_page

        self.assertTrue(page.configuration_scroll.widgetResizable())
        self.assertEqual(wizard.minimumWidth(), 520)
        self.assertEqual(wizard.minimumHeight(), 420)
        self.assertEqual(page.window_layout.stretch(0), 1)
        self.assertEqual(page.manifest_layout.stretch(0), 1)
        self.assertGreaterEqual(page.refresh_button.minimumWidth(), 120)
        self.assertGreaterEqual(page.browse_manifest_button.minimumWidth(), 120)
        self.assertEqual(
            page.manage_assets_button.sizePolicy().horizontalPolicy(),
            QSizePolicy.Policy.Expanding,
        )
        wizard.deleteLater()

    def test_step_progress_and_navigation_are_keyboard_accessible(self):
        wizard = OnboardingWizard(AppSettings())
        wizard.show()
        wizard.next_button.setFocus()

        self.assertEqual(wizard.step_label.text(), "Step 1 of 5")
        self.assertTrue(wizard.step_label.accessibleName())
        QTest.keyClick(wizard.next_button, Qt.Key.Key_Return)

        self.assertEqual(wizard.current_page_index, 1)
        self.assertEqual(wizard.step_label.text(), "Step 2 of 5")
        wizard.deleteLater()

    def test_heading_reflows_when_window_width_changes(self):
        application = QApplication.instance() or QApplication([])
        wizard = OnboardingWizard(AppSettings())
        self.addCleanup(wizard.deleteLater)
        wizard.page_title.setText("Configure your reading experience")

        def resize(width):
            wizard.resize(width, 700)
            application.processEvents()

        def assert_side_by_side():
            title = wizard.page_title.geometry()
            step = wizard.step_label.geometry()
            self.assertLess(title.right(), step.left())
            self.assertLessEqual(title.top(), step.bottom())
            self.assertLessEqual(step.top(), title.bottom())

        wizard.show()
        resize(1600)
        assert_side_by_side()
        resize(wizard.minimumWidth())
        assert_side_by_side()
        font = QFont(wizard.page_title.font())
        font.setPointSize(30)
        wizard.page_title.setFont(font)
        application.processEvents()
        application.processEvents()
        self.assertGreater(
            wizard.step_label.geometry().top(), wizard.page_title.geometry().bottom()
        )
        resize(1600)
        assert_side_by_side()

    def test_configuration_shortcut_errors_identify_each_empty_recorder(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.configuration_page
        page.capture_mode.setCurrentIndex(page.capture_mode.findData("screen"))
        page.live_hotkey.clear()

        self.assertEqual(
            page.validation_errors(),
            (
                (
                    page.live_hotkey,
                    "Keyboard shortcuts: Live reading: press a shortcut.",
                ),
            ),
        )
        page.read_hotkey.clear()
        self.assertEqual(
            [widget for widget, _ in page.validation_errors()],
            [page.read_hotkey, page.live_hotkey],
        )
        wizard.deleteLater()

    def test_incomplete_shortcuts_do_not_block_configuration_previews(self):
        original = AppSettings()
        wizard = OnboardingWizard(original)
        page = wizard.configuration_page
        page.capture_mode.setCurrentIndex(page.capture_mode.findData("screen"))
        page.live_hotkey.clear()
        self.assertEqual(
            [widget for widget, _ in page.update_validation_summary()],
            [page.live_hotkey],
        )
        with patch("vntts.game_narrator_ui.GameNarratorDialog") as picker:
            picker.return_value.exec.return_value = QDialog.DialogCode.Rejected
            page.choose_narrator()
            self.assertEqual(picker.call_args.args[0].live_hotkey, original.live_hotkey)
        with patch.object(page.model_setup, "open_catalog") as catalog:
            page.manage_assets()
            catalog.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "press a shortcut"):
            page.settings()
        with TemporaryDirectory() as directory:
            page.game_pack.setText(str(Path(directory) / "missing-pack.json"))
            self.assertIn(
                page.game_pack, [widget for widget, _ in page.validation_errors()]
            )
        page.game_pack.clear()
        page.read_hotkey.set_hotkey("<ctrl>+j")
        page.live_hotkey.set_hotkey("<ctrl>+k")
        self.assertEqual(page.settings().read_hotkey, "<ctrl>+j")
        self.assertEqual(page.settings().live_hotkey, "<ctrl>+k")
        wizard.deleteLater()

    def test_configuration_validation_lists_all_errors_and_focuses_first(self):
        wizard = OnboardingWizard(AppSettings(capture_mode="window"))
        page = wizard.configuration_page
        wizard.show_page(1)
        wizard.show()
        page.speech_backend.setCurrentIndex(page.speech_backend.findData("coqui-xtts"))
        page.tts_model.clear()
        page.ocr_language.clearEditText()
        page.tts_language.clear()
        page.terms.setChecked(False)

        self.assertFalse(page.validatePage())
        self.application.processEvents()

        self.assertIn("Select the game window", page.validation_summary.text())
        self.assertIn("Speech model", page.validation_summary.text())
        self.assertIn("OCR language", page.validation_summary.text())
        self.assertIn("TTS language", page.validation_summary.text())
        self.assertIn("XTTS license", page.validation_summary.text())
        self.assertTrue(page.game_window.hasFocus())

        page.capture_mode.setCurrentIndex(page.capture_mode.findData("screen"))
        page.speech_backend.setCurrentIndex(page.speech_backend.findData("pocket-tts"))
        page.ocr_language.set_code("eng")
        self.assertEqual(page.validation_summary.text(), "")
        self.assertTrue(page.validation_summary.isHidden())
        self.assertTrue(page.validatePage())
        wizard.deleteLater()

    def test_pocket_variant_selection_roundtrips_and_survives_missing_assets(self):
        small = "english_18m_2026-10"
        ready = {"pocket-tts": "Pocket TTS", small: "Pocket TTS 18M"}
        with patch(
            "vntts.model_download_ui.ModelSetup.ready_models", return_value=ready
        ):
            wizard = OnboardingWizard(
                AppSettings(
                    offline_speech_backend="moss-tts",
                    offline_tts_model="custom-moss.gguf",
                )
            )
            self.addCleanup(wizard.deleteLater)
            page = wizard.configuration_page
            for choice in (small, "pocket-tts", small):
                wizard.select_live_model(choice)
                selected = page._base_settings()
                self.assertEqual(selected.live_model_choice, choice)
                self.assertEqual(selected.offline_tts_model, "custom-moss.gguf")
                self.assertTrue(wizard.speech_model_ready())
            with patch.object(
                wizard.model_setup,
                "ready_models",
                return_value={"pocket-tts": "Pocket TTS"},
            ):
                page._refresh_speech_models()
                self.assertEqual(page.speech_backend.currentIndex(), -1)
                self.assertEqual(page._base_settings().tts_model, small)
                self.assertFalse(wizard.speech_model_ready())
            page._refresh_speech_models()
            self.assertEqual(page.speech_backend.currentData(), small)
            self.assertTrue(wizard.speech_model_ready())

    def test_configuration_defaults_pocket_to_public_presets_and_refreshes_setup(self):
        wizard = OnboardingWizard(AppSettings(speech_backend="pocket-tts"))
        page = wizard.configuration_page
        wizard.show_page(1)
        wizard.show()
        self.assertFalse(page.advanced_content.isVisibleTo(wizard))
        self.assertFalse(hasattr(page, "pocket_setup"))
        self.assertFalse(hasattr(page, "pocket_terms_label"))
        self.assertFalse(page.terms.isVisibleTo(wizard))
        self.assertEqual(page.manage_assets_button.text(), "Settings > Models")
        self.assertEqual(
            page.manage_assets_button.property("vnttsActionIcon"), "settings"
        )
        page.speech_backend.setCurrentIndex(page.speech_backend.findData("coqui-xtts"))
        self.assertEqual(
            page.manage_assets_button.text(),
            "Settings > Models",
        )
        self.assertEqual(
            page.manage_assets_button.property("vnttsActionIcon"), "settings"
        )
        page.speech_backend.setCurrentIndex(page.speech_backend.findData("pocket-tts"))

        self.assertFalse(hasattr(page.settings(), "pocket_gated_model_accepted"))
        wizard.deleteLater()

    def test_cancelled_narrator_picker_propagates_prepared_pocket_model(self):
        wizard = OnboardingWizard(AppSettings(speech_backend="pocket-tts"))
        page = wizard.configuration_page
        before = page._base_settings()
        ready = Mock()
        page.completeChanged.connect(ready)
        with patch("vntts.game_narrator_ui.GameNarratorDialog") as picker:
            picker.return_value.exec.return_value = QDialog.DialogCode.Rejected
            page.choose_narrator()
            with pocket_model_readiness(True):
                wizard.model_setup.pocket_cloning_installed.emit("pocket-tts")
        ready.assert_called()
        self.assertEqual(page._base_settings(), before)
        wizard.deleteLater()

    def test_configuration_scrolls_at_scaled_fonts(self):
        base_font = QApplication.font()
        base_size = base_font.pointSizeF() if base_font.pointSizeF() > 0 else 12.0
        for scale in (1.0, 1.5, 2.0):
            with self.subTest(scale=scale):
                font = QFont(base_font)
                font.setPointSizeF(base_size * scale)
                wizard = OnboardingWizard(AppSettings(capture_mode="window"))
                wizard.setFont(font)
                wizard.resize(520, 420)
                wizard.show_page(1)
                wizard.show()
                self.application.processEvents()

                page = wizard.configuration_page
                page._set_advanced_expanded(True)
                self.application.processEvents()
                self.assertTrue(page.validation_summary.isVisibleTo(wizard))
                self.assertTrue(page.configuration_scroll.isVisibleTo(wizard))
                self.assertGreater(
                    page.configuration_scroll.verticalScrollBar().maximum(), 0
                )
                self.assertTrue(wizard.next_button.isVisibleTo(wizard))

                wizard.close()
                wizard.deleteLater()

    def test_recommended_setup_hides_technical_fields_until_requested(self):
        wizard = OnboardingWizard(AppSettings(capture_mode="window"))
        wizard.show_page(1)
        wizard.show()
        self.application.processEvents()
        page = wizard.configuration_page

        self.assertTrue(page.game_window.isVisibleTo(wizard))
        self.assertFalse(page.game_pack.isVisibleTo(wizard))
        self.assertTrue(page.advanced_toggle.isVisibleTo(wizard))
        self.assertFalse(page.advanced_content.isVisibleTo(wizard))
        self.assertIn("Select your game and speech engine", page.subTitle())
        self.assertTrue(page.speech_backend.isVisibleTo(wizard))
        self.assertTrue(page.speech_summary.isVisibleTo(wizard))
        self.assertIn("Narrator: Alba", plain_label_text(page.speech_summary))

        page.advanced_toggle.click()

        self.assertTrue(page.advanced_content.isVisibleTo(wizard))
        self.assertTrue(page.game_pack.isVisibleTo(wizard))
        self.assertTrue(page.speech_backend.isVisibleTo(wizard))
        self.assertEqual(page.advanced_toggle.text(), "Advanced options")
        wizard.deleteLater()

    def test_recommended_setup_discloses_auto_advance_before_diagnostics(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", auto_advance_key="space")
        )
        wizard.show_page(1)
        wizard.show()
        self.application.processEvents()
        page = wizard.configuration_page

        self.assertLess(
            wizard.pages.index(page),
            wizard.pages.index(wizard.diagnostics_page),
        )
        self.assertTrue(page.auto_advance.isVisibleTo(wizard))
        self.assertTrue(page.auto_advance.isChecked())
        self.assertEqual(page.auto_advance.text(), "Auto advance after speech")
        self.assertIn("Select the game window", page.auto_advance_reason.text())

        permission_status = {"accessibility": False}
        with patch(
            "vntts.reading.auto_advance_policy.get_macos_permission_status",
            return_value=permission_status,
        ):
            page.game_window.select_window(WindowInfo(1, "Game", 42))
            self.assertTrue(page.auto_advance.isEnabled())
            self.assertIn("Grant Accessibility", page.auto_advance_reason.text())
            page.auto_advance.setChecked(False)
            self.assertTrue(page.auto_advance_reason.isHidden())
            self.assertFalse(page.settings().auto_advance_enabled)
            page.auto_advance.setChecked(True)
            self.assertTrue(page.settings().auto_advance_enabled)
            permission_status["accessibility"] = True
            with patch("vntts.onboarding_ui.MacOSPermissionsDialog"):
                page.open_macos_permissions()
            self.assertTrue(page.auto_advance_reason.isHidden())

        page.capture_mode.setCurrentIndex(page.capture_mode.findData("screen"))

        self.assertFalse(page.auto_advance.isEnabled())
        self.assertTrue(page.auto_advance.isChecked())
        self.assertFalse(page.auto_advance_reason.isHidden())
        self.assertIn("selected game window", page.auto_advance_reason.text())
        self.assertTrue(page.settings().auto_advance_enabled)
        self.assertIn("Saved preference: on", page.auto_advance_reason.text())
        page.capture_mode.setCurrentIndex(page.capture_mode.findData("window"))
        self.assertTrue(page.auto_advance.isChecked())
        self.assertTrue(page.auto_advance.isEnabled())
        wizard.deleteLater()

    def test_window_discovery_requires_selection_and_preserves_cleared_selection(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                wizard = OnboardingWizard(
                    AppSettings(capture_mode="window"),
                    reading_setup=reading_setup,
                    window_loader=lambda: (
                        WindowInfo(1, "Unrelated window", 42),
                        WindowInfo(2, "Reverse: 1999", 42),
                    ),
                    auto_discover_windows=True,
                )
                try:
                    wizard.show_page(0 if reading_setup else 1)
                    page = wizard.configuration_page
                    self.assertEqual(page.game_window.count(), 2)
                    self.assertEqual(page.game_window.currentText(), "")
                    self.assertFalse(page.isComplete())
                    self.assertFalse(wizard.next_button.isEnabled())

                    page.game_window.setCurrentIndex(1)
                    page.refresh_windows()
                    self.assertEqual(page.game_window.currentText(), "Reverse: 1999")
                    self.assertTrue(wizard.next_button.isEnabled())

                    page.game_window.setCurrentText("")
                    page.refresh_windows()
                    self.assertEqual(page.game_window.currentText(), "")
                    self.assertFalse(page.isComplete())
                    self.assertFalse(wizard.next_button.isEnabled())
                finally:
                    wizard.deleteLater()

    def test_window_discovery_runs_on_entry_and_preserves_manual_title(self):
        loaded = []

        def windows():
            loaded.append(True)
            return (
                WindowInfo(2, "Reverse: 1999", 42),
                WindowInfo(3, "Another window", 42),
            )

        wizard = OnboardingWizard(
            AppSettings(
                capture_mode="window", game_window_title="My manual game title"
            ),
            window_loader=windows,
            auto_discover_windows=True,
        )

        wizard.show_page(1)

        page = wizard.configuration_page
        self.assertEqual(loaded, [True])
        self.assertEqual(page.game_window.currentText(), "My manual game title")
        self.assertEqual(page.game_window.count(), 2)
        self.assertNotIn("game window", page.validation_summary.text().lower())
        wizard.deleteLater()

    def test_refresh_does_not_substitute_a_window_with_the_same_title(self):
        first = WindowInfo(10, "Game", 100)
        chosen = WindowInfo(20, "Game", 200)
        windows = Mock(return_value=[first, chosen])
        wizard = OnboardingWizard(
            AppSettings(
                capture_mode="window",
                game_window_title="Game",
                story_index="game.jsonl",
            ),
            reading_setup=True,
            auto_discover_windows=True,
            window_loader=windows,
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.configuration_page
        picker = page.game_window
        picker.setCurrentIndex(picker.find_window(chosen))
        windows.return_value = [replace(chosen, minimized=True), first]
        page.refresh_windows()
        self.assertEqual(picker.selected_window().identity, chosen.identity)
        self.assertTrue(wizard.next_button.isEnabled())
        self.assertEqual(page.settings().story_index, "game.jsonl")

        windows.return_value = [first]
        page.refresh_windows()
        self.assertEqual(picker.selected_text(), "")
        self.assertIsNone(page.settings().story_index)
        self.assertIn("unavailable", page.validation_summary.text())
        self.assertFalse(wizard.next_button.isEnabled())
        windows.side_effect = OSError("Permission denied")
        page.refresh_windows()
        self.assertIn("exact window title", page.validation_summary.text())
        QTest.keyClicks(picker.lineEdit(), "My exact title")
        self.assertEqual(page.settings().game_window_title, "My exact title")
        self.assertTrue(wizard.next_button.isEnabled())

    def test_window_warning_tracks_discovery_and_selection_in_both_flows(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                windows = Mock(side_effect=OSError("Permission denied"))
                wizard = OnboardingWizard(
                    AppSettings(capture_mode="window"),
                    reading_setup=reading_setup,
                    window_loader=windows,
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.configuration_page
                wizard.show_page(wizard.pages.index(page))
                wizard.show()
                page.refresh_windows()
                self.assertFalse(page.validation_notice.isHidden())
                message = page.validation_summary.text().lower()
                self.assertIn("window", message)
                self.assertIn("exact window title", message)
                self.assertEqual(message.count("exact window title"), 1)

                windows.side_effect = None
                windows.return_value = [WindowInfo(1, "Game", 42)]
                page.refresh_windows()
                self.assertIn("window", page.validation_summary.text().lower())
                page.game_window.setCurrentIndex(
                    page.game_window.find_window(windows.return_value[0])
                )
                self.assertNotIn("game window", page.validation_summary.text().lower())
                page.game_window.setCurrentText("")
                self.assertIn("window", page.validation_summary.text().lower())
                page.capture_mode.setCurrentIndex(page.capture_mode.findData("screen"))
                self.assertNotIn("game window", page.validation_summary.text().lower())
                wizard.close()

    def test_switching_between_same_title_windows_requires_fresh_calibration(self):
        first, second = (WindowInfo(handle, "Game", 100) for handle in (10, 20))
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        story = DialogRegion(0.05, 0.1, 0.9, 0.85)
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", game_window_title="Game"),
            reading_setup=True,
            auto_discover_windows=True,
            initial_window=first,
            window_loader=lambda: [first, second],
            remembered_capture_areas=lambda *_: (dialogue, story),
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.calibration_page
        page.finish_calibration(ReadingAreas(dialogue, story, True))
        page._capture_binding = wizard.capture_binding()
        with patch("vntts.onboarding_ui.show_calibration_overlay") as show:
            page._capture_finished((None, Image.new("RGB", (100, 100))), None)
            save_first_frame = show.call_args.kwargs["save_areas"]
            page._overlay_closed(show.return_value)
        wizard.test_page.set_result(True, "First window")
        picker = wizard.configuration_page.game_window
        picker.setCurrentIndex(picker.find_window(second))
        wizard.next_page()

        self.assertEqual(wizard.draft_window, second)
        self.assertEqual(wizard.capture_regions(), (None, None))
        self.assertFalse(wizard.test_page.successful)
        with self.assertRaisesRegex(ValueError, "selected game changed"):
            save_first_frame(ReadingAreas(dialogue, story, True))

    def test_game_pack_is_applied_as_one_verified_configuration(self):
        def apply(settings, path=None):
            return settings.updated(
                game_pack=path or settings.game_pack,
                story_index="pack/story-index.jsonl",
                live_sequence_plan="pack/live-sequence.json",
                voice_manifest="pack/voices.json",
                generated_audio_manifest="pack/generated.json",
            )

        wizard = OnboardingWizard(AppSettings())
        page = wizard.configuration_page
        page.game_window.setCurrentText("Reverse: 1999")
        with patch("vntts.onboarding_ui.apply_game_pack", side_effect=apply):
            page.game_pack.setText("pack/game-pack.json")
            self.assertTrue(page.validatePage())

        self.assertEqual(wizard.draft_settings.game_pack, "pack/game-pack.json")
        self.assertEqual(
            wizard.draft_settings.live_sequence_plan,
            "pack/live-sequence.json",
        )
        self.assertEqual(wizard.draft_settings.voice_manifest, "pack/voices.json")
        wizard.deleteLater()

    def test_window_filter_keeps_game_content_until_selection_is_committed(self):
        first = WindowInfo(1, "First game", 42)
        second = WindowInfo(2, "Second game", 42)
        settings = AppSettings(
            capture_mode="window",
            game_window_title=first.title,
            story_index="first.jsonl",
        )
        remembered = Mock(
            return_value=settings.updated(story_index="second.jsonl").game_content()
        )
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                wizard = OnboardingWizard(
                    settings,
                    reading_setup=reading_setup,
                    window_loader=lambda: (first, second),
                    auto_discover_windows=True,
                    remembered_game_content=remembered,
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.configuration_page
                picker = page.game_window
                wizard.show_page(0 if reading_setup else 1)
                remembered.reset_mock()
                picker.lineEdit().selectAll()
                QTest.keyClicks(picker.lineEdit(), "Second")
                self.assertEqual(page.settings().story_index, "first.jsonl")
                self.assertIsNone(page.settings().game_window_title)
                remembered.assert_not_called()
                picker.hidePopup()
                self.assertEqual(page.settings().game_window_title, first.title)
                picker.select_window(second)
                self.assertEqual(page.settings().story_index, "second.jsonl")
                remembered.assert_called_once_with("window", second.title)
                wizard.close()

    def test_capture_selection_keeps_game_content_with_its_window(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first_pack, *_ = write_synthetic_game_pack(
                root / "first", include_sequence=True
            )
            second_pack, *_ = write_synthetic_game_pack(
                root / "second", include_sequence=True
            )
            first = apply_game_pack(
                AppSettings(
                    capture_mode="window",
                    game_window_title="First",
                    live_speaker_corpus=str(first_pack.parent / "story-index.jsonl"),
                ),
                str(first_pack),
            )
            second = apply_game_pack(
                first.updated(game_window_title="Second"), str(second_pack)
            )

            def content(settings):
                return {
                    name: getattr(settings, name)
                    for name in (*content_path_setting_names, "live_sequence_mode")
                }

            empty = {
                **dict.fromkeys(content_path_setting_names),
                "live_sequence_mode": "off",
            }
            for reading_setup in (False, True):
                with self.subTest(reading_setup=reading_setup):
                    wizard = OnboardingWizard(
                        first,
                        reading_setup=reading_setup,
                        remembered_game_content=lambda _mode, title: (
                            content(second) if title == "Second" else empty
                        ),
                    )
                    page = wizard.configuration_page
                    page.game_window.setCurrentText("Unconfigured")
                    self.assertEqual(content(page.settings()), empty)
                    self.assertEqual(page.game_pack.text(), "")
                    page.game_window.setCurrentText("Second")
                    self.assertEqual(content(page.settings()), content(second))
                    self.assertEqual(page.game_pack.text(), second.game_pack)
                    page.game_window.setCurrentText("First")
                    self.assertEqual(content(page.settings()), content(first))
                    self.assertEqual(page.game_pack.text(), first.game_pack)
                    if not reading_setup:
                        page.game_pack.clear()
                        cleared = {
                            **empty,
                            "live_speaker_corpus": first.live_speaker_corpus,
                        }
                        self.assertEqual(content(page.settings()), cleared)
                        page.game_window.setCurrentText("Second")
                        page.game_window.setCurrentText("First")
                        self.assertEqual(content(page.settings()), cleared)
                    wizard.deleteLater()

    def test_clearing_pack_keeps_separately_configured_components(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack, *_ = write_synthetic_game_pack(root / "pack")
            external_pack, *_ = write_synthetic_game_pack(
                root / "external", include_sequence=True
            )
            external = apply_game_pack(AppSettings(), str(external_pack))
            settings = apply_game_pack(AppSettings(), str(pack)).updated(
                capture_mode="window",
                game_window_title="Game",
                voice_manifest=external.voice_manifest,
                live_sequence_plan=external.live_sequence_plan,
                live_sequence_mode="audio-manual",
                generated_audio_manifest=external.generated_audio_manifest,
                live_speaker_corpus=external.story_index,
            )
            wizard = OnboardingWizard(settings)
            page = wizard.configuration_page
            expected = {
                **settings.game_content(),
                "game_pack": None,
                "story_index": None,
            }
            with patch(
                "vntts.onboarding_ui.game_pack_component_paths",
                wraps=game_pack_component_paths,
            ) as components:
                page.game_pack.clear()
                self.assertEqual(page.settings().game_content(), expected)
                self.assertEqual(page.settings().game_content(), expected)
                components.assert_called_once_with(settings.game_pack)
            wizard.deleteLater()

    def test_invalid_game_pack_stays_on_configuration_with_plain_error(self):
        wizard = OnboardingWizard(AppSettings())
        wizard.show_page(1)
        page = wizard.configuration_page
        page.game_window.setCurrentText("Reverse: 1999")
        with patch(
            "vntts.onboarding_ui.apply_game_pack",
            side_effect=GamePackError("checksum changed"),
        ):
            page.game_pack.setText("broken/game-pack.json")
            self.assertFalse(page.validatePage())

        self.assertIn("Game pack: checksum changed", page.validation_summary.text())
        self.assertEqual(wizard.current_page_index, 1)
        wizard.deleteLater()

    def test_diagnostics_page_is_async_cancellable_and_stale_safe(self):

        diagnostics = Mock()
        diagnostics.run.return_value = (DiagnosticResult("Capture", "ok", "Ready"),)
        wizard = OnboardingWizard(AppSettings(), diagnostics=diagnostics)
        pool = ManualThreadPool()
        wizard.diagnostics_page.runner.thread_pool = pool

        wizard.show_page(2)
        self.assertTrue(wizard.diagnostics_page.runner.active)
        self.assertFalse(wizard.next_button.isEnabled())
        self.assertEqual(wizard.diagnostics_page.results.count(), 0)

        wizard.diagnostics_page.cancel_checks()
        pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertEqual(wizard.diagnostics_page.results.count(), 0)
        self.assertIn("cancelled", wizard.diagnostics_page.status.text().casefold())

        wizard.diagnostics_page.start_checks()
        pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertTrue(wizard.diagnostics_page.complete)
        self.assertTrue(wizard.next_button.isEnabled())
        self.assertEqual(wizard.diagnostics_page.results.count(), 1)
        wizard.deleteLater()

    def test_diagnostics_selects_first_error_and_opens_advanced_setup(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.diagnostics_page

        page._checks_finished(
            (
                DiagnosticResult("Capture", "ok", "Ready"),
                DiagnosticResult(
                    "Speech runtime",
                    "error",
                    "Pocket runtime is missing",
                    "settings",
                ),
            ),
            None,
        )

        self.assertEqual(page.results.currentRow(), 1)
        self.assertEqual(page.remediation_button.text(), "Open setup options")
        self.assertEqual(
            page.remediation_button.property("vnttsActionIcon"), "settings"
        )
        page.remediation_button.click()
        self.assertEqual(wizard.current_page_index, 1)
        self.assertTrue(wizard.configuration_page.advanced_toggle.isChecked())
        wizard.deleteLater()

    def test_voice_issue_opens_the_voice_picker(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.diagnostics_page
        page._checks_finished(
            (
                DiagnosticResult(
                    "Character voices", "warning", "Missing recording", "voices"
                ),
            ),
            None,
        )
        self.assertEqual(page.remediation_button.text(), "Open Voices")
        with patch.object(wizard.configuration_page, "choose_narrator") as choose:
            page.remediation_button.click()
            self.application.processEvents()
            choose.assert_called_once_with()
        wizard.deleteLater()

    def test_capture_retry_preserves_checks_and_selected_window(self):
        for changed_settings in (False, True):
            with self.subTest(changed_settings=changed_settings):
                diagnostics = OnboardingDiagnostics()
                original = (
                    DiagnosticResult("Capture component", "ok", "Ready"),
                    DiagnosticResult(
                        "Capture source", "error", "Unlock screen", "retry-capture"
                    ),
                    DiagnosticResult(
                        "Audio output", "error", "Connect speakers", "external-audio"
                    ),
                )
                diagnostics.prepare_and_run = Mock(return_value=original)
                diagnostics._check_capture_source = Mock(
                    return_value=DiagnosticResult("Capture source", "ok", "Game")
                )
                wizard = OnboardingWizard(
                    AppSettings(game_window_title="Game"),
                    diagnostics=diagnostics,
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.diagnostics_page
                pool = ManualThreadPool()
                page.runner.thread_pool = pool
                wizard.show_page(wizard.pages.index(page))
                pool.run_next()
                self.application.processEvents()
                self.assertEqual(page.remediation_button.text(), "Retry capture")
                if changed_settings:
                    wizard.draft_settings = wizard.draft_settings.updated(
                        game_window_title="Other"
                    )
                page.remediation_button.click()
                self.assertIs(wizard.pages[wizard.current_page_index], page)
                self.assertFalse(page.isComplete())
                self.assertTrue(page.remediation_button.isHidden())
                pool.run_next()
                self.application.processEvents()
                if changed_settings:
                    self.assertEqual(diagnostics.prepare_and_run.call_count, 2)
                    diagnostics._check_capture_source.assert_not_called()
                else:
                    diagnostics.prepare_and_run.assert_called_once()
                    self.assertEqual(
                        diagnostics._check_capture_source.call_args.args[
                            0
                        ].game_window_title,
                        "Game",
                    )
                    self.assertEqual(page.diagnostic_results[1].status, "ok")
                    self.assertIs(page.diagnostic_results[2], original[2])
                    self.assertFalse(page.isComplete())

    def test_runtime_preparation_has_progress_retry_and_cancellable_stale_results(self):

        diagnostics = OnboardingDiagnostics()
        diagnostics.prepare_and_run = Mock(
            side_effect=[
                RuntimeError("Download interrupted"),
                (DiagnosticResult("Runtime", "ok", "Ready"),),
            ]
        )
        wizard = OnboardingWizard(AppSettings(), diagnostics=diagnostics)
        page = wizard.diagnostics_page
        pool = ManualThreadPool()
        page.runner.thread_pool = pool
        wizard.show_page(2)
        first = page.cancellation
        page.runtime_progress.emit(first, "Downloading locked speech dependencies...")
        self.assertIn("Downloading", page.status.text())
        self.assertFalse(wizard.next_button.isEnabled())
        self.assertFalse(page.retry_button.isEnabled())
        self.assertTrue(page.cancel_button.isEnabled())
        pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertIn("Download interrupted", page.status.text())
        self.assertTrue(page.retry_button.isEnabled())
        page.retry_button.click()
        self.assertTrue(first.is_set())
        page.runtime_progress.emit(first, "Stale download status")
        self.assertNotIn("Stale", page.status.text())
        second = page.cancellation
        wizard.reject()
        self.assertTrue(second.is_set())
        pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertFalse(page.complete)
        self.assertIn("cancelled", page.status.text().lower())
        wizard.deleteLater()

    def test_first_moss_install_waits_for_explicit_action(self):

        diagnostics = OnboardingDiagnostics()
        diagnostics.moss_installation_space = Mock(
            return_value=(9_100_000_000, 9_300_000_000, 20_000_000_000)
        )
        diagnostics.prepare_and_run = Mock(
            return_value=(DiagnosticResult("Runtime", "ok", "Ready"),)
        )
        wizard = OnboardingWizard(
            AppSettings(speech_backend="moss-tts"), diagnostics=diagnostics
        )
        page = wizard.diagnostics_page
        pool = ManualThreadPool()
        page.runner.thread_pool = pool

        wizard.show_page(2)

        self.assertEqual(pool.tasks, [])
        self.assertFalse(page.install_moss_button.isHidden())
        self.assertTrue(page.install_moss_button.isEnabled())
        self.assertTrue(page.install_moss_button.isDefault())
        self.assertIn("9.1 GB download", page.status.text())
        self.assertIn("20.0 GB", page.status.text())

        page.install_moss_button.click()
        pool.tasks.pop().run()
        self.application.processEvents()

        self.assertTrue(page.complete)
        self.assertTrue(
            diagnostics.prepare_and_run.call_args.kwargs["allow_moss_download"]
        )
        wizard.deleteLater()

    def test_moss_install_space_can_be_refreshed(self):
        diagnostics = OnboardingDiagnostics()
        diagnostics.moss_installation_space = Mock(
            side_effect=[
                (9_100_000_000, 9_300_000_000, 8_000_000_000),
                (9_100_000_000, 9_300_000_000, 20_000_000_000),
            ]
        )
        wizard = OnboardingWizard(
            AppSettings(speech_backend="moss-tts"), diagnostics=diagnostics
        )
        page = wizard.diagnostics_page

        wizard.show_page(2)
        self.assertFalse(page.install_moss_button.isEnabled())
        self.assertEqual(page.retry_button.text(), "Refresh disk space")

        page.retry_button.click()

        self.assertTrue(page.install_moss_button.isEnabled())
        self.assertIn("20.0 GB", page.status.text())
        wizard.deleteLater()

    def test_corrupt_moss_install_can_be_explicitly_repaired(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.diagnostics_page

        page._checks_finished(
            (), MossCppInstallRequired(4_600_000_000, 4_800_000_000, 9_000_000_000)
        )

        self.assertFalse(page.install_moss_button.isHidden())
        self.assertTrue(page.install_moss_button.isEnabled())
        self.assertIn("4.6 GB download", page.status.text())
        wizard.deleteLater()

    def test_diagnostics_explains_external_dependency_installation(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.diagnostics_page
        page._checks_finished(
            (
                DiagnosticResult(
                    "Tesseract OCR",
                    "error",
                    "Tesseract library was not found",
                ),
            ),
            None,
        )

        self.assertEqual(page.remediation_button.text(), "Show installation help")
        self.assertEqual(
            page.remediation_button.property("vnttsActionIcon"), "circle-help"
        )
        page.remediation_button.click()

        self.assertIn("Requirements section", page.remediation_reason.text())
        self.assertFalse(page.remediation_button.isEnabled())
        wizard.deleteLater()

    def test_capture_installation_guidance_has_no_inert_help_action(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.diagnostics_page
        instruction = "From the project directory run: uv run --no-project python scripts/build.py"
        page._checks_finished(
            (
                DiagnosticResult(
                    "Capture component",
                    "error",
                    instruction,
                    "external-capture-runtime",
                ),
            ),
            None,
        )
        self.assertEqual(page.remediation_reason.text(), instruction)
        self.assertTrue(page.remediation_button.isHidden())
        wizard.deleteLater()

    def test_first_run_journey_needs_only_game_window_before_guided_test(self):

        diagnostics = Mock()
        diagnostics.run.return_value = (
            DiagnosticResult("Capture", "ok", "Game window is ready"),
            DiagnosticResult("Speech", "ok", "Pocket speech is ready"),
        )
        wizard = OnboardingWizard(
            AppSettings(),
            diagnostics=diagnostics,
            window_loader=lambda: (WindowInfo(2, "Reverse: 1999", 42),),
            auto_discover_windows=True,
        )
        pool = ManualThreadPool()
        wizard.diagnostics_page.runner.thread_pool = pool
        test_requests = []
        wizard.test_requested.connect(test_requests.append)

        wizard.next_page()
        self.assertEqual(wizard.current_page_index, 1)
        self.assertEqual(wizard.configuration_page.game_window.currentText(), "")
        wizard.configuration_page.game_window.setCurrentText("Reverse: 1999")
        self.assertEqual(
            wizard.configuration_page.game_window.currentText(),
            "Reverse: 1999",
        )
        self.assertFalse(wizard.configuration_page.advanced_content.isVisible())

        wizard.next_page()
        self.assertEqual(wizard.current_page_index, 2)
        pool.tasks.pop().run()
        self.application.processEvents()
        self.assertTrue(wizard.diagnostics_page.complete)

        wizard.next_page()
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.2, 0.4, 0.16),
                DialogRegion(0.05, 0.1, 0.8, 0.8),
                True,
            )
        )
        wizard.next_page()
        wizard.test_page.button.click()
        self.assertEqual(len(test_requests), 1)
        wizard.test_page.set_result(True, "Recognized and spoke the visible line.")
        self.assertEqual(wizard.finish_button.text(), "Finish setup")
        self.assertTrue(wizard.finish_button.isDefault())
        self.assertTrue(wizard.finish_button.isEnabled())
        self.assertIn("Prepare offline audio", wizard.test_page.status.text())
        self.assertIn("Start reading", wizard.test_page.status.text())
        self.assertEqual(wizard.test_page.button.text(), "Run OCR-to-speech test")
        wizard.finish_button.click()

        self.assertTrue(wizard.settings().onboarding_completed)
        self.assertEqual(wizard.settings().game_window_title, "Reverse: 1999")
        self.assertEqual(wizard.settings().speech_backend, "pocket-tts")
        wizard.deleteLater()

    def test_composite_configuration_fields_have_accessible_labels(self):
        wizard = OnboardingWizard(AppSettings())
        page = wizard.configuration_page
        labels = {
            label.text(): label
            for label in page.findChildren(QLabel)
            if label.text() in {"Game window", "Narrator reference", "Voice manifest"}
        }

        self.assertIs(labels["Game window"].buddy(), page.game_window)
        self.assertIs(labels["Narrator reference"].buddy(), page.narrator_reference)
        self.assertIs(labels["Voice manifest"].buddy(), page.voice_manifest)
        for field in (
            page.game_window,
            page.narrator_reference,
            page.voice_manifest,
            page.refresh_button,
            page.narrator_reference_button,
            page.browse_manifest_button,
        ):
            self.assertTrue(field.accessibleName())
            self.assertTrue(field.accessibleDescription())
        wizard.deleteLater()

    def test_selected_window_calibration_keeps_controls_visible_for_native_capture(
        self,
    ):
        window = WindowInfo(17, "Reverse: 1999", 42)
        backend = Mock()
        backend.list_windows.return_value = [window]
        backend.get_window.return_value = window
        backend.get_client_geometry.return_value = WindowGeometry(0, 0, 1000, 600)
        target = WindowCaptureTarget(window.title, backend)
        fresh_geometry = WindowGeometry(30, 40, 800, 500)
        wizard = OnboardingWizard(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
            ),
            capture_target_factory=Mock(return_value=target),
        )
        background = Image.new("RGB", (800, 500))
        overlay = DialogRegionOverlay(
            background=background, platform="darwin", thread_pool=ManualThreadPool()
        )
        pool = ManualThreadPool()
        wizard.calibration_page.capture_runner.thread_pool = pool
        wizard.show()
        other, hidden = QWidget(), QWidget()
        other.show()

        def show_overlay(_geometry, **_kwargs):
            overlay.show()
            return overlay

        with (
            patch(
                "vntts.onboarding_ui.show_calibration_overlay",
                side_effect=show_overlay,
            ) as show,
            patch.object(
                target,
                "capture_native",
                return_value=SimpleNamespace(
                    width=800,
                    height=500,
                    desktop_bounds=(30, 40, 800, 500),
                    content_rect=(0, 0, 800, 500),
                    to_image=lambda: background,
                ),
            ) as capture,
        ):
            wizard.calibration_page.calibrate()
            self.assertTrue(wizard.isVisible())
            self.assertTrue(other.isVisible())
            self.assertTrue(wizard.calibration_page.capture_timer.isActive())
            backend.get_client_geometry.assert_not_called()
            capture.assert_not_called()
            backend.get_client_geometry.return_value = WindowGeometry(
                999, 999, 1000, 600
            )
            wizard.calibration_page.open_overlay()
            backend.get_client_geometry.assert_not_called()
            pool.run_next()
            self.application.processEvents()
            capture.assert_called_once()
            self.assertEqual(show.call_args.args[0], fresh_geometry)
            backend.get_client_geometry.assert_not_called()
            self.assertIs(
                capture.call_args.kwargs["cancel"],
                wizard.calibration_page._capture_cancelled,
            )
            self.assertEqual(
                show.call_args.kwargs["background"].tobytes(), background.tobytes()
            )
        self.assertTrue(overlay.isVisible())
        self.assertTrue(wizard.isVisible())
        overlay.close()
        self.application.processEvents()
        self.assertTrue(wizard.isVisible())
        self.assertTrue(other.isVisible())
        self.assertFalse(hidden.isVisible())
        other.close()
        other.deleteLater()
        hidden.deleteLater()
        wizard.close()
        wizard.deleteLater()

    def test_native_calibration_failure_retries_same_selected_window(self):
        window = WindowInfo(17, "Game", 42)
        geometry = WindowGeometry(0, 0, 800, 500)
        moved_geometry = WindowGeometry(30, 40, 800, 500)
        backend = Mock()
        backend.list_windows.return_value = [window]
        backend.get_window.return_value = window
        backend.get_client_geometry.return_value = geometry
        target = WindowCaptureTarget(window.title, backend)
        target.bind_window(window)
        factory = Mock(return_value=target)
        wizard = OnboardingWizard(
            AppSettings(capture_mode="window", game_window_title=window.title),
            capture_target_factory=factory,
            initial_window=window,
            reading_setup=True,
        )
        page = wizard.calibration_page
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        background = Image.new("RGB", (800, 500))
        overlay = Mock()
        other = QWidget()
        wizard.show()
        other.show()

        def capture_after_window_moves(**_kwargs):
            self.assertTrue(wizard.isVisible())
            self.assertTrue(other.isVisible())
            backend.get_client_geometry.return_value = moved_geometry
            return SimpleNamespace(
                width=800,
                height=500,
                desktop_bounds=(30, 40, 800, 500),
                content_rect=(0, 0, 800, 500),
                to_image=lambda: background,
            )

        try:
            with (
                patch.object(
                    target,
                    "capture_native",
                    side_effect=CaptureError("No frame", code="frame_timeout"),
                ) as capture,
                patch(
                    "vntts.onboarding_ui.show_calibration_overlay", return_value=overlay
                ) as show,
            ):
                wizard.next_button.click()
                self.assertEqual(wizard.draft_window, window)
                self.assertTrue(page.capture_timer.isActive())
                page.open_overlay()
                pool.run_next()
                self.application.processEvents()

                show.assert_not_called()
                self.assertTrue(wizard.isVisible())
                self.assertTrue(other.isVisible())
                self.assertFalse(page.isComplete())
                self.assertIn("Unlock the screen", page.status.text())
                self.assertEqual(page.summary.edit_button.text(), "Retry capture")
                capture.side_effect = capture_after_window_moves
                page.summary.edit_button.click()
                page.open_overlay()
                pool.run_next()
                self.application.processEvents()

                show.assert_called_once()
                self.assertEqual(show.call_args.args, (moved_geometry,))
                self.assertEqual(
                    show.call_args.kwargs["background"].tobytes(), background.tobytes()
                )
                self.assertEqual(capture.call_count, 2)
                self.assertEqual(
                    factory.call_args_list, [call(window.title), call(window.title)]
                )
                self.assertIs(page.overlay, overlay)
                self.assertTrue(wizard.isVisible())
                self.assertTrue(other.isVisible())
                overlay.closed.connect.call_args.args[0]()
                self.assertTrue(wizard.isVisible())
                self.assertTrue(other.isVisible())
        finally:
            for widget in (wizard, other):
                widget.close()
                widget.deleteLater()

    def test_capture_permission_recovery_keeps_both_confirmed_areas(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="screen"), reading_setup=True
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.calibration_page
        region = DialogRegion(0.1, 0.7, 0.8, 0.2)
        scene = DialogRegion(0, 0, 1, 1)
        page.finish_calibration(ReadingAreas(region, scene, True))
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        with (
            patch("vntts.onboarding_ui.sys.platform", "darwin"),
            patch(
                "vntts.onboarding_ui.capture_calibration_preview",
                side_effect=CaptureError("Permission denied", code="permission_denied"),
            ),
        ):
            page.summary.edit_button.click()
            page.open_overlay()
            pool.run_next()
            self.application.processEvents()
        self.assertIn("Screen Recording", page.status.text())
        self.assertEqual(page.summary.edit_button.text(), "Retry capture")
        self.assertEqual(wizard.capture_regions(), (region, scene))
        page.summary.edit_button.click()
        self.assertTrue(page.capture_timer.isActive())
        self.assertEqual(page.summary.edit_button.text(), "Edit reading areas…")
        page.cancel_calibration()

    def test_calibration_invalid_background_restores_survivors_without_opening_overlay(
        self,
    ):
        wizard = OnboardingWizard(AppSettings(capture_mode="screen"))
        other = QWidget()
        wizard.show()
        other.show()
        page = wizard.calibration_page
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        try:
            with (
                patch(
                    "vntts.onboarding_ui.capture_calibration_preview",
                    return_value=(None, object()),
                ),
                patch("vntts.onboarding_ui.show_calibration_overlay") as overlay,
                patch.object(other, "activateWindow") as activate,
                patch.object(other, "raise_") as raise_window,
            ):
                page.calibrate()
                page.open_overlay()
                pool.run_next()
                self.application.processEvents()
                overlay.assert_not_called()
                self.assertTrue(wizard.isVisible())
                self.assertTrue(other.isVisible())
                self.assertIn("no image returned", page.status.text())
                activate.assert_not_called()
                raise_window.assert_not_called()
        finally:
            for window in (wizard, other):
                window.close()
                window.deleteLater()

    def test_calibration_finish_cancels_duplicate_pending_overlay_launches(self):
        wizard = OnboardingWizard(AppSettings(capture_mode="screen"))
        page = wizard.calibration_page
        try:
            with patch("vntts.onboarding_ui.show_calibration_overlay") as show_overlay:
                page.calibrate()
                self.assertTrue(page.capture_timer.isActive())
                with patch.object(page.capture_timer, "start") as schedule_overlay:
                    page.calibrate()
                    schedule_overlay.assert_not_called()

                wizard.done(QDialog.DialogCode.Rejected)
                self.assertFalse(page.capture_timer.isActive())
                page.open_overlay()

                show_overlay.assert_not_called()
                self.assertIsNone(page.overlay)
        finally:
            wizard.deleteLater()

    def test_calibration_close_discards_pending_capture_and_restores_other_windows(
        self,
    ):
        wizard = OnboardingWizard(AppSettings(capture_mode="screen"))
        other, hidden = QWidget(), QWidget()
        wizard.show()
        other.show()
        page = wizard.calibration_page
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        try:
            with (
                patch("vntts.onboarding_ui.capture_calibration_preview") as capture,
                patch("vntts.onboarding_ui.show_calibration_overlay") as show,
                patch.object(wizard, "activateWindow") as activate,
                patch.object(wizard, "raise_") as raise_window,
            ):
                page.calibrate()
                page.open_overlay()
                self.assertTrue(page.capture_runner.active)
                wizard.done(QDialog.DialogCode.Rejected)
                pool.run_next()
                self.application.processEvents()
                capture.assert_not_called()
                show.assert_not_called()
                activate.assert_not_called()
                raise_window.assert_not_called()
            self.assertFalse(wizard.isVisible())
            self.assertTrue(other.isVisible())
            self.assertFalse(hidden.isVisible())
            self.assertIsNone(page.overlay)
        finally:
            for window in (wizard, other, hidden):
                window.close()
                window.deleteLater()

    def test_calibration_owner_deletion_cancels_acquisition_and_restores_other_windows(
        self,
    ):
        wizard = OnboardingWizard(AppSettings(capture_mode="screen"))
        other = QWidget()
        wizard.show()
        other.show()
        page = wizard.calibration_page
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        try:
            with (
                patch("vntts.onboarding_ui.capture_calibration_preview") as capture,
                patch("vntts.onboarding_ui.show_calibration_overlay") as show,
                patch.object(other, "activateWindow") as activate,
                patch.object(other, "raise_") as raise_window,
            ):
                page.calibrate()
                page.open_overlay()
                cancelled = page._capture_cancelled
                wizard.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                self.assertTrue(cancelled.is_set())
                self.assertTrue(other.isVisible())
                pool.run_next()
                self.application.processEvents()
                capture.assert_not_called()
                show.assert_not_called()
                activate.assert_not_called()
                raise_window.assert_not_called()
        finally:
            other.close()
            other.deleteLater()

    def test_calibration_suspends_pending_diagnostics_until_overlay_closes(self):
        wizard = OnboardingWizard(AppSettings(capture_mode="screen"))
        dialog = DiagnosticsDialog(refresh_timeout_ms=60_000)
        wizard.show()
        dialog.show()
        dialog.request_refresh()
        generation = dialog.refresh_generation
        dialog.conceal_for_capture()
        pool = ManualThreadPool()
        page = wizard.calibration_page
        page.capture_runner.thread_pool = pool
        overlay = Mock()
        try:
            with (
                patch(
                    "vntts.onboarding_ui.capture_calibration_preview",
                    return_value=(None, Image.new("RGB", (16, 16))),
                ),
                patch(
                    "vntts.onboarding_ui.show_calibration_overlay", return_value=overlay
                ),
                patch.object(dialog, "activateWindow") as activate,
                patch.object(dialog, "raise_") as raise_window,
            ):
                page.calibrate()
                dialog._refresh_timed_out(generation)
                dialog.set_snapshot(DiagnosticSnapshot(None, text="Late snapshot"))
                self.assertFalse(dialog.isVisible())
                self.assertFalse(dialog.refresh_timer.isActive())
                page.open_overlay()
                pool.run_next()
                self.application.processEvents()
                self.assertFalse(dialog.isVisible())
                overlay.closed.connect.call_args.args[0]()
                self.assertTrue(dialog.isVisible())
                activate.assert_not_called()
                raise_window.assert_not_called()
        finally:
            for window in (wizard, dialog):
                window.close()
                window.deleteLater()

    def test_calibration_finish_closes_active_overlay_without_restoring_wizard(self):
        wizard = OnboardingWizard(AppSettings(capture_mode="screen"))
        page = wizard.calibration_page
        overlay = Mock()
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        wizard.show()
        try:
            with (
                patch(
                    "vntts.onboarding_ui.show_calibration_overlay", return_value=overlay
                ),
                patch(
                    "vntts.onboarding_ui.capture_calibration_preview",
                    return_value=(None, Image.new("RGB", (16, 16))),
                ),
            ):
                page.calibrate()
                page.open_overlay()
                pool.run_next()
                self.application.processEvents()
                close_overlay = overlay.closed.connect.call_args.args[0]
                overlay.close.side_effect = close_overlay

                wizard.done(QDialog.DialogCode.Rejected)

                overlay.close.assert_called_once_with()
                overlay.deleteLater.assert_called_once_with()
                self.assertIsNone(page.overlay)
                self.assertFalse(wizard.isVisible())
        finally:
            wizard.deleteLater()


if __name__ == "__main__":
    unittest.main()

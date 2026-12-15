import argparse
import os
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from typing import Protocol, TypeAlias

from durable_file import atomic_write_json
from PIL import Image

from vntts.capture.targets import WindowCaptureTarget
from vntts.cleanup import cleanup_on_exit
from vntts.cli import CLIReportResult
from vntts.ocr.regions import default_dialog_region
from vntts.ocr.result import default_minimum_ocr_confidence, format_ocr_confidence
from vntts.ocr.worker import recognize_dialog_image_result
from vntts.path_safety import ensure_separate_output, open_regular_binary
from vntts.settings import get_local_data_directory
from vntts.speech.backends.coqui.engine import TTSEngine
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

default_smoke_test_model = "tts_models/en/vctk/vits"
default_auto_advance_timeout_seconds = 8.0
PathInput: TypeAlias = str | os.PathLike[str]
SmokeReport: TypeAlias = dict[str, object]


class _Recognition(Protocol):
    @property
    def character(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def confidence(self) -> float: ...

    def is_confident(self, minimum: float) -> bool: ...


class _Recognizer(Protocol):
    def __call__(
        self,
        image: Image.Image,
        voice_registry: CharacterVoiceRegistry | None,
        *,
        minimum_confidence: float,
    ) -> _Recognition: ...


class _Capture(Protocol):
    def __call__(
        self,
        *,
        save_screenshot: bool,
        capture_target: WindowCaptureTarget,
    ) -> tuple[Image.Image, object]: ...


class _SpeechEngine(Protocol):
    def speak(self, text: str) -> bool: ...


class _EngineFactory(Protocol):
    def __call__(self, *, model_name: str) -> _SpeechEngine: ...


def configure_release_smoke_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--release-smoke-test-image")
    parser.add_argument("--release-smoke-test-window-title")
    parser.add_argument("--release-smoke-test-report")
    parser.add_argument("--release-smoke-test-model")
    parser.add_argument("--release-smoke-test-expected-speaker")
    parser.add_argument("--release-smoke-test-auto-advance-expected-text")


def _report_destination(
    report_path: PathInput | None, image_path: PathInput | None
) -> Path:
    report_path = (
        get_local_data_directory() / "release-smoke-test.json"
        if report_path is None
        else Path(report_path).expanduser()
    )
    if image_path:
        ensure_separate_output(report_path, [Path(image_path).expanduser()])
    return report_path


def _validate_smoke_test_options(
    image_path: PathInput | None,
    window_title: str | None,
    auto_advance_expected_text: str | None,
    auto_advance_timeout_seconds: float,
) -> None:
    if not isfinite(auto_advance_timeout_seconds) or auto_advance_timeout_seconds < 0:
        raise ValueError("Auto-advance timeout must be finite and nonnegative")
    if bool(image_path) == bool(window_title):
        raise ValueError("Provide exactly one smoke-test image or window title")
    if auto_advance_expected_text and not window_title:
        raise ValueError("Auto-advance verification requires a window title")
    if (
        auto_advance_expected_text is not None
        and not auto_advance_expected_text.strip()
    ):
        raise ValueError("Auto-advance acknowledgement text must not be blank")


def run_release_smoke_test(
    *,
    image_path: PathInput | None = None,
    window_title: str | None = None,
    report_path: PathInput | None = None,
    model_name: str = default_smoke_test_model,
    expected_speaker: str | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    recognize: _Recognizer | None = None,
    engine_factory: _EngineFactory | None = None,
    capture: _Capture | None = None,
    auto_advance_expected_text: str | None = None,
    auto_advance: Callable[[], bool] | None = None,
    auto_advance_timeout_seconds: float = default_auto_advance_timeout_seconds,
) -> CLIReportResult:
    report_path = _report_destination(report_path, image_path)
    checks: list[SmokeReport] = []
    recognized_text = ""
    recognized_speaker = ""
    confidence = 0.0
    auto_advance_dispatched = False
    auto_advance_acknowledged = False
    capture_target = WindowCaptureTarget(window_title) if window_title else None
    try:
        _validate_smoke_test_options(
            image_path,
            window_title,
            auto_advance_expected_text,
            auto_advance_timeout_seconds,
        )

        if image_path:
            image_path = Path(image_path).expanduser().resolve()
            with (
                open_regular_binary(image_path) as stream,
                Image.open(stream) as screenshot,
            ):
                image = default_dialog_region.crop(screenshot.convert("RGB"))
        else:
            if capture is None:
                from vntts.capture.screenshot import capture_dialog

                capture = capture_dialog
            assert capture_target is not None
            image, _output = capture(
                save_screenshot=False,
                capture_target=capture_target,
            )
        checks.append(
            {
                "name": "Dialog capture",
                "status": "ok",
                "message": str(image_path or f"window:{window_title}"),
            }
        )

        voice_registry = None
        if expected_speaker:
            voice_registry = CharacterVoiceRegistry(
                [CharacterVoice(expected_speaker, "release-smoke-test")]
            )

        selected_recognize: _Recognizer = (
            recognize_dialog_image_result if recognize is None else recognize
        )

        def recognize_frame(frame: Image.Image) -> _Recognition:
            return selected_recognize(
                frame, voice_registry, minimum_confidence=minimum_confidence
            )

        result = recognize_frame(image)
        recognized_text = result.text
        recognized_speaker = result.character
        confidence = result.confidence
        if not recognized_text.strip():
            raise RuntimeError("OCR did not recognize dialog text")
        if not result.is_confident(minimum_confidence):
            raise RuntimeError(
                f"OCR confidence {format_ocr_confidence(confidence, minimum_confidence)} is below {minimum_confidence:g}%"
            )
        if (
            expected_speaker
            and recognized_speaker.casefold() != expected_speaker.casefold()
        ):
            raise RuntimeError(
                f"Expected speaker {expected_speaker!r}, got {recognized_speaker!r}"
            )
        if (
            auto_advance_expected_text
            and auto_advance_expected_text.casefold() in recognized_text.casefold()
        ):
            raise RuntimeError(
                "Auto-advance acknowledgement is already visible before dispatch"
            )
        checks.append(
            {
                "name": "Tesseract OCR",
                "status": "ok",
                "message": (
                    f"{recognized_speaker}: {recognized_text} "
                    f"({format_ocr_confidence(confidence, minimum_confidence)} confidence)"
                ),
            }
        )

        selected_engine_factory: _EngineFactory = (
            TTSEngine if engine_factory is None else engine_factory
        )
        engine = selected_engine_factory(model_name=model_name)
        if engine.speak(recognized_text) is not True:
            raise RuntimeError("Speech playback did not complete")
        checks.append(
            {
                "name": "Speech synthesis and playback",
                "status": "ok",
                "message": model_name,
            }
        )
        if auto_advance_expected_text:
            assert window_title is not None
            assert capture_target is not None
            assert capture is not None
            selected_auto_advance = auto_advance or (
                lambda: _production_auto_advance(window_title)
            )
            if selected_auto_advance() is not True:
                raise RuntimeError(
                    "Production controller did not dispatch auto advance"
                )
            auto_advance_dispatched = True
            deadline = monotonic() + auto_advance_timeout_seconds
            while monotonic() < deadline:
                image, _output = capture(
                    save_screenshot=False,
                    capture_target=capture_target,
                )
                advanced = recognize_frame(image)
                speaker_matches = (
                    not expected_speaker
                    or advanced.character.casefold() == expected_speaker.casefold()
                )
                if (
                    advanced.is_confident(minimum_confidence)
                    and speaker_matches
                    and auto_advance_expected_text.casefold()
                    in advanced.text.casefold()
                ):
                    auto_advance_acknowledged = True
                    break
                sleep(0.1)
            if not auto_advance_acknowledged:
                raise RuntimeError(
                    "Auto advance was dispatched but the fixture did not show the "
                    "expected next dialog"
                )
            checks.append(
                {
                    "name": "Production auto advance",
                    "status": "ok",
                    "message": auto_advance_expected_text,
                }
            )
    except Exception as error:
        checks.append(
            {
                "name": "Release smoke test",
                "status": "error",
                "message": str(error),
            }
        )

    finally:
        if capture_target is not None:
            capture_target.close()

    successful = all(check["status"] == "ok" for check in checks)
    report = {
        "success": successful,
        "source": str(image_path or f"window:{window_title}"),
        "model": model_name,
        "speaker": recognized_speaker,
        "text": recognized_text,
        "confidence": confidence,
        "auto_advance_dispatched": auto_advance_dispatched,
        "auto_advance_acknowledged": auto_advance_acknowledged,
        "auto_advance_controller": "AppController._auto_advance_dialog",
        "checks": checks,
    }
    atomic_write_json(report_path, report)
    return CLIReportResult(successful, report_path)


def _production_auto_advance(window_title: str) -> bool:
    from vntts.controller import AppController
    from vntts.settings import AppSettings

    controller = AppController(
        AppSettings(
            capture_mode="window",
            game_window_title=window_title,
            auto_advance_enabled=True,
            live_sequence_mode="off",
        )
    )
    with cleanup_on_exit(controller.shutdown, description="Smoke controller shutdown"):
        return bool(controller._auto_advance_dialog())

import logging
import platform
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard

from vntts.audio.runtime import AudioRuntimeUnavailable
from vntts.capture.native import (
    SOURCE_BUILD_COMMAND,
    CaptureError,
    probe_capture_worker,
)
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.cleanup import cleanup_on_exit
from vntts.games import reading_layout
from vntts.hotkeys import (
    HotkeyValidationError,
    validate_hotkey_assignments,
)
from vntts.macos import get_macos_permission_status
from vntts.model_assets import ModelAssetManager
from vntts.ocr.regions import CaptureRegionNeedsCalibration
from vntts.profiles import GameProfileStore, resolve_story_region
from vntts.reading.auto_advance_policy import auto_advance_allowed
from vntts.release_backends import (
    FISH_GGUF_CHOICES,
    SPEECH_MODEL_LABELS,
    packaged_speech_backend_available,
)
from vntts.settings import AppSettings
from vntts.speech.backends.coqui.models import COQUI_MODEL_SOURCES
from vntts.speech.runtime.paths import resolve_speech_runtime_paths
from vntts.speech.runtime.preparation import (
    Cancellation,
    CancellationToken,
    ProgressCallback,
    check_runtime_cancelled,
)
from vntts.voices import CharacterVoiceRegistry, VoiceManifestError


def capture_timed_out(error: BaseException | None) -> bool:
    return isinstance(error, TimeoutError) or (
        isinstance(error, CaptureError)
        and error.code in {"timeout", "frame_timeout", "capture_timeout"}
    )


@dataclass(frozen=True)
class DiagnosticResult:
    name: str
    status: Literal["ok", "warning", "error"]
    message: str
    remediation: str | None = None

    @property
    def passed(self) -> bool:
        return self.status != "error"


def is_diagnostic_results(value: object) -> TypeGuard[tuple[DiagnosticResult, ...]]:
    return isinstance(value, tuple) and all(
        isinstance(result, DiagnosticResult) for result in value
    )


def _isolated_runtime_backend(backend: str) -> str:
    return "moss-tts" if backend == "qwen-tts" and sys.platform == "darwin" else backend


class OnboardingDiagnostics:
    def __init__(
        self,
        *,
        tesseract_probe: Callable[[], object] | None = None,
        audio_probe: Callable[[], object] | None = None,
        capture_worker_probe: Callable[[], object] | None = None,
        model_path_resolver: Callable[[str], str | Path] | None = None,
        permission_status_provider: Callable[[], Mapping[str, bool | None]]
        | None = None,
        profile_store_loader: Callable[[], GameProfileStore] | None = None,
    ) -> None:
        self.tesseract_probe = tesseract_probe
        self.audio_probe = audio_probe or probe_audio_output
        self.capture_worker_probe = capture_worker_probe
        self.model_path_resolver = model_path_resolver
        self.permission_status_provider = (
            permission_status_provider or get_macos_permission_status
        )
        self.profile_store_loader = profile_store_loader or GameProfileStore.load

    def run(
        self,
        settings: AppSettings,
        *,
        cancellation: Cancellation = None,
        capture_only: bool = False,
        selected_window: WindowInfo | None = None,
    ) -> tuple[DiagnosticResult, ...]:
        check_runtime_cancelled(cancellation)
        if capture_only:
            return (
                self._check_capture_source(
                    settings, cancellation=cancellation, selected_window=selected_window
                ),
            )
        results = [self._check_hotkeys(settings, cancellation=cancellation)]
        check_runtime_cancelled(cancellation)
        capture_component = self._check_capture_worker(cancellation=cancellation)
        results.append(capture_component)
        for probe in (
            lambda: (
                self._check_capture_source(
                    settings, cancellation=cancellation, selected_window=selected_window
                )
                if capture_component.passed
                else DiagnosticResult(
                    "Capture source",
                    "warning",
                    "Not checked because the capture component is unavailable. "
                    "Fix Capture component and run checks again.",
                )
            ),
            lambda: self._check_tesseract(settings, cancellation=cancellation),
            lambda: self._check_audio(cancellation=cancellation),
            lambda: self._check_model(settings, cancellation=cancellation),
            lambda: self._check_voice_manifest(settings, cancellation=cancellation),
            lambda: self._check_story_area(settings),
        ):
            check_runtime_cancelled(cancellation)
            results.append(probe())
            check_runtime_cancelled(cancellation)
        permission_result = self._check_platform_permissions(
            settings, cancellation=cancellation
        )
        check_runtime_cancelled(cancellation)
        if permission_result is not None:
            results.insert(3, permission_result)
        return tuple(results)

    def _check_story_area(self, settings: AppSettings) -> DiagnosticResult:
        if not settings.discover_text_layouts and not settings.read_screen_pages:
            return DiagnosticResult(
                "Scene area",
                "ok",
                "Scene text is off. Reading uses only the dialogue box.",
            )
        region = None
        if settings.discover_text_layouts:
            try:
                region = resolve_story_region(settings, self.profile_store_loader())
            except CaptureRegionNeedsCalibration:
                if not settings.read_screen_pages:
                    return DiagnosticResult(
                        "Scene area",
                        "warning",
                        "Saved reading areas need recalibration for the current capture source. "
                        "Set the dialogue box to restore dialogue reading.",
                        "story-area",
                    )
        if settings.read_screen_pages:
            if region is None:
                return DiagnosticResult(
                    "Scene area",
                    "error",
                    "Set a scene area and enable scene text to read scrolling pages.",
                    "story-area",
                )
            return DiagnosticResult(
                "Scene area",
                "ok",
                "Reads visible page text in the scene area. Scroll and turn pages yourself.",
            )
        if region is None:
            return DiagnosticResult(
                "Scene area",
                "warning",
                "Set the scene area to read text outside the dialogue box. "
                "Until then, reading uses only the dialogue box.",
                "story-area",
            )
        layout = reading_layout(settings)
        if layout.anecdote_region is not None:
            return DiagnosticResult(
                "Scene area",
                "ok",
                "Reading detects dialogue, scene text and anecdote pages automatically.",
            )
        if layout.prefer_scene_text:
            return DiagnosticResult(
                "Scene area",
                "ok",
                "Reading checks scene text before reading the dialogue box.",
            )
        return DiagnosticResult(
            "Scene area",
            "ok",
            "Reading gives priority to the dialogue box. "
            "It reads text in the scene area when it finds no dialogue.",
        )

    def moss_installation_space(
        self, settings: AppSettings
    ) -> tuple[int, int, int] | None:
        if (
            settings.speech_backend != "moss-tts"
            or sys.platform != "win32"
            or platform.machine().casefold() not in {"amd64", "x86_64"}
        ):
            return None
        from vntts.speech.backends.moss.cpp_installation import (
            managed_download_space,
            moss_cpp_requested,
        )

        if not moss_cpp_requested(settings.tts_model):
            return None
        remaining, required, free = managed_download_space(settings.tts_model)
        return (remaining, required, free) if remaining else None

    def prepare_and_run(
        self,
        settings: AppSettings,
        *,
        cancellation: Cancellation,
        progress: ProgressCallback,
        allow_moss_download: bool = False,
        selected_window: WindowInfo | None = None,
    ) -> tuple[DiagnosticResult, ...]:
        """Only the setup journey provisions dependencies; ordinary probes stay read-only."""
        from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested
        from vntts.speech.runtime.installation import ensure_speech_runtime

        check_runtime_cancelled(cancellation)
        choice = settings.live_model_choice
        if settings.speech_backend == "moss-tts" and moss_cpp_requested(
            settings.tts_model
        ):
            from vntts.speech.backends.moss.cpp_installation import ensure_moss_cpp

            ensure_moss_cpp(
                settings.tts_model,
                cancellation=cancellation,
                progress=progress,
                allow_download=allow_moss_download,
            )
        elif (
            choice not in FISH_GGUF_CHOICES
            and settings.speech_backend
            in {
                "pocket-tts",
                "moss-tts",
                "qwen-tts",
                "zonos3-mini",
                "fish-s2-pro",
            }
            and packaged_speech_backend_available(choice)
        ):
            ensure_speech_runtime(
                _isolated_runtime_backend(settings.speech_backend),
                cancellation=cancellation,
                progress=progress,
            )
        progress("Checking OCR, audio, permissions, and speech assets...")
        check_runtime_cancelled(cancellation)
        return self.run(
            settings, cancellation=cancellation, selected_window=selected_window
        )

    def _check_platform_permissions(
        self, settings: AppSettings, *, cancellation: Cancellation = None
    ) -> DiagnosticResult | None:
        status = self.permission_status_provider()
        screen_capture = status.get("screen_capture")
        accessibility = status.get("accessibility")
        needs_accessibility = _auto_advance_requires_accessibility(settings)
        if screen_capture is None and accessibility is None:
            return None
        missing: list[str] = []
        if screen_capture is False:
            missing.append("Screen Recording for game capture")
        if accessibility is False and needs_accessibility:
            missing.append("Accessibility for auto advance")
        if missing:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).error(
                "Readiness permissions missing: %s", ", ".join(missing)
            )
            return DiagnosticResult(
                "macOS permissions",
                "error",
                f"Missing {', '.join(missing)}. Allow the terminal or VNTTS "
                "under System Settings -> Privacy & Security. "
                "Restart the app you granted permission to, then reopen VNTTS.",
                "permissions",
            )
        if screen_capture is None or (needs_accessibility and accessibility is None):
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).warning(
                "Readiness could not determine required macOS permissions"
            )
            return DiagnosticResult(
                "macOS permissions",
                "warning",
                "One or more permission states could not be checked",
                "permissions",
            )
        message = "Screen Recording is granted"
        if needs_accessibility:
            message += " and Accessibility is granted"
        return DiagnosticResult("macOS permissions", "ok", message)

    def _check_hotkeys(
        self, settings: AppSettings, *, cancellation: Cancellation = None
    ) -> DiagnosticResult:
        try:
            validate_hotkey_assignments(
                {
                    "Read once": settings.read_hotkey,
                    "Live reading": settings.live_hotkey,
                }
            )
        except HotkeyValidationError as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception("Readiness hotkey validation failed")
            return DiagnosticResult("Hotkeys", "error", str(error), "settings")
        return DiagnosticResult("Hotkeys", "ok", "Read and live hotkeys are valid")

    def _check_capture_worker(
        self, *, cancellation: Cancellation = None
    ) -> DiagnosticResult:
        try:
            check_runtime_cancelled(cancellation)
            command = (
                probe_capture_worker(
                    check_cancelled=lambda: check_runtime_cancelled(cancellation)
                )
                if self.capture_worker_probe is None
                else self.capture_worker_probe()
            )
            check_runtime_cancelled(cancellation)
        except Exception as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception(
                "Readiness capture component probe failed"
            )
            message = str(error)
            if SOURCE_BUILD_COMMAND not in message:
                message += f" From the project directory run: {SOURCE_BUILD_COMMAND}."
            return DiagnosticResult(
                "Capture component",
                "error",
                f"{message} "
                "VNTTS starts the capture worker automatically; then run checks again.",
                "external-capture-runtime",
            )
        return DiagnosticResult(
            "Capture component",
            "ok",
            f"Launch and capture protocol are ready: {command}",
        )

    def _check_capture_source(
        self,
        settings: AppSettings,
        *,
        cancellation: Cancellation = None,
        selected_window: WindowInfo | None = None,
    ) -> DiagnosticResult:
        if settings.capture_mode == "window" and not settings.game_window_title:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).error(
                "Readiness capture source unavailable: no game window selected"
            )
            return DiagnosticResult(
                "Capture source",
                "error",
                "No game window has been selected",
                "settings",
            )
        check_runtime_cancelled(cancellation)
        window_target = (
            WindowCaptureTarget(settings.game_window_title)
            if settings.capture_mode == "window"
            else None
        )
        target = window_target if window_target is not None else DisplayCaptureTarget()
        cancelled = (
            cancellation.is_set
            if isinstance(cancellation, CancellationToken)
            else cancellation
        )
        try:
            with cleanup_on_exit(target.close, description="Readiness capture cleanup"):
                if window_target is not None and selected_window is not None:
                    window_target.bind_window(selected_window)
                target.capture_native(cancel=cancelled)
                check_runtime_cancelled(cancellation)
        except Exception as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception(
                "Readiness capture source probe failed"
            )
            if settings.capture_mode == "window" and capture_timed_out(error):
                return DiagnosticResult(
                    "Capture source",
                    "error",
                    "The game window did not send an image in time. Check that your "
                    "screen is unlocked and the game window is open and not minimized, "
                    "then choose Retry capture to try the same window again.",
                    "retry-capture",
                )
            return DiagnosticResult("Capture source", "error", str(error), "settings")
        description = (
            settings.game_window_title or ""
            if settings.capture_mode == "window"
            else "Screen region"
        )
        return DiagnosticResult("Capture source", "ok", description)

    def _check_tesseract(
        self, settings: AppSettings, *, cancellation: Cancellation = None
    ) -> DiagnosticResult:
        try:
            version = (
                probe_tesseract(
                    language=settings.ocr_language, cancellation=cancellation
                )
                if self.tesseract_probe is None
                else self.tesseract_probe()
            )
        except Exception as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception(
                "Readiness Tesseract OCR probe failed"
            )
            return DiagnosticResult(
                "Tesseract OCR", "error", str(error), "external-ocr"
            )
        return DiagnosticResult("Tesseract OCR", "ok", f"Version {version}")

    def _check_audio(self, *, cancellation: Cancellation = None) -> DiagnosticResult:
        try:
            device = self.audio_probe()
        except AudioRuntimeUnavailable as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception("Readiness audio runtime unavailable")
            return DiagnosticResult(
                "Audio output", "error", str(error), "external-audio-runtime"
            )
        except Exception as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception("Readiness audio output probe failed")
            return DiagnosticResult(
                "Audio output", "error", str(error), "external-audio"
            )
        return DiagnosticResult("Audio output", "ok", str(device))

    def _check_model(
        self, settings: AppSettings, *, cancellation: Cancellation = None
    ) -> DiagnosticResult:
        from vntts.speech.backends.moss.cpp_backend import moss_cpp_paths
        from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested

        if settings.speech_backend == "moss-tts" and moss_cpp_requested(
            settings.tts_model
        ):
            try:
                executable, model, _sidecar = moss_cpp_paths(settings.tts_model)
            except Exception as error:
                check_runtime_cancelled(cancellation)
                logging.getLogger(__name__).exception(
                    "Readiness MOSS C++ runtime probe failed for %s", settings.tts_model
                )
                return DiagnosticResult(
                    "MOSS C++ runtime", "error", str(error), "settings"
                )
            return DiagnosticResult(
                "MOSS C++ runtime",
                "warning",
                f"Found {executable.name} and {model.name}; render test still required",
            )
        choice = settings.live_model_choice
        if choice in FISH_GGUF_CHOICES:
            from vntts.speech.backends.fish.gguf_installation import fish_gguf_paths

            name = SPEECH_MODEL_LABELS[choice]
            try:
                fish_gguf_paths(choice, cancellation=cancellation)
            except (OSError, ValueError) as error:
                check_runtime_cancelled(cancellation)
                return DiagnosticResult(name, "error", str(error), "settings")
            return DiagnosticResult(name, "ok", "audio.cpp and model verified")
        if not packaged_speech_backend_available(choice):
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).error(
                "Readiness speech model unavailable in package: %s",
                choice,
            )
            name = SPEECH_MODEL_LABELS.get(choice, choice)
            return DiagnosticResult(
                "Speech runtime",
                "error",
                f"{name} is unavailable on this platform or in this application "
                "package. Choose another model in Settings.",
                "settings",
            )
        isolated_runtime = {
            "pocket-tts": "Pocket TTS runtime",
            "chatterbox-nano": "Chatterbox Nano runtime",
            "moss-tts": "MOSS-TTS runtime",
            "qwen-tts": "Qwen3-TTS runtime",
            "zonos3-mini": "ZONOS3-Mini runtime",
            "fish-s2-pro": "Fish Audio runtime",
        }.get(settings.speech_backend)
        if isolated_runtime is not None:
            name = isolated_runtime
            try:
                runtime, _interpreter, _site = resolve_speech_runtime_paths(
                    _isolated_runtime_backend(settings.speech_backend)
                )
            except Exception as error:
                check_runtime_cancelled(cancellation)
                logging.getLogger(__name__).exception(
                    "Readiness speech runtime probe failed for %s",
                    settings.speech_backend,
                )
                return DiagnosticResult(name, "error", str(error), "settings")
            return DiagnosticResult(name, "ok", f"Installed at {runtime}")

        model_name = settings.tts_model
        if not model_name:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).error(
                "Readiness speech model is not configured"
            )
            return DiagnosticResult(
                "Speech model", "error", "No model configured", "settings"
            )
        try:
            if (
                self.model_path_resolver is None
                and settings.speech_backend == "coqui-xtts"
                and model_name in COQUI_MODEL_SOURCES
            ):
                assets = ModelAssetManager()
                model_path = assets.model_path(model_name)
                if model_path.is_dir() and not assets.is_ready(model_name):
                    return DiagnosticResult(
                        "Speech model",
                        "warning",
                        "Cached files are incomplete or failed validation; the model "
                        "will be checked or downloaded before the final test",
                    )
            else:
                resolve_path = self.model_path_resolver or get_model_cache_path
                model_path = Path(resolve_path(model_name))
        except Exception as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception(
                "Readiness speech model probe failed for %s", model_name
            )
            return DiagnosticResult("Speech model", "error", str(error), "settings")
        if model_path.is_dir():
            return DiagnosticResult("Speech model", "ok", f"Cached at {model_path}")
        return DiagnosticResult(
            "Speech model",
            "warning",
            "Not cached yet; it will be downloaded before the final test",
        )

    def _check_voice_manifest(
        self, settings: AppSettings, *, cancellation: Cancellation = None
    ) -> DiagnosticResult:
        if not settings.voice_manifest:
            if settings.speech_backend == "pocket-tts":
                return DiagnosticResult(
                    "Character voices",
                    "ok",
                    "Pocket's built-in Alba voice will narrate and cover unknown speakers",
                )
            return DiagnosticResult(
                "Character voices",
                "warning",
                "No voice pack selected; unknown speakers will use the narrator",
                "voices",
            )
        try:
            registry = CharacterVoiceRegistry.from_file(settings.voice_manifest)
        except VoiceManifestError as error:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).exception(
                "Readiness voice manifest probe failed for %s", settings.voice_manifest
            )
            return DiagnosticResult("Character voices", "error", str(error), "settings")

        voices = registry.unique_voices()
        missing = [
            reference
            for voice in voices
            for reference in voice.references
            if not reference.is_file()
        ]
        if missing:
            check_runtime_cancelled(cancellation)
            logging.getLogger(__name__).error(
                "Readiness voice reference was not found: %s (manifest %s)",
                missing[0],
                settings.voice_manifest,
            )
            return DiagnosticResult(
                "Character voices",
                "error",
                f"Missing voice reference: {missing[0]}",
                "voices",
            )
        return DiagnosticResult(
            "Character voices",
            "ok",
            f"Loaded {len(voices)} character voices",
        )


def probe_tesseract(*, language: str = "eng", cancellation: Cancellation = None) -> str:
    from vntts.ocr.worker import probe_native_ocr

    check_runtime_cancelled(cancellation)
    cancelled = (
        cancellation.is_set
        if isinstance(cancellation, CancellationToken)
        else cancellation
    )
    version = probe_native_ocr(language=language, cancelled=cancelled)
    check_runtime_cancelled(cancellation)
    return version


def probe_audio_output() -> object:
    from vntts.audio.system import get_system_audio_output

    device = get_system_audio_output().query_devices(kind="output")
    if not device:
        raise RuntimeError("No default audio output device is available")
    if isinstance(device, dict):
        return device.get("name") or "Default output device"
    return getattr(device, "name", None) or str(device)


def _auto_advance_requires_accessibility(settings: AppSettings) -> bool:
    if not settings.auto_advance_enabled or not auto_advance_allowed(
        settings.capture_mode,
        settings.live_sequence_mode,
        read_screen_pages=settings.read_screen_pages,
    ):
        return False
    if settings.live_sequence_mode == "audio-auto":
        return bool(settings.story_index and settings.live_sequence_plan)
    return str(settings.live_sequence_mode) != "audio-manual"


def get_model_cache_path(model_name: str) -> Path:
    return Path(ModelAssetManager().model_path(model_name))

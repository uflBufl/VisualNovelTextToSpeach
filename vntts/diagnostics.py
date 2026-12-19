import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from PIL import Image

from vntts.ocr.regions import OCRRegions
from vntts.voices import CharacterVoiceRegistry, is_narrator


class VoiceRoutingSnapshot(Protocol):
    registry: CharacterVoiceRegistry


@dataclass(frozen=True)
class DiagnosticSnapshot:
    image: Image.Image | None
    character: str = "Narrator"
    text: str = ""
    confidence: float = 0.0
    preprocessing_profile: str = "none"
    voice: str = "Default narrator"
    capture_ms: float | None = None
    ocr_ms: float | None = None
    synthesis_ms: float | None = None
    playback_ms: float | None = None
    capture_interval_ms: float | None = None
    game_focused: bool | None = None
    corrections: tuple[str, ...] = ()
    speech_queue_depth: int = 0
    max_speech_queue_depth: int = 0
    last_first_audio_ms: float | None = None
    cache_source: str | None = None
    audio_source: str = "Not selected"
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    processed_image: Image.Image | None = field(default=None, repr=False, compare=False)
    speaker_image: Image.Image | None = field(default=None, repr=False, compare=False)
    speaker_confidence: float | None = None
    dialogue_confidence: float | None = None
    speaker_note: str = ""
    capture_provenance: Mapping[str, object] | None = None
    ocr_regions: OCRRegions | None = field(default=None, repr=False, compare=False)


def resolve_voice_label(
    voice_router: VoiceRoutingSnapshot | None, character: str | None
) -> str:
    if voice_router is None:
        return "Not loaded"

    voice = voice_router.registry.resolve(character)
    if is_narrator(character) or voice is None:
        voice = voice_router.registry.resolve("Narrator") or getattr(
            voice_router, "narrator_voice", None
        )
        if voice is None:
            reference = getattr(voice_router, "narrator_reference", None)
            speaker = getattr(voice_router, "narrator_speaker", None)
            return str(reference or speaker or "Default narrator")
    return f"{voice.source_character or voice.character}; voice ID: {voice.speaker}"


def macos_permission_warnings(
    *,
    platform: str | None = None,
    screen_capture_trusted: Callable[[], bool] | None = None,
    accessibility_trusted: Callable[[], bool] | None = None,
) -> list[str]:
    if (platform or sys.platform) != "darwin":
        return []

    if screen_capture_trusted is None:
        try:
            from Quartz import CGPreflightScreenCaptureAccess

            screen_capture_trusted = CGPreflightScreenCaptureAccess
        except ImportError, AttributeError:
            screen_capture_trusted = None
    if accessibility_trusted is None:
        try:
            from ApplicationServices import AXIsProcessTrusted

            accessibility_trusted = AXIsProcessTrusted
        except ImportError, AttributeError:
            accessibility_trusted = None

    warnings: list[str] = []
    if screen_capture_trusted is not None and not screen_capture_trusted():
        warnings.append(
            "Screen capture permission is missing. Open System Settings -> "
            "Privacy & Security -> Screen & System Audio Recording, allow this "
            "application, and restart it."
        )
    if accessibility_trusted is not None and not accessibility_trusted():
        warnings.append(
            "Accessibility permission is missing, so auto advance will not work. "
            "Open System Settings -> Privacy & Security -> Accessibility, allow "
            "this application, and restart it."
        )
    return warnings


def _window_unavailable(message: str) -> bool:
    return "window" in message and any(
        phrase in message
        for phrase in (
            "not found",
            "not available",
            "unavailable",
            "minimized",
            "closed",
        )
    )


def diagnostic_error_guidance(
    error: BaseException, *, platform: str | None = None
) -> str:
    message = str(error).strip() or error.__class__.__name__
    normalized = message.casefold()
    if _window_unavailable(normalized):
        return (
            "The selected game window is unavailable. Start or restore the game, "
            "use windowed or borderless mode, and select it again in Settings. "
            f"Details: {message}"
        )
    if (platform or sys.platform) == "darwin" and any(
        phrase in normalized
        for phrase in ("capture", "display", "screen", "permission", "denied")
    ):
        return (
            "macOS could not capture the dialog region. Check System Settings -> "
            "Privacy & Security -> Screen & System Audio Recording, allow this "
            f"application, and restart it. Details: {message}"
        )
    return message


def diagnostic_remediation(
    message: object, *, platform: str | None = None
) -> tuple[str, str] | None:
    """Return the one recovery action appropriate for a diagnostics warning."""
    normalized = str(message).casefold()
    if (platform or sys.platform) == "darwin" and any(
        phrase in normalized
        for phrase in (
            "permission",
            "privacy & security",
            "screen & system audio recording",
            "accessibility",
        )
    ):
        return "macos-permissions", "Open macOS permissions"
    if _window_unavailable(normalized) or "select a game window" in normalized:
        return "settings", "Open Settings"
    return None

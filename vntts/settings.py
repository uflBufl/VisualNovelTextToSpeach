import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from threading import TIMEOUT_MAX
from typing import TYPE_CHECKING, Self, TypeAlias, TypedDict, Unpack

from pynput import keyboard

from vntts.application_directories import (
    application_directory_name as application_directory_name,
)
from vntts.application_directories import get_config_directory, get_local_data_directory
from vntts.hotkeys import default_hotkey
from vntts.numeric_values import optional_milliseconds_seconds
from vntts.release_backends import (
    speech_model_choice,
    speech_model_language,
    speech_model_profile,
    speech_model_selection,
)
from vntts.speech.runtime.platform import is_windows_x64
from vntts.versioned_json import load_versioned_json, write_versioned_json

if TYPE_CHECKING:
    from vntts.game_pack import GamePackImport

settings_schema_version = 33
content_path_setting_names = (
    "game_pack",
    "story_index",
    "voice_manifest",
    "live_sequence_plan",
    "live_speaker_corpus",
    "generated_audio_manifest",
)


def preference_values(values: Mapping[str, object]) -> dict[str, object]:
    """Keep generated Stories paths out of persisted Reading preferences."""
    result = dict(values)
    for name in content_path_setting_names:
        if _is_managed_preparation_path(result.get(name)):
            result[name] = None
    return result


def _expanded_content_path(value: str | Path | None) -> Path | None:
    """A partially entered home directory may not exist yet."""
    try:
        return Path(value).expanduser() if value else None
    except RuntimeError:
        return None


def resolve_content_path(value: str | Path | None) -> Path | None:
    path = _expanded_content_path(value)
    if path is None:
        return None
    try:
        return path.resolve()
    except OSError, ValueError:
        return None


def content_file_exists(value: str) -> bool:
    path = _expanded_content_path(value)
    return path is not None and path.is_file()


def _is_managed_preparation_path(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    root = (get_local_data_directory() / "pregeneration").resolve()
    path = resolve_content_path(value)
    return path is not None and path.is_relative_to(root)


def content_path_import_error(value: str, original_value: str | None) -> str | None:
    value = value.strip()
    if value != (original_value or "").strip() and _is_managed_preparation_path(value):
        return (
            "Read automatically finds audio managed in Stories. To import audio, "
            "select an exported external pack."
        )
    return None


def content_path_import_errors(
    values: Mapping[str, str],
    original_settings: "AppSettings",
    *,
    pack_pending: bool = False,
) -> tuple[tuple[str, str], ...]:
    errors: list[tuple[str, str]] = []
    pack = values.get("game_pack", "").strip()
    if pack:
        if _expanded_content_path(pack) is None:
            errors.append(("game_pack", "Game pack: the selected file does not exist."))
        elif message := content_path_import_error(pack, original_settings.game_pack):
            errors.append(("game_pack", f"Game pack: {message}"))
    # An importable pack replaces the standalone fields. Check their effective
    # values after preflight, including any external plan it preserves.
    defer_components = pack_pending and bool(pack) and not errors
    for name, value in values.items():
        if name == "game_pack" or (defer_components and name != "live_speaker_corpus"):
            continue
        message = content_path_import_error(value, getattr(original_settings, name))
        if message:
            errors.append((name, f"{name.replace('_', ' ').capitalize()}: {message}"))
    return tuple(errors)


def user_preferences(settings: "AppSettings") -> "AppSettings":
    values = preference_values(asdict(settings))
    if all(
        values[name] == getattr(settings, name) for name in content_path_setting_names
    ):
        return settings
    return replace(
        settings,
        game_pack=settings.game_pack if values["game_pack"] is not None else None,
        story_index=settings.story_index if values["story_index"] is not None else None,
        voice_manifest=settings.voice_manifest
        if values["voice_manifest"] is not None
        else None,
        live_sequence_plan=settings.live_sequence_plan
        if values["live_sequence_plan"] is not None
        else None,
        live_speaker_corpus=settings.live_speaker_corpus
        if values["live_speaker_corpus"] is not None
        else None,
        generated_audio_manifest=settings.generated_audio_manifest
        if values["generated_audio_manifest"] is not None
        else None,
    )


def capture_target_identity(
    capture_mode: str, game_window_title: str | None
) -> tuple[str, str | None]:
    return (
        capture_mode,
        (game_window_title or "").strip().casefold()
        if capture_mode == "window"
        else None,
    )


def reconcile_capture_target(
    original: "AppSettings", candidate: "AppSettings"
) -> tuple["AppSettings", bool]:
    """Keep setup bound to the same target and report when a new one needs setup."""
    changed = capture_target_identity(
        candidate.capture_mode, candidate.game_window_title
    ) != capture_target_identity(original.capture_mode, original.game_window_title)
    if changed:
        candidate = candidate.updated(
            onboarding_completed=False, active_profile_id=None
        )
    elif (
        candidate.capture_mode == "window"
        and candidate.game_window_title != original.game_window_title
    ):
        candidate = candidate.updated(game_window_title=original.game_window_title)
    return candidate, changed


audio_source_policy_labels = {
    "prefer-generated": "Prepared audio, then live TTS",
    "live-tts-only": "Live TTS only",
}
audio_source_policies = tuple(audio_source_policy_labels)
default_audio_source_policy = "prefer-generated"


def normalize_audio_source_policy(value: str) -> str:
    return "prefer-generated" if value == "prefer-game-audio" else value


speech_backends = frozenset(
    {
        "coqui-xtts",
        "chatterbox-nano",
        "moss-tts",
        "qwen-tts",
        "pocket-tts",
        "zonos3-mini",
        "fish-s2-pro",
    }
)
theme_modes = ("system", "light", "dark")
speaker_announcement_modes = {
    "off",
    "all-speakers",
    "narrator-fallback-roles",
}
live_sequence_audio_modes = frozenset({"audio-manual", "audio-auto"})
live_sequence_modes = {"off", "shadow", *live_sequence_audio_modes}

PathInput: TypeAlias = str | Path
Environment: TypeAlias = Mapping[str, str]
WarningHandler: TypeAlias = Callable[[str], None]


def valid_numeric_setting(
    name: str, value: object, minimum: int, maximum: int | None
) -> bool:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        return False
    if name not in (
        "live_interval_ms",
        "live_idle_flush_ms",
        "auto_advance_delay_ms",
    ):
        return True
    seconds = optional_milliseconds_seconds(value)
    return seconds is not None and (
        name == "live_idle_flush_ms" or seconds <= TIMEOUT_MAX
    )


class AppSettingsChanges(TypedDict, total=False):
    onboarding_completed: bool
    live_model_selected: bool
    xtts_terms_accepted: bool
    read_hotkey: str
    live_hotkey: str
    screenshot_directory: str
    ocr_diagnostics_directory: str
    retain_uncertain_frames: bool
    capture_mode: str
    game_window_title: str | None
    live_interval_ms: int
    live_stability_frames: int
    live_idle_flush_ms: int
    live_min_chunk_characters: int
    auto_advance_enabled: bool
    speak_anecdote_hints: bool
    speaker_announcement_mode: str
    announce_speaker_changes: bool
    auto_advance_key: str
    auto_advance_delay_ms: int
    ocr_minimum_confidence: int
    ocr_language: str
    discover_text_layouts: bool
    detect_anecdotes: bool
    read_map_content: bool
    read_screen_pages: bool
    speech_backend: str
    offline_speech_backend: str
    audio_source_policy: str
    tts_model: str | None
    offline_tts_model: str | None
    tts_speaker: str | None
    tts_language: str | None
    tts_speaker_wav: str | None
    tts_profile: str
    offline_tts_profile: str
    output_volume_percent: int
    speech_rate_percent: int
    warm_up_voices: bool
    launch_at_login: bool
    keep_running_on_close: bool
    theme_mode: str
    compact_controls: bool
    game_pack: str | None
    voice_manifest: str | None
    story_index: str | None
    live_sequence_plan: str | None
    live_sequence_mode: str
    live_speaker_corpus: str | None
    generated_audio_manifest: str | None
    narrator_speaker: str | None
    force_live_narrator: bool
    active_profile_id: str | None


def is_live_sequence_audio_mode(value: str) -> bool:
    return value in live_sequence_audio_modes


def legacy_narrator_assignment_forces_live_tts(values: Mapping[str, object]) -> bool:
    assignments = values.get("voice_assignments")
    return isinstance(assignments, Mapping) and any(
        isinstance(character, str)
        and character.strip().casefold() == "narrator"
        and isinstance(source_id, str)
        and source_id.strip()
        for character, source_id in assignments.items()
    )


restart_required_setting_names = (
    "speech_backend",
    "tts_model",
    "tts_speaker",
    "tts_language",
    "tts_speaker_wav",
    "voice_manifest",
    "narrator_speaker",
)


def get_settings_path(*, environment: Environment | None = None) -> Path:
    environment = os.environ if environment is None else environment
    configured_path = environment.get("VNTTS_SETTINGS_FILE")
    if configured_path:
        return Path(configured_path).expanduser()
    return get_config_directory() / "settings.json"


@dataclass(frozen=True)
class AppSettings:
    schema_version: int = settings_schema_version
    onboarding_completed: bool = False
    # Existing profiles already have a live engine. Fresh profiles confirm it in Models.
    live_model_selected: bool = True
    xtts_terms_accepted: bool = False
    read_hotkey: str = field(default_factory=lambda: default_hotkey("h"))
    live_hotkey: str = field(default_factory=lambda: default_hotkey("l"))
    screenshot_directory: str = field(
        default_factory=lambda: str(get_local_data_directory() / "screenshots"),
        metadata={"support_sensitivity": "path"},
    )
    ocr_diagnostics_directory: str = field(
        default_factory=lambda: str(get_local_data_directory() / "ocr-diagnostics"),
        metadata={"support_sensitivity": "path"},
    )
    retain_uncertain_frames: bool = False
    capture_mode: str = "screen"
    game_window_title: str | None = None
    live_interval_ms: int = 200
    live_stability_frames: int = 2
    live_idle_flush_ms: int = 400
    live_min_chunk_characters: int = 20
    auto_advance_enabled: bool = True
    speak_anecdote_hints: bool = False
    speaker_announcement_mode: str = "narrator-fallback-roles"
    # Compatibility for callers and settings written before schema 24.
    announce_speaker_changes: bool = False
    auto_advance_key: str = "space"
    auto_advance_delay_ms: int = 350
    ocr_minimum_confidence: int = 60
    ocr_language: str = "eng"
    discover_text_layouts: bool = True
    detect_anecdotes: bool = True
    read_map_content: bool = True
    read_screen_pages: bool = False
    speech_backend: str = "pocket-tts"
    offline_speech_backend: str = ""
    audio_source_policy: str = default_audio_source_policy
    tts_model: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path-or-id"},
    )
    offline_tts_model: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path-or-id"},
    )
    tts_speaker: str | None = None
    tts_language: str | None = None
    tts_speaker_wav: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    tts_profile: str = "stable"
    offline_tts_profile: str = ""
    output_volume_percent: int = 100
    speech_rate_percent: int = 100
    warm_up_voices: bool = False
    launch_at_login: bool = False
    keep_running_on_close: bool = False
    theme_mode: str = "system"
    compact_controls: bool = False
    game_pack: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    voice_manifest: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    story_index: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    live_sequence_plan: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    live_sequence_mode: str = "off"
    live_speaker_corpus: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    generated_audio_manifest: str | None = field(
        default=None,
        metadata={"support_sensitivity": "path"},
    )
    narrator_speaker: str | None = None
    force_live_narrator: bool = False
    active_profile_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audio_source_policy",
            normalize_audio_source_policy(self.audio_source_policy),
        )
        if not self.offline_speech_backend:
            object.__setattr__(self, "offline_speech_backend", self.speech_backend)
            object.__setattr__(self, "offline_tts_model", self.tts_model)
            object.__setattr__(self, "offline_tts_profile", self.tts_profile)
        elif not self.offline_tts_profile:
            object.__setattr__(self, "offline_tts_profile", self.tts_profile)
        if is_windows_x64() and "fish-s2-pro" in (
            self.speech_backend,
            self.offline_speech_backend,
        ):
            from vntts.speech.backends.fish.model import fish_runtime_source

            # Migrate active preferences only. Existing recordings keep their
            # original model identity, including those made with Windows MLX.
            if self.speech_backend == "fish-s2-pro":
                object.__setattr__(
                    self, "tts_model", fish_runtime_source(self.tts_model)
                )
            if self.offline_speech_backend == "fish-s2-pro":
                object.__setattr__(
                    self,
                    "offline_tts_model",
                    fish_runtime_source(self.offline_tts_model),
                )

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, object],
        *,
        warn: WarningHandler | None = None,
        fallback: Self | None = None,
    ) -> Self:
        report: WarningHandler = (lambda _message: None) if warn is None else warn
        defaults = cls() if fallback is None else fallback
        parsed: dict[str, object] = asdict(defaults)
        source_schema = values.get("schema_version", 0)
        if isinstance(source_schema, bool) or not isinstance(source_schema, int):
            source_schema = 0

        string_fields = (
            "read_hotkey",
            "live_hotkey",
            "screenshot_directory",
            "ocr_diagnostics_directory",
            "ocr_language",
            "auto_advance_key",
            "speech_backend",
            "audio_source_policy",
            "speaker_announcement_mode",
            "live_sequence_mode",
            "theme_mode",
        )
        optional_string_fields = (
            "tts_model",
            "offline_tts_model",
            "tts_speaker",
            "tts_language",
            "tts_speaker_wav",
            "game_pack",
            "voice_manifest",
            "story_index",
            "live_sequence_plan",
            "live_speaker_corpus",
            "generated_audio_manifest",
            "narrator_speaker",
            "game_window_title",
            "active_profile_id",
        )
        numeric_fields = {
            "live_interval_ms": (1, None),
            "live_stability_frames": (2, sys.maxsize),
            "live_idle_flush_ms": (1, None),
            "live_min_chunk_characters": (1, None),
            "auto_advance_delay_ms": (0, None),
            "ocr_minimum_confidence": (0, 100),
            "output_volume_percent": (0, 100),
            "speech_rate_percent": (50, 150),
        }
        boolean_fields = (
            "onboarding_completed",
            "live_model_selected",
            "xtts_terms_accepted",
            "retain_uncertain_frames",
            "warm_up_voices",
            "launch_at_login",
            "keep_running_on_close",
            "compact_controls",
            "auto_advance_enabled",
            "speak_anecdote_hints",
            "announce_speaker_changes",
            "force_live_narrator",
            "discover_text_layouts",
            "detect_anecdotes",
            "read_map_content",
            "read_screen_pages",
        )

        for name in string_fields:
            value = values.get(name, getattr(defaults, name))
            if isinstance(value, str) and value.strip():
                parsed[name] = value.strip()
            else:
                report(f"Invalid {name!r} setting; using its default")
                if name == "live_sequence_mode" and fallback is None:
                    parsed[name] = "off"

        for name in optional_string_fields:
            value = values.get(name, getattr(defaults, name))
            if value is None:
                parsed[name] = None
            elif isinstance(value, str) and value.strip():
                parsed[name] = value.strip()
            else:
                report(f"Invalid {name!r} setting; using its default")

        for name, (minimum, maximum) in numeric_fields.items():
            value = values.get(name, getattr(defaults, name))
            if valid_numeric_setting(name, value, minimum, maximum):
                parsed[name] = value
            else:
                report(f"Invalid {name!r} setting; using its default")

        # Schema 11 shipped the conservative 700ms idle delay as its only
        # effective value. Move that default forward while preserving an
        # explicitly saved 700ms value in current-schema settings.
        if source_schema < 12 and parsed["live_idle_flush_ms"] == 700:
            parsed["live_idle_flush_ms"] = defaults.live_idle_flush_ms

        for name in boolean_fields:
            value = values.get(name, getattr(defaults, name))
            if isinstance(value, bool):
                parsed[name] = value
            else:
                report(f"Invalid {name!r} setting; using its default")

        if source_schema < 32 and "discover_text_layouts" not in values:
            parsed["discover_text_layouts"] = False

        # Schema 27 promotes guarded sequence control for new installations.
        # Settings created before that rollout retain their former conservative
        # behavior when either field was not explicitly persisted.
        if source_schema < 27:
            if "live_sequence_mode" not in values:
                parsed["live_sequence_mode"] = "off"
            if "auto_advance_enabled" not in values:
                parsed["auto_advance_enabled"] = False

        profile = values.get("tts_profile", defaults.tts_profile)
        if isinstance(profile, str) and profile.strip():
            parsed["tts_profile"] = profile.strip().casefold()
        else:
            report("Invalid 'tts_profile' setting; using its default")

        if parsed["speech_backend"] not in speech_backends:
            report("Invalid 'speech_backend' setting; using its default")
            parsed["speech_backend"] = defaults.speech_backend

        offline_backend = values.get("offline_speech_backend", parsed["speech_backend"])
        if (
            isinstance(offline_backend, str)
            and (offline_backend := offline_backend.strip()) in speech_backends
        ):
            parsed["offline_speech_backend"] = offline_backend
        else:
            report("Invalid 'offline_speech_backend' setting; using live engine")
            parsed["offline_speech_backend"] = parsed["speech_backend"]
        if "offline_tts_model" not in values:
            parsed["offline_tts_model"] = parsed["tts_model"]
        offline_profile = values.get("offline_tts_profile", parsed["tts_profile"])
        if isinstance(offline_profile, str) and offline_profile.strip():
            parsed["offline_tts_profile"] = offline_profile.strip().casefold()
        else:
            report("Invalid 'offline_tts_profile' setting; using live profile")
            parsed["offline_tts_profile"] = parsed["tts_profile"]

        capture_mode = values.get("capture_mode", defaults.capture_mode)
        if isinstance(capture_mode, str) and capture_mode in {"screen", "window"}:
            parsed["capture_mode"] = capture_mode
        else:
            report("Invalid 'capture_mode' setting; using its default")

        parsed["audio_source_policy"] = normalize_audio_source_policy(
            str(parsed["audio_source_policy"])
        )
        for name, choices in (
            ("auto_advance_key", {"space", "enter", "right", "down"}),
            ("audio_source_policy", audio_source_policies),
            ("theme_mode", theme_modes),
            ("speaker_announcement_mode", speaker_announcement_modes),
        ):
            if parsed[name] not in choices:
                report(f"Invalid {name!r} setting; using its default")
                parsed[name] = getattr(defaults, name)
        if (
            fallback is None
            and source_schema < 33
            and parsed["audio_source_policy"] == "live-tts-only"
        ):
            parsed["audio_source_policy"] = default_audio_source_policy
        if (
            fallback is None
            and source_schema < 33
            and not parsed["live_sequence_plan"]
            and parsed["live_sequence_mode"] == "audio-auto"
        ):
            parsed["live_sequence_mode"] = "off"
        if parsed["live_sequence_mode"] not in live_sequence_modes:
            report(
                "Invalid 'live_sequence_mode' setting; using saved/default value"
                if fallback is not None
                else "Invalid 'live_sequence_mode' setting; disabling sequence control"
            )
            parsed["live_sequence_mode"] = (
                defaults.live_sequence_mode if fallback is not None else "off"
            )
        if (
            "speaker_announcement_mode" not in values
            and parsed["announce_speaker_changes"]
        ):
            parsed["speaker_announcement_mode"] = "all-speakers"

        parsed["force_live_narrator"] = parsed["force_live_narrator"] or (
            source_schema < 22 and legacy_narrator_assignment_forces_live_tts(values)
        )

        # The keys and values above are validated dynamically from versioned JSON;
        # typeshed cannot express that mapping through dataclasses.replace.
        replace_settings: Callable[..., Self] = replace
        return replace_settings(defaults, **parsed)

    @property
    def effective_tts_profile(self) -> str:
        return speech_model_profile(self.speech_backend, self.tts_profile)

    @property
    def effective_tts_language(self) -> str | None:
        return speech_model_language(self.speech_backend, self.tts_language)

    @property
    def reading_story_index(self) -> str | None:
        """Keep the saved story selection while reading only the screen."""
        return None if self.read_screen_pages else self.story_index

    @property
    def needs_live_speech(self) -> bool:
        return (
            not self.reading_story_index or self.audio_source_policy == "live-tts-only"
        )

    @property
    def show_sequence_controls(self) -> bool:
        return bool(
            self.reading_story_index
            and self.live_sequence_plan
            and is_live_sequence_audio_mode(self.live_sequence_mode)
        )

    @property
    def effective_speaker_announcement_mode(self) -> str:
        if self.speaker_announcement_mode != "off":
            return self.speaker_announcement_mode
        if self.announce_speaker_changes:
            return "all-speakers"
        return "off"

    def with_environment_overrides(
        self,
        environment: Environment | None = None,
        *,
        warn: WarningHandler | None = None,
    ) -> Self:
        environment = os.environ if environment is None else environment
        report: WarningHandler = (lambda _message: None) if warn is None else warn
        values = asdict(self)
        string_overrides = {
            "VNTTS_HOTKEY": "read_hotkey",
            "VNTTS_LIVE_HOTKEY": "live_hotkey",
            "VNTTS_SCREENSHOT_DIR": "screenshot_directory",
            "VNTTS_OCR_DIAGNOSTICS_DIR": "ocr_diagnostics_directory",
            "VNTTS_TTS_MODEL": "tts_model",
            "VNTTS_TTS_SPEAKER": "tts_speaker",
            "VNTTS_TTS_LANGUAGE": "tts_language",
            "VNTTS_TTS_SPEAKER_WAV": "tts_speaker_wav",
            "VNTTS_TTS_PROFILE": "tts_profile",
            "VNTTS_GAME_PACK": "game_pack",
            "VNTTS_VOICE_MANIFEST": "voice_manifest",
            "VNTTS_STORY_INDEX": "story_index",
            "VNTTS_LIVE_SEQUENCE_PLAN": "live_sequence_plan",
            "VNTTS_LIVE_SPEAKER_CORPUS": "live_speaker_corpus",
            "VNTTS_GENERATED_AUDIO_MANIFEST": "generated_audio_manifest",
            "VNTTS_NARRATOR_SPEAKER": "narrator_speaker",
            "VNTTS_OCR_LANGUAGE": "ocr_language",
            "VNTTS_SPEECH_BACKEND": "speech_backend",
            "VNTTS_AUDIO_SOURCE_POLICY": "audio_source_policy",
            "VNTTS_LIVE_SEQUENCE_MODE": "live_sequence_mode",
            "VNTTS_CAPTURE_MODE": "capture_mode",
            "VNTTS_GAME_WINDOW_TITLE": "game_window_title",
        }
        numeric_overrides = {
            "VNTTS_LIVE_INTERVAL_MS": "live_interval_ms",
            "VNTTS_LIVE_STABILITY_FRAMES": "live_stability_frames",
            "VNTTS_LIVE_IDLE_FLUSH_MS": "live_idle_flush_ms",
            "VNTTS_LIVE_MIN_CHUNK_CHARACTERS": "live_min_chunk_characters",
            "VNTTS_OCR_MINIMUM_CONFIDENCE": "ocr_minimum_confidence",
            "VNTTS_OUTPUT_VOLUME_PERCENT": "output_volume_percent",
            "VNTTS_SPEECH_RATE_PERCENT": "speech_rate_percent",
        }
        for environment_name, setting_name in string_overrides.items():
            if configured := environment.get(environment_name):
                if setting_name.endswith("_hotkey"):
                    try:
                        keyboard.HotKey.parse(configured)
                    except TypeError, ValueError:
                        report(
                            f"Invalid {environment_name} {configured!r}; "
                            "using saved/default value"
                        )
                        continue
                values[setting_name] = configured
                if setting_name == "speech_backend" and configured in speech_backends:
                    values["live_model_selected"] = True

        # Legacy settings had one engine for both paths. Keep its environment
        # overrides linked until the saved live and offline values diverge.
        for live_name, live_field, offline_field in (
            ("VNTTS_SPEECH_BACKEND", "speech_backend", "offline_speech_backend"),
            ("VNTTS_TTS_MODEL", "tts_model", "offline_tts_model"),
            ("VNTTS_TTS_PROFILE", "tts_profile", "offline_tts_profile"),
        ):
            configured = environment.get(live_name, "").strip()
            if (
                configured
                and (live_field != "speech_backend" or configured in speech_backends)
                and getattr(self, live_field) == getattr(self, offline_field)
            ):
                values[offline_field] = configured

        for environment_name, setting_name in numeric_overrides.items():
            configured = environment.get(environment_name)
            if configured is None:
                continue
            try:
                values[setting_name] = int(configured)
            except ValueError:
                report(
                    f"Invalid {environment_name} {configured!r}; using saved/default value"
                )

        return self.from_mapping(values, warn=report, fallback=self)

    def save(self, path: PathInput | None = None) -> Path:
        path = get_settings_path() if path is None else Path(path).expanduser()
        write_versioned_json(
            path, settings_schema_version, preference_values(asdict(self))
        )
        return path

    def updated(self, **changes: Unpack[AppSettingsChanges]) -> Self:
        return replace(self, **changes)

    @property
    def live_model_choice(self) -> str:
        return speech_model_choice(self.speech_backend, self.tts_model)

    @property
    def effective_tts_model(self) -> str | None:
        # Older Pocket profiles can retain the inactive XTTS or MOSS model field.
        return speech_model_selection(self.live_model_choice, self.tts_model)[1]

    @property
    def offline_model_choice(self) -> str:
        return speech_model_choice(self.offline_speech_backend, self.offline_tts_model)

    def with_offline_preferences(self, selected: "AppSettings") -> Self:
        return self.updated(
            offline_speech_backend=selected.offline_speech_backend,
            offline_tts_model=selected.offline_tts_model,
            offline_tts_profile=selected.offline_tts_profile,
        )

    def with_live_model(self, choice: str) -> Self:
        if choice == self.live_model_choice:
            return self.updated(live_model_selected=True)
        backend, model = speech_model_selection(choice)
        return self.updated(
            live_model_selected=True,
            speech_backend=backend,
            tts_model=model,
            tts_profile=speech_model_profile(backend, "stable"),
        )

    def game_content(self) -> dict[str, str | None]:
        return {
            name: getattr(self, name)
            for name in (*content_path_setting_names, "live_sequence_mode")
        }

    def with_game_content(self, content: Mapping[str, str | None]) -> Self:
        return self.updated(
            game_pack=content["game_pack"],
            story_index=content["story_index"],
            voice_manifest=content["voice_manifest"],
            live_sequence_plan=content["live_sequence_plan"],
            live_speaker_corpus=content["live_speaker_corpus"],
            generated_audio_manifest=content["generated_audio_manifest"],
            live_sequence_mode=content["live_sequence_mode"] or "off",
        )


def restart_required_setting_changes(
    current: object, requested: object
) -> tuple[str, ...]:
    """Return fields that require replacing the loaded speech runtime."""
    if not isinstance(current, AppSettings) or not isinstance(requested, AppSettings):
        raise TypeError("Restart comparison requires AppSettings values")
    return tuple(
        name
        for name in restart_required_setting_names
        if getattr(current, name) != getattr(requested, name)
    )


def preserve_loaded_runtime_settings(
    current: AppSettings, requested: AppSettings
) -> AppSettings:
    """Apply ordinary settings while retaining the loaded runtime identity."""
    changes = restart_required_setting_changes(current, requested)
    if not changes:
        return requested
    return requested.updated(**{name: getattr(current, name) for name in changes})


def pending_setup_path(settings: Path) -> Path:
    return settings.with_name(f"{settings.name}.pending.json")


def load_app_settings(
    path: PathInput | None = None,
    *,
    environment: Environment | None = None,
    warn: WarningHandler | None = None,
    on_game_pack_error: Callable[[Exception], None] | None = None,
    on_fallback: Callable[[], None] | None = None,
    on_snapshot: Callable[[AppSettings, bytes | None], None] | None = None,
    default_capture_mode: str = "screen",
    managed_output: bool = False,
) -> AppSettings:
    environment = os.environ if environment is None else environment
    report: WarningHandler = (
        (lambda message: print(message, file=sys.stderr)) if warn is None else warn
    )
    path = (
        get_settings_path(environment=environment)
        if path is None
        else Path(path).expanduser()
    )

    if pending_setup_path(path).exists():
        from vntts.setup_commit import recover_setup

        recover_setup(path)

    def fallback() -> AppSettings:
        if on_fallback is not None:
            on_fallback()
        return AppSettings(
            capture_mode=default_capture_mode,
            offline_speech_backend="moss-tts",
            live_model_selected=False,
        )

    revision: bytes | None = None

    def remember_revision(value: bytes) -> None:
        nonlocal revision
        revision = value

    saved_settings = load_versioned_json(
        path,
        schema_version=settings_schema_version,
        document_name="settings",
        decode=lambda values: AppSettings.from_mapping(
            preference_values(values), warn=report
        ),
        fallback=fallback,
        warn=report,
        allow_older=True,
        allow_unversioned=True,
        on_revision=remember_revision,
    )
    # Reuse admission only for projections from this one decoded settings snapshot.
    admitted_packs: dict[Path, GamePackImport] = {}
    settings = apply_app_settings_overrides(
        saved_settings,
        environment=environment,
        warn=report,
        on_game_pack_error=on_game_pack_error,
        _admitted_packs=admitted_packs,
    )
    if on_snapshot is not None:
        persisted = apply_app_settings_overrides(
            saved_settings,
            environment={},
            warn=lambda _message: None,
            on_game_pack_error=lambda _error: None,
            _admitted_packs=admitted_packs,
        )
        on_snapshot(persisted, revision)
    if managed_output:
        root = get_local_data_directory()
        settings = settings.updated(
            screenshot_directory=str(root / "screenshots"),
            ocr_diagnostics_directory=str(root / "ocr-diagnostics"),
        )
    return settings


def apply_app_settings_overrides(
    settings: AppSettings,
    *,
    environment: Environment | None = None,
    warn: WarningHandler | None = None,
    on_game_pack_error: Callable[[Exception], None] | None = None,
    _admitted_packs: dict[Path, GamePackImport] | None = None,
) -> AppSettings:
    """Apply environment and pack settings to an already decoded snapshot."""
    environment = os.environ if environment is None else environment
    report: WarningHandler = (
        (lambda message: print(message, file=sys.stderr)) if warn is None else warn
    )
    settings = settings.with_environment_overrides(environment, warn=report)
    if settings.game_pack:
        from vntts.game_pack import GamePackError, import_game_pack

        try:
            path = Path(settings.game_pack).expanduser().resolve()
            imported = (
                _admitted_packs.get(path) if _admitted_packs is not None else None
            )
            if imported is None:
                imported = import_game_pack(path)
                if _admitted_packs is not None:
                    _admitted_packs[path] = imported
            settings = imported.apply_to(settings, preserve_external_sequence=True)
        except (GamePackError, OSError) as error:
            if on_game_pack_error is None:
                raise
            on_game_pack_error(error)
    return settings

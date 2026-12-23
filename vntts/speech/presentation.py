"""User-facing speech identity, shared by setup, preparation and reading."""

import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from vntts.release_backends import (
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICES,
    SPEECH_BACKEND_LABELS,
    SPEECH_MODEL_LABELS,
    speech_model_choice,
)
from vntts.settings import AppSettings
from vntts.speech.backends.fish.model import DRAMA_REPO
from vntts.speech.backends.pocket import model as pocket_model
from vntts.voice_library import VoiceLibrary
from vntts.voices import (
    compatible_voice_binding,
    pocket_tts_preset_voices,
    voice_binding_label,
)


def speech_runtime_label(backend: object | None) -> str:
    """Describe reported compute placement without guessing from settings."""
    from vntts.reading.audio_backend import GeneratedAudioFallbackBackend

    if isinstance(backend, GeneratedAudioFallbackBackend):
        backend = backend.live_backend
    if backend is None:
        return "Compute: engine not loaded."
    status = getattr(backend, "runtime_status", ...)
    if isinstance(status, str) and status.strip():
        return f"Compute: {status.strip()}"
    if status is None:
        return "Compute: engine not running (or still loading)."
    health = getattr(backend, "health", None)
    if isinstance(health, dict):
        process = getattr(backend, "process", None)
        poll = getattr(process, "poll", None)
        if not callable(poll) or poll() is not None:
            return "Compute: engine not running."
        device = health.get("device")
        if isinstance(device, str) and device not in {"", "unknown", "None"}:
            accelerator = health.get("accelerator")
            name = accelerator.get("name") if isinstance(accelerator, dict) else None
            return f"Compute: {device.upper()}" + (
                f" ({name})" if isinstance(name, str) and name else ""
            )
    return "Compute device: unknown (not reported by the engine yet)."


def _engine_model_identity(
    backend: str, model: str | None = None, *, pocket_cloning: bool = False
) -> tuple[str, str]:
    engine = SPEECH_BACKEND_LABELS.get(backend, backend)
    if backend == "pocket-tts":
        name = SPEECH_MODEL_LABELS[speech_model_choice(backend, model)]
        model = (
            f"{name} with voice cloning" if pocket_cloning else f"{name} preset-only"
        )
    elif backend == "moss-tts":
        from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested

        if moss_cpp_requested(model):
            from vntts.speech.backends.moss.cpp_installation import configured_paths

            model = configured_paths(model)[1].name
        elif not model:
            from vntts.speech.backends.moss.profiles import default_moss_tts_model

            model = default_moss_tts_model
    elif backend == "zonos3-mini":
        from vntts.speech.backends.zonos.model import MODEL_REPO

        model = MODEL_REPO
    elif backend == "fish-s2-pro":
        from vntts.speech.backends.fish.model import fish_runtime_source

        model = fish_runtime_source(model)
    elif backend == "qwen-tts":
        from vntts.speech.backends.qwen.model import QWEN_CUDA_MODEL, QWEN_MODEL

        model = QWEN_CUDA_MODEL if sys.platform == "win32" else QWEN_MODEL
    elif not model:
        model = {
            "coqui-xtts": "tts_models/multilingual/multi-dataset/xtts_v2",
            "chatterbox-nano": "Chatterbox Nano (default model)",
        }.get(backend, "Backend default")
    return engine, model


def engine_model_label(
    backend: str,
    model: str | None = None,
    *,
    pocket_cloning: bool = False,
) -> str:
    engine, model = _engine_model_identity(
        backend, model, pocket_cloning=pocket_cloning
    )
    return f"Engine: {engine}\nModel: {model}"


def speech_model_label(
    backend: str, model: str | None = None, *, pocket_cloning: bool = False
) -> str:
    _, model = _engine_model_identity(backend, model, pocket_cloning=pocket_cloning)
    name = readable_model_name(model)
    return (
        f"MOSS {name}" if backend == "moss-tts" and name.startswith("Local ") else name
    )


def readable_voice_label(voice: str) -> str:
    name, _, identity = voice.partition("; voice ID: ")
    candidate = identity.removeprefix("player-candidate:")
    if identity.startswith("player-candidate:") and re.fullmatch(
        r"[0-9a-f]{64}", candidate
    ):
        prefix, suffix = "Player candidate ", " " + candidate[:12]
        if name.startswith(prefix) and name.endswith(suffix):
            return name[len(prefix) : -len(suffix)]
    return name


def speech_configuration_rows(
    settings: AppSettings, *, narrator: object | None = None
) -> tuple[tuple[str, str], ...]:
    engine, model = _engine_model_identity(
        settings.speech_backend,
        settings.effective_tts_model,
        pocket_cloning=settings.speech_backend == "pocket-tts"
        and pocket_model.pocket_model_ready(settings.effective_tts_model),
    )
    return (
        (
            "Narrator",
            readable_voice_label(str(narrator or narrator_voice_label(settings))),
        ),
        ("Engine", "MOSS" if settings.speech_backend == "moss-tts" else engine),
        ("Model", readable_model_name(model)),
    )


def compact_runtime_label(message: str) -> str:
    """Hide placement counters, never devices, warnings or fallback reasons."""
    message = re.sub(
        r"\s*\(\d+(?:/\d+)? GPU layers\)|, \d+/\d+ GPU layers", "", message
    )
    return re.sub(r"; auxiliary CPU workers: \d+", "", message)


def readable_model_name(model: object | None) -> str:
    """Keep known model names readable; retain exact identity in details."""
    if not model:
        return "Default model"
    parts = str(model).replace("\\", "/").rstrip("/").split("/")
    name = parts[-1]
    if len(parts) >= 3 and parts[-2] == "snapshots":
        repository = parts[-3].split("--", 2)
        if len(repository) == 3 and repository[0] == "models":
            name = repository[2] or name
    aliases = {
        "MOSS-TTS-Local-Transformer-v1.5-MLX-int8": "Local v1.5 (8-bit MLX)",
        "moss-tts-local-v1.5-mlx-int8": "Local v1.5 (8-bit MLX)",
        "moss-tts-local-1.5-q8_0.gguf": "Local v1.5 (8-bit GGUF)",
        "xtts_v2": "XTTS v2",
        "fish-audio-s2-pro-8bit": "Fish S2 Pro (8-bit)",
        "fishaudio-s2-pro-MLX-4bit": "Fish S2 Pro (4-bit)",
        DRAMA_REPO.rsplit("/", 1)[-1]: SPEECH_MODEL_LABELS[FISH_DRAMA_CHOICE],
        **{
            choice: SPEECH_MODEL_LABELS[choice]
            for choice in (FISH_DRAMA_CHOICE, *FISH_GGUF_CHOICES)
        },
    }
    if str(model).startswith("openmoss-cpp:"):
        return "OpenMOSS"
    if str(model).startswith("Zyphra/ZONOS3-Mini@"):
        return "ZONOS3-Mini"
    return aliases.get(
        name.partition("@")[0], name if len(name) <= 70 else "Custom model"
    )


@dataclass(frozen=True)
class PlaybackDetails:
    voice: str
    source: str
    engine: str | None = None
    model: str | None = None


def _playback_engine(provider: str) -> str | None:
    if provider in {"", "engine not recorded"}:
        return None
    return (
        "MOSS"
        if provider == "moss-tts"
        else SPEECH_BACKEND_LABELS.get(provider, provider)
    )


def _recorded_playback_details(source: str) -> PlaybackDetails:
    recorded_voice = "Voice not recorded"
    for part in source.split("; "):
        if part.startswith("source voice: "):
            recorded_voice = part.removeprefix("source voice: ")
        elif part.startswith("voice ID: "):
            recorded_voice = readable_voice_label(recorded_voice + "; " + part)
    provider = source.partition("Recorded with: ")[2].split("; ")[0]
    model = source.partition("; model: ")[2].split("; ")[0]
    return PlaybackDetails(
        voice=recorded_voice,
        source="Prepared recording",
        engine=_playback_engine(provider),
        model=readable_model_name(model) if model not in {"", "not recorded"} else None,
    )


def playback_details(source: str, voice: str) -> PlaybackDetails:
    """Summarize the diagnostic source; never substitute live defaults for a WAV."""
    voice = readable_voice_label(voice)
    if "/" in voice or "\\" in voice:
        voice = "Reference: " + voice.replace("\\", "/").rsplit("/", 1)[-1]
    if source.startswith("Generated audio"):
        return _recorded_playback_details(source)
    if source.startswith("Original game audio"):
        label = "Original game audio"
        if source.endswith(", completion unavailable)"):
            label += " (duration unknown)"
        return PlaybackDetails("Original game voice", label)
    if source.startswith("Original game cue"):
        _, separator, following = source.partition(", then ")
        if separator:
            details = playback_details(following, voice)
            return replace(details, source=f"Game sound, then {details.source.lower()}")
        return PlaybackDetails(voice, "Game sound, followed by speech")
    if source.startswith("Authorized live fallback "):
        identity = source.partition("(")[2].removesuffix(")")
        provider, _, model = identity.partition("/")
        return PlaybackDetails(
            voice,
            "New speech",
            engine=_playback_engine(provider),
            model=readable_model_name(model) if model and model != "None" else None,
        )
    if source in {"Authorized silent audio event omission", "No speech (symbols)"}:
        return PlaybackDetails("None", "Silent line")
    if "memory cache" in source or "persistent cache" in source:
        return PlaybackDetails(
            voice,
            "Cached speech",
            engine="MOSS" if source.startswith("MOSS ") else None,
        )
    if source.startswith(("MOSS ", "Live TTS (")):
        provider = (
            "moss-tts"
            if source.startswith("MOSS ")
            else source.removeprefix("Live TTS (").removesuffix(")")
        )
        return PlaybackDetails(voice, "New speech", engine=_playback_engine(provider))
    if source in {"Not selected", ""}:
        return PlaybackDetails(voice, "No playback information for this capture")
    return PlaybackDetails(voice, source)


def playback_labels(source: str, voice: str) -> tuple[str, str]:
    """Plain text adapter for playback messages outside structured UI rows."""
    details = playback_details(source, voice)
    lines = [details.source]
    if details.engine:
        lines.append(f"Engine: {details.engine}")
    if details.model:
        lines.append(f"Model: {details.model}")
    return details.voice, "\n".join(lines)


def playback_status_label(message: str) -> str:
    match = re.fullmatch(
        r"Audio source for ([^\n]+): "
        r"(Generated audio \(line [^\n]+\)\nRecorded with: [^\n]+"
        r"|Original game audio \(line [^\n]+, completion (?:\d+(?:\.\d+)?s|unavailable)\)"
        r"|Live TTS \([^\n]+\)"
        r"|MOSS (?:fresh generation|memory cache|persistent cache) \(voice [^\n]+\))",
        message,
    )
    if match is None:
        return message
    source_label = playback_details(match[2], "").source
    return f"{match[1]}: {source_label}"


def narrator_voice_label(
    settings: AppSettings, voice_library: VoiceLibrary | None = None
) -> str:
    binding = (
        compatible_voice_binding(
            voice_library.binding("Narrator"), settings.speech_backend
        )
        if voice_library is not None
        else None
    )
    if binding is not None:
        return voice_binding_label(binding) or "Selected game voice"
    if settings.tts_speaker_wav:
        return f"Reference: {Path(settings.tts_speaker_wav).name}"
    if settings.speech_backend == "pocket-tts":
        return next(
            (
                value.replace("_", " ").title()
                for value in (settings.narrator_speaker, settings.tts_speaker, "alba")
                if value in pocket_tts_preset_voices
            ),
        )
    if settings.speech_backend == "coqui-xtts":
        return settings.narrator_speaker or settings.tts_speaker or "Not chosen yet"
    if settings.speech_backend == "zonos3-mini":
        return "Automatic voice"
    return "Not chosen yet"


def speech_configuration_label(
    settings: AppSettings,
    *,
    narrator: object | None = None,
) -> str:
    return (
        f"Narrator voice: {readable_voice_label(str(narrator or narrator_voice_label(settings)))}\n"
        + engine_model_label(
            settings.speech_backend,
            settings.effective_tts_model,
            pocket_cloning=settings.speech_backend == "pocket-tts"
            and pocket_model.pocket_model_ready(settings.effective_tts_model),
        )
        + f"\nConfigured model: {settings.effective_tts_model or '(automatic)'}"
    )


def reading_policy_label(settings: AppSettings) -> str:
    if settings.audio_source_policy == "live-tts-only":
        policy = "Live TTS only. Saved recordings are bypassed."
    else:
        policy = (
            "Play prepared recordings when they match the current voices. "
            "TTS is used for missing audio."
        )
    if settings.force_live_narrator:
        policy += " Narrator override is on. The live model reads the narrator’s lines."
    return policy

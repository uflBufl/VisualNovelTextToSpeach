"""Construct the selected voice engine and prepare it for the current reading route."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeGuard

from vntts.dialog_capture import TTSInitializationError
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.release_backends import FISH_DRAMA_CHOICE
from vntts.runtime_config import get_tts_configuration
from vntts.speech.backends.coqui.backend import XTTSVoiceRouterBackend
from vntts.speech.backends.moss.cpp_installation import MossCppInstallRequired
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.contracts import SpeechBackend
from vntts.speech.errors import SpeechRuntimeError
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    VoiceEngine,
    pocket_tts_preset_voices,
)

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.settings import AppSettings


class VoiceRouter(Protocol):
    registry: CharacterVoiceRegistry

    def warm_up(self, *, progress: Callable[[int, int, str], None]) -> int: ...


class _LiveBackend(SpeechBackend, VoiceRouter, Protocol):
    def set_volume(self, volume: float) -> None: ...
    def set_speed(self, speed: float) -> None: ...


def _is_voice_engine(value: object) -> TypeGuard[VoiceEngine]:
    return all(
        callable(getattr(value, name, None))
        for name in (
            "speak",
            "synthesize",
            "prepare_synthesis",
            "play",
            "play_prepared",
            "has_speaker",
        )
    )


def _is_live_backend(value: object) -> TypeGuard[_LiveBackend]:
    return all(
        hasattr(value, name) for name in ("registry", "name", "capabilities")
    ) and all(
        callable(getattr(value, name, None))
        for name in (
            "prepare_playback",
            "play_prepared",
            "stop",
            "warm_up",
            "set_volume",
            "set_speed",
        )
    )


def _loading_message(settings: AppSettings) -> str:
    if (
        settings.speech_backend == "fish-s2-pro"
        and settings.live_model_choice == FISH_DRAMA_CHOICE
    ):
        return "Loading Fish Drama 3..."
    return {
        "coqui-xtts": "Loading TTS model...",
        "chatterbox-nano": "Loading Chatterbox Nano...",
        "moss-tts": "Loading MOSS-TTS...",
        "qwen-tts": "Loading Qwen3-TTS...",
        "fish-s2-pro": "Loading Fish S2 Pro...",
        "zonos3-mini": "Loading ZONOS3-Mini...",
        "pocket-tts": "Loading Pocket TTS...",
    }[settings.speech_backend]


def _filter_pocket_voices(
    registry: CharacterVoiceRegistry, *, voice_cloning_ready: bool
) -> None:
    def unavailable(voice: CharacterVoice) -> bool:
        if voice.references:
            return not voice_cloning_ready
        return voice.speaker not in pocket_tts_preset_voices

    # A saved choice takes precedence over the same role in the manifest.
    for name, voice in registry.voices.items():
        if name not in registry.assignments and unavailable(voice):
            registry.assignments[name] = None
    for name, assigned_voice in registry.assignments.items():
        if assigned_voice is not None and unavailable(assigned_voice):
            registry.assignments[name] = None


def _narrator_reference(
    settings: AppSettings, registry: CharacterVoiceRegistry
) -> str | Path | None:
    pocket = settings.speech_backend == "pocket-tts"
    # Filter bindings and select the narrator from the same model snapshot.
    cloning = not pocket or pocket_model.pocket_model_ready(
        settings.effective_tts_model
    )
    if pocket:
        _filter_pocket_voices(registry, voice_cloning_ready=cloning)
    reference: str | Path | None = settings.tts_speaker_wav
    narrator = registry.resolve("Narrator")
    if narrator is not None:
        if narrator.references:
            reference = narrator.references[0]
        elif pocket:
            reference = narrator.speaker
    if (
        not cloning
        and reference is not None
        and str(reference) not in pocket_tts_preset_voices
    ):
        return next(
            (
                name
                for name in (settings.narrator_speaker, settings.tts_speaker)
                if name in pocket_tts_preset_voices
            ),
            "alba",
        )
    return reference


class ReadingSpeechStartup:
    """Bind the engine to the controller before any fallible routing or warm-up."""

    def __init__(self, app: AppController) -> None:
        self._app = app

    def start(self) -> bool:
        app = self._app
        app.status_handler(_loading_message(app.settings))
        if app.shutdown_requested.is_set() or not self.initialize():
            return False
        app.audio_routing.configure_backend()
        if app.shutdown_requested.is_set():
            return False
        self.prepare_voices()
        return not app.shutdown_requested.is_set()

    def initialize(self) -> bool:
        """Acquire the engine. A separate XTTS router adapts its native API."""
        app = self._app
        try:
            if app.settings.speech_backend != "coqui-xtts":
                backend = self._worker_backend()
                if backend is None:
                    return False
                app.tts = app.voice_router = app.speech_backend = backend
                return not app.shutdown_requested.is_set()
            app.model_assets.configure_environment()
            if app.shutdown_requested.is_set():
                return False
            xtts = self._xtts_engine()
            app.tts = xtts
        except Exception as error:
            app.error_handler(
                error
                if isinstance(error, (MossCppInstallRequired, SpeechRuntimeError))
                else TTSInitializationError(str(error))
            )
            return False
        if app.shutdown_requested.is_set():
            return False
        router = app.voice_router_initializer(xtts, app.settings, app.error_handler)
        if router is None or app.shutdown_requested.is_set():
            return False
        app.voice_router = router
        app.speech_backend = XTTSVoiceRouterBackend(router)
        return True

    def _xtts_engine(self) -> VoiceEngine:
        app = self._app
        if app.settings.xtts_terms_accepted:
            os.environ["COQUI_TOS_AGREED"] = "1"
        options = {} if app.allow_model_downloads else {"allow_download": False}
        engine = app.tts_factory(**get_tts_configuration(app.settings), **options)
        if not _is_voice_engine(engine):
            raise TypeError("XTTS engine does not implement voice routing")
        return engine

    def _worker_backend(self) -> _LiveBackend | None:
        app = self._app
        settings = app.settings
        app.model_assets.configure_huggingface_environment()
        if app.shutdown_requested.is_set():
            return None
        registry = app.voice_registry_initializer(settings, app.error_handler)
        if registry is None or app.shutdown_requested.is_set():
            return None
        # The tray installs retained worker factories after AppController construction.
        factory = {
            "chatterbox-nano": app.chatterbox_backend_factory,
            "moss-tts": app.moss_backend_factory,
            "qwen-tts": app.qwen_backend_factory,
            "fish-s2-pro": app.fish_backend_factory,
            "zonos3-mini": app.zonos_backend_factory,
            "pocket-tts": app.pocket_backend_factory,
        }[settings.speech_backend]
        options = self._worker_options(factory, registry)
        if app.shutdown_requested.is_set():
            return None
        backend = factory(registry, **options)
        if not _is_live_backend(backend):
            raise TypeError("Speech backend does not implement typed voice routing")
        return backend

    def _worker_options(
        self, factory: object, registry: CharacterVoiceRegistry
    ) -> dict[str, object]:
        app = self._app
        settings = app.settings
        options: dict[str, object] = {
            "narrator_reference": _narrator_reference(settings, registry),
            "volume": settings.output_volume_percent / 100,
        }
        if not app.allow_model_downloads:
            options["allow_download"] = False
        if (
            getattr(factory, "supports_deferred_startup", False) is True
            and not settings.needs_live_speech
        ):
            options["defer_startup"] = True
        if getattr(factory, "supports_startup_cancellation", False) is True:
            options["startup_cancellation"] = app.shutdown_requested
        if getattr(factory, "supports_startup_progress", False) is True:
            options["startup_progress"] = app.status_handler
        if settings.speech_backend == "moss-tts":
            options.update(
                model_name=settings.effective_tts_model,
                language=settings.tts_language or "English",
                generation_profile=settings.tts_profile,
            )
        elif settings.speech_backend == "fish-s2-pro" or (
            settings.speech_backend == "pocket-tts" and settings.effective_tts_model
        ):
            options["model_name"] = settings.effective_tts_model
        elif settings.speech_backend in {"qwen-tts", "zonos3-mini"}:
            options["generation_profile"] = "stable"
        return options

    def prepare_voices(self) -> None:
        """Only live dialogue and applicable announcements need a foreground load."""
        app = self._app
        backend = app.tts

        def progress(current: int, total: int, character: str) -> None:
            if app.tts is backend and not app.shutdown_requested.is_set():
                app.status_handler(f"Warming voice {current}/{total}: {character}")

        if getattr(backend, "deferred_startup", False) is True:
            load = getattr(backend, "load", None)
            background = getattr(backend, "load_in_background", None)
            if not callable(load) or not callable(background):
                raise TypeError("Deferred speech backend has no startup owner")
            routed = app.speech_backend
            if isinstance(
                routed, GeneratedAudioFallbackBackend
            ) and app.audio_routing.has_prepared_content(routed):
                if not app.speaker_announcements.needs_live_engine(routed):
                    app.status_handler(
                        "Prepared audio is ready; loading the fallback speech model in the background..."
                    )
                    if not app.shutdown_requested.is_set():
                        background(
                            warm_up=app.settings.warm_up_voices, progress=progress
                        )
                    return
                app.status_handler("Preparing speaker announcements before reading...")
                if app.shutdown_requested.is_set():
                    return
                try:
                    load()
                except Exception as error:
                    if app.shutdown_requested.is_set():
                        raise
                    app.speaker_announcements.report_error(error, startup=True)
                    return
            elif not app.shutdown_requested.is_set():
                load()

        if app.settings.warm_up_voices and not app.shutdown_requested.is_set():
            self._warm_up(progress)

    def _warm_up(self, progress: Callable[[int, int, str], None]) -> None:
        app = self._app
        router = app.voice_router
        assert router is not None
        app.status_handler("Warming speech model and voices...")
        if app.shutdown_requested.is_set():
            return
        try:
            warmed = router.warm_up(progress=progress)
        except Exception as error:
            if not app.shutdown_requested.is_set():
                app.error_handler(error)
                app.status_handler(
                    "Voice warm-up was incomplete; voices will load on demand"
                )
        else:
            if not app.shutdown_requested.is_set():
                app.status_handler(f"Speech model and {warmed} voices ready")

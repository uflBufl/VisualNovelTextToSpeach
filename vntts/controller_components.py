"""Explicit coordination boundaries behind :class:`AppController`."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Callable, Protocol, TypeGuard, runtime_checkable
from uuid import uuid4

if TYPE_CHECKING:
    from vntts.controller import (
        AppController,
        _Executor,
        _ExecutorFuture,
        _StoryObservationLease,
        _VoiceRouter,
    )

from vntts.asset_integrity import ModelIntegrityError
from vntts.audio.observer import playback_started_context
from vntts.audio.playback import PlaybackOutcome, PreparedPlayback
from vntts.audio.playback import TypedPlaybackBackend as _TypedPlaybackBackend
from vntts.audio.system import system_output_available
from vntts.capture.screenshot import ScreenCaptureError, get_screenshot_directory
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowGeometry, WindowInfo
from vntts.chapter_voice_preload import (
    ChapterDialogue,
    ChapterVoicePreloader,
    StoryMatchingCancelled,
)
from vntts.cleanup import cleanup_on_exit
from vntts.diagnostics import DiagnosticSnapshot
from vntts.dialog import is_empty
from vntts.dialog_capture import (
    DialogFrameEquivalence,
    OCRError,
    OCRUncertainError,
    TTSInitializationError,
    analyze_dialog_snapshot,
    dialog_completion_cue_visible,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
)
from vntts.generated_audio import (
    AudioEventOmissionRoute,
    GeneratedAudioFallbackBackend,
    GeneratedAudioLibrary,
    LiveSpeechRequired,
    PendingGeneratedAudioRoute,
    RouteDecision,
    _narrator_fallback_role,
)
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.sparse import cached_sparse_ocr_model
from vntts.ocr.worker import (
    cancel_pending_ocr,
    close_ocr_worker,
    configure_sparse_ocr,
    open_ocr_worker,
)
from vntts.reading.auto_advance_policy import auto_advance_control_state
from vntts.reading.snapshot import read_live_snapshot
from vntts.reading.speech import play_typed_text, raise_playback_failure
from vntts.reading.tracking import IncrementalDialogTracker
from vntts.reading_diagnostics import record_diagnostic_event
from vntts.runtime_config import (
    get_auto_advance_delay_seconds,
    get_tts_configuration,
)
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    is_reverse1999_window,
    preserve_loaded_runtime_settings,
)
from vntts.speaker_announcements import announcement_label
from vntts.speech.backends.coqui.backend import XTTSVoiceRouterBackend
from vntts.speech.backends.moss.cpp_installation import MossCppInstallRequired
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import SpeechRuntimeError
from vntts.speech.lifecycle import clear_voice_memory_caches
from vntts.speech.synthesis import SynthesisCachePolicy
from vntts.voice_library import VoiceLibraryReadSnapshot
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    VoiceChoice,
    VoiceEngine,
    default_voice_choice_id,
    is_narrator,
    normalize_character_name,
    pocket_tts_preset_voices,
    registry_with_voice_library,
    remember_voice_binding,
    voice_binding_source_id,
)

READING_STOPPED_STATUS = "Reading and speech stopped"


def _prefer_dialogue(settings: AppSettings) -> bool:
    # A full-page entry can also produce a confident but cropped lower line.
    return not (
        settings.discover_text_layouts
        and (settings.detect_anecdotes or settings.read_map_content)
        and is_reverse1999_window(settings.capture_mode, settings.game_window_title)
    )


class _LiveToggle(Protocol):
    def toggle(self) -> bool: ...


class _SpeechChunk(Protocol):
    character: str
    text: str


class _Cancellation(Protocol):
    def is_set(self) -> bool: ...
    def set(self) -> None: ...


@runtime_checkable
class _LiveVoiceRouter(_TypedPlaybackBackend, Protocol):
    registry: CharacterVoiceRegistry
    name: str
    capabilities: SpeechBackendCapabilities

    def stop(self) -> bool: ...

    def warm_up(self, *, progress: Callable[[int, int, str], None]) -> int: ...

    def set_volume(self, volume: float) -> None: ...

    def set_speed(self, speed: float) -> None: ...


@runtime_checkable
class _XTTSVoiceRouter(Protocol):
    tts: object
    registry: CharacterVoiceRegistry
    narrator_voice: CharacterVoice | None

    def prepare_playback(
        self,
        character: str,
        text: str,
        *,
        synthesis_options: Mapping[str, object] | None,
        cache_policy: SynthesisCachePolicy,
        cancellation: Callable[[], bool],
    ) -> PreparedPlayback: ...

    def play_prepared(
        self,
        prepared: PreparedPlayback,
        *,
        playback_guard: Callable[[], bool] | None,
    ) -> PlaybackOutcome: ...

    def warm_up(self, *, progress: Callable[[int, int, str], None]) -> int: ...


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


def _is_live_voice_router(value: object) -> TypeGuard[_LiveVoiceRouter]:
    return (
        value is not None
        and all(hasattr(value, name) for name in ("registry", "name", "capabilities"))
        and all(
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
    )


def _is_xtts_voice_router(value: object) -> TypeGuard[_XTTSVoiceRouter]:
    return (
        value is not None
        and all(hasattr(value, name) for name in ("tts", "registry", "narrator_voice"))
        and all(
            callable(getattr(value, name, None))
            for name in ("prepare_playback", "play_prepared", "warm_up")
        )
    )


def create_live_toggle(live_reader: _LiveToggle) -> Callable[[], None]:
    def toggle_live_reading() -> None:
        if live_reader.toggle():
            print("Live reading started")
        else:
            print("Live reading stopping")

    return toggle_live_reading


def speak_live_chunk(
    voice_router: _TypedPlaybackBackend,
    chunk: _SpeechChunk,
    playback_guard: Callable[[], bool] | None = None,
) -> bool | None:
    print(f"{chunk.character} is speaking now (live)")
    print(chunk.text)
    if is_empty(chunk.text):
        return None
    return play_typed_text(voice_router, chunk.character, chunk.text, playback_guard)


class _RuntimeSettingsApplyGuard:
    def __init__(self) -> None:
        self.lock = Lock()
        self.cancellation: _Cancellation | None = None
        self.finished: _Cancellation | None = None
        self.committed = False

    def begin(self, cancellation: _Cancellation | None) -> None:
        if cancellation is None:
            return
        with self.lock:
            if self.cancellation is not None:
                raise RuntimeError("Runtime settings are already being applied")
            self.cancellation = cancellation
            self.committed = False

    def finish(self, cancellation: _Cancellation | None) -> None:
        if cancellation is None:
            return
        with self.lock:
            if self.cancellation is cancellation:
                self.finished = cancellation
                self.cancellation = None
                self.committed = False

    def commit(self, cancellation: _Cancellation | None) -> bool:
        if cancellation is None:
            return True
        with self.lock:
            if self.cancellation is not cancellation or cancellation.is_set():
                return False
            self.committed = True
            return True

    def cancel(
        self,
        cancellation: _Cancellation,
        release_waiters: Callable[[], object],
        *,
        allow_pending: bool,
    ) -> bool:
        with self.lock:
            # The owner can publish this operation just before begin(), or
            # still hold its token just after finish(). Only the former cancels.
            if (
                allow_pending
                and self.cancellation is None
                and self.finished is not cancellation
            ):
                cancellation.set()
                return True
            if self.cancellation is not cancellation or self.committed:
                return False
            cancellation.set()
        release_waiters()
        return True


@dataclass(frozen=True)
class RuntimeLifecycleComponent:
    controller: AppController
    settings_apply_guard: _RuntimeSettingsApplyGuard = field(
        default_factory=_RuntimeSettingsApplyGuard,
        compare=False,
        repr=False,
    )
    _shutdown_lock: Lock = field(default_factory=Lock, compare=False, repr=False)
    _shutdown_started: Event = field(default_factory=Event, compare=False, repr=False)

    def prepare_startup(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_started.is_set():
                if not self.controller.shutdown_complete.is_set():
                    return
                self._shutdown_started.clear()
                self.controller.shutdown_complete.clear()
                self.controller.reading_content.reopen()
                self.controller.prepared_ocr_language = None
            self.controller.shutdown_requested.clear()
            open_ocr_worker()

    def start(self) -> bool:
        controller = self.controller
        with self._shutdown_lock:
            if controller.shutdown_requested.is_set():
                return False
            open_ocr_worker()
        if controller.is_ready:
            return True
        use_xtts = controller.settings.speech_backend == "coqui-xtts"
        controller.status_handler(
            {
                "coqui-xtts": "Loading TTS model...",
                "chatterbox-nano": "Loading Chatterbox Nano...",
                "moss-tts": "Loading MOSS-TTS...",
                "qwen-tts": "Loading Qwen3-TTS...",
                "fish-s2-pro": "Loading Fish S2 Pro...",
                "zonos3-mini": "Loading ZONOS3-Mini...",
                "pocket-tts": "Loading Pocket TTS...",
            }[controller.settings.speech_backend]
        )
        if not self._initialize_backend(use_xtts):
            return False
        if controller.shutdown_requested.is_set():
            self._stop_backend()
            return False

        try:
            if not self._initialize_voice_routing(use_xtts):
                return False
            screenshot_directory = self._construct_live_runtime()
        except Exception as error:
            controller.error_handler(error)
            self.shutdown()
            return False

        if not controller.settings.warm_up_voices:
            controller.status_handler("Reading is ready; voice warm-up skipped")
        logging.getLogger(__name__).info(
            "Screenshot directory for saved diagnostics: %s", screenshot_directory
        )
        return True

    def prepare_reading_recognition(
        self, settings: AppSettings, *, cancellation: Event
    ) -> None:
        """Overlap recognition startup with this reading request's content loading."""
        controller = self.controller
        with self._shutdown_lock:
            if cancellation.is_set() or controller.shutdown_requested.is_set():
                return
            if controller.recognition_prepare_executor is None:
                controller.recognition_prepare_executor = (
                    controller.thread_pool_executor_factory(
                        max_workers=2, thread_name_prefix="reading-recognition"
                    )
                )
            executor = controller.recognition_prepare_executor
            controller.recognition_prepare_futures = tuple(
                future
                for future in controller.recognition_prepare_futures
                if not future.done()
            ) + (
                executor.submit(
                    controller._prepare_live_layout, cancellation, settings=settings
                ),
                executor.submit(
                    self._prepare_reading_ocr,
                    settings,
                    cancellation,
                ),
            )

    def _prepare_reading_ocr(self, settings: AppSettings, cancellation: Event) -> None:
        if cancellation.is_set() or self.controller.shutdown_requested.is_set():
            return
        # Sparse-model configuration is part of the native worker identity.
        # Set it before probing so runtime construction can reuse this worker.
        self._configure_sparse_ocr(settings)
        self.controller._prepare_live_ocr(cancellation, language=settings.ocr_language)

    def _initialize_backend(self, use_xtts: bool) -> bool:
        controller = self.controller
        try:
            if use_xtts:
                controller.model_assets.configure_environment()
                if controller.settings.xtts_terms_accepted:
                    os.environ["COQUI_TOS_AGREED"] = "1"
                options = (
                    {}
                    if controller.allow_model_downloads
                    else {"allow_download": False}
                )
                tts = controller.tts_factory(
                    **get_tts_configuration(controller.settings), **options
                )
                if not _is_voice_engine(tts):
                    raise TypeError("XTTS engine does not implement voice routing")
                controller.tts = tts
                return True
            if controller.settings.speech_backend in {
                "chatterbox-nano",
                "moss-tts",
                "qwen-tts",
                "fish-s2-pro",
                "zonos3-mini",
                "pocket-tts",
            }:
                controller.model_assets.configure_huggingface_environment()
            registry = controller.voice_registry_initializer(
                controller.settings,
                controller.error_handler,
            )
            if registry is None:
                return False
            if controller.settings.speech_backend == "pocket-tts" and isinstance(
                registry, CharacterVoiceRegistry
            ):
                self._filter_pocket_voices(
                    registry,
                    voice_cloning_ready=pocket_model.pocket_model_ready(
                        controller.settings.effective_tts_model
                    ),
                )
            backend_factory = {
                "chatterbox-nano": controller.chatterbox_backend_factory,
                "moss-tts": controller.moss_backend_factory,
                "qwen-tts": controller.qwen_backend_factory,
                "fish-s2-pro": controller.fish_backend_factory,
                "zonos3-mini": controller.zonos_backend_factory,
                "pocket-tts": controller.pocket_backend_factory,
            }[controller.settings.speech_backend]
            narrator_reference: str | Path | None = controller.settings.tts_speaker_wav
            narrator_voice = registry.resolve("Narrator")
            if isinstance(narrator_voice, CharacterVoice):
                if narrator_voice.references:
                    narrator_reference = narrator_voice.references[0]
                elif controller.settings.speech_backend == "pocket-tts":
                    narrator_reference = narrator_voice.speaker
            backend_options: dict[str, object] = {
                "narrator_reference": narrator_reference,
                "volume": controller.settings.output_volume_percent / 100,
            }
            if not controller.allow_model_downloads:
                backend_options["allow_download"] = False
            if controller.settings.speech_backend == "pocket-tts":
                if (
                    not pocket_model.pocket_model_ready(
                        controller.settings.effective_tts_model
                    )
                    and narrator_reference is not None
                    and str(narrator_reference) not in pocket_tts_preset_voices
                ):
                    narrator_reference = next(
                        (
                            value
                            for value in (
                                controller.settings.narrator_speaker,
                                controller.settings.tts_speaker,
                                "alba",
                            )
                            if value in pocket_tts_preset_voices
                        ),
                        "alba",
                    )
                    backend_options["narrator_reference"] = narrator_reference
            self._configure_deferred_startup(backend_factory, backend_options)
            if getattr(backend_factory, "supports_startup_cancellation", False) is True:
                backend_options["startup_cancellation"] = controller.shutdown_requested
            if getattr(backend_factory, "supports_startup_progress", False) is True:
                backend_options["startup_progress"] = controller.status_handler
            if controller.settings.speech_backend == "moss-tts":
                backend_options.update(
                    model_name=controller.settings.effective_tts_model,
                    language=controller.settings.tts_language or "English",
                    generation_profile=controller.settings.tts_profile,
                )
            elif (
                controller.settings.speech_backend == "pocket-tts"
                and controller.settings.effective_tts_model
            ):
                backend_options["model_name"] = controller.settings.effective_tts_model
            elif controller.settings.speech_backend == "fish-s2-pro":
                backend_options["model_name"] = controller.settings.effective_tts_model
            elif controller.settings.speech_backend in {"qwen-tts", "zonos3-mini"}:
                backend_options["generation_profile"] = "stable"
            backend = backend_factory(registry, **backend_options)
            if not _is_live_voice_router(backend):
                raise TypeError("Speech backend does not implement typed voice routing")
            controller.tts = backend
            return True
        except Exception as error:
            controller.error_handler(
                error
                if isinstance(error, (MossCppInstallRequired, SpeechRuntimeError))
                else TTSInitializationError(str(error))
            )
            return False

    def _configure_deferred_startup(
        self, backend_factory: object, backend_options: dict[str, object]
    ) -> None:
        controller = self.controller
        if (
            getattr(backend_factory, "supports_deferred_startup", False) is True
            and controller.settings.audio_source_policy != "live-tts-only"
            and controller.settings.story_index
        ):
            backend_options["defer_startup"] = True

    @staticmethod
    def _filter_pocket_voices(
        registry: CharacterVoiceRegistry, *, voice_cloning_ready: bool
    ) -> None:
        def unavailable(voice: CharacterVoice) -> bool:
            if voice.references:
                return not voice_cloning_ready
            return voice.speaker not in pocket_tts_preset_voices

        for name, voice in registry.voices.items():
            if unavailable(voice):
                registry.assignments[name] = None
        for name, assigned_voice in tuple(registry.assignments.items()):
            if assigned_voice is not None and unavailable(assigned_voice):
                registry.assignments[name] = None

    def _initialize_voice_routing(self, use_xtts: bool) -> bool:
        controller = self.controller
        if use_xtts:
            tts = controller.tts
            if not _is_voice_engine(tts):
                raise TypeError("XTTS engine does not implement voice routing")
            voice_router = controller.voice_router_initializer(
                tts,
                controller.settings,
                controller.error_handler,
            )
            if voice_router is None:
                self._stop_backend()
                return False
            if not _is_xtts_voice_router(voice_router):
                raise TypeError("XTTS voice router does not implement typed playback")
            controller.voice_router = voice_router
            controller.speech_backend = XTTSVoiceRouterBackend(voice_router)
        else:
            if not _is_live_voice_router(controller.tts):
                raise TypeError("Speech backend does not implement typed voice routing")
            controller.voice_router = controller.tts
            controller.speech_backend = controller.tts
        controller._configure_generated_audio_backend()
        if self._start_prepared_audio_fallback():
            return True
        return self._warm_voice_router()

    def _warm_voice_router(self) -> bool:
        controller = self.controller
        if controller.settings.warm_up_voices:
            warmup_router = controller.voice_router
            if warmup_router is None:
                return False
            controller.status_handler("Warming speech model and voices...")
            try:
                warmed = warmup_router.warm_up(progress=controller._warmup_progress)
            except Exception as error:
                controller.error_handler(error)
                controller.status_handler(
                    "Voice warm-up was incomplete; voices will load on demand"
                )
            else:
                controller.status_handler(f"Speech model and {warmed} voices ready")
        return True

    def _start_prepared_audio_fallback(self) -> bool:
        controller = self.controller
        backend = controller.tts
        if getattr(backend, "deferred_startup", False) is True:
            load = getattr(backend, "load", None)
            load_in_background = getattr(backend, "load_in_background", None)
            if not callable(load) or not callable(load_in_background):
                raise TypeError("Deferred speech backend has no startup owner")
            routed = controller.speech_backend
            ready = False
            if isinstance(routed, GeneratedAudioFallbackBackend):
                if controller.automatic_prepared_reading:
                    ready = bool(
                        routed.library is not None and routed.library.index.entries
                    )
                    if ready and controller.settings.force_live_narrator:
                        assert routed.library is not None
                        ready = any(
                            (
                                line := controller.chapter_voice_preloader.line_for_id(
                                    entry.line_id
                                )
                            )
                            is not None
                            and not controller._has_manual_voice_override(line.speaker)
                            for entry in routed.library.index.entries
                        )
                else:
                    ready_candidates = chain(
                        controller.chapter_voice_preloader.store.iter_original_rows(),
                        (
                            line
                            for entry in (
                                routed.library.index.entries
                                if routed.library is not None
                                else ()
                            )
                            if (
                                line := controller.chapter_voice_preloader.line_for_id(
                                    entry.line_id
                                )
                            )
                            is not None
                        ),
                    )
                    ready = any(
                        not controller._has_manual_voice_override(line.speaker)
                        and (
                            routed.will_use_source_audio(line.speaker, line.text)
                            or routed.has_generated_line(line)
                        )
                        for line in ready_candidates
                    )
            if ready:
                assert isinstance(routed, GeneratedAudioFallbackBackend)
                if self._prepared_speaker_announcements_needed(routed):
                    controller.status_handler(
                        "Preparing speaker announcements before reading..."
                    )
                    try:
                        load()
                    except Exception as error:
                        if controller.shutdown_requested.is_set():
                            raise
                        controller._report_speaker_announcement_error(error)
                        with controller.speaker_announcement_lock:
                            configuration = (
                                controller._speaker_announcement_configuration()
                            )
                            controller.unavailable_speaker_announcement_configuration = configuration
                        return True
                    return False
                controller.status_handler(
                    "Prepared audio is ready; loading the fallback speech model in the background..."
                )
                load_in_background(
                    warm_up=controller.settings.warm_up_voices,
                    progress=controller._warmup_progress,
                )
                return True
            load()
        return False

    def _prepared_speaker_announcements_needed(
        self, routed: GeneratedAudioFallbackBackend
    ) -> bool:
        controller = self.controller
        mode = controller.settings.effective_speaker_announcement_mode
        library = routed.library
        if mode == "off" or library is None:
            return False
        for entry in library.index.entries:
            fallback_role = None
            if mode == "narrator-fallback-roles":
                fallback_role = _narrator_fallback_role(entry)
                if fallback_role is None:
                    continue
            # A covered role needs neither an audio read nor another story lookup.
            speaker = fallback_role or getattr(entry, "document", {}).get("speaker")
            if (
                isinstance(speaker, str)
                and isinstance(library, GeneratedAudioLibrary)
                and library.has_speaker_announcement(
                    entry.line_id, entry.text_sha256, announcement_label(speaker)
                )
            ):
                continue
            line = controller.chapter_voice_preloader.line_for_id(entry.line_id)
            if line is None:
                return True
            if line.has_original_speech or (
                fallback_role is not None
                and controller._has_manual_voice_override(line.speaker)
            ):
                continue
            return True
        return False

    def _configure_sparse_ocr(self, settings: AppSettings | None = None) -> None:
        settings = settings if settings is not None else self.controller.settings
        model = None
        if settings.ocr_language.casefold() in {"eng", "en"}:
            try:
                model = cached_sparse_ocr_model()
            except OSError, ModelIntegrityError:
                pass  # Optional rescue for short lines. Standard OCR works without it.
        configure_sparse_ocr(model)

    def _construct_live_runtime(self) -> Path:
        controller = self.controller
        self._configure_sparse_ocr()
        executor_specs = (
            ("capture_executor", "dialog-capture"),
            ("ocr_executor", "dialog-ocr"),
            ("speech_executor", "dialog-synthesis"),
            ("playback_executor", "dialog-playback"),
        )
        for attribute, thread_name_prefix in executor_specs:
            setattr(
                controller,
                attribute,
                controller.thread_pool_executor_factory(
                    max_workers=1,
                    thread_name_prefix=thread_name_prefix,
                ),
            )
        backend = controller.speech_backend
        backend_capabilities = backend.capabilities if backend is not None else None
        can_prepare_during_playback = (
            backend_capabilities.concurrent_prepare_and_play
            if backend_capabilities is not None
            else True
        )
        max_speech_jobs = 2 if can_prepare_during_playback else 1
        controller.live_speech_backpressure = controller.speech_backpressure_factory(
            normal_jobs=max_speech_jobs,
        )
        screenshot_directory = get_screenshot_directory(controller.settings)
        session_id = uuid4().hex
        controller.live_reader_session_id = session_id
        live_reader = controller.live_reader_factory(
            capture_executor=controller.capture_executor,
            ocr_executor=controller.ocr_executor,
            speech_executor=controller.speech_executor,
            playback_executor=controller.playback_executor,
            capture_frame=controller._capture_live_frame,
            recognize_frame=controller._recognize_live_frame,
            frame_routed=controller._bind_live_frame_evidence,
            screen_observed=controller.screen_observation_handler,
            ocr_uncertain=controller._admit_live_ocr_uncertainty,
            frame_fingerprint=fingerprint_dialog_frame,
            frame_equivalent=DialogFrameEquivalence(
                controller._live_frame_evidence_context,
            ),
            frame_presence=dialog_glyphs_visible,
            frame_completion=dialog_completion_cue_visible,
            ocr_purpose=controller._live_ocr_purpose,
            stable_frame_owner=controller._stable_live_frame_owner,
            line_id_resolver=controller._live_sequence_line_id,
            accept_chunk=controller._accept_live_chunk,
            reject_chunk=controller._reject_live_chunk,
            prepare_chunk=controller._prepare_live_chunk,
            play_prepared=controller._play_live_chunk,
            report_error=controller.error_handler,
            shutdown_requested=controller.shutdown_requested,
            interrupt_speech=controller._interrupt_speech,
            dialog_observed=controller._dialog_observed,
            focus_probe=controller._is_live_capture_available,
            prepare_layout=controller._prepare_live_layout,
            prepare_ocr=controller._prepare_live_ocr,
            capture_state_changed=controller._capture_state_changed,
            playback_state_changed=controller.playback_state_handler,
            tracker_factory=IncrementalDialogTracker,
            auto_advance=controller._live_auto_advance_callback(),
            require_visible_auto_advance=True,
            auto_advance_delay_seconds=get_auto_advance_delay_seconds(
                controller.settings
            ),
            auto_advance_state_changed=partial(
                controller._auto_advance_state_changed, session_id=session_id
            ),
            pipeline_event_handler=partial(
                controller.pipeline_event_handler,
                session_id=session_id,
            ),
            max_speech_jobs=max_speech_jobs,
            first_pcm_on_prepare=False,
            **controller._get_live_configuration(),
        )
        controller.live_reader = live_reader
        self._configure_dialog_read(screenshot_directory)
        return screenshot_directory

    def apply_settings(
        self, settings: AppSettings, *, cancellation: _Cancellation | None = None
    ) -> bool | None:
        self.settings_apply_guard.begin(cancellation)
        try:
            if cancellation is not None and cancellation.is_set():
                return False
            return self._apply_settings(
                settings,
                commit=lambda: self.settings_apply_guard.commit(cancellation),
            )
        finally:
            self.settings_apply_guard.finish(cancellation)

    def _apply_settings(
        self,
        settings: AppSettings,
        *,
        commit: Callable[[], bool],
    ) -> bool | None:
        controller = self.controller
        if controller.tts is not None or controller.speech_backend is not None:
            settings = preserve_loaded_runtime_settings(controller.settings, settings)
        was_live = self._stop_live_for_settings()
        if was_live is None:
            return False

        if not commit():
            if was_live:
                controller.live_session.toggle()
            return False

        self._refresh_runtime_settings(settings)
        reader_update = self._refresh_live_reader_settings()
        if reader_update is not True:
            return reader_update
        if was_live:
            controller.live_session.toggle()
        return True

    def _stop_live_for_settings(self) -> bool | None:
        controller = self.controller
        schedule = controller.schedule_dialog_read
        if schedule is not None:
            schedule.cancel()
        was_live = controller.is_live_running
        reader = controller.live_reader
        if reader is None:
            return None if was_live else False
        controller._set_backend_live_mode(False)
        reader.stop()
        controller._close_capture_source()
        cancel_pending_ocr()
        controller.wait_for_reading()
        return was_live

    def _refresh_runtime_settings(self, settings: AppSettings) -> None:
        controller = self.controller
        previous_source = controller.diagnostics.capture_identity()
        previous_language = controller.settings.ocr_language
        controller.settings = settings
        if previous_language.casefold() != settings.ocr_language.casefold():
            self._configure_sparse_ocr()
        with controller.speaker_announcement_lock:
            controller.last_visible_speaker_key = None
        controller.chapter_voice_preloader = ChapterVoicePreloader.load_optional(
            settings.story_index
        )
        controller._load_live_sequence_plan()
        controller._load_live_speaker_corpus()
        controller._configure_generated_audio_backend()
        controller.refresh_corrections()
        controller._close_capture_source()
        controller.capture_target = controller._create_capture_target()
        if previous_source != controller.diagnostics.capture_identity():
            with controller.diagnostic_lock:
                controller.last_diagnostic = None
        controller.uncertain_frame_recorder = (
            controller._create_uncertain_frame_recorder()
        )
        self._apply_runtime_audio_settings()

    def _apply_runtime_audio_settings(self) -> None:
        controller = self.controller
        tts = controller.tts
        backend = controller.speech_backend
        volume = controller.settings.output_volume_percent / 100
        speed = controller.settings.speech_rate_percent / 100
        if isinstance(backend, GeneratedAudioFallbackBackend):
            backend.set_volume(volume, delegate=False)
            backend.set_speed(speed, delegate=False)
            backend = backend.live_backend
        audio_owners = (tts,) if backend is tts else (tts, backend)
        for owner in audio_owners:
            set_volume = getattr(owner, "set_volume", None)
            set_speed = getattr(owner, "set_speed", None)
            if callable(set_volume):
                set_volume(volume)
            if callable(set_speed):
                set_speed(speed)
        set_generation_profile = getattr(backend, "set_generation_profile", None)
        if callable(set_generation_profile):
            set_generation_profile(controller.settings.tts_profile)

    def _refresh_live_reader_settings(self) -> bool | None:
        controller = self.controller
        # Detection models do not depend on the selected story or capture region.
        # Preserve the worker, including a reading request's in-flight warm-up.
        controller.retry_story_detection()
        reader = controller.live_reader
        if reader is None:
            return None
        screenshot_directory = get_screenshot_directory(controller.settings)
        live_configuration = controller._get_live_configuration()
        interval_seconds = live_configuration["interval_seconds"]
        tracker_options = live_configuration["tracker_options"]
        reader.interval_seconds = interval_seconds
        reader.tracker_options = dict(tracker_options)
        reader.frame_equivalent = DialogFrameEquivalence(
            controller._live_frame_evidence_context,
        )
        reader.require_visible_auto_advance = True
        reader.set_auto_advance(controller._live_auto_advance_callback())
        reader.auto_advance_delay_seconds = get_auto_advance_delay_seconds(
            controller.settings
        )
        return self._configure_dialog_read(screenshot_directory)

    def _configure_dialog_read(self, screenshot_directory: Path) -> bool | None:
        controller = self.controller
        capture_executor = controller.capture_executor
        voice_router = controller.voice_router
        if capture_executor is None or voice_router is None:
            return None
        settings, target = controller.settings, controller.capture_target
        controller.schedule_dialog_read = controller.dialog_read_scheduler_factory(
            capture_executor,
            voice_router,
            screenshot_directory,
            live_reader=controller.live_reader,
            error_handler=controller.error_handler,
            capture_target=target,
            speech_handler=controller._enqueue_dialog,
            shutdown_requested=controller.shutdown_requested,
            minimum_confidence=settings.ocr_minimum_confidence,
            uncertain_frame_recorder=controller.uncertain_frame_recorder,
            diagnostic_handler=controller._publish_diagnostic,
            voice_resolver=controller._resolve_voice_label,
            ocr_language=settings.ocr_language,
            correction_dictionary_provider=lambda: controller.correction_dictionary,
            calibration_provider=partial(
                controller._capture_calibration, settings=settings, target=target
            ),
            frame_selector=partial(controller._select_text_layout, settings=settings),
            prefer_dialogue=_prefer_dialogue(settings),
            result_resolver=controller._resolve_story_ocr_text,
        )
        return True

    def cancel_settings_apply(
        self, cancellation: _Cancellation, *, allow_pending: bool = False
    ) -> bool:
        reader = self.controller.live_reader
        release_waiters = reader.release_waiters if reader is not None else lambda: None
        return self.settings_apply_guard.cancel(
            cancellation, release_waiters, allow_pending=allow_pending
        )

    def shutdown(self) -> None:
        controller = self.controller
        with self._shutdown_lock:
            if self._shutdown_started.is_set():
                return
            self._shutdown_started.set()
            controller.shutdown_requested.set()
        reader = controller.live_reader
        reader_stop_confirmed = reader is None
        cancellations_succeeded = False

        def stop_reader() -> None:
            nonlocal reader_stop_confirmed
            if reader is None:
                return
            try:
                reader.shutdown()
            except BaseException:
                reader_stop_confirmed = (
                    reader.shutdown_started is True
                    and reader.stop_event.is_set() is True
                )
                raise
            reader_stop_confirmed = True

        def drain() -> None:
            self._drain_shutdown(
                reader_stop_confirmed=reader_stop_confirmed,
                defer=not cancellations_succeeded,
            )

        with cleanup_on_exit(drain, description="Controller pipeline drain"):
            self._cancel_pending_work(stop_reader)
            cancellations_succeeded = True

    def _cancel_pending_work(self, stop_reader: Callable[[], None]) -> None:
        controller = self.controller
        with ExitStack() as cleanup:
            for release, description in (
                (controller._close_text_layouts, "Screen text worker shutdown"),
                (close_ocr_worker, "OCR worker shutdown"),
                (controller._close_capture_source, "Native capture shutdown"),
                (stop_reader, "Reader shutdown"),
                (
                    partial(controller._set_backend_live_mode, False),
                    "Backend live mode",
                ),
                (controller._interrupt_speech, "Speech interruption"),
                (controller.reading_content.close, "Game-content preparation shutdown"),
            ):
                cleanup.enter_context(cleanup_on_exit(release, description=description))
            schedule = controller.schedule_dialog_read
            if schedule is not None:
                cleanup.enter_context(
                    cleanup_on_exit(
                        schedule.cancel, description="Scheduled read cancellation"
                    )
                )
            with controller.voice_prime_lock:
                futures = tuple(controller.voice_prime_futures)
            for future in reversed(futures):
                cleanup.enter_context(
                    cleanup_on_exit(
                        future.cancel, description="Voice prime cancellation"
                    )
                )

    def _drain_shutdown(self, *, reader_stop_confirmed: bool, defer: bool) -> None:
        controller = self.controller
        defer = (
            defer
            or not reader_stop_confirmed
            or not controller.reading_content.is_stopped
            or any(
                not future.done() for future in controller.recognition_prepare_futures
            )
        )

        def finish() -> None:
            if defer:
                with cleanup_on_exit(
                    partial(
                        self._start_shutdown_drain,
                        reader_stop_confirmed=reader_stop_confirmed,
                    ),
                    description="Background shutdown drain",
                ):
                    self._shutdown_executors(wait=False)
            else:
                self._finish_shutdown(reader_stop_confirmed=reader_stop_confirmed)

        with cleanup_on_exit(finish, description="Executor and backend drain"):
            if controller.live_reader is not None:
                try:
                    controller.live_reader.wait(timeout_seconds=5.0)
                except BaseException as error:
                    defer = True
                    if isinstance(error, Exception):
                        controller.error_handler(error)
                    else:
                        raise

    def _start_shutdown_drain(self, *, reader_stop_confirmed: bool) -> None:
        Thread(
            target=partial(
                self._finish_shutdown_async, reader_stop_confirmed=reader_stop_confirmed
            ),
            name="tts-shutdown-drain",
            daemon=True,
        ).start()

    def _finish_shutdown_async(self, *, reader_stop_confirmed: bool) -> None:
        try:
            self._finish_shutdown(reader_stop_confirmed=reader_stop_confirmed)
        except Exception as error:
            self.controller.error_handler(error)

    def _finish_shutdown(self, *, reader_stop_confirmed: bool) -> None:
        controller = self.controller
        self._shutdown_executors(wait=True)
        if reader_stop_confirmed and self._stop_backend():
            controller.live_reader = None
            controller.shutdown_complete.set()

    def _stop_backend(self) -> bool:
        controller = self.controller
        released = False
        try:
            with ExitStack() as cleanup:
                for operation in ("shutdown", "stop"):
                    release = getattr(controller.tts, operation, None)
                    if callable(release):
                        cleanup.enter_context(
                            cleanup_on_exit(
                                release, description=f"Speech backend {operation}"
                            )
                        )
            released = True
        except Exception as error:
            controller.error_handler(error)
        finally:
            if not released:
                with self._shutdown_lock:
                    self._shutdown_started.set()
                    controller.shutdown_requested.set()
        if released:
            controller.tts = None
            controller.voice_router = None
            controller.speech_backend = None
        return released

    def _shutdown_executors(self, *, wait: bool) -> None:
        with ExitStack() as cleanup:
            if wait:
                cleanup.enter_context(
                    cleanup_on_exit(
                        self.controller.reading_content.wait,
                        description="Game-content preparation drain",
                    )
                )
            for attribute in reversed(
                (
                    "recognition_prepare_executor",
                    "capture_executor",
                    "ocr_executor",
                    "speech_executor",
                    "playback_executor",
                )
            ):
                cleanup.enter_context(
                    cleanup_on_exit(
                        partial(self._shutdown_executor, attribute, wait=wait),
                        description=f"{attribute} shutdown",
                    )
                )
        self.controller.schedule_dialog_read = None

    def _shutdown_executor(self, attribute: str, *, wait: bool) -> None:
        executor: _Executor | None = getattr(self.controller, attribute)
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=not wait)
            # A nonblocking shutdown only requests release. Keep the owner until
            # its blocking drain succeeds, including when that drain raises.
            if wait:
                setattr(self.controller, attribute, None)


@dataclass(frozen=True, repr=False)
class PreparedLiveScope:
    """Keep the match private until its owner is ready to start reading."""

    _controller: AppController
    _matching: ChapterVoicePreloader
    _line: ChapterDialogue
    _request_refusal: Callable[[], str | None]
    _finish: Callable[..., None]

    def accept(self) -> bool:
        controller = self._controller
        with controller.story_cursor_lock:
            try:
                refusal = self._request_refusal()
                if refusal is not None:
                    self._finish(refusal)
                    return False
                preloader = controller.chapter_voice_preloader
                preloader.current_match = self._matching.current_match
                preloader.last_resolution_diagnostics = (
                    self._matching.last_resolution_diagnostics
                )
                controller.dialog_handler(self._line.speaker, self._line.text)
                self._finish("matched")
                return True
            except Exception as error:
                self._finish("error", error_type=type(error).__name__)
                raise


@dataclass(frozen=True)
class LiveSessionComponent:
    controller: AppController

    def read_once(self) -> bool:
        controller = self.controller
        if controller.shutdown_requested.is_set() is True:
            return False
        reader = controller.live_reader
        schedule = controller.schedule_dialog_read
        if reader is None or schedule is None or reader.is_running:
            return False
        facts = controller.runtime_control_snapshot()
        if any(facts.get(name) is True for name in ("starting", "speaking", "queued")):
            return False
        reader.resume_after_emergency()
        accepted = schedule()
        if accepted:
            controller.status_handler("Reading current dialog")
        return bool(accepted)

    def prepare_scope(
        self, *, cancellation: _Cancellation | None = None
    ) -> PreparedLiveScope | None:
        controller = self.controller
        bootstrap_id = uuid4().hex
        window = None
        text = ""
        match_result = None

        def finish(outcome: str, **details: object) -> None:
            with controller.story_cursor_lock:
                if controller.live_scope_identification_token == bootstrap_id:
                    controller.live_scope_identification_token = None
                    controller.live_scope_identification_failure = (
                        None if outcome == "matched" else outcome
                    )
            record_diagnostic_event(
                "runtime",
                "live-scope-bootstrap",
                bootstrap_id=bootstrap_id,
                outcome=outcome,
                ocr_text_characters=len(text),
                match_result=str(match_result) if match_result is not None else None,
                **details,
            )

        # A cancelled task can still enter the pool after its replacement.
        # Claim ownership before any blocking refresh and never reclaim it.
        with controller.story_cursor_lock:
            if cancellation is not None and cancellation.is_set():
                finish("cancelled")
                return None
            controller.live_scope_identification_token = bootstrap_id
            controller.live_scope_identification_failure = None
            controller.live_scope_identification_match_result = None
            controller.live_scope_identification_diagnostics = {}
            voice_router = controller.voice_router
            if (
                controller.shutdown_requested.is_set()
                or not controller.is_ready
                or controller.is_live_running
                or voice_router is None
            ):
                finish("cancelled")
                return None
            target = controller.capture_target
            settings = controller.settings
            observation_serial = controller.observation_serial

        def cancelled() -> bool:
            return (
                controller.live_scope_identification_token != bootstrap_id
                or (cancellation is not None and cancellation.is_set())
                or controller.observation_serial != observation_serial
            )

        def request_refusal() -> str | None:
            if (
                cancelled()
                or controller.shutdown_requested.is_set()
                or controller.is_live_running
            ):
                return "cancelled"
            refusal = self._scope_capture_refusal(
                target,
                settings,
                preloader,
                window,
            )
            if refusal is not None:
                return refusal
            with controller.story_cursor_lock:
                # The native focus probe can overlap a stop or a new request.
                return (
                    "cancelled"
                    if cancelled()
                    or controller._story_observation_lease_locked(lease).stale
                    else None
                )

        try:
            controller._refresh_prepared_audio(cancelled=cancelled)
            with controller.story_cursor_lock:
                preloader = controller.chapter_voice_preloader
                lease = controller._story_observation_lease_locked()
            refusal = request_refusal()
            if refusal is not None:
                finish("focus-wait" if refusal == "focus-lost" else refusal)
                return None
            window = getattr(target, "last_window", None)

            character, text, uncertain = self._read_scope_snapshot(
                settings, voice_router, target, request_refusal, lease
            )
            prepared, match_result, refusal = self._match_scope_snapshot(
                character, text, uncertain, request_refusal, lease, finish
            )
            if refusal is not None:
                finish(refusal)
            return prepared
        except Exception as error:
            finish("error", error_type=type(error).__name__)
            raise

    def _match_scope_snapshot(
        self,
        character: str | None,
        text: str,
        uncertain: tuple[OCRResult, float] | None,
        request_refusal: Callable[[], str | None],
        lease: _StoryObservationLease,
        finish: Callable[..., None],
    ) -> tuple[PreparedLiveScope | None, object, str | None]:
        controller = self.controller
        match_result: object = None
        refusal = request_refusal()
        if refusal is not None:
            return None, match_result, refusal
        if uncertain is not None:
            controller._ocr_uncertain(*uncertain)
            return None, match_result, "ocr-uncertain"
        if is_empty(text):
            return None, match_result, "no-dialog-text"
        with controller.story_cursor_lock:
            refusal = request_refusal()
            if refusal is not None:
                return None, match_result, refusal
            expected = controller._expected_sequence_prefix_line_locked()
            matching = controller._story_matching_snapshot_locked()
            line_ids = controller._initial_live_sequence_line_ids_locked()
            prefer_synthesis = (
                controller.live_sequence_plan is None
                or controller.settings.live_sequence_mode == "off"
            )
            owner = controller._story_matching_owner_locked()
            lease.owner = owner
        try:
            observed_character = character
            character = str(character or "Narrator").strip() or "Narrator"
            character = (
                character
                if expected is not None
                else controller._canonical_character_from_story(
                    matching, character, text
                )
            )
            line, match_result = controller._resolve_initial_live_sequence_line(
                character,
                text,
                preloader=matching,
                line_ids=line_ids,
                prefer_synthesis=prefer_synthesis,
            )
        except StoryMatchingCancelled:
            lease.stale = True
            return None, match_result, "cancelled"
        with controller.story_cursor_lock:
            refusal = request_refusal()
            if refusal is None and controller._story_matching_owner_locked() != owner:
                refusal = "cancelled"
            if refusal is not None:
                return None, match_result, refusal
            controller.live_scope_identification_match_result = str(match_result)
            self._record_scope_identification_diagnostics(
                matching, observed_character, character
            )
            if line is None:
                return None, match_result, "story-line-no-match"
            prepared = PreparedLiveScope(
                controller, matching, line, request_refusal, finish
            )
            return prepared, match_result, None

    def _read_scope_snapshot(
        self,
        settings: AppSettings,
        voice_router: _VoiceRouter,
        target: object,
        request_refusal: Callable[[], str | None],
        lease: _StoryObservationLease,
    ) -> tuple[str | None, str, tuple[OCRResult, float] | None]:
        controller = self.controller
        uncertain: tuple[OCRResult, float] | None = None

        def while_current(callback: Callable[..., object]) -> Callable[..., object]:
            def guarded(*arguments: object) -> object:
                if request_refusal() is None:
                    return callback(*arguments)
                return None

            return guarded

        def defer_uncertainty(result: OCRResult, minimum: float) -> None:
            nonlocal uncertain
            # Publishing uncertainty invalidates this request's observation serial.
            uncertain = result, minimum

        calibration = controller._capture_calibration(settings=settings, target=target)
        character, text = read_live_snapshot(
            get_screenshot_directory(settings),
            voice_router.registry,
            target,
            settings.ocr_minimum_confidence,
            defer_uncertainty,
            controller.uncertain_frame_recorder,
            while_current(controller._publish_diagnostic),
            controller._resolve_voice_label,
            settings.ocr_language,
            controller.correction_dictionary,
            calibration.dialogue,
            calibration.ocr_regions,
            partial(controller._resolve_story_ocr_text, lease=lease),
            partial(
                controller._select_text_layout,
                calibration=calibration,
                settings=settings,
            ),
        )
        return character, text, uncertain

    def _scope_capture_refusal(
        self,
        target: object,
        settings: AppSettings,
        preloader: ChapterVoicePreloader,
        window: object,
    ) -> str | None:
        controller = self.controller

        if (
            controller.capture_target is not target
            or controller.settings is not settings
            or controller.chapter_voice_preloader is not preloader
        ):
            return "target-changed"
        if settings.capture_mode == "screen":
            return (
                None
                if controller._is_live_capture_available()
                else "capture-target-unavailable"
            )
        if target is None or settings.capture_mode != "window":
            return "capture-target-unavailable"
        focused = controller._is_game_focused()
        if window is not None and getattr(target, "last_window", None) != window:
            return "target-changed"
        return None if focused else "focus-lost"

    def _record_scope_identification_diagnostics(
        self,
        matching: ChapterVoicePreloader,
        observed_character: str | None,
        character: str,
    ) -> None:
        controller = self.controller
        latest = controller.get_latest_diagnostic()
        controller.live_scope_identification_diagnostics = {
            **matching.last_resolution_diagnostics,
            "live_sequence_mode": controller.settings.live_sequence_mode,
            "plan_speech_line_count": (
                sum(
                    event.is_speech
                    for event in controller.live_sequence_plan.events.values()
                )
                if controller.live_sequence_plan is not None
                else 0
            ),
            "speaker_canonicalized": observed_character != character,
            "ocr_confidence": round(latest.confidence, 2)
            if latest is not None
            else 0.0,
            "correction_count": len(latest.corrections) if latest is not None else 0,
        }

    def toggle(self) -> bool:
        controller = self.controller
        reader = controller.live_reader
        if reader is None or controller.shutdown_requested.is_set() is True:
            return False
        if reader.is_running:
            self.stop()
            return False
        facts = controller.runtime_control_snapshot()
        if any(facts.get(name) is True for name in ("starting", "speaking", "queued")):
            self.emergency_stop()
            return False
        if (
            controller.automatic_prepared_reading
            and not controller._live_sequence_audio_active()
        ):
            controller.chapter_voice_preloader.current_match = None
        if not self._voice_preflight_allows_start():
            return False
        if controller.capture_target is not None:
            try:
                controller.capture_target.get_geometry()
            except Exception as error:
                failure = ScreenCaptureError(str(error))
                failure.__cause__ = error
                controller.status_handler("Live reading could not start")
                controller.error_handler(failure)
                return False
        # Unknown-speaker prompts are deduplicated within one live session,
        # not for the entire application lifetime.
        controller.reported_unknown_speakers.clear()
        controller.pending_unknown_speakers.clear()
        controller.narrator_fallback_speakers.clear()
        controller.narrator_fallback_names.clear()
        controller.narrator_fallback_speakers.update(
            controller.next_live_narrator_fallback_names
        )
        controller.narrator_fallback_names.update(
            controller.next_live_narrator_fallback_names
        )
        with controller.speaker_announcement_lock:
            controller.last_visible_speaker_key = None
        controller._start_live_sequence_session()
        running = reader.toggle()
        if running:
            controller.next_live_narrator_fallback_names.clear()
            reader.max_speech_jobs = controller.live_speech_backpressure.reset()
        if not running:
            cancel_pending_ocr()
        controller._set_backend_live_mode(running)
        controller.status_handler(
            "Live reading started" if running else "Live reading stopping"
        )
        return bool(running)

    def stop(self) -> bool:
        controller = self.controller
        controller.reading_content.cancel_pending()
        with controller.story_cursor_lock:
            controller.indexed_current_recovery = None
            controller.observation_serial += 1
            controller.sequence_prefix_dispatch_lease = None
        reader = controller.live_reader
        if reader is None:
            return False
        stopped = reader.stop()
        controller._close_capture_source()
        cancel_pending_ocr()
        controller.narrator_fallback_speakers.clear()
        controller.narrator_fallback_names.clear()
        controller.allow_unscoped_live_reading = False
        controller._set_backend_live_mode(False)
        controller.status_handler("Live reading stopping")
        return bool(stopped)

    def _voice_preflight_allows_start(self) -> bool:
        controller = self.controller
        if (
            not controller.chapter_voice_preloader.has_dialogue
            and not controller._revalidate_live_speaker_corpus()
        ):
            controller.status_handler(
                "Live reading could not start: configured speaker corpus is "
                f"invalid: {controller.live_speaker_corpus_error}"
            )
            return False
        if controller.voice_assignments.unresolved_live_speakers() is None:
            if controller.live_speaker_corpus_error:
                controller.status_handler(
                    "Live reading could not start: configured speaker corpus is "
                    f"invalid: {controller.live_speaker_corpus_error}"
                )
            else:
                controller.status_handler(
                    "Live reading could not start: read the current dialog once to "
                    "identify the story chapter"
                )
            return False
        return True

    def toggle_speech_pause(self) -> bool:
        controller = self.controller
        with controller.story_cursor_lock:
            controller.sequence_prefix_dispatch_lease = None
        reader = controller.live_reader
        if reader is None:
            return False
        if reader.paused is True and not system_output_available():
            controller.status_handler(
                "No audio output available. Connect an output to resume reading."
            )
            return True
        paused = reader.toggle_pause()
        controller.status_handler("Speech paused" if paused else "Speech resumed")
        return bool(paused)

    def skip_current_speech(self) -> bool:
        controller = self.controller
        with controller.story_cursor_lock:
            controller.sequence_prefix_dispatch_lease = None
        reader = controller.live_reader
        if reader is None:
            return False
        skipped = reader.skip_current()
        controller.status_handler(
            "Skipped current speech" if skipped else "Nothing is currently speaking"
        )
        return bool(skipped)

    def repeat_last_speech(self) -> bool:
        controller = self.controller
        with controller.story_cursor_lock:
            controller.sequence_prefix_dispatch_lease = None
        if controller.shutdown_requested.is_set() is True:
            return False
        reader = controller.live_reader
        if reader is None:
            return False
        if reader.runtime_control_snapshot().get("output_interrupted") is True:
            return not self.toggle_speech_pause()
        repeated = reader.repeat_last()
        controller.status_handler(
            "Repeating last speech" if repeated else "No previous speech to repeat"
        )
        return bool(repeated)

    def clear_speech_queue(self) -> bool:
        controller = self.controller
        with controller.story_cursor_lock:
            controller.sequence_prefix_dispatch_lease = None
        reader = controller.live_reader
        if reader is None:
            return False
        cleared = reader.clear_queue()
        controller.status_handler("Speech queue cleared")
        return bool(cleared)

    def emergency_stop(self) -> bool:
        controller = self.controller
        controller.reading_content.cancel_pending()
        with controller.story_cursor_lock:
            controller.sequence_prefix_dispatch_lease = None
        schedule = controller.schedule_dialog_read
        cancel_read = getattr(schedule, "cancel", None)
        cancelled_read = cancel_read() is True if callable(cancel_read) else False
        cancel_pending_ocr()
        reader = controller.live_reader
        if reader is None:
            return cancelled_read
        stopped = reader.emergency_stop()
        controller._close_capture_source()
        controller.allow_unscoped_live_reading = False
        controller._set_backend_live_mode(False)
        controller.status_handler(READING_STOPPED_STATUS)
        return bool(stopped or cancelled_read)

    def set_auto_advance_enabled(self, enabled: bool) -> bool:
        controller = self.controller
        with controller.story_cursor_lock:
            controller.sequence_prefix_dispatch_lease = None
        allowed, effective, reason = auto_advance_control_state(
            controller.settings.capture_mode,
            controller.settings.live_sequence_mode,
            enabled,
        )
        controller.settings = controller.settings.updated(
            auto_advance_enabled=effective
        )
        if controller.live_reader is not None:
            controller.live_reader.set_auto_advance(
                controller._live_auto_advance_callback()
            )
        if enabled and not allowed:
            controller.status_handler(reason)
        return bool(effective)


@dataclass(frozen=True)
class VoiceAssignmentComponent:
    controller: AppController

    def available_characters(self) -> list[str]:
        router = self.controller.voice_router
        if router is None:
            return ["Narrator"]
        voices = router.registry.unique_voices()
        return [
            "Narrator",
            *(
                voice.character
                for voice in sorted(voices, key=lambda item: item.character.casefold())
            ),
        ]

    def available_choices(self) -> list[VoiceChoice]:
        controller = self.controller
        if controller.voice_router is None:
            return []
        choices = [
            VoiceChoice(
                default_voice_choice_id,
                "Backend default live voice",
                "Use the speech backend's default live voice",
            )
        ]
        if controller.settings.speech_backend == "pocket-tts":
            choices.extend(
                VoiceChoice(
                    f"preset:{name}",
                    name.replace("_", " ").title(),
                    "Pocket TTS built-in voice",
                )
                for name in pocket_tts_preset_voices
            )
        elif controller.settings.speech_backend == "coqui-xtts":
            speakers = getattr(getattr(controller.tts, "tts", None), "speakers", None)
            choices.extend(
                VoiceChoice(
                    f"preset:{speaker}",
                    str(speaker),
                    "XTTS model speaker",
                )
                for speaker in (speakers or ())
            )
        choices.extend(controller.voice_router.registry.choices())
        seen: set[str] = set()
        unique_choices: list[VoiceChoice] = []
        for choice in choices:
            if choice.id in seen:
                continue
            seen.add(choice.id)
            unique_choices.append(choice)
        return unique_choices

    def assignment_for(self, character: str) -> str | None:
        controller = self.controller
        binding = controller.voice_library.binding(character)
        return str(voice_binding_source_id(binding)) if binding is not None else None

    def preview_choice(self, source_id: str, text: str) -> _ExecutorFuture:
        controller = self.controller
        if not controller.is_ready:
            raise RuntimeError("The speech engine is not ready")
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before previewing a voice")
        if not text or not text.strip():
            raise ValueError("Enter preview text")
        choice = next(
            (item for item in self.available_choices() if item.id == source_id),
            None,
        )
        if choice is None:
            raise ValueError("The selected voice is no longer available")
        controller.status_handler(f"Previewing {choice.label} voice")
        executor = controller.speech_executor
        if executor is None:
            raise RuntimeError("The speech engine is not ready")
        return executor.submit(
            controller._preview_voice_choice,
            choice,
            text.strip(),
        )

    def stop_preview(self) -> bool:
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before stopping a voice preview")
        backend = controller.speech_backend
        if isinstance(backend, GeneratedAudioFallbackBackend):
            backend = backend.live_backend
        stop = getattr(backend, "stop", None)
        if callable(stop):
            stop()
            return True
        return False

    def assign(
        self,
        character: str,
        source_id: str,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        character = (character or "").strip()
        if not character:
            raise ValueError("Enter a narrator or character name")
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before changing a voice")
        voice_router = controller.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        choice = next(
            (item for item in self.available_choices() if item.id == source_id),
            None,
        )
        if choice is None:
            raise ValueError("The selected voice is no longer available")
        character_key = normalize_character_name(character)
        updated_settings = controller.settings
        if commit_settings is not None:
            commit_settings(updated_settings)
        remember_voice_binding(
            controller.voice_library,
            voice_router.registry,
            character,
            source_id,
            method="manual",
            evidence={"selected_in": "live-voice-controls"},
            algorithm="live-voice-controls-v1",
        )
        self._refresh_saved_assignments(voice_router.registry, character)
        controller.settings = updated_settings
        if character_key == "narrator":
            controller._apply_narrator_voice(
                voice_router.registry.resolve_source(source_id)
            )
        controller._clear_voice_runtime_cache()
        controller.reported_unknown_speakers.discard(character_key)
        controller.pending_unknown_speakers.discard(character_key)
        controller.narrator_fallback_speakers.discard(character_key)
        controller.status_handler(f"{choice.label} assigned to {character}")
        return controller.settings

    def project_current_voices(
        self, snapshot: VoiceLibraryReadSnapshot
    ) -> CharacterVoiceRegistry | None:
        """Build CURRENT routing before entering a controller commit lock."""
        controller = self.controller
        router = controller.voice_router
        if router is None:
            return None
        registry = router.registry
        projected = registry_with_voice_library(
            registry,
            snapshot,
            backend=controller.settings.speech_backend,
            model_name=controller.settings.effective_tts_model,
        )
        for key, name in registry.assignment_names.items():
            if key not in projected.assignments:
                # A cleared binding must not reveal an older implicit game voice.
                projected.assignments[key] = None
                projected.assignment_names[key] = name
        return projected

    def refresh_current_voices(
        self,
        snapshot: VoiceLibraryReadSnapshot,
        *,
        projection: CharacterVoiceRegistry | None = None,
    ) -> None:
        """Commit CURRENT routing without rereading prepared voice references."""
        controller = self.controller
        router = controller.voice_router
        if router is None:
            return
        projected = (
            projection
            if projection is not None
            else self.project_current_voices(snapshot)
        )
        if projected is None:
            return
        registry = router.registry
        registry.voices = projected.voices
        registry.voice_names = projected.voice_names
        registry.assignments = projected.assignments
        registry.assignment_names = projected.assignment_names
        controller._apply_narrator_voice(
            registry.resolve("Narrator")
            if snapshot.binding("Narrator") is not None
            else None
        )
        clear_voice_memory_caches(router)

    def _refresh_saved_assignments(
        self, registry: CharacterVoiceRegistry, character: str
    ) -> None:
        library = self.controller.voice_library
        canonical = library.canonical_role(character)
        canonical_key = normalize_character_name(canonical)
        roles = [canonical]
        if canonical_key == "narrator":
            roles.extend(
                binding.role
                for binding in library.bindings()
                if binding.route == "narrator"
            )
        canonical_keys = {normalize_character_name(role) for role in roles}
        roles.extend(
            alias
            for alias, role in library.person_aliases().items()
            if normalize_character_name(role) in canonical_keys
        )
        settings = self.controller.settings
        projected = registry_with_voice_library(
            registry,
            library,
            role=canonical,
            backend=settings.speech_backend,
            model_name=settings.effective_tts_model,
        )
        registry.voices = projected.voices
        registry.voice_names = projected.voice_names
        for role in roles:
            key = normalize_character_name(role)
            registry.assignments.pop(key, None)
            registry.assignment_names.pop(key, None)
            if key in projected.assignments:
                registry.assignments[key] = projected.assignments[key]
                registry.assignment_names[key] = projected.assignment_names[key]

    def clear(
        self,
        character: str,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        character = (character or "").strip()
        if not character:
            raise ValueError("Enter a narrator or character name")
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before changing a voice")
        voice_router = controller.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        character_key = normalize_character_name(character)
        if character_key == "narrator":
            updated_settings = controller.settings.updated(
                force_live_narrator=False,
            )
        else:
            updated_settings = controller.settings
        if commit_settings is not None:
            commit_settings(updated_settings)
        controller.voice_library.clear(character)
        self._refresh_saved_assignments(voice_router.registry, character)
        controller.settings = updated_settings
        if character_key == "narrator":
            controller._apply_narrator_voice(None)
        controller._clear_voice_runtime_cache()
        controller.status_handler(
            "Pregenerated narrator tracks enabled when available"
            if character_key == "narrator"
            else f"Automatic voice routing restored for {character}"
        )
        return controller.settings

    def set_force_live_narrator(
        self,
        enabled: bool,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before changing Narrator routing")
        enabled = bool(enabled)
        if enabled and self.assignment_for("Narrator") is None:
            raise ValueError("Choose a Narrator voice before forcing live TTS")
        updated_settings = controller.settings.updated(force_live_narrator=enabled)
        if commit_settings is not None:
            commit_settings(updated_settings)
        controller.settings = updated_settings
        controller.status_handler(
            "Narrator will always use live TTS"
            if enabled
            else "Pregenerated Narrator tracks enabled with live voice fallback"
        )
        return controller.settings

    def allow_narrator_fallback(self, character: str) -> bool:
        controller = self.controller
        character = (character or "").strip()
        key = normalize_character_name(character)
        if not key or key == "narrator":
            return False
        controller.pending_unknown_speakers.discard(key)
        controller.narrator_fallback_speakers.add(key)
        controller.narrator_fallback_names[key] = character
        if not controller.is_live_running:
            controller.next_live_narrator_fallback_names[key] = character
        controller.status_handler(f"Using narrator voice for {character}")
        return True

    def unresolved_live_speakers(self) -> tuple[str, ...] | None:
        controller = self.controller
        if (
            controller.automatic_prepared_reading
            and not controller._live_sequence_audio_active()
        ):
            return ()
        if (
            controller.allow_unscoped_live_reading
            or controller.settings.audio_source_policy == "live-tts-only"
        ) and controller.can_start_live_from_ocr():
            return ()
        scope: tuple[ChapterDialogue | str, ...] | None = (
            controller.chapter_voice_preloader.live_voice_preflight_rows()
        )
        if not controller.chapter_voice_preloader.has_dialogue:
            if controller.live_speaker_corpus_error:
                return None
            if controller.live_speaker_corpus is not None:
                scope = controller.live_speaker_corpus.speakers
        if scope is None:
            return None
        unresolved = []
        seen: set[str] = set()
        for line in scope:
            character = (line if isinstance(line, str) else line.speaker).strip()
            text = None if isinstance(line, str) else line.text
            key = normalize_character_name(character)
            if key in seen or not controller._speaker_requires_voice_decision(
                character,
                text,
                live_preflight=True,
            ):
                continue
            seen.add(key)
            unresolved.append(character)
        return tuple(unresolved)

    def approve_narrator_fallbacks(
        self, characters: Iterable[object]
    ) -> tuple[str, ...]:
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before approving narrator fallbacks")
        approved = {}
        for character in characters:
            name = str(character or "").strip()
            key = normalize_character_name(name)
            if not key or is_narrator(name):
                continue
            approved[key] = name
        controller.next_live_narrator_fallback_names = approved
        return tuple(approved.values())

    def preview(self, character: str, text: str) -> _ExecutorFuture:
        controller = self.controller
        if not controller.is_ready:
            raise RuntimeError("The speech engine is not ready")
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before previewing a voice")
        if not text or not text.strip():
            raise ValueError("Enter preview text")
        controller.status_handler(f"Previewing {character or 'Narrator'} voice")
        executor = controller.speech_executor
        if executor is None:
            raise RuntimeError("The speech engine is not ready")
        if playback_started_context.get() is not None:
            return executor.submit(
                copy_context().run,
                controller._preview_voice,
                character or "Narrator",
                text.strip(),
            )
        return executor.submit(
            controller._preview_voice,
            character or "Narrator",
            text.strip(),
        )


@dataclass(frozen=True)
class DiagnosticsComponent:
    controller: AppController

    def capture_geometry(self) -> WindowGeometry | None:
        target = self.controller.capture_target
        return None if target is None else target.get_geometry()

    def capture_identity(
        self,
    ) -> tuple[str | None, tuple[str, str | None], tuple[int, int, str] | None]:
        settings = self.controller.settings
        target = self.controller.capture_target
        window = (
            target.selected_window if isinstance(target, WindowCaptureTarget) else None
        )
        return (
            settings.active_profile_id,
            capture_target_identity(settings.capture_mode, settings.game_window_title),
            window.identity if window is not None else None,
        )

    def latest(self) -> DiagnosticSnapshot | None:
        with self.controller.diagnostic_lock:
            return self.controller.last_diagnostic

    def inspect_current_dialog(
        self, *, notify: bool = True, publish: bool = True, cancel: Event | None = None
    ) -> DiagnosticSnapshot:
        controller = self.controller
        settings, target = controller.settings, controller.capture_target
        calibration = controller._capture_calibration(settings=settings, target=target)
        registry = (
            controller.voice_router.registry
            if controller.voice_router is not None
            else None
        )
        snapshots: list[DiagnosticSnapshot] = []
        analyze_dialog_snapshot(
            get_screenshot_directory(settings),
            registry,
            capture_target=target,
            minimum_confidence=settings.ocr_minimum_confidence,
            diagnostic_handler=snapshots.append,
            voice_resolver=controller._resolve_voice_label,
            ocr_language=settings.ocr_language,
            correction_dictionary=controller.correction_dictionary,
            region=calibration.dialogue,
            ocr_regions=calibration.ocr_regions,
            result_resolver=controller._resolve_story_ocr_text,
            frame_selector=partial(
                controller._select_text_layout,
                calibration=calibration,
                settings=settings,
                cancel_event=cancel,
            ),
            cancel=cancel,
        )
        snapshot = snapshots[-1]
        return (
            controller._publish_diagnostic(snapshot, notify=notify)
            if publish
            else snapshot
        )

    def test_current_dialog(
        self,
        *,
        capture_context: Callable[[], AbstractContextManager[None]] | None = None,
        prepare_live: Callable[[], None] | None = None,
        region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        window: WindowInfo | None = None,
    ) -> tuple[str, str]:
        controller = self.controller
        if prepare_live is None and not controller.is_ready:
            raise RuntimeError("The speech engine is not ready")
        settings, target = controller.settings, controller.capture_target
        frame_selector = None
        if region is not None and story_region is not None:
            frame_selector = partial(
                controller._select_text_layout,
                story_region=story_region,
                require_model=True,
            )
        voice_router = controller.voice_router
        with ExitStack() as scope:
            if window is not None:
                selected = WindowCaptureTarget(window.title)
                selected.bind_window(window)
                scope.callback(selected.close)
                target = selected
            split = None
            if region is None:
                calibration = controller._capture_calibration(
                    settings=settings, target=target
                )
                region, split = calibration.dialogue, calibration.ocr_regions
                frame_selector = partial(
                    controller._select_text_layout,
                    calibration=calibration,
                    settings=settings,
                    require_model=True,
                )
            image, _output, result = analyze_dialog_snapshot(
                get_screenshot_directory(settings),
                None if voice_router is None else voice_router.registry,
                capture_target=target,
                minimum_confidence=settings.ocr_minimum_confidence,
                diagnostic_handler=controller._publish_diagnostic,
                voice_resolver=controller._resolve_voice_label,
                ocr_language=settings.ocr_language,
                correction_dictionary=controller.correction_dictionary,
                region=region,
                ocr_regions=split,
                result_resolver=controller._resolve_story_ocr_text,
                capture_context=capture_context,
                frame_selector=frame_selector,
                prefer_dialogue=_prefer_dialogue(settings),
            )
        if result.text and not result.is_readable(settings.ocr_minimum_confidence):
            error = OCRUncertainError(
                result,
                settings.ocr_minimum_confidence,
            )
            if controller.uncertain_frame_recorder is not None:
                controller.uncertain_frame_recorder.record(
                    image,
                    error.result,
                    settings.ocr_minimum_confidence,
                )
            raise error
        character, text = result.character, result.text
        if controller.uncertain_frame_recorder is not None:
            controller.uncertain_frame_recorder.reset()
        if is_empty(text):
            raise OCRError("No dialogue text was detected in the dialogue box")
        self.test_dialog_audio(character, text, prepare_live)
        return character, text

    def test_dialog_audio(
        self, character: str, text: str, prepare_live: Callable[[], None] | None
    ) -> None:
        controller = self.controller
        controller.status_handler(f"Testing OCR and speech with {character}")
        try:
            self._test_audio_route(character, text, prepare_live)
        finally:
            controller._refresh_diagnostic_metrics()

    def _test_audio_route(
        self, character: str, text: str, prepare_live: Callable[[], None] | None
    ) -> None:
        controller = self.controller
        backend = (
            controller._create_generated_audio_backend(None)
            if prepare_live is not None
            else controller.speech_backend
        )

        def guard() -> bool:
            return not controller.shutdown_requested.is_set()

        previous_match = controller.chapter_voice_preloader.current_match
        try:
            if not guard():
                raise RuntimeError("OCR-to-speech test cancelled.")
            if isinstance(backend, GeneratedAudioFallbackBackend):
                backend.set_live_mode_active(True)
                try:
                    route = backend.prepare_route(character, text)
                except LiveSpeechRequired as error:
                    if prepare_live is None:
                        raise
                    controller.status_handler(str(error))
                    controller.chapter_voice_preloader.current_match = previous_match
                    prepare_live()
                    backend = controller.speech_backend
                    if not isinstance(backend, GeneratedAudioFallbackBackend):
                        raise RuntimeError(
                            "The selected audio route is no longer available"
                        ) from error
                    backend.set_live_mode_active(True)
                    route = backend.prepare_route(character, text)
                self._play_test_generated_route(backend, route, guard)
            else:
                self._play_test_live_route(character, text, prepare_live, guard)
        finally:
            if isinstance(backend, GeneratedAudioFallbackBackend):
                backend.set_live_mode_active(False)
                if backend.live_backend is None:
                    backend.stop()

    def _play_test_live_route(
        self,
        character: str,
        text: str,
        prepare_live: Callable[[], None] | None,
        guard: Callable[[], bool],
    ) -> None:
        controller = self.controller
        if prepare_live is not None:
            prepare_live()
        with self._interruptible_test_output(
            controller.speech_backend or controller.voice_router
        ):
            if not guard() or not controller._speak_with_live_backend(
                character, text, guard
            ):
                raise RuntimeError(
                    "Audio playback did not complete. Read the line again."
                )
        controller.last_audio_source_description = controller._describe_audio_source(
            None
        )

    def _play_test_generated_route(
        self,
        backend: GeneratedAudioFallbackBackend,
        route: RouteDecision,
        guard: Callable[[], bool],
    ) -> None:
        controller = self.controller
        if not guard():
            raise RuntimeError("OCR-to-speech test cancelled.")
        if isinstance(route, PendingGeneratedAudioRoute):
            raise RuntimeError(
                "This line is still being prepared. Finish offline preparation "
                "and read the line again."
            )
        if isinstance(route, AudioEventOmissionRoute):
            raise RuntimeError(
                "This story line intentionally has no speech. Show another line "
                "to test audio output."
            )
        controller.last_audio_source_description = controller._describe_audio_source(
            route
        )
        controller.last_audio_route_trace = route.trace
        with self._interruptible_test_output(backend):
            outcome = backend.play_route(route, playback_guard=guard)
        if not isinstance(outcome, PlaybackOutcome):
            raise TypeError("Speech backend returned an untyped playback outcome")
        raise_playback_failure(outcome)
        if not guard() or not outcome.successful:
            raise RuntimeError("Audio playback did not complete. Read the line again.")

    @contextmanager
    def _interruptible_test_output(self, backend: object) -> Iterator[None]:
        # A buffered stream can wait inside its native drain after the last guard.
        stop = getattr(backend, "stop", None)
        if not callable(stop):
            yield
            return
        finished = Event()
        shutdown = self.controller.shutdown_requested

        def watch() -> None:
            while not finished.wait(0.025):
                if shutdown.is_set():
                    try:
                        stop()
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Unable to stop test playback"
                        )
                    return

        watcher = Thread(target=watch, name="vntts-reading-test-stop", daemon=True)
        watcher.start()
        try:
            yield
        finally:
            finished.set()
            watcher.join()

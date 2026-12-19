"""Application controller and live-reading orchestration."""

import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, RLock
from time import monotonic
from typing import Literal, Protocol, TypeGuard, cast, runtime_checkable
from uuid import uuid4

from PIL import Image

from vntts.anecdote_speech import ANECDOTE_LINE_PREFIX, anecdote_voice_parts
from vntts.audio.control import AudioDeviceChangedError, PcmAdmissionRejected
from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.audio.observer import observe_playback_start
from vntts.audio.playback import (
    PreparedPlayback,
    PreparedVoiceSequence,
    ReplayAudio,
    SilentPlayback,
    materialize_voice_sequence,
    outcome_for_prepared,
    play_voice_sequence,
    prepare_spoken_text,
    prepare_voice_sequence,
    replay_audio_capture_context,
    spoken_text_for_backend,
)
from vntts.authoring.audio_events import (
    fish_audio_event_text,
    plan_inline_audio_events,
    spoken_text_for_tts,
)
from vntts.caption_layout import select_caption
from vntts.capture.screenshot import get_screenshot_directory
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import (
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
)
from vntts.chapter_voice_preload import (
    EXACT_STORY_MATCHES,
    ChapterDialogue,
    ChapterVoicePreloader,
    StoryMatchingCancelled,
    StoryObservationMatch,
    _story_position,
)
from vntts.chapter_voice_preload import _normalize as _normalize_story_text
from vntts.controller_components import (
    DiagnosticsComponent,
    LiveSessionComponent,
    PreparedLiveScope,
    RuntimeLifecycleComponent,
    VoiceAssignmentComponent,
)
from vntts.controller_components import (
    create_live_toggle as create_live_toggle,
)
from vntts.controller_components import speak_live_chunk as speak_live_chunk
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.diagnostics import DiagnosticSnapshot, resolve_voice_label
from vntts.dialog import is_symbol_only_text, speak_dialog, symbol_text_key
from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogFrameEquivalence,
    DialogLayoutSession,
    OCRUncertainError,
    capture_live_frame,
    dialog_completion_cue_visible,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
    read_dialog_safely,
    recognize_live_frame,
    report_runtime_error,
)
from vntts.generated_audio import (
    AudioEventOmissionRoute,
    AudioRouteTrace,
    GeneratedAudioFallbackBackend,
    GeneratedAudioLibrary,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    PlaybackOutcome,
    PlaybackStatus,
    PreparedGeneratedAudio,
    PreparedSourceAudioPassThrough,
    RouteDecision,
    SourceAudioRoute,
)
from vntts.history import DialogueHistory, DialogueHistoryEntry
from vntts.history_playback import HistoryAudioPlayer
from vntts.model_assets import ModelAssetManager, ModelDownloadCancelled
from vntts.numeric_values import optional_finite_number
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.corrections import OCRCorrectionDictionary, OCRCorrectionStore
from vntts.ocr.detection import (
    ScreenTextDetection,
    cached_text_detection_models,
)
from vntts.ocr.detection_worker import TextDetectionWorker
from vntts.ocr.regions import (
    CaptureRegionNeedsCalibration,
    DialogRegion,
)
from vntts.ocr.result import (
    OCRResult,
    default_minimum_ocr_confidence,
    format_ocr_confidence,
)
from vntts.ocr.review import UncertainFrameRecorder
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.ocr.worker import (
    probe_native_ocr,
    recognize_dialogue_band,
    recognize_native_dialogue,
)
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.profiles import (
    GameProfileStore,
    resolve_capture_calibration,
    resolve_story_region,
)
from vntts.reading.advance_click import ClickContinueResult, click_continue
from vntts.reading.anecdote_actions import (
    AnecdoteScript,
    load_anecdote_script,
)
from vntts.reading.anecdote_documents import visible_document
from vntts.reading.areas import CaptureCalibration
from vntts.reading.auto_advance import DialogueAdvancer
from vntts.reading.auto_advance_policy import (
    auto_advance_allowed,
    auto_advance_key_labels,
)
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.discovery import (
    PreparedAudioSnapshot,
    discover_prepared_audio,
)
from vntts.reading.content.game import GameReadingContent
from vntts.reading.documents import ReadingDocument
from vntts.reading.live import (
    AdaptiveSpeechBackpressure,
    AutoAdvanceAttempt,
    CanonicalDialogRoute,
    DialogObservationDecision,
    LiveDialogReader,
    LivePipelineMetrics,
    RecognizedDialog,
    ScreenObservation,
    SilentDialogRoute,
)
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    LiveSequencePlan,
    LiveSequencePlanError,
    StoryCursor,
    StoryCursorError,
    StoryCursorSnapshot,
    StoryCursorState,
    load_live_sequence_plan,
)
from vntts.reading.sequence.status import (
    SequenceUnavailableReason,
    load_sequence_unavailable_reason,
    sequence_unavailable_notice,
)
from vntts.reading.snapshot import read_live_snapshot as read_live_snapshot
from vntts.reading.speaker_corpus import LiveSpeakerCorpus
from vntts.reading.speech import (
    TypedPlaybackBackend,
    play_typed_text,
    raise_playback_failure,
)
from vntts.reading.status import (
    FOCUS_LOST,
    FOCUS_LOST_WITH_ADVANCE,
    FOCUS_RESTORED,
    FOCUS_RESTORED_PAUSED,
    OUTPUT_CHANGED,
)
from vntts.reading.tracking import SpeechChunk
from vntts.reading.transition import (
    ReadingTransition,
    TransitionKind,
    decide_transition,
)
from vntts.reading_diagnostics import record_diagnostic_event, retain_ocr_resolution
from vntts.runtime_config import (
    LiveConfiguration,
    LiveTrackerOptions,
    get_live_configuration,
    initialize_voice_registry,
    initialize_voice_router,
)
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    is_live_sequence_audio_mode,
    is_reverse1999_window,
)
from vntts.speaker_announcements import announcement_cue, announcement_label
from vntts.speech.backends.coqui.engine import TTSEngine
from vntts.speech.backends.fish.context import fish_context_instructions
from vntts.speech.backends.fish.model import fish_gguf_requested
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.backends.streaming import PreparedStreamingSpeech
from vntts.speech.contracts import SpeechBackend
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.worker.factories import (
    create_chatterbox_worker_backend,
    create_fish_worker_backend,
    create_moss_worker_backend,
    create_pocket_worker_backend,
    create_qwen_worker_backend,
    create_zonos_worker_backend,
)
from vntts.story_text_matching import compare_text, prepare_text
from vntts.voice_library import VoiceLibrary
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    VoiceChoice,
    VoiceEngine,
    VoiceManifestError,
    application_voice_library,
    is_narrator,
    is_unattributed_speaker,
    normalize_character_name,
    synthesis_character,
)

AUTO_ADVANCE_DISPATCHED_STATUS = "Auto advance key sent; waiting for dialogue change"
AUTO_ADVANCE_CONFIRMED_STATUS = "Auto advance confirmed by new dialogue"
AUTO_ADVANCE_HIDDEN_STATUS = "Waiting for dialogue to return"


@dataclass(frozen=True)
class _ChunkCancellation:
    cancelled: Callable[[], bool]

    def is_set(self) -> bool:
        return self.cancelled()


_chunk_cancellation: ContextVar[_ChunkCancellation | None] = ContextVar(
    "chunk_cancellation", default=None
)
_anecdote_speech: ContextVar[bool] = ContextVar("anecdote_speech", default=False)


class _DialogReadFuture(Protocol):
    def done(self) -> bool: ...

    def cancel(self) -> bool: ...
    def cancelled(self) -> bool: ...
    def result(self, timeout: float | None = None) -> object: ...


class _DialogReadExecutor(Protocol):
    def submit(
        self, callback: Callable[..., object], /, *args: object, **kwargs: object
    ) -> _DialogReadFuture: ...


class _LiveReaderState(Protocol):
    @property
    def is_running(self) -> bool: ...


class _Cancellation(Protocol):
    def is_set(self) -> bool: ...

    def set(self) -> None: ...


class _ExecutorFuture(Protocol):
    def cancel(self) -> bool: ...
    def done(self) -> bool: ...
    def cancelled(self) -> bool: ...
    def result(self, timeout: float | None = None) -> object: ...
    def add_done_callback(
        self, callback: Callable[["_ExecutorFuture"], object]
    ) -> object: ...


class _Executor(Protocol):
    def submit(
        self, callback: Callable[..., object], /, *args: object, **kwargs: object
    ) -> _ExecutorFuture: ...

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None: ...


class _VoiceRouter(Protocol):
    registry: CharacterVoiceRegistry

    def warm_up(self, *, progress: Callable[[int, int, str], None]) -> int: ...


class _ContextualSpeechBackend(Protocol):
    def prepare_playback(
        self, character: str, text: str, *, instruction: str
    ) -> PreparedPlayback: ...


class _CaptureTarget(Protocol):
    def get_geometry(self) -> WindowGeometry | None: ...
    def is_focused(self) -> bool: ...


class _SpeechBackpressure(Protocol):
    def observe_playback(self, *, underflowed: bool) -> tuple[int, bool]: ...
    def reset(self) -> int: ...


class _DiagnosticRouteMetrics(Protocol):
    @property
    def synthesis_ms(self) -> float | None: ...

    @property
    def playback_ms(self) -> float | None: ...

    @property
    def first_audio_ms(self) -> float | None: ...

    @property
    def cache_source(self) -> str | None: ...

    @property
    def audio_source(self) -> str | None: ...


@dataclass(frozen=True)
class _RouteDiagnosticMetrics:
    synthesis_ms: float | None
    playback_ms: float | None
    first_audio_ms: float | None
    cache_source: str | None
    audio_source: str | None


class _LiveSequenceChapter(Protocol):
    chapter: str
    entry_event_ids: Sequence[str]
    event_ids: Sequence[str]


class _LiveSequencePlanContract(Protocol):
    events: Mapping[str, LiveSequenceEvent]
    chapters: Sequence[_LiveSequenceChapter]

    def event_for_line(self, line_id: str) -> LiveSequenceEvent | None: ...


@runtime_checkable
class _StoryCursor(Protocol):
    plan: _LiveSequencePlanContract
    current_event_id: str | None
    occurrence_id: int
    reason: str | None
    state: StoryCursorState
    current_event: LiveSequenceEvent | None
    can_auto_advance: bool
    can_confirm_visual_transition: bool

    def snapshot(self) -> StoryCursorSnapshot: ...
    def reset(self, reason: str) -> None: ...
    def desynchronize(self, reason: str) -> None: ...
    def bounded_visible_successors(
        self, *, maximum_visible_depth: int = 3, maximum_nodes: int = 24
    ) -> tuple[LiveSequenceEvent, ...]: ...
    def deterministic_visual_successor(self) -> LiveSequenceEvent | None: ...
    def deterministic_upcoming_visible_event(self) -> LiveSequenceEvent | None: ...
    def deterministic_manual_successor(self) -> LiveSequenceEvent | None: ...
    def anchor_event(
        self, event_id: str, reason: str | None = None
    ) -> StoryCursorSnapshot: ...
    def begin_playback(self) -> StoryCursorSnapshot: ...
    def finish_playback(
        self, *, successful: bool = True, failure_reason: str = "playback-failed"
    ) -> StoryCursorSnapshot: ...
    def dispatch_advance(self) -> StoryCursorSnapshot: ...
    def observe_line(self, line_id: str) -> StoryCursorSnapshot: ...
    def observe_bounded_line(
        self, line_id: str, allowed_event_ids: Sequence[str]
    ) -> StoryCursorSnapshot: ...


def _is_typed_playback_backend(value: object) -> TypeGuard[TypedPlaybackBackend]:
    return callable(getattr(value, "prepare_playback", None)) and callable(
        getattr(value, "play_prepared", None)
    )


def _is_story_cursor(value: object) -> TypeGuard[_StoryCursor]:
    return isinstance(value, _StoryCursor)


def _diagnostic_route_metrics(value: object) -> _DiagnosticRouteMetrics | None:
    if isinstance(
        value,
        (RouteDecision, PreparedPlayback),
    ):
        trace = getattr(value, "trace", None)
        return _RouteDiagnosticMetrics(
            synthesis_ms=value.synthesis_ms,
            playback_ms=getattr(value, "playback_ms", None),
            first_audio_ms=value.first_audio_ms,
            cache_source=value.cache_source,
            audio_source=(
                value.audio_source
                if isinstance(value, PreparedPlayback)
                else trace.effective_source
                if isinstance(trace, AudioRouteTrace)
                else None
            ),
        )
    return None


def _silent_sequence_successor(
    cursor: _StoryCursor, text: str, *, shadow: bool
) -> LiveSequenceEvent | None:
    if not is_symbol_only_text(text):
        return None
    # Shadow tracking also follows an unambiguous path without playing audio.
    current = cursor.current_event
    if (
        shadow
        and cursor.state != StoryCursorState.PLAYING
        and current is not None
        and current.control in {"automatic", "passive"}
    ):
        event = cursor.deterministic_upcoming_visible_event()
    else:
        event = cursor.deterministic_visual_successor()
    return event if event is not None and event.kind == "silent" else None


@dataclass(frozen=True)
class LiveSequenceStatus:
    mode: str
    state: str
    chapter: str | None = None
    sequence: int | None = None
    event_id: str | None = None
    line_id: str | None = None
    speaker: str | None = None
    text: str | None = None
    reason: str | None = None
    next_event_count: int = 0
    recovery_required: bool = False
    guidance: str = ""
    expected_audio_route: str = "-"
    actual_audio_route: str = "-"
    ocr_activity: str = "-"
    expected_candidate_count: int = 0
    story_title: str | None = None
    indexed_current_event_id: str | None = None


type _DeliverDialog = Callable[[str, str, CapturedDialogFrame | None], object]


class _ScheduledDialogRead:
    def __init__(
        self,
        submit: Callable[[_DeliverDialog], _DialogReadFuture],
        deliver: _DeliverDialog,
        live_reader: _LiveReaderState | None,
        shutdown_requested: Event | None = None,
    ) -> None:
        self._submit = submit
        self._deliver = deliver
        self._live_reader = live_reader
        self._shutdown_requested = shutdown_requested
        self._active_read: _DialogReadFuture | None = None
        self._generation = 0
        self._draining_reads: list[_DialogReadFuture] = []
        self._lock = RLock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._active_read is not None and not self._active_read.done()

    @property
    def has_pending_work(self) -> bool:
        with self._lock:
            return self.is_running or any(
                not future.done() for future in self._draining_reads
            )

    def cancel(self) -> bool:
        with self._lock:
            active = self.is_running
            self._generation += 1
            future = self._active_read
            self._active_read = None
            if future is not None:
                self._draining_reads.append(future)
        if future is not None:
            future.cancel()
        return active

    def wait(self, timeout_seconds: float = 5.0) -> None:
        deadline = monotonic() + timeout_seconds
        with self._lock:
            futures = tuple(self._draining_reads)
        for future in futures:
            if not future.cancelled():
                future.result(timeout=max(0.0, deadline - monotonic()))
        with self._lock:
            self._draining_reads = [f for f in self._draining_reads if not f.done()]

    def __call__(self) -> bool:
        with self._lock:
            if (
                self._shutdown_requested is not None
                and self._shutdown_requested.is_set()
            ):
                return False
            if self._live_reader is not None and self._live_reader.is_running:
                print("Stop live reading before requesting a one-time read")
                return False
            if self.is_running:
                print("A dialog read is already in progress")
                return False

            self._generation += 1
            generation = self._generation

            def guarded_deliver(
                character: str, text: str, selected: CapturedDialogFrame | None
            ) -> object:
                with self._lock:
                    if generation != self._generation or (
                        self._shutdown_requested is not None
                        and self._shutdown_requested.is_set()
                    ):
                        return False
                    return self._deliver(character, text, selected)

            self._active_read = self._submit(guarded_deliver)
            return True


def create_dialog_read_scheduler(
    executor: _DialogReadExecutor,
    voice_router: object,
    screenshot_directory: str | Path,
    *,
    live_reader: _LiveReaderState | None = None,
    shutdown_requested: Event | None = None,
    error_handler: Callable[[Exception], object] | None = None,
    capture_target: object | None = None,
    speech_handler: Callable[..., object] | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    uncertain_frame_recorder: object | None = None,
    diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None = None,
    voice_resolver: Callable[[str], str] | None = None,
    ocr_language: str = "eng",
    correction_dictionary: OCRCorrectionDictionary | None = None,
    correction_dictionary_provider: Callable[[], OCRCorrectionDictionary] | None = None,
    calibration_provider: Callable[[], CaptureCalibration] | None = None,
    result_resolver: Callable[[OCRResult], OCRResult] | None = None,
    frame_selector: Callable[
        [CapturedDialogFrame, CaptureCalibration | None], CapturedDialogFrame
    ]
    | None = None,
    prefer_dialogue: bool = True,
) -> _ScheduledDialogRead:
    def deliver(
        character: str, text: str, selected: CapturedDialogFrame | None
    ) -> object:
        if speech_handler is not None:
            if selected and selected.document and selected.document.rows:
                return speech_handler(character, text, document=selected.document)
            if selected and selected.layout_kind == "anecdote":
                return speech_handler(character, text, anecdote=True)
            return speech_handler(character, text)
        speak = getattr(voice_router, "speak")
        speak_dialog(
            spoken_text_for_backend(text, voice_router),
            lambda value: speak(character, value),
        )
        return None

    def submit(
        guarded_deliver: _DeliverDialog,
    ) -> _DialogReadFuture:
        # Scope the selected layout to this capture, even if a cancelled job
        # finishes after another read has been requested.
        selected = None
        calibration = (
            calibration_provider() if calibration_provider is not None else None
        )

        def select(frame: CapturedDialogFrame) -> CapturedDialogFrame:
            nonlocal selected
            assert frame_selector is not None
            selected = frame_selector(frame, calibration)
            return selected

        return executor.submit(
            read_dialog_safely,
            voice_router,
            screenshot_directory,
            error_handler=error_handler,
            capture_target=capture_target,
            speech_handler=lambda character, text: guarded_deliver(
                character, text, selected
            ),
            minimum_confidence=minimum_confidence,
            uncertain_frame_recorder=uncertain_frame_recorder,
            diagnostic_handler=diagnostic_handler,
            voice_resolver=voice_resolver,
            ocr_language=ocr_language,
            correction_dictionary=correction_dictionary_provider()
            if correction_dictionary_provider is not None
            else correction_dictionary,
            region=calibration.dialogue if calibration is not None else None,
            ocr_regions=calibration.ocr_regions if calibration is not None else None,
            result_resolver=result_resolver,
            frame_selector=select if frame_selector is not None else None,
            prefer_dialogue=prefer_dialogue,
        )

    return _ScheduledDialogRead(submit, deliver, live_reader, shutdown_requested)


class _MaterializeAudio(Protocol):
    def __call__(
        self, prepared: PreparedPlayback, /, *, cancellation: Callable[[], bool]
    ) -> PreparedPlayback: ...


def _live_materializer(backend: object) -> _MaterializeAudio | None:
    if isinstance(backend, GeneratedAudioFallbackBackend):
        backend = backend.live_backend
    materialize = getattr(backend, "materialize_prepared", None)
    return materialize if callable(materialize) else None


def _materialize_live_audio(
    prepared: PreparedPlayback,
    materialize: _MaterializeAudio | None,
    cancellation: Callable[[], bool],
) -> PreparedPlayback | None:
    if isinstance(prepared.payload, SilentPlayback):
        return prepared
    if materialize is None:
        return None
    return materialize_voice_sequence(
        prepared, lambda part: materialize(part, cancellation=cancellation)
    )


SpeakerAnnouncementRoute = LiveTTSRoute | GeneratedAudioRoute


@dataclass(frozen=True)
class PreparedLiveChunkRoutes:
    dialogue: object
    speaker_announcement: SpeakerAnnouncementRoute | None = None
    announced_speaker: str | None = None


@dataclass(frozen=True)
class SequenceEventLease:
    event_id: str
    occurrence_id: int


@dataclass(frozen=True)
class _StoryOCRResolution:
    ocr_result: OCRResult
    match_result: str
    line: ChapterDialogue | None = None
    equivalent_speech: ChapterDialogue | None = None
    rechecked_text: str | None = None


@dataclass
class _StoryObservationLease:
    owner: tuple[object, ...]
    stale: bool = False


class AppController:
    last_sequence_prefix_gate: tuple[object, ...] | None

    settings: AppSettings
    capture_target: _CaptureTarget | None
    capture_executor: _Executor | None
    ocr_executor: _Executor | None
    speech_executor: _Executor | None
    playback_executor: _Executor | None
    chapter_voice_preloader: ChapterVoicePreloader
    live_reader: LiveDialogReader | None
    live_sequence_plan: _LiveSequencePlanContract | None
    story_cursor: _StoryCursor | None
    story_cursor_lock: RLock
    indexed_current_recovery: (
        tuple[ChapterDialogue, str, object, int, object | None] | None
    )
    observation_serial: int
    explicit_sequence_anchor_pending: bool
    sequence_prefix_dispatch_lease: SequenceEventLease | None
    speech_backend: SpeechBackend | GeneratedAudioFallbackBackend | None
    tts: VoiceEngine | _VoiceRouter | None
    voice_router: _VoiceRouter | None
    schedule_dialog_read: _ScheduledDialogRead | None
    live_speaker_corpus: LiveSpeakerCorpus | None
    live_speaker_corpus_error: str | None
    last_diagnostic: DiagnosticSnapshot | None
    last_audio_route_trace: AudioRouteTrace | None
    dialog_handler: Callable[..., object]
    diagnostic_handler: Callable[[object], object]
    error_handler: Callable[[Exception], object]
    sequence_status_handler: Callable[[LiveSequenceStatus], object]
    status_handler: Callable[..., object]
    playback_state_handler: Callable[[], object]
    live_scope_identification_failure: str | None
    live_scope_identification_match_result: str | None
    last_visible_speaker_key: str | None
    capture_interval_ms: float

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        tts_factory: Callable[..., object] = TTSEngine,
        allow_model_downloads: bool = True,
        status_handler: Callable[..., object] = print,
        playback_state_handler: Callable[[], object] | None = None,
        dialog_handler: Callable[..., object] | None = None,
        screen_observation_handler: Callable[[ScreenObservation], object] | None = None,
        diagnostic_handler: Callable[[object], object] | None = None,
        sequence_status_handler: Callable[[LiveSequenceStatus], object] | None = None,
        unknown_speaker_handler: Callable[[str], object] | None = None,
        error_handler: Callable[[Exception], object] = report_runtime_error,
        capture_target_factory: Callable[
            [str | None], _CaptureTarget
        ] = WindowCaptureTarget,
        model_asset_manager_factory: Callable[
            [], ModelAssetManager
        ] = ModelAssetManager,
        chatterbox_backend_factory: Callable[
            ..., object
        ] = create_chatterbox_worker_backend,
        moss_backend_factory: Callable[..., object] = create_moss_worker_backend,
        qwen_backend_factory: Callable[..., object] = create_qwen_worker_backend,
        zonos_backend_factory: Callable[..., object] = create_zonos_worker_backend,
        fish_backend_factory: Callable[..., object] = create_fish_worker_backend,
        pocket_backend_factory: Callable[..., object] = create_pocket_worker_backend,
        speech_backpressure_factory: Callable[
            ..., _SpeechBackpressure
        ] = AdaptiveSpeechBackpressure,
        correction_store: OCRCorrectionStore | None = None,
        history: DialogueHistory | None = None,
        chapter_voice_preloader: ChapterVoicePreloader | None = None,
        generated_audio_backend_factory: Callable[
            ..., GeneratedAudioFallbackBackend
        ] = GeneratedAudioFallbackBackend,
        route_trace_handler: Callable[[AudioRouteTrace], object] | None = None,
        pipeline_event_handler: Callable[..., object] | None = None,
        live_sequence_plan_factory: Callable[
            [str, str], _LiveSequencePlanContract
        ] = load_live_sequence_plan,
        voice_library: VoiceLibrary | None = None,
        profile_store: GameProfileStore | None = None,
        prepared_audio_store: PregenerationJobStore | None = None,
        prepared_audio_discovery_factory: Callable[
            ..., PreparedAudioSnapshot
        ] = discover_prepared_audio,
        reading_content: GameReadingContent | None = None,
    ) -> None:
        self.settings = settings or AppSettings()
        self.allow_model_downloads = allow_model_downloads
        self.profile_store = profile_store or GameProfileStore.load()
        self.voice_library = voice_library or application_voice_library()
        self.prepared_audio_store = prepared_audio_store
        self.prepared_audio_discovery_factory = prepared_audio_discovery_factory
        self.reading_content = reading_content or GameReadingContent()
        self.prepared_audio_snapshot: PreparedAudioSnapshot | None = None
        self.prepared_audio_inventory: PreparedAudioSnapshot | None = None
        self.discovered_story_preloader: ChapterVoicePreloader | None = None
        self.prepared_audio_library: GeneratedAudioLibrary | None = None
        self.current_voice_snapshot: CurrentVoiceSnapshot | None = None
        self.automatic_prepared_reading = False
        self._prepared_audio_checked_at = 0.0
        self.capture_target_factory = capture_target_factory
        self.selected_game_window: WindowInfo | None = None
        self._selected_capture_target: WindowCaptureTarget | None = None
        self.model_assets = model_asset_manager_factory()
        self.chatterbox_backend_factory = chatterbox_backend_factory
        self.moss_backend_factory = moss_backend_factory
        self.qwen_backend_factory = qwen_backend_factory
        self.zonos_backend_factory = zonos_backend_factory
        self.fish_backend_factory = fish_backend_factory
        self.pocket_backend_factory = pocket_backend_factory
        self.speech_backpressure_factory = speech_backpressure_factory
        self.dialog_read_scheduler_factory = create_dialog_read_scheduler
        self.thread_pool_executor_factory = ThreadPoolExecutor
        self.live_reader_factory: Callable[..., LiveDialogReader] = LiveDialogReader
        self.voice_registry_initializer = partial(
            initialize_voice_registry, voice_library=self.voice_library
        )
        self.voice_router_initializer = partial(
            initialize_voice_router, voice_library=self.voice_library
        )
        self.correction_store = correction_store or OCRCorrectionStore.load()
        self.correction_dictionary = self.correction_store.dictionary_for(
            self.settings.active_profile_id
        )
        self.live_scope_identification_token: str | None = None
        self.live_scope_identification_failure = None
        self.live_scope_identification_match_result = None
        self.live_scope_identification_diagnostics: dict[str, object] = {}
        self.allow_unscoped_live_reading = False
        self.history = history or DialogueHistory()
        self.history_player = HistoryAudioPlayer()
        self.chapter_voice_preloader = (
            chapter_voice_preloader
            or ChapterVoicePreloader.load_optional(self.settings.story_index)
        )
        self.live_speaker_corpus = None
        self.live_speaker_corpus_error = None
        self._load_live_speaker_corpus()
        self.generated_audio_backend_factory = generated_audio_backend_factory
        self.route_trace_handler = route_trace_handler or (lambda _trace: None)
        self._pipeline_event_sink = pipeline_event_handler or (
            lambda _stage, _generation, _occurred_at, **_details: None
        )
        self.live_reader_session_id: str | None = None
        self.pipeline_event_handler = self._record_pipeline_event
        self.live_sequence_plan_factory = live_sequence_plan_factory
        self.sequence_unavailable_reason: SequenceUnavailableReason | None = None
        self._sequence_unavailable_context: tuple[object, ...] | None = None
        self.sequence_prefetch_lock = Lock()
        self.sequence_prefetch_keys: set[tuple[object, ...]] = set()
        self.sequence_event_terminal_routes: dict[SequenceEventLease, str] = {}
        self.sequence_advance_leases: set[SequenceEventLease] = set()
        self.tts_factory = tts_factory
        self.status_handler = status_handler
        self.playback_state_handler = playback_state_handler or (lambda: None)
        self._initialize_observation_handlers(
            dialog_handler, screen_observation_handler, diagnostic_handler
        )
        self.sequence_status_handler = sequence_status_handler or (
            lambda _snapshot: None
        )
        self.unknown_speaker_handler = unknown_speaker_handler
        self.error_handler = error_handler
        self._fish_context_cache: dict[tuple[int, int], dict[str, str]] = {}
        self._fish_settings_context: (
            tuple[object, object, LiveSequencePlan | None] | None
        ) = None
        self._initialize_live_sequence_state()
        self.capture_target = self._create_capture_target()
        self.live_dialog_layout = DialogLayoutSession()
        self.caption_discovery_lock = RLock()
        self.caption_discovery: TextDetectionWorker | None = None
        self.anecdote_script: AnecdoteScript | None = None
        self.caption_discovery_unavailable = False
        self.uncertain_frame_recorder = self._create_uncertain_frame_recorder()
        self._initialize_runtime_state()
        self.runtime_lifecycle = RuntimeLifecycleComponent(self)
        self.live_session = LiveSessionComponent(self)
        self.voice_assignments = VoiceAssignmentComponent(self)
        self.diagnostics = DiagnosticsComponent(self)

    def _initialize_observation_handlers(
        self,
        dialog_handler: Callable[..., object] | None,
        screen_observation_handler: Callable[[ScreenObservation], object] | None,
        diagnostic_handler: Callable[[object], object] | None,
    ) -> None:
        self.dialog_handler = dialog_handler or self.status_handler
        self.screen_observation_handler = screen_observation_handler or (
            lambda _observation: None
        )
        self.diagnostic_handler = diagnostic_handler or (lambda _snapshot: None)

    def _initialize_runtime_state(self) -> None:
        self.tts = None
        self.voice_router = None
        self.speech_backend = None
        self.capture_executor = None
        self.ocr_executor = None
        self.speech_executor = None
        self.playback_executor = None
        self.recognition_prepare_executor: _Executor | None = None
        self.recognition_prepare_futures: tuple[_ExecutorFuture, ...] = ()
        self.ocr_prepare_lock = Lock()
        self.prepared_ocr_language: str | None = None
        self.live_reader = None
        self.live_speech_backpressure = self.speech_backpressure_factory()
        self.schedule_dialog_read = None
        self.last_diagnostic = None
        self.last_audio_source_description = "Not selected"
        self.last_audio_route_trace = None
        self.capture_interval_ms = (
            get_live_configuration(self.settings)["interval_seconds"] * 1000
        )
        self.game_focused = True
        self.diagnostic_lock = Lock()
        self.voice_prime_lock = Lock()
        self.speaker_announcement_lock = Lock()
        self.last_visible_speaker_key = None
        self.unavailable_speaker_announcement_configuration: (
            tuple[object, ...] | None
        ) = None
        self.primed_voice_keys: set[str] = set()
        self.reported_unknown_speakers: set[str] = set()
        self.pending_unknown_speakers: set[str] = set()
        self.narrator_fallback_speakers: set[str] = set()
        self.narrator_fallback_names: dict[str, str] = {}
        self.next_live_narrator_fallback_names: dict[str, str] = {}
        self.voice_prime_futures: set[_ExecutorFuture] = set()
        self.shutdown_requested = Event()
        self.shutdown_complete = Event()

    def _record_pipeline_event(
        self,
        stage: str,
        generation: int,
        occurred_at: float,
        **details: object,
    ) -> object:
        context = audio_lifecycle_context.get() or {}
        reader = getattr(self, "live_reader", None)
        run_id = getattr(reader, "run_id", None)
        details = {
            **({"run_id": run_id} if isinstance(run_id, str) else {}),
            **context,
            **details,
        }
        details.pop("generation", None)
        session_id = details.pop("session_id", None)
        active_session_id = (
            session_id if isinstance(session_id, str) else self.live_reader_session_id
        )
        if active_session_id is not None:
            details["session_id"] = active_session_id
        return self._pipeline_event_sink(stage, generation, occurred_at, **details)

    @property
    def is_ready(self) -> bool:
        return self.live_reader is not None

    @property
    def is_live_running(self) -> bool:
        return self.live_reader is not None and self.live_reader.is_running

    @property
    def is_one_shot_read_running(self) -> bool:
        schedule = self.schedule_dialog_read
        return schedule is not None and schedule.is_running is True

    def runtime_control_snapshot(self) -> dict[str, bool | str]:
        reader = self.live_reader
        snapshot = reader.runtime_control_snapshot() if reader is not None else {}
        if not isinstance(snapshot, dict):
            snapshot = {}
        starting = self.is_one_shot_read_running
        draining = getattr(self.schedule_dialog_read, "has_pending_work", False) is True
        return {
            **snapshot,
            "starting": starting,
            "queued": bool(starting or draining or snapshot.get("queued")),
        }

    def wait_for_reading(
        self, timeout_seconds: float = 5.0, *, include_speech: bool = True
    ) -> None:
        schedule = self.schedule_dialog_read
        if schedule is not None:
            schedule.cancel()
            wait = getattr(schedule, "wait", None)
            if callable(wait):
                wait(timeout_seconds)
        if self.live_reader is not None:
            self.live_reader.wait(
                timeout_seconds=timeout_seconds, include_speech=include_speech
            )

    def start(self) -> bool:
        return self.runtime_lifecycle.start()

    def prepare_startup(self) -> None:
        with self.speaker_announcement_lock:
            self.unavailable_speaker_announcement_configuration = None
        self.runtime_lifecycle.prepare_startup()

    def prepare_reading_recognition(
        self, settings: AppSettings, *, cancellation: Event
    ) -> None:
        self.runtime_lifecycle.prepare_reading_recognition(
            settings, cancellation=cancellation
        )

    def request_shutdown(self) -> None:
        self.shutdown_requested.set()
        self._close_capture_source()

    def apply_settings(
        self, settings: AppSettings, *, cancellation: _Cancellation | None = None
    ) -> bool | None:
        return self.runtime_lifecycle.apply_settings(
            settings, cancellation=cancellation
        )

    def cancel_settings_apply(
        self, cancellation: _Cancellation, *, allow_pending: bool = False
    ) -> bool:
        return self.runtime_lifecycle.cancel_settings_apply(
            cancellation, allow_pending=allow_pending
        )

    def shutdown(self) -> None:
        return self.runtime_lifecycle.shutdown()

    def read_once(self) -> bool:
        return self.live_session.read_once()

    def prepare_live_scope(
        self, *, cancellation: _Cancellation | None = None
    ) -> PreparedLiveScope | None:
        return self.live_session.prepare_scope(cancellation=cancellation)

    def identify_live_scope(self, *, cancellation: _Cancellation | None = None) -> bool:
        prepared = self.prepare_live_scope(cancellation=cancellation)
        return prepared is not None and prepared.accept()

    def toggle_live(self) -> bool:
        return self.live_session.toggle()

    def resume_paused_live(self) -> bool:
        """Reopen capture for a paused session after modal audio has finished."""
        reader = self.live_reader
        if reader is None or self.shutdown_requested.is_set():
            return False
        self._start_live_sequence_session(preserve_position=True)
        running = reader.start(paused=True)
        if running:
            self._set_backend_live_mode(True)
            self.status_handler("Speech paused")
        return running

    def stop_live(self) -> bool:
        return self.live_session.stop()

    def can_start_live_from_ocr(self) -> bool:
        return (
            not self._live_sequence_audio_active()
            and not self.settings.live_speaker_corpus
        )

    def start_live_from_ocr(self, *, paused: bool = False) -> bool:
        if not self.can_start_live_from_ocr():
            return False
        self.allow_unscoped_live_reading = True
        running = False
        try:
            running = self.resume_paused_live() if paused else self.toggle_live()
            return running
        finally:
            if not running:
                self.allow_unscoped_live_reading = False

    def toggle_speech_pause(self) -> bool:
        return self.live_session.toggle_speech_pause()

    def skip_current_speech(self) -> bool:
        return self.live_session.skip_current_speech()

    def repeat_last_speech(self) -> bool:
        return self.live_session.repeat_last_speech()

    def clear_speech_queue(self) -> bool:
        return self.live_session.clear_speech_queue()

    def emergency_stop(self) -> bool:
        return self.live_session.emergency_stop()

    def set_auto_advance_enabled(self, enabled: bool) -> bool:
        return self.live_session.set_auto_advance_enabled(enabled)

    def available_voice_characters(self) -> list[str]:
        return self.voice_assignments.available_characters()

    def available_voice_choices(self) -> list[VoiceChoice]:
        return self.voice_assignments.available_choices()

    def voice_assignment_for(self, character: str) -> str | None:
        return self.voice_assignments.assignment_for(character)

    def preview_voice_choice(self, source_id: str, text: str) -> _ExecutorFuture:
        return self.voice_assignments.preview_choice(source_id, text)

    def stop_voice_preview(self) -> bool:
        return self.voice_assignments.stop_preview()

    def assign_voice(
        self,
        character: str,
        source_id: str,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        return self.voice_assignments.assign(
            character,
            source_id,
            commit_settings=commit_settings,
        )

    def clear_voice_assignment(
        self,
        character: str,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        return self.voice_assignments.clear(
            character,
            commit_settings=commit_settings,
        )

    def set_force_live_narrator(
        self,
        enabled: bool,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        return self.voice_assignments.set_force_live_narrator(
            enabled,
            commit_settings=commit_settings,
        )

    def allow_narrator_fallback(self, character: str) -> bool:
        return self.voice_assignments.allow_narrator_fallback(character)

    def unresolved_live_speakers(self) -> tuple[str, ...] | None:
        return self.voice_assignments.unresolved_live_speakers()

    def approve_live_narrator_fallbacks(
        self, characters: Sequence[object]
    ) -> tuple[str, ...]:
        return self.voice_assignments.approve_narrator_fallbacks(characters)

    def preview_voice(self, character: str, text: str) -> _ExecutorFuture:
        return self.voice_assignments.preview(character, text)

    def play_history_audio(
        self, clips: tuple[ReplayAudio, ...], cancelled: Event
    ) -> bool:
        return self.history_player.play(
            clips,
            volume=self.settings.output_volume_percent / 100,
            playback_latency="low",
            cancelled=cancelled,
        )

    def get_capture_geometry(self) -> WindowGeometry | None:
        return self.diagnostics.capture_geometry()

    def get_latest_diagnostic(self) -> DiagnosticSnapshot | None:
        return self.diagnostics.latest()

    def inspect_current_dialog(
        self, *, notify: bool = True, publish: bool = True, cancel: Event | None = None
    ) -> DiagnosticSnapshot:
        return self.diagnostics.inspect_current_dialog(
            notify=notify, publish=publish, cancel=cancel
        )

    def commit_diagnostic_snapshot(
        self, snapshot: DiagnosticSnapshot
    ) -> DiagnosticSnapshot:
        return self._publish_diagnostic(snapshot, notify=False)

    def replay_test_dialog(
        self, character: str, text: str, *, prepare_live: Callable[[], None] | None
    ) -> None:
        self.diagnostics.test_dialog_audio(character, text, prepare_live)

    def test_current_dialog(
        self,
        *,
        capture_context: Callable[[], AbstractContextManager[None]] | None = None,
        prepare_live: Callable[[], None] | None = None,
        region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        window: WindowInfo | None = None,
    ) -> tuple[str, str]:
        return self.diagnostics.test_current_dialog(
            window=window,
            capture_context=capture_context,
            prepare_live=prepare_live,
            region=region,
            story_region=story_region,
        )

    def _resolve_initial_live_sequence_line(
        self,
        character: str,
        text: str,
        *,
        preloader: ChapterVoicePreloader,
        line_ids: Sequence[str] | None,
        prefer_synthesis: bool,
    ) -> tuple[ChapterDialogue | None, object]:
        """Resolve one complete startup line inside the configured sequence."""
        match = preloader.resolve_observation_among(
            character,
            text,
            line_ids,
            recover_crop_noise=True,
            prefer_synthesis=prefer_synthesis,
        )
        return match.line, match.method

    def _initial_live_sequence_line_ids_locked(self) -> tuple[str, ...] | None:
        plan = self.live_sequence_plan
        if plan is None or self.settings.live_sequence_mode == "off":
            return None
        return tuple(
            event.line_id
            for event in plan.events.values()
            if event.is_speech and event.line_id is not None
        )

    def _story_matching_owner_locked(self) -> tuple[object, ...]:
        cursor, reader = self.story_cursor, self.live_reader
        return (
            id(self.settings),
            id(self.chapter_voice_preloader),
            self.chapter_voice_preloader.current_match,
            id(self.live_sequence_plan),
            id(cursor),
            None if cursor is None else cursor.current_event_id,
            None if cursor is None else cursor.occurrence_id,
            None if cursor is None else cursor.state,
            self.observation_serial,
            id(reader),
            getattr(reader, "run_id", None),
            getattr(reader, "frame_route_epoch", None),
            id(getattr(reader, "stop_event", None)),
            reader.stop_event.is_set()
            if isinstance(reader, LiveDialogReader)
            else None,
            self.shutdown_requested.is_set(),
        )

    def _story_matching_snapshot_locked(self) -> ChapterVoicePreloader:
        reader = self.live_reader
        stop = reader.stop_event if isinstance(reader, LiveDialogReader) else None
        stopped = stop is not None and stop.is_set()
        shutdown = self.shutdown_requested
        observation_serial = self.observation_serial
        return self.chapter_voice_preloader.matching_snapshot(
            cancelled=lambda: (
                shutdown.is_set()
                or self.observation_serial != observation_serial
                or (stop is not None and not stopped and stop.is_set())
            )
        )

    def _story_observation_lease_locked(
        self, lease: _StoryObservationLease | None = None
    ) -> _StoryObservationLease:
        owner = self._story_matching_owner_locked()
        if lease is None:
            return _StoryObservationLease(owner)
        if lease.owner != owner:
            lease.stale = True
        return lease

    def _load_live_speaker_corpus(self) -> None:
        self.live_speaker_corpus = None
        self.live_speaker_corpus_error = None
        if not self.settings.live_speaker_corpus:
            return
        try:
            self.live_speaker_corpus = LiveSpeakerCorpus.load(
                self.settings.live_speaker_corpus
            )
        except (OSError, TypeError, ValueError) as error:
            logging.getLogger(__name__).exception(
                "Unable to load live speaker corpus %s",
                self.settings.live_speaker_corpus,
            )
            self.live_speaker_corpus_error = str(error)

    def _revalidate_live_speaker_corpus(self) -> bool:
        if not self.settings.live_speaker_corpus:
            return True
        if self.live_speaker_corpus is None:
            return False
        try:
            self.live_speaker_corpus.revalidate()
        except (OSError, TypeError, ValueError) as error:
            logging.getLogger(__name__).exception(
                "Unable to revalidate live speaker corpus %s",
                self.settings.live_speaker_corpus,
            )
            self.live_speaker_corpus_error = str(error)
            return False
        self.live_speaker_corpus_error = None
        return True

    def _get_live_configuration(self) -> LiveConfiguration:
        configuration = get_live_configuration(self.settings)
        tracker_options: LiveTrackerOptions = {
            **configuration["tracker_options"],
            "complete_dialogue_only": (
                self.settings.audio_source_policy != "live-tts-only"
                or self.chapter_voice_preloader.has_original_speech
                or self._live_sequence_audio_active()
                or self.automatic_prepared_reading
            ),
        }
        if tracker_options["complete_dialogue_only"] and (
            self.chapter_voice_preloader.has_dialogue or self.automatic_prepared_reading
        ):
            tracker_options["incomplete_dialogue_probe"] = lambda character, text: (
                self.chapter_voice_preloader.is_unique_incomplete_prefix(
                    character, text
                )
            )
        if (
            isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
            and self.speech_backend.library is not None
        ):
            tracker_options["early_dialogue_resolver"] = partial(
                self._resolve_early_indexed_dialogue, stable=True
            )
        return {
            "interval_seconds": configuration["interval_seconds"],
            "tracker_options": tracker_options,
        }

    def _resolve_early_indexed_dialogue(
        self, character: str, text: str, *, stable: bool = False
    ) -> ChapterDialogue | None:
        backend = self.speech_backend
        if not isinstance(backend, GeneratedAudioFallbackBackend):
            return None
        # Unprepared story lines must still count: they may share this prefix.
        line = self.chapter_voice_preloader.resolve_unique_prefix(
            character,
            text,
            prefer_synthesis=self.chapter_voice_preloader.current_match is None,
        )
        if (
            line is None
            and stable
            and self.automatic_prepared_reading
            and (
                self.live_sequence_plan is None
                or self.settings.live_sequence_mode == "off"
            )
        ):
            line = self.chapter_voice_preloader.resolve_successor_prefix(text)
            if line is not None and character != line.speaker:
                return None
        if line is None or not backend.reserve_generated_line_for_early_playback(line):
            return None
        return line

    def _has_manual_voice_override(self, character: str) -> bool:
        if is_unattributed_speaker(character):
            return False
        return bool(is_narrator(character) and self.settings.force_live_narrator)

    def _set_backend_live_mode(self, active: bool) -> None:
        if not active:
            self.reading_content.cancel_pending()
        configure = getattr(self.speech_backend, "set_live_mode_active", None)
        if callable(configure):
            configure(active)

    def _configure_generated_audio_backend(self) -> bool:
        if self.speech_backend is None:
            return False
        live_backend = (
            self.speech_backend.live_backend
            if isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
            else self.speech_backend
        )
        self.speech_backend = live_backend
        generated_backend = self._create_generated_audio_backend(live_backend)
        if generated_backend is None:
            return False
        self.speech_backend = generated_backend
        return True

    def _create_generated_audio_backend(
        self, live_backend: SpeechBackend | None
    ) -> GeneratedAudioFallbackBackend | None:
        policy = self.settings.audio_source_policy
        live_name = (
            self.settings.speech_backend if live_backend is None else live_backend.name
        )
        self._refresh_prepared_audio(force=True, reuse_inventory=True)
        has_original = self.chapter_voice_preloader.has_original_speech
        if policy == "live-tts-only" and not has_original:
            logging.getLogger(__name__).info("Using live TTS only (%s)", live_name)
            return None
        if (
            not self.settings.story_index
            and not self.automatic_prepared_reading
            and not has_original
        ):
            self.status_handler(
                "Audio fallback disabled: configure a story index for stable line IDs"
            )
            return None
        library = None if policy == "live-tts-only" else self.prepared_audio_library
        if policy == "prefer-generated" and library is None and not has_original:
            self.status_handler(
                f"Generated audio unavailable; using live TTS ({live_name})"
            )
            return None
        generated_backend = self.generated_audio_backend_factory(
            live_backend,
            library,
            self.chapter_voice_preloader,
            volume=self.settings.output_volume_percent / 100,
            speed=self.settings.speech_rate_percent / 100,
            audio_source_policy=policy,
        )
        generated_backend.voice_override = self._has_manual_voice_override
        generated_backend.prepare_live_dialogue = self._prepare_live_dialogue
        generated_backend.source_audio_resolver = self._prepare_original_speech
        generated_backend.progress_wait_status = self.status_handler
        logging.getLogger(__name__).info(
            "Audio routing configured: policy=%s, backend=%s", policy, live_name
        )
        return generated_backend

    def _prepare_original_speech(self, line: ChapterDialogue) -> ChapterDialogue:
        from vntts.game_content_importer import (
            GameContentImportCancelled,
            GameContentImportError,
        )

        backend, settings, reader = self.speech_backend, self.settings, self.live_reader
        cancellation = (
            reader.stop_event
            if isinstance(reader, LiveDialogReader)
            else self.shutdown_requested
        )
        catalog = self._reading_catalog_for(line)
        if catalog is not None:
            try:
                measured = self.reading_content.prepare_original(
                    catalog, line, cancellation, self.status_handler
                )
            except GameContentImportCancelled:
                raise
            except GameContentImportError:
                logging.getLogger(__name__).warning(
                    "Original speech timing unavailable; retaining game speech",
                    exc_info=True,
                )
                measured = line
            if (
                cancellation.is_set()
                or self.speech_backend is not backend
                or self.settings is not settings
                or self.live_reader is not reader
            ):
                raise GameContentImportCancelled(
                    "Reading source-audio analysis cancelled"
                )
            return measured
        return line

    def _prepare_live_dialogue(
        self, backend: SpeechBackend, character: str, text: str, line_id: str | None
    ) -> PreparedPlayback:
        # Whole-line audio selection has already run. Keep one playback
        # and history entry while preparing each live voice independently.
        if _anecdote_speech.get() or (line_id or "").startswith(ANECDOTE_LINE_PREFIX):
            parts = anecdote_voice_parts(character, text)
            if parts:
                return prepare_voice_sequence(
                    tuple(
                        self._prepare_voice_part(
                            backend, role, part, line_id if role == character else None
                        )
                        for role, part in parts
                    )
                )
        return self._prepare_voice_part(backend, character, text, line_id)

    def _prepare_voice_part(
        self, backend: SpeechBackend, character: str, text: str, line_id: str | None
    ) -> PreparedPlayback:
        snapshot = self.prepared_audio_snapshot
        if (
            backend.name == "pocket-tts"
            and line_id
            and snapshot is not None
            and not is_narrator(character)
        ):
            registry = getattr(backend, "registry", None)
            prepare_with_voice: (
                Callable[[str, str, CharacterVoice], PreparedPlayback] | None
            ) = getattr(backend, "prepare_playback_with_voice", None)
            role = normalize_character_name(character)
            if (
                callable(prepare_with_voice)
                and isinstance(registry, CharacterVoiceRegistry)
                and role not in self.narrator_fallback_speakers
                and role not in registry.assignments
                and role not in registry.voices
                and pocket_model.pocket_model_ready(self.settings.effective_tts_model)
            ):
                for catalog in snapshot.catalogs:
                    if catalog.game_id != "reverse1999":
                        continue
                    line = catalog.store.line_for_id(line_id)
                    if line is None or normalize_character_name(line.speaker) != role:
                        continue
                    reader = self.live_reader
                    voice = catalog.live_voice_references.resolve(
                        line.speaker,
                        cancellation=_chunk_cancellation.get()
                        or (
                            reader.stop_event
                            if reader is not None
                            else self.shutdown_requested
                        ),
                    )
                    if voice is not None:
                        return replace(
                            prepare_with_voice(character, text, voice),
                            voice_label=f"{voice.source_character or voice.character}; voice ID: {voice.speaker}",
                        )
                    break
        if backend.name == "fish-s2-pro" and not fish_gguf_requested(
            getattr(backend, "model_name", None)
        ):
            instruction = self._fish_context_instruction(text, line_id)
            if instruction is not None:
                return cast(_ContextualSpeechBackend, backend).prepare_playback(
                    character, text, instruction=instruction
                )
        return backend.prepare_playback(character, text)

    def _fish_context_instruction(self, text: str, line_id: str | None) -> str | None:
        if line_id is None:
            return None
        with self.story_cursor_lock:
            preloader = self.chapter_voice_preloader
            line = preloader.line_for_id(line_id)
            if line is None or text not in {
                line.text,
                spoken_text_for_tts(line.text),
                fish_audio_event_text(line.text),
            }:
                return None
            plan = self.live_sequence_plan
            if (
                plan is None
                and self.settings.live_sequence_plan
                and self.settings.story_index
            ):
                cached = self._fish_settings_context
                if cached is None or cached[:2] != (self.settings, preloader):
                    try:
                        loaded = self.live_sequence_plan_factory(
                            self.settings.live_sequence_plan, self.settings.story_index
                        )
                        plan = loaded if isinstance(loaded, LiveSequencePlan) else None
                    except OSError, ValueError, LiveSequencePlanError:
                        plan = None
                    self._fish_settings_context = self.settings, preloader, plan
                else:
                    plan = cached[2]
            if isinstance(plan, LiveSequencePlan):
                return self._fish_context_for_line(plan, preloader, line)
            snapshot = self.prepared_audio_snapshot
            if snapshot is None:
                return None
            sources = [
                source
                for source in snapshot.sources
                if source.context_plan is not None
                and (candidate := source.preloader.line_for_id(line_id)) is not None
                and (candidate.speaker, candidate.text, candidate.text_sha256)
                == (line.speaker, line.text, line.text_sha256)
            ]
            catalog = self._reading_catalog_for(line)
            if catalog is not None:
                sources = [
                    source
                    for source in sources
                    if source.content_sha256 == catalog.revision.source_sha256
                ]
            if len({source.scope for source in sources}) != 1:
                return None
            contexts = {
                self._fish_context_for_line(source.context_plan, source.preloader, line)
                for source in sources
                if source.context_plan is not None
            }
            return next(iter(contexts)) if len(contexts) == 1 else None

    def _fish_context_for_line(
        self,
        plan: LiveSequencePlan,
        preloader: ChapterVoicePreloader,
        line: ChapterDialogue,
    ) -> str | None:
        key = id(plan), id(preloader)
        contexts = self._fish_context_cache.get(key)
        if contexts is None:
            rows = []
            for event in plan.events.values():
                if not event.line_id or plan.event_for_line(event.line_id) != event:
                    continue
                candidate = preloader.line_for_id(event.line_id)
                if (
                    candidate is not None
                    and candidate.chapter == event.chapter
                    and candidate.text_sha256
                    == sha256(candidate.text.encode("utf-8")).hexdigest()
                ):
                    rows.append(candidate)
            contexts = fish_context_instructions(plan, rows)
            self._fish_context_cache[key] = contexts
        return contexts.get(line.line_id or "")

    def _reading_catalog_for(self, line: ChapterDialogue) -> ReadingCatalog | None:
        snapshot = self.prepared_audio_snapshot
        if snapshot is not None:
            for catalog in snapshot.catalogs:
                row = catalog.store.line_for_id(line.line_id or "")
                if row is not None and (
                    row.speaker,
                    row.text,
                    row.source_audio_id,
                    row.source_audio_status,
                ) == (
                    line.speaker,
                    line.text,
                    line.source_audio_id,
                    line.source_audio_status,
                ):
                    return catalog
        return None

    def _request_original_speech(self, line: ChapterDialogue) -> None:
        from vntts.game_content_importer import GameContentImportCancelled

        reader = self.live_reader
        if not isinstance(reader, LiveDialogReader) or not reader.is_running:
            return
        if not any(
            row.source_audio_main_story and not row.has_full_source_audio
            for row in self.chapter_voice_preloader.chapter_rows(line.chapter)
        ):
            return
        catalog = self._reading_catalog_for(line)
        if catalog is None:
            return
        try:
            self.reading_content.request_originals(
                catalog, line.chapter, reader.stop_event, self.status_handler
            )
        except GameContentImportCancelled:
            return
        except Exception as error:
            self.error_handler(error)

    def update_recording_preference(self, selected: AppSettings) -> None:
        """Rebind recordings on the next observation without restarting speech."""
        with self.story_cursor_lock:
            self.settings = self.settings.with_offline_preferences(selected)

    def _refresh_prepared_audio(
        self,
        *,
        force: bool = False,
        reuse_inventory: bool = False,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Refresh session metadata without replacing capture or accepted speech."""
        if not force and self.prepared_audio_snapshot is None:
            return
        settings = self.settings
        if not any(
            (settings.game_window_title, settings.story_index, settings.game_pack)
        ):
            with self.story_cursor_lock:
                if self.settings is not settings or (cancelled and cancelled()):
                    return
                self.prepared_audio_snapshot = None
                self.prepared_audio_inventory = None
                self.reading_content.retain_catalogs(())
                self.discovered_story_preloader = None
                self.prepared_audio_library = None
                self.current_voice_snapshot = None
                self.automatic_prepared_reading = False
                self.chapter_voice_preloader = ChapterVoicePreloader()
                backend = self.speech_backend
                if isinstance(backend, GeneratedAudioFallbackBackend):
                    backend.library = None
                    backend.line_resolver = self.chapter_voice_preloader
                    backend.generated_reservations.clear()
            return
        previous = self.prepared_audio_snapshot
        previous_voices = self.current_voice_snapshot
        voices = CurrentVoiceSnapshot.capture(
            self.voice_library, settings, previous_voices
        )
        voices_changed = voices is not previous_voices
        now = monotonic()
        check_archive = force or now - self._prepared_audio_checked_at >= 1.0
        changed = force or previous is None or (check_archive and previous.changed())
        if not changed and not voices_changed:
            if check_archive:
                self._prepared_audio_checked_at = now
            return
        reader = self.live_reader
        epoch = (
            reader.frame_route_epoch if isinstance(reader, LiveDialogReader) else None
        )
        inventory: PreparedAudioSnapshot | None
        if changed:
            if previous is None:
                self.status_handler("Loading game dialogue...")
            inventory = self.prepared_audio_discovery_factory(
                self.prepared_audio_store or PregenerationJobStore(),
                game_pack=settings.game_pack,
                story_index=settings.story_index,
                generated_audio_manifest=settings.generated_audio_manifest,
                warn=self.status_handler,
                previous=(
                    self.prepared_audio_inventory
                    if not force or reuse_inventory
                    else None
                ),
                game_window_title=settings.game_window_title,
                revalidate_previous=reuse_inventory,
            )
            snapshot = inventory.for_settings(settings)
        else:
            assert previous is not None
            snapshot = previous
            inventory = self.prepared_audio_inventory
        same_dialogue = (
            previous is not None
            and tuple((source.scope, source.preloader) for source in previous.sources)
            == tuple((source.scope, source.preloader) for source in snapshot.sources)
            and previous.catalogs == snapshot.catalogs
        )
        preloader = (
            self.chapter_voice_preloader
            if settings.live_sequence_plan
            else self.discovered_story_preloader
            if same_dialogue and self.discovered_story_preloader is not None
            else snapshot.preloader
        )
        same_routes = (
            previous is not None
            and previous.sources == snapshot.sources
            and previous.catalogs == snapshot.catalogs
            and not voices_changed
        )
        library = (
            self.prepared_audio_library
            if reuse_inventory and same_routes
            else snapshot.library_for(voices)
        )
        projection = (
            self.voice_assignments.project_current_voices(voices.library)
            if voices_changed and previous_voices is not None
            else None
        )
        backend = self.speech_backend
        with (
            (
                backend.generated_preflight_lock
                if isinstance(backend, GeneratedAudioFallbackBackend)
                else nullcontext()
            ),
            self.story_cursor_lock,
        ):
            if (
                self.shutdown_requested.is_set()
                or (cancelled is not None and cancelled())
                or self.settings is not settings
                or self.speech_backend is not backend
                or (
                    reader is not None
                    and epoch is not None
                    and not reader.frame_route_epoch_is_current(epoch)
                )
            ):
                return
            if check_archive:
                self._prepared_audio_checked_at = now
            self._fish_context_cache.clear()
            self.prepared_audio_snapshot = snapshot
            self.prepared_audio_inventory = inventory
            self.reading_content.retain_catalogs(snapshot.catalogs)
            self.discovered_story_preloader = (
                preloader if not settings.live_sequence_plan else None
            )
            self.prepared_audio_library = library
            self.current_voice_snapshot = voices
            self.automatic_prepared_reading = True
            if voices_changed and previous_voices is not None:
                self.voice_assignments.refresh_current_voices(
                    voices.library, projection=projection
                )
            if not settings.live_sequence_plan:
                current = self.chapter_voice_preloader.current_match
                same_game = previous is not None and (
                    {source.game_id for source in previous.sources}
                    | {catalog.game_id for catalog in previous.catalogs}
                ) == (
                    {source.game_id for source in snapshot.sources}
                    | {catalog.game_id for catalog in snapshot.catalogs}
                )
                same_profile = previous_voices is not None and (
                    previous_voices.settings.active_profile_id
                    == settings.active_profile_id
                )
                if (
                    current is not None
                    and same_game
                    and same_profile
                    and current.chapter in preloader.store.chapter_ids()
                ):
                    preloader.current_match = current
                else:
                    preloader.current_match = None
                self.chapter_voice_preloader = preloader
            if isinstance(backend, GeneratedAudioFallbackBackend):
                backend.generated_reservations.clear()
                backend.library = (
                    None if settings.audio_source_policy == "live-tts-only" else library
                )
                backend.line_resolver = self.chapter_voice_preloader

    def refresh_corrections(self) -> None:
        self.correction_store = OCRCorrectionStore.load(self.correction_store.path)
        self.correction_dictionary = self.correction_store.dictionary_for(
            self.settings.active_profile_id
        )

    def _create_capture_target(self) -> _CaptureTarget | None:
        if self.settings.capture_mode != "window":
            self.selected_game_window = None
            self._selected_capture_target = None
            return DisplayCaptureTarget()
        selected = self.selected_game_window
        if selected is not None:
            if self._selected_window_matches_title(self.settings.game_window_title):
                return self.window_capture_target(self.settings.game_window_title)
            self.selected_game_window = None
            self._selected_capture_target = None
        return self.capture_target_factory(self.settings.game_window_title)

    def window_capture_target(self, title: str | None) -> WindowCaptureTarget:
        selected = self.selected_game_window
        if selected is None or not self._selected_window_matches_title(title):
            return WindowCaptureTarget(title)
        if self._selected_capture_target is None:
            target = self.capture_target_factory(title)
            if not isinstance(target, WindowCaptureTarget):
                raise WindowCaptureUnavailableError(
                    "This capture backend cannot bind the selected game window"
                )
            target.bind_window(selected)
            self._selected_capture_target = target
        return self._selected_capture_target

    def _selected_window_matches_title(self, title: str | None) -> bool:
        selected = self.selected_game_window
        if selected is None:
            return False
        expected = (title or "").strip().casefold()
        if selected.title.strip().casefold() == expected:
            return True
        target = self._selected_capture_target
        return (
            target is not None
            and target.selected_window == selected
            and target.window_title.casefold() == expected
        )

    def select_game_window(
        self, window: WindowInfo, *, bind_current: bool = False
    ) -> None:
        self.selected_game_window = window
        self._selected_capture_target = None
        target = self.capture_target
        if (
            bind_current
            and isinstance(target, WindowCaptureTarget)
            and target.window_title.casefold() == window.title.strip().casefold()
        ):
            # A completed setup preview already built the reader with this target.
            target.bind_window(window)
            self._selected_capture_target = target

    def check_reading_window(self, title: str | None, *, retry: bool = False) -> None:
        """Validate the selected window and refresh its owner only on explicit retry."""
        use_runtime_target = (
            self.settings.capture_mode == "window"
            and (self.settings.game_window_title or "").strip().casefold()
            == (title or "").strip().casefold()
        )
        if use_runtime_target and (
            self.is_live_running or self.is_one_shot_read_running
        ):
            if self.capture_target is not None:
                self.capture_target.get_geometry()
            return
        target: _CaptureTarget | None
        if self._selected_window_matches_title(title):
            target = self.window_capture_target(title)
        else:
            target = (
                self.capture_target
                if use_runtime_target
                else self.capture_target_factory(title)
            )
        if isinstance(target, WindowCaptureTarget):
            if retry:
                target.retry_geometry()
            else:
                target.get_geometry()
            if target.selected_window is not None:
                self.selected_game_window = target.selected_window
                self._selected_capture_target = target
        elif target is not None:
            target.get_geometry()
        if use_runtime_target and target is not self.capture_target:
            self._close_capture_source()
            self.capture_target = target

    def _close_capture_source(self) -> None:
        if isinstance(self.capture_target, DisplayCaptureTarget):
            self.capture_target.close()

    def _close_text_layouts(self) -> None:
        with self.caption_discovery_lock:
            if self.caption_discovery is not None:
                self.caption_discovery.close()
                self.caption_discovery = None
            self.caption_discovery_unavailable = False
            self.anecdote_script = None

    def retry_story_detection(self) -> None:
        with self.caption_discovery_lock:
            self.caption_discovery_unavailable = False
            self.anecdote_script = None

    def _prepare_caption_discovery(self, cancellation: Event) -> TextDetectionWorker:
        with self.caption_discovery_lock:
            if cancellation.is_set() or self.shutdown_requested.is_set():
                raise OCRPreviewCancelled("Screen text preparation cancelled")
            if self.caption_discovery is None:
                self.status_handler("Preparing screen text recognition…")
                detector, recognizer = cached_text_detection_models()
                if cancellation.is_set() or self.shutdown_requested.is_set():
                    raise OCRPreviewCancelled("Screen text preparation cancelled")
                self.caption_discovery = TextDetectionWorker(detector, recognizer)
            return self.caption_discovery

    def preview_story_area(
        self,
        image: Image.Image,
        story_region: DialogRegion,
        dialogue_region: DialogRegion,
        cancel_event: Event,
        *,
        target: object | None = None,
        minimum_confidence: float | None = None,
        detect_anecdotes: bool | None = None,
        read_map_content: bool | None = None,
    ) -> OCRResult:
        """Test a frozen image without changing saved permission or reading state."""
        settings = self.settings
        if not story_region.contains(dialogue_region):
            raise ValueError("The scene area must contain the dialogue box")
        minimum = optional_finite_number(
            settings.ocr_minimum_confidence
            if minimum_confidence is None
            else minimum_confidence
        )
        if minimum is None or not 0 <= minimum <= 100:
            raise ValueError("OCR minimum confidence must be between 0 and 100")
        calibration = None
        if target is None or self._preview_matches_capture_target(settings, target):
            # A draft can replace a calibration in an obsolete coordinate space.
            try:
                calibration = self._capture_calibration(
                    settings=settings, target=target, include_scene=False
                )
            except CaptureRegionNeedsCalibration:
                pass
        frame = CapturedDialogFrame(
            dialogue_region.crop(image),
            0,
            ocr_regions=(
                calibration.ocr_regions
                if calibration is not None and calibration.dialogue == dialogue_region
                else None
            ),
            canonical_image=image,
            capture_region=dialogue_region,
        )
        discovery = self._prepare_caption_discovery(cancel_event)
        maps = self._map_text_enabled(
            settings.read_map_content if read_map_content is None else read_map_content
        )
        detection = discovery.detect(
            image,
            allowed_region=story_region,
            covered_region=None if maps else dialogue_region,
            dialogue_region=None if maps else frame.dialogue_text_region,
            detect_anecdotes=(
                settings.detect_anecdotes
                if detect_anecdotes is None
                else detect_anecdotes
            ),
            cancel_event=cancel_event,
        )
        with self.caption_discovery_lock:
            if cancel_event.is_set() or self.shutdown_requested.is_set():
                raise OCRPreviewCancelled("Screen text detection cancelled")
            if self.caption_discovery is discovery:
                self.caption_discovery_unavailable = False
        if maps and (opened := self._map_frame(frame, detection, minimum)):
            return opened.recognized_result or OCRResult(
                "Narrator", "", 0, "layout-pending", 0
            )
        selected = self._select_story_caption(
            frame,
            detection,
            minimum,
            cancel_event,
        )
        if selected.recognized_result is not None:
            if selected.layout_kind == "anecdote":
                return replace(selected.recognized_result, profile="anecdote-ppocr")
            return selected.recognized_result
        return OCRResult(
            "Narrator",
            "",
            0,
            "dialogue-active"
            if detection.dialogue_text_present
            else "layout-pending"
            if selected.layout_kind == "pending"
            else "story-area-empty",
            0,
        )

    def _prepare_live_ocr(self, stop: Event, *, language: str | None = None) -> None:
        """Start the persistent recognizer in parallel with frame acquisition."""
        language = language if language is not None else self.settings.ocr_language
        try:
            with self.ocr_prepare_lock:
                if (
                    stop.is_set()
                    or self.shutdown_requested.is_set()
                    or self.prepared_ocr_language == language
                ):
                    return
                probe_native_ocr(
                    language=language,
                    cancelled=lambda: stop.is_set() or self.shutdown_requested.is_set(),
                )
                self.prepared_ocr_language = language
        except OCRPreviewCancelled:
            return
        except Exception:
            # The first real request owns error reporting and recovery.
            logging.getLogger(__name__).debug("OCR warm-up failed", exc_info=True)

    def _prepare_live_layout(
        self, stop: Event, *, settings: AppSettings | None = None
    ) -> None:
        settings = settings if settings is not None else self.settings
        if not settings.discover_text_layouts or self.caption_discovery_unavailable:
            return
        try:
            if resolve_story_region(settings, self.profile_store) is not None:
                self._prepare_caption_discovery(stop).prepare(cancel_event=stop)
        except OCRPreviewCancelled:
            return
        except Exception:
            # Keep the normal calibrated-area fallback in _select_text_layout.
            logging.getLogger(__name__).debug("Layout warm-up failed", exc_info=True)

    def _capture_live_frame(self) -> object:
        settings, target = self.settings, self.capture_target
        calibration = self._capture_calibration(settings=settings, target=target)
        cancellation = (
            self.live_reader.stop_event
            if isinstance(self.live_reader, LiveDialogReader)
            else self.shutdown_requested
        )
        frame = capture_live_frame(
            get_screenshot_directory(settings),
            target,
            region=calibration.dialogue,
            ocr_regions=calibration.ocr_regions,
            run_id=getattr(self.live_reader, "run_id", None),
            provenance_handler=self._record_capture_provenance,
            layout_session=self.live_dialog_layout,
            layout_context=(settings.active_profile_id, calibration),
        )
        anecdotes = settings.detect_anecdotes
        documents = self._pending_anecdote_documents() if anecdotes else ()
        selected = self._select_text_layout(
            frame,
            calibration=calibration,
            settings=settings,
            cancel_event=cancellation,
            documents=documents,
        )
        if isinstance(selected, CapturedDialogFrame):
            if not anecdotes:
                return self._hold_document(selected) or selected
            if selected.layout_id == "anecdote" and self.anecdote_script is None:
                self.anecdote_script = load_anecdote_script()
            return self._hold_anecdote_action(selected)
        return selected

    def _pending_anecdote_documents(self) -> tuple[ReadingDocument, ...]:
        reader, script = self.live_reader, self.anecdote_script
        if (
            not isinstance(reader, LiveDialogReader)
            or not script
            or not script.documents_after
        ):
            return ()
        with reader.state_lock:
            session = reader.reading_session
            if session is None:
                return ()
            completed = session.completed_anecdote(reader.active_generation)
            if completed is None:
                return ()
            line_id = session.tracker.canonical_line_id
        if line_id:
            return script.documents_after.get(line_id, ())
        # A heading shared by several chapters can still lead to an unambiguous
        # document. Only the title and body on screen can confirm which one.
        with self.story_cursor_lock:
            matching = self.chapter_voice_preloader.matching_snapshot()
        return tuple(
            dict.fromkeys(
                doc
                for row in matching.equivalent_speech_candidates(
                    completed.character, completed.text
                )
                if row.line_id is not None
                for doc in script.documents_after.get(row.line_id, ())
            )
        )

    def _read_document(
        self, document: ReadingDocument, current: Callable[[], bool]
    ) -> None:
        if document.rows:
            for row in document.rows:
                if not current():
                    break
                backend = self.speech_backend
                if isinstance(backend, GeneratedAudioFallbackBackend):
                    route = backend.prepare_route(
                        row.speaker, row.text, line_id=row.line_id
                    )
                    outcome = backend.play_route(route, playback_guard=current)
                    raise_playback_failure(outcome)
                    if not outcome.successful:
                        break
                elif not self._speak_with_live_backend(row.speaker, row.text, current):
                    break
            return
        for paragraph in document.text.splitlines():
            if not current():
                return
            if paragraph.strip() and not self._speak_with_live_backend(
                "Narrator", paragraph.strip(), current
            ):
                return

    def _hold_document(self, frame: CapturedDialogFrame) -> CapturedDialogFrame | None:
        reader = self.live_reader
        if not isinstance(reader, LiveDialogReader):
            return None
        previous = reader.open_document
        if frame.document is not None:
            if previous is not None and frame.document != previous:
                reader.dismiss_document()
            reader.show_document(
                frame.document, partial(self._read_document, frame.document)
            )
            return frame
        if previous is None:
            return None
        if (
            frame.layout_kind != "anecdote"
            and frame.layout_id not in ("anecdote", "map")
            and reader.hold_document()
        ):
            return replace(
                frame,
                layout_id="anecdote" if previous.kind == "letter" else "map",
                layout_kind="pending",
                navigation_allowed=False,
                continue_point=None,
            )
        reader.dismiss_document()
        return None

    def _hold_anecdote_action(self, frame: CapturedDialogFrame) -> CapturedDialogFrame:
        # A modal choice or illustration can cover the entire sheet. While
        # waiting for it, never route its controls as lower dialogue.
        reader = self.live_reader
        if not isinstance(reader, LiveDialogReader):
            return frame
        if held := self._hold_document(frame):
            return held
        if frame.layout_kind == "anecdote":
            return frame
        with reader.state_lock:
            session = reader.reading_session
            if session is None or session.layout_id != "anecdote":
                return frame
            previous = session.tracker.canonical_line_id
            known_action = (
                self.anecdote_script is not None
                and previous in self.anecdote_script.hints
            )
            generation = reader.active_generation
            completed = session.completed_anecdote(generation)
            possible_modal = (
                not previous and frame.layout_id != "anecdote" and completed is not None
            )
            if not known_action and not possible_modal:
                # The next entry stays pending while the game types it. Only
                # suggest an unknown action after the full transition timeout.
                sent = reader.pipeline_metrics.last_auto_advance_dispatched_at
                if (
                    frame.layout_id != "anecdote"
                    or reader.pending_auto_advance_generation != generation
                    or sent is None
                    or monotonic() - sent < reader.auto_advance_terminal_timeout_seconds
                ):
                    return frame
            waiting = (
                completed is not None
                and not reader.paused
                and not reader.current_chunk
                and not reader.speech_futures
                and not reader.deferred_chunks
                and (
                    reader.reading_notice is None
                    or reader.reading_notice[:3]
                    != (reader.run_id, reader.queue_epoch, generation)
                )
            )
        # A repeated heading can lack a canonical ID. A possible action
        # can suppress modal OCR but cannot authorize a click or pick a line.
        if (
            possible_modal
            and not known_action
            and not self._possible_anecdote_action(completed)
        ):
            return frame
        if self._ordinary_story_resumed(frame):
            return frame
        if waiting:
            self._anecdote_notice(reader, generation, "interaction")
        if frame.layout_id == "anecdote":
            return frame
        return self._pending_anecdote_frame(frame)

    def _ordinary_story_resumed(self, frame: CapturedDialogFrame) -> bool:
        # A player can leave a choice without completing it. A blank frame,
        # elapsed time or readable button text alone cannot establish that.
        if frame.layout_kind == "dialogue" and dialog_completion_cue_visible(frame):
            return True
        result = frame.recognized_result
        if (
            frame.layout_kind not in ("dialogue", "caption")
            or result is None
            or not result.is_readable(self.settings.ocr_minimum_confidence)
        ):
            return False
        with self.story_cursor_lock:
            preloader = self.chapter_voice_preloader.matching_snapshot()
        line, _ = preloader.resolve_indexed_complete(
            result.character, result.text, update_context=False
        )
        return bool(
            line and line.line_id and not line.line_id.startswith(ANECDOTE_LINE_PREFIX)
        )

    @staticmethod
    def _pending_anecdote_frame(frame: CapturedDialogFrame) -> CapturedDialogFrame:
        return replace(
            frame,
            layout_id="anecdote",
            layout_kind="pending",
            navigation_allowed=False,
            recognized_result=None,
        )

    def _map_text_enabled(self, enabled: bool | None = None) -> bool:
        return bool(
            (self.settings.read_map_content if enabled is None else enabled)
            and not self._live_sequence_audio_active()
            and self.chapter_voice_preloader.map_text
        )

    def _map_frame(
        self, frame: CapturedDialogFrame, detection: ScreenTextDetection, minimum: float
    ) -> CapturedDialogFrame | None:
        if detection.anecdote or detection.dialogue_text_present:
            return None
        index = self.chapter_voice_preloader.map_text
        pending = replace(
            frame,
            layout_kind="pending",
            layout_id="map",
            navigation_allowed=False,
            continue_point=None,
            recognized_result=None,
        )
        reader = self.live_reader
        current = reader.open_document if isinstance(reader, LiveDialogReader) else None
        match = index.match(
            detection.lines, minimum, current_id=current.id if current else None
        )
        if index.controls_visible(detection.lines, minimum, match):
            return pending
        if match is None:
            return pending if index.dialogue_pending(detection.lines, minimum) else None
        first = match.rows[0]
        if match.kind == "note":
            title = first.text if first.sequence == 0 else "Map note"
        else:
            title = first.speaker
        document = ReadingDocument(
            match.id,
            title,
            "\n".join(row.text for row in match.rows),
            match.kind,
            match.rows,
        )
        return replace(
            pending,
            document=document,
            recognized_result=OCRResult(
                first.speaker,
                document.text,
                min(line.confidence for line in match.lines),
                f"map-{match.kind}",
                1,
                source_text_confirmed=True,
            ),
        )

    def _select_text_layout(
        self,
        frame: CapturedDialogFrame,
        calibration: CaptureCalibration | None = None,
        *,
        settings: AppSettings | None = None,
        cancel_event: Event | None = None,
        story_region: DialogRegion | None = None,
        require_model: bool = False,
        documents: tuple[ReadingDocument, ...] = (),
    ) -> CapturedDialogFrame:
        settings = settings if settings is not None else self.settings
        cancellation = (
            cancel_event if cancel_event is not None else self.shutdown_requested
        )
        if (
            not settings.discover_text_layouts
            or not isinstance(frame, CapturedDialogFrame)
            or frame.canonical_image is None
            or (self.caption_discovery_unavailable and not require_model)
        ):
            return frame
        if calibration is not None:
            story_region = calibration.scene
        elif story_region is None:
            story_region = self._story_region()
        if story_region is None:
            return frame
        with self.caption_discovery_lock:
            if cancellation.is_set() or self.shutdown_requested.is_set():
                raise OCRPreviewCancelled("Screen text preparation cancelled")
            if self.caption_discovery_unavailable and not require_model:
                return frame
            try:
                discovery = self._prepare_caption_discovery(cancellation)
            except ModelDownloadCancelled, OCRPreviewCancelled:
                raise
            except RecognitionFilesUnavailable as error:
                if require_model:
                    raise
                self.caption_discovery_unavailable = True
                self.error_handler(error)
                return frame
            except Exception as error:
                self.caption_discovery_unavailable = True
                self.error_handler(
                    RuntimeError(
                        f"Scene text is unavailable: {error}. "
                        "Reading can continue in the dialogue box."
                    )
                )
                return frame
        started = monotonic()
        # The bottom of an opened sheet can overlap the ordinary dialogue strip.
        maps = self._map_text_enabled(settings.read_map_content)
        full_scene = bool(documents or maps)
        detection = discovery.detect(
            frame.canonical_image,
            allowed_region=story_region,
            covered_region=None if full_scene else frame.capture_region,
            dialogue_region=None if full_scene else frame.dialogue_text_region,
            detect_anecdotes=settings.detect_anecdotes,
            cancel_event=cancellation,
        )
        if cancellation.is_set() or self.shutdown_requested.is_set():
            raise OCRPreviewCancelled("Story caption selection cancelled")
        if documents and not detection.anecdote:
            reader = self.live_reader
            document = visible_document(
                documents,
                detection.lines,
                settings.ocr_minimum_confidence,
                current=reader.open_document
                if isinstance(reader, LiveDialogReader)
                else None,
            )
            if document is not None:
                return replace(
                    frame,
                    layout_kind="pending",
                    layout_id="anecdote",
                    document=document,
                    navigation_allowed=False,
                    layout_detection_ms=(monotonic() - started) * 1000,
                )
        if maps and (
            opened := self._map_frame(frame, detection, settings.ocr_minimum_confidence)
        ):
            return replace(opened, layout_detection_ms=(monotonic() - started) * 1000)
        return replace(
            self._select_story_caption(
                frame,
                detection,
                settings.ocr_minimum_confidence,
                cancellation,
            ),
            layout_detection_ms=(monotonic() - started) * 1000,
        )

    def _shared_heading_pause(
        self, script: AnecdoteScript, completed: SpeechChunk
    ) -> tuple[str, str] | None:
        # A shared heading alone doesn't identify a chapter. Once the dots
        # are visible, rule out only alternatives known to start with a word.
        with self.story_cursor_lock:
            matching = self.chapter_voice_preloader.matching_snapshot()
        candidates = matching.equivalent_speech_candidates(
            completed.character, completed.text
        )
        remaining = [
            row.line_id
            for row in candidates
            if row.line_id not in script.word_after_heading
        ]
        if len(candidates) > 1 and len(remaining) == 1:
            return script.ellipsis_after.get(remaining[0] or "")
        return None

    def _silent_anecdote_reply(self, detection: ScreenTextDetection) -> str | None:
        # The speech index omits punctuation-only replies. A prefix like
        # "..." is not proof of completion without the preceding plot entry.
        reader = self.live_reader
        script = self.anecdote_script
        if (
            script is None
            or not isinstance(reader, LiveDialogReader)
            or self.settings.live_sequence_mode != "off"
        ):
            return None
        if detection.anecdote == "confirmation" and len(detection.lines) == 1:
            events = script.confirmation_after
            key = " ".join(detection.lines[0].text.split())
        elif detection.anecdote == "ellipsis" and detection.lines:
            events = script.ellipsis_after
            key = symbol_text_key(detection.lines[0].text)
        elif detection.anecdote == "dialogue" and len(detection.lines) == 2:
            text = detection.lines[-1].text
            if not is_symbol_only_text(text):
                return None
            events = script.silent_after
            key = symbol_text_key(text)
        else:
            return None
        with reader.state_lock:
            session = reader.reading_session
            if session is None:
                return None
            generation = reader.active_generation
            completed = session.completed_anecdote(generation, include_silent=True)
        if completed is None:
            return None
        expected = events.get(completed.line_id or "")
        if completed.line_id is None and detection.anecdote == "ellipsis":
            expected = self._shared_heading_pause(script, completed)
        if expected is None or expected[1] != key:
            return None
        predecessor = None
        if detection.anecdote == "ellipsis":
            for line in detection.lines[1:]:
                predecessor = expected[0]
                expected = events.get(predecessor)
                if expected is None or expected[1] != symbol_text_key(line.text):
                    return None
        with reader.state_lock:
            if (
                reader.reading_session is not session
                or reader.active_generation != generation
                or session.completed_anecdote(generation, include_silent=True)
                is not completed
            ):
                return None
            # A second pause needs both rows on screen and the first pause
            # already tracked. A repeated or partially cropped frame cannot
            # start the chain over or skip an unobserved event.
            current = session.tracker.silent_event_id
            if current == expected[0]:
                return current
            if current != predecessor:
                return None
            if (
                predecessor is not None
                or completed.line_id == session.tracker.canonical_line_id
            ):
                return expected[0]
        return None

    def _select_story_caption(
        self,
        frame: CapturedDialogFrame,
        detection: ScreenTextDetection,
        minimum_confidence: float,
        cancellation: Event,
    ) -> CapturedDialogFrame:
        if cancellation.is_set() or self.shutdown_requested.is_set():
            raise OCRPreviewCancelled("Story caption selection cancelled")
        if detection.dialogue_text_present:
            return frame
        silent_id = self._silent_anecdote_reply(detection)
        if silent_id is not None or detection.anecdote in ("confirmation", "ellipsis"):
            return select_caption(
                frame, detection, minimum_confidence, silent_event_id=silent_id
            )
        with self.story_cursor_lock:
            owner = self._story_matching_owner_locked()
            preloader = self._story_matching_snapshot_locked()
            corrections = self.correction_dictionary
        fully_observed_line_id = self._fully_observed_line_id()

        def match(speaker: str, text: str) -> StoryObservationMatch:
            if cancellation.is_set() or self.shutdown_requested.is_set():
                raise StoryMatchingCancelled
            speaker, _ = corrections.correct_text(speaker)
            corrected, _ = corrections.correct_text(text)
            matched = preloader.resolve_observation_among(
                speaker,
                corrected,
                update_context=False,
                recover_crop_noise=True,
                fully_observed_line_id=fully_observed_line_id,
            )
            if matched.line is not None and matched.line.chapter.startswith("map:"):
                # A fragment must pass the map matcher, including when the
                # setting is disabled or the game is still typing a reply.
                return StoryObservationMatch(None, "expected-no-match")
            if not matched.complete and preloader.equivalent_speech_candidates(
                speaker or "Narrator", corrected
            ):
                return StoryObservationMatch(
                    None, "expected-equivalent-speech", complete=True
                )
            return matched

        try:
            selected = select_caption(
                frame,
                detection,
                minimum_confidence,
                story_matcher=match if preloader.has_dialogue else None,
            )
        except StoryMatchingCancelled:
            raise OCRPreviewCancelled("Story caption selection cancelled") from None
        with self.story_cursor_lock:
            if (
                cancellation.is_set()
                or self.shutdown_requested.is_set()
                or self._story_matching_owner_locked() != owner
            ):
                raise OCRPreviewCancelled("Story caption selection cancelled")
        return selected

    def _record_capture_provenance(self, provenance: object) -> None:
        from vntts.capture.provenance import CaptureProvenance

        if not isinstance(provenance, CaptureProvenance):
            return
        reader = self.live_reader
        health = (
            reader.worker_health_snapshot()
            if isinstance(reader, LiveDialogReader)
            else {}
        )
        details = {
            key: value
            for key, value in provenance.as_dict().items()
            if key not in {"requested_window_title", "window_title", "session_id"}
        }
        details["capture_session_id"] = provenance.session_id
        details.update(health)
        self.pipeline_event_handler(
            "capture",
            max(1, reader.active_generation if reader else 1),
            provenance.completed_monotonic,
            **details,
        )

    def _story_region(self) -> DialogRegion | None:
        return resolve_story_region(self.settings, self.profile_store)

    def _capture_calibration(
        self,
        *,
        settings: AppSettings | None = None,
        target: object | None = None,
        include_scene: bool | None = None,
    ) -> CaptureCalibration:
        settings = self.settings if settings is None else settings
        binding = settings.capture_mode, settings.game_window_title
        actual = self._capture_target_binding(target)
        if actual is not None and capture_target_identity(
            *actual
        ) != capture_target_identity(*binding):
            binding = actual
        return resolve_capture_calibration(
            settings,
            self.profile_store,
            include_scene=include_scene,
            target_binding=binding,
        )

    @staticmethod
    def _capture_target_binding(target: object) -> tuple[str, str | None] | None:
        if isinstance(target, WindowCaptureTarget):
            return "window", target.window_title
        if isinstance(target, DisplayCaptureTarget):
            return "screen", None
        return None

    def _preview_matches_capture_target(
        self, settings: AppSettings, target: object
    ) -> bool:
        binding = self._capture_target_binding(target)
        if binding is None or capture_target_identity(
            *binding
        ) != capture_target_identity(settings.capture_mode, settings.game_window_title):
            return False
        current = self.capture_target
        if not isinstance(target, WindowCaptureTarget) or target is current:
            return True
        saved = self.selected_game_window
        if isinstance(current, WindowCaptureTarget):
            saved = current.selected_window or current.last_window or saved
        draft = target.selected_window or target.last_window
        return (
            saved is not None and draft is not None and saved.identity == draft.identity
        )

    def _live_frame_evidence_context(self) -> tuple[str, str | None] | None:
        reader = self.live_reader
        if not isinstance(reader, LiveDialogReader):
            return None
        return reader.run_id, self._stable_live_frame_owner()

    def _bind_live_frame_evidence(
        self,
        frame: object,
        fingerprint: object,
        _route_kind: str,
        _character: str | None,
        _text: str,
    ) -> None:
        with self.story_cursor_lock:
            reader = self.live_reader
            context = self._live_frame_evidence_context()
            if isinstance(reader, LiveDialogReader) and context is not None:
                with reader.state_lock:
                    if (
                        reader.routed_frame is frame
                        and reader.routed_frame_fingerprint == fingerprint
                        and reader.run_id == context[0]
                        and not reader.observation_uncertain
                        and isinstance(reader.frame_equivalent, DialogFrameEquivalence)
                    ):
                        # Fresh route admission can establish a new story owner.
                        reader.frame_equivalent.bind_route(frame, context)

    def _recognize_live_frame(
        self, frame: object
    ) -> tuple[str, str] | RecognizedDialog:
        voice_router = self.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        self._refresh_prepared_audio()
        with self.story_cursor_lock:
            lease = self._story_observation_lease_locked()
        try:
            image = getattr(frame, "image", None)
            provenance = getattr(image, "info", {}).get("capture_provenance")
            identity = (
                {key: provenance.get(key) for key in ("run_id", "capture_id")}
                if isinstance(provenance, dict)
                else {}
            )
            if not identity:
                frame_provenance = getattr(frame, "provenance", None)
                if frame_provenance is not None:
                    identity = {
                        key: getattr(frame_provenance, key, None)
                        for key in ("run_id", "capture_id")
                    }
        except Exception:
            identity = {}

        raw_result: OCRResult | None = None
        resolution: _StoryOCRResolution | None = None
        reader = self.live_reader
        comparison = (
            reader.frame_equivalent if isinstance(reader, LiveDialogReader) else None
        )
        evidence_context = self._live_frame_evidence_context()

        def observe_raw_result(result: OCRResult) -> None:
            nonlocal raw_result
            raw_result = result

        def resolve_result(result: OCRResult) -> OCRResult:
            nonlocal resolution
            started = monotonic()
            outcome = "success"
            error_type: str | None = None
            try:
                if isinstance(frame, CapturedDialogFrame) and frame.silent_event_id:
                    resolution = _StoryOCRResolution(result, "expected-silent-event")
                    return result
                resolution = self._resolve_story_ocr_result(
                    result,
                    lease=lease,
                    allow_prefix_speaker=True,
                    frame=frame if isinstance(frame, CapturedDialogFrame) else None,
                )
                return resolution.ocr_result
            except BaseException as error:
                outcome = "error"
                error_type = type(error).__name__
                raise
            finally:
                try:
                    retain_ocr_resolution(
                        frame,
                        raw_result or result,
                        match_result=resolution.match_result
                        if resolution
                        else "resolver-error",
                        line=resolution.line if resolution else None,
                        **identity,
                    )
                    record_diagnostic_event(
                        "ocr",
                        "story-result-resolution",
                        **identity,
                        outcome=outcome,
                        error_type=error_type,
                        resolver_ms=round((monotonic() - started) * 1000, 3),
                    )
                except Exception:
                    pass

        character, text = recognize_live_frame(
            frame,
            voice_router.registry,
            self.settings.ocr_minimum_confidence,
            self._reject_uncertain_live_frame,
            self.uncertain_frame_recorder,
            self._publish_diagnostic,
            self._resolve_voice_label,
            self.settings.ocr_language,
            self.correction_dictionary,
            ellipsis_speaker_resolver=self.chapter_voice_preloader,
            result_resolver=resolve_result,
            raw_result_observer=observe_raw_result,
        )
        character = self._canonical_observed_character(character, text, lease=lease)
        with self.story_cursor_lock:
            if self._story_observation_lease_locked(lease).stale:
                return character, text
        if (
            isinstance(comparison, DialogFrameEquivalence)
            and evidence_context is not None
        ):
            comparison.record_admitted(frame, character, text, evidence_context)
        if resolution is None:
            return character, text
        canonical_line = resolution.line
        if (
            canonical_line is not None
            and canonical_line.line_id is not None
            and canonical_line.text_sha256 is not None
            and (character, text) == (canonical_line.speaker, canonical_line.text)
        ):
            replacement = bool(
                isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
                and self.speech_backend.reserve_generated_line_for_early_playback(
                    canonical_line
                )
            )
            return RecognizedDialog(
                character,
                text,
                canonical_line.line_id,
                exact_match=resolution.match_result in EXACT_STORY_MATCHES,
                allow_unheard_replacement=replacement,
                observed_text=resolution.rechecked_text
                or (raw_result.text if raw_result is not None else text),
            )
        equivalent_speech = resolution.equivalent_speech
        if equivalent_speech is not None:
            return RecognizedDialog(
                equivalent_speech.speaker,
                equivalent_speech.text,
                None,
                exact_match=True,
                allow_unheard_replacement=False,
                observed_text=raw_result.text if raw_result is not None else text,
            )
        return character, text

    @staticmethod
    def _reject_uncertain_live_frame(
        result: OCRResult, minimum_confidence: float
    ) -> None:
        raise OCRUncertainError(result, minimum_confidence)

    def _admit_live_ocr_uncertainty(
        self, error: OCRUncertainError, is_current: Callable[[], bool]
    ) -> None:
        self._ocr_uncertain(
            error.result,
            error.minimum_confidence,
            observation_is_current=is_current,
        )

    def _fully_observed_line_id(self) -> str | None:
        reader = self.live_reader
        observed = (
            reader.fully_observed_dialog()
            if isinstance(reader, LiveDialogReader)
            else None
        )
        line = (
            self.chapter_voice_preloader.line_for_id(observed.line_id)
            if observed is not None and observed.line_id is not None
            else None
        )
        current = self.chapter_voice_preloader.current_match
        return (
            line.line_id
            if line is not None
            and observed is not None
            and (line.speaker, line.text) == (observed.character, observed.text)
            and current is not None
            and (line.chapter, line.sequence, line.story_order)
            == (current.chapter, current.sequence, current.story_order)
            else None
        )

    def _resolve_story_ocr_text(
        self, result: OCRResult, *, lease: _StoryObservationLease | None = None
    ) -> OCRResult:
        return self._resolve_story_ocr_result(result, lease=lease).ocr_result

    @staticmethod
    def _story_ocr_anchor(
        reader: LiveDialogReader,
        preloader: ChapterVoicePreloader,
        *,
        allow_advance_origin: bool,
    ) -> tuple[ChapterDialogue | None, bool, bool]:
        """Return the accepted line, its key dispatch and use of the prior generation."""
        using_origin = False
        with reader.state_lock:
            chunk = reader.current_canonical_chunk()
            if chunk is None and allow_advance_origin:
                chunk = reader.current_canonical_chunk(confirmed_advance_origin=True)
                using_origin = chunk is not None
            if chunk is None or not chunk.line_id:
                return None, False, False
            dispatched = (
                reader.last_auto_advance_dispatched_generation == chunk.generation
            )
        line = preloader.line_for_id(chunk.line_id)
        if line is None or (chunk.character, chunk.text) != (line.speaker, line.text):
            return None, False, False
        return line, dispatched, using_origin

    def _resolve_story_ocr_result(
        self,
        result: OCRResult,
        *,
        lease: _StoryObservationLease | None = None,
        allow_prefix_speaker: bool = False,
        frame: CapturedDialogFrame | None = None,
    ) -> _StoryOCRResolution:
        confidence = (
            result.confidence
            if result.dialogue_confidence is None
            else result.dialogue_confidence
        )
        if not result.text.strip() and (frame is None or frame.ocr_regions is None):
            return _StoryOCRResolution(result, "empty")
        confident = confidence >= self.settings.ocr_minimum_confidence
        speaker_confidence = (
            result.confidence
            if result.speaker_confidence is None
            else result.speaker_confidence
        )
        speaker = (
            result.character
            if (confident or result.speaker_confidence is not None)
            and speaker_confidence >= self.settings.ocr_minimum_confidence
            and not is_narrator(result.character)
            and not result.speaker_note
            else ""
        )
        if lease is None:
            self._refresh_prepared_audio()
        with self.story_cursor_lock:
            lease = self._story_observation_lease_locked(lease)
            if lease.stale:
                return _StoryOCRResolution(result, "stale-observation")
            owner_preloader = self.chapter_voice_preloader
            preloader = owner_preloader
            # Unlike "22?", "222" can be a real name. Only repair it when
            # the active story has an unknown speaker and no such numeric NPC.
            if (
                "".join(result.character.split()) == "222"
                and "222" not in preloader.speaker_names
                and preloader.current_match is not None
                and any(
                    is_unattributed_speaker(row.speaker)
                    for row in preloader.chapter_rows(preloader.current_match.chapter)
                )
            ):
                result = replace(result, character="???")
                if speaker:
                    speaker = result.character
            settings = self.settings
            automatic_prepared_reading = self.automatic_prepared_reading
            plan, cursor = self.live_sequence_plan, self.story_cursor
            bounded = (
                plan is not None
                and self.settings.live_sequence_mode != "off"
                and cursor is not None
                and cursor.current_event is not None
                and cursor.state
                not in {
                    StoryCursorState.UNSYNCHRONIZED,
                    StoryCursorState.ANCHORING,
                    StoryCursorState.DESYNCHRONIZED,
                }
            )
            confirmation_line_id = None
            confirmation_candidate_ids: tuple[str, ...] = ()
            event_owner = None
            event_transition_dispatched = False
            using_advance_origin = False
            # A confident OCR result can still misspell a short audio-event label.
            if not bounded and (
                not confident
                or (
                    automatic_prepared_reading
                    and (
                        result.confidence < settings.ocr_minimum_confidence
                        or "*" in result.text
                    )
                )
            ):
                reader = self.live_reader
                current_line = None
                if isinstance(reader, LiveDialogReader) and (
                    plan is None or settings.live_sequence_mode == "off"
                ):
                    current_line, event_transition_dispatched, using_advance_origin = (
                        self._story_ocr_anchor(
                            reader,
                            preloader,
                            allow_advance_origin=automatic_prepared_reading,
                        )
                    )
                if current_line is None:
                    if not confident:
                        return _StoryOCRResolution(result, "ocr-uncertain")
                else:
                    if automatic_prepared_reading:
                        event_owner = current_line
                    if not confident and not using_advance_origin:
                        confirmation_line_id = current_line.line_id
                        if (
                            automatic_prepared_reading
                            and speaker
                            and (speaker, result.text)
                            != (current_line.speaker, current_line.text)
                        ):
                            confirmation_candidate_ids = tuple(
                                row.line_id
                                for row in preloader.chapter_rows(current_line.chapter)
                                if row.line_id
                            )
            line_ids: tuple[str, ...] | None
            backend = self.speech_backend
            transition = self._reading_transition_locked(speaker, result.text)
            if transition.kind is TransitionKind.AMBIGUOUS:
                return _StoryOCRResolution(result, "ambiguous-transition")
            sequence_line = None
            if bounded:
                if transition.kind is TransitionKind.CURRENT:
                    assert transition.current is not None
                    confirmation_line_id = transition.current.line_id
                elif not confident or "*" in result.text:
                    sequence_line = (
                        transition.expected or self._dispatched_sequence_line_locked()
                        if cursor is not None
                        and cursor.state == StoryCursorState.WAITING_TRANSITION
                        else transition.current
                    )
            chapter_line_ids = self._chapter_sequence_line_ids_locked()
            fully_observed_line_id = self._fully_observed_line_id()
            if plan is not None and settings.live_sequence_mode != "off":
                events = (
                    (cursor.current_event, *cursor.bounded_visible_successors())
                    if cursor is not None
                    and cursor.current_event is not None
                    and cursor.state
                    not in {StoryCursorState.UNSYNCHRONIZED, StoryCursorState.ANCHORING}
                    else tuple(plan.events.values())
                )
                line_ids = tuple(
                    event.line_id
                    for event in events
                    if event is not None
                    and event.is_speech
                    and event.line_id is not None
                )
            else:
                line_ids = (
                    None
                    if preloader.current_match is None
                    else tuple(
                        row.line_id
                        for row in preloader.chapter_rows(
                            preloader.current_match.chapter
                        )
                        if row.line_id
                    )
                )
            preloader = self._story_matching_snapshot_locked()
            owner = self._story_matching_owner_locked()
            lease.owner = owner
        equivalent_speech = None
        prepared_line_match = None
        rechecked_text = None
        try:
            if confirmation_candidate_ids:
                candidate, candidate_match = self._resolve_complete_exact_line(
                    preloader,
                    speaker,
                    result.text,
                    confirmation_candidate_ids,
                    fully_observed_line_id=fully_observed_line_id,
                )
                if (
                    candidate is not None
                    and candidate_match == "expected-exact"
                    and isinstance(backend, GeneratedAudioFallbackBackend)
                    and backend.library is not None
                    and backend.speed == 1.0
                    and candidate.line_id
                    and candidate.text_sha256
                    and backend.library.has_entry(
                        candidate.line_id, candidate.text_sha256
                    )
                ):
                    confirmation_line_id = candidate.line_id
            if (
                sequence_line is not None
                and isinstance(backend, GeneratedAudioFallbackBackend)
                and backend.library is not None
            ):
                prepared_line_match = self._resolve_prepared_line_confirmation(
                    preloader,
                    None,
                    speaker,
                    result.text,
                    backend,
                    fully_observed_line_id=fully_observed_line_id,
                    sequence_line=sequence_line,
                )
            elif (
                event_owner is not None
                and confirmation_line_id in (None, event_owner.line_id)
                and isinstance(backend, GeneratedAudioFallbackBackend)
                and backend.library is not None
            ):
                confirm = partial(
                    self._resolve_prepared_line_confirmation,
                    preloader,
                    event_owner,
                    speaker,
                    backend=backend,
                    transition_dispatched=event_transition_dispatched,
                    fully_observed_line_id=fully_observed_line_id,
                    include_current=not using_advance_origin,
                )
                prepared_line_match = confirm(result.text)
                if (
                    prepared_line_match is None
                    and not result.is_readable(settings.ocr_minimum_confidence)
                    and (
                        fully_observed_line_id == event_owner.line_id
                        or event_transition_dispatched
                    )
                    and frame is not None
                    and frame.ocr_regions is not None
                    and settings.ocr_language.casefold() in {"en", "eng"}
                    and not preloader.store.exact_rows(result.text)
                ):
                    # A moving overlay can break OCR even after the line finished typing.
                    # The second reading can only confirm the same bounded candidates.
                    band = recognize_dialogue_band(
                        frame.ocr_regions.dialogue.crop(frame.image)
                    )
                    if band and band[1] >= settings.ocr_minimum_confidence:
                        prepared_line_match = confirm(band[0])
                        if prepared_line_match is not None:
                            rechecked_text = band[0]
                            result = replace(
                                result,
                                profile="ppocrv5-band",
                                attempts=result.attempts + 1,
                                dialogue_confidence=band[1],
                            )
            if not result.text.strip() and prepared_line_match is None:
                return _StoryOCRResolution(result, "empty")
            if using_advance_origin and prepared_line_match is None and not confident:
                return _StoryOCRResolution(result, "ocr-uncertain")
            if confirmation_line_id is not None:
                line_ids = (confirmation_line_id,)
            if (
                transition.kind is TransitionKind.SUCCESSOR_PREFIX
                and prepared_line_match is None
            ):
                return _StoryOCRResolution(result, "owned-prefix")
            line: ChapterDialogue | None
            if prepared_line_match is not None:
                line, match = prepared_line_match
            else:
                line, match = preloader.resolve_complete_among(
                    speaker,
                    result.text,
                    line_ids,
                    update_context=False,
                    prefer_synthesis=(
                        (plan is None or settings.live_sequence_mode == "off")
                        and preloader.current_match is None
                        and confirmation_line_id is None
                    ),
                    fully_observed_line_id=fully_observed_line_id,
                )
            if (
                line is None
                and (
                    match in {"expected-no-match", "no-expected-candidates"}
                    or (
                        match == "expected-incomplete"
                        and bool(speaker)
                        and preloader.has_exact_observation(speaker, result.text)
                    )
                )
                and confident
                and automatic_prepared_reading
                and plan is None
                and preloader.current_match is not None
            ):
                line, match = preloader.resolve_indexed_complete(
                    speaker,
                    result.text,
                    update_context=False,
                    prefer_synthesis=True,
                    fully_observed_line_id=fully_observed_line_id,
                )
            if (
                not confident
                and prepared_line_match is None
                and (
                    match not in {"expected-exact", "expected-text-only"}
                    or (
                        confirmation_line_id is not None
                        and speaker
                        and match != "expected-exact"
                    )
                )
            ):
                line = None
                match = "ocr-uncertain"
            if line is None and confident and chapter_line_ids:
                chapter_line, chapter_match = self._resolve_complete_exact_line(
                    preloader,
                    speaker,
                    result.text,
                    chapter_line_ids,
                    fully_observed_line_id=fully_observed_line_id,
                )
                if chapter_line is not None:
                    line, match = chapter_line, chapter_match
            if (
                line is None
                and confident
                and automatic_prepared_reading
                and (plan is None or settings.live_sequence_mode == "off")
            ):
                if (
                    allow_prefix_speaker
                    and match == "expected-incomplete"
                    and not speaker
                    and not result.is_readable(settings.ocr_minimum_confidence)
                    and isinstance(backend, GeneratedAudioFallbackBackend)
                ):
                    successor = preloader.resolve_successor_prefix(result.text)
                    if (
                        successor is not None
                        and backend.reserve_generated_line_for_early_playback(successor)
                    ):
                        # Recover only the name. The tracker still needs a stable
                        # prefix and navigation still requires visual completion.
                        result = replace(
                            result,
                            character=successor.speaker,
                            confidence=confidence,
                            speaker_note="Speaker from the next prepared story line",
                        )
                        match = "expected-prefix-speaker"
                equivalent_speech = next(
                    iter(
                        preloader.equivalent_speech_candidates(
                            result.character, result.text
                        )
                    ),
                    None,
                )
            if (
                match == "expected-no-match"
                and equivalent_speech is None
                and line_ids is not None
                and frame is not None
            ):
                retry = self._recheck_dialogue(
                    frame,
                    result,
                    speaker,
                    preloader,
                    line_ids,
                    fully_observed_line_id,
                    settings,
                    allow_successor=(
                        automatic_prepared_reading
                        and (plan is None or settings.live_sequence_mode == "off")
                        and isinstance(backend, GeneratedAudioFallbackBackend)
                        and backend.library is not None
                    ),
                )
                if retry is not None:
                    line, match, result = retry
                    rechecked_text = result.text
                    confidence = result.confidence
        except StoryMatchingCancelled:
            lease.stale = True
            return _StoryOCRResolution(result, "stale-observation")
        with self.story_cursor_lock:
            if self._story_matching_owner_locked() != owner:
                lease.stale = True
                return _StoryOCRResolution(result, "stale-observation")
            owner_preloader.last_resolution_diagnostics = (
                preloader.last_resolution_diagnostics
            )
            if line is not None and automatic_prepared_reading:
                owner_preloader.select_line_id(line.line_id)
            lease.owner = self._story_matching_owner_locked()
        if line is not None:
            self._request_original_speech(line)
            result = replace(
                result,
                character=line.speaker,
                text=line.text,
                confidence=(
                    result.confidence if prepared_line_match is not None else confidence
                ),
                source_text_confirmed=not confident or prepared_line_match is not None,
                speaker_note=(
                    f"Speaker from the prepared story; OCR name ignored: {result.character}"
                ),
            )
        return _StoryOCRResolution(
            result, match, line, equivalent_speech, rechecked_text
        )

    @staticmethod
    def _unique_successor(
        rows: Sequence[ChapterDialogue], current: ChapterDialogue
    ) -> ChapterDialogue | None:
        position = _story_position(current)
        following = (row for row in rows if _story_position(row) > position)
        first = next(following, None)
        if first is None:
            return None
        second = next(following, None)
        if second is not None and _story_position(second) == _story_position(first):
            return None
        return first

    def _recheck_dialogue(
        self,
        frame: CapturedDialogFrame,
        result: OCRResult,
        speaker: str,
        preloader: ChapterVoicePreloader,
        line_ids: tuple[str, ...],
        current_id: str | None,
        settings: AppSettings,
        *,
        allow_successor: bool,
    ) -> tuple[ChapterDialogue, str, OCRResult] | None:
        # Upscaling can turn moving highlights into confident extra words.
        reader = self.live_reader
        if frame.ocr_regions is None or not isinstance(reader, LiveDialogReader):
            return None
        target = None
        if current_id and reader.can_recheck_dialogue(current_id, result.text):
            target = preloader.line_for_id(current_id)
        elif allow_successor and speaker:
            # A noisy first read can otherwise reach live TTS before we learn
            # the line ID. A dispatched key owns only its immediate successor,
            # including the first visual generation after the transition.
            if reader.auto_advance is None or not reader.layout_navigation_allowed():
                return None
            previous, dispatched, _ = self._story_ocr_anchor(
                reader, preloader, allow_advance_origin=True
            )
            if previous is None or not dispatched:
                return None
            target = self._unique_successor(
                preloader.chapter_rows(previous.chapter), previous
            )
            if target is None or target.line_id not in line_ids:
                return None
            key = preloader.matching_shape(target).key
            if not key or f" {key} " not in f" {prepare_text(result.text).key} ":
                return None
        if target is None or (
            speaker
            and _normalize_story_text(speaker) != _normalize_story_text(target.speaker)
        ):
            return None
        text, score = recognize_native_dialogue(
            frame.ocr_regions.dialogue.crop(frame.image), settings.ocr_language
        )
        if score < settings.ocr_minimum_confidence:
            return None
        corrected, changes = self.correction_dictionary.correct_text(text)
        # Require a fresh complete match against all candidates. Prior completion
        # must not turn a prefix into permission to advance.
        candidate, method = preloader.resolve_complete_among(
            speaker, corrected, line_ids, update_context=False
        )
        if candidate != target:
            return None
        return (
            target,
            method,
            replace(
                result,
                text=text,
                profile="native-grayscale",
                attempts=result.attempts + 1,
                confidence=score,
                dialogue_confidence=score,
                corrections=changes,
            ),
        )

    def _resolve_prepared_line_confirmation(
        self,
        preloader: ChapterVoicePreloader,
        current: ChapterDialogue | None,
        speaker: str,
        text: str,
        backend: GeneratedAudioFallbackBackend,
        *,
        fully_observed_line_id: str | None,
        transition_dispatched: bool = False,
        include_current: bool = True,
        sequence_line: ChapterDialogue | None = None,
    ) -> tuple[ChapterDialogue, str] | None:
        library = backend.library
        assert library is not None
        anchor = sequence_line or current
        assert anchor is not None
        rows = preloader.chapter_rows(anchor.chapter)
        expected = [current] if include_current and current is not None else []
        successor = sequence_line
        if transition_dispatched and current is not None:
            successor = self._unique_successor(rows, current)
        speaker_key = _normalize_story_text(speaker)
        if sequence_line is not None and (
            speaker and _normalize_story_text(sequence_line.speaker) != speaker_key
        ):
            return None
        if successor is not None:
            expected.append(successor)
        if (
            include_current
            and current is not None
            and not transition_dispatched
            and fully_observed_line_id is not None
            and current.line_id == fully_observed_line_id
            and text == current.text
            and is_unattributed_speaker(current.speaker)
            and (not speaker_key or speaker_key not in preloader.speaker_names)
        ):
            # The same fully seen cue can also prefix its successor. A new
            # misreading of the nameplate must not restart the advance timer.
            return current, "expected-text-only"
        events = {
            row: plan
            for row in expected
            if row.line_id
            and row.text_sha256
            and (not speaker or _normalize_story_text(row.speaker) == speaker_key)
            and (plan := plan_inline_audio_events(row.text)).requires_composition
        }
        # A dispatched next line can establish authority; fresh full observation
        # keeps that authority while its accepted occurrence remains current.
        speech = tuple(
            row
            for row in expected
            if row not in events
            and (
                row == successor
                or (
                    fully_observed_line_id is not None
                    and row.line_id == fully_observed_line_id
                )
            )
            and (not speaker or _normalize_story_text(row.speaker) == speaker_key)
        )
        if not events and not speech:
            return None
        context = preloader.current_match
        try:
            # Anchor comparisons to the active line while the next line settles.
            if current is not None:
                preloader.select_line_id(current.line_id)
            candidate, match = self._resolve_complete_exact_line(
                preloader,
                speaker,
                text,
                tuple(row.line_id for row in rows if row.line_id),
                fully_observed_line_id=fully_observed_line_id,
            )
        finally:
            preloader.current_match = context
        if candidate is None and match != "expected-ambiguous":
            observed = prepare_text(text)
            edit_candidates = tuple(events)
            if match != "expected-incomplete":
                edit_candidates += speech
            for expected_line in edit_candidates:
                canonical = preloader.matching_shape(expected_line)
                # Keep a majority of very short lines, even with a two-edit cap.
                limit = max(0, min(2, (canonical.alphanumeric_length - 1) // 2))
                evidence = compare_text(observed, canonical, limit=limit)
                if not evidence.complete:
                    continue
                for row in rows:
                    if row == expected_line:
                        continue
                    competing = compare_text(
                        observed,
                        preloader.matching_shape(row),
                        limit=evidence.distance + 1,
                    )
                    if competing.distance <= evidence.distance + 1:
                        break
                    # A standalone cue can also start the next, longer spoken line.
                    if (
                        expected_line not in events
                        and competing.prefix_distance is not None
                        and competing.prefix_distance <= evidence.distance
                        and competing.prefix_ends_at_boundary
                    ):
                        break
                else:
                    candidate = expected_line
                    match = "expected-complete-edit-distance"
                    break
        if sequence_line is not None and candidate != sequence_line:
            return None
        if candidate is not None and candidate in speech:
            return candidate, match
        if candidate is None or candidate not in events:
            return None
        assert candidate.line_id is not None and candidate.text_sha256 is not None
        event = events[candidate]
        if (
            not event.spoken_text
            and library.has_rendered_audio_events(
                candidate.line_id, candidate.text_sha256
            )
            is not True
        ):
            return (
                (candidate, match)
                if library.find_audio_event_omission(
                    candidate.line_id, candidate.text_sha256
                )
                is not None
                else None
            )
        if (
            backend.audio_source_policy == "prefer-generated"
            and backend.speed == 1.0
            and (
                backend.voice_override is None
                or not backend.voice_override(candidate.speaker)
            )
            and library.has_entry(candidate.line_id, candidate.text_sha256)
        ):
            return candidate, match
        return None

    def _preview_voice(
        self, character: str, text: str
    ) -> tuple[str, str] | Literal[False]:
        try:
            completed = self._speak_with_live_backend(character, text)
        finally:
            self._refresh_diagnostic_metrics()
        return (character, text) if completed else False

    def _preview_voice_choice(self, choice: VoiceChoice, text: str) -> tuple[str, str]:
        voice_router = self.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        registry = voice_router.registry
        preview_character = "VNTTS voice preview"
        preview_key = normalize_character_name(preview_character)
        had_assignment = preview_key in registry.assignments
        previous = registry.assignments.get(preview_key)
        registry.set_assignment(preview_character, choice.id)
        self._clear_voice_runtime_cache()
        try:
            self._speak_with_live_backend(preview_character, text)
        finally:
            if had_assignment:
                registry.assignments[preview_key] = previous
            else:
                registry.assignments.pop(preview_key, None)
            self._clear_voice_runtime_cache()
            self._refresh_diagnostic_metrics()
        return choice.label, text

    def _speak_with_live_backend(
        self,
        character: str,
        text: str,
        playback_guard: Callable[[], bool] | None = None,
    ) -> bool:
        live_backend: object = self.speech_backend
        if isinstance(live_backend, GeneratedAudioFallbackBackend):
            live_backend = live_backend.live_backend
        live_backend = live_backend or self.voice_router
        if not _is_typed_playback_backend(live_backend):
            raise TypeError("Live backend does not implement typed playback")
        return play_typed_text(live_backend, character, text, playback_guard)

    def _apply_narrator_voice(self, voice: CharacterVoice | None) -> None:
        voice_router = self.voice_router
        if voice_router is None:
            return
        set_narrator_voice = getattr(voice_router, "set_narrator_voice", None)
        if callable(set_narrator_voice):
            set_narrator_voice(voice, self.settings.tts_speaker_wav)
        else:
            setattr(voice_router, "narrator_voice", voice)

    def _clear_voice_runtime_cache(self) -> None:
        clear_runtime_cache = getattr(self.voice_router, "clear_runtime_cache", None)
        if callable(clear_runtime_cache):
            clear_runtime_cache()
            return
        cache = getattr(self.voice_router, "audio_cache", None)
        clear = getattr(cache, "clear", None)
        if callable(clear):
            clear()

    def _warmup_progress(self, current: int, total: int, character: str) -> None:
        self.status_handler(f"Warming voice {current}/{total}: {character}")

    def _create_uncertain_frame_recorder(self) -> UncertainFrameRecorder | None:
        if not self.settings.retain_uncertain_frames:
            return None
        return UncertainFrameRecorder(self.settings.ocr_diagnostics_directory)

    def _finish_observed_dialogue(self) -> bool:
        with self.story_cursor_lock:
            if (
                self.story_cursor is not None
                and is_live_sequence_audio_mode(self.settings.live_sequence_mode)
                and self.story_cursor.state
                not in {
                    StoryCursorState.UNSYNCHRONIZED,
                    StoryCursorState.ANCHORING,
                }
            ):
                return False
        self.dialog_handler("Narrator", "")
        return True

    def _dialog_observed(
        self, character: str | None, text: str
    ) -> DialogObservationDecision:
        if self.shutdown_requested.is_set():
            return False
        with self.story_cursor_lock:
            self.observation_serial += 1
            self.indexed_current_recovery = None
            lease = self._story_observation_lease_locked()
        if not text:
            return self._finish_observed_dialogue()
        observed_character = character or "Narrator"
        character = self._canonical_observed_character(character, text, lease=lease)
        canonical_routing = False
        early_prefix = False
        owned_confirmation = False
        sequence_observation = self._observe_live_sequence(character, text, lease=lease)
        with self.story_cursor_lock:
            if self._story_observation_lease_locked(lease).stale:
                return False
            if sequence_observation is not None and (
                self.story_cursor is None
                or self.story_cursor.snapshot() != sequence_observation[0]
            ):
                return False
            if self._live_sequence_audio_active():
                if self.story_cursor is None:
                    return False
                if sequence_observation is None:
                    # An unresolved typewriter prefix cannot authorize speech;
                    # a later exact frame can still establish the anchor.
                    return False
                else:
                    snapshot, observed_line, _match_result = sequence_observation
                    early_prefix = _match_result == "expected-owned-prefix"
                    owned_confirmation = _match_result in {
                        "expected-owned-prefix",
                        "expected-owned-exact",
                    }
                    if snapshot.state == StoryCursorState.DESYNCHRONIZED:
                        return False
                    plan = self.live_sequence_plan
                    if plan is None:
                        return False
                    event = (
                        None
                        if snapshot.current_event_id is None
                        else plan.events.get(snapshot.current_event_id)
                    )
                    if (
                        event is not None
                        and event.kind == "silent"
                        and observed_line is None
                    ):
                        if not self._mark_sequence_silence_locked(event.event_id):
                            return False
                        self.dialog_handler(character or "Narrator", text)
                        return SilentDialogRoute(event.event_id)
                    line = self._canonical_sequence_line_locked(
                        None if event is None else event.event_id,
                        observed_line_id=(
                            None if observed_line is None else observed_line.line_id
                        ),
                    )
                    if (
                        event is None
                        or not event.is_speech
                        or line is None
                        or event.line_id != line.line_id
                    ):
                        if event is not None and event.is_speech and line is None:
                            self.story_cursor.desynchronize(
                                "canonical-line-integrity-failed"
                            )
                            self._publish_live_sequence_status()
                        return False
                    self.chapter_voice_preloader.select_line_id(line.line_id)
                    character, text = line.speaker, line.text
                    canonical_routing = True
        self._prime_observed_voice(character, text)
        if not owned_confirmation:
            self._prime_likely_chapter_voice(character, text)
        self.dialog_handler(character or "Narrator", text)
        if early_prefix:
            return CanonicalDialogRoute(character, text)
        return (
            (character, text)
            if canonical_routing or character != observed_character
            else True
        )

    def _canonical_sequence_line_locked(
        self, event_id: str | None, *, observed_line_id: str | None = None
    ) -> ChapterDialogue | None:
        """Return the checksum-bound story payload owned by one plan event.

        OCR and visual tracking may identify an event, but they are never speech
        payload authorities. Every sequence speech route crosses this boundary
        and receives speaker/text from the story index selected by the plan's
        line identity.
        """
        plan = self.live_sequence_plan
        if plan is None or event_id is None:
            return None
        event = plan.events.get(str(event_id))
        if event is None or not event.is_speech or not event.line_id:
            return None
        if observed_line_id is not None and str(observed_line_id) != event.line_id:
            return None
        if plan.event_for_line(event.line_id) != event:
            return None
        line = self.chapter_voice_preloader.line_for_id(event.line_id)
        if line is None or not line.text_sha256:
            return None
        if sha256(line.text.encode("utf-8")).hexdigest() != line.text_sha256:
            return None
        return line

    def _sequence_cursor_for_lease_locked(
        self, lease: SequenceEventLease
    ) -> _StoryCursor | None:
        cursor = self.story_cursor
        if (
            cursor is None
            or cursor.current_event_id != lease.event_id
            or cursor.occurrence_id != lease.occurrence_id
        ):
            return None
        return cursor

    def _seal_sequence_route_locked(
        self, cursor: _StoryCursor, lease: SequenceEventLease, route: str
    ) -> bool:
        existing = self.sequence_event_terminal_routes.setdefault(lease, route)
        if existing != route:
            cursor.desynchronize("conflicting-terminal-audio-route")
            self._publish_live_sequence_status()
            return False
        return True

    def _start_live_sequence_session(self, *, preserve_position: bool = False) -> None:
        with self.story_cursor_lock:
            self.sequence_admitted_chunks.clear()
            self.sequence_playback_leases.clear()
            self.sequence_prefix_dispatch_lease = None
            cursor = self.story_cursor
            if cursor is None:
                return
            if self.explicit_sequence_anchor_pending:
                self.explicit_sequence_anchor_pending = False
            elif not preserve_position:
                cursor.reset("live-session-started")
            self._publish_live_sequence_status()

    def _mark_sequence_silence_locked(self, event_id: str) -> bool:
        cursor = self.story_cursor
        if cursor is None or cursor.current_event_id != event_id:
            return False
        event = cursor.current_event
        if event is None or event.kind != "silent":
            return False
        lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
        return self._seal_sequence_route_locked(cursor, lease, "silence")

    def _load_live_sequence_plan(self) -> bool:
        with self.story_cursor_lock:
            return self._load_live_sequence_plan_locked()

    def _load_live_sequence_plan_locked(self) -> bool:
        self._fish_context_cache.clear()
        self._fish_settings_context = None
        self._sequence_continuation_owner: tuple[object, object] | None = None
        self._sequence_continuation_line_ids: dict[str, tuple[str, ...]] = {}
        self.live_sequence_plan = None
        self.story_cursor = None
        reason_context = (
            self.settings.active_profile_id,
            self.settings.game_pack,
            self.settings.story_index,
            self.settings.live_sequence_plan,
            self.settings.generated_audio_manifest,
        )
        if reason_context != self._sequence_unavailable_context:
            self.sequence_unavailable_reason = (
                load_sequence_unavailable_reason(self.settings.game_pack)
                if not self.settings.live_sequence_plan
                else None
            )
            self._sequence_unavailable_context = reason_context
        self.explicit_sequence_anchor_pending = False
        self.sequence_prefix_confirmation_event_id = None
        self.sequence_prefix_dispatch_lease = None
        with self.sequence_prefetch_lock:
            self.sequence_prefetch_keys.clear()
        self.sequence_event_terminal_routes.clear()
        self.sequence_admitted_chunks.clear()
        self.sequence_playback_leases.clear()
        self.sequence_advance_leases.clear()
        if self.settings.live_sequence_mode == "off":
            self._publish_live_sequence_status()
            return False
        if (
            self.settings.live_sequence_mode == "audio-auto"
            and not self.settings.live_sequence_plan
            and not self.settings.story_index
        ):
            self._publish_live_sequence_status()
            return False
        if not self.settings.live_sequence_plan:
            self.status_handler(
                "Sequence-first rollout disabled: configure a live sequence plan"
            )
            self._publish_live_sequence_status()
            return False
        if not self.settings.story_index:
            self.status_handler(
                "Sequence-first rollout disabled: configure its story index"
            )
            self._publish_live_sequence_status()
            return False
        try:
            plan = self.live_sequence_plan_factory(
                self.settings.live_sequence_plan,
                self.settings.story_index,
            )
            cursor = StoryCursor(plan)
            if not _is_story_cursor(cursor):
                raise TypeError(
                    "Live sequence cursor factory returned an invalid cursor"
                )
        except Exception as error:
            logging.getLogger(__name__).exception(
                "Unable to load live sequence plan %s with story index %s",
                self.settings.live_sequence_plan,
                self.settings.story_index,
            )
            self.status_handler(f"Sequence-first rollout disabled: {error}")
            self._publish_live_sequence_status()
            return False
        self.live_sequence_plan = plan
        self.story_cursor = cursor
        self.status_handler(
            f"Sequence-first {self.settings.live_sequence_mode} ready: "
            f"{len(plan.events)} planned events"
        )
        self._publish_live_sequence_status()
        return True

    def _live_sequence_audio_active(self) -> bool:
        return bool(
            self.story_cursor is not None
            and is_live_sequence_audio_mode(self.settings.live_sequence_mode)
        )

    def get_live_sequence_status(self) -> LiveSequenceStatus:
        with self.story_cursor_lock:
            return self._get_live_sequence_status_locked()

    def set_sequence_unavailable_reason(
        self, reason: SequenceUnavailableReason | None
    ) -> None:
        with self.story_cursor_lock:
            self.sequence_unavailable_reason = (
                reason if not self.settings.live_sequence_plan else None
            )
            self._publish_live_sequence_status()

    def _sequence_ocr_activity(self, state: StoryCursorState) -> str:
        recognized_frames = 0
        live_reader = getattr(self, "live_reader", None)
        if live_reader is not None:
            recognized_frames = live_reader.get_pipeline_metrics().recognized_frames
        if state in {
            StoryCursorState.UNSYNCHRONIZED,
            StoryCursorState.ANCHORING,
        }:
            ocr_activity = (
                f"Full OCR anchoring; {recognized_frames} frame(s) recognized"
            )
        elif state in {
            StoryCursorState.DESYNCHRONIZED,
            StoryCursorState.MANUAL,
        }:
            ocr_activity = (
                f"Recovery OCR available; {recognized_frames} frame(s) recognized"
            )
        else:
            ocr_activity = f"OCR observing visible dialogue; {recognized_frames} frame(s) recognized"
        return ocr_activity

    def _get_live_sequence_status_locked(self) -> LiveSequenceStatus:
        cursor = self.story_cursor
        mode = self.settings.live_sequence_mode
        if cursor is None:
            reason = self.sequence_unavailable_reason
            notice = sequence_unavailable_notice(reason)
            return LiveSequenceStatus(
                mode,
                "off" if mode == "off" else "unavailable",
                reason=reason.value if reason is not None else None,
                guidance=(
                    notice
                    if notice
                    else "Sequence-first routing is off."
                    if mode == "off"
                    else "Configure a valid story index and live sequence plan."
                ),
            )
        snapshot = cursor.snapshot()
        event = cursor.current_event
        line = (
            None
            if event is None or event.line_id is None
            else self.chapter_voice_preloader.line_for_id(event.line_id)
        )
        recovery_required = False
        if snapshot.state == StoryCursorState.UNSYNCHRONIZED:
            guidance = (
                "Waiting for one exact OCR anchor. You can set the visible story "
                "position manually."
            )
        elif snapshot.state == StoryCursorState.PLAYING:
            guidance = (
                "Canonical audio is playing; watching for the next visible dialogue."
            )
        elif snapshot.reason == "audio-output-changed":
            guidance = "Audio output changed during this line. Continue manually in the game when ready."
        elif snapshot.reason == "playback-failed":
            recovery_required = True
            guidance = (
                "Playback failed. Replay or set the visible story position before "
                "continuing."
            )
        elif snapshot.state == StoryCursorState.DESYNCHRONIZED:
            recovery_required = True
            guidance = "Story position lost. Choose the line shown in the game."
        elif snapshot.state == StoryCursorState.MANUAL:
            guidance = (
                "Make the in-game decision. Reading resumes automatically when the "
                "next dialogue appears."
            )
        elif (
            snapshot.state == StoryCursorState.WAITING_TRANSITION
            and cursor.deterministic_manual_successor() is not None
        ):
            guidance = (
                "The next planned event is a choice or manual boundary. Make the "
                "in-game decision; reading resumes when the next dialogue appears."
            )
        elif event is not None and not event.successors:
            guidance = "This is a terminal sequence event; no successor is expected."
        elif cursor.can_confirm_visual_transition:
            candidate = cursor.deterministic_visual_successor()
            if candidate is None:
                recovery_required = True
                guidance = (
                    "Make your choice in the game, then select the line on screen."
                )
            else:
                guidance = "Watching for the next recognized dialogue."
        else:
            guidance = "Waiting for canonical playback to complete."
        expected_audio_route = self._expected_sequence_audio_route(event, line)
        trace = getattr(self, "last_audio_route_trace", None)
        actual_audio_route = "-"
        if (
            trace is not None
            and snapshot.current_line_id is not None
            and trace.line_id == snapshot.current_line_id
        ):
            actual_audio_route = trace.effective_source
            if trace.fallback_reason:
                actual_audio_route += f" ({trace.fallback_reason})"
        recovery = self._indexed_current_recovery_locked()
        if recovery is not None:
            recovery_required = True
            guidance = (
                "The visible line is indexed outside the expected story path. "
                "Read indexed current line uses the configured audio priority; "
                "then continue manually in the game, or set story position."
            )
        expected_candidate_count = len(self._expected_live_sequence_events())
        return LiveSequenceStatus(
            mode,
            snapshot.state.value,
            chapter=event.chapter if event is not None else None,
            sequence=event.sequence if event is not None else None,
            event_id=snapshot.current_event_id,
            line_id=snapshot.current_line_id,
            speaker=line.speaker if line is not None else None,
            text=line.text if line is not None else None,
            reason=snapshot.reason,
            next_event_count=len(snapshot.expected_successor_ids),
            recovery_required=recovery_required,
            guidance=guidance,
            expected_audio_route=expected_audio_route,
            actual_audio_route=actual_audio_route,
            ocr_activity=self._sequence_ocr_activity(snapshot.state),
            expected_candidate_count=expected_candidate_count,
            indexed_current_event_id=recovery[1] if recovery is not None else None,
            story_title=(
                self.chapter_voice_preloader.story_title_for(
                    event.chapter, event.line_id
                )
                if event is not None
                else None
            ),
        )

    def _expected_sequence_audio_route(
        self, event: LiveSequenceEvent | None, line: ChapterDialogue | None
    ) -> str:
        if event is None:
            return "Waiting for a canonical event"
        if event.kind == "silent":
            return "No speech (silent event)"
        if line is None:
            return "Unavailable canonical line"
        if line.has_full_source_audio:
            return "Original game audio"
        if self.settings.audio_source_policy == "live-tts-only":
            return (
                "No TTS for symbols" if is_symbol_only_text(line.text) else "Live TTS"
            )
        backend = getattr(self, "speech_backend", None)
        if isinstance(backend, GeneratedAudioFallbackBackend):
            library = backend.library
            if (
                library is not None
                and line.line_id
                and line.text_sha256
                and library.index.find(
                    line.line_id,
                    line.text_sha256,
                    verify_file=False,
                )
                is not None
            ):
                return "Generated audio (manifest declaration)"
        return (
            "No TTS for symbols"
            if is_symbol_only_text(line.text)
            else "Live TTS fallback"
        )

    def _publish_live_sequence_status(self) -> LiveSequenceStatus:
        status = self.get_live_sequence_status()
        try:
            self.sequence_status_handler(status)
        except Exception as error:
            self.error_handler(error)
        return status

    def _chapter_sequence_line_ids_locked(self) -> tuple[str, ...]:
        cursor, plan = self.story_cursor, self.live_sequence_plan
        current = None if cursor is None else cursor.current_event
        if (
            cursor is None
            or current is None
            or plan is None
            or self.settings.live_sequence_mode == "off"
        ):
            return ()
        chapter_line_ids = tuple(
            event.line_id
            for event in plan.events.values()
            if event.is_speech and event.chapter == current.chapter and event.line_id
        )
        if (
            current.control not in {"terminal", "manual"}
            or cursor.state == StoryCursorState.PLAYING
        ):
            return chapter_line_ids
        # A producer-declared continuation permits exact observation, never advance.
        preloader = self.chapter_voice_preloader
        owner = self._sequence_continuation_owner
        if owner is None or owner[0] is not plan or owner[1] is not preloader.store:
            continuations: dict[str, list[str]] = {}
            episode_starts: dict[str, str | None] = {}
            for event in plan.events.values():
                if not event.is_speech or not event.line_id:
                    continue
                if event.chapter not in episode_starts:
                    line = preloader.line_for_id(event.line_id)
                    episode_starts[event.chapter] = (
                        line.episode_start_chapter
                        if line is not None and line.chapter == event.chapter
                        else None
                    )
                opening = episode_starts[event.chapter]
                if opening is not None and opening != event.chapter:
                    continuations.setdefault(opening, []).append(event.line_id)
            self._sequence_continuation_line_ids = {
                chapter: tuple(line_ids) for chapter, line_ids in continuations.items()
            }
            self._sequence_continuation_owner = (plan, preloader.store)
        return (
            *chapter_line_ids,
            *self._sequence_continuation_line_ids.get(current.chapter, ()),
        )

    @staticmethod
    def _resolve_complete_exact_line(
        preloader: ChapterVoicePreloader,
        character: str,
        text: str,
        line_ids: Sequence[str],
        *,
        fully_observed_line_id: str | None,
    ) -> tuple[ChapterDialogue | None, str]:
        line, match = preloader.resolve_exact_among(
            character, text, line_ids, update_context=False
        )
        if line is None:
            return None, match
        line, match = preloader.resolve_complete_among(
            character,
            text,
            line_ids,
            update_context=False,
            fully_observed_line_id=fully_observed_line_id,
        )
        if match not in EXACT_STORY_MATCHES:
            return None, match
        return line, match

    def _reading_transition_locked(
        self, character: str, text: str
    ) -> ReadingTransition:
        cursor = self.story_cursor
        dispatched = (
            cursor is not None
            and self.settings.live_sequence_mode == "audio-auto"
            and cursor.state == StoryCursorState.WAITING_TRANSITION
        )
        current = (
            self._canonical_sequence_line_locked(cursor.current_event_id)
            if dispatched and cursor is not None
            else self._admitted_sequence_line_locked()
        )
        return decide_transition(
            character,
            text,
            current=current,
            expected=self._expected_sequence_prefix_line_locked(),
            dispatched=dispatched,
        )

    def _observe_live_sequence(
        self,
        character: str,
        text: str,
        *,
        lease: _StoryObservationLease | None = None,
    ) -> tuple[StoryCursorSnapshot, ChapterDialogue | None, object] | None:
        with self.story_cursor_lock:
            lease = self._story_observation_lease_locked(lease)
            if lease.stale:
                return None
            cursor, plan = self.story_cursor, self.live_sequence_plan
            if (
                cursor is None
                or plan is None
                or self.settings.live_sequence_mode == "off"
            ):
                return None
            event = cursor.current_event
            if (
                event is not None
                and event.kind == "silent"
                and self.settings.live_sequence_mode == "audio-auto"
                and cursor.can_auto_advance
                and is_symbol_only_text(text)
            ):
                return cursor.snapshot(), None, "expected-silent-symbols"
            transition = self._reading_transition_locked(character, text)
            if transition.kind is TransitionKind.AMBIGUOUS:
                return None
            if transition.kind is TransitionKind.CURRENT:
                assert event is not None and transition.current is not None
                self._confirm_sequence_prefix_locked(event, transition.current)
                return cursor.snapshot(), transition.current, "expected-owned-exact"
            owner_preloader = self.chapter_voice_preloader
            previous_event_id = cursor.current_event_id
            confirming_dispatch = cursor.state == StoryCursorState.WAITING_TRANSITION
            initial = previous_event_id is None or cursor.state in {
                StoryCursorState.UNSYNCHRONIZED,
                StoryCursorState.ANCHORING,
            }
            candidate_events = () if initial else cursor.bounded_visible_successors()
            silent_event = (
                None
                if initial
                else _silent_sequence_successor(
                    cursor, text, shadow=self.settings.live_sequence_mode == "shadow"
                )
            )
            current = cursor.current_event
            candidate_event_ids = tuple(
                dict.fromkeys(
                    (
                        *(
                            (current.event_id,)
                            if current is not None and current.is_speech
                            else ()
                        ),
                        *(event.event_id for event in candidate_events),
                    )
                )
            )
            candidate_line_ids = (
                self._initial_live_sequence_line_ids_locked()
                if initial
                else tuple(
                    plan.events[event_id].line_id
                    for event_id in candidate_event_ids
                    if plan.events[event_id].line_id is not None
                )
            )
            chapter_line_ids = self._chapter_sequence_line_ids_locked()
            recovery_line_ids = (
                tuple(
                    event.line_id for event in plan.events.values() if event.is_speech
                )
                if cursor.state != StoryCursorState.PLAYING
                else ()
            )
            fully_observed_line_id = self._fully_observed_line_id()
            expected = transition.expected
            preloader = self._story_matching_snapshot_locked()
            owner = self._story_matching_owner_locked()
            lease.owner = owner
        try:
            observation_match = None
            if initial:
                line, match_result = self._resolve_initial_live_sequence_line(
                    character,
                    text,
                    preloader=preloader,
                    line_ids=candidate_line_ids,
                    prefer_synthesis=False,
                )
            elif silent_event is not None:
                line, match_result = None, "expected-silent-symbols"
            else:
                if expected is not None:
                    with self.story_cursor_lock:
                        if self._story_matching_owner_locked() != owner:
                            lease.stale = True
                            return None
                        reserved = bool(
                            transition.supports_successor
                            and self._expected_sequence_prefix_line_locked() == expected
                            and self._reserve_generated_prefix(expected)
                        )
                        self._report_sequence_prefix_gate_locked(
                            "owned-prefix-accepted"
                            if reserved
                            else "prefix-text-mismatch"
                            if not transition.text_matches
                            else "prefix-speaker-mismatch"
                            if not transition.speaker_matches
                            else "generated-reservation-failed",
                            line_id=expected.line_id,
                            normalized_text_characters=len(_normalize_story_text(text)),
                            prefix_matches=transition.text_matches,
                            speaker_matches=transition.speaker_matches,
                            reservation_ready=reserved,
                        )
                    if reserved:
                        complete = transition.kind is TransitionKind.SUCCESSOR_COMPLETE
                        observation_match = StoryObservationMatch(
                            expected,
                            "expected-owned-exact"
                            if complete
                            else "expected-owned-prefix",
                            complete=complete,
                            prefix=not complete,
                        )
                if observation_match is None:
                    observation_match = preloader.resolve_observation_among(
                        character,
                        text,
                        candidate_line_ids,
                        allow_prefix=True,
                        recover_crop_noise=True,
                        fully_observed_line_id=fully_observed_line_id,
                    )
                line, match_result = observation_match.line, observation_match.method
            chapter_line, chapter_match = (
                self._resolve_complete_exact_line(
                    preloader,
                    character,
                    text,
                    chapter_line_ids,
                    fully_observed_line_id=fully_observed_line_id,
                )
                if observation_match is not None and line is None
                else (None, str(match_result))
            )
            recovery_line, recovery_match = (
                preloader.resolve_exact_among(
                    character, text, recovery_line_ids, update_context=False
                )
                if line is None and recovery_line_ids
                else (None, "expected-no-match")
            )
        except StoryMatchingCancelled:
            lease.stale = True
            return None
        with self.story_cursor_lock:
            if self._story_matching_owner_locked() != owner:
                lease.stale = True
                return None
            owner_preloader.current_match = preloader.current_match
            owner_preloader.last_resolution_diagnostics = (
                preloader.last_resolution_diagnostics
            )
            if initial:
                snapshot = (
                    None
                    if line is None or line.line_id is None
                    else cursor.observe_line(line.line_id)
                )
            elif silent_event is not None:
                snapshot = cursor.anchor_event(
                    silent_event.event_id, "visual-transition-confirmed"
                )
                candidate_events = (silent_event,)
            else:
                assert observation_match is not None
                snapshot, line, match_result = self._apply_sequence_observation_locked(
                    cursor,
                    observation_match,
                    candidate_event_ids,
                    chapter_line,
                    chapter_match,
                )
            self._remember_indexed_current_recovery_locked(
                line,
                previous_event_id,
                candidate_events,
                recovery_line,
                recovery_match,
            )
            candidate_miss = self._report_sequence_candidate_miss_if_needed(
                cursor,
                line,
                snapshot,
                previous_event_id,
                candidate_events,
                match_result,
            )
            lease.owner = self._story_matching_owner_locked()
            if candidate_miss or snapshot is None:
                return None
            generation = (
                self.live_reader.active_generation
                if self.live_reader is not None
                else 0
            )
            if (
                confirming_dispatch
                and snapshot.state != StoryCursorState.DESYNCHRONIZED
                and snapshot.current_event_id != previous_event_id
                and self.live_reader is not None
            ):
                self.live_reader.confirm_pending_auto_advance()
            self.pipeline_event_handler(
                (
                    "sequence-shadow"
                    if self.settings.live_sequence_mode == "shadow"
                    else f"sequence-{self.settings.live_sequence_mode}"
                ),
                generation,
                monotonic(),
                state=snapshot.state.value,
                previous_event_id=previous_event_id,
                event_id=snapshot.current_event_id,
                line_id=None if line is None else snapshot.current_line_id,
                next_event_count=len(snapshot.expected_successor_ids),
                reason=snapshot.reason,
                match_result=match_result,
            )
            self._publish_live_sequence_status()
            lease.owner = self._story_matching_owner_locked()
            return snapshot, line, match_result

    def _apply_sequence_observation_locked(
        self,
        cursor: _StoryCursor,
        observation_match: StoryObservationMatch,
        candidate_event_ids: tuple[str, ...],
        chapter_line: ChapterDialogue | None,
        chapter_match: str,
    ) -> tuple[StoryCursorSnapshot | None, ChapterDialogue | None, object]:
        line, match_result = observation_match.line, observation_match.method
        chapter_event = (
            None
            if chapter_line is None or chapter_line.line_id is None
            else cursor.plan.event_for_line(chapter_line.line_id)
        )
        resolved_event = (
            None
            if line is None or line.line_id is None
            else cursor.plan.event_for_line(line.line_id)
        )
        observed_event = chapter_event or resolved_event
        if (
            observed_event is not None
            and observed_event.event_id != cursor.current_event_id
            and any(
                lease.event_id == observed_event.event_id
                for lease in self.sequence_admitted_chunks
            )
        ):
            return None, None, "expected-previously-admitted-occurrence"
        if (
            chapter_event is not None
            and chapter_event.event_id not in candidate_event_ids
        ):
            return (
                cursor.anchor_event(
                    chapter_event.event_id, "observation-chapter-exact"
                ),
                chapter_line,
                chapter_match,
            )
        line = self._apply_sequence_prefix_barrier_locked(
            cursor, observation_match, resolved_event
        )
        snapshot = (
            None
            if line is None or line.line_id is None
            else cursor.observe_bounded_line(line.line_id, candidate_event_ids)
        )
        return snapshot, line, match_result

    def _apply_sequence_prefix_barrier_locked(
        self,
        cursor: _StoryCursor,
        observation_match: StoryObservationMatch,
        resolved_event: LiveSequenceEvent | None,
    ) -> ChapterDialogue | None:
        line = observation_match.line
        if self.settings.live_sequence_mode != "audio-auto" or line is None:
            return line
        if not observation_match.prefix:
            if observation_match.complete and resolved_event is not None:
                self._confirm_sequence_prefix_locked(resolved_event, line)
            return line

        if (
            resolved_event is not None
            and resolved_event.event_id == cursor.current_event_id
            and resolved_event.event_id == self.sequence_prefix_confirmation_event_id
        ):
            return line
        # Focus or the dispatch lease can change after the audio reservation.
        if (
            observation_match.method != "expected-owned-prefix"
            or resolved_event is None
            or self._dispatched_sequence_successor_locked() != resolved_event
        ):
            return None
        self.sequence_prefix_confirmation_event_id = (
            None if resolved_event is None else resolved_event.event_id
        )
        return line

    def _confirm_sequence_prefix_locked(
        self, event: LiveSequenceEvent, line: ChapterDialogue
    ) -> None:
        if self.sequence_prefix_confirmation_event_id != event.event_id:
            return
        self.sequence_prefix_confirmation_event_id = None
        record_full_text = getattr(self.live_reader, "record_canonical_full_text", None)
        if callable(record_full_text) and line.line_id is not None:
            record_full_text(line_id=line.line_id)

    def _report_sequence_prefix_gate_locked(
        self, reason: str, **details: object
    ) -> None:
        cursor = self.story_cursor
        if cursor is None:
            return
        identity = (
            cursor.current_event_id,
            cursor.occurrence_id,
            self.live_reader.run_id if self.live_reader is not None else None,
            reason,
            *details.items(),
        )
        if identity == self.last_sequence_prefix_gate:
            return
        self.last_sequence_prefix_gate = identity
        self.pipeline_event_handler(
            "sequence-prefix-gate",
            self.live_reader.active_generation if self.live_reader is not None else 0,
            monotonic(),
            event_id=cursor.current_event_id,
            occurrence_id=cursor.occurrence_id,
            reason=reason,
            **details,
        )

    def _expected_sequence_prefix_line_locked(
        self, *, report_gate: bool = False
    ) -> ChapterDialogue | None:
        event = self._dispatched_sequence_successor_locked(report_gate=report_gate)
        if event is None:
            return None
        return self._declared_generated_sequence_line_locked(
            event, report_gate=report_gate
        )

    def _dispatched_sequence_line_locked(self) -> ChapterDialogue | None:
        successor = self._dispatched_sequence_successor_locked()
        if successor is None:
            return None
        return self._canonical_sequence_line_locked(successor.event_id)

    def _admitted_sequence_line_locked(self) -> ChapterDialogue | None:
        cursor = self.story_cursor
        if (
            cursor is not None
            and self.settings.live_sequence_mode == "audio-auto"
            and self.game_focused
            and cursor.state in {StoryCursorState.LOCKED, StoryCursorState.PLAYING}
            and cursor.current_event_id is not None
            and SequenceEventLease(cursor.current_event_id, cursor.occurrence_id)
            in self.sequence_admitted_chunks
        ):
            return self._canonical_sequence_line_locked(cursor.current_event_id)
        return None

    def _dispatched_sequence_successor_locked(
        self, *, report_gate: bool = False
    ) -> LiveSequenceEvent | None:
        cursor = self.story_cursor
        if (
            cursor is None
            or self.settings.live_sequence_mode != "audio-auto"
            or cursor.state != StoryCursorState.WAITING_TRANSITION
            or cursor.current_event_id is None
        ):
            return None
        reason = None
        if not self.game_focused:
            reason = "game-focus-not-owned"
        elif self.sequence_prefix_dispatch_lease != SequenceEventLease(
            cursor.current_event_id, cursor.occurrence_id
        ):
            reason = "dispatch-lease-not-current"
        reader = self.live_reader
        if reason is None and reader is not None:
            if reader.failed_auto_advance_generation == reader.active_generation:
                reason = "advance-confirmation-timed-out"
            elif reader.paused is True:
                reason = "reading-paused"
            elif reader.emergency_stopped is True or reader.stop_event.is_set() is True:
                reason = "reading-stopped"
        if reason is not None:
            if report_gate:
                self._report_sequence_prefix_gate_locked(reason)
            return None
        successor = cursor.deterministic_visual_successor()
        if successor is None and report_gate:
            self._report_sequence_prefix_gate_locked(
                "no-deterministic-speech-successor"
            )
        return successor

    def _declared_generated_sequence_line_locked(
        self, event: LiveSequenceEvent | None, *, report_gate: bool = False
    ) -> ChapterDialogue | None:
        if event is None or not event.is_speech:
            if report_gate:
                self._report_sequence_prefix_gate_locked(
                    "no-deterministic-speech-successor"
                )
            return None
        line = self._canonical_sequence_line_locked(event.event_id)
        backend = self.speech_backend
        if line is None:
            reason = "canonical-line-integrity-failed"
        elif not isinstance(backend, GeneratedAudioFallbackBackend):
            reason = "generated-backend-unavailable"
        elif backend.library is None:
            reason = "generated-library-unavailable"
        elif (
            backend.library.index.find(
                line.line_id, line.text_sha256, verify_file=False
            )
            is None
        ):
            reason = "generated-entry-unavailable"
        else:
            reason = "owned-successor-eligible"
        if report_gate and reason != "owned-successor-eligible":
            self._report_sequence_prefix_gate_locked(
                reason, target_event_id=event.event_id, line_id=event.line_id
            )
        return line if reason == "owned-successor-eligible" else None

    def _report_sequence_candidate_miss_if_needed(
        self,
        cursor: _StoryCursor,
        line: ChapterDialogue | None,
        snapshot: StoryCursorSnapshot | None,
        previous_event_id: str | None,
        candidate_events: Sequence[LiveSequenceEvent],
        match_result: object,
    ) -> bool:
        if line is None and snapshot is not None:
            return False
        if line is not None and line.line_id is not None:
            return False
        generation = self.live_reader.active_generation if self.live_reader else 0
        diagnostics = dict(self.chapter_voice_preloader.last_resolution_diagnostics)
        diagnostics.pop("match_result", None)
        self.pipeline_event_handler(
            "sequence-candidate-miss",
            generation,
            monotonic(),
            state=cursor.state.value,
            event_id=previous_event_id,
            candidate_event_ids=tuple(event.event_id for event in candidate_events),
            match_result=match_result,
            **diagnostics,
        )
        self._publish_live_sequence_status()
        return True

    def _reserve_generated_prefix(self, line: ChapterDialogue) -> bool:
        backend = self.speech_backend
        if (
            not isinstance(backend, GeneratedAudioFallbackBackend)
            or backend.library is None
        ):
            return False
        try:
            return bool(backend.reserve_generated_line_for_early_playback(line))
        except Exception as error:
            self.error_handler(error)
            return False

    def live_sequence_anchor_options(self) -> tuple[tuple[str, str], ...]:
        with self.story_cursor_lock:
            return self._live_sequence_anchor_options_locked()

    def _live_sequence_anchor_options_locked(self) -> tuple[tuple[str, str], ...]:
        plan = self.live_sequence_plan
        if plan is None or not is_live_sequence_audio_mode(
            self.settings.live_sequence_mode
        ):
            return ()
        options = []
        for chapter in plan.chapters:
            entries = set(chapter.entry_event_ids)
            for event_id in chapter.event_ids:
                event = plan.events[event_id]
                if event.kind not in {"speech", "silent"}:
                    continue
                line = (
                    None
                    if event.line_id is None
                    else self.chapter_voice_preloader.line_for_id(event.line_id)
                )
                speaker = line.speaker if line is not None else "Silent"
                text = line.text if line is not None else "silent dialogue"
                preview = text if len(text) <= 90 else f"{text[:87]}..."
                entry = "entry; " if event_id in entries else ""
                label = (
                    f"Chapter {chapter.chapter}, {entry}sequence {event.sequence} - "
                    f"{speaker}: {preview} [{event_id}]"
                )
                options.append((label, event_id))
        return tuple(options)

    def _expected_live_sequence_events(self) -> tuple[LiveSequenceEvent, ...]:
        with self.story_cursor_lock:
            return self._expected_live_sequence_events_locked()

    def _expected_live_sequence_events_locked(self) -> tuple[LiveSequenceEvent, ...]:
        cursor = self.story_cursor
        if cursor is None or not is_live_sequence_audio_mode(
            self.settings.live_sequence_mode
        ):
            return ()
        if cursor.state in {
            StoryCursorState.UNSYNCHRONIZED,
            StoryCursorState.ANCHORING,
            StoryCursorState.PLAYING,
        }:
            return ()
        if (
            cursor.state == StoryCursorState.LOCKED
            and not cursor.can_confirm_visual_transition
        ):
            return ()
        return cursor.bounded_visible_successors()

    def live_sequence_expected_options(self) -> tuple[tuple[str, str], ...]:
        with self.story_cursor_lock:
            return self._live_sequence_expected_options_locked()

    def _live_sequence_expected_options_locked(self) -> tuple[tuple[str, str], ...]:
        options = []
        for event in self._expected_live_sequence_events_locked():
            line = (
                None
                if event.line_id is None
                else self.chapter_voice_preloader.line_for_id(event.line_id)
            )
            speaker = line.speaker if line is not None else "Silent"
            text = line.text if line is not None else "silent dialogue"
            preview = text if len(text) <= 90 else f"{text[:87]}..."
            options.append(
                (
                    f"{speaker}: {preview} (line {event.sequence})",
                    event.event_id,
                )
            )
        return tuple(options)

    def select_expected_live_sequence_event(self, event_id: str) -> bool:
        with self.story_cursor_lock:
            candidates = {
                event.event_id: event
                for event in self._expected_live_sequence_events_locked()
            }
            event = candidates.get(str(event_id))
            if self.story_cursor is None or event is None:
                self.status_handler(
                    "Expected story event was not selected: the candidate is stale or "
                    "outside the current bounded path"
                )
                return False
            return self._apply_explicit_live_sequence_event_locked(
                event,
                reason=(
                    "visual-transition-confirmed"
                    if event.kind == "silent"
                    else "explicit-expected-selection"
                ),
                pipeline_stage="sequence-explicit-expected-selection",
                success_message=(
                    f"Expected story event selected: sequence {event.sequence}"
                ),
            )

    def _apply_explicit_live_sequence_event_locked(
        self,
        event: LiveSequenceEvent,
        *,
        reason: str,
        pipeline_stage: str,
        success_message: str,
    ) -> bool:
        cursor = self.story_cursor
        if cursor is None:
            return False
        previous_event_id = cursor.current_event_id
        running = bool(self.live_reader is not None and self.live_reader.is_running)
        line = self._canonical_sequence_line_locked(event.event_id)
        if self._reject_missing_explicit_sequence_line(
            event,
            line,
            pipeline_stage,
            previous_event_id,
        ):
            return False
        self.sequence_admitted_chunks.clear()
        self.sequence_playback_leases.clear()
        if running:
            self._clear_explicit_sequence_queue()
        cursor.anchor_event(event.event_id, reason)
        if line is not None:
            self.chapter_voice_preloader.select_line_id(line.line_id)
        self.sequence_prefix_confirmation_event_id = None
        if line is None and not self._mark_sequence_silence_locked(event.event_id):
            return False
        if running:
            if not self._deliver_explicit_sequence_line(line):
                self._report_explicit_sequence_queue_failure(
                    cursor,
                    event,
                    pipeline_stage,
                    previous_event_id,
                )
                return False
        else:
            self.explicit_sequence_anchor_pending = True
            self.dialog_handler(
                line.speaker if line is not None else "Narrator",
                line.text if line is not None else "Silent dialogue",
            )
        self._report_explicit_live_sequence_outcome(
            pipeline_stage,
            previous_event_id,
            event,
            "accepted",
        )
        self._publish_live_sequence_status()
        self.status_handler(success_message)
        return True

    def _reject_missing_explicit_sequence_line(
        self,
        event: LiveSequenceEvent,
        line: ChapterDialogue | None,
        pipeline_stage: str,
        previous_event_id: str | None,
    ) -> bool:
        if not event.is_speech or line is not None:
            return False
        self._report_explicit_live_sequence_outcome(
            pipeline_stage,
            previous_event_id,
            event,
            "missing-canonical-line",
        )
        self._publish_live_sequence_status()
        self.status_handler(
            "Story event was not selected: its canonical line is unavailable"
        )
        return True

    def _enqueue_explicit_sequence_line(self, line: ChapterDialogue | None) -> bool:
        try:
            return True if line is None else self._enqueue_selected_sequence_line(line)
        except Exception as error:
            self.error_handler(error)
            return False

    def _clear_explicit_sequence_queue(self) -> None:
        reader = self.live_reader
        if reader is not None:
            reader.clear_queue(reason="explicit-sequence-replacement")

    def _deliver_explicit_sequence_line(self, line: ChapterDialogue | None) -> bool:
        if not self._enqueue_explicit_sequence_line(line):
            return False
        reader = self.live_reader
        if reader is None:
            return False
        reader.bind_current_frame_route()
        if line is None:
            self.dialog_handler("Narrator", "Silent dialogue")
        return True

    def _report_explicit_sequence_queue_failure(
        self,
        cursor: _StoryCursor,
        event: LiveSequenceEvent,
        pipeline_stage: str,
        previous_event_id: str | None,
    ) -> None:
        cursor.desynchronize("explicit-route-failed")
        self._report_explicit_live_sequence_outcome(
            pipeline_stage,
            previous_event_id,
            event,
            "route-failed",
        )
        self._publish_live_sequence_status()
        self.status_handler(
            "Story event was selected but canonical audio could not be queued; "
            "replay or set the visible story position"
        )

    def resync_live_sequence(self, event_id: str) -> bool:
        with self.story_cursor_lock:
            cursor = self.story_cursor
            plan = self.live_sequence_plan
            if (
                cursor is None
                or plan is None
                or not is_live_sequence_audio_mode(self.settings.live_sequence_mode)
            ):
                self.status_handler(
                    "Story position is unavailable: configure sequence-first manual "
                    "audio"
                )
                return False
            event = plan.events.get(str(event_id))
            if event is None or event.kind not in {"speech", "silent"}:
                self.status_handler(
                    "Story position was not changed: invalid visible event"
                )
                return False
            return self._apply_explicit_live_sequence_event_locked(
                event,
                reason=(
                    "visual-transition-confirmed"
                    if event.kind == "silent"
                    else "explicit-user-resync"
                ),
                pipeline_stage="sequence-explicit-user-resync",
                success_message=(
                    f"Story position set to chapter {event.chapter}, "
                    f"sequence {event.sequence}"
                ),
            )

    def _remember_indexed_current_recovery_locked(
        self,
        line: ChapterDialogue | None,
        previous_event_id: str | None,
        candidate_events: tuple[LiveSequenceEvent, ...],
        exact: ChapterDialogue | None,
        exact_result: str,
    ) -> None:
        cursor, plan = self.story_cursor, self.live_sequence_plan
        if (
            line is not None
            or cursor is None
            or plan is None
            or cursor.state == StoryCursorState.PLAYING
        ):
            return
        if exact_result not in {"expected-exact", "expected-normalized-exact"}:
            exact = None
        exact_event = (
            plan.event_for_line(exact.line_id)
            if exact is not None and exact.line_id
            else None
        )
        allowed = {event.event_id for event in candidate_events}
        if (
            exact is not None
            and exact_event is not None
            and exact_event.event_id != previous_event_id
            and exact_event.event_id not in allowed
        ):
            reader = self.live_reader
            self.indexed_current_recovery = (
                exact,
                exact_event.event_id,
                getattr(reader, "run_id", None),
                self.observation_serial,
                getattr(reader, "observation_frame", None),
            )

    def _indexed_current_recovery_locked(
        self,
    ) -> tuple[ChapterDialogue, str, object, int, object | None] | None:
        recovery = self.indexed_current_recovery
        reader = getattr(self, "live_reader", None)
        if (
            recovery is None
            or reader is None
            or self.shutdown_requested.is_set()
            or reader.emergency_stopped is True
            or recovery[2] != getattr(reader, "run_id", None)
            or recovery[3] != self.observation_serial
        ):
            return None
        if isinstance(reader, LiveDialogReader):
            with reader.state_lock:
                latest = reader.latest_frame
                visible = reader.latest_frame_visible
            captured = recovery[4]
            if (
                not visible
                or captured is None
                or latest is None
                or (
                    captured is not latest
                    and not reader.frame_equivalent(captured, latest)
                )
            ):
                return None
        return recovery

    def read_indexed_current_dialogue(self) -> bool:
        """Explicitly read the displayed indexed recovery; never infer a graph edge."""
        with self.story_cursor_lock:
            recovery = self._indexed_current_recovery_locked()
            reader = self.live_reader
            cursor = self.story_cursor
            if recovery is None or reader is None or cursor is None:
                return False
            line, event_id, _run, _serial, _frame = recovery
            self.indexed_current_recovery = None
            self.sequence_prefix_dispatch_lease = None
            self.sequence_prefix_confirmation_event_id = None
            self.sequence_admitted_chunks.clear()
            self.sequence_playback_leases.clear()
            reader.clear_queue(reason="indexed-current-recovery")
            cursor.anchor_event(event_id, "explicit-indexed-current-read")
            self.chapter_voice_preloader.select_line_id(line.line_id)
            accepted = self._enqueue_selected_sequence_line(
                line, manual_continuation=True
            )
            if accepted:
                reader.bind_current_frame_route()
            else:
                cursor.desynchronize("explicit-route-failed")
            self._publish_live_sequence_status()
        self.status_handler(
            "Reading indexed current line; continue manually in the game"
            if accepted
            else "Indexed current line could not be queued"
        )
        return accepted

    def _enqueue_selected_sequence_line(
        self, line: ChapterDialogue, *, manual_continuation: bool = False
    ) -> bool:
        self._prime_observed_voice(line.speaker, line.text)
        self._prime_likely_chapter_voice(line.speaker, line.text)
        self.dialog_handler(line.speaker, line.text)
        reader = self.live_reader
        if reader is None:
            return False
        if manual_continuation:
            return reader.enqueue(
                line.speaker,
                line.text,
                line_id=line.line_id,
                auto_advance_block_reason="explicit-current-read-manual-continuation",
            )
        return reader.enqueue(line.speaker, line.text, line_id=line.line_id)

    def _report_explicit_live_sequence_outcome(
        self,
        stage: str,
        previous_event_id: str | None,
        event: LiveSequenceEvent,
        outcome: str,
    ) -> None:
        generation = (
            self.live_reader.active_generation if self.live_reader is not None else 0
        )
        self.pipeline_event_handler(
            stage,
            generation,
            monotonic(),
            previous_event_id=previous_event_id,
            event_id=event.event_id,
            line_id=event.line_id,
            reason=self.story_cursor.reason if self.story_cursor is not None else None,
            outcome=outcome,
        )

    def _stable_live_frame_owner(self) -> str | None:
        with self.story_cursor_lock:
            cursor = self.story_cursor
            if cursor is None or not is_live_sequence_audio_mode(
                self.settings.live_sequence_mode
            ):
                return None
            return cursor.current_event_id

    def _live_ocr_purpose(self) -> str | None:
        """Describe the cursor context for each OCR cycle."""
        with self.story_cursor_lock:
            cursor = self.story_cursor
            if not self._live_sequence_audio_active():
                return "legacy"
            if cursor is None:
                return None
            if cursor.state in {
                StoryCursorState.UNSYNCHRONIZED,
                StoryCursorState.ANCHORING,
            }:
                return "initial-anchor"
            if cursor.state in {
                StoryCursorState.MANUAL,
                StoryCursorState.DESYNCHRONIZED,
            }:
                return "explicit-recovery"
            if (
                self.live_reader is not None
                and self.live_reader.observation_uncertain is True
                and self._current_canonical_occurrence_owned_locked()
            ):
                return "current-canonical-recheck"
            if self._expected_sequence_prefix_line_locked(report_gate=True) is not None:
                return "expected-successor-prefix"
            reader = self.live_reader
            if (
                self.settings.live_sequence_mode == "audio-auto"
                and cursor.state == StoryCursorState.WAITING_TRANSITION
                and reader is not None
                and reader.failed_auto_advance_generation == reader.active_generation
                and reader.last_auto_advance_dispatched_generation
                == reader.active_generation
            ):
                return "post-advance-recovery"
            if (
                self.settings.live_sequence_mode == "audio-auto"
                and cursor.state == StoryCursorState.WAITING_TRANSITION
                and (event := cursor.deterministic_visual_successor()) is not None
                and self._declared_generated_sequence_line_locked(event) is not None
            ):
                return "bounded-transition-confirmation"
            return (
                self._bounded_successor_ocr_purpose_locked(cursor)
                or "visible-dialogue-confirmation"
            )

    def _bounded_successor_ocr_purpose_locked(self, cursor: _StoryCursor) -> str | None:
        if self.sequence_prefix_confirmation_event_id == cursor.current_event_id:
            return None
        if not cursor.can_confirm_visual_transition:
            return None
        candidates = cursor.bounded_visible_successors()
        deterministic = cursor.deterministic_visual_successor()
        if candidates and (
            deterministic is None
            or len(candidates) != 1
            or candidates[0].event_id != deterministic.event_id
        ):
            return "bounded-branch-disambiguation"
        return None

    def _sequence_prefix_recheck_required(self) -> bool:
        with self.story_cursor_lock:
            return bool(
                self.story_cursor is not None
                and is_live_sequence_audio_mode(self.settings.live_sequence_mode)
                and self.sequence_prefix_confirmation_event_id is not None
                and self.sequence_prefix_confirmation_event_id
                == self.story_cursor.current_event_id
            )

    def _live_sequence_line_id(self, character: str, text: str) -> str | None:
        """Return the exact cursor-owned line identity for a routed observation."""
        with self.story_cursor_lock:
            cursor = self.story_cursor
            if cursor is None or not is_live_sequence_audio_mode(
                self.settings.live_sequence_mode
            ):
                return None
            event = cursor.current_event
            if event is None or not event.is_speech or event.line_id is None:
                return None
            line = self._canonical_sequence_line_locked(event.event_id)
            if line is None or (line.speaker, line.text) != (character, text):
                return None
            return str(line.line_id)

    def _accept_live_chunk(self, chunk: SpeechChunk) -> SpeechChunk | None:
        if chunk.explicit_replay:
            return chunk
        if not self._live_sequence_audio_active():
            backend = self.speech_backend
            if self.automatic_prepared_reading and isinstance(
                backend, GeneratedAudioFallbackBackend
            ):
                candidates = self.chapter_voice_preloader.equivalent_speech_candidates(
                    chunk.character, chunk.text, line_id=chunk.line_id
                )
                return replace(
                    chunk,
                    prepared_audio=backend.reserve_equivalent_audio(
                        chunk.character, candidates
                    ),
                )
            return chunk
        with self.story_cursor_lock:
            cursor = self.story_cursor
            event = None if cursor is None else cursor.current_event
            if (
                cursor is None
                or cursor.state != StoryCursorState.LOCKED
                or event is None
                or not event.is_speech
            ):
                return None
            line = self._canonical_sequence_line_locked(event.event_id)
            if (
                line is None
                or chunk.line_id != event.line_id
                or (chunk.character, chunk.text) != (line.speaker, line.text)
            ):
                return None
            lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
            if (
                lease in self.sequence_admitted_chunks
                or lease in self.sequence_event_terminal_routes
            ):
                return None
            accepted = replace(
                chunk,
                sequence_event_id=lease.event_id,
                sequence_occurrence_id=lease.occurrence_id,
            )
            self.sequence_admitted_chunks[lease] = accepted
            return accepted

    def _reject_live_chunk(self, chunk: SpeechChunk) -> None:
        if chunk.sequence_event_id is None or chunk.sequence_occurrence_id is None:
            return
        lease = SequenceEventLease(
            chunk.sequence_event_id, chunk.sequence_occurrence_id
        )
        with self.story_cursor_lock:
            if (
                self.sequence_admitted_chunks.get(lease) is chunk
                and lease not in self.sequence_playback_leases
                and lease not in self.sequence_event_terminal_routes
            ):
                del self.sequence_admitted_chunks[lease]

    def _begin_sequence_playback(self, chunk: SpeechChunk) -> SequenceEventLease | None:
        successor = None
        with self.story_cursor_lock:
            cursor = self.story_cursor
            if cursor is None or not is_live_sequence_audio_mode(
                self.settings.live_sequence_mode
            ):
                return None
            admitted_lease = (
                SequenceEventLease(
                    chunk.sequence_event_id, chunk.sequence_occurrence_id
                )
                if chunk.sequence_event_id is not None
                and chunk.sequence_occurrence_id is not None
                else None
            )
            if admitted_lease is not None:
                if (
                    self.sequence_admitted_chunks.get(admitted_lease) is not chunk
                    or admitted_lease in self.sequence_event_terminal_routes
                    or admitted_lease in self.sequence_playback_leases
                ):
                    return None
                if self._sequence_cursor_for_lease_locked(admitted_lease) is None:
                    self.sequence_playback_leases.add(admitted_lease)
                    return admitted_lease
            event = cursor.current_event
            if (
                cursor.state != StoryCursorState.LOCKED
                or event is None
                or not event.is_speech
                or (chunk.line_id is not None and chunk.line_id != event.line_id)
            ):
                return None
            line = self._canonical_sequence_line_locked(event.event_id)
            if line is None or (line.speaker, line.text) != (
                chunk.character,
                chunk.text,
            ):
                return None
            lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
            if lease in self.sequence_event_terminal_routes:
                return None
            try:
                cursor.begin_playback()
            except StoryCursorError:
                self.sequence_playback_leases.discard(lease)
                return None
            self.sequence_playback_leases.add(lease)
            candidate = cursor.deterministic_upcoming_visible_event()
            if candidate is not None and candidate.is_speech and candidate.line_id:
                successor = self._canonical_sequence_line_locked(candidate.event_id)
            self._publish_live_sequence_status()
        self._schedule_sequence_successor_prefetch(lease, successor)
        return lease

    def _schedule_sequence_successor_prefetch(
        self, owner_lease: SequenceEventLease, line: ChapterDialogue | None
    ) -> bool:
        backend = self.speech_backend
        executor = self.speech_executor
        can_generate = _live_materializer(backend) is not None
        can_reserve = bool(
            isinstance(backend, GeneratedAudioFallbackBackend)
            and backend.library is not None
        )
        if (
            line is None
            or executor is None
            or not isinstance(owner_lease, SequenceEventLease)
            or not (can_generate or can_reserve)
            or not line.line_id
            or not line.text_sha256
        ):
            return False
        key = (id(backend), owner_lease, line.line_id, line.text_sha256)
        with self.sequence_prefetch_lock:
            if key in self.sequence_prefetch_keys:
                return False
            self.sequence_prefetch_keys.add(key)
        try:
            executor.submit(
                self._prefetch_sequence_successor,
                key,
                backend,
                owner_lease,
                line,
            )
        except RuntimeError:
            with self.sequence_prefetch_lock:
                self.sequence_prefetch_keys.discard(key)
            return False
        return True

    def _prefetch_sequence_successor(
        self,
        key: tuple[object, ...],
        backend: SpeechBackend | GeneratedAudioFallbackBackend,
        owner_lease: SequenceEventLease,
        line: ChapterDialogue,
    ) -> str:
        started_at = monotonic()
        settings = self.settings
        with self.story_cursor_lock:
            authorized = bool(
                backend is self.speech_backend
                and settings is self.settings
                and self._sequence_cursor_for_lease_locked(owner_lease) is not None
                and self.game_focused
                and is_live_sequence_audio_mode(self.settings.live_sequence_mode)
            )
        if not authorized:
            outcome = "stale"
        else:
            try:
                outcome = self._prepare_sequence_successor_audio(backend, line)
            except Exception as error:
                outcome = "failed"
                self.error_handler(error)
        with self.story_cursor_lock:
            if outcome in {"reserved", "prepared"} and (
                backend is not self.speech_backend
                or settings is not self.settings
                or self._sequence_cursor_for_lease_locked(owner_lease) is None
                or not self.game_focused
            ):
                outcome = "stale"
            generation = (
                self.live_reader.active_generation
                if self.live_reader is not None
                else 0
            )
            plan = self.live_sequence_plan
            target = (
                None
                if plan is None or line.line_id is None
                else plan.event_for_line(line.line_id)
            )
        try:
            self.pipeline_event_handler(
                "sequence-successor-prefetch",
                generation,
                monotonic(),
                event_id=owner_lease.event_id,
                target_event_id=None if target is None else target.event_id,
                line_id=line.line_id,
                outcome=outcome,
                prefetch_ms=round((monotonic() - started_at) * 1000),
            )
        except Exception as error:
            self.error_handler(error)
        with self.sequence_prefetch_lock:
            self.sequence_prefetch_keys.discard(key)
        return outcome

    def _prepare_sequence_successor_audio(
        self,
        backend: SpeechBackend | GeneratedAudioFallbackBackend,
        line: ChapterDialogue,
    ) -> str:
        prepared: PreparedPlayback | None
        if isinstance(backend, GeneratedAudioFallbackBackend):
            if backend.reserve_generated_line_for_early_playback(line):
                return "reserved"
            route = backend.prepare_route(line.speaker, line.text, line_id=line.line_id)
            if not isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
                return "unavailable"
            prepared = route.prepared
            materialize = _live_materializer(backend)
        else:
            spoken_text, prepared = prepare_spoken_text(line.text, backend=backend)
            materialize = _live_materializer(backend)
            if prepared is None:
                if materialize is None:
                    raise TypeError("Live backend cannot materialize prepared audio")
                prepared = self._prepare_live_dialogue(
                    backend, line.speaker, spoken_text, line.line_id
                )
        audio = _materialize_live_audio(
            prepared, materialize, lambda: not self.game_focused
        )
        if audio is None:
            return "unavailable"
        return "prepared" if audio.generation_completed else "stale"

    def _materialize_live_route(self, route: object, chunk: SpeechChunk) -> object:
        if not self._live_sequence_audio_active():
            return route
        if isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
            prepared = route.prepared
        elif isinstance(route, PreparedPlayback):
            prepared = route
        else:
            return route
        audio = _materialize_live_audio(
            prepared,
            _live_materializer(self.speech_backend),
            lambda: (
                self.live_reader is not None
                and not self.live_reader.is_playback_current(chunk)
            ),
        )
        if audio is None or isinstance(prepared.payload, SilentPlayback):
            return route
        if isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
            return replace(
                route,
                prepared=audio,
                synthesis_ms=audio.synthesis_ms,
                first_audio_ms=audio.first_audio_ms,
                cache_source=audio.cache_source,
            )
        return audio

    def _finish_sequence_playback(
        self,
        lease: SequenceEventLease | None,
        outcome: PlaybackOutcome | None,
    ) -> bool:
        with self.story_cursor_lock:
            if not isinstance(lease, SequenceEventLease):
                return False
            cursor = self._sequence_cursor_for_lease_locked(lease)
            admitted_playback = (
                lease in self.sequence_playback_leases
                and lease in self.sequence_admitted_chunks
            )
            self.sequence_playback_leases.discard(lease)
            if not admitted_playback and (
                cursor is None or cursor.state != StoryCursorState.PLAYING
            ):
                return False
            successful = isinstance(outcome, PlaybackOutcome) and outcome.successful
            audible = bool(
                isinstance(outcome, PlaybackOutcome)
                and isinstance(outcome.first_audio_ms, (int, float))
                and not isinstance(outcome.first_audio_ms, bool)
            )
            terminal = successful or audible
            if terminal and isinstance(outcome, PlaybackOutcome):
                route = str(outcome.audio_source or "unknown")
                if cursor is None:
                    self.sequence_event_terminal_routes.setdefault(lease, route)
                elif not self._seal_sequence_route_locked(cursor, lease, route):
                    return False
            if cursor is None or cursor.state != StoryCursorState.PLAYING:
                return False
            output_changed = (
                outcome is not None and outcome.error_type is AudioDeviceChangedError
            )
            cursor.finish_playback(
                successful=successful,
                failure_reason="audio-output-changed"
                if output_changed
                else "playback-failed",
            )
            generation = (
                self.live_reader.active_generation
                if self.live_reader is not None
                else 0
            )
            self.pipeline_event_handler(
                "sequence-playback-state",
                generation,
                monotonic(),
                state=cursor.state.value,
                event_id=lease.event_id,
                line_id=cursor.snapshot().current_line_id,
                occurrence_id=lease.occurrence_id,
                terminal_route=(
                    self.sequence_event_terminal_routes.get(lease) if terminal else None
                ),
                outcome="interrupted"
                if output_changed
                else "completed"
                if successful
                else "failed",
            )
            self._publish_live_sequence_status()
            return successful

    def _canonical_observed_character(
        self,
        character: str | None,
        text: str | None = None,
        *,
        lease: _StoryObservationLease | None = None,
    ) -> str:
        original = str(character or "Narrator").strip() or "Narrator"
        if is_unattributed_speaker(original):
            return original
        with self.story_cursor_lock:
            lease = self._story_observation_lease_locked(lease)
            if lease.stale:
                return original
            if self._expected_sequence_prefix_line_locked() is not None:
                lease.owner = self._story_matching_owner_locked()
                return original
            owner_preloader = self.chapter_voice_preloader
            preloader = self._story_matching_snapshot_locked()
            owner = self._story_matching_owner_locked()
        try:
            canonical = self._canonical_character_from_story(preloader, original, text)
        except StoryMatchingCancelled:
            lease.stale = True
            return original
        with self.story_cursor_lock:
            if self._story_matching_owner_locked() != owner:
                lease.stale = True
                return original
            owner_preloader.current_match = preloader.current_match
            owner_preloader.last_resolution_diagnostics = (
                preloader.last_resolution_diagnostics
            )
            lease.owner = self._story_matching_owner_locked()
        return canonical

    def _canonical_character_from_story(
        self,
        preloader: ChapterVoicePreloader,
        original: str,
        text: str | None,
    ) -> str:
        canonicalize = getattr(preloader, "canonical_speaker", None)
        if callable(canonicalize):
            canonical = canonicalize(original)
            if isinstance(canonical, str) and normalize_character_name(
                canonical
            ) != normalize_character_name(original):
                original = canonical

        if text:
            resolve_by_text = getattr(
                preloader,
                "resolve_unique_prefix_by_text",
                None,
            )
            if callable(resolve_by_text):
                line = resolve_by_text(text)
                if line is not None and isinstance(line.speaker, str):
                    return line.speaker

        registry = getattr(self.voice_router, "registry", None)
        if registry is not None:
            canonical = registry.resolve_closest_character(
                original, minimum_similarity=0.86
            )
            if isinstance(canonical, str):
                return canonical

        return self._canonical_narrator_fallback_character(original)

    def _canonical_narrator_fallback_character(self, original: str) -> str:
        normalized = normalize_character_name(original)
        ranked = sorted(
            (
                SequenceMatcher(None, normalized, candidate).ratio(),
                candidate,
            )
            for candidate in self.narrator_fallback_speakers
            if len(normalized) >= 5 and len(candidate) >= 5
        )
        if ranked:
            best_score, best_key = ranked[-1]
            second_score = ranked[-2][0] if len(ranked) > 1 else 0.0
            if best_score >= 0.86 and best_score - second_score >= 0.08:
                return self.narrator_fallback_names.get(best_key, original)
        return original

    def _offer_unknown_speaker_mapping(
        self, character: str, text: str | None = None
    ) -> bool:
        if not self._speaker_requires_voice_decision(character, text):
            return False
        key = normalize_character_name(character)
        if key in self.pending_unknown_speakers:
            return False
        if key in self.reported_unknown_speakers:
            return False
        self.reported_unknown_speakers.add(key)
        self.pending_unknown_speakers.add(key)
        if self.unknown_speaker_handler is not None:
            self.unknown_speaker_handler(character.strip())
        else:
            self.status_handler(f"Using the narrator for {character.strip()}.")
        return False

    def _speaker_requires_voice_decision(
        self,
        character: str,
        text: str | None = None,
        *,
        live_preflight: bool = False,
    ) -> bool:
        key = normalize_character_name(character)
        if (
            not key
            or is_narrator(character)
            or self.voice_router is None
            or (text and not spoken_text_for_backend(text, self.speech_backend))
        ):
            return False
        assignments = getattr(self.voice_router.registry, "assignments", {})
        if isinstance(assignments, dict) and key in assignments:
            return False
        if self.voice_router.registry.resolve(character) is not None:
            return False
        if key in self.narrator_fallback_speakers and not live_preflight:
            return False
        resolved_route_check = getattr(
            self.speech_backend,
            "has_resolved_route_in_live_mode",
            None,
        )
        if (
            text
            and (live_preflight or self.is_live_running)
            and callable(resolved_route_check)
            and resolved_route_check(character, text) is True
        ):
            return False
        source_audio_check = getattr(
            self.speech_backend,
            "will_use_source_audio",
            None,
        )
        return not (
            text
            and callable(source_audio_check)
            and source_audio_check(character, text) is True
        )

    def _observation_needs_live_voice(self, character: str, text: str) -> bool:
        if not spoken_text_for_backend(text, self.speech_backend):
            return False
        check = getattr(self.speech_backend, "needs_live_voice_for_observation", None)
        return not (callable(check) and check(character, text) is False)

    def _prime_observed_voice(self, character: str, text: str | None = None) -> bool:
        if text and not self._observation_needs_live_voice(character, text):
            return False
        prime = getattr(self.speech_backend, "prime", None)
        if not callable(prime) or self.speech_executor is None:
            return False
        character = synthesis_character(character)
        key = normalize_character_name(character) or "narrator"
        registry = getattr(self.voice_router, "registry", None)
        if (
            key != "narrator"
            and registry is not None
            and registry.resolve(character) is None
        ):
            return False
        try:
            with self.voice_prime_lock:
                if self.shutdown_requested.is_set():
                    return False
                if key in self.primed_voice_keys:
                    return False
                future = self.speech_executor.submit(prime, character)
                self.primed_voice_keys.add(key)
                self.voice_prime_futures.add(future)
        except Exception as error:
            self._report_voice_prime_error(character, error)
            return False
        future.add_done_callback(partial(self._voice_prime_finished, character))
        return True

    def _prime_likely_chapter_voice(self, character: str, text: str) -> bool:
        if self.voice_router is None or not self._observation_needs_live_voice(
            character, text
        ):
            return False
        registry = getattr(self.voice_router, "registry", None)
        if registry is None:
            return False
        for recommendation in self.chapter_voice_preloader.recommend(character, text):
            voice = registry.resolve(recommendation)
            if voice is None:
                continue
            if self._prime_observed_voice(voice.character):
                return True
        return False

    def _voice_prime_finished(self, character: str, future: _ExecutorFuture) -> None:
        with self.voice_prime_lock:
            self.voice_prime_futures.discard(future)
        if future.cancelled():
            return
        try:
            future.result()
        except Exception as error:
            self._report_voice_prime_error(character, error)

    def _report_voice_prime_error(self, character: str, error: Exception) -> None:
        logging.getLogger(__name__).warning(
            "Optional live voice warm-up failed for %s; speech will prepare "
            "the voice if needed: %s",
            character,
            error,
            exc_info=error,
        )

    def _enqueue_dialog(
        self,
        character: str,
        text: str,
        *,
        anecdote: bool = False,
        document: ReadingDocument | None = None,
    ) -> bool:
        if self.shutdown_requested.is_set():
            return False
        reader = self.live_reader
        if document is not None:
            return isinstance(reader, LiveDialogReader) and reader.enqueue_document(
                document
            )
        if isinstance(reader, LiveDialogReader) and not reader.is_running:
            with self.diagnostic_lock:
                snapshot = self.last_diagnostic
            if (
                snapshot is not None
                and snapshot.image is not None
                and (snapshot.character, snapshot.text) == (character, text)
            ):
                from vntts.capture.provenance import CaptureProvenance

                provenance = snapshot.capture_provenance
                frame = CapturedDialogFrame(
                    snapshot.image,
                    snapshot.capture_ms or 0,
                    snapshot.ocr_regions,
                    CaptureProvenance(**provenance)
                    if isinstance(provenance, dict)
                    else None,
                )
                captured_at = (
                    frame.provenance.completed_monotonic if frame.provenance else None
                )
                with reader.state_lock:
                    reader.latest_frame = frame
                    reader.latest_frame_fingerprint = fingerprint_dialog_frame(frame)
                    reader.latest_frame_visible = dialog_glyphs_visible(frame)
                    reader.latest_frame_captured_at = captured_at
                    reader.frame_version += 1
                    reader._record_ocr_completion(
                        frame, reader.frame_version, captured_at
                    )
                    reader._record_route_observation(
                        frame, reader.frame_version, captured_at, "ocr"
                    )
            else:
                reader.observation_frame = None
        canonical_character = self._canonical_observed_character(character, text)
        resolved_line = self._resolve_early_indexed_dialogue(canonical_character, text)
        if resolved_line is not None:
            canonical_character, text = resolved_line.speaker, resolved_line.text
        decision = self._dialog_observed(canonical_character, text)
        if decision is False:
            return False
        if isinstance(decision, SilentDialogRoute):
            return True
        if isinstance(decision, tuple) and len(decision) == 2:
            routed_character, routed_text = decision
        else:
            routed_character, routed_text = canonical_character, text
        reader = self.live_reader
        if reader is None:
            return False
        if routed_character is None:
            routed_character = canonical_character
        if self.automatic_prepared_reading:
            preloader = self.chapter_voice_preloader
            match = preloader.current_match
            line_ids = (
                tuple(
                    row.line_id
                    for row in preloader.chapter_rows(match.chapter)
                    if row.line_id
                )
                if match
                else None
            )
            line, _method = preloader.resolve_complete_among(
                routed_character,
                routed_text,
                line_ids,
                update_context=False,
                prefer_synthesis=match is None,
                fully_observed_line_id=self._fully_observed_line_id(),
            )
            return reader.enqueue(
                routed_character,
                routed_text,
                line_id=line.line_id if line else None,
                one_shot=True,
                anecdote=anecdote,
            )
        return reader.enqueue(
            routed_character, routed_text, one_shot=True, anecdote=anecdote
        )

    def _current_canonical_occurrence_owned_locked(self) -> bool:
        cursor = self.story_cursor
        return bool(
            cursor is not None
            and self._live_sequence_audio_active()
            and cursor.state in {StoryCursorState.LOCKED, StoryCursorState.PLAYING}
            and self._canonical_sequence_line_locked(cursor.current_event_id)
            is not None
        )

    def _ocr_uncertain(
        self,
        result: OCRResult,
        minimum_confidence: float,
        *,
        observation_is_current: Callable[[], bool] | None = None,
    ) -> None:
        with ExitStack() as cleanup:
            with self.story_cursor_lock:
                reader = self.live_reader
                with reader.state_lock if reader is not None else nullcontext():
                    if (
                        observation_is_current is not None
                        and not observation_is_current()
                    ):
                        return
                    self.observation_serial += 1
                    self.indexed_current_recovery = None
                    transition_owned = (
                        self._dispatched_sequence_successor_locked() is not None
                    )
                    if not transition_owned:
                        self.sequence_prefix_dispatch_lease = None
                    if reader is not None and not transition_owned:
                        # Uncertain OCR cannot revoke speech admitted by a trusted frame.
                        reader.invalidate_observation()
                        chunk = reader.current_chunk or next(
                            iter(reader.speech_futures.values()), None
                        )
                        context = {} if chunk is None else reader._chunk_context(chunk)
                        context.pop("generation", None)
                        cleanup.callback(
                            reader._report_pipeline_event,
                            "observation-invalidated",
                            reader.active_generation,
                            monotonic(),
                            reason="ocr-uncertain",
                            ocr_confidence=result.confidence,
                            minimum_confidence=minimum_confidence,
                            speech_future_count=len(reader.speech_futures),
                            current_chunk_present=reader.current_chunk is not None,
                            suppressed_generation=reader.suppressed_generation,
                            **context,
                        )
        confidence = format_ocr_confidence(result.confidence, minimum_confidence)
        areas = (
            "the reading areas"
            if self.settings.discover_text_layouts
            else "the dialogue box"
        )
        self.status_handler(
            f"OCR uncertain: {confidence} (requires {minimum_confidence:g}%). "
            f"Waiting for readable text. Check {areas} if the text moved."
        )

    def _resolve_voice_label(self, character: str) -> str:
        return str(resolve_voice_label(self.voice_router, character))

    def _is_game_focused(self) -> bool:
        return (
            self.settings.capture_mode == "window"
            and self.capture_target is not None
            and self.capture_target.is_focused()
        )

    def _is_live_capture_available(self) -> bool:
        if self.settings.capture_mode == "screen":
            return isinstance(
                self.capture_target, DisplayCaptureTarget
            ) and not isinstance(self.capture_target, WindowCaptureTarget)
        return self._is_game_focused()

    def _live_auto_advance_callback(self) -> Callable[[], object] | None:
        if not self.settings.auto_advance_enabled or not auto_advance_allowed(
            self.settings.capture_mode,
            self.settings.live_sequence_mode,
        ):
            return None
        if self.settings.live_sequence_mode == "audio-auto":
            if not self._live_sequence_audio_active():
                return None
            return self._sequence_auto_advance_dialog
        return self._auto_advance_dialog

    def _sequence_auto_advance_dialog(
        self, *, retry_lease: SequenceEventLease | None = None
    ) -> AutoAdvanceAttempt:
        with self.story_cursor_lock:
            cursor = self.story_cursor
            if (
                cursor is None
                or self.settings.live_sequence_mode != "audio-auto"
                or (retry_lease is None and not cursor.can_auto_advance)
            ):
                return AutoAdvanceAttempt(False, "cursor-not-auto-advance-eligible")
            event = cursor.current_event
            if event is None:
                return AutoAdvanceAttempt(False, "cursor-not-auto-advance-eligible")
            lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
            if lease not in self.sequence_event_terminal_routes:
                return AutoAdvanceAttempt(False, "event-route-not-terminal")
            if retry_lease is not None:
                if (
                    lease != retry_lease
                    or lease != self.sequence_prefix_dispatch_lease
                    or lease not in self.sequence_advance_leases
                    or cursor.state != StoryCursorState.WAITING_TRANSITION
                ):
                    return AutoAdvanceAttempt(False, "dispatch-lease-not-current")
            elif lease in self.sequence_advance_leases:
                return AutoAdvanceAttempt(False, "event-advance-already-dispatched")
            if self.sequence_prefix_confirmation_event_id == cursor.current_event_id:
                return AutoAdvanceAttempt(False, "visual-wait")
            if not self._is_game_focused():
                return AutoAdvanceAttempt(False, "focus-wait")
            reader = self.live_reader
            visual_guard = self._reader_visual_dispatch_guard(reader)
            with reader.state_lock if reader is not None else nullcontext():
                refusal = self._reader_auto_advance_refusal_locked(reader)
                if refusal is not None:
                    return refusal
                if not visual_guard():
                    return AutoAdvanceAttempt(False, "visual-wait")
                advanced = self._auto_advance_dialog(focus_verified=True)
                if not advanced:
                    return (
                        advanced
                        if isinstance(advanced, AutoAdvanceAttempt)
                        else AutoAdvanceAttempt(False, "dispatch-disabled")
                    )
            attempt = (
                replace(advanced, requires_cursor_confirmation=True)
                if isinstance(advanced, AutoAdvanceAttempt)
                else AutoAdvanceAttempt(
                    True, "dispatched", requires_cursor_confirmation=True
                )
            )
            if retry_lease is not None:
                # This press belongs to the transition already in flight.
                return attempt
            self.sequence_advance_leases.add(lease)
            try:
                snapshot = cursor.dispatch_advance()
            except StoryCursorError:
                cursor.desynchronize("advance-dispatched-without-cursor-transition")
                self._publish_live_sequence_status()
                return AutoAdvanceAttempt(False, "cursor-dispatch-failed")
            self.sequence_prefix_dispatch_lease = lease
            generation = (
                self.live_reader.active_generation
                if self.live_reader is not None
                else 0
            )
            self.pipeline_event_handler(
                "sequence-key-dispatch-authorized",
                generation,
                monotonic(),
                event_id=snapshot.current_event_id,
                line_id=snapshot.current_line_id,
                occurrence_id=lease.occurrence_id,
                next_event_count=len(snapshot.expected_successor_ids),
                dispatch_id=advanced.dispatch_id
                if isinstance(advanced, AutoAdvanceAttempt)
                else None,
            )
            self._publish_live_sequence_status()
            successor = cursor.deterministic_visual_successor()
            if (
                event.is_speech
                and successor is not None
                and successor.is_speech
                and successor.control != "manual"
            ):
                return replace(
                    attempt,
                    retry=partial(
                        self._sequence_auto_advance_dialog, retry_lease=lease
                    ),
                )
            return attempt

    def _reader_visual_dispatch_guard(
        self, reader: LiveDialogReader | None
    ) -> Callable[[], bool]:
        if reader is None or reader.require_visible_auto_advance is not True:
            return lambda: True
        with reader.state_lock:
            latest, routed = reader.latest_frame, reader.routed_frame
            run_id = reader.run_id
            version, epoch = reader.frame_version, reader.frame_route_epoch
        same = False
        if latest is not None and routed is not None:
            try:
                same = reader.frame_equivalent(routed, latest)
            except Exception as error:
                same = False
                self.error_handler(error)
        return lambda: bool(
            same
            and latest is not None
            and routed is not None
            and reader.latest_frame_visible
            and reader.run_id == run_id
            and reader.frame_version == version
            and reader.frame_route_epoch == epoch
            and reader.latest_frame is latest
            and reader.routed_frame is routed
        )

    @staticmethod
    def _reader_auto_advance_refusal_locked(
        reader: LiveDialogReader | None,
    ) -> AutoAdvanceAttempt | None:
        if reader is None:
            return None
        if reader.observation_uncertain is True:
            return AutoAdvanceAttempt(False, "visual-wait")
        if (
            isinstance(reader, LiveDialogReader)
            and not reader.layout_navigation_allowed()
        ):
            return AutoAdvanceAttempt(False, "layout-navigation-disabled")
        if (
            reader.paused is True
            or reader.emergency_stopped is True
            or reader.is_shutting_down is True
            or reader.stop_event.is_set() is True
            or reader.suppressed_generation == reader.active_generation
        ):
            return AutoAdvanceAttempt(False, "reading-control-barrier")
        return None

    def _auto_advance_dialog(
        self, *, focus_verified: bool = False
    ) -> bool | AutoAdvanceAttempt:
        if (
            not self.settings.auto_advance_enabled
            or not auto_advance_allowed(
                self.settings.capture_mode,
                self.settings.live_sequence_mode,
            )
            or (not focus_verified and not self._is_game_focused())
        ):
            return False
        reader = None if focus_verified else self.live_reader
        visual_guard = self._reader_visual_dispatch_guard(reader)
        with reader.state_lock if reader is not None else nullcontext():
            refusal = self._reader_auto_advance_refusal_locked(reader)
            if refusal is not None:
                return refusal
            if not visual_guard():
                return AutoAdvanceAttempt(False, "visual-wait")
            attempt = self._send_advance_input()
            if focus_verified:
                return attempt
            return replace(attempt, retry=self._auto_advance_dialog)

    def _input_focus_diagnostics(self, prefix: str) -> dict[str, object]:
        try:
            target = self.capture_target
            if target is None:
                return {}
            probe = getattr(target, "input_focus_snapshot", None)
            if not callable(probe):
                return {}
            return {f"{prefix}_{key}": value for key, value in probe().items()}
        except Exception as error:
            return {f"{prefix}_focus_error_type": type(error).__name__}

    def _send_advance_input(self) -> AutoAdvanceAttempt:
        reader = self.live_reader
        generation = reader.active_generation if reader is not None else 0
        dispatch_id = uuid4().hex
        origin = (
            reader._advance_input_origin
            if isinstance(reader, LiveDialogReader)
            else "automatic"
        )
        context: dict[str, object] = {
            "dispatch_id": dispatch_id,
            "input_origin": origin,
        }
        cursor = self.story_cursor
        if cursor is not None:
            context.update(
                event_id=cursor.current_event_id, occurrence_id=cursor.occurrence_id
            )
            event = cursor.current_event
            if event is not None:
                context["line_id"] = event.line_id
        elif (
            isinstance(reader, LiveDialogReader)
            and reader.last_spoken_chunk is not None
            and reader.last_spoken_chunk.generation == generation
        ):
            context["line_id"] = reader.last_spoken_chunk.line_id

        def report(details: dict[str, object]) -> None:
            details = {**context, **details, **self._input_focus_diagnostics("after")}
            occurred_at = optional_finite_number(details.get("completed_monotonic"))
            if occurred_at is None:
                occurred_at = monotonic()
            if isinstance(reader, LiveDialogReader):
                reader._report_pipeline_event(
                    "key-input", generation, occurred_at, **details
                )
            else:
                self.pipeline_event_handler(
                    "key-input", generation, occurred_at, **details
                )

        if isinstance(reader, LiveDialogReader):
            frame = reader.latest_frame
            if (
                isinstance(frame, CapturedDialogFrame)
                and frame.layout_kind == "anecdote"
            ):
                target = self.capture_target
                if not self.settings.detect_anecdotes or not isinstance(
                    target, WindowCaptureTarget
                ):
                    return AutoAdvanceAttempt(False, "layout-navigation-disabled")
                window = target.selected_window or target.last_window
                if window is None or not is_reverse1999_window("window", window.title):
                    click = ClickContinueResult(False, "click-game-window-mismatch")
                elif (
                    frame.provenance is None
                    or frame.canonical_image is None
                    or frame.continue_point is None
                ):
                    click = ClickContinueResult(False, "click-incomplete-frame")
                else:
                    click = click_continue(
                        target,
                        frame.provenance,
                        frame.continue_point,
                        content_size=frame.canonical_image.size,
                    )
                report(
                    {
                        "input_method": "anecdote-click",
                        "dispatched": click.dispatched,
                        "reason": click.reason,
                        "retryable_before_dispatch": click.retryable,
                    }
                )
                return AutoAdvanceAttempt(
                    click.dispatched,
                    click.reason,
                    dispatch_id,
                    retryable_before_dispatch=click.retryable,
                )
        advanced = DialogueAdvancer(
            self.settings.auto_advance_key,
            diagnostic_handler=report,
            diagnostic_probe=lambda: self._input_focus_diagnostics("before"),
        ).advance()
        return AutoAdvanceAttempt(
            bool(advanced),
            "dispatched" if advanced else "dispatch-disabled",
            dispatch_id,
        )

    def _initialize_live_sequence_state(self) -> None:
        self.sequence_admitted_chunks: dict[SequenceEventLease, SpeechChunk] = {}
        self.sequence_playback_leases: set[SequenceEventLease] = set()
        self.last_sequence_prefix_gate = None
        self.indexed_current_recovery = None
        self.observation_serial = 0
        self.story_cursor_lock = RLock()
        self.live_sequence_plan = None
        self.story_cursor = None
        self.explicit_sequence_anchor_pending = False
        self.sequence_prefix_confirmation_event_id = None
        self._load_live_sequence_plan()

    def _possible_anecdote_action(self, completed: SpeechChunk | None) -> str | None:
        if completed is None or self.anecdote_script is None:
            return None
        hints = self.anecdote_script.hints
        with self.story_cursor_lock:
            preloader = self.chapter_voice_preloader.matching_snapshot()
        candidates = preloader.equivalent_speech_candidates(
            completed.character, completed.text
        )
        actions = {hints[row.line_id] for row in candidates if row.line_id in hints}
        return f"Possible action. {actions.pop()}" if len(actions) == 1 else None

    def _anecdote_notice(
        self, reader: LiveDialogReader, generation: int, state: str
    ) -> bool:
        if not self.settings.detect_anecdotes:
            return False
        with reader.state_lock:
            session = reader.reading_session
            if (
                session is None
                or session.layout_id != "anecdote"
                or generation != reader.active_generation
            ):
                return False
            line_id = session.tracker.canonical_line_id
            completed = session.completed_anecdote(generation)
        hints = self.anecdote_script.hints if self.anecdote_script else {}
        hint = hints.get(line_id or "")
        if (
            state in ("interaction", "failed", "successor-unavailable")
            and not line_id
            and hints
            and completed is not None
        ):
            # Identical headings can precede both text and an illustration.
            # Only suggest a gesture after a stall. Never bind a branch to it.
            hint = self._possible_anecdote_action(completed)
        if state in ("dispatched", "dialogue-hidden", "waiting") and not hint:
            self.status_handler("Waiting for the next anecdote entry.")
            return True
        if state == "blocked":
            message = "Could not click the current entry safely. Continue manually in the game."
        elif state in (
            "dispatched",
            "dialogue-hidden",
            "waiting",
            "failed",
            "successor-unavailable",
            "interaction",
        ):
            message = (
                hint
                or "Check for a choice or highlighted object, or continue manually in the game."
            )
        else:
            return False
        notice = message + " Reading resumes with the next entry."
        reader.set_reading_notice(
            generation,
            notice,
            announce=(
                partial(self._speak_with_live_backend, "Narrator", message)
                if self.settings.speak_anecdote_hints
                else None
            ),
        )
        return True

    def _auto_advance_state_changed(
        self,
        state: str,
        _generation: int,
        _attempt: object,
        *,
        session_id: str | None = None,
    ) -> None:
        if session_id is not None and session_id != self.live_reader_session_id:
            return
        with self.story_cursor_lock:
            awaiting_manual_boundary = bool(
                self.story_cursor is not None
                and self.story_cursor.deterministic_manual_successor() is not None
            )
        reader = self.live_reader
        if isinstance(reader, LiveDialogReader):
            if self._anecdote_notice(reader, _generation, state):
                return
            key = auto_advance_key_labels[self.settings.auto_advance_key]
            notices = {
                "failed": (
                    "Make the in-game choice. Reading resumes with the next dialogue."
                    if awaiting_manual_boundary
                    else f"Same line still visible? Advance manually with {key} in the game."
                ),
                "successor-unavailable": "The next line was not identified. Read once or advance manually in the game.",
                "blocked": "Story position needs attention. Open Reading to resynchronize.",
            }
            if state in notices:
                reader.set_reading_notice(_generation, notices[state])
        messages = {
            "focus-wait": "Auto advance is waiting; focus the selected game window",
            "dialogue-hidden": AUTO_ADVANCE_HIDDEN_STATUS,
            "typing": "The game advanced; waiting for the next line to finish typing",
            "recognition-wait": "The game image changed; waiting to identify the next dialogue",
            "successor-unavailable": "The game image changed but the next dialogue is unavailable; read the current line or continue manually",
            "visual-wait": "Auto advance is waiting for the current line to finish rendering",
            "blocked": "Auto advance was blocked because the current cursor event no longer owns one safe automatic transition. Resynchronize manually.",
            "confirmed": AUTO_ADVANCE_CONFIRMED_STATUS,
        }
        if state in messages:
            self.status_handler(messages[state])
        elif state == "preparation-failed":
            self._report_preparation_failure(_generation)
        elif state == "dispatched":
            self.status_handler(
                "Auto advance key sent; a choice/manual boundary is next. Make the "
                "in-game decision; reading resumes with the next dialogue."
                if awaiting_manual_boundary
                else AUTO_ADVANCE_DISPATCHED_STATUS
            )
        elif state == "waiting":
            self.status_handler(
                "A choice/manual boundary is waiting for your in-game decision; no "
                "second key will be sent."
                if awaiting_manual_boundary
                else "Auto advance is continuing to wait for the next line."
            )
        elif state == "failed":
            self.status_handler(
                "The expected choice/manual transition was not confirmed; no second "
                "key was sent. Make the decision; reading is still watching for the "
                "next dialogue."
                if awaiting_manual_boundary
                else "No change confirmed after two attempts. Advance manually "
                "only if the same line is still visible."
                if _attempt == 2
                else "The next line was not confirmed. Advance manually only if "
                "the same line is still visible."
            )

    def _report_preparation_failure(self, generation: int) -> None:
        reader = self.live_reader
        if reader is None:
            return
        with reader.state_lock:
            if (
                generation == reader.active_generation
                and generation == reader.auto_advance_blocked_generation
            ):
                reader.set_reading_notice(
                    generation,
                    "This line could not be prepared. Open Reading to check readiness or restart reading.",
                )
                self.status_handler(
                    "Audio preparation failed after retry; this dialogue was not played. "
                    "Check Support and logs, or restart reading to retry."
                )

    def _capture_state_changed(self, focused: bool, interval_seconds: float) -> None:
        lost_focus = self.game_focused and not focused
        regained_focus = not self.game_focused and focused
        self.game_focused = focused
        self.capture_interval_ms = interval_seconds * 1000
        with self.diagnostic_lock:
            snapshot = self.last_diagnostic
            if snapshot is not None:
                snapshot = replace(
                    snapshot,
                    capture_interval_ms=self.capture_interval_ms,
                    game_focused=self.game_focused,
                )
                self.last_diagnostic = snapshot
        if snapshot is not None:
            self.diagnostic_handler(snapshot)
        blocked_reason = None
        reader = self.live_reader
        if isinstance(reader, LiveDialogReader):
            with reader.state_lock:
                if reader.auto_advance_blocked_generation == reader.active_generation:
                    blocked_reason = reader.auto_advance_block_reason
        if lost_focus:
            with self.story_cursor_lock:
                self.sequence_prefix_dispatch_lease = None
            focus_status = (
                FOCUS_LOST_WITH_ADVANCE
                if self.settings.auto_advance_enabled
                else FOCUS_LOST
            )
            self.status_handler(
                focus_status + (f". {blocked_reason}" if blocked_reason else "")
            )
        elif regained_focus:
            focus_status = (
                FOCUS_RESTORED_PAUSED
                if reader is not None and reader.playback_pause.is_paused()
                else FOCUS_RESTORED
            )
            self.status_handler(blocked_reason or focus_status)

    def _publish_diagnostic(
        self,
        snapshot: DiagnosticSnapshot,
        route_metrics: _DiagnosticRouteMetrics | None = None,
        audio_source: str | None = None,
        *,
        notify: bool = True,
    ) -> DiagnosticSnapshot:
        reader = self.live_reader
        pipeline_metrics = None if reader is None else reader.get_pipeline_metrics()
        with self.diagnostic_lock:
            snapshot = self._diagnostic_with_current_state(
                snapshot, pipeline_metrics, route_metrics, audio_source
            )
            self.last_diagnostic = snapshot
        if notify:
            self.diagnostic_handler(snapshot)
        return snapshot

    def _diagnostic_with_current_state(
        self,
        snapshot: DiagnosticSnapshot,
        pipeline_metrics: LivePipelineMetrics | None,
        route_metrics: _DiagnosticRouteMetrics | None,
        audio_source: str | None,
    ) -> DiagnosticSnapshot:
        snapshot = replace(
            snapshot,
            capture_interval_ms=self.capture_interval_ms,
            game_focused=self.game_focused,
            speech_queue_depth=(
                pipeline_metrics.speech_queue_depth if pipeline_metrics else 0
            ),
            max_speech_queue_depth=(
                pipeline_metrics.max_speech_queue_depth if pipeline_metrics else 0
            ),
        )
        if route_metrics is not None:
            snapshot = replace(
                snapshot,
                synthesis_ms=route_metrics.synthesis_ms,
                playback_ms=(
                    route_metrics.playback_ms
                    if isinstance(route_metrics, PlaybackOutcome)
                    else snapshot.playback_ms
                ),
                last_first_audio_ms=(
                    route_metrics.first_audio_ms
                    if isinstance(route_metrics, PlaybackOutcome)
                    else snapshot.last_first_audio_ms
                ),
                cache_source=route_metrics.cache_source,
                audio_source=audio_source
                or route_metrics.audio_source
                or "Not selected",
            )
        return snapshot

    def _prepare_live_chunk(self, chunk: SpeechChunk) -> object:
        prepared = None
        one_shot_reader = self.live_reader
        cancellation = None
        if chunk.one_shot and one_shot_reader is not None:
            # The previous live capture workers still own their set stop_event.
            cancellation = _ChunkCancellation(
                lambda: (
                    self.shutdown_requested.is_set()
                    or self.live_reader is not one_shot_reader
                    or not one_shot_reader.is_playback_current(chunk)
                )
            )
        cancellation_token = _chunk_cancellation.set(cancellation)
        anecdote_token = _anecdote_speech.set(chunk.anecdote)
        try:
            prepare_route = getattr(self.speech_backend, "prepare_route", None)
            prepare_playback = getattr(self.speech_backend, "prepare_playback", None)
            if callable(prepare_route):
                prepared = (
                    prepare_route(
                        chunk.character,
                        chunk.text,
                        line_id=chunk.line_id,
                        resolve_unidentified=not self.automatic_prepared_reading,
                        prepared_audio=chunk.prepared_audio,
                        first_observed_at=(
                            None if chunk.explicit_replay else chunk.first_observed_at
                        ),
                    )
                    if isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
                    else prepare_route(chunk.character, chunk.text)
                )
            elif callable(prepare_playback):
                spoken_text, prepared = prepare_spoken_text(
                    chunk.text, backend=self.speech_backend
                )
                if prepared is None:
                    prepared = self._prepare_live_dialogue(
                        cast(SpeechBackend, self.speech_backend),
                        chunk.character,
                        spoken_text,
                        chunk.line_id,
                    )
            else:
                raise TypeError("Speech backend does not implement prepare_playback()")
            prepared = self._materialize_live_route(prepared, chunk)
            reader = self.live_reader
            if not self.shutdown_requested.is_set() and (
                reader is None or reader.is_playback_current(chunk)
            ):
                if not self._has_resolved_dialogue_voice(prepared):
                    self._offer_unknown_speaker_mapping(chunk.character, chunk.text)
            try:
                announcement, announced_speaker = self._prepare_speaker_announcement(
                    chunk, prepared
                )
                if isinstance(announcement, LiveTTSRoute):
                    materialized_announcement = self._materialize_live_route(
                        announcement,
                        chunk,
                    )
                    if not isinstance(materialized_announcement, LiveTTSRoute):
                        raise TypeError("Speaker announcement route was not preserved")
                    announcement = materialized_announcement
            except Exception as error:
                announcement, announced_speaker = None, None
                self._report_speaker_announcement_error(error)
            self.last_audio_source_description = self._describe_audio_source(prepared)
            trace = self._build_audio_route_trace(chunk, prepared)
            self.last_audio_route_trace = trace
            try:
                self.route_trace_handler(trace)
            except Exception as error:
                self.error_handler(error)
            self._record_pipeline_route(chunk, trace)
            self._publish_live_sequence_status()
            if (
                isinstance(prepared, LiveTTSRoute)
                and prepared.trace.match_result == "no-match"
                and prepared.trace.line_id is None
                and chunk.line_id is None
                and not chunk.explicit_replay
                and self.live_reader is not None
            ):
                self.live_reader.allow_unheard_replacement(chunk)
            return (
                PreparedLiveChunkRoutes(
                    prepared,
                    speaker_announcement=announcement,
                    announced_speaker=announced_speaker,
                )
                if announcement is not None
                else prepared
            )
        finally:
            _anecdote_speech.reset(anecdote_token)
            _chunk_cancellation.reset(cancellation_token)
            self._refresh_diagnostic_metrics(
                _diagnostic_route_metrics(prepared),
                self._describe_audio_source(prepared) if prepared is not None else None,
            )

    def _play_live_chunk(self, chunk: SpeechChunk, audio: object) -> bool:
        reader = self.live_reader
        if reader is None:
            return False
        sequence_lease = (
            None if chunk.explicit_replay else self._begin_sequence_playback(chunk)
        )
        if self._live_sequence_playback_suppressed(reader, chunk, sequence_lease):
            return False
        announcement_interruption = None
        if isinstance(audio, PreparedLiveChunkRoutes):
            if (
                audio.speaker_announcement is not None
                and audio.announced_speaker is not None
            ):
                try:
                    announcement_outcome = self._play_speaker_announcement(
                        chunk,
                        audio.speaker_announcement,
                        audio.announced_speaker,
                    )
                    if announcement_outcome.error_type is AudioDeviceChangedError:
                        announcement_interruption = PlaybackOutcome(
                            PlaybackStatus.INTERRUPTED,
                            None,
                            error_type=AudioDeviceChangedError,
                        )
                except Exception as error:
                    self._report_speaker_announcement_error(error)
            audio = audio.dialogue
            if announcement_interruption is None and not reader.wait_until_playable(
                chunk
            ):
                self._finish_sequence_playback(sequence_lease, None)
                return False
        source = self._describe_audio_source(audio)
        source_audio_lead_seconds = float(
            getattr(audio, "source_audio_lead_seconds", 0.0) or 0.0
        )
        source_audio_lead_deadline = getattr(audio, "source_audio_lead_deadline", None)
        if source_audio_lead_deadline is not None:
            source_audio_lead_seconds = max(
                0.0, source_audio_lead_deadline - monotonic()
            )
        source_audio_lead_ms = (
            round(source_audio_lead_seconds * 1000)
            if source_audio_lead_seconds > 0
            else None
        )
        self.last_audio_source_description = source
        self.status_handler(f"Audio source for {chunk.character}: {source}")
        self._guard_original_audio_completion(reader, chunk, audio)
        playback_started = monotonic()
        outcome = None
        context_token = audio_lifecycle_context.set(
            {
                "session_id": self.live_reader_session_id,
                **(
                    {"run_id": chunk.run_id or reader.run_id}
                    if isinstance(chunk.run_id or getattr(reader, "run_id", None), str)
                    else {}
                ),
                "playback_id": chunk.playback_id,
                "capture_id": chunk.capture_id,
                "generation": chunk.generation,
                "chunk_id": chunk.chunk_id,
            }
        )

        part = chunk.dialogue_part
        history_entry: DialogueHistoryEntry | None = None

        def record_dialogue_start() -> None:
            nonlocal history_entry
            if not reader.record_playback_start(chunk):
                return
            if part is None:
                return
            generation, ordinal = part
            history_entry = self.history.add(
                chunk.character,
                chunk.text,
                utterance=(chunk.run_id or reader.run_id, generation),
                ordinal=ordinal,
            )

        try:
            with (
                replay_audio_capture_context.set(part is not None),
                observe_playback_start(record_dialogue_start),
            ):
                outcome = announcement_interruption or self._dispatch_live_playback(
                    reader, chunk, audio
                )
            if (
                history_entry is not None
                and part is not None
                and outcome.replay_audio is not None
            ):
                self.history.retain_audio(
                    history_entry.id, part[1], outcome.replay_audio
                )
            if outcome.successful and not reader.wait_until_playable(chunk):
                outcome = replace(outcome, status=PlaybackStatus.INTERRUPTED)
            result = outcome.successful
            output_interrupted = (
                outcome.error_type is AudioDeviceChangedError
                and reader.mark_output_interrupted(chunk)
            )
            if output_interrupted:
                self.status_handler(OUTPUT_CHANGED)
            audible = isinstance(
                outcome.first_audio_ms, (int, float)
            ) and not isinstance(outcome.first_audio_ms, bool)
            if (
                not result
                and not chunk.explicit_replay
                and not (chunk.anecdote and output_interrupted)
            ):
                reader.block_auto_advance_for_generation(
                    chunk.generation,
                    "Playback was interrupted; retry or wait for a new dialogue",
                )
            if (
                (result or audible)
                and not chunk.explicit_replay
                and (
                    self._live_sequence_audio_active()
                    or isinstance(
                        audio,
                        (
                            GeneratedAudioRoute,
                            PendingGeneratedAudioRoute,
                            SourceAudioRoute,
                            PreparedGeneratedAudio,
                            PreparedSourceAudioPassThrough,
                            AudioEventOmissionRoute,
                        ),
                    )
                )
            ):
                reader.seal_generation(chunk.generation)
            underflowed = outcome.underflowed
            generation_limited = outcome.generation_limited
            self._report_live_playback_outcome(chunk, outcome, source_audio_lead_ms)
            onset = outcome.onset_observation(playback_started)
            if onset is not None:
                reader.record_first_pcm(onset[0], provenance=onset[1], chunk=chunk)
            if outcome.status is PlaybackStatus.FAILED:
                raise_playback_failure(outcome)
            if generation_limited:
                self.status_handler(
                    "MOSS stopped at the dialogue safety limit; the line was not "
                    "cached. Auto advance remains safe after playback completes."
                )
            self._observe_live_playback_backpressure(underflowed)
            return bool(result)
        finally:
            audio_lifecycle_context.reset(context_token)
            self._finish_sequence_playback(sequence_lease, outcome)
            self._refresh_diagnostic_metrics(outcome, source)

    def _guard_original_audio_completion(
        self, reader: LiveDialogReader, chunk: SpeechChunk, audio: object
    ) -> None:
        if not chunk.explicit_replay and (
            (
                isinstance(audio, SourceAudioRoute)
                and audio.prepared.completion_seconds is None
            )
            or (
                isinstance(audio, PreparedSourceAudioPassThrough)
                and audio.completion_seconds is None
            )
        ):
            source_audio = (
                audio.prepared if isinstance(audio, SourceAudioRoute) else audio
            )
            reason = (
                f"Auto advance paused for original game audio line {source_audio.line_id}: "
                "completion timing is unavailable. Wait for the original game voice "
                "to finish, then advance manually in the game."
            )
            if reader.block_auto_advance_for_generation(
                chunk.generation,
                reason,
            ):
                reader.set_reading_notice(
                    chunk.generation,
                    "Wait for the original game voice to finish, then advance manually.",
                )
                self.status_handler(reason)

    def _live_sequence_playback_suppressed(
        self,
        reader: LiveDialogReader,
        chunk: SpeechChunk,
        sequence_lease: SequenceEventLease | None,
    ) -> bool:
        if (
            chunk.explicit_replay
            or not self._live_sequence_audio_active()
            or chunk.line_id is None
            or sequence_lease is not None
        ):
            return False
        self.pipeline_event_handler(
            "sequence-playback-suppressed",
            reader.active_generation,
            monotonic(),
            line_id=chunk.line_id,
            reason="cursor-does-not-own-unplayed-line",
            outcome="suppressed",
        )
        self.status_handler(
            f"Duplicate or stale canonical audio suppressed: {chunk.line_id}"
        )
        return True

    def _live_playback_guard(
        self, reader: LiveDialogReader, chunk: SpeechChunk, audio: object
    ) -> bool:
        if not reader.is_playback_current(chunk):
            return False
        if not isinstance(
            audio,
            (
                SourceAudioRoute,
                PreparedSourceAudioPassThrough,
                PendingGeneratedAudioRoute,
            ),
        ):
            return True
        return self._live_visible_occurrence_current(reader, chunk)

    def _live_visible_occurrence_current(
        self, reader: LiveDialogReader, chunk: SpeechChunk
    ) -> bool:
        if chunk.sequence_event_id is None or chunk.sequence_occurrence_id is None:
            return reader.active_generation == chunk.generation
        with self.story_cursor_lock:
            return (
                self._sequence_cursor_for_lease_locked(
                    SequenceEventLease(
                        chunk.sequence_event_id, chunk.sequence_occurrence_id
                    )
                )
                is not None
            )

    def _dispatch_live_playback(
        self, reader: LiveDialogReader, chunk: SpeechChunk, audio: object
    ) -> PlaybackOutcome:
        play_route = getattr(self.speech_backend, "play_route", None)
        play_prepared = getattr(self.speech_backend, "play_prepared", None)
        outcome = None
        pending_dispatched = False

        def playback_guard() -> bool:
            if pending_dispatched:
                return reader.is_playback_current(chunk)
            return self._live_playback_guard(reader, chunk, audio)

        def record_audio(route: object) -> None:
            prepared = (
                route.prepared
                if isinstance(route, (LiveFallbackRoute, LiveTTSRoute))
                else route
            )
            voice = (
                prepared.voice_label if isinstance(prepared, PreparedPlayback) else None
            )
            if (
                not voice
                and isinstance(prepared, PreparedPlayback)
                and not isinstance(
                    prepared.payload,
                    (
                        PreparedGeneratedAudio,
                        PreparedSourceAudioPassThrough,
                        SilentPlayback,
                    ),
                )
            ):
                role = (
                    route.decision.requested_voice_character
                    if isinstance(route, LiveFallbackRoute)
                    else chunk.character
                )
                try:
                    voice = self._resolve_voice_label(role)
                except OSError, VoiceManifestError:
                    # Looking up a display name must not interrupt prepared audio.
                    voice = None
            reader.set_playback_audio(
                chunk, self._describe_audio_source(route), voice or ""
            )

        def pending_dispatch(route: RouteDecision) -> bool:
            nonlocal pending_dispatched
            if not playback_guard():
                return False
            pending_dispatched = True
            record_audio(route)
            return True

        try:
            if not isinstance(audio, PendingGeneratedAudioRoute):
                record_audio(audio)
            if isinstance(audio, RouteDecision):
                if callable(play_route):
                    if isinstance(audio, PendingGeneratedAudioRoute):
                        outcome = play_route(
                            audio,
                            playback_guard=playback_guard,
                            on_playback_dispatch=pending_dispatch,
                        )
                    else:
                        outcome = play_route(
                            audio,
                            playback_guard=playback_guard,
                        )
            if (
                outcome is None
                and callable(play_prepared)
                and isinstance(audio, PreparedPlayback)
            ):
                if isinstance(audio.payload, SilentPlayback):
                    outcome = outcome_for_prepared(
                        audio,
                        PlaybackStatus.COMPLETED
                        if playback_guard()
                        else PlaybackStatus.INTERRUPTED,
                        0.0,
                    )
                else:
                    outcome = play_voice_sequence(
                        audio,
                        lambda part: play_prepared(part, playback_guard=playback_guard),
                        playback_guard,
                    )
        except PcmAdmissionRejected:
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        if outcome is None:
            raise TypeError("Speech backend does not implement typed playback")
        if not isinstance(outcome, PlaybackOutcome):
            raise TypeError("Speech backend returned an untyped playback outcome")
        if (
            outcome.status is PlaybackStatus.FAILED
            and outcome.error_type is PcmAdmissionRejected
        ):
            outcome = replace(
                outcome, status=PlaybackStatus.INTERRUPTED, error=None, error_type=None
            )
        return outcome

    def _report_live_playback_outcome(
        self,
        chunk: SpeechChunk,
        outcome: PlaybackOutcome,
        source_audio_lead_ms: int | None,
    ) -> None:
        playback_telemetry = {
            "outcome": outcome.status.value,
            "underflowed": outcome.underflowed,
            "generation_limited": outcome.generation_limited,
            "synthesis_ms": outcome.synthesis_ms,
            "playback_ms": outcome.playback_ms,
            "first_audio_ms": outcome.first_audio_ms,
            "onset_provenance": (
                outcome.onset_provenance
                if outcome.first_audio_at is not None
                else "estimated"
                if outcome.first_audio_ms is not None
                else "unobserved"
            ),
            "end_provenance": outcome.end_provenance,
            "measurement": "software-output; physical-onset-unobserved",
            "cache_source": outcome.cache_source,
            "effective_source": outcome.audio_source,
            "source_audio_lead_ms": source_audio_lead_ms,
            "chunk_id": chunk.chunk_id,
            "chunk_ordinal": chunk.ordinal,
            "chunk_characters": len(chunk.text),
        }
        try:
            self.pipeline_event_handler(
                "playback-completion",
                chunk.generation,
                monotonic(),
                **playback_telemetry,
                source_sample_rate=outcome.source_sample_rate,
                playback_sample_rate=outcome.playback_sample_rate,
                sample_count=outcome.sample_count,
                expected_playback_ms=outcome.expected_playback_ms,
            )
            self.pipeline_event_handler(
                "playback-outcome",
                chunk.generation,
                monotonic(),
                **playback_telemetry,
            )
        except Exception as error:
            self.error_handler(error)

    def _prepare_speaker_announcement(
        self, chunk: SpeechChunk, dialogue_route: object
    ) -> tuple[SpeakerAnnouncementRoute | None, str | None]:
        mode = self.settings.effective_speaker_announcement_mode
        if (
            mode == "off"
            or chunk.ordinal not in {None, 1}
            or not spoken_text_for_tts(chunk.text)
        ):
            return None, None
        visible_speaker = str(chunk.character or "Narrator").strip() or "Narrator"
        announcement_speaker = self._speaker_announcement_candidate(
            mode, visible_speaker, dialogue_route
        )
        speaker_key = normalize_character_name(
            announcement_speaker or visible_speaker
        ) or ("unknown" if is_unattributed_speaker(visible_speaker) else "narrator")
        with self.speaker_announcement_lock:
            if speaker_key == self.last_visible_speaker_key:
                return None, None
            if announcement_speaker is None:
                self.last_visible_speaker_key = speaker_key
                return None, None
            if isinstance(
                dialogue_route,
                (
                    SourceAudioRoute,
                    PreparedSourceAudioPassThrough,
                    AudioEventOmissionRoute,
                ),
            ):
                self.last_visible_speaker_key = speaker_key
                return None, None
            label = announcement_label(announcement_speaker)
            recording = None
            if (
                isinstance(dialogue_route, GeneratedAudioRoute)
                and isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
                and isinstance(self.speech_backend.library, GeneratedAudioLibrary)
            ):
                dialogue = dialogue_route.prepared
                recording = self.speech_backend.library.find_speaker_announcement(
                    dialogue.line_id, dialogue.text_sha256, label
                )
            if recording is None:
                if (
                    self.unavailable_speaker_announcement_configuration
                    == self._speaker_announcement_configuration()
                ):
                    return None, None
                prepared = self._prepare_live_speaker_announcement(label)
                source = "live-accessibility-announcement"
                reference = self._voice_reference_identifier(
                    "Narrator", prepared.payload
                )
            else:
                source = "generated-accessibility-announcement"
                reference = None
        trace = AudioRouteTrace(
            chunk.generation,
            source,
            "speaker-change",
            "setting-enabled",
            reference,
            chunk.line_id if recording is not None else None,
            "speaker-announcement-v2",
            chunk_id=f"{chunk.chunk_id or chunk.generation}:speaker-announcement",
            chunk_ordinal=0,
            chunk_characters=len(label),
            audio_line_id=recording.line_id if recording is not None else None,
        )
        try:
            self.route_trace_handler(trace)
            self.pipeline_event_handler(
                "speaker-announcement-route",
                chunk.generation,
                monotonic(),
                **trace.support_details(),
            )
        except Exception as error:
            self.error_handler(error)
        if recording is not None:
            return GeneratedAudioRoute(recording, trace), announcement_speaker
        return (
            LiveTTSRoute(
                prepared,
                trace,
                prepared.synthesis_ms,
                prepared.first_audio_ms,
                prepared.cache_source,
            ),
            announcement_speaker,
        )

    def _prepare_live_speaker_announcement(self, label: str) -> PreparedPlayback:
        backend = getattr(self.speech_backend, "live_backend", self.speech_backend)
        prepare_name = getattr(backend, "prepare_speaker_announcement", None)
        if callable(prepare_name):
            prepared = prepare_name(label)
        else:
            prepare = getattr(backend, "prepare_playback", None)
            if not callable(prepare):
                raise TypeError(
                    "Live backend does not implement typed speaker announcements"
                )
            cue = announcement_cue(getattr(backend, "name", ""), label, native=True)
            prepared = prepare("Narrator", cue.text)
        if not isinstance(prepared, PreparedPlayback):
            raise TypeError("Live backend returned an untyped speaker announcement")
        return replace(prepared, speaker_announcement=True)

    def _speaker_announcement_configuration(self) -> tuple[object, ...]:
        backend = getattr(self.speech_backend, "live_backend", self.speech_backend)
        registry = getattr(backend, "registry", None)
        return (
            id(backend),
            id(getattr(backend, "process", None)),
            getattr(backend, "narrator_reference", None),
            registry.resolve("Narrator") if registry is not None else None,
            self.settings.speech_backend == "pocket-tts"
            and pocket_model.pocket_model_ready(self.settings.effective_tts_model),
            self.settings.effective_speaker_announcement_mode,
        )

    def _report_speaker_announcement_error(self, error: Exception) -> None:
        if isinstance(error, TTSConfigurationError):
            with self.speaker_announcement_lock:
                configuration = self._speaker_announcement_configuration()
                if self.unavailable_speaker_announcement_configuration == configuration:
                    return
                self.unavailable_speaker_announcement_configuration = configuration
            error = TTSConfigurationError(
                "Speaker announcements are unavailable; dialogue will continue. "
                f"Fix the live narrator configuration and restart reading setup: {error}"
            )
        logging.getLogger(__name__).warning(
            "Optional speaker announcement failed: %s", error, exc_info=error
        )
        self.status_handler(
            f"Speaker announcement unavailable; continuing dialogue: {error}"
        )

    @staticmethod
    def _has_resolved_dialogue_voice(route: object) -> bool:
        prepared = route.prepared if isinstance(route, LiveTTSRoute) else route
        if not isinstance(prepared, PreparedPlayback):
            return False
        if isinstance(prepared.payload, PreparedVoiceSequence):
            return any(
                AppController._has_resolved_dialogue_voice(part)
                for part in prepared.payload.parts
            )
        reference = getattr(prepared.payload, "voice_reference_id", None)
        return isinstance(reference, str) and not reference.startswith(
            "voice:narrator:"
        )

    def _speaker_announcement_candidate(
        self, mode: str, visible_speaker: str, dialogue_route: object
    ) -> str | None:
        if mode == "narrator-fallback-roles":
            if isinstance(dialogue_route, GeneratedAudioRoute):
                return dialogue_route.prepared.narrator_fallback_role
            if isinstance(dialogue_route, LiveFallbackRoute):
                return (
                    "Unknown"
                    if is_unattributed_speaker(visible_speaker)
                    else dialogue_route.decision.requested_voice_character
                )
            if isinstance(dialogue_route, (LiveTTSRoute, PreparedPlayback)):
                if self._has_resolved_dialogue_voice(dialogue_route):
                    return None
                return (
                    "Unknown"
                    if is_unattributed_speaker(visible_speaker)
                    else visible_speaker
                    if not is_narrator(visible_speaker)
                    and self.voice_router is not None
                    and self.voice_router.registry.resolve(visible_speaker) is None
                    else None
                )
            return None
        return (
            "Unknown" if is_unattributed_speaker(visible_speaker) else visible_speaker
        )

    def _play_speaker_announcement(
        self,
        chunk: SpeechChunk,
        route: SpeakerAnnouncementRoute,
        announced_speaker: str,
    ) -> PlaybackOutcome:
        speaker_key = normalize_character_name(announced_speaker) or "unknown"
        with self.speaker_announcement_lock:
            if speaker_key == self.last_visible_speaker_key or (
                isinstance(route, LiveTTSRoute)
                and self.unavailable_speaker_announcement_configuration
                == self._speaker_announcement_configuration()
            ):
                return PlaybackOutcome(
                    PlaybackStatus.PASSTHROUGH_UNOBSERVED,
                    0.0,
                    audio_source=route.trace.effective_source,
                )
        outcome = self._dispatch_speaker_announcement(chunk, route, announced_speaker)
        self._report_speaker_announcement(chunk, route, announced_speaker, outcome)
        self._observe_live_playback_backpressure(outcome.underflowed)
        if outcome.status is PlaybackStatus.COMPLETED:
            with self.speaker_announcement_lock:
                self.last_visible_speaker_key = speaker_key
        elif outcome.status is PlaybackStatus.FAILED:
            try:
                raise_playback_failure(outcome)
            except Exception as error:
                self._report_speaker_announcement_error(error)
        return outcome

    def _dispatch_speaker_announcement(
        self,
        chunk: SpeechChunk,
        route: SpeakerAnnouncementRoute,
        announced_speaker: str,
    ) -> PlaybackOutcome:
        backend = self.speech_backend
        play_route = getattr(backend, "play_route", None)
        live_backend = getattr(backend, "live_backend", backend)
        play_prepared = getattr(live_backend, "play_prepared", None)
        if not callable(play_route) and (
            isinstance(route, GeneratedAudioRoute) or not callable(play_prepared)
        ):
            raise TypeError("Backend cannot play a typed speaker announcement")
        reader = self.live_reader
        if reader is None:
            raise RuntimeError("The speech engine is not ready")
        context_token = audio_lifecycle_context.set(
            {
                "session_id": self.live_reader_session_id,
                "generation": chunk.generation,
                "chunk_id": route.trace.chunk_id,
            }
        )

        def announcement_started() -> None:
            if reader.record_playback_start(
                chunk, character="Narrator", text=f"{announced_speaker}."
            ):
                self.status_handler(f"Announcing speaker: {announced_speaker}")

        voice_label = (
            route.prepared.voice_character
            if isinstance(route, GeneratedAudioRoute)
            else route.prepared.voice_label
        )
        reader.set_playback_audio(chunk, "Speaker announcement", voice_label or "")
        try:
            with observe_playback_start(announcement_started):
                if callable(play_route):
                    outcome = play_route(
                        route,
                        playback_guard=lambda: reader.is_playback_current(chunk),
                    )
                else:
                    assert callable(play_prepared)
                    outcome = play_prepared(
                        route.prepared,
                        playback_guard=lambda: reader.is_playback_current(chunk),
                    )
        except PcmAdmissionRejected:
            outcome = PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        finally:
            audio_lifecycle_context.reset(context_token)
            reader.finish_audible_playback(chunk)
        if not isinstance(outcome, PlaybackOutcome):
            raise TypeError("Live backend returned an untyped announcement outcome")
        if (
            outcome.status is PlaybackStatus.FAILED
            and outcome.error_type is PcmAdmissionRejected
        ):
            outcome = replace(
                outcome, status=PlaybackStatus.INTERRUPTED, error=None, error_type=None
            )
        return replace(outcome, audio_source=route.trace.effective_source)

    def _report_speaker_announcement(
        self,
        chunk: SpeechChunk,
        route: SpeakerAnnouncementRoute,
        announced_speaker: str,
        outcome: PlaybackOutcome,
    ) -> None:
        try:
            self.pipeline_event_handler(
                "speaker-announcement-outcome",
                chunk.generation,
                monotonic(),
                outcome=outcome.status.value,
                underflowed=outcome.underflowed,
                generation_limited=outcome.generation_limited,
                synthesis_ms=outcome.synthesis_ms,
                playback_ms=outcome.playback_ms,
                first_audio_ms=outcome.first_audio_ms,
                cache_source=outcome.cache_source,
                effective_source=outcome.audio_source,
                announced_speaker=announced_speaker,
                chunk_id=route.trace.chunk_id,
                chunk_ordinal=route.trace.chunk_ordinal,
                chunk_characters=route.trace.chunk_characters,
            )
        except Exception as error:
            self.error_handler(error)

    def _observe_live_playback_backpressure(self, underflowed: bool) -> None:
        jobs, changed = self.live_speech_backpressure.observe_playback(
            underflowed=underflowed,
        )
        reader = self.live_reader
        if reader is None:
            return
        reader.max_speech_jobs = jobs
        if changed:
            self.status_handler(
                "Audio underrun detected; live speech prefetch disabled temporarily"
                if underflowed
                else "Audio playback stable; live speech prefetch restored"
            )

    def _describe_audio_source(self, prepared: object) -> str:
        if isinstance(prepared, AudioEventOmissionRoute):
            return "Authorized silent audio event omission"
        if isinstance(prepared, PendingGeneratedAudioRoute):
            return f"Waiting for prepared audio (line {prepared.line_id})"
        if (
            isinstance(prepared, (GeneratedAudioRoute, LiveFallbackRoute, LiveTTSRoute))
            and prepared.source_audio_lead_seconds > 0
        ):
            following = self._describe_audio_source(
                replace(prepared, source_audio_lead_seconds=0.0)
            )
            return (
                f"Original game cue ({prepared.source_audio_lead_seconds:.2f}s including post-roll), "
                f"then {following}"
            )
        if isinstance(prepared, LiveFallbackRoute) and not isinstance(
            prepared.prepared.payload, SilentPlayback
        ):
            return (
                "Authorized live fallback "
                f"({prepared.decision.provider}/{prepared.decision.model})"
            )
        if isinstance(
            prepared,
            (SourceAudioRoute, GeneratedAudioRoute, LiveFallbackRoute, LiveTTSRoute),
        ):
            prepared = prepared.prepared
        if isinstance(prepared, PreparedPlayback):
            prepared = prepared.payload
        if isinstance(prepared, SilentPlayback):
            return "No spoken text"
        if isinstance(prepared, PreparedSourceAudioPassThrough):
            completion = (
                f", completion {prepared.completion_seconds:.2f}s"
                if prepared.completion_seconds is not None
                else ", completion unavailable"
            )
            return f"Original game audio (line {prepared.line_id}{completion})"
        if isinstance(prepared, PreparedGeneratedAudio):
            identity = prepared.recorded_voice
            source = (
                f"source voice: {identity['source_character']}"
                + (
                    f"; voice ID: {identity['speaker']}"
                    if identity["speaker"] != identity["source_character"]
                    else ""
                )
                if identity is not None
                else "source voice: unknown (not recorded)"
            )
            return (
                f"Generated audio (line {prepared.line_id})\n"
                f"Recorded with: {prepared.provider or 'engine not recorded'}; "
                f"model: {prepared.model or 'not recorded'}; "
                f"voice role: {prepared.voice_character or 'not recorded'}; {source}"
            )
        if isinstance(prepared, PreparedStreamingSpeech):
            source = {
                "fresh-generation": "fresh generation",
                "memory-cache": "memory cache",
                "persistent-cache": "persistent cache",
            }.get(prepared.cache_source, prepared.cache_source)
            return f"MOSS {source} (voice {prepared.voice_key})"
        backend = (
            self.speech_backend.live_backend
            if isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
            else self.speech_backend
        )
        name = getattr(backend, "name", self.settings.speech_backend)
        return f"Live TTS ({name})"

    def _record_pipeline_route(
        self, chunk: SpeechChunk, trace: AudioRouteTrace
    ) -> None:
        occurred_at = monotonic()
        try:
            self.pipeline_event_handler(
                "route-decision",
                chunk.generation,
                occurred_at,
                effective_source=trace.effective_source,
                match_result=trace.match_result,
                fallback_reason=trace.fallback_reason,
                line_id=trace.line_id,
                audio_line_id=trace.audio_line_id,
                artifact_preflight_state=trace.artifact_preflight_state,
                chunk_id=trace.chunk_id,
                chunk_ordinal=trace.chunk_ordinal,
                chunk_characters=trace.chunk_characters,
            )
            self.pipeline_event_handler(
                "voice-resolution",
                chunk.generation,
                occurred_at,
                voice_reference_id=trace.voice_reference_id,
                chunk_id=trace.chunk_id,
                chunk_ordinal=trace.chunk_ordinal,
                chunk_characters=trace.chunk_characters,
            )
        except Exception as error:
            self.error_handler(error)

    def _build_audio_route_trace(
        self, chunk: SpeechChunk, prepared: object
    ) -> AudioRouteTrace:
        route = prepared.trace if isinstance(prepared, RouteDecision) else None
        if route is None:
            line, match_result = self._resolve_trace_line(chunk)
            if not isinstance(prepared, PreparedPlayback):
                raise TypeError("Speech backend returned an untyped prepared payload")
            effective_source = prepared.audio_source
            if self.settings.audio_source_policy == "live-tts-only":
                fallback_reason = "policy-live-tts-only"
                artifact_state = "not-requested-live-tts-policy"
            elif not self.settings.story_index:
                fallback_reason = "story-index-not-configured"
                artifact_state = "story-index-not-configured"
            else:
                fallback_reason = "audio-route-wrapper-unavailable"
                artifact_state = "audio-artifact-unavailable"
            route = AudioRouteTrace(
                None,
                effective_source,
                match_result,
                fallback_reason,
                None,
                line.line_id if line is not None else None,
                artifact_state,
            )
        prepared_payload = (
            None
            if isinstance(
                prepared, (PendingGeneratedAudioRoute, AudioEventOmissionRoute)
            )
            else prepared.prepared
            if isinstance(
                prepared,
                (
                    SourceAudioRoute,
                    GeneratedAudioRoute,
                    LiveFallbackRoute,
                    LiveTTSRoute,
                ),
            )
            else prepared
        )
        if isinstance(prepared_payload, PreparedPlayback):
            prepared_payload = prepared_payload.payload
        voice_reference_id = (
            None
            if prepared_payload is None
            or isinstance(
                prepared_payload,
                (PreparedGeneratedAudio, PreparedSourceAudioPassThrough),
            )
            else self._voice_reference_identifier(chunk.character, prepared_payload)
        )
        return replace(
            route,
            generation=chunk.generation,
            voice_reference_id=voice_reference_id,
            chunk_id=chunk.chunk_id,
            chunk_ordinal=chunk.ordinal,
            chunk_characters=len(chunk.text),
        )

    def _resolve_trace_line(
        self, chunk: SpeechChunk
    ) -> tuple[ChapterDialogue | None, str]:
        resolve = getattr(
            self.chapter_voice_preloader, "resolve_exact_with_result", None
        )
        if callable(resolve):
            resolved = resolve(chunk.character, chunk.text)
            if (
                isinstance(resolved, tuple)
                and len(resolved) == 2
                and (resolved[0] is None or isinstance(resolved[0], ChapterDialogue))
                and isinstance(resolved[1], str)
            ):
                return resolved[0], resolved[1]
        line = self.chapter_voice_preloader.resolve_exact(
            chunk.character,
            chunk.text,
        )
        return line, "exact" if line is not None else "no-match"

    def _voice_reference_identifier(
        self, character: str, prepared: object
    ) -> str | None:
        resolved = getattr(prepared, "voice_reference_id", None)
        if isinstance(resolved, str):
            return resolved
        voice_key = str(getattr(prepared, "voice_key", "")).strip()
        registry = getattr(self.voice_router, "registry", None)
        voice = registry.resolve(character) if registry is not None else None
        if voice is not None and voice.references:
            key = voice_key or normalize_character_name(voice.character)
            return f"voice:{key}:reference-1"
        live_backend = (
            self.speech_backend.live_backend
            if isinstance(self.speech_backend, GeneratedAudioFallbackBackend)
            else self.speech_backend
        )
        if (
            voice is None
            and voice_key == "narrator"
            and getattr(live_backend, "name", None) == "moss-tts"
            and getattr(live_backend, "narrator_reference", None)
        ):
            return "voice:narrator:reference-1"
        narrator = normalize_character_name(character) in {"", "narrator"}
        if voice is None and narrator and self.settings.tts_speaker_wav:
            return f"voice:{voice_key or 'narrator'}:reference-1"
        if voice_key:
            return f"voice:{voice_key}:built-in"
        if voice is not None:
            return f"speaker:{voice.speaker}"
        narrator_speaker = getattr(self.voice_router, "narrator_speaker", None)
        return f"speaker:{narrator_speaker}" if narrator_speaker else None

    def _refresh_diagnostic_metrics(
        self,
        route_metrics: _DiagnosticRouteMetrics | None = None,
        audio_source: str | None = None,
    ) -> None:
        reader = self.live_reader
        pipeline_metrics = None if reader is None else reader.get_pipeline_metrics()
        with self.diagnostic_lock:
            snapshot = self.last_diagnostic
            if snapshot is None:
                return
            snapshot = self._diagnostic_with_current_state(
                snapshot, pipeline_metrics, route_metrics, audio_source
            )
            self.last_diagnostic = snapshot
        self.diagnostic_handler(snapshot)

    def _interrupt_speech(self) -> bool | None:
        stop = getattr(self.speech_backend, "stop", None)
        if not callable(stop):
            stop = getattr(self.tts, "stop", None)
        return bool(stop()) if callable(stop) else False

"""Cancellable subprocess boundary for resumable self-service generation."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import secrets
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock, get_ident
from time import monotonic
from typing import Protocol, cast

from vntts_artifacts.story_index import StoryIndexError

from vntts.authoring.bulk_generation import (
    FishBatchPrefetch,
    GenerationCancellationWitness,
    GenerationProgressEvent,
    GenerationProgressItem,
    SessionProgressObserver,
    capture_generation_cancellation,
    missing_speaker_announcements,
    reconcile_generation_cancellation,
    recover_unavailable_generation_audio,
)
from vntts.authoring.generation_failures import SpeechCheckIncomplete
from vntts.authoring.generation_lease import (
    BulkGenerationError,
)
from vntts.authoring.generation_manifest import RetainedVoiceReferences
from vntts.authoring.generation_queue import GenerationQueueIndex
from vntts.authoring.generation_state import (
    StateItems,
    generation_item_status,
    generation_state_items,
    load_generation_state_from_snapshot,
)
from vntts.cleanup import cleanup_on_exit
from vntts.content_revision import reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.generation_database import (
    GenerationProgress,
    GenerationProgressCursor,
    generation_batch_session,
    measure_generation_phase,
    read_progress,
    read_progress_queue_sha256,
    require_registered_output,
)
from vntts.generation_database import state_path as generation_state_path
from vntts.generation_profile import FISH_SCALAR_PREFETCH
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationError,
    OfflineGenerationResult,
)
from vntts.pregeneration.jobs.queue import PregenerationInput, _recording_fingerprint
from vntts.pregeneration.jobs.setup import (
    GenerationQueueUnavailable,
    estimate_generation_resources,
    generation_resources_from_snapshot,
)
from vntts.pregeneration.jobs.stall import GenerationStallWatchdog
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.prepared_audio import PregenerationSetupError
from vntts.prepared_audio.live_fallback import supports_generation_seed
from vntts.reading.content.original_speech import (
    has_authoritative_source_audio,
    read_source_audio_evidence_bytes,
    validated_source_audio_coverage,
)
from vntts.reading.content.story_source import load_verified_story_index_document
from vntts.speech.backends.fish.batch import fish_batch_capacity
from vntts.speech.backends.fish.model import fish_gguf_requested, is_fish_drama
from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested
from vntts.speech.lifecycle import shutdown_speech_backend
from vntts.speech.runtime.platform import is_windows_x64
from vntts.speech.worker.factories import (
    FishWorkerHandoff,
    RetainedWorkerRuntime,
    _RetainedBackend,
)
from vntts.subprocess_utils import finish_captured_process, last_output_line
from vntts.support import performance_operation_id, record_background_operation
from vntts.voices import CharacterVoiceRegistry


class _Cancellation(Protocol):
    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class OfflineGenerationProgress:
    generated: int = 0
    failed: int = 0
    other_terminal: int = 0
    active_phase: str | None = None
    available: bool = True
    runtime_status: str | None = None
    ready_line_ids: tuple[str, ...] = ()
    live_fallbacks: int = 0

    @property
    def completed(self) -> int:
        return self.generated + self.failed + self.other_terminal


class _IncrementalGenerationProgress:
    def __init__(self) -> None:
        self.cursor: GenerationProgressCursor | None = None
        self.items: dict[str, GenerationProgressItem] = {}
        self.counts: Counter[str] = Counter()
        self.static_ready: frozenset[str] = frozenset()
        self.source_stamp: tuple[tuple[int, ...] | None, ...] | None = None
        self.ready: Counter[str] = Counter()
        self._ready_line_ids: tuple[str, ...] | None = None

    def update(self, item: GenerationProgressItem) -> None:
        previous = self.items.get(item.queue_id)
        if previous == item:
            return
        for value, delta in ((previous, -1), (item, 1)):
            if value is None:
                continue
            kind = (
                "generated"
                if value.status in {"generated", "approved"}
                else (
                    "other"
                    if value.status in {"live_fallback", "omitted", "not_reproducible"}
                    else value.status
                )
            )
            if kind is not None:
                self.counts[kind] += delta
            if value.status == "live_fallback":
                self.counts["live_fallback"] += delta
            if (
                kind == "generated" or value.status == "omitted"
            ) and value.line_id is not None:
                line_id = value.line_id
                was_ready = self.ready[line_id] > 0
                self.ready[line_id] += delta
                if self.ready[line_id] == 0:
                    del self.ready[line_id]
                if (
                    was_ready != (self.ready[line_id] > 0)
                    and line_id not in self.static_ready
                ):
                    self._ready_line_ids = None
        self.items[item.queue_id] = item

    def set_static_ready(self, values: tuple[str, ...]) -> None:
        ready = frozenset(values)
        if ready != self.static_ready:
            self.static_ready = ready
            self._ready_line_ids = None

    @property
    def ready_line_ids(self) -> tuple[str, ...]:
        if self._ready_line_ids is None:
            self._ready_line_ids = tuple(sorted(self.static_ready | self.ready.keys()))
        return self._ready_line_ids


# Native model loading cannot be interrupted. Serialize it across rapid
# cancel/restart cycles without making the cancelled session wait for it.
_fish_asr_startup = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="stories-fish-asr"
)


def _load_fish_asr() -> Callable[[bytes], str]:
    from vntts.speech.asr_model import PARAKEET_V3, resolve_managed_asr_model
    from vntts.speech.parakeet import ParakeetTranscriber

    return ParakeetTranscriber(resolve_managed_asr_model(PARAKEET_V3))


class _GenerationBackendSession:
    """Retain an isolated model for one generation/recovery run."""

    def __init__(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        factory: Callable[..., object],
        handoff: FishWorkerHandoff | None = None,
        *,
        load_fish_asr: Callable[[], Callable[[bytes], str]],
        single_line_fish: bool,
    ) -> None:
        self.generation_input = generation_input
        self.voice_plan = voice_plan
        self.owner_thread = get_ident()
        self.closed = False
        self.cache_root = _synthesis_cache_directory(generation_input).resolve()
        self.original_factory = factory
        self.handoff = handoff
        self.reference_paths: frozenset[Path] | None = None
        self.references = (
            None
            if voice_plan.synthesis_backend == "moss-tts"
            and moss_cpp_requested(voice_plan.synthesis_model)
            else RetainedVoiceReferences()
        )
        self._transcribe: Callable[[bytes], str] | None = None
        self._load_fish_asr = load_fish_asr
        self._loading_fish_asr: Future[Callable[[bytes], str]] | None = None
        self._transcription_unavailable = False
        self.batch_size = 1
        if voice_plan.synthesis_backend == "fish-s2-pro" and not single_line_fish:
            if fish_gguf_requested(voice_plan.synthesis_model):
                # A second native lane needs its own CUDA KV cache. Keep this
                # opt-in until measured alongside a game on smaller GPUs.
                if os.environ.get("VNTTS_FISH_GGUF_BATCH_SIZE") == "2":
                    self.batch_size = 2
            elif not is_fish_drama(voice_plan.synthesis_model):
                self.batch_size = fish_batch_capacity(model_loaded=False)
        self.fish_prefetch = FishBatchPrefetch(
            prepare_transcription=self._prepare_transcription
            if voice_plan.synthesis_backend == "fish-s2-pro"
            else None
        )
        self.runtime = RetainedWorkerRuntime(
            voice_plan.synthesis_backend, backend_factory=self._create_backend
        )

    def validate(
        self, generation_input: PregenerationInput, voice_plan: VoicePlan
    ) -> None:
        if (
            self.closed
            or get_ident() != self.owner_thread
            or generation_input != self.generation_input
            or voice_plan != self.voice_plan
        ):
            raise OfflineGenerationError("Offline generation session identity changed")

    def shutdown(self) -> None:
        self.closed = True
        self.fish_prefetch.prepare_transcription = None
        if self._loading_fish_asr is not None:
            self._loading_fish_asr.cancel()
            self._loading_fish_asr = None
        self._transcribe = None
        self.fish_prefetch.ready = None
        self.runtime.shutdown()

    def _prepare_transcription(self) -> None:
        if (
            self._transcribe is None
            and self._loading_fish_asr is None
            and not self._transcription_unavailable
        ):
            try:
                # The loader owns no session state. Only the owner accepts its result.
                self._loading_fish_asr = _fish_asr_startup.submit(self._load_fish_asr)
            except RuntimeError as error:
                logging.getLogger(__name__).info(
                    "Fish speech verification will load on demand: %s", error
                )

    def transcribe_fish_batch(
        self, wav: bytes, *, cancel_event: _Cancellation | None = None
    ) -> str | None:
        if self._transcription_unavailable:
            return None
        from vntts.speech.asr import AsrError
        from vntts.speech.asr_model import ManagedAsrModelError

        try:
            pending = self._loading_fish_asr
            if pending is not None:
                while not pending.done():
                    if cancel_event is not None and cancel_event.is_set():
                        raise BulkGenerationError("Generation cancelled by user")
                    wait((pending,), timeout=0.05)
                self._loading_fish_asr = None
                self._transcribe = pending.result()
            if cancel_event is not None and cancel_event.is_set():
                raise BulkGenerationError("Generation cancelled by user")
            if self._transcribe is None:
                self._transcribe = self._load_fish_asr()
        except (ManagedAsrModelError, AsrError) as error:
            self._transcribe = None
            self._transcription_unavailable = True
            logging.getLogger(__name__).info("Fish speech check unavailable: %s", error)
            return None

        # A failed recording must not disable verification of later recordings.
        try:
            text = self._transcribe(wav)
        except AsrError as error:
            raise SpeechCheckIncomplete(str(error)) from error
        if not text:
            raise SpeechCheckIncomplete("Could not recognize speech in this recording.")
        return text

    def _create_backend(
        self, registry: CharacterVoiceRegistry, **options: object
    ) -> _RetainedBackend:
        if self.references is not None:
            self.references.backend_started()
        started = monotonic()
        worker: _RetainedBackend | None = (
            self.handoff.claim(registry, self.cache_root, options)
            if self.handoff is not None
            else None
        )
        reused = worker is not None
        if worker is None:
            worker = cast(
                _RetainedBackend,
                self.original_factory(
                    self.runtime.backend, registry, self.cache_root, **options
                ),
            )
        if self.runtime.backend == "fish-s2-pro":
            record_background_operation(
                "fish-story-worker",
                (monotonic() - started) * 1000,
                "complete",
                operation_id=performance_operation_id.get() or secrets.token_hex(16),
                worker_pid=getattr(worker.process, "pid", None),
                cache_state="hit" if reused else "miss",
            )
        return worker

    def _bind_reference_inventory(
        self, registry: CharacterVoiceRegistry, narrator_reference: object
    ) -> None:
        references = {
            Path(path).resolve()
            for voice in registry.unique_voices()
            for path in voice.references
        }
        if isinstance(narrator_reference, (str, Path)):
            references.add(Path(narrator_reference).expanduser().resolve())
        if self.reference_paths is None:
            self.reference_paths = frozenset(references)
        elif self.reference_paths != references:
            raise OfflineGenerationError("Offline generation control inventory changed")

    def factory(
        self,
        name: str,
        registry: CharacterVoiceRegistry,
        cache_root: str | Path,
        **options: object,
    ) -> object:
        self.validate(self.generation_input, self.voice_plan)
        if Path(cache_root).resolve() != self.cache_root:
            raise OfflineGenerationError("Offline generation cache identity changed")
        if name != self.runtime.backend or (
            name == "moss-tts" and moss_cpp_requested(options.get("model_name"))
        ):
            return self.original_factory(name, registry, cache_root, **options)
        self._bind_reference_inventory(registry, options.get("narrator_reference"))
        return self.runtime(registry, **options)


@dataclass(frozen=True)
class _SavedGeneration:
    index: GenerationQueueIndex
    state: dict[str, object]
    items: StateItems
    result: OfflineGenerationResult


def generation_result_from_items(
    source: PregenerationInput, items: StateItems
) -> OfflineGenerationResult:
    """Summarize already admitted outcomes without opening another transaction."""
    counts: Counter[object] = Counter()
    recovery_ids = set()
    pending_review = 0
    for queue_id, item in items.items():
        counts[generation_item_status(item)] += 1
        pending_review += item.get("review_status") == "pending_review"
        # All persisted failures need recovery, including interrupted Fish retries
        # and cancellations that do not count as completed work.
        if item["status"] == "failed":
            recovery_ids.add(queue_id)
    return OfflineGenerationResult(
        output=source.output_directory,
        state=generation_state_path(source.output_directory),
        generated=counts["generated"] + counts["approved"],
        failed=counts["failed"],
        other_terminal=counts["live_fallback"]
        + counts["omitted"]
        + counts["not_reproducible"],
        pending_review=pending_review,
        cancelled=counts["cancelled"],
        live_fallbacks=counts["live_fallback"],
        recovery_queue_ids=frozenset(recovery_ids),
    )


class OfflineGenerationWorker:
    def __init__(
        self,
        *,
        command: Sequence[str] | None = None,
        popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
        backend_factory: Callable[..., object] | None = None,
        retain_isolated_backend: bool = False,
        load_fish_asr: Callable[[], Callable[[bytes], str]] | None = None,
        single_line_fish: bool = False,
    ) -> None:
        if not isinstance(retain_isolated_backend, bool):
            raise TypeError("retain_isolated_backend must be boolean")
        self.retain_isolated_backend = retain_isolated_backend
        self._load_fish_asr = load_fish_asr
        self._single_line_fish = single_line_fish
        self._configured_command = tuple(command) if command else None
        self.popen_factory = popen_factory
        self.backend_factory = (
            partial(backend_factory, allow_download=False)
            if backend_factory is not None
            else None
        )
        self._process: subprocess.Popen[str] | None = None
        self._in_process_active = False
        self._startup_status: str | None = None
        self._progress_lock = Lock()
        self._memory_progress_enabled = backend_factory is not None
        self._live_progress: tuple[str, OfflineGenerationProgress] | None = None
        self._incremental_progress: (
            tuple[str, _IncrementalGenerationProgress] | None
        ) = None
        # Cache the audited byte estimate until the first write. None marks a
        # successful space check for the rest of this generation session.
        self._disk_requirements: ContextVar[dict[str, int | None] | None] = ContextVar(
            "disk_requirements", default=None
        )
        self._backend_session: _GenerationBackendSession | None = None
        self._backend_session_lock = Lock()
        self.backend_reservation: (
            Callable[
                [str, _Cancellation | None],
                AbstractContextManager[FishWorkerHandoff | None],
            ]
            | None
        ) = None
        self._backend_reserved: ContextVar[bool] = ContextVar(
            "backend_reserved", default=False
        )

    @contextmanager
    def _reserve_backend(
        self,
        backend: str,
        cancel_event: _Cancellation | None = None,
        *,
        retain: bool = False,
    ) -> Iterator[FishWorkerHandoff | None]:
        if self.backend_reservation is None or self._backend_reserved.get():
            yield None
            return
        with self.backend_reservation(backend, cancel_event) as handoff:
            if handoff is not None and not retain:
                # Standalone CLI processes cannot adopt a desktop worker.
                handoff.close()
            token = self._backend_reserved.set(True)
            try:
                yield handoff
            finally:
                self._backend_reserved.reset(token)

    @contextmanager
    def generation_session(
        self, generation_input: PregenerationInput, voice_plan: VoicePlan
    ) -> Iterator[FishBatchPrefetch | None]:
        """Keep MLX startup outside the per-line durable recovery boundary."""
        token = self._disk_requirements.set({})
        try:
            with (
                self._reserve_backend(
                    voice_plan.synthesis_backend,
                    retain=self.retain_isolated_backend
                    and self.backend_factory is not None,
                ) as handoff,
                self._backend_generation_session(generation_input, voice_plan, handoff),
                generation_batch_session(
                    generation_state_path(generation_input.output_directory)
                ),
            ):
                session = self._backend_session
                if session is None or voice_plan.synthesis_backend != "fish-s2-pro":
                    yield None
                elif session.batch_size > 1:
                    yield session.fish_prefetch
                else:
                    # Windows x64 routes Fish to GGUF. Its single lane can
                    # render the next line while Parakeet checks this one.
                    override = os.getenv(FISH_SCALAR_PREFETCH)
                    overlap = is_windows_x64() if override is None else override == "1"
                    # Record the effective mode even when no pair was eligible.
                    with measure_generation_phase(
                        "fish-scalar-overlap" if overlap else "fish-scalar-sequential"
                    ):
                        yield session.fish_prefetch if overlap else None
        finally:
            self._disk_requirements.reset(token)

    @contextmanager
    def _backend_generation_session(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        handoff: FishWorkerHandoff | None,
    ) -> Iterator[None]:
        if (
            not self.retain_isolated_backend
            or self.backend_factory is None
            or voice_plan.synthesis_backend not in {"moss-tts", "fish-s2-pro"}
        ):
            yield
            return
        if not self._backend_session_lock.acquire(blocking=False):
            raise OfflineGenerationError("Offline generation session is already active")
        primary_error: BaseException | None = None
        session = None
        try:
            _preflight_generation_authority(
                runtime_generation_state_path(generation_input),
                generation_input.queue_sha256,
            )
            session = _GenerationBackendSession(
                generation_input,
                voice_plan,
                self.backend_factory,
                handoff,
                load_fish_asr=self._load_fish_asr or _load_fish_asr,
                single_line_fish=self._single_line_fish,
            )
            self._backend_session = session
            yield
        except BaseException as error:
            primary_error = error
            raise
        finally:
            self._backend_session = None
            try:
                if session is not None:
                    shutdown_speech_backend(session, primary_error=primary_error)
            finally:
                self._backend_session_lock.release()

    def _check_generation_session(
        self, generation_input: PregenerationInput, voice_plan: VoicePlan
    ) -> None:
        if self._backend_session is not None:
            self._backend_session.validate(generation_input, voice_plan)
        elif self._backend_session_lock.locked():
            raise OfflineGenerationError("Offline generation session is closing")

    @property
    def generation_batch_size(self) -> int:
        session = self._backend_session
        return session.batch_size if session is not None else 1

    @property
    def prefetched_fish_queue_ids(self) -> tuple[str, ...]:
        session = self._backend_session
        ready = session.fish_prefetch.ready if session is not None else None
        return ready.queue_ids if ready is not None else ()

    def plan_fish_prefetch(
        self, queue_ids: tuple[str, ...], priority_pending: Callable[[], bool]
    ) -> None:
        session = self._backend_session
        if session is not None and not session._transcription_unavailable:
            session.fish_prefetch.next_queue_ids = queue_ids
            session.fish_prefetch.priority_pending = priority_pending

    def command(self) -> tuple[str, ...]:
        if self._configured_command:
            return self._configured_command
        if getattr(sys, "frozen", False):
            return (sys.executable, "--offline-generation-worker")
        return (sys.executable, "-m", "vntts.authoring.cli_generation")

    def generate(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        cancel_event: _Cancellation | None = None,
        *,
        queue_ids: object = None,
    ) -> OfflineGenerationResult:
        self._check_generation_session(generation_input, voice_plan)
        try:
            with self._generation_attempt(generation_input):
                return self._generate(
                    generation_input, voice_plan, cancel_event, queue_ids=queue_ids
                )
        finally:
            if self._backend_session is not None:
                self._backend_session.fish_prefetch.next_queue_ids = ()
                self._backend_session.fish_prefetch.priority_pending = None

    @contextmanager
    def _generation_attempt(self, source: PregenerationInput) -> Iterator[None]:
        try:
            yield
        except BaseException:
            requirements = self._disk_requirements.get()
            if requirements is not None:
                requirements.pop(source.identity, None)
            raise

    def _check_space(
        self,
        source: PregenerationInput,
        snapshot: _SavedGeneration | None = None,
        *,
        preflight_path: Path | None = None,
    ) -> None:
        requirements = self._disk_requirements.get()
        if requirements is not None and source.identity in requirements:
            # Cached space only covers storage. Exact generation must still
            # validate the current database before starting another renderer.
            if preflight_path is not None and snapshot is None:
                _preflight_generation_authority(preflight_path, source.queue_sha256)
            if (remaining := requirements[source.identity]) is not None:
                _check_disk_space(source, remaining)
        elif snapshot is None:
            _ensure_remaining_disk_space(source)
        else:
            estimate = generation_resources_from_snapshot(
                snapshot.index,
                snapshot.items,
                source.audio_event_omission_queue_ids,
            )
            _check_disk_space(source, estimate.remaining_disk_bytes)
        if requirements is not None:
            requirements[source.identity] = None

    def _generate(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        cancel_event: _Cancellation | None = None,
        *,
        queue_ids: object = None,
    ) -> OfflineGenerationResult:
        output = _generation_output(generation_input)
        path = generation_state_path(output)
        saved = None
        if queue_ids is None and path.is_file():
            with suppress(OfflineGenerationError):
                saved = self._inspect_state(generation_input, path)
        if saved is not None and saved.result.total == generation_input.progress_items:
            missing = missing_speaker_announcements(
                saved.index.queue.items,
                saved.items,
                saved.state,
                voice_plan.speaker_announcement_mode,
            )
            if not missing:
                return saved.result
            queue_ids = tuple(missing.values())
        self._check_space(generation_input, saved, preflight_path=path)
        del saved
        selected = None if queue_ids is None else _queue_ids(queue_ids)
        projection_ids = set(generation_input.audio_event_projection_queue_ids)
        ordinary = (
            None
            if selected is None
            else tuple(
                queue_id for queue_id in selected if queue_id not in projection_ids
            )
        )
        result: OfflineGenerationResult | None = None
        if ordinary is None or ordinary:
            arguments = self._base_arguments(generation_input, voice_plan, output)
            for queue_id in ordinary or ():
                arguments.extend(("--queue-id", queue_id))
            result = self._execute(
                arguments,
                generation_input,
                output,
                cancel_event=cancel_event,
            )
        projections = (
            generation_input.audio_event_projection_queue_ids
            if selected is None
            else tuple(queue_id for queue_id in selected if queue_id in projection_ids)
        )
        if projections:
            arguments = self._base_arguments(generation_input, voice_plan, output)
            for queue_id in projections:
                arguments.extend(("--queue-id", queue_id))
                arguments.extend(("--audio-event-spoken-projection", queue_id))
            result = self._execute(
                arguments,
                generation_input,
                output,
                cancel_event=cancel_event,
            )
        if result is None:
            return self.inspect(generation_input)
        return result

    def render_retakes(
        self,
        staged: PregenerationInput,
        voice_plan: VoicePlan,
        queue_ids: tuple[str, ...],
        cancel_event: _Cancellation,
        *,
        progress: Callable[[str], None],
    ) -> None:
        """Run only the requested rows against private output and audio caches."""
        projections = set(staged.audio_event_projection_queue_ids)
        selected = _queue_ids(queue_ids)
        output = _generation_output(staged)
        with self.generation_session(staged, voice_plan):
            completed = 0
            for projected in (False, True):
                group = [key for key in selected if (key in projections) == projected]
                # Bound command length and keep the text transform local to projections.
                for start in range(0, len(group), 16):
                    batch = group[start : start + 16]
                    if len(batch) == len(selected):
                        progress(
                            "Generating new take..."
                            if len(batch) == 1
                            else f"Generating {len(batch)} new takes..."
                        )
                    else:
                        progress(
                            f"Generating takes {completed + 1}-{completed + len(batch)} of {len(selected)}"
                        )
                    # The temporary take only replaces dialogue. Its random
                    # seed must not create another copy of a speaker name.
                    arguments = self._base_arguments(
                        staged,
                        replace(voice_plan, speaker_announcement_mode="off"),
                        output,
                        retries=0,
                    )
                    if supports_generation_seed(voice_plan.synthesis_backend):
                        arguments.extend(("--seed", str(secrets.randbelow(2**30) + 1)))
                    for key in batch:
                        arguments.extend(("--queue-id", key))
                        if projected:
                            arguments.extend(("--audio-event-spoken-projection", key))
                    self._execute(
                        arguments,
                        staged,
                        output,
                        cancel_event=cancel_event,
                        report_progress=False,
                    )
                    completed += len(batch)

    def repair(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        generation_result: OfflineGenerationResult,
        *,
        action: str,
        queue_ids: object,
        cancel_event: _Cancellation | None = None,
    ) -> OfflineGenerationResult:
        """Apply one exact, typed repair batch to the resumable output."""
        self._check_generation_session(generation_input, voice_plan)
        if not isinstance(generation_result, OfflineGenerationResult):
            raise OfflineGenerationError("Offline generation result is invalid")
        output = _generation_output(generation_input)
        if generation_result.output.resolve() != output.resolve():
            raise OfflineGenerationError("Offline repair output identity changed")
        with self._generation_attempt(generation_input):
            return self._repair(
                generation_input,
                voice_plan,
                generation_result,
                action=action,
                queue_ids=_queue_ids(queue_ids),
                cancel_event=cancel_event,
            )

    def _repair(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        generation_result: OfflineGenerationResult,
        *,
        action: str,
        queue_ids: tuple[str, ...],
        cancel_event: _Cancellation | None,
    ) -> OfflineGenerationResult:
        output = generation_input.output_directory
        option, retries = _repair_option(action)
        self._check_space(generation_input)
        projection_ids = set(generation_input.audio_event_projection_queue_ids)
        current = generation_result
        resumed_items = (
            generation_state_items(
                generation_input.load_state(
                    generation_result.state,
                    selected_queue_ids=frozenset(queue_ids),
                    validate_files=False,
                )
            )
            if action == "safe_resume"
            else {}
        )
        batches = (
            tuple(((value,), value in projection_ids) for value in queue_ids)
            if action == "safe_resume"
            else (
                (
                    tuple(value for value in queue_ids if value not in projection_ids),
                    False,
                ),
                (tuple(value for value in queue_ids if value in projection_ids), True),
            )
        )
        for selected, is_projection in batches:
            if not selected:
                continue
            resume_options: list[str] = []
            if action == "safe_resume":
                option, retries, resume_options = _cancelled_repair_options(
                    resumed_items.get(selected[0], {}), action
                )
            arguments = self._base_arguments(
                generation_input,
                voice_plan,
                output,
                retries=retries,
            )
            arguments.extend(resume_options)
            for queue_id in selected:
                arguments.extend(("--queue-id", queue_id))
                if option is not None:
                    arguments.extend((option, queue_id))
                if is_projection:
                    arguments.extend(("--audio-event-spoken-projection", queue_id))
            current = self._execute(
                arguments,
                generation_input,
                output,
                cancel_event=cancel_event,
            )
        return current

    def inspect(self, generation_input: PregenerationInput) -> OfflineGenerationResult:
        """Return counters from the same snapshot that passed state validation."""
        path = runtime_generation_state_path(generation_input)
        return self._inspect_state(generation_input, path).result

    @staticmethod
    def _inspect_state(
        generation_input: PregenerationInput, path: Path
    ) -> _SavedGeneration:
        try:
            index = generation_input.checked_queue_index()
            state = load_generation_state_from_snapshot(
                path,
                index,
                generation_input.queue_sha256,
                validate_files=False,
            )
            # Full state admission already validated every item against the queue.
            items = cast(StateItems, state["items"])
            return _SavedGeneration(
                index,
                state,
                items,
                generation_result_from_items(generation_input, items),
            )
        except (BulkGenerationError, OSError, ValueError) as error:
            raise OfflineGenerationError(
                f"Offline generation result is invalid: {error}"
            ) from error

    def recover_unavailable_audio(
        self,
        generation_input: PregenerationInput,
        cancel_event: _Cancellation | None = None,
        voice_plan: VoicePlan | None = None,
    ) -> dict[str, object] | None:
        """Share the saved audio audit with session scheduling and the disk check."""

        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise OfflineGenerationCancelled(
                    "Offline speech generation was cancelled"
                )

        check_cancelled()
        path = generation_state_path(_generation_output(generation_input))
        if not path.is_file():
            return None
        try:
            index = generation_input.checked_queue_index()
            state = recover_unavailable_generation_audio(
                path,
                index,
                generation_input.queue_sha256,
                check_cancelled=check_cancelled,
            )
        except (BulkGenerationError, OSError, ValueError) as error:
            raise OfflineGenerationError(
                f"Unable to resume offline generation: {error}"
            ) from error
        self.refresh_progress(generation_input)
        requirements = self._disk_requirements.get()
        items = cast(StateItems, state["items"])
        if requirements is not None and generation_input.identity not in requirements:
            estimate = generation_resources_from_snapshot(
                index,
                items,
                generation_input.audio_event_omission_queue_ids,
            )
            requirements[generation_input.identity] = estimate.remaining_disk_bytes
        if voice_plan is not None and voice_plan.speaker_announcement_mode != "off":
            missing = missing_speaker_announcements(
                index.queue.items,
                items,
                state,
                voice_plan.speaker_announcement_mode,
            )
            if missing:
                # The normal scheduler skips committed lines. Passing only their
                # representative IDs lets bulk generation fill names without retakes.
                self.generate(
                    generation_input,
                    voice_plan,
                    cancel_event,
                    queue_ids=tuple(missing.values()),
                )
        return state

    def inspect_progress(
        self, generation_input: PregenerationInput
    ) -> OfflineGenerationProgress:
        """Inspect in-process progress or a subprocess's durable state."""
        with self._progress_lock:
            memory_progress = self._memory_progress_enabled
            startup_status = self._startup_status if memory_progress else None
            if (
                memory_progress
                and self._live_progress is not None
                and self._live_progress[0] == generation_input.identity
            ):
                return self._live_progress[1]
        output = _generation_output(generation_input)
        state_path = generation_state_path(output)
        if not state_path.is_file():
            return OfflineGenerationProgress(
                available=False, runtime_status=startup_status
            )
        try:
            progress = self._read_progress(state_path, generation_input)
        except (
            ValueError,
            OSError,
            UnicodeError,
            BulkGenerationError,
        ) as error:
            raise OfflineGenerationError(
                f"Unable to inspect offline generation progress: {error}"
            ) from error
        if not memory_progress:
            return progress
        progress = replace(
            progress,
            runtime_status=startup_status,
            active_phase=None,
            ready_line_ids=_durable_ready_line_ids(generation_input, progress),
        )
        with self._progress_lock:
            if (
                self._live_progress is not None
                and self._live_progress[0] == generation_input.identity
            ):
                return self._live_progress[1]
        return progress

    def _read_progress(
        self, state_path: Path, generation_input: PregenerationInput
    ) -> OfflineGenerationProgress:
        return self._progress_from_database(read_progress(state_path), generation_input)

    def _progress_from_database(
        self, snapshot: GenerationProgress, generation_input: PregenerationInput
    ) -> OfflineGenerationProgress:
        if snapshot.queue_sha256 != generation_input.queue_sha256:
            raise OfflineGenerationError("Offline generation progress is invalid")
        ready = set(
            _static_ready_line_ids(
                generation_input.story_index, generation_input.story_index_sha256
            )
            or ()
        )
        if snapshot.ready_lines:
            try:
                story = load_verified_story_index_document(
                    generation_input.story_index, generation_input.story_index_sha256
                )
            except OSError, StoryIndexError, ValueError:
                pass
            else:
                candidates = set(snapshot.ready_lines)
                ready.update(
                    record.line_id
                    for record in story.records
                    if (record.line_id, record.text_sha256) in candidates
                )
        active = snapshot.active
        return OfflineGenerationProgress(
            generated=snapshot.generated,
            failed=snapshot.failed,
            other_terminal=snapshot.other_terminal,
            live_fallbacks=snapshot.live_fallbacks,
            runtime_status=self._runtime_status(active),
            active_phase=(
                str(active.get("phase"))
                if isinstance(active, dict) and active.get("phase")
                else None
            ),
            ready_line_ids=tuple(sorted(ready)),
        )

    def _runtime_status(self, active: object) -> str | None:
        owner_pid = (
            active.get("generation_owner_pid", active.get("runtime_worker_pid"))
            if isinstance(active, dict)
            else None
        )
        process = self._process
        if isinstance(active, dict) and (
            (
                process is not None
                and owner_pid == process.pid
                and process.poll() is None
            )
            or (self._in_process_active and owner_pid == os.getpid())
        ):
            reported = active.get("runtime_status")
            if isinstance(reported, str) and reported.strip():
                return reported[:2000]
        return None

    def _base_arguments(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        output: Path,
        *,
        retries: int | None = None,
    ) -> list[str]:
        if not isinstance(generation_input, PregenerationInput):
            raise OfflineGenerationError("Offline generation input is invalid")
        if not isinstance(voice_plan, VoicePlan):
            raise OfflineGenerationError("Offline voice plan is invalid")
        if not generation_input.directory.name.endswith(generation_input.identity[:16]):
            raise OfflineGenerationError("Offline generation input identity changed")
        if retries is None:
            retries = 2 if supports_generation_seed(voice_plan.synthesis_backend) else 0
        generation_profile = (
            "default"
            if voice_plan.synthesis_backend == "pocket-tts"
            else voice_plan.synthesis_profile
        )
        arguments = [
            *self.command(),
            "generate",
            "--queue",
            str(generation_input.queue),
            "--expected-queue-sha256",
            generation_input.queue_sha256,
            "--output",
            str(output),
            "--cache-directory",
            str(_synthesis_cache_directory(generation_input)),
            "--voice-manifest",
            str(generation_input.voice_manifest),
            "--backend",
            voice_plan.synthesis_backend,
            "--generation-profile",
            generation_profile,
            "--approve-validated-audio",
            "--narrator-character",
            "Narrator",
            "--retries",
            str(retries),
        ]
        if voice_plan.synthesis_model:
            arguments.extend(("--model", voice_plan.synthesis_model))
        if voice_plan.synthesis_language:
            arguments.extend(("--language", voice_plan.synthesis_language))
        if (
            voice_plan.synthesis_backend == "coqui-xtts"
            and voice_plan.xtts_terms_accepted
        ):
            arguments.append("--accept-xtts-terms")
        for role in generation_input.narrator_fallback_roles:
            arguments.extend(("--narrator-fallback-role", role))
        if voice_plan.speaker_announcement_mode != "off":
            arguments.extend(
                ("--speaker-announcements", voice_plan.speaker_announcement_mode)
            )
        return arguments

    def _execute(
        self,
        arguments: list[str],
        generation_input: PregenerationInput,
        output: Path,
        *,
        cancel_event: _Cancellation | None = None,
        report_progress: bool = True,
    ) -> OfflineGenerationResult:
        with (
            self._reserve_backend(
                arguments[arguments.index("--backend") + 1], cancel_event
            )
            if self._backend_session is None and "--backend" in arguments
            else nullcontext()
        ):
            return self._execute_reserved(
                arguments,
                generation_input,
                output,
                cancel_event=cancel_event,
                report_progress=report_progress,
            )

    def _execute_reserved(
        self,
        arguments: list[str],
        generation_input: PregenerationInput,
        output: Path,
        *,
        cancel_event: _Cancellation | None = None,
        report_progress: bool = True,
    ) -> OfflineGenerationResult:
        if cancel_event is not None and cancel_event.is_set():
            raise OfflineGenerationCancelled("Offline speech generation was cancelled")
        session = self._backend_session
        backend_factory = (
            session.factory if session is not None else self.backend_factory
        )
        parsed: argparse.Namespace | None
        if backend_factory is not None and "--backend" in arguments:
            from vntts.authoring.cli_generation import (
                create_generation_parser,
                run_generation,
            )

            command_index = arguments.index("generate")
            parsed = create_generation_parser().parse_args(arguments[command_index:])
            if parsed.backend != "moss-tts" and (
                session is None or parsed.backend != session.runtime.backend
            ):
                parsed = None
        else:
            parsed = None
        if parsed is not None:
            with self._progress_lock:
                self._memory_progress_enabled = True
                self._in_process_active = True
                self._startup_status = (
                    "Starting OpenMOSS..." if parsed.backend == "moss-tts" else None
                )
                if (
                    self._live_progress is not None
                    and self._live_progress[0] != generation_input.identity
                ):
                    self._live_progress = None
            with GenerationStallWatchdog(cancel_event) as watchdog:

                def record_progress(event: GenerationProgressEvent) -> None:
                    watchdog.progress({"active": event.active})
                    if report_progress:
                        self._record_progress(event, generation_input)

                previous = self._incremental_progress
                observer = SessionProgressObserver(
                    record_progress, track_items=report_progress
                )
                if (
                    report_progress
                    and previous is not None
                    and previous[0] == generation_input.identity
                ):
                    observer.cursor = previous[1].cursor
                try:
                    run_generation(
                        parsed,
                        checked_queue=generation_input.checked_queue_index,
                        retained_references=session.references
                        if session is not None
                        else None,
                        backend_factory=backend_factory,
                        cancellation=cancel_event,
                        startup_progress=self._set_startup_status,
                        progress_observer=observer,
                        batch_render=self.generation_batch_size > 1,
                        fish_prefetch=(
                            session.fish_prefetch
                            if session is not None and parsed.backend == "fish-s2-pro"
                            else None
                        ),
                        transcribe_fish_batch=(
                            partial(
                                session.transcribe_fish_batch, cancel_event=cancel_event
                            )
                            if session is not None and parsed.backend == "fish-s2-pro"
                            else None
                        ),
                    )
                    current = self._incremental_progress
                    if (
                        report_progress
                        and current is not None
                        and current[0] == generation_input.identity
                    ):
                        current[1].cursor = observer.cursor
                except Exception as error:
                    # A result may have committed just before notification failed.
                    if report_progress:
                        with self._progress_lock:
                            self._live_progress = None
                            self._incremental_progress = None
                    if cancel_event is not None and cancel_event.is_set():
                        raise OfflineGenerationCancelled(
                            "Offline speech generation was cancelled"
                        ) from error
                    raise OfflineGenerationError(
                        f"Offline speech could not be generated: {error}"
                    ) from error
                finally:
                    with self._progress_lock:
                        self._in_process_active = False
                        self._startup_status = None
                if cancel_event is not None and cancel_event.is_set():
                    raise OfflineGenerationCancelled(
                        "Offline speech generation was cancelled"
                    )
                watchdog.progress()
                return _load_result(output, generation_input)
        with GenerationStallWatchdog(cancel_event) as watchdog:
            watchdog.progress({"active": {"phase": "subprocess"}})
            self._run_subprocess(
                arguments, cancel_event, generation_input=generation_input
            )
            watchdog.progress()
            return _load_result(output, generation_input)

    def _run_subprocess(
        self,
        arguments: list[str],
        cancel_event: _Cancellation | None,
        *,
        generation_input: PregenerationInput | None = None,
    ) -> None:
        with self._progress_lock:
            self._memory_progress_enabled = False
        command = tuple(arguments)
        base_executable = getattr(sys, "_base_executable", sys.executable)
        options: dict[str, dict[str, str]] = {
            "env": {
                **os.environ,
                "VNTTS_SPEECH_LOCAL_ASSETS_ONLY": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        }
        if (
            sys.platform == "win32"
            and not getattr(sys, "frozen", False)
            and command
            and os.path.normcase(command[0]) == os.path.normcase(sys.executable)
            and os.path.normcase(base_executable) != os.path.normcase(sys.executable)
        ):
            # Bypass the venv redirector so Popen owns the PID recorded by generation.
            command = (base_executable, *command[1:])
            options["env"]["__PYVENV_LAUNCHER__"] = sys.executable
        try:
            process = self.popen_factory(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                **options,
            )
        except OSError as error:
            raise OfflineGenerationError(
                f"Unable to start offline speech generation: {error}"
            ) from error

        self._process = process
        cancellation_witness = None
        terminated_owned_child = False

        def stop_owned_process() -> None:
            nonlocal terminated_owned_child
            terminated_owned_child = finish_captured_process(process)

        try:
            with cleanup_on_exit(
                stop_owned_process,
                description="Offline generation process cleanup",
            ):
                while True:
                    try:
                        stdout, stderr = process.communicate(timeout=0.1)
                        break
                    except subprocess.TimeoutExpired:
                        if cancel_event is not None and cancel_event.is_set():
                            cancellation_error = OfflineGenerationCancelled(
                                "Offline speech generation was cancelled"
                            )
                            cancellation_witness = _capture_cancelled_process(
                                generation_input, process, cancellation_error
                            )
                            raise cancellation_error from None
        except OfflineGenerationCancelled as error:
            if cancellation_witness is not None and terminated_owned_child:
                _reconcile_cancelled_process(cancellation_witness, process, error)
            raise
        finally:
            self._process = None
        if process.returncode:
            detail = last_output_line(stderr) or last_output_line(stdout)
            raise OfflineGenerationError(
                "Offline speech could not be generated"
                + (f": {detail}" if detail else ".")
            )

    def _set_startup_status(self, message: object) -> None:
        if isinstance(message, str) and message.strip():
            with self._progress_lock:
                self._startup_status = message.strip()[:2000]

    def _record_progress(
        self, event: GenerationProgressEvent, generation_input: PregenerationInput
    ) -> None:
        if event.queue_sha256 != generation_input.queue_sha256:
            raise OfflineGenerationError("Offline generation progress is invalid")
        cached = self._incremental_progress
        if event.reset:
            accumulator = _IncrementalGenerationProgress()
            self._incremental_progress = generation_input.identity, accumulator
        elif cached is not None and cached[0] == generation_input.identity:
            accumulator = cached[1]
        else:
            raise OfflineGenerationError(
                "Offline generation progress was not initialized"
            )
        before, reusable = _progress_readiness_stamp(generation_input.story_index)
        if not reusable or accumulator.source_stamp != before:
            static_ready = _static_ready_line_ids(
                generation_input.story_index, generation_input.story_index_sha256
            )
            if _progress_readiness_stamp(generation_input.story_index)[0] != before:
                static_ready = None
            accumulator.set_static_ready(static_ready or ())
            # A temporary read error can leave metadata unchanged. Retry at
            # the next event even when no further full reset is expected.
            accumulator.source_stamp = (
                before if reusable and static_ready is not None else None
            )
        for item in event.items:
            accumulator.update(item)
        active = event.active
        progress = OfflineGenerationProgress(
            generated=accumulator.counts["generated"],
            failed=accumulator.counts["failed"],
            other_terminal=accumulator.counts["other"],
            live_fallbacks=accumulator.counts["live_fallback"],
            runtime_status=self._runtime_status(active),
            active_phase=(
                str(active.get("phase"))
                if isinstance(active, dict) and active.get("phase")
                else None
            ),
            ready_line_ids=accumulator.ready_line_ids,
        )
        with self._progress_lock:
            self._live_progress = generation_input.identity, progress

    def refresh_progress(self, generation_input: PregenerationInput) -> None:
        """Refresh memory after a recovery decision committed outside generation."""
        with self._progress_lock:
            if not self._memory_progress_enabled:
                return
            if self._incremental_progress is not None:
                self._incremental_progress[1].cursor = None
        state_path = generation_state_path(_generation_output(generation_input))
        try:
            progress = self._read_progress(state_path, generation_input)
            with self._progress_lock:
                self._live_progress = generation_input.identity, progress
        except (
            OSError,
            UnicodeError,
            ValueError,
            BulkGenerationError,
            OfflineGenerationError,
        ):
            pass


def _ensure_remaining_disk_space(generation_input: PregenerationInput) -> None:
    try:
        estimate = estimate_generation_resources(generation_input)
    except GenerationQueueUnavailable:
        # Leave queue diagnostics to the worker, but still preflight saved work.
        _preflight_generation_authority(
            generation_state_path(generation_input.output_directory),
            generation_input.queue_sha256,
        )
        return
    except PregenerationSetupError as error:
        raise OfflineGenerationError(str(error)) from error
    _check_disk_space(generation_input, estimate.remaining_disk_bytes)


def _check_disk_space(generation_input: PregenerationInput, remaining: int) -> None:
    if remaining == 0:
        return
    required = remaining + 1_048_576
    free = shutil.disk_usage(generation_input.directory.parent).free
    if free < required:
        raise OfflineGenerationError(
            "Not enough free disk space to generate the remaining offline audio: "
            f"need about {_megabytes(required)} MB, have {_megabytes(free)} MB. "
            "Free space or choose fewer stories, then retry; saved work stays."
        )


def _megabytes(value: int) -> int:
    return max(1, (value + 999_999) // 1_000_000)


def _preflight_generation_authority(path: Path, queue_sha256: str) -> None:
    if not path.exists():
        return
    try:
        if read_progress_queue_sha256(path) != queue_sha256:
            raise ValueError("Generation state belongs to another queue")
    except (OSError, ValueError) as error:
        raise OfflineGenerationError(
            f"Saved generation authority is invalid: {error}"
        ) from error


def _generation_output(generation_input: PregenerationInput) -> Path:
    if not isinstance(generation_input, PregenerationInput):
        raise OfflineGenerationError("Offline generation input is invalid")
    try:
        require_registered_output(generation_input.output_directory)
    except (OSError, ValueError) as error:
        raise OfflineGenerationError(str(error)) from error
    return generation_input.output_directory


def runtime_generation_state_path(generation_input: PregenerationInput) -> Path:
    """Return the transactional working state used during generation and playback."""
    return generation_state_path(_generation_output(generation_input))


def _progress_readiness_stamp(
    story_index: Path,
) -> tuple[tuple[tuple[int, ...] | None, ...], bool]:
    story = story_index.expanduser().resolve()
    evidence = story.with_name("source-audio-semantic-evidence.json")
    stamps: list[tuple[int, ...] | None] = []
    reusable = True
    for path in (story, evidence):
        try:
            resolved = path.resolve()
            signature = reusable_file_signature(resolved)
            if signature is None:
                # Coarse timestamps and Windows creation times can detect some
                # concurrent changes but cannot prove unchanged bytes later.
                reusable = False
                stamps.append(_recording_fingerprint(resolved))
            else:
                stamps.append(signature)
        except FileNotFoundError:
            stamps.append(None)
        except OSError:
            reusable = False
            stamps.append(None)
    return tuple(stamps), reusable


def _static_ready_line_ids(
    story_index: Path, story_index_sha256: str
) -> tuple[str, ...] | None:
    """Distinguish unavailable input from a verified empty selection."""
    try:
        if sha256_file(story_index) != story_index_sha256:
            return ()
        evidence_sha256 = hashlib.sha256(
            read_source_audio_evidence_bytes(story_index, strict=True)
        ).hexdigest()
        return _cached_static_ready_line_ids(
            story_index, story_index_sha256, evidence_sha256
        )
    except OSError:
        return None
    except StoryIndexError, TypeError, ValueError:
        return ()


@lru_cache(maxsize=16)
def _cached_static_ready_line_ids(
    story_index: Path, story_index_sha256: str, evidence_sha256: str
) -> tuple[str, ...]:
    story = load_verified_story_index_document(story_index, story_index_sha256)
    evidence_payload = read_source_audio_evidence_bytes(story_index, strict=True)
    if hashlib.sha256(evidence_payload).hexdigest() != evidence_sha256:
        raise ValueError("Story audio evidence changed while it was being read")
    completion = story.metadata.get("source_audio_completion")
    completion_contract = completion if isinstance(completion, str) else None
    authoritative_line_ids = validated_source_audio_coverage(
        story_index, story, evidence_payload=evidence_payload
    )
    return tuple(
        record.line_id
        for record in story.records
        if not record.speakable
        or (
            has_authoritative_source_audio(
                record, completion_contract, authoritative_line_ids
            )
        )
    )


def _durable_ready_line_ids(
    generation_input: PregenerationInput, progress: OfflineGenerationProgress
) -> tuple[str, ...]:
    """Keep processed counts separate from admitted playback during cold startup."""
    ready = set(
        _static_ready_line_ids(
            generation_input.story_index, generation_input.story_index_sha256
        )
        or ()
    )
    state_path = runtime_generation_state_path(generation_input)
    if not state_path.is_file():
        return tuple(sorted(ready))
    try:
        library = GeneratedAudioLibrary.load_optional(state_path)
        if (
            library is None
            or library.index.metadata.get("source_queue_sha256")
            != generation_input.queue_sha256
        ):
            return tuple(sorted(ready))
        story = load_verified_story_index_document(
            generation_input.story_index, generation_input.story_index_sha256
        )
        candidates = set(progress.ready_line_ids)
        for record in story.records:
            if record.line_id in candidates and (
                library.has_entry(record.line_id, record.text_sha256)
                or library.find_audio_event_omission(record.line_id, record.text_sha256)
                is not None
            ):
                ready.add(record.line_id)
    except OSError, StoryIndexError, TypeError, ValueError:
        return tuple(sorted(ready))
    return tuple(sorted(ready))


def validate_offline_generation_result(
    generation_input: PregenerationInput,
    generation_result: OfflineGenerationResult,
    action: str,
    *,
    error_type: type[Exception] = OfflineGenerationError,
) -> None:
    """Bind a typed generation result to its one deterministic output directory."""
    if not isinstance(generation_input, PregenerationInput):
        raise error_type("Offline generation input is invalid")
    if not isinstance(generation_result, OfflineGenerationResult):
        raise error_type("Offline generation result is invalid")
    if (
        generation_result.output.resolve()
        != _generation_output(generation_input).resolve()
    ):
        raise error_type(f"Offline {action} output identity changed")


def _synthesis_cache_directory(generation_input: PregenerationInput) -> Path:
    job_directory = Path(generation_input.directory).parent
    name = job_directory.name
    is_job_identity = len(name) == 24 and all(
        character in "0123456789abcdef" for character in name
    )
    root = job_directory.parent if is_job_identity else job_directory
    return root / "synthesis-cache"


def _load_result(
    output: Path, generation_input: PregenerationInput
) -> OfflineGenerationResult:
    state_path = generation_state_path(output)
    if not state_path.is_file():
        raise OfflineGenerationError(
            "Offline generation finished without publishing its result"
        )
    try:
        progress = read_progress(state_path, for_recovery=True)
        if progress.queue_sha256 != generation_input.queue_sha256:
            raise ValueError("Generation state belongs to another queue")
    except (BulkGenerationError, OSError, ValueError) as error:
        raise OfflineGenerationError(
            f"Offline generation result is invalid: {error}"
        ) from error
    return OfflineGenerationResult(
        output=output,
        state=state_path,
        generated=progress.generated,
        failed=progress.failed,
        other_terminal=progress.other_terminal,
        pending_review=progress.pending_review,
        cancelled=progress.cancelled,
        live_fallbacks=progress.live_fallbacks,
        recovery_queue_ids=progress.recovery_queue_ids,
    )


def _queue_ids(values: object) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)) or not values:
        raise OfflineGenerationError("Offline repair requires exact queue IDs")
    result: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise OfflineGenerationError("Offline repair queue ID is invalid")
        result.append(value)
    if len(result) != len(set(result)):
        raise OfflineGenerationError("Offline repair queue IDs are duplicated")
    return tuple(sorted(result))


def _reconcile_cancelled_process(
    cancellation_witness: GenerationCancellationWitness,
    process: subprocess.Popen[str],
    error: OfflineGenerationCancelled,
) -> None:
    try:
        reconcile_generation_cancellation(cancellation_witness, process)
    except (BulkGenerationError, OSError, ValueError) as reconcile_error:
        error.add_note(f"Cancellation state could not be reconciled: {reconcile_error}")


def _capture_cancelled_process(
    generation_input: PregenerationInput | None,
    process: subprocess.Popen[str],
    cancellation_error: OfflineGenerationCancelled,
) -> GenerationCancellationWitness | None:
    cancellation_witness = None
    if generation_input is not None:
        try:
            cancellation_witness = capture_generation_cancellation(
                _generation_output(generation_input),
                generation_input.queue,
                generation_input.queue_sha256,
                process,
            )
        except (
            BulkGenerationError,
            OSError,
            ValueError,
        ) as witness_error:
            cancellation_error.add_note(
                f"Cancellation authority unavailable: {witness_error}"
            )
    return cancellation_witness


def _cancelled_repair_options(
    saved: Mapping[str, object],
    action: str,
) -> tuple[str | None, int, list[str]]:
    resume_options: list[str] = []
    repair = saved.get("failure_repair")
    if generation_item_status(saved) == "cancelled" and isinstance(repair, dict):
        option, retries = _repair_option(str(repair["strategy"]))
        if repair["strategy"] == "sentence_boundary_segmentation":
            resume_options = ["--segment-pause-ms", str(repair["pause_ms"])]
        elif repair["strategy"] == "inline_pause_marker":
            resume_options = ["--inline-pause-ms", str(repair["pause_ms"])]
    else:
        option, retries = _repair_option(action)
    failure = saved.get("failure")
    if isinstance(failure, dict) and failure.get("kind") == "cancelled":
        previous = failure.get("previous_failure")
        failure = previous.get("failure") if isinstance(previous, dict) else None
    if (
        isinstance(failure, dict)
        and failure.get("kind") == "generated_audio_unavailable"
    ):
        resume_options.append("--regenerate-existing")
    return option, retries, resume_options


def _repair_option(action: str) -> tuple[str | None, int]:
    options = {
        "safe_resume": (None, 0),
        "sentence_boundary_segmentation": ("--sentence-segment-failed", 0),
        "edge_silence_trim": ("--trim-edge-silence-failed", 0),
        "bounded_seed_retry": ("--bounded-seed-failed", 2),
        "inline_pause_marker": ("--inline-pause-failed", 0),
        "offline_fallback_backend": ("--offline-fallback-failed", 0),
    }
    try:
        option, retries = options[action]
    except KeyError as error:
        raise OfflineGenerationError(
            f"Offline repair action is unsupported: {action!r}"
        ) from error
    return option, retries


__all__ = [
    "OfflineGenerationCancelled",
    "OfflineGenerationError",
    "OfflineGenerationProgress",
    "OfflineGenerationResult",
    "OfflineGenerationWorker",
    "runtime_generation_state_path",
    "validate_offline_generation_result",
]

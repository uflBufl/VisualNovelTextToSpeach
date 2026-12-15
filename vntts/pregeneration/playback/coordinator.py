"""One application-owned renderer with bounded, session-owned audition work."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from secrets import token_hex
from threading import Event, Lock, RLock
from time import monotonic

from vntts.document_identity import canonical_document_sha256
from vntts.pregeneration.jobs.voices import VoiceGroup, VoicePlan
from vntts.pregeneration.playback.audition import (
    PreviewChunkListener,
    ProgressReporter,
    VoiceAuditionCancelled,
    VoiceAuditionError,
    VoiceAuditionPreview,
    VoiceAuditionPreviewService,
    VoiceAuditionReference,
    _backend_config,
    _Cancellation,
    _count_audition,
    _validate_request,
    measure_audition_phase,
    streams_preview,
)
from vntts.settings import AppSettings
from vntts.speech.synthesis import SynthesisChunk
from vntts.speech.worker.client import FatalSpeechWorkerError
from vntts.speech.worker.factories import FishWorkerHandoff
from vntts.support import performance_operation_id, record_background_operation

PreviewInput = tuple[VoiceGroup, str, str | None]


class VoiceAuditionCancellation(Event):
    """Distinguish an explicit stop from detaching a navigating listener."""

    def __init__(self) -> None:
        super().__init__()
        self.stop_requested = False

    def stop(self) -> None:
        self.stop_requested = True
        self.set()


class _DeferredPreview(VoiceAuditionCancelled):
    """Shared startup completed; an explicit preview takes the next render."""


def _context_key(
    plan: VoicePlan, group: VoiceGroup, source: str, text: str | None
) -> str:
    # Decisions, other candidates and the narrator can change independently of
    # this phrase. Authorization of the selected recording is checked separately.
    candidate = _validate_request(plan, group, source)
    return canonical_document_sha256(
        {
            "source": source,
            "character": candidate.source_character,
            "speaker": candidate.source_speaker,
            "references": candidate.reference_sha256s,
            "transcript": candidate.reference_transcript,
            "text": group.sample_text if text is None else text,
            "backend": plan.synthesis_backend,
            "model": plan.synthesis_model,
            "recording_model": plan.recording_model,
            "language": plan.synthesis_language,
            "profile": plan.synthesis_profile,
            "cloning": plan.pocket_voice_cloning,
            "terms": plan.xtts_terms_accepted,
        }
    )


def _authority(plan: VoicePlan) -> tuple[str | None, str | None]:
    return plan.voice_manifest, plan.voice_manifest_sha256


def _for_group(
    preview: VoiceAuditionPreview, group: VoiceGroup
) -> VoiceAuditionPreview:
    if preview.group_id == group.group_id:
        return preview
    return replace(preview, group_id=group.group_id)


@dataclass(frozen=True)
class _ReadyPreview:
    preview: VoiceAuditionPreview
    audio_stamp: tuple[tuple[object, ...], ...]
    authority: tuple[str | None, str | None]


@dataclass
class _Job:
    session: VoiceAuditionSession
    key: str
    plan: VoicePlan
    group: VoiceGroup
    source: str
    text: str | None
    foreground: bool = False
    automatic: bool = False
    waiters: int = 0
    stop_requested: bool = False
    cancel: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    preview: VoiceAuditionPreview | None = None
    error: Exception | None = None
    progress: list[ProgressReporter] = field(default_factory=list)
    input_stamp: tuple[tuple[object, ...], ...] | None = None
    chunks: list[SynthesisChunk] = field(default_factory=list)
    listeners: list[PreviewChunkListener] = field(default_factory=list)
    progress_message: str | None = None
    rendering: bool = False
    operation_id: str = field(
        default_factory=lambda: performance_operation_id.get() or token_hex(16)
    )
    queued_at: float = field(default_factory=monotonic)


class VoiceAuditionCoordinator:
    """Keep model lifetime independent of windows; schedule between renders."""

    def __init__(
        self,
        service: VoiceAuditionPreviewService,
        *,
        background_available: Callable[[], bool] = lambda: True,
    ) -> None:
        self.service = service
        self.background_available = background_available
        self._lock = Lock()
        self._cache_lock = Lock()
        self._progress_lock = RLock()
        self._pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="voice-audition"
        )
        self._pending: list[_Job] = []
        self._running: _Job | None = None
        self._draining = False
        self._closed = False
        self._suspended = False
        self._sessions: set[VoiceAuditionSession] = set()
        self._warmup_cancel: Event | None = None
        self._warmup_session: VoiceAuditionSession | None = None
        self._warmup_settings: AppSettings | None = None

    def session(self) -> VoiceAuditionSession:
        with self._lock:
            if self._closed:
                raise VoiceAuditionError("Voice audition coordinator is closed")
            session = VoiceAuditionSession(self)
            self._sessions.add(session)
            return session

    def suspend(self) -> None:
        """Explicit unload/reading drops speculation without stopping another owner."""
        with self._lock:
            self._suspended = True
            self._cancel_warmup()
            for session in self._sessions:
                session._ready.clear()
                self._cancel_session(session, background_only=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel_warmup()
            for session in self._sessions:
                self._cancel_session(session)
        self._pool.shutdown(wait=True)
        self.service.close()

    def cancel_warmup(self) -> None:
        with self._lock:
            self._cancel_warmup()

    def _cancel_warmup(self) -> None:
        if self._warmup_cancel is not None:
            self._warmup_cancel.set()

    def _warmup(
        self, session: VoiceAuditionSession, settings: AppSettings, cancel: Event
    ) -> None:
        try:
            with self._lock:
                if (
                    cancel.is_set()
                    or self._closed
                    or session._closed
                    or self._suspended
                    or not self.background_available()
                ):
                    return
            self.service.warmup(settings, cancel_event=cancel)
        except Exception:
            # Missing installed assets leave the normal explicit preview available.
            pass
        finally:
            with self._lock:
                if self._warmup_cancel is cancel:
                    self._warmup_cancel = None
                    self._warmup_session = None
                    self._warmup_settings = None

    def _cancel_session(
        self, session: VoiceAuditionSession, *, background_only: bool = False
    ) -> None:
        for key, job in tuple(session._jobs.items()):
            if not background_only or not job.foreground:
                job.cancel.set()
                if job is not self._running:
                    if job in self._pending:
                        self._pending.remove(job)
                    job.error = VoiceAuditionCancelled(
                        "Voice audition generation was cancelled"
                    )
                    job.done.set()
                    session._jobs.pop(key, None)

    def _submit(self, job: _Job) -> None:
        self._pending.append(job)
        job.session._jobs[job.key] = job
        if not self._draining:
            self._draining = True
            self._pool.submit(self._drain)

    def _progress_message(self, job: _Job) -> str | None:
        running = self._running
        if running is job:
            return job.progress_message
        if running is not None:
            if not running.rendering and _backend_config(
                running.plan
            ) == _backend_config(job.plan):
                return running.progress_message
            return "Waiting for the current voice preview to finish..."
        return "Waiting to prepare the voice preview..."

    def _report_progress(self, job: _Job, message: str) -> None:
        with self._progress_lock:
            with self._lock:
                job.progress_message = message
                listeners = [*job.progress]
                if not job.rendering:
                    for pending in self._pending:
                        if not pending.cancel.is_set() and _backend_config(
                            pending.plan
                        ) == _backend_config(job.plan):
                            listeners.extend(pending.progress)
            for listener in listeners:
                listener(message)

    def _replay_progress(self, job: _Job, progress: ProgressReporter) -> None:
        with self._progress_lock:
            with self._lock:
                message = self._progress_message(job)
            if message is not None:
                progress(message)

    def _before_render(self, job: _Job) -> None:
        with self._lock:
            if job.cancel.is_set():
                raise VoiceAuditionCancelled("Voice audition generation was cancelled")
            if not job.foreground and any(
                pending.foreground and not pending.cancel.is_set()
                for pending in self._pending
            ):
                raise _DeferredPreview("Explicit voice preview takes priority")
            job.rendering = True

    def _publish_chunk(self, job: _Job, chunk: SynthesisChunk) -> None:
        # A click can join an automatic render. Keep the prefix until the
        # job completes and serialize its delivery with new chunks.
        with self._lock:
            job.chunks.append(chunk)
            for listener in job.listeners:
                listener(chunk)

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._draining = False
                    return
                foreground = next(
                    (job for job in self._pending if job.foreground), None
                )
                job = foreground or self._pending[0]
                self._pending.remove(job)
                self._running = job
            ready_stamp: tuple[tuple[object, ...], ...] = ()
            operation_token = performance_operation_id.set(job.operation_id)
            record_background_operation(
                "pregeneration-audition-queue-wait",
                (monotonic() - job.queued_at) * 1000,
                "complete",
                operation_id=job.operation_id,
                timing_scope="queue-wait",
            )
            try:
                ready_stamp = self._run_job(job)
            except _DeferredPreview:
                with self._lock:
                    self._running = None
                    self._pending.append(job)
                    job.progress_message = None
                continue
            except Exception as error:
                job.error = error
                cause: BaseException | None = error
                while cause is not None:
                    if isinstance(cause, FatalSpeechWorkerError):
                        with self._lock:
                            self._suspended = True
                            self._cancel_warmup()
                            for session in self._sessions:
                                self._cancel_session(session, background_only=True)
                            if not job.rendering:
                                for pending in tuple(self._pending):
                                    if _backend_config(pending.plan) == _backend_config(
                                        job.plan
                                    ):
                                        self._pending.remove(pending)
                                        pending.error = error
                                        pending.session._failures[pending.key] = str(
                                            error
                                        )
                                        pending.session._jobs.pop(pending.key, None)
                                        pending.done.set()
                        break
                    cause = cause.__cause__
            finally:
                performance_operation_id.reset(operation_token)
            with self._lock:
                if (
                    job.preview is not None
                    and job.error is None
                    and not job.cancel.is_set()
                    and not job.session._closed
                ):
                    job.session._ready[job.key] = _ReadyPreview(
                        job.preview, ready_stamp, _authority(job.plan)
                    )
                if job.error is not None and not isinstance(
                    job.error, VoiceAuditionCancelled
                ):
                    job.session._failures[job.key] = (
                        str(job.error) or type(job.error).__name__
                    )
                elif job.preview is not None:
                    job.session._failures.pop(job.key, None)
                if job.session._jobs.get(job.key) is job:
                    job.session._jobs.pop(job.key, None)
                self._running = None
                job.done.set()

    def _run_job(self, job: _Job) -> tuple[tuple[object, ...], ...]:
        if job.cancel.is_set():
            raise VoiceAuditionCancelled("Voice audition generation was cancelled")
        stamp = self.service.authorization_stamp(job.plan, job.group, job.source)
        preview = self.service.lookup(
            job.plan,
            job.group,
            job.source,
            text=job.text,
            cancel_event=job.cancel,
        )
        if preview is None:
            with self._lock:
                job.input_stamp = stamp
                if not job.foreground and (
                    self._suspended
                    or not self.background_available()
                    or not (job.automatic or self.service.can_prefetch(job.plan))
                ):
                    raise VoiceAuditionCancelled(
                        "Background voice preparation is paused"
                    )
            preview = self.service.generate(
                job.plan,
                job.group,
                job.source,
                text=job.text,
                cancel_event=_SharedPreparationCancellation(self, job),
                progress=lambda message: self._report_progress(job, message),
                before_render=lambda: self._before_render(job),
                on_chunk=(
                    (lambda chunk: self._publish_chunk(job, chunk))
                    if streams_preview(job.plan)
                    else None
                ),
            )
        job.preview = preview
        if stamp != self.service.authorization_stamp(job.plan, job.group, job.source):
            raise VoiceAuditionError("Voice inputs changed during preview preparation")
        return self.service.audio_stamp(preview)


class VoiceAuditionSession:
    """A window can abandon its requests without closing the shared renderer."""

    supports_prefetch = True

    def __init__(self, owner: VoiceAuditionCoordinator) -> None:
        self.owner = owner
        self._jobs: dict[str, _Job] = {}
        self._ready: dict[str, _ReadyPreview] = {}
        self._closed = False
        self._failures: dict[str, str] = {}

    @property
    def backend(self) -> object | None:
        return self.owner.service.backend

    @property
    def preparing(self) -> bool:
        with self.owner._lock:
            return any(not job.cancel.is_set() for job in self._jobs.values())

    def can_prepare_automatically(self) -> bool:
        with self.owner._lock:
            return bool(
                not self._closed
                and not self.owner._closed
                and not self.owner._suspended
                and self.owner.background_available()
            )

    def warmup(self, settings: AppSettings) -> None:
        with self.owner._lock:
            if (
                self._closed
                or self.owner._closed
                or not self.owner.background_available()
                or self.owner._running is not None
                or self.owner._pending
                or settings.speech_backend
                not in {"moss-tts", "pocket-tts", "zonos3-mini"}
            ):
                return
            if (
                self.owner._warmup_session is self
                and self.owner._warmup_settings == settings
                and self.owner._warmup_cancel is not None
                and not self.owner._warmup_cancel.is_set()
            ):
                return
            self.owner._cancel_warmup()
            self.owner._suspended = False
            cancel = Event()
            self.owner._warmup_cancel = cancel
            self.owner._warmup_session = self
            self.owner._warmup_settings = settings
            self.owner._pool.submit(self.owner._warmup, self, settings, cancel)

    def cancel_warmup(self) -> None:
        with self.owner._lock:
            if self.owner._warmup_session is self and not any(
                job.foreground and not job.cancel.is_set()
                for job in self._jobs.values()
            ):
                self.owner._cancel_warmup()

    @measure_audition_phase("request")
    def generate(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
        cancel_event: _Cancellation | None = None,
        progress: ProgressReporter | None = None,
        automatic: bool = False,
        on_chunk: PreviewChunkListener | None = None,
    ) -> VoiceAuditionPreview:
        with self.owner._lock:
            if self._closed or self.owner._closed:
                raise VoiceAuditionError("Voice audition session is closed")
        if automatic:
            if cancel_event is not None and cancel_event.is_set():
                raise VoiceAuditionCancelled("Voice audition generation was cancelled")
            ready = self.peek(
                plan, group, candidate_source_id, text=text, revalidate=False
            )
            if ready is not None:
                return ready
        key = _context_key(plan, group, candidate_source_id, text)
        stamp = self.owner.service.authorization_stamp(plan, group, candidate_source_id)
        if not automatic:
            with self.owner._lock:
                self._failures.pop(key, None)
        # Saved audio does not queue behind an unrelated model render.
        with self.owner._cache_lock:
            preview = self.owner.service.lookup(
                plan, group, candidate_source_id, text=text, cancel_event=cancel_event
            )
            if preview is not None:
                if stamp != self.owner.service.authorization_stamp(
                    plan, group, candidate_source_id
                ):
                    raise VoiceAuditionError(
                        "Voice inputs changed during preview preparation"
                    )
                with self.owner._lock:
                    if not self._closed:
                        self._ready[key] = _ReadyPreview(
                            preview,
                            self.owner.service.audio_stamp(preview),
                            _authority(plan),
                        )
                return preview
        with self.owner._lock:
            if self._closed or self.owner._closed:
                raise VoiceAuditionError("Voice audition session is closed")
            if automatic:
                if self.owner._suspended or not self.owner.background_available():
                    raise VoiceAuditionCancelled(
                        "Background voice preparation is paused"
                    )
            else:
                self.owner._suspended = False
                warming = self.owner._warmup_settings
                if warming is not None and (
                    warming.speech_backend != plan.synthesis_backend
                    or warming.tts_model != plan.synthesis_model
                    or warming.effective_tts_profile != plan.synthesis_profile
                    or warming.tts_language != plan.synthesis_language
                ):
                    self.owner._cancel_warmup()
            job = self._jobs.get(key)
            if job is None or job.cancel.is_set():
                job = _Job(
                    self,
                    key,
                    plan,
                    group,
                    candidate_source_id,
                    text,
                    foreground=not automatic,
                    automatic=automatic,
                )
                self.owner._submit(job)
            else:
                job.foreground = job.foreground or not automatic
                job.automatic = job.automatic or automatic
            # A different manifest needs the full re-authorization below.
            if (
                automatic
                or _authority(job.plan) != _authority(plan)
                or (job.input_stamp is not None and job.input_stamp != stamp)
            ):
                on_chunk = None
            if on_chunk is not None:
                for chunk in job.chunks:
                    on_chunk(chunk)
                job.listeners.append(on_chunk)
            if progress is not None:
                job.progress.append(progress)
            job.waiters += 1
        try:
            if progress is not None:
                self.owner._replay_progress(job, progress)
            preview = _wait_for_preview(job, cancel_event)
            if _authority(job.plan) != _authority(plan):
                # The renderer may have started before another role was saved.
                # Its admission cannot authorize playback under another manifest.
                checked = self.peek(plan, group, candidate_source_id, text=text)
                if checked is None:
                    raise VoiceAuditionError(
                        "Voice inputs changed during preview preparation"
                    )
                return checked
            return _for_group(preview, group)
        finally:
            if progress is not None or on_chunk is not None:
                with self.owner._lock:
                    if progress is not None:
                        job.progress.remove(progress)
                    if on_chunk is not None:
                        job.listeners.remove(on_chunk)

    def peek(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
        revalidate: bool = True,
    ) -> VoiceAuditionPreview | None:
        """Check admitted audio; only workers may opt into cache revalidation."""
        key = _context_key(plan, group, candidate_source_id, text)
        authority = _authority(plan)
        with self.owner._lock:
            if self._closed or self.owner._closed:
                return None
            ready = self._ready.get(key)
            if ready is None:
                # A finished admission can be shared across Stories and Voices.
                for session in self.owner._sessions:
                    if key in session._ready:
                        ready = self._ready[key] = session._ready[key]
                        break
        if ready is None:
            return None
        service = self.owner.service
        try:
            preview: VoiceAuditionPreview | None = ready.preview
            if ready.authority != authority:
                preview = (
                    service.rebind_catalog_preview(ready.preview, plan, group)
                    if ready.authority[0]
                    else None
                )
            audio_stamp = ready.audio_stamp
            if preview is None or not service.authorization_unchanged(
                preview.input_stamp + audio_stamp
            ):
                if not revalidate:
                    return None
                # Hard-link creation can change ctime without changing the audio.
                inputs = service.authorization_stamp(plan, group, candidate_source_id)
                audio_stamp = service.audio_stamp(ready.preview)
                checked = service.lookup(plan, group, candidate_source_id, text=text)
                if (
                    checked is not None
                    and checked.audio_sha256 == ready.preview.audio_sha256
                    and service.authorization_unchanged(inputs + audio_stamp)
                ):
                    preview = replace(checked, reused=ready.preview.reused)
                else:
                    preview = None
            if preview is not None:
                if preview is ready.preview:
                    return _for_group(preview, group)
                with self.owner._lock:
                    if not self._closed and self._ready.get(key) is ready:
                        self._ready[key] = _ReadyPreview(
                            preview, audio_stamp, authority
                        )
                        return _for_group(preview, group)
        except OSError, ValueError, VoiceAuditionError:
            if not revalidate:
                return None
        with self.owner._lock:
            if self._ready.get(key) is ready and ready.authority == authority:
                self._ready.pop(key)
        return None

    @measure_audition_phase("restore-cache")
    def restore_cached(
        self,
        plan: VoicePlan,
        requests: Sequence[PreviewInput],
        *,
        cancel_event: _Cancellation | None = None,
    ) -> None:
        """Admit existing disk samples in a worker without loading a TTS engine."""
        _count_audition("candidate_count", len(requests))
        for group, source, text in requests:
            if cancel_event is not None and cancel_event.is_set():
                raise VoiceAuditionCancelled("Cached audition loading was cancelled")
            with self.owner._lock:
                if self._closed or self.owner._closed:
                    return
            try:
                self._restore_cached_preview(plan, group, source, text, cancel_event)
            except VoiceAuditionCancelled:
                raise
            except OSError, ValueError, VoiceAuditionError:
                continue

    def _restore_cached_preview(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        source: str,
        text: str | None,
        cancel_event: _Cancellation | None,
    ) -> None:
        if self.peek(plan, group, source, text=text, revalidate=False) is not None:
            return
        key = _context_key(plan, group, source, text)
        with self.owner._cache_lock:
            if not self.owner.service.has_cached_preview(
                plan, group, source, text=text
            ):
                return
            stamp = self.owner.service.authorization_stamp(plan, group, source)
            preview = self.owner.service.lookup(
                plan, group, source, text=text, cancel_event=cancel_event
            )
            if preview is None or not self.owner.service.authorization_unchanged(stamp):
                return
            if cancel_event is not None and cancel_event.is_set():
                raise VoiceAuditionCancelled("Cached audition loading was cancelled")
            ready = _ReadyPreview(
                preview,
                self.owner.service.audio_stamp(preview),
                _authority(plan),
            )
            with self.owner._lock:
                if not self._closed and not self.owner._closed:
                    self._ready[key] = ready

    def preparation_state(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
    ) -> str:
        if self.peek(plan, group, candidate_source_id, text=text) is not None:
            return "ready"
        key = _context_key(plan, group, candidate_source_id, text)
        with self.owner._lock:
            job = self._jobs.get(key)
            if job is not None and not job.cancel.is_set():
                return "preparing" if self.owner._running is job else "queued"
            return "failed" if key in self._failures else "not-prepared"

    def preparation_error(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
    ) -> str | None:
        if self.peek(plan, group, candidate_source_id, text=text) is not None:
            return None
        key = _context_key(plan, group, candidate_source_id, text)
        with self.owner._lock:
            return self._failures.get(key)

    def preparation_progress(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
    ) -> str | None:
        key = _context_key(plan, group, candidate_source_id, text)
        with self.owner._lock:
            job = self._jobs.get(key)
            if job is None or job.cancel.is_set():
                return None
            return self.owner._progress_message(job)

    def prefetch(
        self,
        plan: VoicePlan,
        requests: Sequence[PreviewInput],
        *,
        automatic: bool = False,
    ) -> None:
        selected: dict[str, PreviewInput] = {}
        for group, source, text in requests:
            key = _context_key(plan, group, source, text)
            selected.setdefault(key, (group, source, text))
            if len(selected) == 3:
                break
        with self.owner._lock:
            if self._closed or self.owner._closed:
                return
            self._cancel_displaced_jobs(set(selected))
            if self.owner._suspended or not self.owner.background_available():
                return
            for key, (group, source, text) in selected.items():
                if key in self._ready or key in self._failures:
                    continue
                job = self._jobs.get(key)
                if job is None or job.cancel.is_set():
                    self.owner._submit(
                        _Job(self, key, plan, group, source, text, automatic=automatic)
                    )
                elif automatic:
                    job.automatic = True
            # Current targets precede stale speculative neighbours.
            pending = self.owner._pending
            prioritized = [
                self._jobs[key]
                for key in selected
                if key in self._jobs and self._jobs[key] in pending
            ]
            self.owner._pending = prioritized + [
                job for job in pending if job not in prioritized
            ]

    def _cancel_displaced_jobs(self, keys: set[str]) -> None:
        for key, job in tuple(self._jobs.items()):
            if (
                key not in keys
                and not job.foreground
                and job is not self.owner._running
            ):
                job.cancel.set()
                if job in self.owner._pending:
                    self.owner._pending.remove(job)
                    job.error = VoiceAuditionCancelled(
                        "Voice audition preparation was displaced"
                    )
                    job.done.set()
                    self._jobs.pop(key, None)

    def reference_audio(
        self, plan: VoicePlan, group: VoiceGroup, source: str
    ) -> VoiceAuditionReference | None:
        return self.owner.service.reference_audio(plan, group, source)

    def cancel(self) -> None:
        with self.owner._lock:
            if self.owner._warmup_session is self:
                self.owner._cancel_warmup()
            self.owner._cancel_session(self)

    def close(self) -> None:
        with self.owner._lock:
            self._closed = True
            if self.owner._warmup_session is self:
                self.owner._cancel_warmup()
            self.owner._cancel_session(self)
            self._ready.clear()
            self.owner._sessions.discard(self)

    def new_session(self) -> VoiceAuditionSession:
        return self.owner.session()

    def reserve_generation_backend(
        self, backend: str, *, cancel_event: _Cancellation | None = None
    ) -> AbstractContextManager[FishWorkerHandoff | None]:
        return self.owner.service.reserve_generation_backend(
            backend, cancel_event=cancel_event
        )


class _SharedPreparationCancellation:
    def __init__(self, owner: VoiceAuditionCoordinator, job: _Job) -> None:
        self.owner = owner
        self.job = job

    def is_set(self) -> bool:
        if not self.job.cancel.is_set():
            return False
        with self.owner._lock:
            if self.job.rendering or self.owner._closed or self.owner._suspended:
                return True
            if self.job.plan.synthesis_backend == "fish-s2-pro":
                # Navigation abandons this phrase, not shared model startup.
                # The cancelled job still stops before submitting a render.
                return False
            # A closing window can relinquish startup to another explicit owner.
            return not any(
                pending.foreground
                and not pending.cancel.is_set()
                and _backend_config(pending.plan) == _backend_config(self.job.plan)
                for pending in self.owner._pending
            )


def _wait_for_preview(
    job: _Job, cancel_event: _Cancellation | None
) -> VoiceAuditionPreview:
    try:
        while not job.done.wait(0.05):
            if cancel_event is not None and cancel_event.is_set():
                raise VoiceAuditionCancelled("Voice audition generation was cancelled")
        if cancel_event is not None and cancel_event.is_set():
            raise VoiceAuditionCancelled("Voice audition generation was cancelled")
        if job.error is not None:
            raise job.error
        assert job.preview is not None
        return job.preview
    finally:
        with job.session.owner._lock:
            job.waiters -= 1
            if (
                isinstance(cancel_event, VoiceAuditionCancellation)
                and cancel_event.stop_requested
            ):
                job.stop_requested = True
            if (
                not job.waiters
                and not job.done.is_set()
                and cancel_event is not None
                and cancel_event.is_set()
            ):
                if job.session.owner._running is job and not job.stop_requested:
                    # Keep started work reusable, but allow suspension to stop it.
                    job.foreground = False
                else:
                    job.cancel.set()

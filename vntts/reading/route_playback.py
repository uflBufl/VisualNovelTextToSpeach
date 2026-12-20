"""Serialize audio output and cancellation for one Reading session."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from threading import Event, Lock, RLock
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from vntts.audio.control import playback_pause_context
from vntts.audio.output import (
    PlaybackAudioOutput,
    match_output_sample_rate,
    playback_cancelled,
    playback_error_status,
    prepared_output_stream,
    resolve_audio_output,
    write_pcm_chunks,
)
from vntts.audio.playback import (
    MAX_REPLAY_AUDIO_BYTES,
    PlaybackOutcome,
    PlaybackStatus,
    ReplayAudio,
    SilentPlayback,
    outcome_for_prepared,
    play_voice_sequence,
    replay_audio_capture_context,
)
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveSpeechRequired,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    PlaybackGuard,
    ReadyRoute,
    ResolvedPendingRoute,
    RouteDecision,
    SourceAudioRoute,
    remaining_source_audio_lead,
)
from vntts.speech.contracts import SpeechBackend


class PendingAudioResolver(Protocol):
    """The player can follow an admitted recording without matching the text again."""

    progress_wait_status: Callable[[str], object]

    def request_pending_audio(self, route: PendingGeneratedAudioRoute) -> None: ...

    def pending_progress_description(
        self, route: PendingGeneratedAudioRoute
    ) -> str | None: ...

    def resolved_pending_route(
        self, route: PendingGeneratedAudioRoute
    ) -> ResolvedPendingRoute | None: ...


class AudioRoutePlaybackOwner:
    """Own the one active output route; selection only returns frozen decisions."""

    def __init__(
        self,
        live_backend: SpeechBackend | None,
        *,
        audio_output: PlaybackAudioOutput | None,
        playback_latency: object,
        clock: Callable[[], float],
    ) -> None:
        self.live_backend = live_backend
        self.audio_output = resolve_audio_output(audio_output)
        self.playback_latency = playback_latency
        self.clock = clock
        self.volume = 1.0
        self.playback_lock = RLock()
        self.state_lock = Lock()
        self.source_audio_completion_stop = Event()
        self.generated_audio_stop = Event()
        self.progress_wait_stop = Event()
        self.active_playback_source: str | None = None
        self.playback_active = False

    def _activate(self, source: str, *, clear: Event | None = None) -> bool:
        with self.state_lock:
            previous_stop = {
                "preparing": self.progress_wait_stop,
                "game": self.source_audio_completion_stop,
                "generated": self.generated_audio_stop,
            }.get(self.active_playback_source or "")
            if previous_stop is not None and previous_stop.is_set():
                return False
            if clear is not None:
                clear.clear()
            self.playback_active = True
            self.active_playback_source = source
            return True

    def _deactivate(self) -> None:
        with self.state_lock:
            self.playback_active = False
            self.active_playback_source = None

    def play_route(
        self,
        route: ReadyRoute,
        *,
        playback_guard: PlaybackGuard = None,
        on_playback_dispatch: Callable[[RouteDecision], bool] | None = None,
    ) -> PlaybackOutcome:
        with self.playback_lock:
            return self._dispatch_route(
                route,
                playback_guard=playback_guard,
                on_playback_dispatch=on_playback_dispatch,
            )

    def _dispatch_route(
        self,
        route: ReadyRoute,
        *,
        playback_guard: PlaybackGuard = None,
        on_playback_dispatch: Callable[[RouteDecision], bool] | None = None,
    ) -> PlaybackOutcome:
        """Play one immutable route and return metrics bound to that route."""
        if isinstance(route, AudioEventOmissionRoute):
            status = (
                PlaybackStatus.COMPLETED
                if playback_guard is None or playback_guard()
                else PlaybackStatus.INTERRUPTED
            )
            return _route_outcome(route, status, 0.0)
        if playback_guard is not None and not playback_guard():
            return _route_outcome(route, PlaybackStatus.INTERRUPTED, None)
        if isinstance(route, SourceAudioRoute):
            return self._play_source_route(route, playback_guard)
        if isinstance(route, GeneratedAudioRoute):
            return self._play_generated_route(
                route, playback_guard, on_playback_dispatch=on_playback_dispatch
            )
        if isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
            return self._play_live_route(
                route, playback_guard, on_playback_dispatch=on_playback_dispatch
            )
        raise TypeError(f"Unsupported audio route: {type(route).__name__}")

    def play_pending_route(
        self,
        route: PendingGeneratedAudioRoute,
        pending: PendingAudioResolver,
        *,
        playback_guard: PlaybackGuard = None,
        on_playback_dispatch: Callable[[RouteDecision], bool] | None = None,
    ) -> PlaybackOutcome:
        """Keep the output reserved until the pending line is dispatched or stopped."""

        def still_current() -> bool:
            return not playback_cancelled(self.progress_wait_stop, playback_guard)

        with self.playback_lock:
            if not self._activate("preparing", clear=self.progress_wait_stop):
                return _route_outcome(route, PlaybackStatus.INTERRUPTED, None)
            started = self.clock()
            try:
                resolved = self._wait_for_recording(route, pending, still_current)
                if resolved is None:
                    return _route_outcome(
                        route,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                    )
                # Stop can arrive inside the ready notification, even for an
                # omission that won't activate an output device.
                return self._dispatch_route(
                    resolved,
                    playback_guard=still_current,
                    on_playback_dispatch=on_playback_dispatch,
                )
            finally:
                self._deactivate()

    def _wait_for_recording(
        self,
        route: PendingGeneratedAudioRoute,
        pending: PendingAudioResolver,
        still_current: Callable[[], bool],
    ) -> ResolvedPendingRoute | None:
        pending.request_pending_audio(route)
        last_status = (
            pending.pending_progress_description(route)
            or "Waiting for offline preparation to finish the current dialogue..."
        )
        pending.progress_wait_status(last_status)
        while still_current():
            pause = playback_pause_context.get()
            if pause is not None and pause.is_paused():
                if self.progress_wait_stop.wait(0.05):
                    break
                continue
            resolved = pending.resolved_pending_route(route)
            if resolved is not None:
                if self.progress_wait_stop.is_set():
                    break
                if isinstance(resolved, GeneratedAudioRoute):
                    message = "Prepared audio is ready; continuing reading."
                elif isinstance(resolved, AudioEventOmissionRoute):
                    message = "This line needs no audio; continuing reading."
                else:
                    message = "Live fallback is ready; continuing reading."
                pending.progress_wait_status(message)
                return resolved
            status = pending.pending_progress_description(route)
            if status is not None and status != last_status:
                last_status = status
                pending.progress_wait_status(status)
            if self.progress_wait_stop.wait(0.25):
                break
        return None

    def _play_source_route(
        self, route: SourceAudioRoute, playback_guard: PlaybackGuard
    ) -> PlaybackOutcome:
        prepared = route.prepared
        if prepared.completion_seconds is None:
            return _route_outcome(route, PlaybackStatus.PASSTHROUGH_UNOBSERVED, None)
        started = self.clock()
        if not self._activate("game", clear=self.source_audio_completion_stop):
            return _route_outcome(route, PlaybackStatus.INTERRUPTED, None)
        try:
            interrupted = self.source_audio_completion_stop.wait(
                max(0.0, prepared.completion_deadline - self.clock())
                if prepared.completion_deadline is not None
                else prepared.completion_seconds
            )
            status = (
                PlaybackStatus.INTERRUPTED
                if interrupted
                or playback_cancelled(self.source_audio_completion_stop, playback_guard)
                else PlaybackStatus.COMPLETED
            )
            return _route_outcome(
                route,
                status,
                (self.clock() - started) * 1000,
            )
        finally:
            self._deactivate()

    def _play_generated_route(
        self,
        route: GeneratedAudioRoute,
        playback_guard: PlaybackGuard,
        *,
        on_playback_dispatch: Callable[[RouteDecision], bool] | None = None,
    ) -> PlaybackOutcome:
        from vntts.audio.lifecycle import record_audio_lifecycle
        from vntts.reading_diagnostics import retain_diagnostic_source

        record_audio_lifecycle(
            "prepared-source",
            line_id=route.trace.line_id,
            audio_line_id=route.prepared.line_id,
            source_sha256=route.prepared.audio_sha256,
            source_sample_rate=route.prepared.sample_rate,
            source_audio_lead_ms=remaining_source_audio_lead(route, self.clock) * 1000,
        )
        retain_diagnostic_source(
            route.prepared.line_id,
            route.prepared.audio_path,
            route.prepared.audio_sha256,
        )
        started = self.clock()
        first_audio_at = None
        replay_audio = None

        def first_write() -> None:
            nonlocal first_audio_at
            first_audio_at = self.clock()
            record_audio_lifecycle(
                "first-pcm",
                occurred_at=first_audio_at,
                timing_provenance="measured",
                reason="first-pcm-write-returned",
            )

        if not self._activate("generated", clear=self.generated_audio_stop):
            return _route_outcome(route, PlaybackStatus.INTERRUPTED, None)
        try:
            if not self._wait_for_source_audio_lead(route, playback_guard):
                return _route_outcome(
                    route,
                    PlaybackStatus.INTERRUPTED,
                    (self.clock() - started) * 1000,
                )
            if not self._activate("generated"):
                return _route_outcome(
                    route,
                    PlaybackStatus.INTERRUPTED,
                    (self.clock() - started) * 1000,
                )
            original_pcm = np.asarray(route.prepared.samples, dtype=np.float32)
            if (
                replay_audio_capture_context.get()
                and original_pcm.nbytes <= MAX_REPLAY_AUDIO_BYTES
            ):
                replay_audio = ReplayAudio(original_pcm, route.prepared.sample_rate)
            samples = original_pcm * self.volume
            samples, sample_rate = match_output_sample_rate(
                self.audio_output,
                samples,
                route.prepared.sample_rate,
            )
            sample_count = len(samples)
            expected_playback_ms = sample_count * 1000 / sample_rate
            cancelled = playback_cancelled(self.generated_audio_stop, playback_guard)
            if not cancelled and on_playback_dispatch is not None:
                cancelled = not on_playback_dispatch(route) or playback_cancelled(
                    self.generated_audio_stop, playback_guard
                )
            if cancelled:
                return _route_outcome(
                    route,
                    PlaybackStatus.INTERRUPTED,
                    (self.clock() - started) * 1000,
                    source_sample_rate=route.prepared.sample_rate,
                    playback_sample_rate=sample_rate,
                    sample_count=sample_count,
                    expected_playback_ms=expected_playback_ms,
                )
            completed, underflowed = self._write_generated_pcm(
                samples, sample_rate, playback_guard, first_write
            )
            playback_status = (
                PlaybackStatus.INTERRUPTED
                if not completed
                or playback_cancelled(self.generated_audio_stop, playback_guard)
                else PlaybackStatus.COMPLETED
            )
            return _route_outcome(
                route,
                playback_status,
                (self.clock() - started) * 1000,
                underflowed=underflowed,
                first_audio_ms=(
                    None
                    if first_audio_at is None
                    else (first_audio_at - started) * 1000
                ),
                first_audio_at=first_audio_at,
                replay_audio=replay_audio,
                onset_provenance=(
                    "measured" if first_audio_at is not None else "unobserved"
                ),
                end_provenance="measured",
                source_sample_rate=route.prepared.sample_rate,
                playback_sample_rate=sample_rate,
                sample_count=sample_count,
                expected_playback_ms=expected_playback_ms,
            )
        except Exception as error:
            return _route_outcome(
                route,
                playback_error_status(error),
                (self.clock() - started) * 1000,
                first_audio_ms=(
                    None
                    if first_audio_at is None
                    else (first_audio_at - started) * 1000
                ),
                first_audio_at=first_audio_at,
                replay_audio=replay_audio,
                onset_provenance=(
                    "measured" if first_audio_at is not None else "unobserved"
                ),
                end_provenance="measured",
                error=str(error),
                error_type=type(error),
            )
        finally:
            self._deactivate()

    def _write_generated_pcm(
        self,
        samples: NDArray[np.float32],
        sample_rate: int,
        playback_guard: PlaybackGuard,
        first_write: Callable[[], None],
    ) -> tuple[bool, bool]:
        stream_factory = getattr(self.audio_output, "OutputStream", None)
        if callable(stream_factory):
            with prepared_output_stream(
                self.audio_output,
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                latency=self.playback_latency,
            ) as stream:
                completed, underflowed = write_pcm_chunks(
                    stream,
                    samples,
                    sample_rate,
                    lambda: playback_cancelled(
                        self.generated_audio_stop, playback_guard
                    ),
                    first_write=first_write,
                    stop_requested=self.generated_audio_stop,
                )
        else:
            audio_output = resolve_audio_output(self.audio_output)
            audio_output.play(
                samples,
                sample_rate,
                latency=self.playback_latency,
            )
            # The compatibility play API exposes submission, not PCM onset.
            status = audio_output.wait()
            underflowed = bool(getattr(status, "output_underflow", False))
            completed = not self.generated_audio_stop.is_set()
        return completed, underflowed

    def _play_live_route(
        self,
        route: LiveFallbackRoute | LiveTTSRoute,
        playback_guard: PlaybackGuard,
        *,
        on_playback_dispatch: Callable[[RouteDecision], bool] | None = None,
    ) -> PlaybackOutcome:
        lead_ms = 0.0
        if route.source_audio_lead_seconds > 0:
            lead_started = self.clock()
            try:
                ready = self._wait_for_source_audio_lead(route, playback_guard)
            except BaseException:
                self._deactivate()
                raise
            if not ready:
                self._deactivate()
                return _route_outcome(
                    route,
                    PlaybackStatus.INTERRUPTED,
                    (self.clock() - lead_started) * 1000,
                )
            lead_ms = (self.clock() - lead_started) * 1000
        if not self._activate("live", clear=self.progress_wait_stop):
            self._deactivate()
            return _route_outcome(route, PlaybackStatus.INTERRUPTED, lead_ms)
        try:
            cancelled = playback_cancelled(self.progress_wait_stop, playback_guard)
            if not cancelled and on_playback_dispatch is not None:
                cancelled = not on_playback_dispatch(route) or playback_cancelled(
                    self.progress_wait_stop, playback_guard
                )
            if cancelled:
                return _route_outcome(route, PlaybackStatus.INTERRUPTED, lead_ms)
            if isinstance(route.prepared.payload, SilentPlayback):
                outcome = outcome_for_prepared(
                    route.prepared, PlaybackStatus.COMPLETED, 0.0
                )
            else:
                if self.live_backend is None:
                    raise LiveSpeechRequired(route.trace)
                live = self.live_backend

                def still_playing() -> bool:
                    # A backend resets its own stop flag when a new part starts.
                    # Keep the route's stop request in force across all parts.
                    return not playback_cancelled(
                        self.progress_wait_stop, playback_guard
                    )

                outcome = play_voice_sequence(
                    route.prepared,
                    lambda part: live.play_prepared(part, playback_guard=still_playing),
                    still_playing,
                )
        except Exception as error:
            return _route_outcome(
                route,
                playback_error_status(error),
                None,
                first_audio_ms=route.first_audio_ms,
                error=str(error),
                error_type=type(error),
            )
        finally:
            self._deactivate()
        return replace(
            outcome,
            audio_source=route.trace.effective_source,
            playback_ms=(
                None if outcome.playback_ms is None else outcome.playback_ms + lead_ms
            ),
            first_audio_ms=(
                None
                if outcome.first_audio_ms is None
                else outcome.first_audio_ms + lead_ms
            ),
        )

    def _wait_for_source_audio_lead(
        self,
        route: GeneratedAudioRoute | LiveFallbackRoute | LiveTTSRoute,
        playback_guard: PlaybackGuard,
    ) -> bool:
        seconds = remaining_source_audio_lead(route, self.clock)
        if seconds <= 0:
            return playback_guard is None or bool(playback_guard())
        if not self._activate("game", clear=self.source_audio_completion_stop):
            return False
        interrupted = self.source_audio_completion_stop.wait(seconds)
        return not interrupted and (playback_guard is None or bool(playback_guard()))

    def stop(self) -> bool:
        with self.state_lock:
            was_playing = self.playback_active
            self.progress_wait_stop.set()
            if self.active_playback_source == "game":
                self.source_audio_completion_stop.set()
            elif self.active_playback_source == "generated":
                self.generated_audio_stop.set()
        backend = self.live_backend
        return bool(backend is not None and backend.stop()) or was_playing


def _route_outcome(
    route: RouteDecision,
    status: PlaybackStatus,
    playback_ms: float | None,
    *,
    replay_audio: ReplayAudio | None = None,
    underflowed: bool = False,
    generation_limited: bool = False,
    first_audio_ms: float | None = None,
    error: str | None = None,
    error_type: type[Exception] | None = None,
    source_sample_rate: int | None = None,
    playback_sample_rate: int | None = None,
    sample_count: int | None = None,
    expected_playback_ms: float | None = None,
    first_audio_at: float | None = None,
    onset_provenance: str = "unobserved",
    end_provenance: str = "estimated",
) -> PlaybackOutcome:
    return PlaybackOutcome(
        status,
        playback_ms,
        underflowed=underflowed,
        generation_limited=generation_limited,
        first_audio_ms=first_audio_ms,
        first_audio_at=first_audio_at,
        onset_provenance=onset_provenance,
        end_provenance=(
            end_provenance
            if playback_ms is not None
            and status is not PlaybackStatus.PASSTHROUGH_UNOBSERVED
            and not isinstance(route, AudioEventOmissionRoute)
            else "unobserved"
        ),
        error=error,
        error_type=error_type,
        synthesis_ms=route.synthesis_ms,
        cache_source=route.cache_source,
        audio_source=route.trace.effective_source,
        replay_audio=replay_audio,
        source_sample_rate=source_sample_rate,
        playback_sample_rate=playback_sample_rate,
        sample_count=sample_count,
        expected_playback_ms=expected_playback_ms,
    )

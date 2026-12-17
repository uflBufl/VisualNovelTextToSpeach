"""Typed preparation and playback results shared by live speech backends."""

from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from vntts.authoring.audio_events import fish_audio_event_text, spoken_text_for_tts
from vntts.dialog import is_symbol_only_text
from vntts.speech.synthesis import (
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisRequest,
    SynthesisResult,
)


class SynchronousRenderer(Protocol):
    name: str
    generation_profile: str

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream: ...


class PlaybackStatus(str, Enum):
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    PASSTHROUGH_UNOBSERVED = "passthrough-unobserved"


@dataclass(frozen=True)
class SilentPlayback:
    """Recognized text whose TTS route has no spoken words."""


@dataclass(frozen=True)
class PreparedPlayback:
    payload: object
    synthesis_ms: float | None
    first_audio_ms: float | None
    cache_source: str | None
    audio_source: str
    generation_completed: bool = True
    voice_label: str | None = None
    speaker_announcement: bool = False


@dataclass(frozen=True)
class PreparedVoiceSequence:
    parts: tuple[PreparedPlayback, ...]


def prepare_voice_sequence(parts: tuple[PreparedPlayback, ...]) -> PreparedPlayback:
    """Keep the backend's prepared payload and cache identity for each voice."""
    if not parts:
        raise ValueError("A voice sequence needs at least one prepared part")
    if len(parts) == 1:
        return parts[0]
    parts = tuple(
        part
        for prepared in parts
        for part in (
            prepared.payload.parts
            if isinstance(prepared.payload, PreparedVoiceSequence)
            else (prepared,)
        )
    )
    return PreparedPlayback(
        PreparedVoiceSequence(parts),
        synthesis_ms=_sum_measurements(part.synthesis_ms for part in parts),
        first_audio_ms=next(
            (part.first_audio_ms for part in parts if _has_voice(part)), None
        ),
        cache_source=_common_value(
            (part.cache_source for part in parts if _has_voice(part)), mixed="mixed"
        ),
        audio_source=_common_value(
            (part.audio_source for part in parts if _has_voice(part)), mixed="mixed"
        )
        or "silence",
        generation_completed=all(part.generation_completed for part in parts),
        voice_label=_common_value(
            part.voice_label for part in parts if _has_voice(part)
        ),
    )


def materialize_voice_sequence(
    prepared: PreparedPlayback,
    materialize: Callable[[PreparedPlayback], PreparedPlayback | None],
) -> PreparedPlayback | None:
    sequence = prepared.payload
    if not isinstance(sequence, PreparedVoiceSequence):
        return materialize(prepared)
    parts = []
    for part in sequence.parts:
        materialized = materialize(part)
        if materialized is None:
            return None
        parts.append(materialized)
    return prepare_voice_sequence(tuple(parts))


def _has_voice(prepared: PreparedPlayback) -> bool:
    return not isinstance(prepared.payload, SilentPlayback)


def _sum_measurements[Number: (int, float)](
    values: Iterable[Number | None],
) -> Number | None:
    total = None
    for value in values:
        if value is not None:
            total = value if total is None else total + value
    return total


def _common_value[Value](
    values: Iterable[Value | None], *, mixed: Value | None = None
) -> Value | None:
    present = {value for value in values if value is not None}
    if len(present) > 1:
        return mixed
    return next(iter(present), None)


def _announcement_activity(
    pcm: NDArray[np.float32], sample_rate: int
) -> tuple[int, int] | None:
    """Find speech above -60 dBFS in 10 ms windows, including partial windows."""
    width = max(1, sample_rate // 100)
    starts = np.arange(0, len(pcm), width)
    power = np.square(pcm.reshape(len(pcm), -1)).mean(axis=1)
    energy = np.add.reduceat(power, starts)
    active = np.flatnonzero(energy > 1e-6 * np.minimum(width, len(pcm) - starts))
    if not active.size:
        return None
    return int(starts[active[0]]), min(len(pcm), int(starts[active[-1]]) + width)


def announcement_pcm(pcm: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
    """Apply the same edge policy to a single non-streaming announcement."""
    if not len(pcm):
        return pcm
    chunk = SynthesisChunk(pcm, sample_rate, 0, 0.0)
    return next(announcement_chunks(iter((chunk,)))).pcm


def announcement_chunks(chunks: Iterator[SynthesisChunk]) -> Iterator[SynthesisChunk]:
    """Skip only edge padding. Never wait for the full name or edit cached PCM."""
    pending: list[SynthesisChunk] = []
    speaking = False
    tail = 0
    for chunk in chunks:
        pcm, rate = chunk.pcm, chunk.sample_rate
        if not len(pcm):
            continue
        activity = _announcement_activity(pcm, rate)
        if activity is None:
            if speaking and tail:
                yield replace(chunk, pcm=pcm[:tail])
                pcm = pcm[tail:]
                tail -= min(tail, len(chunk.pcm))
            if len(pcm):
                pending.append(replace(chunk, pcm=pcm))
            continue

        first, last = activity
        if pending:
            # A later syllable makes an apparent tail an internal pause.
            pcm = np.concatenate([part.pcm for part in pending] + [pcm])
            first += len(pcm) - len(chunk.pcm)
            last += len(pcm) - len(chunk.pcm)
            pending.clear()
        start = 0 if speaking else max(0, first - rate * 70 // 1000)
        speaking = True
        end = last + rate * 120 // 1000
        yield replace(chunk, pcm=pcm[start:end])
        tail = max(0, end - len(pcm))
        if end < len(pcm):
            pending.append(replace(chunk, pcm=pcm[end:]))
    if not speaking:
        # A uniformly quiet voice is indistinguishable from background noise.
        yield from pending


def prepare_silent_playback(text: str) -> PreparedPlayback | None:
    if not is_symbol_only_text(text):
        return None
    return PreparedPlayback(SilentPlayback(), 0.0, None, "symbol-only", "silence")


def spoken_text_for_backend(text: str, backend: object | None) -> str:
    """Keep inline events only for the engine that accepts their native syntax."""
    name = getattr(backend, "name", None)
    if isinstance(name, str) and name.rsplit("+", 1)[-1] == "fish-s2-pro":
        return fish_audio_event_text(text)
    return spoken_text_for_tts(text)


def prepare_spoken_text(
    text: str, *, backend: object | None = None
) -> tuple[str, PreparedPlayback | None]:
    """Project dialogue for its engine and complete text with no renderable audio."""
    spoken = spoken_text_for_backend(text, backend)
    if not spoken:
        return spoken, PreparedPlayback(
            SilentPlayback(), 0.0, None, "audio-event-only", "silence"
        )
    return spoken, prepare_silent_playback(spoken)


@dataclass(frozen=True)
class ReplayAudio:
    """Unscaled PCM retained for replay without a speech model."""

    pcm: NDArray[np.float32] = field(repr=False, compare=False)
    sample_rate: int
    complete: bool = True


replay_audio_capture_context: ContextVar[bool] = ContextVar(
    "replay_audio_capture_context", default=False
)
MAX_REPLAY_AUDIO_BYTES = 32 * 1024 * 1024


class ReplayAudioCapture:
    """Retain submitted streaming PCM only while dialogue history is listening."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.chunks: list[NDArray[np.float32]] | None = (
            [] if replay_audio_capture_context.get() else None
        )
        self.byte_count = 0

    def append(self, pcm: NDArray[np.float32]) -> None:
        if self.chunks is None:
            return
        audio = pcm.reshape(-1, 1) if pcm.ndim == 1 else pcm
        self.byte_count += audio.nbytes
        if self.byte_count > MAX_REPLAY_AUDIO_BYTES:
            self.chunks = None
            return
        if len(audio):
            self.chunks.append(audio)

    def finish(
        self, complete: bool, pcm: NDArray[np.float32] | None = None
    ) -> ReplayAudio | None:
        if not self.chunks:
            return None
        if pcm is None or pcm.nbytes != self.byte_count:
            pcm = (
                self.chunks[0]
                if len(self.chunks) == 1
                else np.concatenate(self.chunks, axis=0)
            )
        return ReplayAudio(pcm, self.sample_rate, complete)


@dataclass(frozen=True)
class PlaybackOutcome:
    status: PlaybackStatus
    playback_ms: float | None
    underflowed: bool = False
    generation_limited: bool = False
    first_audio_ms: float | None = None
    error: str | None = None
    error_type: type[Exception] | None = None
    synthesis_ms: float | None = None
    cache_source: str | None = None
    audio_source: str | None = None
    source_sample_rate: int | None = None
    playback_sample_rate: int | None = None
    sample_count: int | None = None
    expected_playback_ms: float | None = None
    first_audio_at: float | None = None
    onset_provenance: str = "unobserved"
    end_provenance: str = "unobserved"
    replay_audio: ReplayAudio | None = field(default=None, repr=False, compare=False)

    def onset_observation(self, playback_started: float) -> tuple[float, str] | None:
        if self.first_audio_at is not None:
            return self.first_audio_at, "measured"
        if isinstance(self.first_audio_ms, (int, float)) and not isinstance(
            self.first_audio_ms, bool
        ):
            return playback_started + self.first_audio_ms / 1000, "estimated"
        return None

    @property
    def successful(self) -> bool:
        return self.status in {
            PlaybackStatus.COMPLETED,
            PlaybackStatus.PASSTHROUGH_UNOBSERVED,
        }


def play_voice_sequence(
    prepared: PreparedPlayback,
    play_part: Callable[[PreparedPlayback], PlaybackOutcome],
    playback_guard: Callable[[], bool] | None,
) -> PlaybackOutcome:
    """Play each part through its backend and report one dialogue outcome."""
    sequence = prepared.payload
    if not isinstance(sequence, PreparedVoiceSequence):
        return play_part(prepared)

    outcomes: list[PlaybackOutcome] = []
    voiced_outcomes: list[PlaybackOutcome] = []
    terminal = PlaybackOutcome(PlaybackStatus.COMPLETED, None)
    for part in sequence.parts:
        if playback_guard is not None and not playback_guard():
            terminal = PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
            break
        terminal = play_part(part)
        outcomes.append(terminal)
        if _has_voice(part):
            voiced_outcomes.append(terminal)
        if not terminal.successful:
            break
    else:
        if playback_guard is not None and not playback_guard():
            terminal = PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        elif any(
            outcome.status is PlaybackStatus.PASSTHROUGH_UNOBSERVED
            for outcome in outcomes
        ):
            terminal = replace(terminal, status=PlaybackStatus.PASSTHROUGH_UNOBSERVED)

    first_audio_ms = first_audio_at = None
    onset_provenance = "unobserved"
    for index, outcome in enumerate(outcomes):
        if outcome.first_audio_ms is not None or outcome.first_audio_at is not None:
            first_audio_ms = outcome.first_audio_ms
            if first_audio_ms is not None:
                first_audio_ms += (
                    _sum_measurements(part.playback_ms for part in outcomes[:index])
                    or 0
                )
            first_audio_at = outcome.first_audio_at
            onset_provenance = outcome.onset_provenance
            break

    return replace(
        terminal,
        playback_ms=_sum_measurements(part.playback_ms for part in outcomes),
        underflowed=any(part.underflowed for part in outcomes),
        generation_limited=any(part.generation_limited for part in outcomes),
        first_audio_ms=first_audio_ms,
        synthesis_ms=_sum_measurements(part.synthesis_ms for part in outcomes),
        cache_source=_common_value(
            (part.cache_source for part in voiced_outcomes), mixed="mixed"
        ),
        audio_source=_common_value(
            (part.audio_source for part in voiced_outcomes), mixed="mixed"
        )
        or prepared.audio_source,
        source_sample_rate=_common_value(part.source_sample_rate for part in outcomes),
        playback_sample_rate=_common_value(
            part.playback_sample_rate for part in outcomes
        ),
        sample_count=_sum_measurements(part.sample_count for part in outcomes),
        expected_playback_ms=_sum_measurements(
            part.expected_playback_ms for part in outcomes
        ),
        first_audio_at=first_audio_at,
        onset_provenance=onset_provenance,
        replay_audio=(
            _voice_sequence_replay(voiced_outcomes)
            if terminal.status is PlaybackStatus.COMPLETED
            else None
        ),
    )


def _voice_sequence_replay(outcomes: list[PlaybackOutcome]) -> ReplayAudio | None:
    clips: list[ReplayAudio] = []
    for outcome in outcomes:
        clip = outcome.replay_audio
        if (
            clip is None
            or not clip.complete
            or not len(clip.pcm)
            or outcome.generation_limited
        ):
            return None
        clips.append(clip)
    if not clips:
        return None
    if sum(clip.pcm.nbytes for clip in clips) > MAX_REPLAY_AUDIO_BYTES:
        return None
    if len(clips) == 1:
        return clips[0]
    sample_rate = clips[0].sample_rate
    pcm_parts = [
        clip.pcm.reshape(-1, 1) if clip.pcm.ndim == 1 else clip.pcm for clip in clips
    ]
    channels = pcm_parts[0].shape[1]
    if any(clip.sample_rate != sample_rate for clip in clips) or any(
        pcm.shape[1] != channels for pcm in pcm_parts
    ):
        return None
    return ReplayAudio(np.concatenate(pcm_parts, axis=0), sample_rate)


@runtime_checkable
class TypedPlaybackBackend(Protocol):
    def prepare_playback(self, character: str, text: str) -> PreparedPlayback: ...

    def play_prepared(
        self,
        prepared: PreparedPlayback,
        *,
        playback_guard: Callable[[], bool] | None = None,
    ) -> PlaybackOutcome: ...


class PreparedPlaybackBackend(Protocol):
    last_synthesis_ms: float | None
    last_first_audio_ms: float | None

    def prepare_playback(self, character: str, text: str) -> PreparedPlayback: ...


def collect_synthesis(
    backend: SynchronousRenderer, character: str, text: str
) -> SynthesisResult:
    return backend.render(
        SynthesisRequest(
            voice=character,
            text=text,
            generation_profile=backend.generation_profile,
        )
    ).collect()


def prepared_playback_from_render(
    backend: SynchronousRenderer, character: str, text: str
) -> PreparedPlayback:
    rendered = collect_synthesis(backend, character, text)
    return PreparedPlayback(
        rendered.pcm.reshape(-1),
        rendered.timing.first_chunk_ms,
        None,
        rendered.diagnostics.cache_source,
        f"live:{backend.name}",
        generation_completed=rendered.completion is not SynthesisCompletion.CANCELLED,
    )


def synthesized_mono_pcm(
    backend: SynchronousRenderer, character: str, text: str
) -> NDArray[np.float32]:
    return collect_synthesis(backend, character, text).pcm.reshape(-1)


def prepare_playback_payload(
    backend: PreparedPlaybackBackend, character: str, text: str
) -> object:
    prepared = backend.prepare_playback(character, text)
    backend.last_synthesis_ms = prepared.synthesis_ms
    backend.last_first_audio_ms = prepared.first_audio_ms
    return prepared.payload


def outcome_for_prepared(
    prepared: PreparedPlayback,
    status: PlaybackStatus,
    playback_ms: float | None,
    *,
    underflowed: bool = False,
    generation_limited: bool = False,
    first_audio_ms: float | None = None,
    error: str | None = None,
    error_type: type[Exception] | None = None,
    first_audio_at: float | None = None,
    replay_audio: ReplayAudio | None = None,
) -> PlaybackOutcome:
    return PlaybackOutcome(
        status=status,
        playback_ms=playback_ms,
        first_audio_at=first_audio_at,
        onset_provenance="measured" if first_audio_at is not None else "unobserved",
        end_provenance="measured" if playback_ms is not None else "unobserved",
        underflowed=underflowed,
        generation_limited=generation_limited,
        first_audio_ms=first_audio_ms,
        error=error,
        error_type=error_type,
        synthesis_ms=prepared.synthesis_ms,
        cache_source=prepared.cache_source,
        audio_source=prepared.audio_source,
        replay_audio=replay_audio,
    )

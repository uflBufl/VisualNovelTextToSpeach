"""Drive the live reader and speech callbacks on the recording clock."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Never

from vntts.dialog_capture import OCRUncertainError
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import Observation
from vntts.reading.live_ocr.worker import OCRFrameConsumer
from vntts.reading.observation import ReadingObservation
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk
from vntts.window_replay.recognition import DialogueObservation
from vntts.window_replay.recording import DialogueLine, Utterance, WindowRecording

if TYPE_CHECKING:
    from vntts.window_replay.speech import ReplaySpeech

type _Finish = Callable[[], None]


class _Jobs:
    """Advance the real preparation and playback callbacks in recorded time."""

    def __init__(self) -> None:
        self.pending: deque[Callable[[], _Finish]] = deque()

    def submit[**P, R](
        self, function: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        future: Future[R] = Future()

        def start() -> _Finish:
            if not future.set_running_or_notify_cancel():
                return lambda: None
            try:
                result = function(*args, **kwargs)
            except Exception as error:
                future.set_exception(error)
                raise
            return lambda: future.set_result(result)

        self.pending.append(start)
        return future

    def start_next(self) -> _Finish:
        return self.pending.popleft()()


def _unexpected(*args: object) -> Never:
    raise RuntimeError("Unexpected device access during window replay")


@dataclass
class PlaybackTimes:
    starts: list[int] = field(default_factory=list)
    ends: list[int] = field(default_factory=list)


class ReplayQueue:
    def __init__(
        self,
        recording: WindowRecording,
        playback_ms: int,
        speech: ReplaySpeech | None = None,
    ) -> None:
        self._prepare = _Jobs()
        self._play = _Jobs()
        self._speech = speech
        self._duration = playback_ms
        self._now = 0
        self._recording = recording
        self.focused = True
        self._active: tuple[int, _Finish] | None = None
        self._errors: list[Exception] = []
        self._queued: dict[str, Utterance] = {}
        self._played: list[str] = []
        self.times = PlaybackTimes()
        settings = recording.dialogue
        tracker_factory = partial(
            IncrementalDialogTracker,
            idle_flush_seconds=recording.idle_flush_seconds,
            clock=lambda: self._now / 1000,
        )
        if settings:
            tracker_factory = partial(
                tracker_factory,
                stability_frames=settings.stability_frames,
                min_chunk_characters=settings.min_chunk_characters,
                complete_dialogue_only=settings.complete_dialogue_only,
            )

        def recognize(frame: object) -> Observation:
            if not isinstance(frame, DialogueObservation):
                raise RuntimeError("Unexpected dialogue OCR request during page replay")
            if frame.uncertain:
                raise OCRUncertainError(frame.raw, recording.minimum)
            return frame.recognized

        def uncertain(error: OCRUncertainError, check: object) -> None:
            self.reader.invalidate_observation()

        self.reader = LiveDialogReader(
            capture_executor=self._prepare,
            ocr_executor=self._prepare,
            speech_executor=self._prepare,
            playback_executor=self._play,
            capture_frame=_unexpected,
            focus_probe=lambda: self.focused,
            recognize_frame=recognize,
            ocr_uncertain=uncertain,
            tracker_factory=tracker_factory,
            frame_fingerprint=attrgetter("fingerprint") if settings else None,
            frame_presence=attrgetter("visible") if settings else None,
            frame_completion=attrgetter("complete") if settings else None,
            prepare_chunk=speech.prepare if speech else lambda chunk: chunk.text,
            play_prepared=self._dispatch,
            interval_seconds=recording.interval_seconds,
            interrupt_speech=speech.backend.stop if speech else None,
            report_error=self._errors.append,
        )
        self.consumer = OCRFrameConsumer(self.reader, tracker_factory())

    def _dispatch(self, chunk: SpeechChunk, prepared: object) -> None:
        if self._speech is not None:
            self._duration = self._speech.play(
                prepared, lambda: self.reader.playback.is_allowed(chunk), self._now
            )
        self._played.append(chunk.playback_id)
        self.times.starts.append(self._now)
        self.times.ends.append(self._now + self._duration)

    def _drain(self, through_ms: int | None) -> None:
        while True:
            if self._errors:
                raise RuntimeError(f"Window replay failed: {self._errors[0]}")
            if self._prepare.pending:
                finish = self._prepare.start_next()
                finish()
            elif self._active is not None:
                due, finish = self._active
                if through_ms is not None and due > through_ms:
                    return
                self._now, self._active = due, None
                finish()
            elif self._play.pending:
                # Rendering gives us the PCM length. Keep the FIFO occupied
                # until that audio would finish on the recorded timeline.
                finish = self._play.start_next()
                self._active = self._now + self._duration, finish
            else:
                return

    def observe(
        self, observation: ReadingObservation, captured_ms: int, ready_ms: int
    ) -> list[Utterance]:
        # Keep the capture timestamp as visual evidence. The dialogue tracker
        # only sees the result at ready_ms, after any concurrent playback.
        self._drain(ready_ms)
        self._now = ready_ms
        self.focused = captured_ms == ready_ms or self._recording.focused_at(ready_ms)
        reader = self.reader
        if not reader.capture.publish(
            observation, captured_ms / 1000, stop_event=reader.stop_event
        ):
            raise RuntimeError("Reader rejected a capture")
        self.consumer.consume_next(reader.stop_event)
        # Admission precedes dispatch. Even a backed-up simulated player must
        # put a new sentence in the queue while it is still visible.
        new: dict[str, Utterance] = {
            key: chunk.text
            if chunk.screen_page
            else DialogueLine(speaker=chunk.character, text=chunk.text)
            for key, chunk in reader.speech.accepted.items()
            if key not in self._queued
        }
        self._queued.update(new)
        self._drain(ready_ms)
        return list(new.values())

    def resume_poll(self, due_ms: int, lost_ms: int, returned_ms: int) -> int:
        """Advance through missed focus probes without replaying another window."""
        first = max(due_ms, lost_ms)
        if first >= returned_ms:
            return due_ms
        policy = self.reader.capture.policy
        interval = round(policy.observe(None, None, focused=False) * 1000)
        polls = (returned_ms - first + interval - 1) // interval
        return first + polls * interval

    def finish(self) -> list[Utterance]:
        self._drain(None)
        if self._played != list(self._queued) or self.reader.speech.busy_locked():
            raise RuntimeError("Speech queue did not drain in admission order")
        return list(self._queued.values())

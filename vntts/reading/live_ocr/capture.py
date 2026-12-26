"""Capture one frame at a time and pace the next one from its OCR result."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.frames import Frame, FrameFingerprint, FrameSnapshot
from vntts.reading.limits import positive_count, positive_wait_seconds
from vntts.reading.live_ocr.contracts import CapturePolicy, Observation
from vntts.reading.pipeline.ocr import frame_capture_evidence

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader


class AdaptiveCapturePolicy:
    def __init__(
        self,
        *,
        base_interval: float = 0.2,
        fast_interval: float | None = None,
        idle_interval: float | None = None,
        unfocused_interval: float | None = None,
        unchanged_frames: int = 3,
    ) -> None:
        self.base_interval = positive_wait_seconds(base_interval, "base_interval")
        self.fast_interval = positive_wait_seconds(
            max(0.05, self.base_interval / 2)
            if fast_interval is None
            else fast_interval,
            "fast_interval",
        )
        self.idle_interval = positive_wait_seconds(
            min(1.5, self.base_interval * 3)
            if idle_interval is None
            else idle_interval,
            "idle_interval",
        )
        self.unfocused_interval = positive_wait_seconds(
            min(0.5, self.base_interval * 2.5)
            if unfocused_interval is None
            else unfocused_interval,
            "unfocused_interval",
        )
        self.unchanged_frames = positive_count(unchanged_frames, "unchanged_frames")
        self.last_observation: tuple[str, str] | None = None
        self.unchanged_count = 0
        self.was_focused = True

    def observe(
        self, character: str | None, text: str | None, *, focused: bool = True
    ) -> float:
        if not focused:
            self.was_focused = False
            self.unchanged_count = 0
            return self.unfocused_interval

        observation = (
            (character or "Narrator").strip() or "Narrator",
            " ".join((text or "").split()),
        )
        focus_returned = not self.was_focused
        self.was_focused = True
        if observation == self.last_observation:
            self.unchanged_count += 1
        else:
            self.last_observation = observation
            self.unchanged_count = 0

        if focus_returned or self.unchanged_count == 0:
            return self.fast_interval
        if self.unchanged_count >= self.unchanged_frames:
            return self.idle_interval
        return self.base_interval


class LiveCapture:
    """The producer and OCR consumer take turns updating one policy per run."""

    def __init__(
        self,
        reader: LiveDialogReader,
        *,
        capture_frame: Callable[[], Frame],
        frame_fingerprint: Callable[[Frame], FrameFingerprint] | None,
        frame_presence: Callable[[Frame], bool] | None,
        frame_completion: Callable[[Frame], bool] | None,
        focus_probe: Callable[[], bool] | None,
        prepare_layout: Callable[[Event], None] | None,
        state_changed: Callable[[bool, float], None] | None,
        interval_seconds: float,
        policy_factory: Callable[..., CapturePolicy],
        policy_options: dict[str, object] | None,
    ) -> None:
        self._reader = reader
        self.capture_frame = capture_frame
        self.frame_fingerprint = frame_fingerprint or (lambda _frame: None)
        self.frame_presence = frame_presence or (lambda _frame: True)
        self.frame_completion = frame_completion or (lambda _frame: False)
        self.focus_probe = focus_probe or (lambda: True)
        self.prepare_layout = prepare_layout
        self.state_changed = state_changed or (lambda _focused, _interval: None)
        self.interval_seconds = interval_seconds
        self.policy_factory = policy_factory
        self.policy_options = policy_options or {}
        self.restart_locked()

    def restart_locked(self) -> None:
        self._policy: CapturePolicy | None = None
        self._focus_probe_failed = False
        self.next_interval = self.interval_seconds

    @property
    def interval_seconds(self) -> float:
        return self._interval_seconds

    @interval_seconds.setter
    def interval_seconds(self, value: float) -> None:
        self._interval_seconds = positive_wait_seconds(value, "interval_seconds")

    @property
    def policy(self) -> CapturePolicy:
        # Capture initializes this before publishing its first frame. OCR can
        # only update it between publication and acknowledgement of that frame.
        if self._policy is None:
            self._policy = self.policy_factory(
                base_interval=self.interval_seconds, **self.policy_options
            )
        return self._policy

    def observe(self, observation: Observation) -> None:
        reader = self._reader
        interval = reader.pipeline.ocr.call(
            "updating-policy", self.policy.observe, *observation, focused=True
        )
        with reader.state_lock:
            self.next_interval = interval

    def is_focused(self) -> bool:
        reader = self._reader
        try:
            focused = bool(self.focus_probe())
        except Exception as error:
            with reader.state_lock:
                report_failure = not self._focus_probe_failed
                self._focus_probe_failed = True
            if report_failure:
                reader.report_error(error)
            return False
        with reader.state_lock:
            self._focus_probe_failed = False
        return focused

    def notify_state(self, focused: bool, interval: float) -> None:
        reader = self._reader
        if not focused:
            with reader.state_lock:
                reader.notices.interrupt_locked()
                reader.advance.confirmation.discard_retry_locked()
                reader.frames.invalidate_locked()
        try:
            self.state_changed(focused, interval)
        except Exception as error:
            reader.report_error(error)

    def observe_one_shot(
        self, frame: Frame | None, *, current: Callable[[], bool] | None = None
    ) -> bool:
        """Publish the capture recognized by this read, even if diagnostics changed."""
        reader = self._reader
        if frame is None:
            with reader.state_lock:
                if reader.is_running or (current is not None and not current()):
                    return False
                reader.frames.observed = FrameSnapshot()
            return True
        _, captured_at = frame_capture_evidence(frame)
        return self.publish(frame, captured_at, stop_event=None, current=current)

    def publish(
        self,
        frame: Frame,
        captured_at: float | None,
        *,
        stop_event: Event | None,
        current: Callable[[], bool] | None = None,
    ) -> bool:
        """A one-shot has no worker event and must never replace a live frame."""
        reader = self._reader
        fingerprint = self.frame_fingerprint(frame)
        visible = bool(self.frame_presence(frame))
        complete = bool(self.frame_completion(frame))
        with reader.pause_condition:
            if stop_event is None:
                if reader.is_running or (current is not None and not current()):
                    return False
            elif stop_event.is_set() or reader.is_shutting_down:
                return False
            reader._observe_frame_layout_locked(frame)
            snapshot = reader.frames.publish_locked(
                frame,
                fingerprint=fingerprint,
                captured_at=captured_at,
                visible=visible,
                complete=complete,
            )
            if stop_event is None:
                reader._record_route_observation(snapshot, "ocr")
            else:
                reader.pipeline.captured_locked()
                reader.pause_condition.notify_all()
            return True

    def run(self, stop_event: Event) -> None:
        policy = self.policy
        prepare_layout = self.prepare_layout
        while not stop_event.is_set():
            cycle_started = monotonic()
            focused = self.is_focused()
            if stop_event.is_set():
                return
            if not focused:
                probe_interval = policy.observe(None, None, focused=False)
                self.notify_state(False, probe_interval)
                if prepare_layout is not None and not stop_event.is_set():
                    # Warm up only during the initial focus wait. Probe again
                    # after loading before reading pixels.
                    prepare_layout(stop_event)
                    prepare_layout = None
                else:
                    stop_event.wait(probe_interval)
                continue
            prepare_layout = None
            interval = self._capture_and_wait(stop_event)
            if interval is None or stop_event.is_set():
                return
            self.notify_state(True, interval)
            self._wait_for_next_frame(stop_event, cycle_started, interval)

    def _capture_and_wait(self, stop_event: Event) -> float | None:
        reader = self._reader
        try:
            captured_at = monotonic()
            frame = self.capture_frame()
            if stop_event.is_set() or not self.publish(
                frame, captured_at, stop_event=stop_event
            ):
                return None
            with reader.pause_condition:
                # Hold the source until OCR, admission and any key finish.
                reader.pause_condition.wait_for(
                    lambda: not reader.frames.pending or stop_event.is_set()
                )
                return self.next_interval
        except Exception as error:
            if stop_event.is_set() or reader.is_shutting_down:
                return None
            with reader.state_lock:
                reader.advance.confirmation.discard_retry_locked()
            if not isinstance(error, OCRPreviewCancelled):
                reader.report_error(error)
            return self.interval_seconds

    def _wait_for_next_frame(
        self, stop_event: Event, cycle_started: float, interval: float
    ) -> None:
        reader = self._reader
        with reader.pause_condition:
            # Speech and OCR also notify this condition. Only a new advance
            # request can bring the next frame forward, once per request.
            while not stop_event.is_set():
                request = reader.advance.frame_request
                if request is not None and request.requested_at >= cycle_started:
                    return
                remaining = interval - (monotonic() - cycle_started)
                if remaining <= 0:
                    return
                reader.pause_condition.wait(timeout=remaining)

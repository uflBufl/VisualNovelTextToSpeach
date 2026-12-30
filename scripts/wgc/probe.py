"""Poll a single WGC session through idle, changing and resized window states."""

from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic, sleep

from scripts.native_capture_probe import request_times
from scripts.wgc.pattern import STAGES, Stage, read_stage
from vntts.capture.native import NativeCaptureSession

ShowStage = Callable[[Stage], tuple[int, int]]
RECOVERY_SECONDS = 2.0


@dataclass
class _Phase:
    advanced: list[float] = field(default_factory=list)
    repeated: list[float] = field(default_factory=list)
    observed_ms: list[float] = field(default_factory=list)
    between_polls: int = 0

    def summary(self) -> dict[str, object]:
        return {
            "advanced_sequence": request_times(self.advanced),
            "repeated_sequence": request_times(self.repeated),
            "publications_between_polls": self.between_polls,
            "marker_delays_ms": self.observed_ms,
        }


class _Poller:
    def __init__(self, session: NativeCaptureSession) -> None:
        self.session = session
        self.sequence = 0
        self.stamp = -1.0
        self.stage: Stage | None = None
        self.epoch = 0
        self.interval_ms = 0

    def wait_for(
        self, stage: Stage, size: tuple[int, int], phase: _Phase | None = None
    ) -> None:
        """Allow the previous paint to persist only within one frame deadline."""
        started = monotonic()
        deadline = started + RECOVERY_SECONDS
        while True:
            if self.interval_ms:
                sleep(self.interval_ms / 1000)
            before = monotonic()
            remaining = deadline - before
            if remaining <= 0:
                raise TimeoutError(f"Stale WGC frame waiting for marker {stage.number}")
            frame = self.session.capture(timeout_ms=max(1, int(remaining * 1000)))
            after = monotonic()
            if after > deadline:
                raise TimeoutError(f"Late WGC frame for marker {stage.number}")
            observed = read_stage(frame.to_image(rect=frame.content_rect))
            if frame.source_time is None:
                raise ValueError("WGC sample has no presentation time")
            repeated = frame.frame_sequence == self.sequence
            if repeated and (observed != self.stage or frame.source_time != self.stamp):
                raise ValueError(
                    "A repeated publication changed its marker or timestamp"
                )
            if not repeated and frame.source_time <= self.stamp:
                raise ValueError("WGC presentation time did not advance")
            if phase is not None:
                times = phase.repeated if repeated else phase.advanced
                times.append((after - before) * 1000)
                # The reader asks for the latest publication. Intervening
                # publications do not indicate lost frames in the recording.
                phase.between_polls += max(0, frame.frame_sequence - self.sequence - 1)
            self.sequence, self.stamp = frame.frame_sequence, frame.source_time
            if observed != stage:
                if observed != self.stage:
                    raise ValueError(
                        f"Unexpected marker {observed.number} before {stage.number}"
                    )
                continue
            if any(
                abs(a - b) > 1
                for a, b in zip(frame.content_rect[2:], size, strict=True)
            ):
                raise ValueError(f"Wrong WGC client size at marker {stage.number}")
            if (
                self.stage
                and self.stage.size != stage.size
                and frame.layout_epoch <= self.epoch
            ):
                raise ValueError("Resize did not invalidate the original WGC layout")
            self.stage, self.epoch = stage, frame.layout_epoch
            if phase is not None:
                phase.observed_ms.append(round((after - started) * 1000, 3))
            return


def poll_window(
    session: NativeCaptureSession, show: ShowStage
) -> list[dict[str, object]]:
    """Compare the same static pixels and changes without reopening the worker."""
    if session.backend != "windows_graphics_capture":
        raise RuntimeError("The test requires Windows Graphics Capture")
    poller = _Poller(session)
    results: list[dict[str, object]] = []
    for interval in (0, 250):
        poller.interval_ms = interval
        idle, changing = _Phase(), _Phase()
        initial = STAGES[0]
        size = show(initial)
        poller.wait_for(initial, size)
        first_epoch = poller.epoch
        for _ in range(4):
            poller.wait_for(initial, size, idle)
        for stage in STAGES[1:]:
            poller.wait_for(stage, show(stage), changing)
        results.append(
            {
                "interval_ms": interval,
                "static": idle.summary(),
                "changing": changing.summary(),
                "first_epoch": first_epoch,
                "last_epoch": poller.epoch,
            }
        )
    return results

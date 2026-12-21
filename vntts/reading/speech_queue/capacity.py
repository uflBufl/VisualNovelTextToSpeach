"""Choose the preparation limit from playback underruns."""

from collections.abc import Callable
from time import monotonic

from vntts.reading.limits import positive_count, positive_seconds


class AdaptiveSpeechBackpressure:
    """Temporarily serialize speech after an output underrun."""

    def __init__(
        self,
        *,
        normal_jobs: int = 2,
        cooldown_seconds: float = 10.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.normal_jobs = positive_count(normal_jobs, "normal_jobs")
        self.cooldown_seconds = positive_seconds(cooldown_seconds, "cooldown_seconds")
        self.clock = clock
        self.current_jobs = self.normal_jobs
        self.last_underflow_at: float | None = None

    def reset(self) -> int:
        self.current_jobs = self.normal_jobs
        self.last_underflow_at = None
        return self.current_jobs

    def observe_playback(self, *, underflowed: bool) -> tuple[int, bool]:
        previous_jobs = self.current_jobs
        now = self.clock()
        if underflowed:
            self.last_underflow_at = now
            self.current_jobs = 1
        elif (
            self.current_jobs < self.normal_jobs
            and self.last_underflow_at is not None
            and now - self.last_underflow_at >= self.cooldown_seconds
        ):
            self.current_jobs = self.normal_jobs
            self.last_underflow_at = None
        return self.current_jobs, self.current_jobs != previous_jobs

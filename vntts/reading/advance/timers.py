"""One replaceable timer for an unsent advance or a sent input's deadline."""

from collections.abc import Callable
from threading import Timer


class AdvanceTimers:
    """Mutate under the reader lock. Start the returned timer after releasing it."""

    def __init__(self) -> None:
        self.current: Timer | None = None
        self.serial = 0

    def arm_locked(
        self, delay: float, callback: Callable[..., None], *args: int
    ) -> Timer:
        self.cancel_locked()
        timer = Timer(delay, callback, args=(*args, self.serial))
        timer.daemon = True
        self.current = timer
        return timer

    def matches_locked(self, serial: int | None) -> bool:
        return serial is None or serial == self.serial

    def consume_locked(self, serial: int | None) -> bool:
        """A fired callback can release only its own slot, even on refusal."""
        if not self.matches_locked(serial):
            return False
        self.current = None
        return True

    def cancel_locked(self) -> None:
        # Invalidate callbacks probing focus even if their timer already fired.
        self.serial += 1
        timer, self.current = self.current, None
        if timer is not None:
            timer.cancel()

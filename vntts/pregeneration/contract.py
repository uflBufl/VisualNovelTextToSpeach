"""Typed results shared by offline generation and pack publication."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PlannedLiveFallback:
    queue_id: str
    action: str
    source_result_sha256: str


class OfflineGenerationError(RuntimeError):
    """The private generation input could not reach a terminal worker state."""


class OfflineGenerationCancelled(OfflineGenerationError):
    """The player cancelled the exact owned generation worker."""


@dataclass(frozen=True)
class OfflineGenerationResult:
    output: Path
    state: Path
    generated: int
    failed: int
    other_terminal: int
    pending_review: int = 0
    cancelled: int = 0
    live_fallbacks: int = 0
    # All failed rows, including cancellations and pending Fish retries. Only
    # the generation loop can rely on this evidence from the just-read result.
    recovery_queue_ids: frozenset[str] | None = field(
        default=None, compare=False, repr=False
    )

    @property
    def total(self) -> int:
        return self.generated + self.failed + self.other_terminal

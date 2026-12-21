"""Inputs and decisions shared by the reader, OCR worker and story controller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol, TypeAlias

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader

Observation: TypeAlias = tuple[str | None, str]


@dataclass(frozen=True)
class RecognizedDialog:
    character: str
    text: str
    line_id: str | None
    exact_match: bool = True
    allow_unheard_replacement: bool = True
    observed_text: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ScreenObservation:
    text: str
    uncertain: bool
    is_active: Callable[[], bool] = field(repr=False, compare=False)
    reader: LiveDialogReader = field(repr=False, compare=False)


@dataclass(frozen=True)
class CanonicalRecognition:
    dialog: RecognizedDialog
    run_id: str
    epoch: int
    is_current: Callable[[int], bool]
    observations: int = 1

    def after(self, previous: CanonicalRecognition | None) -> CanonicalRecognition:
        if (
            previous is not None
            and self.run_id == previous.run_id
            and self.epoch == previous.epoch
            and self.dialog == previous.dialog
        ):
            return replace(self, observations=previous.observations + 1)
        return self

    def matches(self, character: str | None, text: str) -> bool:
        return (character, text) == (self.dialog.character, self.dialog.text)

    def stable_for(self, frames: int) -> bool:
        return self.dialog.exact_match or self.observations >= frames

    def current_for(self, run_id: str, epoch: int) -> bool:
        return self.run_id == run_id and self.epoch == epoch and self.is_current(epoch)


class CapturePolicy(Protocol):
    fast_interval: float

    def observe(
        self, character: str | None, text: str | None, *, focused: bool = True
    ) -> float: ...


@dataclass(frozen=True)
class SilentDialogRoute:
    """A cursor-owned visible dialogue event that intentionally has no speech."""

    event_id: str


@dataclass(frozen=True)
class CanonicalDialogRoute:
    """A cursor-owned line whose text was not established by this frame's OCR."""

    character: str
    text: str


DialogRoute: TypeAlias = SilentDialogRoute | CanonicalDialogRoute | Observation
DialogObservationDecision: TypeAlias = DialogRoute | bool | None

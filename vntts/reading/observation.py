"""Screen evidence used by recognition, speech history and navigation."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

from vntts.reading.documents import PageLine, ReadingDocument


class ReadingLayout(NamedTuple):
    """The part of an observation that owns history, without retaining pixels."""

    id: str
    kind: str

    @property
    def resumable(self) -> bool:
        return self.kind in ("dialogue", "anecdote")

    @property
    def page(self) -> bool:
        return self.kind == "page"

    @property
    def anecdote(self) -> bool:
        return self.kind == "anecdote"


@dataclass(frozen=True, kw_only=True)
class ReadingObservation:
    layout_id: str = "dialogue"
    layout_kind: str = "dialogue"
    navigation_allowed: bool = True
    continue_point: tuple[float, float] | None = None
    silent_event_id: str | None = None
    document: ReadingDocument | None = None
    page_lines: tuple[PageLine, ...] = ()
    # Opaque within a capture session. Identical pixels can be new observations.
    page_buffer_id: object | None = field(default=None, repr=False, compare=False)

    @property
    def layout(self) -> ReadingLayout:
        return ReadingLayout(self.layout_id, self.layout_kind)

    @property
    def tracked_layout(self) -> ReadingLayout | None:
        if self is PLAIN_DIALOGUE or self.layout_kind not in (
            "dialogue",
            "caption",
            "anecdote",
        ):
            return None
        return self.layout

    @property
    def routing_context(self) -> tuple[ReadingLayout, bool]:
        # A permission change invalidates pending input, but keeps speech history.
        return self.layout, self.navigation_allowed

    @property
    def uses_dialogue_region(self) -> bool:
        return self.layout_kind == "dialogue"

    @property
    def anecdote_active(self) -> bool:
        # A covered sheet keeps its identity while a choice or letter is open.
        return self.layout.anecdote or self.layout_id == "anecdote"

    @property
    def uses_click(self) -> bool:
        return self.layout.anecdote

    def ocr_purpose(self, dialogue_purpose: Callable[[], str | None]) -> str | None:
        if self.layout_kind == "pending" or self.layout.page:
            return None
        if self.layout_kind in ("caption", "anecdote"):
            return "layout-caption"
        return dialogue_purpose()

    def can_advance_from(self, routed: "ReadingObservation") -> bool:
        if not self.navigation_allowed or not routed.navigation_allowed:
            return False
        if self.layout != routed.layout:
            return False
        if self.uses_click:
            return (
                self.continue_point is not None
                and routed.continue_point is not None
                and self.silent_event_id == routed.silent_event_id
            )
        return self.uses_dialogue_region


PLAIN_DIALOGUE = ReadingObservation()


def observation_for(frame: object) -> ReadingObservation:
    """Adapt generic capture callbacks. Plain frames use the original single tracker."""
    if isinstance(frame, ReadingObservation):
        return frame
    if not (
        hasattr(frame, "layout_kind")
        or hasattr(frame, "layout_id")
        or hasattr(frame, "navigation_allowed")
    ):
        return PLAIN_DIALOGUE
    return ReadingObservation(
        layout_id=getattr(frame, "layout_id", "dialogue"),
        layout_kind=getattr(frame, "layout_kind", "dialogue"),
        navigation_allowed=getattr(frame, "navigation_allowed", True),
        continue_point=getattr(frame, "continue_point", None),
        silent_event_id=getattr(frame, "silent_event_id", None),
        document=getattr(frame, "document", None),
        page_lines=getattr(frame, "page_lines", ()),
        page_buffer_id=getattr(frame, "page_buffer_id", None),
    )

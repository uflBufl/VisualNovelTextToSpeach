"""Text opened by the player and read without advancing the story cursor."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from vntts.reading.dialogue import ChapterDialogue


@dataclass(frozen=True, slots=True)
class PageLine:
    """One OCR line with vertical coordinates normalized to the capture frame."""

    text: str
    top: float
    height: float
    starts_paragraph: bool = False
    clipped: bool = False
    ends_paragraph: bool = False
    speaker_label: bool = False
    page_turn_marker: bool = False
    continuation_marker: bool = False

    @property
    def has_prompt(self) -> bool:
        return self.page_turn_marker or self.continuation_marker


@dataclass(frozen=True)
class ReadingDocument:
    id: str
    title: str
    text: str
    kind: Literal["letter", "note", "dialogue"] = "letter"
    rows: tuple["ChapterDialogue", ...] = ()

    @property
    def speaker(self) -> str:
        return self.rows[0].speaker if self.rows else "Narrator"

    @property
    def notice(self) -> str:
        if self.kind == "dialogue":
            return f"Map conversation with {self.speaker}."
        return f"{self.title} is open. Close it in the game to continue."

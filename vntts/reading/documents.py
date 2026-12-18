"""Text opened by the player and read without advancing the story cursor."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from vntts.chapter_voice_preload import ChapterDialogue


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
            return f"{self.speaker} is speaking. Continue the conversation in the game."
        return f"{self.title} is open. Close it in the game to continue."

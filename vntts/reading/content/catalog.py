"""Imported dialogue belonging to one admitted game-content revision."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from vntts.content_revision import ContentRevision
from vntts.dialogue_search import (
    DialogueLineMapping,
    DialogueStore,
    MemoryDialogueStore,
)
from vntts.games import reading_importer
from vntts.reading.dialogue import ChapterDialogue

if TYPE_CHECKING:
    from vntts.games.reverse1999.voices import LiveGameVoiceReferences


@dataclass(frozen=True)
class ReadingCatalog:
    game_id: str
    game_name: str
    revision: ContentRevision
    dialogue: tuple[ChapterDialogue, ...] | DialogueStore
    audio_root: Path | None = None
    pack_manifest: Path | None = None
    metadata_paths: tuple[Path, ...] = ()
    standalone: bool = False

    @property
    def story_index(self) -> Path:
        return self.revision.source_path

    @cached_property
    def live_voice_references(self) -> LiveGameVoiceReferences | None:
        importer = reading_importer(self.game_id, output_root=self.audio_root)
        if importer is None:
            return None
        from vntts.games.reverse1999.voices import LiveGameVoiceReferences

        return LiveGameVoiceReferences(importer)

    @cached_property
    def store(self) -> DialogueStore:
        return (
            self.dialogue
            if isinstance(self.dialogue, DialogueStore)
            else MemoryDialogueStore(
                self.dialogue, metadata={"game": self.game_name}, game_id=self.game_id
            )
        )

    @cached_property
    def by_line_id(self) -> Mapping[str, ChapterDialogue]:
        return DialogueLineMapping(self.store)

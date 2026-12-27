"""Imported dialogue belonging to one admitted game-content revision."""

from collections.abc import Mapping
from dataclasses import dataclass, field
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
from vntts.games.reverse1999.source_audio import pack_supplies_audio_policy
from vntts.reading.dialogue import ChapterDialogue

if TYPE_CHECKING:
    from vntts.games.reverse1999.voices import LiveGameVoiceReferences

type LocalRevision = tuple[Path, str]
type DialogueScope = str | LocalRevision


@dataclass(frozen=True)
class CatalogBindings:
    """Only an admitted revision can inherit an archive's game or local origin."""

    provider_id: str
    standalone: bool
    revisions: Mapping[str, DialogueScope | None] = field(hash=False)

    def game_for(self, digest: str, header: Mapping[str, object]) -> str | None:
        owner = self.revisions.get(digest)
        if not isinstance(owner, str):
            return None
        # A standalone story cannot inherit a pack's original-speech policy.
        if self.standalone and pack_supplies_audio_policy(header, owner):
            return None
        return owner


@dataclass(frozen=True)
class ReadingCatalog:
    game_id: str
    game_name: str
    revision: ContentRevision
    dialogue: tuple[ChapterDialogue, ...] | DialogueStore
    audio_root: Path | None = None
    pack_manifest: Path | None = None
    metadata_paths: tuple[Path, ...] = ()
    bindings: CatalogBindings | None = None

    @property
    def story_index(self) -> Path:
        return self.revision.source_path

    @cached_property
    def owner(self) -> DialogueScope:
        # A selected subset shares its admitted source revision with progress.
        if self.game_id:
            return self.game_id
        digest = self.revision.source_sha256
        if self.bindings is not None:
            origin = self.bindings.revisions.get(digest)
            if isinstance(origin, tuple):
                return origin
        return self.story_index.resolve(), digest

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

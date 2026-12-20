"""Build a game's story summary and resolve its original-speech policy."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from vntts_artifacts.story_index import StoryIndexDocument

from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.games.reverse1999.source_audio import pack_supplies_audio_policy
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.original_speech import validated_source_audio_coverage
from vntts.reading.content.story_selections import StorySelection, story_selections


@dataclass(frozen=True)
class GameContent:
    provider_id: str
    game: str
    game_version: str | None
    story_index: Path
    story_index_sha256: str
    selections: tuple[StorySelection, ...]
    source_story_index: Path | None = None
    source_story_index_sha256: str | None = None
    game_id: str | None = None
    audio_policy_source: Literal["story", "pack"] | None = None

    @property
    def audio_policy_binding(self) -> str | None:
        return self.game_id if self.audio_policy_source == "pack" else None

    def shares_audio_policy(self, job_game_id: str | None) -> bool:
        """A job for the same bytes may have been prepared without the pack."""
        if self.audio_policy_source == "story":
            return True
        return pack_supplies_audio_policy({}, job_game_id) == (
            self.audio_policy_source == "pack"
        )

    @property
    def catalog_story_index(self) -> Path:
        return self.source_story_index or self.story_index

    @property
    def catalog_story_index_sha256(self) -> str:
        return self.source_story_index_sha256 or self.story_index_sha256

    @property
    def display_name(self) -> str:
        version = f" {self.game_version}" if self.game_version else ""
        return f"{self.game}{version}"


def story_game_id(
    document: StoryIndexDocument, *, provider_id: str | None = None
) -> str | None:
    """Resolve explicit producer metadata or a supported installed-game adapter."""
    value = document.metadata.get("game_id")
    if "game_id" in document.metadata:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise PregenerationSetupError("Story canonical game identity is invalid")
    adapter_id = reverse_catalog.adapter_game_id(document.game, provider_id)
    if value is not None and adapter_id is not None and value != adapter_id:
        raise PregenerationSetupError(
            "Story canonical game identity conflicts with its adapter"
        )
    return value if isinstance(value, str) else adapter_id


def with_game_id(content: GameContent, game_id: str | None) -> GameContent:
    if game_id is None:
        return content
    if (
        not isinstance(game_id, str)
        or not game_id.strip()
        or game_id != game_id.strip()
    ):
        raise PregenerationSetupError("Canonical game identity is invalid")
    if content.game_id is not None and content.game_id != game_id:
        raise PregenerationSetupError(
            "Canonical game identity conflicts with story content"
        )
    return replace(content, game_id=game_id)


def selections_from_document(
    document: StoryIndexDocument,
    evidence_payload: bytes,
    binding: str | None,
) -> tuple[StorySelection, ...]:
    coverage = validated_source_audio_coverage(
        document.path, document, evidence_payload=evidence_payload, game_id=binding
    )
    return story_selections(document, coverage)


def content_from_document(
    document: StoryIndexDocument,
    checksum: str,
    *,
    provider_id: str,
    evidence_payload: bytes,
    binding: str | None,
) -> GameContent:
    from vntts.selected_story_snapshot import selected_story_origin

    selections = selections_from_document(document, evidence_payload, binding)
    if not selections:
        raise PregenerationSetupError("Story content has no selectable dialogue")
    origin = selected_story_origin(document)
    version = document.metadata.get("game_version")
    content = GameContent(
        provider_id=provider_id,
        game=document.game or "Visual novel",
        game_id=story_game_id(document),
        audio_policy_source="pack" if binding else None,
        game_version=version.strip()
        if isinstance(version, str) and version.strip()
        else None,
        story_index=document.path,
        story_index_sha256=checksum,
        selections=selections,
        source_story_index=origin[0] if origin else None,
        source_story_index_sha256=origin[1] if origin else None,
    )
    return with_game_id(content, binding)

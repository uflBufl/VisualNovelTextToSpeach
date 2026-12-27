"""Map verified story revisions to persistent SQLite summaries and dialogue."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from vntts_artifacts.story_index import StoryIndexDocument

from vntts.application_directories import get_local_data_directory
from vntts.document_fields import (
    nonnegative_int,
    optional_text,
    required_text,
    string_mapping,
    text_tuple,
)
from vntts.games import reverse1999
from vntts.games.reverse1999.source_audio import (
    story_effect_revision,
    uses_source_audio_policy,
)
from vntts.reading.content import story_source
from vntts.reading.content.original_speech import read_source_audio_evidence_bytes
from vntts.reading.content.story_content import GameContent, selections_from_document
from vntts.reading.content.story_selections import StorySelection
from vntts.reading.content.story_source import StoryContentChanged
from vntts.story_catalog import DialogueCatalog, LazyLineIds, StoryCatalog

# Cached selections now include the first release and its position.
story_catalog_schema_version = 21
story_catalog_minimum_bytes = 8 * 1024 * 1024
_SELECTION_FIELDS = frozenset(field.name for field in fields(StorySelection))


def story_catalog_path(
    checksum: str,
    evidence_sha256: str,
    header: Mapping[str, object],
    binding: str | None = None,
) -> Path:
    key = f"{checksum}:{evidence_sha256}"
    if binding is not None:
        key += f":pack:{binding}"
    # Legacy rows can require the extractor even without a game in the header.
    # Only the effective story policy, however, can project native effects.
    if not reverse1999.extractor_available():
        key += ":text-only"
    elif uses_source_audio_policy(header, game_id=binding) and (
        effects := story_effect_revision()
    ):
        key += f":effects:{effects}"
    identity = hashlib.sha256(key.encode()).hexdigest()
    return (
        Path(get_local_data_directory())
        / "pregeneration"
        / "story-catalogs"
        / f"{identity}-v{story_catalog_schema_version}.sqlite3"
    )


@dataclass(frozen=True)
class IndexedStory:
    """Keep admission, writes and playback on the same derived SQLite file."""

    checksum: str
    evidence_sha256: str
    catalog: StoryCatalog
    binding: str | None = None

    @classmethod
    def from_header(
        cls,
        checksum: str,
        evidence_sha256: str,
        header: Mapping[str, object],
        binding: str | None = None,
    ) -> IndexedStory:
        path = story_catalog_path(checksum, evidence_sha256, header, binding)
        return cls(checksum, evidence_sha256, StoryCatalog(path), binding)


def open_indexed_dialogue(
    path: Path,
    index: IndexedStory,
    content: GameContent,
    document: StoryIndexDocument | None,
) -> DialogueCatalog:
    checksum, evidence_sha256 = index.checksum, index.evidence_sha256
    catalog = index.catalog
    if (
        content.source_story_index is not None
        and catalog.load(checksum, evidence_sha256, story_catalog_schema_version)
        is None
    ):
        # A selected snapshot must use its own rows, even when its parent is indexed.
        assert document is not None
        save_story_catalog(content, index, document)
    return catalog.open_dialogue(
        path, checksum, evidence_sha256, cache_version=story_catalog_schema_version
    )


def load_story_catalog(
    path: Path,
    index: IndexedStory,
    provider_id: str,
) -> GameContent | None:
    checksum, evidence_sha256, binding = (
        index.checksum,
        index.evidence_sha256,
        index.binding,
    )
    try:
        document = index.catalog.load(
            checksum, evidence_sha256, story_catalog_schema_version
        )
        if document is None:
            return None
        if (
            set(document)
            != {
                "schema_version",
                "source_story_index_sha256",
                "source_audio_semantic_evidence_sha256",
                "game",
                "game_version",
                "game_id",
                "selections",
            }
            or document["source_story_index_sha256"] != checksum
            or document["source_audio_semantic_evidence_sha256"] != evidence_sha256
            or (binding is not None and document["game_id"] != binding)
        ):
            raise ValueError("story catalog cache identity changed")
        raw_selections = document["selections"]
        if not isinstance(raw_selections, list) or not raw_selections:
            raise ValueError("story catalog cache selections are invalid")
        selections = tuple(_cached_story_selection(value) for value in raw_selections)
        if len({value.selection_id for value in selections}) != len(selections):
            raise ValueError("story catalog cache selection identities overlap")
        for selection in selections:
            if isinstance(selection.line_ids, LazyLineIds):
                selection.line_ids.recover = (
                    lambda selection_id=selection.selection_id: (
                        _recover_story_catalog_line_ids(
                            path, checksum, evidence_sha256, selection_id, binding
                        )
                    )
                )
        return GameContent(
            provider_id=provider_id,
            game=required_text(document, "game"),
            audio_policy_source="pack" if binding else None,
            game_id=required_text(document, "game_id")
            if document["game_id"] is not None
            else None,
            game_version=optional_text(document.get("game_version")),
            story_index=path,
            story_index_sha256=checksum,
            selections=selections,
        )
    except OSError, KeyError, TypeError, ValueError:
        logging.getLogger(__name__).warning(
            "Unable to load derived story catalog %s for %s; rebuilding",
            index.catalog.path,
            path,
            exc_info=True,
        )
        return None


def _recover_story_catalog_line_ids(
    path: Path,
    checksum: str,
    evidence_sha256: str,
    selection_id: str,
    binding: str | None = None,
) -> tuple[str, ...]:
    evidence_payload = read_source_audio_evidence_bytes(path)
    if hashlib.sha256(evidence_payload).hexdigest() != evidence_sha256:
        raise StoryContentChanged(
            "Source audio evidence changed; refresh story content"
        )
    document = story_source.load_verified_story_index_document(path, checksum)
    selections = selections_from_document(document, evidence_payload, binding)
    for selection in selections:
        if selection.selection_id == selection_id:
            return tuple(selection.line_ids)
    raise StoryContentChanged("Story selection changed; refresh story content")


def save_story_catalog(
    content: GameContent,
    index: IndexedStory,
    story: StoryIndexDocument | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    try:
        index.catalog.path.parent.mkdir(parents=True, exist_ok=True)
        index.catalog.save(
            {
                "schema_version": story_catalog_schema_version,
                "source_story_index_sha256": index.checksum,
                "source_audio_semantic_evidence_sha256": index.evidence_sha256,
                "game": content.game,
                "game_id": content.game_id,
                "game_version": content.game_version,
                "selections": [asdict(value) for value in content.selections],
            },
            story=story,
            source_semantics_valid=_story_semantics_valid(story, index.evidence_sha256),
            progress=progress,
        )
    except OSError, ValueError:
        logging.getLogger(__name__).warning(
            "Unable to save derived story catalog for %s",
            content.story_index,
            exc_info=True,
        )


def _story_semantics_valid(
    story: StoryIndexDocument | None, evidence_sha256: str
) -> bool:
    if story is None or "source_audio_semantics" not in story.metadata:
        return True
    from vntts.source_audio_semantics import (
        SourceAudioSemanticEvidenceError,
        load_source_audio_semantic_evidence,
    )

    payload = read_source_audio_evidence_bytes(story.path)
    if hashlib.sha256(payload).hexdigest() != evidence_sha256:
        return False
    try:
        load_source_audio_semantic_evidence(
            story.path.with_name("source-audio-semantic-evidence.json"),
            story,
            payload=payload,
        )
    except OSError, ValueError, SourceAudioSemanticEvidenceError:
        return False
    return True


def _cached_story_selection(document: object) -> StorySelection:
    if not isinstance(document, Mapping):
        raise ValueError("story catalog cache selection is malformed")
    document = string_mapping(document)
    if document.keys() != _SELECTION_FIELDS:
        raise ValueError("story catalog cache selection is malformed")
    raw_line_ids = document["line_ids"]
    line_ids = (
        raw_line_ids
        if isinstance(raw_line_ids, LazyLineIds)
        else text_tuple(document, "line_ids")
    )
    speakers = text_tuple(document, "speakers", allow_empty=True)
    selection = StorySelection(
        selection_id=required_text(document, "selection_id"),
        title=required_text(document, "title"),
        kind=required_text(document, "kind"),
        order=nonnegative_int(document, "order"),
        line_ids=line_ids,
        line_count=nonnegative_int(document, "line_count"),
        speakable_lines=nonnegative_int(document, "speakable_lines"),
        original_audio_lines=nonnegative_int(document, "original_audio_lines"),
        generation_lines=nonnegative_int(document, "generation_lines"),
        speaker_count=nonnegative_int(document, "speaker_count"),
        speakers=speakers,
        playback_speakers=text_tuple(document, "playback_speakers", allow_empty=True),
        generation_text_characters=nonnegative_int(
            document, "generation_text_characters"
        ),
        episode_titles=text_tuple(document, "episode_titles", allow_empty=True),
        character_names=text_tuple(document, "character_names", allow_empty=True),
        parent_story_id=optional_text(document.get("parent_story_id")),
        parent_story_title=optional_text(document.get("parent_story_title")),
        release_label=optional_text(document.get("release_label")),
        release_order=nonnegative_int(document, "release_order"),
    )
    if (
        selection.line_count != len(line_ids)
        or selection.speakable_lines
        != selection.original_audio_lines + selection.generation_lines
        or selection.speakable_lines > selection.line_count
        or selection.speaker_count != len(speakers)
        or (selection.parent_story_id is None) != (selection.parent_story_title is None)
    ):
        raise ValueError("story catalog cache selection counts changed")
    return selection

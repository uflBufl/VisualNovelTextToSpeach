"""Imported dialogue and prepared routes without auditing archived audio files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import cache, cached_property, partial
from pathlib import Path

from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    GeneratedAudioManifestError,
    GeneratedAudioRecord,
)
from vntts_artifacts.story_index import StoryIndexError

from vntts.anecdote_speech import (
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
    anecdote_parts_for_line,
)
from vntts.audio.events import plan_inline_audio_events
from vntts.chapter_voice_preload import (
    ChapterDialogue,
    ChapterVoicePreloader,
    _source_audio_evidence_payload,
)
from vntts.content_revision import source_signature
from vntts.current_voice import CurrentVoiceSnapshot, RecordedReferenceSources
from vntts.dialogue_search import DialogueStore, MemoryDialogueStore
from vntts.document_identity import is_lowercase_sha256, sha256_file
from vntts.games.reverse1999.source_audio import pack_supplies_audio_policy
from vntts.generated_audio import (
    AudioEventOmissionDecision,
    GeneratedAudioEntryLike,
    GeneratedAudioLibrary,
    GeneratedAudioReference,
    PreparedGeneratedAudio,
    recorded_voice_identity,
)
from vntts.generation_database import require_registered_output
from vntts.generation_database import state_path as generation_state_path
from vntts.json_types import has_schema_version
from vntts.path_safety import (
    contained_path,
    open_regular_text,
    read_regular_bytes,
    safe_relative_path,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.prepared_audio.catalog import PreparationCatalogError
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.dialogue_store import (
    PreparedDialogueStore,
    canonical_identity,
)
from vntts.reading.content.story_index import (
    _has_selection_origin,
    _story_header,
    open_reading_catalog,
)
from vntts.reading.sequence.cursor import (
    LiveSequencePlan,
    LiveSequencePlanError,
    load_live_sequence_snapshot,
)
from vntts.release_backends import speech_model_choice
from vntts.settings import AppSettings
from vntts.story_catalog import StoryCatalogError
from vntts.voices import synthesis_character_for_line


@dataclass(frozen=True)
class PreparedAudioSource:
    game_id: str
    content_sha256: str
    story_index: Path
    preloader: ChapterVoicePreloader
    library: GeneratedAudioLibrary
    game_name: str = ""
    pack_manifest: Path | None = None
    catalog_story_index: Path | None = None
    voice_manifest: Path | None = None
    voice_manifest_sha256: str | None = None
    voice_roles: Mapping[str, str] = field(default_factory=dict)
    story_sha256: str | None = None
    reference_sources: RecordedReferenceSources | None = None
    context_plan: LiveSequencePlan | None = None
    metadata_paths: tuple[Path, ...] = ()

    @property
    def scope(self) -> tuple[str, str]:
        return self.game_id, self.content_sha256


type _PathSignature = tuple[int, int, int, int, int, int, frozenset[str] | None] | None


@dataclass(frozen=True)
class PreparedAudioSnapshot:
    sources: tuple[PreparedAudioSource, ...] = ()
    watched_paths: tuple[tuple[Path, _PathSignature], ...] = ()
    catalogs: tuple[ReadingCatalog, ...] = ()
    metadata_signatures: tuple[tuple[Path, _PathSignature], ...] = ()

    def changed(self) -> bool:
        return any(
            _signature(path) != signature for path, signature in self.watched_paths
        )

    @cached_property
    def dialogue_scope(self) -> frozenset[str | tuple[Path, str]]:
        """Only carry a reading position across the same game or local revision."""
        return frozenset(source.game_id for source in self.sources) | frozenset(
            catalog.game_id or (catalog.story_index, catalog.revision.source_sha256)
            for catalog in self.catalogs
        )

    def scoped(
        self, *, game_id: str | None = None, content_sha256: str | None = None
    ) -> PreparedAudioSnapshot:
        return PreparedAudioSnapshot(
            tuple(
                source
                for source in self.sources
                if (game_id is None or source.game_id == game_id)
                and (content_sha256 is None or source.content_sha256 == content_sha256)
            ),
            self.watched_paths,
            tuple(
                catalog
                for catalog in self.catalogs
                if game_id is None or catalog.game_id == game_id
            ),
            self.metadata_signatures,
        )

    @property
    def _entries(self) -> tuple[PreparedAudioSource | ReadingCatalog, ...]:
        return (*self.sources, *self.catalogs)

    def for_settings(self, settings: AppSettings) -> PreparedAudioSnapshot:
        """Bind the current capture to one known game without guessing from OCR."""
        if settings.game_pack:
            path = Path(settings.game_pack).expanduser().resolve()
            games = {
                entry.game_id
                for entry in self._entries
                if entry.pack_manifest is not None
                and entry.pack_manifest.resolve() == path
            }
        elif settings.story_index:
            path = Path(settings.story_index).expanduser().resolve()
            matching = tuple(
                catalog
                for catalog in self.catalogs
                if catalog.story_index.resolve() == path
            )
            games = {
                source.game_id
                for source in self.sources
                if source.story_index.resolve() == path
                or (
                    source.catalog_story_index is not None
                    and source.catalog_story_index.resolve() == path
                )
            }
            if len(matching) == 1 and not matching[0].game_id:
                # A local story without an identity owns just this file.
                return replace(self, sources=(), catalogs=matching)
            games.update(catalog.game_id for catalog in matching)
        else:
            title = _name_key(settings.game_window_title or "")
            games = {
                entry.game_id
                for entry in self._entries
                if entry.game_id
                and (name := _name_key(entry.game_name))
                and f" {name} " in f" {title} "
            }
        if len(games) == 1:
            return self.scoped(game_id=next(iter(games)))
        return PreparedAudioSnapshot((), self.watched_paths)

    @cached_property
    def preloader(self) -> ChapterVoicePreloader:
        return ChapterVoicePreloader.from_store(
            PreparedDialogueStore(
                tuple(
                    dict.fromkeys(
                        (source.game_id, source.preloader.store)
                        for source in self.sources
                    )
                ),
                tuple(dict.fromkeys(catalog.store for catalog in self.catalogs)),
            )
        )

    def pack_story_store(self, settings: AppSettings) -> DialogueStore | None:
        """A sequence can only use the exact story bound to its configured pack."""
        if not settings.game_pack or not settings.story_index:
            return None
        pack = Path(settings.game_pack).expanduser().resolve()
        story = Path(settings.story_index).expanduser().resolve()
        for entry in self._entries:
            if (
                entry.pack_manifest is not None
                and entry.pack_manifest.resolve() == pack
                and entry.story_index.resolve() == story
            ):
                return (
                    entry.store
                    if isinstance(entry, ReadingCatalog)
                    else entry.preloader.store
                )
        return None

    def library_for(
        self,
        entry_filter: CurrentVoiceSnapshot | Callable[[GeneratedAudioEntryLike], bool],
        *,
        game_id: str | None = None,
        content_sha256: str | None = None,
    ) -> DiscoveredAudioLibrary:
        scoped = self.scoped(game_id=game_id, content_sha256=content_sha256)
        return DiscoveredAudioLibrary(
            scoped.sources, entry_filter, catalogs=scoped.catalogs
        )


class DiscoveredAudioLibrary(GeneratedAudioLibrary):
    """Select compatible archive entries, retaining their own lazy file readers."""

    # A missing archive entry must fall through to live speech, never wait for an
    # unrelated historical generation job.
    runtime_progress = False

    def __init__(
        self,
        sources: tuple[PreparedAudioSource, ...],
        entry_filter: CurrentVoiceSnapshot | Callable[[GeneratedAudioEntryLike], bool],
        *,
        catalogs: tuple[ReadingCatalog, ...] = (),
    ) -> None:
        self.sources = sources
        self.entry_filter = entry_filter
        self.catalogs = catalogs
        self.reference_sources: dict[Path, RecordedReferenceSources] = {}
        self.invalid_reference_manifests: set[Path] = set()
        if isinstance(entry_filter, CurrentVoiceSnapshot):
            for source in sources:
                if (
                    source.voice_manifest is None
                    or source.voice_manifest_sha256 is None
                ):
                    continue
                try:
                    self.reference_sources[source.voice_manifest] = (
                        source.reference_sources
                        or (
                            RecordedReferenceSources.capture(
                                source.voice_manifest, source.voice_manifest_sha256
                            )
                        )
                    )
                except OSError, UnicodeError, ValueError:
                    self.invalid_reference_manifests.add(source.voice_manifest)
        self.routes: defaultdict[
            tuple[str, str], list[tuple[PreparedAudioSource, GeneratedAudioEntryLike]]
        ] = defaultdict(list)
        self._names_by_game: defaultdict[
            tuple[str, str], list[tuple[GeneratedAudioEntryLike, GeneratedAudioLibrary]]
        ] = defaultdict(list)
        self.omission_routes: defaultdict[
            tuple[str, str],
            list[tuple[PreparedAudioSource, AudioEventOmissionDecision]],
        ] = defaultdict(list)
        for source in sources:
            for entry in source.library.index.entries:
                self.routes[entry.line_id, entry.text_sha256].append((source, entry))
            for label, name in source.library.speaker_announcements.items():
                if self._matches_recording(name, source, "Narrator"):
                    self._names_by_game[source.game_id, label].append(
                        (name, source.library)
                    )
            for identity, decision in source.library.audio_event_omissions.items():
                self.omission_routes[identity].append((source, decision))
        for names in self._names_by_game.values():
            names.sort(key=self._recording_priority)
        self.index = GeneratedAudioIndex(
            sources[0].library.manifest_path if sources else Path.cwd(),
            {},
            [
                candidates[0][0]
                for identity in sorted(self.routes)
                if (candidates := self._candidates(*identity))
            ],
        )

    def _candidates(
        self, line_id: str, text_sha256: str
    ) -> list[tuple[GeneratedAudioEntryLike, GeneratedAudioLibrary]]:
        candidates = []
        identity = None
        for source, entry in self.routes.get((line_id, text_sha256), ()):
            line = source.preloader.line_for_id(line_id)
            if line is None:
                return []
            current = source.game_id, canonical_identity(line)
            if identity is None:
                # This checks all archives for the same dialogue, independent
                # of the individual recording's voice and model.
                if self._has_original_speech(source.game_id, line):
                    return []
                identity = current
            elif current != identity:
                return []
            if self._matches_voice(entry, source, line):
                candidates.append((entry, source.library))
        if len(candidates) > 1:
            candidates.sort(key=self._recording_priority)
        return candidates

    def _recording_priority(
        self, pair: tuple[GeneratedAudioEntryLike, GeneratedAudioLibrary]
    ) -> tuple[bool, float, str, str]:
        entry, library = pair
        preferred = False
        if (
            isinstance(self.entry_filter, CurrentVoiceSnapshot)
            and isinstance(entry, GeneratedAudioRecord)
            and entry.provider
        ):
            model = entry.model
            if entry.provider == "pocket-tts" and model:
                # Pocket archives store pocket-tts:<model>:<revision>.
                model = model.removeprefix("pocket-tts:").partition(":")[0]
            preferred = (
                speech_model_choice(entry.provider, model)
                == self.entry_filter.settings.offline_model_choice
            )
        # A republished pack may carry older takes. Rank each line by its own
        # update, keeping other models available before falling back to live TTS.
        return (
            not preferred,
            -_recording_timestamp(entry),
            entry.audio_sha256,
            str(library.manifest_path),
        )

    def _has_original_speech(self, game_id: str, line: ChapterDialogue) -> bool:
        current = next(
            (
                row
                for catalog in reversed(self.catalogs)
                if catalog.game_id == game_id
                and (row := catalog.store.line_for_id(line.line_id or "")) is not None
            ),
            None,
        )
        identity = canonical_identity(line)
        if (
            current is not None
            and canonical_identity(current) == identity
            and current.has_original_speech
        ):
            return True
        return any(
            source.game_id == game_id
            and (row := source.preloader.line_for_id(line.line_id)) is not None
            and canonical_identity(row) == identity
            and row.has_original_speech
            and (
                current is None
                or (current.source_audio_id, current.source_audio_status)
                == (row.source_audio_id, row.source_audio_status)
            )
            for source in self.sources
        )

    def _matches_voice(
        self,
        entry: GeneratedAudioEntryLike,
        source: PreparedAudioSource,
        line: ChapterDialogue,
    ) -> bool:
        voice_role = source.voice_roles.get(entry.line_id)
        if voice_role is None:
            voice_role = source.preloader.store.voice_role_for_id(entry.line_id)
        if voice_role and re.fullmatch(r".+__vntts_[0-9a-f]{12}", voice_role):
            voice_role = None
        role = synthesis_character_for_line(line.speaker, voice_role or line.speaker)
        if not self._matches_recording(entry, source, role):
            return False
        if not anecdote_parts_for_line(entry.line_id, line.speaker, line.text):
            return True
        # A legacy single-voice take cannot represent an authorial aside.
        # Match both identities against the very same recording and manifest.
        if not isinstance(entry, GeneratedAudioRecord) or (
            isinstance(self.entry_filter, CurrentVoiceSnapshot)
            and self.entry_filter.settings.force_live_narrator
        ):
            return False
        composition = entry.document.get(ANECDOTE_SPEECH_FIELD)
        if not isinstance(composition, dict) or not has_schema_version(
            composition, ANECDOTE_SPEECH_VERSION
        ):
            return False
        narrator = replace(
            entry,
            voice_character="Narrator",
            document={
                **entry.document,
                "voice_character": "Narrator",
                "vntts.recorded_voice": composition.get("narrator"),
            },
        )
        return recorded_voice_identity(
            narrator
        ) is not None and self._matches_recording(narrator, source, "Narrator")

    def _matches_recording(
        self, entry: GeneratedAudioEntryLike, source: PreparedAudioSource, role: str
    ) -> bool:
        if not isinstance(self.entry_filter, CurrentVoiceSnapshot):
            return self.entry_filter(entry)
        if source.voice_manifest in self.invalid_reference_manifests:
            return False
        references = (
            self.reference_sources.get(source.voice_manifest)
            if source.voice_manifest is not None
            else None
        )
        return self.entry_filter.matches(
            entry,
            role=role,
            reference_source_sha256s=references.for_entry(entry)
            if references
            else None,
        )

    def _speaker_recordings(
        self, line_id: str, text_sha256: str, label: str
    ) -> list[tuple[GeneratedAudioEntryLike, GeneratedAudioLibrary]]:
        # _candidates has already excluded ambiguous game/line identities.
        routes = self.routes.get((line_id, text_sha256))
        if not routes:
            return []
        return self._names_by_game.get((routes[0][0].game_id, label), [])

    def has_entry(self, line_id: str, text_sha256: str) -> bool:
        return bool(self._candidates(line_id, text_sha256))

    def has_rendered_audio_events(self, line_id: str, text_sha256: str) -> bool:
        return any(
            library.has_rendered_audio_events(line_id, text_sha256)
            for _entry, library in self._candidates(line_id, text_sha256)
        )

    def reserve(self, line_id: str, text_sha256: str) -> GeneratedAudioReference | None:
        candidates = self._candidates(line_id, text_sha256)
        if not candidates:
            return None
        entry, library = candidates[0]
        return GeneratedAudioReference(entry, library.manifest_path.parent)

    def find(self, line_id: str, text_sha256: str) -> PreparedGeneratedAudio | None:
        return self.find_with_preflight(line_id, text_sha256)[0]

    def find_with_preflight(
        self, line_id: str, text_sha256: str
    ) -> tuple[PreparedGeneratedAudio | None, str]:
        state = (
            "generated-audio-no-compatible-recording"
            if (line_id, text_sha256) in self.routes
            else "generated-audio-entry-not-found"
        )
        for _entry, library in self._candidates(line_id, text_sha256):
            prepared, state = library.find_with_preflight(line_id, text_sha256)
            if prepared is not None:
                current = library.index.find(line_id, text_sha256, verify_file=False)
                if (
                    current is not None
                    and current.audio_sha256 == prepared.audio_sha256
                    and any(
                        source.library is library
                        and (line := source.preloader.line_for_id(line_id)) is not None
                        and self._matches_voice(current, source, line)
                        for source in self.sources
                    )
                ):
                    return prepared, state
                state = "generated-audio-voice-changed"
        return None, state

    def find_live_fallback(self, line_id: str, text_sha256: str) -> None:
        return None

    def find_audio_event_omission(
        self, line_id: str, text_sha256: str
    ) -> AudioEventOmissionDecision | None:
        identity = line_id, text_sha256
        candidates = self.omission_routes.get(identity, ())
        if not candidates or self.routes.get(identity):
            return None
        if any(identity in source.library.live_fallbacks for source in self.sources):
            return None
        rows = [
            (source.game_id, line)
            for source in self.sources
            if (line := source.preloader.line_for_id(line_id)) is not None
        ]
        rows.extend(
            (catalog.game_id, line)
            for catalog in self.catalogs
            if (line := catalog.store.line_for_id(line_id)) is not None
        )
        if (
            len({game for game, _line in rows}) != 1
            or len({canonical_identity(line) for _game, line in rows}) != 1
        ):
            return None
        for source, decision in candidates:
            line = source.preloader.line_for_id(line_id)
            if (
                line is not None
                and line.text_sha256 == text_sha256
                and line.speaker == decision.speaker
                and not self._has_original_speech(source.game_id, line)
            ):
                plan = plan_inline_audio_events(line.text)
                if plan.requires_composition and not plan.spoken_text:
                    return decision
        return None

    def progress_description(self, line_id: str, text_sha256: str) -> None:
        return None


def _recording_timestamp(entry: GeneratedAudioEntryLike) -> float:
    if isinstance(entry, GeneratedAudioRecord):
        value = entry.producer_fields.get("updated_at")
        if isinstance(value, str):
            try:
                updated = datetime.fromisoformat(value)
                if updated.tzinfo is not None:
                    return updated.timestamp()
            except ValueError:
                pass
    # Older packs predate per-line timestamps. Keep their stable tie-breaks.
    return float("-inf")


def _document(path: Path) -> dict[str, object]:
    if path.is_symlink() or path.is_junction():
        raise ValueError("Prepared manifest must not be a link")
    value = json.loads(read_regular_bytes(path))
    if not isinstance(value, dict):
        raise ValueError("Prepared manifest must be an object")
    return value


def _signature(path: Path) -> _PathSignature:
    try:
        info = path.lstat()
        names = frozenset(os.listdir(path)) if stat.S_ISDIR(info.st_mode) else None
        return (
            info.st_dev,
            info.st_ino,
            info.st_mode,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_size,
            names,
        )
    except OSError:
        return None


def _name_key(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _bound_component(root: Path, binding: object) -> tuple[Path, str]:
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise ValueError("Prepared pack component binding is invalid")
    checksum = binding["sha256"]
    if not is_lowercase_sha256(checksum):
        raise ValueError("Prepared pack component checksum is invalid")
    relative = safe_relative_path(binding["path"], "Prepared pack component")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink() or current.is_junction():
            raise ValueError("Prepared pack component must not be a link")
    path = contained_path(root, relative, "Prepared pack component")
    if hashlib.sha256(read_regular_bytes(path)).hexdigest() != checksum:
        raise ValueError("Prepared pack component checksum changed")
    return path, checksum


def _catalog_games(sources: Collection[PreparedAudioSource]) -> dict[Path, str]:
    """Prefer a direct binding over a reference to the source catalog."""
    games: dict[Path, str] = {}
    for source in sources:
        games.setdefault(source.story_index, source.game_id)
    for source in sources:
        if source.catalog_story_index is not None:
            games.setdefault(source.catalog_story_index, source.game_id)
    return games


def _metadata_paths(
    story: Path, pack_manifest: Path | None, *components: Path | None
) -> tuple[Path, ...]:
    paths = {story, story.with_name("source-audio-semantic-evidence.json")}
    paths.update(path for path in (pack_manifest, *components) if path is not None)
    # A replaced parent may turn an admitted component into a link while
    # preserving the target file's metadata.
    paths.update(path.parent for path in tuple(paths))
    if pack_manifest is not None:
        root = pack_manifest.parent.resolve()
        for path in tuple(paths):
            if path.is_relative_to(root):
                paths.update(
                    parent for parent in path.parents if parent.is_relative_to(root)
                )
    return tuple(sorted(paths))


def discover_prepared_audio(
    store: PreparedAudioStore | None = None,
    *,
    game_pack: str | Path | None = None,
    story_index: str | Path | None = None,
    generated_audio_manifest: str | Path | None = None,
    warn: Callable[[str], object] | None = None,
    previous: PreparedAudioSnapshot | None = None,
    catalog_root: Path | None = None,
    game_window_title: str | None = None,
    revalidate_previous: bool = False,
) -> PreparedAudioSnapshot:
    """Capture known pack/progress metadata once; never recurse or read WAVs."""
    warn = warn or (lambda _message: None)
    root = catalog_root or (
        store.root.parent.parent / "game-content" if store else None
    )
    catalogs: list[ReadingCatalog] = []
    prior_pack_catalogs = {
        catalog.pack_manifest: catalog
        for catalog in (previous.catalogs if previous else ())
        if catalog.pack_manifest is not None
    }
    sources: dict[Path, PreparedAudioSource] = {}
    watched: set[Path] = set()
    admitted: dict[Path, _PathSignature] = {}
    stamps: dict[Path, _PathSignature] = {}
    prior_stamps = (
        dict((*previous.watched_paths, *previous.metadata_signatures))
        if previous
        else {}
    )
    prior_sources = (
        {source.library.manifest_path: source for source in previous.sources}
        if previous
        else {}
    )
    prior_packs = (
        {
            source.pack_manifest: source
            for source in previous.sources
            if source.pack_manifest is not None
        }
        if previous
        else {}
    )
    story_admissions: dict[tuple[str, str, str], ReadingCatalog] = {}
    context_plans: dict[tuple[str, str, str], LiveSequencePlan] = {}

    @cache
    def observed(path: Path) -> _PathSignature:
        return _signature(path)

    def admit(path: Path) -> None:
        # Capture before reading. Changes during discovery must be visible to
        # the next refresh. Frozen pack data keeps its original stamp until setup.
        if not revalidate_previous and path not in watched and path in prior_stamps:
            admitted[path] = prior_stamps[path]
        else:
            admitted[path] = observed(path)

    def manifest_unchanged(path: Path) -> bool:
        return path in prior_stamps and observed(path) == prior_stamps[path]

    def component_unchanged(path: Path) -> bool:
        return manifest_unchanged(path) and manifest_unchanged(path.parent)

    def store_open(dialogue: DialogueStore) -> bool:
        try:
            dialogue.ensure_open()
            return True
        except StoryCatalogError:
            return False

    def reusable(metadata_paths: tuple[Path, ...], dialogue: DialogueStore) -> bool:
        return (
            not revalidate_previous
            or (
                bool(metadata_paths)
                and all(manifest_unchanged(path) for path in metadata_paths)
            )
        ) and store_open(dialogue)

    def admit_story(path: Path, game: str, expected_hash: str | None) -> ReadingCatalog:
        if expected_hash is None:
            return open_reading_catalog(path, game_id=game or None)
        signature = source_signature(path)
        evidence = path.with_name("source-audio-semantic-evidence.json")
        evidence_signature = _signature(evidence)
        evidence_payload = _source_audio_evidence_payload(path)
        key = game, expected_hash, hashlib.sha256(evidence_payload).hexdigest()
        catalog = story_admissions.get(key)
        if catalog is None:
            catalog = open_reading_catalog(path, game_id=game or None)
            # Indexed owners and selected snapshots need path-specific admission.
            if not isinstance(
                catalog.store, MemoryDialogueStore
            ) or _has_selection_origin(path):
                return catalog
            actual_hash = catalog.revision.source_sha256
        else:
            # The manifest digest is only a lookup hint until this copy is verified.
            actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError("Prepared story checksum changed")
        if (
            source_signature(path) != signature
            or _signature(evidence) != evidence_signature
        ):
            raise ValueError("Prepared story changed during admission")
        story_admissions[key] = catalog
        return catalog

    def add_source(
        story: Path,
        manifest: Path,
        game: str,
        content_hash: str,
        *,
        story_hash: str | None = None,
        queue_hash: str | None = None,
        pack_manifest: Path | None = None,
        catalog_story_index: Path | None = None,
        voice_manifest: Path | None = None,
        voice_manifest_sha256: str | None = None,
        live_sequence_plan: Path | None = None,
        live_sequence_sha256: str | None = None,
    ) -> None:
        manifest = manifest.absolute()
        metadata_paths = _metadata_paths(
            story, pack_manifest, manifest, voice_manifest, live_sequence_plan
        )
        if pack_manifest is None:
            watched.add(manifest)
            if live_sequence_plan is not None:
                watched.add(live_sequence_plan)
        for path in metadata_paths:
            admit(path)
        if manifest.suffix == ".sqlite3":
            require_registered_output(manifest.parent)
        if manifest in sources:
            return
        old = prior_sources.get(manifest.resolve())
        if (
            old is not None
            and reusable(old.metadata_paths, old.preloader.store)
            and old.pack_manifest == pack_manifest
            and old.catalog_story_index == catalog_story_index
            and old.story_index == story
            and (not game or old.game_id == game)
            and (not content_hash or old.content_sha256 == content_hash)
            and (story_hash is None or old.story_sha256 == story_hash)
            and old.voice_manifest == voice_manifest
            and old.voice_manifest_sha256 == voice_manifest_sha256
            and (
                live_sequence_plan is None
                or pack_manifest is not None
                or manifest_unchanged(live_sequence_plan)
            )
            and (pack_manifest is not None or manifest_unchanged(manifest))
            and (
                queue_hash is None
                or old.library.index.metadata.get("source_queue_sha256") == queue_hash
            )
        ):
            sources[manifest] = old
            return
        canonical_game: str | None
        if (
            old is not None
            and (
                not revalidate_previous
                or (
                    component_unchanged(story)
                    and manifest_unchanged(
                        story.with_name("source-audio-semantic-evidence.json")
                    )
                )
            )
            and store_open(old.preloader.store)
            and old.story_index == story
            and old.pack_manifest == pack_manifest
            and (not game or old.game_id == game)
            and (story_hash is None or old.story_sha256 == story_hash)
            and (not content_hash or old.content_sha256 == content_hash)
        ):
            actual_hash = old.story_sha256
            preloader = old.preloader
            canonical_game = old.game_id
            game_name = old.game_name
            voice_roles = old.voice_roles
        else:
            catalog = admit_story(story, game, story_hash)
            actual_hash = catalog.revision.source_sha256
            canonical_game = catalog.game_id
            game_name = catalog.game_name
            preloader = ChapterVoicePreloader.from_store(catalog.store)
            voice_roles = {}
        if story_hash is not None and actual_hash != story_hash:
            raise ValueError("Prepared story checksum changed")
        if canonical_game and game and canonical_game != game:
            raise ValueError("Prepared story game identity changed")
        library = (
            old.library
            if old is not None
            and old.pack_manifest == pack_manifest
            and component_unchanged(manifest)
            else GeneratedAudioLibrary.load_optional(
                manifest, warn=warn, follow_updates=pack_manifest is None
            )
        )
        if library is None:
            return
        reference_sources = None
        if voice_manifest is not None:
            if (
                old is not None
                and old.voice_manifest == voice_manifest
                and old.voice_manifest_sha256 == voice_manifest_sha256
                and component_unchanged(voice_manifest)
            ):
                reference_sources = old.reference_sources
            elif voice_manifest_sha256 is not None:
                reference_sources = RecordedReferenceSources.capture(
                    voice_manifest, voice_manifest_sha256
                )
        if (
            queue_hash is not None
            and library.index.metadata.get("source_queue_sha256") != queue_hash
        ):
            raise ValueError("Prepared progress queue identity changed")
        if any(
            (line := preloader.line_for_id(entry.line_id)) is None
            or line.text_sha256 != entry.text_sha256
            for entry in library.index.entries
        ):
            raise ValueError("Prepared audio does not belong to its story")
        context_plan = None
        if live_sequence_plan is not None and live_sequence_plan.is_file():
            try:
                sequence_payload = read_regular_bytes(live_sequence_plan)
                story_payload = read_regular_bytes(story)
                story_digest = hashlib.sha256(story_payload).hexdigest()
                sequence_digest = hashlib.sha256(sequence_payload).hexdigest()
                if (
                    live_sequence_sha256 is not None
                    and sequence_digest != live_sequence_sha256
                ) or story_digest != actual_hash:
                    raise ValueError("Prepared dialogue context checksum changed")
                key = canonical_game or game, story_digest, sequence_digest
                context_plan = context_plans.get(key)
                if context_plan is None:
                    context_plan = load_live_sequence_snapshot(
                        live_sequence_plan, story, sequence_payload, story_payload
                    )
                    context_plans[key] = context_plan
                else:
                    context_plan = replace(
                        context_plan,
                        path=live_sequence_plan,
                        story_index_path=story,
                    )
            except (OSError, ValueError, LiveSequencePlanError) as error:
                warn(f"Prepared dialogue context ignored: {error}")
        sources[manifest] = PreparedAudioSource(
            canonical_game or game or game_name,
            content_hash or str(actual_hash),
            story,
            preloader,
            library,
            game_name,
            pack_manifest,
            catalog_story_index,
            voice_manifest,
            voice_manifest_sha256,
            voice_roles,
            actual_hash,
            reference_sources,
            context_plan,
            metadata_paths,
        )

    def add_pack(
        path: Path,
        game: str = "",
        content_hash: str = "",
        catalog_story_index: Path | None = None,
        *,
        explicit: bool = False,
    ) -> None:
        admit(path)
        # Only an explicit selection admits a pack without recordings.
        old_catalog = prior_pack_catalogs.get(path) if explicit else None
        if old_catalog is not None and reusable(
            old_catalog.metadata_paths, old_catalog.store
        ):
            catalogs.append(old_catalog)
            for component in old_catalog.metadata_paths:
                admit(component)
            return
        old = prior_packs.get(path)
        if (
            old is not None
            and reusable(old.metadata_paths, old.preloader.store)
            and old.catalog_story_index == catalog_story_index
            and (not game or game == old.game_id)
            and (not content_hash or content_hash == old.content_sha256)
        ):
            sources[old.library.manifest_path] = old
            for component in old.metadata_paths:
                admit(component)
            return
        document = _document(path)
        if document.get("schema") != "vntts.game-pack" or document.get(
            "schema_version"
        ) not in {1, 2}:
            raise ValueError("Unsupported prepared game pack")
        game_metadata = document.get("game")
        if not isinstance(game_metadata, dict) or not isinstance(
            game_metadata.get("id"), str
        ):
            raise ValueError("Prepared pack has no game identity")
        pack_game = game_metadata["id"]
        if game and game != pack_game:
            raise ValueError("Prepared pack game identity changed")
        components = document.get("components")
        if not isinstance(components, dict):
            raise ValueError("Prepared game pack components are invalid")
        if not explicit and "generated_audio" not in components:
            return
        story, story_hash = _bound_component(path.parent, components.get("story_index"))
        voices, voice_hash = _bound_component(
            path.parent, components.get("voice_manifest")
        )
        if "generated_audio" not in components:
            # The pack still owns the dialogue and any original game speech.
            # Keep its catalog path-bound, without inventing a recording library.
            paths = _metadata_paths(story, path, voices)
            for component in paths:
                admit(component)
            catalog = open_reading_catalog(
                story,
                game_id=pack_game,
                audio_root=root / pack_game if root is not None else None,
            )
            if catalog.revision.source_sha256 != story_hash:
                raise ValueError("Prepared story checksum changed")
            catalogs.append(replace(catalog, pack_manifest=path, metadata_paths=paths))
            return
        generated = components["generated_audio"]
        if not isinstance(generated, dict) or set(generated) != {"manifest", "wavs"}:
            raise ValueError("Prepared generated-audio component is invalid")
        manifest, _checksum = _bound_component(path.parent, generated["manifest"])
        sequence_path = None
        sequence_hash = None
        if components.get("live_sequence_plan") is not None:
            try:
                sequence_path, sequence_hash = _bound_component(
                    path.parent, components["live_sequence_plan"]
                )
            except (OSError, ValueError) as error:
                warn(f"Prepared dialogue context ignored: {error}")
        add_source(
            story,
            manifest,
            pack_game,
            content_hash,
            story_hash=story_hash,
            pack_manifest=path,
            catalog_story_index=catalog_story_index,
            voice_manifest=voices,
            voice_manifest_sha256=voice_hash,
            live_sequence_plan=sequence_path,
            live_sequence_sha256=sequence_hash,
        )

    def attempt(operation: Callable[[], object]) -> None:
        try:
            operation()
        except (
            OSError,
            UnicodeError,
            ValueError,
            GeneratedAudioManifestError,
            StoryIndexError,
            PreparationCatalogError,
            PregenerationSetupError,
        ) as error:
            warn(f"Prepared audio discovery ignored: {error}")

    if store is not None:
        watched.update(
            (
                store.catalog.path,
                store.catalog.path.with_name(store.catalog.path.name + "-wal"),
            )
        )

        def from_store() -> None:
            jobs = {job["job_id"]: job for job in store.catalog.playback_jobs()}
            for job in jobs.values():
                directory = store.directory_for(str(job["job_id"]))
                root = directory / "game-packs"
                if any(
                    path.is_symlink() or path.is_junction()
                    for path in (directory, root)
                ):
                    continue
                stamps[root] = _signature(root)
                for path in sorted(root.glob("pack-*/game-pack.json")):
                    if path.parent.is_symlink() or path.parent.is_junction():
                        continue
                    attempt(
                        partial(
                            add_pack,
                            path,
                            str(job["game_id"] or ""),
                            str(job["catalog_story_index_sha256"]),
                            Path(str(job["source_story_index"] or job["story_index"]))
                            .expanduser()
                            .absolute(),
                        )
                    )
            for directory in store.generation_input_directories():
                metadata = store.catalog.input_document(directory)
                if metadata is None:
                    continue
                job_id = metadata.get("job_id")
                input_job = jobs.get(job_id) if isinstance(job_id, str) else None
                identity = metadata.get("identity")
                if input_job is None or not is_lowercase_sha256(identity):
                    continue
                if directory.name != f"generation-input-{identity[:16]}":
                    continue
                manifest = generation_state_path(
                    directory.parent / f"generation-output-{identity[:16]}"
                )
                watched.add(manifest)
                if (
                    not manifest.is_file()
                    or manifest.parent.is_symlink()
                    or manifest.parent.is_junction()
                ):
                    continue
                known_games = {
                    source.game_id
                    for source in sources.values()
                    if source.content_sha256 == input_job["catalog_story_index_sha256"]
                }
                expected_game = str(input_job["game_id"] or "")
                if not expected_game and len(known_games) == 1:
                    expected_game = next(iter(known_games))
                attempt(
                    partial(
                        add_source,
                        directory / "story-index.jsonl",
                        manifest,
                        expected_game,
                        str(input_job["catalog_story_index_sha256"]),
                        story_hash=str(metadata.get("story_index_sha256")),
                        queue_hash=str(metadata.get("queue_sha256")),
                        live_sequence_plan=directory / "live-sequence.json",
                        live_sequence_sha256=(
                            str(metadata["fish_context_plan_sha256"])
                            if metadata.get("fish_context_plan_sha256") is not None
                            else None
                        ),
                        catalog_story_index=Path(
                            str(
                                input_job["source_story_index"]
                                or input_job["story_index"]
                            )
                        )
                        .expanduser()
                        .absolute(),
                        voice_manifest=directory / "voice-manifest.json",
                        voice_manifest_sha256=str(
                            metadata.get("voice_manifest_sha256")
                        ),
                    )
                )

        attempt(from_store)
    if game_pack:
        attempt(
            lambda: add_pack(Path(game_pack).expanduser().absolute(), explicit=True)
        )
    if story_index and generated_audio_manifest:
        story = Path(story_index).expanduser().absolute()
        manifest = Path(generated_audio_manifest).expanduser().absolute()
        if manifest not in sources:
            attempt(lambda: add_source(story, manifest, "", ""))
    paths: set[Path] = set()
    if root is not None:
        stamps[root] = _signature(root)
        for provider in root.glob("*"):
            if provider.is_dir():
                directory = provider / provider.name
                stamps[directory] = _signature(directory)
                index = directory / "story-index.jsonl"
                if index.is_file():
                    paths.add(index)
    paths.update(
        source.catalog_story_index
        for source in sources.values()
        if source.catalog_story_index
    )
    configured_story = (
        Path(story_index).expanduser().absolute() if story_index else None
    )
    if configured_story is not None:
        paths.add(configured_story)
    prior_catalogs = {
        catalog.story_index: catalog
        for catalog in (previous.catalogs if previous else ())
        if catalog.pack_manifest is None
    }
    bound_paths = {catalog.story_index.resolve() for catalog in catalogs}
    games = _catalog_games(sources.values())
    prior_games = _catalog_games(previous.sources) if previous else {}
    direct_stories = {source.story_index for source in sources.values()}
    for path in sorted(paths):
        path = path.absolute()

        def add_catalog() -> None:
            # Pack components are canonical even when settings use a directory alias.
            canonical = (
                path.resolve() if path == configured_story or bound_paths else path
            )
            if canonical in bound_paths:
                return
            old = prior_catalogs.get(path)
            evidence = path.with_name("source-audio-semantic-evidence.json")
            for component in (path, evidence, path.parent):
                admit(component)
            game = games.get(canonical) or games.get(path)
            standalone = path == configured_story and not game_pack
            match_title = (
                f" {_name_key(game_window_title)} "
                if path not in direct_stories
                and game_window_title
                and not (game_pack or story_index)
                else None
            )
            if (
                old is not None
                and standalone == old.standalone
                and game == (prior_games.get(canonical) or prior_games.get(path))
                and (old.game_id or path == configured_story)
                and (
                    not revalidate_previous
                    or (component_unchanged(path) and manifest_unchanged(evidence))
                )
                and store_open(old.store)
            ):
                if match_title:
                    name = _name_key(old.game_name)
                    if not name or f" {name} " not in match_title:
                        return
                catalogs.append(old)
                return
            if match_title:
                with open_regular_text(path, encoding="utf-8") as stream:
                    header = json.loads(stream.readline())
                if not isinstance(header, dict):
                    raise ValueError("Imported story metadata must be an object")
                name = _name_key(header.get("game", ""))
                if not name or f" {name} " not in match_title:
                    return
            # A historical job naming this file does not bind a standalone
            # selection to its pack's original-speech policy.
            if (
                standalone
                and game is not None
                and pack_supplies_audio_policy(_story_header(path), game)
            ):
                game = None
            catalog = open_reading_catalog(
                path,
                provider_id=path.parent.parent.name,
                game_id=game,
            )
            if catalog.game_id or path == configured_story:
                audio_root = (
                    root / catalog.game_id
                    if root is not None and catalog.game_id
                    else None
                )
                catalogs.append(
                    replace(catalog, audio_root=audio_root, standalone=standalone)
                )

        attempt(add_catalog)
    stamps.update((path, observed(path)) for path in watched)
    return PreparedAudioSnapshot(
        tuple(sources.values()),
        tuple(sorted(stamps.items())),
        tuple(catalogs),
        tuple(sorted(admitted.items())),
    )

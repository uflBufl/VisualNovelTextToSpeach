"""Prepared audio sources and compatible recording selection."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from vntts_artifacts.generated_audio import GeneratedAudioIndex, GeneratedAudioRecord

from vntts.anecdote_speech import (
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
    anecdote_parts_for_line,
)
from vntts.audio.events import plan_inline_audio_events
from vntts.current_voice import CurrentVoiceSnapshot, RecordedReferenceSources
from vntts.dialogue_search import DialogueStore
from vntts.generated_audio import (
    AudioEventOmissionDecision,
    GeneratedAudioEntryLike,
    GeneratedAudioLibrary,
    GeneratedAudioReference,
    PreparedGeneratedAudio,
    entry_has_stale_fish_text,
    recorded_voice_identity,
)
from vntts.json_types import has_schema_version
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.dialogue_store import canonical_identity
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.sequence.cursor import LiveSequencePlan
from vntts.release_backends import speech_model_choice
from vntts.voices import synthesis_character_for_line


@dataclass(frozen=True)
class PreparedAudioSource:
    game_id: str
    content_sha256: str
    story_index: Path
    store: DialogueStore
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
        routes = self.routes.get((line_id, text_sha256))
        if not routes:
            return []
        game_id = routes[0][0].game_id
        current = self._current_line(game_id, line_id)
        current_identity = canonical_identity(current) if current is not None else None
        candidates = []
        identity = None
        for source, entry in routes:
            if source.game_id != game_id:
                return []
            line = source.store.line_for_id(line_id)
            if line is None:
                return []
            archived = canonical_identity(line)
            # A correction can retain both the ID and text of an old recording.
            if current_identity is not None and archived != current_identity:
                continue
            if identity is None:
                # This checks all archives for the same dialogue, independent
                # of the individual recording's voice and model.
                if self._has_original_speech(game_id, line, current):
                    return []
                identity = archived
            elif archived != identity:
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

    def _current_line(self, game_id: str, line_id: str) -> ChapterDialogue | None:
        return next(
            (
                row
                for catalog in reversed(self.catalogs)
                if catalog.game_id == game_id
                and (row := catalog.store.line_for_id(line_id)) is not None
            ),
            None,
        )

    def _has_original_speech(
        self, game_id: str, line: ChapterDialogue, current: ChapterDialogue | None
    ) -> bool:
        # Both recordings and omissions have already matched the catalog row.
        if current is not None and current.has_original_speech:
            return True
        identity = canonical_identity(line)
        return any(
            source.game_id == game_id
            and (row := source.store.line_for_id(line.line_id or "")) is not None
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
        if entry_has_stale_fish_text(entry, line.text):
            return False
        voice_role = source.voice_roles.get(entry.line_id)
        if voice_role is None:
            voice_role = source.store.voice_role_for_id(entry.line_id)
        role = _synthesis_role(line, voice_role)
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

    def matches_target_voice(
        self,
        reference: GeneratedAudioReference,
        target: ChapterDialogue,
        voice_role: str | None,
    ) -> bool:
        """Resolve the target's current assignment against the donor's reference."""
        key = reference.line_id, reference.entry.text_sha256
        role = _synthesis_role(target, voice_role)
        return any(
            self._matches_recording(entry, source, role)
            for source, entry in self.routes.get(key, ())
            if entry is reference.entry
        )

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
                        and (line := source.store.line_for_id(line_id)) is not None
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
            if (line := source.store.line_for_id(line_id)) is not None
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
            line = source.store.line_for_id(line_id)
            if (
                line is not None
                and line.text_sha256 == text_sha256
                and line.speaker == decision.speaker
                and not self._has_original_speech(
                    source.game_id, line, self._current_line(source.game_id, line_id)
                )
            ):
                plan = plan_inline_audio_events(line.text)
                if plan.requires_composition and not plan.spoken_text:
                    return decision
        return None

    def progress_description(self, line_id: str, text_sha256: str) -> None:
        return None


def _synthesis_role(line: ChapterDialogue, voice_role: str | None) -> str:
    if voice_role and re.fullmatch(r".+__vntts_[0-9a-f]{12}", voice_role):
        voice_role = None
    return synthesis_character_for_line(line.speaker, voice_role)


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

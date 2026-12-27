"""Audio source selection and preparation for reading."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache
from hashlib import sha256
from itertools import chain
from typing import TYPE_CHECKING, Protocol, cast

from vntts_artifacts.generated_audio import GeneratedAudioRecord

from vntts.anecdote_speech import (
    ANECDOTE_LINE_PREFIX,
    anecdote_parts_for_line,
    anecdote_voice_parts,
)
from vntts.audio.events import (
    fish_literal_text,
    fish_story_text,
    spoken_text_for_tts,
)
from vntts.audio.playback import (
    PreparedPlayback,
    PreparedVoiceSequence,
    SilentPlayback,
    materialize_voice_sequence,
    prepare_silent_playback,
    prepare_spoken_text,
    prepare_voice_sequence,
    spoken_text_for_backend,
)
from vntts.dialog import is_symbol_only_text
from vntts.games import GameContentImportCancelled, GameContentImportError
from vntts.generated_audio import GeneratedAudioReference
from vntts.reading.announcements import SpeakerAnnouncementRoute
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_diagnostics import (
    diagnostic_route_metrics,
    screen_page_audio_trace,
)
from vntts.reading.audio_routes import (
    LiveFallbackRoute,
    LiveTTSRoute,
)
from vntts.reading.audio_timing import has_native_events
from vntts.reading.commands import ReadingCommandTarget
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.recordings import DiscoveredAudioLibrary
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live import LiveDialogReader
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    LiveSequencePlan,
    LiveSequencePlanError,
)
from vntts.reading.tracking import SpeechChunk
from vntts.speech.backends.fish.context import fish_context_instructions
from vntts.speech.backends.fish.model import fish_supports_scene_instructions
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.contracts import SpeechBackend
from vntts.speech.errors import TTSConfigurationError
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    is_narrator,
    is_unattributed_speaker,
    normalize_character_name,
    synthesis_character,
)

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.dialogue_search import DialogueStore
    from vntts.settings import AppSettings


@dataclass(frozen=True)
class _ChunkCancellation:
    cancelled: Callable[[], bool]

    def is_set(self) -> bool:
        return self.cancelled()


_chunk_cancellation: ContextVar[_ChunkCancellation | None] = ContextVar(
    "chunk_cancellation", default=None
)


_anecdote_speech: ContextVar[bool] = ContextVar("anecdote_speech", default=False)


class _ContextualSpeechBackend(Protocol):
    def prepare_playback(
        self, character: str, text: str, *, instruction: str
    ) -> PreparedPlayback: ...


class _MaterializeAudio(Protocol):
    def __call__(
        self, prepared: PreparedPlayback, /, *, cancellation: Callable[[], bool]
    ) -> PreparedPlayback: ...


def live_materializer(backend: object) -> _MaterializeAudio | None:
    if isinstance(backend, GeneratedAudioFallbackBackend):
        backend = backend.live_backend
    materialize = getattr(backend, "materialize_prepared", None)
    return materialize if callable(materialize) else None


def _materialize_live_audio(
    prepared: PreparedPlayback,
    materialize: _MaterializeAudio | None,
    cancellation: Callable[[], bool],
) -> PreparedPlayback | None:
    if isinstance(prepared.payload, SilentPlayback):
        return prepared
    if materialize is None:
        return None
    return materialize_voice_sequence(
        prepared, lambda part: materialize(part, cancellation=cancellation)
    )


@dataclass(frozen=True)
class PreparedLiveChunkRoutes:
    dialogue: object
    speaker_announcement: SpeakerAnnouncementRoute | None = None
    announced_speaker: str | None = None


class ReadingAudioRouting:
    """Choose and prepare dialogue audio while the reader owns playback."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self._fish_context_cache: dict[tuple[int, int], dict[str, str]] = {}
        self._fish_settings_context: (
            tuple[AppSettings, DialogueStore, LiveSequencePlan | None] | None
        ) = None

    def invalidate_context(self) -> None:
        self._fish_context_cache.clear()
        self._fish_settings_context = None

    def reserve_equivalent(self, chunk: SpeechChunk) -> SpeechChunk:
        app = self._app
        backend = app.speech_backend
        if not app.prepared_audio.active or not isinstance(
            backend, GeneratedAudioFallbackBackend
        ):
            return chunk
        candidates = app.dialogue_matcher.equivalent_speech_candidates(
            chunk.character, chunk.text, line_id=chunk.line_id
        )
        target = None
        if chunk.line_id is not None:
            target = next(
                (line for line in candidates if line.line_id == chunk.line_id), None
            )
            if target is None:
                return replace(chunk, prepared_audio=None)
            candidates = (target, *(line for line in candidates if line is not target))
        # Without a known occurrence the recording must fit every possible target.
        targets = (target,) if target is not None else candidates
        library = backend.library

        @cache
        def expected_fish_prompt() -> tuple[str, bool] | None:
            instructions = (
                self.fish_context_instruction(line.text, line.line_id)
                for line in targets
            )
            first = next(instructions)
            if any(instruction != first for instruction in instructions):
                return None
            return sha256((first or "").encode("utf-8")).hexdigest(), first is not None

        def matches(line: ChapterDialogue, reference: GeneratedAudioReference) -> bool:
            if line is target:
                return True
            entry = reference.entry
            if isinstance(entry, GeneratedAudioRecord):
                if entry.provider == "fish-s2-pro" and fish_supports_scene_instructions(
                    entry.model
                ):
                    prompt = entry.prompt_sha256, entry.prompt_applied is True
                    if prompt != expected_fish_prompt():
                        return False
                elif entry.prompt_applied is True:
                    return False
            for other in targets:
                if other is line:
                    continue
                if not isinstance(
                    library, DiscoveredAudioLibrary
                ) or not self._matches_recording(
                    chunk, other, line, reference, library
                ):
                    return False
            return True

        reference = backend.reserve_equivalent_audio(
            chunk.character, candidates, matches=matches
        )
        return replace(chunk, prepared_audio=reference)

    def _matches_recording(
        self,
        chunk: SpeechChunk,
        target: ChapterDialogue,
        donor: ChapterDialogue,
        reference: GeneratedAudioReference,
        library: DiscoveredAudioLibrary,
    ) -> bool:
        assert target.line_id is not None and donor.line_id is not None
        if donor.text_sha256 != target.text_sha256:
            return False
        target_parts = (
            anecdote_voice_parts(synthesis_character(target.speaker), target.text)
            if chunk.anecdote
            else anecdote_parts_for_line(target.line_id, target.speaker, target.text)
        )
        if target_parts != anecdote_parts_for_line(
            donor.line_id, donor.speaker, donor.text
        ):
            return False
        entry = reference.entry
        if isinstance(entry, GeneratedAudioRecord):
            if entry.producer_fields.get("failure_repair") is not None:
                return False
            if entry.provider == "fish-s2-pro" and (
                has_native_events(donor) != has_native_events(target)
            ):
                return False
        voice_role = self._app.dialogue_matcher.store.voice_role_for_id(target.line_id)
        return library.matches_target_voice(reference, target, voice_role)

    def resolves_voice(self, character: str, text: str, *, live: bool) -> bool:
        backend = self._app.speech_backend
        check = getattr(backend, "has_resolved_route_in_live_mode", None)
        if live and callable(check) and check(character, text) is True:
            return True
        source = getattr(backend, "will_use_source_audio", None)
        return callable(source) and source(character, text) is True

    def has_manual_voice_override(self, character: str) -> bool:
        if is_unattributed_speaker(character):
            return False
        return bool(is_narrator(character) and self._app.settings.force_live_narrator)

    def configure_backend(self) -> bool:
        app = self._app
        if app.speech_backend is None:
            return False
        target = ReadingCommandTarget(app)
        live_backend = (
            app.speech_backend.live_backend
            if isinstance(app.speech_backend, GeneratedAudioFallbackBackend)
            else app.speech_backend
        )
        app.speech_backend = live_backend
        generated_backend = self.create_backend(live_backend)
        # Discovery and the backend factory can synchronously replace the session.
        if (
            generated_backend is None
            or app.speech_backend is not live_backend
            or not target.current()
        ):
            return False
        app.speech_backend = generated_backend
        return True

    def create_backend(
        self, live_backend: SpeechBackend | None
    ) -> GeneratedAudioFallbackBackend | None:
        app = self._app
        if app.settings.read_screen_pages:
            app.prepared_audio.refresh()
            return None
        policy = app.settings.audio_source_policy
        live_name = (
            app.settings.speech_backend if live_backend is None else live_backend.name
        )
        app.prepared_audio.refresh(force=True, reuse_inventory=True)
        has_original = app.dialogue_matcher.has_original_speech
        if policy == "live-tts-only" and not has_original:
            logging.getLogger(__name__).info("Using live TTS only (%s)", live_name)
            return None
        if (
            not app.settings.story_index
            and not app.prepared_audio.active
            and not has_original
        ):
            app.status_handler(
                "Audio fallback disabled: configure a story index for stable line IDs"
            )
            return None
        library = None if policy == "live-tts-only" else app.prepared_audio.library
        if policy == "prefer-generated" and library is None and not has_original:
            app.status_handler(
                f"Generated audio unavailable; using live TTS ({live_name})"
            )
            return None
        generated_backend = app.generated_audio_backend_factory(
            live_backend,
            library,
            app.dialogue_matcher,
            volume=app.settings.output_volume_percent / 100,
            speed=app.settings.speech_rate_percent / 100,
            audio_source_policy=policy,
        )
        generated_backend.voice_override = self.has_manual_voice_override
        generated_backend.prepare_live_dialogue = self.prepare_live_dialogue
        generated_backend.source_audio_resolver = self.prepare_original
        generated_backend.progress_wait_status = app.status_handler
        logging.getLogger(__name__).info(
            "Audio routing configured: policy=%s, backend=%s", policy, live_name
        )
        return generated_backend

    def has_prepared_content(self, backend: GeneratedAudioFallbackBackend) -> bool:
        """Decide whether live startup can be deferred before the first observation."""
        app = self._app
        entries = backend.library.index.entries if backend.library is not None else ()
        if app.prepared_audio.active:
            # Automatic discovery can span the whole game. Do not scan or decode it.
            # Startup only schedules loading. Playback checks speed per line.
            if not app.settings.force_live_narrator:
                return bool(entries)
            return any(
                (line := app.dialogue_matcher.line_for_id(entry.line_id)) is not None
                and not self.has_manual_voice_override(line.speaker)
                for entry in entries
            )
        matcher = app.dialogue_matcher
        candidates = chain(
            matcher.store.iter_original_rows(),
            (
                line
                for entry in entries
                if (line := matcher.line_for_id(entry.line_id)) is not None
            ),
        )
        return any(
            backend.will_use_source_audio(line.speaker, line.text)
            or backend.reserve_generated_line_for_early_playback(line)
            for line in candidates
        )

    def prepare_original(self, line: ChapterDialogue) -> ChapterDialogue:
        app = self._app
        backend, settings, reader = app.speech_backend, app.settings, app.live_reader
        cancellation = (
            reader.stop_event
            if isinstance(reader, LiveDialogReader)
            else app.shutdown_requested
        )
        catalog = self.catalog_for(line)
        if catalog is not None:
            try:
                measured = app.reading_content.prepare_original(
                    catalog, line, cancellation, app.status_handler
                )
            except GameContentImportCancelled:
                raise
            except GameContentImportError:
                logging.getLogger(__name__).warning(
                    "Original speech timing unavailable; retaining game speech",
                    exc_info=True,
                )
                measured = line
            if (
                cancellation.is_set()
                or app.speech_backend is not backend
                or app.settings is not settings
                or app.live_reader is not reader
            ):
                raise GameContentImportCancelled(
                    "Reading source-audio analysis cancelled"
                )
            return measured
        return line

    def prepare_live_dialogue(
        self, backend: SpeechBackend, character: str, text: str, line_id: str | None
    ) -> PreparedPlayback:
        # Whole-line audio selection has already run. Keep one playback
        # and history entry while preparing each live voice independently.
        if _anecdote_speech.get() or (line_id or "").startswith(ANECDOTE_LINE_PREFIX):
            parts = anecdote_voice_parts(character, text)
            if parts:
                return prepare_voice_sequence(
                    tuple(
                        self._prepare_voice_part(
                            backend, role, part, line_id if role == character else None
                        )
                        for role, part in parts
                    )
                )
        return self._prepare_voice_part(backend, character, text, line_id)

    def _prepare_voice_part(
        self, backend: SpeechBackend, character: str, text: str, line_id: str | None
    ) -> PreparedPlayback:
        app = self._app
        snapshot = app.prepared_audio.snapshot
        if (
            backend.name == "pocket-tts"
            and line_id
            and snapshot is not None
            and not is_narrator(character)
        ):
            registry = getattr(backend, "registry", None)
            prepare_with_voice: (
                Callable[[str, str, CharacterVoice], PreparedPlayback] | None
            ) = getattr(backend, "prepare_playback_with_voice", None)
            role = normalize_character_name(character)
            if (
                callable(prepare_with_voice)
                and isinstance(registry, CharacterVoiceRegistry)
                and role not in app.narrator_fallback_speakers
                and role not in registry.assignments
                and role not in registry.voices
                and pocket_model.pocket_model_ready(app.settings.effective_tts_model)
            ):
                for catalog in snapshot.catalogs:
                    line = catalog.store.line_for_id(line_id)
                    if line is None or normalize_character_name(line.speaker) != role:
                        continue
                    references = catalog.live_voice_references
                    if references is None:
                        continue
                    reader = app.live_reader
                    voice = references.resolve(
                        line.speaker,
                        cancellation=_chunk_cancellation.get()
                        or (
                            reader.stop_event
                            if reader is not None
                            else app.shutdown_requested
                        ),
                    )
                    if voice is not None:
                        return replace(
                            prepare_with_voice(character, text, voice),
                            voice_label=f"{voice.source_character or voice.character}; voice ID: {voice.speaker}",
                        )
                    break
        if backend.name == "fish-s2-pro" and fish_supports_scene_instructions(
            getattr(backend, "model_name", None)
        ):
            instruction = self.fish_context_instruction(text, line_id)
            if instruction is not None:
                return cast(_ContextualSpeechBackend, backend).prepare_playback(
                    character, text, instruction=instruction
                )
        return backend.prepare_playback(character, text)

    def fish_context_instruction(self, text: str, line_id: str | None) -> str | None:
        app = self._app
        if line_id is None:
            return None
        with app.navigation.lock:
            store = app.dialogue_matcher.store
            line = store.line_for_id(line_id)
            if line is None or text not in {
                line.text,
                spoken_text_for_tts(line.text),
                fish_story_text(line.text),
            }:
                return None
            plan = app.navigation.plan
            if (
                plan is None
                and app.settings.live_sequence_plan
                and app.settings.story_index
            ):
                cached = self._fish_settings_context
                if (
                    cached is None
                    or cached[0] != app.settings
                    or cached[1] is not store
                ):
                    try:
                        loaded = app.live_sequence_plan_factory(
                            app.settings.live_sequence_plan, app.settings.story_index
                        )
                        plan = loaded if isinstance(loaded, LiveSequencePlan) else None
                    except OSError, ValueError, LiveSequencePlanError:
                        plan = None
                    self._fish_settings_context = app.settings, store, plan
                else:
                    plan = cached[2]
            if isinstance(plan, LiveSequencePlan):
                return self._fish_context_for_line(plan, store, line)
            snapshot = app.prepared_audio.snapshot
            if snapshot is None:
                return None
            sources = [
                source
                for source in snapshot.sources
                if source.context_plan is not None
                and (candidate := source.store.line_for_id(line_id)) is not None
                and (candidate.speaker, candidate.text, candidate.text_sha256)
                == (line.speaker, line.text, line.text_sha256)
            ]
            catalog = self.catalog_for(line)
            if catalog is not None:
                sources = [
                    source
                    for source in sources
                    if source.content_sha256 == catalog.revision.source_sha256
                ]
            if len({source.scope for source in sources}) != 1:
                return None
            contexts = {
                self._fish_context_for_line(source.context_plan, source.store, line)
                for source in sources
                if source.context_plan is not None
            }
            return next(iter(contexts)) if len(contexts) == 1 else None

    def _fish_context_for_line(
        self,
        plan: LiveSequencePlan,
        store: DialogueStore,
        line: ChapterDialogue,
    ) -> str | None:
        key = id(plan), id(store)
        contexts = self._fish_context_cache.get(key)
        if contexts is None:
            rows = []
            for event in plan.events.values():
                if not event.line_id or plan.event_for_line(event.line_id) != event:
                    continue
                candidate = store.line_for_id(event.line_id)
                if (
                    candidate is not None
                    and candidate.chapter == event.chapter
                    and candidate.text_sha256
                    == sha256(candidate.text.encode("utf-8")).hexdigest()
                ):
                    rows.append(candidate)
            contexts = fish_context_instructions(plan, rows)
            self._fish_context_cache[key] = contexts
        return contexts.get(line.line_id or "")

    def catalog_for(self, line: ChapterDialogue) -> ReadingCatalog | None:
        snapshot = self._app.prepared_audio.snapshot
        if snapshot is not None:
            for catalog in snapshot.catalogs:
                row = catalog.store.line_for_id(line.line_id or "")
                if row is not None and (
                    row.speaker,
                    row.text,
                    row.source_audio_id,
                    row.source_audio_status,
                ) == (
                    line.speaker,
                    line.text,
                    line.source_audio_id,
                    line.source_audio_status,
                ):
                    return catalog
        return None

    def request_original(self, line: ChapterDialogue) -> None:
        app = self._app
        reader = app.live_reader
        if not isinstance(reader, LiveDialogReader) or not reader.is_running:
            return
        if not any(
            row.has_original_speech and not row.has_full_source_audio
            for row in app.dialogue_matcher.chapter_rows(line.chapter)
        ):
            return
        catalog = self.catalog_for(line)
        if catalog is None:
            return
        try:
            app.reading_content.request_originals(
                catalog, line.chapter, reader.stop_event, app.status_handler
            )
        except GameContentImportCancelled:
            return
        except Exception as error:
            app.error_handler(error)

    def expected_route(
        self, event: LiveSequenceEvent | None, line: ChapterDialogue | None
    ) -> str:
        if event is None:
            return "Waiting for a canonical event"
        if event.kind == "silent":
            return "No speech (silent event)"
        if line is None:
            return "Unavailable canonical line"
        if line.has_original_speech:
            return "Original game audio"
        if self._app.settings.audio_source_policy == "live-tts-only":
            return (
                "No TTS for symbols" if is_symbol_only_text(line.text) else "Live TTS"
            )
        backend = self._app.speech_backend
        if isinstance(
            backend, GeneratedAudioFallbackBackend
        ) and backend.declares_generated_audio(line):
            return "Generated audio (manifest declaration)"
        return (
            "No TTS for symbols"
            if is_symbol_only_text(line.text)
            else "Live TTS fallback"
        )

    def reserve_prefix(self, line: ChapterDialogue) -> bool:
        backend = self._app.speech_backend
        if (
            not isinstance(backend, GeneratedAudioFallbackBackend)
            or backend.library is None
        ):
            return False
        try:
            return bool(backend.reserve_generated_line_for_early_playback(line))
        except Exception as error:
            self._app.error_handler(error)
            return False

    def prepare_successor(
        self,
        backend: SpeechBackend | GeneratedAudioFallbackBackend,
        line: ChapterDialogue,
        *,
        cancelled: Callable[[], bool],
    ) -> str:
        prepared: PreparedPlayback | None
        if isinstance(backend, GeneratedAudioFallbackBackend):
            if backend.reserve_generated_line_for_early_playback(line):
                return "reserved"
            if cancelled():
                return "stale"
            route = backend.prepare_route(line.speaker, line.text, line_id=line.line_id)
            if not isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
                return "unavailable"
            prepared = route.prepared
            materialize = live_materializer(backend)
        else:
            spoken_text, prepared = prepare_spoken_text(line.text, backend=backend)
            materialize = live_materializer(backend)
            if prepared is None:
                if materialize is None:
                    raise TypeError("Live backend cannot materialize prepared audio")
                prepared = self.prepare_live_dialogue(
                    backend, line.speaker, spoken_text, line.line_id
                )
        if cancelled():
            return "stale"
        audio = _materialize_live_audio(prepared, materialize, cancelled)
        if audio is None:
            return "unavailable"
        return "prepared" if audio.generation_completed else "stale"

    def materialize_route(self, route: object, cancelled: Callable[[], bool]) -> object:
        app = self._app
        if not app.navigation.audio_active():
            return route
        if isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
            prepared = route.prepared
        elif isinstance(route, PreparedPlayback):
            prepared = route
        else:
            return route
        audio = _materialize_live_audio(
            prepared, live_materializer(app.speech_backend), cancelled
        )
        if audio is None or isinstance(prepared.payload, SilentPlayback):
            return route
        if isinstance(route, (LiveFallbackRoute, LiveTTSRoute)):
            return replace(route, prepared=audio)
        return audio

    def needs_live_voice(self, character: str, text: str) -> bool:
        if not spoken_text_for_backend(text, self._app.speech_backend):
            return False
        check = getattr(
            self._app.speech_backend, "needs_live_voice_for_observation", None
        )
        return not (callable(check) and check(character, text) is False)

    def _prepare_dialogue_route(self, chunk: SpeechChunk) -> object:
        app = self._app
        prepare_route = getattr(app.speech_backend, "prepare_route", None)
        prepare_playback = getattr(app.speech_backend, "prepare_playback", None)
        if callable(prepare_route):
            prepared = (
                prepare_route(
                    chunk.character,
                    chunk.text,
                    line_id=chunk.line_id,
                    resolve_unidentified=not app.prepared_audio.active,
                    prepared_audio=chunk.prepared_audio,
                    first_observed_at=(
                        None if chunk.explicit_replay else chunk.first_observed_at
                    ),
                    complete_at_start=chunk.complete_at_start
                    and not chunk.explicit_replay,
                )
                if isinstance(app.speech_backend, GeneratedAudioFallbackBackend)
                else prepare_route(chunk.character, chunk.text)
            )
        elif callable(prepare_playback):
            spoken_text, prepared = prepare_spoken_text(
                chunk.text, backend=app.speech_backend
            )
            if prepared is None:
                prepared = self.prepare_live_dialogue(
                    cast(SpeechBackend, app.speech_backend),
                    chunk.character,
                    spoken_text,
                    chunk.line_id,
                )
        else:
            raise TypeError("Speech backend does not implement prepare_playback()")
        return prepared

    def _prepare_screen_page_route(
        self, chunk: SpeechChunk
    ) -> PreparedPlayback | LiveTTSRoute:
        backend = self._app.speech_backend
        live = (
            backend.live_backend
            if isinstance(backend, GeneratedAudioFallbackBackend)
            else backend
        )
        text = chunk.text
        if live is not None and live.name == "fish-s2-pro":
            # OCR page markup is prose, with no authored speech cues.
            text = fish_literal_text(text.replace("*", ""))
        prepared = prepare_silent_playback(text)
        if prepared is None:
            if live is None:
                raise TTSConfigurationError(
                    "Screen page reading requires a live TTS engine"
                )
            prepared = live.prepare_playback(chunk.character, text)
        if isinstance(backend, GeneratedAudioFallbackBackend):
            return LiveTTSRoute(prepared, screen_page_audio_trace(prepared))
        return prepared

    def prepare_chunk(self, chunk: SpeechChunk) -> object:
        app = self._app
        reader, backend = app.live_reader, app.speech_backend

        def cancelled() -> bool:
            return (
                app.shutdown_requested.is_set()
                or app.live_reader is not reader
                or app.speech_backend is not backend
                or (reader is not None and not reader.playback.is_allowed(chunk))
            )

        target = app.diagnostics.audio_target(chunk)
        prepared: object = None
        source = None
        # A one-shot can run after the live capture workers set their stop event.
        cancellation = (
            _ChunkCancellation(cancelled)
            if chunk.one_shot and reader is not None
            else None
        )
        cancellation_token = _chunk_cancellation.set(cancellation)
        anecdote_token = _anecdote_speech.set(chunk.anecdote)
        try:
            if chunk.screen_page:
                prepared = self._prepare_screen_page_route(chunk)
                if not cancelled():
                    source = app.audio_diagnostics.publish(
                        chunk, prepared, cancelled=cancelled
                    )
                return prepared
            prepared = self._prepare_dialogue_route(chunk)
            if cancelled():
                return prepared
            prepared = self.materialize_route(prepared, cancelled)
            if cancelled():
                return prepared
            if not self.has_resolved_voice(prepared):
                app._offer_unknown_speaker_mapping(chunk.character, chunk.text)
                if cancelled():
                    return prepared
            try:
                announcement, announced_speaker = app.speaker_announcements.prepare(
                    chunk, prepared
                )
                if isinstance(announcement, LiveTTSRoute):
                    materialized_announcement = self.materialize_route(
                        announcement, cancelled
                    )
                    if not isinstance(materialized_announcement, LiveTTSRoute):
                        raise TypeError("Speaker announcement route was not preserved")
                    announcement = materialized_announcement
            except Exception as error:
                announcement, announced_speaker = None, None
                if not cancelled():
                    app.speaker_announcements.report_error(error)
            if cancelled():
                return prepared
            source = app.audio_diagnostics.publish(chunk, prepared, cancelled=cancelled)
            if (
                isinstance(prepared, LiveTTSRoute)
                and prepared.trace.match_result == "no-match"
                and prepared.trace.line_id is None
                and chunk.line_id is None
                and not chunk.explicit_replay
                and reader is not None
                and not cancelled()
            ):
                reader.speech.corrections.allow_replacement(chunk)
            return (
                PreparedLiveChunkRoutes(
                    prepared,
                    speaker_announcement=announcement,
                    announced_speaker=announced_speaker,
                )
                if announcement is not None
                else prepared
            )
        finally:
            _anecdote_speech.reset(anecdote_token)
            _chunk_cancellation.reset(cancellation_token)
            if not cancelled():
                app.diagnostics.refresh(
                    diagnostic_route_metrics(prepared), source, target=target
                )

    @staticmethod
    def has_resolved_voice(route: object) -> bool:
        prepared = route.prepared if isinstance(route, LiveTTSRoute) else route
        if not isinstance(prepared, PreparedPlayback):
            return False
        if isinstance(prepared.payload, PreparedVoiceSequence):
            return any(
                ReadingAudioRouting.has_resolved_voice(part)
                for part in prepared.payload.parts
            )
        reference = getattr(prepared.payload, "voice_reference_id", None)
        return isinstance(reference, str) and not reference.startswith(
            "voice:narrator:"
        )

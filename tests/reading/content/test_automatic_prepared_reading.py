import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

from vntts_artifacts.generated_audio import text_sha256

from tests.audio.output_fixtures import FakeAudioOutput
from tests.story_fixtures import write_synthetic_game_pack
from vntts.audio.playback import PreparedPlayback
from vntts.content_revision import ContentRevision
from vntts.controller import AppController
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.dialogue_search import MemoryDialogueStore
from vntts.game_pack import apply_game_pack
from vntts.games.reverse1999.voices import LiveGameVoiceReferences
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.ocr.result import OCRResult
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import GeneratedAudioRoute, LiveTTSRoute
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.discovery import discover_prepared_audio
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.worker.factories import RetainedWorkerRuntime
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class AutomaticPreparedReadingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        pack, self.line_id, self.text, self.text_hash, _wav = write_synthetic_game_pack(
            self.root
        )
        self.snapshot = discover_prepared_audio(game_pack=pack)
        self.voices = Mock(spec=CurrentVoiceSnapshot)
        self.voices.matches.return_value = True
        self.capture = self.enterContext(
            patch(
                "vntts.reading.prepared_audio.CurrentVoiceSnapshot.capture",
                return_value=self.voices,
            )
        )
        self.audio_output = FakeAudioOutput()
        self.discovery = Mock(side_effect=lambda *args, **kwargs: self.snapshot)
        self.controller = AppController(
            AppSettings(
                capture_mode="window",
                game_window_title="Synthetic Game",
                speech_backend="pocket-tts",
                speaker_announcement_mode="off",
            ),
            voice_library=VoiceLibrary(self.root / "voice-library"),
            prepared_audio_discovery_factory=self.discovery,
            generated_audio_backend_factory=lambda *args, **options: (
                GeneratedAudioFallbackBackend(
                    *args, audio_output=self.audio_output, **options
                )
            ),
        )
        self.voices.settings = self.controller.settings
        self.live = Mock()
        self.live.name = "pocket-tts"
        self.live.capabilities = SpeechBackendCapabilities(False, False, True)
        self.live.prepare_playback.return_value = PreparedPlayback(
            object(), 0.0, 0.0, None, "live"
        )
        self.backend = self.controller.audio_routing.create_backend(self.live)
        self.controller.speech_backend = self.backend
        self.backend.set_live_mode_active(True)

    def resolve(self, text):
        resolution = self.controller.recognition.resolve_result(
            OCRResult("Ada", text, 95, "fixture", 1)
        )
        return resolution.ocr_result, resolution.line

    def test_matched_live_dialogue_reports_the_selected_game_voice_or_fallback(self):
        line_id = "reverse1999:303901:7"
        chunk = SpeechChunk(1, "Horropedia", "What happened?", line_id=line_id)
        line = ChapterDialogue(
            line_id, "303901", 7, chunk.character, chunk.text, text_sha256(chunk.text)
        )
        catalog = ReadingCatalog(
            "reverse1999",
            "Reverse: 1999",
            Mock(spec=ContentRevision),
            (line,),
            self.root,
        )
        game_voice = CharacterVoice(
            "Horropedia", "horropedia", reference=self.root / "intro.wav"
        )
        resolve = self.enterContext(
            patch.object(LiveGameVoiceReferences, "resolve", autospec=True)
        )
        cloning = self.enterContext(
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=True,
            )
        )
        registry = CharacterVoiceRegistry()
        runtime = RetainedWorkerRuntime("pocket-tts")
        self.addCleanup(runtime.shutdown)
        pocket = runtime(registry, defer_startup=True)
        self.controller.voice_router = pocket
        self.controller.dialogue_matcher = DialogueMatcher((line,))
        self.controller.prepared_audio.current = replace(
            self.controller.prepared_audio.current,
            snapshot=PreparedAudioSnapshot(catalogs=(catalog,)),
        )
        self.backend.playback_owner.live_backend = pocket
        self.backend.line_resolver = self.controller.dialogue_matcher
        self.backend.library = None
        for backend in (self.backend, pocket):
            with self.subTest(backend=type(backend).__name__):
                self.controller.speech_backend = backend
                resolve.return_value = game_voice
                self.controller.audio_routing.prepare_chunk(chunk)
                trace = self.controller.last_audio_route_trace.support_details()
                self.assertEqual(
                    trace["voice_reference_id"], "voice:horropedia:reference-1"
                )
                self.assertEqual(trace["line_id"], line_id)
                self.assertNotIn("horropedia", self.controller.pending_unknown_speakers)
                resolve.return_value = None
                self.controller.audio_routing.prepare_chunk(chunk)
                self.assertEqual(
                    self.controller.last_audio_route_trace.voice_reference_id,
                    "voice:narrator:built-in",
                )
                self.controller.pending_unknown_speakers.clear()
                resolve.reset_mock()
                registry.set_assignment("Horropedia", "default")
                self.controller.audio_routing.prepare_chunk(chunk)
                self.assertEqual(
                    self.controller.last_audio_route_trace.voice_reference_id,
                    "voice:narrator:built-in",
                )
                registry.set_assignment("Horropedia", "preset:anna")
                self.controller.audio_routing.prepare_chunk(chunk)
                self.assertEqual(
                    self.controller.last_audio_route_trace.voice_reference_id,
                    "voice:anna:built-in",
                )
                registry.assignments.clear()
                self.controller.audio_routing.prepare_chunk(
                    replace(chunk, line_id=None)
                )
                resolve.assert_not_called()
                cloning.return_value = False
                self.controller.audio_routing.prepare_chunk(chunk)
                self.assertEqual(
                    self.controller.last_audio_route_trace.voice_reference_id,
                    "voice:narrator:built-in",
                )
                resolve.assert_not_called()
                cloning.return_value = True

    def test_explicit_reload_readmits_sources_while_availability_refresh_reuses_them(
        self,
    ):
        inventory = self.controller.prepared_audio.current.inventory
        with patch.object(PreparedAudioSnapshot, "changed", return_value=True):
            self.controller.prepared_audio._checked_at = 0
            self.controller.prepared_audio.refresh()
        self.assertIs(self.discovery.call_args.kwargs["previous"], inventory)
        self.controller.prepared_audio.refresh(force=True)
        self.assertIsNone(self.discovery.call_args.kwargs["previous"])

    def test_original_speech_is_checked_once_but_each_voice_is_matched(self):
        source = self.snapshot.sources[0]
        library = PreparedAudioSnapshot((source, source)).library_for(self.voices)
        self.voices.matches.reset_mock()
        self.voices.matches.side_effect = [False, True]
        with patch.object(
            library, "_has_original_speech", wraps=library._has_original_speech
        ) as check:
            self.assertTrue(library.has_entry(self.line_id, self.text_hash))
            check.assert_called_once()
            self.assertEqual(self.voices.matches.call_count, 2)

    def test_setup_checks_only_the_recordings_needed_for_startup_and_playback(self):
        source = self.snapshot.sources[0]
        entry = source.library.index.entries[0]
        line = source.store.line_for_id(self.line_id)
        ids = ("incompatible", "ready", "later")
        lines = [replace(line, line_id=key) for key in ids]
        store = MemoryDialogueStore(lines)
        lookups = self.enterContext(
            patch.object(store, "line_for_id", wraps=store.line_for_id)
        )
        self.voices.matches.reset_mock()
        self.voices.matches.side_effect = lambda take, **_: (
            take.line_id != "incompatible"
        )
        self.replace_archive_recordings(
            *(replace(entry, line_id=key) for key in ids),
            store=store,
        )
        self.voices.matches.assert_not_called()
        lookups.assert_not_called()
        self.controller.settings = self.controller.settings.updated(
            speaker_announcement_mode="narrator-fallback-roles"
        )
        self.assertTrue(
            self.controller.audio_routing.has_prepared_content(self.backend)
        )
        self.assertFalse(
            self.controller.speaker_announcements.needs_live_engine(self.backend)
        )
        self.assertEqual(
            [call.args[0].line_id for call in self.voices.matches.call_args_list],
            ["incompatible", "ready"],
        )
        self.assertEqual(
            [call.args[0] for call in lookups.call_args_list], ["incompatible", "ready"]
        )
        self.voices.matches.reset_mock()
        self.assertTrue(self.backend.declares_generated_audio(lines[2]))
        self.voices.matches.assert_called_once()
        self.assertEqual(self.voices.matches.call_args.args[0].line_id, "later")

    def test_backend_reconfiguration_reuses_inventory_and_unchanged_routes(self):
        inventory = self.controller.prepared_audio.current.inventory
        library = self.controller.prepared_audio.library
        matcher = self.controller.dialogue_matcher
        self.controller.dialogue_matcher = DialogueMatcher()
        with patch.object(
            PreparedAudioSnapshot,
            "library_for",
            side_effect=AssertionError("unchanged routes rebuilt"),
        ):
            backend = self.controller.audio_routing.create_backend(self.live)
        self.assertIs(self.discovery.call_args.kwargs["previous"], inventory)
        self.assertIs(backend.library, library)
        self.assertIs(backend.line_resolver, matcher)

    def test_backend_reconfiguration_rebuilds_routes_after_voice_change(self):
        old_library = self.controller.prepared_audio.library
        voices = Mock(spec=CurrentVoiceSnapshot)
        voices.matches.return_value = True
        voices.settings = self.controller.settings
        voices.library = Mock()
        self.capture.return_value = voices
        backend = self.controller.audio_routing.create_backend(self.live)
        self.assertIsNot(backend.library, old_library)
        self.assertIs(self.controller.prepared_audio.current.voices, voices)

    def test_named_complete_line_keeps_prepared_route_despite_other_speaker_continuation(
        self,
    ):
        source = self.snapshot.sources[0]
        continuation = self.text[:-1] + " And we should leave now."
        other = ChapterDialogue(
            "other-speaker",
            "other-chapter",
            1,
            "Bea",
            continuation,
            text_sha256(continuation),
        )
        self.snapshot = PreparedAudioSnapshot(
            (
                replace(
                    source,
                    store=MemoryDialogueStore((*source.store.iter_rows(), other)),
                ),
            )
        )
        self.controller.prepared_audio.refresh(force=True)
        for previous_line in (None, other.line_id):
            with self.subTest(previous_line=previous_line):
                matcher = self.controller.dialogue_matcher
                matcher.current_match = None
                if previous_line:
                    matcher.select_line_id(previous_line)
                admitted, line = self.resolve(self.text)
                self.assertEqual(line.line_id, self.line_id)
                route = self.controller.audio_routing.prepare_chunk(
                    SpeechChunk(
                        1,
                        admitted.character,
                        admitted.text,
                        line_id=line.line_id,
                    )
                )
                self.assertIsInstance(route, GeneratedAudioRoute)
                self.assertEqual(route.trace.line_id, self.line_id)
                self.live.prepare_playback.assert_not_called()

    def test_ambiguous_phrase_stays_live_after_next_phrase_identifies_story(self):
        source = self.snapshot.sources[0]
        duplicate = "We should leave this place."
        rows = (
            *source.store.iter_rows(),
            ChapterDialogue(
                "ambiguous-a", "chapter-1", 1, "Ada", duplicate, text_sha256(duplicate)
            ),
            ChapterDialogue(
                "ambiguous-b", "chapter-2", 1, "Ada", duplicate, text_sha256(duplicate)
            ),
        )
        self.snapshot = PreparedAudioSnapshot(
            (replace(source, store=MemoryDialogueStore(rows)),)
        )
        self.controller.prepared_audio.refresh(force=True)
        admitted, line = self.resolve(duplicate)
        self.assertIsNone(line)
        queued = self.controller.navigation.playback.accept_chunk(
            SpeechChunk(1, admitted.character, admitted.text)
        )
        self.assertIsNotNone(queued)
        _, identified = self.resolve(self.text)
        self.assertEqual(identified.line_id, self.line_id)
        first = self.controller.audio_routing.prepare_chunk(queued)
        self.assertIsInstance(first, LiveTTSRoute)
        self.assertEqual(first.trace.match_result, "unresolved-at-admission")
        following = self.controller.audio_routing.prepare_chunk(
            SpeechChunk(
                2, identified.speaker, identified.text, line_id=identified.line_id
            )
        )
        self.assertIsInstance(following, GeneratedAudioRoute)
        self.live.prepare_playback.assert_called_once_with("Ada", duplicate)

    def ambiguous_ready_story(self):
        source = self.snapshot.sources[0]
        recorded = replace(
            source.store.line_for_id(self.line_id), chapter="other-chapter"
        )
        visible = replace(recorded, line_id="visible", chapter="correct-chapter")
        next_text = "The next unique line identifies the correct chapter."
        successor = replace(
            visible,
            line_id="successor",
            sequence=2,
            text=next_text,
            text_sha256=text_sha256(next_text),
        )
        self.snapshot = PreparedAudioSnapshot(
            (
                replace(
                    source,
                    store=MemoryDialogueStore((recorded, visible, successor)),
                ),
            )
        )
        self.controller.prepared_audio.refresh(force=True)
        return recorded, successor

    def test_ambiguous_ready_audio_does_not_claim_its_recording_chapter(self):
        recorded, successor = self.ambiguous_ready_story()
        admitted, line = self.resolve(self.text)
        self.assertIsNone(line)
        queued = self.controller.navigation.playback.accept_chunk(
            SpeechChunk(1, admitted.character, admitted.text)
        )
        self.assertIsNotNone(queued)
        self.assertIsNone(queued.line_id)
        self.assertIsNotNone(queued.prepared_audio)
        self.assertEqual(queued.prepared_audio.line_id, recorded.line_id)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)

        route = self.controller.audio_routing.prepare_chunk(queued)

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertIsNone(route.trace.line_id)
        self.assertEqual(route.trace.audio_line_id, recorded.line_id)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)
        self.live.prepare_playback.assert_not_called()
        _, identified = self.resolve(successor.text)
        self.assertEqual(identified.line_id, successor.line_id)
        self.assertEqual(
            self.controller.dialogue_matcher.current_match.chapter,
            successor.chapter,
        )

    def test_admitted_equivalent_audio_survives_identification_and_discovery_refresh(
        self,
    ):
        recorded, successor = self.ambiguous_ready_story()
        admitted, line = self.resolve(self.text)
        self.assertIsNone(line)
        queued = self.controller.navigation.playback.accept_chunk(
            SpeechChunk(1, admitted.character, admitted.text)
        )
        self.assertIsNotNone(queued)
        reserved = queued.prepared_audio
        self.assertIsNotNone(reserved)
        _, identified = self.resolve(successor.text)
        self.assertEqual(identified.line_id, successor.line_id)
        self.snapshot = PreparedAudioSnapshot()
        self.controller.prepared_audio.refresh(force=True)

        route = self.controller.audio_routing.prepare_chunk(queued)

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertIs(queued.prepared_audio, reserved)
        self.assertEqual(route.prepared.line_id, reserved.line_id)
        self.assertEqual(route.prepared.audio_path, reserved.entry.audio)
        self.assertEqual(route.prepared.audio_sha256, reserved.entry.audio_sha256)
        loaded, _state = reserved.load()
        self.assertIsNotNone(loaded)
        self.assertEqual(route.prepared.samples.tobytes(), loaded.samples.tobytes())
        self.assertIsNone(queued.line_id)
        self.assertIsNone(route.trace.line_id)
        self.assertEqual(route.trace.audio_line_id, recorded.line_id)
        self.live.prepare_playback.assert_not_called()

    def test_ambiguous_voice_rejected_at_admission_stays_live_after_audio_becomes_ready(
        self,
    ):
        self.ambiguous_ready_story()
        self.voices.matches.return_value = False
        self.controller.prepared_audio.refresh(force=True)
        admitted, line = self.resolve(self.text)
        self.assertIsNone(line)
        queued = self.controller.navigation.playback.accept_chunk(
            SpeechChunk(1, admitted.character, admitted.text)
        )
        self.assertIsNotNone(queued)
        self.assertIsNone(queued.prepared_audio)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)
        self.voices.matches.return_value = True
        self.controller.prepared_audio.refresh(force=True)

        route = self.controller.audio_routing.prepare_chunk(queued)

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertIsNone(route.trace.line_id)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)
        self.live.prepare_playback.assert_called_once_with("Ada", self.text)

    def test_equivalent_audio_requires_the_same_speaker_and_complete_text(self):
        self.ambiguous_ready_story()
        for character, text in (("Bea", self.text), ("Ada", "Keep this exact line")):
            with self.subTest(character=character, text=text):
                self.live.prepare_playback.reset_mock()
                queued = self.controller.navigation.playback.accept_chunk(
                    SpeechChunk(1, character, text)
                )
                self.assertIsNotNone(queued)
                self.assertIsNone(queued.prepared_audio)

                route = self.controller.audio_routing.prepare_chunk(queued)

                self.assertIsInstance(route, LiveTTSRoute)
                self.assertIsNone(route.trace.line_id)
                self.assertIsNone(self.controller.dialogue_matcher.current_match)
                self.live.prepare_playback.assert_called_once_with(character, text)

    def replace_archive_recordings(self, *recordings, store=None):
        source = self.snapshot.sources[0]
        library = GeneratedAudioLibrary(
            replace(source.library.index, records=recordings), follow_updates=False
        )
        self.snapshot = replace(
            self.snapshot,
            sources=(replace(source, library=library, store=store or source.store),),
        )
        self.controller.prepared_audio.refresh(force=True)

    def test_known_duplicate_prefers_its_own_take_when_it_becomes_available(self):
        recorded, _successor = self.ambiguous_ready_story()
        chunk = SpeechChunk(1, recorded.speaker, recorded.text, line_id="visible")
        admitted = self.controller.navigation.playback.accept_chunk(chunk)
        self.assertEqual(admitted.prepared_audio.line_id, recorded.line_id)

        recording = self.snapshot.sources[0].library.index.entries[0]
        own_take = replace(
            recording,
            line_id=chunk.line_id,
            document={**recording.document, "line_id": chunk.line_id},
        )
        self.replace_archive_recordings(recording, own_take)
        route = self.controller.audio_routing.prepare_chunk(admitted)
        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.trace.line_id, chunk.line_id)
        self.assertEqual(route.trace.audio_line_id, chunk.line_id)
        self.live.prepare_playback.assert_not_called()

    def test_duplicate_requires_compatible_fish_instruction(self):
        recorded, _successor = self.ambiguous_ready_story()
        recording = self.snapshot.sources[0].library.index.entries[0]
        instruction = "Read this as a reply to the previous line."
        producer_fields = {
            "provider": "fish-s2-pro",
            "prompt_sha256": sha256(instruction.encode()).hexdigest(),
            "prompt_applied": True,
        }
        self.replace_archive_recordings(
            replace(
                recording,
                **producer_fields,
                document={**recording.document, **producer_fields},
            )
        )
        routing = self.controller.audio_routing
        for line_id in ("visible", None):
            chunk = SpeechChunk(1, recorded.speaker, recorded.text, line_id=line_id)
            for context, route_type in (
                (instruction, GeneratedAudioRoute),
                ("Read this as a new question.", LiveTTSRoute),
                (None, LiveTTSRoute),
            ):
                with self.subTest(line_id=line_id, context=context):
                    with patch.object(
                        routing.fish_context,
                        "instruction",
                        side_effect=lambda _text, line_id: (
                            instruction if line_id == recorded.line_id else context
                        ),
                    ):
                        admitted = self.controller.navigation.playback.accept_chunk(
                            chunk
                        )
                        route = routing.prepare_chunk(admitted)
                    self.assertIsInstance(route, route_type)
                    self.assertEqual(route.trace.line_id, line_id)
                    self.assertEqual(
                        route.trace.audio_line_id,
                        recorded.line_id if route_type is GeneratedAudioRoute else None,
                    )
                    self.assertIsNone(self.controller.dialogue_matcher.current_match)

    def test_duplicate_requires_compatible_voice_assignments(self):
        recorded, _successor = self.ambiguous_ready_story()
        source = self.snapshot.sources[0]
        self.voices.matches.side_effect = lambda entry, *, role, **kwargs: role == "Ada"
        self.replace_archive_recordings(
            source.library.index.entries[0],
            store=MemoryDialogueStore(
                source.store.iter_rows(), voice_roles={"visible": "Ada in disguise"}
            ),
        )
        for line_id in ("visible", None):
            with self.subTest(line_id=line_id):
                chunk = SpeechChunk(1, recorded.speaker, recorded.text, line_id=line_id)
                admitted = self.controller.navigation.playback.accept_chunk(chunk)
                self.assertIsNone(admitted.prepared_audio)
                route = self.controller.audio_routing.prepare_chunk(admitted)
                self.assertIsInstance(route, LiveTTSRoute)

    def test_known_anecdote_does_not_borrow_a_single_voice_take(self):
        recorded, _successor = self.ambiguous_ready_story()
        text = 'Ada turned away. "I am leaving."'
        checksum = text_sha256(text)
        source = self.snapshot.sources[0]
        recording = source.library.index.entries[0]
        recorded = replace(recorded, text=text, text_sha256=checksum)
        target = replace(recorded, line_id="visible", chapter="other-scene")
        self.replace_archive_recordings(
            replace(
                recording,
                text_sha256=checksum,
                document={**recording.document, "text_sha256": checksum},
            ),
            store=MemoryDialogueStore((recorded, target)),
        )
        chunk = SpeechChunk(
            1, target.speaker, text, line_id=target.line_id, anecdote=True
        )

        admitted = self.controller.navigation.playback.accept_chunk(chunk)
        self.assertIsNone(admitted.prepared_audio)
        route = self.controller.audio_routing.prepare_chunk(admitted)
        self.assertIsInstance(route, LiveTTSRoute)

    def test_sequence_uses_pack_originals_even_with_live_tts_only(self):
        for generated in (True, False):
            with self.subTest(generated=generated):
                pack, line_id, *_ = write_synthetic_game_pack(
                    self.root / str(generated),
                    include_generated=generated,
                    include_sequence=True,
                    pack_game_id="reverse1999",
                    main_story_original=True,
                )
                settings = apply_game_pack(
                    AppSettings(audio_source_policy="live-tts-only"), pack
                ).updated(live_sequence_mode="audio-auto")
                self.snapshot = discover_prepared_audio(
                    game_pack=pack, story_index=settings.story_index
                )
                self.controller.settings = settings
                self.controller.dialogue_matcher = DialogueMatcher.load_optional(
                    settings.story_index
                )
                self.assertTrue(self.controller.navigation.load_plan())
                self.assertIsNotNone(
                    self.controller.audio_routing.create_backend(self.live)
                )
                with self.controller.navigation.lock:
                    line = self.controller.navigation.canonical_line_locked("event-7")
                self.assertEqual(line.line_id, line_id)
                self.assertTrue(line.has_original_speech)
                self.snapshot = PreparedAudioSnapshot()
                self.controller.prepared_audio.refresh(force=True)
                with self.controller.navigation.lock:
                    self.assertIsNone(
                        self.controller.navigation.canonical_line_locked("event-7")
                    )

    def test_anonymous_story_position_belongs_to_one_file_and_revision(self):
        first = self.root / "story-index.jsonl"
        other_pack, *_ = write_synthetic_game_pack(
            self.root / "other", include_generated=False
        )
        other = other_pack.with_name(first.name)

        def refresh(path):
            self.controller.settings = self.controller.settings.updated(
                story_index=str(path)
            )
            self.snapshot = discover_prepared_audio(story_index=path)
            self.controller.prepared_audio.refresh(force=True)
            return self.controller.dialogue_matcher

        first_reader = refresh(first)
        self.assertIsNotNone(first_reader.select_line_id(self.line_id))
        self.assertIsNotNone(refresh(first).current_match)
        second_reader = refresh(other)
        self.assertIsNone(second_reader.current_match)
        self.assertIsNotNone(second_reader.select_line_id(self.line_id))
        other.write_bytes(other.read_bytes().replace(b'"Ada"', b'"Bea"'))
        revised = refresh(other)
        self.assertIsNotNone(revised.line_for_id(self.line_id))
        self.assertIsNone(revised.current_match)

    def test_reordered_story_resolves_a_repeated_phrase_near_the_confirmed_line(self):
        source = self.snapshot.sources[0]
        anchor = source.store.line_for_id(self.line_id)
        phrase = "Just one more minute."
        repeated = replace(
            anchor, line_id="next", text=phrase, text_sha256=text_sha256(phrase)
        )
        for field in ("sequence", "story_order"):
            with self.subTest(field=field):
                matcher = self.controller.dialogue_matcher
                matcher.select_line_id(self.line_id)
                moved = replace(anchor, **{field: 70})
                earlier = replace(repeated, line_id="earlier", **{field: 2})
                successor = replace(repeated, **{field: 71})
                self.snapshot = PreparedAudioSnapshot(
                    (
                        replace(
                            source,
                            store=MemoryDialogueStore((earlier, moved, successor)),
                        ),
                    )
                )
                self.controller.prepared_audio.refresh(force=True)
                refreshed = self.controller.dialogue_matcher
                self.assertEqual(refreshed.current_match.anchor, moved)
                self.assertEqual(
                    refreshed.resolve_exact(anchor.speaker, phrase), successor
                )
                self.snapshot = PreparedAudioSnapshot((source,))
                self.controller.prepared_audio.refresh(force=True)

    def test_refresh_drops_a_missing_or_repurposed_anchor_in_the_same_game(self):
        source = self.snapshot.sources[0]
        anchor = source.store.line_for_id(self.line_id)
        other = replace(anchor, line_id="other", sequence=anchor.sequence + 1)
        replacement_text = "A different scene."
        for row in (
            None,
            replace(anchor, chapter="other-scene"),
            replace(anchor, speaker="Bea"),
            replace(
                anchor, text=replacement_text, text_sha256=text_sha256(replacement_text)
            ),
        ):
            with self.subTest(row=row):
                self.controller.dialogue_matcher.select_line_id(self.line_id)
                store = MemoryDialogueStore((other,) if row is None else (other, row))
                self.snapshot = PreparedAudioSnapshot((replace(source, store=store),))
                self.controller.prepared_audio.refresh(force=True)
                self.assertIsNone(self.controller.dialogue_matcher.current_match)
                self.snapshot = PreparedAudioSnapshot((source,))
                self.controller.prepared_audio.refresh(force=True)

    def test_archive_cannot_reinstate_a_position_removed_from_the_catalog(self):
        source = self.snapshot.sources[0]
        anchor = source.store.line_for_id(self.line_id)
        other = replace(anchor, line_id="remaining", sequence=anchor.sequence + 1)
        catalog = ReadingCatalog(
            source.game_id,
            source.game_name,
            Mock(spec=ContentRevision, source_path=self.root / "current.jsonl"),
            (anchor, other),
        )
        archived = replace(
            catalog,
            revision=Mock(spec=ContentRevision, source_path=source.story_index),
            dialogue=(anchor,),
        )
        for older in ((), (archived,)):
            with self.subTest(extra_catalog=bool(older)):
                self.snapshot = PreparedAudioSnapshot(
                    (source,), catalogs=(*older, catalog)
                )
                self.controller.prepared_audio.refresh(force=True)
                self.controller.dialogue_matcher.select_line_id(self.line_id)
                self.snapshot = replace(
                    self.snapshot,
                    catalogs=(*older, replace(catalog, dialogue=(other,))),
                )
                self.controller.prepared_audio.refresh(force=True)
                matcher = self.controller.dialogue_matcher
                self.assertIsNotNone(matcher.line_for_id(self.line_id))
                self.assertIsNone(matcher.current_match)
                self.assertIsNone(matcher.resolve_exact(anchor.speaker, anchor.text))

    def test_navigation_during_refresh_rebinds_only_the_latest_selection(self):
        source = self.snapshot.sources[0]
        first = source.store.line_for_id(self.line_id)
        second = replace(first, line_id="second", sequence=2)
        initial = MemoryDialogueStore((first, second))
        self.snapshot = PreparedAudioSnapshot((replace(source, store=initial),))
        self.controller.prepared_audio.refresh(force=True)
        previous = self.controller.dialogue_matcher
        previous.select_line_id(self.line_id)
        moved = replace(second, sequence=30)
        updated = MemoryDialogueStore((first, moved))
        self.snapshot = PreparedAudioSnapshot((replace(source, store=updated),))
        lookup = updated.line_for_id
        queried = []

        def advance():
            lock = self.controller.navigation.lock
            self.assertTrue(lock.acquire(blocking=False))
            try:
                previous.select_line_id(second.line_id)
            finally:
                lock.release()

        def advance_during_lookup(line_id):
            queried.append(line_id)
            if line_id == self.line_id:
                pool.submit(advance).result()
            return lookup(line_id)

        self.discovery.reset_mock()
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            patch.object(updated, "line_for_id", side_effect=advance_during_lookup),
        ):
            self.controller.prepared_audio.refresh(force=True)
        self.discovery.assert_called_once()
        self.assertEqual(queried, [self.line_id, second.line_id])
        self.assertEqual(self.controller.dialogue_matcher.current_match.anchor, moved)

    def test_metadata_refresh_keeps_capture_backend_and_accepted_identity(self):
        _, line = self.resolve(self.text)
        reader = self.controller.live_reader
        self.controller.prepared_audio.refresh(force=True)
        self.assertIs(self.controller.speech_backend, self.backend)
        self.assertIs(self.controller.live_reader, reader)
        self.assertEqual(
            self.controller.dialogue_matcher.current_match.chapter, line.chapter
        )
        self.assertIsInstance(
            self.controller.audio_routing.prepare_chunk(
                SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
            ),
            GeneratedAudioRoute,
        )

    def test_profile_change_isolates_recognition_on_the_same_story(self):
        self.resolve(self.text)
        previous = self.controller.dialogue_matcher
        previous.last_resolution_diagnostics = {"match_result": "previous"}
        self.controller.settings = self.controller.settings.updated(
            active_profile_id="other"
        )
        self.controller.voice_assignments = Mock()
        self.capture.return_value = Mock(
            spec=CurrentVoiceSnapshot, settings=self.controller.settings, library=Mock()
        )
        self.controller.prepared_audio.refresh()
        current = self.controller.dialogue_matcher
        self.assertIs(current.store, previous.store)
        self.assertIs(self.backend.line_resolver, current)
        self.assertIsNone(current.current_match)
        self.assertEqual(current.last_resolution_diagnostics, {})
        self.assertIsNotNone(previous.current_match)

    def test_changed_current_voice_excludes_old_audio_without_archive_rescan(self):
        _, line = self.resolve(self.text)
        changed = Mock(spec=CurrentVoiceSnapshot)
        changed.library = Mock()
        changed.settings = self.controller.settings
        changed.matches.return_value = False
        self.capture.return_value = changed
        self.controller.voice_assignments = Mock()
        self.controller.prepared_audio.refresh()
        self.discovery.assert_called_once()
        self.controller.voice_assignments.refresh_current_voices.assert_called_once_with(
            changed.library,
            projection=self.controller.voice_assignments.project_current_voices.return_value,
        )
        route = self.controller.audio_routing.prepare_chunk(
            SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        )
        self.assertIsInstance(route, LiveTTSRoute)
        self.assertIsNone(
            self.backend.generated_reservations.get((self.line_id, self.text_hash))
        )

    def test_older_refresh_cannot_replace_newer_recordings_for_the_same_story(self):
        session = self.controller.prepared_audio
        matcher = self.controller.dialogue_matcher
        newer = replace(self.snapshot)
        voices = Mock(
            spec=CurrentVoiceSnapshot, settings=self.controller.settings, library=Mock()
        )
        self.controller.voice_assignments = Mock()
        self.capture.side_effect = (self.voices, voices)
        self.discovery.side_effect = (self.snapshot, newer)
        build = PreparedAudioSnapshot.library_for
        key = self.line_id, self.text_hash
        reserved = object()

        def finish_newer_first(snapshot, selected_voices):
            if selected_voices is self.voices:
                session.refresh(force=True)
                self.backend.generated_reservations.put(key, reserved)
            return build(snapshot, selected_voices)

        with (
            patch.object(PreparedAudioSnapshot, "library_for", finish_newer_first),
            patch.object(self.controller.reading_content, "retain_catalogs") as retain,
        ):
            session.refresh(force=True)

        self.assertIs(session.current.inventory, newer)
        self.assertIs(session.current.voices, voices)
        self.assertIs(self.backend.line_resolver, matcher)
        self.assertIs(self.backend.library, session.library)
        self.assertIs(self.backend.generated_reservations.get(key), reserved)
        retain.assert_called_once_with(newer.catalogs)

    def test_voice_capture_cannot_publish_into_a_replaced_reader_or_backend(self):
        session = self.controller.prepared_audio
        before = session.current
        for field in ("live_reader", "speech_backend"):
            with self.subTest(field=field), patch.object(self.controller, field):

                def replace_owner(*_args):
                    setattr(self.controller, field, Mock())
                    return self.voices

                self.capture.side_effect = replace_owner
                session.refresh(force=True)
                self.assertIs(session.current, before)

    def test_stop_or_profile_switch_rejects_late_discovery(self):
        before = self.controller.prepared_audio.snapshot
        for action in (
            lambda: self.controller.shutdown_requested.set(),
            lambda: setattr(
                self.controller,
                "settings",
                self.controller.settings.updated(game_window_title="Other Game"),
            ),
        ):
            with self.subTest(action=action):
                self.controller.shutdown_requested.clear()
                self.discovery.side_effect = lambda *args, **kwargs: (
                    action() or self.snapshot
                )
                self.controller.prepared_audio.refresh(force=True)
                self.assertIs(self.controller.prepared_audio.snapshot, before)

    def test_stop_does_not_wait_for_archive_route_construction(self):
        entered, release = Event(), Event()
        before = self.controller.prepared_audio.snapshot
        original = PreparedAudioSnapshot.library_for

        def build(snapshot, voices):
            entered.set()
            release.wait(2)
            return original(snapshot, voices)

        with patch.object(PreparedAudioSnapshot, "library_for", build):
            worker = Thread(
                target=lambda: self.controller.prepared_audio.refresh(force=True)
            )
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                self.assertTrue(self.controller.navigation.lock.acquire(timeout=0.2))
                try:
                    self.controller.shutdown_requested.set()
                finally:
                    self.controller.navigation.lock.release()
            finally:
                release.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIs(self.controller.prepared_audio.snapshot, before)

    def test_game_change_clears_previous_chapter_and_unbinding_clears_routes(self):
        self.resolve(self.text)
        self.assertIsNotNone(self.controller.dialogue_matcher.current_match)
        self.snapshot = PreparedAudioSnapshot(
            (
                replace(
                    self.snapshot.sources[0], game_id="other", game_name="Other Game"
                ),
            )
        )
        self.controller.settings = self.controller.settings.updated(
            game_window_title="Other Game"
        )
        self.controller.prepared_audio.refresh(force=True)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)
        self.controller.settings = self.controller.settings.updated(
            game_window_title=None
        )
        self.controller.prepared_audio.refresh(force=True)
        self.assertIsNone(self.controller.prepared_audio.snapshot)
        self.assertIsNone(self.backend.library)
        self.assertFalse(self.controller.dialogue_matcher.dialogue)

    def test_waiting_for_audio_preflight_leaves_stop_lock_available(self):
        entered, release = Event(), Event()
        before = self.controller.prepared_audio.snapshot

        class HeldPreflight:
            def __enter__(self):
                entered.set()
                release.wait(2)

            def __exit__(self, *args):
                return False

        with patch.object(self.backend, "generated_preflight_lock", HeldPreflight()):
            worker = Thread(
                target=lambda: self.controller.prepared_audio.refresh(force=True)
            )
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                self.assertTrue(self.controller.navigation.lock.acquire(timeout=0.2))
                try:
                    self.controller.shutdown_requested.set()
                finally:
                    self.controller.navigation.lock.release()
            finally:
                release.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIs(self.controller.prepared_audio.snapshot, before)

    def test_unbinding_drains_preflight_before_clearing_reservations(self):
        self.controller.settings = self.controller.settings.updated(
            game_window_title=None
        )
        entered = Event()
        preflight = self.backend.generated_preflight_lock
        key = self.line_id, self.text_hash

        class ObservedPreflight:
            def __enter__(self):
                entered.set()
                preflight.acquire()

            def __exit__(self, *_args):
                preflight.release()

        with patch.object(
            self.backend, "generated_preflight_lock", ObservedPreflight()
        ):
            with preflight:
                worker = Thread(
                    target=self.controller.prepared_audio.refresh,
                    kwargs={"force": True},
                )
                worker.start()
                self.assertTrue(entered.wait(1))
                self.assertTrue(self.controller.navigation.lock.acquire(timeout=0.2))
                self.controller.navigation.lock.release()
                self.backend.generated_reservations.put(key, object())
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(self.backend.generated_reservations.get(key))
        self.assertIsNone(self.backend.library)
        self.assertIs(self.backend.line_resolver, self.controller.dialogue_matcher)
        self.assertFalse(self.controller.prepared_audio.active)

    def test_incomplete_text_probe_uses_refreshed_catalog(self):
        probe = self.controller.runtime_settings.live_configuration()[
            "tracker_options"
        ]["incomplete_dialogue_probe"]
        old_text = "We should leave this place before the storm returns."
        short_text = "We should leave this place."
        old = ChapterDialogue(
            "old", "old-chapter", 1, "Ada", old_text, text_sha256(old_text)
        )
        new = replace(
            old,
            line_id="new",
            chapter="new-chapter",
            text=short_text,
            text_sha256=text_sha256(short_text),
        )
        self.controller.dialogue_matcher = DialogueMatcher((old,))
        self.assertTrue(probe("Ada", short_text))
        self.snapshot = PreparedAudioSnapshot(
            (replace(self.snapshot.sources[0], store=MemoryDialogueStore((new,))),)
        )
        self.controller.prepared_audio.refresh(force=True)
        self.assertFalse(probe("Ada", short_text))

    def test_missing_archive_uses_live_and_later_preparation_can_join_same_backend(
        self,
    ):
        self.snapshot = PreparedAudioSnapshot()
        self.controller.prepared_audio.refresh(force=True)
        self.assertIsInstance(
            self.controller.audio_routing.prepare_chunk(
                SpeechChunk(1, "Ada", self.text)
            ),
            LiveTTSRoute,
        )
        pack = self.root / "game-pack.json"
        self.snapshot = discover_prepared_audio(game_pack=pack)
        self.controller.prepared_audio.refresh(force=True)
        self.assertIs(self.controller.speech_backend, self.backend)
        _, line = self.resolve(self.text)
        self.assertIsNotNone(line)


if __name__ == "__main__":
    unittest.main()

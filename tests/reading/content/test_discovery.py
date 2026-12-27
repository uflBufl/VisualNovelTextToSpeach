import gc
import json
import shutil
import unittest
import weakref
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    write_generated_audio_manifest,
)
from vntts_artifacts.hashing import text_sha256

from tests.audio.output_fixtures import FakeAudioOutput
from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.reading.content.fixtures import store_with_pack_copies
from tests.story_fixtures import write_synthetic_game_pack
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring.bulk_generation import run_bulk_generation
from vntts.content_revision import ContentRevision, source_signature
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.dialogue_search import MemoryDialogueStore
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.game_pack import apply_game_pack
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.path_safety import read_regular_bytes
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    GeneratedAudioRoute,
    LiveTTSRoute,
)
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.discovery import discover_prepared_audio
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.content.story_index import inspect_story_index, open_reading_catalog
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.cursor import load_live_sequence_snapshot
from vntts.selected_story_snapshot import create_selected_story_snapshot
from vntts.settings import AppSettings
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.voice_library import VoiceLibrary


class PreparedAudioDiscoveryTests(unittest.TestCase):
    def test_cold_discovery_shares_plain_dialogue_and_plans_but_retains_source_paths(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                root / "assets", include_sequence=True
            )
            store, _copies = store_with_pack_copies(root, pack)
            with (
                patch(
                    "vntts.reading.content.story_index.open_reading_catalog",
                    wraps=open_reading_catalog,
                ) as opened,
                patch(
                    "vntts.reading.content.discovery_cache.load_live_sequence_snapshot",
                    wraps=load_live_sequence_snapshot,
                ) as plans,
            ):
                snapshot = discover_prepared_audio(store)
            first, second = snapshot.sources
            source_paths = {source.story_index for source in snapshot.sources}
            self.assertEqual(
                sum(call.args[0] in source_paths for call in opened.call_args_list), 1
            )
            plans.assert_called_once()
            self.assertIs(first.store, second.store)
            self.assertEqual(len(snapshot.store.sources), 1)
            for source in snapshot.sources:
                self.assertEqual(
                    source.context_plan.path,
                    source.story_index.with_name("live-sequence.json"),
                )
                self.assertEqual(
                    source.context_plan.story_index_path, source.story_index
                )
                self.assertTrue(
                    source.library.find(line_id, text_hash).audio_path.is_relative_to(
                        source.pack_manifest.parent.resolve()
                    )
                )
            self.assertIsNot(first.library, second.library)

    def test_cold_discovery_keeps_canonical_games_and_evidence_separate(self):
        for different in ("game", "evidence"):
            with self.subTest(different=different), TemporaryDirectory() as temporary:
                root = Path(temporary)
                pack, *_ = write_synthetic_game_pack(root / "assets")
                store, copies = store_with_pack_copies(
                    root,
                    pack,
                    games=("one", "two")
                    if different == "game"
                    else ("synthetic-game", "synthetic-game"),
                )
                if different == "evidence":
                    copies[1].with_name(
                        "source-audio-semantic-evidence.json"
                    ).write_text("{}")
                snapshot = discover_prepared_audio(store)
                first, second = snapshot.sources
                self.assertIsNot(first.store, second.store)
                if different == "game":
                    self.assertFalse(
                        snapshot.for_settings(
                            AppSettings(game_window_title="Synthetic Game")
                        ).sources
                    )

    def test_cold_discovery_verifies_each_story_copy_before_reuse(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pack, *_ = write_synthetic_game_pack(root / "assets")
            store, copies = store_with_pack_copies(root, pack)
            second = copies[1].with_name("story-index.jsonl")

            def read_then_replace(path):
                payload = read_regular_bytes(path)
                if path == second:
                    second.write_bytes(payload + b"\n")
                return payload

            with patch(
                "vntts.path_safety.read_regular_bytes",
                side_effect=read_then_replace,
            ):
                warnings = []
                snapshot = discover_prepared_audio(store, warn=warnings.append)
            self.assertEqual(
                [source.pack_manifest for source in snapshot.sources], copies[:1]
            )
            self.assertTrue(
                any("story checksum changed" in warning for warning in warnings)
            )

    def test_cold_discovery_rechecks_each_plan_before_sharing_parsed_context(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, *_ = write_synthetic_game_pack(root / "assets", include_sequence=True)
            store, copies = store_with_pack_copies(root, pack)
            second = copies[1]
            binding = json.loads(second.read_text())
            sequence = (
                second.parent / binding["components"]["live_sequence_plan"]["path"]
            )
            document = json.loads(sequence.read_text())
            document["producer"]["version"] = "different-version"
            sequence.write_text(json.dumps(document))
            binding["components"]["live_sequence_plan"]["sha256"] = sha256_file(
                sequence
            )
            second.write_text(json.dumps(binding))
            snapshot = discover_prepared_audio(store)
            first, second = snapshot.sources
            self.assertIs(first.store, second.store)
            self.assertNotEqual(
                first.context_plan.producer_version,
                second.context_plan.producer_version,
            )

    def test_cold_discovery_rejects_context_if_story_changes_after_its_admission(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, *_ = write_synthetic_game_pack(root / "assets", include_sequence=True)
            store, copies = store_with_pack_copies(root, pack)
            first_story = copies[0].with_name("story-index.jsonl")
            load = GeneratedAudioLibrary.load_optional

            def load_then_replace(path, **kwargs):
                library = load(path, **kwargs)
                if path.parent.resolve() == first_story.parent.resolve():
                    first_story.write_bytes(first_story.read_bytes() + b"\n")
                return library

            with patch(
                "vntts.generated_audio.GeneratedAudioLibrary.load_optional",
                side_effect=load_then_replace,
            ):
                snapshot = discover_prepared_audio(store)
            first, second = snapshot.sources
            self.assertIsNone(first.context_plan)
            self.assertIsNotNone(second.context_plan)

    def test_cold_discovery_keeps_selected_snapshot_admissions_separate(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, line_id, *_ = write_synthetic_game_pack(root / "original")
            story = original.with_name("story-index.jsonl")
            content = inspect_story_index(story, game_id="synthetic-game")
            selected = create_selected_story_snapshot(
                story,
                sha256_file(story),
                (line_id,),
                tuple(selection.selection_id for selection in content.selections),
                root / "selected",
            )
            assets = root / "assets"
            shutil.copytree(original.parent, assets)
            target = assets / "story-index.jsonl"
            target.write_bytes(selected.read_bytes())
            pack = assets / original.name
            binding = json.loads(pack.read_text())
            binding["components"]["story_index"]["sha256"] = sha256_file(target)
            pack.write_text(json.dumps(binding))
            store, _copies = store_with_pack_copies(root, pack)
            snapshot = discover_prepared_audio(store)
            first, second = snapshot.sources
            self.assertIsNot(first.store, second.store)
            self.assertEqual(
                first.store.line_for_id(line_id),
                second.store.line_for_id(line_id),
            )

    def test_cold_discovery_does_not_buffer_large_indexed_stories_without_a_plan(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, *_ = write_synthetic_game_pack(root / "assets")
            store, _copies = store_with_pack_copies(root, pack)
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.get_local_data_directory",
                    return_value=root,
                ),
                patch(
                    "vntts.path_safety.read_regular_bytes",
                    wraps=read_regular_bytes,
                ) as read_metadata,
            ):
                snapshot = discover_prepared_audio(store)
            first, second = snapshot.sources
            self.assertEqual(
                sum(
                    call.args[0].name == "story-index.jsonl"
                    for call in read_metadata.call_args_list
                ),
                2,
            )
            self.assertIsNot(first.store, second.store)
            self.assertEqual(first.store.catalog.source_path, first.story_index)
            self.assertEqual(second.store.catalog.source_path, second.story_index)
            for source in snapshot.sources:
                source.store.catalog.close()
            for catalog in snapshot.catalogs:
                catalog.store.catalog.close()

    def omission_source(self, root, *, speaker="Ada", text="*whimper*"):
        pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(root)
        story = root / "story-index.jsonl"
        rows = [json.loads(row) for row in story.read_text().splitlines()]
        rows[1]["text"] = text
        rows[1]["text_sha256"] = text_sha256(text)
        story.write_text("".join(json.dumps(row) + "\n" for row in rows))
        decision = {
            "schema": "vntts.authoring-audio-event-omission",
            "schema_version": 1,
            "reason": "no_validated_source_or_supported_generator",
            "queue_id": "audio-event",
            "line_id": line_id,
            "text_sha256": text_sha256(text),
            "speaker": speaker,
            "plan_sha256": "1" * 64,
            "spoken_text_sha256": text_sha256(""),
            "decided_at": "2026-01-01T00:00:00Z",
            "authority": {
                "batch_id": "2" * 64,
                "base_workspace_id": "base",
                "base_workspace_sha256": "3" * 64,
                "base_state_sha256": "4" * 64,
                "queue_sha256": "5" * 64,
            },
        }
        decision["decision_sha256"] = canonical_document_sha256(decision)
        manifest = root / "generated-audio.json"
        write_generated_audio_manifest(
            manifest,
            {
                "vntts.authoring.audio_event_omission": {
                    "schema_version": 1,
                    "mode": "explicit",
                    "entries": [decision],
                }
            },
            [],
        )
        document = json.loads(pack.read_text())
        document["components"]["story_index"]["sha256"] = sha256_file(story)
        document["components"]["generated_audio"]["manifest"]["sha256"] = sha256_file(
            manifest
        )
        document["components"]["generated_audio"]["wavs"] = []
        pack.write_text(json.dumps(document))
        return discover_prepared_audio(game_pack=pack).sources[0]

    @staticmethod
    def revision(path):
        signature = source_signature(path)
        payload = read_regular_bytes(path)
        return ContentRevision.capture(
            path, payload, load_story_index_snapshot(path, payload), signature=signature
        )

    def test_reading_admits_each_story_and_audio_manifest_once(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _, text_hash, _ = write_synthetic_game_pack(Path(temporary))
            with (
                patch(
                    "vntts.reading.content.story_source.load_story_index_snapshot",
                    wraps=load_story_index_snapshot,
                ) as parse,
                patch(
                    "vntts.generated_audio._validate_generated_audio_paths",
                    side_effect=AssertionError("manifest checked twice"),
                ),
            ):
                snapshot = discover_prepared_audio(game_pack=pack)
            parse.assert_called_once()
            self.assertTrue(snapshot.sources[0].library.has_entry(line_id, text_hash))

    def test_candidate_and_archive_queries_do_not_enumerate_dialogue(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            store = snapshot.sources[0].store
            with patch.object(
                store, "iter_rows", side_effect=AssertionError("enumerated dialogue")
            ):
                matcher = DialogueMatcher(snapshot.store)
                self.assertTrue(matcher.has_dialogue)
                line = matcher.line_for_id(line_id)
                self.assertEqual(matcher.resolve_exact(line.speaker, text), line)
                library = snapshot.library_for(lambda _entry: True)
                self.assertTrue(library.has_entry(line_id, text_hash))

                def candidates(*_args, **_kwargs):
                    yield line
                    self.fail("consumed candidates past the first witness")

                with patch.object(store, "iter_candidates", side_effect=candidates):
                    self.assertIs(next(matcher.store.iter_candidates(text)), line)

    def test_preflight_checks_the_indexed_declaration_without_scanning_the_manifest(
        self,
    ):
        with TemporaryDirectory() as temporary:
            pack, line_id, _, digest, wav = write_synthetic_game_pack(Path(temporary))
            snapshot = discover_prepared_audio(game_pack=pack)
            source = snapshot.sources[0]
            library = snapshot.library_for(lambda _: True)
            with patch.object(
                type(source.library.index),
                "find",
                side_effect=AssertionError("linear scan"),
            ):
                self.assertTrue(library.find(line_id, digest).audio_path.samefile(wav))

    def test_discovered_pack_omission_skips_live_synthesis_without_file_checks(self):
        with TemporaryDirectory() as temporary:
            source = self.omission_source(Path(temporary))
            line = next(source.store.iter_rows())
            snapshot = PreparedAudioSnapshot((source,))
            expected = source.library.find_audio_event_omission(
                line.line_id, line.text_sha256
            )
            live = Mock()
            live.name = "unused-live"
            output = FakeAudioOutput()
            with (
                patch.object(source.store, "iter_rows", side_effect=AssertionError),
                patch(
                    "vntts.generated_audio._manifest_signature",
                    side_effect=AssertionError,
                ),
            ):
                library = snapshot.library_for(lambda _entry: False)
                self.assertIs(
                    library.find_audio_event_omission(line.line_id, line.text_sha256),
                    expected,
                )
                self.assertIsNone(
                    library.find_audio_event_omission(line.line_id, "f" * 64)
                )
                backend = GeneratedAudioFallbackBackend(
                    live, library, DialogueMatcher(snapshot.store), audio_output=output
                )
                route = backend.prepare_route(line.speaker, line.text)
                self.assertIsInstance(route, AudioEventOmissionRoute)
                self.assertTrue(backend.play_route(route).successful)
            self.assertFalse(output.plays)
            live.prepare_playback.assert_not_called()
            live.play_prepared.assert_not_called()

    def test_discovered_omission_requires_unchanged_unambiguous_canonical_identity(
        self,
    ):
        with TemporaryDirectory() as temporary:
            source = self.omission_source(Path(temporary))
            line = next(source.store.iter_rows())
            for other in (
                replace(source, game_id="different-game"),
                replace(
                    source,
                    store=MemoryDialogueStore((replace(line, speaker="Bea"),)),
                ),
                replace(
                    source,
                    store=MemoryDialogueStore((replace(line, chapter="other"),)),
                ),
            ):
                with self.subTest(other=other.game_id):
                    library = PreparedAudioSnapshot((source, other)).library_for(
                        lambda _: True
                    )
                    self.assertIsNone(
                        library.find_audio_event_omission(
                            line.line_id, line.text_sha256
                        )
                    )
            newer = replace(source, content_sha256="f" * 64)
            self.assertIsNotNone(
                PreparedAudioSnapshot((source, newer))
                .library_for(lambda _: True)
                .find_audio_event_omission(line.line_id, line.text_sha256)
            )
            for current in (
                replace(line, speaker="Bea"),
                replace(line, text="Updated.", text_sha256=text_sha256("Updated.")),
                replace(
                    line,
                    source_audio_status="available",
                    source_audio_id="original",
                    source_audio_completeness="full",
                    source_audio_authoritative=True,
                    source_audio_duration_seconds=1.0,
                ),
            ):
                catalog = ReadingCatalog(
                    source.game_id,
                    source.game_name,
                    self.revision(source.story_index),
                    (current,),
                )
                library = PreparedAudioSnapshot(
                    (source,), catalogs=(catalog,)
                ).library_for(lambda _: True)
                self.assertIsNone(
                    library.find_audio_event_omission(line.line_id, line.text_sha256)
                )

    def test_discovered_omission_rejects_mismatched_speaker_and_conflicting_routes(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.omission_source(root / "omitted")
            line = next(source.store.iter_rows())
            invalid = self.omission_source(root / "invalid", speaker="Bea")
            self.assertIsNone(
                PreparedAudioSnapshot((invalid,))
                .library_for(lambda _: True)
                .find_audio_event_omission(line.line_id, line.text_sha256)
            )
            spoken = self.omission_source(root / "spoken", text="*whimper* Doris...")
            self.assertIsNone(
                PreparedAudioSnapshot((spoken,))
                .library_for(lambda _: True)
                .find_audio_event_omission(
                    line.line_id, text_sha256("*whimper* Doris...")
                )
            )
            pack, *_ = write_synthetic_game_pack(root / "generated")
            generated = discover_prepared_audio(game_pack=pack).sources[0]
            entry = generated.library.index.entries[0]
            generated.library._apply_index(
                GeneratedAudioIndex(
                    generated.library.manifest_path,
                    {},
                    [replace(entry, text_sha256=line.text_sha256)],
                )
            )
            generated = replace(generated, store=source.store)
            library = PreparedAudioSnapshot((source, generated)).library_for(
                lambda _: False
            )
            self.assertIsNone(
                library.find_audio_event_omission(line.line_id, line.text_sha256)
            )
            generated.library._apply_index(
                GeneratedAudioIndex(generated.library.manifest_path, {}, [])
            )
            generated.library.live_fallbacks[line.line_id, line.text_sha256] = Mock()
            library = PreparedAudioSnapshot((source, generated)).library_for(
                lambda _: True
            )
            self.assertIsNone(
                library.find_audio_event_omission(line.line_id, line.text_sha256)
            )
            self.assertIsNone(
                library.find_live_fallback(line.line_id, line.text_sha256)
            )

    def test_admitted_pack_and_catalog_are_reused_without_file_checks(self):
        with TemporaryDirectory() as temporary:
            pack, _line_id, _text, _hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            source = snapshot.sources[0]
            story_index = source.story_index
            snapshot = discover_prepared_audio(game_pack=pack, story_index=story_index)
            for path in (
                pack,
                story_index,
                source.library.manifest_path,
                source.voice_manifest,
            ):
                path.write_bytes(path.read_bytes() + b"\n")
            story_index.with_name("source-audio-semantic-evidence.json").write_text(
                "{}"
            )
            with (
                patch(
                    "vntts.reading.content.snapshot.path_signature",
                    side_effect=AssertionError("admitted file polled"),
                ),
                patch(
                    "vntts.reading.content.pack._bound_component",
                    side_effect=AssertionError("admitted component rehashed"),
                ),
                patch(
                    "vntts.reading.content.story_index.open_reading_catalog",
                    side_effect=AssertionError("admitted catalog reopened"),
                ),
                patch(
                    "vntts.current_voice.RecordedReferenceSources.capture",
                    side_effect=AssertionError("admitted voices reread"),
                ),
            ):
                self.assertFalse(snapshot.changed())
                refreshed = discover_prepared_audio(
                    game_pack=pack, story_index=story_index, previous=snapshot
                )
            self.assertIs(refreshed.sources[0], snapshot.sources[0])
            self.assertIs(refreshed.catalogs[0], snapshot.catalogs[0])

    def test_explicit_rediscovery_admits_replaced_story_at_the_same_path(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            story = snapshot.sources[0].story_index
            snapshot = discover_prepared_audio(game_pack=pack, story_index=story)
            rows = [json.loads(row) for row in story.read_text().splitlines()]
            rows[1]["speaker"] = "Bea"
            story.write_text("".join(json.dumps(row) + "\n" for row in rows))
            document = json.loads(pack.read_text())
            document["components"]["story_index"]["sha256"] = sha256_file(story)
            pack.write_text(json.dumps(document))
            refreshed = discover_prepared_audio(
                game_pack=pack, story_index=story, previous=None
            )
            self.assertIsNot(refreshed.sources[0], snapshot.sources[0])
            self.assertIsNot(refreshed.catalogs[0], snapshot.catalogs[0])
            self.assertEqual(refreshed.store.line_for_id(line_id).speaker, "Bea")
            self.assertEqual(snapshot.store.line_for_id(line_id).speaker, "Ada")

    @staticmethod
    def duration_only_source(root):
        pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(root)
        story = pack.with_name("story-index.jsonl")
        metadata, row = map(json.loads, story.read_text().splitlines())
        metadata["source_audio_completion"] = "verified-media-duration-seconds"
        row.update(
            source_audio_status="available",
            source_audio_id="partial-voice",
            source_media_ids=[7],
            available_media_ids=[7],
            source_audio_duration_media_id=7,
            source_audio_duration_media_sha256="a" * 64,
            source_audio_duration_sample_rate=24000,
            source_audio_duration_sample_count=12000,
            source_audio_duration_decoder="test",
            source_audio_duration_seconds=0.5,
            source_audio_completeness="partial",
            source_audio_completeness_reason="duration-too-short-for-displayed-text",
        )
        story.write_text("".join(json.dumps(item) + "\n" for item in (metadata, row)))
        document = json.loads(pack.read_text())
        document["components"]["story_index"]["sha256"] = sha256_file(story)
        pack.write_text(json.dumps(document))
        return discover_prepared_audio(game_pack=pack).sources[0], line_id

    def test_indexed_catalog_retains_duration_only_cue(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, line_id = self.duration_only_source(root)
            partial = source.store.line_for_id(line_id)
            self.assertEqual(partial.source_audio_completeness, "partial")
            self.assertTrue(partial.source_audio_authoritative)
            self.assertFalse(partial.has_original_speech)
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_path",
                    return_value=root / "catalog.sqlite3",
                ),
            ):
                indexed = open_reading_catalog(source.story_index)
                try:
                    self.assertEqual(indexed.store.line_for_id(line_id), partial)
                finally:
                    indexed.store.catalog.close()

    def test_catalog_merge_preserves_qualified_partial_original_evidence(self):
        with TemporaryDirectory() as temporary:
            source, line_id = self.duration_only_source(Path(temporary))
            partial = source.store.line_for_id(line_id)
            raw = replace(
                partial,
                source_audio_completeness="unknown",
                source_audio_authoritative=False,
                source_audio_duration_seconds=None,
            )
            catalog = ReadingCatalog(
                source.game_id,
                source.game_name,
                self.revision(source.story_index),
                (raw,),
            )
            snapshot = PreparedAudioSnapshot((source,), catalogs=(catalog,))
            self.assertIs(snapshot.store.line_for_id(line_id), partial)
            for library, override, admission, route_type in (
                (source.library, False, line_id, GeneratedAudioRoute),
                (None, False, line_id, LiveTTSRoute),
                (source.library, False, None, LiveTTSRoute),
                (source.library, True, line_id, LiveTTSRoute),
                (source.library, True, None, LiveTTSRoute),
            ):
                with self.subTest(
                    route=route_type, override=override, admission=admission
                ):
                    reader = GeneratedAudioFallbackBackend(
                        Mock(),
                        library,
                        DialogueMatcher(snapshot.store),
                        audio_output=FakeAudioOutput(),
                    )
                    if override:
                        reader.voice_override = lambda _speaker: True
                    route = reader.prepare_route(
                        partial.speaker,
                        partial.text,
                        first_observed_at=10.0,
                        line_id=admission,
                        resolve_unidentified=False,
                    )
                    self.assertIsInstance(route, route_type)
                    self.assertAlmostEqual(route.source_audio_lead_deadline, 10.85)
                    if admission is None or override:
                        self.assertIsNone(route.trace.line_id)

    def test_original_iteration_queries_only_originals_and_applies_current_metadata(
        self,
    ):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            original = replace(
                source.store.line_for_id(line_id),
                source_audio_status="available",
                source_audio_completeness="full",
                source_audio_authoritative=True,
                source_audio_duration_seconds=1.0,
            )
            source = replace(source, store=MemoryDialogueStore((original,)))
            current = replace(
                original,
                source_audio_status="absent",
                source_audio_id=None,
                source_audio_completeness="unknown",
                source_audio_authoritative=False,
                source_audio_duration_seconds=None,
            )
            catalog = ReadingCatalog(
                source.game_id,
                source.game_name,
                self.revision(source.story_index),
                (current,),
            )
            with (
                patch.object(
                    source.store,
                    "iter_rows",
                    side_effect=AssertionError("enumerated dialogue"),
                ),
                patch.object(
                    source.store,
                    "iter_original_rows",
                    side_effect=lambda: iter((original,)),
                ),
                patch.object(
                    catalog.store,
                    "iter_rows",
                    side_effect=AssertionError("enumerated catalog"),
                ),
                patch.object(
                    catalog.store, "iter_original_rows", return_value=iter(())
                ),
            ):
                self.assertEqual(
                    tuple(PreparedAudioSnapshot((source,)).store.iter_original_rows()),
                    (original,),
                )
                self.assertEqual(
                    tuple(
                        PreparedAudioSnapshot(
                            (source,), catalogs=(catalog,)
                        ).store.iter_original_rows()
                    ),
                    (),
                )

    def test_replaced_catalog_text_cannot_match_an_obsolete_archive_candidate(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, text, _hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            old = source.store.line_for_id(line_id)
            current = replace(old, text="The current canonical text.")
            catalog = ReadingCatalog(
                source.game_id,
                source.game_name,
                self.revision(source.story_index),
                (current,),
            )
            matcher = DialogueMatcher(
                PreparedAudioSnapshot((source,), catalogs=(catalog,)).store
            )
            self.assertIsNone(matcher.resolve_exact(old.speaker, text))
            self.assertIs(matcher.resolve_exact(current.speaker, current.text), current)

    def test_candidate_lanes_follow_resolved_original_authority(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, text, digest, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            absent = source.store.line_for_id(line_id)
            full = replace(
                absent,
                source_audio_status="available",
                source_audio_id="original-voice",
                source_audio_completeness="full",
                source_audio_authoritative=True,
                source_audio_duration_seconds=1.0,
            )
            raw = replace(
                full,
                source_audio_completeness="unknown",
                source_audio_authoritative=False,
                source_audio_duration_seconds=None,
            )
            main_story = replace(raw, source_audio_main_story=True)
            partial = replace(full, source_audio_completeness="partial")
            measured = replace(full, source_audio_duration_seconds=2.0)
            for archived, current, expected in (
                (absent, main_story, main_story),
                (full, raw, full),
                (full, absent, absent),
                (full, measured, measured),
                (full, partial, partial),
                (main_story, raw, raw),
                (replace(partial, source_audio_main_story=True), raw, partial),
            ):
                with self.subTest(archived=archived, current=current):
                    archived_source = replace(
                        source, store=MemoryDialogueStore((archived,))
                    )
                    catalog = ReadingCatalog(
                        source.game_id,
                        source.game_name,
                        self.revision(source.story_index),
                        (current,),
                    )
                    snapshot = PreparedAudioSnapshot(
                        (archived_source,), catalogs=(catalog,)
                    )
                    library = snapshot.library_for(lambda entry: True)
                    self.assertEqual(
                        library.has_entry(line_id, digest),
                        not expected.has_original_speech,
                    )
                    store = snapshot.store
                    rows = store.candidates(text, prefix=False)
                    original = store.candidates(text, prefix=False, original=True)
                    synthesis = store.candidates(text, prefix=False, original=False)
                    self.assertEqual(rows, (expected,))
                    self.assertEqual(
                        original, (expected,) if expected.has_original_speech else ()
                    )
                    self.assertEqual(
                        synthesis, () if expected.has_original_speech else (expected,)
                    )
                    self.assertEqual(
                        {row.line_id for row in rows},
                        {row.line_id for row in (*original, *synthesis)},
                    )

    def test_current_catalog_replaces_obsolete_original_audio_authority(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            original = replace(
                next(source.store.iter_rows()),
                source_audio_status="available",
                source_audio_id="old-voice",
                source_audio_completeness="full",
                source_audio_authoritative=True,
                source_audio_duration_seconds=1.0,
            )
            source = replace(source, store=MemoryDialogueStore((original,)))
            current = replace(
                original,
                source_audio_status="absent",
                source_audio_id=None,
                source_audio_completeness="unknown",
                source_audio_authoritative=False,
                source_audio_duration_seconds=None,
            )
            catalog = ReadingCatalog(
                source.game_id,
                source.game_name,
                self.revision(source.story_index),
                (current,),
            )
            snapshot = PreparedAudioSnapshot((source,), catalogs=(catalog,))
            self.assertIs(snapshot.store.line_for_id(line_id), current)
            self.assertTrue(
                snapshot.library_for(lambda _entry: True).has_entry(line_id, text_hash)
            )

    def test_reservation_keeps_archive_entry_without_reading_pcm_or_rediscovering(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            source = snapshot.sources[0]
            source_owner = weakref.ref(source.library)
            allowed = [True]
            library = snapshot.library_for(lambda entry: allowed[0])
            with patch(
                "vntts.generated_audio.read_regular_bytes",
                side_effect=AssertionError("WAV read"),
            ):
                reference = library.reserve(line_id, text_hash)
            self.assertIsNotNone(reference)
            self.assertEqual(reference.line_id, line_id)
            allowed[0] = False
            self.assertIsNone(library.reserve(line_id, text_hash))
            self.assertIsNone(
                PreparedAudioSnapshot()
                .library_for(lambda entry: True)
                .reserve(line_id, text_hash)
            )
            del library, source, snapshot
            gc.collect()
            self.assertIsNone(source_owner())
            prepared, _state = reference.load()
            self.assertIsNotNone(prepared)
            self.assertTrue(prepared.audio_path.samefile(wav))

    def test_archived_tts_excludes_only_validated_full_original_audio(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            for completeness, authoritative, speaker, status, eligible in (
                ("full", True, "Ada", "available", False),
                ("partial", True, "Ada", "available", True),
                ("unknown", False, "Ada", "available", True),
                ("unknown", False, "Narrator", "absent", True),
            ):
                with self.subTest(completeness=completeness, speaker=speaker):
                    line = replace(
                        next(source.store.iter_rows()),
                        speaker=speaker,
                        source_audio_status=status,
                        source_audio_completeness=completeness,
                        source_audio_authoritative=authoritative,
                        source_audio_duration_seconds=1.0,
                    )
                    snapshot = PreparedAudioSnapshot(
                        (replace(source, store=MemoryDialogueStore((line,))),)
                    )
                    with patch.object(
                        source.library,
                        "find_with_preflight",
                        wraps=source.library.find_with_preflight,
                    ) as preflight:
                        library = snapshot.library_for(lambda entry: True)
                        self.assertEqual(
                            library.has_entry(line_id, text_hash), eligible
                        )
                        self.assertEqual(
                            library.reserve(line_id, text_hash) is not None, eligible
                        )
                        self.assertEqual(
                            next(library.iter_entries(), None) is not None, eligible
                        )
                        self.assertEqual(
                            library.find(line_id, text_hash) is not None, eligible
                        )
                    self.assertEqual(preflight.called, eligible)
                    self.assertIs(snapshot.store.line_for_id(line_id), line)

    def test_full_original_authority_survives_older_archive_metadata(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            old = discover_prepared_audio(game_pack=pack).sources[0]
            line = replace(
                next(old.store.iter_rows()),
                source_audio_status="available",
                source_audio_completeness="full",
                source_audio_authoritative=True,
                source_audio_duration_seconds=1.0,
            )
            current = replace(
                old,
                content_sha256="f" * 64,
                store=MemoryDialogueStore((line,)),
                library=GeneratedAudioLibrary(
                    GeneratedAudioIndex(old.library.manifest_path, {}, [])
                ),
            )
            for sources in ((old, current), (current, old)):
                with self.subTest(old_first=sources[0] is old):
                    snapshot = PreparedAudioSnapshot(sources)
                    self.assertIs(snapshot.store.line_for_id(line_id), line)
                    library = snapshot.library_for(lambda entry: True)
                    self.assertFalse(library.has_entry(line_id, text_hash))
                    self.assertIsNone(library.find(line_id, text_hash))

    def test_current_voice_matching_receives_original_reference_identity(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            voices = Mock(spec=CurrentVoiceSnapshot)
            voices.matches.return_value = True
            references = Mock()
            references.for_entry.return_value = ("a" * 64,)
            snapshot = PreparedAudioSnapshot(
                (replace(snapshot.sources[0], reference_sources=references),)
            )
            with patch(
                "vntts.current_voice.RecordedReferenceSources.capture",
                return_value=references,
            ):
                library = snapshot.library_for(voices)
            self.assertTrue(library.has_entry(line_id, text_hash))
            self.assertEqual(voices.matches.call_args.kwargs["role"], "Ada")
            self.assertEqual(
                voices.matches.call_args.kwargs["reference_source_sha256s"], ("a" * 64,)
            )
            for role, expected in (
                ("Canonical", "Canonical"),
                ("Canonical__vntts_123456abcdef", "Ada"),
            ):
                source = replace(snapshot.sources[0], voice_roles={line_id: role})
                with patch(
                    "vntts.current_voice.RecordedReferenceSources.capture",
                    return_value=references,
                ):
                    library = PreparedAudioSnapshot((source,)).library_for(voices)
                self.assertTrue(library.has_entry(line_id, text_hash))
                self.assertEqual(voices.matches.call_args.kwargs["role"], expected)

    def _recorded_pack(
        self, root, voices, provider, model, *, updated_at=None, narrator_speaker=None
    ):
        pack, line_id, text, text_hash, generated_wav = write_synthetic_game_pack(root)
        binding = json.loads(pack.read_text())
        if narrator_speaker is None:
            character, speaker = "Ada", "ada-v1"
            reference = voices.discover(character, root / "voices" / "ada.wav")
            references = [reference.sha256]
            voices.select(character, route="voice", source_sha256s=tuple(references))
        else:
            character, speaker, references = "Narrator", narrator_speaker, []
            story = root / "story-index.jsonl"
            rows = [json.loads(row) for row in story.read_text().splitlines()]
            rows[1].update(speaker=character, voice_character=character)
            story.write_text("".join(json.dumps(row) + "\n" for row in rows))
            binding["components"]["story_index"]["sha256"] = sha256_file(story)
        manifest = root / "generated-audio.json"
        document = json.loads(manifest.read_text())
        entry = document["entries"][0]
        if updated_at is not None:
            entry["updated_at"] = updated_at
        entry.update(
            provider=provider,
            model=model,
            generation_profile="default",
            voice_character=character,
            synthesis_provenance_sha256="b" * 64,
        )
        entry["vntts.recorded_voice"] = {
            "schema_version": 1,
            "source_character": character,
            "speaker": speaker,
            "reference_sha256s": references,
            **{
                name: entry[name]
                for name in (
                    "provider",
                    "model",
                    "voice_character",
                    "audio_sha256",
                    "synthesis_provenance_sha256",
                )
            },
        }
        manifest.write_text(json.dumps(document))
        binding["components"]["generated_audio"]["manifest"]["sha256"] = sha256_file(
            manifest
        )
        pack.write_text(json.dumps(binding))
        return pack, line_id, text, text_hash, generated_wav

    def test_fish_bracket_prompt_is_filtered_before_ranking_archives(self):
        from vntts.speech.backends.fish.model import MODEL_IDENTITY

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            voices = VoiceLibrary(root / "library")
            text = "[A folded letter]"
            digest = text_sha256(text)
            sources = []
            for name, version in (("old", 1), ("current", 2)):
                pack, key, *_ = self._recorded_pack(
                    root / name, voices, "fish-s2-pro", MODEL_IDENTITY
                )
                source = discover_prepared_audio(game_pack=pack).sources[0]
                manifest = pack.parent / "generated-audio.json"
                document = json.loads(manifest.read_text())
                document["entries"][0].update(
                    text_sha256=digest, text_transform=f"fish-audio-events-v{version}"
                )
                manifest.write_text(json.dumps(document))
                line = ChapterDialogue(key, "chapter", 1, "Ada", text, digest)
                sources.append(
                    replace(
                        source,
                        store=MemoryDialogueStore((line,)),
                        library=GeneratedAudioLibrary(manifest),
                    )
                )
            current = CurrentVoiceSnapshot.capture(
                voices, AppSettings(offline_speech_backend="fish-s2-pro")
            )
            self.assertFalse(
                PreparedAudioSnapshot((sources[0],))
                .library_for(current)
                .has_entry(key, digest)
            )
            library = PreparedAudioSnapshot(tuple(sources)).library_for(current)
            self.assertIs(
                library.reserve(key, digest).entry, sources[1].library.index.entries[0]
            )

    def test_mixed_anecdote_requires_both_current_voices_on_the_same_recording(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            voices = VoiceLibrary(root / "library")
            pack, *_ = self._recorded_pack(root, voices, "pocket-tts", "pocket-tts")
            source = discover_prepared_audio(game_pack=pack).sources[0]
            manifest = root / "generated-audio.json"
            document = json.loads(manifest.read_text())
            entry = document["entries"][0]
            text = '"Good morning!" She opened the window.'
            key = "reverse1999:hero-story-plot:111"
            digest = text_sha256(text)
            entry.update(line_id=key, text_sha256=digest)
            line = ChapterDialogue(key, "chapter", 1, "Ada", text, digest)
            settings = AppSettings(speech_backend="pocket-tts", narrator_speaker="alba")

            def discover(preferences=settings):
                manifest.write_text(json.dumps(document))
                snapshot = PreparedAudioSnapshot(
                    (
                        replace(
                            source,
                            store=MemoryDialogueStore((line,)),
                            library=GeneratedAudioLibrary(manifest),
                        ),
                    )
                )
                return snapshot.library_for(
                    CurrentVoiceSnapshot.capture(voices, preferences)
                )

            self.assertEqual(
                discover().find_with_preflight(key, digest),
                (None, "generated-audio-no-compatible-recording"),
            )
            narrator = {
                **entry["vntts.recorded_voice"],
                "voice_character": "Narrator",
                "source_character": "Narrator",
                "reference_sha256s": [],
                "speaker": "alba",
            }
            entry["vntts.anecdote_speech"] = {"schema_version": 1, "narrator": narrator}
            self.assertIsNotNone(discover().find(key, digest))
            self.assertIsNone(
                discover(settings.updated(force_live_narrator=True)).reserve(
                    key, digest
                )
            )
            self.assertIsNone(
                discover(settings.updated(narrator_speaker="marius")).reserve(
                    key, digest
                )
            )
            narrator["audio_sha256"] = "0" * 64
            self.assertFalse(discover().has_entry(key, digest))
            narrator["audio_sha256"] = entry["audio_sha256"]
            entry["vntts.recorded_voice"]["reference_sha256s"] = ["0" * 64]
            self.assertFalse(discover().has_entry(key, digest))

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin"))
    def test_newest_take_wins_within_selected_model_and_missing_take_falls_back(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            voices = VoiceLibrary(root / "library")
            sources = []
            for name, provider, updated in (
                ("a", "fish-s2-pro", None),
                ("b", "fish-s2-pro", "2026-01-02T11:00:00+03:00"),
                ("c", "fish-s2-pro", "2026-01-02T09:00:00Z"),
                ("d", "moss-tts", "2026-01-03T09:00:00Z"),
            ):
                pack, line_id, _, digest, _ = self._recorded_pack(
                    root / name, voices, provider, provider, updated_at=updated
                )
                sources.append(discover_prepared_audio(game_pack=pack).sources[0])

            current = CurrentVoiceSnapshot.capture(
                voices, AppSettings(offline_speech_backend="fish-s2-pro")
            )
            latest = sources[2].library.index.entries[0]
            for order in (sources, reversed(sources)):
                library = PreparedAudioSnapshot(tuple(order)).library_for(current)
                self.assertIs(library.reserve(line_id, digest).entry, latest)
                self.assertIs(library.declared_entry(line_id, digest), latest)
                self.assertEqual(
                    list(library.iter_entries(lambda entry: entry is not latest)), []
                )
                self.assertEqual(
                    list(library.iter_entries(lambda entry: entry is latest)), [latest]
                )
                self.assertEqual(library.find(line_id, digest).audio_path, latest.audio)

            sources[2].library.cache.clear()
            latest.audio.unlink()
            self.assertEqual(
                library.find(line_id, digest).audio_path,
                sources[1].library.index.entries[0].audio,
            )

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin"))
    def test_selected_stories_model_wins_before_other_playable_recordings(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            voices = VoiceLibrary(root / "library")
            recordings = {}
            for provider, choice, model in (
                ("moss-tts", None, "moss-tts"),
                ("fish-s2-pro", None, "fish-s2-pro-8bit@revision"),
                ("pocket-tts", None, "pocket-tts:english:revision"),
                (
                    "pocket-tts",
                    "english_18m_2026-10",
                    "pocket-tts:english_18m_2026-10:revision",
                ),
            ):
                pack, line_id, text, digest, _ = self._recorded_pack(
                    root / (choice or provider), voices, provider, model
                )
                recordings[provider, choice] = discover_prepared_audio(
                    game_pack=pack
                ).sources[0]

            snapshot = PreparedAudioSnapshot(tuple(recordings.values()))
            for (provider, choice), selected in recordings.items():
                entry = selected.library.index.entries[0]
                settings = AppSettings(
                    speech_backend="coqui-xtts",
                    offline_speech_backend=provider,
                    offline_tts_model=choice,
                )
                current = CurrentVoiceSnapshot.capture(voices, settings)
                library = snapshot.library_for(current)
                self.assertIs(next(library.iter_entries()), entry)
                self.assertIs(library.reserve(line_id, digest).entry, entry)
                reader = GeneratedAudioFallbackBackend(
                    None,
                    library,
                    DialogueMatcher(snapshot.store),
                    audio_output=FakeAudioOutput(),
                )
                route = reader.prepare_route("Ada", text, line_id=line_id)
                self.assertIsInstance(route, GeneratedAudioRoute)
                self.assertEqual(route.prepared.audio_path, entry.audio)

            current = CurrentVoiceSnapshot.capture(
                voices, AppSettings(offline_speech_backend="fish-s2-pro")
            )
            moss = recordings["moss-tts", None]
            fish = recordings["fish-s2-pro", None]
            missing = PreparedAudioSnapshot((moss,)).library_for(current)
            self.assertEqual(missing.find(line_id, digest).provider, "moss-tts")
            fish.library.cache.clear()
            fish.library.index.entries[0].audio.unlink()
            broken = PreparedAudioSnapshot((moss, fish)).library_for(current)
            self.assertEqual(broken.find(line_id, digest).provider, "moss-tts")

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="win32"))
    @patch("platform.machine", lambda: "AMD64")
    def test_windows_prefers_selected_gguf_but_can_still_play_mlx(self):
        from vntts.speech.backends.fish.model import (
            MODEL_GGUF,
            MODEL_GGUF_IDENTITY,
            MODEL_GGUF_Q8,
            MODEL_GGUF_Q8_IDENTITY,
            MODEL_IDENTITY,
        )

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            voices = VoiceLibrary(root / "library")
            sources = []
            for name, model in (
                ("mlx", MODEL_IDENTITY),
                ("q4", MODEL_GGUF_IDENTITY),
                ("q8", MODEL_GGUF_Q8_IDENTITY),
            ):
                pack, line_id, _, digest, _ = self._recorded_pack(
                    root / name, voices, "fish-s2-pro", model
                )
                sources.append(discover_prepared_audio(game_pack=pack).sources[0])

            for choice, expected in ((None, 1), (MODEL_GGUF, 1), (MODEL_GGUF_Q8, 2)):
                settings = AppSettings(
                    offline_speech_backend="fish-s2-pro", offline_tts_model=choice
                )
                current = CurrentVoiceSnapshot.capture(voices, settings)
                library = PreparedAudioSnapshot(tuple(sources)).library_for(current)
                self.assertIs(
                    library.reserve(line_id, digest).entry,
                    sources[expected].library.index.entries[0],
                )
                legacy = PreparedAudioSnapshot((sources[0],)).library_for(current)
                self.assertIs(
                    legacy.reserve(line_id, digest).entry,
                    sources[0].library.index.entries[0],
                )

    def test_automatic_pack_routes_survive_generation_control_changes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            voices = VoiceLibrary(root / "library")
            pack, line_id, text, text_hash, generated_wav = self._recorded_pack(
                root, voices, "coqui-xtts", "archived-model"
            )
            settings = AppSettings(
                game_window_title="Synthetic Game",
                offline_speech_backend="coqui-xtts",
                offline_tts_model="archived-model",
                offline_tts_profile="default",
            )
            snapshot = discover_prepared_audio(game_pack=pack).for_settings(settings)
            self.assertEqual(
                DialogueMatcher(snapshot.store).resolve_exact("Ada", text).line_id,
                line_id,
            )
            for changes in (
                {"offline_tts_model": "another-model"},
                {"offline_speech_backend": "moss-tts"},
                {"offline_tts_profile": "natural"},
            ):
                with self.subTest(changes=changes):
                    current = CurrentVoiceSnapshot.capture(
                        voices, settings.updated(**changes)
                    )
                    library = snapshot.library_for(current)
                    self.assertEqual(next(library.iter_entries()).line_id, line_id)
                    self.assertIsNotNone(library.reserve(line_id, text_hash))
                    output = FakeAudioOutput()
                    reader = GeneratedAudioFallbackBackend(
                        None,
                        library,
                        DialogueMatcher(snapshot.store),
                        audio_output=output,
                    )
                    route = reader.prepare_route("Ada", text)
                    self.assertIsInstance(route, GeneratedAudioRoute)
                    self.assertEqual(route.prepared.model, "archived-model")
                    self.assertTrue(reader.play_route(route).successful)
                    self.assertEqual(len(output.plays), 1)
            replacement = voices.discover("Ada", generated_wav)
            voices.select("Ada", route="voice", source_sha256s=(replacement.sha256,))
            current = CurrentVoiceSnapshot.capture(voices, settings)
            library = snapshot.library_for(current)
            self.assertFalse(library.has_entry(line_id, text_hash))
            self.assertIsNone(library.reserve(line_id, text_hash))
            self.assertIsNone(library.find(line_id, text_hash))

    def test_catalog_packs_and_fresh_sqlite_audio_are_discovered_without_full_import(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            assets = root / "assets"
            assets.mkdir()
            pack, line_id, text, text_hash, _wav = write_synthetic_game_pack(assets)
            bindings = json.loads(pack.read_text())["components"]
            story = assets / bindings["story_index"]["path"]
            content = inspect_story_index(story, game_id="synthetic-game")
            store = PregenerationJobStore(root / "pregeneration" / "jobs")
            job = store.create_or_resume(
                content, [selection.selection_id for selection in content.selections]
            )
            published = (
                store.directory_for(job.job_id) / "game-packs" / ("pack-" + "a" * 24)
            )
            shutil.copytree(assets, published)
            identity = "b" * 64
            directory = store.directory_for(job.job_id) / (
                "generation-input-" + identity[:16]
            )
            directory.mkdir()
            shutil.copyfile(story, directory / "story-index.jsonl")
            shutil.copyfile(
                assets / bindings["voice_manifest"]["path"],
                directory / "voice-manifest.json",
            )
            item = queue_item("prepared", character="Ada", text=text)
            item["line_id"] = line_id
            item["queue_id"] = f"{line_id}:{text_hash[:16]}"
            queue = write_queue(directory / "queue.jsonl", [item])
            store.catalog.save_input(
                job.job_id,
                {
                    "identity": identity,
                    "job_id": job.job_id,
                    "queue_sha256": sha256_file(queue),
                    "story_index_sha256": bindings["story_index"]["sha256"],
                    "voice_manifest_sha256": bindings["voice_manifest"]["sha256"],
                },
                directory,
            )
            snapshot = discover_prepared_audio(store)
            self.assertEqual(len(snapshot.sources), 1)
            self.assertFalse(snapshot.changed())
            output = directory.parent / ("generation-output-" + identity[:16])
            generated = run_bulk_generation(
                queue,
                output,
                SyntheticRenderer(),
                provider="synthetic",
                model="synthetic-v1",
            )
            self.assertFalse((output / "live-progress-manifest.json").exists())
            self.assertFalse((output / "manifest.json").exists())
            self.assertTrue(snapshot.changed())
            with patch(
                "vntts.prepared_audio.store.get_local_data_directory",
                return_value=root,
            ):
                reader_store = PreparedAudioStore()
            refreshed = discover_prepared_audio(reader_store)
            self.assertEqual(len(refreshed.sources), 2)
            self.assertEqual(
                {source.scope for source in refreshed.sources},
                {snapshot.sources[0].scope},
            )
            self.assertTrue(
                refreshed.library_for(lambda entry: True).has_entry(line_id, text_hash)
            )
            progress_source = next(
                source for source in refreshed.sources if source.pack_manifest is None
            )
            self.assertEqual(progress_source.library.manifest_path, generated.state)
            with patch(
                "vntts.generated_audio.read_regular_bytes",
                side_effect=AssertionError("Discovery must not read WAVs"),
            ):
                progress = discover_prepared_audio(reader_store)
                borrowed = (
                    PreparedAudioSnapshot((progress_source,))
                    .library_for(lambda entry: True)
                    .reserve(line_id, text_hash)
                )
            self.assertIsNotNone(borrowed)
            prepared, _status = borrowed.load()
            self.assertIsNotNone(prepared)
            self.assertTrue(prepared.audio_path.is_relative_to(output.resolve()))
            self.assertEqual(len(progress.sources), 2)
            updated = generation_database.read_state(generated.state)
            self.assertEqual(
                borrowed.entry.producer_fields["updated_at"],
                updated["items"][item["queue_id"]]["updated_at"],
            )
            updated["updated_at"] = "new committed progress"
            generation_database.write_state(generated.state, updated)
            self.assertTrue(refreshed.changed())
            with patch(
                "vntts.path_safety.read_regular_bytes",
                side_effect=AssertionError("unchanged story reread"),
            ):
                incremental = discover_prepared_audio(store, previous=refreshed)
            old_published = next(
                source
                for source in refreshed.sources
                if source.pack_manifest is not None
            )
            new_published = next(
                source
                for source in incremental.sources
                if source.pack_manifest is not None
            )
            old_progress = next(
                source for source in refreshed.sources if source.pack_manifest is None
            )
            new_progress = next(
                source for source in incremental.sources if source.pack_manifest is None
            )
            self.assertIs(new_published, old_published)
            self.assertIs(new_progress.store, old_progress.store)
            self.assertIs(
                new_progress.reference_sources, old_progress.reference_sources
            )
            again = discover_prepared_audio(store, previous=incremental)
            self.assertIn(new_progress, again.sources)
            self.assertFalse(again.changed())

    def test_setup_detects_catalog_replaced_while_opening_the_old_title(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "synthetic" / "synthetic"
            write_synthetic_game_pack(directory)
            story = directory / "story-index.jsonl"
            rows = [json.loads(row) for row in story.read_text().splitlines()]
            rows[0]["game_id"] = "synthetic-game"
            story.write_text("".join(json.dumps(row) + "\n" for row in rows))

            def open_then_replace(*args, **kwargs):
                catalog = open_reading_catalog(*args, **kwargs)
                rows[0]["game"] = "Updated Name"
                story.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return catalog

            with patch(
                "vntts.reading.content.story_index.open_reading_catalog",
                open_then_replace,
            ):
                initial = discover_prepared_audio(
                    catalog_root=root, game_window_title="Synthetic Game"
                )
            self.assertEqual(initial.catalogs[0].game_name, "Synthetic Game")
            refreshed = discover_prepared_audio(
                catalog_root=root,
                game_window_title="Updated Name",
                previous=initial,
                revalidate_previous=True,
            )
            self.assertEqual(refreshed.catalogs[0].game_name, "Updated Name")

    def test_malformed_game_name_does_not_hide_other_window_matches(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for provider, game in (
                ("bad", ["Synthetic Game"]),
                ("good", "Synthetic Game"),
            ):
                directory = root / provider / provider
                write_synthetic_game_pack(directory, include_generated=False)
                path = directory / "story-index.jsonl"
                rows = [json.loads(row) for row in path.read_text().splitlines()]
                rows[0].update(game_id=provider, game=game)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            warnings = []
            snapshot = discover_prepared_audio(
                catalog_root=root,
                game_window_title="Synthetic Game - Player",
                warn=warnings.append,
            )
            self.assertEqual(
                [catalog.game_id for catalog in snapshot.catalogs], ["good"]
            )
            self.assertIn("game name", " ".join(warnings))

    def test_window_title_matches_a_complete_game_name(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            for title in ("", "Other Game", "Synthetic Games"):
                with self.subTest(title=title):
                    self.assertFalse(
                        snapshot.for_settings(
                            AppSettings(game_window_title=title)
                        ).sources
                    )
            selected = snapshot.for_settings(
                AppSettings(game_window_title="Synthetic Game - Player")
            )
            self.assertIsNotNone(selected.store.line_for_id(line_id))
            self.assertFalse(
                snapshot.for_settings(
                    AppSettings(
                        game_pack=str(pack.with_name("missing.json")),
                        game_window_title="Synthetic Game",
                    )
                ).sources
            )

    def test_identical_lines_use_the_recording_from_the_selected_game(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            first, line_id, _text, text_hash, first_wav = write_synthetic_game_pack(
                root / "first"
            )
            second, _, _, _, second_wav = write_synthetic_game_pack(root / "second")
            document = json.loads(second.read_bytes())
            document["game"]["id"] = "second-game"
            second.write_text(json.dumps(document))
            (first_source,) = discover_prepared_audio(game_pack=first).sources
            (second_source,) = discover_prepared_audio(game_pack=second).sources
            snapshot = PreparedAudioSnapshot((first_source, second_source))

            self.assertIsNone(snapshot.store.line_for_id(line_id))
            self.assertIsNone(
                snapshot.library_for(lambda _: True).find(line_id, text_hash)
            )
            by_title = AppSettings(game_window_title="Synthetic Game")
            self.assertFalse(snapshot.for_settings(by_title).sources)
            for settings, expected_wav in (
                (
                    by_title.updated(
                        game_pack=str(first), story_index=str(second_source.story_index)
                    ),
                    first_wav,
                ),
                (
                    by_title.updated(story_index=str(second_source.story_index)),
                    second_wav,
                ),
            ):
                with self.subTest(expected=expected_wav):
                    selected = snapshot.for_settings(settings)
                    self.assertIsNotNone(selected.store.line_for_id(line_id))
                    audio = selected.library_for(lambda _: True).find(
                        line_id, text_hash
                    )
                    self.assertEqual(audio.audio_path, expected_wav)
            scoped = snapshot.library_for(
                lambda _: True,
                game_id=second_source.game_id,
                content_sha256=second_source.content_sha256,
            )
            self.assertEqual(scoped.find(line_id, text_hash).audio_path, second_wav)

    def test_explicit_pack_without_generated_audio_keeps_its_story_scoped(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, line_id, _text, text_hash, _ = write_synthetic_game_pack(
                root / "selected", include_generated=False
            )
            archive, _ = store_with_pack_copies(root, pack, games=("synthetic-game",))
            self.assertFalse(discover_prepared_audio(archive).catalogs)
            other, *_ = write_synthetic_game_pack(root / "other")
            store, _ = store_with_pack_copies(
                root / "other-store", other, games=("other-game",)
            )
            snapshot = discover_prepared_audio(store, game_pack=pack)
            selected = snapshot.for_settings(AppSettings(game_pack=str(pack)))
            self.assertIsNotNone(selected.store.line_for_id(line_id))
            self.assertIsNone(
                selected.library_for(lambda _: True).find(line_id, text_hash)
            )

            story = pack.with_name("story-index.jsonl")
            story.write_bytes(story.read_bytes() + b"\n")
            refreshed = discover_prepared_audio(
                store, game_pack=pack, previous=snapshot, revalidate_previous=True
            ).for_settings(AppSettings(game_pack=str(pack)))
            self.assertIsNone(refreshed.store.line_for_id(line_id))
            self.assertIsNone(
                refreshed.library_for(lambda _: True).find(line_id, text_hash)
            )

    def test_explicit_unbound_story_is_selected_without_guessing_from_title(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, line_id, _text, text_hash, _ = write_synthetic_game_pack(
                root / "selected", include_generated=False
            )
            story = pack.with_name("story-index.jsonl")
            other, *_ = write_synthetic_game_pack(root / "other")
            store, _ = store_with_pack_copies(root, other, games=("other-game",))
            snapshot = discover_prepared_audio(store, story_index=story)
            selected = snapshot.for_settings(AppSettings(story_index=str(story)))
            self.assertIsNotNone(selected.store.line_for_id(line_id))
            self.assertIsNone(
                selected.library_for(lambda _: True).find(line_id, text_hash)
            )
            self.assertIsNone(
                discover_prepared_audio(story_index=story)
                .for_settings(AppSettings(game_window_title="Synthetic Game"))
                .store.line_for_id(line_id)
            )

    def test_pack_without_recordings_retains_original_speech_on_refresh(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, *_ = write_synthetic_game_pack(
                Path(temporary), include_generated=False
            )
            story = pack.with_name("story-index.jsonl")
            rows = [json.loads(row) for row in story.read_text().splitlines()]
            rows[0].update(game="Reverse: 1999", game_id="reverse1999")
            rows[1].update(
                collection_kind="main_story", source_audio_status="available"
            )
            story.write_text("".join(json.dumps(row) + "\n" for row in rows))
            document = json.loads(pack.read_bytes())
            document["game"]["id"] = "reverse1999"
            document["components"]["story_index"]["sha256"] = sha256_file(story)
            pack.write_text(json.dumps(document))
            settings = apply_game_pack(AppSettings(), pack)
            snapshot = discover_prepared_audio(game_pack=pack, story_index=story)
            self.assertEqual(len(snapshot.catalogs), 1)
            self.assertFalse(snapshot.sources)
            with patch(
                "vntts.reading.content.pack._bound_component",
                side_effect=AssertionError("Unchanged pack should be reused"),
            ):
                refreshed = discover_prepared_audio(
                    game_pack=pack,
                    story_index=story,
                    previous=snapshot,
                    revalidate_previous=True,
                )
            selected = refreshed.for_settings(settings)
            self.assertIs(selected.catalogs[0], snapshot.catalogs[0])
            self.assertTrue(selected.store.line_for_id(line_id).has_original_speech)
            pack.with_name("voice-manifest.json").write_text("{}")
            invalidated = discover_prepared_audio(
                game_pack=pack,
                story_index=story,
                previous=refreshed,
                revalidate_previous=True,
            )
            self.assertIsNone(
                invalidated.for_settings(settings).store.line_for_id(line_id)
            )

    def test_refresh_removes_recordings_when_pack_keeps_only_dialogue(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _ = write_synthetic_game_pack(
                Path(temporary)
            )
            previous = discover_prepared_audio(game_pack=pack)
            self.assertIsNotNone(
                previous.library_for(lambda _: True).find(line_id, text_hash)
            )
            document = json.loads(pack.read_bytes())
            del document["components"]["generated_audio"]
            pack.write_text(json.dumps(document))
            selected = discover_prepared_audio(
                game_pack=pack, previous=previous, revalidate_previous=True
            ).for_settings(AppSettings(game_pack=str(pack)))
            self.assertIsNotNone(selected.store.line_for_id(line_id))
            self.assertIsNone(
                selected.library_for(lambda _: True).find(line_id, text_hash)
            )

    def test_archived_pack_does_not_authorize_skipping_an_unbound_original(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pack, line_id, *_ = write_synthetic_game_pack(
                root / "selected", pack_game_id="reverse1999", main_story_original=True
            )
            story = pack.with_name("story-index.jsonl")
            store, _ = store_with_pack_copies(root, pack, games=("reverse1999",))
            inventory = None
            for binding in (None, pack, None):
                settings = AppSettings(
                    story_index=str(story), game_pack=str(binding) if binding else None
                )
                inventory = discover_prepared_audio(
                    store,
                    story_index=story,
                    game_pack=binding,
                    previous=inventory,
                    revalidate_previous=True,
                )
                selected = inventory.for_settings(settings)
                self.assertEqual(
                    selected.store.line_for_id(line_id).has_original_speech,
                    bool(binding),
                )

    def test_explicit_story_gains_and_loses_the_selected_pack_identity(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, *_ = write_synthetic_game_pack(Path(temporary))
            story = pack.with_name("story-index.jsonl")
            settings = AppSettings(story_index=str(story))
            previous = None
            for binding, game_id in ((None, ""), (pack, "synthetic-game"), (None, "")):
                previous = discover_prepared_audio(
                    game_pack=binding,
                    story_index=story,
                    previous=previous,
                    revalidate_previous=True,
                )
                selected = previous.for_settings(settings)
                self.assertEqual(selected.catalogs[0].game_id, game_id)
                self.assertIsNotNone(selected.store.line_for_id(line_id))

    def test_explicit_binding_accepts_both_paths_to_the_same_directory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(root / "pack")
            alias = root / "alias"
            symlink_or_skip(alias, pack.parent, target_is_directory=True)
            alias_pack = alias / pack.name
            for found, selected in ((pack, alias_pack), (alias_pack, pack)):
                with self.subTest(found=found, selected=selected):
                    story = selected.with_name("story-index.jsonl")
                    by_pack = AppSettings(game_pack=str(selected))
                    by_story = AppSettings(story_index=str(story))
                    for index in (None, story):
                        snapshot = discover_prepared_audio(
                            game_pack=found, story_index=index
                        )
                        self.assertEqual(snapshot.sources[0].pack_manifest, found)
                        for settings in (by_pack, by_story):
                            self.assertIsNotNone(
                                snapshot.for_settings(settings).store.line_for_id(
                                    line_id
                                )
                            )

                    catalog = open_reading_catalog(found.with_name("story-index.jsonl"))
                    catalog_only = PreparedAudioSnapshot(catalogs=(catalog,))
                    self.assertEqual(
                        catalog_only.for_settings(by_story).catalogs, (catalog,)
                    )

    def test_new_import_is_discovered_without_watching_admitted_story_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "synthetic").mkdir()
            snapshot = discover_prepared_audio(catalog_root=root)
            self.assertFalse(snapshot.changed())
            _pack, line_id, _text, _hash, _wav = write_synthetic_game_pack(
                root / "synthetic" / "synthetic"
            )
            story = root / "synthetic" / "synthetic" / "story-index.jsonl"
            rows = [json.loads(row) for row in story.read_text().splitlines()]
            rows[0]["game_id"] = "synthetic-game"
            story.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertTrue(snapshot.changed())
            refreshed = discover_prepared_audio(catalog_root=root, previous=snapshot)
            self.assertIsNotNone(refreshed.store.line_for_id(line_id))
            story_index = refreshed.catalogs[0].story_index
            self.assertNotIn(story_index, dict(refreshed.watched_paths))

    def test_unchanged_setup_reuses_admitted_pack_and_catalog(self):
        with TemporaryDirectory() as temporary:
            pack, *_ = write_synthetic_game_pack(Path(temporary), include_sequence=True)
            previous = discover_prepared_audio(game_pack=pack)
            with patch(
                "vntts.reading.content.pack._bound_component",
                side_effect=AssertionError("unchanged pack readmitted"),
            ):
                refreshed = discover_prepared_audio(
                    game_pack=pack, previous=previous, revalidate_previous=True
                )
            self.assertIs(refreshed.sources[0], previous.sources[0])
            self.assertEqual(refreshed.catalogs, previous.catalogs)

    def test_same_pack_with_new_game_identity_reclassifies_unchanged_lines(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, *_ = write_synthetic_game_pack(
                Path(temporary), main_story_original=True
            )
            previous = discover_prepared_audio(game_pack=pack)
            for game in ("reverse1999", "synthetic-game"):
                document = json.loads(pack.read_bytes())
                document["game"]["id"] = game
                pack.write_text(json.dumps(document))
                previous = discover_prepared_audio(
                    game_pack=pack, previous=previous, revalidate_previous=True
                )
                self.assertEqual(previous.sources[0].game_id, game)
                line = previous.store.line_for_id(line_id)
                self.assertEqual(line.has_original_speech, game == "reverse1999")

    def test_changed_pack_components_cannot_reuse_admitted_source(self):
        for component in ("pack", "story", "voices", "plan", "generated"):
            with self.subTest(component=component), TemporaryDirectory() as temporary:
                root = Path(temporary)
                pack, *_ = write_synthetic_game_pack(root, include_sequence=True)
                previous = discover_prepared_audio(game_pack=pack)
                source = previous.sources[0]
                binding = json.loads(pack.read_text())["components"]
                path = {
                    "pack": pack,
                    "story": source.story_index,
                    "voices": source.voice_manifest,
                    "plan": root / binding["live_sequence_plan"]["path"],
                    "generated": source.library.manifest_path,
                }[component]
                path.write_bytes(path.read_bytes() + b"\n")
                refreshed = discover_prepared_audio(
                    game_pack=pack, previous=previous, revalidate_previous=True
                )
                if component == "pack":
                    self.assertIsNot(refreshed.sources[0], source)
                elif component == "plan":
                    self.assertIsNone(refreshed.sources[0].context_plan)
                else:
                    self.assertFalse(refreshed.sources)

    def test_closed_catalog_owner_is_reopened_instead_of_reused(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, *_ = write_synthetic_game_pack(root)
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.get_local_data_directory",
                    return_value=root,
                ),
            ):
                previous = discover_prepared_audio(game_pack=pack)
                previous.sources[0].store.catalog.close()
                refreshed = discover_prepared_audio(game_pack=pack, previous=previous)
                with refreshed.sources[0].store.catalog:
                    self.assertIsNot(
                        refreshed.sources[0].store, previous.sources[0].store
                    )
                    self.assertTrue(refreshed.store.has_dialogue)

    def test_hot_refresh_does_not_readmit_changed_metadata_by_restamping_it(self):
        with TemporaryDirectory() as temporary:
            pack, *_ = write_synthetic_game_pack(Path(temporary))
            previous = discover_prepared_audio(game_pack=pack)
            story = previous.sources[0].story_index
            story.write_bytes(story.read_bytes() + b"\n")
            retained = discover_prepared_audio(game_pack=pack, previous=previous)
            self.assertIs(retained.sources[0], previous.sources[0])
            self.assertEqual(retained.metadata_signatures, previous.metadata_signatures)
            refreshed = discover_prepared_audio(
                game_pack=pack, previous=retained, revalidate_previous=True
            )
            self.assertFalse(refreshed.sources)

    def test_setup_rechecks_component_links_instead_of_reusing_archive(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, *_ = write_synthetic_game_pack(root)
            previous = discover_prepared_audio(game_pack=pack)
            source = previous.sources[0]
            voices = source.voice_manifest
            saved = voices.with_suffix(".saved")
            voices.rename(saved)
            symlink_or_skip(voices, saved)
            refreshed = discover_prepared_audio(
                game_pack=pack, previous=previous, revalidate_previous=True
            )
            self.assertFalse(refreshed.sources)

    def test_new_catalog_entries_with_unchanged_directory_timestamps(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            provider = root / "synthetic"
            directory = provider / provider.name
            directory.mkdir(parents=True)
            stamps = {path: path.stat() for path in (root, provider, directory)}
            snapshot = discover_prepared_audio(catalog_root=root)
            (directory / "story-index.jsonl").touch()
            original_stat = Path.stat

            def fixed_stat(path, *args, **kwargs):
                if path in stamps:
                    return stamps[path]
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", fixed_stat):
                self.assertTrue(snapshot.changed())

    def test_pack_playback_does_not_poll_its_admitted_manifest(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            source = snapshot.sources[0]
            library = snapshot.library_for(lambda _entry: True)
            with patch(
                "vntts.generated_audio._manifest_signature",
                side_effect=AssertionError("admitted pack manifest polled"),
            ):
                self.assertTrue(library.has_entry(line_id, text_hash))
                self.assertTrue(source.library.has_entry(line_id, text_hash))
                self.assertIsNotNone(library.reserve(line_id, text_hash).load()[0])
                self.assertIsNotNone(source.library.reserve(line_id, text_hash))
                self.assertIsNotNone(library.find(line_id, text_hash))
                self.assertIsNone(source.library.find_live_fallback(line_id, text_hash))
                self.assertIsNone(
                    source.library.find_audio_event_omission(line_id, text_hash)
                )

    def test_portable_pack_discovery_never_audits_wavs(self):
        with TemporaryDirectory() as temporary:
            original = Path(temporary) / "original"
            original.mkdir()
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(original)
            moved = Path(temporary) / "moved"
            shutil.move(original, moved)

            def read_metadata(path):
                self.assertNotEqual(Path(path).suffix, ".wav")
                return read_regular_bytes(path)

            with (
                patch("vntts.game_pack.import_game_pack", side_effect=AssertionError),
                patch(
                    "vntts.path_safety.read_regular_bytes",
                    side_effect=read_metadata,
                ),
            ):
                snapshot = discover_prepared_audio(game_pack=moved / pack.name)
            self.assertEqual(len(snapshot.sources), 1)
            self.assertEqual(snapshot.sources[0].game_id, "synthetic-game")
            self.assertIsNotNone(snapshot.store.line_for_id(line_id))
            library = snapshot.library_for(lambda entry: True)
            self.assertIsNotNone(library.find(line_id, text_hash))

    def test_configured_story_and_manifest_work_without_job_catalog(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(root)
            document = json.loads(pack.read_text())
            snapshot = discover_prepared_audio(
                story_index=root / document["components"]["story_index"]["path"],
                generated_audio_manifest=root / "generated-audio.json",
            )
            self.assertIsNotNone(
                snapshot.library_for(lambda entry: True).find(line_id, text_hash)
            )

    def test_incompatible_archive_voice_is_not_played(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(root)
            snapshot = discover_prepared_audio(game_pack=pack)
            library = snapshot.library_for(lambda entry: False)
            with patch.object(
                GeneratedAudioLibrary, "find_with_preflight", side_effect=AssertionError
            ):
                self.assertFalse(library.has_entry(line_id, text_hash))
                self.assertIsNone(library.reserve(line_id, text_hash))
                self.assertIsNone(library.find(line_id, text_hash))
            self.assertFalse(library.runtime_progress)

    def test_legacy_recordings_need_no_story_lookup_to_reject_automatic_playback(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pack, key, _, digest, wav = write_synthetic_game_pack(root / "legacy")
            snapshot = discover_prepared_audio(game_pack=pack)
            source = snapshot.sources[0]
            current = CurrentVoiceSnapshot.capture(
                VoiceLibrary(root / "voices"), AppSettings()
            )
            with patch.object(
                source.store, "line_for_id", side_effect=AssertionError("story lookup")
            ):
                library = snapshot.library_for(current)
                self.assertEqual(list(library.iter_entries()), [])
                self.assertFalse(library.has_entry(key, digest))
                self.assertIsNone(library.reserve(key, digest))
                self.assertEqual(
                    library.find_with_preflight(key, digest),
                    (None, "generated-audio-no-compatible-recording"),
                )
            self.assertEqual(source.library.find(key, digest).audio_path, wav)

    def test_legacy_take_still_counts_for_ambiguous_speakers_and_original_speech(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            voices = VoiceLibrary(root / "voices")
            pack, key, _, digest, _ = write_synthetic_game_pack(root / "legacy")
            legacy = discover_prepared_audio(game_pack=pack).sources[0]
            pack, *_ = self._recorded_pack(
                root / "new", voices, "pocket-tts", "pocket-tts:english:revision"
            )
            current = discover_prepared_audio(game_pack=pack).sources[0]
            active = CurrentVoiceSnapshot.capture(
                voices, AppSettings(speech_backend="pocket-tts")
            )
            line = legacy.store.line_for_id(key)
            for other, eligible in (
                (line, True),
                (replace(line, speaker="Bea"), False),
                (
                    replace(
                        line,
                        source_audio_authoritative=True,
                        source_audio_status="available",
                        source_audio_completeness="full",
                        source_audio_duration_seconds=1.0,
                    ),
                    False,
                ),
            ):
                old = replace(legacy, store=MemoryDialogueStore((other,)))
                for sources in ((old, current), (current, old)):
                    library = PreparedAudioSnapshot(sources).library_for(active)
                    reference = library.reserve(key, digest)
                    self.assertEqual(reference is not None, eligible)
                    if eligible:
                        self.assertEqual(reference.manifest_root, pack.parent)

    def test_removed_reference_skips_the_story_but_other_roles_do_not_authorize_it(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            voices = VoiceLibrary(root / "voices")
            pack, key, _, digest, _ = self._recorded_pack(
                root / "pack", voices, "pocket-tts", "pocket-tts:english:revision"
            )
            snapshot = discover_prepared_audio(game_pack=pack)
            settings = AppSettings(speech_backend="pocket-tts")
            previous = CurrentVoiceSnapshot.capture(voices, settings)
            self.assertTrue(snapshot.library_for(previous).has_entry(key, digest))
            voices.select("Ada", route="narrator")
            changed = CurrentVoiceSnapshot.capture(voices, settings, previous)
            with patch.object(
                snapshot.sources[0].store,
                "line_for_id",
                side_effect=AssertionError("story lookup"),
            ):
                self.assertFalse(snapshot.library_for(changed).has_entry(key, digest))

            reference = voices.discover("Bea", pack.parent / "voices" / "ada.wav")
            voices.select("Bea", route="voice", source_sha256s=(reference.sha256,))
            other = CurrentVoiceSnapshot.capture(voices, settings, changed)
            entry = snapshot.sources[0].library.index.entries[0]
            self.assertTrue(other.may_match(entry, None))
            self.assertFalse(snapshot.library_for(other).has_entry(key, digest))

    def test_unchanged_canonical_lines_reuse_audio_across_catalog_revisions(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            newer = replace(source, content_sha256="f" * 64)
            snapshot = PreparedAudioSnapshot((source, newer))
            self.assertEqual(
                [row.line_id for row in snapshot.store.iter_rows()], [line_id]
            )
            self.assertIsNotNone(snapshot.store.line_for_id(line_id))
            self.assertIsNotNone(
                snapshot.library_for(lambda entry: True).find(line_id, text_hash)
            )
            self.assertEqual(
                len(snapshot.for_settings(AppSettings(game_pack=str(pack))).sources), 2
            )

    def test_conflicting_canonical_speakers_never_share_a_generated_route(self):
        with TemporaryDirectory() as temporary:
            pack, line_id, _text, text_hash, _wav = write_synthetic_game_pack(
                Path(temporary)
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            dialogue = replace(
                next(source.store.iter_rows()), speaker="Different speaker"
            )
            other = replace(source, store=MemoryDialogueStore((dialogue,)))
            snapshot = PreparedAudioSnapshot((source, other))
            self.assertIsNone(snapshot.store.line_for_id(line_id))
            self.assertFalse(
                snapshot.library_for(lambda entry: True).has_entry(line_id, text_hash)
            )
            self.assertIsNone(
                snapshot.library_for(lambda entry: True).reserve(line_id, text_hash)
            )

    def test_current_speaker_replaces_archived_recording_for_unchanged_text(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            voices = VoiceLibrary(root / "library")
            provider, model = "pocket-tts", "pocket-tts:english:revision"
            pack, line_id, text, text_hash, _wav = self._recorded_pack(
                root / "old", voices, provider, model
            )
            old = discover_prepared_audio(game_pack=pack).sources[0]
            pack, _, _, _, wav = self._recorded_pack(
                root / "corrected", voices, provider, model, narrator_speaker="alba"
            )
            corrected = discover_prepared_audio(game_pack=pack).sources[0]
            catalog = open_reading_catalog(corrected.story_index, game_id=old.game_id)
            current_voices = CurrentVoiceSnapshot.capture(
                voices, AppSettings(speech_backend=provider, narrator_speaker="alba")
            )
            self.assertTrue(
                PreparedAudioSnapshot((old,))
                .library_for(current_voices)
                .has_entry(line_id, text_hash)
            )
            snapshot = PreparedAudioSnapshot((old,), catalogs=(catalog,))
            library = snapshot.library_for(current_voices)
            self.assertFalse(library.has_entry(line_id, text_hash))
            self.assertIsNone(library.reserve(line_id, text_hash))
            self.assertEqual(snapshot.store.line_for_id(line_id).speaker, "Narrator")
            live = Mock()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                DialogueMatcher(snapshot.store),
                audio_output=FakeAudioOutput(),
            )
            self.assertIsInstance(
                backend.prepare_route("Narrator", text, line_id=line_id),
                LiveTTSRoute,
            )
            live.prepare_playback.assert_called_once_with("Narrator", text)

            for sources in ((old, corrected), (corrected, old)):
                with self.subTest(old_first=sources[0] is old):
                    library = replace(snapshot, sources=sources).library_for(
                        current_voices
                    )
                    reference = library.reserve(line_id, text_hash)
                    self.assertIsNotNone(reference)
                    self.assertEqual(reference.manifest_root, pack.parent)
                    audio = library.find(line_id, text_hash)
                    self.assertIsNotNone(audio)
                    self.assertEqual(audio.audio_path, wav)
                    self.assertEqual(audio.voice_character, "Narrator")

    def test_malformed_schema_version_does_not_hide_other_archived_packs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, *_ = write_synthetic_game_pack(root / "assets")
            store, (bad, good) = store_with_pack_copies(root, pack)
            document = json.loads(bad.read_text())
            for version in ([1], True, 2.0):
                with self.subTest(version=version):
                    document["schema_version"] = version
                    bad.write_text(json.dumps(document))
                    warnings = []
                    snapshot = discover_prepared_audio(store, warn=warnings.append)
                    self.assertEqual(
                        [source.pack_manifest for source in snapshot.sources], [good]
                    )
                    self.assertIn("Unsupported prepared game pack", " ".join(warnings))

    def test_changed_component_binding_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, _line_id, _text, _text_hash, _wav = write_synthetic_game_pack(root)
            (root / "generated-audio.json").write_text("{}")
            warnings = []
            snapshot = discover_prepared_audio(game_pack=pack, warn=warnings.append)
            self.assertFalse(snapshot.sources)
            self.assertTrue(warnings)

    def test_escaping_component_binding_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, _line_id, _text, _text_hash, _wav = write_synthetic_game_pack(root)
            document = json.loads(pack.read_text())
            document["components"]["story_index"]["path"] = "../story.jsonl"
            pack.write_text(json.dumps(document))
            self.assertFalse(discover_prepared_audio(game_pack=pack).sources)


if __name__ == "__main__":
    unittest.main()

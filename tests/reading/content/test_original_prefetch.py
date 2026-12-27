import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.content_revision import ContentRevision
from vntts.controller import AppController
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.dialogue_search import MemoryDialogueStore
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.recordings import PreparedAudioSource
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.prepared_audio import PreparedAudioSelection


class OriginalPrefetchTests(unittest.TestCase):
    def setUp(self):
        self.app = AppController(status_handler=Mock(), error_handler=Mock())
        self.reader = self.app.live_reader = self.running_reader()
        self.request = self.enterContext(
            patch.object(self.app.reading_content, "request_originals")
        )
        self.unvoiced = ChapterDialogue(
            "game:1", "chapter", 1, "Narrator", "She looked around.", "unvoiced-hash"
        )
        self.original = ChapterDialogue(
            "game:2",
            "chapter",
            2,
            "Ada",
            "Come this way.",
            "original-hash",
            source_audio_status="available",
            source_audio_id="original-voice",
            source_audio_main_story=True,
        )

    def tearDown(self):
        self.app.error_handler.assert_not_called()

    def running_reader(self):
        reader = AutoAdvanceFakeFrameHarness().reader
        capture = reader.workers.capture_future = Future()
        self.addCleanup(capture.set_result, None)
        return reader

    def catalog(self, *rows, game_id="game", revision="current"):
        content = Mock(
            spec=ContentRevision,
            source_path=Path(game_id) / revision / "story-index.jsonl",
            source_sha256=revision,
        )
        return ReadingCatalog(game_id, game_id, content, MemoryDialogueStore(rows))

    def admit(self, *catalogs, sources=()):
        snapshot = PreparedAudioSnapshot(sources=sources, catalogs=catalogs)
        matcher = DialogueMatcher(snapshot.store)
        self.app.prepared_audio.current = PreparedAudioSelection(
            snapshot, snapshot, Mock(spec=CurrentVoiceSnapshot), None, matcher
        )
        self.app.dialogue_matcher = matcher

    def prefetch_from_unvoiced(self):
        observed = self.app.dialogue_matcher.line_for_id(self.unvoiced.line_id)
        self.assertIsNotNone(observed)
        self.app.audio_routing.request_original(observed)

    def assert_prefetched(self, catalog):
        self.request.assert_called_once_with(
            catalog,
            self.unvoiced.chapter,
            self.reader.stop_event,
            self.app.status_handler,
        )

    def test_unvoiced_observation_prefetches_untimed_original_in_its_chapter(self):
        owner = self.catalog(self.unvoiced, self.original)
        self.admit(owner)

        self.prefetch_from_unvoiced()

        self.assert_prefetched(owner)

    def test_unbound_story_does_not_read_the_chapter_for_game_audio(self):
        matcher = self.app.dialogue_matcher = DialogueMatcher(
            (self.unvoiced, self.original)
        )
        with patch.object(
            matcher.store, "chapter_rows", wraps=matcher.store.chapter_rows
        ) as chapter:
            self.prefetch_from_unvoiced()
            self.admit()
            self.app.dialogue_matcher = matcher
            self.prefetch_from_unvoiced()
            chapter.assert_not_called()
        self.request.assert_not_called()

    def test_catalog_lookup_leaves_navigation_available_to_other_threads(self):
        owner = self.catalog(self.unvoiced, self.original)
        self.admit(owner)
        lookup = owner.store.untimed_original_ids

        def available():
            lock = self.app.navigation.lock
            if not lock.acquire(blocking=False):
                return False
            lock.release()
            return True

        with ThreadPoolExecutor(max_workers=1) as pool:

            def check_unlocked(chapter):
                self.assertTrue(pool.submit(available).result())
                return lookup(chapter)

            with patch.object(
                owner.store, "untimed_original_ids", side_effect=check_unlocked
            ):
                self.prefetch_from_unvoiced()
        self.assert_prefetched(owner)

    def test_matching_pack_timing_satisfies_the_untimed_catalog_original(self):
        owner = self.catalog(self.unvoiced, self.original)
        timed = replace(
            self.original,
            source_audio_completeness="full",
            source_audio_authoritative=True,
            source_audio_duration_seconds=1.25,
        )
        pack = PreparedAudioSource(
            owner.game_id,
            "pack",
            Path("pack/story-index.jsonl"),
            MemoryDialogueStore((timed,)),
            Mock(spec=GeneratedAudioLibrary),
        )
        self.admit(owner, sources=(pack,))
        self.assertIs(self.app.dialogue_matcher.line_for_id(timed.line_id), timed)

        with patch.object(
            owner.store, "untimed_original_ids", wraps=owner.store.untimed_original_ids
        ) as candidates:
            self.prefetch_from_unvoiced()
            self.prefetch_from_unvoiced()
            candidates.assert_called_once_with(self.unvoiced.chapter)
            self.request.assert_not_called()
            # A sequence can instead be bound to the unpacked story alone.
            self.app.dialogue_matcher = DialogueMatcher(owner.store)
            self.prefetch_from_unvoiced()
            self.assert_prefetched(owner)

    def test_interrupted_chapter_lookup_is_retried_on_restart(self):
        owner = self.catalog(self.unvoiced, self.original)
        self.admit(owner)

        def interrupted(_chapter):
            self.reader.stop_event.set()
            return iter(())

        with patch.object(owner.store, "untimed_original_ids", side_effect=interrupted):
            self.prefetch_from_unvoiced()
        self.request.assert_not_called()
        self.reader = self.app.live_reader = self.running_reader()
        self.prefetch_from_unvoiced()
        self.assert_prefetched(owner)

    def test_same_chapter_id_in_another_game_does_not_trigger_prefetch(self):
        owner = self.catalog(self.unvoiced)
        other = self.catalog(
            replace(self.original, line_id="other-game:2"), game_id="other-game"
        )
        self.admit(owner, other)

        self.prefetch_from_unvoiced()

        self.request.assert_not_called()

    def test_republished_line_prefetches_from_the_current_catalog(self):
        old = self.catalog(self.unvoiced, self.original, revision="old")
        current_line = replace(self.unvoiced)
        current = self.catalog(current_line, replace(self.original))
        self.admit(old, current)
        self.assertIs(
            self.app.dialogue_matcher.line_for_id(current_line.line_id), current_line
        )

        self.prefetch_from_unvoiced()

        self.assert_prefetched(current)

    def test_lookup_cannot_start_work_after_the_reading_owner_changes(self):
        owner = self.catalog(self.unvoiced, self.original)
        lookup = owner.store.untimed_original_ids
        for change in ("reader", "matcher", "snapshot", "restart", "stop"):
            with self.subTest(change=change):
                self.request.reset_mock()
                self.app.live_reader = self.running_reader()
                self.admit(owner)

                def change_owner(chapter):
                    with self.app.navigation.lock:
                        if change == "reader":
                            self.app.live_reader = self.running_reader()
                        elif change == "matcher":
                            self.app.dialogue_matcher = DialogueMatcher()
                        elif change == "snapshot":
                            selection = self.app.prepared_audio.current
                            self.app.prepared_audio.current = replace(
                                selection, snapshot=PreparedAudioSnapshot()
                            )
                        elif change == "restart":
                            self.app.live_reader.workers.stop_event = Event()
                        else:
                            self.assertTrue(self.app.live_reader.stop())
                    return lookup(chapter)

                with patch.object(
                    owner.store, "untimed_original_ids", side_effect=change_owner
                ) as lookup_during_change:
                    self.prefetch_from_unvoiced()

                lookup_during_change.assert_called_once_with(self.unvoiced.chapter)
                self.request.assert_not_called()

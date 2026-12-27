"""Playback and prefetch belong to the visit that started them."""

import unittest
from unittest.mock import Mock

from tests import test_main
from tests.reading.test_live import QueuedExecutor
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.reading.tracking import SpeechChunk


class SequencePlaybackOwnershipTest(unittest.TestCase):
    def setUp(self):
        self.app, self.lines, _ = test_main.MainTest()._sequence_controller()
        self.nav = self.app.navigation
        self.playback = self.nav.playback

    def begin_first_line(self):
        self.nav.cursor.anchor_event("event-1")
        line = self.lines[0]
        chunk = self.playback.accept_chunk(
            SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        )
        self.assertIsNotNone(chunk)
        lease = self.playback.begin(chunk)
        self.assertIsNotNone(lease)
        return chunk, lease

    def reload_and_begin_same_line(self):
        previous = self.nav.cursor.snapshot()
        self.assertTrue(self.nav.load_plan())
        chunk, lease = self.begin_first_line()
        self.assertEqual(self.nav.cursor.snapshot(), previous)
        return chunk, lease

    def enable_prefetch(self):
        backend = Mock()
        backend.name = "test-speech"
        prepared = PreparedPlayback(object(), None, None, None, "test-speech")
        backend.prepare_playback.return_value = prepared
        backend.materialize_prepared.return_value = prepared
        executor = QueuedExecutor()
        self.app.speech_backend = backend
        self.app.speech_executor = executor
        return backend, executor

    def test_completion_from_previous_plan_cannot_finish_current_playback(self):
        _old_chunk, old_lease = self.begin_first_line()
        _new_chunk, new_lease = self.reload_and_begin_same_line()
        playing = self.nav.cursor.snapshot()
        completed = PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live")

        self.assertFalse(self.playback.finish(old_lease, completed))
        self.assertEqual(self.nav.cursor.snapshot(), playing)
        self.assertFalse(self.nav.cursor.can_auto_advance)

        self.assertTrue(self.playback.finish(new_lease, completed))
        self.assertTrue(self.nav.cursor.can_auto_advance)

    def test_admitted_chunk_from_previous_plan_is_no_longer_visible(self):
        reader = test_main.stub_live_reader(active_generation=1)
        old_chunk, _old_lease = self.begin_first_line()
        self.assertTrue(self.playback.visible_occurrence_current(reader, old_chunk))

        new_chunk, _new_lease = self.reload_and_begin_same_line()

        self.assertFalse(self.playback.visible_occurrence_current(reader, old_chunk))
        self.assertTrue(self.playback.visible_occurrence_current(reader, new_chunk))

    def test_prefetch_cancelled_before_start_can_be_scheduled_again(self):
        backend, executor = self.enable_prefetch()
        _chunk, lease = self.begin_first_line()
        successor = self.lines[1]
        cancelled, _, _ = executor.jobs[0]
        self.assertFalse(self.playback.schedule_prefetch(lease, successor))

        self.assertTrue(cancelled.cancel())
        self.assertTrue(self.playback.schedule_prefetch(lease, successor))
        self.assertIs(executor.run_next(), cancelled)
        backend.prepare_playback.assert_not_called()

        executor.run_next().result()
        backend.prepare_playback.assert_called_once_with(
            successor.speaker, successor.text
        )
        backend.materialize_prepared.assert_called_once()

    def test_queued_prefetch_from_previous_plan_cannot_clear_current_deduplication(
        self,
    ):
        backend, executor = self.enable_prefetch()
        _old_chunk, _old_lease = self.begin_first_line()
        _new_chunk, new_lease = self.reload_and_begin_same_line()
        successor = self.lines[1]
        self.assertFalse(self.playback.schedule_prefetch(new_lease, successor))

        old_future = executor.run_next()
        if not old_future.cancelled():
            old_future.result()
        backend.prepare_playback.assert_not_called()
        backend.materialize_prepared.assert_not_called()
        self.assertFalse(self.playback.schedule_prefetch(new_lease, successor))

        executor.run_next().result()
        backend.prepare_playback.assert_called_once_with(
            successor.speaker, successor.text
        )
        backend.materialize_prepared.assert_called_once()

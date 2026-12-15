import unittest
from threading import Event
from unittest.mock import Mock

from vntts.application_lifecycle import (
    ApplicationLifecycle,
    ConfigurationApply,
    QuitPhase,
    ReadingStart,
)
from vntts.player_session import PlayerSessionOwner


class ApplicationLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.lifecycle = ApplicationLifecycle(PlayerSessionOwner(Mock()))

    def test_only_current_start_can_release_controls(self):
        old = self.lifecycle.begin()
        self.lifecycle.reading_start = ReadingStart(old, start_live=True)
        current = self.lifecycle.begin()
        self.assertIsNone(self.lifecycle.take_reading_start())
        self.assertFalse(self.lifecycle.finish(old))
        self.assertTrue(self.lifecycle.busy)
        self.assertTrue(self.lifecycle.finish(current))
        self.assertFalse(self.lifecycle.busy)

    def test_stop_discards_pending_reading_and_invalidates_worker(self):
        generation = self.lifecycle.begin()
        self.lifecycle.reading_start = ReadingStart(generation, start_live=True)
        self.lifecycle.ready = True
        self.lifecycle.begin_stop()
        self.assertFalse(self.lifecycle.is_current(generation))
        self.assertIsNone(self.lifecycle.take_reading_start())
        self.assertFalse(self.lifecycle.busy)
        self.assertFalse(self.lifecycle.ready)

    def test_stop_cannot_displace_settings_or_resume_reading_after_apply(self):
        cancellation = Event()
        generation = self.lifecycle.begin(cancellation)
        self.lifecycle.configuration = ConfigurationApply(
            generation,
            cancellation,
            restart=True,
            refresh_hotkeys=False,
            success_status=None,
            after_apply=Mock(),
        )
        self.assertTrue(self.lifecycle.loading_voice)
        self.assertFalse(self.lifecycle.can_begin_stop)
        self.lifecycle.cancel_continuations()
        self.assertFalse(self.lifecycle.may_resume(generation))
        self.assertFalse(cancellation.is_set())
        self.assertTrue(self.lifecycle.finish(generation))
        self.assertIsNone(self.lifecycle.configuration)
        self.assertFalse(self.lifecycle.loading_voice)
        self.assertTrue(self.lifecycle.can_begin_stop)

    def test_stop_after_completion_revokes_only_the_current_continuation(self):
        generation = self.lifecycle.begin()
        self.assertTrue(self.lifecycle.finish(generation))
        self.assertTrue(self.lifecycle.may_resume(generation))
        self.lifecycle.cancel_continuations()
        self.assertTrue(self.lifecycle.is_current(generation))
        self.assertFalse(self.lifecycle.may_resume(generation))
        replacement = self.lifecycle.begin()
        self.assertTrue(self.lifecycle.finish(replacement))
        self.assertTrue(self.lifecycle.may_resume(replacement))

    def test_quit_waits_for_each_dialog_and_queues_exit_once(self):
        advance = self.lifecycle.advance_quit
        self.assertIs(
            advance(voices_open=True, stories_open=True), QuitPhase.CLOSING_VOICES
        )
        self.assertIsNone(advance(voices_open=True, stories_open=True))
        self.assertFalse(self.lifecycle.stories_close_cancelled())
        self.assertIsNone(
            advance(
                after=QuitPhase.CLOSING_STORIES, voices_open=True, stories_open=False
            )
        )
        self.assertIs(
            advance(
                after=QuitPhase.CLOSING_VOICES, voices_open=False, stories_open=True
            ),
            QuitPhase.CLOSING_STORIES,
        )
        self.assertIs(
            advance(
                after=QuitPhase.CLOSING_STORIES, voices_open=False, stories_open=False
            ),
            QuitPhase.QUEUED,
        )
        self.assertIsNone(advance(voices_open=False, stories_open=False))
        self.assertFalse(self.lifecycle.stories_close_cancelled())

    def test_veto_allows_fresh_actions_without_restoring_autostart(self):
        generation = self.lifecycle.begin()
        self.lifecycle.reading_start = ReadingStart(generation, start_live=True)
        self.lifecycle.advance_quit(voices_open=False, stories_open=True)
        self.assertTrue(self.lifecycle.is_current(generation))
        self.assertFalse(self.lifecycle.may_continue(generation))
        self.assertTrue(self.lifecycle.stories_close_cancelled())
        self.assertTrue(self.lifecycle.may_continue(generation))
        start = self.lifecycle.take_reading_start()
        self.assertFalse(self.lifecycle.may_resume(start.generation))
        self.assertIsNone(self.lifecycle.take_reading_start())

    def test_shutdown_invalidates_callbacks_before_session_teardown(self):
        generation = self.lifecycle.begin()
        self.lifecycle.reading_start = ReadingStart(generation, start_live=True)
        self.lifecycle.advance_quit(voices_open=False, stories_open=True)
        self.assertTrue(self.lifecycle.begin_shutdown())
        self.assertFalse(self.lifecycle.begin_shutdown())
        self.assertFalse(self.lifecycle.stories_close_cancelled())
        self.assertFalse(self.lifecycle.finish(generation))
        self.assertIsNone(self.lifecycle.take_reading_start())
        self.assertIsNone(
            self.lifecycle.advance_quit(
                after=QuitPhase.CLOSING_STORIES, voices_open=False, stories_open=False
            )
        )

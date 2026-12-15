import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Qt, Signal  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from vntts.pregeneration.jobs.failures import PreparationFailure  # noqa: E402
from vntts.pregeneration.ui.failures import PreparationFailuresPanel  # noqa: E402


class Player(QObject):
    errorOccurred = Signal(object, str)
    playbackStateChanged = Signal(object)

    def __init__(self):
        super().__init__()
        self.played = []
        self.playing = False

    def play_bytes(self, payload, source):
        self.played.append(payload)
        self.playing = True
        self.playbackStateChanged.emit(QMediaPlayer.PlaybackState.PlayingState)
        return object()

    def stop(self):
        if self.playing:
            self.playing = False
            self.playbackStateChanged.emit(QMediaPlayer.PlaybackState.StoppedState)


class PreparationFailuresPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.pool = ManualThreadPool()
        self.player = Player()
        self.owner = QWidget()
        self.panel = PreparationFailuresPanel(
            self.owner, thread_pool=self.pool, player=self.player
        )
        self.failure = PreparationFailure(
            "queue",
            "line",
            "Cornerstone",
            "<Literal> & a long phrase. " * 40,
            "Long pause (1.6 s)",
            "Provider detail",
            "available",
            {"created": True},
            acceptance_available=True,
            acceptance_reason="",
            live_fallback=True,
        )
        self.inspector = patch(
            "vntts.pregeneration.ui.failures.inspect_preparation_failures",
            return_value=(self.failure,),
        ).start()
        self.reader = patch(
            "vntts.pregeneration.ui.failures.load_preparation_failure_audio",
            return_value=b"validated WAV",
        ).start()
        self.addCleanup(patch.stopall)
        self.panel.set_input(SimpleNamespace(identity="first"))
        self.owner.show()
        self.panel.refresh()
        self.drain()
        self.panel.toggle.click()
        self.drain()

    def tearDown(self):
        self.panel.stop()
        self.owner.close()
        self.owner.deleteLater()
        self.app.processEvents()

    def drain(self):
        while self.pool.tasks:
            self.pool.run_next()
            self.app.processEvents()

    def test_long_phrase_expands_and_missing_recording_disables_actions(self):
        self.assertEqual(self.panel.phrase.toPlainText(), self.failure.text)
        self.assertTrue(self.panel.phrase.isVisible())
        self.assertTrue(self.panel.play.isEnabled())
        self.panel.set_saved_fallbacks(frozenset({self.failure.line_id}))
        self.assertTrue(self.panel.use_recording.isEnabled())
        for state in ("not_created", "unavailable"):
            self.inspector.return_value = (
                replace(self.failure, audio_status=state, acceptance_available=False),
            )
            self.panel.refresh()
            self.drain()
            self.assertIn("No recording is available", self.panel.impact.text())
            self.assertTrue(self.panel.play.isHidden())
            self.assertTrue(self.panel.use_recording.isHidden())
            self.assertFalse(self.panel.play.isEnabled())
            self.assertFalse(self.panel.use_recording.isEnabled())

    def test_text_mismatch_shows_recognized_speech_beside_playback(self):
        flagged = replace(
            self.failure,
            text="But not me.",
            reason="Possible text mismatch",
            recognized_speech="Some other phrase.",
        )
        self.inspector.return_value = (flagged,)
        self.panel.refresh()
        self.drain()
        self.assertEqual(
            self.panel.phrase.toPlainText(),
            "Dialogue\tBut not me.\nRecognized\tSome other phrase.",
        )
        self.assertTrue(self.panel.phrase.isVisible())
        self.assertTrue(self.panel.play.isEnabled())

    def test_review_distinguishes_live_speech_pending_and_listen_only(self):
        cutoff = replace(
            self.failure,
            queue_id="cut",
            line_id="second",
            acceptance_available=False,
            acceptance_reason="The recording was cut short.",
        )
        pending = replace(
            self.failure,
            queue_id="waiting",
            live_fallback=False,
            audio_status="not_created",
            acceptance_available=False,
        )
        self.inspector.return_value = (self.failure, cutoff, pending)
        self.panel.refresh()
        self.drain()
        self.assertIn("2 lines need live speech", self.panel.summary.text())
        self.assertIn("1 pending", self.panel.summary.text())
        self.assertTrue(self.panel.use_recording.isHidden())
        self.panel.set_saved_fallbacks(frozenset({self.failure.line_id}))
        self.assertEqual(
            [self.panel.table.item(i, 3).text() for i in range(3)],
            ["Can use", "Listen only", "Unavailable"],
        )
        self.panel.table.selectRow(1)
        self.assertIn(cutoff.acceptance_reason, self.panel.impact.text())
        self.assertTrue(self.panel.play.isVisible())
        self.assertTrue(self.panel.use_recording.isHidden())
        self.inspector.return_value = (cutoff, pending)
        self.panel.refresh()
        self.drain()
        self.assertEqual(self.panel.table.currentRow(), 0)
        self.assertIn(cutoff.acceptance_reason, self.panel.impact.text())
        self.panel.table.selectRow(1)
        self.assertIn("may wait", self.panel.impact.text())
        self.assertTrue(self.panel.play.isHidden())

    def test_inspection_failure_returns_to_chapters_and_offers_reload(self):
        self.inspector.side_effect = OSError("Temporary error")
        self.panel.refresh()
        self.drain()
        self.assertTrue(self.panel.reload.isVisible())
        self.assertFalse(self.panel.toggle.isChecked())
        self.assertTrue(self.panel.body.isHidden())
        self.assertFalse(self.panel.play.isEnabled())
        self.inspector.side_effect = None
        self.panel.reload.click()
        self.drain()
        self.assertTrue(self.panel.reload.isHidden())
        self.assertTrue(self.panel.toggle.isVisible())
        self.assertEqual(self.panel.failures, (self.failure,))

    def test_use_is_limited_to_live_lines_in_the_saved_pack(self):
        self.panel.set_saved_fallbacks(frozenset({"another"}))
        self.assertTrue(self.panel.use_recording.isHidden())
        self.panel.set_saved_fallbacks(frozenset({self.failure.line_id}))
        self.assertTrue(self.panel.use_recording.isVisible())
        self.assertIn("Check lines", self.panel.summary.text())
        self.panel.toggle.click()
        self.assertIn(
            "1 recording could replace live speech", self.panel.summary.text()
        )
        self.panel.toggle.click()
        self.drain()
        self.inspector.return_value = (replace(self.failure, live_fallback=False),)
        self.panel.refresh()
        self.drain()
        self.assertTrue(self.panel.use_recording.isHidden())
        self.assertEqual(self.panel.table.item(0, 3).text(), "Listen only")
        self.assertIn("may wait", self.panel.impact.text())

    def test_retake_uses_only_checked_live_lines_not_the_focused_row(self):
        other = replace(self.failure, queue_id="other", line_id="other")
        pending = replace(
            self.failure, queue_id="pending", line_id="pending", live_fallback=False
        )
        self.inspector.return_value = (self.failure, other, pending)
        self.panel.refresh()
        self.drain()
        self.panel.set_saved_fallbacks(frozenset({"line", "other", "pending"}))
        requested = Mock()
        self.panel.retakesRequested.connect(requested)
        self.assertTrue(self.panel.retake.isHidden())
        self.panel.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        self.panel.table.selectRow(1)
        self.panel.retake.click()
        requested.assert_called_once_with((self.failure,))
        self.assertIsNone(
            self.panel.table.item(2, 0).data(Qt.ItemDataRole.CheckStateRole)
        )
        self.panel.table.item(1, 0).setCheckState(Qt.CheckState.Checked)
        self.panel.retake.click()
        requested.assert_called_with((self.failure, other))
        self.panel.set_saved_fallbacks(None)
        self.assertTrue(self.panel.retake.isHidden())

    def test_accepting_middle_recording_moves_to_next_issue(self):
        self.panel.set_saved_fallbacks(frozenset({self.failure.line_id}))
        first = replace(self.failure, queue_id="first", line_id="first")
        last = replace(self.failure, queue_id="last", line_id="last", text="Last.")
        self.inspector.return_value = (first, self.failure, last)
        self.panel.refresh()
        self.drain()
        self.panel.table.selectRow(1)
        with patch(
            "vntts.pregeneration.ui.failures.accept_preparation_failure"
        ) as accept:
            self.panel.use_recording.click()
            self.inspector.return_value = (first, last)
            self.drain()
        accept.assert_called_once_with(self.panel.generation_input, self.failure)
        self.assertEqual(self.panel.table.currentRow(), 1)
        self.assertEqual(self.panel.phrase.toPlainText(), "Last.")

    def test_stale_recording_is_rechecked_without_accepting_anything(self):
        self.panel.set_saved_fallbacks(frozenset({self.failure.line_id}))
        accepted = Mock()
        self.panel.recordingAccepted.connect(accepted)
        with patch(
            "vntts.pregeneration.ui.failures.accept_preparation_failure",
            side_effect=ValueError("Failed audio checksum changed"),
        ):
            self.panel.use_recording.click()
            self.assertFalse(self.panel.table.isEnabled())
            self.inspector.return_value = (
                replace(
                    self.failure, audio_status="unavailable", acceptance_available=False
                ),
            )
            self.drain()
        accepted.assert_not_called()
        self.assertTrue(self.panel.table.isEnabled())
        self.assertIn("No recording is available", self.panel.impact.text())
        self.assertTrue(self.panel.use_recording.isHidden())

    def test_accept_uses_selected_recording_and_refreshes(self):
        self.panel.set_saved_fallbacks(frozenset({self.failure.line_id}))
        accepted = Mock()
        self.panel.recordingAccepted.connect(accepted)
        with patch(
            "vntts.pregeneration.ui.failures.accept_preparation_failure"
        ) as accept:
            self.panel.use_recording.click()
            self.assertFalse(self.panel.use_recording.isEnabled())
            self.inspector.return_value = ()
            self.drain()
        accept.assert_called_once_with(self.panel.generation_input, self.failure)
        accepted.assert_called_once_with(self.failure.line_id)
        self.assertTrue(self.panel.isHidden())

    def test_playback_uses_validated_bytes_and_collapse_stops_it(self):
        self.panel.play.click()
        self.assertTrue(self.panel.play.isEnabled())
        self.assertEqual(self.panel.play.property("playbackState"), "preparing")
        self.drain()
        self.assertEqual(self.player.played, [b"validated WAV"])
        self.assertEqual(self.panel.play.property("playbackState"), "playing")
        self.panel.toggle.click()
        self.assertFalse(self.player.playing)

    def test_loading_remains_preparing_until_player_starts_and_primary_stops(self):
        self.player.play_bytes = Mock(return_value=object())
        caption = self.panel.play.text()
        size = self.panel.play.sizeHint()
        self.panel.play.click()
        self.drain()
        self.assertEqual(self.panel.play.property("playbackState"), "preparing")
        self.player.playing = True
        self.player.playbackStateChanged.emit(QMediaPlayer.PlaybackState.PlayingState)
        self.assertEqual(self.panel.play.property("playbackState"), "playing")
        self.assertEqual(self.panel.play.text(), caption)
        self.assertEqual(self.panel.play.sizeHint(), size)
        self.panel.play.click()
        self.assertFalse(self.player.playing)
        self.assertEqual(self.panel.play.property("playbackState"), "idle")

    def test_primary_cancels_wait_for_reading_stop_and_rejects_late_start(self):
        starts = []
        self.panel.before_playback = starts.append
        self.panel.play.click()
        self.assertEqual(self.panel.play.property("playbackState"), "preparing")
        self.panel.play.click()
        starts[0]()
        self.drain()
        self.assertEqual(self.player.played, [])
        self.assertEqual(self.panel.play.property("playbackState"), "idle")

    def test_rejected_playback_clears_preparing_and_preserves_player_error(self):
        for player_error in (None, "Device disconnected"):
            with self.subTest(player_error=player_error):

                def reject(_payload, *, source):
                    if player_error is not None:
                        self.player.errorOccurred.emit(object(), player_error)
                    return None

                self.player.play_bytes = Mock(side_effect=reject)
                self.panel.play.click()
                self.drain()
                self.assertEqual(self.panel.play.property("playbackState"), "idle")
                self.assertIn(
                    "Unable to play this recording",
                    self.panel.notice.label.text(),
                )

    def test_old_read_cannot_play_after_input_changes(self):
        self.panel.play.click()
        self.panel.set_input(SimpleNamespace(identity="second"))
        self.drain()
        self.assertEqual(self.player.played, [])
        self.assertTrue(self.panel.isHidden())

    def test_deferred_reading_stop_cannot_play_after_hide(self):
        self.panel.before_playback = Mock()
        self.panel.play.click()
        start = self.panel.before_playback.call_args.args[0]
        self.owner.hide()
        start()
        self.drain()
        self.assertEqual(self.player.played, [])

    def test_stale_audio_error_is_visible_and_original_phrase_preserved(self):
        self.reader.side_effect = ValueError("Failed audio checksum changed")
        self.panel.play.click()
        self.drain()
        self.assertEqual(self.player.played, [])
        self.assertIn("Unable to play this recording", self.panel.notice.label.text())
        self.assertEqual(self.panel.phrase.toPlainText(), self.failure.text)
        self.player.playbackStateChanged.emit(QMediaPlayer.PlaybackState.StoppedState)
        self.assertIn("Unable to play this recording", self.panel.notice.label.text())

    def test_empty_older_snapshot_does_not_drop_final_refresh(self):
        self.inspector.side_effect = [(), (self.failure,)]
        self.panel.refresh()
        self.panel.refresh()
        self.drain()
        self.assertEqual(self.panel.failures, (self.failure,))
        self.assertFalse(self.panel.isHidden())

    def test_hidden_inspection_is_refreshed_on_return(self):
        self.panel.refresh()
        self.owner.hide()
        changed = replace(self.failure, reason="A new failure")
        self.inspector.return_value = (changed,)
        self.drain()
        self.owner.show()
        self.drain()
        self.assertEqual(self.panel.table.item(0, 2).text(), "A new failure")

    def test_unchanged_selected_failure_keeps_playing_when_other_rows_change(self):
        self.panel.play.click()
        self.drain()
        self.inspector.return_value = (
            self.failure,
            replace(self.failure, queue_id="other", text="Another phrase"),
        )
        self.panel.refresh()
        self.drain()
        self.assertTrue(self.player.playing)
        self.assertEqual(self.player.played, [b"validated WAV"])


if __name__ == "__main__":
    unittest.main()

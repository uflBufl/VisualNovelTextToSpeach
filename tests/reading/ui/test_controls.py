"""Reading actions retain the intent shown before a worker update arrives."""

from tests.qt_task_fixtures import ManualThreadPool
from tests.reading.ui.test_preparation_lifecycle import ReadingTrayTestCase
from vntts.pregeneration.state import PreparationStage
from vntts.reading.sequence.status import LiveSequenceStatus
from vntts.reading.status import GAME_AUDIO_MANUAL


class ReadingControlsTest(ReadingTrayTestCase):
    def test_game_audio_keeps_the_current_line_without_claiming_local_speech(self):
        tray, controller, _, _ = self._tray()
        dashboard, compact = tray.dashboard, tray.compact_controller
        dashboard.show_reading()
        dashboard.set_dialogue("Vertin", "Well, I know very little about theatre.")
        controller.is_live_running = True
        snapshot = {
            "game_audio": True,
            "queued": True,
            "speaking_character": "Vertin",
            "speaking_text": "Well, I know very little about theatre.",
            "audio_source": "Original game audio (line 1, completion 2.50s)",
        }
        controller.runtime_control_snapshot.return_value = snapshot
        tray.set_ready(True)
        self.assertEqual(dashboard.reading_state.text(), "Voiced by the game")
        self.assertEqual(compact.mode.text(), "Game audio")
        self.assertTrue(dashboard.speaking_icon.isHidden())
        self.assertFalse(compact.indicator.property("speaking"))
        self.assertEqual(compact.dialogue.toPlainText(), snapshot["speaking_text"])
        self.assertTrue(compact.last_line.isHidden())
        self.assertEqual(dashboard.dialogue_card.title(), "Current line")
        self.assertEqual(tray.pause_action.text(), "Pause reading")

        snapshot["paused"] = True
        tray._refresh_speech_runtime()
        self.assertEqual(dashboard.reading_state.text(), "Reading paused")
        self.assertEqual(compact.mode.text(), "Paused")
        self.assertEqual(compact.pause_button.accessibleName(), "Resume reading")
        snapshot["paused"] = False
        controller.game_focused = False
        tray._refresh_speech_runtime()
        self.assertEqual(compact.mode.text(), "Return to the game")
        controller.game_focused = True
        tray._refresh_speech_runtime()
        self.assertEqual(compact.mode.text(), "Game audio")

        # Source details remain available on the last line after the wait.
        snapshot.update(game_audio=False, queued=False)
        tray._refresh_speech_runtime()
        self.assertEqual(compact.mode.text(), "Waiting for next line")
        self.assertFalse(compact.last_line.isHidden())
        self.assertEqual(dashboard.audio_source.text(), "Original game audio")
        self.assertEqual(dashboard.dialogue_card.title(), "Last detected line")
        snapshot.update(queued=True, audio_source="")
        tray._refresh_speech_runtime()
        self.assertEqual(compact.mode.text(), "Preparing line")
        snapshot.update(speaking=True, audio_source="Live TTS (pocket-tts)")
        tray._refresh_speech_runtime()
        self.assertEqual(compact.mode.text(), "Speaking")
        self.assertTrue(compact.indicator.property("speaking"))

    def test_manual_game_audio_notice_takes_priority_until_the_next_line(self):
        tray, controller, _, _ = self._tray()
        controller.is_live_running = True
        tray.set_ready(True)
        tray.dashboard.show_reading()
        controller.runtime_control_snapshot.return_value = {
            "reading_notice": GAME_AUDIO_MANUAL,
        }
        tray.set_status(GAME_AUDIO_MANUAL)
        self.assertEqual(tray.compact_controller.mode.text(), "Waiting for you")
        self.assertEqual(tray.dashboard.reading_state.text(), "Waiting for you")
        self.assertEqual(tray.dashboard.reading_notice.text(), GAME_AUDIO_MANUAL)
        self.assertTrue(tray.dashboard.status.isHidden())
        self.assertEqual(
            tray.compact_controller.action_reason.toPlainText(), GAME_AUDIO_MANUAL
        )
        controller.runtime_control_snapshot.return_value = {}
        tray._refresh_speech_runtime()
        self.assertEqual(tray.compact_controller.mode.text(), "Waiting for next line")
        self.assertTrue(tray.compact_controller.action_reason.isHidden())

    def test_presented_start_does_not_interrupt_new_playback(self):
        for source in ("live", "one-shot"):
            with self.subTest(source=source):
                tray, controller, _, _ = self._tray()
                tray.set_ready(True)
                tray.live_stop_runner.thread_pool = ManualThreadPool()
                self.assertEqual(tray.live_action.text(), "Start reading")
                self.assertTrue(tray.live_action.isEnabled())
                if source == "live":
                    controller.is_live_running = True
                else:
                    controller.runtime_control_snapshot.return_value = {
                        "starting": True,
                        "queued": True,
                    }

                tray.live_action.trigger()

                controller.live_reader.request_emergency_stop.assert_not_called()
                controller.toggle_live.assert_not_called()
                self.assertFalse(tray.live_stop_runner.active)

    def test_stale_pause_or_resume_does_not_reverse_the_new_state(self):
        tray, controller, _, _ = self._tray()
        controller.is_live_running = True
        for button, paused in (
            (tray.dashboard.pause_button, False),
            (tray.compact_controller.pause_button, True),
        ):
            with self.subTest(paused=paused):
                controller.runtime_control_snapshot.return_value = {"paused": paused}
                tray.set_ready(True)
                self.assertTrue(button.isEnabled())
                self.assertEqual(
                    button.accessibleName(),
                    "Resume speech" if paused else "Pause speech",
                )
                controller.runtime_control_snapshot.return_value = {
                    "paused": not paused
                }

                button.click()

                controller.toggle_speech_pause.assert_not_called()

    def test_stale_read_does_not_switch_between_indexed_and_screen_text(self):
        tray, controller, _, _ = self._tray()
        indexed = LiveSequenceStatus(
            "audio-auto", "waiting-transition", indexed_current_event_id="line"
        )
        screen = LiveSequenceStatus("off", "unavailable")
        for shown, current in ((screen, indexed), (indexed, screen)):
            with self.subTest(shown=shown.mode):
                controller.is_live_running = shown is indexed
                controller.poll_live_sequence_status.return_value = shown
                tray.set_ready(True)
                self.assertTrue(tray.dashboard.read_button.isEnabled())
                controller.is_live_running = current is indexed
                controller.poll_live_sequence_status.return_value = current

                tray.dashboard.read_button.click()

                controller.read_once.assert_not_called()
                controller.read_indexed_current_dialogue.assert_not_called()

    def test_busy_navigation_keeps_the_label_and_never_switches_a_read_to_ocr(self):
        tray, controller, _, _ = self._tray()
        indexed = LiveSequenceStatus(
            "audio-auto", "waiting-transition", indexed_current_event_id="line"
        )
        controller.poll_live_sequence_status.return_value = indexed
        tray.set_ready(True)
        self.assertTrue(tray.reading_controls.presented.indexed_current)
        controller.poll_live_sequence_status.return_value = None
        tray.reading_controls.refresh()
        tray.read_once()
        self.assertFalse(tray.dashboard.read_button.isEnabled())
        self.assertTrue(tray.reading_controls.presented.indexed_current)
        controller.read_indexed_current_dialogue.assert_not_called()
        controller.read_once.assert_not_called()
        controller.poll_live_sequence_status.return_value = indexed
        tray.reading_controls.refresh()
        self.assertTrue(tray.dashboard.read_button.isEnabled())

    def test_stories_cannot_replace_the_session_while_stop_is_draining(self):
        tray, controller, panel, _ = self._tray()
        controller.is_live_running = True
        tray.set_ready(True)
        stop = ManualThreadPool()
        tray.live_stop_runner.thread_pool = stop
        tray.reading_startup.runner.thread_pool = ManualThreadPool()
        tray.compact_controller.live_button.click()
        self.assertTrue(tray.live_stop_runner.active)
        self.assertTrue(panel.isEnabled())

        tray.prepare_reading(start_live=True, require_preparation=True)
        stop.run_next()
        self.application.processEvents()

        controller.emergency_stop.assert_called_once_with()
        controller.wait_for_reading.assert_called_once()
        controller.apply_settings.assert_not_called()
        controller.toggle_live.assert_not_called()
        self.assertFalse(tray.lifecycle.busy)

    def test_one_refresh_publishes_the_same_playback_and_sequence_snapshot(self):
        tray, controller, _, _ = self._tray()
        controller.runtime_control_snapshot.reset_mock()
        controller.poll_live_sequence_status.reset_mock()
        controller.runtime_control_snapshot.return_value = {"speaking": True}
        controller.poll_live_sequence_status.return_value = LiveSequenceStatus(
            "audio-manual", "locked", expected_candidate_count=1
        )
        tray.set_ready(True)
        controller.runtime_control_snapshot.assert_called_once_with()
        controller.poll_live_sequence_status.assert_called_once_with()
        self.assertEqual(tray.live_action.text(), "Stop reading")
        for surface in (tray.dashboard, tray.compact_controller):
            self.assertEqual(
                surface.live_button.accessibleName(), tray.live_action.text()
            )

    def test_sequence_actions_wait_until_one_shot_finishes(self):
        tray, controller, _, _ = self._tray()
        sequence = LiveSequenceStatus(
            "audio-manual", "locked", expected_candidate_count=1
        )
        controller.poll_live_sequence_status.return_value = sequence
        tray.set_ready(True)
        for starting in (True, False):
            with self.subTest(starting=starting):
                controller.runtime_control_snapshot.return_value = {
                    "starting": starting
                }
                tray._refresh_speech_runtime()
                tray.signals.sequence_status_changed.emit(sequence)
                for action in (
                    tray.dashboard.sequence_resync_button,
                    tray.sequence_resync_action,
                    tray.dashboard.sequence_expected_button,
                    tray.compact_controller.sequence_expected_button,
                    tray.sequence_expected_action,
                ):
                    self.assertEqual(action.isEnabled(), not starting)

    def test_modal_stop_updates_buttons_and_preserves_preparation_locks(self):
        tray, controller, panel, _ = self._tray()
        panel.workflow.stage = PreparationStage.IMPORTING
        controller.is_live_running = True
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        self.assertFalse(tray.voice_preview_action.isEnabled())
        self.assertTrue(tray._stop_live_then(lambda: None, "Stopping for setup"))
        for button in (
            tray.live_action,
            tray.dashboard.live_button,
            tray.compact_controller.live_button,
        ):
            self.assertFalse(button.isEnabled())
        self.assertFalse(tray.settings_action.isEnabled())
        controller.is_live_running = False
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(tray.settings_action.isEnabled())
        self.assertFalse(tray.voice_preview_action.isEnabled())
        self.assertFalse(tray.dashboard.narrator_voice_button.isEnabled())
        self.assertFalse(tray.history_action.isEnabled())
        self.assertTrue(tray.live_action.isEnabled())

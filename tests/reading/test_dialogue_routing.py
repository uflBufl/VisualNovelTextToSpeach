import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from tests import test_controller_transition_observation as transitions
from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.controller import AppController
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.settings import AppSettings


class DialogueRoutingTests(unittest.TestCase):
    def controller(self):
        app = AppController(AppSettings(capture_mode="screen"), dialog_handler=Mock())
        app.live_reader = AutoAdvanceFakeFrameHarness().reader
        app.voice_warmup.observe = Mock()
        return app

    def pending_read(self, app):
        app.capture_executor = Mock()
        app.voice_router = Mock()
        app.runtime_settings.configure_one_shot()
        self.assertTrue(app.schedule_dialog_read())
        return app.capture_executor.submit.call_args.args[1]

    def test_one_shot_keeps_its_reader_from_submission_through_notification(self):
        for change in (
            "before-result",
            "in-warmup",
            "in-handler",
            "same-reader",
            "source",
            "stop",
            "queue-clear",
        ):
            with self.subTest(change=change):
                app = self.controller()
                reader = app.live_reader
                replacement = AutoAdvanceFakeFrameHarness().reader
                read = self.pending_read(app)

                def replace_reader(*_args, **_kwargs):
                    app.live_reader = replacement

                if change == "before-result":
                    replace_reader()
                    self.assertTrue(read.cancelled())
                elif change == "in-warmup":
                    app.voice_warmup.observe.side_effect = replace_reader
                elif change == "in-handler":
                    app.dialog_handler.side_effect = replace_reader
                elif change == "same-reader":
                    app.dialog_handler.side_effect = lambda *_: setattr(
                        reader, "run_id", "new-run"
                    )
                elif change == "source":
                    app.dialog_handler.side_effect = lambda *_: setattr(
                        app, "capture_target", object()
                    )
                elif change == "stop":
                    app.dialog_handler.side_effect = lambda *_: (
                        app.schedule_dialog_read.request_cancel()
                    )
                else:
                    app.dialog_handler.side_effect = lambda *_: reader.clear_queue()

                self.assertFalse(read.deliver("Narrator", "Old line."))
                for destination in (reader, replacement):
                    self.assertFalse(destination.speech.accepted)
                    self.assertEqual(destination.active_generation, 0)
                if change in {"before-result", "in-warmup"}:
                    app.dialog_handler.assert_not_called()

    def test_clear_while_ocr_runs_cannot_refill_the_queue(self):
        app = self.controller()
        read = self.pending_read(app)
        app.live_reader.clear_queue()
        self.assertTrue(read.cancelled())
        self.assertFalse(read.deliver("Ada", "Late result."))
        app.dialog_handler.assert_not_called()
        self.assertFalse(app.live_reader.speech.accepted)

    def test_a_retired_live_callback_cannot_invalidate_a_new_observation(self):
        app = self.controller()
        app.live_reader_session_id = "current"
        serial = app.observation_serial
        self.assertFalse(app.dialogues.observe("Ada", "Old.", session_id="previous"))
        self.assertEqual(app.observation_serial, serial)
        app.dialog_handler.assert_not_called()
        self.assertTrue(app.dialogues.observe("Ada", "Current.", session_id="current"))
        app.dialog_handler.assert_called_once_with("Ada", "Current.")

    def test_one_shot_canonicalizes_once_and_keeps_the_expanded_line(self):
        app = self.controller()
        app.live_reader.stop_event.set()
        early = Mock(speaker="Ada", text="The complete line.")
        with (
            patch.object(
                app.recognition, "canonical_character", return_value="Ada"
            ) as canonical,
            patch.object(
                app.recognition, "resolve_early_dialogue", return_value=early
            ) as resolve,
        ):
            self.assertTrue(app.dialogues.enqueue("Acl a", "The complete"))
        canonical.assert_called_once()
        resolve.assert_called_once_with("Ada", "The complete")
        app.dialog_handler.assert_called_once_with("Ada", early.text)
        (chunk,) = app.live_reader.speech.accepted.values()
        self.assertEqual((chunk.character, chunk.text), ("Ada", early.text))
        self.assertTrue(chunk.one_shot)

    def test_exact_chapter_reanchor_is_selected_before_the_status_callback(self):
        for mode in ("audio-manual", "shadow"):
            with self.subTest(mode=mode):
                app, lines = (
                    transitions.ControllerTransitionObservationTest().controller()
                )
                app.settings = app.settings.updated(live_sequence_mode=mode)
                app.dialog_handler = Mock()
                app.navigation.cursor.anchor_event("event-1")
                app.dialogue_matcher.select_line(lines[0])
                reported = []
                app.sequence_status_handler = lambda status: reported.append(
                    (status.line_id, app.dialogue_matcher.current_match.sequence)
                )
                target = lines[-1]
                self.assertTrue(app.dialogues.observe(target.speaker, target.text))
                self.assertEqual(reported, [(target.line_id, target.sequence)])

    def test_sequence_notifications_cannot_adopt_a_new_observation_owner(self):
        for callback, change, mode in (
            ("pipeline", "stop", "audio-auto"),
            ("status", "matcher", "audio-auto"),
            ("status", "reload", "audio-manual"),
            ("pipeline", "stop", "shadow"),
            ("miss", "stop", "shadow"),
        ):
            with self.subTest(callback=callback, change=change, mode=mode):
                app, lines = (
                    transitions.ControllerTransitionObservationTest().controller()
                )
                app.settings = app.settings.updated(live_sequence_mode=mode)
                app.dialog_handler = Mock()
                app.status_handler = Mock()
                nav = app.navigation
                replacement = DialogueMatcher(lines)
                previous = []
                app.sequence_status_handler = Mock()

                def change_owner(*args, **kwargs):
                    if change == "stop":
                        nav.stop_session()
                    elif change == "matcher":
                        app.dialogue_matcher = replacement
                    else:
                        # Reinstall the same event with an identical visible snapshot.
                        position = nav.cursor.snapshot()
                        previous.append(position)
                        app.sequence_status_handler = Mock()
                        nav.load_plan()
                        nav.cursor.anchor_event(
                            position.current_event_id, position.reason
                        )

                changed = Mock(side_effect=change_owner)
                if callback == "status":
                    app.sequence_status_handler = changed
                else:
                    app.pipeline_event_handler = changed
                text = "Unknown dialogue." if callback == "miss" else lines[0].text
                self.assertFalse(app.dialogues.observe(lines[0].speaker, text))
                changed.assert_called_once()
                if change == "reload":
                    self.assertEqual(previous, [nav.cursor.snapshot()])
                if callback != "status":
                    app.sequence_status_handler.assert_not_called()
                self.assertIsNone(replacement.current_match)
                app.voice_warmup.observe.assert_not_called()
                app.dialog_handler.assert_not_called()

    def test_prefix_report_can_revoke_dispatch_before_a_complete_match(self):
        app, lines, harness = (
            transitions.ControllerTransitionObservationTest().expected_prefix_harness()
        )
        nav = app.navigation
        origin = nav.cursor.snapshot()
        app.dialog_handler = Mock()
        app.sequence_status_handler = Mock()
        harness.reader.advance.confirm_pending = Mock()

        def revoke(event, *_args, **_kwargs):
            if event == "sequence-prefix-gate":
                nav.advance.revoke()

        app.pipeline_event_handler = revoke
        self.assertFalse(app.dialogues.observe(lines[1].speaker, lines[1].text))
        self.assertIsNone(nav.advance.dispatch_lease)
        self.assertEqual(nav.cursor.snapshot(), origin)
        harness.reader.advance.confirm_pending.assert_not_called()
        app.sequence_status_handler.assert_not_called()
        app.dialog_handler.assert_not_called()

    def test_advance_confirmation_can_stop_delivery_before_status_publication(self):
        app, lines, harness = (
            transitions.ControllerTransitionObservationTest().expected_prefix_harness()
        )
        harness.reader.advance.confirm_pending = Mock(
            side_effect=app.navigation.stop_session
        )
        app.dialog_handler = Mock()
        app.sequence_status_handler = Mock()
        app.pipeline_event_handler = Mock()
        self.assertFalse(app.dialogues.observe(lines[1].speaker, lines[1].text))
        harness.reader.advance.confirm_pending.assert_called_once()
        self.assertNotIn(
            "sequence-audio-auto",
            [call.args[0] for call in app.pipeline_event_handler.call_args_list],
        )
        app.sequence_status_handler.assert_not_called()
        app.dialog_handler.assert_not_called()
        app.voice_warmup.observe.assert_not_called()

    def test_cancellation_inside_matching_cannot_publish_the_private_match(self):
        for stage in ("name", "story"):
            with self.subTest(stage=stage):
                fixture = transitions.ControllerTransitionObservationTest()
                app, lines = fixture.controller()
                app.live_reader = AutoAdvanceFakeFrameHarness().reader
                read = self.pending_read(app)
                before = app.dialogue_matcher.current_match
                cursor = app.navigation.cursor.snapshot()
                initial = app.recognition.resolve_initial_line

                def cancel_name(matcher, original, _text):
                    matcher.select_line_id(lines[0].line_id)
                    app.schedule_dialog_read.request_cancel()
                    return original

                def cancel_story(*args, **kwargs):
                    result = initial(*args, **kwargs)
                    app.schedule_dialog_read.request_cancel()
                    return result

                method, callback = (
                    ("canonical_from_story", cancel_name)
                    if stage == "name"
                    else ("resolve_initial_line", cancel_story)
                )
                with patch.object(
                    app.recognition, method, side_effect=callback
                ) as match:
                    self.assertFalse(read.deliver(lines[0].speaker, lines[0].text))
                match.assert_called_once()
                self.assertEqual(app.dialogue_matcher.current_match, before)
                self.assertEqual(app.navigation.cursor.snapshot(), cursor)
                self.assertFalse(app.live_reader.speech.accepted)

    def test_one_shot_rechecks_after_prepared_audio_lookup(self):
        app = self.controller()
        reader = app.live_reader
        app.prepared_audio = Mock(active=True)

        def lookup(*_args, **_kwargs):
            reader.run_id = "new-run"
            return None, "missing"

        with patch.object(
            app.dialogue_matcher, "resolve_complete_among", side_effect=lookup
        ):
            self.assertFalse(app.dialogues.enqueue("Narrator", "Old."))
        self.assertFalse(reader.speech.accepted)
        self.assertEqual(reader.active_generation, 0)

    def test_queue_replaced_from_cleanup_keeps_only_the_new_request(self):
        fixture = transitions.ControllerTransitionObservationTest()
        app, lines = fixture.controller()
        fixture.accept(app, lines[0])
        harness = AutoAdvanceFakeFrameHarness()
        reader = app.live_reader = harness.reader
        reader.workers.capture_future = Future()

        def replace_from_cleanup(stage, *_args, **_kwargs):
            if stage == "queue-cancelled":
                reader.pipeline.handler = None
                reader.clear_queue()
                reader.requests.enqueue_line("Ada", "Fresh.")

        reader.pipeline.handler = replace_from_cleanup
        self.assertFalse(app.live_sequence_picker().select("event-2"))
        self.assertEqual(app.navigation.cursor.current_event_id, "event-1")
        self.assertEqual(
            [chunk.text for chunk in reader.speech.accepted.values()], ["Fresh."]
        )
        self.assertFalse(harness.errors)

    def test_capture_stop_during_selection_allows_only_a_fresh_manual_read(self):
        fixture = transitions.ControllerTransitionObservationTest()
        app, lines = fixture.controller()
        fixture.accept(app, lines[0])
        harness = AutoAdvanceFakeFrameHarness()
        reader = app.live_reader = harness.reader
        capture = reader.workers.capture_future = Future()
        app.dialog_handler = lambda *_: reader.stop()

        self.assertFalse(app.live_sequence_picker().select("event-2"))
        self.assertTrue(reader.stop_event.is_set())
        self.assertFalse(reader.speech.accepted)
        capture.set_result(None)
        app.dialog_handler = Mock()
        self.assertTrue(app.dialogues.enqueue(lines[1].speaker, lines[1].text))
        (chunk,) = reader.speech.accepted.values()
        self.assertTrue(chunk.one_shot)
        self.assertEqual(chunk.text, lines[1].text)
        self.assertFalse(harness.errors)

    def test_selection_does_not_bind_a_later_frame_on_the_same_reader(self):
        fixture = transitions.ControllerTransitionObservationTest()
        app, lines = fixture.controller()
        fixture.accept(app, lines[0])
        harness = AutoAdvanceFakeFrameHarness()
        reader = app.live_reader = harness.reader
        reader.workers.capture_future = Future()

        def publish(*_args):
            with reader.state_lock:
                reader.frames.publish_locked(
                    object(),
                    fingerprint="another-page",
                    captured_at=None,
                    visible=True,
                    complete=True,
                )

        app.dialog_handler = publish
        self.assertFalse(app.live_sequence_picker().select("event-2"))
        self.assertIsNone(reader.frames.routed.fingerprint)
        self.assertFalse(reader.speech.accepted)
        self.assertFalse(harness.errors)

    def test_selection_does_not_bind_or_desynchronize_another_run_or_occurrence(self):
        for indexed in (False, True):
            for change in ("clear", "reader", "occurrence", "admission"):
                with self.subTest(indexed=indexed, change=change):
                    fixture = transitions.ControllerTransitionObservationTest()
                    app, lines = fixture.controller()
                    fixture.accept(app, lines[0])
                    reader = app.live_reader = Mock(
                        run_id="run", is_running=True, emergency_stopped=False
                    )
                    replacement = Mock(is_running=True)
                    cursor = app.navigation.cursor
                    with app.navigation.lock:
                        app.navigation.recovery.remember_locked(lines[1], "event-1", ())
                    app.status_handler = Mock()

                    def replace_reader(*_args, **_kwargs):
                        app.live_reader = replacement
                        return False

                    if change == "clear":
                        reader.requests.replace_queue.side_effect = replace_reader
                    elif change == "reader":
                        app.dialog_handler = replace_reader
                    elif change == "occurrence":
                        app.dialog_handler = lambda *_: cursor.anchor_event(
                            "event-2", "newer-selection"
                        )
                    else:
                        reader.requests.enqueue_line.side_effect = replace_reader

                    result = (
                        app.read_indexed_current_dialogue()
                        if indexed
                        else app.live_sequence_picker().select("event-2")
                    )

                    self.assertFalse(result)
                    self.assertEqual(
                        cursor.current_event_id,
                        "event-1" if change == "clear" else "event-2",
                    )
                    self.assertNotEqual(cursor.reason, "explicit-route-failed")
                    if change == "occurrence":
                        self.assertEqual(cursor.reason, "newer-selection")
                    if change != "admission":
                        reader.requests.enqueue_line.assert_not_called()
                    replacement.requests.enqueue_line.assert_not_called()
                    for destination in (reader, replacement):
                        destination.bind_current_frame_route.assert_not_called()
                    app.status_handler.assert_not_called()

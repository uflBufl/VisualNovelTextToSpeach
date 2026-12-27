import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts_artifacts.hashing import text_sha256

from tests.capture.native_fixtures import native_frame
from vntts.capture.native import CaptureError
from vntts.capture.screenshot import ScreenCaptureError
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.controller import AppController
from vntts.dialogue_search import MemoryDialogueStore
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.reading.areas import CaptureCalibration
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.snapshot import read_scope_snapshot
from vntts.settings import AppSettings


class LiveScopeBootstrapTest(unittest.TestCase):
    def setUp(self):
        self.line = ChapterDialogue(
            "line-1",
            "chapter-1",
            1,
            "Speaker",
            "The complete dialogue.",
            text_sha256("The complete dialogue."),
        )
        self.controller = AppController(
            AppSettings(capture_mode="window"),
            dialogue_matcher=DialogueMatcher((self.line,)),
            dialog_handler=Mock(),
            status_handler=Mock(),
        )
        self.controller.live_reader = Mock(
            is_running=False,
            state_lock=RLock(),
        )
        self.controller.live_reader.speech.diagnostic_context_locked.return_value = {}
        self.controller.voice_router = Mock()
        self.target = Mock(last_window=SimpleNamespace(handle=42, process_id=7))
        self.target.is_focused.return_value = True
        self.controller.capture_target = self.target
        self.cancellation = Event()
        self.read = self.enterContext(
            patch(
                "vntts.reading.live_scope.read_scope_snapshot",
                return_value=(self.line.speaker, self.line.text),
            )
        )
        self.events = self.enterContext(
            patch("vntts.reading.live_scope.record_diagnostic_event")
        )

    def identify(self):
        return self.controller.identify_live_scope(cancellation=self.cancellation)

    def assert_outcome(self, outcome):
        self.assertEqual(
            self.events.call_args.args, ("runtime", "live-scope-bootstrap")
        )
        self.assertEqual(self.events.call_args.kwargs["outcome"], outcome)
        if outcome != "matched":
            self.controller.dialog_handler.assert_not_called()
        if outcome != "ocr-uncertain":
            self.assertFalse(
                any(
                    "OCR uncertain" in call.args[0]
                    for call in self.controller.status_handler.call_args_list
                )
            )
        if outcome != "matched":
            self.assertIsNone(self.controller.dialogue_matcher.current_match)

    def test_absent_focus_does_not_capture_despite_cached_focus(self):
        self.controller.diagnostics.update_capture(True, 0.2)
        self.target.is_focused.return_value = False
        self.assertFalse(self.identify())
        self.read.assert_not_called()
        self.assertEqual(
            self.controller.live_scope_identification_failure, "focus-wait"
        )
        self.assert_outcome("focus-wait")

    def test_fresh_focus_recovers_start_despite_stale_cached_focus(self):
        self.controller.diagnostics.update_capture(False, 1.6)
        self.assertTrue(self.identify())
        self.controller.dialog_handler.assert_called_once_with(
            self.line.speaker, self.line.text
        )
        self.assert_outcome("matched")
        self.assertNotIn(self.line.text, repr(self.events.call_args))
        self.assertNotIn(self.line.speaker, repr(self.events.call_args))

    def test_prepared_scope_publishes_only_on_acceptance_and_only_once(self):
        controller = self.controller
        prepared = controller.prepare_live_scope(cancellation=self.cancellation)
        controller.dialog_handler.assert_not_called()
        self.assertIsNone(controller.unresolved_live_speakers())
        self.assertNotIn(self.line.text, repr(prepared))
        self.assertTrue(prepared.accept())
        self.assert_outcome("matched")
        self.assertEqual(
            controller.dialogue_matcher.current_match.chapter, self.line.chapter
        )
        self.assertFalse(prepared.accept())
        controller.dialog_handler.assert_called_once_with(
            self.line.speaker, self.line.text
        )
        self.events.assert_called_once()

    def test_reentrant_acceptance_cannot_publish_the_same_line_twice(self):
        controller = self.controller
        controller.dialogue_matcher.select_line_id(self.line.line_id)
        prepared = controller.prepare_live_scope()
        nested = []

        def reenter(*_args):
            controller.dialog_handler.side_effect = None
            nested.append(prepared.accept())

        controller.dialog_handler.side_effect = reenter
        self.assertTrue(prepared.accept())
        self.assertEqual(nested, [False])
        controller.dialog_handler.assert_called_once_with(
            self.line.speaker, self.line.text
        )
        self.assert_outcome("matched")
        self.events.assert_called_once()

    def test_focus_probes_leave_navigation_available_for_stop(self):
        controller = self.controller
        for stage in ("after-ocr", "after-match", "accept"):
            with self.subTest(stage=stage), ThreadPoolExecutor(max_workers=2) as pool:
                self.target.is_focused.side_effect = None
                entered, release = Event(), Event()

                def held_probe():
                    entered.set()
                    release.wait()
                    return False

                def read(*_args):
                    if stage == "after-ocr":
                        self.target.is_focused.side_effect = held_probe
                    return self.line.speaker, self.line.text

                resolve = controller.recognition.resolve_initial_line

                def match(*args, **kwargs):
                    result = resolve(*args, **kwargs)
                    if stage == "after-match":
                        self.target.is_focused.side_effect = held_probe
                    return result

                self.read.side_effect = read
                with patch.object(
                    controller.recognition, "resolve_initial_line", match
                ):
                    if stage == "accept":
                        prepared = controller.prepare_live_scope()
                        self.target.is_focused.side_effect = held_probe
                        pending = pool.submit(prepared.accept)
                    else:
                        pending = pool.submit(controller.prepare_live_scope)
                    try:
                        self.assertTrue(entered.wait(2))
                        pool.submit(controller.get_live_sequence_status).result(
                            timeout=2
                        )
                        pool.submit(controller.stop_live).result(timeout=2)
                    finally:
                        release.set()
                    self.assertFalse(pending.result(timeout=2))
                self.assert_outcome("cancelled")
                self.assertEqual(
                    controller.live_scope_identification_failure, "cancelled"
                )

    def test_target_replacement_during_negative_probe_takes_priority_over_focus(self):
        prepared = self.controller.prepare_live_scope()

        def rebind():
            self.controller.capture_target = Mock()
            return False

        self.target.is_focused.side_effect = rebind
        self.assertFalse(prepared.accept())
        self.assert_outcome("target-changed")

    def test_prepared_scope_rechecks_ownership_and_focus_before_publishing(self):
        controller = self.controller
        for change, outcome in (
            (self.cancellation.set, "cancelled"),
            (controller.stop_live, "cancelled"),
            (lambda: setattr(controller.live_reader, "run_id", "next"), "cancelled"),
            (lambda: setattr(self.target, "last_window", Mock()), "target-changed"),
            (
                lambda: setattr(self.target.is_focused, "return_value", False),
                "focus-lost",
            ),
        ):
            with self.subTest(outcome=outcome):
                self.cancellation.clear()
                prepared = controller.prepare_live_scope(cancellation=self.cancellation)
                change()
                self.assertFalse(prepared.accept())
                self.assertEqual(controller.live_scope_identification_failure, outcome)
                self.assert_outcome(outcome)
                self.assertIsNone(controller.unresolved_live_speakers())

    def test_stop_during_final_focus_probe_prevents_publication(self):
        prepared = self.controller.prepare_live_scope(cancellation=self.cancellation)
        self.target.is_focused.side_effect = lambda: self.cancellation.set() or True
        self.assertFalse(prepared.accept())
        self.assert_outcome("cancelled")

    def test_cancelled_queued_task_cannot_claim_a_newer_match(self):
        controller = self.controller
        prepared = controller.prepare_live_scope()
        self.cancellation.set()
        with patch.object(controller.prepared_audio, "refresh") as refresh:
            self.assertIsNone(
                controller.prepare_live_scope(cancellation=self.cancellation)
            )
            refresh.assert_not_called()
        self.assertTrue(prepared.accept())
        self.assert_outcome("matched")

    def test_cancelled_refresh_cannot_replace_the_restarted_readers_catalog(self):
        controller = self.controller
        controller.settings = controller.settings.updated(game_window_title="Game")
        initial, old, new = (
            Mock(sources=(), catalogs=(), store=MemoryDialogueStore((self.line,)))
            for _ in range(3)
        )
        for inventory in (initial, old, new):
            inventory.for_settings.return_value = inventory
        initial.changed.return_value = True
        initial.same_dialogue_as.return_value = False
        controller.prepared_audio._discover = Mock(side_effect=(initial, old, new))
        restarted = []

        def restart_while_building_routes(_voices):
            self.cancellation.set()
            restarted.append(controller.prepare_live_scope())

        old.library_for.side_effect = restart_while_building_routes
        with patch(
            "vntts.reading.prepared_audio.CurrentVoiceSnapshot.capture",
            return_value=Mock(settings=controller.settings),
        ):
            controller.prepared_audio.refresh(force=True)
            controller.prepared_audio._checked_at = 0
            self.assertIsNone(
                controller.prepare_live_scope(cancellation=self.cancellation)
            )
        self.assertIs(controller.prepared_audio.snapshot, new)
        self.assertIs(controller.dialogue_matcher.store, new.store)
        self.assertTrue(restarted[0].accept())
        self.read.assert_called_once()
        self.assert_outcome("matched")

    def test_screen_mode_cannot_bootstrap_story_scope_from_a_window_mock(self):
        self.controller.settings = self.controller.settings.updated(
            capture_mode="screen"
        )
        self.assertFalse(self.identify())
        self.read.assert_not_called()
        self.assert_outcome("capture-target-unavailable")

    def use_screen_capture(self):
        self.controller.settings = self.controller.settings.updated(
            capture_mode="screen", game_window_title=None
        )
        self.controller.capture_target = DisplayCaptureTarget()
        return self.controller.capture_target

    def test_screen_scope_uses_display_capture_without_window_focus(self):
        target = self.use_screen_capture()
        self.controller.diagnostics.update_capture(False, 1.6)
        with patch.object(
            self.controller.capture,
            "is_game_focused",
            side_effect=AssertionError("Window focus"),
        ):
            self.assertTrue(self.identify())
        self.assertIs(self.read.call_args.args[0].capture_target, target)
        self.assert_outcome("matched")

    def test_screen_scope_rejects_a_real_window_target(self):
        self.use_screen_capture()
        self.controller.capture_target = WindowCaptureTarget("Game", Mock())
        self.assertFalse(self.identify())
        self.read.assert_not_called()
        self.assert_outcome("capture-target-unavailable")

    def test_screen_scope_keeps_display_provenance_through_real_snapshot_path(self):
        target = self.use_screen_capture()
        self.controller.settings = self.controller.settings.updated(
            discover_text_layouts=False
        )
        self.read.side_effect = read_scope_snapshot
        frame = native_frame(window_id=None, pid=None)
        result = OCRResult(self.line.speaker, self.line.text, 100, "test", 1)
        with (
            patch.object(target, "capture_native", return_value=frame),
            patch("vntts.capture.screenshot.ensure_screen_capture_supported"),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result", return_value=result
            ),
            patch.object(self.controller.diagnostics, "publish") as publish,
        ):
            self.assertTrue(self.identify())
        provenance = publish.call_args.args[0].capture_provenance
        self.assertEqual(provenance["scope"], "display")
        self.assertIsNone(provenance["window_id"])
        self.assertIsNone(provenance["window_title"])
        self.assertIsNone(provenance["owner_pid"])
        self.assertIsNone(provenance["requested_window_title"])

    def test_screen_scope_rejects_cancellation_and_source_change_during_ocr(self):
        self.read.side_effect = read_scope_snapshot
        self.controller.settings = self.controller.settings.updated(
            discover_text_layouts=False
        )
        self.controller.uncertain_frame_recorder = Mock()
        for change, outcome in (
            (self.cancellation.set, "cancelled"),
            (
                lambda: setattr(
                    self.controller, "capture_target", DisplayCaptureTarget()
                ),
                "target-changed",
            ),
        ):
            with self.subTest(outcome=outcome):
                target = self.use_screen_capture()
                self.cancellation.clear()

                def recognize(*args, cancelled, **kwargs):
                    self.assertFalse(cancelled())
                    change()
                    self.assertTrue(cancelled())
                    return OCRResult(self.line.speaker, self.line.text, 100, "test", 1)

                with (
                    patch.object(target, "capture_native", return_value=native_frame()),
                    patch("vntts.capture.screenshot.ensure_screen_capture_supported"),
                    patch(
                        "vntts.dialog_capture.recognize_dialog_image_result",
                        side_effect=recognize,
                    ) as ocr,
                    patch.object(
                        self.controller.recognition, "resolve_text"
                    ) as resolve,
                    patch.object(self.controller.diagnostics, "publish") as publish,
                ):
                    self.assertFalse(self.identify())
                ocr.assert_called_once()
                resolve.assert_not_called()
                publish.assert_not_called()
                self.assertFalse(self.controller.uncertain_frame_recorder.mock_calls)
                self.assert_outcome(outcome)

    def test_cancel_during_scene_detection_stops_scope_before_dialogue_ocr(self):
        target = self.use_screen_capture()
        controller = self.controller
        controller.settings = controller.settings.updated(discover_text_layouts=True)
        self.read.side_effect = read_scope_snapshot
        dialogue = DialogRegion(0, 0.6, 1, 0.4)
        scene = DialogRegion(0, 0, 1, 1)
        calibration = CaptureCalibration(("screen", None), dialogue, None, scene)

        def detect(image, *, cancel_event, allowed_region, **kwargs):
            self.assertEqual(allowed_region, scene)
            self.assertFalse(cancel_event.is_set())
            self.cancellation.set()
            self.assertTrue(cancel_event.is_set())
            return Mock(dialogue_text_present=True)

        worker = Mock()
        worker.detect.side_effect = detect
        with (
            patch.object(
                controller.capture, "calibration", return_value=calibration
            ) as regions,
            patch.object(target, "capture_native", return_value=native_frame()),
            patch("vntts.capture.screenshot.ensure_screen_capture_supported"),
            patch.object(controller.ocr, "_worker", return_value=worker),
            patch("vntts.dialog_capture.recognize_screenshot_result") as ocr,
            patch.object(controller.diagnostics, "publish") as publish,
        ):
            self.assertFalse(self.identify())
        regions.assert_called_once_with(settings=controller.settings, target=target)
        worker.detect.assert_called_once()
        ocr.assert_not_called()
        publish.assert_not_called()
        self.assert_outcome("cancelled")

    def test_scope_cancellation_during_capture_is_distinct_from_capture_failure(self):
        target = self.use_screen_capture()
        self.read.side_effect = read_scope_snapshot

        def capture(*, cancel, **kwargs):
            self.assertFalse(cancel())
            self.cancellation.set()
            self.assertTrue(cancel())
            raise CaptureError("Stopped", code="cancelled")

        with (
            patch.object(target, "capture_native", side_effect=capture) as native,
            patch("vntts.capture.screenshot.ensure_screen_capture_supported"),
            patch("vntts.dialog_capture.recognize_dialog_image_result") as ocr,
        ):
            self.assertFalse(self.identify())
            self.assert_outcome("cancelled")
            self.cancellation.clear()
            native.side_effect = CaptureError("Lost connection")
            with self.assertRaises(ScreenCaptureError):
                self.identify()
            self.assert_outcome("error")
        ocr.assert_not_called()

    def test_no_selected_target_never_reads_desktop(self):
        self.controller.capture_target = None
        self.assertFalse(self.identify())
        self.read.assert_not_called()
        self.assert_outcome("capture-target-unavailable")

    def test_focus_lost_during_ocr_never_reaches_matcher(self):
        def read(*_args):
            self.target.is_focused.return_value = False
            return self.line.speaker, self.line.text

        self.read.side_effect = read
        with patch.object(self.controller.recognition, "resolve_initial_line") as probe:
            self.assertFalse(self.identify())
        probe.assert_not_called()
        self.assert_outcome("focus-lost")

    def test_focus_lost_during_match_restores_previous_story_context(self):
        resolve = self.controller.recognition.resolve_initial_line

        def match(character, text, *, matcher, line_ids, prefer_synthesis):
            result = resolve(
                character,
                text,
                matcher=matcher,
                line_ids=line_ids,
                prefer_synthesis=prefer_synthesis,
            )
            self.target.is_focused.return_value = False
            return result

        with patch.object(
            self.controller.recognition, "resolve_initial_line", side_effect=match
        ):
            self.assertFalse(self.identify())
        self.assert_outcome("focus-lost")

    def test_cancelled_before_capture_is_bounded(self):
        self.cancellation.set()
        self.assertFalse(self.identify())
        self.read.assert_not_called()
        self.assert_outcome("cancelled")

    def test_cancel_during_ocr_suppresses_diagnostic_callback_and_matching(self):
        def read(request, uncertain):
            self.cancellation.set()
            request.diagnostic_handler(Mock())
            return self.line.speaker, self.line.text

        self.read.side_effect = read
        with patch.object(self.controller.diagnostics, "publish") as publish:
            self.assertFalse(self.identify())
        publish.assert_not_called()
        self.assert_outcome("cancelled")

    def test_stop_during_ocr_rejects_late_result(self):
        def read(*_args):
            self.controller.stop_live()
            return self.line.speaker, self.line.text

        self.read.side_effect = read
        self.assertFalse(self.identify())
        self.assert_outcome("cancelled")

    def test_target_replacement_during_ocr_rejects_late_result(self):
        def read(*_args):
            self.controller.capture_target = Mock()
            return self.line.speaker, self.line.text

        self.read.side_effect = read
        self.assertFalse(self.identify())
        self.assert_outcome("target-changed")

    def test_native_window_replacement_during_ocr_rejects_late_result(self):
        def read(request, uncertain):
            self.assertFalse(request.cancelled())
            self.target.last_window = SimpleNamespace(handle=43, process_id=8)
            self.assertTrue(request.cancelled())
            return self.line.speaker, self.line.text

        self.read.side_effect = read
        self.assertFalse(self.identify())
        self.assert_outcome("target-changed")

    def test_recovered_process_with_same_ids_cannot_accept_an_old_story_match(self):
        window = WindowInfo(42, "Game", 7)
        backend = Mock()
        backend.get_window.return_value = window
        backend.get_foreground_handle.return_value = window.handle
        backend.list_windows.return_value = [window]
        target = self.controller.capture_target = WindowCaptureTarget("Game", backend)
        target.bind_window(window)
        prepared = self.controller.prepare_live_scope(cancellation=self.cancellation)
        backend.get_window.return_value = None
        target.retry_geometry()
        backend.get_window.return_value = window
        self.assertFalse(prepared.accept())
        self.assert_outcome("target-changed")

    def test_empty_ocr_remains_distinct_from_story_mismatch(self):
        self.read.return_value = (None, "")
        self.assertFalse(self.identify())
        self.assert_outcome("no-dialog-text")

    def test_uncertain_snapshot_reports_uncertainty_without_matching(self):
        result = OCRResult(self.line.speaker, self.line.text, 25, "test", 1)
        serial = self.controller.observation_serial
        recovery = self.controller.navigation.recovery
        discard = self.enterContext(
            patch.object(recovery, "discard_locked", wraps=recovery.discard_locked)
        )
        self.read.side_effect = read_scope_snapshot
        with (
            patch(
                "vntts.dialog_capture.analyze_dialog_snapshot",
                return_value=(Mock(), None, result),
            ),
            patch.object(self.controller.recognition, "resolve_initial_line") as probe,
        ):
            self.assertFalse(self.identify())

        self.assertEqual(
            self.controller.live_scope_identification_failure, "ocr-uncertain"
        )
        self.assertEqual(self.controller.observation_serial, serial + 1)
        discard.assert_called_once_with()
        self.controller.live_reader.invalidate_observation.assert_called_once_with()
        self.controller.status_handler.assert_called_once_with(
            "OCR uncertain: 25% (requires 60%). Waiting for readable text. Check the reading areas if the text moved."
        )
        self.assertNotIn(self.line.text, repr(self.controller.status_handler.call_args))
        probe.assert_not_called()
        self.assert_outcome("ocr-uncertain")
        self.assertNotIn(self.line.text, repr(self.events.call_args))

    def test_cancellation_between_focus_check_and_uncertainty_does_not_commit(self):
        result = OCRResult(self.line.speaker, self.line.text, 25, "test", 1)
        serial = self.controller.observation_serial
        evidence = self.controller.recognition.evidence
        admit = evidence.uncertain

        def read(_request, uncertain):
            uncertain(result, 60)
            return None, ""

        def cancel_then_admit(*args, **kwargs):
            self.cancellation.set()
            return admit(*args, **kwargs)

        self.read.side_effect = read
        with patch.object(evidence, "uncertain", side_effect=cancel_then_admit):
            self.assertFalse(self.identify())

        self.assert_outcome("cancelled")
        self.assertEqual(self.controller.observation_serial, serial)
        self.controller.live_reader.invalidate_observation.assert_not_called()

    def test_stale_uncertain_snapshot_has_no_uncertainty_side_effects(self):
        controller = self.controller
        settings = controller.settings
        matcher = controller.dialogue_matcher
        window = self.target.last_window
        serial = controller.observation_serial
        result = OCRResult(self.line.speaker, self.line.text, 25, "test", 1)
        changes = (
            ("cancellation", self.cancellation.set, "cancelled", 0),
            ("stop", controller.stop_live, "cancelled", 1),
            (
                "token",
                lambda: setattr(controller, "live_scope_identification_token", "new"),
                "cancelled",
                0,
            ),
            (
                "observation",
                controller.recognition.invalidate,
                "cancelled",
                1,
            ),
            (
                "target",
                lambda: setattr(controller, "capture_target", Mock()),
                "target-changed",
                0,
            ),
            (
                "window",
                lambda: setattr(
                    self.target, "last_window", SimpleNamespace(handle=43, process_id=8)
                ),
                "target-changed",
                0,
            ),
            (
                "settings",
                lambda: setattr(controller, "settings", AppSettings()),
                "target-changed",
                0,
            ),
            (
                "matcher",
                lambda: setattr(
                    controller,
                    "dialogue_matcher",
                    DialogueMatcher((self.line,)),
                ),
                "target-changed",
                0,
            ),
            (
                "focus",
                lambda: setattr(self.target.is_focused, "return_value", False),
                "focus-lost",
                0,
            ),
        )
        for name, change, outcome, serial_increment in changes:
            with self.subTest(change=name):
                self.cancellation.clear()
                controller.capture_target = self.target
                controller.settings = settings
                controller.dialogue_matcher = matcher
                controller.recognition.serial = serial
                controller.dialog_handler.reset_mock()
                controller.status_handler.reset_mock()
                controller.live_reader.invalidate_observation.reset_mock()
                self.target.last_window = window
                self.target.is_focused.return_value = True

                def read(request, uncertain):
                    uncertain(result, settings.ocr_minimum_confidence)
                    controller.dialog_handler.assert_not_called()
                    change()
                    return None, ""

                self.read.side_effect = read
                with patch.object(
                    controller.recognition, "resolve_initial_line"
                ) as probe:
                    self.assertFalse(self.identify())

                self.assertEqual(
                    controller.observation_serial, serial + serial_increment
                )
                controller.live_reader.invalidate_observation.assert_not_called()
                probe.assert_not_called()
                self.assert_outcome(outcome)
                if name != "token":
                    self.assertEqual(
                        controller.live_scope_identification_failure, outcome
                    )

    def test_story_mismatch_has_matcher_evidence_without_dialogue(self):
        self.read.return_value = ("Private name", "Unrelated private dialogue.")
        self.assertFalse(self.identify())
        self.assert_outcome("story-line-no-match")
        self.assertEqual(
            self.events.call_args.kwargs["match_result"], "expected-no-match"
        )
        self.assertNotIn("private", repr(self.events.call_args).lower())

    def test_capture_error_records_type_without_error_message(self):
        self.read.side_effect = ValueError("private screenshot location")
        with self.assertRaises(ValueError):
            self.identify()
        self.assert_outcome("error")
        self.assertEqual(self.events.call_args.kwargs["error_type"], "ValueError")
        self.assertNotIn("private", repr(self.events.call_args))

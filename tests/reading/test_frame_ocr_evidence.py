import unittest
import weakref
from dataclasses import replace
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw
from vntts_artifacts.generated_audio import text_sha256

from tests import test_controller_transition_observation
from vntts.controller import AppController
from vntts.dialog_capture import (
    CapturedDialogFrame,
    OCRUncertainError,
)
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.result import OCRResult
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.frames import FrameContext, FrameSnapshot
from vntts.reading.live_ocr.contracts import RecognizedDialog, SilentDialogRoute
from vntts.reading.live_ocr.evidence import DialogFrameEquivalence
from vntts.reading.live_ocr.recognition import recognize_current_frame
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import IncrementalDialogTracker
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


class LiveFrameOCREvidenceTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch("vntts.reading.ocr_runtime.ReadingOCR.configure_native")
        )
        self.controller = AppController(AppSettings(ocr_minimum_confidence=80))
        self.controller.voice_router = SimpleNamespace(
            registry=CharacterVoiceRegistry()
        )
        self.controller.uncertain_frame_recorder = None
        self.controller.diagnostics.publish = Mock()
        self.controller._resolve_voice_label = Mock(return_value="Story voice")
        self.controller.navigation.transitions.stable_frame_owner = Mock(
            return_value="event-1"
        )
        self.controller.capture.is_game_focused = Mock(return_value=True)
        self.controller.status_handler = Mock()
        self.controller.thread_pool_executor_factory = Mock(return_value=Mock())
        self.controller.runtime_lifecycle._construct_live_runtime()
        self.reader = self.controller.live_reader

    @staticmethod
    def frame():
        return CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)

    @staticmethod
    def ellipsis_frame(offset=0):
        image = Image.new("RGB", (300, 100), "#202020")
        for left in (12, 24, 36):
            ImageDraw.Draw(image).rectangle(
                (left + offset, 60, left + offset + 3, 63), fill="white"
            )
        return CapturedDialogFrame(image, 0)

    def recognize(self, frame, result):
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result", return_value=result
        ):
            return self.controller.recognition.recognize_frame(frame)

    def test_runtime_wires_validated_ocr_comparison_without_changing_spoken_text(self):
        before, after = self.frame(), self.frame()
        self.assertIsInstance(self.reader.frame_equivalent, DialogFrameEquivalence)
        self.assertFalse(self.reader.frame_equivalent(before, after))
        original = OCRResult("", "We meet again...", 95, "balanced", 1)
        changed = replace(original, text="We meet again!!!")

        first = self.recognize(before, original)
        second = self.recognize(after, changed)

        self.assertEqual(first[1], original.text)
        self.assertEqual(second[1], changed.text)
        self.assertTrue(self.reader.frame_equivalent(before, after))
        self.assertEqual((original.character, changed.character), ("", ""))

    def test_settings_refresh_replaces_cached_evidence_and_confidence_threshold(self):
        before, after = self.frame(), self.frame()
        result = OCRResult("Ada", "Visible dialogue.", 85, "balanced", 1)
        self.recognize(before, result)
        self.recognize(after, result)
        previous_comparison = self.reader.frame_equivalent
        self.assertTrue(previous_comparison(before, after))
        self.assertTrue(
            self.controller.apply_settings(
                replace(self.controller.settings, ocr_minimum_confidence=90)
            )
        )

        comparison = self.reader.frame_equivalent
        self.assertIsNot(comparison, previous_comparison)
        self.assertFalse(comparison(before, after))
        for frame in (before, after):
            with self.assertRaises(OCRUncertainError):
                self.recognize(frame, result)
        self.assertFalse(comparison(before, after))
        for frame in (before, after):
            self.recognize(frame, replace(result, confidence=95))
        self.assertTrue(comparison(before, after))

    def test_retired_route_releases_pixels_and_cannot_identify_a_reused_id(self):
        comparison = self.reader.frame_equivalent
        context = (self.reader.run_id, "event-1")
        previous = replace(self.frame(), canonical_image=Image.new("RGB", (480, 320)))
        current = self.frame()
        comparison.record_admitted(
            previous, "Ada", "Hello.", (self.reader.run_id, None)
        )
        comparison.bind_route(previous, context)
        comparison.record_admitted(current, "Ada", "Hello.", context)
        self.assertTrue(comparison(previous, current))

        old_id = id(previous)
        references = [
            weakref.ref(x) for x in (previous, previous.image, previous.canonical_image)
        ]
        del previous
        self.assertTrue(all(reference() is None for reference in references))

        fresh = self.frame()
        with patch(
            "vntts.reading.live_ocr.evidence.id",
            side_effect=lambda frame: old_id if frame is fresh else id(frame),
            create=True,
        ):
            comparison.bind_route(fresh, context)
            self.assertFalse(comparison(fresh, current))

    def test_callback_frames_without_weak_references_keep_identity_checks(self):
        comparison = self.reader.frame_equivalent
        before, after = SimpleNamespace(), SimpleNamespace()
        for frame in (before, after):
            comparison.record_admitted(
                frame, "Ada", "Hello.", (self.reader.run_id, "event-1")
            )
        self.assertTrue(comparison(before, after))
        self.assertFalse(comparison(before, SimpleNamespace()))

    def test_visual_ellipsis_with_zero_ocr_confidence_advances_once_after_fresh_ocr(
        self,
    ):
        fixture = (
            test_controller_transition_observation.ControllerTransitionObservationTest()
        )
        controller, lines = fixture.controller()
        controller.settings = replace(
            controller.settings, auto_advance_enabled=True, capture_mode="window"
        )
        plan = controller.navigation.plan
        plan.events["event-2"] = replace(
            plan.events["event-2"], kind="silent", line_id=None
        )
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.uncertain_frame_recorder = None
        controller.diagnostics.publish = Mock()
        controller._resolve_voice_label = Mock(return_value="Story voice")
        controller.capture.is_game_focused = Mock(return_value=True)
        controller.error_handler = Mock()
        controller.thread_pool_executor_factory = Mock(return_value=Mock())
        controller.runtime_lifecycle._construct_live_runtime()
        reader = controller.live_reader
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.dispatch_advance()
        before, after = self.ellipsis_frame(), self.ellipsis_frame(offset=1)
        result = OCRResult("Cornerstone", "", 0, "balanced", 1, speaker_confidence=95)
        tracker = IncrementalDialogTracker()
        reader.ocr.tracker_factory = lambda **_options: tracker
        reader.capture.policy_factory = lambda **_options: Mock(
            observe=Mock(return_value=reader.capture.interval_seconds)
        )

        def process(frame, raw_result, fingerprint):
            stop = Event()

            def recognize(*_args, **_kwargs):
                stop.set()
                return raw_result

            reader.frames.publish_locked(
                frame,
                captured_at=monotonic(),
                fingerprint=fingerprint,
                visible=True,
                complete=True,
            )
            with patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                side_effect=recognize,
            ) as ocr:
                reader.ocr.run(stop)
                ocr.assert_called_once()

        with (
            patch("vntts.reading.advance.timers.Timer"),
            patch("vntts.reading.advance.input.DialogueAdvancer") as advancer,
        ):
            advancer.return_value.advance.return_value = True
            self.assertEqual(
                controller.navigation.transitions.stable_frame_owner(), "event-1"
            )
            process(before, result, "route")
            self.assertEqual(cursor.current_event_id, "event-2")
            self.assertEqual(
                reader.last_accepted_observation, SilentDialogRoute("event-2")
            )
            self.assertEqual(reader.advance.ready_generation, tracker.generation)
            self.assertIs(reader.frames.routed.frame, before)
            reader.advance.request(tracker.generation)
            advancer.return_value.advance.assert_not_called()
            process(after, result, "fresh-offset")
            self.assertTrue(reader.frame_equivalent(before, after))
            advancer.return_value.advance.assert_called_once_with()
            generation = tracker.generation
            self.assertEqual(reader.advance.pending_generation, generation)
            process(self.ellipsis_frame(offset=2), result, "duplicate")
            reader.advance.request(tracker.generation)
            advancer.return_value.advance.assert_called_once_with()
            self.assertEqual(reader.active_generation, generation)
            self.assertEqual(
                controller.diagnostics.publish.call_args.args[0].confidence, 0
            )
            self.assertEqual(result.confidence, 0)
            reader.speech_executor.submit.assert_not_called()
            reader.playback_executor.submit.assert_not_called()
            process(
                self.frame(),
                OCRResult(lines[2].speaker, lines[2].text, 95, "balanced", 1),
                "next-dialogue",
            )
            self.assertEqual(cursor.current_event_id, "event-3")
            self.assertIsNone(reader.advance.pending_generation)
            advancer.return_value.advance.assert_called_once_with()
            controller.error_handler.assert_not_called()

    def test_visual_admission_keeps_unreadable_and_uncertain_speaker_rejected(self):
        before = self.ellipsis_frame()
        accepted = OCRResult("Cornerstone", "...", 0, "balanced", 1)
        self.recognize(before, accepted)
        for frame, rejected in (
            (self.frame(), replace(accepted, text="???")),
            (self.frame(), replace(accepted, text="\ufffd")),
            (self.frame(), accepted),
            (self.ellipsis_frame(), replace(accepted, speaker_confidence=20)),
            (self.ellipsis_frame(), replace(accepted, speaker_note="Unreadable name")),
        ):
            with self.subTest(text=rejected.text, note=rejected.speaker_note):
                with self.assertRaises(OCRUncertainError):
                    self.recognize(frame, rejected)
                self.assertFalse(self.reader.frame_equivalent(before, frame))

        empty = self.frame()
        self.recognize(empty, replace(accepted, text=""))
        self.assertFalse(self.reader.frame_equivalent(before, empty))

    def test_admitted_symbol_evidence_preserves_distinct_symbol_identity(self):
        before = self.ellipsis_frame()
        self.recognize(before, OCRResult("Cornerstone", "...", 0, "balanced", 1))
        for symbols in ("?", "?!", "♪"):
            with self.subTest(symbols=symbols):
                after = self.frame()
                self.recognize(
                    after, OCRResult("Cornerstone", symbols, 95, "balanced", 1)
                )
                self.assertFalse(self.reader.frame_equivalent(before, after))

    def test_canonical_speaker_resolution_supplies_validated_evidence(self):
        text = "The prepared story contains this complete sentence."
        line = ChapterDialogue("line", "chapter", 1, "Ada", text, text_sha256(text))
        self.controller.dialogue_matcher = DialogueMatcher((line,))
        before, after = self.frame(), self.frame()

        first = self.recognize(before, OCRResult("Unreadable", text, 95, "balanced", 1))
        second = self.recognize(after, OCRResult("", text, 95, "balanced", 1))

        self.assertIsInstance(first, RecognizedDialog)
        self.assertEqual(first.character, "Ada")
        self.assertEqual(second.character, "Ada")
        self.assertTrue(self.reader.frame_equivalent(before, after))

    def test_confident_story_dialogue_rescues_low_raw_speaker_for_evidence(self):
        text = "The prepared story contains this complete sentence."
        line = ChapterDialogue("line", "chapter", 1, "Ada", text, text_sha256(text))
        self.controller.dialogue_matcher = DialogueMatcher((line,))
        before, after = self.frame(), self.frame()
        confident = OCRResult("Unreadable", text, 95, "balanced", 1)
        uncertain = replace(confident, confidence=50, dialogue_confidence=95)

        first = self.recognize(before, confident)
        second = self.recognize(after, uncertain)

        self.assertIsInstance(first, RecognizedDialog)
        self.assertEqual(second, first)
        self.assertTrue(self.reader.frame_equivalent(before, after))

    def test_owned_prefix_evidence_keeps_the_actually_recognized_text(self):
        text = "The prepared story contains this complete sentence."
        line = ChapterDialogue("line", "chapter", 1, "Ada", text, text_sha256(text))
        self.controller.dialogue_matcher = DialogueMatcher((line,))
        self.controller.navigation.prefix.expected_line_locked = Mock(return_value=line)
        before, after = self.frame(), self.frame()
        prefix = "The prepared story"

        recognized = self.recognize(before, OCRResult("Ada", prefix, 95, "balanced", 1))
        self.recognize(after, OCRResult("Ada", text, 95, "balanced", 1))

        self.assertEqual(recognized, ("Ada", prefix))
        self.assertFalse(self.reader.frame_equivalent(before, after))

    def test_canonical_resolution_retains_observed_body_separately(self):
        text = "The prepared story contains this complete sentence."
        line = ChapterDialogue("line", "chapter", 1, "Ada", text, text_sha256(text))
        self.controller.dialogue_matcher = DialogueMatcher((line,))
        raw = text.replace("sentence", "sentenee")

        recognized = self.recognize(
            self.frame(), OCRResult("Ada", raw, 95, "balanced", 1)
        )

        self.assertIsInstance(recognized, RecognizedDialog)
        self.assertEqual(recognized.text, text)
        self.assertEqual(recognized.observed_text, raw)

    def test_corrections_are_shared_by_spoken_text_and_frame_evidence(self):
        before, after = self.frame(), self.frame()
        self.controller.correction_dictionary = OCRCorrectionDictionary(
            {"Mareus": "Marcus", "misread": "correct"}
        )
        original = OCRResult("Mareus", "The misread sentence.", 95, "balanced", 1)
        corrected = replace(original, character="Marcus", text="The correct sentence.")

        first = self.recognize(before, original)
        second = self.recognize(after, corrected)

        self.assertEqual(first, second)
        self.assertTrue(self.reader.frame_equivalent(before, after))

    def test_rejected_ocr_cannot_supply_frame_evidence(self):
        before, after = self.frame(), self.frame()
        result = OCRResult("Ada", "Unresolved dialogue.", 95, "balanced", 1)
        self.recognize(before, result)
        with self.assertRaises(OCRUncertainError):
            self.recognize(after, replace(result, confidence=50))

        self.assertFalse(self.reader.frame_equivalent(before, after))

    def test_owner_and_run_changes_invalidate_evidence(self):
        for barrier in ("owner", "run"):
            with self.subTest(barrier=barrier):
                before, after = self.frame(), self.frame()
                result = OCRResult("Ada", "Visible dialogue.", 95, "balanced", 1)
                self.recognize(before, result)
                self.recognize(after, result)
                self.assertTrue(self.reader.frame_equivalent(before, after))
                if barrier == "owner":
                    self.controller.navigation.transitions.stable_frame_owner.return_value = "event-2"
                else:
                    self.reader.run_id = "replacement-run"
                self.assertFalse(self.reader.frame_equivalent(before, after))

    def test_ocr_finishing_after_context_change_keeps_its_starting_context(self):
        before, after = self.frame(), self.frame()
        result = OCRResult("Ada", "Visible dialogue.", 95, "balanced", 1)

        def change_owner(*_args, **_kwargs):
            self.controller.navigation.transitions.stable_frame_owner.return_value = (
                "event-2"
            )
            return result

        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result",
            side_effect=change_owner,
        ):
            self.controller.recognition.recognize_frame(before)
        self.recognize(after, result)

        self.assertFalse(self.reader.frame_equivalent(before, after))

    def test_initial_canonical_route_keeps_its_anchor_under_new_owner(self):
        fixture = (
            test_controller_transition_observation.ControllerTransitionObservationTest()
        )
        controller, lines = fixture.controller()
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.uncertain_frame_recorder = None
        controller.diagnostics.publish = Mock()
        controller._resolve_voice_label = Mock(return_value="Story voice")
        controller.capture.is_game_focused = Mock(return_value=True)
        controller.thread_pool_executor_factory = Mock(return_value=Mock())
        controller.runtime_lifecycle._construct_live_runtime()
        reader = controller.live_reader
        reader.requests.schedule_tracked = Mock()
        before, after = self.frame(), self.frame()
        reader.frames.latest = FrameSnapshot(
            before, fingerprint="initial", visible=True, version=1
        )
        stop = Event()
        result = OCRResult("Ada", lines[0].text, 95, "balanced", 1)

        def recognize(*_args, **_kwargs):
            stop.set()
            return result

        self.assertIsNone(controller.navigation.transitions.stable_frame_owner())
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result", side_effect=recognize
        ):
            reader.ocr.run(stop)
        self.assertEqual(
            controller.navigation.transitions.stable_frame_owner(), "event-1"
        )
        self.assertIs(reader.frames.routed.frame, before)
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result", return_value=result
        ):
            controller.recognition.recognize_frame(after)

        self.assertTrue(reader.frame_equivalent(before, after))

    def test_invalidated_or_mismatched_route_cannot_rebind_old_owner_evidence(self):
        for barrier in ("uncertain", "frame", "fingerprint", "republished"):
            with self.subTest(barrier=barrier):
                before, after = self.frame(), self.frame()
                result = OCRResult("Ada", "Visible dialogue.", 95, "balanced", 1)
                self.controller.navigation.transitions.stable_frame_owner.return_value = "event-1"
                self.recognize(before, result)
                self.controller.navigation.transitions.stable_frame_owner.return_value = "event-2"
                self.recognize(after, result)
                snapshot = FrameSnapshot(before, fingerprint="route", version=1)
                self.reader.frames.uncertain = barrier == "uncertain"
                self.reader.frames.routed = {
                    "uncertain": snapshot,
                    "frame": replace(snapshot, frame=after),
                    "fingerprint": replace(snapshot, fingerprint="different"),
                    "republished": replace(snapshot, version=2),
                }[barrier]

                self.controller.recognition.evidence.bind_route(
                    snapshot, "ocr", result.character, result.text
                )

                self.assertFalse(self.reader.frame_equivalent(before, after))
                self.reader.frames.uncertain = False
                self.reader.frames.routed = snapshot
                self.controller.recognition.evidence.bind_route(
                    snapshot, "ocr", result.character, result.text
                )
                self.assertTrue(self.reader.frame_equivalent(before, after))

    def test_unrecognized_latest_replacing_source_during_ocr_stays_stale(self):
        anchor, source, latest = self.frame(), self.frame(), self.frame()
        result = OCRResult("Ada", "Visible dialogue.", 95, "balanced", 1)
        self.controller.dialogue_matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "line",
                    "chapter",
                    1,
                    result.character,
                    result.text,
                    text_sha256(result.text),
                ),
            )
        )
        self.recognize(anchor, result)
        self.reader.frames.routed = FrameSnapshot(anchor)
        self.reader.frames.latest = FrameSnapshot(
            source, fingerprint="source", visible=True, version=1
        )
        self.reader.pipeline.handler = Mock()
        policy = Mock()
        self.reader.capture.policy_factory = lambda **_: policy

        def replace_capture(*_args, **_kwargs):
            self.reader.frames.publish_locked(
                latest,
                fingerprint="unrecognized-latest",
                visible=True,
                complete=False,
                captured_at=None,
            )
            return result

        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result",
            side_effect=replace_capture,
        ) as recognize:
            observation = recognize_current_frame(
                self.reader, FrameContext.capture_locked(self.reader), "legacy"
            )

        self.assertIsNone(observation)
        self.assertIsNone(self.reader.fully_observed_dialog())
        recognize.assert_called_once()
        policy.observe.assert_not_called()
        self.assertTrue(self.reader.frame_equivalent(anchor, source))
        self.assertFalse(self.reader.frame_equivalent(source, latest))
        details = self.reader.pipeline.handler.call_args.kwargs
        self.assertEqual(details["outcome"], "stale")
        self.assertEqual(details["reason"], "ocr-capture-replaced-during-validation")

    def test_reader_and_controller_dispatch_share_semantic_visual_evidence(self):
        before, after = self.frame(), self.frame()
        result = OCRResult("Ada", "Visible dialogue...", 95, "balanced", 1)
        self.recognize(before, result)
        self.recognize(after, replace(result, text="Visible dialogue!!!"))
        self.reader.frames.routed = FrameSnapshot(before, fingerprint="route")
        self.reader.frames.latest = FrameSnapshot(
            after, fingerprint="latest", visible=True
        )
        self.reader.active_generation = 3
        self.reader.advance.ready_generation = 3
        dispatch = Mock(return_value=True)

        def guarded_dispatch():
            if not self.controller.navigation.advance.visual_guard(self.reader)():
                return False
            return dispatch()

        self.reader.advance.callback = guarded_dispatch
        with patch("vntts.reading.advance.timers.Timer"):
            self.reader.advance.dispatch(3)

        dispatch.assert_called_once_with()
        self.assertEqual(self.reader.advance.pending_generation, 3)

    def test_matching_fingerprint_cannot_authorize_unrecognized_frame(self):
        before, after = self.frame(), self.frame()
        result = OCRResult("Ada", "Visible dialogue.", 95, "balanced", 1)
        self.recognize(before, result)
        self.reader.frames.routed = FrameSnapshot(before, fingerprint="same")
        self.reader.frames.latest = FrameSnapshot(
            after, fingerprint="same", visible=True
        )

        self.assertFalse(self.controller.navigation.advance.visual_guard(self.reader)())

    def test_dispatch_guard_rejects_capture_replacement_after_comparison(self):
        before, after = self.frame(), self.frame()
        result = OCRResult("Ada", "Visible dialogue.", 95, "balanced", 1)
        self.recognize(before, result)
        self.recognize(after, result)
        self.reader.frames.routed = FrameSnapshot(before, fingerprint="route")
        self.reader.frames.latest = FrameSnapshot(
            after, fingerprint="latest", visible=True
        )
        guard = self.controller.navigation.advance.visual_guard(self.reader)
        self.assertTrue(guard())

        self.reader.frames.publish_locked(
            self.frame(),
            fingerprint="updated",
            captured_at=None,
            visible=True,
            complete=False,
        )

        self.assertFalse(guard())


if __name__ == "__main__":
    unittest.main()

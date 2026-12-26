import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts_artifacts.generated_audio import text_sha256

from tests import test_controller_transition_observation as transitions
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.ocr.result import OCRResult
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.frames import FrameSnapshot
from vntts.reading.matching.matcher import DialogueMatcher


class PreparedCurrentOCRRecoveryTest(unittest.TestCase):
    text = "The supplies are stored beside the locked cellar."

    def matcher(self, *extra):
        rows = tuple(
            ChapterDialogue(
                f"line-{index}", "chapter", index, speaker, text, text_sha256(text)
            )
            for index, (speaker, text) in enumerate((("Ada", self.text), *extra), 1)
        )
        matcher = DialogueMatcher(rows)
        matcher.select_line_id(rows[0].line_id)
        return matcher, rows

    def test_fully_seen_current_line_recovers_one_missing_edge_letter(self):
        for observed in (self.text[1:], self.text[:-2] + "."):
            with self.subTest(observed=observed):
                matcher, rows = self.matcher()
                line, _ = matcher.resolve_complete_among(
                    "Ada",
                    observed,
                    (rows[0].line_id,),
                    fully_observed_line_id=rows[0].line_id,
                )
                self.assertEqual(line, rows[0])

    def test_boundary_recovery_requires_fully_seen_current_owner(self):
        for current, seen in ((True, None), (False, "line-1")):
            with self.subTest(current=current, seen=seen):
                matcher, rows = self.matcher(("Ada", "Birds fill the garden."))
                if not current:
                    matcher.select_line_id(rows[1].line_id)
                line, _ = matcher.resolve_complete_among(
                    "Ada",
                    self.text[:-2] + ".",
                    tuple(row.line_id for row in rows),
                    fully_observed_line_id=seen,
                )
                self.assertIsNone(line)

    def test_fully_seen_owner_does_not_complete_an_unseen_target(self):
        target = "Birds gather beside the fountain."
        matcher, rows = self.matcher(("Ada", target))
        line, _ = matcher.resolve_complete_among(
            "Ada",
            target[:-2] + ".",
            tuple(row.line_id for row in rows),
            fully_observed_line_id=rows[0].line_id,
        )
        self.assertIsNone(line)

    def test_completed_owner_reuse_keeps_speaker_and_similarity_bounds(self):
        for speaker, observed, accepted in (
            ("Bob", self.text[:-2] + ".", False),
            ("", self.text[:-2] + ".", False),
            ("Ada", "The supplies are stored beside the locked cell.", True),
            ("Ada", "The supplies are stored beside the locked garden.", False),
            ("Ada", "The supplies are stored beside the locked", False),
        ):
            with self.subTest(speaker=speaker, observed=observed):
                matcher, rows = self.matcher()
                line, _ = matcher.resolve_complete_among(
                    speaker,
                    observed,
                    (rows[0].line_id,),
                    fully_observed_line_id=rows[0].line_id,
                )
                self.assertIs(line, rows[0] if accepted else None)

    def test_completed_owner_reuse_has_no_numeric_or_word_specific_veto(self):
        for text, observed in (
            ("There is no one.", "There is no on."),
            ("There are 12.", "There are 1."),
        ):
            with self.subTest(text=text):
                matcher = DialogueMatcher(
                    (
                        ChapterDialogue(
                            "line-1", "chapter", 1, "Ada", text, text_sha256(text)
                        ),
                    )
                )
                matcher.select_line_id("line-1")
                self.assertIsNone(
                    matcher.resolve_complete_among("Ada", observed, ("line-1",))[0]
                )
                line, _ = matcher.resolve_complete_among(
                    "Ada", observed, ("line-1",), fully_observed_line_id="line-1"
                )
                self.assertIs(line, matcher.line_for_id("line-1"))

    def test_current_owner_cannot_win_against_competing_target(self):
        matcher, rows = self.matcher(("Ada", self.text.replace("cellar", "cellad")))
        line, _ = matcher.resolve_complete_among(
            "Ada",
            self.text[:-2] + ".",
            tuple(row.line_id for row in rows),
            fully_observed_line_id=rows[0].line_id,
        )
        self.assertIsNone(line)

    def test_spoken_current_line_rebinds_after_boundary_ocr_loss_without_replay(self):
        fixture = transitions.ControllerTransitionObservationTest()
        controller, lines = fixture.controller((self.text, "Birds fill the garden."))
        harness = fixture.reader_harness(controller)
        reader = harness.reader
        controller.speech_backend = SimpleNamespace(
            name="fixture",
            prepare_playback=lambda _speaker, text: PreparedPlayback(
                text, None, None, None, "generated:fixture"
            ),
            play_prepared=lambda _prepared, **_options: PlaybackOutcome(
                PlaybackStatus.COMPLETED, 1.0, audio_source="generated"
            ),
        )

        def recognize(frame, *_args, result_resolver, **_kwargs):
            result = result_resolver(
                OCRResult(frame["character"], frame["text"], 95, "fixture", 1)
            )
            return result.character, result.text

        with (
            patch(
                "vntts.reading.recognition.recognize_live_frame", side_effect=recognize
            ),
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
        ):
            harness.start()
            try:
                harness.push(
                    "Ada", self.text, background="complete", fingerprint="full"
                )
                self.assertEqual(
                    controller.recognition.fully_observed_line_id(), lines[0].line_id
                )
                harness.finish_playback()
                self.assertEqual(
                    controller.recognition.fully_observed_line_id(), lines[0].line_id
                )
                accepted = tuple(reader.speech.accepted)
                for background in ("ocr-a", "ocr-b"):
                    harness.push(
                        "Ada",
                        self.text[:-2] + ".",
                        background=background,
                        fingerprint="missing-last-letter",
                        expected=("Ada", self.text),
                    )
                self.assertEqual(tuple(reader.speech.accepted), accepted)
                self.assertFalse(reader.frames.uncertain)
                self.assertEqual(
                    reader.frames.routed.fingerprint, "missing-last-letter"
                )
                self.assertEqual(
                    reader.advance.ready_generation, reader.active_generation
                )
                self.assertTrue(harness.timer_scheduler.pending("request"))
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_canonical_payload_lookup_preserves_visible_story_owner(self):
        fixture = transitions.ControllerTransitionObservationTest()
        for checksum in (None, "0" * 64, "valid"):
            with self.subTest(checksum=checksum):
                controller, lines = fixture.controller()
                successor = (
                    lines[1]
                    if checksum == "valid"
                    else replace(lines[1], text_sha256=checksum)
                )
                controller.dialogue_matcher = DialogueMatcher(
                    (lines[0], successor, *lines[2:])
                )
                fixture.accept(controller, lines[0])
                owner = controller.dialogue_matcher.current_match
                cursor = controller.navigation.cursor.snapshot()

                resolved = controller.navigation.canonical_line_locked("event-2")

                self.assertEqual(resolved, successor if checksum == "valid" else None)
                self.assertEqual(controller.dialogue_matcher.current_match, owner)
                self.assertEqual(controller.navigation.cursor.snapshot(), cursor)

    def test_indexed_current_read_rechecks_capture_before_moving_the_cursor(self):
        for change in ("republished", "during-comparison", "equivalent"):
            with self.subTest(change=change):
                fixture = transitions.ControllerTransitionObservationTest()
                controller, lines = fixture.controller()
                fixture.accept(controller, lines[0])
                reader = fixture.reader_harness(controller).reader
                reader.requests.replace_queue = Mock(
                    wraps=reader.requests.replace_queue
                )
                reader.requests.enqueue_line = Mock(return_value=True)
                cursor = controller.navigation.cursor.snapshot()
                captured = FrameSnapshot(object(), visible=True, version=1)
                latest = FrameSnapshot(
                    captured.frame if change == "republished" else object(),
                    visible=True,
                    version=2,
                )
                reader.frames.latest = latest
                controller.navigation.indexed_current_recovery = (
                    lines[1],
                    "event-2",
                    reader.run_id,
                    controller.observation_serial,
                    captured,
                )

                def compare(_before, _after):
                    if change == "during-comparison":
                        with reader.state_lock:
                            reader.frames.publish_locked(
                                object(),
                                fingerprint="replacement",
                                captured_at=None,
                                visible=True,
                                complete=False,
                            )
                    return True

                reader.frame_equivalent = Mock(side_effect=compare)
                accepted = controller.read_indexed_current_dialogue()

                if change == "republished":
                    reader.frame_equivalent.assert_not_called()
                else:
                    reader.frame_equivalent.assert_called_once_with(
                        captured.frame, latest.frame
                    )
                if change == "equivalent":
                    self.assertTrue(accepted)
                    reader.requests.enqueue_line.assert_called_once()
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "event-2"
                    )
                else:
                    self.assertFalse(accepted)
                    reader.requests.replace_queue.assert_not_called()
                    reader.requests.enqueue_line.assert_not_called()
                    self.assertEqual(controller.navigation.cursor.snapshot(), cursor)

    def test_explicit_indexed_current_read_selects_visible_story_owner(self):
        fixture = transitions.ControllerTransitionObservationTest()
        controller, lines = fixture.controller()
        fixture.accept(controller, lines[0])
        controller.live_reader = Mock(run_id="run", emergency_stopped=False)
        controller.navigation.indexed_current_recovery = (
            lines[1],
            "event-2",
            "run",
            controller.observation_serial,
            None,
        )

        self.assertTrue(controller.read_indexed_current_dialogue())

        current = controller.dialogue_matcher.current_match
        self.assertEqual(
            (current.chapter, current.sequence, current.story_order),
            (lines[1].chapter, lines[1].sequence, lines[1].story_order),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")

    def test_low_confidence_boundary_loss_is_not_source_confirmation(self):
        fixture = transitions.ControllerTransitionObservationTest()
        controller, lines = fixture.controller((self.text, "Birds fill the garden."))
        fixture.accept(controller, lines[0])
        controller.recognition.fully_observed_line_id = Mock(
            return_value=lines[0].line_id
        )
        raw = OCRResult("Ada", self.text[:-2] + ".", 41, "fixture", 1)
        resolution = controller.recognition.resolve_result(raw)
        self.assertEqual(resolution.ocr_result, raw)
        self.assertEqual(resolution.match_result, "ocr-uncertain")
        self.assertIsNone(resolution.line)

    def test_owned_prefix_does_not_supply_fully_observed_evidence(self):
        fixture = transitions.ControllerTransitionObservationTest()
        controller, lines = fixture.controller((self.text, "Birds fill the garden."))
        controller.navigation.transitions.expected_prefix_line_locked = Mock(
            return_value=lines[0]
        )
        raw = OCRResult("Ada", "The supplies are stored", 95, "fixture", 1)
        resolution = controller.recognition.resolve_result(raw)
        self.assertEqual(resolution.ocr_result, raw)
        self.assertEqual(resolution.match_result, "owned-prefix")
        self.assertIsNone(resolution.line)
        self.assertIsNone(controller.recognition.fully_observed_line_id())


if __name__ == "__main__":
    unittest.main()

import unittest
from hashlib import sha256
from itertools import product
from threading import Event, Lock
from unittest.mock import Mock, patch

from PIL import Image

from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame, recognize_live_frame
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.areas import CaptureCalibration
from vntts.reading.dialogue import ChapterDialogue, StoryMatchingCancelled
from vntts.reading.frames import ReaderFrames
from vntts.reading.live import LiveDialogReader
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.snapshot import SnapshotSource
from vntts.settings import AppSettings


def row(line_id, text, *, speaker="Hedone", sequence=0, chapter="chapter"):
    return ChapterDialogue(
        line_id, chapter, sequence, speaker, text, sha256(text.encode()).hexdigest()
    )


class CaptionSourceAuthorityTest(unittest.TestCase):
    def setUp(self):
        self.dialogue = row("lower", "The ordinary dialogue is still visible.")
        self.caption = row(
            "caption", "A prepared story caption appears here.", sequence=1
        )
        self.matcher = DialogueMatcher((self.dialogue, self.caption))
        self.matcher.select_line_id(self.dialogue.line_id)
        self.controller = AppController(
            AppSettings(discover_text_layouts=True),
            dialogue_matcher=self.matcher,
        )
        self.image = Image.new("RGB", (400, 300), "navy")
        self.region = DialogRegion(0, 0.7, 1, 0.3)
        self.story = DialogRegion(0, 0, 1, 1)
        self.frame = CapturedDialogFrame(
            self.region.crop(self.image),
            0,
            canonical_image=self.image,
            capture_region=self.region,
        )
        self.worker = Mock()
        self.controller.ocr._scene_worker = self.worker
        self.cancel = Event()

    def line(self, text, *, top=0.3, confidence=95):
        return TextLine(DialogRegion(0.1, top, 0.8, 0.04), text, confidence)

    def select(self, *lines):
        self.worker.detect.return_value = ScreenTextDetection(lines)
        with patch.object(
            self.controller.capture, "story_region", return_value=self.story
        ):
            return self.controller.scene.select(self.frame, cancel_event=self.cancel)

    def test_live_capture_keeps_captions_and_dialogue_when_anecdotes_are_off(self):
        self.controller.settings = self.controller.settings.updated(
            detect_anecdotes=False
        )
        self.worker.detect.side_effect = [
            ScreenTextDetection((self.line(self.caption.text),)),
            ScreenTextDetection((), dialogue_text_present=True),
        ]
        with (
            patch("vntts.reading.capture.capture_live_frame", return_value=self.frame),
            patch.object(
                self.controller.capture,
                "calibration",
                return_value=CaptureCalibration(
                    ("screen", None), self.region, None, self.story
                ),
            ),
            patch.object(
                self.controller.scene.anecdotes, "pending_documents"
            ) as documents,
            patch.object(self.controller.scene.anecdotes, "hold_action") as hold,
        ):
            caption = self.controller.capture.live_frame()
            dialogue = self.controller.capture.live_frame()
        self.assertEqual(caption.layout_kind, "caption")
        self.assertEqual(caption.recognized_result.text, self.caption.text)
        self.assertEqual(dialogue.layout_kind, "dialogue")
        self.assertIs(dialogue.image, self.frame.image)
        self.assertTrue(dialogue.navigation_allowed)
        for request in self.worker.detect.call_args_list:
            self.assertFalse(request.kwargs["detect_anecdotes"])
        documents.assert_not_called()
        hold.assert_not_called()

    def test_unrelated_artwork_keeps_dialogue_even_when_noisy_or_ambiguous(self):
        for lines in (
            (self.line("Ears"),),
            (self.line("Ears", confidence=20),),
            (self.line("Ears"), self.line("5 YEARS ESS", top=0.5)),
        ):
            with self.subTest(lines=lines):
                selected = self.select(*lines)
                self.assertEqual(selected.layout_kind, "dialogue")
                self.assertIs(selected.image, self.frame.image)
                self.assertTrue(selected.navigation_allowed)
                result = OCRResult(
                    self.dialogue.speaker, self.dialogue.text, 95, "dialogue", 1
                )
                with patch(
                    "vntts.dialog_capture.recognize_screenshot_result",
                    return_value=result,
                ):
                    self.assertEqual(
                        recognize_live_frame(selected),
                        (self.dialogue.speaker, self.dialogue.text),
                    )

    def test_prepared_caption_is_eligible_when_the_dialogue_body_is_empty(self):
        for top in (0.05, 0.5):
            with self.subTest(top=top):
                selected = self.select(
                    self.line(self.caption.text, top=top),
                    self.line("Ears", top=0.2, confidence=20),
                )
                self.assertEqual(selected.layout_kind, "caption")
                self.assertEqual(selected.recognized_result.text, self.caption.text)
                self.assertFalse(selected.navigation_allowed)

    def test_detected_dialogue_body_wins_with_or_without_a_prepared_source(self):
        for matcher in (self.matcher, DialogueMatcher()):
            with self.subTest(has_source=matcher.has_dialogue):
                self.controller.dialogue_matcher = matcher
                self.worker.detect.return_value = ScreenTextDetection((), True)
                with (
                    patch.object(
                        self.controller.capture, "story_region", return_value=self.story
                    ),
                    patch.object(matcher, "matching_snapshot") as matching,
                ):
                    selected = self.controller.scene.select(
                        self.frame, cancel_event=self.cancel
                    )
                self.assertEqual(selected.layout_kind, "dialogue")
                self.assertIs(selected.image, self.frame.image)
                self.assertEqual(selected.ocr_regions, self.frame.ocr_regions)
                self.assertEqual(selected.provenance, self.frame.provenance)
                self.assertEqual(
                    selected.navigation_allowed, self.frame.navigation_allowed
                )
                matching.assert_not_called()
                result = OCRResult(
                    self.dialogue.speaker, "Raw lower dialogue.", 95, "dialogue", 1
                )
                with patch(
                    "vntts.dialog_capture.recognize_screenshot_result",
                    return_value=result,
                ):
                    self.assertEqual(
                        recognize_live_frame(selected), (result.character, result.text)
                    )

    def test_raw_lower_text_beats_even_a_known_complete_caption(self):
        selected = self.select(
            self.line("Raw lower dialogue", top=0.8), self.line(self.caption.text)
        )
        self.assertEqual(selected.layout_kind, "dialogue")
        self.assertIs(selected.image, self.frame.image)

    def test_source_prefix_and_ambiguous_source_text_hold_dialogue(self):
        duplicate = row(
            "duplicate", self.caption.text, speaker="Another", chapter="elsewhere"
        )
        for rows, observed in (
            ((self.caption,), "A prepared story caption"),
            ((self.caption, duplicate), self.caption.text),
        ):
            with self.subTest(observed=observed):
                self.controller.dialogue_matcher = DialogueMatcher(rows)
                selected = self.select(self.line(observed), self.line("Ears", top=0.5))
                self.assertEqual(selected.layout_kind, "pending")
                self.assertIsNone(selected.recognized_result)
                self.assertFalse(selected.navigation_allowed)

    def test_known_current_occurrence_disambiguates_duplicate_without_advancing(self):
        duplicate = row(
            "duplicate", self.caption.text, speaker="Another", chapter="elsewhere"
        )
        self.controller.dialogue_matcher = DialogueMatcher(
            (self.dialogue, self.caption, duplicate)
        )
        self.controller.dialogue_matcher.select_line_id(self.dialogue.line_id)
        current = self.controller.dialogue_matcher.current_match
        selected = self.select(self.line(self.caption.text))
        self.assertEqual(selected.layout_kind, "caption")
        self.assertEqual(self.controller.dialogue_matcher.current_match, current)

    def test_equivalent_narrator_caption_keeps_context_unbound_until_unique_successor(
        self,
    ):
        caption = row("caption", "She closes her eyes.", speaker="Narrator")
        successor = row(
            "successor", "The room falls silent.", speaker="Narrator", sequence=1
        )
        matcher = DialogueMatcher(
            (
                caption,
                successor,
                row("duplicate", caption.text, speaker="Narrator", chapter="elsewhere"),
                row(
                    "and",
                    "She closes her eyes and breathes.",
                    speaker="Narrator",
                    chapter="and-chapter",
                ),
                row(
                    "comma",
                    "She closes her eyes, then breathes.",
                    speaker="Narrator",
                    chapter="comma-chapter",
                ),
            )
        )
        self.controller.dialogue_matcher = matcher
        self.controller.prepared_audio = Mock(active=True, snapshot=None, library=None)
        matcher.last_resolution_diagnostics = {"match_result": "unchanged"}

        selected = self.select(self.line(caption.text))
        self.assertEqual(selected.layout_kind, "caption")
        self.assertFalse(selected.navigation_allowed)
        self.assertIsNone(matcher.current_match)
        self.assertEqual(
            matcher.last_resolution_diagnostics, {"match_result": "unchanged"}
        )
        self.worker.detect.assert_called_once_with(
            self.image,
            allowed_region=self.story,
            covered_region=self.region,
            dialogue_region=self.frame.dialogue_text_region,
            detect_anecdotes=True,
            cancel_event=self.cancel,
            detailed=False,
        )
        with patch.object(self.controller.prepared_audio, "refresh"):
            self.assertEqual(
                recognize_live_frame(
                    selected, result_resolver=self.controller.recognition.resolve_text
                ),
                ("Narrator", caption.text),
            )
            self.assertIsNone(matcher.current_match)
            following = self.select(self.line(successor.text))
            self.assertEqual(following.layout_kind, "caption")
            self.assertFalse(following.navigation_allowed)
            self.assertIsNone(matcher.current_match)
            self.assertEqual(
                recognize_live_frame(
                    following, result_resolver=self.controller.recognition.resolve_text
                ),
                ("Narrator", successor.text),
            )
        self.assertEqual(matcher.current_match.chapter, successor.chapter)
        self.assertEqual(matcher.current_match.sequence, successor.sequence)

    def test_equivalent_narrator_caption_preserves_layout_and_confidence_guards(self):
        caption = row("caption", "She closes her eyes.", speaker="Narrator")
        self.controller.dialogue_matcher = DialogueMatcher(
            (
                caption,
                row("duplicate", caption.text, speaker="Narrator", chapter="elsewhere"),
            )
        )
        for lines, expected in (
            ((self.line(caption.text, confidence=20),), "pending"),
            ((self.line(caption.text), self.line(caption.text, top=0.5)), "pending"),
            (
                (self.line(caption.text), self.line("Lower dialogue", top=0.8)),
                "dialogue",
            ),
        ):
            with self.subTest(lines=lines):
                selected = self.select(*lines)
                self.assertEqual(selected.layout_kind, expected)
                self.assertIsNone(selected.recognized_result)
                self.assertEqual(selected.navigation_allowed, expected == "dialogue")
                self.assertIsNone(self.controller.dialogue_matcher.current_match)
        with patch.object(self.controller.capture, "story_region", return_value=None):
            self.worker.detect.reset_mock()
            self.assertIs(self.controller.scene.select(self.frame), self.frame)
            self.worker.detect.assert_not_called()

    def test_equivalent_narrator_caption_waits_for_same_punctuation_continuation(self):
        caption = row("caption", "The gate is open.", speaker="Narrator")
        self.controller.dialogue_matcher = DialogueMatcher(
            (
                caption,
                row("duplicate", caption.text, speaker="Narrator", chapter="elsewhere"),
                row(
                    "continuation",
                    "The gate is open. Follow me.",
                    speaker="Narrator",
                    chapter="continuation-chapter",
                ),
            )
        )
        selected = self.select(self.line(caption.text))
        self.assertEqual(selected.layout_kind, "pending")
        self.assertIsNone(selected.recognized_result)
        self.assertFalse(selected.navigation_allowed)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)

    def test_source_match_does_not_bypass_confidence_or_layout_ambiguity(self):
        for lines in (
            (self.line(self.caption.text, confidence=20),),
            (self.line(self.caption.text), self.line(self.dialogue.text, top=0.5)),
        ):
            with self.subTest(lines=lines):
                self.assertEqual(self.select(*lines).layout_kind, "pending")

    def test_short_and_symbol_story_text_do_not_depend_on_a_length_filter(self):
        for text in ("No!", "?", "...", "Elma"):
            with self.subTest(text=text):
                self.controller.dialogue_matcher = DialogueMatcher(
                    (row("short", text),)
                )
                selected = self.select(self.line(text))
                self.assertEqual(selected.layout_kind, "caption")
                self.assertEqual(selected.recognized_result.text, text)

    def test_saved_correction_participates_without_rewriting_raw_caption_evidence(self):
        self.controller.correction_dictionary = OCRCorrectionDictionary(
            {"unrecognized artwork": self.caption.text}
        )
        selected = self.select(self.line("unrecognized artwork"))
        self.assertEqual(selected.layout_kind, "caption")
        self.assertEqual(selected.recognized_result.text, "unrecognized artwork")

    def test_inspection_uses_one_dictionary_for_caption_selection_and_text(self):
        controller = self.controller
        controller.correction_dictionary = OCRCorrectionDictionary(
            {"unrecognized artwork": self.caption.text}
        )
        self.worker.detect.return_value = ScreenTextDetection(
            (self.line("unrecognized artwork"),)
        )
        calibration = CaptureCalibration(
            ("screen", None), self.region, None, self.story
        )

        def capture(*args, canonical_handler, **kwargs):
            controller.correction_dictionary = OCRCorrectionDictionary({})
            canonical_handler(self.image)
            return self.frame.image, None

        with (
            patch.object(controller.capture, "calibration", return_value=calibration),
            patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
            patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                return_value=OCRResult("Narrator", "", 0, "dialogue", 1),
            ) as dialogue,
            patch.object(controller.diagnostics, "publish") as publish,
        ):
            first = controller.inspect_current_dialog(publish=False)
            dialogue.assert_not_called()
            self.assertEqual(first.text, self.caption.text)
            self.assertTrue(first.corrections)
            second = controller.inspect_current_dialog(publish=False)
            self.assertFalse(second.text)
            dialogue.assert_called_once()
            publish.assert_not_called()

    def test_draft_window_decides_whether_a_readable_lower_line_hides_the_scene(self):
        controller = self.controller
        self.worker.detect.return_value = ScreenTextDetection(
            (self.line(self.caption.text),)
        )

        def capture(*args, canonical_handler, **kwargs):
            canonical_handler(self.image)
            return self.frame.image, None

        game = "Reverse: 1999"
        for saved, draft, expected in (
            ("Novel", game, self.caption.text),
            (game, "Novel", self.dialogue.text),
        ):
            controller.settings = controller.settings.updated(
                capture_mode="window",
                game_window_title=saved,
                detect_anecdotes=False,
                read_map_content=True,
            )
            controller.capture_target = WindowCaptureTarget(saved)
            self.worker.reset_mock()
            with (
                self.subTest(draft=draft),
                patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
                patch(
                    "vntts.dialog_capture.recognize_dialog_image_result",
                    return_value=OCRResult(
                        "Hedone", self.dialogue.text, 95, "dialogue", 1
                    ),
                ) as dialogue,
                patch.object(type(controller.diagnostic_tools), "test_dialog_audio"),
            ):
                _, text = controller.test_current_dialog(
                    prepare_live=Mock(),
                    window=WindowInfo(11, draft, 42),
                    region=self.region,
                    story_region=self.story,
                )
                self.assertEqual(text, expected)
                self.assertEqual(self.worker.detect.called, draft == game)
                self.assertEqual(dialogue.called, draft != game)

    def test_preview_and_live_use_source_authority_without_mutating_matching_state(
        self,
    ):
        self.matcher.last_resolution_diagnostics = {"match_result": "unchanged"}
        current = self.matcher.current_match
        for text, profile in (
            ("Ears", "story-area-empty"),
            (self.caption.text, "caption-ppocr"),
            ("A prepared story caption", "layout-pending"),
        ):
            with self.subTest(text=text):
                self.worker.detect.return_value = ScreenTextDetection(
                    (self.line(text),)
                )
                result = self.controller.preview_story_area(
                    self.image, self.story, self.region, self.cancel
                )
                self.assertEqual(result.profile, profile)
                self.assertEqual(self.matcher.current_match, current)
                self.assertEqual(
                    self.matcher.last_resolution_diagnostics,
                    {"match_result": "unchanged"},
                )

    def test_source_free_story_caption_still_uses_confirmed_scope(self):
        self.controller.dialogue_matcher = DialogueMatcher()
        self.assertEqual(self.select(self.line("Ears")).layout_kind, "caption")
        with patch.object(self.controller.capture, "story_region", return_value=None):
            self.assertIs(self.controller.scene.select(self.frame), self.frame)

    def test_switching_to_source_free_game_does_not_reuse_discovered_source_authority(
        self,
    ):
        self.controller.prepared_audio.current = Mock(discovered_matcher=self.matcher)
        with patch.object(self.controller.capture, "create_target", return_value=None):
            self.controller.apply_settings(
                AppSettings(
                    discover_text_layouts=True, game_window_title="Another game"
                )
            )
        self.assertFalse(self.controller.dialogue_matcher.has_dialogue)
        self.assertEqual(
            self.select(self.line("New game's caption.")).layout_kind, "caption"
        )

    def test_reader_evidence_is_read_without_holding_controller_matching_lock(self):
        lock = Lock()
        self.controller.navigation.lock = lock
        reader = Mock(
            spec=LiveDialogReader,
            stop_event=Event(),
            run_id="reader",
            frames=ReaderFrames(),
        )
        self.controller.live_reader = reader

        def observed():
            self.assertTrue(lock.acquire(blocking=False))
            lock.release()
            return None

        reader.fully_observed_dialog.side_effect = observed
        self.assertEqual(
            self.select(self.line(self.caption.text)).layout_kind, "caption"
        )
        reader.fully_observed_dialog.assert_called_once()

    def test_rebinding_the_same_target_during_dialogue_capture_discards_the_frame(self):
        app = self.controller
        app.settings = app.settings.updated(discover_text_layouts=False)
        target = app.capture_target = WindowCaptureTarget("Novel")
        target.bind_window(WindowInfo(11, "Novel", 42))

        def capture(*args, **kwargs):
            target.bind_window(WindowInfo(12, "Novel", 42))
            return self.frame

        with (
            patch("vntts.reading.capture.capture_live_frame", side_effect=capture),
            patch.object(app.scene, "hold", wraps=app.scene.hold) as hold,
            patch.object(
                app.capture,
                "calibration",
                return_value=CaptureCalibration(
                    ("window", "Novel"), self.region, None, None
                ),
            ),
        ):
            with self.assertRaises(OCRPreviewCancelled):
                app.capture.live_frame()
            hold.assert_not_called()
            self.assertIs(app.capture.live_frame(), self.frame)
        self.worker.detect.assert_not_called()

    def test_snapshot_cannot_adopt_a_new_catalog_between_capture_and_selection(self):
        app = self.controller
        read = SnapshotSource.current(app).prepare(
            "inspect", region=self.region, story_region=self.story
        )
        app.dialogue_matcher = DialogueMatcher()
        with self.assertRaises(OCRPreviewCancelled):
            read.frame_selector(self.frame)
        self.worker.detect.assert_not_called()

    def test_stale_scene_cannot_claim_pixels_from_a_previous_detection(self):
        detections = (
            ScreenTextDetection((self.line(self.caption.text),)),
            ScreenTextDetection((self.line("..."),), anecdote="ellipsis"),
            ScreenTextDetection((), dialogue_text_present=True),
        )
        changes = (
            self.controller.recognition.invalidate,
            lambda: setattr(self.controller, "dialogue_matcher", DialogueMatcher()),
        )
        for detection, change in product(detections, changes):
            with self.subTest(detection=detection, change=change):
                self.controller.dialogue_matcher = self.matcher

                def detect(*args, **kwargs):
                    change()
                    return detection

                self.worker.detect.side_effect = detect
                with (
                    patch.object(
                        self.controller.scene.anecdotes, "silent_reply"
                    ) as silent,
                    patch.object(DialogueMatcher, "matching_snapshot") as snapshot,
                    self.assertRaises(OCRPreviewCancelled),
                ):
                    self.controller.scene.select(
                        self.frame, story_region=self.story, cancel_event=self.cancel
                    )
                silent.assert_not_called()
                snapshot.assert_not_called()

    def test_cancelled_or_replaced_source_cannot_publish_selected_caption(self):
        original = DialogueMatcher.resolve_observation_among

        for invalidate in (
            self.cancel.set,
            lambda: setattr(self.controller, "dialogue_matcher", DialogueMatcher()),
        ):
            with self.subTest(invalidate=invalidate):
                self.cancel.clear()
                self.controller.dialogue_matcher = self.matcher

                def resolve(matcher, *args, **kwargs):
                    result = original(matcher, *args, **kwargs)
                    invalidate()
                    return result

                with (
                    patch.object(
                        DialogueMatcher,
                        "resolve_observation_among",
                        new=resolve,
                    ),
                    self.assertRaises(OCRPreviewCancelled),
                ):
                    self.select(self.line(self.caption.text))

    def test_interrupted_caption_search_cancels_the_scene_without_moving_the_story(
        self,
    ):
        position = self.matcher.current_match
        with (
            patch.object(
                DialogueMatcher,
                "resolve_observation_among",
                side_effect=StoryMatchingCancelled,
            ),
            self.assertRaises(OCRPreviewCancelled),
        ):
            self.select(self.line(self.caption.text))
        self.assertEqual(self.matcher.current_match, position)
        self.assertEqual(
            self.select(self.line(self.caption.text)).layout_kind, "caption"
        )

    def test_stale_silent_reply_cannot_publish_selected_page(self):
        detection = ScreenTextDetection((self.line("..."),), anecdote="ellipsis")
        for reason, invalidate in (
            ("cancelled", self.cancel.set),
            ("shutdown", self.controller.shutdown_requested.set),
            (
                "source replaced",
                lambda: setattr(self.controller, "dialogue_matcher", DialogueMatcher()),
            ),
        ):
            with self.subTest(reason=reason):
                self.cancel.clear()
                self.controller.shutdown_requested.clear()
                self.controller.dialogue_matcher = self.matcher

                def reply(_detection):
                    invalidate()
                    return "scripted-pause"

                with (
                    patch.object(
                        self.controller.scene.anecdotes,
                        "silent_reply",
                        side_effect=reply,
                    ),
                    self.assertRaises(OCRPreviewCancelled),
                ):
                    self.controller.scene.select_caption(
                        self.frame,
                        detection,
                        60,
                        self.controller.scene.begin(self.cancel),
                    )

    def test_silent_page_selection_skips_story_lookup(self):
        lock = self.controller.navigation.lock = Lock()
        for kind, text in (
            ("confirmation", "Choice Completed: New Seeds"),
            ("ellipsis", "..."),
        ):
            detection = ScreenTextDetection((self.line(text),), anecdote=kind)
            for event_id in ("scripted-event", None):
                with self.subTest(kind=kind, event_id=event_id):

                    def reply(observed):
                        self.assertIs(observed, detection)
                        self.assertFalse(lock.locked())
                        return event_id

                    with (
                        patch.object(
                            self.controller.scene.anecdotes,
                            "silent_reply",
                            side_effect=reply,
                        ) as silent,
                        patch.object(self.matcher, "matching_snapshot") as snapshot,
                    ):
                        selected = self.controller.scene.select_caption(
                            self.frame,
                            detection,
                            60,
                            self.controller.scene.begin(self.cancel),
                        )

                    silent.assert_called_once_with(detection)
                    snapshot.assert_not_called()
                    self.assertEqual(selected.layout_id, "anecdote")
                    self.assertEqual(selected.silent_event_id, event_id)
                    if event_id is None:
                        self.assertEqual(selected.layout_kind, "pending")
                        self.assertFalse(selected.navigation_allowed)
                        self.assertIsNone(selected.recognized_result)
                    else:
                        self.assertEqual(selected.layout_kind, "anecdote")
                        self.assertTrue(selected.navigation_allowed)
                        self.assertEqual(selected.recognized_result.text, text)


if __name__ == "__main__":
    unittest.main()

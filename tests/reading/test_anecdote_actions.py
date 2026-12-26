import unittest
from contextlib import ExitStack
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from tests.reading.test_live import QueuedExecutor
from tests.test_dialog_capture import glyph_frame
from vntts.audio.control import pcm_admission_context, playback_pause_context
from vntts.capture.targets import WindowCaptureTarget
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.reverse1999.anecdote_actions import (
    AnecdoteScript,
    anecdote_script,
    load_anecdote_script,
)
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.advance.confirmation import PendingAdvance
from vntts.reading.advance.input import InputRequest
from vntts.reading.advance_click import ClickContinueResult
from vntts.reading.anecdote_documents import visible_document
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.documents import ReadingDocument
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.observation import ReadingLayout
from vntts.reading.session import ReadingSession
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk
from vntts.settings import AppSettings


class AnecdoteActionsTest(unittest.TestCase):
    def test_action_follows_script_order_in_its_own_chapter(self):
        rows = [
            [90, 1, "dialog", "", "", "", 0, ""],
            [10, 1, "effect", "", "", "", 1, ""],
            [20, 2, "aside", "", "", "", 0, ""],
            [11, 1, "options", "", "", "single", 1, ""],
            [21, 2, "v3a2options", "", "", "routes", 1, ""],
            [12, 1, "location", "", "", "", 0, ""],
            [13, 1, "control", "", "", "", 1, "1"],
            [14, 1, "aside", "", "", "", 0, ""],
            [15, 1, "control", "", "", "gesture", 1, "10"],
            [16, 1, "dialog", "", "", "", 0, ""],
            [17, 1, "v3a5Item", "", "", "item", 0, ""],
        ]
        hints = anecdote_script(
            rows,
            {
                "single": "Open the box",
                "routes": "Left#Right",
                "gesture": "Swipe left",
                "item": "Pick up the key",
            },
        )
        self.assertEqual(
            hints.hints,
            {
                "reverse1999:hero-story-plot:90": 'Select "Open the box" in the game.',
                "reverse1999:hero-story-plot:20": 'Select "Left" or "Right" in the game.',
                "reverse1999:hero-story-plot:14": "Swipe left.",
                "reverse1999:hero-story-plot:16": "Pick up the key.",
            },
        )

    def test_unlabeled_swipe_uses_the_gesture_direction(self):
        rows = [
            [10, 1, "aside", "", "", "", 0, ""],
            [11, 1, "control", "", "", "", 1, "10", "", "1#closed#open"],
        ]
        self.assertEqual(
            anecdote_script(rows, {}).hints["reverse1999:hero-story-plot:10"],
            "Swipe left on the illustration.",
        )

    def test_missing_game_files_do_not_disable_reading(self):
        with patch(
            "vntts.games.reverse1999.anecdote_actions.read_regular_text",
            side_effect=FileNotFoundError,
        ):
            self.assertEqual(load_anecdote_script(), AnecdoteScript())

    def test_confirmation_requires_exact_result_and_completed_predecessor(self):
        label = "Choice Completed: New Seeds"
        script = self.controller.scene.anecdotes.script = anecdote_script(
            [
                [10, 1, "aside", "", "", "", 0, ""],
                [11, 1, "options", "", "", "options", 0, ""],
                [19, 1, "system", "", "", "confirmed", 0, ""],
                [12, 1, "aside", "", "", "", 0, ""],
            ],
            {"options": "Plant#Wait", "confirmed": label},
        )
        previous = "reverse1999:hero-story-plot:10"
        self.assertIn(previous, script.hints)
        tracker = self.reader.reading_session.tracker
        tracker.canonical_line_id = previous
        tracker.silent_event_id = None
        self.finish_entry(SpeechChunk(1, "Narrator", "Spring.", line_id=previous))
        row = TextLine(DialogRegion(0.45, 0.6, 0.32, 0.05), label, 99)
        frame = replace(self.frame, canonical_image=self.frame.image)

        def select(line):
            return self.controller.scene.select_caption(
                frame,
                ScreenTextDetection((line,), anecdote="confirmation"),
                60,
                self.controller.scene.begin(Event()),
            )

        for invalid in (
            replace(row, text="Plant"),
            replace(row, text=label[:-1]),
            replace(row, confidence=35),
        ):
            self.assertFalse(select(invalid).navigation_allowed)
            self.assertIsNone(select(invalid).silent_event_id)
        chosen = select(row)
        self.assertEqual(chosen.silent_event_id, "reverse1999:hero-story-plot:19")
        self.assertTrue(chosen.navigation_allowed)
        self.assertEqual(chosen.continue_point, (0.61, 0.625))
        tracker.canonical_line_id = "next"
        self.assertFalse(select(row).navigation_allowed)

    def test_repeated_narration_dots_cannot_infer_a_second_transition(self):
        self.controller.scene.anecdotes.script = anecdote_script(
            [
                [10, 1, "aside", "", "", "", 0, ""],
                [11, 1, "aside", "", "", "pause", 0, ""],
                [12, 1, "aside", "", "", "pause", 0, ""],
            ],
            {"pause": "..."},
        )
        previous = "reverse1999:hero-story-plot:10"
        tracker = self.reader.reading_session.tracker
        tracker.canonical_line_id = previous
        tracker.silent_event_id = None
        self.finish_entry(SpeechChunk(1, "Narrator", "Wait.", line_id=previous))
        dots = TextLine(DialogRegion(0.35, 0.6, 0.02, 0.01), "...", 100)
        detected = ScreenTextDetection((dots,), anecdote="ellipsis")
        earlier = replace(dots, box=replace(dots.box, top=0.56))
        pair = replace(detected, lines=(earlier, dots))
        match = self.controller.scene.anecdotes.silent_reply
        self.assertIsNone(match(pair))
        self.assertIsNone(match(replace(detected, anecdote="narration")))
        self.assertEqual(match(detected), "reverse1999:hero-story-plot:11")
        repeated = replace(self.reader.playback.last_completed, explicit_replay=True)
        self.finish_entry(repeated)
        self.assertIsNone(match(detected))
        self.finish_entry(replace(repeated, resumed_part=(1, 1)))
        self.assertEqual(match(detected), "reverse1999:hero-story-plot:11")
        tracker.observe_silent(match(detected))
        self.reader.requests.schedule_tracked(tracker, [])
        self.assertEqual(match(detected), tracker.silent_event_id)
        self.assertIsNone(
            match(replace(pair, lines=(earlier, replace(dots, text=".."))))
        )
        self.assertEqual(match(pair), "reverse1999:hero-story-plot:12")
        tracker.observe_silent(match(pair))
        self.reader.requests.schedule_tracked(tracker, [])
        self.assertEqual(match(pair), tracker.silent_event_id)
        self.assertIsNone(match(detected))
        self.assertIsNone(match(replace(pair, lines=(earlier, earlier, dots))))

    def test_pause_can_disambiguate_headings_only_against_clear_word_starts(self):
        self.ambiguous_heading()
        tracker = self.reader.reading_session.tracker
        tracker.silent_event_id = None
        self.controller.dialogue_matcher = DialogueMatcher(
            ChapterDialogue(
                f"reverse1999:hero-story-plot:{key}",
                str(key),
                1,
                "Narrator",
                "At home.",
                "digest",
            )
            for key in (10, 20)
        )
        rows = [
            [10, 1, "location", "", "", "title", 0, ""],
            [11, 1, "aside", "", "", "pause", 0, ""],
            [20, 2, "location", "", "", "title", 0, ""],
            [21, 2, "aside", "", "", "other", 0, ""],
        ]
        dots = TextLine(DialogRegion(0.35, 0.6, 0.02, 0.01), "...", 100)
        detected = ScreenTextDetection((dots,), anecdote="ellipsis")
        match = self.controller.scene.anecdotes.silent_reply
        language = {"title": "At home.", "pause": "..."}
        for other in ("...", "... wait", ""):
            self.controller.scene.anecdotes.script = anecdote_script(
                rows, dict(language, other=other)
            )
            self.assertIsNone(match(detected))
        language["other"] = "Dawn breaks."
        option = [22, 2, "options", "", "", "choice", 0, ""]
        self.controller.scene.anecdotes.script = anecdote_script(
            rows[:-1] + [option, rows[-1]], language
        )
        self.assertIsNone(match(detected))
        self.controller.scene.anecdotes.script = anecdote_script(rows, language)
        self.assertEqual(match(detected), "reverse1999:hero-story-plot:11")
        self.assertIsNone(tracker.canonical_line_id)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)
        self.reader.active_generation += 1
        self.assertIsNone(match(detected))

    def test_confirmation_of_an_ending_stays_on_its_own_route(self):
        script = anecdote_script(
            [
                [10, 1, "dialog", "", "", "", 0, ""],
                [11, 1, "v3a8Interact", "", "", "", 0, ""],
                [12, 1, "selector", "1", "", "", 0, ""],
                [50, 1, "system", "", "", "connected", 0, ""],
                [13, 1, "ending", "1", "", "", 0, ""],
                [14, 1, "dialog", "", "", "", 0, ""],
                [15, 1, "selector", "2", "", "", 0, ""],
                [16, 1, "ending", "2", "", "", 0, ""],
                [17, 1, "dialog", "", "", "", 0, ""],
                [18, 1, "selectorend", "", "", "", 0, ""],
            ],
            {"connected": "Choice Completed: Answered"},
        )
        self.assertEqual(
            script.confirmation_after,
            {
                "reverse1999:hero-story-plot:14": (
                    "reverse1999:hero-story-plot:50",
                    "Choice Completed: Answered",
                )
            },
        )

    def test_silent_step_requires_the_complete_scripted_reply_and_preceding_line(self):
        self.controller.scene.anecdotes.script = anecdote_script(
            [
                [12, 1, "aside", "", "", "intro", 0, ""],
                [13, 1, "control", "", "", "", 0, "2"],
                [14, 1, "dialog", "", "", "silence", 0, ""],
            ],
            {"silence": '<i>"...!"</i>'},
        )
        previous = "reverse1999:hero-story-plot:12"
        tracker = self.reader.reading_session.tracker
        tracker.silent_event_id = None
        tracker.canonical_line_id = previous
        self.finish_entry(SpeechChunk(1, "Narrator", "Intro.", line_id=previous))
        name = TextLine(DialogRegion(0.35, 0.4, 0.1, 0.03), "Ada", 98)
        reply = TextLine(DialogRegion(0.35, 0.45, 0.05, 0.03), '"...!"', 98)
        detected = ScreenTextDetection((name, reply), anecdote="dialogue")
        match = self.controller.scene.anecdotes.silent_reply
        self.assertEqual(match(detected), "reverse1999:hero-story-plot:14")
        # A silent reply must still supply OCR evidence for the fresh click.
        controller = self.controller
        controller.voice_router = SimpleNamespace(registry=None)
        controller._resolve_voice_label = Mock(return_value="Narrator")
        controller.prepared_audio.refresh = Mock()
        compare = self.reader.frame_equivalent = (
            controller.recognition.evidence.new_comparison()
        )
        frame = replace(self.frame, canonical_image=self.frame.image)
        first, fresh = (
            controller.scene.select_caption(
                frame, detected, 60, controller.scene.begin(Event())
            )
            for _ in range(2)
        )
        for observed in (first, fresh):
            self.assertEqual(observed.silent_event_id, "reverse1999:hero-story-plot:14")
            self.assertEqual(
                controller.recognition.recognize_frame(observed), ("Ada", '"...!"')
            )
        self.assertTrue(compare(first, fresh))
        self.assertIsNone(
            match(replace(detected, lines=(name, replace(reply, text='"...'))))
        )
        tracker.canonical_line_id = "another"
        self.assertIsNone(match(detected))

    def setUp(self):
        self.controller = AppController(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                speak_anecdote_hints=True,
            )
        )
        self.controller.status_handler = Mock()
        self.announce = self.controller._speak_with_live_backend = Mock()
        self.playback = QueuedExecutor()
        self.synthesis = QueuedExecutor()
        self.reader = self.controller.live_reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=self.synthesis,
            playback_executor=self.playback,
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        tracker = IncrementalDialogTracker()
        tracker.generation = 1
        tracker.canonical_line_id = "line"
        self.reader.reading_session = ReadingSession(
            tracker, IncrementalDialogTracker, {}
        )
        self.reader.reading_session.select(ReadingLayout("anecdote", "anecdote"))
        self.reader.active_generation = 1
        self.finish_entry(SpeechChunk(1, "Ada", "Look here.", line_id="line"))
        self.controller.scene.anecdotes.script = AnecdoteScript()
        self.controller.scene.anecdotes.script.hints = {"line": "Tap the map."}
        self.frame = CapturedDialogFrame(Image.new("RGB", (200, 80)), 0)

    def hold(self, frame):
        return self.controller.scene.hold(frame, self.controller.scene.begin())

    def finish_entry(self, chunk):
        session = self.reader.reading_session
        session.clear_playback()
        self.reader.playback.last_completed = chunk
        if chunk is not None:
            session.tracker.next_chunk_ordinal = 2
            session.bind_generation(session.tracker, chunk.generation)
            session.finish_part(replace(chunk, ordinal=1, anecdote=True))

    def test_invalidated_script_load_cannot_attach_the_old_script(self):
        self.controller.scene.anecdotes.script = None

        def load():
            self.controller.recognition.invalidate()
            return AnecdoteScript()

        with (
            patch(
                "vntts.games.reverse1999.anecdote_reading.load_anecdote_script",
                side_effect=load,
            ),
            self.assertRaises(OCRPreviewCancelled),
        ):
            self.hold(self.frame.as_pending("anecdote"))
        self.assertIsNone(self.controller.scene.anecdotes.script)
        self.assertFalse(self.playback.jobs)

    def test_stale_action_check_cannot_queue_a_hint(self):
        def resumed(_frame):
            self.controller.recognition.invalidate()
            return False

        with (
            patch.object(
                self.controller.scene.anecdotes,
                "_ordinary_story_resumed",
                side_effect=resumed,
            ),
            self.assertRaises(OCRPreviewCancelled),
        ):
            self.hold(self.frame)
        self.assertFalse(self.reader.notices.has_notice)
        self.assertFalse(self.playback.jobs)

    def test_muted_action_waits_with_text_only_until_next_entry(self):
        self.controller.settings = self.controller.settings.updated(
            speak_anecdote_hints=False
        )
        held = self.hold(self.frame)
        self.assertEqual(held.layout_kind, "pending")
        self.assertFalse(held.navigation_allowed)
        self.assertIn(
            "Tap the map.", self.reader.runtime_control_snapshot()["reading_notice"]
        )
        self.assertFalse(self.playback.jobs)
        self.reader._set_generation(2)
        self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])

    def test_muted_unknown_action_never_queues_speech(self):
        self.controller.settings = self.controller.settings.updated(
            speak_anecdote_hints=False
        )
        self.reader.advance.callback = Mock()
        self.controller.scene.anecdotes.script.hints.clear()
        self.controller.reading_feedback.advance_changed("failed", 1, 1)
        self.assertIn(
            "highlighted object",
            self.reader.runtime_control_snapshot()["reading_notice"],
        )
        self.assertFalse(self.playback.jobs)
        self.reader.advance.callback.assert_not_called()

    def test_modal_is_not_lower_dialogue_and_notice_expires_with_entry(self):
        held = self.hold(self.frame)
        self.assertEqual(held.layout_kind, "pending")
        self.assertFalse(held.navigation_allowed)
        self.assertIn(
            "Tap the map.", self.reader.runtime_control_snapshot()["reading_notice"]
        )
        self.reader.reading_session.tracker.canonical_line_id = "next"
        self.reader._set_generation(2)
        self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])
        self.playback.run_next().result()
        self.announce.assert_not_called()
        self.assertIs(self.hold(self.frame), self.frame)

    def test_leaving_a_choice_for_normal_dialogue_releases_the_layout(self):
        dialogue = glyph_frame("The train has arrived.", cue=True)
        for completed in (None, self.reader.playback.last_completed):
            with self.subTest(completed=completed):
                self.finish_entry(completed)
                self.assertIs(self.hold(dialogue), dialogue)
        self.ambiguous_heading()
        self.controller.scene.anecdotes.script.hints = {"second": "Tap the map."}
        self.assertIs(self.hold(dialogue), dialogue)
        self.assertFalse(self.playback.jobs)

    def test_only_confirmed_story_captions_can_release_a_choice(self):
        text = "A new scene begins at the station."
        self.controller.dialogue_matcher = DialogueMatcher(
            [
                ChapterDialogue("story:1", "story", 1, "Narrator", text, "digest"),
                ChapterDialogue(
                    "reverse1999:hero-story-plot:12",
                    "other",
                    1,
                    "Narrator",
                    "The door opens.",
                    "digest",
                ),
            ]
        )
        for candidate in ("Pick up the key.", "The door opens.", text):
            with self.subTest(candidate=candidate):
                frame = replace(
                    self.frame,
                    layout_id="caption",
                    layout_kind="caption",
                    navigation_allowed=False,
                    recognized_result=OCRResult(
                        "Narrator", candidate, 99, "caption-ppocr", 1
                    ),
                )
                selected = self.hold(frame)
                self.assertEqual(
                    selected.layout_kind, "caption" if candidate == text else "pending"
                )
                self.assertFalse(selected.navigation_allowed)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)

    def test_normal_typing_only_prompts_for_unknown_action_after_timeout(self):
        self.controller.scene.anecdotes.script.hints = {}
        self.reader.advance.confirmation.pending = PendingAdvance(
            1, dispatched_at=100.0
        )
        pending = replace(
            self.frame,
            layout_id="anecdote",
            layout_kind="pending",
            navigation_allowed=False,
        )
        for state in ("dispatched", "dialogue-hidden", "waiting"):
            self.controller.reading_feedback.advance_changed(state, 1, 1)
        with patch(
            "vntts.games.reverse1999.anecdote_reading.monotonic", return_value=103.0
        ):
            self.hold(pending)
        self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])
        self.assertFalse(self.playback.jobs)
        with patch(
            "vntts.games.reverse1999.anecdote_reading.monotonic",
            return_value=100.0
            + self.reader.advance.confirmation.terminal_timeout_seconds,
        ):
            self.hold(pending)
        self.assertIn(
            "choice", self.reader.runtime_control_snapshot()["reading_notice"]
        )
        self.playback.run_next().result()
        self.assertIn("highlighted object", self.announce.call_args.args[1])

    def ambiguous_heading(self):
        self.reader.reading_session.tracker.canonical_line_id = None
        self.finish_entry(SpeechChunk(1, "Narrator", "At home."))
        self.controller.dialogue_matcher = DialogueMatcher(
            ChapterDialogue(key, key, 1, "Narrator", "At home.", "digest")
            for key in ("first", "second")
        )

    def test_ambiguous_heading_only_suggests_a_unique_action_after_a_stall(self):
        self.ambiguous_heading()
        self.controller.scene.anecdotes.script.hints = {"second": "Swipe left."}
        self.controller.reading_feedback.advance_changed("dispatched", 1, 1)
        self.assertFalse(self.playback.jobs)
        self.controller.scene.anecdotes.notice(self.reader, 1, "interaction")
        self.playback.run_next().result()
        self.assertEqual(
            self.announce.call_args.args[1], "Possible action. Swipe left."
        )
        self.assertIsNone(self.reader.reading_session.tracker.canonical_line_id)
        self.assertIsNone(self.controller.dialogue_matcher.current_match)

    def test_ambiguous_heading_never_guesses_between_conflicting_actions(self):
        self.ambiguous_heading()
        self.controller.scene.anecdotes.script.hints = {
            "first": "Pick A.",
            "second": "Pick B.",
        }
        self.controller.scene.anecdotes.notice(self.reader, 1, "interaction")
        self.playback.run_next().result()
        self.assertIn("highlighted object", self.announce.call_args.args[1])

    def test_letter_over_repeated_heading_does_not_become_dialogue(self):
        self.ambiguous_heading()
        script = anecdote_script(
            [
                [10, 1, "location", "", "", "", 0, ""],
                [11, 1, "v3a7EmailItem", "123", "", "", 0, ""],
            ],
            {},
        )
        self.controller.scene.anecdotes.script.hints = {
            "second": next(iter(script.hints.values()))
        }
        for _ in range(2):
            held = self.hold(self.frame)
            self.assertEqual(held.layout_kind, "pending")
            self.assertFalse(held.navigation_allowed)
        self.playback.run_next().result()
        self.assertIn("Open the letter", self.announce.call_args.args[1])
        self.assertFalse(self.playback.jobs)
        self.assertIsNone(self.reader.reading_session.tracker.canonical_line_id)
        self.controller.scene.anecdotes.script.hints.clear()
        self.assertIs(self.hold(self.frame), self.frame)

    def test_open_document_requires_a_unique_heading_and_visible_body(self):
        body = "The roses behind the house are in bloom again."
        document = ReadingDocument("one", "Letter", body)
        other = ReadingDocument("two", "Letter", "A different message.")
        heading = TextLine(DialogRegion(0.3, 0.1, 0.2, 0.06), "Letter", 99)
        line = TextLine(DialogRegion(0.3, 0.2, 0.5, 0.06), body[4:], 90)
        for lines in ((line,), (heading,), (heading, replace(line, confidence=47))):
            self.assertIsNone(visible_document((document,), lines, 60))
        lines = (line, heading)
        self.assertIs(visible_document((document, other), lines, 60), document)
        self.assertIsNone(
            visible_document((document, replace(other, text=body)), lines, 60)
        )
        self.assertIs(
            visible_document((document, other), (line,), 60, current=document),
            document,
        )
        self.assertIsNone(
            visible_document((document, other), (line,), 60, current=other)
        )

    def test_open_letter_is_content_even_with_muted_hints_and_an_ambiguous_heading(
        self,
    ):
        self.controller.settings = self.controller.settings.updated(
            speak_anecdote_hints=False
        )
        self.ambiguous_heading()
        document = ReadingDocument(
            "one", "Letter", "Dear Ada,\n\nThe flowers look lovely this summer."
        )
        self.controller.scene.anecdotes.script.hints = {"second": "Open the letter."}
        self.controller.scene.anecdotes.script.documents_after = {"second": (document,)}
        self.hold(self.frame)
        self.assertFalse(self.playback.jobs)
        candidates = self.controller.scene.anecdotes.pending_documents()
        self.assertEqual(candidates, (document,))
        detector = Mock()
        detector.detect.return_value = ScreenTextDetection(
            (
                TextLine(DialogRegion(0.3, 0.2, 0.2, 0.05), "Letter", 99),
                TextLine(
                    DialogRegion(0.3, 0.4, 0.5, 0.05),
                    "The flowers look lovely this summer.",
                    99,
                ),
            )
        )
        with patch.object(self.controller.ocr, "_worker", return_value=detector):
            frame = self.controller.scene.select(
                replace(self.frame, canonical_image=self.frame.image),
                story_region=DialogRegion(0, 0, 1, 1),
                documents=candidates,
            )
        self.assertIsNone(detector.detect.call_args.kwargs["dialogue_region"])
        for _ in range(2):
            held = self.hold(frame)
            self.assertFalse(held.navigation_allowed)
            self.assertEqual(held.layout_kind, "pending")
        self.controller.reading_feedback.advance_changed("failed", 1, 1)
        self.assertIn(
            "Letter is open", self.reader.runtime_control_snapshot()["reading_notice"]
        )
        snapshot = self.reader.runtime_control_snapshot()
        self.assertEqual(snapshot["document_title"], document.title)
        self.assertEqual(snapshot["speaking_text"], document.text)
        self.playback.run_next().result()
        self.assertFalse(self.reader.runtime_control_snapshot()["speaking"])
        self.hold(frame)
        self.assertEqual(
            [call.args[:2] for call in self.announce.call_args_list],
            [
                ("Narrator", "Dear Ada,"),
                ("Narrator", "The flowers look lovely this summer."),
            ],
        )
        self.assertFalse(self.playback.jobs)
        self.assertEqual(self.reader.active_generation, 1)
        self.assertIsNone(self.reader.reading_session.tracker.canonical_line_id)

    def test_letter_stays_open_across_an_inconclusive_frame_and_scrolling(self):
        body = "The roses behind the house are in bloom again."
        later = "I hope to hear from you in the spring."
        document = ReadingDocument("one", "Letter", f"{body}\n\n{later}")
        self.controller.scene.anecdotes.script.documents_after = {"line": (document,)}
        image_frame = replace(self.frame, canonical_image=self.frame.image)
        title = TextLine(DialogRegion(0.3, 0.1, 0.2, 0.06), "Letter", 99)
        line = TextLine(DialogRegion(0.3, 0.2, 0.5, 0.06), body, 95)
        scrolled = replace(line, text=later)
        detector = Mock()

        def observe(*lines):
            detector.detect.return_value = ScreenTextDetection(lines)
            frame = self.controller.scene.select(
                image_frame,
                story_region=DialogRegion(0, 0, 1, 1),
                documents=self.controller.scene.anecdotes.pending_documents(),
            )
            return self.hold(frame)

        def read(_character, text, current):
            if text == body:
                held = observe()
                self.assertEqual(held.layout_kind, "pending")
                self.assertFalse(held.navigation_allowed)
                self.assertIsNone(held.recognized_result)
                self.assertTrue(current())
                self.assertIs(observe(scrolled).document, document)
                observe()
                self.assertTrue(current())
            return True

        self.announce.side_effect = read
        with patch.object(self.controller.ocr, "_worker", return_value=detector):
            self.assertIs(observe(title, line).document, document)
            self.playback.run_next().result()
            self.assertIs(self.reader.notices.open_document, document)
            self.assertIs(observe(title, line).document, document)
            self.assertFalse(self.playback.jobs)
            self.assertEqual(self.announce.call_count, 2)
            observe()
            observe()
            self.assertIsNone(self.reader.notices.open_document)

    def test_open_letter_retries_on_refocus_if_audio_had_not_started(self):
        document = ReadingDocument("one", "Letter", "Dear Ada.")
        frame = replace(
            self.frame,
            layout_id="anecdote",
            layout_kind="pending",
            navigation_allowed=False,
            document=document,
        )
        self.reader.capture.focus_probe = Mock(return_value=False)
        self.hold(frame)
        self.playback.run_next().result()
        self.assertIs(self.reader.notices.open_document, document)
        self.announce.assert_not_called()

        self.reader.capture.focus_probe.return_value = True
        self.hold(frame)
        self.hold(frame)
        self.playback.run_next().result()
        self.announce.assert_called_once()
        self.assertTrue(self.announce.call_args.args[2]())
        self.hold(frame)
        self.assertFalse(self.playback.jobs)

    def test_new_letter_with_same_title_cannot_restore_previous_audio(self):
        first = ReadingDocument("one", "Letter", "Dear Ada.")
        second = ReadingDocument("two", "Letter", "Dear Alice.")
        self.hold(self.frame.as_pending("anecdote", document=first))
        self.playback.run_next().result()
        first_current = self.announce.call_args.args[2]
        self.assertTrue(first_current())
        self.hold(replace(self.frame, layout_kind="anecdote"))
        self.assertFalse(first_current())

        self.hold(self.frame.as_pending("anecdote", document=second))
        self.playback.run_next().result()
        self.assertEqual(self.announce.call_args.args[:2], ("Narrator", second.text))
        self.assertTrue(self.announce.call_args.args[2]())
        self.assertFalse(first_current())

    def test_document_preempts_queued_hint_and_waits_for_confirmation(self):
        self.hold(self.frame)
        document = ReadingDocument("one", "Letter", "Dear Ada.")
        frame = self.frame.as_pending("anecdote", document=document)
        self.hold(frame)
        self.playback.run_next().result()
        self.announce.assert_not_called()
        self.assertFalse(self.playback.jobs)

        self.hold(frame)
        self.playback.run_next().result()
        self.assertEqual(self.announce.call_args.args[:2], ("Narrator", document.text))
        self.assertIs(self.reader.notices.open_document, document)

    def test_refocus_retries_only_if_document_audio_did_not_start(self):
        document = ReadingDocument("one", "Letter", "Dear Ada.")
        frame = self.frame.as_pending("anecdote", document=document)
        for admitted in (False, True):
            with self.subTest(admitted=admitted):

                def lose_focus(_character, _text, _current, *, started=admitted):
                    if started:
                        pcm_admission_context.get().admit()
                    self.reader.capture.notify_state(False, 0.1)
                    return False

                self.announce.side_effect = lose_focus
                self.hold(frame)
                self.playback.run_next().result()
                self.announce.side_effect = None
                self.reader.capture.notify_state(True, 0.1)
                self.hold(frame)
                self.assertEqual(bool(self.playback.jobs), not admitted)
                if not admitted:
                    self.playback.run_next().result()
                self.hold(replace(self.frame, layout_kind="anecdote"))

    def test_letter_hold_drops_unconfirmed_caption_and_input_evidence(self):
        document = ReadingDocument("one", "Letter", "Dear Ada.")
        self.hold(self.frame.as_pending("anecdote", document=document))
        caption = replace(
            self.frame,
            layout_id="lower",
            layout_kind="caption",
            recognized_result=OCRResult("Narrator", "Close", 1, "caption", 1),
            continue_point=(0.5, 0.6),
            silent_event_id="previous",
        )
        held = self.hold(caption)
        self.assertEqual(held.layout, ReadingLayout("anecdote", "pending"))
        self.assertIsNone(held.recognized_result)
        self.assertIsNone(held.continue_point)
        self.assertIsNone(held.silent_event_id)
        self.assertFalse(held.navigation_allowed)
        self.assertIs(self.reader.notices.open_document, document)

    def test_closing_letter_stops_current_paragraph_and_does_not_advance(self):
        self.reader.interrupt_speech = Mock()
        self.reader.advance.callback = Mock()
        frame = replace(
            self.frame,
            layout_id="anecdote",
            layout_kind="pending",
            navigation_allowed=False,
            document=ReadingDocument("one", "Letter", "Dear Ada,\n\nMore text."),
        )

        def dismiss(_character, _text, current):
            self.assertTrue(current())
            self.reader.toggle_pause()
            self.assertTrue(playback_pause_context.get().is_paused())
            self.reader.toggle_pause()
            self.assertTrue(current())
            self.hold(replace(self.frame, layout_kind="anecdote"))
            self.assertFalse(current())
            return True

        self.announce.side_effect = dismiss
        self.hold(frame)
        self.playback.run_next().result()
        self.announce.assert_called_once()
        self.reader.interrupt_speech.assert_called_once()
        self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])
        self.assertFalse(self.reader.runtime_control_snapshot()["document_title"])
        self.assertEqual(
            self.reader.runtime_control_snapshot()["speaking_text"], "Look here."
        )
        self.reader.advance.callback.assert_not_called()

    def test_choice_notice_survives_timeout_without_suggesting_a_key(self):
        self.controller.scene.anecdotes.script.hints = {
            "line": 'Select "Left" or "Right" in the game.'
        }
        completed = self.reader.playback.last_completed
        self.reader.advance.callback = Mock()
        for state in ("dispatched", "dialogue-hidden", "waiting", "failed"):
            self.controller.reading_feedback.advance_changed(state, 1, 1)
            if state == "dispatched":
                self.playback.run_next().result()
            notice = self.reader.runtime_control_snapshot()["reading_notice"]
            self.assertIn('"Left" or "Right"', notice)
            self.assertNotIn("Space", notice)
        self.assertFalse(self.playback.jobs)
        self.announce.assert_called_once()
        self.assertEqual(
            self.announce.call_args.args[:2],
            ("Narrator", 'Select "Left" or "Right" in the game.'),
        )
        self.assertIs(self.reader.playback.last_completed, completed)
        self.assertFalse(self.reader.speech.completed)
        self.reader.advance.callback.assert_not_called()

    def test_manual_gesture_waits_for_dialogue_and_has_text_fallback(self):
        self.reader.playback.current = self.reader.playback.last_completed
        self.hold(self.frame)
        self.assertFalse(self.playback.jobs)
        self.reader.playback.current = None
        self.hold(self.frame)
        self.announce.side_effect = RuntimeError("No narrator")
        with self.assertLogs("vntts.reading.notices", level="WARNING"):
            self.playback.run_next().result()
        self.hold(self.frame)
        self.assertFalse(self.playback.jobs)
        self.assertIn(
            "Tap the map.", self.reader.runtime_control_snapshot()["reading_notice"]
        )
        self.reader.report_error.assert_not_called()

    def test_timer_successor_cancels_audio_and_releases_serial_backend(self):
        hints = anecdote_script(
            [
                [1, 1, "dialog", "", "", "", 0, ""],
                [2, 1, "v3a8Interact", "5#call", "", "call", 0, ""],
            ],
            {"call": "Connect to caller"},
        )
        self.controller.scene.anecdotes.script = hints
        self.reader.reading_session.tracker.canonical_line_id = next(iter(hints.hints))
        self.reader.speech.max_jobs = 1
        successor = SpeechChunk(2, "Ada", "Hello.")
        observed = []

        def announce(character, text, guard):
            observed.append((character, text, guard()))
            self.reader._set_generation(2)
            self.reader.speech.schedule([successor])
            observed.append((guard(), bool(self.synthesis.jobs)))
            pcm_admission_context.get().admit()
            observed.append("stale audio admitted")

        self.announce.side_effect = announce
        self.controller.reading_feedback.advance_changed("dispatched", 1, 1)
        self.playback.run_next().result()
        self.assertEqual(
            observed,
            [
                ("Narrator", "Connect to caller or let the timer run out.", True),
                (False, False),
            ],
        )
        self.assertTrue(self.synthesis.jobs)
        self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])
        self.reader.report_error.assert_not_called()

    def test_pause_even_if_resumed_before_playback_drops_prompt(self):
        self.hold(self.frame)
        self.reader.toggle_pause()
        self.reader.toggle_pause()
        self.playback.run_next().result()
        self.announce.assert_not_called()

    def test_clearing_queue_cancels_notice_before_it_can_play(self):
        self.hold(self.frame)
        self.assertTrue(self.reader.clear_queue())
        self.playback.run_next().result()
        self.announce.assert_not_called()
        self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])

    def test_focus_loss_drops_queued_prompt(self):
        self.hold(self.frame)
        self.reader.capture.notify_state(False, 0.1)
        self.playback.run_next().result()
        self.announce.assert_not_called()

    def test_click_failure_never_falls_back_to_key(self):
        target = self.controller.capture_target = Mock(spec=WindowCaptureTarget)
        target.window_title = "Reverse"
        target.selected_window = None
        target.last_window = SimpleNamespace(title=" reverse: 1999 ")
        image = self.frame.image
        self.reader.frames.latest = FrameSnapshot(
            replace(
                self.frame,
                layout_id="anecdote",
                layout_kind="anecdote",
                canonical_image=image,
                continue_point=(0.52, 0.68),
                provenance=Mock(),
            )
        )
        with (
            patch(
                "vntts.games.reverse1999.advance.click_continue",
                return_value=ClickContinueResult(
                    False, "click-window-list-unavailable", retryable=True
                ),
            ) as click,
            patch("vntts.reading.advance.input.DialogueAdvancer") as key,
            ExitStack() as reports,
        ):
            request = InputRequest(
                reports, self.reader, self.controller.capture_target, lambda: None
            )
            attempt = self.controller.navigation.advance.input(request)
            self.assertFalse(attempt)
            self.assertEqual(attempt.reason, "click-window-list-unavailable")
            self.assertTrue(attempt.retryable_before_dispatch)
            click.assert_called_once()
            target.selected_window = SimpleNamespace(title="Another window")
            attempt = self.controller.navigation.advance.input(request)
            self.assertFalse(attempt)
            self.assertEqual(attempt.reason, "click-game-window-mismatch")
            target.selected_window.title = "Reverse: 1999"
            self.reader.frames.latest = FrameSnapshot(
                replace(self.reader.frames.latest.frame, provenance=None)
            )
            attempt = self.controller.navigation.advance.input(request)
            self.assertFalse(attempt)
            self.assertEqual(attempt.reason, "click-incomplete-frame")
            self.controller.settings = self.controller.settings.updated(
                detect_anecdotes=False
            )
            attempt = self.controller.navigation.advance.input(request)
            self.assertFalse(attempt)
            self.assertEqual(attempt.reason, "layout-navigation-disabled")
            click.assert_called_once()
            key.assert_not_called()
            self.reader.frames.latest = FrameSnapshot(
                replace(self.frame, layout_kind="dialogue")
            )
            self.assertTrue(self.controller.navigation.advance.input(request))
            key.return_value.advance.assert_called_once_with()
            click.assert_called_once()

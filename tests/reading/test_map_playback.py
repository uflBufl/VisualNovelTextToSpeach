import unittest
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

from PIL import Image

from tests.reading.test_live import QueuedExecutor
from tests.reading.test_map_text import line, map_store, row
from vntts.audio.control import pcm_admission_context
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.capture.targets import WindowCaptureTarget
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.dialogue_search import MemoryDialogueStore
from vntts.games.reverse1999.anecdote_actions import AnecdoteScript
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.advance.input import InputRequest
from vntts.reading.advance_click import ClickContinueResult
from vntts.reading.areas import CaptureCalibration
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.documents import ReadingDocument
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.one_shot import DialogReadScheduler
from vntts.reading.snapshot import SnapshotSource
from vntts.settings import AppSettings


class MapPlaybackTest(unittest.TestCase):
    def setUp(self):
        self.controller = AppController(
            AppSettings(detect_anecdotes=False, speak_anecdote_hints=False)
        )
        self.controller.status_handler = Mock()
        self.live = self.controller._speak_with_live_backend = Mock(return_value=True)
        self.playback = QueuedExecutor()
        self.reader = self.controller.live_reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=QueuedExecutor(),
            playback_executor=self.playback,
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        self.reader.advance.callback = Mock()
        self.reader.interrupt_speech = Mock()
        self.note = (
            row("map:note:journal", 0, "Journal"),
            row(
                "map:note:journal",
                1,
                "The lighthouse keeper recorded three strange lights offshore.",
            ),
            row("map:note:journal", 2, "The compass was lying on the windowsill."),
        )
        self.pilot = row(
            "map:dialogue:json_dialog_step:1",
            1,
            "We should reach the harbor well before sunrise.",
            speaker="Ferry Pilot",
        )
        self.next = row(
            self.pilot.chapter,
            2,
            "Only if we leave the dock immediately.",
            speaker="Ada",
        )
        self.controller.dialogue_matcher = DialogueMatcher(
            map_store(
                (*self.note, self.pilot, self.next),
                metadata={
                    "map_panel_labels": [
                        ["On the pier", "Read the log"],
                        ["Letter from home", ""],
                        ["Handbook of Harbor Signals II", ""],
                        ["Ada", ""],
                    ]
                },
            )
        )
        screen = Image.new("RGB", (800, 480))
        region = DialogRegion(0, 0.7, 1, 0.3)
        self.frame = CapturedDialogFrame(
            region.crop(screen), 0, canonical_image=screen, capture_region=region
        )
        self.detector = Mock()
        self.enterContext(
            patch.object(
                self.controller.ocr,
                "_worker",
                return_value=self.detector,
            )
        )
        self.enterContext(
            patch.object(
                self.controller.capture,
                "calibration",
                return_value=CaptureCalibration(
                    ("screen", None), region, None, DialogRegion(0, 0, 1, 1)
                ),
            )
        )
        self.capture_frame = self.enterContext(
            patch("vntts.reading.capture.capture_live_frame", return_value=self.frame)
        )

    def capture(self, *lines):
        self.detector.detect.return_value = ScreenTextDetection(lines)
        return self.controller.capture.live_frame()

    def test_live_reader_only_requests_full_pixels_for_scene_detection(self):
        self.capture()
        self.assertEqual(
            self.capture_frame.call_args.kwargs["scene_region"],
            DialogRegion(0, 0, 1, 1),
        )
        self.controller.settings = self.controller.settings.updated(
            discover_text_layouts=False
        )
        self.capture()
        self.assertIsNone(self.capture_frame.call_args.kwargs["scene_region"])

    def assert_stale_document_discarded(self, detect):
        with patch.object(self.detector, "detect", side_effect=detect):
            with self.assertRaises(OCRPreviewCancelled):
                self.controller.capture.live_frame()
        self.assertIsNone(self.reader.notices.open_document)
        self.assertFalse(self.playback.jobs)
        self.live.assert_not_called()
        self.reader.advance.callback.assert_not_called()

    def test_open_letter_precedes_a_map_note_with_the_same_visible_text(self):
        self.controller.settings = self.controller.settings.updated(
            detect_anecdotes=True
        )
        letter = ReadingDocument("letter", "Journal", self.note[1].text)
        self.controller.scene.anecdotes.script = AnecdoteScript()
        with patch.object(
            self.controller.scene.anecdotes, "pending_documents", return_value=(letter,)
        ):
            frame = self.capture(line(letter.title, y=0.2), line(letter.text, y=0.82))
        self.assertEqual(frame.layout_id, "anecdote")
        self.assertIs(self.reader.notices.open_document, letter)
        self.assertFalse(frame.navigation_allowed)
        self.playback.run_next().result()
        self.assertEqual(self.live.call_args.args[:2], ("Narrator", letter.text))
        self.reader.advance.callback.assert_not_called()

    def test_visible_anecdote_entry_cannot_open_an_overlapping_document(self):
        self.controller.settings = self.controller.settings.updated(
            detect_anecdotes=True
        )
        letter = ReadingDocument("letter", "Journal", self.note[1].text)
        self.detector.detect.return_value = ScreenTextDetection(
            (line(letter.title, y=0.2), line(letter.text, y=0.82)), anecdote="narration"
        )
        frame = self.controller.scene.select(
            self.frame, self.controller.capture.calibration(), documents=(letter,)
        )
        self.assertEqual(frame.layout_id, "anecdote")
        self.assertIsNone(frame.document)
        self.assertFalse(self.playback.jobs)

    def test_replacing_the_catalog_during_detection_discards_the_old_note(self):
        def detect(*args, **kwargs):
            self.controller.dialogue_matcher = DialogueMatcher(())
            return ScreenTextDetection((line(self.note[1].text),))

        self.assert_stale_document_discarded(detect)

    def test_disabling_map_reading_during_detection_discards_the_old_note(self):
        def detect(*args, **kwargs):
            self.controller.settings = self.controller.settings.updated(
                read_map_content=False
            )
            return ScreenTextDetection((line(self.note[1].text),))

        self.assert_stale_document_discarded(detect)

        fresh = self.capture(line("Our train leaves in an hour.", y=0.85))
        self.assertEqual(fresh.layout_kind, "dialogue")
        self.assertIsNone(fresh.document)
        self.assertEqual(
            self.detector.detect.call_args.kwargs["covered_region"],
            self.frame.capture_region,
        )

    def test_starting_audio_sequence_during_detection_discards_the_old_note(self):
        with patch.object(
            self.controller.navigation, "audio_active", return_value=False
        ) as audio_active:

            def detect(*args, **kwargs):
                audio_active.return_value = True
                return ScreenTextDetection((line(self.note[1].text),))

            self.assert_stale_document_discarded(detect)

            fresh = self.capture(line("Our train leaves in an hour.", y=0.85))
            self.assertEqual(fresh.layout_kind, "dialogue")
            self.assertIsNone(fresh.document)
            self.assertEqual(
                self.detector.detect.call_args.kwargs["covered_region"],
                self.frame.capture_region,
            )

    def test_replacing_capture_target_during_detection_discards_the_old_letter(self):
        self.controller.settings = self.controller.settings.updated(
            detect_anecdotes=True
        )
        letter = ReadingDocument("letter", "Journal", self.note[1].text)
        visible = (line(letter.title, y=0.2), line(letter.text, y=0.82))

        def detect(*args, **kwargs):
            self.controller.capture_target = Mock()
            return ScreenTextDetection(visible)

        with patch.object(
            self.controller.scene.anecdotes, "pending_documents", return_value=(letter,)
        ):
            self.assert_stale_document_discarded(detect)
            fresh = self.capture(*visible)

        self.assertIs(fresh.document, letter)
        self.assertIs(self.reader.notices.open_document, letter)
        self.assertFalse(fresh.navigation_allowed)
        self.playback.run_next().result()
        self.assertEqual(self.live.call_args.args[:2], ("Narrator", letter.text))
        self.reader.advance.callback.assert_not_called()

    def test_live_progress_does_not_cancel_an_independent_snapshot(self):
        area = self.controller.capture.calibration().scene
        read = SnapshotSource.current(self.controller).prepare(
            "inspect", region=self.frame.capture_region, story_region=area
        )

        def detect(*args, **kwargs):
            with self.reader.state_lock:
                self.reader.frames.accept_locked(
                    FrameSnapshot(self.frame, fingerprint="live-frame")
                )
            self.controller.recognition.invalidate()
            return ScreenTextDetection((line(self.note[1].text),))

        self.detector.detect.side_effect = detect
        inspected = read.frame_selector(self.frame)
        preview = self.controller.preview_story_area(
            self.frame.canonical_image, area, self.frame.capture_region, Event()
        )
        self.assertEqual(preview.text, inspected.document.text)
        self.assertIn(self.note[1].text, preview.text)
        self.assertIsNone(self.reader.notices.open_document)
        self.assertFalse(self.playback.jobs)

    def test_offline_voice_preference_does_not_change_live_ocr(self):
        def detect(*args, **kwargs):
            self.controller.update_recording_preference(
                self.controller.settings.updated(offline_speech_backend="pocket-tts")
            )
            return ScreenTextDetection((line(self.note[1].text),))

        self.detector.detect.side_effect = detect
        frame = self.controller.capture.live_frame()
        self.assertIsNotNone(frame.document)
        self.assertIs(self.reader.notices.open_document, frame.document)

    def test_old_note_cannot_enter_the_next_generation_during_handoff(self):
        show = self.reader.notices.show_document

        def advance_then_show(*args, **kwargs):
            self.reader._set_generation(self.reader.active_generation + 1)
            show(*args, **kwargs)

        with (
            patch.object(
                self.reader.notices, "show_document", side_effect=advance_then_show
            ),
            self.assertRaises(OCRPreviewCancelled),
        ):
            self.capture(line(self.note[1].text))
        self.assertIsNone(self.reader.notices.open_document)
        self.assertFalse(self.playback.jobs)
        self.assertIsNotNone(self.capture(line(self.note[1].text)).document)
        self.assertTrue(self.playback.jobs)

    def test_fish_reads_the_bracketed_description_in_an_open_map_note(self):
        description = "[A thick notebook in which the explorer recorded everything from her travels]"
        chapter = "map:note:journal"
        rows = (row(chapter, 0, "Explorer's Notes"), row(chapter, 1, description))
        self.controller.dialogue_matcher = DialogueMatcher(map_store(rows))
        del self.controller._speak_with_live_backend
        backend = self.controller.speech_backend = Mock()
        backend.name = "fish-s2-pro"
        backend.prepare_playback.return_value = PreparedPlayback(
            object(), None, None, None, "test"
        )
        backend.play_prepared.return_value = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 0
        )

        frame = self.capture(line(description))
        self.playback.run_next().result()

        self.assertEqual(frame.document.rows, rows)
        self.assertEqual(frame.document.text, "Explorer's Notes\n" + description)
        self.assertEqual(
            backend.prepare_playback.call_args_list,
            [call("Narrator", "Explorer's Notes"), call("Narrator", description[1:-1])],
        )

    def test_scrolling_and_one_uncertain_capture_do_not_restart_a_note(self):
        for lines in [
            (line(self.note[1].text, y=0.82),),
            (),
            (
                line(self.note[2].text),
                line("A different line behind the note.", y=0.82),
            ),
        ]:
            frame = self.capture(*lines)
            self.assertFalse(frame.navigation_allowed)
            self.assertIsNone(frame.continue_point)
            self.assertEqual(frame.layout_kind, "pending")
            self.assertEqual(frame.layout_id, "map")
        self.assertIsNone(self.detector.detect.call_args.kwargs["dialogue_region"])
        self.assertEqual(self.reader.notices.open_document.rows, self.note)
        self.playback.run_next().result()
        self.capture(line(self.note[1].text))
        self.assertEqual(
            [item.args[:2] for item in self.live.call_args_list],
            [(r.speaker, r.text) for r in self.note],
        )
        self.assertFalse(self.playback.jobs)
        self.reader.advance.callback.assert_not_called()
        self.capture()
        self.capture()
        self.assertIsNone(self.reader.notices.open_document)
        self.capture(line(self.note[2].text))
        self.assertEqual(len(self.playback.jobs), 1)

    def test_start_reads_note_when_only_the_heading_survives_standard_detection(self):
        heading = line(self.note[0].text, y=0.25, height=0.05)
        body = line(self.note[1].text, y=0.34)
        self.detector.detect.side_effect = (
            ScreenTextDetection((heading,)),
            ScreenTextDetection((heading, body)),
            ScreenTextDetection((heading, body)),
        )

        frame = self.controller.capture.live_frame()
        self.assertEqual(frame.document.rows, self.note)
        self.assertFalse(frame.navigation_allowed)
        normal, detail = self.detector.detect.call_args_list
        self.assertFalse(normal.kwargs["detailed"])
        self.assertTrue(detail.kwargs["detailed"])
        self.assertEqual(
            detail.kwargs["allowed_region"], normal.kwargs["allowed_region"]
        )
        self.playback.run_next().result()
        self.assertEqual(
            [item.args[:2] for item in self.live.call_args_list],
            [(r.speaker, r.text) for r in self.note],
        )

        self.controller.capture.live_frame()
        self.assertFalse(self.detector.detect.call_args.kwargs["detailed"])
        self.assertFalse(self.playback.jobs)
        self.reader.advance.callback.assert_not_called()

    def test_detail_detection_requires_body_near_the_heading_and_keeps_map_controls(
        self,
    ):
        heading = line(self.note[0].text, y=0.25, height=0.05)
        body = line(self.note[1].text, y=0.34)
        for detail, layout in (
            ((heading,), "dialogue"),
            ((heading, line(self.note[1].text, y=0.8)), "dialogue"),
            ((heading, line("An unrelated observation from the map.")), "dialogue"),
            ((heading, body, line("On the pier"), line("Read the log")), "map"),
        ):
            self.detector.detect.side_effect = (
                ScreenTextDetection((heading,)),
                ScreenTextDetection(detail),
            )
            frame = self.controller.capture.live_frame()
            self.assertEqual(frame.layout_id, layout)
            self.assertIsNone(frame.document)
            self.assertFalse(self.playback.jobs)

        self.detector.detect.reset_mock(side_effect=True)
        card = self.capture(
            line("Letter from home", y=0.3, height=0.05),
            line("A long day at sea."),
        )
        self.assertEqual(card.layout_id, "map")
        self.assertFalse(card.navigation_allowed)
        self.assertIsNone(card.document)
        self.detector.detect.assert_called_once()

    def test_return_to_replay_list_or_marker_prompt_stops_immediately_without_clicks(
        self,
    ):
        for controls in (
            (line("Paper Trail"), line("1 On the pier")),
            (line("On the pier"), line("Read the log")),
            (
                line("Handbook of Harbor Signals Il", y=0.32, height=0.045),
                line("A list of warning signs."),
            ),
            (
                line("Letter from home", y=0.31, height=0.045),
                line("A long day at sea."),
                line(self.note[1].text),
            ),
        ):
            self.capture(line(self.note[1].text))
            self.assertIsNotNone(self.reader.notices.open_document)
            for _ in range(2):
                frame = self.capture(*controls)
                self.assertIsNone(self.reader.notices.open_document)
                self.assertEqual(frame.layout_id, "map")
                self.assertEqual(frame.layout_kind, "pending")
                self.assertIsNone(frame.recognized_result)
                self.assertFalse(frame.navigation_allowed)
                self.assertIsNone(frame.continue_point)
            self.playback.run_next().result()
        self.live.assert_not_called()
        self.reader.advance.callback.assert_not_called()
        for label in ("Paper Trail", "On the pier", "Read the log"):
            self.assertNotEqual(self.capture(line(label)).layout_id, "map")

    def test_card_title_matching_a_speaker_does_not_hide_dialogue(self):
        regular = self.capture(
            line("Ada", y=0.72),
            line("The boat is leaving", y=0.78),
            line("in a moment.", y=0.82),
        )
        self.assertEqual(regular.layout_kind, "dialogue")
        self.assertIsNone(regular.document)
        actor = line("Ada", y=0.335, height=0.047)
        upper = self.capture(actor, line("Our boat is leaving.", y=0.398, height=0.045))
        self.assertEqual(upper.layout_kind, "dialogue")
        self.assertIsNone(upper.document)
        turn = self.capture(actor, line(self.next.text, y=0.398, height=0.045))
        self.assertEqual(turn.document.rows, (self.next,))
        self.assertFalse(turn.navigation_allowed)
        card = self.capture(
            actor,
            line(self.note[1].text, y=0.398, height=0.045),
            line("The sun set on the far shore.", y=0.57),
        )
        self.assertIsNone(card.document)
        self.assertFalse(card.navigation_allowed)

    def test_map_timeline_holds_the_dialogue_strip_until_story_text_returns(self):
        self.enable_map_advance()
        number = line("05i", y=0.70, width=0.08)
        title = line("The Lighthouse", y=0.73, height=0.045)
        stamp = line("5/4 21:00", y=0.81, width=0.08)
        for _ in range(2):
            frame = self.capture(number, title, stamp)
            self.assertEqual(frame.layout_id, "map")
            self.assertFalse(frame.navigation_allowed)
            self.assertIsNone(frame.document)
        self.assertFalse(self.playback.jobs)
        self.click.assert_not_called()
        self.key.assert_not_called()
        self.assertEqual(self.capture(title, stamp).layout_kind, "dialogue")
        distant = line(stamp.text, x=0.6, y=0.81, width=0.08)
        self.assertEqual(self.capture(number, title, distant).layout_kind, "dialogue")
        regular = self.capture(line("Ada", y=0.74), line("We're here.", y=0.80))
        self.assertEqual(regular.layout_kind, "dialogue")
        self.assertTrue(regular.navigation_allowed)

    def test_event_narration_above_continue_uses_its_own_voice_once(self):
        self.enable_map_advance()
        chapter = "map:dialogue:json_college_story_dialog:2"
        first = row(chapter, 1, self.pilot.text, speaker=self.pilot.speaker)
        narration = row(chapter, 2, "A boat vanishes into the mist.")
        reply = row(chapter, 3, "I can still see the light.", speaker="Ada")
        self.controller.dialogue_matcher = DialogueMatcher(
            map_store((first, narration, reply))
        )
        history = []
        for turn, bubble in (
            (first, (line(first.speaker, y=0.20), line(first.text, y=0.24))),
            (narration, (line(narration.text, y=0.44),)),
            (reply, (line(reply.speaker, y=0.58), line(reply.text, y=0.62))),
        ):
            history.extend(bubble)
            frame = self.capture(*history, line("Continue", y=0.91))
            self.assertEqual(frame.document.rows, (turn,))
            self.assertFalse(frame.navigation_allowed)
            self.assertIsNone(frame.continue_point)
            self.playback.run_next().result()
            self.assertEqual(self.live.call_args.args[:2], (turn.speaker, turn.text))
            self.capture(*history, line("Continue", y=0.91))
            self.assertFalse(self.playback.jobs)
        self.click.assert_not_called()
        self.key.assert_not_called()
        self.reader.advance.callback.assert_not_called()

    def test_typing_between_narrated_turns_keeps_the_position_without_replaying(self):
        self.enable_map_advance()
        chapter = "map:dialogue:json_college_story_dialog:2"
        first = row(chapter, 1, self.pilot.text, speaker=self.pilot.speaker)
        scene = row(chapter, 2, "The pilot lowers the anchor.")
        pause = row(chapter, 3, "Silence.")
        reply = row(chapter, 4, "Wait!", speaker="Ada")
        turns = (first, scene, pause, reply)
        self.controller.dialogue_matcher = DialogueMatcher(map_store(turns))
        history = [line(first.speaker, y=0.20), line(first.text, y=0.24)]
        footer = line("Continue", y=0.91)

        def finish(turn):
            frame = self.capture(*history, footer)
            self.assertEqual(frame.document.rows, (turn,))
            self.playback.run_next().result()

        finish(first)
        history.append(line(scene.text, y=0.38))
        finish(scene)
        # A small paragraph gap can leave both entries in one OCR group.
        for partial in (line("Si", y=0.45), line(pause.text, y=0.45, confidence=20)):
            pending = self.capture(*history, partial, footer)
            self.assertIsNone(pending.document)
            self.assertIsNone(pending.recognized_result)
            self.assertIsNone(pending.continue_point)
            self.assertFalse(pending.navigation_allowed)
            self.assertFalse(self.playback.jobs)
            self.assertEqual(self.reader.notices.open_document.rows, (scene,))
        history.append(line(pause.text, y=0.45))
        finish(pause)
        # The short answer ends to the left of its right-aligned name.
        history.extend(
            (
                line(reply.speaker, x=0.68, y=0.58, width=0.08),
                line(reply.text, y=0.62, width=0.16),
            )
        )
        finish(reply)
        self.assertEqual(
            [call.args[:2] for call in self.live.call_args_list],
            [(turn.speaker, turn.text) for turn in turns],
        )
        self.click.assert_not_called()
        self.key.assert_not_called()

    def test_faint_new_speaker_cannot_advance_the_previous_bubble(self):
        self.enable_map_advance()
        previous = (line(self.pilot.speaker, y=0.20), line(self.pilot.text, y=0.24))
        label = line(self.next.speaker, y=0.45)
        body = line(self.next.text, y=0.49)
        self.capture(*previous)
        self.playback.run_next().result()
        weak = replace(label, confidence=20)
        for suffix in ((weak,), (weak, body), (label, replace(body, text="Only"))):
            waiting = self.capture(*previous, *suffix)
            self.assertIsNone(waiting.document)
            self.assertIsNone(waiting.continue_point)
            self.assertFalse(self.playback.jobs)
            self.click.assert_not_called()
        scrolled = self.capture(weak, body)
        self.assertIsNone(scrolled.document)
        self.assertFalse(scrolled.navigation_allowed)
        self.assertFalse(self.playback.jobs)
        complete = self.capture(*previous, label, body)
        self.assertEqual(complete.document.rows, (self.next,))
        self.playback.run_next().result()
        self.capture(*previous, label, body)
        self.click.assert_called_once_with(
            ANY, ANY, complete.continue_point, content_size=ANY, refusal=ANY
        )
        self.capture(*previous, label, body, line("END OF DIALOGUE", y=0.63))
        self.assertIsNone(self.reader.notices.open_document)
        self.key.assert_not_called()

    def test_map_speaker_alone_does_not_hold_unrelated_story_dialogue(self):
        self.capture(line(self.pilot.speaker, y=0.20), line(self.pilot.text, y=0.24))
        self.playback.run_next().result()
        ordinary = (line("Ada", y=0.74), line("We're here.", y=0.80))
        self.capture(*ordinary)
        resumed = self.capture(*ordinary)
        self.assertEqual(resumed.layout_kind, "dialogue")
        self.assertTrue(resumed.navigation_allowed)
        self.assertIsNone(self.reader.notices.open_document)

    def test_typing_a_new_turn_cancels_the_queued_voice_but_keeps_context(self):
        self.enable_map_advance()
        previous = (line(self.pilot.speaker, y=0.20), line(self.pilot.text, y=0.24))
        label = line(self.next.speaker, y=0.45)
        first = self.capture(*previous)
        for _ in range(2):
            waiting = self.capture(*previous, label, line("Only", y=0.49))
            self.assertIsNone(waiting.document)
            self.assertIs(self.reader.notices.open_document, first.document)
        self.playback.run_next().result()
        self.live.assert_not_called()
        self.click.assert_not_called()
        self.reader.interrupt_speech.assert_not_called()
        self.capture(*previous, label, line(self.next.text, y=0.49))
        self.playback.run_next().result()
        self.live.assert_called_once_with(self.next.speaker, self.next.text, ANY)

    def test_uncertain_frame_during_speech_does_not_cut_off_the_current_turn(self):
        self.enable_map_advance()
        name = line(self.pilot.speaker, y=0.20)
        body = line(self.pilot.text, y=0.24)

        def speak(_speaker, _text, current):
            pcm_admission_context.get().admit()
            self.capture(name, replace(body, confidence=20))
            return current()

        self.live.side_effect = speak
        self.capture(name, body)
        self.playback.run_next().result()
        self.click.assert_not_called()
        self.capture(name, body)
        self.reader.interrupt_speech.assert_not_called()
        self.live.assert_called_once()
        self.click.assert_called_once()

    def test_existing_position_cannot_turn_unlabelled_options_into_a_reply(self):
        self.enable_map_advance()
        self.capture(line(self.pilot.speaker, y=0.20), line(self.pilot.text, y=0.24))
        self.playback.run_next().result()
        for text in ("Only", self.next.text):
            options = self.capture(line(self.pilot.text, y=0.73), line(text, y=0.89))
            self.assertIsNone(options.document)
            self.assertFalse(options.navigation_allowed)
            self.assertFalse(self.playback.jobs)
            self.click.assert_not_called()

    def test_chat_reads_only_the_new_bottom_bubble_and_stops_at_the_end(self):
        first = (
            line(self.pilot.speaker, y=0.22, width=0.1),
            line(self.pilot.text, y=0.25),
        )
        answer = (
            line(self.next.speaker, x=0.64, width=0.06, y=0.34),
            line("Only if we leave", x=0.31, width=0.20, y=0.37),
            line("the dock immediately.", x=0.31, width=0.38, y=0.40),
        )
        self.capture(*first)
        self.playback.run_next().result()
        for _ in range(2):
            frame = self.capture(*first, *answer)
            self.assertEqual(frame.document.rows, (self.next,))
            self.assertFalse(frame.navigation_allowed)
        self.playback.run_next().result()
        end = self.capture(*first, *answer, line("END OF DIALOGUE", y=0.53))
        self.assertIsNone(end.document)
        self.assertFalse(end.navigation_allowed)
        self.assertFalse(self.playback.jobs)
        self.assertEqual(
            [call.args[:2] for call in self.live.call_args_list],
            [
                (self.pilot.speaker, self.pilot.text),
                (self.next.speaker, self.next.text),
            ],
        )

    def test_typing_and_multiple_options_never_fall_back_to_lower_box_speech(self):
        for visible in (
            (line("Ferry Pilot", y=0.74), line("We should", y=0.8)),
            (line("We should reach the harbor well", y=0.8),),
            (line(self.pilot.text, y=0.73), line(self.next.text, y=0.89)),
        ):
            frame = self.capture(*visible)
            self.assertEqual(frame.layout_id, "map")
            self.assertFalse(frame.navigation_allowed)
            self.assertIsNone(frame.document)
            self.assertFalse(self.playback.jobs)
        ordinary = self.capture(line("Our train leaves in an hour.", y=0.85))
        self.assertEqual(ordinary.layout_kind, "dialogue")

    def enable_map_advance(self):
        self.controller.settings = self.controller.settings.updated(
            capture_mode="window", auto_advance_enabled=True
        )
        target = self.controller.capture_target = Mock(spec=WindowCaptureTarget)
        target.window_title = "Reverse: 1999"
        target.selected_window = SimpleNamespace(title=target.window_title)
        self.source = SimpleNamespace(
            started_monotonic=20.0,
            source_monotonic=20.0,
            acquired_monotonic=None,
            clock_uncertainty_ms=0,
        )
        self.capture_frame.return_value = replace(self.frame, provenance=self.source)
        self.enterContext(patch("vntts.reading.notices.monotonic", return_value=10.0))
        self.key = self.enterContext(
            patch("vntts.reading.advance.input.DialogueAdvancer")
        )
        self.click = self.enterContext(
            patch(
                "vntts.games.reverse1999.advance.click_continue",
                return_value=ClickContinueResult(True),
            )
        )

    def test_map_frame_alone_authorizes_neither_click_nor_story_key(self):
        self.enable_map_advance()
        frame = self.capture(line(self.pilot.speaker, y=0.4), line(self.pilot.text))
        self.reader.frames.latest = FrameSnapshot(frame)
        with ExitStack() as reports, self.reader.state_lock:
            request = InputRequest(
                reports, self.reader, self.controller.capture_target, lambda: None
            )
            attempt = self.controller.navigation.advance.input(request)
        self.assertFalse(attempt)
        self.assertEqual(attempt.reason, "layout-navigation-disabled")
        self.click.assert_not_called()
        self.key.assert_not_called()

    def test_map_advance_clicks_current_body_once_after_playback_and_delay(self):
        self.enable_map_advance()
        inputs = []

        def record(stage, generation, occurred_at, **details):
            if stage == "key-input":
                inputs.append((self.reader.state_lock._is_owned(), details))

        self.reader.pipeline.handler = record
        self.reader.advance.delay_seconds = 0.5
        history = (line(self.pilot.speaker, y=0.15), line(self.pilot.text, y=0.19))
        bubble = (line(self.next.speaker, y=0.41), line(self.next.text))
        self.capture(*history, *bubble)
        self.capture(*history, *bubble)
        self.click.assert_not_called()
        self.playback.run_next().result()
        self.source.source_monotonic = 10.4
        previous = self.capture(*history, *bubble)
        self.click.assert_not_called()
        self.reader.frames.latest = FrameSnapshot(previous)
        fresh_source = copy(self.source)
        fresh_source.source_monotonic = 10.6
        self.capture_frame.return_value = replace(self.frame, provenance=fresh_source)
        moved = (
            line(self.next.speaker, y=0.46),
            line(self.next.text, y=0.50, width=0.6),
        )
        for _ in range(2):
            current = self.capture(*history, *moved, line("Continue", y=0.89))
        self.click.assert_called_once_with(
            self.controller.capture_target,
            fresh_source,
            (0.5, 0.515),
            content_size=self.frame.canonical_image.size,
            refusal=ANY,
        )
        self.key.assert_not_called()
        [(locked, details)] = inputs
        self.assertFalse(locked)
        self.assertEqual(details["line_id"], current.document.id)
        self.assertEqual(details["input_method"], "map-click")
        self.live.assert_called_once()
        self.assertFalse(self.playback.jobs)

    def test_map_advance_never_clicks_notes_unsigned_text_or_other_event_players(self):
        self.enable_map_advance()
        event = row(
            "map:dialogue:json_college_story_dialog:2",
            1,
            "Choose the best course for tomorrow.",
            speaker="Ada",
        )
        self.controller.dialogue_matcher = DialogueMatcher(
            map_store((*self.note, self.pilot, event))
        )
        for lines in (
            (line(self.note[1].text),),
            (line(self.pilot.text),),
            (line(event.speaker, y=0.4), line(event.text)),
        ):
            self.capture(*lines)
            self.playback.run_next().result()
            self.capture(*lines)
            self.click.assert_not_called()
        self.key.assert_not_called()

    def test_failed_or_replaced_turn_cannot_advance(self):
        self.enable_map_advance()
        self.live.return_value = False
        first = (line(self.pilot.speaker, y=0.4), line(self.pilot.text))
        self.capture(*first)
        self.playback.run_next().result()
        self.capture(*first)
        self.live.return_value = True
        second = (line(self.next.speaker, y=0.4), line(self.next.text))
        self.capture(*second)
        self.playback.run_next().result()
        self.capture(*second, line("End of dialogue", y=0.88))
        self.capture(*first)
        self.click.assert_not_called()
        self.key.assert_not_called()

    def test_map_advance_respects_settings_and_selected_game(self):
        self.enable_map_advance()
        bubble = (line(self.pilot.speaker, y=0.4), line(self.pilot.text))
        self.capture(*bubble)
        self.playback.run_next().result()
        self.controller.settings = self.controller.settings.updated(
            auto_advance_enabled=False
        )
        self.capture(*bubble)
        self.controller.settings = self.controller.settings.updated(
            auto_advance_enabled=True
        )
        self.controller.capture_target.selected_window.title = "Another window"
        self.capture(*bubble)
        self.click.assert_not_called()
        self.key.assert_not_called()

    def test_prepared_map_turn_waits_for_resume_and_drops_input_on_focus_loss(self):
        self.enable_map_advance()
        backend = self.controller.speech_backend = Mock(
            spec=GeneratedAudioFallbackBackend
        )
        backend.play_route.return_value = PlaybackOutcome(PlaybackStatus.COMPLETED, 0)
        first = (line(self.pilot.speaker, y=0.4), line(self.pilot.text))
        self.capture(*first)
        self.playback.run_next().result()
        self.reader.toggle_pause()
        self.capture(*first)
        self.click.assert_not_called()
        self.reader.toggle_pause()
        self.capture(*first)
        self.click.assert_called_once()
        self.click.reset_mock()
        second = (line(self.next.speaker, y=0.4), line(self.next.text))
        self.capture(*second)
        self.playback.run_next().result()
        self.reader.capture.notify_state(False, 0.1)
        self.capture(*second)
        self.click.assert_not_called()
        self.key.assert_not_called()

    def test_each_visible_turn_uses_its_own_speaker_without_story_navigation(self):
        self.controller.settings = self.controller.settings.updated(
            detect_anecdotes=True
        )
        for turn in (self.pilot, self.next):
            frame = self.capture(line(turn.speaker, y=0.40), line(turn.text))
            self.assertFalse(frame.navigation_allowed)
            self.assertEqual(frame.document.rows, (turn,))
            self.playback.run_next().result()
            self.assertEqual(self.live.call_args.args[:2], (turn.speaker, turn.text))
            self.assertFalse(self.playback.jobs)
        self.reader.advance.callback.assert_not_called()

    def test_prepared_audio_uses_exact_line_and_stops_when_closed(self):
        backend = self.controller.speech_backend = Mock(
            spec=GeneratedAudioFallbackBackend
        )

        def play(_route, *, playback_guard):
            self.assertTrue(playback_guard())
            self.capture()
            self.capture()
            self.assertFalse(playback_guard())
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, 0)

        backend.play_route.side_effect = play
        self.capture(line(self.note[1].text))
        self.playback.run_next().result()
        first = self.note[0]
        self.assertEqual(
            backend.prepare_route.call_args_list,
            [call(first.speaker, first.text, line_id=first.line_id)],
        )
        self.reader.interrupt_speech.assert_called_once()
        self.reader.advance.callback.assert_not_called()
        self.live.assert_not_called()

    def test_interrupted_prepared_row_stops_the_note_while_it_is_open(self):
        backend = self.controller.speech_backend = Mock(
            spec=GeneratedAudioFallbackBackend
        )
        backend.play_route.return_value = PlaybackOutcome(PlaybackStatus.INTERRUPTED, 0)
        document = self.capture(line(self.note[1].text)).document
        self.playback.run_next().result()

        self.assertIs(self.reader.notices.open_document, document)
        backend.play_route.assert_called_once()
        self.assertTrue(backend.play_route.call_args.kwargs["playback_guard"]())
        first = self.note[0]
        self.assertEqual(
            backend.prepare_route.call_args_list,
            [call(first.speaker, first.text, line_id=first.line_id)],
        )
        self.live.assert_not_called()
        self.reader.advance.callback.assert_not_called()

    def test_disabled_map_and_ordinary_dialogue_preserve_existing_capture(self):
        ordinary = self.capture(line("Our train leaves in an hour.", y=0.85))
        self.assertEqual(ordinary.layout_kind, "dialogue")
        self.assertIs(ordinary.image, self.frame.image)
        self.assertIsNone(ordinary.document)
        self.controller.settings = self.controller.settings.updated(
            read_map_content=False
        )
        unseen = self.capture(line(self.note[1].text))
        self.assertIsNone(unseen.document)
        self.assertIsNone(unseen.recognized_result)
        self.assertEqual(
            self.detector.detect.call_args.kwargs["covered_region"],
            self.frame.capture_region,
        )
        self.assertFalse(self.playback.jobs)

    def test_active_audio_sequence_keeps_map_text_out_of_scene_reading(self):
        with patch.object(
            self.controller.navigation, "audio_active", return_value=True
        ):
            frame = self.capture(line(self.note[1].text))
            self.assertNotEqual(frame.layout_id, "map")
            self.assertIsNone(frame.document)
            self.assertIsNone(frame.recognized_result)
            self.assertEqual(
                self.detector.detect.call_args.kwargs["covered_region"],
                self.frame.capture_region,
            )
            self.assertEqual(
                self.detector.detect.call_args.kwargs["dialogue_region"],
                self.frame.dialogue_text_region,
            )

            ordinary = self.capture(line("Our train leaves in an hour.", y=0.85))
            self.assertEqual(ordinary.layout_kind, "dialogue")
            self.assertIs(ordinary.image, self.frame.image)
        self.assertIsNone(self.reader.notices.open_document)
        self.assertFalse(self.playback.jobs)

    def test_ordinary_novel_captions_survive_map_like_chapter_names(self):
        for chapter in ("map:prologue", "map:note:journal", "map:dialogue:harbor"):
            with self.subTest(chapter=chapter):
                caption = row(chapter, 1, self.note[1].text)
                self.controller.dialogue_matcher = DialogueMatcher(
                    MemoryDialogueStore(
                        (caption,), metadata={"game": "Independent novel"}
                    )
                )
                frame = self.capture(line(caption.text))
                self.assertEqual(frame.layout_kind, "caption")
                self.assertEqual(frame.recognized_result.text, caption.text)
                self.assertIsNone(frame.document)
        self.assertIsNone(self.reader.notices.open_document)

    def test_disabled_map_requires_story_evidence_for_repeated_caption_text(self):
        self.controller.settings = self.controller.settings.updated(
            read_map_content=False
        )
        text = self.note[1].text
        map_rows = (*self.note, row("map:note:duplicate", 1, text))
        self.controller.dialogue_matcher = DialogueMatcher(map_store(map_rows))

        frame = self.capture(line(text))
        self.assertNotEqual(frame.layout_id, "map")
        self.assertIsNone(frame.document)
        self.assertIsNone(frame.recognized_result)
        self.assertEqual(
            self.detector.detect.call_args.kwargs["covered_region"],
            self.frame.capture_region,
        )

        story = row("story", 1, text)
        for story_rows in ((story,), (story, row("other-story", 1, text))):
            with self.subTest(story_rows=story_rows):
                self.controller.dialogue_matcher = DialogueMatcher(
                    map_store((*map_rows, *story_rows))
                )
                frame = self.capture(line(text))
                self.assertEqual(frame.layout_kind, "caption")
                self.assertEqual(frame.recognized_result.text, text)
                self.assertIsNone(frame.document)
        self.assertIsNone(self.reader.notices.open_document)
        self.assertFalse(self.playback.jobs)

    def test_selected_map_line_cannot_borrow_caption_permission_from_story_copy(self):
        self.controller.settings = self.controller.settings.updated(
            read_map_content=False
        )
        note = self.note[1]
        story = row("story", 1, note.text)
        matcher = DialogueMatcher(map_store((*self.note, story)))
        self.controller.dialogue_matcher = matcher

        for current in (note, story):
            with self.subTest(chapter=current.chapter):
                self.assertEqual(matcher.select_line_id(current.line_id), current)
                position = matcher.current_match
                frame = self.capture(line(note.text))
                self.assertEqual(matcher.current_match, position)
                if current is note:
                    self.assertEqual(frame.layout_kind, "dialogue")
                    self.assertIs(frame.image, self.frame.image)
                    self.assertIsNone(frame.recognized_result)
                else:
                    self.assertEqual(frame.layout_kind, "caption")
                    self.assertEqual(frame.recognized_result.text, story.text)
                self.assertIsNone(frame.document)
        self.assertFalse(self.playback.jobs)

    def read_once(self, *lines):
        self.detector.detect.return_value = ScreenTextDetection(lines)
        executor = Mock()
        diagnostic = Mock()
        calibration = self.controller.capture.calibration()
        self.controller.capture.calibration.return_value = replace(
            calibration, target=("window", "Reverse: 1999")
        )
        schedule = DialogReadScheduler(
            executor,
            lambda stop: SnapshotSource.current(self.controller).prepare(
                "one-shot", stop=stop, diagnostic_handler=diagnostic
            ),
            live_reader=self.reader,
        )
        self.assertTrue(schedule())
        read, *args = executor.submit.call_args.args

        def capture(_directory, *, canonical_handler, **_kwargs):
            canonical_handler(self.frame.canonical_image)
            return self.frame.image, None

        with patch("vntts.dialog_capture.capture_dialog", side_effect=capture):
            read(*args, **executor.submit.call_args.kwargs)
        return diagnostic.call_args.args[0]

    def test_one_time_read_skips_the_dialogue_under_a_typing_map_reply(self):
        with patch("vntts.dialog_capture.recognize_screenshot_result") as dialogue:
            snapshot = self.read_once(
                line("Ferry Pilot", y=0.74), line("We should", y=0.8)
            )
        dialogue.assert_not_called()
        self.assertEqual(snapshot.preprocessing_profile, "layout-pending")
        self.assertFalse(self.reader.speech.accepted)
        self.reader.advance.callback.assert_not_called()

    def test_one_time_read_keeps_the_exact_rows_in_a_single_manual_generation(self):
        self.read_once(line(self.note[1].text))
        self.assertIsNone(self.reader.notices.open_document)
        self.assertFalse(self.playback.jobs)
        self.live.assert_not_called()
        observed = self.reader.frames.observed.frame
        self.assertEqual(observed.layout_id, "map")
        self.assertEqual(observed.document.rows, self.note)
        self.assertIsNone(observed.canonical_image)
        chunks = tuple(self.reader.speech.accepted.values())
        self.assertEqual([c.line_id for c in chunks], [r.line_id for r in self.note])
        self.assertTrue(
            all(
                c.one_shot and c.generation == self.reader.active_generation
                for c in chunks
            )
        )
        self.assertEqual(
            self.reader.active_generation, self.reader.advance.blocked_generation
        )
        self.reader.advance.callback.assert_not_called()

    def preview(self, *lines, read_map_content=None):
        self.detector.detect.return_value = ScreenTextDetection(lines)
        return self.controller.preview_story_area(
            self.frame.canonical_image,
            self.controller.capture.calibration().scene,
            self.frame.capture_region,
            Event(),
            read_map_content=read_map_content,
        )

    def test_preview_can_recognize_a_scrolled_note_without_changing_live_playback(self):
        fragment = line("keeper recorded three")
        self.assertNotEqual(self.preview(fragment).profile, "map-note")
        document = self.capture(line(self.note[1].text)).document
        queued = list(self.playback.jobs)
        generation = self.reader.active_generation
        self.assertEqual(self.preview(fragment).text, document.text)
        menu = self.preview(line("On the pier"), line("Read the log"))
        self.assertEqual(menu.profile, "layout-pending")
        self.assertIs(self.reader.notices.open_document, document)
        self.assertEqual(self.reader.active_generation, generation)
        self.assertEqual(self.playback.jobs, queued)
        self.reader.interrupt_speech.assert_not_called()
        self.live.assert_not_called()

    def test_preview_uses_unsaved_toggle_without_starting_playback(self):
        body = line(self.note[1].text, y=0.82)
        self.assertFalse(self.preview(body, read_map_content=False).text)
        self.assertEqual(
            self.detector.detect.call_args.kwargs["covered_region"],
            self.frame.capture_region,
        )
        note = self.preview(body, read_map_content=True)
        self.assertIsNone(self.detector.detect.call_args.kwargs["covered_region"])
        self.assertIsNone(self.detector.detect.call_args.kwargs["dialogue_region"])
        self.assertEqual(note.profile, "map-note")
        self.assertEqual(note.text, "\n".join(r.text for r in self.note))
        self.assertFalse(self.playback.jobs)
        self.assertIsNone(self.reader.notices.open_document)

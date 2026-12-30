import unittest
from concurrent.futures import Future
from dataclasses import replace
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tests import test_story_ocr_authority as authority
from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.dialog_capture import (
    CapturedDialogFrame,
    OCRUncertainError,
)
from vntts.generated_audio import PreparedGeneratedAudio
from vntts.ocr import worker as ocr_worker
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.advance.confirmation import PendingAdvance
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    GeneratedAudioRoute,
    SourceAudioRoute,
)
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.story_matching import confirm_prepared_line
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class OrdinaryStoryOCRAuthorityTest(unittest.TestCase):
    def ordinary(self, rows, *, owner=None, prepared=None):
        controller = authority.StoryOCRAuthorityTest().controller(rows)
        controller.settings = controller.settings.updated(live_sequence_mode="off")
        controller.prepared_audio = Mock(active=True, snapshot=None, library=None)
        harness = AutoAdvanceFakeFrameHarness(
            tracker_options={"complete_dialogue_only": True}
        )
        controller.live_reader = harness.reader
        entries = {
            (line.line_id, line.text_sha256): PreparedGeneratedAudio(
                line.line_id, line.text_sha256, np.zeros(1, dtype=np.float32), 24_000
            )
            for line in (rows if prepared is None else prepared)
        }
        library = Mock(runtime_progress=False)
        library.has_entry.side_effect = lambda line_id, digest: (
            (line_id, digest) in entries
        )
        library.find_audio_event_omission.return_value = None
        library.find_with_preflight.side_effect = lambda line_id, digest: (
            entries.get((line_id, digest)),
            "generated-audio-entry-ready",
        )
        controller.speech_backend = GeneratedAudioFallbackBackend(
            None, library, controller.dialogue_matcher, audio_output=Mock()
        )
        if owner is not None:
            self.assertTrue(
                harness.reader.requests.enqueue_line(
                    owner.speaker, owner.text, line_id=owner.line_id
                )
            )
        return controller, harness, library

    def raw(self, line):
        return replace(
            authority.observed(line.text, line.speaker, 52.5), speaker_confidence=95
        )

    def recognize(self, controller, raw):
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result", return_value=raw
        ):
            return controller.recognition.recognize_frame(
                CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
            )

    def test_growing_box_reads_each_complete_recording_once(self):
        for speaker in ("Ada", "Narrator"):
            with self.subTest(speaker=speaker):
                rows = tuple(
                    replace(authority.story_line(text, speaker, str(i)), sequence=i)
                    for i, text in enumerate(
                        (
                            "...Once again.",
                            "You've left it here.",
                            "Come back tomorrow.",
                        ),
                        start=1,
                    )
                )
                controller, harness, library = self.ordinary(rows)
                library.reserve.return_value = None
                controller.speech_backend.set_live_mode_active(True)
                harness.reader.workers.ocr_future = Future()
                harness.reader.prepare_chunk = controller.audio_routing.prepare_chunk
                harness.reader.accept_chunk = (
                    controller.navigation.playback.accept_chunk
                )
                harness.reader.recognize_frame = lambda frame: self.recognize(
                    controller,
                    OCRResult(frame["character"], frame["text"], 96, "balanced", 1),
                )
                harness.start()
                try:
                    first, second, third = rows
                    pair = "…Once again.\n...You’ve left it here."
                    triple = pair + " " + third.text
                    for visible, expected in (
                        (first.text, first),
                        ("…Once again. ...", first),
                        ("…Once again. ...You’ve le", first),
                        (pair, second),
                        ("Once again. You've left it here.", second),
                        (pair + " Come back", second),
                        (triple, third),
                        (triple, third),
                    ):
                        harness.push(
                            speaker if expected is first else "Narrator",
                            visible,
                            background=visible,
                            expected=(speaker, expected.text),
                        )
                        self.assertEqual(
                            controller.recognition.fully_observed_line_id(),
                            expected.line_id,
                        )
                        if harness.speech_executor.jobs:
                            chunk = harness.speech_executor.jobs[0][2][0]
                            self.assertEqual(chunk.line_id, expected.line_id)
                            harness.finish_playback()
                    for _, route in harness.played:
                        self.assertIsInstance(route, GeneratedAudioRoute)
                    self.assertEqual(
                        [route.prepared.line_id for _, route in harness.played],
                        [row.line_id for row in rows],
                    )
                    self.assertFalse(controller.reported_unknown_speakers)
                    self.assertFalse(harness.errors)
                finally:
                    harness.stop()
                    harness.reader.workers.ocr_future.set_result(None)

    def test_appended_text_requires_an_accepted_unique_same_speaker_successor(self):
        first = authority.story_line("Still here?", "Ada", "one")
        second = replace(
            authority.story_line("I will be waiting.", "Ada", "two"), sequence=2
        )
        combined = first.text + " " + second.text
        raw = OCRResult("Ada", combined, 96, "balanced", 1)
        other = replace(authority.story_line("Go home.", "Ada", "other"), sequence=2)

        def resolve(rows, sample=raw, *, owner=first):
            controller, harness, _ = self.ordinary(rows, owner=owner)
            controller.dialogue_matcher.select_line_id(first.line_id)
            harness.reader.frames.fully_observed = RecognizedDialog(
                first.speaker, first.text, first.line_id
            )
            return controller.recognition.resolve_result(sample).line

        self.assertIsNone(resolve((first, second), owner=None))

        for rows, sample in (
            ((first, second), replace(raw, character="Bob")),
            ((first, second), replace(raw, text="Different words. " + second.text)),
            ((first, second), replace(raw, text=combined + " Extra.")),
            ((first, second), replace(raw, dialogue_confidence=24, confidence=24)),
            ((first, replace(second, speaker="Bob")), raw),
            ((first, replace(second, chapter="elsewhere")), raw),
            ((first, other, second), raw),
            ((first, other, replace(second, sequence=3)), raw),
        ):
            with self.subTest(rows=rows, sample=sample):
                self.assertIsNone(resolve(rows, sample))

        whole = replace(authority.story_line(combined, "Ada", "whole"), sequence=3)
        self.assertEqual(resolve((first, second, whole)), whole)
        pause = replace(authority.story_line("I...", "Ada", "pause"), sequence=2)
        partial = replace(raw, text=first.text + " I")
        self.assertIsNone(resolve((first, pause), partial))
        self.assertEqual(
            resolve((first, pause), replace(partial, text=partial.text + "...")), pause
        )

    def test_readable_opening_recovers_only_the_speaker_before_full_confirmation(self):
        previous = authority.story_line("Listen.", "Ada", "previous")
        line = replace(
            authority.story_line(
                "The eulogy breaks in a wave of sobs.", line_id="next"
            ),
            sequence=2,
        )
        controller, harness, library = self.ordinary((previous, line))
        matcher = controller.dialogue_matcher
        matcher.select_line_id(previous.line_id)
        owner = matcher.current_match
        first = authority.observed("The eulogy b", ".y")
        second = authority.observed("The eulogy breaks in a", ".y")
        self.assertIs(controller.recognition.resolve_text(first), first)
        harness.reader.ocr.tracker_options.update(
            controller.runtime_settings.live_configuration()["tracker_options"]
        )
        harness.reader.recognize_frame = lambda frame: self.recognize(
            controller, authority.observed(frame["text"], ".y")
        )
        harness.start()
        try:
            harness.push(
                ".y", first.text, background="first", expected=("Narrator", first.text)
            )
            self.assertEqual(harness.speech_executor.jobs, [])
            harness.push(
                ".y",
                second.text,
                background="second",
                expected=("Narrator", second.text),
            )
            self.assertEqual(matcher.current_match, owner)
            self.assertIsNone(harness.reader.fully_observed_dialog())
            self.assertEqual(len(harness.speech_executor.jobs), 1)
            chunk = harness.speech_executor.jobs[0][2][0]
            self.assertEqual((chunk.line_id, chunk.text), (line.line_id, line.text))
            library.find_with_preflight.assert_called_once_with(
                line.line_id, line.text_sha256
            )
            harness.push(
                ".y",
                line.text,
                background="full",
                complete=True,
                expected=("Narrator", line.text),
            )
            self.assertEqual(
                harness.reader.fully_observed_dialog().line_id, line.line_id
            )
            self.assertEqual(len(harness.speech_executor.jobs), 1)
        finally:
            harness.stop()

    def test_weak_name_cannot_force_an_unsafe_or_unavailable_prefix(self):
        previous = authority.story_line("Listen.", "Ada", "previous")
        line = replace(
            authority.story_line(
                "The eulogy breaks in a wave of sobs.", line_id="next"
            ),
            sequence=2,
        )
        other = replace(
            authority.story_line("The eulogy begins quietly.", "Ada", "other"),
            sequence=3,
        )
        for reason, competitor in (
            ("unprepared", other),
            ("similar", replace(other, text="The eulagy begins quietly.")),
            ("foreign", replace(other, chapter="elsewhere")),
            ("same position", replace(other, sequence=2, text="Something else.")),
            ("skipped", replace(other, sequence=2, text="Something else.")),
            ("unavailable", None),
            ("override", None),
            ("original", None),
            ("weak text", None),
            ("too short", None),
        ):
            with self.subTest(reason=reason):
                target = replace(line, sequence=3) if reason == "skipped" else line
                if reason == "original":
                    target = replace(
                        line,
                        source_audio_status="available",
                        source_audio_id="source",
                        source_audio_main_story=True,
                    )
                rows = (
                    (previous, target)
                    if competitor is None
                    else (previous, target, competitor)
                )
                controller, _, _ = self.ordinary(
                    rows, prepared=() if reason == "unavailable" else (target,)
                )
                controller.dialogue_matcher.select_line_id(previous.line_id)
                if reason == "override":
                    controller.speech_backend.voice_override = lambda _: True
                raw = authority.observed(
                    "The eulogy" if reason == "too short" else "The eulogy b",
                    ".y",
                    30 if reason == "weak text" else 95,
                )
                with self.assertRaises(OCRUncertainError):
                    self.recognize(controller, raw)

    def test_full_observation_allows_short_original_while_previous_audio_is_pending(
        self,
    ):
        previous = replace(
            authority.story_line(
                "I know this is what you want. Now, I can finally make your dream "
                "come true ...",
                "Isolde",
                "previous",
            ),
            sequence=108,
            source_audio_status="available",
            source_audio_id="original-previous",
            source_audio_duration_seconds=6.0,
            source_audio_completeness="full",
            source_audio_authoritative=True,
        )
        short = replace(
            previous,
            line_id="short",
            sequence=109,
            text="I ...",
            text_sha256=authority.story_line("I ...").text_sha256,
            source_audio_id="original-short",
        )
        foreign = authority.story_line("I ...", "Other", "foreign", "other-chapter")
        for speaker in ("Isolde", "Narrator"):
            with self.subTest(speaker=speaker):
                controller, harness, library = self.ordinary((previous, short, foreign))
                controller.dialogue_matcher.select_line_id(previous.line_id)
                controller.speech_backend.set_live_mode_active(True)

                def recognize(frame):
                    return self.recognize(
                        controller,
                        replace(
                            authority.observed(frame["text"], frame["character"], 95),
                            speaker_confidence=95,
                        ),
                    )

                harness.reader.recognize_frame = recognize
                harness.reader.accept_chunk = (
                    controller.navigation.playback.accept_chunk
                )
                harness.reader.prepare_chunk = controller.audio_routing.prepare_chunk
                harness.start()
                try:
                    harness.push("Isolde", previous.text, background="previous")
                    self.assertEqual(
                        controller.recognition.fully_observed_line_id(),
                        previous.line_id,
                    )
                    self.assertEqual(harness.played, [])
                    resolution = controller.recognition.resolve_result(
                        authority.observed("I", speaker, 95)
                    )
                    self.assertIsNone(resolution.line)
                    harness.push(
                        speaker,
                        short.text,
                        background="next",
                        expected=("Isolde", short.text),
                    )
                    self.assertEqual(
                        controller.recognition.fully_observed_line_id(), short.line_id
                    )
                    self.assertTrue(
                        any(
                            chunk.line_id == short.line_id
                            for chunk in harness.reader.speech.accepted.values()
                        )
                    )
                    self.assertIsInstance(
                        controller.speech_backend.prepare_route(
                            short.speaker,
                            short.text,
                            line_id=short.line_id,
                            resolve_unidentified=False,
                        ),
                        SourceAudioRoute,
                    )
                    library.find_with_preflight.assert_not_called()
                    self.assertEqual(harness.errors, [])
                finally:
                    harness.stop()

    def test_sparse_initial_needs_a_confirmed_position_and_a_reliable_name(self):
        previous = authority.story_line("Continue please.", "Ada", "previous")
        target = replace(authority.story_line("I...", "Monk", "next"), sequence=2)
        controller, harness, _ = self.ordinary((previous, target), owner=previous)
        reader = harness.reader
        matcher = controller.dialogue_matcher
        matcher.select_line_id(previous.line_id)
        raw = replace(
            authority.observed("l...", "Monk"),
            profile="ppocrv5-sparse",
            confidence=91,
            speaker_confidence=96,
        )
        self.assertIsNone(controller.recognition.resolve_result(raw).line)
        reader.advance.last_dispatched_generation = reader.active_generation
        for result in (
            replace(raw, character="Ada"),
            replace(raw, character="Narrator"),
            replace(raw, speaker_confidence=20),
            replace(raw, speaker_note="Speaker from the story"),
            replace(raw, text="l.."),
            replace(raw, text="l ..."),
            replace(raw, text="| ..."),
            replace(raw, profile="balanced"),
        ):
            with self.subTest(result=result):
                resolution = controller.recognition.resolve_result(result)
                self.assertIsNone(resolution.line)
                self.assertEqual(resolution.ocr_result.text, result.text)
        for text in ("l...", "|…"):
            matcher.select_line_id(previous.line_id)
            resolution = controller.recognition.resolve_result(replace(raw, text=text))
            self.assertEqual(resolution.line, target)
            self.assertEqual(resolution.ocr_result.text, target.text)
            self.assertEqual(resolution.ocr_result.confidence, raw.confidence)
            self.assertEqual(resolution.match_result, "expected-complete-edit-distance")

    def test_sparse_recheck_needs_a_full_observation_of_the_current_line(self):
        target = authority.story_line("I ...", "Isolde")
        controller, harness, _ = self.ordinary((target,), owner=target)
        controller.dialogue_matcher.select_line_id(target.line_id)
        raw = replace(
            self.raw(target),
            profile="ppocrv5-sparse",
            text="l...",
            confidence=91,
            dialogue_confidence=91,
        )
        self.assertIsNone(controller.recognition.resolve_result(raw).line)
        harness.reader.frames.fully_observed = RecognizedDialog(
            target.speaker, target.text, target.line_id
        )
        self.assertEqual(controller.recognition.resolve_result(raw).line, target)

    def test_literal_sparse_reading_and_branch_conflicts_block_initial_recovery(self):
        previous = authority.story_line("Continue please.", "Ada", "previous")
        target = replace(authority.story_line("I...", "Monk", "next"), sequence=2)
        for text, position in (("l...", 3), ("| ...", 3), ("Other branch.", 2)):
            other = replace(
                authority.story_line(text, "Monk", "other"), sequence=position
            )
            controller, harness, _ = self.ordinary(
                (previous, target, other), owner=previous
            )
            controller.dialogue_matcher.select_line_id(previous.line_id)
            reader = harness.reader
            reader.advance.last_dispatched_generation = reader.active_generation
            raw = replace(
                authority.observed("l...", "Monk"),
                profile="ppocrv5-sparse",
                confidence=91,
                speaker_confidence=96,
            )
            resolution = controller.recognition.resolve_result(raw)
            self.assertNotEqual(resolution.line, target)
            self.assertEqual(resolution.ocr_result.text, "l...")

    def test_selected_or_queued_full_text_is_not_a_full_visual_observation(self):
        previous = replace(
            authority.story_line("I know what you want.", "Isolde", "previous"),
            sequence=108,
        )
        short = replace(authority.story_line("I ...", "Isolde", "short"), sequence=109)
        controller, harness, _library = self.ordinary((previous, short), owner=previous)
        controller.dialogue_matcher.select_line_id(previous.line_id)
        self.assertIsNotNone(harness.reader.current_canonical_chunk())
        self.assertIsNone(controller.recognition.fully_observed_line_id())
        resolution = controller.recognition.resolve_result(
            authority.observed(short.text, "Narrator", 95)
        )
        self.assertIsNone(resolution.line)

    def test_first_low_confidence_named_line_uses_metadata_before_preparation(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        controller, _, library = self.ordinary((previous, line), owner=previous)
        raw = replace(self.raw(line), text="Ｅｕｒｕｓ  ...\nEurus ...")
        resolved = controller.recognition.resolve_result(raw).ocr_result
        self.assertEqual((resolved.character, resolved.text), (line.speaker, line.text))
        self.assertTrue(resolved.source_text_confirmed)
        self.assertEqual(resolved.confidence, 52.5)
        self.assertEqual(resolved.dialogue_confidence, 52.5)
        self.assertEqual(resolved.speaker_confidence, 95)
        self.assertFalse(resolved.is_confident())
        self.assertTrue(resolved.is_readable())
        library.has_entry.assert_any_call(line.line_id, line.text_sha256)
        library.find_with_preflight.assert_not_called()
        backend = controller.speech_backend
        self.assertIsNone(
            backend.generated_reservations.get((line.line_id, line.text_sha256))
        )
        actual = self.recognize(controller, raw)
        self.assertIsInstance(actual, RecognizedDialog)
        self.assertEqual(actual.line_id, line.line_id)
        route = backend.prepare_route(
            actual.character,
            actual.text,
            line_id=actual.line_id,
            resolve_unidentified=False,
        )
        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.prepared.line_id, line.line_id)
        library.find_with_preflight.assert_called_once_with(
            line.line_id, line.text_sha256
        )
        self.assertEqual(
            controller.diagnostics.publish.call_args.args[0].confidence, 52.5
        )
        controller.recognition.evidence.uncertain.assert_not_called()

    def test_ordinary_first_capture_reaches_prepared_playback_and_advances_once(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        skipped = replace(
            authority.story_line("A skipped line.", "Elma", "skipped"), sequence=2
        )
        line = replace(authority.story_line("Eurus ... Eurus ...", "Elma"), sequence=3)
        following = replace(
            authority.story_line("The next complete line.", "Elma", "next"), sequence=4
        )
        for app_advance in (True, False):
            with self.subTest(app_advance=app_advance):
                controller, harness, library = self.ordinary(
                    (previous, skipped, line, following)
                )
                if not app_advance:
                    harness.reader.advance.callback = None

                def recognize(frame):
                    raw = replace(
                        authority.observed(
                            frame["text"],
                            frame["character"],
                            94.9 if frame["text"] == previous.text else 52.5,
                        ),
                        speaker_confidence=95,
                    )
                    return self.recognize(controller, raw)

                harness.reader.recognize_frame = recognize
                harness.reader.prepare_chunk = lambda chunk: (
                    controller.speech_backend.prepare_route(
                        chunk.character,
                        chunk.text,
                        line_id=chunk.line_id,
                        resolve_unidentified=False,
                    )
                )
                with patch(
                    "vntts.reading.advance.timers.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    try:
                        for index, current in enumerate((previous, line, following)):
                            for _ in range(3):
                                harness.clock.advance(0.2)
                                harness.push(
                                    current.speaker,
                                    current.text,
                                    background=current.line_id,
                                    complete=True,
                                )
                            self.assertEqual(len(harness.speech_executor.jobs), 1)
                            harness.finish_playback()
                            chunk, route = harness.played[-1]
                            self.assertEqual(chunk.line_id, current.line_id)
                            self.assertIsInstance(route, GeneratedAudioRoute)
                            self.assertEqual(route.prepared.line_id, current.line_id)
                            harness.push(
                                current.speaker,
                                current.text,
                                background="repeated-after-playback",
                                complete=True,
                            )
                            self.assertEqual(harness.speech_executor.jobs, [])
                            self.assertEqual(len(harness.played), index + 1)
                            if app_advance:
                                harness.fire_advance()
                                self.assertEqual(len(harness.advance_calls), index + 1)
                            else:
                                self.assertEqual(harness.advance_calls, [])
                        self.assertEqual(harness.errors, [])
                        self.assertEqual(
                            [
                                call.args[0]
                                for call in library.find_with_preflight.call_args_list
                            ],
                            [previous.line_id, line.line_id, following.line_id],
                        )
                    finally:
                        harness.stop()

    def test_new_line_requires_explicit_reliable_matching_name_and_complete_text(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        raw = self.raw(line)
        for rejected in (
            replace(raw, character="Hedone"),
            replace(raw, character="El ma"),
            replace(raw, speaker_confidence=26),
            replace(raw, speaker_confidence=None),
            replace(raw, character=""),
            replace(raw, character="Narrator"),
            replace(raw, speaker_note="Name OCR noise ignored"),
            replace(raw, text="Eurus ..."),
            replace(raw, text="Eurus ... Eurus"),
            replace(raw, text="Eurus, Eurus."),
            replace(raw, text="Evrus ... Eurus ..."),
            replace(raw, text=line.text + " dust"),
        ):
            with self.subTest(raw=rejected):
                controller, _, library = self.ordinary((previous, line), owner=previous)
                self.assertIs(
                    controller.recognition.resolve_result(rejected).ocr_result, rejected
                )
                self.assertFalse(rejected.source_text_confirmed)
                with self.assertRaises(OCRUncertainError):
                    self.recognize(controller, rejected)
                library.find_with_preflight.assert_not_called()

    def test_rendered_cue_with_a_noisy_unknown_speaker_advances_once(self):
        previous, event, mixed = self.audio_event_lines()
        controller, harness, library = self.ordinary((previous, event, mixed))
        library.has_rendered_audio_events.return_value = True
        controller.voice_router.registry = CharacterVoiceRegistry(
            [CharacterVoice("Narrator", "narrator")]
        )
        controller.dialog_handler = Mock()
        harness.reader.dialog_observed = controller.dialogues.observe

        observed_name = ""

        def recognize(frame):
            confidence = 65 if frame["background"] == "new" else 63
            raw = replace(
                authority.observed(frame["text"], observed_name, confidence),
                confidence=confidence,
                speaker_confidence=81,
            )
            return self.recognize(controller, raw)

        def observe(line, name, background):
            # Frame equivalence compares the visible name, independent of OCR.
            nonlocal observed_name
            observed_name = name
            harness.clock.advance(0.65)
            harness.push(
                line.speaker,
                line.text,
                background=background,
                complete=True,
            )

        harness.reader.recognize_frame = recognize
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                observe(previous, previous.speaker, "new")
                harness.finish_playback()
                harness.fire_advance()
                observe(event, "222", "new")
                harness.finish_playback()
                observe(event, "2 2 2", "animated")
                observe(event, "2Z2", "animated")
                harness.timer_scheduler.fire_next("request")
                observe(event, "222", "recheck")
                self.assertEqual(len(harness.advance_calls), 2)
                observe(mixed, "222", "new")
                harness.finish_playback()
                self.assertEqual(
                    [chunk.line_id for chunk, _ in harness.played],
                    [previous.line_id, event.line_id, mixed.line_id],
                )
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_numeric_nameplate_needs_unknown_speaker_and_no_numeric_actor(self):
        previous, event, mixed = self.audio_event_lines()
        numeric = replace(authority.story_line("Hello.", "222", "actor"), sequence=4)
        for rows, expected in (
            ((previous, event, mixed), "???"),
            ((previous, event, mixed, numeric), "222"),
            ((previous,), "222"),
        ):
            with self.subTest(expected=expected, rows=len(rows)):
                controller, _, _ = self.ordinary(rows)
                controller.dialogue_matcher.select_line_id(previous.line_id)
                raw = replace(
                    authority.observed("*wh", "222", 90),
                    confidence=90,
                    speaker_confidence=81,
                )
                result = controller.recognition.resolve_result(raw)
                self.assertIsNone(result.line)
                self.assertEqual(result.ocr_result.character, expected)

    def test_repaired_unknown_name_keeps_only_reliable_speaker_evidence(self):
        previous, _, _ = self.audio_event_lines()
        line = replace(
            authority.story_line("I never planned to arrive this early.", "???"),
            sequence=2,
        )
        for confidence, expected in ((95, line), (26, None)):
            with self.subTest(speaker_confidence=confidence):
                controller, _, _ = self.ordinary((previous, line), owner=previous)
                controller.dialogue_matcher.select_line_id(previous.line_id)
                raw = replace(
                    self.raw(line), character="222", speaker_confidence=confidence
                )
                result = controller.recognition.resolve_result(raw)
                self.assertEqual(result.ocr_result.character, "???")
                self.assertIs(result.line, expected)

    def test_auto_advance_uses_omission_then_prepared_speech_for_short_audio_events(
        self,
    ):
        previous, event, mixed = self.audio_event_lines()
        sleepy = replace(
            authority.story_line("zzzZZZZ ...", line_id="sleepy"), sequence=2
        )
        event = replace(event, sequence=3)
        mixed = replace(mixed, sequence=4)
        controller, harness, library = self.ordinary(
            (previous, sleepy, event, mixed), prepared=(previous, sleepy, mixed)
        )
        controller.voice_router.registry = CharacterVoiceRegistry(
            [CharacterVoice("Narrator", "narrator")]
        )
        self.allow_audio_event_omission(library, event)
        observations = {
            previous.line_id: (previous.text, 95, 95),
            sleepy.line_id: ("zzz2zzz .", 10, 10),
            event.line_id: ("*“whimper*", 48, 48),
            mixed.line_id: ("*whimper™ ... Doris ...", 59, 78),
        }
        confidence = {
            text: (overall, dialogue)
            for text, overall, dialogue in observations.values()
        }
        confidence["*wh"] = (88, 88)
        confidence["*whmper*"] = (88, 88)

        def recognize(frame):
            text = frame["text"]
            overall, dialogue = confidence[text]
            return self.recognize(
                controller,
                replace(
                    authority.observed(
                        text,
                        "222" if text not in (previous.text, "*wh") else "Narrator",
                        dialogue,
                    ),
                    confidence=overall,
                    speaker_confidence=95 if text == previous.text else 59,
                ),
            )

        harness.reader.recognize_frame = recognize
        controller.dialog_handler = Mock()
        harness.reader.dialog_observed = controller.dialogues.observe
        harness.reader.prepare_chunk = lambda chunk: (
            controller.speech_backend.prepare_route(
                chunk.character,
                chunk.text,
                line_id=chunk.line_id,
                resolve_unidentified=False,
            )
        )
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                for index, (line, route_type) in enumerate(
                    (
                        (previous, GeneratedAudioRoute),
                        (sleepy, GeneratedAudioRoute),
                        (event, AudioEventOmissionRoute),
                        (mixed, GeneratedAudioRoute),
                    ),
                    1,
                ):
                    if index > 1:
                        previous_generation = harness.reader.active_generation
                        for _ in range(2):
                            harness.clock.advance(0.2)
                            harness.push(
                                line.speaker,
                                "*wh",
                                background="typing",
                                expected=("Narrator", "*wh"),
                            )
                        self.assertGreater(
                            harness.reader.active_generation, previous_generation
                        )
                        self.assertFalse(harness.speech_executor.jobs)
                    if line is event:
                        for _ in range(2):
                            harness.clock.advance(0.2)
                            harness.push(
                                line.speaker,
                                "*whmper*",
                                background="effect",
                                expected=(line.speaker, line.text),
                            )
                    observed_text, _, _ = observations[line.line_id]
                    for _ in range(3):
                        harness.clock.advance(0.2)
                        harness.push(
                            line.speaker,
                            observed_text,
                            background=line.line_id,
                            complete=True,
                            expected=(line.speaker, line.text),
                        )
                    self.assertEqual(len(harness.speech_executor.jobs), 1)
                    harness.finish_playback()
                    chunk, route = harness.played[-1]
                    self.assertEqual(chunk.line_id, line.line_id)
                    self.assertIsInstance(route, route_type)
                    harness.timer_scheduler.fire_next("request")
                    harness.push(
                        line.speaker,
                        observed_text,
                        background="advance-recheck",
                        expected=(line.speaker, line.text),
                    )
                    self.assertEqual(len(harness.played), index)
                    self.assertEqual(len(harness.advance_calls), index)
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_confirmed_advance_context_is_limited_to_the_successor(self):
        previous, event, mixed = self.audio_event_lines()
        controller, harness, library = self.ordinary(
            (previous, event, mixed), owner=event, prepared=(mixed,)
        )
        self.allow_audio_event_omission(library, event)
        reader = harness.reader
        generation = reader.active_generation
        reader.advance.last_dispatched_generation = generation
        reader.advance.confirmation.pending = PendingAdvance(generation)
        reader._set_generation(generation + 1)

        with self.assertRaises(OCRUncertainError):
            self.recognize(controller, authority.observed(event.text, "???", 48))
        raw = authority.observed("*whimper™ ... Doris ...", "???", 59)
        self.assertEqual(self.recognize(controller, raw).line_id, mixed.line_id)

        reader._set_generation(generation + 2)
        with self.assertRaises(OCRUncertainError):
            self.recognize(controller, raw)

    def test_exact_successor_can_use_story_identity_at_zero_ocr_confidence(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        successor = replace(
            authority.story_line("The next complete line.", line_id="next"),
            sequence=2,
        )
        controller, harness, _ = self.ordinary((previous, successor), owner=previous)
        reader = harness.reader
        generation = reader.active_generation
        reader.advance.last_dispatched_generation = generation
        reader.advance.confirmation.pending = PendingAdvance(generation)
        reader._set_generation(generation + 1)

        raw = replace(authority.observed(successor.text, "222", 0), confidence=0)
        resolution = controller.recognition.resolve_result(raw)
        self.assertEqual(resolution.line, successor)
        self.assertEqual(resolution.ocr_result.confidence, 0)
        self.assertTrue(resolution.ocr_result.source_text_confirmed)
        with self.assertRaises(OCRUncertainError):
            self.recognize(controller, replace(raw, text="The next complete"))

    def test_dispatched_successor_accepts_complete_weak_ocr_edits(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        for canonical, observed in (
            ("zzzZZZZ ...", "zzz2zzz ."),
            ("The next complete line.", "The next comp1ete line."),
        ):
            for after_image_change in (False, True):
                with self.subTest(text=observed, after_image_change=after_image_change):
                    line = replace(
                        authority.story_line(canonical, "Ada", "next"), sequence=2
                    )
                    controller, harness, _ = self.ordinary(
                        (previous, line), owner=previous
                    )
                    reader = harness.reader
                    generation = reader.active_generation
                    reader.advance.last_dispatched_generation = generation
                    if after_image_change:
                        reader.advance.confirmation.pending = PendingAdvance(generation)
                        reader._set_generation(generation + 1)
                    raw = authority.observed(observed, "222", 0)
                    resolution = controller.recognition.resolve_result(raw)
                    self.assertEqual(resolution.line, line)
                    self.assertEqual(
                        resolution.match_result, "expected-complete-edit-distance"
                    )
                    self.assertEqual(resolution.ocr_result.confidence, raw.confidence)
                    self.assertTrue(resolution.ocr_result.source_text_confirmed)
                    self.assertEqual(
                        self.recognize(controller, raw).line_id, line.line_id
                    )

    def test_weak_successor_edits_require_fresh_unambiguous_complete_transition(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = replace(
            authority.story_line("The next complete line.", "Ada", "next"), sequence=2
        )
        for case in (
            "no dispatch",
            "old run",
            "cancelled owner",
            "paused",
            "expired origin",
            "wrong speaker",
            "duplicate position",
            "duplicate text",
            "nearby spelling",
            "continuation",
            "truncated word",
            "truncated first character",
            "truncated last character",
            "too many edits",
            "current text",
            "later line",
            "foreign chapter",
        ):
            with self.subTest(case=case):
                rows = (previous, line)
                raw = authority.observed("The next comp1ete line.", "222", 10)
                if case == "duplicate position":
                    rows += (replace(line, line_id="other", text="A different line."),)
                elif case == "duplicate text":
                    rows += (replace(line, line_id="duplicate", sequence=3),)
                elif case == "nearby spelling":
                    rows += (
                        replace(
                            line,
                            line_id="nearby",
                            sequence=3,
                            text="The next comp1ete lines.",
                        ),
                    )
                elif case == "continuation":
                    rows += (
                        replace(
                            line,
                            line_id="longer",
                            sequence=3,
                            text=line.text + " Wait for me.",
                        ),
                    )
                elif case == "truncated word":
                    raw = replace(raw, text="The next comp1ete")
                elif case == "truncated first character":
                    raw = replace(raw, text="he next comp1ete line.")
                elif case == "truncated last character":
                    raw = replace(raw, text="The next comp1ete lin.")
                elif case == "too many edits":
                    raw = replace(raw, text="The n3xt comp1ete l1ne.")
                elif case == "current text":
                    raw = replace(raw, text="The prev1ous complete line.")
                elif case == "later line":
                    later = replace(
                        line, line_id="later", sequence=3, text="A later complete line."
                    )
                    rows += (later,)
                    raw = replace(raw, text="A later comp1ete line.")
                elif case == "foreign chapter":
                    rows = (previous, replace(line, chapter="other"))
                elif case == "wrong speaker":
                    raw = replace(raw, character="Other", speaker_confidence=95)
                controller, harness, library = self.ordinary(rows, owner=previous)
                reader = harness.reader
                if case != "no dispatch":
                    reader.advance.last_dispatched_generation = reader.active_generation
                if case == "old run":
                    reader.run_id = "other-run"
                elif case == "cancelled owner":
                    reader.speech.cancelled.add(
                        reader.current_canonical_chunk().attempt
                    )
                elif case == "paused":
                    reader.toggle_pause()
                elif case == "expired origin":
                    generation = reader.active_generation
                    reader.advance.confirmation.pending = PendingAdvance(generation)
                    reader._set_generation(generation + 1)
                    reader._set_generation(generation + 2)
                resolution = controller.recognition.resolve_result(raw)
                self.assertIsNone(resolution.line)
                self.assertIs(resolution.ocr_result, raw)
                with self.assertRaises(OCRUncertainError):
                    self.recognize(controller, raw)
                library.find_with_preflight.assert_not_called()

    def test_pure_prepared_fish_event_requires_cue_inclusive_provenance(self):
        previous, event, mixed = self.audio_event_lines()
        for rendered in (False, True):
            with self.subTest(rendered=rendered):
                controller, _harness, library = self.ordinary(
                    (previous, event, mixed), prepared=(event,)
                )
                library.has_rendered_audio_events.return_value = rendered
                actual = confirm_prepared_line(
                    controller.dialogue_matcher,
                    previous,
                    event.speaker,
                    "*wh1mper*",
                    controller.speech_backend,
                    transition_dispatched=True,
                    fully_observed_line_id=None,
                )
                if rendered:
                    self.assertEqual(actual[0], event)
                else:
                    self.assertIsNone(actual)
                library.find_with_preflight.assert_not_called()

    def test_weak_event_text_cannot_jump_or_authorize_an_ambiguous_line(self):
        previous, event, mixed = self.audio_event_lines()
        for case in (
            "no dispatch",
            "missing omission",
            "later line",
            "partial",
            "duplicate",
            "nearby spelling",
            "too many edits",
            "wrong speaker",
        ):
            with self.subTest(case=case):
                rows = (previous, event, mixed)
                if case == "duplicate":
                    rows += (replace(event, line_id="duplicate", sequence=4),)
                elif case == "nearby spelling":
                    rows += (
                        replace(
                            authority.story_line("*whimperr*", "???", "nearby"),
                            sequence=4,
                        ),
                    )
                controller, harness, library = self.ordinary(
                    rows, owner=previous, prepared=(mixed,)
                )
                if case != "no dispatch":
                    harness.reader.advance.last_dispatched_generation = (
                        harness.reader.active_generation
                    )
                if case != "missing omission":
                    self.allow_audio_event_omission(library, event)
                raw = authority.observed(event.text, "Narrator", 48)
                if case == "later line":
                    raw = replace(raw, text=mixed.text)
                elif case == "partial":
                    raw = replace(raw, text="*whimp")
                elif case == "nearby spelling":
                    raw = replace(raw, text="*wh1mper*")
                elif case == "too many edits":
                    raw = replace(raw, text="*wh1np3r*")
                elif case == "wrong speaker":
                    raw = replace(
                        raw, text="*wh1mper*", character="Other", speaker_confidence=95
                    )
                with self.assertRaises(OCRUncertainError):
                    self.recognize(controller, raw)
                library.find_with_preflight.assert_not_called()

    @staticmethod
    def audio_event_lines():
        return (
            authority.story_line("The previous complete line.", line_id="previous"),
            replace(authority.story_line("*whimper*", "???", "event"), sequence=2),
            replace(
                authority.story_line("*whimper* ... Doris ...", "???", "mixed"),
                sequence=3,
            ),
        )

    @staticmethod
    def allow_audio_event_omission(library, event):
        library.find_audio_event_omission.side_effect = lambda line_id, digest: (
            Mock(line_id=line_id, reason="no_validated_source_or_supported_generator")
            if (line_id, digest) == (event.line_id, event.text_sha256)
            else None
        )

    def test_overall_confidence_is_not_independent_speaker_evidence(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        controller, _, library = self.ordinary((previous, line), owner=previous)
        raw = replace(self.raw(line), confidence=95, speaker_confidence=None)
        resolution = controller.recognition.resolve_result(raw)
        self.assertIs(resolution.ocr_result, raw)
        self.assertFalse(raw.source_text_confirmed)
        self.assertIsNone(resolution.line)
        library.has_entry.assert_not_called()
        library.find_with_preflight.assert_not_called()

    def test_band_recheck_requires_fresh_complete_story_evidence(self):
        line = authority.story_line("Ah ... ugh ... ah!", "Narcissus")
        following = replace(
            authority.story_line("A different line.", "Narrator", "next"), sequence=2
        )
        controller, harness, _ = self.ordinary((line, following), owner=line)
        controller.dialogue_matcher.select_line_id(line.line_id)
        frame = CapturedDialogFrame(
            Image.new("RGB", (300, 100)),
            0,
            OCRRegions(DialogRegion(0, 0, 1, 0.4), DialogRegion(0, 0.4, 1, 0.6)),
        )
        raw = authority.observed("4 |", "y", 28)
        with patch("vntts.reading.story_matching.recognize_dialogue_band") as band:
            resolve = controller.recognition.resolve_result
            self.assertIsNone(resolve(raw, frame=frame).line)
            harness.reader.frames.fully_observed = RecognizedDialog(
                line.speaker, line.text, line.line_id
            )
            self.assertEqual(resolve(self.raw(line), frame=frame).line, line)
            changed = authority.observed(following.text, "y", 86)
            self.assertNotEqual(resolve(changed, frame=frame).line, line)
            band.assert_not_called()
            controller.dialogue_matcher.select_line_id(line.line_id)
            for text, score in (
                ("Ah ... ugh", 98),
                ("Different line", 97),
                (line.text, 12),
            ):
                band.return_value = (text, score)
                self.assertIsNone(resolve(raw, frame=frame).line)
            band.return_value = ("Ah...uh..ah!", 83)
            other = replace(raw, character="Other", speaker_confidence=95)
            self.assertIsNone(resolve(other, frame=frame).line)
            result = resolve(raw, frame=frame)
            self.assertEqual(result.line, line)
            self.assertEqual(result.rechecked_text, band.return_value[0])
            self.assertEqual(result.ocr_result.confidence, raw.confidence)
            self.assertTrue(result.ocr_result.source_text_confirmed)
            harness.reader.advance.last_dispatched_generation = (
                harness.reader.active_generation
            )
            band.return_value = (following.text, 95)
            self.assertEqual(resolve(raw, frame=frame).line, following)

    def noisy_current_dialogue(self):
        line = authority.story_line("The tide carried the boat safely back to shore.")
        successor = replace(
            authority.story_line("The next morning was quiet.", line_id="next"),
            sequence=2,
        )
        controller, harness, _ = self.ordinary((line, successor), owner=line)
        reader = harness.reader
        controller.dialogue_matcher.select_line_id(line.line_id)
        raw = replace(
            authority.observed(line.text + " | Oo 3 eo y", "Narrator", 87),
            confidence=87,
            speaker_confidence=None,
        )
        frame = CapturedDialogFrame(
            Image.new("RGB", (300, 100)),
            0,
            OCRRegions(DialogRegion(0, 0, 1, 0.4), DialogRegion(0, 0.4, 1, 0.6)),
            recognized_result=raw,
        )
        return controller, reader, line, successor, raw, frame

    def short_dialogue(self):
        previous = authority.story_line(
            "My life will be different!", "Narcissus", "previous"
        )
        line = replace(authority.story_line("Narcissus.", "Doris"), sequence=2)
        following = replace(
            authority.story_line("Narcissus falls quiet.", line_id="next"), sequence=3
        )
        return previous, line, following

    def dialogue_frame(self, line, text):
        return CapturedDialogFrame(
            Image.new("RGB", (300, 100)),
            0,
            OCRRegions(DialogRegion(0, 0, 1, 0.4), DialogRegion(0, 0.4, 1, 0.6)),
            recognized_result=replace(
                self.raw(line), text=text, confidence=87, dialogue_confidence=87
            ),
        )

    def test_noisy_short_reply_recovers_before_or_after_live_playback(self):
        previous, line, following = self.short_dialogue()
        noisy = line.text + " | y eo"
        for late in (False, True):
            with self.subTest(late=late):
                controller, harness, _ = self.ordinary((previous, line, following))
                reader = harness.reader
                reader.recognize_frame = controller.recognition.recognize_frame
                reader.frame_equivalent = (
                    controller.recognition.evidence.new_comparison()
                )
                reader.frame_routed = controller.recognition.evidence.bind_route

                def push(row, text):
                    harness.clock.advance(0.2)
                    frame = self.dialogue_frame(row, text)
                    with reader.pause_condition:
                        reader.frames.publish_locked(
                            frame,
                            fingerprint=reader.frames.latest.fingerprint,
                            captured_at=monotonic(),
                            visible=True,
                            complete=reader.frames.latest.complete,
                        )
                        reader.pause_condition.notify_all()
                        self.assertTrue(
                            reader.pause_condition.wait_for(
                                lambda: (
                                    reader.frames.processed_version
                                    == reader.frames.latest.version
                                ),
                                timeout=2,
                            ),
                            harness.errors,
                        )

                with (
                    patch(
                        "vntts.reading.advance.timers.Timer",
                        side_effect=harness.timer_scheduler.create,
                    ),
                    patch(
                        "vntts.reading.story_matching.recognize_native_dialogue"
                    ) as native,
                ):
                    harness.start()
                    try:
                        push(previous, previous.text)
                        harness.finish_playback()
                        harness.timer_scheduler.fire_next("request")
                        push(previous, previous.text)
                        self.assertEqual(harness.advance_calls, [1])
                        native.return_value = ("", 0) if late else (line.text, 94)
                        for _ in range(4):
                            push(line, noisy)
                        harness.finish_playback()
                        spoken = harness.played[-1][0]
                        self.assertEqual(spoken.text, noisy if late else line.text)
                        self.assertEqual(spoken.line_id, None if late else line.line_id)
                        push(line, line.text)
                        self.assertEqual(
                            reader.current_canonical_chunk().line_id, line.line_id
                        )
                        self.assertIs(reader.playback.last_dispatched, spoken)
                        self.assertNotIn(spoken.playback_id, reader.speech.accepted)
                        native.return_value = line.text, 94
                        harness.timer_scheduler.fire_next("request")
                        push(line, line.text + " | c oO")
                        self.assertEqual(harness.advance_calls, [1, 2])
                        self.assertEqual(harness.speech_executor.jobs, [])
                        push(following, following.text)
                        harness.finish_playback()
                        self.assertEqual(
                            harness.played[-1][0].line_id, following.line_id
                        )
                        self.assertEqual(harness.errors, [])
                    finally:
                        harness.stop()

    def test_suspected_extra_characters_need_a_confirmed_immediate_successor(self):
        previous, line, following = self.short_dialogue()
        for case in ("no key", "wrong speaker", "competing", "expired", "valid"):
            with self.subTest(case=case):
                rows = (previous, line, following)
                if case == "competing":
                    rows += (replace(line, line_id="other"),)
                controller, harness, _ = self.ordinary(rows, owner=previous)
                controller.dialogue_matcher.select_line_id(previous.line_id)
                reader = harness.reader
                if case != "no key":
                    reader.advance.last_dispatched_generation = reader.active_generation
                    reader.advance.confirmation.pending = PendingAdvance(
                        reader.active_generation
                    )
                    reader._set_generation(reader.active_generation + 1)
                if case == "expired":
                    reader._set_generation(reader.active_generation + 1)
                speaker = previous if case == "wrong speaker" else line
                frame = self.dialogue_frame(speaker, line.text + " | a qo")
                with patch(
                    "vntts.reading.story_matching.recognize_native_dialogue"
                ) as native:
                    resolve = controller.recognition.resolve_result
                    for observed in (
                        (line.text, 19),
                        ("Narciss", 98),
                        (following.text, 98),
                    ):
                        native.return_value = observed
                        self.assertIsNone(
                            resolve(frame.recognized_result, frame=frame).line
                        )
                    native.return_value = line.text, 96
                    actual = resolve(frame.recognized_result, frame=frame)
                    if case == "valid":
                        self.assertEqual(actual.line, line)
                    else:
                        self.assertIsNone(actual.line)
                        native.assert_not_called()

    def test_native_recheck_confirms_only_the_fully_seen_current_line(self):
        controller, reader, line, successor, raw, frame = self.noisy_current_dialogue()
        resolve = controller.recognition.resolve_result
        with patch("vntts.reading.story_matching.recognize_native_dialogue") as native:
            self.assertIsNone(resolve(raw, frame=frame).line)
            reader.frames.fully_observed = RecognizedDialog(
                line.speaker, line.text, line.line_id
            )
            for text in (line.text, line.text.rsplit(" ", 2)[0], "A different scene."):
                resolve(replace(raw, text=text), frame=frame)
            resolve(replace(raw, character="Other", speaker_confidence=95), frame=frame)
            native.assert_not_called()
            for candidate in (
                (line.text, 12),
                (line.text.rsplit(" ", 2)[0], 95),
                (successor.text, 98),
            ):
                native.return_value = candidate
                self.assertIsNone(resolve(raw, frame=frame).line)
            native.reset_mock()
            observed = line.text.replace("tide", "tlde")
            native.return_value = observed, 92
            actual = controller.recognition.recognize_frame(frame)
            native.assert_called_once()
            self.assertEqual(native.call_args.args[0].size, (300, 60))
            self.assertIsInstance(actual, RecognizedDialog)
            self.assertEqual((actual.line_id, actual.text), (line.line_id, line.text))
            self.assertEqual(actual.observed_text, observed)
            self.assertFalse(actual.exact_match)
            reader.advance.last_dispatched_generation = reader.active_generation
            self.assertIsNone(resolve(raw, frame=frame).line)
            native.assert_called_once()

    def test_native_recheck_cannot_restore_a_previous_story_position(self):
        controller, reader, line, successor, raw, frame = self.noisy_current_dialogue()
        reader.frames.fully_observed = RecognizedDialog(
            line.speaker, line.text, line.line_id
        )
        matcher = controller.dialogue_matcher

        def move_during_ocr(image, language, *, cancelled):
            self.assertFalse(cancelled())
            matcher.select_line_id(successor.line_id)
            self.assertTrue(cancelled())
            return line.text, 99

        with patch(
            "vntts.reading.story_matching.recognize_native_dialogue", move_during_ocr
        ):
            result = controller.recognition.resolve_result(raw, frame=frame)
        self.assertEqual(result.match_result, "stale-observation")
        self.assertIsNone(result.line)
        self.assertEqual(matcher.current_match.sequence, successor.sequence)

    def test_stop_during_band_extraction_prevents_a_late_worker_request(self):
        controller, reader, line, _, _, frame = self.noisy_current_dialogue()
        reader.frames.fully_observed = RecognizedDialog(
            line.speaker, line.text, line.line_id
        )
        frame = replace(frame, recognized_result=authority.observed("4 |", "y", 28))
        service = ocr_worker.PersistentOCR("prepared-model")
        self.addCleanup(service.close)
        controller.audio_routing.request_original = Mock()

        def stop_during_crop(image):
            controller.navigation.stop_session()
            service.cancel_pending()
            return image

        with (
            patch.object(ocr_worker, "_shared_service", return_value=service),
            patch(
                "vntts.ocr.sparse.isolate_dialogue_band", side_effect=stop_during_crop
            ) as crop,
            patch.object(
                service, "_run_sparse", return_value=(line.text, 99)
            ) as inference,
            self.assertRaises(OCRPreviewCancelled),
        ):
            controller.recognition.recognize_frame(frame)
        crop.assert_called_once()
        inference.assert_not_called()
        controller.diagnostics.publish.assert_not_called()
        controller.audio_routing.request_original.assert_not_called()

    def test_replaced_frame_cancels_native_retry_before_inference(self):
        controller, reader, line, _, raw, frame = self.noisy_current_dialogue()
        reader.frames.fully_observed = RecognizedDialog(
            line.speaker, line.text, line.line_id
        )
        service = ocr_worker.PersistentOCR()
        self.addCleanup(service.close)

        def change_route(*, cancelled):
            self.assertFalse(cancelled())
            reader.frames.epoch += 1
            return service

        with (
            patch.object(
                ocr_worker, "_shared_service", side_effect=change_route
            ) as shared,
            patch.object(service, "_recognize_combined") as inference,
        ):
            resolution = controller.recognition.resolve_result(raw, frame=frame)
        shared.assert_called_once()
        inference.assert_not_called()
        self.assertEqual(resolution.match_result, "stale-observation")
        self.assertIsNone(resolution.line)

    def test_reliable_name_cannot_confirm_another_speakers_current_text(self):
        previous = authority.story_line("Yes.", "Hedone", "previous")
        line = authority.story_line("Yes.", "Elma")
        controller, _, _ = self.ordinary((previous, line), owner=previous)
        actual = self.recognize(controller, self.raw(line))
        self.assertEqual(
            (actual.character, actual.line_id), (line.speaker, line.line_id)
        )
        for prepared, speaker in (
            ((previous,), line.speaker),
            ((previous, line), "Other"),
        ):
            with self.subTest(prepared=prepared, speaker=speaker):
                controller, _, library = self.ordinary(
                    (previous, line), owner=previous, prepared=prepared
                )
                raw = replace(self.raw(line), character=speaker)
                resolution = controller.recognition.resolve_result(raw)
                self.assertIs(resolution.ocr_result, raw)
                self.assertFalse(raw.source_text_confirmed)
                self.assertIsNone(resolution.line)
                self.assertNotEqual(resolution.match_result, "expected-text-only")
                with self.assertRaises(OCRUncertainError):
                    self.recognize(controller, raw)
                library.find_with_preflight.assert_not_called()

    def test_chapter_ambiguity_is_not_hidden_by_prepared_membership(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        for competitor in (
            replace(line, line_id="duplicate"),
            authority.story_line(line.text + " More words.", "Elma", "continuation"),
        ):
            with self.subTest(competitor=competitor):
                controller, _, library = self.ordinary(
                    (previous, line, competitor), owner=previous, prepared=(line,)
                )
                raw = self.raw(line)
                self.assertIs(
                    controller.recognition.resolve_result(raw).ocr_result, raw
                )
                library.find_with_preflight.assert_not_called()

    def test_owner_chapter_overrides_guessed_match_but_never_allows_cross_chapter(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        foreign = replace(line, line_id="foreign", chapter="another-chapter")
        controller, _, _ = self.ordinary((previous, line, foreign), owner=previous)
        controller.dialogue_matcher.select_line_id(foreign.line_id)
        actual = self.recognize(controller, self.raw(line))
        self.assertEqual(actual.line_id, line.line_id)
        controller, _, _ = self.ordinary((previous, foreign), owner=previous)
        controller.dialogue_matcher.select_line_id(foreign.line_id)
        raw = self.raw(foreign)
        self.assertIs(controller.recognition.resolve_result(raw).ocr_result, raw)

    def test_new_line_requires_current_owner_matching_unchanged_source(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        for state in (
            "no-owner",
            "old-run",
            "old-generation",
            "cancelled",
            "paused",
            "stopped",
            "changed-source-text",
            "changed-source-speaker",
            "missing-source",
        ):
            with self.subTest(state=state):
                controller, harness, library = self.ordinary(
                    (previous, line), owner=None if state == "no-owner" else previous
                )
                reader = harness.reader
                if state == "no-owner":
                    controller.dialogue_matcher.select_line_id(line.line_id)
                elif state == "old-run":
                    reader.run_id = "different-run"
                elif state == "old-generation":
                    reader._set_generation(reader.active_generation + 1)
                elif state == "cancelled":
                    reader.speech.cancelled.add(
                        reader.current_canonical_chunk().attempt
                    )
                elif state == "paused":
                    reader.toggle_pause()
                elif state == "stopped":
                    reader.stop_event.set()
                elif state.startswith("changed-source"):
                    replacement = (
                        replace(previous, text="Changed canonical text.")
                        if state == "changed-source-text"
                        else replace(previous, speaker="Another speaker")
                    )
                    controller.dialogue_matcher = DialogueMatcher((replacement, line))
                    controller.speech_backend.line_resolver = (
                        controller.dialogue_matcher
                    )
                elif state == "missing-source":
                    controller.dialogue_matcher = DialogueMatcher((line,))
                    controller.speech_backend.line_resolver = (
                        controller.dialogue_matcher
                    )
                raw = self.raw(line)
                self.assertIs(
                    controller.recognition.resolve_result(raw).ocr_result, raw
                )
                library.find_with_preflight.assert_not_called()

    def test_new_line_requires_automatic_reading_and_prepared_backend_membership(self):
        previous = authority.story_line(
            "The previous complete line.", line_id="previous"
        )
        line = authority.story_line("Eurus ... Eurus ...", "Elma")
        for state in (
            "disabled",
            "unprepared",
            "missing-hash",
            "stale-hash",
            "no-backend",
            "live-only",
            "no-library",
            "altered-speed",
        ):
            with self.subTest(state=state):
                candidate = (
                    replace(line, text_sha256=None) if state == "missing-hash" else line
                )
                controller, _, library = self.ordinary(
                    (previous, candidate),
                    owner=previous,
                    prepared=() if state == "unprepared" else (line,),
                )
                if state == "disabled":
                    controller.prepared_audio.active = False
                elif state == "stale-hash":
                    library.has_entry.side_effect = lambda line_id, digest: (
                        (line_id, digest) == (line.line_id, "old-digest")
                    )
                elif state == "no-backend":
                    controller.speech_backend = None
                elif state == "live-only":
                    controller.speech_backend = Mock()
                elif state == "no-library":
                    controller.speech_backend.library = None
                elif state == "altered-speed":
                    controller.speech_backend.speed = 1.2
                raw = self.raw(line)
                self.assertIs(
                    controller.recognition.resolve_result(raw).ocr_result, raw
                )
                library.find_with_preflight.assert_not_called()

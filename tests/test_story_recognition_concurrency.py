import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from vntts_artifacts.generated_audio import text_sha256

from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.controller import AppController, create_dialog_read_scheduler
from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr import worker as ocr_worker
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.cursor import (
    LiveSequenceChapter,
    LiveSequenceEvent,
    LiveSequencePlan,
    StoryCursor,
)
from vntts.reading.snapshot import read_scope_snapshot
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


class StoryRecognitionConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.previous = self.line(
            "reverse1999:100630:11",
            "Narrator",
            "Gun shot. Isolde, Kakania. Why are they here?",
            sequence=11,
        )
        self.target = replace(
            self.line(
                "reverse1999:100630:13",
                "Heinrich",
                "Ahh! Tosca ...! You're turning your dagger at me?!",
                sequence=13,
            ),
            source_audio_status="available",
            source_audio_id="originalHeinrich13",
            source_audio_duration_seconds=4.0,
            source_audio_completeness="full",
            source_audio_authoritative=True,
        )
        self.foreign = self.line(
            "other:1", "Other", "The other chapter begins here.", chapter="other"
        )

    def line(self, line_id, speaker, text, *, sequence=1, chapter="100630"):
        return ChapterDialogue(
            line_id, chapter, sequence, speaker, text, text_sha256(text)
        )

    def controller(self, *, sequence=False):
        controller = AppController(
            AppSettings(capture_mode="window", live_sequence_mode="off"),
            dialogue_matcher=DialogueMatcher(
                (self.previous, self.target, self.foreign)
            ),
            status_handler=Mock(),
            dialog_handler=Mock(),
        )
        controller.prepared_audio = Mock(active=True, snapshot=None, library=None)
        controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.audio_routing.request_original = Mock()
        controller.voice_warmup.observe = Mock()
        controller._offer_unknown_speaker_mapping = Mock(return_value=False)
        controller.dialogue_matcher.select_line_id(self.previous.line_id)
        if sequence:
            controller.settings = controller.settings.updated(
                live_sequence_mode="audio-manual"
            )
            events = {
                "previous": LiveSequenceEvent(
                    "previous",
                    self.previous.chapter,
                    11,
                    "speech",
                    "automatic",
                    ("target",),
                    self.previous.line_id,
                ),
                "target": LiveSequenceEvent(
                    "target",
                    self.target.chapter,
                    13,
                    "speech",
                    "terminal",
                    (),
                    self.target.line_id,
                ),
            }
            controller.navigation.plan = LiveSequencePlan(
                path=Path("plan.json"),
                game_id="synthetic",
                producer_name="fixture",
                producer_version="1",
                story_index_path=Path("story-index.jsonl"),
                story_index_sha256="0" * 64,
                source_extract_sha256="0" * 64,
                chapters=(LiveSequenceChapter("100630", ("previous",), tuple(events)),),
                events=events,
                event_id_by_line_id={
                    event.line_id: event.event_id for event in events.values()
                },
            )
            controller.navigation.cursor = StoryCursor(controller.navigation.plan)
            controller.navigation.cursor.anchor_event("previous")
        return controller

    def raw(self, text=None):
        return OCRResult(
            self.target.speaker,
            self.target.text if text is None else text,
            95,
            "fixture",
            1,
            speaker_confidence=95,
            dialogue_confidence=95,
        )

    @contextmanager
    def held_matching(self, method, operation):
        entered, release, finished = Event(), Event(), Event()
        result, errors = [], []
        original = getattr(DialogueMatcher, method)

        def match(matcher, *args, **kwargs):
            entered.set()
            release.wait()
            return original(matcher, *args, **kwargs)

        def run():
            try:
                result.append(operation())
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()

        with patch.object(DialogueMatcher, method, match):
            worker = Thread(target=run, daemon=True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2), "Matching did not reach the gate")
                self.assertFalse(finished.is_set())
                yield result
            finally:
                release.set()
                worker.join(2)
        self.assertFalse(worker.is_alive(), "Matching did not finish after release")
        if errors:
            raise errors[0]

    def promptly(self, operation):
        finished, errors = Event(), []

        def run():
            try:
                operation()
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()

        worker = Thread(target=run, daemon=True)
        worker.start()
        self.assertTrue(
            finished.wait(2), "UI control waited for the held matching calculation"
        )
        worker.join(2)
        if errors:
            raise errors[0]

    def test_heinrich_prefix_stays_in_known_chapter_until_complete_original(self):
        controller = self.controller()
        controller.live_reader.frames.fully_observed = RecognizedDialog(
            self.previous.speaker,
            self.previous.text,
            self.previous.line_id,
            exact_match=True,
        )
        self.assertEqual(
            controller.recognition.fully_observed_line_id(), self.previous.line_id
        )
        matcher = controller.dialogue_matcher
        scopes = []
        original = DialogueMatcher.resolve_complete_among

        def resolve(owner, speaker, text, line_ids, **kwargs):
            line_ids = tuple(line_ids)
            scopes.append(line_ids)
            return original(owner, speaker, text, line_ids, **kwargs)

        with patch.object(DialogueMatcher, "resolve_complete_among", resolve):
            for text in ("Ahh! To", "Ahh! Tosca", "Ahh! Tosca ...! You're turning"):
                with self.subTest(text=text):
                    raw = self.raw(text)
                    resolution = controller.recognition.resolve_result(raw)
                    self.assertIs(resolution.ocr_result, raw)
                    self.assertEqual(resolution.match_result, "expected-incomplete")
                    self.assertIsNone(resolution.line)
                    self.assertEqual(matcher.current_match.sequence, 11)
            resolution = controller.recognition.resolve_result(self.raw())

        self.assertTrue(scopes)
        self.assertTrue(all(self.foreign.line_id not in scope for scope in scopes))
        self.assertIs(resolution.line, self.target)
        self.assertTrue(resolution.line.has_full_source_audio)
        self.assertEqual(matcher.current_match.sequence, self.target.sequence)
        controller.audio_routing.request_original.assert_called_once_with(self.target)

    def test_genuine_chapter_miss_still_discovers_another_chapter(self):
        controller = self.controller()
        resolution = controller.recognition.resolve_result(
            OCRResult("Other", self.foreign.text, 95, "fixture", 1),
        )
        self.assertIs(resolution.line, self.foreign)
        self.assertEqual(controller.dialogue_matcher.current_match.chapter, "other")

    def test_status_and_stop_finish_while_ordinary_or_sequence_matching_is_held(self):
        for path in ("ordinary", "sequence"):
            with self.subTest(path=path):
                controller = self.controller(sequence=path == "sequence")
                if path == "ordinary":
                    method = "resolve_complete_among"

                    def operation():
                        return controller.recognition.resolve_result(self.raw())
                else:
                    method = "resolve_observation_among"

                    def operation():
                        return controller.dialogues.observe(
                            self.target.speaker, self.target.text
                        )

                with self.held_matching(method, operation) as results:
                    before = controller.dialogue_matcher.current_match
                    self.promptly(controller.get_live_sequence_status)
                    self.promptly(controller.stop_live)
                    self.assertEqual(controller.dialogue_matcher.current_match, before)
                self.assertEqual(controller.dialogue_matcher.current_match, before)
                controller.audio_routing.request_original.assert_not_called()
                if path == "ordinary":
                    self.assertEqual(results[0].match_result, "stale-observation")
                    self.assertIsNone(results[0].line)
                else:
                    self.assertFalse(results[0])
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "previous"
                    )

    def test_changed_reading_owner_rejects_late_ocr_without_context_or_diagnostics(
        self,
    ):
        for change in ("restart", "matcher", "settings", "chapter", "resync"):
            with self.subTest(change=change):
                controller = self.controller(sequence=change == "resync")
                owner = controller.dialogue_matcher
                owner.last_resolution_diagnostics = {"owner": "before"}
                with self.held_matching(
                    "resolve_complete_among",
                    lambda: controller.recognition.resolve_result(self.raw()),
                ) as results:

                    def change_owner():
                        with controller.navigation.lock:
                            if change == "restart":
                                controller.live_reader.run_id = "restarted-reading"
                                controller.live_reader.workers.stop_event = Event()
                            elif change == "matcher":
                                controller.dialogue_matcher = DialogueMatcher(
                                    (self.foreign,)
                                )
                            elif change == "settings":
                                controller.settings = controller.settings.updated(
                                    ocr_language="ru"
                                )
                            elif change == "chapter":
                                owner.select_line_id(self.foreign.line_id)
                            else:
                                self.assertTrue(
                                    controller.live_sequence_picker().select("previous")
                                )

                    self.promptly(change_owner)
                    selected = controller.dialogue_matcher.current_match
                    occurrence = (
                        controller.navigation.cursor.occurrence_id
                        if controller.navigation.cursor is not None
                        else None
                    )
                    self.assertEqual(
                        owner.last_resolution_diagnostics, {"owner": "before"}
                    )
                self.assertEqual(results[0].match_result, "stale-observation")
                self.assertIsNone(results[0].line)
                self.assertEqual(controller.dialogue_matcher.current_match, selected)
                self.assertEqual(owner.last_resolution_diagnostics, {"owner": "before"})
                if occurrence is not None:
                    self.assertEqual(
                        controller.navigation.cursor.occurrence_id, occurrence
                    )
                controller.audio_routing.request_original.assert_not_called()

    def test_sequence_resync_rejects_late_observation_of_the_next_event(self):
        controller = self.controller(sequence=True)
        with self.held_matching(
            "resolve_observation_among",
            lambda: controller.dialogues.observe(self.target.speaker, self.target.text),
        ) as results:
            self.promptly(
                lambda: self.assertTrue(
                    controller.live_sequence_picker().select("previous")
                )
            )
            occurrence = controller.navigation.cursor.occurrence_id
        self.assertFalse(results[0])
        self.assertEqual(controller.navigation.cursor.current_event_id, "previous")
        self.assertEqual(controller.navigation.cursor.occurrence_id, occurrence)
        self.assertEqual(controller.dialogue_matcher.current_match.sequence, 11)

    def test_stop_or_resync_during_name_resolution_cannot_restart_sequence_matching(
        self,
    ):
        for change in ("stop", "resync"):
            with self.subTest(change=change):
                controller = self.controller(sequence=True)
                before = controller.dialogue_matcher.current_match
                with self.held_matching(
                    "resolve_unique_prefix_by_text",
                    lambda: controller.dialogues.observe(
                        self.target.speaker, self.target.text
                    ),
                ) as results:
                    if change == "stop":
                        self.promptly(controller.stop_live)
                    else:
                        self.promptly(
                            lambda: self.assertTrue(
                                controller.live_sequence_picker().select("previous")
                            )
                        )
                    occurrence = controller.navigation.cursor.occurrence_id
                    self.assertEqual(controller.dialogue_matcher.current_match, before)
                self.assertFalse(results[0])
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "previous"
                )
                self.assertEqual(controller.navigation.cursor.occurrence_id, occurrence)
                self.assertEqual(controller.dialogue_matcher.current_match, before)
                controller.audio_routing.request_original.assert_not_called()

    def test_stale_frame_resolution_cannot_start_fresh_name_resolution(self):
        for change in ("stop", "resync", "corrections"):
            with self.subTest(change=change):
                controller = self.controller(sequence=change == "resync")
                controller.voice_router = SimpleNamespace(
                    registry=CharacterVoiceRegistry()
                )
                controller.diagnostics.publish = Mock()
                controller._resolve_voice_label = Mock(return_value="Fixture voice")
                controller.uncertain_frame_recorder = None
                before = controller.dialogue_matcher.current_match
                frame = CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)

                def recognize():
                    with self.assertRaises(OCRPreviewCancelled):
                        controller.recognition.recognize_frame(frame)

                with patch(
                    "vntts.dialog_capture.recognize_dialog_image_result",
                    return_value=self.raw(),
                ):
                    with self.held_matching("resolve_complete_among", recognize):
                        if change == "stop":
                            self.promptly(controller.stop_live)
                        elif change == "corrections":
                            with controller.navigation.lock:
                                controller.correction_dictionary = (
                                    OCRCorrectionDictionary()
                                )
                        else:
                            self.promptly(
                                lambda: self.assertTrue(
                                    controller.live_sequence_picker().select("previous")
                                )
                            )
                        occurrence = (
                            controller.navigation.cursor.occurrence_id
                            if controller.navigation.cursor is not None
                            else None
                        )
                        self.assertEqual(
                            controller.dialogue_matcher.current_match, before
                        )
                controller.diagnostics.publish.assert_not_called()
                self.assertEqual(controller.dialogue_matcher.current_match, before)
                if occurrence is not None:
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "previous"
                    )
                    self.assertEqual(
                        controller.navigation.cursor.occurrence_id, occurrence
                    )
                controller.audio_routing.request_original.assert_not_called()

    def test_prepared_audio_refresh_cannot_rebind_an_old_live_frame(self):
        for change in ("stop", "resync", "chapter"):
            with self.subTest(change=change):
                controller = self.controller(sequence=change == "resync")
                controller.voice_router = SimpleNamespace(
                    registry=CharacterVoiceRegistry()
                )
                controller.diagnostics.publish = Mock()
                controller._resolve_voice_label = Mock(return_value="Fixture voice")
                matcher = controller.dialogue_matcher
                before = matcher.current_match
                matcher.last_resolution_diagnostics = {"owner": "before"}
                if change == "stop":
                    controller.live_reader.workers.ocr_future = Future()

                def invalidate_during_refresh(**_kwargs):
                    if change == "stop":
                        self.promptly(lambda: self.assertTrue(controller.stop_live()))
                    elif change == "chapter":
                        with controller.navigation.lock:
                            matcher.select_line_id(self.foreign.line_id)
                    else:
                        self.promptly(
                            lambda: self.assertTrue(
                                controller.live_sequence_picker().select("previous")
                            )
                        )

                frame = CapturedDialogFrame(
                    Image.new("RGB", (300, 100)), 0, recognized_result=self.raw()
                )
                with patch.object(
                    controller.prepared_audio,
                    "refresh",
                    side_effect=invalidate_during_refresh,
                ):
                    with self.assertRaises(OCRPreviewCancelled):
                        controller.recognition.recognize_frame(frame)

                if change == "chapter":
                    self.assertEqual(
                        matcher.current_match.chapter, self.foreign.chapter
                    )
                else:
                    self.assertEqual(matcher.current_match, before)
                self.assertEqual(
                    matcher.last_resolution_diagnostics, {"owner": "before"}
                )
                controller.diagnostics.publish.assert_not_called()
                controller.audio_routing.request_original.assert_not_called()

    def test_cancelled_one_time_read_cannot_commit_a_match_or_publish_diagnostics(self):
        controller = self.controller()
        controller.live_reader.stop_event.set()
        executor, publish, errors, deliver, recorder = (
            Mock(),
            Mock(),
            Mock(),
            Mock(),
            Mock(),
        )
        schedule = create_dialog_read_scheduler(
            executor,
            Mock(),
            ".",
            live_reader=controller.live_reader,
            diagnostic_handler=publish,
            uncertain_frame_recorder=recorder,
            error_handler=errors,
            observation_handler=deliver,
            result_resolver=controller.recognition.resolve_text,
        )
        self.assertTrue(schedule())
        read, *args = executor.submit.call_args.args
        before = controller.dialogue_matcher.current_match
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ),
            patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                return_value=self.raw(),
            ),
            self.held_matching(
                "resolve_complete_among",
                lambda: read(*args, **executor.submit.call_args.kwargs),
            ),
        ):
            self.promptly(schedule.request_cancel)
            self.assertTrue(
                controller.prepared_audio.refresh.call_args.kwargs["cancelled"]()
            )
        self.assertEqual(controller.dialogue_matcher.current_match, before)
        controller.audio_routing.request_original.assert_not_called()
        publish.assert_not_called()
        errors.assert_not_called()
        deliver.assert_not_called()
        self.assertFalse(recorder.mock_calls)

    def test_cancelled_preview_cannot_commit_a_match_or_start_speech(self):
        controller = self.controller()
        cancel = Event()
        before = controller.dialogue_matcher.current_match

        def preview():
            with self.assertRaises(OCRPreviewCancelled):
                controller.test_current_dialog(prepare_live=Mock(), cancel=cancel)

        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ),
            patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                return_value=self.raw(),
            ),
            patch.object(controller.diagnostics, "publish") as publish,
            patch.object(
                type(controller.diagnostic_tools), "test_dialog_audio"
            ) as speak,
            self.held_matching("resolve_complete_among", preview),
        ):
            self.promptly(cancel.set)
            self.assertTrue(
                controller.prepared_audio.refresh.call_args.kwargs["cancelled"]()
            )
        self.assertEqual(controller.dialogue_matcher.current_match, before)
        controller.audio_routing.request_original.assert_not_called()
        publish.assert_not_called()
        speak.assert_not_called()

    def test_queued_primary_ocr_stops_before_the_busy_worker_is_available(self):
        controller = self.controller(sequence=True)
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        frame = CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
        service = ocr_worker.PersistentOCR()
        queued = Event()
        lock = service._lock

        def acquire(**kwargs):
            queued.set()
            return lock.acquire(**kwargs)

        with (
            patch.object(ocr_worker, "_shared_service", return_value=service),
            patch.object(ocr_worker, "recognize_pipeline") as pipeline,
            patch.object(service, "_lock", Mock(wraps=lock, acquire=acquire)),
            ThreadPoolExecutor(max_workers=1) as pool,
            lock,
        ):
            pending = pool.submit(controller.recognition.recognize_frame, frame)
            self.assertTrue(queued.wait(2))
            self.assertTrue(controller.live_sequence_picker().select("previous"))
            with self.assertRaises(OCRPreviewCancelled):
                pending.result(timeout=2)
        pipeline.assert_not_called()
        controller.audio_routing.request_original.assert_not_called()

    def test_active_primary_ocr_polls_without_navigation_and_next_frame_can_match(self):
        controller = self.controller()
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.diagnostics.publish = Mock()
        controller.uncertain_frame_recorder = Mock()
        controller._resolve_voice_label = Mock(return_value="Fixture voice")
        service = ocr_worker.PersistentOCR()

        def recognize(*args, cancelled, **kwargs):
            with controller.navigation.lock:
                self.promptly(lambda: self.assertFalse(cancelled()))
                controller.live_reader.invalidate_observation()
                self.promptly(lambda: self.assertTrue(cancelled()))
            return self.raw()

        with (
            patch.object(ocr_worker, "_shared_service", return_value=service),
            patch.object(
                ocr_worker, "recognize_pipeline", side_effect=recognize
            ) as pipeline,
        ):
            with (
                patch.object(controller.recognition, "resolve_result") as resolve,
                self.assertRaises(OCRPreviewCancelled),
            ):
                controller.recognition.recognize_frame(
                    CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
                )
            resolve.assert_not_called()
            controller.diagnostics.publish.assert_not_called()
            controller.audio_routing.request_original.assert_not_called()
            self.assertFalse(controller.uncertain_frame_recorder.mock_calls)

            pipeline.side_effect = None
            pipeline.return_value = self.raw()
            recognized = controller.recognition.recognize_frame(
                CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
            )
        self.assertEqual(recognized.line_id, self.target.line_id)
        controller.diagnostics.publish.assert_called_once()
        controller.audio_routing.request_original.assert_called_once_with(self.target)

    def test_current_live_frame_can_match_against_refreshed_story_index(self):
        controller = self.controller()
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.diagnostics.publish = Mock()
        controller._resolve_voice_label = Mock(return_value="Fixture voice")
        old_matcher = DialogueMatcher((self.previous,))
        old_matcher.select_line_id(self.previous.line_id)
        controller.dialogue_matcher = old_matcher
        refreshed_matcher = DialogueMatcher((self.previous, self.target))
        refreshed_matcher.select_line_id(self.previous.line_id)

        def refresh(**_kwargs):
            with controller.navigation.lock:
                controller.dialogue_matcher = refreshed_matcher

        frame = CapturedDialogFrame(
            Image.new("RGB", (300, 100)), 0, recognized_result=self.raw()
        )
        with patch.object(controller.prepared_audio, "refresh", side_effect=refresh):
            recognized = controller.recognition.recognize_frame(frame)

        self.assertIsInstance(recognized, RecognizedDialog)
        self.assertEqual(recognized.line_id, self.target.line_id)
        self.assertEqual(old_matcher.current_match.sequence, self.previous.sequence)
        self.assertEqual(refreshed_matcher.current_match.sequence, self.target.sequence)
        controller.audio_routing.request_original.assert_called_once_with(self.target)

    def test_scope_bootstrap_matching_releases_status_and_stop_lock(self):
        controller = self.controller()
        controller.voice_router = Mock()
        controller.capture_target = Mock(
            last_window=SimpleNamespace(handle=42, process_id=7)
        )
        controller.capture_target.is_focused.return_value = True
        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=(self.target.speaker, self.target.text),
        ):
            with self.held_matching(
                "resolve_observation_among", controller.identify_live_scope
            ) as results:
                self.promptly(controller.get_live_sequence_status)
                self.promptly(controller.stop_live)
        self.assertFalse(results[0])
        self.assertEqual(controller.dialogue_matcher.current_match.sequence, 11)
        controller.dialog_handler.assert_not_called()

    def test_scope_ocr_keeps_automatic_selection_private_until_acceptance(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel):
                controller = self.controller()
                controller.voice_router = Mock()
                controller.capture_target = Mock(
                    last_window=SimpleNamespace(handle=42, process_id=7)
                )
                controller.capture_target.is_focused.return_value = True
                controller.uncertain_frame_recorder = None
                matcher = controller.dialogue_matcher
                matcher.last_resolution_diagnostics = {"owner": "before"}
                before = matcher.current_match
                cancellation = Event()

                def analyze(*_args, result_resolver, **_kwargs):
                    return Mock(), None, result_resolver(self.raw())

                with patch(
                    "vntts.dialog_capture.analyze_dialog_snapshot",
                    side_effect=analyze,
                ):
                    prepared = controller.prepare_live_scope(cancellation=cancellation)

                self.assertIsNotNone(prepared)
                self.assertEqual(matcher.current_match, before)
                self.assertEqual(
                    matcher.last_resolution_diagnostics, {"owner": "before"}
                )
                controller.audio_routing.request_original.assert_not_called()
                controller.dialog_handler.assert_not_called()
                if cancel:
                    cancellation.set()
                    self.assertFalse(prepared.accept())
                    self.assertEqual(matcher.current_match, before)
                    self.assertEqual(
                        matcher.last_resolution_diagnostics, {"owner": "before"}
                    )
                    controller.dialog_handler.assert_not_called()
                else:
                    self.assertTrue(prepared.accept())
                    self.assertEqual(
                        matcher.current_match.sequence, self.target.sequence
                    )
                    self.assertNotEqual(
                        matcher.last_resolution_diagnostics, {"owner": "before"}
                    )
                    for key, value in matcher.last_resolution_diagnostics.items():
                        self.assertEqual(
                            controller.live_scope_identification_diagnostics[key], value
                        )
                    controller.dialog_handler.assert_called_once_with(
                        self.target.speaker, self.target.text
                    )

    def test_fresh_scope_bootstrap_can_match_after_reader_was_stopped(self):
        controller = self.controller()
        controller.live_reader.stop_event.set()
        controller.voice_router = Mock()
        controller.capture_target = Mock(
            last_window=SimpleNamespace(handle=42, process_id=7)
        )
        controller.capture_target.is_focused.return_value = True
        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=(self.target.speaker, self.target.text),
        ):
            self.assertTrue(controller.identify_live_scope())
        controller.dialog_handler.assert_called_once_with(
            self.target.speaker, self.target.text
        )
        self.assertEqual(controller.dialogue_matcher.current_match.sequence, 13)

    def test_scope_bootstrap_cannot_rebind_stale_ocr_after_stop_or_resync(self):
        for change in ("stop", "resync"):
            with self.subTest(change=change):
                controller = self.controller(sequence=True)
                controller.voice_router = Mock()
                controller.capture_target = Mock(
                    last_window=SimpleNamespace(handle=42, process_id=7)
                )
                controller.capture_target.is_focused.return_value = True
                controller.uncertain_frame_recorder = None
                matcher = controller.dialogue_matcher
                matcher.last_resolution_diagnostics = {"owner": "before"}
                before = matcher.current_match

                def analyze(*_args, result_resolver, **_kwargs):
                    return Mock(), None, result_resolver(self.raw())

                with (
                    patch(
                        "vntts.reading.live_scope.read_scope_snapshot",
                        side_effect=read_scope_snapshot,
                    ),
                    patch(
                        "vntts.dialog_capture.analyze_dialog_snapshot",
                        side_effect=analyze,
                    ),
                ):
                    with self.held_matching(
                        "resolve_complete_among", controller.identify_live_scope
                    ) as results:
                        if change == "stop":
                            self.promptly(controller.stop_live)
                        else:
                            self.promptly(
                                lambda: self.assertTrue(
                                    controller.live_sequence_picker().select("previous")
                                )
                            )
                        controller.dialog_handler.reset_mock()
                        occurrence = controller.navigation.cursor.occurrence_id
                        self.assertEqual(matcher.current_match, before)
                self.assertFalse(results[0])
                self.assertEqual(matcher.current_match, before)
                self.assertEqual(
                    matcher.last_resolution_diagnostics, {"owner": "before"}
                )
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "previous"
                )
                self.assertEqual(controller.navigation.cursor.occurrence_id, occurrence)
                controller.dialog_handler.assert_not_called()
                controller.audio_routing.request_original.assert_not_called()

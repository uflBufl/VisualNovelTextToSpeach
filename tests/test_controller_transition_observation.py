import unittest
from dataclasses import replace
from gc import collect
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch
from weakref import ref

import numpy as np
from PIL import Image
from vntts_artifacts.audio import PCM16_MONO_WAV_FORMAT, write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    text_sha256,
    write_generated_audio_manifest,
)

from tests.audio.output_fixtures import FakeAudioOutput
from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.generated_audio import GeneratedAudioLibrary, PreparedGeneratedAudio
from vntts.ocr.result import OCRResult
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    AudioRouteTrace,
    GeneratedAudioRoute,
    PendingGeneratedAudioRoute,
    SourceAudioRoute,
)
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.live_ocr.dialogue import LiveDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.sequence.cursor import (
    LiveSequenceChapter,
    LiveSequenceEvent,
    LiveSequencePlan,
    StoryCursorState,
)
from vntts.reading.story_matching import (
    confirm_prepared_line,
    resolve_complete_exact_line,
)
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


class ControllerTransitionObservationTest(unittest.TestCase):
    def controller(self, texts=None):
        texts = texts or (
            "The train arrives before sunrise.",
            "Birds gather around the fountain.",
            "Our supplies are hidden in the cellar.",
            "Nobody has opened this gate for years.",
            "A stranger finally answers the telephone.",
        )
        lines = tuple(
            ChapterDialogue(
                f"line-{index}", "chapter", index, "Ada", text, text_sha256(text)
            )
            for index, text in enumerate(texts, 1)
        )
        events = {
            f"event-{index}": LiveSequenceEvent(
                f"event-{index}",
                "chapter",
                index,
                "speech",
                "automatic" if index < len(lines) else "terminal",
                (f"event-{index + 1}",) if index < len(lines) else (),
                line.line_id,
            )
            for index, line in enumerate(lines, 1)
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "synthetic",
            "test",
            "en",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("chapter", ("event-1",), tuple(events)),),
            events,
            {line.line_id: f"event-{index}" for index, line in enumerate(lines, 1)},
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            dialogue_matcher=DialogueMatcher(lines),
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.voice_warmup.observe = Mock()
        controller._offer_unknown_speaker_mapping = Mock(return_value=False)
        return controller, lines

    def accept(self, controller, line, generation=1):
        self.assertEqual(
            controller.dialogues.observe(line.speaker, line.text),
            (line.speaker, line.text),
        )
        chunk = controller.navigation.playback.accept_chunk(
            SpeechChunk(generation, line.speaker, line.text, line_id=line.line_id)
        )
        self.assertIsNotNone(chunk)
        return chunk

    def test_visible_later_line_reanchors_while_older_accepted_audio_plays(self):
        controller, lines = self.controller()
        first = self.accept(controller, lines[0])
        first_lease = controller.navigation.playback.begin(first)

        last = self.accept(controller, lines[-1], 2)
        visible = controller.navigation.cursor.snapshot()
        self.assertEqual(visible.current_event_id, "event-5")
        self.assertEqual(visible.reason, "observation-chapter-exact")
        self.assertFalse(
            controller.navigation.playback.finish(
                first_lease,
                PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live"),
            )
        )
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)
        self.assertIsNone(controller.navigation.visits.route(first_lease))
        self.assertTrue(controller.navigation.visits.seen(first_lease.event_id))
        self.assertIsNone(controller.navigation.playback.begin(first))
        self.assertFalse(controller.navigation.cursor.can_auto_advance)
        self.assertIsNotNone(controller.navigation.playback.begin(last))

    def test_canonical_payload_lookup_preserves_the_observed_position(self):
        controller, lines = self.controller()
        self.accept(controller, lines[0])
        visible = controller.navigation.cursor.snapshot()
        for candidate in (
            lines[1],
            replace(lines[1], text=lines[1].text + " Changed."),
            replace(lines[1], text_sha256=None),
        ):
            with self.subTest(candidate=candidate):
                matcher = DialogueMatcher((lines[0], candidate))
                controller.dialogue_matcher = matcher
                matcher.select_line_id(lines[0].line_id)
                previous = matcher.current_match
                line = controller.navigation.canonical_line_locked("event-2")
                self.assertEqual(line, candidate if candidate == lines[1] else None)
                self.assertIs(matcher.current_match, previous)
                self.assertEqual(controller.navigation.cursor.snapshot(), visible)

    def test_queued_accepted_line_can_start_after_visible_cursor_moves(self):
        controller, lines = self.controller()
        queued = self.accept(controller, lines[0])
        self.accept(controller, lines[-1], 2)
        visible = controller.navigation.cursor.snapshot()

        self.assertEqual(
            controller.navigation.playback.begin(queued),
            SequenceEventLease(queued.sequence_event_id, queued.sequence_occurrence_id),
        )
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)

    def test_repeated_occurrence_is_admitted_once_and_pause_resume_keeps_lease(self):
        controller, lines = self.controller()
        chunk = self.accept(controller, lines[0])
        self.assertIsNone(
            controller.navigation.playback.accept_chunk(
                SpeechChunk(2, chunk.character, chunk.text, line_id=chunk.line_id)
            )
        )
        lease = controller.navigation.playback.begin(chunk)
        self.accept(controller, lines[-1], 3)
        visible = controller.navigation.cursor.snapshot()
        reader = self.reader_harness(controller).reader
        reader.active_generation = chunk.generation
        reader.speech._insert_locked(chunk)
        reader.playback.current = chunk
        self.assertTrue(reader.toggle_pause())
        self.assertTrue(controller.navigation.visits.owns_playback(lease))
        self.assertIsNone(controller.navigation.visits.route(lease))
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)
        self.assertFalse(reader.toggle_pause())
        self.assertFalse(
            controller.navigation.playback.finish(
                lease,
                PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live"),
            )
        )
        self.assertIsNone(controller.navigation.visits.route(lease))
        self.assertTrue(controller.navigation.visits.seen(lease.event_id))
        self.assertIsNone(controller.navigation.playback.begin(chunk))
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)

    def test_clear_during_admission_releases_rejected_occurrence_for_explicit_retry(
        self,
    ):
        controller, lines = self.controller()
        line = lines[0]
        controller.dialogues.observe(line.speaker, line.text)
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
            accept_chunk=controller.navigation.playback.accept_chunk,
            reject_chunk=controller.navigation.playback.reject_chunk,
        )
        controller.live_reader = reader

        def clear_during_accept(chunk):
            accepted = controller.navigation.playback.accept_chunk(chunk)
            reader.clear_queue()
            return accepted

        reader.accept_chunk = clear_during_accept
        self.assertIsNone(
            reader.speech.admit(
                SpeechChunk(0, line.speaker, line.text, line_id=line.line_id)
            )
        )
        self.assertFalse(controller.navigation.visits.queued)
        self.assertEqual(reader.speech.accepted, {})

        reader.accept_chunk = controller.navigation.playback.accept_chunk
        self.assertTrue(
            reader.requests.enqueue_line(line.speaker, line.text, line_id=line.line_id)
        )

        # The same sequence occurrence already has an owner.
        self.assertFalse(
            reader.requests.enqueue_line(line.speaker, line.text, line_id=line.line_id)
        )
        self.assertEqual(len(controller.navigation.visits.queued), 1)
        self.assertEqual(len(reader.speech.accepted), 1)
        reader.report_error.assert_not_called()

    def test_stop_before_canonical_playback_allows_read_once_of_the_same_line(self):
        for stage in ("preparing", "prepared"):
            with self.subTest(stage=stage):
                controller, lines = self.controller()
                harness = self.reader_harness(controller)
                reader = harness.reader
                reader.prepare_chunk = Mock(return_value=object())
                controller.prepared_audio = Mock(
                    active=True, snapshot=None, library=None
                )
                line = lines[0]
                controller.schedule_dialog_read = Mock(
                    side_effect=lambda: controller.dialogues.enqueue(
                        line.speaker, line.text
                    )
                )

                def reject(chunk):
                    self.assertFalse(reader.state_lock._is_owned())
                    controller.navigation.playback.reject_chunk(chunk)

                reader.reject_chunk = reject
                self.assertTrue(controller.read_once())
                self.assertEqual(len(reader.speech.accepted), 1)
                if stage == "prepared":
                    harness.speech_executor.run_next()
                    self.assertTrue(harness.playback_executor.jobs)

                reader.request_emergency_stop()
                self.assertTrue(controller.emergency_stop())

                self.assertFalse(controller.navigation.visits.queued)
                self.assertFalse(controller.navigation.visits.active)
                self.assertFalse(reader.runtime_control_snapshot()["queued"])
                self.assertTrue(controller.read_once())
                self.assertEqual(len(reader.speech.accepted), 1)
                self.assertEqual(len(reader.speech.jobs.active), 1)
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "event-1"
                )
                self.assertEqual(harness.errors, [])

    def test_unused_sequence_admission_allows_reading_the_same_occurrence(self):
        for stage in ("skipped", "sealed", "no-audio"):
            with self.subTest(stage=stage):
                controller, lines = self.controller()
                harness = self.reader_harness(controller)
                reader = harness.reader
                line = lines[0]
                controller.dialogues.observe(line.speaker, line.text)
                reader.prepare_chunk = Mock(
                    return_value=None if stage == "no-audio" else object()
                )
                reader.play_prepared = Mock()

                def skip_at_dispatch(event, *_args, **_kwargs):
                    if event == "playback-start":
                        reader.skip_current()

                reader.pipeline.handler = skip_at_dispatch
                reader.requests.enqueue_line(
                    line.speaker, line.text, line_id=line.line_id
                )
                (chunk,) = reader.speech.accepted.values()
                lease = SequenceEventLease(
                    chunk.sequence_event_id, chunk.sequence_occurrence_id
                )
                if stage == "sealed":
                    reader.speech.seal(reader.active_generation)
                else:
                    harness.speech_executor.run_next()
                    if stage == "skipped":
                        harness.playback_executor.run_next()

                reader.play_prepared.assert_not_called()
                self.assertFalse(controller.navigation.visits.queued)
                self.assertFalse(controller.navigation.visits.active)
                reader.requests.enqueue_line(
                    line.speaker, line.text, line_id=line.line_id
                )
                self.assertTrue(controller.navigation.visits.admitted(lease))
                self.assertEqual(harness.errors, [])

    def test_interrupted_sequence_only_reserves_the_occurrence_after_first_pcm(self):
        for first_pcm in (None, 0.0):
            for clear_during_play in (False, True):
                with self.subTest(first_pcm=first_pcm, during_play=clear_during_play):
                    controller, lines, harness = self.sequence_playback_harness()
                    reader = harness.reader
                    line = lines[0]
                    controller.dialogues.observe(line.speaker, line.text)

                    def play(_prepared, *, playback_guard):
                        self.assertTrue(playback_guard())
                        if clear_during_play:
                            reader.clear_queue()
                        return PlaybackOutcome(
                            PlaybackStatus.INTERRUPTED,
                            1.0,
                            first_audio_ms=first_pcm,
                            audio_source="live",
                        )

                    controller.speech_backend.play_prepared = play
                    self.assertTrue(
                        reader.requests.enqueue_line(
                            line.speaker, line.text, line_id=line.line_id
                        )
                    )
                    harness.speech_executor.run_next().result()
                    harness.playback_executor.run_next().result()
                    self.assertFalse(reader.speech.accepted)
                    self.assertFalse(controller.navigation.visits.active)
                    if not clear_during_play:
                        reader.clear_queue()
                    self.assertEqual(
                        reader.requests.enqueue_line(
                            line.speaker, line.text, line_id=line.line_id
                        ),
                        first_pcm is None,
                    )
                    self.assertFalse(harness.errors)

    def test_clear_queue_preserves_playing_terminal_and_newer_sequence_owners(self):
        for owner in ("playing", "terminal", "newer"):
            with self.subTest(owner=owner):
                controller, lines = self.controller()
                reader = self.reader_harness(controller).reader
                reader.playback_pause.set_paused(True)
                line = lines[0]
                controller.dialogues.observe(line.speaker, line.text)
                self.assertTrue(
                    reader.requests.enqueue_line(
                        line.speaker, line.text, line_id=line.line_id
                    )
                )
                chunk = next(iter(reader.speech.accepted.values()))
                lease = SequenceEventLease(
                    chunk.sequence_event_id, chunk.sequence_occurrence_id
                )
                expected = chunk
                if owner == "newer":
                    expected = replace(chunk)
                    controller.navigation.visits.queued[lease.event_id][
                        lease.occurrence_id
                    ] = ref(expected)
                else:
                    issued = controller.navigation.playback.begin(chunk)
                    self.assertEqual(issued, lease)
                    if owner == "terminal":
                        self.assertTrue(
                            controller.navigation.playback.finish(
                                issued,
                                PlaybackOutcome(
                                    PlaybackStatus.COMPLETED,
                                    1.0,
                                    audio_source="generated",
                                ),
                            )
                        )

                self.assertTrue(reader.clear_queue())

                self.assertIs(controller.navigation.visits.chunk(lease), expected)
                if owner == "terminal":
                    self.assertEqual(
                        controller.navigation.visits.route(lease), "generated"
                    )

    def test_chapter_fallback_rejects_prefix_fuzzy_and_ambiguous_text(self):
        for text in (
            "A stranger finally answers",
            "A stranger finally answers the teleph0ne.",
        ):
            with self.subTest(text=text):
                controller, lines = self.controller()
                self.accept(controller, lines[0])
                self.assertFalse(controller.dialogues.observe("Ada", text))
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "event-1"
                )
        controller, lines = self.controller(
            (
                "Starting line.",
                "Same words.",
                "Another line.",
                "More lines.",
                "Same words.",
            )
        )
        self.accept(controller, lines[0])
        line, _match = resolve_complete_exact_line(
            controller.dialogue_matcher.matching_snapshot(),
            "Ada",
            "Same words.",
            tuple(line.line_id for line in lines),
            fully_observed_line_id=None,
        )
        self.assertIsNone(line)

    def test_exact_visible_target_after_manual_choice_reanchors_without_dispatch(self):
        controller, lines = self.controller()
        plan = controller.navigation.plan
        plan.events["event-1"] = replace(
            plan.events["event-1"], kind="choice", control="manual", line_id=None
        )
        controller.navigation.cursor.anchor_event("event-1")
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.MANUAL)

        self.accept(controller, lines[-1])

        self.assertEqual(controller.navigation.cursor.current_event_id, "event-5")
        self.assertFalse(controller.navigation.cursor.can_auto_advance)
        self.assertIsNone(controller.navigation.advance.last_dispatched)

    def test_exact_fallback_does_not_search_another_chapter(self):
        controller, lines = self.controller()
        controller.navigation.plan.events["event-5"] = replace(
            controller.navigation.plan.events["event-5"], chapter="other"
        )
        self.accept(controller, lines[0])

        self.assertFalse(
            controller.dialogues.observe(lines[-1].speaker, lines[-1].text)
        )

        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")

    def test_exact_declared_continuation_reanchors_only_at_manual_or_terminal_boundary(
        self,
    ):
        for control in ("manual", "terminal", "automatic"):
            with self.subTest(control=control):
                controller, lines = self.controller()
                lines = (
                    *lines[:2],
                    replace(
                        lines[2],
                        chapter="continuation",
                        episode_start_chapter="chapter",
                    ),
                    replace(
                        lines[3],
                        chapter="unrelated",
                        text=lines[2].text,
                        text_sha256=text_sha256(lines[2].text),
                    ),
                    replace(lines[4], chapter="unrelated"),
                )
                controller.dialogue_matcher = DialogueMatcher(lines)
                plan = controller.navigation.plan
                for index, line in enumerate(lines, 1):
                    event_id = f"event-{index}"
                    plan.events[event_id] = replace(
                        plan.events[event_id], chapter=line.chapter, successors=()
                    )
                plan.events["event-1"] = replace(
                    plan.events["event-1"],
                    control=control,
                    kind="speech" if control == "automatic" else "silent",
                    line_id=lines[0].line_id if control == "automatic" else None,
                    successors=("event-2",) if control == "automatic" else (),
                )
                controller.navigation.cursor.anchor_event("event-1")
                controller.navigation.advance.input = Mock()
                controller.navigation.playback.schedule_prefetch = Mock()
                nav = controller.navigation
                with nav.lock:
                    candidates = nav.candidates_locked()
                store = controller.dialogue_matcher.store
                with patch.object(
                    store, "line_for_id", wraps=store.line_for_id
                ) as lookup:
                    hit = {lines[1].line_id}
                    expected_ids = candidates.matching_chapter(hit, lambda: False)
                    self.assertIn(lines[1].line_id, expected_ids)
                    self.assertEqual(
                        lines[2].line_id in expected_ids, control != "automatic"
                    )
                    lookup.reset_mock()
                    self.assertEqual(
                        candidates.matching_chapter(hit, lambda: False), expected_ids
                    )
                    lookup.assert_not_called()

                for text in (
                    lines[4].text,
                    "Our supplies are hidden",
                    "Our supplies are hidden in the ce1lar.",
                ):
                    controller.dialogues.observe("Ada", text)
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "event-1"
                    )
                if control == "automatic":
                    self.assertFalse(
                        controller.dialogues.observe(lines[2].speaker, lines[2].text)
                    )
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "event-1"
                    )
                    continue

                self.assertFalse(controller.navigation.advance.dispatch())
                self.assertEqual(
                    controller.dialogues.observe(lines[2].speaker, lines[2].text),
                    (lines[2].speaker, lines[2].text),
                )
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "event-3"
                )
                self.assertEqual(
                    controller.navigation.cursor.reason, "observation-chapter-exact"
                )
                self.assertFalse(controller.navigation.cursor.can_auto_advance)
                self.assertIsNone(controller.navigation.advance.last_dispatched)
                controller.navigation.advance.input.assert_not_called()
                controller.navigation.playback.schedule_prefetch.assert_not_called()

    def test_original_game_audio_wait_expires_when_visible_event_changes(self):
        controller, lines = self.controller()
        chunk = self.accept(controller, lines[0])
        route = SourceAudioRoute(
            Mock(), AudioRouteTrace(None, "game", "exact", None, None, "line-1", "test")
        )
        reader = Mock(active_generation=1)
        reader.playback.is_allowed.return_value = True

        def play(_route, *, playback_guard):
            self.assertTrue(playback_guard())
            self.accept(controller, lines[-1], 2)
            self.assertFalse(playback_guard())
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, 1.0, audio_source="game")

        controller.speech_backend = SimpleNamespace(play_route=play)
        self.assertEqual(
            controller.dialogue_playback.dispatch(reader, chunk, route).status,
            PlaybackStatus.INTERRUPTED,
        )

    def test_pending_wait_expires_without_dropping_accepted_ready_audio(self):
        controller, lines = self.controller()
        chunk = self.accept(controller, lines[0])
        lease = controller.navigation.playback.begin(chunk)
        reader = self.reader_harness(controller).reader
        reader.active_generation = chunk.generation
        reader.speech._insert_locked(chunk)
        pending = PendingGeneratedAudioRoute(
            chunk.line_id,
            text_sha256(chunk.text),
            chunk.text,
            chunk.character,
            AudioRouteTrace(
                None, "preparing", "exact", None, None, chunk.line_id, "test"
            ),
        )
        self.assertTrue(controller.dialogue_playback.is_current(reader, chunk, pending))

        newer = self.accept(controller, lines[-1], 2)
        reader.speech._insert_locked(newer)
        reader.active_generation = newer.generation
        visible = controller.navigation.cursor.snapshot()

        self.assertFalse(
            controller.dialogue_playback.is_current(reader, chunk, pending)
        )
        self.assertTrue(
            controller.dialogue_playback.is_current(
                reader, chunk, PreparedPlayback("ready", None, None, None, "live:test")
            )
        )
        self.assertFalse(
            controller.navigation.playback.finish(
                lease, PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
            )
        )
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)
        self.assertEqual(
            reader.speech.accepted, {chunk.playback_id: chunk, newer.playback_id: newer}
        )
        self.assertIsNone(controller.navigation.visits.terminal)
        self.assertFalse(reader.emergency_stopped)
        self.assertEqual(reader.active_generation, newer.generation)

    def test_paused_pending_wait_expires_when_visible_occurrence_changes(self):
        controller, lines = self.controller()
        chunk = self.accept(controller, lines[0])
        reader = self.reader_harness(controller).reader
        reader.active_generation = chunk.generation
        reader.speech._insert_locked(chunk)
        reader.playback_pause.set_paused(True)
        pending = PendingGeneratedAudioRoute(
            chunk.line_id,
            text_sha256(chunk.text),
            chunk.text,
            chunk.character,
            AudioRouteTrace(
                None, "preparing", "exact", None, None, chunk.line_id, "test"
            ),
        )
        with patch.object(reader.pause_condition, "wait") as wait:
            self.assertTrue(
                controller.dialogue_playback.is_current(reader, chunk, pending)
            )
            newer = self.accept(controller, lines[-1], 2)
            reader.speech._insert_locked(newer)
            visible = controller.navigation.cursor.snapshot()
            self.assertFalse(
                controller.dialogue_playback.is_current(reader, chunk, pending)
            )
            wait.assert_not_called()
        self.assertTrue(reader.paused)
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)
        self.assertIn(newer.playback_id, reader.speech.accepted)

    def test_pending_dispatch_checks_lease_then_preserves_ready_playback_ownership(
        self,
    ):
        for change_before_dispatch in (True, False):
            with self.subTest(change_before_dispatch=change_before_dispatch):
                controller, lines = self.controller()
                chunk = self.accept(controller, lines[0])
                pending = PendingGeneratedAudioRoute(
                    chunk.line_id,
                    text_sha256(chunk.text),
                    chunk.text,
                    chunk.character,
                    AudioRouteTrace(
                        None, "preparing", "exact", None, None, chunk.line_id, "test"
                    ),
                )
                reader = Mock(active_generation=1)
                reader.playback.is_allowed.return_value = True

                def play(_route, *, playback_guard, on_playback_dispatch):
                    self.assertTrue(playback_guard())
                    if change_before_dispatch:
                        self.accept(controller, lines[-1], 2)
                    admitted = on_playback_dispatch(Mock())
                    self.assertEqual(admitted, not change_before_dispatch)
                    if not change_before_dispatch:
                        self.accept(controller, lines[-1], 2)
                    self.assertEqual(playback_guard(), admitted)
                    return PlaybackOutcome(
                        PlaybackStatus.COMPLETED
                        if admitted
                        else PlaybackStatus.INTERRUPTED,
                        None,
                    )

                controller.speech_backend = SimpleNamespace(play_route=play)
                outcome = controller.dialogue_playback.dispatch(reader, chunk, pending)
                self.assertEqual(outcome.successful, not change_before_dispatch)

    def test_live_backend_recognition_carries_canonical_identity_without_reservation(
        self,
    ):
        controller, lines = self.controller()
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.speech_backend = Mock()
        controller.uncertain_frame_recorder = None
        controller.diagnostics.publish = Mock()
        line = lines[0]
        frame = CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result",
            return_value=OCRResult("Ada", line.text, 95, "balanced", 1),
        ):
            recognized = controller.recognition.recognize_frame(frame)

        self.assertIsInstance(recognized, RecognizedDialog)
        self.assertEqual(recognized.line_id, line.line_id)
        self.assertTrue(recognized.exact_match)
        self.assertFalse(recognized.allow_unheard_replacement)

        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result",
            return_value=OCRResult(
                "Ada", line.text.replace("arrives", "arrivesx"), 95, "balanced", 1
            ),
        ):
            fuzzy = controller.recognition.recognize_frame(frame)

        self.assertIsInstance(fuzzy, RecognizedDialog)
        self.assertEqual(fuzzy.line_id, line.line_id)
        self.assertFalse(fuzzy.exact_match)
        self.assertFalse(fuzzy.allow_unheard_replacement)

    def reader_harness(self, controller, *, mock_input=True):
        harness = AutoAdvanceFakeFrameHarness(
            dialog_observed=controller.dialogues.observe,
            ocr_purpose=controller.navigation.transitions.ocr_purpose,
        )
        reader = harness.reader
        controller.live_reader = reader
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.uncertain_frame_recorder = None
        controller.diagnostics.publish = Mock()
        controller.speaker_announcements.prepare = Mock(return_value=(None, None))
        controller.error_handler = harness.errors.append
        controller.status_handler = Mock()
        reader.stable_frame_owner = controller.navigation.transitions.stable_frame_owner
        reader.line_id_resolver = controller.navigation.playback.line_id
        reader.accept_chunk = controller.navigation.playback.accept_chunk
        reader.reject_chunk = controller.navigation.playback.reject_chunk
        reader.prepare_chunk = controller.audio_routing.prepare_chunk
        reader.play_prepared = controller.dialogue_playback.play
        reader.recognize_frame = controller.recognition.recognize_frame
        reader.advance.callback = controller.navigation.advance.dispatch
        reader.advance.require_visible = True
        if mock_input:
            controller.navigation.advance.input = Mock(
                return_value=AutoAdvanceAttempt(True, "dispatched")
            )
        return harness

    def test_single_full_sequence_frame_allows_its_short_successor(self):
        controller, lines = self.controller(("I know what you want.", "I ..."))
        harness = self.reader_harness(controller)

        def recognize(frame, *_args, result_resolver, **_kwargs):
            result = result_resolver(
                OCRResult(frame["character"], frame["text"], 95, "fixture", 1)
            )
            return result.character, result.text

        with patch(
            "vntts.reading.recognition.recognize_live_frame", side_effect=recognize
        ):
            harness.start()
            try:
                harness.push("Ada", lines[0].text, background="previous")
                self.assertEqual(
                    controller.recognition.fully_observed_line_id(), lines[0].line_id
                )
                harness.push("Ada", lines[1].text, background="short-successor")
                self.assertEqual(
                    controller.navigation.cursor.snapshot().current_line_id,
                    lines[1].line_id,
                )
                self.assertEqual(
                    controller.recognition.fully_observed_line_id(), lines[1].line_id
                )
                self.assertTrue(
                    any(
                        chunk.line_id == lines[1].line_id
                        for chunk in harness.reader.speech.accepted.values()
                    )
                )
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_real_reader_recognizes_new_lines_during_playback_and_never_guesses_skipped_speech(
        self,
    ):
        for playing, next_indices in ((True, (1, 4)), (False, (4,))):
            with self.subTest(playing=playing):
                controller, lines = self.controller()
                harness = self.reader_harness(controller)
                started, release = Event(), Event()
                played = []

                def play(prepared, *, playback_guard):
                    self.assertTrue(playback_guard())
                    played.append(prepared.payload)
                    if playing and prepared.payload == lines[0].text:
                        started.set()
                        self.assertTrue(release.wait(timeout=2))
                    self.assertTrue(playback_guard())
                    return PlaybackOutcome(
                        PlaybackStatus.COMPLETED,
                        1.0,
                        first_audio_ms=0,
                        audio_source="live",
                    )

                controller.speech_backend = SimpleNamespace(
                    name="test",
                    prepare_playback=lambda _speaker, text: PreparedPlayback(
                        text, None, None, None, "live:test"
                    ),
                    play_prepared=play,
                )

                def recognize(frame, *_args, result_resolver, **_kwargs):
                    harness.recognized_frames.append(frame)
                    result = result_resolver(
                        OCRResult(frame["character"], frame["text"], 95, "test", 1)
                    )
                    return result.character, result.text

                with patch(
                    "vntts.reading.recognition.recognize_live_frame",
                    side_effect=recognize,
                ):
                    harness.start()
                    try:
                        harness.push(
                            "Ada", lines[0].text, background="a", fingerprint="a"
                        )
                        harness.speech_executor.run_next()
                        if playing:
                            worker = Thread(target=harness.playback_executor.run_next)
                            worker.start()
                            self.assertTrue(started.wait(timeout=1))
                        else:
                            harness.playback_executor.run_next()
                        for index in next_indices:
                            harness.push(
                                "Ada",
                                lines[index].text,
                                background=f"frame-{index}",
                                fingerprint=f"frame-{index}",
                            )
                        visible = controller.navigation.cursor.snapshot()
                        self.assertEqual(visible.current_event_id, "event-5")
                        self.assertEqual(
                            len(harness.recognized_frames), 1 + len(next_indices)
                        )
                        visits = controller.navigation.visits
                        queued = tuple(f"event-{index + 1}" for index in next_indices)
                        if playing:
                            queued = ("event-1", *queued)
                        self.assertEqual(tuple(visits.queued), queued)
                        self.assertEqual(
                            visits.heard, set() if playing else {"event-1"}
                        )
                        harness.push(
                            "Ada",
                            lines[0].text,
                            background="old-a",
                            fingerprint="old-a",
                        )
                        self.assertEqual(
                            controller.navigation.cursor.snapshot(), visible
                        )
                        self.assertEqual(tuple(visits.queued), queued)
                        self.assertEqual(
                            visits.heard, set() if playing else {"event-1"}
                        )
                        if playing:
                            release.set()
                            worker.join(timeout=1)
                            self.assertFalse(worker.is_alive())
                            self.assertEqual(
                                controller.navigation.cursor.snapshot(), visible
                            )
                        controller.navigation.advance.input.assert_not_called()
                        self.assertEqual(played, [lines[0].text])
                        self.assertEqual(harness.errors, [])
                    finally:
                        release.set()
                        harness.stop()

    def test_finished_admission_releases_payload_but_blocks_old_ocr_until_resync(
        self,
    ):
        controller, lines = self.controller()
        controller.diagnostics.update_capture(True, 0.2)
        chunk = self.accept(controller, lines[0])
        original = ref(chunk)
        lease = controller.navigation.playback.begin(chunk)
        self.assertTrue(
            controller.navigation.playback.finish(
                lease,
                PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live"),
            )
        )
        del chunk
        collect()
        self.assertIsNone(original())
        with controller.navigation.lock:
            self.assertEqual(
                controller.navigation.prefix.admitted_line_locked(), lines[0]
            )
        self.assertIsNone(
            controller.navigation.playback.accept_chunk(
                SpeechChunk(
                    2, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
                )
            )
        )
        self.check_previous_frame_and_resync(controller, lines)

    def test_pending_admission_blocks_old_ocr_until_resync(self):
        controller, lines = self.controller()
        chunk = self.accept(controller, lines[0])
        self.check_previous_frame_and_resync(controller, lines)
        self.assertIsNone(controller.navigation.playback.begin(chunk))

    def check_previous_frame_and_resync(self, controller, lines):
        self.accept(controller, lines[-1], 2)
        visible = controller.navigation.cursor.snapshot()

        self.assertFalse(controller.dialogues.observe(lines[0].speaker, lines[0].text))
        self.assertEqual(controller.navigation.cursor.snapshot(), visible)

        self.assertTrue(controller.live_sequence_picker().select("event-1"))
        self.assertIsNotNone(
            controller.navigation.playback.accept_chunk(
                SpeechChunk(
                    3, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
                )
            )
        )
        self.accept(controller, lines[-1], 4)

    def sequence_playback_harness(self, texts=None):
        controller, lines = self.controller(texts)
        controller.settings = controller.settings.updated(
            capture_mode="window", auto_advance_enabled=True
        )
        harness = self.reader_harness(controller)
        controller.diagnostics.update_capture(True, 0.2)
        controller.capture.is_game_focused = lambda: True
        harness.reader.recognize_frame = harness._recognize
        harness.reader.frame_equivalent = lambda old, new: old == new

        def play(prepared, *, playback_guard):
            self.assertTrue(playback_guard())
            harness.played.append(prepared.payload)
            return PlaybackOutcome(
                PlaybackStatus.COMPLETED,
                1.0,
                first_audio_ms=0,
                audio_source="live",
            )

        controller.speech_backend = SimpleNamespace(
            name="test",
            prepare_playback=lambda _speaker, text: PreparedPlayback(
                text, None, None, None, "live:test"
            ),
            play_prepared=play,
        )
        return controller, lines, harness

    def expected_prefix_harness(self, texts=None):
        controller, lines, harness = self.sequence_playback_harness(texts)
        controller.navigation.prefix._declared_generated_line_locked = (
            lambda event, **_kwargs: (
                None
                if event is None
                else controller.navigation.canonical_line_locked(event.event_id)
            )
        )
        controller.audio_routing.reserve_prefix = Mock(return_value=True)
        self.dispatch_first_event(controller)
        return controller, lines, harness

    def dispatch_first_event(self, controller):
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.cursor.dispatch_advance()
        controller.navigation.advance.dispatch_lease = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )

    def generated_transition_harness(self, successor_speaker, successor_text):
        controller, lines, harness = self.sequence_playback_harness(
            ("The train arrives before sunrise.", "The door was open.", successor_text)
        )
        current = lines[1]
        successor = replace(lines[2], speaker=successor_speaker)
        controller.dialogue_matcher = DialogueMatcher((lines[0], current, successor))
        root = Path(self.enterContext(TemporaryDirectory()))
        entries = []
        for line in (current, successor):
            audio = root / f"{line.line_id}.wav"
            samples = np.linspace(-0.1, 0.1, line.sequence * 240, dtype=np.float32)
            write_pcm16_wav(audio, samples, 24_000)
            entries.append(
                {
                    "line_id": line.line_id,
                    "text_sha256": line.text_sha256,
                    "audio": audio.name,
                    "audio_format": PCM16_MONO_WAV_FORMAT,
                    "audio_sha256": sha256_file(audio),
                    "sample_rate": 24_000,
                    "sample_count": len(samples),
                }
            )
        manifest = root / "generated-audio.json"
        write_generated_audio_manifest(manifest, {}, entries)
        output = FakeAudioOutput()
        controller.speech_backend = GeneratedAudioFallbackBackend(
            None,
            GeneratedAudioLibrary(GeneratedAudioIndex.load(manifest)),
            controller.dialogue_matcher,
            audio_output=output,
        )

        def recognize(frame):
            return controller.recognition.recognize_frame(
                CapturedDialogFrame(
                    Image.new("RGB", (300, 100)),
                    0,
                    recognized_result=OCRResult(
                        frame["character"], frame["text"], 95, "fixture", 1
                    ),
                )
            )

        harness.reader.recognize_frame = recognize
        self.dispatch_first_event(controller)
        return controller, harness, output, current, successor

    def test_dispatched_line_needs_distinct_successor_evidence_before_playback(self):
        longer = "The door was open! We saw it."
        for speaker, text, next_speaker, next_text in (
            ("Narrator", "The door was open.", "Ada", longer),
            ("Ada", "The door was open", "Ada", longer),
            ("Narrator", "The door was open.", "Bea", "The door was open."),
        ):
            with self.subTest(speaker=speaker, text=text, successor=next_speaker):
                controller, harness, output, current, successor = (
                    self.generated_transition_harness(next_speaker, next_text)
                )
                with patch(
                    "vntts.reading.advance.timers.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    try:
                        harness.push(
                            "Ada",
                            "The door",
                            background="typing",
                            expected=("Ada", current.text),
                        )
                        harness.finish_playback()
                        harness.push("Ada", current.text, background="full")
                        harness.timer_scheduler.fire_next("request")
                        harness.push("Ada", current.text, background="full")
                        origin = controller.navigation.cursor.snapshot()
                        self.assertEqual(
                            origin.state, StoryCursorState.WAITING_TRANSITION
                        )
                        self.assertEqual(origin.current_line_id, current.line_id)

                        # Two fresh captures normally permit a guarded retry. Neither
                        # the speaker nor punctuation may be filled from the plan.
                        harness.timer_scheduler.fire_next("_confirmation_expired")
                        for sequence in (1, 2):
                            harness.push(
                                speaker,
                                text,
                                background="full",
                                expected=(ANY, ANY),
                                provenance=SimpleNamespace(
                                    frame_sequence=sequence,
                                    source_monotonic=monotonic(),
                                ),
                            )
                        self.assertEqual(
                            controller.navigation.cursor.snapshot(), origin
                        )
                        self.assertEqual(
                            [state for state, *_ in harness.states],
                            ["dispatched", "waiting"],
                        )
                        self.assertFalse(harness.speech_executor.jobs)
                        self.assertEqual(len(output.plays), 1)

                        for _ in range(2):
                            harness.push(
                                successor.speaker,
                                successor.text,
                                background="next",
                                fingerprint="next",
                            )
                        harness.finish_playback()
                        self.assertEqual(
                            controller.navigation.cursor.current_event_id, "event-3"
                        )
                        self.assertEqual(
                            [state for state, *_ in harness.states],
                            ["dispatched", "waiting", "confirmed"],
                        )
                        self.assertEqual(
                            [len(pcm) for pcm, *_ in output.plays], [480, 720]
                        )
                        self.assertFalse(harness.speech_executor.jobs)
                        controller.navigation.advance.input.assert_called_once_with(ANY)
                        self.assertEqual(harness.errors, [])
                    finally:
                        harness.stop()

    def test_shared_prefix_needs_distinctive_text_before_early_playback(self):
        controller, lines, _ = self.expected_prefix_harness(
            ("The door was open.", "The door was open! We saw it.", "Goodbye.")
        )
        origin = controller.navigation.cursor.snapshot()
        for text in ("T", "The door", "The door was open!"):
            self.assertFalse(controller.dialogues.observe("Ada", text))
            self.assertEqual(controller.navigation.cursor.snapshot(), origin)
        controller.audio_routing.reserve_prefix.assert_not_called()
        self.assertTrue(controller.dialogues.observe("Ada", "The door was open! W"))
        controller.audio_routing.reserve_prefix.assert_called_once_with(lines[1])
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(
            controller.navigation.prefix.pending,
            SequenceEventLease("event-2", controller.navigation.cursor.occurrence_id),
        )
        self.assertFalse(controller.navigation.advance.dispatch())
        controller.navigation.advance.input.assert_not_called()

    def test_rejected_prefix_keeps_both_the_cursor_and_the_selected_line(self):
        for reason in ("dispatch-revoked", "audio-unavailable"):
            with self.subTest(reason=reason):
                controller, lines, _ = self.expected_prefix_harness(
                    ("Good morning.", "The door was open! We saw it.", "Goodbye.")
                )
                matcher = controller.dialogue_matcher
                matcher.select_line(lines[0])
                previous = matcher.current_match
                origin = controller.navigation.cursor.snapshot()
                reserve = controller.audio_routing.reserve_prefix
                if reason == "dispatch-revoked":
                    controller.navigation.advance.revoke()
                else:
                    reserve.return_value = False
                self.assertFalse(
                    controller.dialogues.observe("Ada", "The door was open! We")
                )
                if reason == "dispatch-revoked":
                    reserve.assert_not_called()
                else:
                    reserve.assert_called_once_with(lines[1])
                self.assertEqual(controller.navigation.cursor.snapshot(), origin)
                self.assertEqual(matcher.current_match, previous)

    def test_blocked_audio_reservation_allows_stop_to_revoke_the_prefix(self):
        controller, _, _ = self.expected_prefix_harness(
            ("Good morning.", "The door was open!", "Goodbye.")
        )
        origin = controller.navigation.cursor.snapshot()
        entered, release = Event(), Event()
        accepted = []

        def reserve(_line):
            entered.set()
            return release.wait(3)

        controller.audio_routing.reserve_prefix.side_effect = reserve
        worker = Thread(
            target=lambda: accepted.append(
                controller.dialogues.observe("Ada", "The door")
            )
        )
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(controller.navigation.lock.acquire(timeout=0.5))
            try:
                controller.navigation.advance.revoke()
                controller.recognition.invalidate()
            finally:
                controller.navigation.lock.release()
        finally:
            release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(accepted, [False])
        self.assertEqual(controller.navigation.cursor.snapshot(), origin)
        self.assertIsNone(controller.navigation.prefix.pending)

    def test_prefix_reservation_cannot_outlive_dispatch_or_frame_ownership(self):
        for revoked, reserved in (
            ("dispatch", True),
            ("dispatch", False),
            ("frame", True),
        ):
            with self.subTest(revoked=revoked, reserved=reserved):
                controller, lines, harness = self.expected_prefix_harness(
                    ("Good morning.", "The door was open!", "Goodbye.")
                )
                nav = controller.navigation
                reader = harness.reader
                origin = nav.cursor.snapshot()
                dispatch = nav.advance.dispatch_lease
                matcher = controller.dialogue_matcher
                matcher.select_line(lines[0])
                previous_match = matcher.current_match
                previous_diagnostics = matcher.last_resolution_diagnostics.copy()
                controller.pipeline_event_handler = Mock()
                controller.sequence_status_handler = Mock()
                controller.dialog_handler = Mock()
                reader.advance.confirm_pending = Mock()

                def reserve_and_revoke(_line):
                    if revoked == "dispatch":
                        nav.advance.revoke()
                    else:
                        reader.invalidate_observation()
                    return reserved

                controller.audio_routing.reserve_prefix.side_effect = reserve_and_revoke
                # Complete text could otherwise fall through to ordinary matching.
                text = "The door" if reserved else lines[1].text
                self.assertFalse(controller.dialogues.observe("Ada", text))
                controller.audio_routing.reserve_prefix.assert_called_once_with(
                    lines[1]
                )
                self.assertEqual(nav.cursor.snapshot(), origin)
                if revoked == "frame":
                    self.assertEqual(nav.advance.dispatch_lease, dispatch)
                self.assertIsNone(nav.prefix.pending)
                self.assertIsNone(nav.prefix.last_gate)
                self.assertEqual(matcher.current_match, previous_match)
                self.assertEqual(
                    matcher.last_resolution_diagnostics, previous_diagnostics
                )
                controller.pipeline_event_handler.assert_not_called()
                controller.sequence_status_handler.assert_not_called()
                controller.dialog_handler.assert_not_called()
                controller.voice_warmup.observe.assert_not_called()
                reader.advance.confirm_pending.assert_not_called()

    def test_republishing_the_same_library_revokes_a_prepared_prefix(self):
        app, _, _, current, _ = self.generated_transition_harness(
            "Ada", "The room was quiet."
        )
        backend, nav = app.speech_backend, app.navigation
        origin = nav.cursor.snapshot()
        key = current.line_id, current.text_sha256
        app.dialog_handler = Mock()
        app.sequence_status_handler = Mock()

        def publish(event, *_args, **kwargs):
            if event == "sequence-prefix-gate":
                self.assertEqual(kwargs["reason"], "owned-prefix-accepted")
                self.assertIsNotNone(backend.generated_reservations.get(key))
                backend.library = backend.library

        app.pipeline_event_handler = publish
        self.assertFalse(app.dialogues.observe(current.speaker, "The door"))
        self.assertEqual(nav.cursor.snapshot(), origin)
        self.assertIsNone(nav.prefix.pending)
        self.assertIsNone(backend.generated_reservations.get(key))
        app.sequence_status_handler.assert_not_called()
        app.dialog_handler.assert_not_called()

        app.pipeline_event_handler = Mock()
        self.assertTrue(app.dialogues.observe(current.speaker, "The door"))
        self.assertEqual(nav.cursor.current_event_id, "event-2")
        self.assertEqual(
            nav.prefix.pending, SequenceEventLease("event-2", nav.cursor.occurrence_id)
        )
        self.assertIsNotNone(backend.generated_reservations.get(key))

    def test_frame_revoked_during_canonical_lookup_does_not_move_the_cursor(self):
        app, lines = self.controller()
        reader = self.reader_harness(app).reader
        nav, matcher = app.navigation, app.dialogue_matcher
        origin = nav.cursor.anchor_event("event-1")
        matcher.select_line(lines[0])
        selected = matcher.current_match
        app.dialog_handler = Mock()
        app.sequence_status_handler = Mock()
        app.pipeline_event_handler = Mock()
        with nav.lock:
            index = nav.line_index_locked()
        lookup = index.canonical_line

        def revoke(event_id, **kwargs):
            line = lookup(event_id, **kwargs)
            if event_id == "event-2":
                reader.invalidate_observation()
            return line

        with patch.object(index, "canonical_line", side_effect=revoke) as resolve:
            self.assertFalse(app.dialogues.observe(lines[1].speaker, lines[1].text))
            resolve.assert_any_call("event-2", observed_line_id=lines[1].line_id)
        self.assertEqual(nav.cursor.snapshot(), origin)
        self.assertEqual(matcher.current_match, selected)
        app.pipeline_event_handler.assert_not_called()
        app.sequence_status_handler.assert_not_called()
        app.dialog_handler.assert_not_called()
        self.assertTrue(app.dialogues.observe(lines[1].speaker, lines[1].text))
        self.assertEqual(nav.cursor.current_event_id, "event-2")

    def test_retired_ocr_selection_does_not_publish_context_or_diagnostics(self):
        app, lines = self.controller()
        reader = self.reader_harness(app).reader
        app.prepared_audio = Mock(active=True)
        app.audio_routing.request_original = Mock()
        app.navigation.cursor.anchor_event("event-1")
        matcher = app.dialogue_matcher
        matcher.select_line(lines[0])
        selected = matcher.current_match
        matcher.last_resolution_diagnostics = {"owner": "original"}
        choose = DialogueMatcher.select_line_id

        def revoke(snapshot, line_id):
            line = choose(snapshot, line_id)
            reader.invalidate_observation()
            return line

        target = lines[1]
        with patch.object(
            DialogueMatcher, "select_line_id", autospec=True, side_effect=revoke
        ) as select:
            result = app.recognition.resolve_result(
                OCRResult(target.speaker, target.text, 95, "test", 1)
            )
        select.assert_called_once_with(ANY, target.line_id)
        self.assertEqual(result.match_result, "stale-observation")
        self.assertEqual(matcher.current_match, selected)
        self.assertEqual(matcher.last_resolution_diagnostics, {"owner": "original"})
        app.audio_routing.request_original.assert_not_called()

    def test_search_result_requires_current_plan_and_request(self):
        resolve = DialogueMatcher.resolve_observation_among
        for revoked in ("plan", "request"):
            with self.subTest(revoked=revoked):
                controller, lines = self.controller()
                nav = controller.navigation
                cursor = nav.cursor
                origin = cursor.anchor_event("event-1")
                matcher = controller.dialogue_matcher
                matcher.select_line(lines[0])
                previous_match = matcher.current_match
                previous_diagnostics = matcher.last_resolution_diagnostics.copy()
                controller.pipeline_event_handler = Mock()
                controller.sequence_status_handler = Mock()
                controller.dialog_handler = Mock()
                cancelled = Event()
                delivery = controller.dialogues.delivery(cancelled.is_set)

                def resolve_and_revoke(snapshot, *args, **kwargs):
                    result = resolve(snapshot, *args, **kwargs)
                    self.assertEqual(result.line, lines[1])
                    if revoked == "plan":
                        replacement = replace(cursor.plan)
                        controller.live_sequence_plan_factory.return_value = replacement
                        self.assertTrue(nav.load_plan())
                        self.assertIs(nav.plan, replacement)
                        self.assertIsNot(nav.cursor, cursor)
                        self.assertEqual(nav.cursor.anchor_event("event-1"), origin)
                        controller.sequence_status_handler.reset_mock()
                    else:
                        cancelled.set()
                    return result

                with patch.object(
                    DialogueMatcher,
                    "resolve_observation_among",
                    autospec=True,
                    side_effect=resolve_and_revoke,
                ) as search:
                    self.assertFalse(
                        controller.dialogues.observe(
                            "Ada", lines[1].text, one_shot=delivery
                        )
                    )

                search.assert_called()
                self.assertEqual(nav.cursor.snapshot(), origin)
                self.assertEqual(matcher.current_match, previous_match)
                self.assertEqual(
                    matcher.last_resolution_diagnostics, previous_diagnostics
                )
                controller.pipeline_event_handler.assert_not_called()
                controller.sequence_status_handler.assert_not_called()
                controller.dialog_handler.assert_not_called()
                controller.voice_warmup.observe.assert_not_called()

    def test_single_letter_only_confirms_a_complete_dispatched_ellipsis(self):
        for text in ("I", "I.", "I..", "I...", "l...", "|..."):
            with self.subTest(text=text):
                controller, lines, _ = self.expected_prefix_harness(
                    ("Continue please.", "I ...", "One more thing.")
                )
                raw = OCRResult(
                    "Ada", text, 94, "ppocrv5-sparse", 2, speaker_confidence=95
                )
                resolution = controller.recognition.resolve_result(raw)
                if text.endswith("..."):
                    self.assertEqual(resolution.line, lines[1])
                    self.assertEqual(resolution.ocr_result.text, "I ...")
                    self.assertEqual(
                        controller.dialogues.observe("Ada", resolution.ocr_result.text),
                        ("Ada", "I ..."),
                    )
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "event-2"
                    )
                else:
                    self.assertIsNone(resolution.line)
                    self.assertFalse(controller.dialogues.observe("Ada", text))
                    controller.audio_routing.reserve_prefix.assert_not_called()
                    self.assertEqual(
                        controller.navigation.cursor.current_event_id, "event-1"
                    )

    def test_sparse_initial_cannot_recover_after_dispatch_is_revoked(self):
        controller, _, _ = self.expected_prefix_harness(("Continue please.", "I..."))
        controller.navigation.advance.revoke()
        result = OCRResult(
            "Ada", "l...", 94, "ppocrv5-sparse", 2, speaker_confidence=95
        )
        resolution = controller.recognition.resolve_result(result)
        self.assertIsNone(resolution.line)
        self.assertEqual(resolution.ocr_result.text, result.text)

    def test_dispatched_successors_accept_complete_weak_audio_event_ocr(self):
        controller, lines = self.controller(
            (
                "The previous complete line.",
                "zzzZZZZ ...",
                "*whimper*",
                "*whimper* ... Doris ...",
                "Stop right there.",
            )
        )
        previous, sleepy, effect, mixed, following = lines
        effect = replace(effect, speaker="???")
        mixed = replace(mixed, speaker="???")
        controller.dialogue_matcher = DialogueMatcher(
            (previous, sleepy, effect, mixed, following)
        )
        prepared = {
            line.line_id: PreparedGeneratedAudio(
                line.line_id, line.text_sha256, np.zeros(1, dtype=np.float32), 24_000
            )
            for line in (previous, sleepy, mixed)
        }
        library = Mock(runtime_progress=False)
        library.declared_entry.side_effect = lambda line_id, *_args, **_kwargs: (
            prepared.get(line_id)
        )
        library.has_entry.side_effect = lambda line_id, _digest: line_id in prepared
        library.find_with_preflight.side_effect = lambda line_id, _digest: (
            prepared.get(line_id),
            "generated-audio-entry-ready",
        )
        library.find_audio_event_omission.side_effect = lambda line_id, _digest: (
            SimpleNamespace(
                line_id=line_id, reason="no_validated_source_or_supported_generator"
            )
            if line_id == effect.line_id
            else None
        )
        controller.speech_backend = GeneratedAudioFallbackBackend(
            None, library, controller.dialogue_matcher, audio_output=Mock()
        )
        controller.settings = controller.settings.updated(
            capture_mode="window", auto_advance_enabled=True
        )
        harness = self.reader_harness(controller)
        controller.diagnostics.update_capture(True, 0.2)
        controller.capture.is_game_focused = lambda: True
        harness.reader.frame_equivalent = lambda old, new: old == new

        def play(route, **_kwargs):
            harness.played.append(route)
            return PlaybackOutcome(
                PlaybackStatus.COMPLETED, 0.0, audio_source=route.trace.effective_source
            )

        controller.speech_backend.play_route = play

        def recognize(frame):
            text = frame["text"]
            raw = OCRResult(
                "Ada" if text == previous.text else "Narrator",
                text,
                95 if text == previous.text else 10,
                "fixture",
                1,
            )
            with patch(
                "vntts.dialog_capture.recognize_dialog_image_result", return_value=raw
            ):
                return controller.recognition.recognize_frame(
                    CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
                )

        harness.reader.recognize_frame = recognize
        observations = (
            (previous, (previous.text,), GeneratedAudioRoute),
            (sleepy, ("zzzzzzz", "zzz2zzz ."), GeneratedAudioRoute),
            (effect, ("*“whimper*", "*whmper*", "*whinp3r*"), AudioEventOmissionRoute),
            (mixed, ("*whimper™ ... Doris ...",), GeneratedAudioRoute),
        )
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                for index, (line, texts, route_type) in enumerate(observations, 1):
                    if index > 1:
                        incomplete = OCRResult(
                            "Narrator", line.text[:3], 10, "fixture", 1
                        )
                        self.assertIs(
                            controller.recognition.resolve_result(
                                incomplete
                            ).ocr_result,
                            incomplete,
                        )
                        controller.recognition.evidence.uncertain(incomplete, 60)
                    for text in (*texts, texts[-1]):
                        harness.clock.advance(0.2)
                        harness.push(
                            line.speaker,
                            text,
                            background=line.line_id,
                            fingerprint=text,
                            complete=True,
                            expected=(line.speaker, line.text),
                        )
                    harness.finish_playback()
                    self.assertIsInstance(harness.played[-1], route_type)
                    self.assertEqual(harness.played[-1].trace.line_id, line.line_id)
                    harness.timer_scheduler.fire_next("request")
                    harness.push(
                        line.speaker,
                        texts[-1],
                        background=line.line_id,
                        fingerprint=texts[-1],
                        complete=True,
                        expected=(line.speaker, line.text),
                    )
                    self.assertFalse(
                        controller.navigation.advance.dispatch().dispatched
                    )
                    self.assertEqual(
                        controller.navigation.advance.input.call_count, index
                    )
                    self.assertEqual(len(harness.played), index)
                    if line is previous:
                        weak = OCRResult("Narrator", "zzzzzzz", 10, "fixture", 1)
                        with patch.object(
                            controller.navigation.advance, "dispatch_lease", None
                        ):
                            self.assertIs(
                                controller.recognition.resolve_result(weak).ocr_result,
                                weak,
                            )
                self.assertEqual(
                    controller.navigation.cursor.deterministic_visual_successor().line_id,
                    following.line_id,
                )
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_weak_successor_edit_cannot_hide_a_longer_chapter_prefix(self):
        for explicit_plan in (False, True):
            for continuation in (False, True):
                with self.subTest(
                    explicit_plan=explicit_plan, continuation=continuation
                ):
                    texts = ("The previous complete line.", "Stop right there.")
                    if continuation:
                        texts += ("Stop right there and wait for me.",)
                    controller, lines = self.controller(texts)
                    backend = GeneratedAudioFallbackBackend(
                        None,
                        Mock(runtime_progress=False),
                        controller.dialogue_matcher,
                        audio_output=Mock(),
                    )
                    result = confirm_prepared_line(
                        controller.dialogue_matcher,
                        None if explicit_plan else lines[0],
                        "",
                        "St0p right there.",
                        backend,
                        fully_observed_line_id=None,
                        transition_dispatched=not explicit_plan,
                        sequence_line=lines[1] if explicit_plan else None,
                    )
                    if continuation:
                        self.assertIsNone(result)
                    else:
                        self.assertEqual(
                            result, (lines[1], "expected-complete-edit-distance")
                        )

    def test_growing_silent_cue_waits_for_a_fresh_stable_frame_and_advances_once(self):
        controller, lines, harness = self.expected_prefix_harness()
        events = controller.navigation.plan.events
        events["event-2"] = replace(events["event-2"], kind="silent", line_id=None)

        def symbols(speaker, text):
            harness.push(
                speaker, text, background=text, fingerprint=text, expected=(None, "")
            )

        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                symbols("Ada", ".")
                silent = controller.navigation.cursor.snapshot()
                self.assertEqual(silent.current_event_id, "event-2")
                harness.timer_scheduler.fire_next("request")
                symbols("", "...")
                controller.navigation.advance.input.assert_not_called()
                symbols("Ada", "...")
                self.assertEqual(controller.navigation.cursor.snapshot(), silent)
                harness.timer_scheduler.fire_next("request")
                symbols("Ada", "...")
                symbols("Ada", "...")
                controller.navigation.advance.input.assert_called_once_with(ANY)
                self.assertFalse(harness.speech_executor.jobs)
                self.assertEqual(harness.played, [])
                harness.push("Ada", lines[2].text, background="next")
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "event-3"
                )
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_consecutive_silent_events_do_not_change_owner_before_dispatch(self):
        controller, _lines, _harness = self.expected_prefix_harness()
        cursor = controller.navigation.cursor
        for event_id in ("event-2", "event-3"):
            cursor.plan.events[event_id] = replace(
                cursor.plan.events[event_id], kind="silent", line_id=None
            )
        controller.dialogues.observe("Ada", ".")
        first = cursor.snapshot()
        self.assertEqual(first.current_event_id, "event-2")
        controller.dialogues.observe("", "...")
        self.assertEqual(cursor.snapshot(), first)
        cursor.dispatch_advance()
        controller.dialogues.observe("Ada", "?!")
        self.assertEqual(cursor.current_event_id, "event-3")

    def test_admitted_line_can_finish_when_its_words_also_start_the_next_line(self):
        controller, lines, harness = self.expected_prefix_harness(
            (
                "The train arrives before sunrise.",
                "The door was open.",
                "The door was open! We saw it.",
            )
        )
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                harness.push(
                    "Ada",
                    "The door",
                    background="typing",
                    expected=("Ada", lines[1].text),
                )
                occurrence = controller.navigation.cursor.occurrence_id
                harness.finish_playback()
                for speaker, text in (
                    ("Ada", "The door was"),
                    ("Ada", "The door was open!"),
                    ("Bob", lines[1].text),
                ):
                    uncertain = OCRResult(
                        speaker, text, 42, "fixture", 1, speaker_confidence=95
                    )
                    self.assertIsNone(
                        controller.recognition.resolve_result(uncertain).line
                    )
                    controller.dialogues.observe(speaker, text)
                    self.assertEqual(
                        controller.navigation.prefix.pending,
                        SequenceEventLease(
                            "event-2", controller.navigation.cursor.occurrence_id
                        ),
                    )
                    self.assertFalse(controller.navigation.advance.dispatch())
                controller.navigation.advance.input.assert_not_called()
                confirmed = controller.recognition.resolve_result(
                    OCRResult(
                        "Ada", lines[1].text, 42, "fixture", 1, speaker_confidence=95
                    )
                )
                self.assertEqual(confirmed.line, lines[1])
                self.assertTrue(confirmed.ocr_result.source_text_confirmed)
                self.assertEqual(
                    controller.navigation.prefix.pending,
                    SequenceEventLease(
                        "event-2", controller.navigation.cursor.occurrence_id
                    ),
                )
                harness.push(
                    "Ada", lines[1].text, background="full", fingerprint="full"
                )
                self.assertIsNone(controller.navigation.prefix.pending)
                self.assertEqual(controller.navigation.cursor.occurrence_id, occurrence)
                harness.timer_scheduler.fire_next("request")
                harness.push(
                    "Ada", lines[1].text, background="full", fingerprint="full"
                )
                controller.navigation.advance.input.assert_called_once_with(ANY)
                self.assertEqual(harness.played, [lines[1].text])
                controller.audio_routing.reserve_prefix.assert_called_once_with(
                    lines[1]
                )
                harness.push(
                    "Ada", lines[2].text, background="next", fingerprint="next"
                )
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, "event-3"
                )
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_fresh_exact_text_confirms_the_same_accepted_prefix_occurrence(self):
        controller, lines, harness = self.expected_prefix_harness()
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                harness.push(
                    "Ada",
                    "Birds gather",
                    background="prefix",
                    fingerprint="prefix",
                    expected=("Ada", lines[1].text),
                )
                accepted = tuple(harness.reader.speech.accepted)
                self.assertEqual(
                    controller.navigation.prefix.pending,
                    SequenceEventLease(
                        "event-2", controller.navigation.cursor.occurrence_id
                    ),
                )
                harness.push(
                    "Ada", lines[1].text, background="full", fingerprint="full"
                )
                self.assertIsNone(controller.navigation.prefix.pending)
                self.assertEqual(tuple(harness.reader.speech.accepted), accepted)
                full_text = [
                    details
                    for stage, _generation, _timestamp, details in harness.pipeline_events
                    if stage == "canonical-full-text"
                ]
                self.assertEqual(len(full_text), 1)
                self.assertEqual(full_text[0]["line_id"], lines[1].line_id)
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                self.assertEqual(harness.played, [lines[1].text])
                self.assertTrue(controller.navigation.advance.dispatch())
                controller.navigation.advance.input.assert_called_once_with(ANY)
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_successor_held_during_prefix_pcm_cannot_confirm_or_advance_old_occurrence(
        self,
    ):
        for completion_cue in (False, True):
            with self.subTest(completion_cue=completion_cue):
                controller, lines, harness = self.expected_prefix_harness()
                reader = harness.reader
                started, release = Event(), Event()
                original_play = controller.speech_backend.play_prepared

                def play(prepared, **kwargs):
                    if prepared.payload == lines[1].text:
                        started.set()
                        self.assertTrue(release.wait(timeout=2))
                    return original_play(prepared, **kwargs)

                controller.speech_backend.play_prepared = play
                held_text = "Unreadable successor dialogue."

                def recognize(frame):
                    if frame["background"] == "stale-successor":
                        with reader.pause_condition:
                            reader.frames.latest = replace(
                                reader.frames.latest,
                                frame={**frame, "background": "successor"},
                                fingerprint="successor",
                                version=reader.frames.latest.version + 1,
                            )
                            reader.pause_condition.notify_all()
                        return "Ada", lines[2].text
                    return (
                        "Ada",
                        held_text if frame["text"] == lines[2].text else frame["text"],
                    )

                reader.recognize_frame = recognize
                with patch(
                    "vntts.reading.advance.timers.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    worker = None
                    try:
                        harness.push(
                            "Ada",
                            "Birds gather",
                            background="prefix",
                            fingerprint="prefix",
                            expected=("Ada", lines[1].text),
                        )
                        self.assertEqual(
                            controller.navigation.prefix.pending,
                            SequenceEventLease(
                                "event-2", controller.navigation.cursor.occurrence_id
                            ),
                        )
                        harness.speech_executor.run_next()
                        worker = Thread(target=harness.playback_executor.run_next)
                        worker.start()
                        self.assertTrue(started.wait(timeout=1))
                        harness.push(
                            "Ada",
                            lines[2].text,
                            background="stale-successor",
                            fingerprint="stale-successor",
                            complete=completion_cue,
                            expected=("Ada", held_text),
                        )
                        self.assertTrue(
                            any(
                                stage == "ocr-attempt"
                                and details.get("outcome") == "stale"
                                for stage, _generation, _timestamp, details in harness.pipeline_events
                            )
                        )
                        harness.clock.advance(1.0)
                        harness.push(
                            "Ada",
                            lines[2].text,
                            background="successor",
                            fingerprint="successor",
                            complete=completion_cue,
                            expected=("Ada", held_text),
                        )
                        self.assertEqual(
                            controller.navigation.prefix.pending,
                            SequenceEventLease(
                                "event-2", controller.navigation.cursor.occurrence_id
                            ),
                        )
                        self.assertFalse(
                            any(
                                stage == "canonical-full-text"
                                for stage, *_rest in harness.pipeline_events
                            )
                        )
                        self.assertEqual(reader.frames.routed.fingerprint, "prefix")
                        release.set()
                        worker.join(timeout=1)
                        self.assertFalse(worker.is_alive())
                        reader.advance.request(reader.active_generation)
                        self.assertFalse(controller.navigation.advance.dispatch())
                        controller.navigation.advance.input.assert_not_called()

                        reader.recognize_frame = harness._recognize
                        harness.push(
                            "Ada",
                            lines[2].text,
                            background="fresh-successor",
                            fingerprint="fresh-successor",
                        )
                        self.assertEqual(
                            controller.navigation.cursor.current_event_id, "event-3"
                        )
                        harness.speech_executor.run_next()
                        harness.playback_executor.run_next()
                        harness.push(
                            "Ada",
                            lines[2].text,
                            background="fresh-successor",
                            fingerprint="fresh-successor",
                        )
                        self.assertEqual(harness.played, [lines[1].text, lines[2].text])
                        self.assertEqual(harness.speech_executor.jobs, [])
                        self.assertEqual(harness.playback_executor.jobs, [])
                        self.assertEqual(
                            controller.navigation.visits.heard, {"event-2", "event-3"}
                        )
                        self.assertFalse(controller.navigation.visits.queued)
                        self.assertEqual(harness.errors, [])
                    finally:
                        release.set()
                        if worker is not None:
                            worker.join(timeout=1)
                        harness.stop()

    def test_rapid_accepted_occurrences_drain_fifo_without_old_completion_advancing_current(
        self,
    ):
        controller, lines, harness = self.sequence_playback_harness()
        reader = harness.reader
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                for index, line in enumerate(lines[:3]):
                    harness.push(
                        "Ada",
                        line.text,
                        background=f"frame-{index}",
                        fingerprint=f"frame-{index}",
                    )
                visible = controller.navigation.cursor.snapshot()
                self.assertEqual(visible.current_event_id, "event-3")
                for index in range(3):
                    harness.speech_executor.run_next()
                    harness.playback_executor.run_next()
                    self.assertEqual(
                        harness.played, [line.text for line in lines[: index + 1]]
                    )
                    if index < 2:
                        self.assertEqual(
                            controller.navigation.cursor.snapshot(), visible
                        )
                        reader.advance.request(reader.active_generation)
                        self.assertFalse(controller.navigation.advance.dispatch())
                        controller.navigation.advance.input.assert_not_called()
                self.assertFalse(reader.speech.accepted)
                self.assertEqual(
                    controller.navigation.visits.heard,
                    {"event-1", "event-2", "event-3"},
                )
                self.assertFalse(controller.navigation.visits.queued)
                self.assertEqual(
                    controller.navigation.visits.terminal.lease,
                    SequenceEventLease("event-3", visible.occurrence_id),
                )
                self.assertFalse(controller.navigation.visits.active)
                reader.speech.wait_until_idle(0)
                self.assertFalse(tuple(reader.speech.waiting_locked()))
                self.assertIsNone(reader.playback.current)
                self.assertTrue(controller.navigation.advance.dispatch())
                controller.navigation.advance.input.assert_called_once_with(ANY)
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def ordinary_harness(self):
        controller, lines = self.controller()
        controller.settings = controller.settings.updated(
            live_sequence_mode="off", capture_mode="window", auto_advance_enabled=True
        )
        harness = self.reader_harness(controller, mock_input=False)
        reader = harness.reader
        controller.capture.is_game_focused = lambda: True
        reader.advance.callback = controller.navigation.advance.callback()
        reader.prepare_chunk = lambda chunk: chunk.text
        reader.play_prepared = harness._play
        return controller, lines, harness

    def test_ordinary_ready_a_cannot_advance_pending_approximate_c(self):
        _controller, lines, harness = self.ordinary_harness()
        reader = harness.reader
        reader.recognize_frame = lambda frame: RecognizedDialog(
            "Ada",
            frame["text"],
            lines[0].line_id if frame["text"] == lines[0].text else lines[-1].line_id,
            exact_match=frame["text"] == lines[0].text,
            allow_unheard_replacement=False,
        )
        with (
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
            patch("vntts.reading.advance.input.DialogueAdvancer") as advancer,
        ):
            harness.start()
            try:
                harness.push("Ada", lines[0].text, background="a", fingerprint="a")
                harness.push("Ada", lines[-1].text, background="c", fingerprint="c")
                self.assertEqual(reader.active_generation, 1)
                self.assertEqual(reader.frames.routed.fingerprint, "a")
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                harness.fire_advance()
                advancer.return_value.advance.assert_not_called()

                harness.push("Ada", lines[-1].text, background="c2", fingerprint="c2")
                self.assertEqual(reader.active_generation, 2)
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                harness.fire_advance()
                advancer.return_value.advance.assert_called_once_with()
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_raw_candidate_withdraws_old_readiness_before_tracking(self):
        _controller, lines, harness = self.ordinary_harness()
        reader = harness.reader
        raw_text = "An unindexed message about a harbor and a lost captain."
        reader.recognize_frame = lambda frame: (
            RecognizedDialog(
                "Ada", lines[0].text, lines[0].line_id, allow_unheard_replacement=False
            )
            if frame["text"] == lines[0].text
            else ("Ada", frame["text"])
        )
        original = LiveDialogue._track

        def intercept(dialogue, character, text, *args):
            if text == raw_text:
                self.assertIsNone(reader.advance.ready_generation)
                reader.advance.request(reader.active_generation)
            return original(dialogue, character, text, *args)

        with (
            patch.object(LiveDialogue, "_track", intercept),
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
            patch("vntts.reading.advance.input.DialogueAdvancer") as advancer,
        ):
            harness.start()
            try:
                harness.push("Ada", lines[0].text, background="a", fingerprint="a")
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                timer = harness.timer_scheduler.pending("request")[0]
                harness.push("Ada", lines[0].text, background="same-a", fingerprint="a")
                self.assertIs(harness.timer_scheduler.pending("request")[0], timer)
                harness.push("Ada", raw_text, background="raw-c", fingerprint="raw-c")
                self.assertIsNone(reader.advance.ready_generation)
                self.assertEqual(reader.active_generation, 1)
                advancer.return_value.advance.assert_not_called()
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_stale_typed_route_keeps_captured_anchor_and_cannot_restore_old_readiness(
        self,
    ):
        _controller, lines, harness = self.ordinary_harness()
        reader = harness.reader
        reader.frame_equivalent = lambda old, new: old == new
        reader.recognize_frame = lambda frame: (
            RecognizedDialog(
                "Ada",
                frame["text"],
                lines[0].line_id
                if frame["text"] == lines[0].text
                else lines[-1].line_id,
                allow_unheard_replacement=False,
            )
            if frame["text"] in {lines[0].text, lines[-1].text}
            else ("Ada", frame["text"])
        )
        captured = []

        def capture_during_publish(snapshot, *_args):
            if snapshot.fingerprint == "c":
                captured.append(snapshot.frame)
                with reader.state_lock:
                    reader.frames.latest = replace(
                        reader.frames.latest,
                        frame={
                            "character": "Ada",
                            "text": "Unrecognized D.",
                            "background": "d",
                            "visible": True,
                        },
                        fingerprint="d",
                        version=reader.frames.latest.version + 1,
                    )

        reader.frame_routed = capture_during_publish
        original = LiveDialogue._track

        def intercept(dialogue, character, text, *args):
            chunks = original(dialogue, character, text, *args)
            if text == lines[-1].text:
                self.assertIsNone(chunks)
                self.assertIsNone(reader.advance.ready_generation)
                self.assertIs(reader.frames.routed.frame, captured[0])
                self.assertIsNot(reader.frames.routed.frame, reader.frames.latest.frame)
                reader.advance.request(reader.active_generation)
            return chunks

        with (
            patch.object(LiveDialogue, "_track", intercept),
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
            patch("vntts.reading.advance.input.DialogueAdvancer") as advancer,
        ):
            harness.start()
            try:
                harness.push("Ada", lines[0].text, background="a", fingerprint="a")
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                harness.push("Ada", lines[-1].text, background="c", fingerprint="c")
                advancer.return_value.advance.assert_not_called()
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_old_typed_identity_cannot_make_current_dialogue_ready_on_old_pixels(self):
        _controller, lines, harness = self.ordinary_harness()
        reader = harness.reader
        reader.recognize_frame = lambda frame: RecognizedDialog(
            "Ada",
            frame["text"],
            lines[0].line_id if frame["text"] == lines[0].text else lines[-1].line_id,
            allow_unheard_replacement=False,
        )
        with (
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
            patch("vntts.reading.advance.input.DialogueAdvancer") as advancer,
        ):
            harness.start()
            try:
                for fingerprint, line in (("a", lines[0]), ("c", lines[-1])):
                    harness.push(
                        "Ada",
                        line.text,
                        background=fingerprint,
                        fingerprint=fingerprint,
                    )
                    harness.speech_executor.run_next()
                    harness.playback_executor.run_next()
                harness.push(
                    "Ada", lines[0].text, background="old-a", fingerprint="old-a"
                )
                self.assertIsNone(reader.advance.ready_generation)
                self.assertEqual(reader.active_generation, 2)
                reader.advance.request(reader.active_generation)
                advancer.return_value.advance.assert_not_called()
                harness.push(
                    "Ada", lines[-1].text, background="new-c", fingerprint="new-c"
                )
                harness.fire_advance()
                advancer.return_value.advance.assert_called_once_with()
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_unchanged_cached_unnamed_narration_keeps_its_auto_timer(self):
        _controller, _lines, harness = self.ordinary_harness()
        reader = harness.reader
        text = "An unnamed unindexed sentence about a harbor and a lost captain."
        reader.recognize_frame = lambda frame: (None, frame["text"])
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                harness.push(
                    None, text, background="narration", fingerprint="narration"
                )
                harness.push(
                    None, text, background="narration", fingerprint="narration"
                )
                harness.clock.advance(0.2)
                harness.push(
                    None, text, background="narration", fingerprint="narration"
                )
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                timer = harness.timer_scheduler.pending("request")[0]

                harness.push(None, text, background="same", fingerprint="narration")

                self.assertIs(harness.timer_scheduler.pending("request")[0], timer)
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_cached_related_raw_variant_held_by_canonical_tracker_keeps_auto_timer(
        self,
    ):
        _controller, lines, harness = self.ordinary_harness()
        reader = harness.reader
        variant = lines[0].text.replace("arrives", "arrivesx")
        reader.recognize_frame = lambda frame: (
            RecognizedDialog(
                "Ada", lines[0].text, lines[0].line_id, allow_unheard_replacement=False
            )
            if frame["text"] == lines[0].text
            else ("Ada", frame["text"])
        )
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                harness.push("Ada", lines[0].text, background="a", fingerprint="a")
                harness.speech_executor.run_next()
                harness.playback_executor.run_next()
                harness.push(
                    "Ada", variant, background="variant", fingerprint="variant"
                )
                timer = harness.timer_scheduler.pending("request")[0]

                harness.push(
                    "Ada", variant, background="same-variant", fingerprint="variant"
                )

                self.assertIs(harness.timer_scheduler.pending("request")[0], timer)
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()


if __name__ == "__main__":
    unittest.main()

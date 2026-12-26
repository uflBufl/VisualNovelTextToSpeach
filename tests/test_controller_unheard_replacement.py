import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from vntts_artifacts.generated_audio import text_sha256

from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.audio.control import AudioDeviceChangedError, PcmAdmissionRejected
from vntts.audio.output import resolve_audio_output
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.result import OCRResult
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    SourceAudioRoute,
)
from vntts.reading.audio_routing import PreparedLiveChunkRoutes
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


def trace(match="no-match", line_id=None):
    return AudioRouteTrace(None, "live:test", match, None, None, line_id, "test")


def prepared():
    return PreparedPlayback(object(), None, None, None, "live:test")


class ControllerUnheardReplacementTest(unittest.TestCase):
    def test_audio_diagnostics_leave_the_story_cursor_and_matching_evidence_alone(self):
        controller = self.controller()
        line = ChapterDialogue(
            "line", "chapter", 1, "Ada", "Hello.", text_sha256("Hello.")
        )
        resolver = DialogueMatcher((line,))
        controller.dialogue_matcher = resolver
        diagnostics = resolver.last_resolution_diagnostics.copy()

        result = controller.audio_diagnostics.build_trace(
            SpeechChunk(1, "Ada", "Hello."), prepared()
        )

        self.assertEqual(result.line_id, "line")
        self.assertIsNone(resolver.current_match)
        self.assertEqual(resolver.last_resolution_diagnostics, diagnostics)

    def test_expected_source_keeps_game_speech_without_completion_timing(self):
        controller = self.controller()
        line = ChapterDialogue(
            "line",
            "chapter",
            1,
            "Ada",
            "Hello.",
            text_sha256("Hello."),
            source_audio_status="available",
            source_audio_main_story=True,
        )
        backend = Mock(spec=GeneratedAudioFallbackBackend)
        controller.speech_backend = backend
        self.assertEqual(
            controller.audio_routing.expected_route(
                SimpleNamespace(kind="speech"), line
            ),
            "Original game audio",
        )
        backend.declares_generated_audio.assert_not_called()

    def test_late_preparation_cannot_publish_over_a_new_reader_or_stopped_chunk(self):
        for reason in ("replaced", "stopped", "shutdown"):
            with self.subTest(reason=reason):
                controller = self.controller()
                allow_replacement = (
                    controller.live_reader.speech.corrections.allow_replacement
                )
                controller.speaker_announcements.prepare = Mock()
                controller.diagnostics.refresh = Mock()
                controller.route_trace_handler = Mock()
                current = trace("exact", "new")
                controller.diagnostics.record_route("Current source", current)
                route = LiveTTSRoute(prepared(), trace())

                def prepare(*_args):
                    if reason == "replaced":
                        controller.live_reader = Mock()
                    elif reason == "stopped":
                        controller.live_reader.playback.is_allowed.return_value = False
                    else:
                        controller.shutdown_requested.set()
                    return route

                controller.speech_backend = SimpleNamespace(prepare_route=prepare)
                controller.audio_routing.prepare_chunk(SpeechChunk(1, "Ada", "Stale."))
                controller.speaker_announcements.prepare.assert_not_called()
                controller.route_trace_handler.assert_not_called()
                controller.diagnostics.refresh.assert_not_called()
                allow_replacement.assert_not_called()
                self.assertIs(controller.last_audio_route_trace, current)
                self.assertEqual(
                    controller.last_audio_source_description, "Current source"
                )

    def test_route_receives_observation_time_except_on_explicit_replay(self):
        for replay in (False, True):
            with self.subTest(replay=replay):
                controller = self.controller()
                backend = Mock(spec=GeneratedAudioFallbackBackend)
                backend.live_backend = SimpleNamespace(name="test")
                backend.prepare_route.return_value = LiveTTSRoute(prepared(), trace())
                controller.speech_backend = backend
                controller.audio_routing.materialize_route = lambda route, _cancelled: (
                    route
                )
                controller.speaker_announcements.prepare = Mock(
                    return_value=(None, None)
                )
                controller.audio_diagnostics._record_pipeline_route = Mock()
                controller.navigation.publish_status = Mock()
                controller.diagnostics.refresh = Mock()
                chunk = SpeechChunk(
                    1, "Ada", "Hello.", first_observed_at=10.0, explicit_replay=replay
                )
                controller.audio_routing.prepare_chunk(chunk)
                self.assertEqual(
                    backend.prepare_route.call_args.kwargs["first_observed_at"],
                    None if replay else 10.0,
                )

    def controller(self):
        controller = AppController(AppSettings(audio_source_policy="prefer-generated"))
        controller.error_handler = Mock()
        controller.status_handler = Mock()
        controller.pipeline_event_handler = Mock()
        controller.live_reader = Mock()
        return controller

    def test_canonical_identity_is_independent_of_generated_replacement_readiness(self):
        text = "The prepared story contains this complete sentence."
        line = ChapterDialogue(
            "line", "chapter", 1, "Narrator", text, text_sha256(text)
        )
        for ready, observed_text, owned_prefix, changed_speaker in (
            (True, text, False, False),
            (False, text, False, False),
            (True, "Unrelated text.", False, False),
            (True, text, True, False),
            (False, text, True, False),
            (True, "The prepared story contains", True, False),
            (True, text, False, True),
        ):
            with self.subTest(ready=ready, observed=observed_text):
                controller = self.controller()
                controller.dialogue_matcher = DialogueMatcher((line,))
                controller.voice_router = SimpleNamespace(
                    registry=CharacterVoiceRegistry()
                )
                controller.uncertain_frame_recorder = None
                controller.diagnostics.publish = Mock()
                controller._resolve_voice_label = Mock(return_value="Story voice")
                if owned_prefix:
                    controller.navigation.transitions.expected_prefix_line_locked = (
                        Mock(return_value=line)
                    )
                if changed_speaker:
                    controller.recognition.canonical_character = Mock(
                        return_value="Different"
                    )
                backend = Mock(spec=GeneratedAudioFallbackBackend)
                backend.reserve_generated_line_for_early_playback.return_value = ready
                controller.speech_backend = backend
                raw = OCRResult("Narrator", observed_text, 95, "balanced", 1)
                frame = CapturedDialogFrame(Image.new("RGB", (300, 100)), 0)
                with patch(
                    "vntts.dialog_capture.recognize_dialog_image_result",
                    return_value=raw,
                ):
                    actual = controller.recognition.recognize_frame(frame)
                qualified = observed_text == text and not changed_speaker
                if qualified:
                    self.assertEqual(
                        actual,
                        RecognizedDialog(
                            "Narrator", text, "line", allow_unheard_replacement=ready
                        ),
                    )
                    backend.reserve_generated_line_for_early_playback.assert_called_once_with(
                        line
                    )
                else:
                    self.assertEqual(
                        actual,
                        ("Different" if changed_speaker else "Narrator", observed_text),
                    )
                if not qualified:
                    backend.reserve_generated_line_for_early_playback.assert_not_called()

    def test_only_unindexed_no_match_live_route_allows_replacement(self):
        chunk = SpeechChunk(1, "Narrator", "Current words.")
        for route, active_chunk, eligible in (
            (LiveTTSRoute(prepared(), trace()), chunk, True),
            (
                LiveTTSRoute(prepared(), trace("exact", "line")),
                chunk,
                False,
            ),
            (LiveTTSRoute(prepared(), trace("skipped")), chunk, False),
            (
                LiveTTSRoute(prepared(), trace("no-match", "line")),
                chunk,
                False,
            ),
            (
                LiveTTSRoute(prepared(), trace()),
                SpeechChunk(1, "Narrator", "Current words.", line_id="line"),
                False,
            ),
            (
                LiveTTSRoute(prepared(), trace()),
                SpeechChunk(1, "Narrator", "Current words.", explicit_replay=True),
                False,
            ),
            (GeneratedAudioRoute(Mock(), trace()), chunk, False),
            (
                PendingGeneratedAudioRoute("line", "hash", "text", "Narrator", trace()),
                chunk,
                False,
            ),
            (SourceAudioRoute(Mock(), trace()), chunk, False),
            (prepared(), chunk, False),
        ):
            with self.subTest(
                route=type(route).__name__, trace=getattr(route, "trace", None)
            ):
                controller = self.controller()
                controller.speech_backend = SimpleNamespace(
                    prepare_route=Mock(return_value=route)
                )
                controller.audio_routing.materialize_route = Mock(
                    side_effect=lambda value, _: value
                )
                controller.speaker_announcements.prepare = Mock(
                    return_value=(None, None)
                )
                controller.audio_diagnostics.describe_source = Mock(return_value="test")
                controller.audio_diagnostics.build_trace = Mock(return_value=trace())
                controller.route_trace_handler = Mock()
                controller.audio_diagnostics._record_pipeline_route = Mock()
                controller.navigation.publish_status = Mock()
                controller.diagnostics.refresh = Mock()
                self.assertIs(
                    controller.audio_routing.prepare_chunk(active_chunk), route
                )
                allow_replacement = (
                    controller.live_reader.speech.corrections.allow_replacement
                )
                if eligible:
                    allow_replacement.assert_called_once_with(active_chunk)
                else:
                    allow_replacement.assert_not_called()

    def test_fresh_ocr_replaces_only_the_same_unheard_dialogue(self):
        damaged = "The lecturer places the manu on the desk."
        for raw, text, replaces_raw in (
            (damaged, "Quit!", False),
            (damaged, "The lecturer left.", False),
            ("No.", "Never turn your back on them.", False),
            (damaged, "The lecturer places the manuscript on the desk.", True),
        ):
            with self.subTest(raw=raw, text=text):
                self.assert_unheard_dialogue_playback(raw, text, replaces_raw)

    def assert_unheard_dialogue_playback(self, raw, text, replaces_raw):
        controller = self.controller()
        harness = AutoAdvanceFakeFrameHarness(
            tracker_options={
                "complete_dialogue_only": True,
                "stability_frames": 1,
                "idle_flush_seconds": 0,
            }
        )
        reader = controller.live_reader = harness.reader
        reader.advance.set_callback(None)
        reader.recognize_frame = lambda frame: (
            ("Narrator", raw)
            if frame["text"] == raw
            else RecognizedDialog("Narrator", text, "identified")
        )
        reader.prepare_chunk = controller.audio_routing.prepare_chunk
        reader.play_prepared = controller.dialogue_playback.play
        controller.speaker_announcements.prepare = Mock(return_value=(None, None))
        backend = Mock(spec=GeneratedAudioFallbackBackend)
        backend.live_backend = SimpleNamespace(name="test")
        controller.speech_backend = backend
        written = []

        def prepare_route(_character, words, *, line_id, **_kwargs):
            return LiveTTSRoute(
                PreparedPlayback(
                    words, None, None, None, "live:test", voice_label="Test"
                ),
                trace("exact", line_id) if line_id else trace(),
            )

        def play_route(route, *, playback_guard):
            if not playback_guard():
                return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
            output = resolve_audio_output(
                SimpleNamespace(
                    play=lambda *_args, **_kwargs: written.append(
                        route.prepared.payload
                    ),
                    wait=lambda: None,
                )
            )
            output.play(np.ones(4, dtype=np.float32), 24000, latency="low")
            output.wait()
            return PlaybackOutcome(PlaybackStatus.COMPLETED, None)

        backend.prepare_route.side_effect = prepare_route
        backend.play_route.side_effect = play_route
        harness.start()
        try:
            harness.push("Narrator", raw, background="initial", fingerprint=raw)
            harness.push("Narrator", raw, background="stable", fingerprint=raw)
            prepared_raw = harness.speech_executor.run_next().result()
            self.assertEqual(prepared_raw.trace.match_result, "no-match")
            ((raw_playback, _, _),) = harness.playback_executor.jobs

            harness.push("Narrator", text, background="next", fingerprint=text)
            self.assertEqual(written, [])
            self.assertEqual(raw_playback.cancelled(), replaces_raw)
            identified = harness.speech_executor.run_next().result()
            self.assertEqual(identified.trace.line_id, "identified")
            first = harness.playback_executor.run_next()
            self.assertIs(first, raw_playback)
            if not first.cancelled():
                first.result()
            harness.playback_executor.run_next().result()

            self.assertEqual(written, [text] if replaces_raw else [raw, text])
            self.assertFalse(harness.playback_executor.jobs)
            self.assertEqual(harness.errors, [])
            controller.error_handler.assert_not_called()
        finally:
            harness.stop()

    def test_output_change_after_first_audio_holds_dialogue_for_replay(self):
        controller = self.controller()
        reader = controller.live_reader
        chunk = SpeechChunk(1, "Ada", "Current words.")
        with patch.object(
            controller.dialogue_playback,
            "dispatch",
            return_value=PlaybackOutcome(
                PlaybackStatus.INTERRUPTED,
                20,
                first_audio_ms=1,
                error_type=AudioDeviceChangedError,
            ),
        ):
            self.assertFalse(controller.dialogue_playback.play(chunk, prepared()))
        reader.mark_output_interrupted.assert_called_once_with(chunk)
        reader.advance.block_generation.assert_called_once()
        controller.status_handler.assert_any_call(
            "Audio output changed. Reading paused; resume to restart this line."
        )
        controller.error_handler.assert_not_called()

    def test_output_change_during_announcement_pauses_before_dialogue(self):
        controller = self.controller()
        chunk = SpeechChunk(1, "Ada", "Current words.")
        announcement = LiveTTSRoute(prepared(), trace())
        audio = PreparedLiveChunkRoutes(
            prepared(), speaker_announcement=announcement, announced_speaker="Ada"
        )
        with (
            patch.object(
                controller.speaker_announcements,
                "play",
                return_value=PlaybackOutcome(
                    PlaybackStatus.INTERRUPTED,
                    20,
                    first_audio_ms=1,
                    error_type=AudioDeviceChangedError,
                ),
            ),
            patch.object(controller.dialogue_playback, "dispatch") as play_dialogue,
        ):
            self.assertFalse(controller.dialogue_playback.play(chunk, audio))
        play_dialogue.assert_not_called()
        controller.live_reader.mark_output_interrupted.assert_called_once_with(chunk)
        controller.live_reader.advance.block_generation.assert_called_once()
        controller.live_reader.speech.seal.assert_not_called()

    def test_pcm_admission_rejection_is_interruption_for_dialogue_and_announcement(
        self,
    ):
        for direct in (True, False):
            for announcement in (True, False):
                with self.subTest(direct=direct, announcement=announcement):
                    controller = self.controller()
                    controller.dialogue_playback.observe_backpressure = Mock()
                    play = Mock()
                    if direct:
                        play.side_effect = PcmAdmissionRejected("Replaced")
                    else:
                        play.return_value = PlaybackOutcome(
                            PlaybackStatus.FAILED,
                            None,
                            error="Replaced",
                            error_type=PcmAdmissionRejected,
                        )
                    controller.speech_backend = SimpleNamespace(play_route=play)
                    chunk = SpeechChunk(1, "Ada", "Current words.")
                    route = LiveTTSRoute(prepared(), trace())
                    if announcement:
                        outcome = controller.speaker_announcements.play(
                            chunk, route, "Ada"
                        )
                        self.assertIsNone(
                            controller.speaker_announcements.last_visible_speaker_key
                        )
                    else:
                        outcome = controller.dialogue_playback.dispatch(
                            controller.live_reader, chunk, route
                        )
                    self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
                    self.assertIsNone(outcome.error)
                    self.assertIsNone(outcome.error_type)
                    controller.error_handler.assert_not_called()

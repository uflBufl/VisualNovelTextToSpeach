import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from vntts_artifacts.generated_audio import text_sha256

from vntts.audio.control import AudioDeviceChangedError, PcmAdmissionRejected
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
from vntts.reading.live import RecognizedDialog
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
                controller._prepare_speaker_announcement = Mock()
                controller._refresh_diagnostic_metrics = Mock()
                controller.route_trace_handler = Mock()
                controller.last_audio_source_description = "Current source"
                current = controller.last_audio_route_trace = trace("exact", "new")
                route = LiveTTSRoute(prepared(), trace(), None, None)

                def prepare(*_args):
                    if reason == "replaced":
                        controller.live_reader = Mock()
                    elif reason == "stopped":
                        controller.live_reader.is_playback_current.return_value = False
                    else:
                        controller.shutdown_requested.set()
                    return route

                controller.speech_backend = SimpleNamespace(prepare_route=prepare)
                controller.audio_routing.prepare_chunk(SpeechChunk(1, "Ada", "Stale."))
                controller._prepare_speaker_announcement.assert_not_called()
                controller.route_trace_handler.assert_not_called()
                controller._refresh_diagnostic_metrics.assert_not_called()
                controller.live_reader.allow_unheard_replacement.assert_not_called()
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
                backend.prepare_route.return_value = LiveTTSRoute(
                    prepared(), trace(), None, None
                )
                controller.speech_backend = backend
                controller.audio_routing.materialize_route = lambda route, _cancelled: (
                    route
                )
                controller._prepare_speaker_announcement = Mock(
                    return_value=(None, None)
                )
                controller.audio_diagnostics._record_pipeline_route = Mock()
                controller.navigation.publish_status = Mock()
                controller._refresh_diagnostic_metrics = Mock()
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
                controller._publish_diagnostic = Mock()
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
            (LiveTTSRoute(prepared(), trace(), None, None), chunk, True),
            (
                LiveTTSRoute(prepared(), trace("exact", "line"), None, None),
                chunk,
                False,
            ),
            (LiveTTSRoute(prepared(), trace("skipped"), None, None), chunk, False),
            (
                LiveTTSRoute(prepared(), trace("no-match", "line"), None, None),
                chunk,
                False,
            ),
            (
                LiveTTSRoute(prepared(), trace(), None, None),
                SpeechChunk(1, "Narrator", "Current words.", line_id="line"),
                False,
            ),
            (
                LiveTTSRoute(prepared(), trace(), None, None),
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
                controller._prepare_speaker_announcement = Mock(
                    return_value=(None, None)
                )
                controller.audio_diagnostics.describe_source = Mock(return_value="test")
                controller.audio_diagnostics.build_trace = Mock(return_value=trace())
                controller.route_trace_handler = Mock()
                controller.audio_diagnostics._record_pipeline_route = Mock()
                controller.navigation.publish_status = Mock()
                controller._refresh_diagnostic_metrics = Mock()
                self.assertIs(
                    controller.audio_routing.prepare_chunk(active_chunk), route
                )
                if eligible:
                    controller.live_reader.allow_unheard_replacement.assert_called_once_with(
                        active_chunk
                    )
                else:
                    controller.live_reader.allow_unheard_replacement.assert_not_called()

    def test_output_change_after_first_audio_holds_dialogue_for_replay(self):
        controller = self.controller()
        reader = controller.live_reader
        chunk = SpeechChunk(1, "Ada", "Current words.")
        with patch.object(
            controller,
            "_dispatch_live_playback",
            return_value=PlaybackOutcome(
                PlaybackStatus.INTERRUPTED,
                20,
                first_audio_ms=1,
                error_type=AudioDeviceChangedError,
            ),
        ):
            self.assertFalse(controller._play_live_chunk(chunk, prepared()))
        reader.mark_output_interrupted.assert_called_once_with(chunk)
        reader.block_auto_advance_for_generation.assert_called_once()
        controller.status_handler.assert_any_call(
            "Audio output changed. Reading paused; resume to restart this line."
        )
        controller.error_handler.assert_not_called()

    def test_output_change_during_announcement_pauses_before_dialogue(self):
        controller = self.controller()
        chunk = SpeechChunk(1, "Ada", "Current words.")
        announcement = LiveTTSRoute(prepared(), trace(), None, None)
        audio = PreparedLiveChunkRoutes(
            prepared(), speaker_announcement=announcement, announced_speaker="Ada"
        )
        with (
            patch.object(
                controller,
                "_play_speaker_announcement",
                return_value=PlaybackOutcome(
                    PlaybackStatus.INTERRUPTED,
                    20,
                    first_audio_ms=1,
                    error_type=AudioDeviceChangedError,
                ),
            ),
            patch.object(controller, "_dispatch_live_playback") as play_dialogue,
        ):
            self.assertFalse(controller._play_live_chunk(chunk, audio))
        play_dialogue.assert_not_called()
        controller.live_reader.mark_output_interrupted.assert_called_once_with(chunk)
        controller.live_reader.block_auto_advance_for_generation.assert_called_once()
        controller.live_reader.seal_generation.assert_not_called()

    def test_pcm_admission_rejection_is_interruption_for_dialogue_and_announcement(
        self,
    ):
        for direct in (True, False):
            for announcement in (True, False):
                with self.subTest(direct=direct, announcement=announcement):
                    controller = self.controller()
                    controller._observe_live_playback_backpressure = Mock()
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
                    route = LiveTTSRoute(prepared(), trace(), None, None)
                    if announcement:
                        outcome = controller._play_speaker_announcement(
                            chunk, route, "Ada"
                        )
                        self.assertIsNone(controller.last_visible_speaker_key)
                    else:
                        outcome = controller._dispatch_live_playback(
                            controller.live_reader, chunk, route
                        )
                    self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
                    self.assertIsNone(outcome.error)
                    self.assertIsNone(outcome.error_type)
                    controller.error_handler.assert_not_called()

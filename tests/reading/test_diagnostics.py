import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import AppController
from vntts.diagnostics import DiagnosticSnapshot
from vntts.reading.audio_routes import (
    AudioRouteTrace,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
)
from vntts.reading.pipeline.timing import LivePipelineMetrics
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings


class ReadingDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.notifications = []
        self.app = AppController(
            AppSettings(speaker_announcement_mode="off"),
            diagnostic_handler=self.notifications.append,
            status_handler=Mock(),
        )
        self.reader = self.app.live_reader = Mock(run_id="run", active_generation=1)
        self.reader.pipeline.snapshot.return_value = LivePipelineMetrics()
        self.app.pipeline_event_handler = Mock()
        self.chunk = SpeechChunk(1, "Ada", "Hello.", run_id="run", capture_id="frame")
        self.route = LiveTTSRoute(
            PreparedPlayback(
                SimpleNamespace(voice_reference_id="voice:ada"),
                7.0,
                None,
                "memory-cache",
                "live",
            ),
            AudioRouteTrace(None, "live", "exact", None, None, "line", "test"),
        )
        self.outcome = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            35.0,
            first_audio_ms=10.0,
            synthesis_ms=5.0,
            cache_source="fresh-generation",
            audio_source="live",
        )
        self.backend = self.app.speech_backend = SimpleNamespace(
            name="test",
            prepare_route=Mock(return_value=self.route),
            play_route=Mock(return_value=self.outcome),
        )

    def capture(self, frame="frame", run="run"):
        return self.app.commit_diagnostic_snapshot(
            DiagnosticSnapshot(
                None,
                text="Hello.",
                capture_provenance={"capture_id": frame, "run_id": run},
            )
        )

    def test_new_capture_during_preparation_or_playback_keeps_its_own_metrics(self):
        for stage in ("prepare", "play"):
            with self.subTest(stage=stage):
                self.capture()
                self.notifications.clear()

                def switch_frame(*_args, **_kwargs):
                    self.current = self.capture("next")
                    return self.route if stage == "prepare" else self.outcome

                if stage == "prepare":
                    self.backend.prepare_route.side_effect = switch_frame
                    self.app.audio_routing.prepare_chunk(self.chunk)
                else:
                    self.backend.play_route.side_effect = switch_frame
                    self.assertTrue(
                        self.app.dialogue_playback.play(self.chunk, self.route)
                    )
                self.assertIs(self.app.get_latest_diagnostic(), self.current)
                self.assertEqual(self.current.audio_source, "Not selected")
                self.assertEqual(self.notifications, [])

    def test_queued_chunk_from_another_frame_or_run_and_replay_cannot_claim_ocr(self):
        current = self.capture()
        for chunk in (
            replace(self.chunk, capture_id="previous"),
            replace(self.chunk, run_id="other"),
            replace(self.chunk, explicit_replay=True),
        ):
            with self.subTest(chunk=chunk):
                self.app.audio_routing.prepare_chunk(chunk)
                self.assertIs(self.app.get_latest_diagnostic(), current)
        self.assertEqual(self.notifications, [])

    def test_restarting_reader_during_playback_invalidates_the_result(self):
        current = self.capture()

        def restart(*_args, **_kwargs):
            self.reader.run_id = "next"
            return self.outcome

        self.backend.play_route.side_effect = restart
        self.assertTrue(self.app.dialogue_playback.play(self.chunk, self.route))
        self.assertIs(self.app.get_latest_diagnostic(), current)
        self.assertEqual(self.notifications, [])

    def test_next_preparation_replaces_previous_playback_times_for_same_frame(self):
        self.capture()
        self.assertTrue(self.app.dialogue_playback.play(self.chunk, self.route))
        played = self.app.get_latest_diagnostic()
        self.assertEqual(played.playback_ms, 35.0)
        self.assertEqual(played.last_first_audio_ms, 10.0)
        self.app.audio_routing.prepare_chunk(
            SpeechChunk(1, "Ada", "Again.", ordinal=1, run_id="run", capture_id="frame")
        )
        prepared = self.app.get_latest_diagnostic()
        self.assertEqual(prepared.synthesis_ms, 7.0)
        self.assertEqual(prepared.cache_source, "memory-cache")
        self.assertIsNone(prepared.playback_ms)
        self.assertIsNone(prepared.last_first_audio_ms)

    def test_one_shot_keeps_focus_and_queue_changes_during_playback(self):
        self.capture(run=None)

        def play(*_args, **_kwargs):
            self.app.reading_feedback.capture_changed(False, 1.6)
            self.reader.pipeline.snapshot.return_value = LivePipelineMetrics(
                speech_queue_depth=1, max_speech_queue_depth=2
            )
            self.app.diagnostics.refresh()
            return self.outcome

        self.backend.play_route.side_effect = play
        self.assertTrue(
            self.app.dialogue_playback.play(
                replace(self.chunk, one_shot=True), self.route
            )
        )
        snapshot = self.app.get_latest_diagnostic()
        self.assertIs(self.notifications[-1], snapshot)
        self.assertEqual(snapshot.playback_ms, 35.0)
        self.assertFalse(snapshot.game_focused)
        self.assertEqual(snapshot.capture_interval_ms, 1600)
        self.assertEqual(snapshot.speech_queue_depth, 1)
        self.assertEqual(snapshot.max_speech_queue_depth, 2)

    def test_pending_audio_reports_the_resolved_playback_source(self):
        self.capture()
        pending = PendingGeneratedAudioRoute(
            "line",
            "hash",
            self.chunk.text,
            self.chunk.character,
            replace(self.route.trace, effective_source="preparing"),
        )

        def play(_route, *, playback_guard, on_playback_dispatch):
            self.assertTrue(on_playback_dispatch(self.route))
            return self.outcome

        self.backend.play_route.side_effect = play
        self.assertTrue(self.app.dialogue_playback.play(self.chunk, pending))
        self.assertEqual(self.app.get_latest_diagnostic().audio_source, "live")

import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

import numpy as np

from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    ReplayAudio,
    materialize_voice_sequence,
    play_voice_sequence,
    prepare_silent_playback,
    prepare_voice_sequence,
)


class VoiceSequenceTest(unittest.TestCase):
    def setUp(self):
        self.narration = PreparedPlayback("narration", 0.0, None, "disk", "live:test")
        self.dialogue = PreparedPlayback("dialogue", 12.0, None, "miss", "live:test")
        self.prepared = prepare_voice_sequence((self.narration, self.dialogue))
        self.narration_clip = ReplayAudio(np.array([-0.5], dtype=np.float32), 24_000)
        self.dialogue_clip = ReplayAudio(np.array([[0.5]], dtype=np.float32), 24_000)

    def test_prepared_metadata_uses_the_original_parts_and_single_part_passes_through(
        self,
    ):
        self.assertEqual(self.prepared.audio_source, "live:test")
        self.assertEqual(self.prepared.cache_source, "mixed")
        self.assertEqual(self.prepared.synthesis_ms, 12.0)
        self.assertIs(prepare_voice_sequence((self.dialogue,)), self.dialogue)
        with self.assertRaises(ValueError):
            prepare_voice_sequence(())

        outcome = PlaybackOutcome(PlaybackStatus.COMPLETED, 2.0)
        play = Mock(return_value=outcome)
        guard = Mock(return_value=False)
        self.assertIs(play_voice_sequence(self.dialogue, play, guard), outcome)
        play.assert_called_once_with(self.dialogue)
        guard.assert_not_called()

    def test_complete_playback_aggregates_measurements_and_whole_recording(self):
        silent = prepare_silent_playback("...")
        prepared = prepare_voice_sequence((silent, self.prepared))
        play = Mock(
            side_effect=(
                PlaybackOutcome(PlaybackStatus.COMPLETED, 2.0),
                PlaybackOutcome(
                    PlaybackStatus.COMPLETED,
                    30.0,
                    underflowed=True,
                    first_audio_ms=4.0,
                    first_audio_at=21.0,
                    onset_provenance="measured",
                    synthesis_ms=0.0,
                    cache_source="disk",
                    playback_sample_rate=48_000,
                    sample_count=10,
                    expected_playback_ms=20.0,
                    replay_audio=self.narration_clip,
                ),
                PlaybackOutcome(
                    PlaybackStatus.COMPLETED,
                    48.0,
                    first_audio_ms=8.0,
                    first_audio_at=22.0,
                    end_provenance="measured",
                    synthesis_ms=12.0,
                    cache_source="miss",
                    playback_sample_rate=48_000,
                    sample_count=15,
                    expected_playback_ms=30.0,
                    replay_audio=self.dialogue_clip,
                ),
            )
        )

        outcome = play_voice_sequence(prepared, play, None)

        self.assertEqual(
            play.call_args_list,
            [call(silent), call(self.narration), call(self.dialogue)],
        )
        self.assertTrue(outcome.successful)
        self.assertEqual(outcome.playback_ms, 80.0)
        self.assertEqual(outcome.first_audio_ms, 6.0)
        self.assertEqual(outcome.first_audio_at, 21.0)
        self.assertEqual(outcome.onset_provenance, "measured")
        self.assertEqual(outcome.end_provenance, "measured")
        self.assertTrue(outcome.underflowed)
        self.assertEqual(outcome.synthesis_ms, 12.0)
        self.assertEqual(outcome.cache_source, "mixed")
        self.assertEqual(outcome.playback_sample_rate, 48_000)
        self.assertEqual(outcome.sample_count, 25)
        self.assertEqual(outcome.expected_playback_ms, 50.0)
        self.assertTrue(outcome.replay_audio.complete)
        self.assertEqual(outcome.replay_audio.sample_rate, 24_000)
        np.testing.assert_array_equal(outcome.replay_audio.pcm, [[-0.5], [0.5]])

    def test_failure_stops_playback_and_drops_the_prefix_recording(self):
        prepared = prepare_voice_sequence((self.prepared, self.narration))
        play = Mock(
            side_effect=(
                PlaybackOutcome(
                    PlaybackStatus.COMPLETED, 20.0, replay_audio=self.narration_clip
                ),
                PlaybackOutcome(
                    PlaybackStatus.FAILED,
                    5.0,
                    first_audio_ms=1.0,
                    error="device disappeared",
                    error_type=OSError,
                ),
            )
        )

        outcome = play_voice_sequence(prepared, play, lambda: True)

        self.assertEqual(
            play.call_args_list, [call(self.narration), call(self.dialogue)]
        )
        self.assertIs(outcome.status, PlaybackStatus.FAILED)
        self.assertEqual(outcome.playback_ms, 25.0)
        self.assertEqual(outcome.first_audio_ms, 21.0)
        self.assertEqual(outcome.error, "device disappeared")
        self.assertIs(outcome.error_type, OSError)
        self.assertIsNone(outcome.replay_audio)

    def test_cancellation_between_parts_stops_before_the_next_voice(self):
        play = Mock(
            return_value=PlaybackOutcome(
                PlaybackStatus.COMPLETED, 20.0, replay_audio=self.narration_clip
            )
        )
        guard = Mock(side_effect=(True, False))

        outcome = play_voice_sequence(self.prepared, play, guard)

        play.assert_called_once_with(self.narration)
        self.assertIs(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(outcome.playback_ms, 20.0)
        self.assertIsNone(outcome.replay_audio)

    def test_missing_incomplete_incompatible_and_oversize_recordings_are_unavailable(
        self,
    ):
        first = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 20.0, replay_audio=self.narration_clip
        )
        complete = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 20.0, replay_audio=self.dialogue_clip
        )
        for later in (
            replace(complete, replay_audio=None),
            replace(complete, replay_audio=replace(self.dialogue_clip, complete=False)),
            replace(
                complete,
                replay_audio=replace(self.dialogue_clip, pcm=np.empty(0, np.float32)),
            ),
            replace(
                complete, replay_audio=replace(self.dialogue_clip, sample_rate=32_000)
            ),
            replace(complete, generation_limited=True),
        ):
            with self.subTest(later=later):
                outcome = play_voice_sequence(
                    self.prepared, Mock(side_effect=(first, later)), None
                )
                self.assertTrue(outcome.successful)
                self.assertIsNone(outcome.replay_audio)

        with patch("vntts.audio.playback.MAX_REPLAY_AUDIO_BYTES", 4):
            outcome = play_voice_sequence(
                self.prepared, Mock(side_effect=(first, complete)), None
            )
        self.assertTrue(outcome.successful)
        self.assertIsNone(outcome.replay_audio)

    def test_materialization_keeps_part_order_and_stops_when_a_part_is_unavailable(
        self,
    ):
        materialized_narration = replace(self.narration, payload="first PCM")
        materialized_dialogue = replace(self.dialogue, payload="second PCM")
        materialize = Mock(side_effect=(materialized_narration, materialized_dialogue))
        prepared = materialize_voice_sequence(self.prepared, materialize)
        self.assertEqual(
            materialize.call_args_list, [call(self.narration), call(self.dialogue)]
        )
        play = Mock(return_value=PlaybackOutcome(PlaybackStatus.COMPLETED, 5.0))
        play_voice_sequence(prepared, play, None)
        self.assertEqual(
            play.call_args_list,
            [call(materialized_narration), call(materialized_dialogue)],
        )

        unavailable = Mock(return_value=None)
        self.assertIsNone(materialize_voice_sequence(self.prepared, unavailable))
        unavailable.assert_called_once_with(self.narration)

        passthrough = Mock(return_value=materialized_dialogue)
        self.assertIs(
            materialize_voice_sequence(self.dialogue, passthrough),
            materialized_dialogue,
        )
        passthrough.assert_called_once_with(self.dialogue)

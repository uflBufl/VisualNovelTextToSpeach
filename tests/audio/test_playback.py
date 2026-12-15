import unittest

import numpy as np

from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    SilentPlayback,
    announcement_chunks,
    announcement_pcm,
    prepare_silent_playback,
)
from vntts.speech.synthesis import SynthesisChunk


class AnnouncementAudioTest(unittest.TestCase):
    def test_padding_is_trimmed_across_chunks_but_internal_pauses_survive(self):
        pcm = np.zeros((1600, 2), dtype=np.float32)
        pcm[300:400, 1] = 0.003
        pcm[900:1100, 0] = 0.2
        source = pcm.copy()
        for size in (20, 100, 400, 1600):
            with self.subTest(chunk_size=size):
                chunks = (
                    SynthesisChunk(pcm[i : i + size], 1000, i // size, 0)
                    for i in range(0, len(pcm), size)
                )
                played = np.concatenate([c.pcm for c in announcement_chunks(chunks)])
                np.testing.assert_array_equal(played, source[230:1220])
        np.testing.assert_array_equal(announcement_pcm(pcm, 1000), source[230:1220])
        np.testing.assert_array_equal(pcm, source)

    def test_short_and_uniformly_quiet_names_remain_intact(self):
        for pcm in (np.full(500, 0.0002, dtype=np.float32), np.ones(7, np.float32)):
            np.testing.assert_array_equal(announcement_pcm(pcm, 24000), pcm)

    def test_first_syllable_streams_before_the_next_chunk_is_requested(self):
        def produce():
            yield SynthesisChunk(np.ones((100, 1), np.float32), 1000, 0, 0)
            self.fail("read ahead before starting playback")

        self.assertEqual(len(next(announcement_chunks(produce())).pcm), 100)


class PlaybackOutcomeTest(unittest.TestCase):
    def test_only_recognized_symbol_text_prepares_silence(self):
        for text in ("?", "?!", "—", "_", "♪", " ？ ！ "):
            with self.subTest(text=text):
                prepared = prepare_silent_playback(text)
                self.assertIsInstance(prepared.payload, SilentPlayback)
                self.assertTrue(prepared.generation_completed)
                self.assertIsNone(prepared.first_audio_ms)
        for text in (
            "",
            " ",
            "\ufffd",
            "? \ufffc",
            "\u0301",
            "I",
            "1",
            "No!",
            "Hello ♪",
        ):
            with self.subTest(text=text):
                self.assertIsNone(prepare_silent_playback(text))

    def test_onset_observation_preserves_measured_estimated_and_unknown_timing(self):
        for absolute, relative, expected in (
            (12.0, 500.0, (12.0, "measured")),
            (None, 500.0, (10.5, "estimated")),
            (None, 0.0, (10.0, "estimated")),
            (None, None, None),
            (None, True, None),
        ):
            with self.subTest(absolute=absolute, relative=relative):
                outcome = PlaybackOutcome(
                    PlaybackStatus.COMPLETED,
                    playback_ms=None,
                    first_audio_at=absolute,
                    first_audio_ms=relative,
                )
                self.assertEqual(outcome.onset_observation(10.0), expected)

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.wgc.audio import PULSE_HZ, PULSE_SECONDS, pulse_times
from tests.wgc_fixtures import (
    PACKET_FRAMES,
    QPC_GAP,
    QPC_START,
    QPC_TICKS_PER_SECOND,
    RATE,
    write_process_audio,
)


class WgcAudioTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.pcm = np.zeros((RATE * 2, 2), dtype=np.float32)

    def add_pulse(self, start: int, frequency: int = PULSE_HZ) -> None:
        count = round(PULSE_SECONDS * RATE)
        elapsed = np.arange(count) / RATE
        ramp = np.minimum(elapsed, elapsed[::-1]) / 0.003
        samples = 0.02 * np.minimum(1, ramp) * np.sin(2 * np.pi * frequency * elapsed)
        # A mono mix would cancel this marker.
        self.pcm[start : start + count] = np.column_stack((samples, -samples))

    def test_pulse_times_use_the_packet_clock_on_each_side_of_a_gap(self):
        first = RATE // 5 + 72
        second = RATE + 144
        self.add_pulse(first)
        self.add_pulse(second)
        write_process_audio(self.directory, self.pcm, gap_frame=RATE // 2)

        onsets = pulse_times(self.directory)

        self.assertEqual(len(onsets), 2)
        origin = QPC_START / QPC_TICKS_PER_SECOND
        self.assertAlmostEqual(onsets[0], origin + first / RATE, delta=0.001)
        self.assertAlmostEqual(
            onsets[1],
            origin + second / RATE + QPC_GAP / QPC_TICKS_PER_SECOND,
            delta=0.001,
        )

    def test_does_not_find_a_pulse_at_another_frequency(self):
        self.add_pulse(RATE // 5, frequency=PULSE_HZ + 10)
        self.add_pulse(RATE, frequency=2 * PULSE_HZ)
        write_process_audio(self.directory, self.pcm)

        self.assertEqual(pulse_times(self.directory), [])

    def test_rejects_silence_as_a_successful_capture(self):
        write_process_audio(self.directory, self.pcm)

        with self.assertRaisesRegex(ValueError, "No complete nonzero process capture"):
            pulse_times(self.directory)

    def test_rejects_a_gap_inside_an_audible_pulse(self):
        self.add_pulse(RATE // 5)
        write_process_audio(self.directory, self.pcm, gap_frame=RATE // 4)

        with self.assertRaisesRegex(ValueError, "clock gap crosses"):
            pulse_times(self.directory)

    def test_rejects_nonfinite_pcm_outside_the_pulse(self):
        self.add_pulse(RATE // 5)
        self.pcm[-1, 0] = np.nan
        write_process_audio(self.directory, self.pcm)

        with self.assertRaisesRegex(ValueError, "nonfinite samples"):
            pulse_times(self.directory)

    def test_rejects_a_caf_that_does_not_match_the_packet_timeline(self):
        self.add_pulse(RATE // 5)
        write_process_audio(self.directory, self.pcm)
        sf.write(
            self.directory / "process.caf",
            self.pcm[:-PACKET_FRAMES],
            RATE,
            format="CAF",
            subtype="FLOAT",
            endian="LITTLE",
        )

        with self.assertRaisesRegex(
            ValueError, "PCM differs from the callback timeline"
        ):
            pulse_times(self.directory)

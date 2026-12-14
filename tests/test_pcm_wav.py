import struct
import unittest
import wave
from array import array
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from vntts_artifacts.audio import Pcm16MonoWavError, probe_pcm16_mono_wav

from vntts.pcm_samples import decode_pcm16, pcm16_to_float32
from vntts.pcm_wav import pcm16_mono_layout


def wav(frames, *, rate=24000, channels=1, width=2):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        stream.writeframes(bytes(frames * width * channels))
    return buffer.getvalue()


class PcmSamplesTest(unittest.TestCase):
    def test_native_frames_and_wire_pcm_preserve_the_signed_range(self):
        samples = array("h", range(-32768, 32768))
        expected = np.asarray(samples, dtype=np.float32) / 32768.0
        wire = bytearray(np.asarray(samples, dtype="<i2").tobytes())
        for actual in (
            pcm16_to_float32(samples),
            decode_pcm16(samples.tobytes()),
            decode_pcm16(wire, little_endian=True),
        ):
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(decode_pcm16(b"").size, 0)
        with self.assertRaises(ValueError):
            decode_pcm16(b"\x00")


class PcmLayoutTest(unittest.TestCase):
    def test_matches_full_probe_for_empty_silent_and_padded_audio(self):
        body = wav(17)[8:]
        # A padded metadata chunk before fmt changes the PCM offset.
        body = body[:4] + b"JUNK" + struct.pack("<I", 3) + b"abc\0" + body[4:]
        padded = b"RIFF" + struct.pack("<I", len(body)) + body
        for payload in (wav(0), wav(1), wav(8000, rate=44100), padded):
            expected = probe_pcm16_mono_wav(BytesIO(payload))
            actual = pcm16_mono_layout(payload)
            self.assertEqual(actual.sample_rate, expected.sample_rate)
            self.assertEqual(actual.sample_count, expected.sample_count)
            self.assertEqual(actual.duration_seconds, expected.duration_seconds)

    def test_only_reads_last_frame_for_files_and_snapshots(self):
        payload = wav(240_000)
        frames = []
        readframes = wave.Wave_read.readframes

        def capture(source, count):
            frames.append((source.tell(), count))
            return readframes(source, count)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "reference.wav"
            path.write_bytes(payload)
            with patch.object(wave.Wave_read, "readframes", capture):
                self.assertEqual(pcm16_mono_layout(path), pcm16_mono_layout(payload))
        self.assertEqual(frames, [(239_999, 1), (239_999, 1)])

    def test_refuses_bad_format_and_incomplete_frames(self):
        valid = wav(100)
        for name, payload in {
            "truncated header": valid[:20],
            "missing data": valid[:44],
            "partial frame": valid[:-1],
            "missing frame": valid[:-2],
            "stereo": wav(3, channels=2),
            "8-bit": wav(3, width=1),
            "24-bit": wav(3, width=3),
            "zero rate": valid[:24] + bytes(4) + valid[28:],
            "short RIFF": b"RIFF" + struct.pack("<I", 40) + valid[8:],
        }.items():
            with self.subTest(name=name), self.assertRaises(Pcm16MonoWavError):
                pcm16_mono_layout(payload)

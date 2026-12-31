"""Test doubles used by speech backend tests."""

import sys
from os import utime
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from vntts.document_identity import file_sha256
from vntts.speech.synthesis import SynthesisRequest
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

_default_audio_output = object()


def native_stub_command(source: str, *args: str) -> list[str]:
    """Run a stdlib-only stand-in under the PID the backend will wait for."""
    # A Windows venv's python.exe can launch a separate interpreter process.
    python = sys.executable
    if sys.platform == "win32":
        python = getattr(sys, "_base_executable", python)
    return [python, "-I", "-c", source, *args]


class FakeTensor:
    def __init__(self, audio):
        self.audio = np.asarray(audio, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.audio


class FakeChatterboxModel:
    sr = 24_000

    def __init__(self):
        self.conds = "default narrator"
        self.prepared_references = []
        self.generated = []

    def prepare_conditionals(self, reference):
        self.prepared_references.append(reference)
        self.conds = f"conditioned:{reference}"

    def generate(self, text):
        self.generated.append((self.conds, text))
        return FakeTensor([[0.0, 0.25, -0.25, 0.0]])


class DtypePromotingChatterboxModel(FakeChatterboxModel):
    def norm_loudness(self, wav, _sample_rate):
        return np.asarray(wav, dtype=np.float64)

    def prepare_conditionals(self, reference):
        normalized = self.norm_loudness(np.ones(8, dtype=np.float32), 24_000)
        if normalized.dtype != np.float32:
            raise RuntimeError("reference dtype was promoted")
        super().prepare_conditionals(reference)


class CacheableConditionals:
    def __init__(self, value):
        self.value = value

    def save(self, path):
        Path(path).write_text(self.value, encoding="utf-8")

    @classmethod
    def load(cls, path, map_location="cpu"):
        return cls(f"{Path(path).read_text(encoding='utf-8')}@{map_location}")


class CacheableChatterboxModel(FakeChatterboxModel):
    def __init__(self):
        super().__init__()
        self.conds = CacheableConditionals("default narrator")

    def prepare_conditionals(self, reference):
        self.prepared_references.append(reference)
        self.conds = CacheableConditionals(f"conditioned:{reference}")


class FakePocketModel:
    sample_rate = 24_000

    def __init__(self):
        self.prompt_calls = []
        self.stream_calls = []

    def get_state_for_audio_prompt(self, source):
        self.prompt_calls.append(source)
        return f"state:{source}"

    def generate_audio_stream(self, state, text, *, stop):
        self.stream_calls.append((state, text))
        for audio in ([0.0, 0.25, -0.25], [0.1, -0.1, 0.0]):
            if stop.is_set():
                break
            yield FakeTensor(audio)


class FakeOutputStream:
    def __init__(self, owner, **options):
        self.owner = owner
        self.options = options
        self.writes = []
        self.aborted = False

    def __enter__(self):
        self.owner.streams.append(self)
        return self

    def __exit__(self, _type, _value, _traceback):
        return False

    def write(self, audio):
        self.writes.append(np.asarray(audio))
        return self.owner.write_results.pop(0) if self.owner.write_results else False

    def abort(self):
        self.aborted = True


class FakeStreamingAudioOutput:
    def __init__(self):
        self.streams = []
        self.write_results = []
        self.sample_rate = 24_000

    def query_devices(self, *, kind):
        del kind
        return {"default_samplerate": self.sample_rate}

    def get_stream(self):
        status = Mock(output_underflow=any(self.write_results))
        return Mock(status=status)

    def OutputStream(self, **options):
        return FakeOutputStream(self, **options)


class BlockingAudioOutput:
    def __init__(self):
        self.entered_write = Event()
        self.release_write = Event()
        self.streams = []
        self.write_results = []
        self.sample_rate = 24_000

    def query_devices(self, *, kind):
        del kind
        return {"default_samplerate": self.sample_rate}

    def OutputStream(self, **options):
        stream = FakeOutputStream(self, **options)
        original_write = stream.write

        def write(audio):
            self.entered_write.set()
            self.release_write.wait(timeout=1)
            return original_write(audio)

        stream.write = write
        return stream


def check_prompt_replacement(test, backend, reference):
    request = SynthesisRequest("Hero", "Same line.", generation_profile="default")
    another = SynthesisRequest("Hero", "Another line.", generation_profile="default")
    backend.render(request).collect()

    # A copy from another job should reuse both the waveform and the prompt.
    copy = reference.with_name("copy.wav")
    copy.write_bytes(reference.read_bytes())
    backend.registry = CharacterVoiceRegistry([CharacterVoice("Hero", "hero", copy)])
    test.assertFalse(backend.prime("Hero"))
    unchanged = backend.render(request).collect()
    test.assertEqual(unchanged.diagnostics.cache_source, "memory-cache")
    backend.render(another).collect()

    stat = copy.stat()
    copy.write_bytes(b"new prompt")
    utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with (
        patch("vntts.content_revision.reusable_file_signature", return_value=None),
        patch("vntts.speech.cache.file_sha256", wraps=file_sha256) as reads,
    ):
        replaced = backend.render(request).collect()
        reads.assert_called_once()
    test.assertEqual(replaced.diagnostics.cache_source, "fresh-generation")
    test.assertFalse(backend.prime("Hero"))

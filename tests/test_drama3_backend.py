import sys
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend
from vntts.speech.backends.fish.model import DRAMA_IDENTITY, DRAMA_REPO
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.synthesis import SynthesisCompletion, SynthesisRequest
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

_SAMPLE_RATE = 100
_FRAME_LENGTH = 10


def _piece(frames, segment=0):
    return SimpleNamespace(
        audio=np.full(frames * _FRAME_LENGTH, 0.1, dtype=np.float32),
        sample_rate=_SAMPLE_RATE,
        segment_idx=segment,
        token_count=frames,
    )


class Drama3BackendTests(unittest.TestCase):
    @contextmanager
    def backend(self):
        codec = SimpleNamespace(
            frame_length=_FRAME_LENGTH, reset_streaming_state=MagicMock()
        )
        model = SimpleNamespace(
            sample_rate=_SAMPLE_RATE,
            codec=codec,
            generate=MagicMock(
                side_effect=lambda **_: (piece for piece in (_piece(2),))
            ),
        )
        mlx = SimpleNamespace(
            metal=SimpleNamespace(is_available=lambda: True),
            random=SimpleNamespace(seed=MagicMock()),
            set_cache_limit=MagicMock(),
        )

        with (
            TemporaryDirectory() as directory,
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
            patch.dict(
                sys.modules,
                {
                    "mlx": SimpleNamespace(core=mlx),
                    "mlx.core": mlx,
                    "mlx_audio.tts.utils": SimpleNamespace(
                        load_model=lambda *_args, **_kw: model
                    ),
                },
            ),
            patch(
                "vntts.speech.backends.fish.backend.fish_model_directory",
                return_value=Path(directory),
            ),
            patch(
                "vntts.speech.backends.fish.backend.fish_load_directory",
                side_effect=nullcontext,
            ),
        ):
            root = Path(directory)
            narrator_reference = root / "narrator.wav"
            narrator_reference.write_bytes(b"narrator reference")
            other_reference = root / "other.wav"
            other_reference.write_bytes(b"other reference")
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        character="Narrator",
                        speaker="reference",
                        references=(narrator_reference,),
                        reference_transcript="The narrator's transcript.",
                    ),
                    CharacterVoice(
                        character="Other",
                        speaker="reference",
                        references=(other_reference,),
                    ),
                ]
            )
            backend = FishTTSVoiceRouterBackend(
                registry,
                model_name=DRAMA_REPO,
                persistent_audio_cache_directory=root / "cache",
            )
            yield backend, model, mlx, narrator_reference

    def test_public_generate_uses_selected_recording_and_omits_scene_instruction(self):
        with self.backend() as (backend, model, mlx, narrator_reference):
            request = SynthesisRequest(
                "Narrator",
                "Here begins the note.",
                seed=13,
                instruction="Scene context.",
            )
            self.assertEqual(backend.model_name, DRAMA_IDENTITY)
            self.assertEqual(
                backend.synthesis_key(request),
                backend.synthesis_key(replace(request, instruction=None)),
            )
            result = backend.render(request).collect()

            self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
            mlx.set_cache_limit.assert_called_once_with(768 * 1024**2)
            mlx.random.seed.assert_called_once_with(13)
            model.generate.assert_called_once_with(
                text=request.text,
                ref_audio=str(narrator_reference.resolve()),
                ref_text="The narrator's transcript.",
                max_tokens=52,
                stream=True,
                first_chunk_frames=4,
                streaming_interval=0.25,
            )

    def test_missing_transcript_requires_matching_metadata(self):
        with self.backend() as (backend, model, _mlx, _reference):
            backend.prime("Other")
            with self.assertRaisesRegex(TTSConfigurationError, "transcript"):
                backend.render(SynthesisRequest("Other", "Hello."))
            model.generate.assert_not_called()

    def test_long_paragraph_gets_the_codec_frame_budget_in_one_request(self):
        with self.backend() as (backend, model, _mlx, _reference):
            model.generate.side_effect = lambda **_: (_piece(530) for _ in range(1))
            text = "The wind was still. " * 20
            result = backend.render(SynthesisRequest("Narrator", text)).collect()
            self.assertIs(result.completion, SynthesisCompletion.COMPLETE)
            self.assertEqual(model.generate.call_count, 1)
            self.assertEqual(model.generate.call_args.kwargs["text"], text.strip())
            self.assertEqual(model.generate.call_args.kwargs["max_tokens"], 559)

    def test_stream_frame_limits_are_per_segment(self):
        with self.backend() as (backend, model, _mlx, _reference):
            model.generate.side_effect = lambda **_: (
                piece for piece in (_piece(16), _piece(16, 1), _piece(0, 1))
            )
            request = SynthesisRequest("Narrator", "A different note.")
            result = backend.render(request).collect()
            self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
            self.assertEqual(len(result.pcm), 32 * _FRAME_LENGTH)

            model.generate.side_effect = lambda **_: (
                piece for piece in (_piece(16), _piece(14), _piece(1, 1))
            )
            result = backend.render(replace(request, text="Hello.")).collect()
            self.assertEqual(result.completion, SynthesisCompletion.LIMITED)
            self.assertEqual(len(result.pcm), 30 * _FRAME_LENGTH)

    def test_batch_runs_scalar_without_cache_and_closes_cancelled_stream(self):
        with self.backend() as (backend, model, _mlx, _reference):
            cancelled = Event()
            closed = []

            def generate(*, text, **_):
                try:
                    yield _piece(2)
                    if text == "First.":
                        cancelled.set()
                    yield _piece(3)
                finally:
                    closed.append(text)

            model.generate.side_effect = generate
            with (
                patch.object(backend.audio_cache, "get") as read,
                patch.object(backend.audio_cache, "put") as write,
            ):
                first, second = backend.render_batch(
                    [
                        SynthesisRequest("Narrator", "First.", cancellation=cancelled),
                        SynthesisRequest("Narrator", "Second."),
                    ]
                )

            self.assertEqual(first.completion, SynthesisCompletion.CANCELLED)
            self.assertEqual(second.completion, SynthesisCompletion.COMPLETE)
            self.assertEqual(closed, ["First.", "Second."])
            self.assertEqual(model.codec.reset_streaming_state.call_count, 2)
            read.assert_not_called()
            write.assert_not_called()

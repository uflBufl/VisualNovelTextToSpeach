import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vntts.fish_backend import FishTTSVoiceRouterBackend
from vntts.speech_backend import MossTTSVoiceRouterBackend
from vntts.synthesis import SynthesisCompletion, SynthesisRequest
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class FishBackendTests(unittest.TestCase):
    def test_reference_transcript_keys_and_reuses_conditioning_for_separate_lines(self):
        prepared = []
        generated = []

        def encode_reference(audio, transcript):
            prepared.append((audio, transcript))
            return [transcript], [audio]

        def stream(*, base_conversation, batches, **_options):
            generated.append((base_conversation, batches))
            yield SimpleNamespace(
                audio=np.full(1024, 0.1, dtype=np.float32),
                sample_rate=44100,
                token_count=4,
            )

        model = SimpleNamespace(
            sample_rate=44100,
            tokenizer=SimpleNamespace(encode=lambda text: list(text)),
            _prepare_reference_prompt=encode_reference,
            _build_conversation=lambda texts, codes, *, instruct=None: (
                texts,
                codes,
                instruct,
            ),
            _generate_stream=stream,
        )
        with (
            TemporaryDirectory() as directory,
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
            patch.object(
                MossTTSVoiceRouterBackend, "_load_moss_model", return_value=model
            ),
            patch.dict(
                sys.modules,
                {
                    "mlx": SimpleNamespace(core=SimpleNamespace()),
                    "mlx.core": SimpleNamespace(),
                    "mlx_audio.utils": SimpleNamespace(
                        load_audio=lambda path, **_: path
                    ),
                },
            ),
        ):
            reference = Path(directory) / "reference.wav"
            reference.write_bytes(b"mock reference")

            def registry(transcript):
                return CharacterVoiceRegistry(
                    [
                        CharacterVoice(
                            character="Narrator",
                            speaker="reference",
                            references=(reference,),
                            reference_transcript=transcript,
                        )
                    ]
                )

            backend = FishTTSVoiceRouterBackend(
                registry("Original transcript"),
                persistent_audio_cache_directory=Path(directory) / "cache",
            )
            first = SynthesisRequest(voice="Narrator", text="A line.")
            second = SynthesisRequest(voice="Narrator", text="*whisper* Another line.")
            bracketed = SynthesisRequest(
                voice="Narrator", text="[whisper] Another line."
            )
            cue = SynthesisRequest(voice="Narrator", text="*sigh*")
            key = backend.synthesis_key(first)
            self.assertEqual(
                backend.synthesis_key(second), backend.synthesis_key(bracketed)
            )
            first_result = backend.render(first).collect()
            second_result = backend.render(second).collect()
            cue_result = backend.render(cue).collect()
            self.assertEqual(
                prepared, [(str(reference.resolve()), "Original transcript")]
            )
            self.assertEqual(
                [b for _, b in generated],
                [
                    ["<|speaker:0|>A line."],
                    ["<|speaker:0|>[whisper] Another line."],
                    ["<|speaker:0|>[sigh]"],
                ],
            )
            instructions = (
                "Previous lines:\nHedone: Come closer.",
                "Following lines:\nNarcissus: I should leave.",
            )
            contextual = [replace(first, instruction=value) for value in instructions]
            context_keys = {backend.synthesis_key(request) for request in contextual}
            self.assertEqual(len(context_keys), 2)
            self.assertNotIn(key, context_keys)
            for request in contextual:
                backend.render(request).collect()
            self.assertEqual(
                generated[-2:],
                [
                    (
                        (
                            ["Original transcript"],
                            [str(reference.resolve())],
                            instruction,
                        ),
                        ["<|speaker:0|>A line."],
                    )
                    for instruction in instructions
                ],
            )
            self.assertEqual(len(prepared), 1)
            # Test both live memory reuse and disk reuse with the instruction bound.
            for request in contextual:
                backend.render(request).collect()
            backend.audio_cache.clear()
            for request in contextual:
                backend.render(request).collect()
            self.assertEqual(len(generated), 5)
            for result in (first_result, second_result, cue_result):
                self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
                self.assertEqual(result.pcm.shape, (1024, 1))
            backend.registry = registry("Edited transcript")
            self.assertNotEqual(backend.synthesis_key(first), key)
            backend.render(first).collect()
            self.assertEqual(
                prepared[-1], (str(reference.resolve()), "Edited transcript")
            )

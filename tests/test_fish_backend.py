import sys
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from vntts.fish_backend import (
    FishTTSVoiceRouterBackend,
    _encode_cuda_reference,
    load_fish_cuda,
)
from vntts.services.tts_engine import TTSConfigurationError
from vntts.speech_backend import MossTTSVoiceRouterBackend, TTSSynthesisError
from vntts.synthesis import SynthesisCachePolicy, SynthesisCompletion, SynthesisRequest
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class FishBackendTests(unittest.TestCase):
    @contextmanager
    def windows_gpu(self):
        mlx = SimpleNamespace(
            cuda=SimpleNamespace(is_available=MagicMock(return_value=True)),
            gpu="gpu",
            is_available=MagicMock(return_value=True),
            set_default_device=MagicMock(),
        )
        load_fish_cuda.cache_clear()
        self.addCleanup(load_fish_cuda.cache_clear)
        with (
            patch("vntts.fish_backend.is_windows_x64", return_value=True),
            patch("vntts.fish_cuda.prepare_fish_cuda", return_value=True) as prepare,
            patch.dict(
                sys.modules, {"mlx": SimpleNamespace(core=mlx), "mlx.core": mlx}
            ),
        ):
            yield mlx, prepare

    def test_windows_uses_cuda_for_the_same_local_weights_and_serializes_batches(self):
        model = SimpleNamespace(sample_rate=44100)
        loader = MagicMock(return_value=model)
        with (
            self.windows_gpu() as (mlx, prepare),
            patch.dict(
                sys.modules, {"mlx_audio.tts.utils": SimpleNamespace(load_model=loader)}
            ),
            patch(
                "vntts.fish_backend.fish_model_directory", return_value=Path("fish")
            ) as resolve,
            TemporaryDirectory() as directory,
        ):
            stages = []
            backend = FishTTSVoiceRouterBackend(
                CharacterVoiceRegistry(),
                model_name="local-fish",
                startup_stage=stages.append,
                persistent_audio_cache_directory=Path(directory),
            )
            self.assertEqual(stages, ["verify-weights", "stage-files", "load-model"])
            self.assertEqual(backend.device, "cuda")
            self.assertIs(backend._mlx, mlx)
            prepare.assert_called_once_with()
            mlx.is_available.assert_called_once_with(mlx.gpu)
            mlx.set_default_device.assert_called_once_with(mlx.gpu)
            resolve.assert_called_once_with("local-fish")
            loader.assert_called_once_with(Path("fish"), lazy=False)
            requests = [
                SynthesisRequest("Ada", text, seed=3) for text in ("One.", "Two.")
            ]
            with patch.object(backend, "render") as render:
                render.return_value.collect.side_effect = ["first", "second"]
                self.assertEqual(backend.render_batch(requests), ["first", "second"])
                self.assertEqual(
                    [call.args[0] for call in render.call_args_list],
                    [
                        replace(item, cache_policy=SynthesisCachePolicy.BYPASS)
                        for item in requests
                    ],
                )

    def test_windows_refuses_unavailable_driver_backend_or_gpu_before_loading(self):
        for missing in ("driver", "backend", "gpu"):
            with (
                self.subTest(missing=missing),
                self.windows_gpu() as (mlx, prepare),
                patch("vntts.fish_backend.fish_model_directory") as weights,
            ):
                prepare.return_value = missing != "driver"
                mlx.cuda.is_available.return_value = missing != "backend"
                mlx.is_available.return_value = missing != "gpu"
                with self.assertRaisesRegex(TTSConfigurationError, "NVIDIA"):
                    FishTTSVoiceRouterBackend(CharacterVoiceRegistry())
                weights.assert_not_called()
                mlx.set_default_device.assert_not_called()

    @contextmanager
    def batch_backend(self):
        class Conversation:
            def __init__(self, messages):
                self.messages = messages

            def append(self, message):
                self.messages.append(message)

        model = SimpleNamespace(
            sample_rate=44100,
            tokenizer=SimpleNamespace(encode=lambda text: [1] * 4),
            _prepare_reference_prompt=MagicMock(
                side_effect=lambda audio, transcript: ([transcript], [audio])
            ),
            _build_conversation=lambda texts, codes, *, instruct=None: Conversation(
                [(texts, codes, instruct)]
            ),
            _generate_codes_for_text_batch=MagicMock(
                return_value=[np.zeros((2, count)) for count in (4, 48, 5)]
            ),
            _decode_codes_batch=MagicMock(
                return_value=[
                    np.full(1024, value, dtype=np.float32) for value in (0.1, 0.2, 0.3)
                ]
            ),
            _generate_stream=MagicMock(),
            codec=MagicMock(),
        )
        mlx = SimpleNamespace(
            random=SimpleNamespace(seed=MagicMock()), eval=MagicMock()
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
                    "mlx": SimpleNamespace(core=mlx),
                    "mlx.core": mlx,
                    "mlx_audio.utils": SimpleNamespace(
                        load_audio=lambda path, **_: path
                    ),
                    "mlx_audio.tts.models.fish_qwen3_omni.prompt": SimpleNamespace(
                        Conversation=Conversation,
                        Message=SimpleNamespace,
                        TextPart=lambda text: text,
                    ),
                },
            ),
        ):
            voices = []
            for name in ("Ada", "Bea", "Cleo", "Dana", "Eva", "Fay"):
                reference = Path(directory) / f"{name}.wav"
                reference.write_bytes(b"mock reference")
                voices.append(
                    CharacterVoice(
                        character=name,
                        speaker="reference",
                        references=(reference,),
                        reference_transcript=f"{name} reference transcript",
                    )
                )
            backend = FishTTSVoiceRouterBackend(
                CharacterVoiceRegistry(voices),
                persistent_audio_cache_directory=Path(directory) / "cache",
            )
            yield backend, model, mlx

    def test_reference_blocks_preserve_boundary_context_and_pad_only_the_end(self):
        frame = 2048
        sizes = []

        def prefix(x):
            sizes.append(x.shape[-1])
            # Causal context reaches across a block boundary.
            return x + np.pad(x, [(0, 0), (0, 0), (938, 0)])[..., :-938]

        def pool(stride):
            return lambda x: x[..., stride - 1 :: stride]

        attention = MagicMock(side_effect=lambda x: x.cumsum(axis=-1))
        codec = SimpleNamespace(
            frame_length=frame,
            encoder=SimpleNamespace(
                block=[prefix, pool(2), pool(4), pool(8), attention]
            ),
            quantizer=lambda x: SimpleNamespace(codes=x[..., ::32]),
        )
        with self.batch_backend() as (_, _, mx):
            mx.pad, mx.concatenate = np.pad, np.concatenate
            for samples in (512, frame * 16, frame * 16 + 1, frame * 47 - 19):
                with self.subTest(samples=samples):
                    audio = np.arange(samples)
                    padded = np.pad(
                        audio[None, None, :], [(0, 0), (0, 0), (0, -samples % frame)]
                    )
                    expected = prefix(padded)[..., 63::64].cumsum(axis=-1)[0, :, ::32]
                    sizes.clear()
                    attention.reset_mock()
                    actual = _encode_cuda_reference(codec, audio, None)
                    np.testing.assert_array_equal(actual, expected)
                    attention.assert_called_once()
                    self.assertLessEqual(max(sizes), 17 * frame)

    def test_cancel_during_reference_encoding_does_not_cache_partial_voice(self):
        with self.batch_backend() as (backend, model, mx):
            backend.device = "cuda"
            cancelled = Event()
            mx.pad, mx.concatenate = np.pad, np.concatenate
            mx.eval.side_effect = lambda _: cancelled.set()
            model.codec.frame_length = 2048
            model.codec.encoder.block = [lambda x: x[..., ::64]] + [lambda x: x] * 3
            request = SynthesisRequest("Ada", "Try again.", cancellation=cancelled)
            with patch.object(
                sys.modules["mlx_audio.utils"],
                "load_audio",
                return_value=np.ones(72000),
            ):
                self.assertIs(
                    backend.render(request).collect().completion,
                    SynthesisCompletion.CANCELLED,
                )
                self.assertFalse(backend.prompt_audio_codes)
                model.codec.quantizer.assert_not_called()
                model._generate_stream.assert_not_called()
                mx.eval.assert_called_once()
                cancelled.clear()
                mx.eval.side_effect = None
                model.codec.quantizer.side_effect = lambda x: SimpleNamespace(codes=x)
                self.assertTrue(backend.prime("Ada"))
                self.assertFalse(backend.prime("Ada"))
                model.codec.quantizer.assert_called_once()
                model._prepare_reference_prompt.assert_not_called()

    def test_batch_keeps_conditioning_instructions_results_and_scalar_caches_separate(
        self,
    ):
        with self.batch_backend() as (backend, model, mlx):
            requests = [
                SynthesisRequest(name, text, seed=7, instruction=f"Context: {name}")
                for name, text in (
                    ("Ada", "Hello."),
                    ("Bea", "Bea speaks here."),
                    ("Cleo", "Cleo speaks here."),
                )
            ]
            with (
                patch.object(backend.audio_cache, "get") as read,
                patch.object(backend.audio_cache, "put") as write,
            ):
                results = backend.render_batch(requests)
            read.assert_not_called()
            write.assert_not_called()
            mlx.random.seed.assert_called_once_with(7)
            model._generate_stream.assert_not_called()
            conversations, texts = model._generate_codes_for_text_batch.call_args.args
            self.assertEqual(
                texts, [f"<|speaker:0|>{request.text}" for request in requests]
            )
            self.assertEqual(
                model._generate_codes_for_text_batch.call_args.kwargs["max_new_tokens"],
                450,
            )
            for request, conversation in zip(requests, conversations, strict=True):
                texts, codes, instruction = conversation.messages[0]
                self.assertEqual(texts, [f"{request.voice} reference transcript"])
                self.assertTrue(codes[0].endswith(f"{request.voice}.wav"))
                self.assertEqual(instruction, request.instruction)
                self.assertEqual(
                    conversation.messages[1].parts, [f"<|speaker:0|>{request.text}"]
                )
            self.assertEqual(
                [result.completion for result in results],
                [
                    SynthesisCompletion.COMPLETE,
                    SynthesisCompletion.LIMITED,
                    SynthesisCompletion.COMPLETE,
                ],
            )
            for index, result in enumerate(results):
                np.testing.assert_array_equal(
                    result.pcm, np.full((1024, 1), (index + 1) / 10, dtype=np.float32)
                )
                self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
            self.assertFalse(backend.persistent_audio_cache.store.has_saved_entries())

    def test_batch_decodes_by_actual_padded_code_size_and_preserves_lanes(self):
        cases = (
            ((4, 48, 5, 7, 8, 9), (6,)),
            ((64,) * 6, (6,)),
            ((65,) * 6, (3, 3)),
            ((76,) * 5, (5,)),
            ((77,) * 5, (3, 2)),
            ((96,) * 4, (4,)),
            ((97,) * 4, (3, 1)),
            ((4, 4, 4, 65, 4, 4), (3, 3)),
            ((128,) * 3, (3,)),
            ((129,) * 3, (2, 1)),
            ((192, 192), (2,)),
            ((193, 192), (1, 1)),
            ((204, 171, 225), (1, 1, 1)),
            ((385, 4), (1, 1)),
        )
        for counts, batch_sizes in cases:
            with (
                self.subTest(counts=counts),
                self.batch_backend() as (
                    backend,
                    model,
                    mlx,
                ),
            ):
                names = ("Ada", "Bea", "Cleo", "Dana", "Eva", "Fay")
                requests = [
                    SynthesisRequest(name, f"{name} speaks here.", seed=7)
                    for name in names[: len(counts)]
                ]
                codes = [
                    np.full((2, count), index + 1) for index, count in enumerate(counts)
                ]
                model._generate_codes_for_text_batch.return_value = codes
                events = []

                def decode(batch):
                    events.append(("decode", len(batch)))
                    return [
                        np.full(1024, frames[0, 0] / 10, dtype=np.float32)
                        for frames in batch
                    ]

                model._decode_codes_batch.side_effect = decode
                mlx.eval.side_effect = lambda *audio: events.append(
                    ("eval", len(audio))
                )
                results = backend.render_batch(requests)
                model._generate_codes_for_text_batch.assert_called_once()
                self.assertEqual(
                    model._generate_codes_for_text_batch.call_args.args[1],
                    [f"<|speaker:0|>{request.text}" for request in requests],
                )
                mlx.random.seed.assert_called_once_with(7)
                self.assertEqual(
                    events,
                    [
                        event
                        for size in batch_sizes
                        for event in (("decode", size), ("eval", size))
                    ],
                )
                decoded_codes = [
                    frames
                    for call in model._decode_codes_batch.call_args_list
                    for frames in call.args[0]
                ]
                self.assertTrue(
                    all(
                        actual is expected
                        for actual, expected in zip(decoded_codes, codes, strict=True)
                    )
                )
                self.assertEqual(len(results), len(requests))
                for index, (result, count) in enumerate(
                    zip(results, counts, strict=True)
                ):
                    np.testing.assert_array_equal(
                        result.pcm,
                        np.full((1024, 1), (index + 1) / 10, dtype=np.float32),
                    )
                    self.assertIs(
                        result.completion,
                        SynthesisCompletion.LIMITED
                        if count >= 48
                        else SynthesisCompletion.COMPLETE,
                    )

    def test_split_decode_keeps_cancellation_local_to_its_lane(self):
        with self.batch_backend() as (backend, model, _mlx):
            cancellation = Event()
            requests = [
                SynthesisRequest(
                    name,
                    f"{name} speaks here.",
                    cancellation=cancellation if index == 1 else None,
                )
                for index, name in enumerate(
                    ("Ada", "Bea", "Cleo", "Dana", "Eva", "Fay")
                )
            ]
            model._generate_codes_for_text_batch.return_value = [
                np.full((2, 65), index + 1) for index in range(len(requests))
            ]

            def decode(codes):
                cancellation.set()
                return [
                    np.full(1024, frames[0, 0], dtype=np.float32) for frames in codes
                ]

            model._decode_codes_batch.side_effect = decode
            results = backend.render_batch(requests)
            self.assertIs(results[1].completion, SynthesisCompletion.CANCELLED)
            self.assertEqual(results[1].pcm.shape, (0, 1))
            for index in (0, 2, 3, 4, 5):
                self.assertIs(results[index].completion, SynthesisCompletion.LIMITED)
                np.testing.assert_array_equal(
                    results[index].pcm, np.full((1024, 1), index + 1)
                )

    def test_batch_falls_back_to_scalar_if_a_shared_cap_or_seed_changes_a_lane(self):
        with self.batch_backend() as (backend, model, _mlx):
            model.tokenizer.encode = lambda _text: [0] * 40
            for second in (
                SynthesisRequest("Bea", "Longer spoken sentence.", seed=7),
                SynthesisRequest("Bea", "Short phrase.", seed=8),
            ):
                requests = [SynthesisRequest("Ada", "Short phrase.", seed=7), second]
                with patch.object(backend, "render") as render:
                    expected = [object(), object()]
                    render.side_effect = [
                        SimpleNamespace(collect=lambda value=value: value)
                        for value in expected
                    ]
                    self.assertEqual(backend.render_batch(requests), expected)
                self.assertEqual(
                    [call.args[0] for call in render.call_args_list],
                    [
                        replace(request, cache_policy=SynthesisCachePolicy.BYPASS)
                        for request in requests
                    ],
                )
            model._generate_codes_for_text_batch.assert_not_called()

    def test_batch_honors_each_audio_duration_limit_and_cancellation(self):
        with self.batch_backend() as (backend, model, _mlx):
            cancellation = Event()
            requests = [
                SynthesisRequest("Ada", "Ada speaks here.", cancellation=cancellation),
                SynthesisRequest("Bea", "Bea speaks here."),
            ]
            samples = round(backend.sample_rate * 4.5)
            model._generate_codes_for_text_batch.return_value = [
                np.zeros((2, 4)),
                np.zeros((2, 4)),
            ]

            def decode(_codes):
                cancellation.set()
                return [np.ones(samples + 1), np.ones(samples + 1)]

            model._decode_codes_batch.side_effect = decode
            first, second = backend.render_batch(requests)
            self.assertIs(first.completion, SynthesisCompletion.CANCELLED)
            self.assertEqual(first.pcm.shape, (0, 1))
            self.assertIs(second.completion, SynthesisCompletion.LIMITED)
            self.assertEqual(len(second.pcm), samples)

    def test_batch_generation_failure_is_not_retried_as_scalar(self):
        with self.batch_backend() as (backend, model, _mlx):
            model._generate_codes_for_text_batch.side_effect = RuntimeError(
                "batch failed"
            )
            with self.assertRaisesRegex(TTSSynthesisError, "batch failed"):
                backend.render_batch([SynthesisRequest("Ada", "Ada speaks here.")])
            model._generate_stream.assert_not_called()

    def test_cancelled_preview_never_starts_another_chunk(self):
        with self.batch_backend() as (backend, model, _mlx):
            cancelled = Event()
            request = SynthesisRequest(
                "Ada", "Try this preview.", preview=True, cancellation=cancelled
            )
            samples = SimpleNamespace(
                audio=np.ones(1024, dtype=np.float32), sample_rate=44100, token_count=4
            )

            advanced = Event()

            def preview(**_options):
                yield samples
                advanced.set()
                yield samples

            model._generate_stream.side_effect = preview
            stream = backend.render(request)
            next(stream)
            cancelled.set()
            self.assertIs(stream.collect().completion, SynthesisCompletion.CANCELLED)
            self.assertIsNone(backend.active_generation)
            self.assertFalse(advanced.is_set())
            model.codec.reset_streaming_state.assert_called_once_with()
            self.assertIs(
                backend.render(request).collect().completion,
                SynthesisCompletion.CANCELLED,
            )
            model._generate_stream.assert_called_once()

    def test_batch_cancelled_before_generation_does_not_invoke_model(self):
        with self.batch_backend() as (backend, model, _mlx):
            cancellation = Event()
            cancellation.set()
            (result,) = backend.render_batch(
                [SynthesisRequest("Ada", "Ada speaks here.", cancellation=cancellation)]
            )
            self.assertIs(result.completion, SynthesisCompletion.CANCELLED)
            model._generate_codes_for_text_batch.assert_not_called()
            model._decode_codes_batch.assert_not_called()

    def test_batch_interrupted_generation_matches_scalar_cancellation(self):
        with self.batch_backend() as (backend, model, _mlx):
            cancellation = Event()

            def interrupted(*_args, **_options):
                cancellation.set()
                raise RuntimeError("generation interrupted")

            model._generate_codes_for_text_batch.side_effect = interrupted
            (result,) = backend.render_batch(
                [SynthesisRequest("Ada", "Ada speaks here.", cancellation=cancellation)]
            )
            self.assertIs(result.completion, SynthesisCompletion.CANCELLED)
            self.assertEqual(result.pcm.shape, (0, 1))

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
            codec=MagicMock(),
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
            model.codec.reset_streaming_state.assert_called_once_with()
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

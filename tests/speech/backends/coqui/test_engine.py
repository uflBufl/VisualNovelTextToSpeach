import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np

from vntts.audio.playback import PlaybackStatus, PreparedPlayback
from vntts.speech.backends.coqui.engine import TTSEngine, prepare_speech_text
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.speech.profiles import get_tts_profile
from vntts.speech.synthesis import SynthesisCachePolicy

_default_audio_output = object()


class FakeOutputStream:
    def __init__(self, owner, **options):
        self.owner = owner
        self.options = options

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        return False

    def write(self, audio):
        if self.owner.entered_write is not None:
            self.owner.entered_write.set()
            self.owner.release_write.wait(timeout=1)
        if self.owner.error is not None:
            raise self.owner.error
        self.owner.writes.append(np.asarray(audio))
        return self.owner.write_results.pop(0) if self.owner.write_results else False


class FakeAudioOutput:
    def __init__(self, sample_rate=24_000):
        self.sample_rate = sample_rate
        self.streams = []
        self.writes = []
        self.write_results = []
        self.error = None
        self.entered_write = None
        self.release_write = Event()
        self.release_write.set()

    def query_devices(self, *, kind):
        del kind
        return {"default_samplerate": self.sample_rate}

    def OutputStream(self, **options):
        stream = FakeOutputStream(self, **options)
        self.streams.append(stream)
        return stream


class TTSEngineTest(unittest.TestCase):
    def create_engine(
        self,
        *,
        is_multi_speaker=False,
        speakers=None,
        is_multi_lingual=False,
        languages=None,
        sample_rate=24000,
        speaker=None,
        language=None,
        speaker_wav=None,
        synthesis_options=None,
        model_name="tts_models/en/vctk/vits",
        volume=1.0,
        clock=None,
        audio_cache_size=32,
        persisted_voice_cache=True,
        audio_output=_default_audio_output,
    ):
        tts = Mock()
        tts.is_multi_speaker = is_multi_speaker
        tts.speakers = speakers
        tts.is_multi_lingual = is_multi_lingual
        tts.languages = languages
        tts.synthesizer.output_sample_rate = sample_rate
        tts.tts.return_value = [0.0, 0.5, 0.0]

        tts_factory = Mock()
        tts_factory.return_value.to.return_value = tts

        torch_module = Mock()
        torch_module.cuda.is_available.return_value = False
        torch_module.device.return_value = "cpu"

        if audio_output is _default_audio_output:
            audio_output = FakeAudioOutput(sample_rate)
        options = {}
        if clock is not None:
            options["clock"] = clock
        engine = TTSEngine(
            model_name=model_name,
            speaker=speaker,
            language=language,
            speaker_wav=speaker_wav,
            synthesis_options=synthesis_options,
            volume=volume,
            tts_factory=tts_factory,
            torch_module=torch_module,
            audio_output=audio_output,
            audio_cache_size=audio_cache_size,
            persisted_voice_cache=persisted_voice_cache,
            **options,
        )
        return engine, tts, audio_output

    def test_invalid_volume_does_not_load_torch_or_construct_model(self):
        for volume in (True, "0.5", -1, 2, float("nan"), float("inf")):
            with self.subTest(volume=volume):
                factory = Mock()
                with patch(
                    "vntts.speech.backends.coqui.engine._load_torch_module"
                ) as load_torch:
                    with self.assertRaises(TTSConfigurationError):
                        TTSEngine(volume=volume, tts_factory=factory)
                load_torch.assert_not_called()
                factory.assert_not_called()

    def test_xtts_uses_stable_profile_by_default(self):
        engine, _, _ = self.create_engine(model_name="xtts_v2")

        self.assertEqual(engine.synthesis_options, get_tts_profile("stable"))
        self.assertTrue(engine.synthesis_options["split_sentences"])
        self.assertEqual(engine.synthesis_options["repetition_penalty"], 10.0)

    def test_terminal_ellipsis_is_closed_before_synthesis(self):
        text = (
            "Paddle out to Itiiti, circle around to Miti and Vaipuna, "
            "then come back to Meli ..."
        )

        self.assertEqual(
            prepare_speech_text(text),
            "Paddle out to Itiiti, circle around to Miti and Vaipuna, "
            "then come back to Meli.",
        )
        self.assertEqual(
            prepare_speech_text("I ... don't know ... yet."),
            "I ... don't know ... yet.",
        )
        self.assertEqual(
            prepare_speech_text("Wait, this is still appearing,"),
            "Wait, this is still appearing.",
        )

    def test_terminal_punctuation_preserves_mixed_and_interior_runs(self):
        for text, expected in (
            ("", ""),
            ("  ", ""),
            (" ... ", "."),
            ("Hello .", "Hello ."),
            ("Hello ….", "Hello …."),
            ("Hello .……", "Hello .."),
            ("Hello ……...", "Hello ……."),
            ("Hello,,", "Hello,."),
            ("Hello ;;", "Hello ;."),
            ("Hello :", "Hello."),
            ("Hello \n ...", "Hello."),
            ("I ... don't know ... yet.", "I ... don't know ... yet."),
        ):
            with self.subTest(text=text):
                self.assertEqual(prepare_speech_text(text), expected)
        for punctuation in (" ", ".", "…"):
            text = "A" + punctuation * 4096 + "B,"
            with self.subTest(punctuation=punctuation):
                self.assertEqual(prepare_speech_text(text), text[:-1] + ".")

    def test_synthesize_normalizes_only_the_spoken_copy(self):
        engine, tts, _ = self.create_engine()

        engine.synthesize("Come back to Meli ...")

        tts.tts.assert_called_once_with(text="Come back to Meli.")

    def test_non_xtts_model_has_no_profile_by_default(self):
        engine, _, _ = self.create_engine()

        self.assertEqual(engine.synthesis_options, {})

    def test_speak_uses_model_sample_rate_and_first_available_speaker(self):
        engine, tts, audio_output = self.create_engine(
            is_multi_speaker=True,
            speakers=["p225", "p227"],
            sample_rate=48000,
        )

        engine.speak("Hello")

        tts.tts.assert_called_once_with(text="Hello", speaker="p225")
        self.assertEqual(audio_output.streams[0].options["samplerate"], 48000)
        np.testing.assert_array_equal(
            np.concatenate(audio_output.writes).reshape(-1), tts.tts.return_value
        )

    def test_speak_records_synthesis_and_playback_latency(self):
        clock = iter((0.0, 0.15, 1.0, 1.005, 1.4)).__next__
        engine, _, _ = self.create_engine(clock=clock)

        engine.speak("Hello")

        self.assertAlmostEqual(engine.last_synthesis_ms, 150.0)
        self.assertAlmostEqual(engine.last_playback_ms, 400.0)

    def test_synthesize_warms_model_without_playing_audio(self):
        engine, tts, audio_output = self.create_engine()

        audio = engine.synthesize("Voice ready.")

        self.assertIs(audio, tts.tts.return_value)
        tts.tts.assert_called_once_with(text="Voice ready.")
        self.assertFalse(audio_output.writes)

    def test_repeated_line_reuses_generated_audio(self):
        engine, tts, audio_output = self.create_engine()

        engine.speak("Same line")
        engine.speak("Same line")

        tts.tts.assert_called_once_with(text="Same line")
        self.assertEqual(len(audio_output.writes), 2)
        self.assertEqual(engine.last_synthesis_ms, 0.0)
        self.assertEqual(engine.last_cache_source, "memory-cache")

    def test_synthesis_cache_policy_can_refresh_or_bypass_audio(self):
        engine, tts, _audio_output = self.create_engine()

        engine.synthesize("Same line")
        engine.synthesize("Same line")
        engine.synthesize("Same line", cache_policy=SynthesisCachePolicy.REFRESH)
        engine.synthesize("Same line", cache_policy=SynthesisCachePolicy.BYPASS)

        self.assertEqual(tts.tts.call_count, 3)
        self.assertEqual(engine.last_cache_source, "fresh-generation")

    def test_cancelled_synthesis_is_not_returned_from_audio_cache(self):
        cancelled = Event()
        engine, tts, _audio_output = self.create_engine()

        def synthesize(**_arguments):
            cancelled.set()
            return [0.0, 0.5, 0.0]

        tts.tts.side_effect = synthesize
        cancelled_audio = engine.synthesize(
            "Cancel this",
            cancellation=cancelled.is_set,
        )
        cancelled.clear()
        engine.synthesize("Cancel this")

        self.assertEqual(cancelled_audio, [0.0, 0.5, 0.0])
        self.assertEqual(tts.tts.call_count, 2)
        self.assertFalse(engine.last_synthesis_cancelled)

    def test_render_only_engine_does_not_import_sounddevice(self):
        original_import = __import__

        def reject_sounddevice(name, *args, **kwargs):
            if name == "sounddevice":
                raise AssertionError("render-only construction imported sounddevice")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_sounddevice):
            engine, _tts, audio_output = self.create_engine(audio_output=None)
            audio = engine.synthesize("Offline XTTS render")

        self.assertIsNone(audio_output)
        self.assertEqual(audio, [0.0, 0.5, 0.0])

    def test_audio_cache_keeps_speakers_separate(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Alice", "Bob"],
        )

        engine.synthesize("Same line", speaker="Alice")
        engine.synthesize("Same line", speaker="Bob")

        self.assertEqual(tts.tts.call_count, 2)

    def test_audio_cache_discards_least_recently_used_line(self):
        engine, tts, _ = self.create_engine(audio_cache_size=1)

        engine.synthesize("First")
        engine.synthesize("Second")
        engine.synthesize("First")

        self.assertEqual(tts.tts.call_count, 3)

    def test_named_clone_result_is_cached_without_reference_path(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
            is_multi_lingual=True,
            languages=["en"],
            language="en",
        )

        engine.synthesize(
            "Same line",
            speaker="Cloned",
            speaker_wav="reference.wav",
        )
        engine.synthesize("Same line", speaker="Cloned")

        tts.tts.assert_called_once_with(
            text="Same line",
            speaker="Cloned",
            language="en",
            speaker_wav="reference.wav",
        )

    def test_synthesize_suppresses_only_torchaudio_load_deprecation(self):
        engine, tts, _ = self.create_engine()

        def synthesize(**_arguments):
            warnings.warn(
                "In 2.9, this function's implementation will be changed to use "
                "torchaudio.load_with_torchcodec` under the hood.",
                UserWarning,
            )
            warnings.warn("A useful model warning", RuntimeWarning)
            return [0.0]

        tts.tts.side_effect = synthesize

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            engine.synthesize("Voice ready.")

        self.assertEqual(
            [str(item.message) for item in captured], ["A useful model warning"]
        )

    def test_output_volume_scales_audio_before_playback(self):
        engine, tts, audio_output = self.create_engine(volume=0.4)

        engine.speak("Hello")

        np.testing.assert_allclose(
            np.concatenate(audio_output.writes).reshape(-1), [0.0, 0.2, 0.0]
        )
        self.assertEqual(tts.tts.call_count, 1)

    def test_playback_fades_audio_edges_to_avoid_clicks(self):
        engine, tts, audio_output = self.create_engine(sample_rate=1000)
        tts.tts.return_value = np.ones(100, dtype=np.float32)

        engine.speak("Hello")

        prepared = np.concatenate(audio_output.writes).reshape(-1)
        self.assertEqual(prepared[0], 0.0)
        self.assertEqual(prepared[-1], 0.0)
        self.assertEqual(prepared[10], 1.0)

    def test_playback_reports_and_resets_output_underflow(self):
        engine, _tts, audio_output = self.create_engine()
        audio_output.write_results.append(True)

        engine.play([0.0, 0.5, 0.0])
        self.assertTrue(engine.last_playback_underrun)

        engine.play([0.0, 0.5, 0.0])
        self.assertFalse(engine.last_playback_underrun)

    def test_runtime_volume_and_speed_are_validated_and_updated(self):
        engine, tts, _ = self.create_engine()

        engine.set_volume(0.25)
        engine.set_speed(1.2)
        engine.speak("Hello")

        self.assertEqual(engine.volume, 0.25)
        tts.tts.assert_called_once_with(text="Hello", speed=1.2)
        with self.assertRaisesRegex(ValueError, "Volume"):
            engine.set_volume(2)
        with self.assertRaisesRegex(ValueError, "speed"):
            engine.set_speed(0.2)

    def test_speak_omits_speaker_and_language_for_single_speaker_model(self):
        engine, tts, _ = self.create_engine()

        engine.speak("Hello")

        tts.tts.assert_called_once_with(text="Hello")

    def test_speak_passes_configured_speaker_and_language(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Alice", "Bob"],
            is_multi_lingual=True,
            languages=["en", "de"],
            speaker="Bob",
            language="en",
        )

        engine.speak("Hello")

        tts.tts.assert_called_once_with(
            text="Hello",
            speaker="Bob",
            language="en",
        )

    def test_speak_passes_profile_options_to_synthesis(self):
        profile = get_tts_profile("natural")
        engine, tts, _ = self.create_engine(synthesis_options=profile)

        engine.speak("Hello")

        tts.tts.assert_called_once_with(text="Hello", **profile)

    def test_call_options_override_profile(self):
        engine, tts, _ = self.create_engine(
            synthesis_options={"temperature": 0.85, "speed": 0.98}
        )

        engine.speak("Hello", synthesis_options={"temperature": 0.7})

        tts.tts.assert_called_once_with(
            text="Hello",
            temperature=0.7,
            speed=0.98,
        )

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown TTS profile"):
            get_tts_profile("cinematic")

    def test_speak_clones_custom_speaker_then_reuses_cached_voice(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
            is_multi_lingual=True,
            languages=["en"],
            speaker="cloned-voice",
            language="en",
            speaker_wav="reference.ogg",
        )

        engine.speak("First phrase")
        engine.speak("Second phrase")

        self.assertEqual(
            tts.tts.call_args_list,
            [
                unittest.mock.call(
                    text="First phrase",
                    speaker="cloned-voice",
                    language="en",
                    speaker_wav="reference.ogg",
                ),
                unittest.mock.call(
                    text="Second phrase",
                    speaker="cloned-voice",
                    language="en",
                ),
            ],
        )

    def test_speak_can_clone_without_caching_under_a_speaker_id(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
            is_multi_lingual=True,
            languages=["en"],
            language="en",
        )

        engine.speak("Hello", speaker_wav="reference.ogg")

        tts.tts.assert_called_once_with(
            text="Hello",
            language="en",
            speaker_wav="reference.ogg",
        )

    def test_multilingual_model_requires_language_selection(self):
        engine, tts, audio_output = self.create_engine(
            is_multi_lingual=True,
            languages=["en", "de"],
        )

        with self.assertRaisesRegex(ValueError, "requires a language"):
            engine.speak("Hello")

        tts.tts.assert_not_called()
        self.assertFalse(audio_output.writes)

    def test_unsupported_speaker_is_rejected_before_synthesis(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Alice"],
        )

        with self.assertRaisesRegex(ValueError, "Speaker 'Bob' is not supported"):
            engine.speak("Hello", speaker="Bob")

        tts.tts.assert_not_called()

    def test_synthesis_failure_identifies_tts_stage(self):
        engine, tts, audio_output = self.create_engine()
        tts.tts.side_effect = RuntimeError("model crashed")

        with self.assertRaisesRegex(TTSSynthesisError, "model crashed"):
            engine.speak("Hello")

        self.assertFalse(audio_output.writes)

    def test_audio_failure_identifies_playback_stage(self):
        engine, _, audio_output = self.create_engine()
        audio_output.error = RuntimeError("device unavailable")

        with self.assertRaisesRegex(AudioPlaybackError, "device unavailable"):
            engine.speak("Hello")

    def test_stale_synthesis_is_discarded_before_playback(self):
        engine, tts, audio_output = self.create_engine()

        result = engine.speak("Old line", playback_guard=Mock(return_value=False))

        tts.tts.assert_called_once_with(text="Old line")
        self.assertFalse(audio_output.writes)
        self.assertFalse(result)

    def test_cancelled_preparation_never_opens_audio_output(self):
        engine, _, audio_output = self.create_engine()
        prepared = PreparedPlayback(
            [0.0, 0.5, 0.0], None, None, None, "test", generation_completed=False
        )

        outcome = engine.play_prepared(prepared)

        self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertFalse(audio_output.streams)
        self.assertFalse(audio_output.writes)

    def test_inactive_stop_does_not_claim_the_audio_output(self):
        engine, _, audio_output = self.create_engine()

        result = engine.stop()

        self.assertFalse(audio_output.writes)
        self.assertFalse(result)

    def test_stop_interrupts_only_the_active_typed_playback(self):
        entered_wait = Event()
        release_wait = Event()
        engine, _, audio_output = self.create_engine()
        audio_output.entered_write = entered_wait
        audio_output.release_write = release_wait
        outcomes = []
        thread = Thread(
            target=lambda: outcomes.append(
                engine.play_prepared(
                    PreparedPlayback(
                        [0.0, 0.5, 0.0],
                        5.0,
                        5.0,
                        "fresh-generation",
                        "live:coqui-xtts",
                    )
                )
            )
        )
        thread.start()
        self.assertTrue(entered_wait.wait(timeout=1))

        self.assertTrue(engine.stop())
        release_wait.set()
        thread.join(timeout=1)

        self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(len(audio_output.writes), 1)

    def test_stop_returns_while_live_guard_waits_for_resume(self):
        engine, _, audio_output = self.create_engine()
        guard_entered, resume, stop_returned = Event(), Event(), Event()
        outcomes = []

        def guard():
            if engine.playback_active:
                guard_entered.set()
                resume.wait(timeout=3)
            return True

        playback = Thread(
            target=lambda: outcomes.append(
                engine.play_prepared(
                    PreparedPlayback([0.0, 0.5, 0.0], None, None, None, "test"),
                    playback_guard=guard,
                )
            )
        )
        stopping = Thread(target=lambda: (engine.stop(), stop_returned.set()))
        playback.start()
        try:
            self.assertTrue(guard_entered.wait(timeout=1))
            stopping.start()
            self.assertTrue(stop_returned.wait(timeout=1))
        finally:
            resume.set()
            playback.join(timeout=2)
            if stopping.ident is not None:
                stopping.join(timeout=2)
        self.assertEqual(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertFalse(audio_output.writes)

    def test_typed_playback_keeps_synthesis_and_first_device_write_separate(self):
        clock = iter((1.0, 1.005, 1.4)).__next__
        engine, _, _audio_output = self.create_engine(clock=clock)
        prepared = PreparedPlayback(
            [0.0, 0.5, 0.0],
            125.0,
            None,
            "fresh-generation",
            "live:coqui-xtts",
        )

        outcome = engine.play_prepared(prepared)

        self.assertEqual(outcome.synthesis_ms, 125.0)
        self.assertAlmostEqual(outcome.first_audio_ms, 5.0)
        self.assertAlmostEqual(outcome.playback_ms, 400.0)

    def test_playback_failure_keeps_first_successful_write_time(self):
        audio_output = FakeAudioOutput()
        stream = FakeOutputStream(audio_output)
        stream.write = Mock(side_effect=[False, RuntimeError("second block failed")])
        audio_output.OutputStream = Mock(return_value=stream)
        clock = iter((1.0, 1.01, 1.02)).__next__
        engine, _, _ = self.create_engine(audio_output=audio_output, clock=clock)

        outcome = engine.play_prepared(
            PreparedPlayback(np.zeros(2401), None, None, None, "test")
        )

        self.assertIs(outcome.status, PlaybackStatus.FAILED)
        self.assertAlmostEqual(outcome.first_audio_ms, 10.0)
        self.assertEqual(stream.write.call_count, 2)

    def test_has_speaker_checks_model_and_newly_cached_voices(self):
        engine, _, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
        )
        engine.cached_speakers.add("Cloned")

        self.assertTrue(engine.has_speaker("Preset"))
        self.assertTrue(engine.has_speaker("Cloned"))
        self.assertFalse(engine.has_speaker("Unknown"))

    def test_has_speaker_recognizes_voice_persisted_by_coqui(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
        )
        with TemporaryDirectory() as directory:
            voice_path = Path(directory) / "Saved-clone.pth"
            tts.synthesizer.voice_dir = directory
            tts.synthesizer.tts_model.get_voices.return_value = {
                "Saved-clone": voice_path
            }

            self.assertTrue(engine.has_speaker("Saved-clone"))
            self.assertIn("Saved-clone", engine.cached_speakers)

    def test_benchmark_can_ignore_stale_persisted_voice_index(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
            persisted_voice_cache=False,
        )
        with TemporaryDirectory() as directory:
            tts.synthesizer.voice_dir = directory
            tts.synthesizer.tts_model.get_voices.return_value = {
                "Stale-clone": Path(directory) / "missing.pth"
            }

            self.assertFalse(engine.has_speaker("Stale-clone"))

        tts.synthesizer.tts_model.get_voices.assert_not_called()

    def test_persisted_voice_is_reused_without_reference_audio(self):
        engine, tts, _ = self.create_engine(
            is_multi_speaker=True,
            speakers=["Preset"],
            is_multi_lingual=True,
            languages=["en"],
            language="en",
        )
        with TemporaryDirectory() as directory:
            voice_path = Path(directory) / "Saved-clone.pth"
            tts.synthesizer.voice_dir = directory
            tts.synthesizer.tts_model.get_voices.return_value = {
                "Saved-clone": voice_path
            }

            engine.speak("Hello", speaker="Saved-clone")

        tts.tts.assert_called_once_with(
            text="Hello",
            speaker="Saved-clone",
            language="en",
        )


if __name__ == "__main__":
    unittest.main()

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.settings import AppSettings
from vntts.speech.presentation import (
    compact_runtime_label,
    engine_model_label,
    narrator_voice_label,
    playback_details,
    playback_labels,
    playback_status_label,
    readable_model_name,
    reading_policy_label,
    speech_configuration_label,
    speech_configuration_rows,
    speech_model_label,
    speech_runtime_label,
)
from vntts.voice_library import VoiceLibrary


class SpeechPresentationTest(unittest.TestCase):
    def test_model_only_label_uses_model_identity_without_backend_recommendations(self):
        self.assertEqual(
            speech_model_label("pocket-tts", "unused-model", pocket_cloning=True),
            "Pocket TTS with voice cloning",
        )
        self.assertEqual(speech_model_label("pocket-tts"), "Pocket TTS preset-only")
        with patch(
            "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
            return_value=False,
        ):
            self.assertEqual(
                speech_model_label("moss-tts", "moss-tts-local-v1.5-mlx-int8"),
                "MOSS Local v1.5 (8-bit MLX)",
            )
            self.assertEqual(speech_model_label("moss-tts", "custom/model"), "model")

    def test_zonos_uses_pinned_model_identity_and_native_automatic_voice(self):
        self.assertEqual(speech_model_label("zonos3-mini"), "ZONOS3-Mini")
        self.assertIn("Model: Zyphra/ZONOS3-Mini", engine_model_label("zonos3-mini"))
        settings = SimpleNamespace(speech_backend="zonos3-mini", tts_speaker_wav=None)
        self.assertEqual(narrator_voice_label(settings), "Automatic voice")
        settings.tts_speaker_wav = "voices/speaker.wav"
        self.assertEqual(narrator_voice_label(settings), "Reference: speaker.wav")

    @patch("sys.platform", "darwin")
    def test_fish_labels_show_selected_quantization_and_exact_repository(self):
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_IDENTITY,
            MODEL_4BIT_REPO,
            MODEL_IDENTITY,
            MODEL_REPO,
        )

        for model, bits in ((None, 8), (MODEL_REPO, 8), (MODEL_4BIT_REPO, 4)):
            with self.subTest(model=model):
                self.assertEqual(
                    speech_model_label("fish-s2-pro", model),
                    f"Fish S2 Pro ({bits}-bit)",
                )
                self.assertIn(
                    f"Model: {model or MODEL_REPO}",
                    engine_model_label("fish-s2-pro", model),
                )
        for identity, bits in ((MODEL_IDENTITY, 8), (MODEL_4BIT_IDENTITY, 4)):
            self.assertEqual(readable_model_name(identity), f"Fish S2 Pro ({bits}-bit)")

    def test_windows_live_fish_labels_do_not_relabel_recorded_mlx_audio(self):
        from vntts.release_backends import SPEECH_MODEL_LABELS
        from vntts.speech.backends.fish.model import (
            DRAMA_IDENTITY,
            DRAMA_REPO,
            MODEL_4BIT_IDENTITY,
            MODEL_GGUF,
            MODEL_GGUF_Q8,
        )

        with (
            patch("sys.platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
        ):
            for model, choice in (
                (None, MODEL_GGUF),
                (MODEL_4BIT_IDENTITY, MODEL_GGUF),
                (MODEL_GGUF_Q8, MODEL_GGUF_Q8),
            ):
                self.assertEqual(
                    speech_model_label("fish-s2-pro", model),
                    SPEECH_MODEL_LABELS[choice],
                )
                self.assertIn(
                    f"Model: {choice}", engine_model_label("fish-s2-pro", model)
                )
            self.assertEqual(
                engine_model_label("fish-s2-pro", DRAMA_IDENTITY),
                f"Engine: Fish Audio\nModel: {DRAMA_REPO}",
            )
            for identity, label in (
                (MODEL_4BIT_IDENTITY, "Fish S2 Pro (4-bit)"),
                (DRAMA_IDENTITY, "Fish Drama 3 (3-bit)"),
            ):
                recorded = playback_details(
                    f"Generated audio (line 1)\nRecorded with: fish-s2-pro; model: {identity}",
                    "Narrator",
                )
                self.assertEqual(recorded.model, label)

    def test_compact_compute_retains_device_and_cpu_fallback_warning(self):
        raw = (
            "Compute: GPU: RTX 2070 SUPER (37 GPU layers); audio model/codec: CPU; "
            "auxiliary CPU workers: 4; fallback: memory pressure"
        )
        compact = compact_runtime_label(raw)
        self.assertNotIn("layers", compact)
        self.assertNotIn("workers", compact)
        self.assertIn("RTX 2070 SUPER", compact)
        self.assertIn("codec: CPU", compact)
        self.assertIn("fallback: memory pressure", compact)

    def test_routine_playback_statuses_are_short_without_losing_route_kind(self):
        for source, expected in (
            (
                "Generated audio (line private-id)\nRecorded with: moss-tts; model: private-model; voice ID: private-voice",
                "Prepared recording",
            ),
            (
                "Original game audio (line private-id, completion 1.25s)",
                "Original game audio",
            ),
            (
                "Original game audio (line private-id, completion unavailable)",
                "Original game audio (duration unknown)",
            ),
            ("Live TTS (pocket-tts)", "New speech"),
            ("MOSS fresh generation (voice private-id)", "New speech"),
            (
                "MOSS memory cache (voice private-id)",
                "Cached speech",
            ),
            (
                "MOSS persistent cache (voice private-id)",
                "Cached speech",
            ),
        ):
            with self.subTest(source=source):
                self.assertEqual(
                    playback_status_label("Audio source for Nick: Guard: " + source),
                    "Nick: Guard: " + expected,
                )

    def test_line_information_names_voice_after_an_original_cue(self):
        self.assertEqual(
            playback_labels(
                "Original game cue (1.00s including post-roll), then Authorized live fallback (moss-tts/model)",
                "Alba",
            ),
            ("Alba", "Game sound, then new speech\nEngine: MOSS\nModel: model"),
        )

    def test_playback_status_preserves_warnings_and_unrecognized_routes(self):
        messages = (
            "Audio underrun detected; live speech prefetch disabled temporarily",
            "Auto advance paused: source-audio completion is unavailable",
            "Audio source for Narrator: Authorized live fallback (moss-tts/model)",
            "Audio source for Narrator: Waiting for prepared audio (line private-id)",
            "Audio source for Narrator: Authorized silent audio event omission",
            "Audio source for Narrator: Original game audio (line private-id, completion unavailable) - check audio",
            "Audio source for Narrator: Original game cue (1.00s including post-roll), then Authorized live fallback (moss-tts/model)",
            "Audio source for Narrator: unknown route details",
            "Audio source for Narrator: Generated audio failed to load",
            "Audio source for Narrator: Generated audio (line private-id)\nRecorded with: moss-tts\nWarning: audio incomplete",
            "",
        )
        for message in messages:
            with self.subTest(message=message):
                self.assertEqual(playback_status_label(message), message)

    def test_live_voice_keeps_variant_and_hides_only_explicit_internal_identity(self):
        voice, _ = playback_labels(
            "MOSS live", "Rhiannon (child); voice ID: private-id"
        )
        self.assertEqual(voice, "Rhiannon (child)")
        self.assertEqual(playback_labels("MOSS live", "Rhiannon (child)")[0], voice)

    def test_candidate_identity_is_readable_across_configuration_and_playback(self):
        identity = "a" * 64
        diagnostic = f"Player candidate Centurion {identity[:12]}; voice ID: player-candidate:{identity}"
        settings = AppSettings(speech_backend="moss-tts")
        self.assertEqual(
            speech_configuration_rows(settings, narrator=diagnostic)[0],
            ("Narrator", "Centurion"),
        )
        summary = speech_configuration_label(settings, narrator=diagnostic)
        self.assertIn("Narrator voice: Centurion", summary)
        self.assertNotIn("Player candidate", summary)
        self.assertNotIn(identity, summary)
        self.assertEqual(playback_labels("MOSS live", diagnostic)[0], "Centurion")
        recorded = (
            "Generated audio (line 1)\nRecorded with: moss-tts; source voice: "
            + diagnostic
        )
        self.assertEqual(
            playback_labels(recorded, "Different live narrator")[0], "Centurion"
        )

    def test_voice_display_preserves_custom_names_and_unproven_candidate_names(self):
        candidate_name = "Player candidate My custom voice aaaaaaaaaaaa"
        for name, identity in (
            ("Rhiannon (child)", "imported-voice"),
            ("Alba", "alba"),
            (candidate_name, "custom-id"),
            (candidate_name, "player-candidate:" + "b" * 64),
            (candidate_name, "player-candidate:not-a-digest"),
        ):
            with self.subTest(name=name, identity=identity):
                self.assertEqual(
                    playback_labels("MOSS live", name + "; voice ID: " + identity)[0],
                    name,
                )
        self.assertEqual(
            playback_labels("MOSS live", candidate_name)[0], candidate_name
        )

    def test_live_tts_is_new_speech_with_engine_kept_in_playback_details(self):
        for backend in (
            "pocket-tts",
            "coqui-xtts",
            "chatterbox-nano",
            "qwen-tts",
            "moss-tts",
            "moss-tts-delay",
            "custom-engine",
        ):
            with self.subTest(backend=backend):
                self.assertEqual(
                    playback_details(f"Live TTS ({backend})", "Alba").source,
                    "New speech",
                )

    def test_moss_cache_is_not_presented_as_new_speech(self):
        for cache in ("memory cache", "persistent cache"):
            with self.subTest(cache=cache):
                self.assertEqual(
                    playback_details(f"MOSS {cache} (voice Alba)", "Alba").source,
                    "Cached speech",
                )
        self.assertEqual(
            playback_labels("MOSS fresh generation (voice Alba)", "Alba"),
            ("Alba", "New speech\nEngine: MOSS"),
        )

    def test_saved_voice_identity_is_separate_from_live_defaults_and_hashes(self):
        source = (
            "Generated audio (line opaque-id)\nRecorded with: moss-tts; "
            "model: openmoss-cpp:sha256:"
            + "a" * 64
            + "; voice role: Aderyn; source voice: Rhiannon (child); voice ID: voice-123"
        )
        voice, label = playback_labels(source, "Alba")
        self.assertEqual(voice, "Rhiannon (child)")
        self.assertTrue(label.startswith("Prepared recording\n"))
        self.assertNotIn("sha256", label)
        self.assertNotIn("opaque-id", label)
        self.assertNotIn("Alba", label)
        self.assertIn(
            "not recorded", playback_labels("Generated audio (line 1)", "Alba")[0]
        )

    def test_recorded_playback_fields_use_only_recorded_identity(self):
        details = playback_details(
            "Generated audio (line private-id)\nRecorded with: moss-tts; "
            "model: custom/recorded-model; source voice: Rhiannon (child); voice ID: id",
            "Alba",
        )
        self.assertEqual(details.voice, "Rhiannon (child)")
        self.assertEqual(details.source, "Prepared recording")
        self.assertEqual(details.engine, "MOSS")
        self.assertEqual(details.model, "recorded-model")
        for source in (
            "Generated audio (line private-id)",
            "Generated audio (line private-id)\nRecorded with: engine not recorded; "
            "model: not recorded; source voice: unknown (not recorded)",
        ):
            with self.subTest(source=source):
                details = playback_details(source, "Alba")
                self.assertNotEqual(details.voice, "Alba")
                self.assertIsNone(details.engine)
                self.assertIsNone(details.model)

    def test_original_cached_and_live_routes_do_not_invent_a_model(self):
        for source, expected_source, expected_engine in (
            ("Original game audio (line private-id)", "Original game audio", None),
            ("MOSS memory cache (voice private-id)", "Cached speech", "MOSS"),
            ("MOSS persistent cache (voice private-id)", "Cached speech", "MOSS"),
            ("MOSS fresh generation (voice private-id)", "New speech", "MOSS"),
            ("Live TTS (pocket-tts)", "New speech", "Pocket TTS"),
        ):
            with self.subTest(source=source):
                details = playback_details(source, "Alba")
                self.assertEqual(details.source, expected_source)
                self.assertEqual(details.engine, expected_engine)
                self.assertIsNone(details.model)

    def test_game_cue_keeps_the_following_recording_provenance(self):
        details = playback_details(
            "Original game cue (1.00s including post-roll), then "
            "Generated audio (line private-id)\nRecorded with: pocket-tts; "
            "model: recorded-model; source voice: Alba",
            "Different live narrator",
        )
        self.assertEqual(details.voice, "Alba")
        self.assertEqual(details.source, "Game sound, then prepared recording")
        self.assertEqual(details.engine, "Pocket TTS")
        self.assertEqual(details.model, "recorded-model")

    def test_compact_model_identity_keeps_exact_version_in_details(self):
        model = "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8"
        with patch(
            "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
            return_value=False,
        ):
            label = speech_model_label("moss-tts", model)
            self.assertIn("8-bit MLX", label)
            self.assertNotIn("shraey/", label)
            self.assertIn(model, engine_model_label("moss-tts", model))

    def test_snapshot_paths_show_the_model_and_keep_exact_path_in_details(self):
        model = (
            "/cache/models--shraey--MOSS-TTS-Local-Transformer-v1.5-MLX-int8/"
            "snapshots/" + "a" * 40
        )
        for path in (model, model.replace("/", "\\") + "\\"):
            with self.subTest(path=path):
                self.assertEqual(readable_model_name(path), "Local v1.5 (8-bit MLX)")
        with patch(
            "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
            return_value=False,
        ):
            self.assertIn(model, engine_model_label("moss-tts", model))
        self.assertEqual(readable_model_name("/custom/snapshots/model"), "model")
        self.assertEqual(readable_model_name("/models--org--/snapshots/rev"), "rev")

    def test_compute_reports_actual_runtime_and_never_guesses_from_settings(self):
        backend = SimpleNamespace(runtime_status="GPU: RTX 2070 SUPER; auxiliary: CPU")
        self.assertIn("GPU: RTX 2070 SUPER", speech_runtime_label(backend))
        wrapped = Mock(spec=GeneratedAudioFallbackBackend, live_backend=backend)
        self.assertEqual(speech_runtime_label(wrapped), speech_runtime_label(backend))
        backend.runtime_status = None
        backend.device = "cuda"
        self.assertIn("not running", speech_runtime_label(backend))
        del backend.runtime_status
        self.assertIn("unknown", speech_runtime_label(backend))
        self.assertIn("not loaded", speech_runtime_label(None))
        backend.health = {"device": "cuda", "accelerator": {"name": "RTX 2070 SUPER"}}
        backend.process = Mock()
        backend.process.poll.return_value = None
        self.assertEqual(
            speech_runtime_label(backend), "Compute: CUDA (RTX 2070 SUPER)"
        )
        for health, label in (
            (
                {"device": "metal", "accelerator": {"name": "Test chip"}},
                "Compute: METAL (Test chip)",
            ),
            ({"device": "metal"}, "Compute: METAL"),
            ({"device": "cpu"}, "Compute: CPU"),
        ):
            with self.subTest(health=health):
                backend.health = health
                self.assertEqual(speech_runtime_label(backend), label)
        backend.process.poll.return_value = 1
        self.assertIn("not running", speech_runtime_label(backend))

    def test_default_and_explicit_voice_are_the_same_across_journeys(self):
        self.assertIn("Narrator voice: Alba", speech_configuration_label(AppSettings()))
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        voices = VoiceLibrary(Path(directory.name) / "voices")
        voices.select("Narrator", route="voice", source_id="character:centurion")
        settings = AppSettings(
            speech_backend="moss-tts",
            tts_model="my-model.gguf",
        )
        self.assertEqual(narrator_voice_label(settings, voices), "Centurion")
        self.assertIn("Model: my-model.gguf", speech_configuration_label(settings))
        self.assertIn(
            "Configured model: my-model.gguf", speech_configuration_label(settings)
        )
        self.assertNotIn(
            "irrelevant-xtts", engine_model_label("pocket-tts", "irrelevant-xtts")
        )
        self.assertIn(
            "voice cloning", engine_model_label("pocket-tts", pocket_cloning=True)
        )

    def test_moss_model_label_matches_native_selection_without_loading_files(self):
        with (
            patch.dict(
                os.environ, {"VNTTS_MOSS_CPP_EXECUTABLE": "", "VNTTS_MOSS_GGUF": ""}
            ),
            patch("sys.platform", "win32"),
        ):
            for model in (None, "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8"):
                self.assertEqual(
                    speech_model_label("moss-tts", model),
                    "MOSS Local v1.5 (8-bit GGUF)",
                )
                self.assertIn(
                    "Model: moss-tts-local-1.5-q8_0.gguf",
                    engine_model_label("moss-tts", model),
                )
            self.assertIn(
                "Model: custom.gguf",
                engine_model_label("moss-tts", "/models/custom.gguf"),
            )
        with (
            patch.dict(
                os.environ, {"VNTTS_MOSS_CPP_EXECUTABLE": "", "VNTTS_MOSS_GGUF": ""}
            ),
            patch("sys.platform", "darwin"),
            patch("platform.machine", return_value="arm64"),
        ):
            self.assertIn("shraey/MOSS", engine_model_label("moss-tts"))
            self.assertIn(
                "Model: custom/mlx", engine_model_label("moss-tts", "custom/mlx")
            )
            self.assertIn(
                "Model: custom.gguf",
                engine_model_label("moss-tts", "/models/custom.gguf"),
            )

    def test_reading_policy_discloses_saved_audio_and_override(self):
        settings = AppSettings(
            generated_audio_manifest="saved.json",
            audio_source_policy="prefer-generated",
        )
        self.assertIn("Play prepared recordings", reading_policy_label(settings))
        self.assertIn("TTS is used for missing audio", reading_policy_label(settings))
        self.assertEqual(
            reading_policy_label(settings.updated(generated_audio_manifest=None)),
            reading_policy_label(settings),
        )
        self.assertIn(
            "bypassed",
            reading_policy_label(settings.updated(audio_source_policy="live-tts-only")),
        )
        self.assertIn(
            "Narrator override",
            reading_policy_label(settings.updated(force_live_narrator=True)),
        )

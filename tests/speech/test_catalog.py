import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts.huggingface_assets import SnapshotSize
from vntts.release_backends import POCKET_18M_MODEL
from vntts.speech.catalog import (
    CHATTERBOX_REPO,
    DEFAULT_FISH,
    DEFAULT_MOSS,
    cached_chatterbox_model,
    configured_speech_ready,
    configured_speech_removable,
    prepare_configured_speech,
    remove_configured_speech,
    speech_catalog_entries,
    speech_model_details,
    speech_model_throughput,
)
from vntts.speech.errors import TTSConfigurationError


class SpeechCatalogTest(unittest.TestCase):
    def test_catalogue_import_works_in_an_isolated_mlx_worker(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "sys.modules['pynput'] = sys.modules['soundfile'] = None\n"
                "import vntts.speech.catalog\n",
            ],
            check=True,
            capture_output=True,
        )

    def setUp(self):
        self.local = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ, {"HF_HOME": str(self.local / "models" / "huggingface")}
            )
        )
        self.enterContext(
            patch(
                "vntts.speech.catalog.get_local_data_directory", return_value=self.local
            )
        )
        self.enterContext(
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            )
        )

    def model(self, name, config=None):
        path = self.local / name
        path.mkdir()
        (path / "config.json").write_text(
            json.dumps(config or {"model_type": "moss"}), encoding="utf-8"
        )
        (path / "model.safetensors").write_bytes(b"weights")
        return path

    def test_catalogue_uses_concrete_live_and_offline_overrides_and_excludes_ocr(self):
        settings = SimpleNamespace(
            speech_backend="coqui-xtts",
            tts_model="custom-xtts",
            offline_speech_backend="moss-tts",
            offline_tts_model="custom-moss",
        )
        entries = speech_catalog_entries(settings)
        self.assertEqual(entries["coqui-xtts"][1], "custom-xtts")
        self.assertEqual(entries["moss-tts"][1], "custom-moss")
        self.assertNotIn("story-ocr", entries)
        settings.speech_backend = settings.offline_speech_backend = "pocket-tts"
        self.assertIsNone(speech_catalog_entries(settings)["pocket-tts"][1])
        with patch(
            "vntts.speech.catalog.packaged_speech_backend_available",
            side_effect=lambda backend: backend == "pocket-tts",
        ):
            self.assertEqual(
                speech_catalog_entries(),
                {
                    "pocket-tts": ("Pocket TTS", None),
                    POCKET_18M_MODEL: ("Pocket TTS 18M", POCKET_18M_MODEL),
                },
            )

    def test_speech_details_compare_voice_capabilities(self):
        from vntts.voices import pocket_tts_preset_voices

        expected = {
            "pocket-tts": (
                f"{len(pocket_tts_preset_voices)} voices",
                "Optional download",
            ),
            "coqui-xtts": ("58 voices", "Included"),
            "chatterbox-nano": ("1 narrator", "Included"),
            "qwen-tts": ("None", "Included"),
            "moss-tts": ("None", "Included"),
        }
        for backend, voices in expected.items():
            with self.subTest(backend=backend):
                details = speech_model_details(backend, None)
                self.assertEqual(
                    (details.built_in_voices, details.voice_cloning), voices
                )
                self.assertTrue(details.languages)
                self.assertTrue(details.hardware)
                self.assertTrue(details.size.startswith("~"))
                self.assertIsNone(details.custom_model)

    def test_zonos_details_have_measured_memory(self):
        details = speech_model_details("zonos3-mini", None)
        self.assertEqual(details.languages, "English")
        self.assertEqual(details.hardware, "Apple Silicon (Metal)")
        self.assertEqual(details.built_in_voices, "None")
        self.assertEqual(details.voice_cloning, "Included")
        self.assertIn("automatically", details.voice_notes)
        self.assertEqual(details.memory.loaded_gib, 1.49)
        self.assertIn("4.25 GiB", details.memory.source)

    def test_mac_clone_benchmark_applies_only_to_the_measured_models_and_platform(self):
        variants = (
            ("pocket-tts", None),
            ("pocket-tts", POCKET_18M_MODEL),
            ("zonos3-mini", None),
            ("moss-tts", DEFAULT_MOSS),
        )
        for backend, model in variants:
            with self.subTest(backend=backend, model=model):
                with (
                    patch.object(sys, "platform", "darwin"),
                    patch("platform.machine", return_value="arm64"),
                ):
                    speed = speech_model_throughput(backend, model)
                    self.assertGreater(speed.seconds_per_audio_minute, 0)
                    self.assertEqual(speed.hardware, "Apple M3 Pro, 36 GB")
                    self.assertIn("three cloned voices", speed.voice)
                with patch.object(sys, "platform", "win32"):
                    self.assertIsNone(speech_model_throughput(backend, model))
        with patch.object(sys, "platform", "darwin"):
            self.assertIsNone(speech_model_throughput("moss-tts", "custom/model"))

    def test_zonos_ready_requires_runtime_and_verified_local_files(self):
        from vntts.speech.backends.zonos.model import MODEL_REPO
        from vntts.speech.catalog import _record_path

        with (
            patch(
                "vntts.speech.worker.runtime.resolve_speech_runtime_paths"
            ) as runtime,
            patch(
                "vntts.speech.backends.zonos.model.zonos_files_match_record",
                return_value=True,
            ) as matches,
        ):
            self.assertFalse(configured_speech_ready("zonos3-mini"))
            record = _record_path(MODEL_REPO)
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text('{"digest": [1, 2, 3]}', encoding="utf-8")
            self.assertTrue(configured_speech_ready("zonos3-mini"))
            runtime.assert_called_with("zonos3-mini")
            matches.assert_called_once_with({"digest": [1, 2, 3]})
            matches.return_value = False
            self.assertFalse(configured_speech_ready("zonos3-mini"))
            runtime.side_effect = TTSConfigurationError("missing runtime")
            self.assertFalse(configured_speech_ready("zonos3-mini"))

    def test_zonos_prepare_is_explicit_and_checks_final_readiness(self):
        cancelled, progress = Event(), Mock()
        with (
            patch("vntts.runtime_installation.ensure_speech_runtime") as runtime,
            patch("vntts.speech.backends.zonos.model.zonos_model_files") as files,
            patch("vntts.speech.catalog.configured_speech_ready", return_value=True),
        ):
            prepare_configured_speech("zonos3-mini", None, cancelled, progress)
            self.assertEqual(runtime.call_args.args, ("zonos3-mini",))
            self.assertIs(runtime.call_args.kwargs["cancellation"], cancelled)
            files.assert_called_once_with(
                allow_download=True,
                cancellation=cancelled,
                progress=progress,
                verified={},
            )

    def test_custom_model_does_not_inherit_default_capabilities(self):
        for backend in ("coqui-xtts", "moss-tts"):
            with self.subTest(backend=backend):
                details = speech_model_details(backend, "custom/model")
                self.assertEqual(details.custom_model, "custom/model")
                self.assertEqual(details.languages, "Unknown")
                self.assertEqual(details.size, "Unknown")
                self.assertEqual(details.built_in_voices, "Unknown")
                self.assertEqual(details.voice_cloning, "Unknown")
                self.assertTrue(details.hardware)
                self.assertIsNone(details.memory)

    def test_memory_estimates_are_specific_to_the_runtime(self):
        with patch("vntts.speech.catalog.sys", SimpleNamespace(platform="darwin")):
            memory = speech_model_details("qwen-tts", None).memory
            assert memory is not None
            self.assertEqual(memory.pool, "unified memory")
        with (
            patch("vntts.speech.catalog.sys", SimpleNamespace(platform="win32")),
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=True),
        ):
            memory = speech_model_details("qwen-tts", None).memory
            assert memory is not None
            self.assertEqual(memory.pool, "VRAM")
            self.assertIsNone(speech_model_details("moss-tts", None).memory)

    def test_moss_needs_both_model_and_codec_without_downloading(self):
        codec = self.model("codec", {"encoder_kwargs": {}, "decoder_kwargs": {}})
        model = self.model(
            "model", {"audio_tokenizer_pretrained_name_or_path": str(codec)}
        )
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=False),
            patch("vntts.speech.worker.runtime.resolve_speech_runtime_paths"),
            patch("vntts.speech.catalog._prepare_remote") as download,
        ):
            self.assertTrue(configured_speech_ready("moss-tts", str(model)))
            (codec / "model.safetensors").unlink()
            self.assertFalse(configured_speech_ready("moss-tts", str(model)))
            download.assert_not_called()

    def test_moss_missing_shard_and_runtime_are_not_ready(self):
        model = self.model("model")
        (model / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "missing.safetensors"}})
        )
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=False),
            patch("vntts.speech.worker.runtime.resolve_speech_runtime_paths"),
        ):
            self.assertFalse(configured_speech_ready("moss-tts", str(model)))
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=False),
            patch(
                "vntts.speech.worker.runtime.resolve_speech_runtime_paths",
                side_effect=TTSConfigurationError("missing runtime"),
            ),
        ):
            self.assertFalse(configured_speech_ready("moss-tts", DEFAULT_MOSS))

    def test_moss_install_prepares_configured_codec_and_checks_readiness(self):
        model = self.model(
            "model", {"audio_tokenizer_pretrained_name_or_path": "example/codec"}
        )
        cancel, progress = Event(), Mock()
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=False),
            patch("vntts.runtime_installation.ensure_speech_runtime"),
            patch(
                "vntts.speech.catalog._prepare_remote", return_value=model
            ) as download,
            patch("vntts.speech.catalog.configured_speech_ready", return_value=True),
        ):
            prepare_configured_speech("moss-tts", DEFAULT_MOSS, cancel, progress)
            self.assertEqual(
                [call.args[0] for call in download.call_args_list],
                [DEFAULT_MOSS, "example/codec"],
            )

    def test_chatterbox_install_requires_existing_runtime_before_downloading(self):
        with (
            patch("vntts.speech.catalog.uses_chatterbox_mlx", return_value=False),
            patch(
                "vntts.speech.worker.runtime.resolve_speech_runtime_paths",
                side_effect=TTSConfigurationError("Install the locked runtime"),
            ),
            patch("vntts.speech.catalog._prepare_remote") as download,
        ):
            with self.assertRaisesRegex(TTSConfigurationError, "locked runtime"):
                prepare_configured_speech("chatterbox-nano", None, Event(), Mock())
            download.assert_not_called()

    def test_chatterbox_cached_files_are_complete_pinned_and_found_in_existing_cache(
        self,
    ):
        from vntts.speech.catalog import PINNED_FILES, PINNED_REVISIONS

        expected = {
            name: 7
            for name in PINNED_FILES[CHATTERBOX_REPO]
            if name != "s3gen.safetensors"
        }
        cache = self.local / "existing-cache"
        model = (
            cache
            / "models--ResembleAI--chatterbox-nano/snapshots"
            / PINNED_REVISIONS[CHATTERBOX_REPO]
        )
        model.mkdir(parents=True)
        for name in expected:
            (model / name).write_bytes(b"present")
        with (
            patch(
                "vntts.speech.backends.model_cache.cache_roots", return_value=(cache,)
            ),
            patch.dict(
                "vntts.speech.catalog.PINNED_FILES", {CHATTERBOX_REPO: expected}
            ),
            patch(
                "vntts.speech.catalog.CHATTERBOX_CONDITIONALS_SHA256",
                hashlib.sha256(b"present").hexdigest(),
            ),
            patch("vntts.speech.worker.runtime.resolve_speech_runtime_paths"),
            patch(
                "vntts.speech.catalog.inspect_snapshot",
                side_effect=AssertionError("No metadata requests"),
            ),
        ):
            self.assertEqual(cached_chatterbox_model(), model)
            self.assertTrue(configured_speech_ready("chatterbox-nano"))
            (model / "conds.pt").write_bytes(b"changed")
            self.assertIsNone(cached_chatterbox_model())
            self.assertFalse(configured_speech_ready("chatterbox-nano"))

    def test_chatterbox_apple_setup_prepares_runtime_and_reuses_cached_weights(self):
        cancel, progress = Event(), Mock()
        with (
            patch("vntts.speech.catalog.uses_chatterbox_mlx", return_value=True),
            patch("vntts.runtime_installation.ensure_speech_runtime") as prepare,
            patch(
                "vntts.speech.catalog.cached_chatterbox_model", return_value=self.local
            ),
            patch("vntts.speech.catalog._prepare_remote") as download,
            patch("vntts.speech.catalog.configured_speech_ready", return_value=True),
        ):
            prepare_configured_speech("chatterbox-nano", None, cancel, progress)
            self.assertEqual(prepare.call_args.args, ("chatterbox-nano",))
            self.assertIs(prepare.call_args.kwargs["cancellation"], cancel)
            download.assert_not_called()

    def test_chatterbox_download_size_and_progress_exclude_unused_vocoder(self):
        from vntts.speech.catalog import _prepare_remote

        with (
            patch("vntts.speech.catalog.inspect_snapshot") as inspect,
            patch("vntts.model_download_worker.download_model_snapshot") as download,
            patch(
                "vntts.speech.catalog.cached_chatterbox_model", return_value=self.local
            ),
        ):
            self.assertEqual(
                _prepare_remote(CHATTERBOX_REPO, Event(), Mock(), whole_model=True),
                self.local,
            )
        files = download.call_args.kwargs["allow_patterns"]
        self.assertEqual(inspect.call_args.kwargs["allow_patterns"], files)
        self.assertIn("s3gen_meanflow.safetensors", files)
        self.assertNotIn("s3gen.safetensors", files)
        self.assertEqual(speech_model_details("chatterbox-nano", None).size, "~1.9 GB")

    def test_chatterbox_apple_details_do_not_reuse_cpu_measurements(self):
        with (
            patch.object(sys, "platform", "darwin"),
            patch("platform.machine", return_value="arm64"),
        ):
            details = speech_model_details("chatterbox-nano", None)
            self.assertEqual(details.hardware, "Apple Silicon (Metal)")
            self.assertEqual(details.memory.pool, "unified memory")
            self.assertIn("Apple M3 Pro", details.memory.source)
            speed = speech_model_throughput("chatterbox-nano", None)
            self.assertEqual(speed.seconds_per_audio_minute, 15.6)
            self.assertEqual(speed.hardware, "Apple M3 Pro, 36 GB")
            self.assertIn("three cloned voices", speed.voice)
        with (
            patch.object(sys, "platform", "darwin"),
            patch("platform.machine", return_value="x86_64"),
        ):
            self.assertEqual(
                speech_model_details("chatterbox-nano", None).memory.pool, "RAM (CPU)"
            )
            self.assertEqual(
                speech_model_throughput(
                    "chatterbox-nano", None
                ).seconds_per_audio_minute,
                31.7,
            )
        with patch.object(sys, "platform", "win32"):
            self.assertIsNone(speech_model_throughput("chatterbox-nano", None))

    def test_fish_checks_metadata_with_the_same_login_as_other_hub_models(self):
        from vntts.speech.catalog import _prepare_remote

        for source in (DEFAULT_FISH, "example/new-model"):
            with (
                self.subTest(source=source),
                patch(
                    "vntts.huggingface_auth.hub_download_token",
                    return_value="active-login",
                ),
                patch("huggingface_hub.HfApi") as api,
                patch(
                    "vntts.speech.catalog.inspect_snapshot",
                    return_value=SnapshotSize("a" * 40, 8, 0, 8, 1, 0),
                ) as inspect,
                patch(
                    "vntts.model_download_worker.download_model_snapshot"
                ) as download,
                patch(
                    "vntts.speech.catalog.cached_remote_model", return_value=self.local
                ),
            ):
                api.return_value.model_info.return_value.sha = "a" * 40
                _prepare_remote(source, Event(), Mock())
                self.assertEqual(inspect.call_args.kwargs["token"], "active-login")
                self.assertNotIn("token", download.call_args.kwargs)
                if source == DEFAULT_FISH:
                    api.assert_not_called()
                else:
                    api.assert_called_once_with(token="active-login")

    def test_fish_metrics_match_the_same_pinned_weights(self):
        with patch.object(sys, "platform", "darwin"):
            speed = speech_model_throughput("fish-s2-pro", DEFAULT_FISH)
            self.assertEqual(speed.seconds_per_audio_minute, 128.0)
            self.assertEqual(speech_model_throughput("fish-s2-pro", None), speed)
            self.assertEqual(
                speech_model_throughput("fish-s2-pro", "local-weights"), speed
            )
            details = speech_model_details("fish-s2-pro", None)
            self.assertEqual(details.hardware, "Apple Silicon (MLX)")
            self.assertEqual(details.memory.loaded_gib, 7.4)
            self.assertEqual(details.memory.pool, "unified memory")

    def test_fish_windows_details_do_not_reuse_apple_memory_or_throughput(self):
        with (
            patch.object(sys, "platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
        ):
            details = speech_model_details("fish-s2-pro", None)
            self.assertEqual(details.hardware, "NVIDIA CUDA (audio.cpp)")
            self.assertIsNone(details.memory)
            self.assertIsNone(speech_model_throughput("fish-s2-pro", DEFAULT_FISH))
            self.assertEqual(details.attribution, "Built with Fish Audio")

    def test_native_managed_truncated_weights_are_unavailable(self):
        from vntts.speech.backends.moss.cpp_installation import MODEL_REVISION, MODELS

        native = self.local / "models" / "moss-cpp"
        directory = native / MODEL_REVISION
        directory.mkdir(parents=True)
        weights = [directory / name for name, _checksum, _size in MODELS]
        for path in weights:
            path.write_bytes(b"truncated")
        server = native / "server.exe"
        server.write_bytes(b"server")
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=True),
            patch(
                "vntts.speech.catalog.moss_cpp_paths", return_value=(server, *weights)
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.installation_root",
                return_value=native,
            ),
        ):
            self.assertFalse(configured_speech_ready("moss-tts"))

    def test_bundled_codec_is_recognized_by_its_real_configuration(self):
        model = self.model("model")
        codec = model / "audio_tokenizer"
        codec.mkdir()
        (codec / "config.json").write_text(
            json.dumps({"encoder_kwargs": {}, "decoder_kwargs": {}})
        )
        (codec / "model.safetensors").write_bytes(b"codec")
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=False),
            patch("vntts.speech.worker.runtime.resolve_speech_runtime_paths"),
        ):
            self.assertTrue(configured_speech_ready("moss-tts", str(model)))

    def test_coqui_remove_preserves_voice_cache_and_other_user_files(self):
        from vntts.model_assets import ModelAssetManager
        from vntts.speech.catalog import DEFAULT_XTTS

        assets = ModelAssetManager(storage_root=self.local / "models")
        directory = assets.model_path(DEFAULT_XTTS)
        directory.mkdir(parents=True)
        (directory / "model.pth").write_bytes(b"model")
        (directory / "config.json").write_bytes(b"config")
        (directory / "model.pth.part").write_bytes(b"partial")
        voices = directory / "voices"
        voices.mkdir()
        voice = voices / "saved-voice.pth"
        voice.write_bytes(b"user voice")
        user_file = directory / "notes.txt"
        user_file.write_text("keep")
        with patch("vntts.speech.catalog.ModelAssetManager", return_value=assets):
            self.assertTrue(configured_speech_removable("coqui-xtts"))
            remove_configured_speech("coqui-xtts")
        self.assertTrue(voice.is_file())
        self.assertTrue(user_file.is_file())
        self.assertFalse((directory / "model.pth").exists())
        self.assertFalse((directory / "model.pth.part").exists())

    def test_remote_removal_display_uses_cheap_eligibility(self):
        from vntts.speech.catalog import PINNED_REVISIONS

        with (
            patch(
                "vntts.model_catalog_assets.managed_model_removable", return_value=True
            ) as eligible,
            patch(
                "huggingface_hub.scan_cache_dir",
                side_effect=AssertionError("No display scan"),
            ),
        ):
            self.assertTrue(configured_speech_removable("chatterbox-nano"))
            self.assertEqual(
                eligible.call_args.kwargs["snapshots"],
                {(CHATTERBOX_REPO, PINNED_REVISIONS[CHATTERBOX_REPO])},
            )

    def test_native_removal_preserves_explicit_model_and_executable(self):
        from vntts.speech.backends.moss.cpp_installation import MODEL_REVISION, MODELS

        native = self.local / "models" / "moss-cpp"
        directory = native / MODEL_REVISION
        directory.mkdir(parents=True)
        weights = [directory / name for name, _checksum, _size in MODELS]
        for path in weights:
            path.write_bytes(b"owned weights")
        server = native / "server.exe"
        server.write_bytes(b"server")
        with (
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=True),
            patch(
                "vntts.speech.backends.moss.cpp_installation.installation_root",
                return_value=native,
            ),
        ):
            self.assertFalse(configured_speech_removable("moss-tts", str(weights[0])))
            self.assertTrue(configured_speech_removable("moss-tts"))
            remove_configured_speech("moss-tts")
        self.assertTrue(server.exists())
        self.assertFalse(any(path.exists() for path in weights))

    def test_previous_matching_pinned_snapshot_is_usable_without_app_metadata(self):
        from vntts.speech.catalog import PINNED_REVISIONS, cached_remote_model

        shared = self.local / "shared-hub"
        snapshot = (
            shared
            / f"models--{CHATTERBOX_REPO.replace('/', '--')}"
            / "snapshots"
            / PINNED_REVISIONS[CHATTERBOX_REPO]
        )
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"existing weights")
        expected = {CHATTERBOX_REPO: {"model.safetensors": len(b"existing weights")}}
        with (
            patch(
                "vntts.speech.backends.model_cache.cache_roots", return_value=(shared,)
            ),
            patch(
                "vntts.speech.catalog.inspect_snapshot",
                side_effect=FileNotFoundError("No old metadata"),
            ),
            patch("vntts.speech.catalog.PINNED_FILES", expected),
            patch("huggingface_hub.HfApi") as api,
        ):
            self.assertEqual(cached_remote_model(CHATTERBOX_REPO), snapshot)
            (snapshot / "model.safetensors").write_bytes(b"truncated")
            self.assertIsNone(cached_remote_model(CHATTERBOX_REPO))
            api.assert_not_called()

    def test_mlx_install_patterns_include_runtime_required_formats(self):
        from vntts.speech.catalog import MODEL_PATTERNS

        for pattern in ("*.py", "*.tiktoken", "*.jsonl", "*.yaml", "*.npz", "*.pth"):
            self.assertIn(pattern, MODEL_PATTERNS)

    def test_cached_model_inspection_is_pinned_local_and_never_downloads(self):
        from vntts.speech.catalog import PINNED_REVISIONS, cached_remote_model

        with patch(
            "vntts.speech.catalog.inspect_snapshot",
            return_value=SnapshotSize(PINNED_REVISIONS[CHATTERBOX_REPO], 1, 1, 0, 1, 1),
        ) as inspect:
            self.assertIsNotNone(cached_remote_model(CHATTERBOX_REPO))
            self.assertTrue(inspect.call_args.kwargs["local_files_only"])
            self.assertEqual(
                inspect.call_args.kwargs["revision"], PINNED_REVISIONS[CHATTERBOX_REPO]
            )

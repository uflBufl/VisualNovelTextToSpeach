import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICE,
    FISH_GGUF_Q8_CHOICE,
    SPEECH_MODEL_LABELS,
    speech_model_choice,
    speech_model_selection,
)
from vntts.settings import AppSettings, load_app_settings
from vntts.speech.backends.fish.model import (
    MODEL_4BIT_IDENTITY,
    MODEL_4BIT_REPO,
    MODEL_GGUF,
    MODEL_GGUF_IDENTITY,
    MODEL_GGUF_Q8,
    MODEL_GGUF_Q8_IDENTITY,
    MODEL_IDENTITY,
    fish_assets_size,
    fish_gguf_requested,
    fish_model_bits,
    fish_model_identity,
    fish_model_snapshots,
    fish_model_source,
)
from vntts.speech.catalog import (
    configured_speech_ready,
    configured_speech_removable,
    prepare_configured_speech,
    remove_configured_speech,
    speech_catalog_entries,
    speech_model_details,
    speech_model_throughput,
)
from vntts.speech.presentation import readable_model_name


class FishGgufCatalogTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_choice_and_cache_identity_distinguish_gguf_from_both_mlx_models(self):
        for choice, model, identity, bits in (
            (FISH_GGUF_CHOICE, MODEL_GGUF, MODEL_GGUF_IDENTITY, 4),
            (FISH_GGUF_Q8_CHOICE, MODEL_GGUF_Q8, MODEL_GGUF_Q8_IDENTITY, 8),
        ):
            self.assertEqual(
                speech_model_selection(choice, MODEL_4BIT_REPO), ("fish-s2-pro", model)
            )
            self.assertIn(f"{bits}-bit", SPEECH_MODEL_LABELS[choice])
            for source in (model, identity):
                with self.subTest(source=source):
                    self.assertTrue(fish_gguf_requested(source))
                    self.assertEqual(fish_model_source(source), model)
                    self.assertEqual(fish_model_identity(source), identity)
                    self.assertEqual(fish_model_bits(source), bits)
                    self.assertFalse(fish_model_snapshots(source))
                    self.assertEqual(speech_model_choice("fish-s2-pro", source), choice)
                    self.assertEqual(
                        readable_model_name(source), SPEECH_MODEL_LABELS[choice]
                    )
                    self.assertIsNone(speech_model_throughput("fish-s2-pro", source))
        self.assertNotEqual(MODEL_GGUF_IDENTITY, MODEL_GGUF_Q8_IDENTITY)
        for source in (MODEL_IDENTITY, MODEL_4BIT_IDENTITY, MODEL_4BIT_REPO, None):
            self.assertFalse(fish_gguf_requested(source))
            self.assertNotIn(
                fish_model_identity(source),
                (MODEL_GGUF_IDENTITY, MODEL_GGUF_Q8_IDENTITY),
            )

    @patch("sys.platform", "darwin")
    @patch("platform.machine", lambda: "arm64")
    def test_settings_keep_live_and_story_choices_independent_across_platforms(self):
        settings = AppSettings(
            speech_backend="fish-s2-pro",
            offline_speech_backend="fish-s2-pro",
            offline_tts_model=MODEL_4BIT_REPO,
        )
        path = self.root / "settings.json"
        settings.with_live_model(FISH_GGUF_CHOICE).save(path)
        with patch("vntts.release_backends.get_bundle_root", return_value=None):
            restored = load_app_settings(path, environment={})
            entries = speech_catalog_entries(restored)
            self.assertEqual(
                {key for key in entries if key.startswith("fish-")},
                {"fish-s2-pro", FISH_4BIT_CHOICE, FISH_DRAMA_CHOICE},
            )
            self.assertEqual(restored.live_model_choice, FISH_GGUF_CHOICE)
            self.assertEqual(restored.effective_tts_model, MODEL_GGUF)
            self.assertEqual(restored.offline_model_choice, FISH_4BIT_CHOICE)
            self.assertIsNone(
                restored.with_live_model("fish-s2-pro").effective_tts_model
            )
            self.assertEqual(
                restored.with_live_model(FISH_4BIT_CHOICE).tts_model, MODEL_4BIT_REPO
            )

    def test_windows_catalog_independent_of_python_runtime(self):
        with (
            patch("vntts.speech.runtime.platform.sys.platform", "win32"),
            patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="AMD64"
            ) as arch,
            patch(
                "vntts.release_backends.get_bundle_root", return_value=self.root
            ) as bundle,
        ):
            native = {
                FISH_GGUF_CHOICE: (SPEECH_MODEL_LABELS[FISH_GGUF_CHOICE], MODEL_GGUF),
                FISH_GGUF_Q8_CHOICE: (
                    SPEECH_MODEL_LABELS[FISH_GGUF_Q8_CHOICE],
                    MODEL_GGUF_Q8,
                ),
            }

            def fish_entries():
                return {
                    key: value
                    for key, value in speech_catalog_entries().items()
                    if key.startswith("fish-")
                }

            self.assertEqual(fish_entries(), native)
            (self.root / "speech-runtimes/fish-s2-pro").mkdir(parents=True)
            for root in (self.root, None):
                bundle.return_value = root
                self.assertEqual(fish_entries(), native)
            arch.return_value = "arm64"
            self.assertEqual(fish_entries(), {})

    def test_setup_notice_matches_variant_download_and_disk_requirements(self):
        from vntts.speech.backends.fish.gguf_installation import (
            fish_gguf_download_bytes,
            fish_gguf_required_bytes,
        )

        for model in (MODEL_GGUF, MODEL_GGUF_Q8):
            details = speech_model_details("fish-s2-pro", model)
            self.assertIn("audio.cpp", details.hardware)
            self.assertIn("CUDA", details.hardware)
            self.assertEqual(
                details.size,
                f"~{fish_gguf_download_bytes(model) / 1e9:.1f} GB download",
            )
            self.assertIn(
                f"{fish_gguf_required_bytes(model) / 1e9:g} GB of free space",
                details.setup_notice,
            )
            self.assertEqual("converts" in details.setup_notice, model == MODEL_GGUF)

    def test_setup_readiness_and_removal_bypass_mlx_and_hub(self):
        cancel, report = Event(), Mock()
        for model, identity in (
            (MODEL_GGUF, MODEL_GGUF_IDENTITY),
            (MODEL_GGUF_Q8, MODEL_GGUF_Q8_IDENTITY),
        ):
            with (
                self.subTest(model=model),
                patch("sys.platform", "win32"),
                patch("platform.machine", return_value="AMD64"),
                patch("vntts.release_backends.get_bundle_root", return_value=self.root),
                patch(
                    "vntts.speech.backends.fish.gguf_installation.fish_gguf_ready",
                    return_value=True,
                ) as ready,
                patch(
                    "vntts.speech.backends.fish.gguf_installation.ensure_fish_gguf"
                ) as install,
                patch(
                    "vntts.speech.backends.fish.gguf_installation.fish_gguf_assets_size"
                ) as size,
                patch(
                    "vntts.speech.backends.fish.gguf_installation.fish_gguf_removable",
                    return_value=True,
                ) as removable,
                patch(
                    "vntts.speech.backends.fish.gguf_installation.remove_fish_gguf"
                ) as remove,
                patch("vntts.speech.catalog.hub_cache") as cache,
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime"
                ) as runtime,
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths"
                ) as resolve,
            ):
                self.assertTrue(configured_speech_ready("fish-s2-pro", identity))
                ready.assert_called_once_with(model)
                self.assertIs(fish_assets_size(model), size.return_value)
                size.assert_called_once_with(model)
                prepare_configured_speech("fish-s2-pro", identity, cancel, report)
                install.assert_called_once_with(
                    model,
                    cancellation=cancel,
                    asset_progress=report,
                    allow_download=True,
                )
                self.assertTrue(configured_speech_removable("fish-s2-pro", model))
                removable.assert_called_once_with(model)
                remove_configured_speech("fish-s2-pro", identity)
                remove.assert_called_once_with(model)
                cache.assert_not_called()
                runtime.assert_not_called()
                resolve.assert_not_called()

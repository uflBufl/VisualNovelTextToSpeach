import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICES,
    POCKET_18M_MODEL,
)
from vntts.speech.model_choices import (
    MOSS_BACKEND,
    POCKET_BACKEND,
    POCKET_CLONING_CHOICES,
    QWEN_BACKEND,
)
from vntts.speech.model_readiness import (
    available_managed_models,
    is_ready_for_use,
    is_removable,
    supports_backend,
)


class ModelReadinessTest(unittest.TestCase):
    def setUp(self):
        self.cache_dir = Path("model-cache")

    def test_import_and_call_do_not_load_qt_or_download_ui(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "from pathlib import Path\n"
                "sys.modules['pynput'] = sys.modules['soundfile'] = None\n"
                "from vntts.speech.model_readiness import is_ready_for_use\n"
                'assert not is_ready_for_use("pocket-tts", models=set(), cache_dir=Path("."))\n'
                'assert "PySide6" not in sys.modules\n'
                'assert "vntts.model_download_ui" not in sys.modules\n',
            ],
            check=True,
            capture_output=True,
        )

    def test_configured_sources_are_not_offered_for_an_unspecified_request(self):
        packaged = {POCKET_BACKEND, POCKET_18M_MODEL, MOSS_BACKEND}
        with patch(
            "vntts.speech.model_readiness.packaged_speech_backend_available",
            side_effect=packaged.__contains__,
        ):
            models = available_managed_models()
            self.assertEqual(list(models), [POCKET_BACKEND, POCKET_18M_MODEL])
            self.assertFalse(
                supports_backend(MOSS_BACKEND, models=models, configured_backend=None)
            )
            self.assertTrue(
                supports_backend(
                    MOSS_BACKEND, models=models, configured_backend=MOSS_BACKEND
                )
            )

    def test_generic_fish_engine_does_not_make_mlx_choices_available_on_gguf(self):
        packaged = {"fish-s2-pro", *FISH_GGUF_CHOICES}
        with patch(
            "vntts.speech.model_readiness.packaged_speech_backend_available",
            side_effect=packaged.__contains__,
        ):
            for key in (
                "fish-s2-pro",
                FISH_4BIT_CHOICE,
                FISH_DRAMA_CHOICE,
                *FISH_GGUF_CHOICES,
            ):
                with self.subTest(key=key):
                    self.assertEqual(
                        supports_backend(key, models=set(), configured_backend=None),
                        key in FISH_GGUF_CHOICES,
                    )

    def test_unavailable_models_do_not_probe_local_assets(self):
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status"
            ) as public,
            patch("vntts.speech.backends.pocket.model.pocket_model_ready") as cloning,
            patch("vntts.speech.backends.qwen.model.qwen_assets_status") as qwen,
        ):
            for choice in (
                POCKET_BACKEND,
                POCKET_18M_MODEL,
                *POCKET_CLONING_CHOICES.values(),
                QWEN_BACKEND,
            ):
                with self.subTest(choice=choice):
                    self.assertFalse(
                        is_ready_for_use(choice, models=set(), cache_dir=self.cache_dir)
                    )
            public.assert_not_called()
            cloning.assert_not_called()
            qwen.assert_not_called()

    def test_pocket_public_weights_use_selected_variant(self):
        with patch(
            "vntts.speech.backends.pocket.model.pocket_public_assets_status",
            return_value=SimpleNamespace(ready=True),
        ) as status:
            for choice, model in (
                (POCKET_BACKEND, None),
                (POCKET_18M_MODEL, POCKET_18M_MODEL),
            ):
                with self.subTest(choice=choice):
                    self.assertTrue(
                        is_ready_for_use(
                            choice, models={choice}, cache_dir=self.cache_dir
                        )
                    )
                    status.assert_called_with(model)
            self.assertTrue(
                is_ready_for_use(
                    POCKET_BACKEND,
                    model_name=POCKET_18M_MODEL,
                    models={POCKET_18M_MODEL},
                    cache_dir=self.cache_dir,
                )
            )
            status.assert_called_with(POCKET_18M_MODEL)

    def test_pocket_cloning_uses_selected_variant(self):
        with patch(
            "vntts.speech.backends.pocket.model.pocket_model_ready", return_value=True
        ) as ready:
            for choice, model in (
                (POCKET_BACKEND, None),
                (POCKET_18M_MODEL, POCKET_18M_MODEL),
            ):
                with self.subTest(choice=choice):
                    self.assertTrue(
                        is_ready_for_use(
                            POCKET_CLONING_CHOICES[choice],
                            models={POCKET_BACKEND},
                            cache_dir=self.cache_dir,
                        )
                    )
                    ready.assert_called_with(model)

    def test_repair_blocks_public_weights_without_probing(self):
        with patch(
            "vntts.speech.backends.pocket.model.pocket_public_assets_status"
        ) as status:
            for choice in (POCKET_BACKEND, POCKET_18M_MODEL):
                with self.subTest(choice=choice):
                    self.assertFalse(
                        is_ready_for_use(
                            choice,
                            models={choice},
                            cache_dir=self.cache_dir,
                            pocket_repair_required=True,
                        )
                    )
            status.assert_not_called()

    def test_qwen_uses_requested_cache(self):
        with patch(
            "vntts.speech.backends.qwen.model.qwen_assets_status",
            return_value=SimpleNamespace(ready=True),
        ) as status:
            self.assertTrue(
                is_ready_for_use(
                    QWEN_BACKEND, models={QWEN_BACKEND}, cache_dir=self.cache_dir
                )
            )
            status.assert_called_once_with(cache_dir=self.cache_dir)

    def test_fish_source_and_custom_model_are_passed_to_catalog(self):
        with patch(
            "vntts.speech.catalog.configured_speech_ready", return_value=True
        ) as ready:
            for source in FISH_GGUF_CHOICES:
                with self.subTest(source=source):
                    self.assertTrue(
                        is_ready_for_use(
                            "fish-s2-pro",
                            model_name=source,
                            models=set(),
                            cache_dir=self.cache_dir,
                        )
                    )
                    ready.assert_called_with("fish-s2-pro", source)
                    self.assertTrue(
                        is_ready_for_use(source, models=set(), cache_dir=self.cache_dir)
                    )
                    ready.assert_called_with("fish-s2-pro", source)
            self.assertTrue(
                is_ready_for_use(
                    "moss-tts",
                    model_name="custom-model",
                    models=set(),
                    cache_dir=self.cache_dir,
                )
            )
            ready.assert_called_with("moss-tts", "custom-model")

    def test_removable_uses_normalized_pocket_key(self):
        with patch(
            "vntts.speech.model_readiness.managed_model_removable", return_value=True
        ) as removable:
            self.assertTrue(
                is_removable(POCKET_18M_MODEL, None, cache_dir=self.cache_dir)
            )
            removable.assert_called_once_with(
                POCKET_BACKEND, self.cache_dir, model_name=POCKET_18M_MODEL
            )

    def test_removable_uses_fish_gguf_backend_and_source(self):
        with patch(
            "vntts.speech.catalog.configured_speech_removable", return_value=True
        ) as removable:
            for source in FISH_GGUF_CHOICES:
                with self.subTest(source=source):
                    self.assertTrue(
                        is_removable(source, None, cache_dir=self.cache_dir)
                    )
                    removable.assert_called_with("fish-s2-pro", source)

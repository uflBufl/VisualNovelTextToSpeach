import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICES,
    packaged_speech_backend_available,
    speech_backend_options,
    speech_model_choice,
    speech_model_profile,
    speech_model_selection,
)


class ReleaseBackendsTest(unittest.TestCase):
    def test_source_build_exposes_development_backends(self):
        options = speech_backend_options("pocket-tts", bundle_root=None)

        self.assertEqual(
            [backend for _label, backend, _available in options],
            [
                "pocket-tts",
                "coqui-xtts",
                "chatterbox-nano",
                "moss-tts",
                "qwen-tts",
                "zonos3-mini",
                "fish-s2-pro",
            ],
        )

    def test_qwen_source_supports_apple_silicon_and_windows_x64(self):
        with (
            patch("vntts.release_backends.sys.platform", "darwin"),
            patch("vntts.release_backends.platform.machine", return_value="arm64"),
        ):
            self.assertTrue(packaged_speech_backend_available("qwen-tts"))
        with (
            patch("vntts.release_backends.sys.platform", "win32"),
            patch("vntts.release_backends.platform.machine", return_value="AMD64"),
        ):
            self.assertTrue(packaged_speech_backend_available("qwen-tts"))

    def test_zonos_uses_apple_silicon_and_requires_runtime_in_bundle(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for system, arch, supported in (
                ("darwin", "arm64", True),
                ("darwin", "x86_64", False),
                ("win32", "AMD64", False),
                ("linux", "aarch64", False),
            ):
                with (
                    self.subTest(system=system, arch=arch),
                    patch("vntts.release_backends.sys.platform", system),
                    patch("vntts.release_backends.platform.machine", return_value=arch),
                ):
                    self.assertEqual(
                        packaged_speech_backend_available("zonos3-mini"), supported
                    )
                    self.assertFalse(
                        packaged_speech_backend_available("zonos3-mini", root / "empty")
                    )
                    (root / "speech-runtimes/zonos3-mini").mkdir(
                        parents=True, exist_ok=True
                    )
                    self.assertEqual(
                        packaged_speech_backend_available("zonos3-mini", root),
                        supported,
                    )

    def test_windows_uses_native_fish_and_apple_silicon_requires_mlx_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "speech-runtimes/fish-s2-pro").mkdir(parents=True)
            for system, arch, supported in (
                ("darwin", "arm64", True),
                ("darwin", "x86_64", False),
                ("win32", "AMD64", True),
                ("win32", "x86_64", True),
                ("win32", "arm64", False),
                ("linux", "aarch64", False),
                ("linux", "x86_64", False),
            ):
                with (
                    self.subTest(system=system, arch=arch),
                    patch("vntts.release_backends.sys.platform", system),
                    patch("vntts.release_backends.platform.machine", return_value=arch),
                ):
                    self.assertEqual(
                        packaged_speech_backend_available("fish-s2-pro"), supported
                    )
                    native = system == "win32" and supported
                    self.assertEqual(
                        packaged_speech_backend_available(
                            "fish-s2-pro", root / "empty"
                        ),
                        native,
                    )
                    self.assertEqual(
                        packaged_speech_backend_available(FISH_4BIT_CHOICE, root),
                        supported and not native,
                    )
                    self.assertFalse(
                        packaged_speech_backend_available(
                            FISH_DRAMA_CHOICE, root / "empty"
                        )
                    )
                    for bundle in (None, root):
                        self.assertEqual(
                            packaged_speech_backend_available(
                                FISH_DRAMA_CHOICE, bundle
                            ),
                            supported and not native,
                        )
                    for choice in FISH_GGUF_CHOICES:
                        self.assertEqual(
                            packaged_speech_backend_available(choice, root / "empty"),
                            native,
                        )
                    self.assertEqual(
                        packaged_speech_backend_available("fish-s2-pro", root),
                        supported,
                    )
                    available = {
                        backend
                        for _label, backend, enabled in speech_backend_options(
                            None, root
                        )
                        if enabled
                    }
                    self.assertEqual("fish-s2-pro" in available, supported)

    @patch("vntts.release_backends.is_windows_x64", lambda: False)
    def test_fish_selection_drops_stale_custom_model_and_uses_own_profile(self):
        self.assertEqual(
            speech_model_selection("fish-s2-pro", "old-model"), ("fish-s2-pro", None)
        )
        self.assertEqual(speech_model_profile("fish-s2-pro", "expressive"), "stable")

    @patch("vntts.release_backends.is_windows_x64", lambda: False)
    def test_fish_quantization_choices_share_backend_and_preserve_identity(self):
        from vntts.speech.backends.fish.model import (
            DRAMA_IDENTITY,
            DRAMA_REPO,
            MODEL_4BIT_IDENTITY,
            MODEL_4BIT_REPO,
            MODEL_REPO,
        )

        self.assertEqual(
            speech_model_selection(FISH_4BIT_CHOICE), ("fish-s2-pro", MODEL_4BIT_REPO)
        )
        for model in (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY):
            self.assertEqual(
                speech_model_choice("fish-s2-pro", model), FISH_4BIT_CHOICE
            )
        for model in (DRAMA_REPO, DRAMA_IDENTITY):
            self.assertEqual(
                speech_model_selection(FISH_DRAMA_CHOICE, model),
                ("fish-s2-pro", DRAMA_REPO),
            )
            self.assertEqual(
                speech_model_choice("fish-s2-pro", model), FISH_DRAMA_CHOICE
            )
        self.assertEqual(
            speech_model_selection(FISH_DRAMA_CHOICE, MODEL_REPO),
            ("fish-s2-pro", DRAMA_REPO),
        )
        for model in (None, MODEL_REPO, "old-model"):
            self.assertEqual(speech_model_choice("fish-s2-pro", model), "fish-s2-pro")

    @patch("vntts.release_backends.is_windows_x64", lambda: False)
    def test_fish_selection_preserves_matching_local_copy_and_drops_stale_models(self):
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_FILES,
            MODEL_4BIT_REPO,
            MODEL_FILES,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, size, choice in (
                ("8bit", MODEL_FILES["model.safetensors"], "fish-s2-pro"),
                ("4bit", MODEL_4BIT_FILES["model.safetensors"], FISH_4BIT_CHOICE),
                ("another-engine", 123, None),
            ):
                source = root / name
                source.mkdir()
                with (source / "model.safetensors").open("wb") as stream:
                    stream.truncate(size)
                for selected, default in (
                    ("fish-s2-pro", None),
                    (FISH_4BIT_CHOICE, MODEL_4BIT_REPO),
                ):
                    self.assertEqual(
                        speech_model_selection(selected, str(source)),
                        ("fish-s2-pro", str(source) if selected == choice else default),
                    )

    def test_frozen_apple_chatterbox_requires_the_bundled_runtime(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.speech.runtime.platform.sys.platform", "darwin"),
            patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="arm64"
            ),
        ):
            root = Path(directory)
            self.assertFalse(packaged_speech_backend_available("chatterbox-nano", root))
            (root / "speech-runtimes/chatterbox-nano").mkdir(parents=True)
            self.assertTrue(packaged_speech_backend_available("chatterbox-nano", root))
            with patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="x86_64"
            ):
                self.assertFalse(
                    packaged_speech_backend_available("chatterbox-nano", root)
                )

    def test_frozen_windows_qwen_requires_its_bundled_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("vntts.release_backends.sys.platform", "win32"):
                self.assertFalse(packaged_speech_backend_available("qwen-tts", root))
                (root / "speech-runtimes/qwen-tts").mkdir(parents=True)
                self.assertTrue(packaged_speech_backend_available("qwen-tts", root))

    def test_frozen_options_only_advertise_supplied_backends(self):
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory)
            (bundle_root / "speech-runtimes/pocket-tts").mkdir(parents=True)

            with (
                patch("vntts.release_backends.sys.platform", "linux"),
                patch("vntts.release_backends.platform.machine", return_value="x86_64"),
                patch.dict(
                    os.environ,
                    {"VNTTS_MOSS_CPP_EXECUTABLE": "", "VNTTS_MOSS_GGUF": ""},
                ),
            ):
                options = speech_backend_options("pocket-tts", bundle_root)
                self.assertEqual(
                    [backend for _label, backend, _available in options],
                    ["pocket-tts", "coqui-xtts"],
                )
                self.assertTrue(
                    packaged_speech_backend_available("pocket-tts", bundle_root)
                )
                self.assertFalse(
                    packaged_speech_backend_available("moss-tts", bundle_root)
                )

    def test_frozen_options_preserve_unavailable_existing_selection(self):
        with TemporaryDirectory() as directory:
            with (
                patch("vntts.release_backends.sys.platform", "linux"),
                patch("vntts.release_backends.platform.machine", return_value="x86_64"),
                patch.dict(
                    os.environ,
                    {"VNTTS_MOSS_CPP_EXECUTABLE": "", "VNTTS_MOSS_GGUF": ""},
                ),
            ):
                options = speech_backend_options("moss-tts", Path(directory))

            self.assertEqual(options[-1][1:], ("moss-tts", False))
            self.assertIn("not included", options[-1][0])

    def test_frozen_windows_x64_advertises_moss_for_automatic_setup(self):
        with TemporaryDirectory() as directory:
            with (
                patch("vntts.release_backends.sys.platform", "win32"),
                patch("vntts.release_backends.platform.machine", return_value="AMD64"),
                patch.dict(
                    os.environ,
                    {"VNTTS_MOSS_CPP_EXECUTABLE": "", "VNTTS_MOSS_GGUF": ""},
                ),
            ):
                options = speech_backend_options("pocket-tts", Path(directory))

            self.assertIn(("MOSS-TTS Local v1.5", "moss-tts", True), options)

    def test_frozen_moss_requires_supported_platform_or_explicit_native_server(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / "moss-tts-server"
            unsupported_platforms = (
                ("linux", "x86_64"),
                ("darwin", "arm64"),
                ("win32", "arm64"),
            )
            for platform_name, machine in unsupported_platforms:
                with self.subTest(platform=platform_name, machine=machine):
                    with (
                        patch("vntts.release_backends.sys.platform", platform_name),
                        patch(
                            "vntts.release_backends.platform.machine",
                            return_value=machine,
                        ),
                        patch.dict(
                            os.environ,
                            {
                                "VNTTS_MOSS_CPP_EXECUTABLE": "",
                                "VNTTS_MOSS_GGUF": "",
                            },
                        ),
                    ):
                        self.assertFalse(
                            packaged_speech_backend_available("moss-tts", root)
                        )

            with (
                patch("vntts.release_backends.sys.platform", "linux"),
                patch("vntts.release_backends.platform.machine", return_value="x86_64"),
                patch.dict(
                    os.environ,
                    {"VNTTS_MOSS_CPP_EXECUTABLE": str(server), "VNTTS_MOSS_GGUF": ""},
                ),
            ):
                self.assertTrue(packaged_speech_backend_available("moss-tts", root))


if __name__ == "__main__":
    unittest.main()

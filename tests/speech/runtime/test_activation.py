import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.symlink_support import symlink_or_skip
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.activation import activate_backend_runtime
from vntts.speech.runtime.paths import resolve_speech_runtime_paths


class RuntimeActivationTest(unittest.TestCase):
    def test_activation_uses_runtime_from_frozen_bundle(self):
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory)
            runtime = bundle_root / "speech-runtimes/pocket-tts"
            site_packages = runtime / "Lib/site-packages"
            site_packages.mkdir(parents=True)

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("sys.path", list(sys.path)),
                patch("vntts.speech.runtime.activation.sys.platform", "win32"),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=bundle_root,
                ),
            ):
                activated = activate_backend_runtime(
                    None,
                    environment_variable="VNTTS_TEST_RUNTIME",
                    backend_directory="pocket-tts",
                    missing_message="run uv sync",
                )

            self.assertEqual(activated, site_packages.resolve())

    def test_macos_direct_and_isolated_launch_share_bundle_boundaries(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            contents = base / "Example.app/Contents"
            frameworks = contents / "Frameworks"
            frameworks.mkdir(parents=True)
            runtime = contents / "Resources/speech-runtimes/pocket-tts"
            python = runtime / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            version = f"python{sys.version_info.major}.{sys.version_info.minor}"
            site = runtime / "lib" / version / "site-packages"
            site.parent.mkdir(parents=True)
            symlink_or_skip(
                frameworks / "speech-runtimes", runtime.parent, target_is_directory=True
            )
            for target in (contents / "Resources/shared", base / "external"):
                target.mkdir()
                symlink_or_skip(site, target, target_is_directory=True)
                with (
                    self.subTest(target=target.name),
                    patch.dict(os.environ, {}, clear=True),
                    patch("sys.platform", "darwin"),
                    patch("sys.frozen", True, create=True),
                    patch("sys._MEIPASS", str(frameworks), create=True),
                    patch("sys.path", list(sys.path)),
                ):
                    before = list(sys.path)
                    options = dict(
                        environment_variable="VNTTS_POCKET_TTS_RUNTIME",
                        backend_directory="pocket-tts",
                        missing_message="missing",
                    )
                    if target.is_relative_to(contents):
                        self.assertEqual(
                            resolve_speech_runtime_paths("pocket-tts"),
                            (runtime, python, target),
                        )
                        self.assertEqual(
                            activate_backend_runtime(None, **options), site
                        )
                        self.assertEqual(sys.path, [str(site), *before])
                    else:
                        with self.assertRaisesRegex(
                            TTSConfigurationError, "owning directory"
                        ):
                            resolve_speech_runtime_paths("pocket-tts")
                        with self.assertRaisesRegex(
                            TTSConfigurationError, "owning directory"
                        ):
                            activate_backend_runtime(None, **options)
                        self.assertEqual(sys.path, before)
                site.unlink()

    def test_missing_frozen_runtime_does_not_recommend_uv(self):
        with TemporaryDirectory() as directory:
            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=Path(directory),
                ),
                self.assertRaisesRegex(
                    TTSConfigurationError, "complete release package"
                ) as raised,
            ):
                activate_backend_runtime(
                    None,
                    environment_variable="VNTTS_TEST_RUNTIME",
                    backend_directory="pocket-tts",
                    missing_message="run uv sync",
                )

            self.assertNotIn("uv sync", str(raised.exception))

    def test_activation_rejects_runtime_outside_frozen_bundle(self):
        with TemporaryDirectory() as bundle_directory, TemporaryDirectory() as outside:
            bundle_root = Path(bundle_directory).resolve()
            runtime = Path(outside).resolve()
            (runtime / "Lib/site-packages").mkdir(parents=True)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("vntts.speech.runtime.activation.sys.platform", "win32"),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=bundle_root,
                ),
                patch(
                    "vntts.speech.runtime.paths.find_bundled_speech_runtime",
                    return_value=runtime,
                ),
                self.assertRaisesRegex(TTSConfigurationError, "outside.*package"),
            ):
                activate_backend_runtime(
                    None,
                    environment_variable="VNTTS_TEST_RUNTIME",
                    backend_directory="pocket-tts",
                    missing_message="run uv sync",
                )

    def test_activation_validates_nested_site_before_changing_sys_path(self):
        for inside in (False, True):
            with self.subTest(inside=inside), TemporaryDirectory() as directory:
                base = Path(directory).resolve()
                bundle = base / "bundle"
                runtime = bundle / "speech-runtimes/pocket-tts"
                site = runtime / "Lib/site-packages"
                site.parent.mkdir(parents=True)
                outside = (bundle if inside else base) / "shared"
                outside.mkdir()
                symlink_or_skip(site, outside, target_is_directory=True)
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch("vntts.speech.runtime.activation.sys.platform", "win32"),
                    patch(
                        "vntts.speech.runtime.paths.get_bundle_root",
                        return_value=bundle,
                    ),
                    patch("sys.path", list(sys.path)),
                ):
                    before = list(sys.path)
                    options = dict(
                        environment_variable="VNTTS_TEST_RUNTIME",
                        backend_directory="pocket-tts",
                        missing_message="missing",
                    )
                    if inside:
                        self.assertEqual(
                            activate_backend_runtime(None, **options), site
                        )
                        self.assertEqual(sys.path, [str(site), *before])
                    else:
                        with self.assertRaisesRegex(
                            TTSConfigurationError, "owning directory"
                        ):
                            activate_backend_runtime(None, **options)
                        self.assertEqual(sys.path, before)

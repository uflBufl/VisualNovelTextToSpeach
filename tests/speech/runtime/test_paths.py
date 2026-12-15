import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts import application_bundle
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime import paths as runtime_paths
from vntts.speech.runtime.paths import (
    find_bundled_speech_runtime,
    resolve_speech_runtime_paths,
)


class RuntimePathsTest(unittest.TestCase):
    def test_apple_chatterbox_uses_separate_recipe_and_preserves_legacy_venv(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.speech.runtime.platform.sys.platform", "darwin"),
            patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="arm64"
            ),
            patch("vntts.speech.runtime.paths.get_bundle_root", return_value=None),
        ):
            root = Path(directory).resolve()
            with patch.object(
                application_bundle,
                "__file__",
                str(root / "vntts/application_bundle.py"),
            ):
                legacy = root / "backends/chatterbox-nano/.venv"
                legacy.mkdir(parents=True)
                project = root / "backends/chatterbox-nano-mlx"
                project.mkdir()
                for name in ("pyproject.toml", "uv.lock"):
                    (project / name).write_text("recipe")
                self.assertEqual(
                    runtime_paths.source_runtime_project("chatterbox-nano"), project
                )
                self.assertEqual(
                    runtime_paths.default_source_speech_runtime("chatterbox-nano"),
                    project / ".venv",
                )
                self.assertTrue(legacy.is_dir())
                (project / ".venv").mkdir()
                self.assertEqual(
                    runtime_paths.default_source_speech_runtime("chatterbox-nano"),
                    project / ".venv",
                )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_runtime_recipe_capture_refuses_fifo_without_creating_runtime_and_recovers(
        self,
    ):
        for role in ("pyproject.toml", "uv.lock"):
            with self.subTest(role=role), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                project = root / "project"
                project.mkdir()
                payloads = {
                    "pyproject.toml": b"project recipe",
                    "uv.lock": b"locked sources",
                }
                for name, payload in payloads.items():
                    (project / name).write_bytes(payload)
                selected = project / role
                selected.chmod(0o444)
                mode = selected.stat().st_mode
                original = runtime_paths.read_regular_bytes
                refused = []

                def capture(candidate):
                    if candidate != selected:
                        return original(candidate)
                    gate: RegularFileGate = {"path": selected, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original(candidate)
                    refused.append(caught.exception)
                    raise caught.exception

                with (
                    patch.object(
                        runtime_paths, "source_runtime_project", return_value=project
                    ),
                    patch(
                        "vntts.application_directories.get_local_data_directory",
                        return_value=root / "data",
                    ),
                ):
                    expected = runtime_paths.managed_runtime_location("pocket-tts")
                    with (
                        patch.object(runtime_paths, "read_regular_bytes", capture),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        runtime_paths.managed_runtime_location("pocket-tts")
                    self.assertEqual(len(refused), 1)
                    self.assertIs(caught.exception, refused[0])
                    self.assertFalse((root / "data").exists())
                    self.assertEqual(selected.stat().st_mode, mode)
                    self.assertEqual(
                        {path.name: path.read_bytes() for path in project.iterdir()},
                        payloads,
                    )
                    self.assertEqual(
                        runtime_paths.managed_runtime_location("pocket-tts"), expected
                    )
                    self.assertFalse((root / "data").exists())

    def test_finds_allowlisted_speech_runtime_in_bundle(self):
        with TemporaryDirectory() as temporary_directory:
            bundle_root = Path(temporary_directory)
            runtime = bundle_root / "speech-runtimes" / "pocket-tts"
            runtime.mkdir(parents=True)

            self.assertEqual(
                find_bundled_speech_runtime("pocket-tts", bundle_root),
                runtime.resolve(),
            )
            self.assertIsNone(
                find_bundled_speech_runtime("unknown-backend", bundle_root)
            )

    def test_runtime_path_uses_the_selected_environment_python_version(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            interpreter = root / (
                "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
            )
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            site_packages = (
                root / "Lib/site-packages"
                if sys.platform == "win32"
                else root / "lib/python9.9/site-packages"
            )
            site_packages.mkdir(parents=True)

            resolved_root, resolved_python, resolved_site = (
                resolve_speech_runtime_paths("pocket-tts", root)
            )

            self.assertEqual(resolved_root, root.resolve())
            self.assertEqual(resolved_python, interpreter)
            self.assertEqual(resolved_site, site_packages.resolve())

    def test_windows_runtime_prefers_portable_base_interpreter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            interpreter = root / "python.exe"
            interpreter.touch()
            site_packages = root / "Lib/site-packages"
            site_packages.mkdir(parents=True)

            with patch("vntts.speech.runtime.paths.sys.platform", "win32"):
                resolved_root, resolved_python, resolved_site = (
                    resolve_speech_runtime_paths("pocket-tts", root)
                )

            self.assertEqual(resolved_root, root)
            self.assertEqual(resolved_python, interpreter)
            self.assertEqual(resolved_site, site_packages.resolve())

    def test_runtime_path_prefers_frozen_bundle_over_source_checkout(self):
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory).resolve()
            root = bundle_root / "speech-runtimes" / "pocket-tts"
            interpreter = root / (
                "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
            )
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            site_packages = (
                root / "Lib/site-packages"
                if sys.platform == "win32"
                else root / "lib/python9.9/site-packages"
            )
            site_packages.mkdir(parents=True)

            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.speech.runtime.paths.find_bundled_speech_runtime",
                    return_value=root,
                ),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=bundle_root,
                ),
            ):
                resolved_root, resolved_python, resolved_site = (
                    resolve_speech_runtime_paths("pocket-tts")
                )

            self.assertEqual(resolved_root, root)
            self.assertEqual(resolved_python, interpreter)
            self.assertEqual(resolved_site, site_packages)

    def test_missing_frozen_runtime_does_not_recommend_developer_uv_command(self):
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory).resolve()
            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.speech.runtime.paths.find_bundled_speech_runtime",
                    return_value=None,
                ),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=bundle_root,
                ),
                self.assertRaisesRegex(
                    TTSConfigurationError, "complete release package"
                ) as raised,
            ):
                resolve_speech_runtime_paths("pocket-tts")

            self.assertNotIn("uv sync", str(raised.exception))

    def test_frozen_runtime_cannot_escape_the_application_bundle(self):
        with TemporaryDirectory() as bundle_directory, TemporaryDirectory() as outside:
            bundle_root = Path(bundle_directory).resolve()
            runtime = Path(outside).resolve()
            interpreter = runtime / "bin/python"
            site_packages = runtime / "lib/python3.14/site-packages"
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            site_packages.mkdir(parents=True)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.speech.runtime.paths.find_bundled_speech_runtime",
                    return_value=runtime,
                ),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=bundle_root,
                ),
                self.assertRaisesRegex(TTSConfigurationError, "outside.*package"),
            ):
                resolve_speech_runtime_paths("pocket-tts")

    def test_bundled_runtime_accepts_only_contained_nested_paths(self):
        for escape, inside in (
            ("interpreter", False),
            ("site-packages", False),
            ("interpreter", True),
            ("site-packages", True),
        ):
            with (
                self.subTest(escape=escape, inside=inside),
                TemporaryDirectory() as directory,
            ):
                base = Path(directory).resolve()
                bundle = base / "bundle"
                root = bundle / "speech-runtimes/pocket-tts"
                interpreter = root / (
                    "python.exe" if sys.platform == "win32" else "bin/python"
                )
                site = root / (
                    "Lib/site-packages"
                    if sys.platform == "win32"
                    else "lib/python3.14/site-packages"
                )
                interpreter.parent.mkdir(parents=True)
                site.mkdir(parents=True)
                interpreter.touch()
                outside = (bundle if inside else base) / "shared"
                if escape == "interpreter":
                    outside.touch()
                    interpreter.unlink()
                    symlink_or_skip(interpreter, outside)
                else:
                    outside.mkdir()
                    site.rmdir()
                    symlink_or_skip(site, outside, target_is_directory=True)
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch(
                        "vntts.speech.runtime.paths.get_bundle_root",
                        return_value=bundle,
                    ),
                ):
                    if inside:
                        self.assertEqual(
                            resolve_speech_runtime_paths("pocket-tts"),
                            (root, interpreter, site.resolve()),
                        )
                    else:
                        with self.assertRaisesRegex(
                            TTSConfigurationError, "owning directory"
                        ):
                            resolve_speech_runtime_paths("pocket-tts")

    def test_macos_runtime_uses_relocated_venv_in_the_same_app(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            contents = base / "Reader.app/Contents"
            frameworks = contents / "Frameworks"
            frameworks.mkdir(parents=True)
            runtimes = contents / "Resources/speech-runtimes"
            runtime = runtimes / "pocket-tts"
            site = runtime / "lib/python3.14/site-packages"
            site.mkdir(parents=True)
            interpreter = runtime / "bin/python"
            interpreter.parent.mkdir()
            managed_python = runtimes / "_python/bin/python3.14"
            managed_python.parent.mkdir(parents=True)
            managed_python.touch()
            symlink_or_skip(
                frameworks / "speech-runtimes", runtimes, target_is_directory=True
            )
            symlink_or_skip(interpreter, Path("../../_python/bin/python3.14"))
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("vntts.speech.runtime.paths.sys.platform", "darwin"),
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=frameworks,
                ),
            ):
                self.assertEqual(
                    resolve_speech_runtime_paths("pocket-tts"),
                    (runtime, interpreter, site),
                )
                external = base / "Other.app/Contents/Resources/python3.14"
                external.parent.mkdir(parents=True)
                external.touch()
                interpreter.unlink()
                symlink_or_skip(interpreter, external)
                with self.assertRaisesRegex(TTSConfigurationError, "owning directory"):
                    resolve_speech_runtime_paths("pocket-tts")

    def test_explicit_runtime_keeps_external_interpreter_symlink(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / "explicit"
            interpreter = root / (
                "python.exe" if sys.platform == "win32" else "bin/python"
            )
            site = root / (
                "Lib/site-packages"
                if sys.platform == "win32"
                else "lib/python3.14/site-packages"
            )
            interpreter.parent.mkdir(parents=True)
            site.mkdir(parents=True)
            outside = base / "python"
            outside.touch()
            symlink_or_skip(interpreter, outside)
            with patch(
                "vntts.speech.runtime.paths.get_bundle_root",
                return_value=base / "bundle",
            ):
                self.assertEqual(
                    resolve_speech_runtime_paths("pocket-tts", root),
                    (root, interpreter, site),
                )

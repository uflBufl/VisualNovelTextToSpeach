import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.symlink_support import symlink_or_skip
from vntts.bounded_cache import BoundedCache
from vntts.content_revision import source_signature
from vntts.document_identity import file_sha256
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.profiles import validate_speed, validate_volume
from vntts.speech.runtime import (
    activate_backend_runtime,
    shutdown_speech_backend,
    voice_artifact_cache_path,
    voice_source_identity,
)


class SpeechBackendRuntimeTest(unittest.TestCase):
    def test_shutdown_preserves_failure_identity_and_fallback_contract(self):
        for method in ("shutdown", "stop"):
            for primary in (None, ValueError("render failed"), KeyboardInterrupt()):
                for failure in (RuntimeError("cleanup failed"), SystemExit(3)):
                    with self.subTest(method=method, primary=primary, failure=failure):
                        cleanup = Mock(side_effect=failure)
                        backend = SimpleNamespace(**{method: cleanup})
                        if primary is None:
                            with self.assertRaises(type(failure)) as raised:
                                shutdown_speech_backend(backend)
                            self.assertIs(raised.exception, failure)
                        else:
                            shutdown_speech_backend(backend, primary_error=primary)
                            self.assertIn(
                                f"Speech backend shutdown failed: {failure}",
                                primary.__notes__,
                            )
                        cleanup.assert_called_once_with()

    def test_shutdown_prefers_release_to_interrupt_and_accepts_no_backend(self):
        backend = SimpleNamespace(shutdown=Mock(), stop=Mock())
        shutdown_speech_backend(backend)
        backend.shutdown.assert_called_once_with()
        backend.stop.assert_not_called()
        shutdown_speech_backend(None)

    def test_activation_uses_runtime_from_frozen_bundle(self):
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory)
            runtime = bundle_root / "speech-runtimes/pocket-tts"
            site_packages = runtime / "Lib/site-packages"
            site_packages.mkdir(parents=True)

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("vntts.speech.runtime.sys.platform", "win32"),
                patch(
                    "vntts.runtime_paths.get_bundle_root",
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

    def test_missing_frozen_runtime_does_not_recommend_uv(self):
        with TemporaryDirectory() as directory:
            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.runtime_paths.get_bundle_root",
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
                patch("vntts.speech.runtime.sys.platform", "win32"),
                patch(
                    "vntts.runtime_paths.get_bundle_root",
                    return_value=bundle_root,
                ),
                patch(
                    "vntts.runtime_paths.find_bundled_speech_runtime",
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
                    patch("vntts.speech.runtime.sys.platform", "win32"),
                    patch("vntts.runtime_paths.get_bundle_root", return_value=bundle),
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

    def test_bounded_cache_evicts_the_least_recently_used_value(self):
        for first in (1, None):
            with self.subTest(first=first):
                cache = BoundedCache(2)
                cache.put("first", first)
                cache.put("second", 2)
                self.assertEqual(cache.get("first"), first)

                cache.put("third", 3)

                self.assertIsNone(cache.get("second"))
                self.assertEqual(cache.get("first"), first)
                self.assertEqual(cache.get("third"), 3)

    def test_speech_settings_share_validation(self):
        self.assertEqual(validate_volume(0.5), 0.5)
        self.assertEqual(validate_speed(1), 1.0)
        with self.assertRaisesRegex(TTSConfigurationError, "between 0 and 1"):
            validate_volume(2)
        with self.assertRaisesRegex(TTSConfigurationError, "number"):
            validate_speed(False)

    def test_voice_artifact_path_changes_with_source_content(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "voice.wav"
            source.write_bytes(b"first")
            first = voice_artifact_cache_path(
                root,
                voice_key="Alice Voice",
                source=source,
                model_identity="model:v1",
                suffix=".state",
            )
            source.write_bytes(b"second-content")
            second = voice_artifact_cache_path(
                root,
                voice_key="Alice Voice",
                source=source,
                model_identity="model:v1",
                suffix=".state",
            )

        self.assertNotEqual(first, second)
        self.assertTrue(first.name.startswith("alice-voice-"))

    def test_copied_reference_keeps_content_addressed_voice_identity(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "first" / "voice.wav"
            second = root / "second" / "voice.wav"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_bytes(b"same reference bytes")
            second.write_bytes(first.read_bytes())

            first_identity = voice_source_identity("voice", first)
            second_identity = voice_source_identity("voice", second)
            second.write_bytes(b"changed reference!!")
            changed_identity = voice_source_identity("voice", second)

        self.assertEqual(first_identity, second_identity)
        self.assertNotEqual(first_identity, changed_identity)

    def test_voice_identity_rechecks_same_size_rewrite_with_restored_mtime(self):
        for reliable in (True, False):
            with self.subTest(reliable=reliable), TemporaryDirectory() as directory:
                source = Path(directory) / "voice.wav"
                source.write_bytes(b"first")
                info = source.stat()
                before = source_signature(source)
                after = (*before[:-1], before[-1] + 1)
                signatures = [before, before, after] if reliable else [None] * 3
                with (
                    patch(
                        "vntts.content_revision.reusable_file_signature",
                        side_effect=signatures,
                    ),
                    patch(
                        "vntts.speech.runtime.file_sha256", wraps=file_sha256
                    ) as hash_file,
                ):
                    first = voice_source_identity("voice", source)
                    self.assertEqual(voice_source_identity("voice", source), first)
                    self.assertEqual(hash_file.call_count, 1 if reliable else 2)

                    source.write_bytes(b"other")
                    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))
                    self.assertNotEqual(voice_source_identity("voice", source), first)


if __name__ == "__main__":
    unittest.main()

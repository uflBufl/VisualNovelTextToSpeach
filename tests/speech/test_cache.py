import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.content_revision import source_signature
from vntts.document_identity import file_sha256
from vntts.speech.cache import _source_identity, voice_artifact_cache_path


class SpeechCacheTest(unittest.TestCase):
    def test_voice_artifact_path_changes_with_source_content(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "voice.wav"
            source.write_bytes(b"first")
            first = voice_artifact_cache_path(
                root,
                voice_key="Alice Voice",
                source_identity=_source_identity(source),
                model_identity="model:v1",
                suffix=".state",
            )
            source.write_bytes(b"second-content")
            second = voice_artifact_cache_path(
                root,
                voice_key="Alice Voice",
                source_identity=_source_identity(source),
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

            first_identity = _source_identity(first)
            second_identity = _source_identity(second)
            second.write_bytes(b"changed reference!!")
            changed_identity = _source_identity(second)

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
                        "vntts.speech.cache.file_sha256", wraps=file_sha256
                    ) as hash_file,
                ):
                    first = _source_identity(source)
                    self.assertEqual(_source_identity(source), first)
                    self.assertEqual(hash_file.call_count, 1 if reliable else 2)

                    source.write_bytes(b"other")
                    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))
                    self.assertNotEqual(_source_identity(source), first)

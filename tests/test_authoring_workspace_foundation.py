import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.symlink_support import symlink_or_skip
from vntts.authoring import workspace_foundation
from vntts.authoring.workspace_foundation import (
    contained_path,
    copy_generation_wavs,
    load_json_object,
    load_json_object_snapshot,
    require_sha256,
    safe_relative_path,
)
from vntts.path_safety import ContainedPaths


class FoundationError(RuntimeError):
    pass


class AuthoringWorkspaceFoundationTest(unittest.TestCase):
    def test_path_primitives_preserve_containment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            relative = safe_relative_path(
                "nested/file.json", "Artifact", error_type=FoundationError
            )
            self.assertEqual(
                contained_path(root, relative, "Artifact", error_type=FoundationError),
                root / relative,
            )
            with self.assertRaisesRegex(FoundationError, "stay inside"):
                safe_relative_path("../escape", "Artifact", error_type=FoundationError)
            for drive_path in ("C:/escape", "C:escape"):
                with self.subTest(path=drive_path):
                    with self.assertRaisesRegex(FoundationError, "stay inside"):
                        safe_relative_path(
                            drive_path, "Artifact", error_type=FoundationError
                        )
            with self.assertRaisesRegex(FoundationError, "leaves its owning"):
                contained_path(
                    root,
                    Path("../escape"),
                    "Artifact",
                    error_type=FoundationError,
                )

    def test_sha256_validation_uses_the_supplied_error_type(self):
        self.assertEqual(
            require_sha256("a" * 64, "Digest", error_type=FoundationError),
            "a" * 64,
        )
        with self.assertRaisesRegex(FoundationError, "hexadecimal"):
            require_sha256("z" * 64, "Digest", error_type=FoundationError)

    def test_sha256_validation_rejects_integer_syntax_and_unicode_digits(self):
        for digest in ("a" * 64, "A" * 64, "0123456789abcdef" * 4):
            self.assertEqual(
                require_sha256(digest, "Digest", error_type=FoundationError), digest
            )
        for digest in (
            "+" + "a" * 63,
            "-" + "a" * 63,
            "0x" + "a" * 62,
            "a_" + "b" * 62,
            "a" * 63 + " ",
            "０" * 64,
        ):
            with (
                self.subTest(digest=digest),
                self.assertRaisesRegex(FoundationError, "hexadecimal"),
            ):
                require_sha256(digest, "Digest", error_type=FoundationError)

    def test_json_object_label_preserves_domain_error_wording(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(
                FoundationError,
                "^Generation state must be a JSON object$",
            ):
                load_json_object(
                    path,
                    "generation state",
                    error_type=FoundationError,
                    object_label="Generation state",
                )

    def test_json_decode_failures_use_the_supplied_error_type(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "document.json"
            cases = (
                (b"\xff", "Unable to read document"),
                (b"{", "Unable to read document"),
                (b"[]", "Document must be a JSON object"),
            )
            for payload, message in cases:
                with self.subTest(payload=payload):
                    path.write_bytes(payload)
                    with self.assertRaisesRegex(FoundationError, f"^{message}"):
                        load_json_object(
                            path,
                            "document",
                            error_type=FoundationError,
                            object_label="Document",
                        )

    def test_deep_json_uses_domain_errors_without_changing_snapshots(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "document.json"
            payload = b'{"value": [0]}'
            path.write_bytes(payload)
            for reader in (load_json_object, load_json_object_snapshot):
                decoder_error = RecursionError("native parser limit")
                with (
                    self.subTest(reader=reader.__name__),
                    patch(
                        "vntts.json_types.json.loads", side_effect=decoder_error
                    ) as decode,
                    self.assertRaisesRegex(
                        FoundationError, "^Unable to read document .*nesting"
                    ) as caught,
                ):
                    reader(path, "document", error_type=FoundationError)
                decode.assert_called_once_with(payload.decode("utf-8"))
                cause = caught.exception.__cause__
                self.assertIsInstance(cause, json.JSONDecodeError)
                self.assertIs(cause.__cause__, decoder_error)
                self.assertEqual(path.read_bytes(), payload)

    def test_generation_wav_copy_is_checksum_and_collision_bound(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "base/generated-audio/audio.wav"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"wav")
            item = {
                "path": "audio.wav",
                "file_sha256": hashlib.sha256(b"wav").hexdigest(),
            }
            snapshots = []
            copy_generation_wavs(
                root / "base",
                root / "output",
                {"items": {"line-1": item}},
                snapshots,
                "Copied WAV",
                FoundationError,
            )
            self.assertEqual((root / "output/audio.wav").read_bytes(), b"wav")
            self.assertEqual(snapshots, [(source.resolve(), item["file_sha256"])])

            source.write_bytes(b"changed")
            with self.assertRaisesRegex(FoundationError, "changed"):
                copy_generation_wavs(
                    root / "base",
                    root / "bad-output",
                    {"items": {"line-1": item}},
                    [],
                    "Copied WAV",
                    FoundationError,
                )
            source.write_bytes(b"wav")
            with self.assertRaisesRegex(FoundationError, "collides"):
                copy_generation_wavs(
                    root / "base",
                    root / "collision-output",
                    {"items": {"line-1": item, "line-2": item}},
                    [],
                    "Copied WAV",
                    FoundationError,
                )

    def test_generation_wav_copy_reuses_source_root_and_snapshots_shared_wav_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = b"shared wav"
            digest = hashlib.sha256(payload).hexdigest()
            relative = Path("audio") / f"{digest}.wav"
            source_output = root / "base/generated-audio"
            source = source_output / relative
            source.parent.mkdir(parents=True)
            source.write_bytes(payload)
            item = {"path": relative.as_posix(), "file_sha256": digest}
            snapshots = []

            with patch.object(
                Path, "resolve", autospec=True, side_effect=Path.resolve
            ) as resolve:
                copy_generation_wavs(
                    root / "base",
                    root / "output",
                    {"items": {"line-1": item, "line-2": item.copy()}},
                    snapshots,
                    "Copied WAV",
                    FoundationError,
                )

            root_resolutions = [
                call for call in resolve.call_args_list if call.args == (source_output,)
            ]
            self.assertEqual(len(root_resolutions), 1)
            self.assertEqual((root / "output" / relative).read_bytes(), payload)
            self.assertEqual(snapshots, [(source, digest)])

    def test_generation_wav_copy_follows_aliases_within_source_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base = root / "base"
            base.mkdir()
            recordings = root / "recordings"
            takes = recordings / "takes"
            takes.mkdir(parents=True)
            payload = b"shared wav"
            digest = hashlib.sha256(payload).hexdigest()
            source = recordings / "shared.wav"
            source.write_bytes(payload)
            relative = Path("audio") / f"{digest}.wav"
            symlink_or_skip(
                base / "generated-audio", recordings, target_is_directory=True
            )
            symlink_or_skip(recordings / "audio", takes, target_is_directory=True)
            symlink_or_skip(takes / relative.name, source)
            item = {"path": relative.as_posix(), "file_sha256": digest}
            snapshots = []

            copy_generation_wavs(
                base,
                root / "output",
                {"items": {"line-1": item, "line-2": item.copy()}},
                snapshots,
                "Copied WAV",
                FoundationError,
            )

            self.assertEqual((root / "output" / relative).read_bytes(), payload)
            self.assertEqual(snapshots, [(recordings / relative, digest)])

    def test_generation_wav_copy_rechecks_containment_between_siblings(self):
        for component in (Path(), Path("audio"), Path("audio/second.wav")):
            with self.subTest(component=component), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                source_output = root / "base/generated-audio"
                first = source_output / "audio/first.wav"
                first.parent.mkdir(parents=True)
                payload = b"wav"
                digest = hashlib.sha256(payload).hexdigest()
                relative_paths = ("audio/first.wav", "audio/second.wav")
                items = {
                    relative: {"path": relative, "file_sha256": digest}
                    for relative in relative_paths
                }
                for relative in relative_paths:
                    (source_output / relative).write_bytes(payload)
                original_read = workspace_foundation.read_regular_file

                def read_and_redirect(path, *args, **kwargs):
                    data = original_read(path, *args, **kwargs)
                    if path == first:
                        link = source_output / component
                        moved = link.rename(root / "redirected")
                        symlink_or_skip(link, moved, target_is_directory=moved.is_dir())
                    return data

                snapshots = []
                with (
                    patch.object(
                        workspace_foundation, "read_regular_file", read_and_redirect
                    ),
                    self.assertRaisesRegex(
                        FoundationError, "leaves its owning directory"
                    ),
                ):
                    copy_generation_wavs(
                        root / "base",
                        root / "output",
                        {"items": items},
                        snapshots,
                        "Copied WAV",
                        FoundationError,
                    )

                self.assertEqual(snapshots, [(first, digest)])
                self.assertFalse((root / "output/audio/second.wav").exists())

    def test_shared_wav_checks_each_distinct_source_before_reuse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"shared wav"
            digest = hashlib.sha256(payload).hexdigest()
            relative = Path("audio") / f"{digest}.wav"
            item = {"path": relative.as_posix(), "file_sha256": digest}
            first = root / "base/generated-audio" / relative
            second = root / "another/generated-audio" / relative
            first.parent.mkdir(parents=True)
            second.parent.mkdir(parents=True)
            first.write_bytes(payload)
            second.write_bytes(b"changed")
            snapshots = []
            staged = copy_generation_wavs(
                root / "base",
                root / "output",
                {"items": {"line-1": item}},
                snapshots,
                "Copied WAV",
                FoundationError,
            )
            with self.assertRaisesRegex(FoundationError, "changed"):
                staged.copy(
                    ContainedPaths(
                        root / "another/generated-audio", error_type=FoundationError
                    ),
                    "line-2",
                    item,
                    label="Copied WAV",
                )
            self.assertEqual((root / "output" / relative).read_bytes(), payload)
            self.assertEqual(snapshots, [(first.resolve(), digest)])

    def test_generation_wav_copy_rejects_noncanonical_shared_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"shared wav"
            digest = hashlib.sha256(payload).hexdigest()
            for path in (
                f"audio/{digest.upper()}.wav",
                f"audio/{digest[:-1]}.wav",
                f"audio/{'0' * 64}.wav",
                f"{digest}.wav",
            ):
                with self.subTest(path=path):
                    source = root / "base/generated-audio" / path
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_bytes(payload)
                    item = {"path": path, "file_sha256": digest}
                    with self.assertRaisesRegex(FoundationError, "collides"):
                        copy_generation_wavs(
                            root / "base",
                            root / "output",
                            {"items": {"line-1": item, "line-2": item.copy()}},
                            [],
                            "Copied WAV",
                            FoundationError,
                        )


if __name__ == "__main__":
    unittest.main()

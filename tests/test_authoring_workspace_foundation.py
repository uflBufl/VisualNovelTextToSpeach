import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.audio import write_pcm16_wav

from tests.symlink_support import symlink_or_skip
from vntts.authoring import workspace_state
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.workspace_foundation import (
    StagedWavs,
    contained_path,
    load_json_object,
    load_json_object_snapshot,
    require_sha256,
    safe_relative_path,
)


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


class WorkspaceRecordingAuditTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        sample = self.root / "sample.wav"
        write_pcm16_wav(sample, [0.0, 0.1, -0.1, 0.0], 24_000)
        self.payload = sample.read_bytes()
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.relative = Path("audio") / f"{self.digest}.wav"
        self.item = {
            "status": "failed",
            "path": self.relative.as_posix(),
            "file_sha256": self.digest,
        }
        self.output = self.root / "output"
        self.snapshots = []
        self.staged = StagedWavs(
            self.output, self.snapshots, error_type=FoundationError
        )

    def test_audit_captures_and_snapshots_shared_wav_once(self):
        source = self.root / "base/generated-audio"
        audio = source / self.relative
        audio.parent.mkdir(parents=True)
        audio.write_bytes(self.payload)
        items = {"line-1": self.item, "line-2": self.item.copy()}

        with patch.object(
            workspace_state,
            "capture_generated_wav",
            wraps=workspace_state.capture_generated_wav,
        ) as capture:
            workspace_state.audit_workspace_recordings(
                source, items, dict.fromkeys(items, self.staged)
            )

        capture.assert_called_once_with("line-1", audio)
        self.assertEqual((self.output / self.relative).read_bytes(), self.payload)
        self.assertEqual(self.snapshots, [(audio, self.digest)])

    def test_audit_follows_aliases_within_source_root(self):
        base = self.root / "base"
        base.mkdir()
        recordings = self.root / "recordings"
        takes = recordings / "takes"
        takes.mkdir(parents=True)
        audio = recordings / "shared.wav"
        audio.write_bytes(self.payload)
        source = base / "generated-audio"
        symlink_or_skip(source, recordings, target_is_directory=True)
        symlink_or_skip(recordings / "audio", takes, target_is_directory=True)
        symlink_or_skip(takes / self.relative.name, audio)
        items = {"line-1": self.item}

        workspace_state.audit_workspace_recordings(
            source, items, dict.fromkeys(items, self.staged)
        )

        self.assertEqual((self.output / self.relative).read_bytes(), self.payload)
        self.assertEqual(self.snapshots, [(source / self.relative, self.digest)])

    def test_audit_rechecks_containment_between_siblings(self):
        relative_paths = ("audio/first.wav", "audio/second.wav")
        items = {
            relative: {**self.item, "path": relative} for relative in relative_paths
        }
        capture = workspace_state.capture_generated_wav

        for index, component in enumerate(
            (Path(), Path("audio"), Path("audio/second.wav"))
        ):
            with self.subTest(component=component):
                root = self.root / str(index)
                source = root / "base/generated-audio"
                first = source / relative_paths[0]
                first.parent.mkdir(parents=True)
                for relative in relative_paths:
                    (source / relative).write_bytes(self.payload)
                staged = StagedWavs(root / "output", [], error_type=FoundationError)

                def capture_and_redirect(queue_id, audio):
                    recording = capture(queue_id, audio)
                    if audio == first:
                        link = source / component
                        moved = link.rename(root / "redirected")
                        symlink_or_skip(link, moved, target_is_directory=moved.is_dir())
                    return recording

                with (
                    patch.object(
                        workspace_state, "capture_generated_wav", capture_and_redirect
                    ),
                    self.assertRaisesRegex(
                        BulkGenerationError, "leaves its owning directory"
                    ),
                ):
                    workspace_state.audit_workspace_recordings(
                        source, items, dict.fromkeys(items, staged)
                    )

                self.assertEqual(staged.snapshots, [(first, self.digest)])
                self.assertFalse((staged.output / relative_paths[1]).exists())

    def test_audit_checks_distinct_sources_before_sharing_destination(self):
        first = self.root / "base/generated-audio"
        second = self.root / "another/generated-audio"
        first_audio = first / self.relative
        second_audio = second / self.relative
        first_audio.parent.mkdir(parents=True)
        first_audio.write_bytes(self.payload)
        write_pcm16_wav(second_audio, [0.0, 0.2, -0.2, 0.0], 24_000)
        items = {"line-1": self.item}
        workspace_state.audit_workspace_recordings(
            first, items, dict.fromkeys(items, self.staged)
        )

        items = {"line-2": self.item}
        destinations = dict.fromkeys(items, self.staged)
        with self.assertRaisesRegex(BulkGenerationError, "changed for 'line-2'"):
            workspace_state.audit_workspace_recordings(second, items, destinations)
        self.assertEqual((self.output / self.relative).read_bytes(), self.payload)
        self.assertEqual(self.snapshots, [(first_audio, self.digest)])

        second_audio.write_bytes(self.payload)
        workspace_state.audit_workspace_recordings(second, items, destinations)
        self.assertEqual(
            self.snapshots, [(first_audio, self.digest), (second_audio, self.digest)]
        )

    def test_audit_rejects_noncanonical_shared_paths(self):
        source = self.root / "base/generated-audio"
        for path in (
            f"audio/{self.digest.upper()}.wav",
            f"audio/{self.digest[:-1]}.wav",
            f"audio/{'0' * 64}.wav",
            f"{self.digest}.wav",
        ):
            with self.subTest(path=path):
                audio = source / path
                audio.parent.mkdir(parents=True, exist_ok=True)
                audio.write_bytes(self.payload)
                item = {**self.item, "path": path}
                items = {"line-1": item, "line-2": item.copy()}
                with self.assertRaisesRegex(FoundationError, "collides with 'line-1'"):
                    workspace_state.audit_workspace_recordings(
                        source, items, dict.fromkeys(items, self.staged)
                    )
                self.assertEqual((self.output / path).read_bytes(), self.payload)


if __name__ == "__main__":
    unittest.main()

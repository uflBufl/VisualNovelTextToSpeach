import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import windows_storage_check
from vntts.document_identity import sha256_file
from vntts.path_safety import copy_regular_file


class WindowsStorageCheckTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.read = self.root / "read-private.bin"
        self.copy = self.root / "copy-private.bin"
        self.read.write_bytes(b"hash me")
        self.copy.write_bytes(b"copy my payload")
        self.argv = [
            "--storage",
            "local",
            "--read",
            str(self.read),
            "--copy",
            str(self.copy),
        ]

    def test_times_real_operations_and_cleans_fresh_copy_destinations(self):
        destinations = []

        def capture_copy(source, destination):
            self.assertEqual(source, self.copy)
            self.assertNotIn(destination, destinations)
            self.assertFalse(destination.exists())
            copy_regular_file(source, destination)
            self.assertEqual(destination.read_bytes(), b"copy my payload")
            destinations.append(destination)

        output = io.StringIO()
        with (
            redirect_stdout(output),
            patch.object(
                windows_storage_check, "sha256_file", wraps=sha256_file
            ) as read,
            patch.object(windows_storage_check, "copy_regular_file", capture_copy),
            patch.object(
                windows_storage_check, "gettempdir", return_value=str(self.root)
            ),
            patch.object(
                windows_storage_check,
                "perf_counter",
                side_effect=(0.0, 0.125, 1.0, 1.25, 2.0, 2.5, 3.0, 4.0),
            ),
        ):
            self.assertEqual(windows_storage_check.main(self.argv), 0)

        self.assertEqual(
            [call.args for call in read.call_args_list], [(self.read,)] * 2
        )
        self.assertEqual(len(destinations), 2)
        self.assertEqual(
            json.loads(output.getvalue()),
            {
                "storage": "local",
                "read": {"bytes": 7, "first_seconds": 0.125, "repeat_seconds": 0.25},
                "copy": {"bytes": 15, "first_seconds": 0.5, "repeat_seconds": 1.0},
            },
        )
        self.assertEqual(set(self.root.iterdir()), {self.read, self.copy})
        self.assertEqual(self.read.read_bytes(), b"hash me")
        self.assertEqual(self.copy.read_bytes(), b"copy my payload")

    def test_rejects_nonfiles_and_an_alias_without_emitting_paths(self):
        alias = self.root / "alias-private.bin"
        alias.hardlink_to(self.read)
        for candidate, message in (
            (self.root / "missing-private.bin", "accessible regular file"),
            (self.root, "accessible regular file"),
            (alias, "different files"),
        ):
            with self.subTest(candidate=candidate.name):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as failure:
                    windows_storage_check.main([*self.argv[:-1], str(candidate)])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                self.assertNotIn(str(candidate), stderr.getvalue())

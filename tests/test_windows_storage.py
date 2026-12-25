import errno
import hashlib
import json
import locale
import os
import stat
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

from vntts import release_runtime, voice_candidate_cache
from vntts.audio.store import SharedAudioStoreError, link_shared_audio
from vntts.data_folder import _copy_folder, _make_redirect
from vntts.document_identity import file_sha256, sha256_file
from vntts.path_safety import copy_regular_file


@contextmanager
def windows_reader(path, *, sharing):
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    generic_read, open_existing, normal_attributes = 0x80000000, 3, 0x80
    handle = kernel32.CreateFileW(
        str(path), generic_read, sharing, None, open_existing, normal_attributes, None
    )
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        if not kernel32.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


@unittest.skipUnless(sys.platform == "win32", "Native Windows filesystem semantics")
class WindowsStorageTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_hash_and_copy_refuse_a_sharing_violation_then_retry(self):
        source, target = self.root / "source.dll", self.root / "target.dll"
        payload = b"\x00\xff\r\n\x1aDLL"
        source.write_bytes(payload)
        target.write_bytes(b"existing destination")

        with windows_reader(source, sharing=0):
            with self.assertRaises(PermissionError) as direct:
                sha256_file(source)
            self.assertEqual(direct.exception.errno, errno.EACCES)
            with self.assertRaises(ValueError) as wrapped:
                file_sha256(source)
            self.assertIsInstance(wrapped.exception.__cause__, PermissionError)
            with self.assertRaises(PermissionError):
                copy_regular_file(source, target)
            self.assertEqual(target.read_bytes(), b"existing destination")

        self.assertEqual(
            sha256_file(source, chunk_size=2), hashlib.sha256(payload).hexdigest()
        )
        copy_regular_file(source, target)
        self.assertEqual(target.read_bytes(), payload)
        source.unlink()

    def test_direct_recursive_and_runtime_copies_preserve_primary_stream_metadata(self):
        runtimes = self.root / "speech-runtimes"
        runtime = runtimes / release_runtime.BACKEND
        runtime.mkdir(parents=True)
        dll = runtime / "engine.dll"
        executable = runtime / "python.exe"
        dll_payload = (
            Path(os.environ["SystemRoot"]) / "System32" / "kernel32.dll"
        ).read_bytes()
        executable_payload = Path(sys.executable).read_bytes()
        dll.write_bytes(dll_payload)
        executable.write_bytes(executable_payload)
        alternate_stream = dll.with_name(dll.name + ":metadata")
        alternate_stream.write_bytes(b"separate stream")
        os.utime(dll, ns=(1_600_000_000_000_000_000,) * 2)
        dll.chmod(stat.S_IREAD)
        original = dll.stat()
        self.assertTrue(original.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
        self.assertEqual(sha256_file(dll), hashlib.sha256(dll_payload).hexdigest())

        def verify_dll(copied):
            self.assertEqual(copied.read_bytes(), dll_payload)
            info = copied.stat()
            self.assertEqual(info.st_mtime_ns, original.st_mtime_ns)
            self.assertTrue(info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
            with self.assertRaises(FileNotFoundError):
                copied.with_name(copied.name + ":metadata").read_bytes()

        destination = self.root / dll.name
        copy_regular_file(dll, destination, preserve_metadata=True)
        verify_dll(destination)

        tree = self.root / "copy"
        _copy_folder(runtime, tree)
        verify_dll(tree / dll.name)
        self.assertEqual((tree / executable.name).read_bytes(), executable_payload)

        def probe(command, **_kwargs):
            interpreter = Path(command[0])
            self.assertEqual(interpreter.read_bytes(), executable_payload)
            verify_dll(interpreter.with_name(dll.name))
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "executable": str(interpreter),
                        "prefix": str(interpreter.parent),
                        "base_prefix": str(interpreter.parent),
                        "modules": {},
                    }
                ),
            )

        report = release_runtime._probe_relocated_runtime(
            runtimes, platform_name="win32", run=probe, probe_modules=()
        )
        self.assertFalse(Path(report["executable"]).exists())
        self.assertEqual(alternate_stream.read_bytes(), b"separate stream")

    def test_recursive_copy_refuses_external_junction_before_acquiring_its_files(self):
        source, outside, target = (
            self.root / name for name in ("source", "outside", "target")
        )
        source.mkdir()
        outside.mkdir()
        sentinel = outside / "owned.dll"
        sentinel.write_bytes(b"outside source")
        junction = source / "alias"
        _make_redirect(junction, outside)
        self.assertTrue(junction.is_junction())

        with self.assertRaisesRegex(OSError, "directory junction"):
            _copy_folder(source, target)
        self.assertFalse(target.exists())
        self.assertEqual(sentinel.read_bytes(), b"outside source")
        junction.rmdir()
        file = source / "owned.dll"
        file.write_bytes(b"owned source")
        _copy_folder(source, target)
        self.assertEqual((target / file.name).read_bytes(), b"owned source")

    def test_junction_swap_before_candidate_removal_preserves_its_target(self):
        root = self.root / "candidates"
        candidate = root / ("a" * 24)
        candidate.mkdir(parents=True)
        manifest = candidate / "manifest.json"
        manifest.write_bytes(b"{}")
        inspected = self.root / "inspected"
        jobs = self.root / "jobs"
        remove = voice_candidate_cache._remove_candidate

        def replace_before_remove(directory, signature):
            self.assertEqual(directory, candidate)
            directory.rename(inspected)
            _make_redirect(directory, inspected)
            self.assertTrue(directory.is_junction())
            return remove(directory, signature)

        with patch.object(
            voice_candidate_cache, "_remove_candidate", replace_before_remove
        ):
            self.assertEqual(
                voice_candidate_cache.prune_obsolete_voice_candidate_caches(root, jobs),
                (),
            )
        self.assertEqual((inspected / manifest.name).read_bytes(), b"{}")
        self.assertEqual(
            voice_candidate_cache.prune_obsolete_voice_candidate_caches(root, jobs), ()
        )
        candidate.rmdir()
        inspected.rename(candidate)
        self.assertEqual(
            voice_candidate_cache.prune_obsolete_voice_candidate_caches(root, jobs),
            (candidate,),
        )

    def test_candidate_removal_retries_after_native_file_lock(self):
        root = self.root / "candidates"
        candidate = root / ("a" * 24)
        candidate.mkdir(parents=True)
        (candidate / "manifest.json").write_bytes(b"{}")
        locked = candidate / "reference.wav"
        locked.write_bytes(b"recording")
        jobs = self.root / "jobs"

        file_share_read_write = 3
        with windows_reader(locked, sharing=file_share_read_write):
            self.assertEqual(
                voice_candidate_cache.prune_obsolete_voice_candidate_caches(root, jobs),
                (),
            )
            (remaining,) = (path for path in root.iterdir() if path.is_dir())
            self.assertEqual((remaining / locked.name).read_bytes(), b"recording")

        self.assertEqual(
            voice_candidate_cache.prune_obsolete_voice_candidate_caches(root, jobs),
            (remaining,),
        )
        self.assertFalse(remaining.exists())
        self.assertFalse(candidate.exists())

    def test_wav_link_reports_native_replace_failure_and_reuses_after_release(self):
        from tests.pregeneration.job_fixtures import clean_wav_bytes

        source, target = self.root / "saved.wav", self.root / "existing.wav"
        payload = clean_wav_bytes()
        source.write_bytes(payload)
        target.write_bytes(payload)

        file_share_read_write = 3
        with windows_reader(target, sharing=file_share_read_write):
            with self.assertRaisesRegex(
                SharedAudioStoreError, "Cannot hard-link"
            ) as failure:
                link_shared_audio(source, target)
            cause = failure.exception.__cause__
            self.assertIsInstance(cause, OSError)
            self.assertIn(cause.winerror, (5, 32))
            self.assertFalse(source.samefile(target))
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(list(self.root.glob("*.link")), [])

        link_shared_audio(source, target)
        self.assertTrue(source.samefile(target))
        source.unlink()
        self.assertEqual(target.read_bytes(), payload)

    def test_cross_volume_wav_link_preserves_existing_output_without_copying(self):
        from tests.pregeneration.job_fixtures import clean_wav_bytes

        other = next(
            (
                path
                for path in (Path(os.environ["LOCALAPPDATA"]), Path.cwd())
                if path.stat().st_dev != self.root.stat().st_dev
            ),
            None,
        )
        if other is None:
            self.skipTest("No second Windows volume for native hard-link failure")
        source = self.root / "saved.wav"
        payload = clean_wav_bytes()
        source.write_bytes(payload)
        with TemporaryDirectory(dir=other) as directory:
            target = Path(directory) / "existing.wav"
            target.write_bytes(payload)
            identity = target.stat().st_ino
            with self.assertRaisesRegex(
                SharedAudioStoreError, "same filesystem"
            ) as failure:
                link_shared_audio(source, target)
            self.assertEqual(
                failure.exception.__cause__.winerror, 17
            )  # ERROR_NOT_SAME_DEVICE
            self.assertEqual(target.stat().st_ino, identity)
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_default_text_encoding_with_utf8_mode_disabled(self):
        encoding = locale.getencoding()
        if encoding.lower().replace("-", "") in {"utf8", "cp65001"}:
            self.skipTest("Windows ANSI code page is UTF-8")
        text = next(
            (
                character
                for character in "éŹЯ東中한กاשα"
                if character.encode(encoding, "ignore")
            ),
            None,
        )
        self.assertIsNotNone(text, f"No test character for {encoding}")
        source, alias = self.root / "story.jsonl", self.root / "alias.jsonl"
        source.write_bytes(
            f'{{"title": "{text}"}}\r\n{{"line_id": "line-1"}}\r\n'.encode(encoding)
        )
        alias.hardlink_to(source)

        script = dedent(
            """
            import json
            import locale
            import sys
            from pathlib import Path
            from vntts.path_safety import open_regular_text, read_regular_text

            path = Path(sys.argv[1])
            complete = read_regular_text(path)
            with open_regular_text(path) as stream:
                metadata = json.loads(stream.readline())
                lines = [json.loads(line) for line in stream]
            path.unlink()
            print(json.dumps([sys.flags.utf8_mode, locale.getencoding(), complete, metadata, lines]))
            """
        )
        result = subprocess.run(
            [sys.executable, "-X", "utf8=0", "-c", script, str(alias)],
            capture_output=True,
            text=True,
            encoding="ascii",
            timeout=30,
            check=True,
        )
        self.assertEqual(
            json.loads(result.stdout),
            [
                0,
                encoding,
                f'{{"title": "{text}"}}\n{{"line_id": "line-1"}}\n',
                {"title": text},
                [{"line_id": "line-1"}],
            ],
        )
        self.assertTrue(source.is_file())
        self.assertFalse(alias.exists())

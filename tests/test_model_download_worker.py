import os
import unittest
from contextlib import ExitStack
from multiprocessing import Pipe, active_children
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

import psutil

from vntts.huggingface_assets import AssetProgress
from vntts.model_assets import ModelDownloadCancelled
from vntts.model_download_worker import (
    _download,
    _open_temporary_blobs,
    download_model_snapshot,
)

_BLOB = "a" * 64
_PARTIAL = f"{_BLOB}.1234abcd.incomplete"


def _interrupted_files(sender, source, _revision, cache, *_):
    with sender, ExitStack() as stack:
        blobs = cache / f"models--{source.replace('/', '--')}" / "blobs"
        for path in (
            blobs / _PARTIAL,
            blobs / _BLOB,
            blobs / f"{_BLOB}.incomplete",
            cache / _PARTIAL,
        ):
            stack.enter_context(path.open("wb")).write(b"data")
        sender.send(AssetProgress("downloading", "Model", completed_bytes=1))
        sleep(60)


def _transfer_fixture(
    sender, source, _revision, _cache_dir, _patterns, _asset, _force=False
):
    with sender:
        progress = AssetProgress("downloading", "Model", completed_bytes=1)
        sender.send(progress)
        if source == "error":
            sender.send(("PermissionError", "cache is read-only"))
            return
        if source == "retry":
            sender.send(None)
            return
        sender.send(progress)
        sleep(60)


class ModelDownloadWorkerTest(unittest.TestCase):
    def test_worker_failure_preserves_the_underlying_reason(self):
        with patch("vntts.model_download_worker._download", _transfer_fixture):
            with self.assertRaisesRegex(
                RuntimeError, "PermissionError.*cache is read-only"
            ):
                self._download("error", Event(), lambda _: None)
        self._assert_worker_stopped()

    def test_child_resolves_current_login_locally_and_redacts_transfer_errors(self):
        receiver, sender = Pipe(duplex=False)
        with (
            receiver,
            patch(
                "vntts.model_download_worker.hub_download_token",
                return_value="private-token",
            ),
            patch(
                "vntts.model_download_worker.download_snapshot",
                side_effect=RuntimeError("failed private-token"),
            ) as download,
        ):
            _download(sender, "owner/model", "a" * 40, Path("."), None, "Model")
            self.assertEqual(download.call_args.kwargs["token"], "private-token")
            self.assertEqual(receiver.recv(), ("RuntimeError", "failed <redacted>"))

    def test_child_sends_exception_message_to_the_manager(self):
        receiver, sender = Pipe(duplex=False)
        with receiver:
            with patch(
                "vntts.model_download_worker.download_snapshot",
                side_effect=PermissionError("cache is read-only"),
            ):
                _download(sender, "owner/model", "a" * 40, Path("."), None, "Model")
            self.assertEqual(receiver.recv(), ("PermissionError", "cache is read-only"))

    def test_stalled_worker_is_reaped_before_retry(self):
        elapsed = 0.0
        updates = []

        def report(progress):
            nonlocal elapsed
            updates.append(progress)
            elapsed += 31

        with patch("vntts.model_download_worker._download", _transfer_fixture):
            with patch("vntts.model_download_worker.monotonic", lambda: elapsed):
                with self.assertRaisesRegex(TimeoutError, "stopped making progress"):
                    self._download("stalled", Event(), report)
            self.assertEqual(len(updates), 2)
            self._assert_worker_stopped()
            self._download("retry", Event(), updates.append)
            self._assert_worker_stopped()

    def test_stop_reaps_worker_without_waiting_for_a_new_callback(self):
        cancelled = Event()
        with patch("vntts.model_download_worker._download", _transfer_fixture):
            with self.assertRaises(ModelDownloadCancelled):
                self._download("stalled", cancelled, lambda _: cancelled.set())
        self._assert_worker_stopped()

    def test_cancel_only_removes_the_workers_unique_unfinished_blob(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            blobs = cache / "models--owner--model" / "blobs"
            blobs.mkdir(parents=True)
            other = blobs / f"{_BLOB}.abcde123.incomplete"
            cancelled = Event()
            with (
                other.open("wb"),
                patch("vntts.model_download_worker._download", _interrupted_files),
                self.assertRaises(ModelDownloadCancelled),
            ):
                download_model_snapshot(
                    "owner/model",
                    revision="a" * 40,
                    cache_dir=cache,
                    cancelled=cancelled,
                    progress=lambda _: cancelled.set(),
                )
            self._assert_worker_stopped()
            self.assertFalse((blobs / _PARTIAL).exists())
            self.assertTrue(other.exists())
            self.assertTrue((blobs / _BLOB).exists())
            self.assertTrue((blobs / f"{_BLOB}.incomplete").exists())
            self.assertTrue((cache / _PARTIAL).exists())

    def test_worker_files_match_by_directory_identity_and_keep_the_cache_path(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            blobs = cache / "models--owner--model" / "blobs"
            blobs.mkdir(parents=True)
            alias = blobs / ".." / "blobs"
            if os.name == "nt":
                alias = Path("\\\\?\\" + str(blobs.resolve()))
            target = blobs / _PARTIAL
            target.touch()
            opened = [
                SimpleNamespace(path=str(cache / "gone" / _PARTIAL)),
                SimpleNamespace(path=str(cache / _PARTIAL)),
                SimpleNamespace(path=str(alias / _PARTIAL)),
            ]
            with patch.object(psutil.Process, "open_files", return_value=opened):
                self.assertEqual(
                    _open_temporary_blobs(os.getpid(), cache, "owner/model"), {target}
                )

    def test_unavailable_file_list_does_not_prevent_worker_shutdown(self):
        cancelled = Event()
        with (
            patch("vntts.model_download_worker._download", _transfer_fixture),
            patch.object(
                psutil.Process, "open_files", side_effect=psutil.AccessDenied()
            ),
            self.assertRaises(ModelDownloadCancelled),
        ):
            self._download("stalled", cancelled, lambda _: cancelled.set())
        self._assert_worker_stopped()

    @staticmethod
    def _download(source, cancelled, report):
        download_model_snapshot(
            source,
            revision="a" * 40,
            cache_dir=Path("."),
            cancelled=cancelled,
            progress=report,
        )

    def _assert_worker_stopped(self):
        self.assertFalse(
            any(child.name == "model-download" for child in active_children())
        )

    def test_public_asset_filters_and_late_progress_are_safe(self):
        receiver, sender = Pipe(duplex=False)
        with receiver:
            with patch("vntts.model_download_worker.download_snapshot") as transfer:
                _download(
                    sender,
                    "owner/model",
                    "a" * 40,
                    Path("."),
                    ["model.bin"],
                    "Public model",
                )
                options = transfer.call_args.kwargs
                self.assertEqual(options["allow_patterns"], ["model.bin"])
                self.assertEqual(options["asset"], "Public model")
                self.assertIsNone(receiver.recv())
                options["progress"](AssetProgress("downloading", "Public model"))

    def test_explicit_repair_forces_a_new_hub_transfer(self):
        receiver, sender = Pipe(duplex=False)
        with (
            receiver,
            patch("vntts.model_download_worker.download_snapshot") as transfer,
        ):
            _download(
                sender,
                "owner/model",
                "a" * 40,
                Path("."),
                ["model.gguf"],
                "Model",
                True,
            )
            self.assertTrue(transfer.call_args.kwargs["force_download"])
            self.assertIsNone(receiver.recv())

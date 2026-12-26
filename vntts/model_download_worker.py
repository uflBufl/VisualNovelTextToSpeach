"""Run a Hugging Face model transfer with a cancellable process boundary."""

import logging
import multiprocessing
import re
from collections.abc import Callable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import Event
from time import monotonic

import psutil

from vntts.cleanup import cleanup_on_exit
from vntts.huggingface_assets import AssetProgress, download_snapshot
from vntts.huggingface_auth import hub_download_token
from vntts.model_assets import ModelDownloadCancelled

_STALL_TIMEOUT = 60.0
_TEMP_BLOB = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})\.[a-f0-9]{8}\.incomplete")


def _download(
    sender: Connection,
    source: str,
    revision: str,
    cache_dir: Path,
    allow_patterns: list[str] | None,
    asset: str,
    force_download: bool = False,
) -> None:
    def report(event: AssetProgress) -> None:
        try:
            sender.send(event)
        except OSError:
            # Hub progress finalizers can outlive the transfer connection.
            if not sender.closed:
                raise

    with sender:
        token: str | bool = False
        try:
            token = hub_download_token()
            download_snapshot(
                source,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                asset=asset,
                allow_patterns=allow_patterns,
                progress=report,
                force_download=force_download,
            )
        except Exception as error:
            message = str(error)
            if isinstance(token, str):
                message = message.replace(token, "<redacted>")
            sender.send((type(error).__name__, message))
        else:
            sender.send(None)


def _open_temporary_blobs(pid: int, cache_dir: Path, source: str) -> set[Path]:
    # Hub makes a unique temporary file per writer. A directory scan would
    # also find other transfers and older, resumable <etag>.incomplete files.
    try:
        opened = psutil.Process(pid).open_files()
    except OSError, psutil.Error:
        # A worker may have exited or the OS may deny inspection.
        return set()
    blobs = cache_dir / f"models--{source.replace('/', '--')}" / "blobs"
    partials = set()
    for entry in opened:
        path = Path(entry.path)
        if not _TEMP_BLOB.fullmatch(path.name):
            continue
        # Windows can report a short or extended path for the same cache.
        # Compare directory identities and unlink only through our own path.
        try:
            if path.parent.samefile(blobs):
                partials.add(blobs / path.name)
        except OSError:
            continue
    return partials


def _stop(process: BaseProcess, cache_dir: Path, source: str) -> None:
    with cleanup_on_exit(process.close, description="Model download process close"):
        if process.pid is None:
            return
        process.join(0.2)
        if process.is_alive():
            partials = _open_temporary_blobs(process.pid, cache_dir, source)
            process.kill()
            process.join()
            # Forced termination bypasses the Hub's own finally block.
            for path in partials:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning(
                        "Could not remove interrupted model download", exc_info=True
                    )


def download_model_snapshot(
    source: str,
    *,
    revision: str,
    cache_dir: Path,
    cancelled: Event,
    progress: Callable[[AssetProgress], None],
    allow_patterns: list[str] | None = None,
    asset: str = "Qwen3-TTS model",
    force_download: bool = False,
) -> None:
    if cancelled.is_set():
        raise ModelDownloadCancelled("Download stopped")
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender:
        process = context.Process(
            target=_download,
            args=(
                sender,
                source,
                revision,
                cache_dir,
                allow_patterns,
                asset,
                force_download,
            ),
            name="model-download",
            daemon=True,
        )
        # Xet's native retries can outlive Python callbacks. Reap the writer
        # before handing the same Hugging Face cache to a retry.
        with cleanup_on_exit(
            lambda: _stop(process, cache_dir, source),
            description="Model download cleanup",
        ):
            process.start()
            sender.close()
            deadline = monotonic() + _STALL_TIMEOUT
            previous: tuple[int, ...] = (0, 0, 0)
            while not cancelled.is_set():
                if receiver.poll(0.1):
                    try:
                        event = receiver.recv()
                    except EOFError as error:
                        raise RuntimeError(
                            "Model download process exited early"
                        ) from error
                    if event is None:
                        return
                    if not isinstance(event, AssetProgress):
                        if isinstance(event, tuple) and len(event) == 2:
                            raise RuntimeError(
                                f"Model download failed ({event[0]}): {event[1]}"
                            )
                        raise RuntimeError(f"Model download failed ({event})")
                    current = (
                        event.completed_files or 0,
                        event.completed_bytes or 0,
                        event.reconstructed_bytes or 0,
                    )
                    completed = tuple(map(max, previous, current))
                    if completed != previous:
                        previous = completed
                        deadline = monotonic() + _STALL_TIMEOUT
                    progress(event)
                if monotonic() >= deadline:
                    raise TimeoutError("Model download stopped making progress")
            raise ModelDownloadCancelled("Download stopped")

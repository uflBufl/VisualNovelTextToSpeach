"""An isolated ASR worker shared by the batches in one voice plan."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from vntts.cleanup import attempt_cleanup, cleanup_on_exit

if TYPE_CHECKING:
    from vntts.preview_content_advisor import (
        PreviewContentCheck,
        _Cancellation,
        _SavedPreview,
    )

_CHECK_TIMEOUT_SECONDS = 300

type CheckPreviewBatch = Callable[
    [tuple[_SavedPreview, ...], bool, _Cancellation | None],
    tuple[PreviewContentCheck, ...],
]


def _check_previews(
    connection: Connection,
    root: Path,
    cancel_event: _Cancellation,
) -> None:
    try:
        # Limit only this optional worker, including native inference pools.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from vntts.preview_content_advisor import PreviewContentAdvisor

        advisor = PreviewContentAdvisor(root)
        transcriber: Callable[[bytes], str] | None = None

        def load_transcriber(install_model: bool) -> Callable[[bytes], str]:
            nonlocal transcriber
            if transcriber is None:
                transcriber = advisor._load_transcriber(install_model)
            return transcriber

        while not cancel_event.is_set():
            previews, install_model = connection.recv()
            try:
                # The parent owns checker.lock; the batch still owns each cache lock.
                checks = advisor._check_batch(
                    previews, install_model, cancel_event, load_transcriber
                )
            except Exception as error:
                connection.send(("error", str(error)))
            else:
                connection.send(("ok", checks))
    except EOFError, BrokenPipeError, ConnectionResetError:
        pass
    except Exception as error:
        connection.send(("fatal", str(error)))
    finally:
        connection.close()


def _close_worker(process: BaseProcess) -> None:
    with cleanup_on_exit(process.close, description="Preview worker handle close"):
        if process.pid is None:
            return
        failure = RuntimeError("Preview content worker cleanup failed")
        stopped = attempt_cleanup(
            lambda: process.join(0.2),
            description="Preview worker join",
            primary_error=failure,
        )
        if process.is_alive() or not stopped:
            stopped = (
                attempt_cleanup(
                    process.terminate,
                    description="Preview worker terminate",
                    primary_error=failure,
                )
                and stopped
            )
            stopped = (
                attempt_cleanup(
                    lambda: process.join(2),
                    description="Preview worker termination join",
                    primary_error=failure,
                )
                and stopped
            )
        if process.is_alive() or not stopped:
            stopped = (
                attempt_cleanup(
                    process.kill,
                    description="Preview worker kill",
                    primary_error=failure,
                )
                and stopped
            )
            stopped = (
                attempt_cleanup(
                    lambda: process.join(2),
                    description="Preview worker kill join",
                    primary_error=failure,
                )
                and stopped
            )
        if process.is_alive():
            failure.add_note("Preview content worker did not stop")
            stopped = False
        if not stopped:
            raise failure


def _wait_for_checks(
    process: BaseProcess,
    receiver: Connection,
    cancel_event: _Cancellation | None,
) -> tuple[PreviewContentCheck, ...] | str:
    from vntts.preview_content_advisor import (
        PreviewContentCheck,
        PreviewContentCheckError,
        _raise_if_cancelled,
    )

    deadline = monotonic() + _CHECK_TIMEOUT_SECONDS
    while True:
        _raise_if_cancelled(cancel_event)
        if receiver.poll(0.1):
            message = receiver.recv()
            _raise_if_cancelled(cancel_event)
            if isinstance(message, tuple) and len(message) == 2:
                status, result = message
                if status == "error" and isinstance(result, str):
                    return result
                if status == "fatal" and isinstance(result, str):
                    raise PreviewContentCheckError(result)
                if (
                    status == "ok"
                    and isinstance(result, tuple)
                    and all(isinstance(check, PreviewContentCheck) for check in result)
                ):
                    return result
            raise PreviewContentCheckError("Invalid preview content worker result")
        if not process.is_alive():
            raise PreviewContentCheckError(
                f"Preview content worker exited unexpectedly ({process.exitcode})"
            )
        if monotonic() >= deadline:
            raise PreviewContentCheckError("Preview content check timed out")


@contextmanager
def _start_worker(root: Path) -> Iterator[tuple[BaseProcess, Connection]]:
    context = multiprocessing.get_context("spawn")
    connection, child = context.Pipe()
    with cleanup_on_exit(child.close, description="Preview child pipe close"):
        with ExitStack() as pipes:
            pipes.enter_context(
                cleanup_on_exit(
                    connection.close, description="Preview parent pipe close"
                )
            )
            worker_cancel = context.Event()
            process = context.Process(
                target=_check_previews,
                args=(child, root, worker_cancel),
                daemon=True,
                name="preview-content-check",
            )
            with (
                cleanup_on_exit(
                    lambda: _close_worker(process), description="Preview worker cleanup"
                ),
                pipes.pop_all(),
                cleanup_on_exit(
                    worker_cancel.set, description="Preview worker cancellation"
                ),
            ):
                process.start()
                child.close()
                yield process, connection


@contextmanager
def open_preview_content_worker(root: Path) -> Iterator[CheckPreviewBatch]:
    """Start only on the first uncached batch; reap on cancellation or completion."""
    from vntts.preview_content_advisor import (
        PreviewContentCheckError,
        _raise_if_cancelled,
    )

    active: tuple[BaseProcess, Connection] | None = None
    with ExitStack() as resources:

        def check(
            previews: tuple[_SavedPreview, ...],
            install_model: bool,
            cancel_event: _Cancellation | None,
        ) -> tuple[PreviewContentCheck, ...]:
            nonlocal active
            try:
                _raise_if_cancelled(cancel_event)
                if active is None:
                    active = resources.enter_context(_start_worker(root))
                process, connection = active
                connection.send((previews, install_model))
                result = _wait_for_checks(process, connection, cancel_event)
            except BaseException as error:
                active = None
                with cleanup_on_exit(
                    resources.close, description="Preview worker reset"
                ):
                    if not isinstance(error, Exception) or isinstance(
                        error, PreviewContentCheckError
                    ):
                        raise
                    raise PreviewContentCheckError(
                        f"Preview content worker failed: {error}"
                    ) from error
            if isinstance(result, str):
                raise PreviewContentCheckError(result)
            return result

        yield check


def check_in_process(
    root: Path,
    previews: tuple[_SavedPreview, ...],
    install_model: bool,
    cancel_event: _Cancellation | None,
) -> tuple[PreviewContentCheck, ...]:
    with open_preview_content_worker(root) as check:
        return check(previews, install_model, cancel_event)

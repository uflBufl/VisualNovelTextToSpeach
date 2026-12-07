"""Reuse the offline ASR model across source-audio publishing requests."""

import json
import logging
import os
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
from time import monotonic
from typing import IO

from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.game_audio_decoder import Cancellation
from vntts.source_audio_process import SourceAudioProcess
from vntts.source_audio_progress import (
    PROGRESS_PREFIX,
    SourceAudioProgress,
    parse_source_audio_progress,
)

_REQUEST_FILE = "semantic-request.json"
_RESULT_PREFIX = "VNTTS_SEMANTICS_RESULT "
_logger = logging.getLogger(__name__)


class SourceAudioWorkerError(RuntimeError):
    pass


class SourceAudioWorkerCancelled(SourceAudioWorkerError):
    pass


class SourceAudioSemanticWorker:
    def __init__(
        self, popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen
    ) -> None:
        self._popen_factory = popen_factory
        self._lock = Lock()
        self._closed = Event()
        self._owner: SourceAudioProcess | None = None
        self._input: IO[str] | None = None
        self._reader: Thread | None = None
        self._lines: SimpleQueue[str | None] = SimpleQueue()

    def run(
        self,
        command: Sequence[str],
        arguments: Sequence[str],
        cancellation: Cancellation | None,
        report: Callable[[SourceAudioProgress], None],
        *,
        environment: dict[str, str],
    ) -> tuple[str, float | None]:
        while not self._lock.acquire(timeout=0.1):
            self._check_cancelled(cancellation)
        try:
            self._check_cancelled(cancellation)
            return self._run(command, arguments, cancellation, report, environment)
        finally:
            self._lock.release()

    def _run(
        self,
        command: Sequence[str],
        arguments: Sequence[str],
        cancellation: Cancellation | None,
        report: Callable[[SourceAudioProgress], None],
        environment: dict[str, str],
    ) -> tuple[str, float | None]:
        diagnostics: deque[str] = deque(maxlen=32)
        try:
            if self._owner is not None and self._owner.process.poll() is not None:
                self._stop()
            if self._owner is None:
                self._start(command, environment)
            assert self._owner is not None and self._input is not None
            (self._owner.directory / _REQUEST_FILE).write_text(
                json.dumps(list(arguments)), encoding="utf-8"
            )
            # A fixed-size signal keeps pipe writes bounded for large selections.
            self._input.write("\n")
            self._input.flush()
            while True:
                self._check_cancelled(cancellation)
                try:
                    line = self._lines.get(timeout=0.1)
                except Empty:
                    continue
                if line is None:
                    raise SourceAudioWorkerError("Source-audio analysis worker exited")
                if line.startswith(_RESULT_PREFIX):
                    result = json.loads(line[len(_RESULT_PREFIX) :])
                    self._check_cancelled(cancellation)
                    if result["error"] is not None:
                        raise SourceAudioWorkerError(result["error"])
                    return result["model_state"], result["model_load_ms"]
                progress = (
                    parse_source_audio_progress(line[len(PROGRESS_PREFIX) :])
                    if line.startswith(PROGRESS_PREFIX)
                    else None
                )
                if progress is not None:
                    report(progress)
                elif line.strip():
                    diagnostics.append(line[-1024:])
        except BaseException as error:
            attempt_cleanup(
                self._stop,
                description="Source-audio analysis worker cleanup",
                primary_error=error,
            )
            raise
        finally:
            if diagnostics:
                _logger.info(
                    "Source-audio analysis worker output\n%s", "".join(diagnostics)
                )

    def _start(self, command: Sequence[str], environment: dict[str, str]) -> None:
        self._owner = SourceAudioProcess(
            command,
            popen_factory=self._popen_factory,
            environment=environment,
            interactive=True,
        )
        process = self._owner.process
        if process.stdin is None or process.stdout is None:
            raise SourceAudioWorkerError(
                "Source-audio analysis worker pipes are missing"
            )
        self._input, process.stdin = process.stdin, None
        output, process.stdout = process.stdout, None
        self._lines = SimpleQueue()
        self._reader = Thread(
            target=self._read,
            args=(output, self._lines),
            daemon=True,
            name="vntts-source-audio-worker",
        )
        self._reader.start()

    @staticmethod
    def _read(output: IO[str], lines: SimpleQueue[str | None]) -> None:
        try:
            with output:
                for line in output:
                    lines.put(line)
        except OSError, UnicodeError:
            _logger.exception("Could not read source-audio analysis worker output")
        finally:
            lines.put(None)

    def _check_cancelled(self, cancellation: Cancellation | None) -> None:
        if self._closed.is_set() or cancellation is not None and cancellation.is_set():
            raise SourceAudioWorkerCancelled("Source-audio analysis was cancelled")

    def _stop(self) -> None:
        owner, self._owner = self._owner, None
        stdin, self._input = self._input, None
        reader, self._reader = self._reader, None
        with cleanup_on_exit(
            lambda: stdin.close() if stdin is not None else None,
            description="Source-audio analysis input cleanup",
        ):
            if owner is not None:
                owner.close()
            if reader is not None and reader.ident is not None:
                reader.join(timeout=5)
                if reader.is_alive():
                    raise SourceAudioWorkerError(
                        "Source-audio analysis output did not close"
                    )

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            with cleanup_on_exit(
                self._stop, description="Source-audio analysis worker shutdown"
            ):
                if self._owner is not None and self._input is not None:
                    self._input.close()
                    with suppress(subprocess.TimeoutExpired):
                        self._owner.process.wait(timeout=1)


def main() -> int:
    from vntts.worker_stdio import restore_worker_stdio

    restore_worker_stdio(include_stdin=True)
    if sys.stdin is None or sys.stdout is None:
        return 1

    from r1999extractor.source_audio_progress import SourceAudioProgressStream
    from r1999extractor.source_audio_semantics import (
        WhisperTranscriber,
        create_parser,
        publish_source_audio_semantic_evidence,
        sha256_control_path,
    )

    request_path = Path(os.environ["TMPDIR"]) / _REQUEST_FILE
    parser = create_parser()
    transcriber: Callable[[bytes], str] | None = None
    loaded_identity: tuple[Path, str, str] | None = None

    for _ in sys.stdin:
        state = "unused"
        load_ms: float | None = None
        error = None
        try:
            options = parser.parse_args(
                json.loads(request_path.read_text(encoding="utf-8"))
            )
            model_path = options.model.resolve()

            def transcribe(payload: bytes) -> str:
                nonlocal transcriber, loaded_identity, state, load_ms
                if state == "unused":
                    identity = (
                        model_path,
                        sha256_control_path(model_path),
                        options.device,
                    )
                    if identity != loaded_identity or transcriber is None:
                        transcriber = None
                        started = monotonic()
                        transcriber = WhisperTranscriber(
                            model_path, device=options.device
                        )
                        loaded_identity = identity
                        load_ms = (monotonic() - started) * 1000
                        state = "loaded"
                    else:
                        state = "reused"
                assert transcriber is not None
                return transcriber(payload)

            result = publish_source_audio_semantic_evidence(
                options.story_index,
                options.bank_index,
                options.evidence_output,
                options.story_output,
                model_path,
                chapters=options.chapter,
                decoder=options.decoder,
                device=options.device,
                cache_dir=options.cache_dir,
                transcriber=transcribe,
                progress=SourceAudioProgressStream(),
            )
            binding = result.metadata.get("source_audio_semantics", {})
            print(
                f"Applied {binding.get('applied_count', 0)} source-audio decisions "
                f"({binding.get('cache_hits', 0)} cached, {binding.get('asr_calls', 0)} ASR calls)",
                flush=True,
            )
        except Exception as failure:
            _logger.exception("Source-audio analysis failed")
            error = str(failure) or type(failure).__name__
        print(
            _RESULT_PREFIX
            + json.dumps(
                {"error": error, "model_state": state, "model_load_ms": load_ms}
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

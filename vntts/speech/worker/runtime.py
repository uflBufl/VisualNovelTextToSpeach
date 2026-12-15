"""Launch a worker probe and verify its interpreter and module origins."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from vntts.application_bundle import get_bundle_root, source_root
from vntts.speech.errors import (
    SpeechRuntimeError,
    TTSConfigurationError,
)
from vntts.speech.runtime import platform as runtime_platform
from vntts.speech.runtime.paths import RuntimePaths
from vntts.speech.runtime.preparation import Cancellation
from vntts.speech.worker.bootstrap import write_frame

if TYPE_CHECKING:
    from vntts.speech.runtime.ownership import RuntimeUse
    from vntts.speech.worker.messages import FrameDocument


def _worker_bootstrap(backend: str) -> str:
    module = (
        "vntts.speech.backends.chatterbox.mlx_worker"
        if backend == "chatterbox-nano" and runtime_platform.uses_chatterbox_mlx()
        else "vntts.speech.worker.bootstrap"
    )
    return (
        "import sys;"
        "source=sys.argv.pop(1);"
        "source and sys.path.insert(0,source);"
        f"from {module} import main;"
        "raise SystemExit(main())"
    )


def probe_speech_runtime(
    backend: str,
    paths: RuntimePaths,
    *,
    cancellation: Cancellation = None,
    runtime_use: RuntimeUse | None = None,
) -> FrameDocument:
    """Use the real worker import/provenance gate without loading model weights."""
    from vntts.speech.runtime.ownership import claim_runtime
    from vntts.speech.runtime.preparation import run_runtime_command
    from vntts.speech.worker.protocol import _read_frame

    root, interpreter, site = paths
    request = BytesIO()
    write_frame(
        request,
        {
            "type": "runtime_probe",
            "backend": backend,
            "runtime_site": str(site),
        },
    )
    bundle_root = get_bundle_root()
    use: RuntimeUse | None = runtime_use or claim_runtime(backend, root)
    try:
        # Cache the imports during Models preparation for later playback.
        # Bundled and externally managed runtimes must stay read-only.
        bytecode_flags = [] if use is not None and bundle_root is None else ["-B"]
        output = run_runtime_command(
            [
                str(interpreter),
                "-I",
                *bytecode_flags,
                "-u",
                "-c",
                _worker_bootstrap(backend),
                "" if bundle_root else str(source_root()),
            ],
            cancellation=cancellation,
            input_bytes=request.getvalue(),
            timeout=120,
            runtime_use=use,
        )
    finally:
        if runtime_use is None and use is not None:
            use.close()
    frame = _read_frame(BytesIO(output))
    health: FrameDocument = frame[0] if frame else {}
    if health.get("type") != "runtime_health":
        raise TTSConfigurationError(
            "Speech runtime verification failed; installation was not accepted."
        )
    _validate_worker_runtime(health, backend, paths)
    return health


def _validate_worker_runtime(
    health: FrameDocument, backend: str, paths: RuntimePaths
) -> None:
    if health.get("backend") != backend:
        raise SpeechRuntimeError(
            "Speech runtime verification failed: unexpected backend."
        )
    root, interpreter, site = paths
    for key, expected in (
        ("interpreter", interpreter),
        ("prefix", root),
        ("runtime_site", site),
    ):
        reported = health.get(key)
        if (
            not isinstance(reported, str)
            or not reported
            or Path(reported).resolve() != expected.resolve()
        ):
            raise SpeechRuntimeError(
                f"Speech runtime verification failed: unexpected {key}."
            )

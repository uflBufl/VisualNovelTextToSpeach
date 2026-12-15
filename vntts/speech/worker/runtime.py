"""Resolve and probe an isolated speech interpreter without loading a model."""

from __future__ import annotations

import os
import sys
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

from vntts import runtime_platform
from vntts.runtime_paths import (
    RUNTIME_ENVIRONMENT_VARIABLES,
    get_bundle_root,
    is_bundled_path,
    resolve_speech_runtime_root,
    source_root,
)
from vntts.runtime_platform import runtime_project_name
from vntts.runtime_preparation import Cancellation
from vntts.speech.errors import (
    SpeechRuntimeError,
    TTSConfigurationError,
)
from vntts.speech.worker.bootstrap import write_frame

if TYPE_CHECKING:
    from vntts.runtime_ownership import RuntimeUse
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


RuntimePaths: TypeAlias = tuple[Path, Path, Path]


def resolve_speech_runtime_paths(
    backend: str, runtime_directory: str | Path | None = None
) -> RuntimePaths:
    """Resolve one isolated backend runtime without starting its worker."""
    if backend not in RUNTIME_ENVIRONMENT_VARIABLES:
        raise TTSConfigurationError(f"Unsupported isolated backend: {backend!r}")
    configured = RUNTIME_ENVIRONMENT_VARIABLES[backend]
    folder = runtime_project_name(backend)
    configured_root = runtime_directory or os.environ.get(configured, "")
    root, bundle_root = resolve_speech_runtime_root(backend, configured_root)
    if sys.platform == "win32":
        interpreter = next(
            (
                candidate
                for candidate in (root / "python.exe", root / "Scripts/python.exe")
                if candidate.is_file()
            ),
            root / "python.exe",
        )
        site_packages_candidates = (root / "Lib/site-packages",)
    else:
        interpreter = root / "bin/python"
        site_packages_candidates = tuple(
            sorted((root / "lib").glob("python*/site-packages"))
        )
    site_packages = next(
        (candidate for candidate in site_packages_candidates if candidate.is_dir()),
        None,
    )
    if (
        not interpreter.is_file()
        or site_packages is None
        or (
            folder == "chatterbox-nano-mlx"
            and site_packages.parent.name != "python3.12"
        )
        or sum(candidate.is_dir() for candidate in site_packages_candidates) != 1
    ):
        if bundle_root is not None:
            remediation = "Reinstall the application from a complete release package."
        else:
            remediation = (
                f"Run `uv sync --project backends/{folder}`, then restart the app."
            )
        raise TTSConfigurationError(
            f"{backend} isolated runtime is unavailable at {root}. {remediation}"
        )
    if bundle_root is not None and not all(
        is_bundled_path(path, bundle_root) for path in (interpreter, site_packages)
    ):
        raise TTSConfigurationError(
            f"{backend} bundled runtime path leaves its owning directory"
        )
    return root, interpreter, site_packages.resolve()


def probe_speech_runtime(
    backend: str,
    paths: RuntimePaths,
    *,
    cancellation: Cancellation = None,
    runtime_use: RuntimeUse | None = None,
) -> FrameDocument:
    """Use the real worker import/provenance gate without loading model weights."""
    from vntts.runtime_ownership import claim_runtime
    from vntts.runtime_preparation import run_runtime_command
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

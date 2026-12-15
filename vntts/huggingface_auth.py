"""Optional Hub credentials shared by the Models catalog and speech workers."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from subprocess import Popen as launch_process
from typing import Literal
from urllib.parse import urlsplit

from vntts.application_directories import get_local_data_directory
from vntts.huggingface_assets import AssetProgress
from vntts.path_safety import read_regular_text
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.preparation import check_runtime_cancelled
from vntts.subprocess_utils import terminate_running_process

_HUB = "https://huggingface.co"
_TRUE = {"1", "ON", "YES", "TRUE"}
HubAccountStatus = Literal["anonymous", "signed-in", "external", "disabled"]


def _app_home() -> Path:
    return get_local_data_directory() / "models" / "huggingface"


def _environment_token() -> str:
    return (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip()


def _linked_login(home: Path) -> bool:
    # The SDK writes and refreshes these files in place. A link could redirect
    # that write into an unrelated CLI profile.
    return any(
        path.is_symlink() or path.is_junction()
        for path in (home.parent, home, home / "token", home / "stored_tokens")
    )


def _token_file() -> Path | None:
    app_token = _app_home() / "token"
    configured = os.environ.get("HF_TOKEN_PATH")
    paths: tuple[Path, ...]
    if configured:
        paths = (Path(os.path.expandvars(configured)).expanduser(), app_token)
    else:
        home = Path(
            os.path.expandvars(os.getenv("HF_HOME") or str(app_token.parent))
        ).expanduser()
        standard = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        paths = (home / "token", app_token, standard / "huggingface/token")
    for path in dict.fromkeys(paths):
        try:
            if (
                path.is_file()
                and path.stat().st_size
                and (path != app_token or not _linked_login(app_token.parent))
            ):
                return path
        except OSError:
            continue
    return None


def _disabled() -> bool:
    return (
        os.getenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() in _TRUE
        or os.getenv("HUGGINGFACE_CO_STAGING", "").upper() in _TRUE
        or os.getenv("HF_ENDPOINT", _HUB).rstrip("/") != _HUB
    )


def hub_account_status() -> HubAccountStatus:
    """Describe the local credential source without refreshing a secret."""
    if _disabled():
        return "disabled"
    if _environment_token():
        return "external"
    path = _token_file()
    if path is None:
        return "anonymous"
    return "signed-in" if path == _app_home() / "token" else "external"


def hub_download_token() -> str | Literal[False]:
    """Resolve at request time, including in spawned workers with a fresh SDK."""
    if _disabled():
        return False
    token = _environment_token()
    path = None if token else _token_file()
    if not token and path is None:
        return False

    from huggingface_hub import constants, get_token

    if constants.ENDPOINT != _HUB or constants.HF_HUB_DISABLE_IMPLICIT_TOKEN:
        return False
    if path is None:
        return token
    try:
        # The SDK caches HF_HOME at import. Let it refresh browser grants when
        # it owns this file, otherwise read the selected login, never a stale one.
        if path == Path(constants.HF_TOKEN_PATH):
            return get_token() or False
        return read_regular_text(path).strip() or False
    except OSError, UnicodeError:
        return False


def sign_out_of_hub() -> None:
    """Forget the app's local grant without touching Git or the user's CLI login."""
    if hub_account_status() != "signed-in":
        return
    home = _app_home()
    for name in ("stored_tokens", "token"):
        (home / name).unlink(missing_ok=True)


def _setup_environment(*, sign_in_only: bool) -> dict[str, str]:
    from vntts.model_assets import ModelAssetManager

    environment = ModelAssetManager().huggingface_environment()
    app_token = _app_home() / "token"
    if _linked_login(app_token.parent):
        raise TTSConfigurationError(
            "Cannot save the Hugging Face login through a link."
        )
    # Browser authorization may replace a stale credential. Only the app's
    # own token file and refresh metadata may be written by either setup.
    if not sign_in_only and not _environment_token():
        current = _token_file()
        if current is not None and current != app_token:
            environment["HF_TOKEN"] = read_regular_text(current).strip()
    if sign_in_only:
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            environment.pop(name, None)
    if Path(environment["HF_HOME"]) / "token" != app_token:
        environment["HF_TOKEN_PATH"] = str(app_token)
    else:
        environment.pop("HF_TOKEN_PATH", None)
    for name in (
        "HF_HUB_OFFLINE",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HUGGINGFACE_CO_STAGING",
    ):
        environment.pop(name, None)
    environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    environment["HF_ENDPOINT"] = _HUB
    return environment


def _consume_setup_events(
    process: subprocess.Popen[str],
    events: queue.Queue[str | None],
    cancel_event: threading.Event,
    continue_event: threading.Event,
    progress: Callable[[AssetProgress], None],
    authorize: Callable[[str, str, int], None],
) -> bool:
    completed = False
    while True:
        check_runtime_cancelled(cancel_event)
        try:
            line = events.get(timeout=0.1)
        except queue.Empty:
            continue
        if line is None:
            break
        event = json.loads(line)
        kind = event["kind"]
        if kind == "progress":
            progress(AssetProgress("resolving", event["message"]))
        elif kind == "authorization_pending":
            progress(AssetProgress("authorization", event["message"]))
        elif kind == "download":
            downloaded, total = event["downloaded"], event["total"]
            if (
                type(downloaded) is not int
                or type(total) is not int
                or not (0 <= downloaded <= total and total > 0)
            ):
                raise TTSConfigurationError("Invalid Pocket download progress")
            progress(
                AssetProgress(
                    "downloading",
                    "Pocket TTS voice cloning",
                    model_bytes=(downloaded, total),
                )
            )
        elif kind == "authorize":
            address = urlsplit(event["url"])
            if address.scheme != "https" or address.netloc != "huggingface.co":
                raise TTSConfigurationError("Unexpected Hugging Face sign-in address.")
            authorize(event["url"], event["code"], event["expires_in"])
        elif kind == "terms":
            from vntts.speech.backends.pocket.model import MODEL_URL

            continue_event.clear()
            authorize(MODEL_URL, "", 0)
            while not continue_event.wait(0.1):
                check_runtime_cancelled(cancel_event)
            check_runtime_cancelled(cancel_event)
            assert process.stdin is not None
            process.stdin.write("continue\n")
            process.stdin.flush()
        elif kind == "error":
            raise TTSConfigurationError(event["message"])
        elif kind == "ready":
            completed = True
    return completed


def _setup_event_reader(
    process: subprocess.Popen[str],
) -> tuple[queue.Queue[str | None], threading.Thread]:
    events: queue.Queue[str | None] = queue.Queue()

    def read_events() -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                events.put(line)
        except OSError, ValueError:
            pass
        finally:
            events.put(None)

    reader = threading.Thread(target=read_events, daemon=True, name="hub-setup")
    reader.start()
    return events, reader


def run_hub_setup(
    payload: dict[str, object],
    *,
    cancel_event: threading.Event,
    continue_event: threading.Event,
    progress: Callable[[AssetProgress], None],
    authorize: Callable[[str, str, int], None],
    runtime: tuple[Path, Path] | None = None,
) -> None:
    from vntts.application_bundle import get_bundle_root
    from vntts.speech.runtime.ownership import claim_runtime

    check_runtime_cancelled(cancel_event)
    environment = _setup_environment(sign_in_only=runtime is None)
    bundle = get_bundle_root()
    if runtime is None and bundle is not None:
        command = [sys.executable, "--huggingface-sign-in"]
    else:
        interpreter = runtime[1] if runtime else sys.executable
        source = bundle or Path(__file__).resolve().parents[1]
        bootstrap = "import sys;sys.path.insert(0,sys.argv.pop(1));from vntts.speech.backends.pocket.model_worker import main;main()"
        command = [str(interpreter), "-I", "-B", "-u", "-c", bootstrap, str(source)]
    runtime_use = claim_runtime("pocket-tts", runtime[0]) if runtime else None
    if runtime_use is not None:
        runtime_use.begin_launch()
    try:
        process = launch_process(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if sys.platform == "win32"
            else 0,
        )
    except BaseException:
        if runtime_use is not None:
            runtime_use.launched(None)
            runtime_use.close()
        raise
    events, reader = _setup_event_reader(process)
    completed = False
    try:
        if runtime_use is not None:
            runtime_use.launched(process)
        assert process.stdin is not None
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()
        completed = _consume_setup_events(
            process, events, cancel_event, continue_event, progress, authorize
        )
        process.wait(timeout=5)
        if process.returncode or not completed:
            raise TTSConfigurationError(
                "Hugging Face setup did not finish. Please retry."
            )
        check_runtime_cancelled(cancel_event)
    finally:
        terminate_running_process(process)
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()
        reader.join(timeout=1)
        if runtime_use is not None:
            runtime_use.close()


def sign_in_to_hub(
    *,
    cancel_event: threading.Event,
    progress: Callable[[AssetProgress], None],
    authorize: Callable[[str, str, int], None],
) -> None:
    """Use the desktop SDK for a standalone device grant, with no model setup."""
    run_hub_setup(
        {"sign_in_only": True},
        cancel_event=cancel_event,
        continue_event=threading.Event(),
        progress=progress,
        authorize=authorize,
    )
    if hub_account_status() != "signed-in":
        raise TTSConfigurationError("Hugging Face sign-in was not saved. Please retry.")

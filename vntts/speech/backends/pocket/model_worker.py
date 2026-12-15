"""HF authorization/download task executed only by explicit model setup."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from huggingface_hub.utils.tqdm import tqdm

from vntts.path_safety import copy_regular_file


def _event(kind: str, **fields: object) -> None:
    print(json.dumps({"kind": kind, **fields}), flush=True)


def _progress_bar(report: Callable[[int], None]) -> type[tqdm]:
    class DownloadProgress(tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._network_transfer = (
                kwargs.get("name") == "huggingface_hub.xet_get.transfer"
            )
            self._received = kwargs.get("initial", 0)
            self._reported_at = 0.0
            super().__init__(*args, **kwargs)

        def update(self, amount: int | float = 1) -> bool | None:
            self._received += amount
            now = monotonic()
            # Xet's network transfer bar overlaps its logical file bytes.
            if not self._network_transfer and (
                now - self._reported_at >= 0.5
                or (self.total and self._received >= self.total)
            ):
                self._reported_at = now
                report(int(self._received))
            updated: bool | None = super().update(amount)
            return updated

    return DownloadProgress


def _asset_path(cache: Path, asset: list[str]) -> Path:
    repo, revision, filename = asset
    return (
        cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / filename
    )


def _complete_asset(path: Path, size: int) -> bool:
    try:
        info = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == size


def _download_originals(config: dict) -> None:
    roots = [Path(path) for path in config["roots"]]
    target = roots[0]
    assets = [(entry[:3], entry[3]) for entry in config["assets"]]
    sources = [
        next(
            (
                path
                for root in roots
                if _complete_asset(path := _asset_path(root, asset), size)
            ),
            None,
        )
        for asset, size in assets
    ]
    total = sum(size for _, size in assets)
    complete = sum(
        size
        for (_, size), source in zip(assets, sources, strict=True)
        if source is not None
    )

    def report(downloaded: int) -> None:
        _event("download", downloaded=downloaded, total=total)

    report(complete)
    for (asset, size), source in zip(assets, sources, strict=True):
        repo, revision, filename = asset
        destination = _asset_path(target, asset)
        if source == destination:
            continue
        if source is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(
                f".{destination.name}.{uuid4().hex}.copying"
            )
            try:
                copy_regular_file(source, temporary)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            continue

        def report_file(
            received: int, offset: int = complete, expected: int = size
        ) -> None:
            report(offset + min(expected, max(0, received)))

        _download_asset(
            repo,
            revision,
            filename,
            target,
            config["model_url"],
            report_file,
            force_download=destination.is_file(),
        )
        if not _complete_asset(destination, size):
            raise RuntimeError("Invalid downloaded Pocket model file size")
        complete += size
        report(complete)


def _download_asset(
    repo: str,
    revision: str,
    filename: str,
    target: Path,
    model_url: str,
    report: Callable[[int], None],
    *,
    force_download: bool,
) -> None:
    from huggingface_hub import get_token, hf_hub_download
    from huggingface_hub.errors import DeviceCodeError, HfHubHTTPError

    authenticated = False
    confirmed = False
    progress_bar = _progress_bar(report)
    while True:
        try:
            hf_hub_download(
                repo_id=repo,
                filename=filename,
                revision=revision,
                cache_dir=target,
                tqdm_class=progress_bar,
                force_download=force_download,
                token=None,
            )
            break
        except DeviceCodeError:
            if repo != "kyutai/pocket-tts" or authenticated:
                raise
            _authorize()
            authenticated = True
        except HfHubHTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if repo != "kyutai/pocket-tts" or status not in (401, 403):
                raise
            if status == 401 or not get_token():
                if authenticated:
                    raise
                _authorize()
                authenticated = True
            else:
                if confirmed:
                    raise
                _event("terms", url=model_url)
                if not sys.stdin.readline():
                    raise RuntimeError("Pocket model setup cancelled") from error
                confirmed = True


def _authorize(*, sign_in_only: bool = False) -> None:
    from huggingface_hub._login import _save_oauth_token
    from huggingface_hub.utils._oauth_device import (
        poll_device_token,
        request_device_code,
    )

    info = request_device_code()
    _event(
        "authorize",
        url=info["verification_uri_complete"],
        code=info["user_code"],
        expires_in=info["expires_in"],
    )
    # A browser error can leave /oauth/token pending; keep that wait recoverable.
    _event(
        "authorization_pending",
        message="Waiting for Hugging Face to confirm sign-in. If the browser says "
        "this code is already being used, click Get new code.",
    )
    _save_oauth_token(poll_device_token(info))
    # The new browser login supersedes an expired inherited token in this child.
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    if not sign_in_only:
        _event("progress", message="Preparing Pocket model files...")


def main() -> None:
    sign_in_only = False
    try:
        request = json.loads(sys.stdin.readline())
        sign_in_only = request.get("sign_in_only", False)
        if sign_in_only:
            _authorize(sign_in_only=True)
        else:
            _download_originals(request)
    except Exception as error:
        # SDK exceptions can contain authentication response data; never export it.
        from huggingface_hub.errors import (
            DeviceCodeError,
            GatedRepoError,
            HfHubHTTPError,
        )

        if isinstance(error, DeviceCodeError):
            reason = getattr(error, "error_code", None)
            if reason == "access_denied":
                message = "Hugging Face sign-in was declined. Click Retry when ready."
            elif reason == "expired_token":
                message = "The Hugging Face sign-in code expired. Click Retry to get a new code."
            else:
                message = "Unable to complete Hugging Face sign-in. Check your connection and retry browser authorization."
        elif sign_in_only:
            message = "Unable to complete Hugging Face sign-in. Check your connection and file permissions, then retry."
        elif isinstance(error, GatedRepoError):
            message = "Access to the original Pocket model is not available. Confirm its terms in Hugging Face, then retry setup."
        elif isinstance(error, HfHubHTTPError):
            status = (
                error.response.status_code if error.response is not None else "unknown"
            )
            message = f"Pocket model download failed (HTTP {status}). Check the connection and model access, then retry."
        elif isinstance(error, OSError):
            message = f"Unable to store Pocket model files (OS error {error.errno}). Check free disk space and file permissions, then retry."
        else:
            message = f"Pocket setup failed ({type(error).__name__}). Check your connection or retry browser authorization."
        _event("error", message=message)
        raise SystemExit(1) from None
    _event("ready")

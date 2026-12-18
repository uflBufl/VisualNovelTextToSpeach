"""Presentation shared by the model window and inline Pocket installation."""

from dataclasses import dataclass, replace
from typing import Literal

from vntts.huggingface_assets import AssetProgress, SnapshotSize

type ModelOperation = Literal["check", "download", "remove"]
type ModelKind = Literal[
    "standard", "pocket", "cloning", "moss", "openmoss", "unavailable"
]


@dataclass(frozen=True)
class ModelDownloadState:
    title: str
    detail: str = ""
    percent: int | None = None
    busy: bool = False
    action: str = ""
    size: SnapshotSize | None = None
    progress_caption: str = ""
    progress_amount: str = ""
    ready: bool = False
    cancel_on_action: bool = False

    def transfer_sizes(self) -> tuple[str, str]:
        size = self.size
        total = size.total_bytes if size is not None else None
        cached = size.cached_bytes if size is not None else None
        if self.ready:
            cached = cached if cached is not None else total
            total = None
        elif total == cached or (
            size is not None and size.remaining_bytes == total and not cached
        ):
            total = None
        return (
            _format_bytes(total) if total is not None else "",
            _format_bytes(cached) if cached else "",
        )


def _format_bytes(value: int) -> str:
    if value >= 1024**3:
        return f"{value / 1024**3:.1f} GiB"
    if value >= 1024**2:
        return f"{value / 1024**2:.0f} MiB"
    if value >= 1024:
        return f"{value / 1024:.0f} KiB"
    return f"{value} B"


def activity_state(activity: AssetProgress) -> ModelDownloadState:
    if activity.phase == "loading":
        return ModelDownloadState("Loading model into memory", busy=True)
    if activity.phase == "verifying":
        return ModelDownloadState("Verifying downloaded files", busy=True)
    if activity.phase not in {"downloading", "runtime"}:
        return ModelDownloadState("Checking model files", busy=True)
    title = (
        "Preparing speech runtime"
        if activity.phase == "runtime"
        else "Downloading model files"
    )
    detail = activity.asset if activity.phase == "runtime" else ""
    if activity.model_bytes is not None:
        done, total = activity.model_bytes
        return ModelDownloadState(
            title,
            detail,
            percent=round(done * 100 / total),
            busy=True,
            progress_amount=f"{_format_bytes(done)} / {_format_bytes(total)}",
            progress_caption=f"{_format_bytes(total - done)} left",
        )
    if activity.percent is not None:
        return ModelDownloadState(title, detail, activity.percent, True)
    if activity.completed_bytes is not None and activity.total_bytes:
        done, total = activity.completed_bytes, activity.total_bytes
        remaining = max(0, total - done)
        return ModelDownloadState(
            title,
            detail,
            percent=min(100, round(done * 100 / total)),
            busy=True,
            progress_amount=f"File: {_format_bytes(done)} / {_format_bytes(total)}",
            progress_caption=f"{_format_bytes(remaining)} left",
        )
    files = ""
    if activity.completed_files is not None and activity.total_files:
        files = f"{activity.completed_files} / {activity.total_files} files"
    return ModelDownloadState(
        title,
        detail,
        busy=True,
        progress_amount=(
            f"{_format_bytes(activity.completed_bytes)} transferred"
            if activity.completed_bytes is not None
            else ""
        ),
        progress_caption=files,
    )


def cloning_state(activity: AssetProgress) -> ModelDownloadState:
    if activity.phase in {"ready", "authorization"}:
        return ModelDownloadState(activity.asset)
    state = activity_state(activity)
    if activity.phase == "downloading":
        return state
    return replace(state, title=activity.asset)


@dataclass(frozen=True, kw_only=True)
class PreparationSnapshot:
    """One snapshot of setup and transfer facts, without any Qt or file access."""

    kind: ModelKind
    operation: ModelOperation | None = None
    activity: AssetProgress | None = None
    size: SnapshotSize | None = None
    checked: bool = False
    ready: bool = False
    pending: bool = False
    cancelled: bool = False
    issue: str = ""
    notice: str = ""
    repair_reason: str = ""
    runtime_issue: str = ""

    def presentation(self) -> ModelDownloadState:
        if self.kind == "unavailable":
            return ModelDownloadState(
                "No speech models are included in this application package."
            )
        state = self._phase()
        detail = state.detail
        if self.kind == "pocket" and self.repair_reason and not self.ready:
            detail = f"{self.repair_reason}\n{detail}".strip()
        if self.notice:
            detail = f"{detail}\n{self.notice}".strip()
        action = "Use model" if self.ready and self.pending else state.action
        return replace(
            state,
            detail=detail,
            action=action,
            size=self.size,
            cancel_on_action=self.operation == "download" and bool(action),
        )

    def _phase(self) -> ModelDownloadState:
        if (
            self.kind == "pocket"
            and self.repair_reason
            and not self.ready
            and self.operation != "download"
        ):
            return ModelDownloadState(
                "Pocket TTS runtime needs repair",
                self.issue,
                action="Retry repair" if self.issue else "Repair Pocket TTS",
            )
        if self.operation == "remove":
            return ModelDownloadState("Removing model files", busy=True)
        if self.kind == "cloning":
            return ModelDownloadState(
                "Voice cloning is ready"
                if self.ready
                else "Clone voices from a reference recording",
                ""
                if self.ready
                else "Requires access to the original Pocket model on Hugging Face.",
                action="" if self.ready else "Prepare voice cloning",
            )
        if self.operation == "download":
            return self._transfer()
        if self.activity is not None:
            return activity_state(self.activity)
        if self.operation == "check":
            return ModelDownloadState("Checking model files", busy=True)
        if self.ready:
            return ModelDownloadState(
                "Ready to use",
                action="Repair Pocket TTS" if self.kind == "pocket" else "",
                ready=True,
            )
        return self._prompt()

    def _transfer(self) -> ModelDownloadState:
        if self.cancelled:
            return ModelDownloadState(
                "Stopping runtime repair"
                if self.repair_reason
                else "Stopping download",
                busy=True,
            )
        action = "Cancel repair" if self.repair_reason else "Cancel download"
        if self.activity is None:
            return ModelDownloadState(
                "Preparing Pocket TTS runtime"
                if self.repair_reason
                else "Preparing download",
                busy=True,
                action=action,
            )
        state = activity_state(self.activity)
        return replace(
            state,
            title="Downloading model files"
            if self.activity.phase == "resolving"
            else state.title,
            action=action,
        )

    def _prompt(self) -> ModelDownloadState:
        size = self.size
        remaining = size.remaining_bytes if size is not None else None
        caption = f"{_format_bytes(remaining)} to download" if remaining else ""
        detail = ""
        if self.kind == "pocket" and caption:
            detail = "Model files only. The runtime may need a separate download."
        if self.issue:
            detail = f"{detail}\n{self.issue}".strip()
        if not self.checked:
            return ModelDownloadState(
                "Model files", detail, action="Check size", progress_caption=caption
            )
        if self.kind == "moss":
            return ModelDownloadState(
                "MOSS-TTS setup required",
                detail,
                action="Download model",
                progress_caption=caption,
            )
        if self.kind == "openmoss":
            detail = f"{detail}\nMissing or damaged files will be downloaded.".strip()
            if size is None or size.remaining_bytes is None:
                detail += " Download size is unavailable."
            if self.runtime_issue:
                detail = f"{detail}\n{self.runtime_issue}".strip()
            return ModelDownloadState(
                "OpenMOSS setup required",
                detail,
                action="Prepare OpenMOSS",
                progress_caption=caption,
            )
        if (
            size is not None
            and size.total_files
            and size.cached_files == size.total_files
        ):
            return ModelDownloadState(
                "Speech runtime required", detail, action="Prepare runtime"
            )
        action = (
            "Download model"
            if size and size.remaining_bytes is not None
            else "Download without size estimate"
        )
        return ModelDownloadState(
            "Model download required", detail, action=action, progress_caption=caption
        )

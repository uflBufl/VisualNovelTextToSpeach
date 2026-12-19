"""Blocking speech model file operations with inputs fixed before dispatch."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    inspect_snapshot,
    with_model_download_progress,
)
from vntts.huggingface_auth import hub_download_token
from vntts.model_activity import begin_model_activity
from vntts.model_assets import ModelAssetManager
from vntts.model_catalog_assets import remove_managed_model
from vntts.model_download_worker import download_model_snapshot
from vntts.speech.backends.moss import cpp_installation
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.backends.qwen import model as qwen_model
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.model_choices import (
    COQUI_BACKEND,
    MOSS_BACKEND,
    POCKET_BACKEND,
    QWEN_BACKEND,
)
from vntts.speech.runtime.preparation import check_runtime_cancelled

type Progress = Callable[[AssetProgress], None]


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelFiles:
    """Track activity by picker choice and operate on the resolved engine and source."""

    choice: str
    label: str
    engine: str
    model_name: str | None
    cache_dir: Path
    qwen_source: str
    qwen_revision: str

    def inspect(self) -> SnapshotSize:
        if self.engine == "fish-s2-pro":
            from vntts.speech.backends.fish.model import fish_assets_size

            return fish_assets_size(self.model_name)
        if self.engine == "zonos3-mini":
            from vntts.speech.backends.zonos.model import zonos_assets_size

            return zonos_assets_size()
        if self.engine == MOSS_BACKEND and cpp_installation.moss_cpp_requested(
            self.model_name
        ):
            remaining, _, _ = cpp_installation.managed_download_space(self.model_name)
            return SnapshotSize("native", None, None, remaining or None, 0, 0)
        if self.engine == POCKET_BACKEND:
            status = pocket_model.pocket_public_assets_status(self.model_name)
            if status.ready:
                return status.snapshot or SnapshotSize("public", None, None, 0, 1, 1)
            return pocket_model.estimate_pocket_public_assets_download_size(
                self.model_name
            )
        if self.engine == QWEN_BACKEND:
            local = qwen_model.qwen_assets_status(cache_dir=self.cache_dir)
            return local.snapshot or self._inspect_qwen()
        return SnapshotSize("configured", None, None, None, 0, 0)

    def remove(self) -> None:
        if self.engine in {POCKET_BACKEND, QWEN_BACKEND}:
            remove_managed_model(
                self.engine, self.cache_dir, model_name=self.model_name
            )
        else:
            from vntts.speech.catalog import remove_configured_speech

            remove_configured_speech(self.engine, self.model_name)

    def download(self, cancelled: Event, *, repair: bool = False) -> SnapshotSize:
        check_runtime_cancelled(cancelled)
        owner = begin_model_activity(
            self.choice,
            AssetProgress("runtime", "Preparing Pocket TTS runtime")
            if repair
            else AssetProgress("downloading", self.label),
        )
        try:
            if repair:
                pocket_model.repair_pocket_runtime(
                    cancelled=cancelled, progress=owner.report
                )
                return SnapshotSize("runtime", None, None, None, 0, 0)
            if self.engine == POCKET_BACKEND:
                pocket_model.prepare_pocket_public_assets(
                    cancelled=cancelled,
                    progress=owner.report,
                    model_name=self.model_name,
                )
                status = pocket_model.pocket_public_assets_status(self.model_name)
                if not status.ready:
                    raise RuntimeError(
                        status.reason or "Pocket model verification failed"
                    )
                return status.snapshot or SnapshotSize("public", None, None, 0, 1, 1)
            if self.engine == QWEN_BACKEND:
                return self._download_qwen(cancelled, owner.report)
            if self.engine == MOSS_BACKEND and cpp_installation.moss_cpp_requested(
                self.model_name
            ):
                cpp_installation.ensure_moss_cpp(
                    self.model_name,
                    cancellation=cancelled,
                    progress=lambda message: owner.report(
                        AssetProgress("runtime", message)
                    ),
                    allow_download=True,
                    asset_progress=owner.report,
                )
                cpp_installation.moss_cpp_paths(self.model_name)
                return self.inspect()
            if self.engine == COQUI_BACKEND:
                self._download_coqui(cancelled, owner.report)
            else:
                from vntts.speech.catalog import prepare_configured_speech

                prepare_configured_speech(
                    self.engine, self.model_name, cancelled, owner.report
                )
            return SnapshotSize("configured", None, None, 0, 1, 1)
        finally:
            owner.close()

    def _download_coqui(self, cancelled: Event, report: Progress) -> None:
        if not self.model_name:
            raise TTSConfigurationError("Select a Coqui model before downloading.")

        def report_bytes(done: int, total: int) -> None:
            if total > 0 and 0 <= done <= total:
                report(AssetProgress("downloading", "XTTS", model_bytes=(done, total)))

        ModelAssetManager().download(
            self.model_name,
            progress=lambda _percent, message: report(
                AssetProgress("downloading", message)
            ),
            byte_progress=report_bytes,
            cancel_event=cancelled,
        )

    def _inspect_qwen(self) -> SnapshotSize:
        return inspect_snapshot(
            self.qwen_source,
            revision=self.qwen_revision,
            cache_dir=self.cache_dir,
            token=hub_download_token(),
        )

    def _download_qwen(self, cancelled: Event, report: Progress) -> SnapshotSize:
        qwen_model.ensure_qwen_runtime(
            cancellation=cancelled,
            progress=lambda message: report(AssetProgress("runtime", message)),
        )
        local = qwen_model.qwen_assets_status(cache_dir=self.cache_dir)
        snapshot = local.snapshot
        if local.ready and snapshot is not None:
            return snapshot

        def report_progress(event: AssetProgress) -> None:
            if (
                snapshot is not None
                and snapshot.total_bytes is not None
                and snapshot.cached_bytes is not None
            ):
                event = with_model_download_progress(
                    event,
                    complete_bytes=snapshot.cached_bytes,
                    model_total_bytes=snapshot.total_bytes,
                )
            report(event)

        download_model_snapshot(
            self.qwen_source,
            revision=self.qwen_revision,
            cache_dir=self.cache_dir,
            cancelled=cancelled,
            progress=report_progress,
        )
        report(AssetProgress("verifying", "Qwen3-TTS model"))
        return self._inspect_qwen()

"""Shared model preparation and progress in the native Qt interface."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event

import psutil
from PySide6.QtCore import (
    SIGNAL,
    QCoreApplication,
    QEvent,
    QObject,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QAction, QFont, QPalette, QResizeEvent
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    inspect_snapshot,
    with_model_download_progress,
)
from vntts.huggingface_auth import (
    hub_account_status,
    hub_download_token,
    sign_out_of_hub,
)
from vntts.model_activity import (
    ModelActivity,
    begin_model_activity,
    get_model_activity,
    get_model_activity_snapshot,
    model_activities,
)
from vntts.model_assets import ModelAssetManager
from vntts.model_catalog_assets import managed_model_removable, remove_managed_model
from vntts.model_download_worker import download_model_snapshot
from vntts.moss_cpp_backend import moss_cpp_paths, moss_cpp_requested
from vntts.moss_cpp_installation import ensure_moss_cpp, managed_download_space
from vntts.pocket_model import (
    estimate_pocket_public_assets_download_size,
    pocket_model_ready,
    pocket_public_assets_status,
    prepare_pocket_public_assets,
    repair_pocket_runtime,
)
from vntts.pocket_setup_ui import HubSignInPanel, PocketCloningPanel
from vntts.qwen_backend import (
    QWEN_CUDA_MODEL,
    QWEN_CUDA_REVISION,
    QWEN_MODEL,
    QWEN_REVISION,
)
from vntts.qwen_model import ensure_qwen_runtime, qwen_assets_status
from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    POCKET_18M_MODEL,
    SPEECH_MODEL_LABELS,
    packaged_speech_backend_available,
    speech_model_choice,
    speech_model_selection,
)
from vntts.runtime_preparation import check_runtime_cancelled
from vntts.section_button import FlatButton
from vntts.services.tts_engine import TTSConfigurationError
from vntts.settings import AppSettings

QWEN_BACKEND = "qwen-tts"
POCKET_BACKEND = "pocket-tts"
POCKET_CLONING = "pocket-voice-cloning"
POCKET_CLONING_CHOICES = {
    POCKET_BACKEND: POCKET_CLONING,
    POCKET_18M_MODEL: "pocket-18m-voice-cloning",
}
POCKET_MODELS = tuple(POCKET_CLONING_CHOICES)
POCKET_CLONING_MODELS = {
    clone: speech_model_selection(choice)[1]
    for choice, clone in POCKET_CLONING_CHOICES.items()
}
MOSS_BACKEND = "moss-tts"
COQUI_BACKEND = "coqui-xtts"
FISH_CHOICES = ("fish-s2-pro", FISH_4BIT_CHOICE)
MODEL_NAMES = {
    POCKET_BACKEND: "Pocket TTS built-in voices",
    POCKET_CLONING: "Pocket TTS voice cloning",
    POCKET_18M_MODEL: "Pocket TTS 18M built-in voices",
    POCKET_CLONING_CHOICES[POCKET_18M_MODEL]: "Pocket TTS 18M voice cloning",
    QWEN_BACKEND: "Qwen3-TTS",
    MOSS_BACKEND: "OpenMOSS (configured model)",
    COQUI_BACKEND: "XTTS (configured model)",
    "chatterbox-nano": "Chatterbox Nano",
    "zonos3-mini": "ZONOS3-Mini",
    **{choice: SPEECH_MODEL_LABELS[choice] for choice in FISH_CHOICES},
}


def _configured_selection(
    backend: str, model_name: str | None
) -> tuple[str, str | None]:
    engine, default_model = speech_model_selection(backend)
    return engine, model_name if model_name is not None else default_model


def moss_cpp_assets_ready(model_name: str | None = None) -> bool:
    try:
        moss_cpp_paths(model_name)
    except OSError, TTSConfigurationError:
        return False
    return True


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


def _format_bytes(value: int) -> str:
    if value >= 1024**3:
        return f"{value / 1024**3:.1f} GiB"
    if value >= 1024**2:
        return f"{value / 1024**2:.0f} MiB"
    if value >= 1024:
        return f"{value / 1024:.0f} KiB"
    return f"{value} B"


class ModelSetup(QObject):
    """One app-owned model preparation flow shared by all Qt screens."""

    changed = Signal()
    pocket_cloning_installed = Signal(str)
    models_changed = Signal()
    hub_account_changed = Signal()
    catalog_requested = Signal()

    @classmethod
    def for_standalone_editor(cls) -> "ModelSetup":
        app = QCoreApplication.instance()
        assert app is not None
        setup = app.findChild(
            cls, "standaloneModelSetup", Qt.FindChildOption.FindDirectChildrenOnly
        )
        if setup is None:
            setup = cls(app)
            setup.setObjectName("standaloneModelSetup")
            app.aboutToQuit.connect(setup.shutdown)
        return setup

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        source, revision = (
            (QWEN_CUDA_MODEL, QWEN_CUDA_REVISION)
            if sys.platform == "win32"
            else (QWEN_MODEL, QWEN_REVISION)
        )
        environment = ModelAssetManager().huggingface_environment()
        self.source = source
        self.revision = revision
        self.cache_dir = Path(
            environment.get("HF_HUB_CACHE")
            or environment.get("HUGGINGFACE_HUB_CACHE")
            or Path(environment["HF_HOME"]) / "hub"
        ).expanduser()
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._finished)
        self.models = {
            backend: MODEL_NAMES[backend]
            for backend in (*POCKET_MODELS, QWEN_BACKEND)
            if packaged_speech_backend_available(speech_model_selection(backend)[0])
        }
        self._legacy_model_names: dict[str, str | None] = {}
        self._configured_backend: str | None = None
        self._repair_reason = ""
        self._pocket_repair_required = ""
        self._repair_verified = False
        self.backend = (
            QWEN_BACKEND
            if QWEN_BACKEND in self.models
            else next(iter(self.models), POCKET_BACKEND)
        )
        self._notice = ""
        self._saved_states: dict[str, tuple[SnapshotSize | None, bool, bool, str]] = {}
        self._pending: Callable[[str], None] | None = None
        self._on_cancel: Callable[[], None] | None = None
        self._request_owner: QObject | None = None
        self._choice_required = False
        self._request_backend: str | None = None
        self._snapshot: SnapshotSize | None = None
        self._checked = False
        self._ready = False
        self._operation: str | None = None
        self._issue = ""
        self._closing = False
        self._cancel = Event()
        self._last_activity: AssetProgress | None = None
        self._activity_owner: ModelActivity | None = None
        self._dismissed_owners: dict[str, ModelActivity | None] = {}
        self._dialog: QDialog | None = None
        self._cloning_panel: PocketCloningPanel | None = None
        self._temporary_dialog = False
        self._hub_sign_in_dialog: QDialog | None = None
        self._hub_sign_in_panel: HubSignInPanel | None = None
        self._catalog_dialog: QDialog | None = None
        self._download_requested = False
        self._catalog_download = False
        self._preserve_transfer_on_close = False
        self._timer = QTimer(self, interval=250)
        self._timer.timeout.connect(self._refresh_activity)
        self._timer.start()

    def _refresh_activity(self) -> None:
        if (
            self._operation == "check"
            and self._pending is not None
            and self._dialog is None
        ):
            self.open_dialog()
        if self._dialog is None and self._operation is None and self._pending is None:
            for backend in dict.fromkeys((*self.models, *FISH_CHOICES)):
                current = get_model_activity_snapshot(backend)
                if (
                    current is not None
                    and current[1].phase in {"downloading", "loading"}
                    and current[0] is not self._dismissed_owners.get(backend)
                ):
                    self.select_backend(backend, check=False)
                    break
        snapshot = get_model_activity_snapshot(self.backend)
        owner, value = snapshot if snapshot is not None else (None, None)
        if value != self._last_activity or owner is not self._activity_owner:
            self._activity_owner = owner
            finished_loading = (
                value is None
                and self._last_activity is not None
                and self._last_activity.phase == "loading"
            )
            self._last_activity = value
            if (
                value is not None
                and value.phase in {"downloading", "loading"}
                and self._operation is None
                and self._dialog is None
                and owner is not self._dismissed_owners.get(self.backend)
            ):
                self.open_dialog(temporary=True)
            if value is None and self._temporary_dialog and self._dialog is not None:
                self._dialog.close()
            if finished_loading and not self._ready and self._operation is None:
                self._checked = False
                self.check()
            self.changed.emit()

    def check(self) -> None:
        if self.backend in POCKET_CLONING_MODELS:
            if self._cloning_panel is None:
                self._checked = True
                self._ready = pocket_model_ready(POCKET_CLONING_MODELS[self.backend])
                self.changed.emit()
            return
        if self.backend in POCKET_MODELS and self._repair_reason:
            return
        if not self._supports_backend(self.backend):
            return
        if self._closing or self._checked or self.runner.active:
            return
        self._issue = ""
        self._operation = "check"
        self.runner.start(self._inspect, self.backend)
        self.changed.emit()

    def select_backend(self, backend: str, *, check: bool = True) -> None:
        if self._choice_required and backend not in self.models:
            return
        if backend == self.backend or not self._supports_backend(backend):
            return
        if (
            self._operation in {"download", "remove"}
            or self._request_backend is not None
        ):
            return
        self.runner.cancel()
        self._cloning_panel = None
        self._operation = None
        self._repair_verified = False
        if backend not in POCKET_MODELS:
            self._repair_reason = ""
        self._saved_states[self.backend] = (
            self._snapshot,
            self._checked,
            self._ready,
            self._issue,
        )
        self.backend = backend
        self._snapshot, self._checked, self._ready, self._issue = (
            self._saved_states.get(backend, (None, False, False, ""))
        )
        self._last_activity = None
        self._activity_owner = None
        if check:
            self.check()
        self.changed.emit()

    def _supports_backend(self, backend: str | None) -> bool:
        return (
            backend in self.models
            or backend in POCKET_CLONING_MODELS
            and POCKET_BACKEND in self.models
            or (
                backend
                in {
                    MOSS_BACKEND,
                    COQUI_BACKEND,
                    "chatterbox-nano",
                    "zonos3-mini",
                    *FISH_CHOICES,
                }
                and (backend == self._configured_backend or backend in FISH_CHOICES)
                and packaged_speech_backend_available(
                    speech_model_selection(backend)[0]
                )
            )
        )

    def ready_models(self, settings: AppSettings | None = None) -> dict[str, str]:
        from vntts.speech_catalog import speech_catalog_entries

        return {
            backend: label
            for backend, (label, model_name) in speech_catalog_entries(settings).items()
            if self.is_ready_for_use(backend, model_name=model_name)
        }

    def open_catalog(self) -> None:
        if self.receivers(SIGNAL("catalog_requested()")):
            self.catalog_requested.emit()
            return
        if self._catalog_dialog is None:
            dialog = QDialog()
            dialog.setWindowTitle("Models")
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            layout = QVBoxLayout(dialog)
            layout.addWidget(ModelCatalogPanel(self, dialog))
            close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            close.rejected.connect(dialog.close)
            layout.addWidget(close)
            dialog.finished.connect(lambda: setattr(self, "_catalog_dialog", None))
            self._catalog_dialog = dialog
        self._catalog_dialog.show()
        self._catalog_dialog.raise_()

    def is_ready_for_use(
        self, backend: str | None, *, model_name: str | None = None
    ) -> bool:
        if backend in {POCKET_BACKEND, "fish-s2-pro"}:
            backend = speech_model_choice(backend, model_name)
        if backend in POCKET_CLONING_MODELS:
            return POCKET_BACKEND in self.models and pocket_model_ready(
                POCKET_CLONING_MODELS[backend]
            )
        if backend in {*POCKET_MODELS, QWEN_BACKEND} and backend not in self.models:
            return False
        if backend in POCKET_MODELS:
            if self._pocket_repair_required or (
                self._repair_reason and not self._repair_verified
            ):
                return False
            return pocket_public_assets_status(speech_model_selection(backend)[1]).ready
        if backend == QWEN_BACKEND:
            return qwen_assets_status(cache_dir=self.cache_dir).ready
        if backend is None:
            return False
        from vntts.speech_catalog import configured_speech_ready

        engine, model = _configured_selection(backend, model_name)
        return configured_speech_ready(engine, model)

    def _model_ready(self, backend: str | None) -> bool:
        if backend in POCKET_MODELS and self._repair_reason:
            return self._repair_verified
        if (
            backend
            in {
                MOSS_BACKEND,
                COQUI_BACKEND,
                "chatterbox-nano",
                "zonos3-mini",
                *FISH_CHOICES,
            }
            and backend == self._configured_backend
        ):
            # Configured setup is requested after a worker found missing or invalid
            # assets; only its completed, verified download admits continuation.
            return self.backend == backend and self._ready
        return self.is_ready_for_use(backend)

    def ready_for_use(self, backend: str | None) -> bool:
        if self.is_ready_for_use(backend):
            return True
        self.open_dialog(backend=backend)
        return False

    def request_ready(
        self,
        backend: str | None,
        on_ready: Callable[[str], None],
        *,
        owner: QObject | None = None,
        on_cancel: Callable[[], None] | None = None,
        model_name: str | None = None,
        configured_model: bool = False,
        repair_reason: str = "",
    ) -> None:
        if self._closing or (owner is not None and not isValid(owner)):
            return
        if backend in {POCKET_BACKEND, "fish-s2-pro"}:
            backend = speech_model_choice(backend, model_name)
        if backend is not None and not packaged_speech_backend_available(
            POCKET_BACKEND
            if backend in POCKET_CLONING_MODELS
            else speech_model_selection(backend)[0]
        ):
            if on_cancel is not None:
                on_cancel()
            self._notice = f"{MODEL_NAMES.get(backend, backend)} is not included in this application package."
            self.open_dialog()
            self.changed.emit()
            return
        self._notice = ""
        if backend is None and not self.models:
            if on_cancel is not None:
                on_cancel()
            self._notice = "No speech models are included in this application package."
            self.open_dialog()
            self.changed.emit()
            return
        if self._pending is not None:
            if owner is not self._request_owner and on_cancel is not None:
                on_cancel()
            if self._dialog is not None:
                self._dialog.show()
                self._dialog.raise_()
            return
        if (
            self._repair_reason
            and self._operation == "download"
            and backend in {None, *POCKET_MODELS}
        ):
            if on_cancel is not None:
                on_cancel()
            self.open_dialog()
            return
        if repair_reason and backend in POCKET_MODELS:
            self._pocket_repair_required = repair_reason
            if self._operation == "download":
                if on_cancel is not None:
                    on_cancel()
                self.open_dialog()
                return
            self.select_backend(backend, check=False)
            self.runner.cancel()
            self._operation = None
            self._repair_reason = repair_reason
            self._repair_verified = False
            self._checked = True
            self._ready = False
            self._snapshot = None
            self._issue = ""
        if (
            not configured_model
            and self._configured_backend is not None
            and self._operation == "download"
            and (backend is None or backend in self.models)
        ):
            if on_cancel is not None:
                on_cancel()
            self.open_dialog()
            return
        if configured_model and backend in {
            MOSS_BACKEND,
            COQUI_BACKEND,
            "chatterbox-nano",
            "zonos3-mini",
            *FISH_CHOICES,
        }:
            if self._operation == "download":
                if on_cancel is not None:
                    on_cancel()
                self.open_dialog()
                return
            self._legacy_model_names[backend] = model_name
            self._configured_backend = backend
            self._saved_states.pop(backend, None)
            if self.backend == backend:
                self.runner.cancel()
                self._operation = None
                self._snapshot = None
                self._checked = self._ready = False
                self._issue = ""
        if (
            backend is None
            and self._operation == "download"
            and self.backend not in self.models
        ):
            if on_cancel is not None:
                on_cancel()
            self.open_dialog()
            return
        if backend is not None and (
            not configured_model
            and not repair_reason
            and self.is_ready_for_use(backend)
            or configured_model
            and self._model_ready(backend)
        ):
            on_ready(backend)
            return
        # Keep an existing transfer selected until it finishes.
        if self._operation == "download" and backend not in (None, self.backend):
            if on_cancel is not None:
                on_cancel()
            self.open_dialog()
            return
        self.select_backend(backend or next(iter(self.models), self.backend))
        self._pending = on_ready
        self._on_cancel = on_cancel
        self._request_owner = owner
        self._choice_required = backend is None
        self._request_backend = backend
        if owner is not None:
            owner.installEventFilter(self)
            owner.destroyed.connect(self._abandon_owner_request)
        if backend is not None and self._operation != "download" and not self._checked:
            self.check()
        else:
            self.open_dialog()
            self.changed.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._request_owner and (
            event.type() in (QEvent.Type.Close, QEvent.Type.Destroy)
            or self._request_backend in POCKET_CLONING_MODELS
            and event.type() == QEvent.Type.Hide
        ):
            self._abandon_owner_request()
        return super().eventFilter(watched, event)

    def _abandon_owner_request(self) -> None:
        self._take_pending()
        if self._dialog is not None:
            self._close_request_dialog()
        else:
            self._reset_configured_model()

    def open_hub_sign_in(self, owner: QWidget) -> None:
        if self._closing:
            return
        if self._hub_sign_in_dialog is not None:
            self._hub_sign_in_dialog.show()
            self._hub_sign_in_dialog.raise_()
            return
        if self._cloning_panel is not None or hub_account_status() != "anonymous":
            return
        dialog = QDialog(owner)
        dialog.setWindowTitle("Hugging Face sign-in")
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        layout = QVBoxLayout(dialog)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        status = QLabel(wordWrap=True)
        status.setMinimumWidth(420)
        status.setTextFormat(Qt.TextFormat.PlainText)
        status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        layout.addWidget(status)
        panel = HubSignInPanel(dialog, status=status)
        layout.addWidget(panel)
        close_button = QPushButton("Cancel")
        close_button.clicked.connect(dialog.reject)
        panel.buttons.addWidget(close_button)

        def active_changed(active: bool) -> None:
            close_button.setText("Cancel" if active else "Close")
            self.hub_account_changed.emit()

        def closed() -> None:
            panel.cancel()
            if panel.active:
                status.setText("Stopping Hugging Face sign-in...")
            else:
                self._hub_sign_in_dialog = None
                self._hub_sign_in_panel = None
                dialog.deleteLater()
                self.hub_account_changed.emit()

        def settled(_success: bool) -> None:
            self.hub_account_changed.emit()
            if not dialog.isVisible():
                closed()

        def destroyed() -> None:
            if self._hub_sign_in_dialog is dialog:
                self._hub_sign_in_dialog = None
                self._hub_sign_in_panel = None
                if isValid(self):
                    self.hub_account_changed.emit()

        panel.runner.activeChanged.connect(active_changed)
        panel.settled.connect(settled)
        dialog.finished.connect(closed)
        dialog.destroyed.connect(destroyed)
        self._hub_sign_in_dialog = dialog
        self._hub_sign_in_panel = panel
        dialog.show()
        panel.start()

    def open_pocket_cloning(
        self,
        owner: QWidget,
        on_ready: Callable[[], None],
        model_name: str | None = None,
    ) -> None:
        if self._hub_sign_in_dialog is not None:
            self._hub_sign_in_dialog.show()
            self._hub_sign_in_dialog.raise_()
            return
        key = POCKET_CLONING_CHOICES[speech_model_choice(POCKET_BACKEND, model_name)]
        self.request_ready(key, lambda _backend: on_ready(), owner=owner)
        if self._request_owner is owner and self._request_backend == key:
            self.open_dialog()
            if self._cloning_panel is None:
                self.action()

    def _take_pending(
        self,
    ) -> tuple[Callable[[str], None] | None, Callable[[], None] | None]:
        ready, cancel = self._pending, self._on_cancel
        owner = self._request_owner
        if owner is not None:
            if isValid(owner):
                owner.removeEventFilter(self)
                owner.destroyed.disconnect(self._abandon_owner_request)
            else:
                ready = cancel = None
        self._pending = self._on_cancel = None
        self._request_owner = None
        self._request_backend = None
        self._choice_required = False
        return ready, cancel

    def _cancel_pending(self) -> None:
        _, callback = self._take_pending()
        if callback is not None:
            callback()
        self.changed.emit()

    def cancel_request(self, owner: QObject) -> bool:
        """Retire this owner's continuation without stopping a shared transfer."""
        if self._pending is None or owner is not self._request_owner:
            return False
        self._cancel_pending()
        if self._dialog is not None:
            self._close_request_dialog()
        else:
            self._reset_configured_model()
        return True

    def _close_request_dialog(self) -> None:
        # A consumer can retire its continuation without stopping shared work.
        dialog = self._dialog
        if dialog is None:
            return
        self._preserve_transfer_on_close = True
        try:
            dialog.close()
        finally:
            self._preserve_transfer_on_close = False

    def _reset_configured_model(self) -> None:
        if self._operation in {"download", "remove"}:
            return
        self._repair_reason = ""
        self._repair_verified = False
        if self._configured_backend is None:
            return
        self._configured_backend = None
        self.select_backend(next(iter(self.models), POCKET_BACKEND), check=False)
        if self.backend in {
            MOSS_BACKEND,
            COQUI_BACKEND,
            "chatterbox-nano",
            "zonos3-mini",
            *FISH_CHOICES,
        }:
            self.runner.cancel()
            self._operation = None
            self.backend = POCKET_BACKEND
            self._snapshot = None
            self._checked = self._ready = False
            self._issue = ""
        self.changed.emit()

    def _complete_pending(self) -> None:
        if self._pending is None:
            return
        if self._choice_required and self.backend not in self.models:
            return
        if not self._model_ready(self.backend):
            self.open_dialog()
            return
        callback, _ = self._take_pending()
        backend = self.backend
        if self._dialog is not None:
            self._dialog.close()
        if callback is not None:
            callback(backend)

    def _inspect(self, backend: str) -> SnapshotSize:
        if backend in FISH_CHOICES:
            from vntts.fish_model import fish_assets_size

            return fish_assets_size(
                _configured_selection(backend, self._legacy_model_names.get(backend))[1]
            )
        if backend == "zonos3-mini":
            from vntts.zonos_model import zonos_assets_size

            return zonos_assets_size()
        if backend == MOSS_BACKEND and not moss_cpp_requested(
            self._legacy_model_names.get(backend)
        ):
            return SnapshotSize("configured", None, None, None, 0, 0)
        if backend == MOSS_BACKEND:
            remaining, _required, _free = managed_download_space(
                self._legacy_model_names.get(backend)
            )
            if not remaining:
                return SnapshotSize("native", None, None, None, 0, 0)
            return SnapshotSize("native", None, None, remaining, 0, 0)
        if backend in {COQUI_BACKEND, "chatterbox-nano"}:
            return SnapshotSize("configured", None, None, None, 0, 0)
        if backend in POCKET_MODELS:
            status = pocket_public_assets_status(speech_model_selection(backend)[1])
            if status.ready:
                return status.snapshot or SnapshotSize("public", None, None, 0, 1, 1)
            return estimate_pocket_public_assets_download_size(
                speech_model_selection(backend)[1]
            )
        local = qwen_assets_status(cache_dir=self.cache_dir)
        if local.snapshot is not None:
            return local.snapshot
        return inspect_snapshot(
            self.source,
            revision=self.revision,
            cache_dir=self.cache_dir,
            token=hub_download_token(),
        )

    def open_dialog(
        self, *, backend: str | None = None, temporary: bool = False
    ) -> None:
        if self._closing:
            return
        if backend is not None:
            self.select_backend(backend)
        if not temporary and self._ready and not self._model_ready(self.backend):
            self._ready = self._checked = False
            self._snapshot = None
        if self._dialog is None:
            dialog = QDialog()
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.setWindowTitle(MODEL_NAMES.get(self.backend, "Models"))
            dialog.setWindowModality(
                Qt.WindowModality.NonModal
                if temporary
                else Qt.WindowModality.ApplicationModal
            )
            dialog.setMinimumWidth(440)
            layout = QVBoxLayout(dialog)
            layout.addWidget(ModelDownloadPanel(self, dialog))
            self._dialog = dialog
            self._temporary_dialog = temporary
            dialog.finished.connect(self._dialog_closed)
        elif not temporary:
            if self._temporary_dialog:
                self._dialog.hide()
                self._dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
            self._temporary_dialog = False
        if not temporary:
            self.check()
        self._dialog.setWindowTitle(MODEL_NAMES.get(self.backend, "Models"))
        self._dialog.show()
        self._dialog.raise_()

    def _dialog_closed(self) -> None:
        self._download_requested = False
        if self._cloning_panel is not None and self._cloning_panel.active:
            # Keep the task and its signals alive until the subprocess exits.
            self._cloning_panel.cancel()
            self._cancel_pending()
            return
        if self._operation == "download" and not self._preserve_transfer_on_close:
            self._cancel.set()
        if self._cloning_panel is not None:
            self._cloning_panel = None
            self.hub_account_changed.emit()
        if self._temporary_dialog:
            self._dismissed_owners[self.backend] = self._activity_owner
        else:
            snapshot = get_model_activity_snapshot(self.backend)
            self._dismissed_owners[self.backend] = (
                snapshot[0] if snapshot is not None else None
            )
        self._dialog = None
        self._temporary_dialog = False
        self._catalog_download = False
        self._cancel_pending()
        self._reset_configured_model()
        self.changed.emit()

    def action(self) -> None:
        if self._closing:
            return
        if not self._supports_backend(self.backend):
            return
        if self.backend in POCKET_CLONING_MODELS:
            if self._hub_sign_in_dialog is not None:
                self._hub_sign_in_dialog.show()
                self._hub_sign_in_dialog.raise_()
                return
            if self._ready:
                self._complete_pending()
            elif self._dialog is not None and self._cloning_panel is None:
                panel = self._dialog.findChild(ModelDownloadPanel)
                if panel is not None:
                    self._cloning_panel = panel.cloning
                    self._cloning_panel.model_name = POCKET_CLONING_MODELS[self.backend]
                    self._cloning_panel.start()
            return
        if self._operation == "download":
            self.cancel_download()
        elif self._ready:
            if self.backend in POCKET_MODELS and self._pending is None:
                self._repair_reason = (
                    "Verify and repair the selected Pocket TTS runtime."
                )
                self._repair_verified = False
                self._ready = False
                self.action()
            else:
                self._complete_pending()
        elif not self._checked:
            self.check()
        elif not self._ready and not self.runner.active:
            if any(key in MODEL_NAMES for key in model_activities()):
                return
            self._operation = "download"
            self._issue = ""
            self._cancel = Event()
            self.runner.start(self._download, self._cancel)
            self.changed.emit()

    def require_pocket_repair(self, reason: str) -> None:
        self._pocket_repair_required = reason
        self._repair_verified = False
        self._repair_reason = reason if self.backend in POCKET_MODELS else ""
        if self.backend in POCKET_MODELS:
            self._ready = False
            self._checked = True
            self._snapshot = None
        self.changed.emit()
        self.models_changed.emit()

    @property
    def can_install_inline(self) -> bool:
        return not (
            self._closing
            or self._pending is not None
            or self._dialog is not None
            or self.runner.active
            or model_activities()
        )

    def install_pocket(self, choice: str) -> None:
        """The wizard already shows the pinned package size and obtains consent."""
        if not self.can_install_inline:
            return
        self.select_backend(choice, check=False)
        self._repair_reason = self._pocket_repair_required
        self._checked = True
        self._ready = False
        self._snapshot = None
        self._notice = ""
        self.action()

    def cancel_download(self) -> None:
        if self._operation == "download":
            self._cancel_pending()
            self._cancel.set()
            self.changed.emit()

    def download_backend(self, backend: str, model_name: str | None = None) -> None:
        backend = speech_model_choice(backend, model_name)
        if self._operation in {"download", "remove"} or self._pending is not None:
            self.open_dialog()
            return
        if backend not in {*POCKET_MODELS, QWEN_BACKEND}:
            self._configured_backend = backend
            self._legacy_model_names[backend] = model_name
        self.select_backend(backend, check=False)
        if self.backend != backend:
            return
        self._checked = self._ready = False
        self._snapshot = None
        self._download_requested = True
        self._catalog_download = True
        if backend in POCKET_MODELS and self._pocket_repair_required:
            self._repair_reason = self._pocket_repair_required
        if backend in POCKET_MODELS and self._repair_reason:
            self._checked = True
            self._download_requested = False
            self.open_dialog(backend=backend)
            self.action()
        else:
            self.open_dialog(backend=backend)

    def remove_backend(self, backend: str, model_name: str | None = None) -> None:
        backend = speech_model_choice(backend, model_name)
        if (
            self._operation in {"download", "remove"}
            or self.runner.active
            or model_activities()
            or self._pending is not None
        ):
            return
        if backend not in {*POCKET_MODELS, QWEN_BACKEND}:
            self._configured_backend = backend
            self._legacy_model_names[backend] = model_name
        self.select_backend(backend, check=False)
        if self.backend != backend:
            return
        self._operation = "remove"
        self.runner.start(self._remove, backend, model_name)
        self.changed.emit()

    def _remove(self, backend: str, model_name: str | None) -> None:
        if backend in {*POCKET_MODELS, QWEN_BACKEND}:
            engine, model = speech_model_selection(backend)
            remove_managed_model(engine, self.cache_dir, model_name=model)
        else:
            from vntts.speech_catalog import remove_configured_speech

            engine, model = _configured_selection(backend, model_name)
            remove_configured_speech(engine, model)

    def shutdown(self) -> None:
        self._closing = True
        self._take_pending()
        self._timer.stop()
        if self._hub_sign_in_dialog is not None:
            self._hub_sign_in_dialog.close()
        if self._catalog_dialog is not None:
            self._catalog_dialog.close()
        self._cancel.set()
        self.runner.cancel()
        if self._dialog is not None:
            if self._cloning_panel is not None:
                self._cloning_panel.cancel()
                self._cloning_panel = None
                self._dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self._dialog.close()

    def _cloning_active_changed(self, active: bool) -> None:
        if active and self._dialog is not None:
            self._operation = "download"
            self._dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
            self.changed.emit()
        self.hub_account_changed.emit()

    def _cloning_settled(self, ready: bool) -> None:
        panel, dialog = self._cloning_panel, self._dialog
        if panel is None or dialog is None:
            self.hub_account_changed.emit()
            return
        self._operation = None
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        if not dialog.isVisible():
            self._dialog_closed()
            dialog.deleteLater()
            return
        self._ready = ready
        if ready:
            self.models_changed.emit()
        if self._ready or panel.cancel_event.is_set():
            self._cloning_panel = None
        self.hub_account_changed.emit()
        self.changed.emit()
        if (
            panel.cancel_event.is_set()
            and self._request_backend in POCKET_CLONING_MODELS
        ):
            self.action()
        elif self._ready:
            choice = speech_model_choice(POCKET_BACKEND, panel.model_name)
            self._complete_pending()
            self.pocket_cloning_installed.emit(choice)

    def _download(self, cancelled: Event) -> SnapshotSize:
        check_runtime_cancelled(cancelled)
        backend = self.backend
        owner = begin_model_activity(
            backend,
            AssetProgress("runtime", "Preparing Pocket TTS runtime")
            if self._repair_reason
            else AssetProgress("downloading", MODEL_NAMES[backend]),
        )

        try:
            if backend == MOSS_BACKEND and not moss_cpp_requested(
                self._legacy_model_names.get(backend)
            ):
                from vntts.speech_catalog import prepare_configured_speech

                prepare_configured_speech(
                    backend,
                    self._legacy_model_names.get(backend),
                    cancelled,
                    owner.report,
                )
                return SnapshotSize("configured", None, None, 0, 1, 1)
            if backend == MOSS_BACKEND:
                ensure_moss_cpp(
                    self._legacy_model_names.get(backend),
                    cancellation=cancelled,
                    progress=lambda message: owner.report(
                        AssetProgress("runtime", message)
                    ),
                    allow_download=True,
                    asset_progress=owner.report,
                )
                moss_cpp_paths(self._legacy_model_names.get(backend))
                return self._inspect(backend)
            if backend == COQUI_BACKEND:
                model_name = self._legacy_model_names.get(backend)
                if not model_name:
                    raise TTSConfigurationError(
                        "Select a Coqui model before downloading."
                    )

                def report_bytes(done: int, total: int) -> None:
                    if total > 0 and 0 <= done <= total:
                        owner.report(
                            AssetProgress(
                                "downloading", "XTTS", model_bytes=(done, total)
                            )
                        )

                ModelAssetManager().download(
                    model_name,
                    progress=lambda _percent, message: owner.report(
                        AssetProgress("downloading", message)
                    ),
                    byte_progress=report_bytes,
                    cancel_event=cancelled,
                )
                return SnapshotSize("configured", None, None, 0, 1, 1)
            if backend in POCKET_MODELS:
                if self._repair_reason:
                    repair_pocket_runtime(cancelled=cancelled, progress=owner.report)
                    return SnapshotSize("runtime", None, None, None, 0, 0)
                prepare_pocket_public_assets(
                    cancelled=cancelled,
                    progress=owner.report,
                    model_name=speech_model_selection(backend)[1],
                )
                status = pocket_public_assets_status(speech_model_selection(backend)[1])
                if not status.ready:
                    raise RuntimeError(
                        status.reason or "Pocket model verification failed"
                    )
                return status.snapshot or SnapshotSize("public", None, None, 0, 1, 1)
            if backend in {"chatterbox-nano", "zonos3-mini", *FISH_CHOICES}:
                from vntts.speech_catalog import prepare_configured_speech

                engine, model = _configured_selection(
                    backend, self._legacy_model_names.get(backend)
                )
                prepare_configured_speech(
                    engine,
                    model,
                    cancelled,
                    owner.report,
                )
                return SnapshotSize("configured", None, None, 0, 1, 1)
            ensure_qwen_runtime(
                cancellation=cancelled,
                progress=lambda message: owner.report(
                    AssetProgress("runtime", message)
                ),
            )
            local = qwen_assets_status(cache_dir=self.cache_dir)
            if local.ready and local.snapshot is not None:
                return local.snapshot
            snapshot = local.snapshot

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
                owner.report(event)

            download_model_snapshot(
                self.source,
                revision=self.revision,
                cache_dir=self.cache_dir,
                cancelled=cancelled,
                progress=report_progress,
            )
            owner.report(AssetProgress("verifying", "Qwen3-TTS model"))
            return inspect_snapshot(
                self.source,
                revision=self.revision,
                cache_dir=self.cache_dir,
                token=hub_download_token(),
            )
        finally:
            owner.close()

    def _finished(self, result: object, error: Exception | None) -> None:
        operation = self._operation
        self._operation = None
        if operation == "remove":
            self._snapshot = None
            self._checked = False
            self._ready = False
            self._saved_states.pop(self.backend, None)
            self._issue = str(error) if error else ""
            self.changed.emit()
            self.models_changed.emit()
            self._reset_configured_model()
            return
        cancelled = operation == "download" and self._cancel.is_set()
        if isinstance(result, SnapshotSize) and not cancelled:
            self._snapshot = result
            if (
                self.backend in POCKET_MODELS
                and self._repair_reason
                and operation == "download"
            ):
                self._pocket_repair_required = ""
                self._repair_verified = True
                if self._catalog_download and not self.is_ready_for_use(self.backend):
                    self._repair_reason = ""
                    self._repair_verified = False
                    self._checked = self._ready = False
                    self._snapshot = None
                    self.check()
                    self.models_changed.emit()
                    return
            if self.backend in {
                MOSS_BACKEND,
                COQUI_BACKEND,
                "chatterbox-nano",
                "zonos3-mini",
                *FISH_CHOICES,
            }:
                self._ready = operation == "download"
            else:
                self._ready = self._model_ready(self.backend)
        if operation == "check":
            self._checked = True
            if not isinstance(result, SnapshotSize) and not self._issue:
                self._issue = "Download size is unavailable."
                if error is not None:
                    self._issue += f" {type(error).__name__}: {error}"
        elif operation == "download" and not self._ready:
            if self._repair_reason:
                self._checked = True
                self._snapshot = None
            elif cancelled or not isinstance(result, SnapshotSize):
                self._checked = False
                self._snapshot = None
                if self._dialog is not None:
                    self.check()
            if self._cancel.is_set():
                self._issue = (
                    "Runtime repair stopped. Retry when ready."
                    if self._repair_reason
                    else "Download stopped. Saved files can be reused."
                )
            elif self._repair_reason:
                self._issue = "Runtime repair failed. Retry when ready."
            elif isinstance(error, TimeoutError):
                self._issue = "Download stalled. Check your connection and try again."
            else:
                self._issue = "Model preparation failed. Try again."
            if error is not None and not self._cancel.is_set():
                self._issue += f" {type(error).__name__}: {error}"
        self.changed.emit()
        if operation == "download":
            self.models_changed.emit()
        if operation == "check" and self._download_requested:
            self._download_requested = False
            if not self._ready:
                self.action()
            return
        if (
            self._ready
            and (operation != "download" or not self._cancel.is_set())
            and (operation == "download" or not self._choice_required)
        ):
            self._complete_pending()
        elif self._pending is not None and self._request_backend is not None:
            self.open_dialog()
        if self._pending is None and (
            self._dialog is None or self._ready and not self._catalog_download
        ):
            self._reset_configured_model()

    def state(self) -> ModelDownloadState:
        if not self.models and not self._supports_backend(self.backend):
            return ModelDownloadState(
                "No speech models are included in this application package."
            )
        if self.backend in POCKET_MODELS and self._repair_reason and not self._ready:
            if self._operation == "download":
                state = self._state()
                state = replace(
                    state, detail=f"{self._repair_reason}\n{state.detail}".strip()
                )
            else:
                state = ModelDownloadState(
                    "Pocket TTS runtime needs repair",
                    f"{self._repair_reason}\n{self._issue}".strip(),
                    action="Retry repair" if self._issue else "Repair Pocket TTS",
                )
        else:
            state = self._state()
        state = replace(state, size=self._snapshot)
        if self._ready and self._pending is not None:
            state = replace(state, action="Use model")
        if self._notice:
            state = replace(state, detail=f"{state.detail}\n{self._notice}".strip())
        return state

    def _state(self) -> ModelDownloadState:
        if self._operation == "remove":
            return ModelDownloadState("Removing model files", busy=True)
        if self.backend in POCKET_CLONING_MODELS:
            return ModelDownloadState(
                "Voice cloning is ready"
                if self._ready
                else "Clone voices from a reference recording",
                ""
                if self._ready
                else "Requires access to the original Pocket model on Hugging Face.",
                action="" if self._ready else "Prepare voice cloning",
            )
        activity = get_model_activity(self.backend)
        if self._operation == "download" and self._cancel.is_set():
            return ModelDownloadState(
                "Stopping runtime repair"
                if self._repair_reason
                else "Stopping download",
                busy=True,
            )
        if activity is not None:
            state = self._activity_state(activity)
            if self._operation == "download":
                return replace(
                    state,
                    title="Downloading model files"
                    if activity.phase == "resolving"
                    else state.title,
                    action="Cancel repair"
                    if self._repair_reason
                    else "Cancel download",
                )
            return state
        if self._operation == "download":
            return ModelDownloadState(
                "Preparing Pocket TTS runtime"
                if self._repair_reason
                else "Preparing download",
                busy=True,
                action="Cancel repair" if self._repair_reason else "Cancel download",
            )
        if self._operation == "check":
            return ModelDownloadState("Checking model files", busy=True)
        size = self._snapshot
        if self._ready:
            return ModelDownloadState(
                "Ready to use",
                action="Repair Pocket TTS" if self.backend in POCKET_MODELS else "",
                ready=True,
            )
        remaining = size.remaining_bytes if size is not None else None
        caption = f"{_format_bytes(remaining)} to download" if remaining else ""
        detail = ""
        if self.backend in POCKET_MODELS and caption:
            detail = "Model files only. The runtime may need a separate download."
        if self._issue:
            detail = f"{detail}\n{self._issue}".strip()
        if not self._checked:
            return ModelDownloadState(
                "Model files", detail, action="Check size", progress_caption=caption
            )
        if self.backend == MOSS_BACKEND and not moss_cpp_requested(
            self._legacy_model_names.get(self.backend)
        ):
            return ModelDownloadState(
                "MOSS-TTS setup required",
                detail,
                action="Download model",
                progress_caption=caption,
            )
        if self.backend == MOSS_BACKEND:
            detail = f"{detail}\nMissing or damaged files will be downloaded.".strip()
            if size is None or size.remaining_bytes is None:
                detail += " Download size is unavailable."
            try:
                moss_cpp_paths(self._legacy_model_names.get(self.backend))
            except (OSError, TTSConfigurationError) as error:
                detail = f"{detail}\n{error}".strip()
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

    @staticmethod
    def _activity_state(activity: AssetProgress) -> ModelDownloadState:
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


class ModelDownloadPanel(QWidget):
    def __init__(self, setup: ModelSetup, parent: QDialog) -> None:
        super().__init__(parent)
        self.setup = setup
        self._previous: ModelDownloadState | None = None
        self.phase_label = QLabel(wordWrap=True)
        font = self.phase_label.font()
        font.setBold(True)
        self.phase_label.setFont(font)
        self.phase_label.setTextFormat(Qt.TextFormat.PlainText)
        self.phase_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.detail = QLabel(wordWrap=True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setMinimumWidth(0)
        self.detail.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum
        )
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Model download progress")
        self.progress_caption = QLabel(wordWrap=True)
        self.progress_caption.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_amount = QLabel(wordWrap=True)
        self.progress_amount.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_labels = QWidget()
        labels = QHBoxLayout(self.progress_labels)
        labels.setContentsMargins(0, 0, 0, 0)
        labels.addWidget(self.progress_amount, 1)
        labels.addWidget(self.progress_caption, 1)
        self.transfer_fields = QWidget()
        self.transfer_form = QFormLayout(self.transfer_fields)
        self.transfer_form.setContentsMargins(0, 0, 0, 0)
        self.transfer_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.transfer_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.transfer_form.setHorizontalSpacing(16)
        self.transfer_form.setVerticalSpacing(4)
        self.total_size = QLabel()
        self.cached_size = QLabel()
        self.cached_size_label = QLabel("On disk")
        self.transfer_form.addRow("Model size", self.total_size)
        self.transfer_form.addRow(self.cached_size_label, self.cached_size)
        for value in (self.total_size, self.cached_size):
            caption = self.transfer_form.labelForField(value)
            assert isinstance(caption, QLabel)
            caption.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.cloning = PocketCloningPanel(self, status=self.phase_label)
        self.cloning.progressChanged.connect(self.refresh)
        self.cloning.runner.activeChanged.connect(setup._cloning_active_changed)
        self.cloning.settled.connect(setup._cloning_settled)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(parent.close)
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        self.close_button.setAutoDefault(False)
        self.button = buttons.addButton("", QDialogButtonBox.ButtonRole.ActionRole)
        self.button.setAutoDefault(False)
        self.button.clicked.connect(
            lambda: parent.close() if setup._operation == "download" else setup.action()
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.phase_label)
        layout.addWidget(self.progress)
        layout.addWidget(self.progress_labels)
        layout.addWidget(self.transfer_fields)
        layout.addWidget(self.detail)
        layout.addWidget(self.cloning)
        layout.addWidget(buttons)
        self.setup.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        showing_cloning = self.setup._cloning_panel is self.cloning
        self.cloning.setVisible(showing_cloning)
        self.close_button.setText(
            "Cancel" if showing_cloning and self.cloning.active else "Close"
        )
        if showing_cloning:
            self.detail.hide()
            activity = self.cloning.activity
            state = (
                self.setup._activity_state(activity)
                if activity is not None
                and activity.phase not in {"ready", "authorization"}
                else ModelDownloadState("")
            )
            if activity is not None:
                self.phase_label.setText(
                    state.title if activity.phase == "downloading" else activity.asset
                )
            self._refresh_progress(state)
            self.transfer_fields.hide()
            self.button.hide()
            self._previous = None
        else:
            state = self.setup.state()
            if state == self._previous:
                return
            self._previous = state
            self.close_button.setVisible(
                self.setup._operation != "download" or not state.action
            )
            self.phase_label.setText(state.title)
            self.detail.setText(state.detail)
            self.detail.setVisible(bool(state.detail))
            self._refresh_progress(state)
            self._refresh_transfer_fields(state)
            self.button.setText(state.action)
            self.button.setVisible(bool(state.action))
            self.button.setDefault(bool(state.action) and not state.busy)
        self.updateGeometry()
        # Word-wrapped status changes can increase the dialog's required height.
        window = self.window()
        window_layout = window.layout()
        if window.isVisible() and window_layout is not None:
            window_layout.activate()
            required = window_layout.totalHeightForWidth(window.width())
            if required > window.height():
                window.resize(window.width(), required)

    def _refresh_progress(self, state: ModelDownloadState) -> None:
        self.progress_caption.setText(state.progress_caption)
        self.progress_caption.setAlignment(
            (Qt.AlignmentFlag.AlignRight if state.busy else Qt.AlignmentFlag.AlignLeft)
            | Qt.AlignmentFlag.AlignVCenter
        )
        self.progress_caption.setVisible(bool(state.progress_caption))
        self.progress_amount.setText(state.progress_amount)
        self.progress_amount.setVisible(bool(state.progress_amount))
        self.progress_labels.setVisible(
            bool(state.progress_amount or state.progress_caption)
        )
        self.progress.setAccessibleDescription(
            " ".join(filter(None, (state.progress_amount, state.progress_caption)))
        )
        self.progress.setRange(0, 0 if state.percent is None else 100)
        if state.percent is not None:
            self.progress.setValue(state.percent)
        self.progress.setTextVisible(False)
        self.progress.setVisible(state.busy)

    def _refresh_transfer_fields(self, state: ModelDownloadState) -> None:
        if state.busy:
            self.transfer_fields.hide()
            return
        size = state.size
        total = size.total_bytes if size is not None else None
        cached = size.cached_bytes if size is not None else None
        if state.ready:
            cached = cached if cached is not None else total
            total = None
        elif total == cached or (
            size is not None and size.remaining_bytes == total and not cached
        ):
            total = None
        fields = (
            (self.total_size, _format_bytes(total) if total is not None else ""),
            (
                self.cached_size,
                _format_bytes(cached) if cached else "",
            ),
        )
        for label, value in fields:
            label.setText(value)
            self.transfer_form.setRowVisible(label, bool(value))
        self.transfer_fields.setVisible(any(value for _, value in fields))


type CatalogKey = str | tuple[str, str]


class ModelCatalogPanel(QWidget):
    """Installed speech models and explicit actions on each concrete model."""

    LIVE = "Live reading"
    STORY = "Story preparation"
    model_selected = Signal(str, str, object)
    model_installed = Signal(QWidget)

    def __init__(
        self,
        setup: ModelSetup,
        parent: QWidget,
        *,
        settings: AppSettings | None = None,
        live_only: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        from vntts.speech_catalog import (
            configurable_model,
            speech_catalog_entries,
            speech_model_details,
            speech_model_throughput,
        )

        self.setup = setup
        self._live_only = live_only
        self.rows: dict[CatalogKey, tuple[QLabel, QPushButton, QAction]] = {}
        self._management: dict[CatalogKey, QPushButton] = {}
        catalog_settings = (
            settings.updated(offline_tts_model=None)
            if settings is not None and live_only
            else settings
        )
        entries = speech_catalog_entries(catalog_settings)
        self._row_models: dict[CatalogKey, tuple[str, str, str | None]] = {
            backend: (speech_model_selection(backend)[0], label, model)
            for backend, (label, model) in entries.items()
        }
        if settings is not None and not live_only:
            backend = speech_model_choice(
                settings.offline_speech_backend, settings.offline_tts_model
            )
            engine = settings.offline_speech_backend
            custom = configurable_model(engine, settings.offline_tts_model)
            story_model = custom or settings.offline_tts_model
            if (
                engine != "fish-s2-pro"
                and backend in entries
                and entries[backend][1]
                and story_model
            ):
                label, active_model = entries[backend]
                if story_model != active_model:
                    if not custom:
                        label = f"{label} (Stories)"
                    self._row_models[(backend, story_model)] = (
                        engine,
                        label,
                        story_model,
                    )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 0)
        layout.setSpacing(4)
        account = QHBoxLayout()
        self.hub_status = QLabel()
        self.hub_status.setWordWrap(True)
        self.hub_status.setTextFormat(Qt.TextFormat.PlainText)
        self.hub_status.setAccessibleName("Hugging Face account")
        self.hub_button = QPushButton("Sign in…")
        self.hub_button.clicked.connect(self._hub_account_action)
        account.addWidget(self.hub_status, 1)
        account.addWidget(self.hub_button)
        layout.addLayout(account)
        self.hub_hint = self._caption(
            "Optional sign-in raises request limits for model downloads."
        )
        self.hub_hint.setWordWrap(True)
        layout.addWidget(self.hub_hint)
        setup.hub_account_changed.connect(self._hub_account_changed)
        try:
            system_ram_gib = psutil.virtual_memory().total / 1024**3
        except OSError, psutil.Error:
            system_ram_gib = 0
        measurements = {
            row_key: speech_model_throughput(backend, model)
            for row_key, (backend, _label, model) in self._row_models.items()
        }
        hardware = sorted(
            {result.hardware for result in measurements.values() if result is not None}
        )
        if len(hardware) == 1:
            provenance = self._caption(f"Generation time measured on {hardware[0]}")
            provenance.setToolTip(
                "Time to synthesize one minute of audio with the model and voices already loaded."
            )
            layout.addWidget(provenance)

        self.sort_bar = QWidget()
        sort_layout = QVBoxLayout(self.sort_bar)
        sort_layout.setContentsMargins(0, 0, 0, 0)
        sort_layout.setSpacing(2)
        self.sort_choice = QComboBox()
        self.sort_choice.setAccessibleName("Sort speech models")
        self.sort_choice.addItem("Generation time, fastest first", ("time", False))
        self.sort_choice.addItem("Generation time, slowest first", ("time", True))
        self.sort_choice.addItem("Loaded memory, lowest first", ("memory", False))
        self.sort_choice.addItem("Loaded memory, highest first", ("memory", True))
        sort_label = self._caption("Sort by")
        sort_label.setBuddy(self.sort_choice)
        sort_layout.addWidget(sort_label)
        sort_layout.addWidget(self.sort_choice)
        layout.addWidget(self.sort_bar)
        self._sort_key = "time"
        self._sort_descending = False
        self.sort_choice.currentIndexChanged.connect(self._sort_selected)

        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(0)
        layout.addLayout(self.grid)
        self._headers: list[QWidget] = []
        self.sort_buttons: dict[str, FlatButton] = {}
        heading: QWidget
        for column, name in enumerate(
            ("Model", "Time for 1 min", "Loaded memory", "Model files")
        ):
            if column in (1, 2):
                key = "time" if column == 1 else "memory"
                heading = FlatButton(name)
                # Keep the direction indicator after the column label.
                heading.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
                set_action_icon(heading, "chevrons-up-down")
                heading.clicked.connect(
                    lambda _checked=False, key=key: self._sort_column(key)
                )
                self.sort_buttons[key] = heading
            else:
                heading = self._caption(name)
                heading.setWordWrap(False)
            font = self.font()
            font.setWeight(QFont.Weight.DemiBold)
            heading.setFont(font)
            self.grid.addWidget(
                heading,
                0,
                column,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute,
            )
            self._headers.append(heading)
        self._group_headings = {}
        self.without_recording = QCheckBox("No recording needed")
        self.without_recording.setAccessibleName(
            "Only show downloads that work without a voice recording"
        )
        self.without_recording.setToolTip(
            "Show models with built-in voices or automatic voice generation."
        )
        self.without_recording.toggled.connect(
            lambda: self._arrange_columns(self.width())
        )
        self._without_recording: set[CatalogKey] = set()
        for name in ("Installed", "Available to download"):
            heading = QWidget(self)
            band = QHBoxLayout(heading)
            band.setContentsMargins(8, 5, 8, 5)
            heading.setBackgroundRole(QPalette.ColorRole.Base)
            heading.setForegroundRole(QPalette.ColorRole.Text)
            heading.setAutoFillBackground(True)
            title = QLabel(name)
            title.setForegroundRole(QPalette.ColorRole.Text)
            font = heading.font()
            font.setWeight(QFont.Weight.DemiBold)
            title.setFont(font)
            band.addWidget(title, 1)
            if name == "Available to download":
                band.addWidget(self.without_recording)
            self._group_headings[name] = heading
        self._group_gap = QWidget(self)
        self._group_gap.setFixedHeight(12)
        self._cells = {}
        self._dividers = {}
        self._sort_values = {}
        self._installed: set[CatalogKey] = set()
        self._ordered_keys: list[CatalogKey] = []
        self._roles: dict[str, QButtonGroup] = {}
        self._role_controls: dict[CatalogKey, QWidget] = {}
        self._choices: dict[tuple[str, str, str | None], QRadioButton] = {}
        if settings is not None:
            roles = (self.LIVE,) if live_only else (self.LIVE, self.STORY)
            self._roles = {name: QButtonGroup(self) for name in roles}
        self._pocket_options: dict[str, tuple[QCheckBox, QAction]] = {}
        self._compact: bool | None = None
        self._layout_state: (
            tuple[bool, str, bool, frozenset[CatalogKey], bool] | None
        ) = None
        self._local_headers: list[QLabel] = []
        self.xtts_terms = QCheckBox("Accept non-commercial CPML terms", self)
        self.xtts_terms.setChecked(bool(settings and settings.xtts_terms_accepted))
        self.xtts_terms.setHidden(COQUI_BACKEND not in entries)
        self.xtts_terms.toggled.connect(self.refresh)
        for row_key, (backend, label, model_name) in self._row_models.items():
            divider = QWidget(self)
            divider.setFixedHeight(1)
            divider.setAutoFillBackground(True)
            divider.setBackgroundRole(QPalette.ColorRole.Mid)
            self._dividers[row_key] = divider
            details = speech_model_details(backend, model_name)
            identity = QWidget()
            info = QVBoxLayout(identity)
            info.setContentsMargins(0, 7, 0, 7)
            info.setSpacing(3)
            title = QLabel(label, wordWrap=True)
            title.setTextFormat(Qt.TextFormat.PlainText)
            font = title.font()
            font.setWeight(QFont.Weight.DemiBold)
            title.setFont(font)
            info.addWidget(title)
            if details.voice_notes:
                description = QLabel(details.voice_notes, wordWrap=True)
                description.setTextFormat(Qt.TextFormat.PlainText)
                info.addWidget(description)
            if details.attribution and details.license_url:
                credit = QHBoxLayout()
                credit.setSpacing(10)
                attribution = self._caption(details.attribution)
                attribution.setWordWrap(False)
                credit.addWidget(attribution)
                license_link = self._caption(
                    f'<a href="{details.license_url}">License</a>'
                )
                license_link.setTextFormat(Qt.TextFormat.RichText)
                license_link.setWordWrap(False)
                license_link.setOpenExternalLinks(True)
                license_link.setTextInteractionFlags(
                    license_link.textInteractionFlags()
                    | Qt.TextInteractionFlag.LinksAccessibleByKeyboard
                )
                credit.addWidget(license_link)
                credit.addStretch()
                info.addLayout(credit)
            metadata = QWidget()
            metadata_layout = QHBoxLayout(metadata)
            metadata_layout.setContentsMargins(0, 0, 0, 0)
            metadata_layout.setSpacing(10)
            voices = details.built_in_voices
            if voices.endswith(" voices"):
                voices = voices.removesuffix(" voices") + " built-in voices"
                self._without_recording.add(row_key)
            elif voices == "1 narrator":
                voices = "1 built-in narrator"
                self._without_recording.add(row_key)
            elif backend == "zonos3-mini":
                voices = "Auto-generated voice"
                self._without_recording.add(row_key)
            elif voices == "None":
                voices = "Recording required"
            else:
                voices = "Built-in voices unknown"
            fields = (
                ("Languages", details.languages),
                ("Hardware", details.hardware),
                ("Built-in voices", voices),
            )
            for field, text in fields:
                value = self._caption(text)
                value.setAccessibleDescription(f"{label}, {field}")
                # Wrapping labels may have an ignored width after make_text_copyable.
                width = value.fontMetrics().horizontalAdvance(text)
                metadata_layout.addWidget(
                    value, max(1, width), Qt.AlignmentFlag.AlignTop
                )
            info.addWidget(metadata)
            if details.custom_model:
                info.addWidget(self._caption(details.custom_model))
            if self._roles and (
                isinstance(row_key, str) or configurable_model(backend, model_name)
            ):
                self._role_controls[row_key] = self._assignment_controls(row_key)
                info.addWidget(self._role_controls[row_key])
            status = self._caption("")
            info.addWidget(status)

            result = measurements[row_key]
            speed = f"{result.seconds_per_audio_minute:g} s" if result else "Unmeasured"
            time_cell, time_value = self._metric(
                label, "Time for 1 min of audio", speed
            )
            if result:
                time_value.setToolTip(
                    f"Measured on {result.hardware}. Benchmark input: {result.voice}"
                )
            memory_value = "No estimate"
            memory_tooltip = "Loaded memory is unmeasured for this model and runtime."
            memory = details.memory
            if memory is not None:
                memory_value = f"~{memory.loaded_gib:g} GiB {memory.pool}"
                memory_tooltip = memory.source
                if memory.startup_peak_gib is not None:
                    memory_tooltip += (
                        f" Loading peaked at ~{memory.startup_peak_gib:g} GiB."
                    )
                if (
                    memory.pool != "VRAM"
                    and system_ram_gib
                    and system_ram_gib - memory.loaded_gib < 2
                ):
                    memory_value += "\nMay leave little memory for other apps"
            memory_cell, memory_label = self._metric(
                label, "Loaded memory", memory_value
            )
            memory_label.setToolTip(memory_tooltip)
            self._sort_values[row_key] = {
                "time": result.seconds_per_audio_minute if result else None,
                "memory": memory.loaded_gib if memory else None,
            }

            if row_key == COQUI_BACKEND:
                info.addWidget(self.xtts_terms)
            download = QPushButton("Download")
            set_action_icon(download, "download")
            download.setAccessibleName(f"Download {label}")
            manage = QPushButton("Manage")
            manage.setAutoDefault(False)
            manage.setAccessibleName(f"Manage {label}")
            menu = QMenu(manage)
            menu.setToolTipsVisible(True)
            manage.setMenu(menu)
            self._management[row_key] = manage
            if backend == POCKET_BACKEND:
                choice = speech_model_choice(backend, model_name)
                include = QCheckBox("Include cloning (Hugging Face sign-in)")
                info.addWidget(include)
                download.clicked.connect(
                    lambda _checked=False, key=choice: self._download_pocket(key)
                )
                clone = menu.addAction("Add voice cloning…")
                clone.setToolTip(
                    "Use your own voice recording. Requires Hugging Face sign-in."
                )
                clone.triggered.connect(
                    lambda _checked=False, model=model_name: setup.open_pocket_cloning(
                        self, self.refresh, model
                    )
                )
                self._pocket_options[choice] = include, clone
            else:
                download.clicked.connect(
                    lambda _checked=False, key=backend, model=model_name: (
                        setup.download_backend(key, model)
                    )
                )
            remove = menu.addAction("Remove…")
            set_action_icon(remove, "trash-2")
            remove.triggered.connect(
                lambda _checked=False, key=row_key: self._remove_model(key)
            )
            files = QWidget()
            actions = QVBoxLayout(files)
            actions.setContentsMargins(0, 7, 0, 7)
            actions.setSpacing(2)
            actions.addWidget(download)
            actions.addWidget(manage)
            size = self._caption(
                details.size if details.size != "Unknown" else "Size unknown"
            )
            size.setWordWrap(False)
            size.setAlignment(Qt.AlignmentFlag.AlignCenter)
            size.setAccessibleName(f"{label}, model files: {size.text()}")
            actions.addWidget(size)
            self._cells[row_key] = identity, time_cell, memory_cell, files
            self.rows[row_key] = status, download, remove
        self.message = QLabel(wordWrap=True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        layout.addStretch()
        self._busy: bool | None = None
        setup.changed.connect(self._activity_changed)
        setup.models_changed.connect(self.refresh)
        setup.pocket_cloning_installed.connect(self.refresh)
        self.refresh()

    def _refresh_hub_account(self) -> None:
        state = hub_account_status()
        captions = {
            "anonymous": "Hugging Face (not signed in)",
            "signed-in": "Hugging Face (signed in)",
            "external": "Hugging Face (external credentials)",
            "disabled": "Hugging Face (sign-in disabled by configuration)",
        }
        self.hub_status.setText(captions[state])
        self.hub_button.setText("Sign out" if state == "signed-in" else "Sign in…")
        self.hub_button.setVisible(state in {"anonymous", "signed-in"})
        self.hub_button.setEnabled(
            not self._busy
            and self.setup._cloning_panel is None
            and self.setup._hub_sign_in_dialog is None
        )
        description = {
            "anonymous": self.hub_hint.text(),
            "signed-in": "Remove this application's saved Hugging Face login.",
            "external": "Hugging Face credentials are managed outside this application.",
            "disabled": "Hugging Face sign-in is disabled by environment or endpoint configuration.",
        }[state]
        self.hub_status.setToolTip(description)
        self.hub_status.setAccessibleDescription(description)
        self.hub_button.setAccessibleDescription(description)
        self.hub_hint.setVisible(state == "anonymous")

    def _hub_account_changed(self) -> None:
        if self._is_busy() != self._busy:
            self.refresh()
        else:
            self._refresh_hub_account()

    def _hub_account_action(self) -> None:
        if (
            self._busy
            or self.setup._cloning_panel is not None
            or self.setup._hub_sign_in_dialog is not None
        ):
            return
        if hub_account_status() == "signed-in":
            try:
                sign_out_of_hub()
            except OSError:
                self.hub_status.setText(
                    "Unable to remove the saved Hugging Face login. Try again."
                )
                return
            self.setup.hub_account_changed.emit()
        else:
            self.setup.open_hub_sign_in(self)

    def _assignment_controls(self, row_key: CatalogKey) -> QWidget:
        from vntts.speech_catalog import configurable_model

        backend, label, model = self._row_models[row_key]
        choice = speech_model_choice(backend, model)
        custom = configurable_model(backend, model)
        controls = QWidget()
        buttons = QHBoxLayout(controls)
        buttons.setContentsMargins(0, 3, 0, 0)
        buttons.setSpacing(14)
        for role, group in self._roles.items():
            caption = "Use for reading" if self._live_only else role
            button = QRadioButton(caption)
            button.setAccessibleName(f"{caption}: {label}")
            self._choices[role, choice, custom] = button
            group.addButton(button)
            button.clicked.connect(
                lambda _checked=False, name=role: self.model_selected.emit(
                    name, choice, custom
                )
            )
            buttons.addWidget(button)
        buttons.addStretch()
        return controls

    def set_selection(self, role: str, choice: str | None, model: str) -> None:
        from vntts.speech_catalog import configurable_model

        custom = configurable_model(choice, model) if choice else None
        button = self._choices.get((role, choice, custom)) if choice else None
        if button is not None:
            button.setChecked(True)
        else:
            group = self._roles[role]
            if previous := group.checkedButton():
                group.setExclusive(False)
                previous.setChecked(False)
                group.setExclusive(True)

    @staticmethod
    def _caption(text: str) -> QLabel:
        label = QLabel(text, wordWrap=True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setForegroundRole(QPalette.ColorRole.WindowText)
        font = label.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(9, font.pointSizeF() - 1))
        label.setFont(font)
        return label

    def _metric(self, model: str, field: str, value: str) -> tuple[QWidget, QLabel]:
        cell = QWidget()
        layout = QVBoxLayout(cell)
        layout.setContentsMargins(0, 7, 0, 7)
        layout.setSpacing(2)
        heading = self._caption(field)
        self._local_headers.append(heading)
        layout.addWidget(heading)
        label = QLabel(value, wordWrap=True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setAccessibleDescription(f"{model}, {field}")
        layout.addWidget(label)
        layout.addStretch()
        return cell, label

    def _sort_selected(self) -> None:
        self._sort_key, self._sort_descending = self.sort_choice.currentData()
        self._arrange_columns(self.width())

    def _sort_column(self, key: str) -> None:
        descending = key == self._sort_key and not self._sort_descending
        self.sort_choice.setCurrentIndex((0 if key == "time" else 2) + int(descending))

    def _arrange_columns(self, width: int) -> None:
        wide_width = 3 * self.grid.horizontalSpacing()
        for column, header in enumerate(self._headers):
            widths = [header.sizeHint().width()]
            for cells in self._cells.values():
                if column == 3:
                    for widget in cells[3].findChildren(
                        QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly
                    ):
                        widths.append(widget.minimumSizeHint().width())
                else:
                    widths.append(cells[column].minimumSizeHint().width())
            wide_width += max(widths)
        layout = self.layout()
        assert layout is not None
        margins = layout.contentsMargins()
        compact = width < wide_width + margins.left() + margins.right()
        state = (
            compact,
            self._sort_key,
            self._sort_descending,
            frozenset(self._installed),
            self.without_recording.isChecked(),
        )
        if state == self._layout_state:
            return
        self._layout_state = state
        self._compact = compact
        self.sort_bar.setVisible(compact)
        for header in self._headers:
            header.setVisible(not compact)
        for header in self._local_headers:
            header.setVisible(compact)
        for metric_key, button in self.sort_buttons.items():
            field = (
                "Time for 1 min of audio" if metric_key == "time" else "Loaded memory"
            )
            active = self._sort_key == metric_key
            direction = (
                ("slowest first" if self._sort_descending else "fastest first")
                if metric_key == "time"
                else ("highest first" if self._sort_descending else "lowest first")
            )
            icon = "chevrons-up-down"
            if active:
                icon = "chevron-down" if self._sort_descending else "chevron-up"
            set_action_icon(button, icon)
            button.setAccessibleName(f"Sort by {field}")
            button.setAccessibleDescription(
                f"Currently sorted {direction}"
                if active
                else "Activate to sort ascending"
            )
            button.setToolTip(
                f"{field}, {direction}. Activate to reverse order."
                if active
                else f"Sort by {field}, ascending."
            )
        for col, stretch in enumerate((1, 1, 1, 1) if compact else (5, 2, 2, 0)):
            self.grid.setColumnStretch(col, stretch)
        # Reuse the widgets so sorting and installation changes preserve focus/options.
        for widget in (
            *self._group_headings.values(),
            self._group_gap,
            *self._dividers.values(),
            *(cell for cells in self._cells.values() for cell in cells),
        ):
            self.grid.removeWidget(widget)
        self._ordered_keys = []
        self._group_gap.hide()
        row = 1
        for name, installed in (("Installed", True), ("Available to download", False)):
            keys = [
                key
                for key in self.rows
                if (key in self._installed) == installed
                and (
                    installed
                    or not self.without_recording.isChecked()
                    or key in self._without_recording
                )
            ]
            heading = self._group_headings[name]
            heading.setVisible(bool(keys))
            if not keys:
                continue

            def sort_value(key: CatalogKey) -> tuple[bool, float, str]:
                value = self._sort_values[key][self._sort_key]
                return (
                    value is None,
                    (-value if self._sort_descending else value)
                    if value is not None
                    else 0,
                    self._row_models[key][1].casefold(),
                )

            keys.sort(key=sort_value)
            if self._ordered_keys:
                self._group_gap.show()
                self.grid.addWidget(self._group_gap, row, 0, 1, 4)
                row += 1
            self._ordered_keys.extend(keys)
            self.grid.addWidget(heading, row, 0, 1, 4)
            band = heading.layout()
            assert isinstance(band, QBoxLayout)
            band.setDirection(
                QBoxLayout.Direction.TopToBottom
                if compact
                else QBoxLayout.Direction.LeftToRight
            )
            row += 1
            for index, key in enumerate(keys):
                divider = self._dividers[key]
                divider.setVisible(index > 0)
                self.grid.addWidget(divider, row, 0, 1, 4)
                identity, time, memory, files = self._cells[key]
                identity_layout = identity.layout()
                assert identity_layout is not None
                identity_layout.setContentsMargins(0, 7, 0, 3 if compact else 7)
                for cell in (time, memory):
                    cell_layout = cell.layout()
                    assert cell_layout is not None
                    cell_layout.setContentsMargins(
                        0, 2 if compact else 7, 0, 3 if compact else 7
                    )
                files_layout = files.layout()
                assert isinstance(files_layout, QBoxLayout)
                files_layout.setContentsMargins(0, 2 if compact else 7, 0, 7)
                files_layout.setSpacing(10 if compact else 2)
                files_layout.setDirection(
                    QBoxLayout.Direction.LeftToRight
                    if compact
                    else QBoxLayout.Direction.TopToBottom
                )
                if compact:
                    self.grid.addWidget(identity, row + 1, 0, 1, 4)
                    self.grid.addWidget(time, row + 2, 0, 1, 2)
                    self.grid.addWidget(memory, row + 2, 2, 1, 2)
                    self.grid.addWidget(
                        files, row + 3, 0, 1, 4, Qt.AlignmentFlag.AlignLeft
                    )
                else:
                    for column, cell in enumerate((identity, time, memory, files)):
                        self.grid.addWidget(
                            cell, row + 1, column, Qt.AlignmentFlag.AlignTop
                        )
                row += 4
        for key in self.rows:
            visible = key in self._ordered_keys
            for cell in self._cells[key]:
                cell.setVisible(visible)
            if not visible:
                self._dividers[key].hide()
        self.updateGeometry()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._arrange_columns(event.size().width())

    def _download_pocket(self, key: str) -> None:
        include, _ = self._pocket_options[key]
        model = self._row_models[key][2]
        if include.isChecked() and not include.isHidden():
            self.setup.open_pocket_cloning(self, self.refresh, model)
        else:
            self.setup.download_backend(POCKET_BACKEND, model)

    def _remove_model(self, key: CatalogKey) -> None:
        backend, label, model = self._row_models[key]
        cloning = backend == POCKET_BACKEND and self.setup.is_ready_for_use(
            POCKET_CLONING_CHOICES[speech_model_choice(backend, model)]
        )
        files = f"{label} and its voice-cloning files" if cloning else label
        message = f"Remove {files} from this app now? Your own recordings will be kept."
        if key in self._role_controls:
            roles = [
                role
                for role, group in self._roles.items()
                if (checked := group.checkedButton())
                and checked.parentWidget() is self._role_controls[key]
            ]
            if roles:
                message += "\n\nSelected for " + " and ".join(roles) + "."
        answer = QMessageBox.question(
            self,
            f"Remove {label}?",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.setup.remove_backend(backend, model)

    def _is_busy(self) -> bool:
        return (
            self.setup._hub_sign_in_dialog is not None
            or self.setup._operation in {"download", "remove"}
            or self.setup.runner.active
            or bool(model_activities())
        )

    def _activity_changed(self) -> None:
        if self._is_busy() != self._busy:
            self.refresh()

    def refresh(self) -> None:
        from vntts.speech_catalog import configured_speech_removable

        busy = self._is_busy()
        self._busy = busy
        self._refresh_hub_account()
        previous = self._installed
        self._installed = set()
        for row_key, (status, download, remove) in self.rows.items():
            backend, _label, model_name = self._row_models[row_key]
            ready = self.setup.is_ready_for_use(backend, model_name=model_name)
            if ready:
                self._installed.add(row_key)
            if controls := self._role_controls.get(row_key):
                controls.setVisible(ready)
                controls.setEnabled(not busy)
            removable = (
                managed_model_removable(
                    backend, self.setup.cache_dir, model_name=model_name
                )
                if backend in {*POCKET_MODELS, QWEN_BACKEND}
                else configured_speech_removable(backend, model_name)
            )
            cloning_enabled = False
            can_add_cloning = False
            if backend == POCKET_BACKEND:
                choice = speech_model_choice(backend, model_name)
                include, clone = self._pocket_options[choice]
                cloning_ready = self.setup.is_ready_for_use(
                    POCKET_CLONING_CHOICES[choice]
                )
                cloning_enabled = ready and cloning_ready
                include.setVisible(not ready and not cloning_ready)
                include.setEnabled(not busy)
                can_add_cloning = ready and not cloning_ready
                clone.setVisible(can_add_cloning)
                clone.setEnabled(not busy)
            status.setText("Voice cloning enabled" if cloning_enabled else "")
            status.setVisible(cloning_enabled)
            download.setVisible(not ready)
            accepted = backend != COQUI_BACKEND or self.xtts_terms.isChecked()
            download.setEnabled(not busy and accepted)
            download.setToolTip(
                "" if accepted else "Accept the CPML terms before downloading XTTS."
            )
            manage = self._management[row_key]
            manage.setVisible(removable or can_add_cloning)
            manage.setEnabled(not busy)
            remove.setVisible(removable)
            remove.setEnabled(not busy)
        available = self.rows.keys() - self._installed
        can_filter = bool(
            available & self._without_recording and available - self._without_recording
        )
        self.without_recording.setVisible(can_filter)
        if not can_filter:
            self.without_recording.setChecked(False)
        self._arrange_columns(self.width())
        self.message.setText(self.setup._issue)
        self.message.setVisible(bool(self.setup._issue))
        if self.isVisible() and self._roles:
            for key in self._ordered_keys:
                if key in self._installed - previous and key in self._role_controls:
                    self.model_installed.emit(self._role_controls[key])
                    break


class ReadingModelDialog(QDialog):
    """Explicit live model choice with the shared installation catalogue."""

    model_selected = Signal(str)

    def __init__(
        self, setup: ModelSetup, settings: AppSettings, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose a reading model")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        layout = QVBoxLayout(self)
        introduction = QLabel(
            "Choose an installed model for reading, or download another model first.",
            wordWrap=True,
        )
        layout.addWidget(introduction)
        self.catalog_scroll = QScrollArea()
        self.catalog_scroll.setWidgetResizable(True)
        self.catalog_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.catalog = ModelCatalogPanel(setup, self, settings=settings, live_only=True)
        self.catalog_scroll.setWidget(self.catalog)
        layout.addWidget(self.catalog_scroll, 1)
        self.catalog.set_selection(
            ModelCatalogPanel.LIVE,
            settings.live_model_choice if settings.live_model_selected else None,
            settings.tts_model or "",
        )
        self.catalog.model_selected.connect(self._select_model)
        self.catalog.model_installed.connect(
            lambda widget: self.catalog_scroll.ensureWidgetVisible(widget, 0, 16)
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        from vntts.ui_text import make_text_copyable

        make_text_copyable(self)
        available = self.screen().availableGeometry()
        self.resize(min(960, available.width()), min(700, available.height()))

    def _select_model(self, _role: str, choice: str, _model: str | None) -> None:
        self.model_selected.emit(choice)
        self.accept()

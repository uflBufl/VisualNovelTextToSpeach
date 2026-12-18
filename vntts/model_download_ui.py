"""Shared model preparation and progress in the native Qt interface."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    SIGNAL,
    QCoreApplication,
    QEvent,
    QObject,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.async_ui import LatestTaskRunner
from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    inspect_snapshot,
    with_model_download_progress,
)
from vntts.huggingface_auth import (
    HubAccountStatus,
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
from vntts.pocket_setup_ui import HubSignInPanel, PocketCloningPanel
from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    FISH_GGUF_CHOICES,
    POCKET_18M_MODEL,
    SPEECH_MODEL_LABELS,
    packaged_speech_backend_available,
    speech_model_choice,
    speech_model_selection,
)
from vntts.settings import AppSettings
from vntts.speech.backends.moss.cpp_backend import moss_cpp_paths
from vntts.speech.backends.moss.cpp_installation import (
    ensure_moss_cpp,
    managed_download_space,
    moss_cpp_requested,
)
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.backends.pocket.model import (
    estimate_pocket_public_assets_download_size,
    prepare_pocket_public_assets,
    repair_pocket_runtime,
)
from vntts.speech.backends.qwen.model import (
    QWEN_CUDA_MODEL,
    QWEN_CUDA_REVISION,
    QWEN_MODEL,
    QWEN_REVISION,
    ensure_qwen_runtime,
    qwen_assets_status,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.preparation import check_runtime_cancelled
from vntts.speech.ui.progress import (
    ModelDownloadState,
    ModelKind,
    ModelOperation,
    PreparationSnapshot,
)

if TYPE_CHECKING:
    from vntts.speech.ui.download import ModelDownloadDialog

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
FISH_CHOICES = ("fish-s2-pro", FISH_4BIT_CHOICE, *FISH_GGUF_CHOICES)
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


def _setup_choice(backend: str, model_name: str | None) -> str:
    if backend == "fish-s2-pro":
        from vntts.speech.backends.fish.model import fish_runtime_source

        model_name = fish_runtime_source(model_name)
    return speech_model_choice(backend, model_name)


def _configured_selection(
    backend: str, model_name: str | None
) -> tuple[str, str | None]:
    engine, default_model = speech_model_selection(backend)
    if backend in FISH_GGUF_CHOICES:
        return engine, default_model
    return engine, model_name if model_name is not None else default_model


def moss_cpp_assets_ready(model_name: str | None = None) -> bool:
    try:
        moss_cpp_paths(model_name)
    except OSError, TTSConfigurationError:
        return False
    return True


@dataclass(frozen=True)
class ModelCatalogState:
    busy: bool
    issue: str
    account: HubAccountStatus
    can_change_account: bool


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
            if packaged_speech_backend_available(backend)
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
        self._operation: ModelOperation | None = None
        self._issue = ""
        self._closing = False
        self._cancel = Event()
        self._last_activity: AssetProgress | None = None
        self._activity_owner: ModelActivity | None = None
        self._dismissed_owners: dict[str, ModelActivity | None] = {}
        self._dialog: ModelDownloadDialog | None = None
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
                self._ready = pocket_model.pocket_model_ready(
                    POCKET_CLONING_MODELS[self.backend]
                )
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
        if backend == "fish-s2-pro":
            # The generic engine key doubles as the MLX 8-bit picker entry.
            return packaged_speech_backend_available(FISH_4BIT_CHOICE)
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
                and packaged_speech_backend_available(backend)
            )
        )

    def ready_model_entries(
        self, settings: AppSettings | None = None
    ) -> dict[str, tuple[str, str | None]]:
        """Keep the exact model source that passed the local readiness check."""
        from vntts.speech.catalog import speech_catalog_entries

        return {
            backend: (label, model_name)
            for backend, (label, model_name) in speech_catalog_entries(settings).items()
            if self.is_ready_for_use(backend, model_name=model_name)
        }

    def ready_models(self, settings: AppSettings | None = None) -> dict[str, str]:
        return {
            choice: label
            for choice, (label, _) in self.ready_model_entries(settings).items()
        }

    def open_catalog(self) -> None:
        if self.receivers(SIGNAL("catalog_requested()")):
            self.catalog_requested.emit()
            return
        if self._catalog_dialog is None:
            from vntts.speech.ui.catalog import ModelCatalogDialog

            self._catalog_dialog = ModelCatalogDialog(self)
            self._catalog_dialog.finished.connect(self._catalog_closed)
        self._catalog_dialog.show()
        self._catalog_dialog.raise_()

    def _catalog_closed(self) -> None:
        self._catalog_dialog = None

    @property
    def catalog_busy(self) -> bool:
        return (
            self._hub_sign_in_dialog is not None
            or self._operation in {"download", "remove"}
            or self.runner.active
            or bool(model_activities())
        )

    def catalog_state(self) -> ModelCatalogState:
        busy = self.catalog_busy
        return ModelCatalogState(
            busy=busy,
            issue=self._issue,
            account=hub_account_status(),
            can_change_account=not busy and self._cloning_panel is None,
        )

    def change_hub_account(self, owner: QWidget) -> None:
        state = self.catalog_state()
        if not state.can_change_account:
            return
        if state.account == "signed-in":
            sign_out_of_hub()
            self.hub_account_changed.emit()
        elif state.account == "anonymous":
            self.open_hub_sign_in(owner)

    def is_removable(self, backend: str, model_name: str | None) -> bool:
        if backend in {*POCKET_MODELS, QWEN_BACKEND}:
            return managed_model_removable(
                backend, self.cache_dir, model_name=model_name
            )
        from vntts.speech.catalog import configured_speech_removable

        return configured_speech_removable(backend, model_name)

    def pocket_cloning_ready(self, model_name: str | None) -> bool:
        choice = speech_model_choice(POCKET_BACKEND, model_name)
        return self.is_ready_for_use(POCKET_CLONING_CHOICES[choice])

    def is_ready_for_use(
        self, backend: str | None, *, model_name: str | None = None
    ) -> bool:
        if backend in {POCKET_BACKEND, "fish-s2-pro"}:
            backend = _setup_choice(backend, model_name)
        if backend in POCKET_CLONING_MODELS:
            return POCKET_BACKEND in self.models and pocket_model.pocket_model_ready(
                POCKET_CLONING_MODELS[backend]
            )
        if backend in {*POCKET_MODELS, QWEN_BACKEND} and backend not in self.models:
            return False
        if backend in POCKET_MODELS:
            if self._pocket_repair_required or (
                self._repair_reason and not self._repair_verified
            ):
                return False
            return pocket_model.pocket_public_assets_status(
                speech_model_selection(backend)[1]
            ).ready
        if backend == QWEN_BACKEND:
            return qwen_assets_status(cache_dir=self.cache_dir).ready
        if backend is None:
            return False
        from vntts.speech.catalog import configured_speech_ready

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
            backend = _setup_choice(backend, model_name)
        if backend is not None and not packaged_speech_backend_available(
            POCKET_BACKEND if backend in POCKET_CLONING_MODELS else backend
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
            from vntts.speech.backends.fish.model import fish_assets_size

            return fish_assets_size(
                _configured_selection(backend, self._legacy_model_names.get(backend))[1]
            )
        if backend == "zonos3-mini":
            from vntts.speech.backends.zonos.model import zonos_assets_size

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
            status = pocket_model.pocket_public_assets_status(
                speech_model_selection(backend)[1]
            )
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
            self.select_backend(_setup_choice(backend, None))
        if not temporary and self._ready and not self._model_ready(self.backend):
            self._ready = self._checked = False
            self._snapshot = None
        if self._dialog is None:
            from vntts.speech.ui.download import ModelDownloadDialog

            dialog = ModelDownloadDialog(self, temporary=temporary)
            self._dialog = dialog
            self._temporary_dialog = temporary
            dialog.finished.connect(self._dialog_closed)
            cloning = dialog.panel.cloning
            cloning.runner.activeChanged.connect(self._cloning_active_changed)
            cloning.settled.connect(self._cloning_settled)
        elif not temporary and self._temporary_dialog:
            self._dialog.promote()
            self._temporary_dialog = False
        if not temporary:
            self.check()
        self._dialog.present(MODEL_NAMES.get(self.backend, "Models"))

    def is_cloning(self, panel: PocketCloningPanel) -> bool:
        return self._cloning_panel is panel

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
                self._cloning_panel = self._dialog.panel.cloning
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
        backend = _setup_choice(backend, model_name)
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
            from vntts.speech.catalog import remove_configured_speech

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
                from vntts.speech.catalog import prepare_configured_speech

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
                status = pocket_model.pocket_public_assets_status(
                    speech_model_selection(backend)[1]
                )
                if not status.ready:
                    raise RuntimeError(
                        status.reason or "Pocket model verification failed"
                    )
                return status.snapshot or SnapshotSize("public", None, None, 0, 1, 1)
            if backend in {"chatterbox-nano", "zonos3-mini", *FISH_CHOICES}:
                from vntts.speech.catalog import prepare_configured_speech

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

    def _model_kind(self) -> ModelKind:
        if not self.models and not self._supports_backend(self.backend):
            return "unavailable"
        if self.backend in POCKET_MODELS:
            return "pocket"
        if self.backend in POCKET_CLONING_MODELS:
            return "cloning"
        if self.backend == MOSS_BACKEND:
            return (
                "openmoss"
                if moss_cpp_requested(self._legacy_model_names.get(self.backend))
                else "moss"
            )
        return "standard"

    def state(self) -> ModelDownloadState:
        kind = self._model_kind()
        activity = get_model_activity(self.backend)
        runtime_issue = ""
        if (
            kind == "openmoss"
            and self._checked
            and not self._ready
            and not self._operation
            and activity is None
        ):
            try:
                moss_cpp_paths(self._legacy_model_names.get(self.backend))
            except (OSError, TTSConfigurationError) as error:
                runtime_issue = str(error)

        return PreparationSnapshot(
            kind=kind,
            operation=self._operation,
            activity=activity,
            size=self._snapshot,
            checked=self._checked,
            ready=self._ready,
            pending=self._pending is not None,
            cancelled=self._cancel.is_set(),
            issue=self._issue,
            notice=self._notice,
            repair_reason=self._repair_reason,
            runtime_issue=runtime_issue,
        ).presentation()

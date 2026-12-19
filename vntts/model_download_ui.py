"""Shared model preparation and progress in the native Qt interface."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING, Literal

from PySide6.QtCore import (
    SIGNAL,
    QCoreApplication,
    QObject,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import QDialog, QWidget
from shiboken6 import isValid

from vntts.async_ui import LatestTaskRunner
from vntts.huggingface_assets import AssetProgress, SnapshotSize
from vntts.huggingface_auth import HubAccountStatus
from vntts.model_activity import (
    ModelActivity,
    get_model_activity,
    get_model_activity_snapshot,
    model_activities,
)
from vntts.release_backends import speech_model_choice
from vntts.speech import catalog, model_readiness
from vntts.speech.backends.moss import cpp_installation
from vntts.speech.backends.qwen import model as qwen_model
from vntts.speech.model_choices import (
    CONFIGURED_MODELS,
    FISH_CHOICES,
    MANAGED_MODELS,
    MODEL_NAMES,
    MOSS_BACKEND,
    POCKET_BACKEND,
    POCKET_CLONING_CHOICES,
    POCKET_CLONING_MODELS,
    POCKET_MODELS,
    QWEN_BACKEND,
    configured_selection,
    setup_choice,
)
from vntts.speech.model_operations import ModelFiles
from vntts.speech.ui.hub_account import HubAccount
from vntts.speech.ui.model_request import ModelRequest
from vntts.speech.ui.progress import (
    ModelDownloadState,
    ModelKind,
    ModelOperation,
    PreparationSnapshot,
)

if TYPE_CHECKING:
    from vntts.settings import AppSettings
    from vntts.speech.ui.download import ModelDownloadDialog
    from vntts.speech.ui.pocket_cloning import CloningResult, PocketCloning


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
            (qwen_model.QWEN_CUDA_MODEL, qwen_model.QWEN_CUDA_REVISION)
            if sys.platform == "win32"
            else (qwen_model.QWEN_MODEL, qwen_model.QWEN_REVISION)
        )
        self.source = source
        self.revision = revision
        self.cache_dir = catalog.hub_cache()
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._finished)
        self.models = model_readiness.available_managed_models()
        self._configured_sources: dict[str, str | None] = {}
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
        self._pending: ModelRequest | None = None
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
        self._temporary_dialog = False
        self._hub = HubAccount(self)
        self._hub.changed.connect(self.hub_account_changed)
        self._catalog_dialog: QDialog | None = None
        self._download_requested = False
        self._catalog_download = False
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
                self._dialog.reject()
            if finished_loading and not self._ready and self._operation is None:
                self._checked = False
                self.check()
            self.changed.emit()

    def _model_files(self) -> ModelFiles:
        choice = self.backend
        engine, model = configured_selection(
            choice, self._configured_sources.get(choice)
        )
        return ModelFiles(
            choice=choice,
            label=MODEL_NAMES[choice],
            engine=engine,
            model_name=model,
            cache_dir=self.cache_dir,
            qwen_source=self.source,
            qwen_revision=self.revision,
        )

    def check(self) -> None:
        if self.backend in POCKET_CLONING_MODELS:
            if self._cloning is None:
                self._checked = True
                self._ready = self.is_ready_for_use(self.backend)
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
        self.runner.start(self._model_files().inspect)
        self.changed.emit()

    def _discard_check(self) -> None:
        # A queued size check and the permission to download belong to its source.
        self._operation = None
        self._download_requested = False
        self._catalog_download = False
        self.runner.cancel()

    def select_backend(self, backend: str, *, check: bool = True) -> None:
        request = self._pending
        if request is not None and not self._matches_request(request, backend):
            return
        if backend == self.backend or not self._supports_backend(backend):
            return
        if self._operation in {"download", "remove"}:
            return
        self._discard_check()
        # Cancelling the old check can synchronously close or replace its caller.
        if self._pending is not request or self._closing:
            return
        if self._cloning is not None:
            self._cloning.dismiss()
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
        return model_readiness.supports_backend(
            backend, models=self.models, configured_backend=self._configured_backend
        )

    def ready_model_entries(
        self, settings: AppSettings | None = None
    ) -> dict[str, tuple[str, str | None]]:
        """Keep the exact model source that passed the local readiness check."""
        return {
            choice: (label, model_name)
            for choice, (label, model_name) in catalog.speech_catalog_entries(
                settings
            ).items()
            if self.is_ready_for_use(choice, model_name=model_name)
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
            self._hub.busy
            or self._operation in {"download", "remove"}
            or self.runner.active
            or bool(model_activities())
        )

    def catalog_state(self) -> ModelCatalogState:
        busy = self.catalog_busy
        return ModelCatalogState(
            busy=busy,
            issue=self._issue,
            account=self._hub.status,
            can_change_account=not self._closing and not busy and self._cloning is None,
        )

    def change_hub_account(self, owner: QWidget) -> None:
        state = self.catalog_state()
        if not state.can_change_account:
            return
        if state.account == "signed-in":
            self._hub.sign_out()
        elif state.account == "anonymous":
            self.open_hub_sign_in(owner)

    def is_removable(self, backend: str, model_name: str | None) -> bool:
        return model_readiness.is_removable(
            backend, model_name, cache_dir=self.cache_dir
        )

    def pocket_cloning_ready(self, model_name: str | None) -> bool:
        choice = speech_model_choice(POCKET_BACKEND, model_name)
        return self.is_ready_for_use(POCKET_CLONING_CHOICES[choice])

    def is_ready_for_use(
        self, backend: str | None, *, model_name: str | None = None
    ) -> bool:
        return model_readiness.is_ready_for_use(
            backend,
            model_name=model_name,
            models=self.models,
            cache_dir=self.cache_dir,
            pocket_repair_required=bool(
                self._pocket_repair_required
                or (self._repair_reason and not self._repair_verified)
            ),
        )

    def _matches_request(self, request: ModelRequest, backend: str) -> bool:
        return request.accepts(
            backend, self.models, self._configured_sources.get(backend)
        )

    def _model_ready(self, backend: str | None) -> bool:
        if backend in POCKET_MODELS and self._repair_reason:
            return self._repair_verified
        if backend in CONFIGURED_MODELS and backend == self._configured_backend:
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
        request = ModelRequest(
            self,
            backend=backend,
            model_name=model_name,
            configured_model=configured_model,
            repair_reason=repair_reason,
            owner=owner,
            on_ready=on_ready,
            on_cancel=on_cancel,
        )
        if self._pending is not None:
            duplicate = owner is self._pending.owner
            dialog = self._dialog
            if dialog is not None:
                dialog.show()
                dialog.raise_()
            if duplicate:
                request.release()
            else:
                request.cancel()
            return

        issue = request.package_issue(self.models)
        if issue:
            # A cancellation callback can close the dialog or request a cached model.
            self._notice = issue
            request.cancel()
            if self._notice == issue and not self._closing:
                self.open_dialog()
                self.changed.emit()
            return
        self._notice = ""
        route = self._request_route(request)
        if route == "ready":
            assert request.backend is not None
            request.complete(request.backend)
        elif route == "busy":
            self.open_dialog()
            request.cancel()
        else:
            self._begin_request(request)

    def _request_route(
        self, request: ModelRequest
    ) -> Literal["ready", "busy", "setup"]:
        if self._operation == "remove":
            return "busy"
        backend = request.backend
        downloading = self._operation == "download"
        if (
            downloading
            and self._repair_reason
            and (backend is None or backend in POCKET_MODELS)
        ):
            return "busy"
        if request.repair_reason:
            # A runtime failure during a weights transfer still needs repair afterwards.
            self._pocket_repair_required = request.repair_reason
        if request.repair_reason or request.verify_download:
            return "busy" if downloading else "setup"
        if (
            downloading
            and self._configured_backend is not None
            and (backend is None or backend in self.models)
        ):
            return "busy"
        if backend is not None and self.is_ready_for_use(
            backend, model_name=request.model_name
        ):
            return "ready"
        if not downloading or self._matches_request(request, self.backend):
            return "setup"
        # The replacement variant starts only once the cancelled worker exits.
        if (
            backend in POCKET_CLONING_MODELS
            and self._cloning is not None
            and self._cloning.stopping
        ):
            return "setup"
        return "busy"

    def _begin_request(self, request: ModelRequest) -> None:
        # Source changes and selection can both synchronously notify the owner.
        request.abandoned.connect(self._retire_request)
        self._pending = request
        backend = request.backend
        if backend in CONFIGURED_MODELS and self._operation != "download":
            self._configure_model(backend, request.model_name)
            if self._pending is not request:
                return
        self.select_backend(
            backend or next(iter(self.models), self.backend),
            check=not request.repair_reason,
        )
        if self._pending is not request:
            return
        if request.repair_reason:
            self._discard_check()
            if self._pending is not request:
                return
            self._offer_pocket_repair()
        if backend is not None and self._operation != "download" and not self._checked:
            self.check()
        else:
            self.open_dialog()
            self.changed.emit()

    def open_hub_sign_in(self, owner: QWidget) -> None:
        if not self._closing and self._cloning is None:
            self._hub.sign_in(owner)

    def open_pocket_cloning(
        self,
        owner: QWidget,
        on_ready: Callable[[], None],
        model_name: str | None = None,
    ) -> None:
        if self._hub.present_existing():
            return
        key = POCKET_CLONING_CHOICES[speech_model_choice(POCKET_BACKEND, model_name)]
        self.request_ready(key, lambda _backend: on_ready(), owner=owner)
        request = self._pending
        if request is not None and request.owner is owner and request.backend == key:
            self.open_dialog()
            if self._pending is request and self._cloning is None:
                self.action()

    def cancel_request(self, owner: QObject) -> bool:
        """Retire this owner's continuation without stopping a shared transfer."""
        request = self._pending
        if request is None or request.owner is not owner:
            return False
        self._retire_request(request)
        request.cancel()
        return True

    def _retire_request(self, request: ModelRequest) -> None:
        if self._pending is not request:
            return
        self._pending = None
        dialog = self._dialog
        if dialog is None:
            self._reset_configured_model()
            self.changed.emit()
            return
        dialog.dismiss_request()

    def _reset_configured_model(self) -> None:
        if self._operation in {"download", "remove"}:
            return
        self._repair_reason = ""
        self._repair_verified = False
        if self._configured_backend is None:
            return
        self._configured_backend = None
        self.select_backend(next(iter(self.models), POCKET_BACKEND), check=False)
        if self.backend in CONFIGURED_MODELS:
            self._discard_check()
            self.backend = POCKET_BACKEND
            self._snapshot = None
            self._checked = self._ready = False
            self._issue = ""
        self.changed.emit()

    def _complete_pending(self) -> None:
        request = self._pending
        backend = self.backend
        if request is None or not self._matches_request(request, backend):
            return
        if not self._model_ready(backend):
            self.open_dialog()
            return
        # Closing the dialog can close the owner or start a different request.
        self._pending = None
        if self._dialog is not None:
            self._dialog.dismiss_request()
        if self._closing:
            request.release()
        else:
            request.complete(backend)

    def open_dialog(
        self, *, backend: str | None = None, temporary: bool = False
    ) -> None:
        if self._closing:
            return
        if backend is not None:
            self.select_backend(setup_choice(backend, None))
        if not temporary and self._ready and not self._model_ready(self.backend):
            self._ready = self._checked = False
            self._snapshot = None
        if self._dialog is None:
            from vntts.speech.ui.download import ModelDownloadDialog

            dialog = ModelDownloadDialog(self, temporary=temporary)
            self._dialog = dialog
            self._temporary_dialog = temporary
            dialog.finished.connect(self._dialog_closed)
            cloning = dialog.panel.cloning_session
            cloning.started.connect(self._cloning_started)
            cloning.settled.connect(self._cloning_settled)
        elif not temporary and self._temporary_dialog:
            self._dialog.promote()
            self._temporary_dialog = False
        current = self._dialog
        if not temporary:
            self.check()
        if self._dialog is current:
            current.present(MODEL_NAMES.get(self.backend, "Models"))

    @property
    def _cloning(self) -> PocketCloning | None:
        if self._dialog is None:
            return None
        session = self._dialog.panel.cloning_session
        return session if session.engaged else None

    def _dialog_closed(self) -> None:
        request, self._pending = self._pending, None
        self._notice = ""
        self._download_requested = False
        cloning = self._cloning
        if cloning is not None and cloning.running:
            cloning.dismiss()
        else:
            self._release_dialog()
        self.changed.emit()
        if request is not None:
            request.cancel()

    def _release_dialog(self) -> None:
        if (
            self._operation == "download"
            and self._dialog is not None
            and not self._dialog.preserve_transfer
        ):
            self._cancel.set()
        cloning = self._cloning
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
        self._reset_configured_model()
        if cloning is not None:
            self.hub_account_changed.emit()

    def action(self) -> None:
        if self._closing:
            return
        if not self._supports_backend(self.backend):
            return
        if self.backend in POCKET_CLONING_MODELS:
            if self._hub.present_existing():
                return
            if self._ready:
                self._complete_pending()
            elif self._dialog is not None:
                self._dialog.panel.cloning_session.start(
                    POCKET_CLONING_MODELS[self.backend]
                )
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
            self.runner.start(
                self._model_files().download,
                self._cancel,
                repair=bool(self._repair_reason),
            )
            self.changed.emit()

    def _offer_pocket_repair(self) -> None:
        self._repair_reason = self._pocket_repair_required
        self._repair_verified = False
        self._checked = True
        self._ready = False
        self._snapshot = None
        self._issue = ""

    def require_pocket_repair(self, reason: str) -> None:
        self._pocket_repair_required = reason
        if self.backend in POCKET_MODELS:
            if self._operation in {"download", "remove"}:
                # Keep the active task and its progress intact until it settles.
                return
            if self._operation == "check":
                self._discard_check()
            self._offer_pocket_repair()
            if self._pending is not None and self._dialog is None:
                self.open_dialog()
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
            if self._dialog is not None and self._cloning is not None:
                self._dialog.reject()
                return
            request, self._pending = self._pending, None
            self._cancel.set()
            self.changed.emit()
            if request is not None:
                request.cancel()

    def _configure_model(self, backend: str, model_name: str | None) -> None:
        self._configured_sources[backend] = model_name
        self._configured_backend = backend
        self._saved_states.pop(backend, None)
        if self.backend == backend:
            self._snapshot = None
            self._checked = self._ready = False
            self._issue = ""
            self._discard_check()

    def download_backend(self, backend: str, model_name: str | None = None) -> None:
        backend = setup_choice(backend, model_name)
        if self._operation in {"download", "remove"} or self._pending is not None:
            self.open_dialog()
            return
        self._notice = ""
        if backend not in MANAGED_MODELS:
            self._configure_model(backend, model_name)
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
        if backend not in MANAGED_MODELS:
            self._configure_model(backend, model_name)
        self.select_backend(backend, check=False)
        if self.backend != backend:
            return
        self._operation = "remove"
        self.runner.start(self._model_files().remove)
        self.changed.emit()

    def shutdown(self) -> None:
        self._closing = True
        if self._pending is not None:
            self._pending.release()
            self._pending = None
        self._timer.stop()
        self._hub.shutdown()
        if self._catalog_dialog is not None:
            self._catalog_dialog.close()
        self._cancel.set()
        self.runner.cancel()
        if self._dialog is not None:
            self._dialog.reject()

    def _cloning_started(self) -> None:
        self._operation = "download"
        self.changed.emit()
        self.hub_account_changed.emit()

    def _cloning_settled(self, result: CloningResult) -> None:
        dialog, request = self._dialog, self._pending
        if dialog is None or self.sender() is not dialog.panel.cloning_session:
            return
        self._operation = None
        if self._closing:
            self._dialog = None
            return
        if not dialog.isVisible():
            self._dialog_closed()
            self.hub_account_changed.emit()
            return
        self._ready = result.ready
        if result.ready:
            self.models_changed.emit()
        self.hub_account_changed.emit()
        self.changed.emit()
        # Observers may have closed this owner and opened another variant.
        if request is not None and self._pending is request and self._dialog is dialog:
            if result.ready:
                self._complete_pending()
            elif result.cancelled and request.backend in POCKET_CLONING_MODELS:
                self.open_dialog(backend=request.backend)
                if self._pending is request:
                    self.action()
        if result.ready:
            self.pocket_cloning_installed.emit(result.choice)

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
        repair = operation == "download" and bool(self._repair_reason)
        pending_repair = (
            operation == "download"
            and self.backend in POCKET_MODELS
            and self._pocket_repair_required
            and self._pocket_repair_required != self._repair_reason
        )
        if pending_repair:
            self._offer_pocket_repair()
        elif isinstance(result, SnapshotSize) and not cancelled:
            self._snapshot = result
            if repair:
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
            if self.backend in CONFIGURED_MODELS:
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
                    if repair
                    else "Download stopped. Saved files can be reused."
                )
            elif pending_repair and isinstance(result, SnapshotSize):
                self._issue = ""
            elif repair:
                self._issue = "Runtime repair failed. Retry when ready."
            elif isinstance(error, TimeoutError):
                self._issue = "Download stalled. Check your connection and try again."
            else:
                self._issue = "Model preparation failed. Try again."
            if error is not None and not self._cancel.is_set():
                self._issue += f" {type(error).__name__}: {error}"
        request = self._pending
        self.changed.emit()
        if operation == "download":
            self.models_changed.emit()
        if self._pending is not request:
            return
        if operation == "check" and self._download_requested:
            self._download_requested = False
            if not self._ready:
                self.action()
            return
        if (
            request is not None
            and self._ready
            and (operation != "download" or not self._cancel.is_set())
            and (operation == "download" or not request.requires_choice)
        ):
            self._complete_pending()
        elif request is not None and not request.requires_choice:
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
                if cpp_installation.moss_cpp_requested(
                    self._configured_sources.get(self.backend)
                )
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
            runtime_issue = model_readiness.moss_runtime_issue(
                self._configured_sources.get(self.backend)
            )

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

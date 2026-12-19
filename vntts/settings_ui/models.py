"""Speech model choices shared by the Speech and Models settings pages."""

from PySide6.QtCore import QObject, QSignalBlocker, Signal
from PySide6.QtWidgets import QLineEdit

from vntts.model_download_ui import ModelSetup
from vntts.pregeneration.jobs.voices import resolve_pregeneration_settings
from vntts.release_backends import speech_model_profile, speech_model_selection
from vntts.settings import AppSettings, AppSettingsChanges
from vntts.speech.backends.coqui.models import DEFAULT_XTTS
from vntts.speech.backends.moss.profiles import default_moss_tts_model
from vntts.speech.ui.catalog import ModelCatalogPanel
from vntts.speech.ui.model_picker import InstalledModelPicker


class _ModelChoice:
    """Keep the configured choice when its files disappear from the picker."""

    def __init__(self, choice: str, model: str | None) -> None:
        self.choice = choice
        self.picker = InstalledModelPicker()
        self.model = QLineEdit(model or "")
        self._ready: dict[str, tuple[str, str | None]] = {}

    def selection(self) -> tuple[str, str | None]:
        return speech_model_selection(self.choice, self.model.text().strip() or None)

    def select(self, choice: str, model: str | None) -> None:
        self.choice = choice
        # Notify the editor only once both the picker and model field agree.
        with QSignalBlocker(self.model):
            self.model.setText(model or "")

    def installed_model(self, choice: str) -> str | None:
        return speech_model_selection(choice, self._ready[choice][1])[1]

    def refresh(
        self, setup: ModelSetup, scope: AppSettings, *, fresh: bool = False
    ) -> None:
        backend, model = self.selection()
        self._ready = setup.ready_model_entries(
            scope.updated(speech_backend=backend, tts_model=model)
        )
        self.picker.set_models(
            {key: label for key, (label, _) in self._ready.items()},
            None if fresh else self.choice,
            select_only=fresh,
        )


class SpeechModels(QObject):
    changed = Signal()

    def __init__(
        self, settings: AppSettings, setup: ModelSetup, parent: QObject
    ) -> None:
        super().__init__(parent)
        self._original = settings
        self._setup = setup
        self._live_selected = settings.live_model_selected
        self.live = _ModelChoice(settings.live_model_choice, settings.tts_model)
        self.offline = _ModelChoice(
            settings.offline_model_choice, settings.offline_tts_model
        )
        self.refresh()
        for role in (self.live, self.offline):
            role.picker.opening.connect(self.refresh)
            role.model.textChanged.connect(self.changed)
        self.live.picker.currentIndexChanged.connect(self._pick_live)
        self.offline.picker.currentIndexChanged.connect(self._pick_offline)
        setup.models_changed.connect(self.refresh)

    def refresh(self) -> None:
        self.live.refresh(self._setup, self._original, fresh=not self._live_selected)
        self.offline.refresh(
            self._setup, resolve_pregeneration_settings(self._original)
        )
        if not self._live_selected and self.live.picker.currentData():
            self._pick_live()
            return
        self._set_live_default()
        self.changed.emit()

    def _set_live_default(self) -> None:
        backend = self.live.picker.currentData()
        model = self.live.model.text().strip()
        if backend == "moss-tts" and model in {"", DEFAULT_XTTS}:
            self.live.select(backend, default_moss_tts_model)
        elif backend == "coqui-xtts" and model in {"", default_moss_tts_model}:
            self.live.select(backend, DEFAULT_XTTS)

    def _pick_live(self) -> None:
        if choice := self.live.picker.currentData():
            self.live.select(choice, self.live.installed_model(choice))
            self._live_selected = True
        self.changed.emit()

    def _pick_offline(self) -> None:
        from vntts.speech.catalog import configurable_model

        if choice := self.offline.picker.currentData():
            model = self.offline.installed_model(choice)
            # An empty preparation field follows the engine's default model.
            if model == configurable_model(choice, None):
                model = None
            self.offline.select(choice, model)
        self.changed.emit()

    def select_catalog_model(self, role: str, choice: str, model: str | None) -> None:
        if role == ModelCatalogPanel.LIVE:
            self.live.select(choice, model)
            self._live_selected = True
        else:
            self.offline.select(choice, model)
        self.refresh()

    def sync_catalog(self, panel: ModelCatalogPanel) -> None:
        for role, field in ((panel.LIVE, self.live), (panel.STORY, self.offline)):
            panel.set_selection(
                role, field.picker.currentData(), field.model.text().strip()
            )

    def changes(self, profile: str) -> AppSettingsChanges:
        live, model = self.live.selection()
        offline, offline_model = self.offline.selection()
        return AppSettingsChanges(
            speech_backend=live,
            live_model_selected=self._live_selected,
            tts_model=model,
            tts_profile=speech_model_profile(live, profile),
            offline_speech_backend=offline,
            offline_tts_model=offline_model,
            offline_tts_profile=speech_model_profile(
                offline,
                self._original.offline_tts_profile
                if offline == self._original.offline_speech_backend
                else "stable",
            ),
        )

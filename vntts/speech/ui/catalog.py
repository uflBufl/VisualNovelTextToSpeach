"""Browse, install and assign speech models in Settings and reading setup."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import psutil
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QResizeEvent
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vntts.release_backends import speech_model_choice, speech_model_selection
from vntts.settings import AppSettings
from vntts.speech.ui.model_card import ModelCard, catalog_title

if TYPE_CHECKING:
    from vntts.model_download_ui import ModelCatalogState, ModelSetup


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
        from vntts.speech.catalog import (
            configurable_model,
            speech_catalog_entries,
            speech_model_details,
            speech_model_throughput,
        )

        self.setup = setup
        self._live_only = live_only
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
        layout.setSpacing(10)
        self._bar = QHBoxLayout()
        self._bar.setSpacing(8)
        layout.addLayout(self._bar)
        account = QHBoxLayout()
        account.setSpacing(10)
        self.hub_status = QLabel()
        self.hub_status.setTextFormat(Qt.TextFormat.PlainText)
        self.hub_status.setAccessibleName("Hugging Face account")
        self.hub_button = QPushButton("Sign in…")
        self.hub_button.setAutoDefault(False)
        self.hub_button.clicked.connect(self._hub_account_action)
        account.addWidget(self.hub_status)
        account.addWidget(self.hub_button)
        account.addStretch()
        self._bar.addLayout(account, 1)
        setup.hub_account_changed.connect(self._hub_account_changed)

        sort = QHBoxLayout()
        sort.setSpacing(10)
        self.sort_choice = QComboBox()
        self.sort_choice.setAccessibleName("Sort speech models")
        sort_label = QLabel("Sort by")
        sort_label.setBuddy(self.sort_choice)
        sort.addWidget(sort_label)
        sort.addWidget(self.sort_choice)
        self._bar.addLayout(sort)

        self._list = QVBoxLayout()
        self._list.setSpacing(9)
        layout.addLayout(self._list)
        self.without_recording = QCheckBox("No recording needed")
        self.without_recording.setAccessibleName(
            "Only show downloads that work without a voice recording"
        )
        self.without_recording.setToolTip(
            "Show models with built-in voices or automatic voice generation."
        )
        self._group_headings = {}
        for name in ("Installed", "Available to download"):
            heading = QWidget(self)
            band = QHBoxLayout(heading)
            band.setContentsMargins(0, 5, 0, 2)
            band.addWidget(catalog_title(name))
            band.addStretch()
            if name == "Available to download":
                band.addWidget(self.without_recording)
            self._group_headings[name] = heading
            self._list.addWidget(heading)

        self.cards: dict[CatalogKey, ModelCard] = {}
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
        self._widths: tuple[int, int, int] | None = None
        self.xtts_terms = QCheckBox("Accept non-commercial CPML terms", self)
        self.xtts_terms.setChecked(bool(settings and settings.xtts_terms_accepted))
        self.xtts_terms.setHidden("coqui-xtts" not in entries)
        self.xtts_terms.toggled.connect(self.refresh)
        try:
            system_ram_gib = psutil.virtual_memory().total / 1024**3
        except OSError, psutil.Error:
            system_ram_gib = 0
        hardware = set()
        for row_key, (backend, label, model_name) in self._row_models.items():
            details = speech_model_details(backend, model_name)
            timing = speech_model_throughput(backend, model_name)
            if timing:
                hardware.add(timing.hardware)
            card = ModelCard(backend, label, details, timing, system_ram_gib)
            self.cards[row_key] = card
            self._list.addWidget(card)
            if self._roles and (
                isinstance(row_key, str) or configurable_model(backend, model_name)
            ):
                self._role_controls[row_key] = self._assignment_controls(row_key)
                card.add_option(self._role_controls[row_key])
            if row_key == "coqui-xtts":
                card.add_option(self.xtts_terms)
            self._connect_actions(row_key, card)

        # A platform without benchmarks has no meaningful speed order. Keep
        # partially measured columns stable even when filtering the catalog.
        if hardware:
            self.sort_choice.addItem("Fastest first", ("time", False))
            self.sort_choice.addItem("Slowest first", ("time", True))
        else:
            self.sort_choice.addItem("Model name", ("name", False))
            for card in self.cards.values():
                card.speed.hide()
        if any(card.sort_values["memory"] is not None for card in self.cards.values()):
            self.sort_choice.addItem("Lowest memory first", ("memory", False))
            self.sort_choice.addItem("Highest memory first", ("memory", True))
        else:
            for card in self.cards.values():
                card.memory.hide()
        sort_label.setVisible(self.sort_choice.count() > 1)
        self.sort_choice.setVisible(self.sort_choice.count() > 1)
        if len(hardware) == 1:
            provenance = QLabel(
                f"Generation time measured on {hardware.pop()}", wordWrap=True
            )
            provenance.setToolTip(
                "Time to synthesize one minute of audio with the model and voices already loaded."
            )
            layout.addWidget(provenance)
        self.message = QLabel(wordWrap=True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        layout.addStretch()
        self._busy: bool | None = None
        self.sort_choice.currentIndexChanged.connect(self._order_cards)
        self.without_recording.toggled.connect(self._order_cards)
        setup.changed.connect(self._activity_changed)
        setup.models_changed.connect(self.refresh)
        setup.pocket_cloning_installed.connect(self.refresh)
        self.refresh()

    def _connect_actions(self, key: CatalogKey, card: ModelCard) -> None:
        backend, _label, model = self._row_models[key]
        menu = QMenu(card.manage)
        menu.setToolTipsVisible(True)
        card.manage.setMenu(menu)
        if backend == "pocket-tts":
            choice = speech_model_choice(backend, model)
            include = QCheckBox("Include cloning (Hugging Face sign-in)")
            card.add_option(include)
            card.download.clicked.connect(lambda: self._download_pocket(choice))
            clone = menu.addAction("Add voice cloning…")
            clone.setToolTip(
                "Use your own voice recording. Requires Hugging Face sign-in."
            )
            clone.triggered.connect(
                lambda: self.setup.open_pocket_cloning(self, self.refresh, model)
            )
            self._pocket_options[choice] = include, clone
        else:
            card.download.clicked.connect(
                lambda: self.setup.download_backend(backend, model)
            )
        menu.addAction(card.remove)
        card.remove.triggered.connect(lambda: self._remove_model(key))

    def _refresh_hub_account(self, catalog: ModelCatalogState) -> None:
        state = catalog.account
        captions = {
            "anonymous": "Hugging Face",
            "signed-in": "Hugging Face (signed in)",
            "external": "Hugging Face (external credentials)",
            "disabled": "Hugging Face (sign-in disabled by configuration)",
        }
        self.hub_status.setText(captions[state])
        self.hub_button.setText("Sign out" if state == "signed-in" else "Sign in…")
        self.hub_button.setVisible(state in {"anonymous", "signed-in"})
        self.hub_button.setEnabled(catalog.can_change_account)
        description = {
            "anonymous": "Optional sign-in raises request limits for model downloads.",
            "signed-in": "Remove this application's saved Hugging Face login.",
            "external": "Hugging Face credentials are managed outside this application.",
            "disabled": "Hugging Face sign-in is disabled by environment or endpoint configuration.",
        }[state]
        self.hub_status.setToolTip(description)
        self.hub_status.setAccessibleDescription(description)
        self.hub_button.setToolTip(description)
        self.hub_button.setAccessibleDescription(description)

    def _hub_account_changed(self) -> None:
        if self.setup.catalog_busy != self._busy:
            self.refresh()
        else:
            self._refresh_hub_account(self.setup.catalog_state())

    def _hub_account_action(self) -> None:
        try:
            self.setup.change_hub_account(self)
        except OSError:
            self.hub_status.setText(
                "Unable to remove the saved Hugging Face login. Try again."
            )

    def _assignment_controls(self, row_key: CatalogKey) -> QWidget:
        from vntts.speech.catalog import configurable_model

        backend, label, model = self._row_models[row_key]
        choice = speech_model_choice(backend, model)
        custom = configurable_model(backend, model)
        # A local copy can share a picker key with the bundled variant.
        source = (
            model
            if speech_model_selection(choice, model) != speech_model_selection(choice)
            else None
        )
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
                    name, choice, source
                )
            )
            buttons.addWidget(button)
        buttons.addStretch()
        return controls

    def set_selection(self, role: str, choice: str | None, model: str) -> None:
        from vntts.speech.catalog import configurable_model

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

    def _order_cards(self) -> None:
        metric, descending = self.sort_choice.currentData()
        only_presets = self.without_recording.isChecked()

        def sort_value(key: CatalogKey) -> tuple[bool, float, str]:
            value = self.cards[key].sort_values.get(metric)
            rank = value or 0
            return (
                value is None,
                -rank if descending else rank,
                self._row_models[key][1].casefold(),
            )

        self._ordered_keys = []
        position = 0
        for name, installed in (("Installed", True), ("Available to download", False)):
            keys = [
                key
                for key, card in self.cards.items()
                if (key in self._installed) == installed
                and (installed or not only_presets or card.without_recording)
            ]
            keys.sort(key=sort_value)
            self._ordered_keys.extend(keys)
            heading = self._group_headings[name]
            heading.setVisible(bool(keys))
            if keys:
                for widget in (heading, *(self.cards[key] for key in keys)):
                    if self._list.indexOf(widget) != position:
                        self._list.removeWidget(widget)
                        self._list.insertWidget(position, widget)
                    position += 1
        for key, card in self.cards.items():
            card.setVisible(key in self._ordered_keys)

    def _arrange_cards(self, width: int) -> None:
        if not self.cards:
            return

        # Measure the actual captions. Copyable, wrapping QLabels have an
        # ignored horizontal size policy and cannot size these columns.
        def metric_width(columns: Iterable[QWidget]) -> int:
            return max(
                (
                    label.fontMetrics().horizontalAdvance(label.text()) + 6
                    for column in columns
                    if not column.isHidden()
                    for label in column.findChildren(QLabel)
                ),
                default=0,
            )

        cards = self.cards.values()
        widths = (
            metric_width(card.speed for card in cards),
            metric_width(card.memory for card in cards),
            max(
                button.sizeHint().width()
                for card in cards
                for button in (card.download, card.manage)
            )
            + 6,
        )
        compact = (
            width < sum(widths) + max(card.wide_identity_width() for card in cards) + 8
        )
        if self._compact == compact and self._widths == widths:
            return
        self._compact = compact
        self._widths = widths
        self._bar.setDirection(
            QBoxLayout.Direction.TopToBottom
            if compact
            else QBoxLayout.Direction.LeftToRight
        )
        self.hub_status.setWordWrap(compact)
        for heading in self._group_headings.values():
            band = heading.layout()
            assert isinstance(band, QBoxLayout)
            band.setDirection(
                QBoxLayout.Direction.TopToBottom
                if compact
                else QBoxLayout.Direction.LeftToRight
            )
        for card in self.cards.values():
            card.arrange(compact, widths)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._arrange_cards(event.size().width())

    def _download_pocket(self, key: str) -> None:
        include, _ = self._pocket_options[key]
        model = self._row_models[key][2]
        if include.isChecked() and not include.isHidden():
            self.setup.open_pocket_cloning(self, self.refresh, model)
        else:
            self.setup.download_backend("pocket-tts", model)

    def _remove_model(self, key: CatalogKey) -> None:
        backend, label, model = self._row_models[key]
        cloning = backend == "pocket-tts" and self.setup.pocket_cloning_ready(model)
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

    def _activity_changed(self) -> None:
        if self.setup.catalog_busy != self._busy:
            self.refresh()

    def refresh(self) -> None:
        state = self.setup.catalog_state()
        busy = self._busy = state.busy
        self._refresh_hub_account(state)
        previous = self._installed
        self._installed = set()
        for row_key, card in self.cards.items():
            backend, _label, model_name = self._row_models[row_key]
            ready = self.setup.is_ready_for_use(backend, model_name=model_name)
            if ready:
                self._installed.add(row_key)
            if controls := self._role_controls.get(row_key):
                controls.setVisible(ready)
                controls.setEnabled(not busy)
            removable = self.setup.is_removable(backend, model_name)
            cloning_enabled = False
            can_add_cloning = False
            if backend == "pocket-tts":
                choice = speech_model_choice(backend, model_name)
                include, clone = self._pocket_options[choice]
                cloning_ready = self.setup.pocket_cloning_ready(model_name)
                cloning_enabled = ready and cloning_ready
                include.setVisible(not ready and not cloning_ready)
                include.setEnabled(not busy)
                can_add_cloning = ready and not cloning_ready
                clone.setVisible(can_add_cloning)
                clone.setEnabled(not busy)
            card.status.setText("Voice cloning enabled" if cloning_enabled else "")
            card.status.setVisible(cloning_enabled)
            card.download.setVisible(not ready)
            accepted = backend != "coqui-xtts" or self.xtts_terms.isChecked()
            card.download.setEnabled(not busy and accepted)
            card.download.setToolTip(
                "" if accepted else "Accept the CPML terms before downloading XTTS."
            )
            card.manage.setVisible(removable or can_add_cloning)
            card.manage.setEnabled(not busy)
            card.remove.setVisible(removable)
            card.remove.setEnabled(not busy)
        available = self.cards.keys() - self._installed
        can_filter = len({self.cards[key].without_recording for key in available}) > 1
        self.without_recording.setVisible(can_filter)
        if not can_filter:
            self.without_recording.setChecked(False)
        self._order_cards()
        self.message.setText(state.issue)
        self.message.setVisible(bool(state.issue))
        if self.isVisible() and self._roles:
            for key in self._ordered_keys:
                if key in self._installed - previous and key in self._role_controls:
                    self.model_installed.emit(self._role_controls[key])
                    break


class ModelCatalogDialog(QDialog):
    """Standalone library when the application has no Settings host."""

    def __init__(self, setup: ModelSetup) -> None:
        super().__init__()
        self.setWindowTitle("Models")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(ModelCatalogPanel(setup, self))
        layout.addWidget(scroll, 1)
        available = self.screen().availableGeometry()
        self.resize(min(800, available.width()), min(640, available.height()))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.close)
        layout.addWidget(close)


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

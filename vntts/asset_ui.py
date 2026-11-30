from collections.abc import Callable
from pathlib import Path
from typing import Protocol, TypeAlias

from PySide6.QtCore import QEvent, QObject, Qt, QThreadPool
from PySide6.QtGui import QCloseEvent, QPalette
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.document_identity import file_sha256
from vntts.settings import AppSettings
from vntts.ui_text import make_text_copyable
from vntts.voice_library import supported_audio_extensions
from vntts.voice_packs import VoicePackManager, VoiceReplacementRequired
from vntts.voices import normalize_character_name

ManifestIdentity: TypeAlias = tuple[str, str]
ManifestValidationResult: TypeAlias = tuple[str, str, str]
VoiceImportOperation: TypeAlias = Callable[..., Path]


class _VoiceManager(Protocol):
    def import_pack(self, source_manifest: str) -> Path: ...

    def import_voice(
        self,
        character: str,
        reference_files: tuple[str, ...],
        *,
        aliases: tuple[str, ...],
        expected_manifest_sha256: str | None = None,
    ) -> Path: ...

    def validate(self, manifest_path: Path) -> Path: ...


def build_voice_replacement_prompt(
    character: str, parent: QWidget | None = None
) -> QMessageBox:
    dialog = QMessageBox(parent)
    dialog.setWindowTitle("Replace existing voice?")
    dialog.setIcon(QMessageBox.Icon.Warning)
    dialog.setTextFormat(Qt.TextFormat.PlainText)
    dialog.setText(f"Replace the voice for {character}?")
    dialog.setInformativeText(
        "This replaces all recordings and other names stored for this character "
        "in your custom library. The change is saved immediately."
    )
    dialog.setStandardButtons(
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
    )
    dialog.button(QMessageBox.StandardButton.Yes).setText("Replace voice")
    set_action_icon(dialog.button(QMessageBox.StandardButton.Yes), "refresh-cw")
    set_action_icon(dialog.button(QMessageBox.StandardButton.Cancel), "x")
    dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
    dialog.setEscapeButton(QMessageBox.StandardButton.Cancel)
    return dialog


class VoiceImportDialog(QDialog):
    def _create_import_form(self) -> tuple[QFormLayout, QHBoxLayout, QLabel]:
        form = QFormLayout()
        form.addRow("Character (required)", self.character)
        form.addRow("Other names (optional)", self.aliases)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        picker_row = QHBoxLayout()
        picker_row.addWidget(QLabel("Recordings (required)"))
        picker_row.addStretch()
        picker_row.addWidget(self.choose_button)
        self.validation_error = QLabel()
        self.validation_error.setWordWrap(True)
        self.validation_error.setAccessibleName("Voice input problem")
        self.validation_error.hide()
        import_help = QLabel(
            "Adds recordings to your custom library immediately. Cancel in the "
            "library window won't undo the import."
        )
        import_help.setWordWrap(True)
        return form, picker_row, import_help

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add character voice")
        self.character = QLineEdit()
        self.aliases = QLineEdit()
        self.aliases.setPlaceholderText("Comma-separated names")
        self.references: list[str] = []
        self.reference_files = QPlainTextEdit(
            "No files selected", readOnly=True, tabChangesFocus=True
        )
        self.reference_files.setFixedHeight(
            self.reference_files.fontMetrics().lineSpacing() * 3 + 12
        )
        self.reference_files.installEventFilter(self)
        self.reference_files.setAccessibleName("Selected audio references")
        self.choose_button = QPushButton("Choose audio files...")
        set_action_icon(self.choose_button, "folder-open")
        self.choose_button.clicked.connect(self.choose_references)

        form, picker_row, import_help = self._create_import_form()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.add_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.add_button.setText("Add voice")
        set_action_icon(self.add_button, "check")
        set_action_icon(buttons.button(QDialogButtonBox.StandardButton.Cancel), "x")
        self.add_button.setEnabled(False)
        self.character.textChanged.connect(self._update_add_button)
        self.aliases.textChanged.connect(self._update_add_button)
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addLayout(form)
        layout.addLayout(picker_row)
        layout.addWidget(self.reference_files)
        layout.addWidget(self.validation_error)
        layout.addWidget(import_help)
        layout.addWidget(buttons)
        self.setTabOrder(self.aliases, self.choose_button)
        self.setTabOrder(self.choose_button, self.reference_files)
        self.setTabOrder(self.reference_files, self.add_button)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.reference_files and event.type() == QEvent.Type.FontChange:
            self.reference_files.setFixedHeight(
                self.reference_files.fontMetrics().lineSpacing() * 3 + 12
            )
        return super().eventFilter(watched, event)

    def choose_references(self) -> None:
        files, _selected_filter = QFileDialog.getOpenFileNames(
            self,
            "Choose local voice references",
            str(Path(self.references[0]).parent) if self.references else "",
            "Audio files (*.wav *.ogg *.flac *.mp3);;All files (*)",
        )
        if files:
            self.set_references(files)

    def set_references(self, files: list[str]) -> None:
        self.references = list(files)
        self.reference_files.setPlainText(
            "\n".join(files) if files else "No files selected"
        )
        self._update_add_button()

    def _input_problem(self) -> tuple[str, QWidget] | None:
        name, references, aliases = self.values()
        if not normalize_character_name(name):
            return (
                "Enter a character name containing a letter or number.",
                self.character,
            )
        if any(not normalize_character_name(alias) for alias in aliases):
            return "Each other name must contain a letter or number.", self.aliases
        if not references:
            return "Choose at least one recording.", self.choose_button
        if any(
            Path(path).suffix.casefold() not in supported_audio_extensions
            for path in references
        ):
            return (
                "Choose WAV, FLAC, OGG or MP3 recordings. Convert other formats to WAV.",
                self.choose_button,
            )
        return None

    def _update_add_button(self) -> None:
        problem = self._input_problem()
        self.add_button.setEnabled(problem is None)
        show_problem = problem is not None and (
            (problem[1] is self.character and bool(self.character.text().strip()))
            or problem[1] is self.aliases
            or (problem[1] is self.choose_button and bool(self.references))
        )
        self.validation_error.setText(problem[0] if show_problem and problem else "")
        self.validation_error.setVisible(show_problem)

    def validate_and_accept(self) -> None:
        problem = self._input_problem()
        if problem is not None:
            self.validation_error.setText(problem[0])
            self.validation_error.show()
            problem[1].setFocus()
            return
        self.accept()

    def values(self) -> tuple[str, list[str], list[str]]:
        aliases = [
            alias.strip() for alias in self.aliases.text().split(",") if alias.strip()
        ]
        return self.character.text().strip(), self.references, aliases


class AssetManagerDialog(QDialog):
    def __init__(
        self,
        settings: AppSettings,
        *,
        voice_manager: _VoiceManager | None = None,
        thread_pool: QThreadPool | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings_value: AppSettings = settings
        self.voice_manager: _VoiceManager = voice_manager or VoicePackManager()
        self.voice_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.voice_runner.finished.connect(self._voice_import_finished)
        self.manifest_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.manifest_runner.finished.connect(self._manifest_validation_finished)
        self.operation_running = False
        self._close_pending = False
        self._voice_import_message: str | None = None
        self._voice_import_from_audio = False
        self._voice_import_draft: tuple[str, list[str], list[str]] | None = None
        self._validated_manifest_identity: ManifestIdentity | None = None
        self._accept_after_manifest_validation = False
        self.setWindowTitle("Voice libraries")
        self.setMinimumSize(680, 300)
        self.voice_page = self._create_voices_tab()
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        for button in (
            self.import_pack_button,
            self.add_voice_button,
            self.validate_manifest_button,
            self.buttons.button(QDialogButtonBox.StandardButton.Save),
        ):
            palette = button.palette()
            palette.setColor(
                QPalette.ColorGroup.Disabled,
                QPalette.ColorRole.ButtonText,
                palette.color(QPalette.ColorRole.Mid),
            )
            button.setPalette(palette)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText(
            "Save selection"
        )
        set_action_icon(
            self.buttons.button(QDialogButtonBox.StandardButton.Save), "check"
        )
        set_action_icon(
            self.buttons.button(QDialogButtonBox.StandardButton.Cancel), "x"
        )
        self.buttons.accepted.connect(self.accept_settings)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(self.voice_page)
        layout.addWidget(self.buttons)
        make_text_copyable(self)

    def _status_field(self, name: str, text: str) -> QPlainTextEdit:
        status = QPlainTextEdit(text, readOnly=True, tabChangesFocus=True)
        status.setAccessibleName(name)
        status.setFrameShape(QFrame.Shape.NoFrame)
        status.viewport().setAutoFillBackground(False)
        status.setFixedHeight(status.fontMetrics().lineSpacing() * 3 + 12)
        status.installEventFilter(self)
        return status

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            isinstance(watched, QPlainTextEdit)
            and event.type() == QEvent.Type.FontChange
        ):
            watched.setFixedHeight(watched.fontMetrics().lineSpacing() * 3 + 12)
        return super().eventFilter(watched, event)

    @staticmethod
    def _scrollable_tab(body: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        return scroll

    def _layout_voice_controls(self, tab: QWidget) -> None:
        manifest_selector = QHBoxLayout()
        manifest_selector.addWidget(self.voice_manifest, 1)
        manifest_selector.addWidget(self.browse_manifest_button)
        validation = QHBoxLayout()
        validation.addWidget(self.voice_status, 1)
        validation.addWidget(
            self.validate_manifest_button, 0, Qt.AlignmentFlag.AlignTop
        )
        actions = QHBoxLayout()
        actions.addWidget(self.import_pack_button)
        actions.addWidget(self.add_voice_button)
        actions.addStretch()
        layout = QVBoxLayout(tab)
        manifest_label = QLabel("Selected voice library")
        manifest_label.setBuddy(self.voice_manifest)
        layout.addWidget(manifest_label)
        layout.addLayout(manifest_selector)
        layout.addLayout(validation)
        layout.addWidget(self.voice_progress)
        layout.addLayout(actions)
        import_help = QLabel(
            "Imports copy files into the app immediately, even if you cancel. "
            "Save selection applies the selected library."
        )
        import_help.setWordWrap(True)
        layout.addWidget(import_help)
        layout.addStretch()

    def _create_voices_tab(self) -> QWidget:
        tab = QWidget()
        self.voice_manifest = QLineEdit(self.settings_value.voice_manifest or "")
        self.voice_manifest.setAccessibleName("Selected voice library")
        self.voice_manifest.setAccessibleDescription(
            "Manifest JSON file mapping character names to voice references; Save selection applies this library"
        )
        self.voice_status = self._status_field(
            "Voice library and import status",
            "Files not checked. Verify files to confirm this library."
            if self.voice_manifest.text().strip()
            else "No voice library selected. Save selection will disable live voice assignments.",
        )
        self.voice_progress = QProgressBar()
        self.voice_progress.setRange(0, 100)
        self.voice_progress.setValue(0)
        self.voice_progress.hide()
        self.import_pack_button = QPushButton("Import library...")
        set_action_icon(self.import_pack_button, "folder-open")
        self.add_voice_button = QPushButton("Add voice from audio...")
        set_action_icon(self.add_voice_button, "audio-lines")
        self.browse_manifest_button = QPushButton("Choose existing...")
        set_action_icon(self.browse_manifest_button, "folder-open")
        self.validate_manifest_button = QPushButton("Verify files")
        set_action_icon(self.validate_manifest_button, "circle-check")
        self.browse_manifest_button.setAccessibleName("Browse for a voice library")
        self.browse_manifest_button.setAccessibleDescription(
            "Choose an existing voice manifest JSON file"
        )
        self.validate_manifest_button.setAccessibleName("Verify selected voice library")
        self.validate_manifest_button.setAccessibleDescription(
            "Checksum-validate the selected manifest and all referenced voice files"
        )
        self.import_pack_button.clicked.connect(self.import_voice_pack)
        self.add_voice_button.clicked.connect(self.add_character_voice)
        self.browse_manifest_button.clicked.connect(self.browse_voice_manifest)
        self.validate_manifest_button.clicked.connect(self.validate_voice_manifest)
        self.voice_manifest.textChanged.connect(self._voice_manifest_edited)
        self._layout_voice_controls(tab)
        self.validate_manifest_button.setEnabled(
            bool(self.voice_manifest.text().strip())
        )
        self.setTabOrder(self.voice_manifest, self.browse_manifest_button)
        self.setTabOrder(self.browse_manifest_button, self.validate_manifest_button)
        self.setTabOrder(self.validate_manifest_button, self.voice_status)
        self.setTabOrder(self.voice_status, self.import_pack_button)
        self.setTabOrder(self.import_pack_button, self.add_voice_button)
        return self._scrollable_tab(tab)

    def _voice_manifest_edited(self) -> None:
        manifest = self.voice_manifest.text().strip()
        self.manifest_runner.cancel()
        self._validated_manifest_identity = None
        self._accept_after_manifest_validation = False
        self._set_manifest_validation_pending(False)
        self.voice_progress.setValue(0)
        if manifest:
            self.voice_status.setPlainText(
                "Library selection changed. Verify files, or Save selection to check and apply it."
            )
        else:
            self.voice_status.setPlainText(
                "No voice library selected. Save selection will disable live voice assignments."
            )

    def browse_voice_manifest(self) -> None:
        current = self.voice_manifest.text().strip()
        start = ""
        if current:
            candidate = Path(current).expanduser()
            start = str(candidate if candidate.is_dir() else candidate.parent)
        source, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose voice library",
            start,
            "JSON files (*.json);;All files (*)",
        )
        if not source:
            return
        self.voice_manifest.setText(source)
        self.validate_voice_manifest()

    def validate_voice_manifest(self) -> bool:
        if self.operation_running:
            return False
        manifest = self.voice_manifest.text().strip()
        if not manifest:
            self.voice_status.setPlainText(
                "No voice library selected. Save selection will disable live voice assignments."
            )
            return True
        self._set_manifest_validation_pending(True)
        self.voice_status.setPlainText(
            "Checksum-validating the selected manifest and voice files..."
        )
        self.manifest_runner.start(self._validate_manifest_snapshot, manifest)
        return False

    def _validate_manifest_snapshot(self, manifest: str) -> ManifestValidationResult:
        path = Path(manifest).expanduser().resolve()
        before = file_sha256(path, error_type=OSError)
        validated = self.voice_manager.validate(path)
        after = file_sha256(path, error_type=OSError)
        if after != before:
            raise ValueError("Voice manifest changed while validation was running")
        return str(path), after, str(validated)

    def _manifest_validation_finished(
        self, result: ManifestValidationResult | None, error: Exception | None
    ) -> None:
        self._set_manifest_validation_pending(False)
        selected = self.voice_manifest.text().strip()
        if error is not None:
            self._validated_manifest_identity = None
            self._accept_after_manifest_validation = False
            self.voice_status.setPlainText(
                f"Voice library is invalid: {error}. Check its audio paths or "
                "choose another library, then Verify files."
            )
            self.voice_manifest.setFocus()
            self.voice_manifest.selectAll()
            self.voice_progress.setValue(0)
            return
        assert result is not None
        path, digest, _validated = result
        try:
            selected_path = str(Path(selected).expanduser().resolve())
            selected_digest = file_sha256(selected_path, error_type=OSError)
        except OSError:
            self._voice_manifest_edited()
            self.voice_status.setPlainText(
                "Voice library is unavailable. Restore it or choose another "
                "library, then Verify files."
            )
            return
        if selected_path != path or selected_digest != digest:
            if selected_path == path:
                self._voice_manifest_edited()
                self.voice_status.setPlainText(
                    "Voice library changed after validation. Verify files again "
                    "before saving."
                )
            return
        self._validated_manifest_identity = (path, digest)
        self.voice_progress.setValue(100)
        self.voice_status.setPlainText(
            "Voice library passed checksum validation. Save selection to apply it."
        )
        if self._accept_after_manifest_validation:
            self._accept_after_manifest_validation = False
            self._accept_validated_settings()

    def _set_manifest_validation_pending(self, pending: bool) -> None:
        pending = bool(pending)
        idle = not pending and not self.operation_running
        self.voice_progress.setRange(0, 0 if pending else 100)
        self.voice_progress.setVisible(pending)
        self.validate_manifest_button.setText(
            "Validating..." if pending else "Verify files"
        )
        self.validate_manifest_button.setEnabled(
            idle and bool(self.voice_manifest.text().strip())
        )
        self.import_pack_button.setEnabled(idle)
        self.add_voice_button.setEnabled(idle)
        if hasattr(self, "buttons"):
            save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
            save.setEnabled(idle)

    def set_operation_running(self, running: bool) -> None:
        self.operation_running = running
        self.voice_manifest.setEnabled(not running)
        self.browse_manifest_button.setEnabled(not running)
        self.buttons.setEnabled(not running)
        self._set_manifest_validation_pending(self.manifest_runner.active)

    def import_voice_pack(self) -> None:
        source, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Import local voice manifest",
            "",
            "JSON files (*.json);;All files (*)",
        )
        if not source:
            return
        self._start_voice_import(
            self.voice_manager.import_pack,
            source,
            message="Voice pack imported",
        )

    def add_character_voice(self) -> None:
        dialog = VoiceImportDialog(self)
        if self._voice_import_draft is not None:
            character, references, aliases = self._voice_import_draft
            dialog.character.setText(character)
            dialog.aliases.setText(", ".join(aliases))
            dialog.set_references(references)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        character, references, aliases = dialog.values()
        self._voice_import_draft = character, references, aliases
        self._start_drafted_voice_import()

    def _start_drafted_voice_import(
        self, expected_manifest_sha256: str | None = None
    ) -> None:
        assert self._voice_import_draft is not None
        character, references, aliases = self._voice_import_draft
        self._start_voice_import(
            self.voice_manager.import_voice,
            character,
            tuple(references),
            aliases=tuple(aliases),
            expected_manifest_sha256=expected_manifest_sha256,
            message=f"Imported {len(references)} recording(s) for {character}",
            from_audio=True,
        )

    def _start_voice_import(
        self,
        operation: VoiceImportOperation,
        *arguments: object,
        message: str,
        from_audio: bool = False,
        **keyword_arguments: object,
    ) -> None:
        if self.operation_running:
            return
        self._voice_import_message = message
        self._voice_import_from_audio = from_audio
        self.set_operation_running(True)
        self.voice_progress.setRange(0, 0)
        self.voice_progress.show()
        self.voice_status.setPlainText("Importing voice files...")
        self.voice_runner.start(operation, *arguments, **keyword_arguments)

    def _voice_import_finished(self, manifest: object, error: Exception | None) -> None:
        message = self._voice_import_message
        from_audio = self._voice_import_from_audio
        self._voice_import_message = None
        self._voice_import_from_audio = False
        self.set_operation_running(False)
        self.voice_progress.setRange(0, 100)
        self.voice_progress.hide()
        if isinstance(error, VoiceReplacementRequired) and from_audio:
            self.voice_progress.setValue(0)
            if not self._close_pending:
                prompt = build_voice_replacement_prompt(error.character, self)
                if prompt.exec() == QMessageBox.StandardButton.Yes:
                    self._start_drafted_voice_import(error.manifest_sha256)
                    return
            self.voice_status.setPlainText(
                "Existing voice kept. Choose Add voice from audio to revise and retry."
            )
        elif error is not None:
            self.voice_progress.setValue(0)
            self.voice_status.setPlainText(
                f"Voice import failed: {error}. "
                + (
                    "Choose Add voice from audio to revise and retry."
                    if from_audio
                    else "Choose the source again to retry."
                )
            )
        else:
            self.voice_imported(str(manifest), message or "Voice import complete")
            if from_audio:
                self._voice_import_draft = None
            self.voice_progress.setValue(100)
        if self._close_pending:
            self._close_pending = False
            self.close()

    def voice_imported(self, manifest: str, message: str) -> None:
        self.voice_manifest.setText(manifest)
        self.voice_status.setPlainText(message)
        self.settings_value = self.settings_value.updated(voice_manifest=manifest)

    def accept_settings(self) -> None:
        if self.operation_running:
            return
        manifest = self.voice_manifest.text().strip() or None
        if manifest is None:
            self._accept_validated_settings()
            return
        try:
            identity = (
                str(Path(manifest).expanduser().resolve()),
                file_sha256(manifest, error_type=OSError),
            )
        except OSError:
            identity = None
        if identity is None or identity != self._validated_manifest_identity:
            self._accept_after_manifest_validation = True
            if not self.manifest_runner.active:
                self.validate_voice_manifest()
            return
        self._accept_validated_settings()

    def _accept_validated_settings(self) -> None:
        manifest = self.voice_manifest.text().strip() or None
        self.settings_value = self.settings_value.updated(voice_manifest=manifest)
        self.accept()

    def settings(self) -> AppSettings:
        return self.settings_value

    def reject(self) -> None:
        if self.manifest_runner.active:
            self.manifest_runner.cancel()
            self._accept_after_manifest_validation = False
        if self.operation_running:
            self._close_pending = True
            self.voice_status.setPlainText("Finishing the voice import before closing.")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.manifest_runner.active:
            self.manifest_runner.cancel()
            self._accept_after_manifest_validation = False
        if self.operation_running:
            self._close_pending = True
            self.voice_status.setPlainText("Finishing the voice import before closing.")
            event.ignore()
            return
        super().closeEvent(event)

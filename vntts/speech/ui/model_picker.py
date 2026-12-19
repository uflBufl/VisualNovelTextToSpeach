"""Installed speech model selection shared by Reading, Stories and Settings."""

from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QWidget,
)


class InstalledModelPicker(QComboBox):
    opening = Signal()
    models_refreshed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPlaceholderText("Choose a model")
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)

    def showPopup(self) -> None:
        self.opening.emit()
        if self.count():
            super().showPopup()

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.rect.setSize(size)
        field = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        metrics = self.fontMetrics()
        texts = [
            self.placeholderText(),
            *(self.itemText(i) for i in range(self.count())),
        ]
        text_width = max(map(metrics.horizontalAdvance, texts))
        size.setWidth(size.width() + max(0, text_width + 4 - field.width()))
        return size

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def set_models(
        self, ready: dict[str, str], selected: str | None, *, select_only: bool = False
    ) -> None:
        if selected is None and select_only and len(ready) == 1:
            selected = next(iter(ready))
        with QSignalBlocker(self):
            self.clear()
            for backend, label in ready.items():
                self.addItem(label, backend)
            self.setCurrentIndex(self.findData(selected))
        self.updateGeometry()
        self.models_refreshed.emit()


class ModelPickerRow(QWidget):
    def __init__(
        self,
        picker: InstalledModelPicker,
        button: QPushButton,
        *,
        parent: QWidget | None = None,
        compact: bool = False,
    ) -> None:
        super().__init__(parent)
        self._compact = compact
        self.picker = picker
        self.button = button
        # macOS controls paint beyond the optical rectangle used by form layouts.
        for control in (picker, button):
            control.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        self.empty = QLabel(
            "Required to read dialogue aloud."
            if compact
            else "No speech models installed"
        )
        self.empty.setWordWrap(compact)
        field = QHBoxLayout()
        field.setContentsMargins(0, 0, 0, 0)
        if compact:
            field.setSpacing(8)
            for control in (picker, button):
                control.setSizePolicy(
                    QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
                )
            field.addWidget(button)
            self.empty.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
            )
        else:
            field.addWidget(picker)
        field.addWidget(self.empty, 1 if compact else 0)
        if compact:
            field.addStretch()
        form = self._form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        if compact:
            form.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )
            form.setWidget(0, QFormLayout.ItemRole.LabelRole, picker)
            form.setLayout(0, QFormLayout.ItemRole.FieldRole, field)
        else:
            form.setLayout(0, QFormLayout.ItemRole.LabelRole, field)
            form.setWidget(0, QFormLayout.ItemRole.FieldRole, button)
        picker.models_refreshed.connect(self._refresh)
        self._refresh()

    def _refresh(self) -> None:
        installed = bool(self.picker.count())
        if self._compact:
            self._form.setHorizontalSpacing(8 if installed else 0)
        self.empty.setVisible(not installed)
        self.picker.setVisible(installed)
        self.button.setText("Manage models…" if installed else "Add model…")
        self.setFocusProxy(self.picker if installed else self.button)

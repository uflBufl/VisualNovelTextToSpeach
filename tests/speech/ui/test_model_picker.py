"""Installed model picker layout and selection behavior."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
)

from tests.qt_task_fixtures import flush_deferred_deletes  # noqa: E402
from vntts.speech.ui.model_picker import (  # noqa: E402
    InstalledModelPicker,
    ModelPickerRow,
)


class ModelPickerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)

    def test_compact_picker_keeps_the_hint_after_the_action_and_wraps_models(self):
        picker, button = InstalledModelPicker(), QPushButton()
        row = ModelPickerRow(picker, button, compact=True)
        self.addCleanup(row.close)
        self.addCleanup(row.deleteLater)
        row.resize(650, 140)
        row.show()
        self.application.processEvents()
        self.assertGreater(row.empty.geometry().left(), button.geometry().right())
        self.assertTrue(row.empty.wordWrap())
        self.assertFalse(picker.isVisibleTo(row))

        font = row.font()
        font.setPointSize(21)
        row.setFont(font)
        picker.set_models({"custom": "MOSS-TTS Local v1.5"}, "custom")
        row.resize(picker.sizeHint().width() + button.sizeHint().width() + 40, 140)
        self.application.processEvents()
        self.assertGreater(button.geometry().left(), picker.geometry().right())
        self.assertFalse(row.empty.isVisibleTo(row))
        row.resize(picker.sizeHint().width() + 10, 140)
        self.application.processEvents()
        self.assertGreater(button.geometry().top(), picker.geometry().bottom())
        self.assertLess(button.geometry().right(), row.width())

    def test_picker_keeps_the_whole_model_name_and_wraps_the_action(self):
        picker, button = InstalledModelPicker(), QPushButton()
        row = ModelPickerRow(picker, button)
        self.addCleanup(row.close)
        self.addCleanup(row.deleteLater)
        font = row.font()
        font.setPointSize(21)
        row.setFont(font)
        picker.set_models(
            {"custom": "MOSS-TTS Local v1.5", "other": "Pocket TTS"}, None
        )
        row.resize(picker.sizeHint().width() + button.sizeHint().width() + 40, 120)
        row.show()
        self.application.processEvents()
        self.assertGreater(button.geometry().left(), picker.geometry().right())
        option = QStyleOptionComboBox()
        picker.initStyleOption(option)
        field = picker.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            picker,
        )
        for text in (picker.placeholderText(), picker.itemText(0)):
            self.assertGreaterEqual(
                field.width(), picker.fontMetrics().horizontalAdvance(text)
            )
        row.resize(picker.sizeHint().width() + 10, 120)
        self.application.processEvents()
        self.assertGreater(button.geometry().top(), picker.geometry().bottom())
        self.assertLess(button.geometry().right(), row.width())

    def test_refresh_selects_by_id_without_emitting_index_changes(self):
        picker = InstalledModelPicker()
        self.addCleanup(picker.deleteLater)
        changes = []
        refreshes = []
        picker.currentIndexChanged.connect(changes.append)
        picker.models_refreshed.connect(lambda: refreshes.append(picker.currentData()))

        picker.set_models({"first": "First", "second": "Second"}, "second")
        self.assertEqual(picker.currentData(), "second")
        picker.set_models({"second": "Second", "first": "First"}, "second")
        self.assertEqual(picker.currentIndex(), 0)
        self.assertEqual(picker.currentData(), "second")
        picker.set_models({"first": "First"}, "missing", select_only=True)
        self.assertEqual(picker.currentIndex(), -1)
        self.assertIsNone(picker.currentData())
        picker.set_models({"first": "First"}, None, select_only=True)
        self.assertEqual(picker.currentData(), "first")
        self.assertEqual(changes, [])
        self.assertEqual(refreshes, ["second", "second", None, "first"])

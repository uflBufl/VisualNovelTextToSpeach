import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from vntts.app import SettingsDialog, TrayApplication  # noqa: E402
from vntts.ocr import DialogRegion, save_dialog_region  # noqa: E402
from vntts.profiles import GameProfileStore  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402


class SettingsCaptureAreasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(
            patch.dict(
                os.environ,
                {"VNTTS_DIALOG_REGION_FILE": str(self.root / "region.json")},
            )
        )

    def dialog(self, **kwargs):
        dialog = SettingsDialog(
            AppSettings(screenshot_directory=str(self.root)),
            **kwargs,
        )
        self.addCleanup(self.delete_dialog, dialog)
        return dialog

    @staticmethod
    def delete_dialog(dialog):
        dialog.reject()
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)

    def test_capture_areas_are_adjacent_and_window_selector_tracks_source(self):
        dialog = self.dialog()
        dialog.show()
        self.application.processEvents()
        form = dialog.capture_form
        labels = [
            item.widget().text()
            for row in range(form.rowCount())
            if (item := form.itemAt(row, form.ItemRole.LabelRole)) is not None
        ]
        self.assertEqual(labels[labels.index("Dialogue area") + 1], "Story area")
        self.assertFalse(dialog.game_window.isVisibleTo(dialog))
        self.assertFalse(dialog.refresh_windows_button.isVisibleTo(dialog))
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
        self.assertTrue(dialog.game_window.isVisibleTo(dialog))
        self.assertTrue(dialog.refresh_windows_button.isVisibleTo(dialog))
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("screen"))
        self.assertFalse(dialog.game_window.isVisibleTo(dialog))

    def test_ocr_language_is_visible_and_validated_without_advanced_settings(self):
        dialog = self.dialog()
        dialog.show()
        self.assertTrue(dialog.ocr_language.isVisibleTo(dialog))
        dialog.ocr_language.clear()
        self.assertIn("OCR language", dialog.validation_summary.toPlainText())
        dialog.validate_and_accept()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.ocr_language.setText("jpn")
        self.assertNotIn("OCR language", dialog.validation_summary.toPlainText())
        self.assertEqual(dialog.settings().ocr_language, "jpn")

    def test_area_summaries_describe_saved_selection_and_changed_source(self):
        dialog = self.dialog(
            dialogue_region=DialogRegion(0, 0.7, 1, 0.3),
            story_region=DialogRegion(0, 0, 1, 1),
        )
        self.assertIn("top 70%", dialog.dialogue_area_summary.text())
        self.assertIn("height 100%", dialog.story_area_summary.text())
        self.assertEqual(dialog.dialogue_area_button.text(), "Adjust dialogue area...")
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
        self.assertEqual(dialog.dialogue_area_button.text(), "Set dialogue area...")
        self.assertIn("Not set", dialog.dialogue_area_summary.text())
        self.assertIn("Not set", dialog.story_area_summary.text())
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("screen"))
        self.assertIn("top 70%", dialog.dialogue_area_summary.text())

    def test_story_reading_toggle_gates_its_picker_and_keeps_saved_area(self):
        dialogue = DialogRegion(0, 0.7, 1, 0.3)
        story = DialogRegion(0, 0, 1, 1)
        dialog = self.dialog(dialogue_region=dialogue, story_region=story)
        dialog.show()
        toggle = dialog.discover_text_layouts
        form = dialog.capture_form
        layout = next(
            form.itemAt(row, form.ItemRole.FieldRole).layout()
            for row in range(form.rowCount())
            if (label := form.itemAt(row, form.ItemRole.LabelRole))
            and label.widget().text() == "Story area"
        )
        self.assertIs(layout.itemAt(0).widget(), toggle)
        self.assertIs(layout.itemAt(1).widget(), dialog.story_area_button)
        toggle.click()
        self.assertFalse(dialog.story_area_button.isEnabled())
        self.assertFalse(dialog.story_area_summary.isVisibleTo(dialog))
        self.assertTrue(dialog.dialogue_area_button.isEnabled())
        self.assertFalse(dialog.settings().discover_text_layouts)
        self.assertEqual(dialog.capture_areas(), (dialogue, story))
        toggle.click()
        self.assertTrue(dialog.story_area_button.isEnabled())
        self.assertTrue(dialog.story_area_summary.isVisibleTo(dialog))
        self.assertEqual(dialog.story_area_button.text(), "Adjust story area...")

    def test_area_summaries_follow_remembered_draft_target(self):
        remembered = Mock(
            side_effect=lambda mode, title: (
                (DialogRegion(0.2, 0.3, 0.4, 0.5), None)
                if (mode, title) == ("window", "Other game")
                else (None, None)
            )
        )
        dialog = self.dialog(
            dialogue_region=DialogRegion(0, 0.7, 1, 0.3),
            remembered_capture_areas=remembered,
        )
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
        dialog.game_window.setCurrentText("Other game")
        remembered.assert_called_with("window", "Other game")
        self.assertIn("left 20%", dialog.dialogue_area_summary.text())
        self.assertEqual(dialog.dialogue_area_button.text(), "Adjust dialogue area...")
        self.assertIn("Not set", dialog.story_area_summary.text())
        self.assertEqual(dialog.story_area_button.text(), "Set story area...")
        dialog.game_window.setCurrentText("Unknown game")
        self.assertIn("Not set", dialog.dialogue_area_summary.text())
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("screen"))
        self.assertIn("top 70%", dialog.dialogue_area_summary.text())

    def test_area_selection_preserves_unsaved_settings_until_explicit_save(self):
        from vntts.configuration_apply import AreaSelection

        dialog = self.dialog()
        dialog.voice_manifest.setText(str(self.root / "missing-voices.json"))
        dialog.story_area_button.click()
        self.assertIn("dialogue area first", dialog.validation_summary.toPlainText())
        dialog.dialogue_area_button.click()
        self.assertEqual(dialog.result(), AreaSelection.DIALOGUE)
        dialogue = DialogRegion(0, 0.7, 1, 0.3)
        dialog.select_draft_region(AreaSelection.DIALOGUE, dialogue)
        dialog.story_area_button.click()
        self.assertEqual(dialog.result(), AreaSelection.STORY)
        self.assertEqual(dialog.edited_capture_areas(), (dialogue, None))
        story = DialogRegion(0, 0, 1, 1)
        dialog.select_draft_region(AreaSelection.STORY, story)
        self.assertEqual(dialog.edited_capture_areas(), (dialogue, story))
        self.assertTrue(dialog.discover_text_layouts.isChecked())
        dialog.validate_and_accept()
        self.assertIn("Voice manifest", dialog.validation_summary.toPlainText())
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.voice_manifest.clear()
        dialog.validate_and_accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertFalse((self.root / "region.json").exists())

    def test_settings_summary_does_not_invent_a_saved_default_region(self):
        owner = Mock()
        owner.settings = AppSettings()
        owner._settings_path = self.root / "settings.json"
        owner._capture_setup_pending = False
        owner.profile_store = GameProfileStore(self.root / "profiles.json")
        owner.controller._story_region.return_value = None
        with patch("vntts.app.SettingsDialog") as factory:
            TrayApplication._create_settings_dialog(owner)
        self.assertIsNone(factory.call_args.kwargs["dialogue_region"])
        region = DialogRegion(0.1, 0.7, 0.8, 0.2)
        save_dialog_region(region, self.root / "region.json")
        owner.settings = owner.settings.updated(onboarding_completed=True)
        with patch("vntts.app.SettingsDialog") as factory:
            TrayApplication._create_settings_dialog(owner)
        self.assertEqual(factory.call_args.kwargs["dialogue_region"], region)
        owner.settings = owner.settings.updated(
            capture_mode="window",
            game_window_title="Other game",
            onboarding_completed=False,
        )
        with patch("vntts.app.SettingsDialog") as factory:
            TrayApplication._create_settings_dialog(owner)
        self.assertIsNone(factory.call_args.kwargs["dialogue_region"])

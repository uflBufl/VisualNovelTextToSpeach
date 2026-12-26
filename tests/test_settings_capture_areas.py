import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from vntts.app import TrayApplication  # noqa: E402
from vntts.configuration_apply import EDIT_READING_AREAS  # noqa: E402
from vntts.ocr.regions import DialogRegion, save_dialog_region  # noqa: E402
from vntts.profiles import GameProfileStore  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.settings_ui.dialog import SettingsDialog  # noqa: E402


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

    def test_area_summary_and_window_selector_track_capture_source(self):
        dialog = self.dialog()
        dialog.show()
        self.application.processEvents()
        summary = dialog.area_summary
        self.assertGreaterEqual(dialog.capture_form.getWidgetPosition(summary)[0], 0)
        self.assertEqual(summary.status.text(), "No reading areas selected")
        self.assertFalse(summary.diagram.isVisibleTo(dialog))
        self.assertTrue(summary.edit_button.isVisibleTo(dialog))
        self.assertEqual(summary.edit_button.text(), "Set reading areas…")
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
        dialog.ocr_language.clearEditText()
        self.assertIn("OCR language", dialog.validation_summary.toPlainText())
        dialog.validate_and_accept()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.ocr_language.set_code("jpn")
        self.assertNotIn("OCR language", dialog.validation_summary.toPlainText())
        self.assertEqual(dialog.settings().ocr_language, "jpn")

    def test_scrolling_page_mode_requires_enabled_scene_area(self):
        dialogue = DialogRegion(0, 0.7, 1, 0.3)
        scene = DialogRegion(0, 0, 1, 1)
        dialog = self.dialog(dialogue_region=dialogue)
        dialog.show()
        self.assertTrue(dialog.read_screen_pages.isVisibleTo(dialog))
        self.assertFalse(dialog.read_screen_pages.isChecked())
        dialog.read_screen_pages.setChecked(True)

        message = "Select the scene area"
        self.assertIn(message, dialog.validation_summary.toPlainText())
        self.assertIn(message, dialog.area_summary.hint.text())
        dialog.validate_and_accept()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertIs(dialog.focusWidget(), dialog.area_summary.edit_button)
        dialog.select_draft_areas(ReadingAreas(dialogue, scene, False))
        self.assertIn(message, dialog.validation_summary.toPlainText())
        dialog.select_draft_areas(
            ReadingAreas(dialogue, DialogRegion(0, 0, 1, 0.5), True)
        )
        self.assertIn(
            "include the dialogue box", dialog.validation_summary.toPlainText()
        )
        dialog.select_draft_areas(ReadingAreas(dialogue, scene, True))
        self.assertNotIn(message, dialog.validation_summary.toPlainText())
        self.assertEqual(dialog.area_summary.status.text(), "Scrolling page")
        dialog.live_sequence_mode.setCurrentIndex(
            dialog.live_sequence_mode.findData("audio-manual")
        )
        dialog.validate_and_accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertTrue(dialog.settings().read_screen_pages)

    def test_summary_retains_scene_bounds_when_scene_reading_is_disabled(self):
        dialogue = DialogRegion(0, 0.7, 1, 0.3)
        scene = DialogRegion(0, 0, 1, 1)
        dialog = self.dialog(dialogue_region=dialogue, story_region=scene)
        dialog.show()
        summary = dialog.area_summary
        self.assertEqual(summary.status.text(), "Dialogue and scene text")
        self.assertEqual(summary.edit_button.text(), "Edit reading areas…")
        self.assertEqual(
            summary.edit_button.accessibleDescription(), summary.status.text()
        )
        self.assertTrue(summary.diagram.isVisibleTo(dialog))
        self.assertEqual(summary.diagram.areas, ReadingAreas(dialogue, scene, True))

        dialog.select_draft_areas(ReadingAreas(dialogue, scene, False))
        self.assertEqual(summary.status.text(), "Dialogue only")
        self.assertIn("saved for later", summary.hint.text())
        self.assertFalse(summary.diagram.areas.enabled)
        self.assertFalse(dialog.scene_enabled())
        self.assertFalse(dialog.settings().discover_text_layouts)
        self.assertEqual(dialog.capture_areas(), (dialogue, scene))
        self.assertTrue(summary.edit_button.isEnabled())

        dialog.select_draft_areas(ReadingAreas(dialogue, scene, True))
        self.assertTrue(dialog.settings().discover_text_layouts)
        self.assertEqual(summary.diagram.areas, ReadingAreas(dialogue, scene, True))

    def test_remembered_areas_and_drafts_follow_the_selected_target(self):
        original = DialogRegion(0, 0.7, 1, 0.3)
        remembered = DialogRegion(0.2, 0.3, 0.4, 0.5)
        dialog = self.dialog(
            dialogue_region=original,
            remembered_capture_areas=lambda mode, title: (
                (remembered, None)
                if (mode, title) == ("window", "Other game")
                else (None, None)
            ),
        )
        summary = dialog.area_summary
        self.assertEqual(summary.diagram.areas.dialogue, original)
        screen = ReadingAreas(DialogRegion(0, 0.6, 1, 0.4), None, False)
        dialog.select_draft_areas(screen)
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
        dialog.game_window.setCurrentText("Other game")
        self.assertEqual(summary.diagram.areas.dialogue, remembered)
        self.assertEqual(summary.status.text(), "Dialogue only")
        game = ReadingAreas(
            DialogRegion(0.1, 0.6, 0.8, 0.2), DialogRegion(0, 0, 1, 1), True
        )
        dialog.select_draft_areas(game)
        dialog.game_window.setCurrentText("Unknown game")
        self.assertIsNone(summary.diagram.areas)
        self.assertEqual(dialog.capture_areas(), (None, None))
        self.assertEqual(summary.edit_button.text(), "Set reading areas…")
        dialog.game_window.setCurrentText("OTHER GAME")
        self.assertEqual(summary.diagram.areas, game)
        self.assertTrue(dialog.settings().discover_text_layouts)
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("screen"))
        self.assertEqual(summary.diagram.areas, screen)
        self.assertFalse(dialog.settings().discover_text_layouts)
        self.assertEqual(
            dialog.area_edits,
            {
                ("screen", None): screen,
                ("window", "other game"): game,
            },
        )

    def test_area_selection_preserves_unsaved_settings_until_explicit_save(self):
        dialog = self.dialog()
        dialog.voice_manifest.setText(str(self.root / "missing-voices.json"))
        dialog.area_summary.edit_button.click()
        self.assertEqual(dialog.result(), EDIT_READING_AREAS)
        dialogue = DialogRegion(0, 0.7, 1, 0.3)
        scene = DialogRegion(0, 0, 1, 1)
        dialog.select_draft_areas(ReadingAreas(dialogue, scene, True))
        self.assertEqual(dialog.capture_areas(), (dialogue, scene))
        self.assertTrue(dialog.scene_enabled())
        dialog.validate_and_accept()
        self.assertIn("Voice manifest", dialog.validation_summary.toPlainText())
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.voice_manifest.clear()
        dialog.validate_and_accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertFalse((self.root / "region.json").exists())

    def test_reopening_before_runtime_apply_uses_both_areas_of_saved_profile(self):
        owner = Mock()
        owner._settings_path = self.root / "settings.json"
        owner.profile_store = GameProfileStore(self.root / "profiles.json")
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        scene = DialogRegion(0, 0.4, 1, 0.6)
        settings = AppSettings(capture_mode="window", game_window_title="New game")
        profile = owner.profile_store.create(
            "New", settings, region=dialogue, story_region=scene
        )
        owner.settings = settings.updated(active_profile_id=profile.id)
        owner.controller.capture.story_region.return_value = DialogRegion(0, 0, 1, 1)
        with patch("vntts.app.SettingsDialog") as factory:
            TrayApplication._create_settings_dialog(owner)
        self.assertEqual(factory.call_args.kwargs["dialogue_region"], dialogue)
        self.assertEqual(factory.call_args.kwargs["story_region"], scene)

    def test_settings_summary_does_not_invent_a_saved_default_region(self):
        owner = Mock()
        owner.settings = AppSettings()
        owner._settings_path = self.root / "settings.json"
        owner._capture_setup_pending = False
        owner.profile_store = GameProfileStore(self.root / "profiles.json")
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

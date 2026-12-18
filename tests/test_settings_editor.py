import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from tests.story_fixtures import write_synthetic_game_pack  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.settings_ui.dialog import SettingsDialog  # noqa: E402


class SettingsModelSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.installed = {"pocket-tts"}
        self.ready = self.enterContext(
            patch(
                "vntts.model_download_ui.ModelSetup.is_ready_for_use",
                side_effect=lambda backend, **kwargs: backend in self.installed,
            )
        )

    def open_settings(self, **choices):
        dialog = SettingsDialog(AppSettings(**choices))
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        return dialog

    def test_only_a_fresh_live_choice_follows_the_sole_installed_model(self):
        self.installed.add("coqui-xtts")
        dialog = self.open_settings(
            live_model_selected=False,
            offline_speech_backend="pocket-tts",
            xtts_terms_accepted=True,
        )
        self.assertIsNone(dialog.speech_backend.currentData())
        self.assertFalse(dialog.settings().live_model_selected)

        self.installed.remove("pocket-tts")
        dialog.speech_backend.opening.emit()
        self.assertEqual(dialog.speech_backend.currentData(), "coqui-xtts")
        self.assertTrue(dialog.settings().live_model_selected)
        self.assertIsNone(dialog.offline_speech_backend.currentData())
        self.assertEqual(dialog.settings().offline_speech_backend, "pocket-tts")

        self.installed.clear()
        self.installed.add("pocket-tts")
        dialog.model_setup.models_changed.emit()
        self.assertIsNone(dialog.speech_backend.currentData())
        self.assertEqual(dialog.settings().speech_backend, "coqui-xtts")
        self.assertEqual(dialog.offline_speech_backend.currentData(), "pocket-tts")

    def test_picker_keeps_the_custom_model_that_passed_readiness(self):
        self.ready.side_effect = lambda backend, model_name=None: (
            backend == "pocket-tts" or model_name == "story-xtts"
        )
        dialog = self.open_settings(
            speech_backend="pocket-tts",
            offline_speech_backend="coqui-xtts",
            offline_tts_model="story-xtts",
            offline_tts_profile="natural",
            xtts_terms_accepted=True,
        )
        picker = dialog.speech_backend
        picker.setCurrentIndex(picker.findData("coqui-xtts"))
        self.assertEqual(dialog.settings().tts_model, "story-xtts")
        dialog.model_setup.models_changed.emit()
        self.assertEqual(picker.currentData(), "coqui-xtts")
        self.assertEqual(dialog.settings().offline_tts_profile, "natural")
        dialog.select_section("Models")
        catalog = dialog.model_catalog
        for role in (catalog.LIVE, catalog.STORY):
            self.assertTrue(
                catalog._choices[role, "coqui-xtts", "story-xtts"].isChecked()
            )

    def test_refresh_matches_each_role_by_trimmed_model_name(self):
        installed = {"live-xtts", "story-xtts"}
        self.ready.side_effect = lambda backend, model_name=None: (
            model_name in installed
        )
        dialog = self.open_settings(
            speech_backend="coqui-xtts",
            tts_model="live-xtts",
            offline_speech_backend="coqui-xtts",
            offline_tts_model="story-xtts",
            xtts_terms_accepted=True,
        )
        dialog.tts_model.setText("  live-xtts  ")
        dialog.select_section("Models")
        catalog = dialog.model_catalog
        live = catalog._choices[catalog.LIVE, "coqui-xtts", "live-xtts"]
        story = catalog._choices[catalog.STORY, "coqui-xtts", "story-xtts"]
        installed.remove("story-xtts")
        dialog.model_setup.models_changed.emit()
        self.assertTrue(live.isChecked())
        self.assertFalse(story.isChecked())
        self.assertIsNone(dialog.offline_speech_backend.currentData())
        self.assertEqual(dialog.settings().tts_model, "live-xtts")
        self.assertEqual(dialog.settings().offline_tts_model, "story-xtts")

        installed.add("story-xtts")
        dialog.model_setup.models_changed.emit()
        self.assertTrue(live.isChecked())
        self.assertTrue(story.isChecked())
        self.assertEqual(dialog.offline_speech_backend.currentData(), "coqui-xtts")

    def test_save_reveals_consent_for_missing_live_model_hidden_by_filter(self):
        dialog = self.open_settings(
            speech_backend="coqui-xtts",
            tts_model="custom-xtts",
            offline_speech_backend="pocket-tts",
        )
        self.assertIsNone(dialog.speech_backend.currentData())
        dialog.show()
        dialog.select_section("Models")
        panel = dialog.model_catalog
        panel.without_recording.setChecked(True)
        self.app.processEvents()
        self.assertFalse(panel.xtts_terms.isVisible())
        dialog.select_section("Speech")

        with patch.object(dialog.model_setup, "download_backend") as download:
            dialog.save_button.click()
            self.app.processEvents()
            self.assertIn("CPML", dialog.validation_summary.toPlainText())
            self.assertIs(dialog.focusWidget(), panel.xtts_terms)
            self.assertTrue(panel.xtts_terms.isVisible())
            panel.xtts_terms.click()
            dialog.save_button.click()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            download.assert_not_called()
        saved = dialog.settings()
        self.assertTrue(saved.xtts_terms_accepted)
        self.assertEqual(saved.speech_backend, "coqui-xtts")
        self.assertEqual(saved.tts_model, "custom-xtts")

    def test_removed_offline_model_requires_consent_until_replaced(self):
        self.installed.add("coqui-xtts")
        dialog = self.open_settings(
            speech_backend="pocket-tts",
            offline_speech_backend="coqui-xtts",
            xtts_terms_accepted=True,
        )
        picker = dialog.offline_speech_backend
        self.assertEqual(picker.currentData(), "coqui-xtts")
        self.installed.remove("coqui-xtts")
        dialog.model_setup.models_changed.emit()
        self.assertIsNone(picker.currentData())
        self.assertEqual(dialog.settings().offline_speech_backend, "coqui-xtts")
        dialog.model_catalog.xtts_terms.setChecked(False)
        dialog.validate_and_accept()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertIn("CPML", dialog.validation_summary.toPlainText())

        picker.setCurrentIndex(picker.findData("pocket-tts"))
        dialog.validate_and_accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.settings().offline_speech_backend, "pocket-tts")
        self.assertFalse(dialog.settings().xtts_terms_accepted)

    def test_unselected_live_placeholder_does_not_require_consent(self):
        self.installed.clear()
        dialog = self.open_settings(
            live_model_selected=False,
            speech_backend="coqui-xtts",
            offline_speech_backend="pocket-tts",
        )
        dialog.validate_and_accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertFalse(dialog.settings().live_model_selected)
        self.assertFalse(dialog.settings().xtts_terms_accepted)


class SettingsPackSaveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(
            patch("vntts.settings.get_local_data_directory", return_value=self.root)
        )
        self.pack, *_ = write_synthetic_game_pack(
            self.root / "exported", include_generated=False
        )
        self.dialog = SettingsDialog(
            AppSettings(
                screenshot_directory=str(self.root),
                game_pack=str(self.pack),
            )
        )
        self.addCleanup(self.dialog.deleteLater)
        self.pool = ManualThreadPool()
        self.dialog.pack_check.runner.thread_pool = self.pool

    def finish_check(self):
        self.assertTrue(self.dialog.pack_check.runner.active)
        self.pool.run_next()
        self.app.processEvents()

    def test_retry_rechecks_changed_pack_after_external_plan_error(self):
        dialog = self.dialog
        dialog.live_sequence_plan.setText(str(self.root / "missing.json"))
        dialog.live_sequence_mode.setCurrentIndex(
            dialog.live_sequence_mode.findData("shadow")
        )
        dialog.validate_and_accept()
        self.finish_check()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertIn("Live sequence plan", dialog.validation_summary.toPlainText())

        write_synthetic_game_pack(
            self.pack.parent, include_generated=False, include_sequence=True
        )
        dialog.validate_and_accept()
        dialog.retain_uncertain_frames.toggle()
        self.assertFalse(dialog.save_button.isEnabled())
        self.finish_check()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        saved = dialog.settings()
        self.assertEqual(
            saved.live_sequence_plan, str(self.pack.parent / "live-sequence.json")
        )
        self.assertEqual(saved.live_sequence_mode, "shadow")
        self.assertEqual(
            saved.retain_uncertain_frames, dialog.retain_uncertain_frames.isChecked()
        )

    def test_only_checks_managed_paths_surviving_pack_import(self):
        managed = self.root / "pregeneration" / "managed.json"
        managed.parent.mkdir()
        managed.touch()
        dialog = self.dialog
        dialog.generated_audio_manifest.setText(str(managed))
        dialog.live_sequence_plan.setText(str(managed))
        dialog.validate_and_accept()
        self.finish_check()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(
            [field for field, _ in dialog.validation_errors()],
            [dialog.live_sequence_plan],
        )
        self.assertIn("managed in Stories", dialog.validation_summary.toPlainText())

        dialog.live_sequence_plan.clear()
        dialog.validate_and_accept()
        self.finish_check()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertIsNone(dialog.settings().generated_audio_manifest)

    def test_equivalent_pack_path_keeps_external_plan(self):
        plan = self.root / "external.json"
        plan.touch()
        self.dialog.live_sequence_plan.setText(str(plan))
        self.dialog.game_pack.setText(
            str(self.pack.parent / ".." / self.pack.parent.name / self.pack.name)
        )
        self.dialog.validate_and_accept()
        self.finish_check()
        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(self.dialog.settings().live_sequence_plan, str(plan))

    def test_incomplete_home_directory_is_an_inline_error(self):
        self.dialog.game_pack.clear()
        for field in (self.dialog.voice_manifest, self.dialog.game_pack):
            field.setText("~unknown-vntts-user/selection.json")
            self.dialog.validate_and_accept()
            self.assertFalse(self.pool.tasks)
            self.assertIn(
                field, [widget for widget, _ in self.dialog.validation_errors()]
            )
            self.assertIn(
                "does not exist", self.dialog.validation_summary.toPlainText()
            )
            field.clear()

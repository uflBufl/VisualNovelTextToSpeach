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

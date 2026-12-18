"""Speech consumers use installed models and download only on explicit request."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Qt, Signal  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
)

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from tests.story_fixtures import write_story_index  # noqa: E402
from vntts.model_download_ui import ModelSetup  # noqa: E402
from vntts.model_picker_ui import InstalledModelPicker, ModelPickerRow  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.onboarding_ui import OnboardingWizard  # noqa: E402
from vntts.pregeneration.jobs.setup import (  # noqa: E402
    ContentDiscovery,
    PregenerationJobStore,
    inspect_story_index,
)
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.speech.ui.catalog import ReadingModelDialog  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402


class InstalledModels(QObject):
    changed = Signal()
    can_install_inline = True
    models_changed = Signal()
    pocket_cloning_installed = Signal()

    def __init__(self, models):
        super().__init__()
        self.models = models
        self.open_catalog = Mock()
        self.request_ready = Mock()

    def ready_models(self, settings=None):
        return self.models

    def is_ready_for_use(self, backend, **kwargs):
        return backend in self.models


class ReadyModelConsumersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)

    def test_inline_install_handles_failure_cancel_and_retry_without_losing_game(self):
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        setup.runner.thread_pool = pool = ManualThreadPool()
        self.enterContext(patch.object(setup, "ready_models", return_value={}))
        self.enterContext(patch.object(setup, "is_ready_for_use", return_value=False))
        download = self.enterContext(
            patch(
                "vntts.speech.model_operations.ModelFiles.download",
                side_effect=TimeoutError("Offline"),
            )
        )
        wizard = OnboardingWizard(
            AppSettings(
                capture_mode="window",
                game_window_title="Selected game",
                live_model_selected=False,
            ),
            model_setup=setup,
            reading_setup=True,
            auto_discover_windows=False,
        )
        self.addCleanup(wizard.deleteLater)
        self.addCleanup(wizard.reject)
        wizard.show()
        page = wizard.configuration_page
        panel = page.install_panel
        self.assertTrue(panel.install.isDefault())
        self.assertIn("Pocket TTS", panel.description.text())
        self.assertIn("CPU", panel.description.text())
        self.assertFalse(pool.tasks)
        panel.install.click()
        self.assertFalse(panel.other.isEnabled())
        self.assertFalse(panel.install.isDefault())
        QTest.keyClick(wizard, Qt.Key.Key_Return)
        self.assertFalse(setup._cancel.is_set())
        pool.run_next()
        self.application.processEvents()
        self.assertIn("Check your connection", panel.status.text())
        self.assertTrue(panel.install.isEnabled())
        self.assertTrue(panel.install.isDefault())
        panel.install.click()
        panel.install.click()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(download.call_args.args[0].is_set())
        self.assertIn("Download stopped", panel.status.text())
        self.assertFalse(wizard.next_button.isEnabled())
        self.assertFalse(wizard.draft_settings.live_model_selected)
        self.assertEqual(page.game_window.selected_text(), "Selected game")
        page.ocr_language.set_code("jpn")
        self.assertTrue(panel.isHidden())
        self.assertTrue(page.choose_model_button.isVisibleTo(wizard))
        page.ocr_language.set_code("eng")
        panel.install.click()
        wizard.reject()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(download.call_args.args[0].is_set())

    def test_manual_reading_model_keeps_the_game_and_story_draft(self):
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        installed = {
            "pocket-tts": "Pocket TTS",
            "english_18m_2026-10": "Pocket TTS 18M",
        }
        self.enterContext(patch.object(setup, "ready_models", return_value=installed))
        self.enterContext(patch.object(setup, "is_ready_for_use", return_value=True))
        settings = AppSettings(
            capture_mode="window",
            game_window_title="Old game",
            live_model_selected=False,
            offline_speech_backend="moss-tts",
            offline_tts_model="story.gguf",
        )
        wizard = OnboardingWizard(
            settings, model_setup=setup, reading_setup=True, auto_discover_windows=False
        )
        self.addCleanup(wizard.deleteLater)
        self.addCleanup(wizard.reject)
        wizard.show()
        page = wizard.configuration_page
        page.game_window.setCurrentText("New game")
        page.choose_model_button.click()
        catalog = wizard.findChild(ReadingModelDialog)
        self.assertTrue(catalog.isVisible())
        self.assertTrue(page.validation_summary.isHidden())
        self.assertIsNone(catalog.catalog._roles["Live reading"].checkedButton())
        catalog.catalog._choices["Live reading", "english_18m_2026-10", None].click()
        self.assertFalse(catalog.isVisible())
        self.assertEqual(page.game_window.selected_text(), "New game")
        self.assertTrue(page.validatePage())
        self.assertEqual(wizard.draft_settings.game_window_title, "New game")
        self.assertEqual(wizard.draft_settings.live_model_choice, "english_18m_2026-10")
        self.assertEqual(wizard.draft_settings.offline_tts_model, "story.gguf")

    def test_selected_window_cannot_skip_model_choice_before_calibration(self):
        setup = InstalledModels({})
        wizard = OnboardingWizard(
            AppSettings(
                capture_mode="window",
                game_window_title="Game",
                live_model_selected=False,
            ),
            reading_setup=True,
            start_live=True,
            model_setup=setup,
            auto_discover_windows=False,
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.configuration_page
        with patch.object(wizard.calibration_page, "calibrate") as capture:
            wizard.next_page()
            capture.assert_not_called()
            self.assertIs(wizard.stack.currentWidget(), page)
            self.assertTrue(page.choose_model_button.isVisibleTo(wizard))
            self.assertTrue(page.choose_model_button.isDefault())
            setup.models.update({"pocket-tts": "Pocket TTS", "qwen-tts": "Qwen3-TTS"})
            setup.models_changed.emit()
            self.assertFalse(wizard.next_button.isEnabled())
            self.assertTrue(page.speech_backend.isVisibleTo(wizard))
            wizard.select_live_model("pocket-tts")
            wizard.next_button.click()
            capture.assert_called_once_with()
        setup.models.clear()
        setup.models_changed.emit()
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.6, 0.8, 0.3),
                DialogRegion(0.05, 0.1, 0.9, 0.85),
                True,
            )
        )
        self.assertEqual(wizard.next_button.text(), "Next")
        wizard.next_button.click()
        self.assertTrue(page.choose_model_button.isVisibleTo(wizard))
        self.assertFalse(wizard.test_page.instructions.isVisibleTo(wizard))
        self.assertFalse(wizard.test_page.button.isEnabled())
        self.assertFalse(wizard.finish_button.isEnabled())
        setup.request_ready.assert_not_called()

    def test_prepared_reading_can_calibrate_without_a_live_model(self):
        wizard = OnboardingWizard(
            AppSettings(capture_mode="screen", live_model_selected=False),
            reading_setup=True,
            needs_live_speech=False,
            model_setup=InstalledModels({}),
        )
        self.addCleanup(wizard.deleteLater)
        self.assertFalse(
            wizard.configuration_page.choose_model_button.isVisibleTo(wizard)
        )
        with patch.object(wizard.calibration_page, "calibrate") as capture:
            wizard.next_page()
            capture.assert_called_once_with()

    def test_reading_shares_speech_controls_between_setup_and_test(self):
        setup = InstalledModels({"pocket-tts": "Pocket TTS"})
        wizard = OnboardingWizard(
            AppSettings(capture_mode="screen"),
            reading_setup=True,
            model_setup=setup,
        )
        self.addCleanup(wizard.deleteLater)
        wizard.show()
        self.application.processEvents()
        page = wizard.configuration_page
        controls = wizard.test_page.speech_controls
        self.assertTrue(page.speech_backend.isVisibleTo(wizard))
        self.assertTrue(page.speech_summary.isVisibleTo(wizard))
        self.assertNotIn("Narrator:", page.speech_summary.text())
        self.assertTrue(page.choose_narrator_button.isVisibleTo(wizard))
        self.assertFalse(wizard.back_button.isVisibleTo(wizard))
        self.assertEqual(page.speech_slot.indexOf(controls), 0)
        self.assertEqual(wizard.page_title.text(), "Set up reading")

        wizard.show_page(wizard.pages.index(wizard.test_page))
        self.application.processEvents()
        self.assertEqual(page.speech_slot.indexOf(controls), -1)
        self.assertEqual(wizard.test_page.speech_slot.indexOf(controls), 0)
        self.assertTrue(page.speech_backend.isVisibleTo(wizard))
        self.assertTrue(wizard.back_button.isVisibleTo(wizard))

        wizard.show_page(0)
        self.application.processEvents()
        self.assertEqual(page.speech_slot.indexOf(controls), 0)
        self.assertEqual(wizard.test_page.speech_slot.indexOf(controls), -1)
        setup.models.clear()
        setup.models_changed.emit()
        self.assertTrue(page.install_panel.isVisibleTo(wizard))
        self.assertFalse(page.speech_form.isRowVisible(page.narrator_row))
        self.assertFalse(page.model_picker_row.isVisibleTo(wizard))
        self.assertFalse(wizard.next_button.isEnabled())
        self.assertTrue(page.install_panel.install.isDefault())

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

    def test_opening_picker_rechecks_files_without_replacing_the_saved_model(self):
        setup = InstalledModels({"pocket-tts": "Pocket TTS", "qwen-tts": "Qwen3-TTS"})
        settings = AppSettings(speech_backend="qwen-tts", live_model_selected=True)
        wizard = OnboardingWizard(settings, reading_setup=True, model_setup=setup)
        self.addCleanup(wizard.deleteLater)
        picker = wizard.configuration_page.speech_backend
        self.assertEqual(picker.currentData(), "qwen-tts")
        del setup.models["qwen-tts"]
        picker.showPopup()
        picker.hidePopup()
        self.assertEqual(picker.findData("qwen-tts"), -1)
        self.assertIsNone(picker.currentData())
        self.assertEqual(wizard.draft_settings.speech_backend, "qwen-tts")
        setup.request_ready.assert_not_called()
        wizard.reject()

    def test_stories_retains_missing_offline_choice_without_selecting_ready_live_model(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            setup = InstalledModels({"pocket-tts": "Pocket TTS"})
            settings = AppSettings(
                speech_backend="pocket-tts",
                offline_speech_backend="qwen-tts",
                offline_tts_model="selected-model",
            )
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_library=VoiceLibrary(root / "voices"),
                thread_pool=ManualThreadPool(),
                model_setup=setup,
            )
            self.addCleanup(dialog.deleteLater)
            self.addCleanup(dialog.reject)
            changed = Mock()
            dialog.offlinePreferencesChanged.connect(changed)
            self.assertEqual(dialog.selection_panel.engine_choice.currentIndex(), -1)
            self.assertFalse(dialog._generation_engine_available())
            self.assertEqual(dialog.settings, settings)
            dialog.selection_panel.header.checkbox.click()
            self.assertIn(
                "A speech model is required", dialog.selection_panel.status.text()
            )
            self.assertEqual(
                dialog.selection_panel.models_button.text(), "Manage models…"
            )
            dialog.selection_panel.models_button.click()
            setup.open_catalog.assert_called_once_with()
            setup.request_ready.assert_not_called()
            setup.models["qwen-tts"] = "Qwen3-TTS"
            setup.models_changed.emit()
            self.assertEqual(
                dialog.selection_panel.engine_choice.currentData(), "qwen-tts"
            )
            self.assertFalse(dialog.selection_panel.engine_choice.isHidden())
            setup.models.pop("qwen-tts")
            dialog.selection_panel.engine_choice.showPopup()
            dialog.selection_panel.engine_choice.hidePopup()
            self.assertEqual(dialog.selection_panel.engine_choice.currentIndex(), -1)
            self.assertEqual(dialog.settings, settings)
            changed.assert_not_called()
            dialog._generation_input = Mock()
            dialog.voices.plan = Mock(
                synthesis_backend="qwen-tts", synthesis_model="selected-model"
            )
            dialog.voices.show = Mock()
            setup.open_catalog.reset_mock()
            dialog._start_generation()
            setup.open_catalog.assert_called_once_with()
            dialog.voices.show.assert_called_once_with(dialog.voices.plan)
            self.assertFalse(dialog.audio_run.runner.active)
            dialog.reject()

    def test_stories_only_prompts_for_cloning_after_a_reference_is_selected(self):
        with TemporaryDirectory() as directory, pocket_model_readiness(False) as ready:
            root = Path(directory)
            setup = InstalledModels({"pocket-tts": "Pocket TTS"})
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_library=VoiceLibrary(root / "voices"),
                thread_pool=ManualThreadPool(),
                model_setup=setup,
            )
            self.addCleanup(dialog.deleteLater)
            self.addCleanup(dialog.reject)
            self.assertTrue(dialog.selection_panel.pocket_setup.isHidden())
            self.assertFalse(hasattr(dialog, "pocket_terms"))
            reference = root / "reference.wav"
            reference.write_bytes(b"selected reference")
            dialog.settings = dialog.settings.updated(tts_speaker_wav=str(reference))
            dialog._update_pocket_setup_visibility()
            self.assertFalse(dialog.selection_panel.pocket_setup.isHidden())
            dialog.selection_panel.pocket_setup.button.click()
            setup.open_catalog.assert_called_once_with()
            setup.request_ready.assert_not_called()
            ready.return_value = True
            setup.pocket_cloning_installed.emit()
            self.assertTrue(dialog.selection_panel.pocket_setup.isHidden())
            self.assertEqual(dialog.settings.tts_speaker_wav, str(reference))

    def test_reading_preserves_selected_model_and_origin_on_cache_loss(self):
        setup = InstalledModels({"pocket-tts": "Pocket TTS", "qwen-tts": "Qwen3-TTS"})
        wizard = OnboardingWizard(
            AppSettings(speech_backend="pocket-tts", live_model_selected=False),
            reading_setup=True,
            model_setup=setup,
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.configuration_page
        self.assertFalse(page._base_settings().live_model_selected)
        page.speech_backend.setCurrentIndex(page.speech_backend.findData("qwen-tts"))
        page.speech_backend.activated.emit(page.speech_backend.currentIndex())
        self.assertTrue(page._base_settings().live_model_selected)
        self.assertEqual(page._base_settings().speech_backend, "qwen-tts")
        setup.models.pop("qwen-tts")
        setup.models_changed.emit()
        self.assertEqual(page.speech_backend.currentIndex(), -1)
        self.assertEqual(page._base_settings().speech_backend, "qwen-tts")
        self.assertTrue(page._base_settings().live_model_selected)
        self.assertFalse(wizard.speech_model_ready())
        request = Mock()
        wizard.test_requested.connect(request)
        wizard.test_page.run_test()
        request.assert_not_called()
        with patch("vntts.onboarding_ui.ReadingModelDialog") as dialog:
            page.choose_model_button.click()
            dialog.return_value.open.assert_called_once_with()
        setup.open_catalog.assert_not_called()
        setup.request_ready.assert_not_called()
        wizard.reject()

    def test_reading_selects_the_only_ready_model_for_an_unconfigured_profile(
        self,
    ):
        setup = InstalledModels({"pocket-tts": "Pocket TTS"})
        wizard = OnboardingWizard(
            AppSettings(live_model_selected=False),
            reading_setup=True,
            model_setup=setup,
        )
        self.addCleanup(wizard.deleteLater)
        page = wizard.configuration_page
        self.assertTrue(page._base_settings().live_model_selected)
        self.assertEqual(page.speech_backend.currentData(), "pocket-tts")
        self.assertTrue(wizard.draft_settings.live_model_selected)
        page.speech_backend.activated.emit(page.speech_backend.currentIndex())
        self.assertTrue(page._base_settings().live_model_selected)
        self.assertTrue(wizard.draft_settings.live_model_selected)
        setup.request_ready.assert_not_called()
        wizard.reject()

    def test_onboarding_empty_models_has_one_action_and_hides_stale_speech_details(
        self,
    ):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                setup = InstalledModels({})
                settings = AppSettings(
                    capture_mode="screen",
                    speech_backend="moss-tts",
                    tts_speaker_wav="missing-narrator.wav",
                    live_model_selected=False,
                )
                wizard = OnboardingWizard(
                    settings, reading_setup=reading_setup, model_setup=setup
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.configuration_page
                self.assertEqual(page.speech_backend.currentIndex(), -1)
                self.assertTrue(page.speech_backend.isHidden())
                self.assertEqual(page.choose_model_button.text(), "Add model…")
                self.assertIs(
                    page.choose_model_button.parentWidget(), page.model_picker_row
                )
                self.assertTrue(page.speech_summary.isHidden())
                self.assertEqual(page.speech_summary.text(), "")
                self.assertTrue(page.choose_narrator_button.isHidden())
                self.assertEqual(page.validation_summary.text(), "")
                self.assertFalse(wizard.speech_model_ready())
                self.assertEqual(wizard.draft_settings, settings)
                with patch("vntts.onboarding_ui.ReadingModelDialog") as dialog:
                    page.choose_model_button.click()
                    if reading_setup:
                        dialog.return_value.open.assert_called_once_with()
                        setup.open_catalog.assert_not_called()
                    else:
                        setup.open_catalog.assert_called_once_with()
                setup.request_ready.assert_not_called()
                wizard.reject()

    def test_onboarding_multiple_models_wait_for_an_explicit_choice(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                setup = InstalledModels(
                    {"pocket-tts": "Pocket TTS", "qwen-tts": "Qwen3-TTS"}
                )
                settings = AppSettings(capture_mode="screen", live_model_selected=False)
                wizard = OnboardingWizard(
                    settings, reading_setup=reading_setup, model_setup=setup
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.configuration_page
                self.assertEqual(page.speech_backend.currentIndex(), -1)
                self.assertEqual(page.choose_model_button.text(), "Manage models…")
                self.assertFalse(wizard.speech_model_ready())
                self.assertTrue(page.speech_summary.isHidden())
                page.speech_backend.setCurrentIndex(
                    page.speech_backend.findData("pocket-tts")
                )
                page.speech_backend.activated.emit(page.speech_backend.currentIndex())
                self.assertTrue(wizard.speech_model_ready())
                self.assertTrue(page._base_settings().live_model_selected)
                self.assertIn("Alba", page.speech_summary.text())
                self.assertNotIn("Model", page.speech_summary.text())
                setup.request_ready.assert_not_called()
                wizard.reject()

    def test_onboarding_refreshes_after_returning_from_model_management(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                setup = InstalledModels({})
                wizard = OnboardingWizard(
                    AppSettings(capture_mode="screen", live_model_selected=False),
                    reading_setup=reading_setup,
                    model_setup=setup,
                )
                self.addCleanup(wizard.deleteLater)
                page = wizard.configuration_page
                setup.open_catalog.side_effect = lambda: setup.models.update(
                    {"pocket-tts": "Pocket TTS"}
                )
                with patch("vntts.onboarding_ui.ReadingModelDialog") as dialog:
                    page.choose_model_button.click()
                    if reading_setup:
                        dialog.return_value.open.assert_called_once_with()
                        setup.models.update({"pocket-tts": "Pocket TTS"})
                        setup.models_changed.emit()
                self.assertEqual(page.speech_backend.currentData(), "pocket-tts")
                self.assertEqual(page.choose_model_button.text(), "Manage models…")
                self.assertTrue(wizard.draft_settings.live_model_selected)
                self.assertTrue(wizard.speech_model_ready())
                self.assertIn("Alba", page.speech_summary.text())
                setup.request_ready.assert_not_called()
                wizard.reject()

    def test_missing_reading_choice_is_unselected_even_when_another_model_is_ready(
        self,
    ):
        setup = InstalledModels({"pocket-tts": "Pocket TTS"})
        settings = AppSettings(speech_backend="qwen-tts", live_model_selected=True)
        wizard = OnboardingWizard(settings, reading_setup=True, model_setup=setup)
        self.addCleanup(wizard.deleteLater)
        page = wizard.configuration_page
        self.assertEqual(page.speech_backend.currentIndex(), -1)
        self.assertEqual(page._base_settings().speech_backend, "qwen-tts")
        self.assertTrue(page.speech_summary.isHidden())
        self.assertEqual(page.speech_summary.text(), "")
        self.assertEqual(page.choose_model_button.text(), "Manage models…")
        with patch("vntts.onboarding_ui.ReadingModelDialog") as dialog:
            wizard.select_live_model("qwen-tts")
            dialog.return_value.open.assert_called_once_with()
        setup.open_catalog.assert_not_called()
        setup.request_ready.assert_not_called()
        wizard.reject()


if __name__ == "__main__":
    unittest.main()

"""Speech consumers select installed models without launching downloads."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.onboarding_ui import OnboardingWizard  # noqa: E402
from vntts.pregeneration_setup import (  # noqa: E402
    ContentDiscovery,
    PregenerationJobStore,
)
from vntts.pregeneration_ui import OfflineAudioPreparationDialog  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.ui_text import plain_label_text  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402


class InstalledModels(QObject):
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
            setup = InstalledModels({"pocket-tts": "Pocket TTS"})
            settings = AppSettings(
                speech_backend="pocket-tts",
                offline_speech_backend="qwen-tts",
                offline_tts_model="selected-model",
            )
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_library=VoiceLibrary(root / "voices"),
                thread_pool=ManualThreadPool(),
                model_setup=setup,
            )
            self.addCleanup(dialog.deleteLater)
            self.addCleanup(dialog.reject)
            changed = Mock()
            dialog.offlinePreferencesChanged.connect(changed)
            self.assertEqual(dialog.engine_choice.currentIndex(), -1)
            self.assertFalse(dialog._generation_engine_available())
            self.assertEqual(dialog.settings, settings)
            self.assertIn("Settings > Models", plain_label_text(dialog.summary))
            dialog.models_button.click()
            setup.open_catalog.assert_called_once_with()
            setup.request_ready.assert_not_called()
            setup.models["qwen-tts"] = "Qwen3-TTS"
            setup.models_changed.emit()
            self.assertEqual(dialog.engine_choice.currentData(), "qwen-tts")
            setup.models.pop("qwen-tts")
            setup.models_changed.emit()
            self.assertEqual(dialog.engine_choice.currentIndex(), -1)
            self.assertEqual(dialog.settings, settings)
            changed.assert_not_called()
            dialog._generation_input = Mock()
            dialog._voice_plan = Mock(
                synthesis_backend="qwen-tts", synthesis_model="selected-model"
            )
            dialog._show_voice_confirmation = Mock()
            setup.open_catalog.reset_mock()
            dialog._start_generation()
            setup.open_catalog.assert_called_once_with()
            dialog._show_voice_confirmation.assert_called_once_with(dialog._voice_plan)
            self.assertFalse(dialog.generation_runner.active)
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
            self.assertTrue(dialog.pocket_setup.isHidden())
            self.assertFalse(hasattr(dialog, "pocket_terms"))
            reference = root / "reference.wav"
            reference.write_bytes(b"selected reference")
            dialog.settings = dialog.settings.updated(tts_speaker_wav=str(reference))
            dialog._refresh_narrator_status()
            self.assertFalse(dialog.pocket_setup.isHidden())
            dialog.pocket_setup.button.click()
            setup.open_catalog.assert_called_once_with()
            setup.request_ready.assert_not_called()
            ready.return_value = True
            setup.pocket_cloning_installed.emit()
            self.assertTrue(dialog.pocket_setup.isHidden())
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
        page.choose_model_button.click()
        setup.open_catalog.assert_called_once_with()
        setup.request_ready.assert_not_called()
        wizard.reject()

    def test_reading_can_explicitly_select_the_ready_default_without_a_model_change(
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
        self.assertFalse(page._base_settings().live_model_selected)
        page.speech_backend.activated.emit(page.speech_backend.currentIndex())
        self.assertTrue(page._base_settings().live_model_selected)
        self.assertTrue(wizard.draft_settings.live_model_selected)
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
        self.assertIn("Settings > Models", page.speech_summary.text())
        wizard.select_live_model("qwen-tts")
        setup.open_catalog.assert_called_once_with()
        setup.request_ready.assert_not_called()
        wizard.reject()


if __name__ == "__main__":
    unittest.main()

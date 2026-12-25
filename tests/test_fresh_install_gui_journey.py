import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from vntts_artifacts import write_story_index_document

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.audio.output_fixtures import FakeAudioOutput  # noqa: E402
from tests.bulk_generation_fixtures import audio_samples  # noqa: E402
from tests.pocket_model_fixtures import (
    pocket_model_readiness,
    public_pocket_model_readiness,
)
from tests.pregeneration.job_fixtures import (  # noqa: E402
    InProcessPocketGenerator,
)
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from tests.voice_manifest_fixtures import write_manifest  # noqa: E402
from vntts.app import TrayApplication  # noqa: E402
from vntts.audio.playback import PlaybackStatus  # noqa: E402
from vntts.controller import AppController  # noqa: E402
from vntts.games.reverse1999.importer import ImporterAvailability  # noqa: E402
from vntts.huggingface_assets import SnapshotSize  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.onboarding_ui import OnboardingWizard  # noqa: E402
from vntts.pregeneration.jobs.queue import PregenerationInputStore  # noqa: E402
from vntts.pregeneration.jobs.recovery import OfflineRecoveryWorker  # noqa: E402
from vntts.pregeneration.jobs.setup import (  # noqa: E402
    ContentDiscovery,
    PregenerationJobStore,
)
from vntts.pregeneration.jobs.voices import (  # noqa: E402
    VoiceDecisionStore,
    VoicePlanStore,
)
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend  # noqa: E402
from vntts.reading.audio_routes import GeneratedAudioRoute  # noqa: E402
from vntts.reading.content.discovery import discover_prepared_audio  # noqa: E402
from vntts.reading.content.story_index import inspect_story_index  # noqa: E402
from vntts.settings import AppSettings, load_app_settings  # noqa: E402
from vntts.speech.backends.pocket.model import PocketPublicAssetsStatus  # noqa: E402
from vntts.voices import CharacterVoiceRegistry, application_voice_library  # noqa: E402

PHASE_ENV = "VNTTS_FRESH_INSTALL_JOURNEY_PHASE"
ROOT_ENV = "VNTTS_FRESH_INSTALL_JOURNEY_ROOT"
TEST_ID = (
    "tests.test_fresh_install_gui_journey.FreshInstallGuiJourneyTest."
    "test_fresh_install_player_journey_survives_restart"
)
NARRATOR_LINE_ID = "fresh:narrator:1"
NARRATOR_TEXT = "The lantern still burns beside the door."


def _write_content(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "story-index.jsonl"
    write_story_index_document(
        path,
        {
            "game": "Reverse: 1999",
            "game_version": "test",
            "language": "en",
            "collections": [
                {
                    "collection_id": "selected-story",
                    "title": "Selected story",
                    "kind": "character-story",
                    "order": 1,
                },
                {
                    "collection_id": "unprepared-story",
                    "title": "Unprepared story",
                    "kind": "character-story",
                    "order": 2,
                },
            ],
        },
        [
            {
                "record_type": "line",
                "line_id": NARRATOR_LINE_ID,
                "chapter": "1",
                "sequence": 1,
                "speaker": "Narrator",
                "voice_character": "Narrator",
                "text": NARRATOR_TEXT,
                "kind": "narration",
                "collection_id": "selected-story",
                "source_audio_status": "absent",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "fresh:rhiannon:1",
                "chapter": "1",
                "sequence": 2,
                "speaker": "Rhiannon",
                "voice_character": "Rhiannon",
                "text": "I will meet you outside.",
                "kind": "dialogue",
                "collection_id": "selected-story",
                "source_audio_status": "absent",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "fresh:hotelier:1",
                "chapter": "1",
                "sequence": 3,
                "speaker": "Hotelier",
                "voice_character": "Hotelier",
                "text": "Your room is ready.",
                "kind": "dialogue",
                "collection_id": "selected-story",
                "source_audio_status": "absent",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "fresh:rhiannon:2",
                "chapter": "2",
                "sequence": 1,
                "speaker": "Rhiannon",
                "voice_character": "Rhiannon",
                "text": "This story remains available for later.",
                "kind": "dialogue",
                "collection_id": "unprepared-story",
                "source_audio_status": "absent",
                "speakable": True,
            },
        ],
    )
    return path


def _write_valid_manifest(root):
    manifest = write_manifest(root)
    for index, reference in enumerate((root / "references").glob("*.wav"), start=1):
        samples = np.zeros(1_600, dtype=np.float32)
        samples[:: max(1, 20 * index)] = 0.1
        sf.write(reference, samples, 16_000, subtype="PCM_16")
    return manifest


def _run_next(pool, application):
    if not pool.tasks:
        raise AssertionError("The GUI journey stopped before reaching its next phase")
    pool.tasks.pop(0).run()
    application.processEvents()


def _wait_until(application, predicate, message, timeout_ms=10_000):
    elapsed = 0
    while not predicate() and elapsed < timeout_ms:
        application.processEvents()
        QTest.qWait(5)
        elapsed += 5
    if not predicate():
        raise AssertionError(message)


def _complete_fresh_onboarding(application, settings):
    onboarding_controller = Mock(
        settings=settings,
        is_ready=False,
        is_live_running=False,
        voice_library=application_voice_library(),
    )
    onboarding_controller._capture_calibration.return_value = Mock(
        dialogue=None, scene=None
    )
    onboarding_controller.apply_settings.return_value = True
    onboarding_controller.start.return_value = True
    onboarding_controller.test_current_dialog.return_value = ("Narrator", "Ready.")
    onboarding = TrayApplication(
        application,
        settings,
        controller_factory=Mock(return_value=onboarding_controller),
    )
    try:
        diagnostics = Mock()
        model_pool = ManualThreadPool()
        onboarding.model_setup.runner.thread_pool = model_pool
        downloaded = SnapshotSize("public", 4096, 4096, 0, 2, 2)

        def install_public_model(*, model_name=None, **_options):
            def public_status(requested_model=None):
                if requested_model == model_name:
                    return PocketPublicAssetsStatus(True, "Ready", downloaded)
                return PocketPublicAssetsStatus(False, "Missing files")

            public_assets.side_effect = public_status

        with (
            public_pocket_model_readiness(False) as public_assets,
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets",
                side_effect=install_public_model,
            ) as prepare_model,
            patch(
                "vntts.reading.ui.setup.OnboardingWizard",
                side_effect=lambda candidate, **options: OnboardingWizard(
                    candidate,
                    diagnostics=diagnostics,
                    auto_discover_windows=False,
                    **options,
                ),
            ),
        ):
            onboarding.run_onboarding()
            wizard = onboarding.reading_setup.wizard
            if wizard is None:
                raise AssertionError("Onboarding did not open on a fresh install")
            wizard.configuration_page.game_window.setCurrentText("Reverse: 1999")
            if wizard.next_button.isEnabled() or not (
                wizard.configuration_page.install_panel.isVisibleTo(wizard)
            ):
                raise AssertionError("Reading must offer a model before calibration")
            prepare_model.assert_not_called()
            if wizard.configuration_page.speech_backend.count():
                raise AssertionError(
                    "Fresh Reading offered an uninstalled speech model"
                )
            panel = wizard.configuration_page.install_panel
            if not panel.install.isDefault() or "MB" not in panel.description.text():
                raise AssertionError("The recommended download must show its size")
            panel.install.click()
            if not panel.progress.isVisibleTo(wizard) or panel.other.isEnabled():
                raise AssertionError("The download must stay in the Reading wizard")
            if onboarding.model_setup._dialog is not None:
                raise AssertionError(
                    "The recommended installation opened another dialog"
                )
            _run_next(model_pool, application)
            prepare_model.assert_called_once()
            if wizard.configuration_page.game_window.selected_text() != "Reverse: 1999":
                raise AssertionError("Installing the model lost the selected game")
            speech = wizard.configuration_page.speech_backend
            _wait_until(
                application,
                lambda: (
                    speech.currentData() == "pocket-tts"
                    and wizard.draft_settings.live_model_selected
                ),
                "The only installed model did not become ready for the first line",
            )
            with patch.object(wizard.calibration_page, "calibrate") as capture:
                wizard.next_button.click()
                capture.assert_called_once_with()
            if wizard.pages[wizard.current_page_index] is not wizard.calibration_page:
                raise AssertionError("Capture selection did not open the reading areas")
            diagnostics.run.assert_not_called()
            wizard.calibration_page.finish_calibration(
                ReadingAreas(DialogRegion(0.1, 0.2, 0.4, 0.16), None, False)
            )
            if not wizard.next_button.isDefault():
                raise AssertionError("Preview should be available without a scene area")
            wizard.next_button.click()
            _wait_until(
                application,
                lambda: wizard.test_page.successful,
                "Onboarding OCR-to-speech test did not finish",
            )
            wizard.finish_button.click()
            application.processEvents()
            if onboarding.reading_setup.wizard is not None:
                raise AssertionError(
                    "Onboarding did not finish through its Save button"
                )
    finally:
        onboarding.shutdown()


def _choose_fresh_pack_narrator(dialog, pool, application, player):
    dialog.continue_button.click()
    for _ in range(4):
        if dialog.workflow.awaiting_confirmation:
            break
        _run_next(pool, application)
    if not dialog.workflow.awaiting_confirmation:
        raise AssertionError("Voice confirmation did not open")
    narrator_index = dialog.voice_confirmation.narrator_choice.findData(
        "character:centurion"
    )
    if narrator_index < 0:
        raise AssertionError("Centurion was not offered as a game narrator")
    dialog.voice_confirmation.narrator_choice.setCurrentIndex(narrator_index)
    dialog.voice_confirmation.play_narrator_reference.click()
    player.play_bytes.assert_called_once()
    if not player.play_bytes.call_args.args[0]:
        raise AssertionError("Narrator playback did not receive reference bytes")
    if "Centurion" not in dialog.voice_confirmation.confirmed_narrator.text():
        raise AssertionError("Narrator confirmation hid the selected voice")
    if (
        dialog.voice_confirmation.play_narrator_reference.property("playbackState")
        != "preparing"
    ):
        raise AssertionError("Narrator startup did not show preparation")
    if dialog.selection_panel.engine_choice.currentData() != "pocket-tts":
        raise AssertionError("The selected generation engine was not retained")
    if "Pocket TTS" not in dialog.narrator.configuration_label():
        raise AssertionError("The full preparation details hid the generation engine")


@pocket_model_readiness(True)
@public_pocket_model_readiness(True)
def _first_process(root):
    application = QApplication.instance() or QApplication([])
    content = inspect_story_index(_write_content(root / "imported"))
    manifest = _write_valid_manifest(root / "voices")
    settings = AppSettings(
        speech_backend="pocket-tts",
        live_model_selected=False,
        tts_profile="default",
        voice_manifest=str(manifest),
        capture_mode="window",
        game_window_title="Reverse: 1999",
    )

    _complete_fresh_onboarding(application, settings)
    saved = load_app_settings()
    if not saved.onboarding_completed:
        raise AssertionError("Onboarding completion was not persisted")
    if not saved.live_model_selected or saved.speech_backend != "pocket-tts":
        raise AssertionError("The confirmed Pocket live model was not persisted")

    jobs = PregenerationJobStore()
    decisions = VoiceDecisionStore(jobs.root.parent / "voice-decisions.json")
    voices = VoicePlanStore(jobs, decisions=decisions)
    inputs = PregenerationInputStore(jobs)
    generator = InProcessPocketGenerator()
    pool = ManualThreadPool()
    importer = Mock()
    importer.availability.return_value = ImporterAvailability(True, "Ready")
    importer.import_installed.return_value = content
    importer.prepare_voice_candidates.return_value = manifest
    player = Mock()
    dialog = OfflineAudioPreparationDialog(
        saved,
        discovery=lambda: ContentDiscovery(()),
        importer=importer,
        job_store=jobs,
        voice_decisions=decisions,
        voice_plan_store=voices,
        input_store=inputs,
        generator=generator,
        recovery=OfflineRecoveryWorker(generator),
        preview_player=player,
        thread_pool=pool,
    )
    phases = []
    dialog.phaseChanged.connect(phases.append)
    controller = Mock(is_ready=False, is_live_running=False)
    controller.apply_settings.return_value = True
    tray = TrayApplication(
        application,
        saved,
        controller_factory=Mock(return_value=controller),
    )
    try:
        with patch(
            "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
            return_value=dialog,
        ):
            tray.open_pregeneration()

        dialog.selection_panel.detect_game_action.trigger()
        if dialog.selection_panel.game_source_button.isEnabled():
            raise AssertionError("Import controls stayed enabled during import")
        _run_next(pool, application)
        if dialog.selection_panel.stories.count() != 2:
            raise AssertionError("Imported catalog did not show both stories")
        dialog.selection_panel.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
        dialog.selection_panel.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
        application.processEvents()
        if dialog.selected_story_ids() != ("selected-story",):
            raise AssertionError("The unprepared story was not left unselected")

        _choose_fresh_pack_narrator(dialog, pool, application, player)
        dialog.continue_button.click()
        for _ in range(20):
            if dialog.workflow.awaiting_confirmation and not pool.tasks:
                dialog.continue_button.click()
            if pool.tasks:
                _run_next(pool, application)
            else:
                application.processEvents()
            if dialog.pack_result() is not None:
                break
        if dialog.pack_result() is None:
            raise AssertionError(
                f"Preparation did not finish: {dialog.progress_panel.resume_status.text()}"
            )

        if (
            dialog.cancel_button.text() != "Back to stories"
            or not dialog.cancel_button.isVisibleTo(dialog)
            or not dialog.cancel_button.isEnabled()
        ):
            raise AssertionError("Generation results did not offer Back to stories")
        if tray.pregeneration_dialog is not dialog:
            raise AssertionError("Generation closed Stories automatically")
        if tray._runtime_settings() != saved:
            raise AssertionError("Generation changed the active Reading settings")
        dialog.cancel_button.click()
        application.processEvents()
        if tray.pregeneration_dialog is not dialog:
            raise AssertionError("Back to stories replaced the Stories panel")
        if (
            not dialog.selection_panel.isVisibleTo(dialog)
            or dialog.pack_result() is not None
        ):
            raise AssertionError("Back to stories did not restore the story library")
        if dialog.selected_story_ids() != ("selected-story",):
            raise AssertionError("Back to stories lost the selected story")
        if tray.settings.game_pack is not None:
            raise AssertionError("Generation leaked a pack selection into preferences")
        if controller.start.called:
            raise AssertionError("Preparation started playback automatically")
        if not any("Generating offline audio" in phase for phase in phases):
            raise AssertionError("Preparation did not expose generation progress")
    finally:
        tray.shutdown()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        application.processEvents()


def _assert_restored_voice_bindings(settings):
    registry = CharacterVoiceRegistry.from_file(settings.voice_manifest)
    narrator = registry.resolve("Narrator")
    rhiannon = registry.resolve("Rhiannon")
    if narrator is None or narrator.source_character != "Centurion":
        raise AssertionError("Restart lost the Centurion narrator binding")
    if rhiannon is None or rhiannon.source_character != "Rhiannon":
        raise AssertionError("Restart replaced the independent Rhiannon voice")


@pocket_model_readiness(True)
@public_pocket_model_readiness(True)
def _second_process(root):
    application = QApplication.instance() or QApplication([])
    preferences = load_app_settings()
    if not preferences.onboarding_completed:
        raise AssertionError("Onboarding completion was lost after restart")
    if (
        not preferences.live_model_selected
        or preferences.speech_backend != "pocket-tts"
    ):
        raise AssertionError("Restart lost the confirmed Pocket live model")
    if (
        preferences.game_pack is not None
        or preferences.generated_audio_manifest is not None
    ):
        raise AssertionError("Prepared playback was saved in user preferences")
    settings = preferences
    snapshot = discover_prepared_audio(PreparedAudioStore()).for_settings(settings)
    if not snapshot.sources:
        raise AssertionError("Restart did not discover saved prepared audio")

    controller = Mock(settings=settings, is_ready=False, is_live_running=False)
    controller.start.return_value = True
    tray = TrayApplication(
        application,
        None,
        controller_factory=Mock(return_value=controller),
    )
    try:
        with (
            patch.object(tray.tray, "show"),
            patch.object(tray, "start_hotkeys"),
            patch("vntts.app.check_audio_runtime"),
        ):
            tray.start()
            tray.prepare_reading()
            _wait_until(
                application,
                lambda: not tray.reading_startup.runner.active,
                "Restart did not finish loading Reading",
            )
            QTest.qWait(300)
            application.processEvents()
            if tray.reading_setup.wizard is not None:
                raise AssertionError("Restart opened onboarding again")
            controller.start.assert_called_once()

        _assert_restored_voice_bindings(
            settings.updated(voice_manifest=str(snapshot.sources[0].voice_manifest))
        )
        live = Mock()
        live.name = "forbidden-live-tts"
        live.capabilities = Mock()
        live.prepare_playback.side_effect = AssertionError(
            "A prepared line must not invoke live synthesis"
        )
        output = FakeAudioOutput()
        runtime = AppController(
            settings,
            generated_audio_backend_factory=lambda source, library, resolver, **options: (
                GeneratedAudioFallbackBackend(
                    source, library, resolver, audio_output=output, **options
                )
            ),
        )
        runtime.speech_backend = live
        if not runtime.audio_routing.configure_backend():
            raise AssertionError("Production controller did not enable prepared audio")
        backend = runtime.speech_backend
        route = backend.prepare_route(
            "Narrator", NARRATOR_TEXT, line_id=NARRATOR_LINE_ID
        )
        if not isinstance(route, GeneratedAudioRoute):
            raise AssertionError(f"Prepared line selected {type(route).__name__}")
        outcome = backend.play_route(route)
        if outcome.status is not PlaybackStatus.COMPLETED:
            raise AssertionError(f"Prepared playback failed: {outcome.status}")
        if len(output.plays) != 1 or output.plays[0][1] != 16_000:
            raise AssertionError("Prepared PCM did not reach the recording audio sink")
        if not np.allclose(output.plays[0][0], audio_samples(), atol=1 / 32_768):
            raise AssertionError("Playback did not use the independently expected PCM")
        live.prepare_playback.assert_not_called()

        if tray.pregeneration_dialog is not None:
            raise AssertionError("Prepared playback opened Stories on restart")
        forbidden_importer = Mock()
        forbidden_importer.availability.return_value = ImporterAvailability(
            False, "Import is forbidden after restart"
        )
        forbidden_importer.import_installed.side_effect = AssertionError(
            "Restart must not import game content again"
        )
        with patch(
            "vntts.games.reverse1999.importer.Reverse1999GameImporter",
            return_value=forbidden_importer,
        ):
            tray.dashboard.show_stories()
            _wait_until(
                application,
                lambda: (
                    tray.pregeneration_dialog is not None
                    and not tray.pregeneration_dialog.sources.discovering
                ),
                "Restart did not restore the story library",
            )
        stories = tray.pregeneration_dialog
        if stories is None or stories.selection_panel.stories.count() != 2:
            raise AssertionError("Restart lost stories that were not prepared")
        if stories.selected_story_ids() != ("selected-story",):
            raise AssertionError("Restart lost the saved story selection")
        forbidden_importer.import_installed.assert_not_called()
        tray.dashboard.show_reading()
        tray.dashboard.show_stories()
        if tray.pregeneration_dialog is not stories:
            raise AssertionError("Returning to Stories replaced the restored library")
    finally:
        tray.shutdown()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        application.processEvents()


class FreshInstallGuiJourneyTest(unittest.TestCase):
    def test_fresh_install_player_journey_survives_restart(self):
        phase = os.environ.get(PHASE_ENV)
        if phase:
            root = Path(os.environ[ROOT_ENV])
            {"first": _first_process, "second": _second_process}[phase](root)
            return

        with TemporaryDirectory() as directory:
            root = Path(directory)
            environment = {
                **os.environ,
                "QT_QPA_PLATFORM": "offscreen",
                "HOME": str(root / "home"),
                "APPDATA": str(root / "config"),
                "LOCALAPPDATA": str(root / "data"),
                "XDG_CONFIG_HOME": str(root / "config"),
                "XDG_DATA_HOME": str(root / "data"),
                "XDG_CACHE_HOME": str(root / "cache"),
                "VNTTS_SETTINGS_FILE": str(root / "settings.json"),
                "VNTTS_DIALOG_REGION_FILE": str(root / "dialog-region.json"),
                "VNTTS_DIALOG_REGION": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                ROOT_ENV: str(root),
            }
            for phase in ("first", "second"):
                completed = subprocess.run(
                    [sys.executable, "-X", "faulthandler", "-m", "unittest", TEST_ID],
                    cwd=Path(__file__).parents[1],
                    env={**environment, PHASE_ENV: phase},
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    f"{phase} process failed:\n{completed.stdout}\n{completed.stderr}",
                )


if __name__ == "__main__":
    unittest.main()

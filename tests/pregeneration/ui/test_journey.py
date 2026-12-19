import os
import sqlite3
import unittest
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt, QThreadPool  # noqa: E402
from PySide6.QtGui import QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
    QMessageBox,
    QSizePolicy,
)

from tests.bulk_generation_fixtures import (  # noqa: E402
    SynthesisCompletion,
    SyntheticRenderer,
    audio_samples,
)
from tests.error_logging_fixtures import isolated_application_error_log  # noqa: E402
from tests.pocket_model_fixtures import (
    installed_speech_models,
    pocket_model_readiness,
    public_pocket_model_readiness,
)  # noqa: E402
from tests.pregeneration.job_fixtures import (  # noqa: E402
    InProcessPocketGenerator,
    InterruptingPocketGenerator,
    fixture,
)
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from tests.story_fixtures import (
    write_content,  # noqa: E402
    write_story_episodes,  # noqa: E402
    write_story_index,  # noqa: E402
)
from tests.voice_manifest_fixtures import (  # noqa: E402
    write_conflicting_manifest,
    write_manifest,
)
from vntts import generation_database  # noqa: E402
from vntts.app import TrayApplication  # noqa: E402
from vntts.async_ui import LatestTaskRunner  # noqa: E402
from vntts.authoring.cli_generation import (  # noqa: E402
    create_generation_parser,
    run_generation,
)
from vntts.current_voice import CurrentVoiceSnapshot  # noqa: E402
from vntts.dashboard_ui import ControlDashboard  # noqa: E402
from vntts.game_narrator_ui import GameNarratorDialog  # noqa: E402
from vntts.games import GameContentImportError  # noqa: E402
from vntts.pregeneration.contract import OfflineGenerationCancelled  # noqa: E402
from vntts.pregeneration.jobs.generation import OfflineGenerationProgress  # noqa: E402
from vntts.pregeneration.jobs.pipeline import GenerationRequest  # noqa: E402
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
from vntts.pregeneration.state import PreparationStage  # noqa: E402
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.prepared_audio import PregenerationSetupError  # noqa: E402
from vntts.reading.content.discovery import discover_prepared_audio  # noqa: E402
from vntts.reading.content.story_index import inspect_story_index  # noqa: E402
from vntts.reading.sequence.status import (  # noqa: E402
    PreparedSequenceResult,
    SequenceUnavailableReason,
    reason_from_extension,
    sequence_unavailable_notice,
)
from vntts.settings import AppSettings  # noqa: E402
from vntts.source_audio_progress import SourceAudioProgress  # noqa: E402
from vntts.ui_text import plain_label_text  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402
from vntts.voices import CharacterVoiceRegistry, remember_voice_binding  # noqa: E402


def write_voice_references(manifest: Path) -> None:
    for index, name in enumerate(("rhiannon", "centurion", "unrelated"), 1):
        audio = np.zeros(2400)
        audio[0] = index / 100
        sf.write(
            manifest.parent / "references" / f"{name}.wav",
            audio,
            24_000,
            subtype="PCM_16",
        )


class SelfServicePregenerationJourneyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(installed_speech_models())
        self.enterContext(isolated_application_error_log())
        self._voice_library_directory = TemporaryDirectory()
        self._voice_library = VoiceLibrary(
            Path(self._voice_library_directory.name) / "library"
        )
        self._voice_library_patches = (
            patch.dict(
                os.environ,
                {
                    "VNTTS_SETTINGS_FILE": str(
                        Path(self._voice_library_directory.name) / "settings.json"
                    )
                },
            ),
            patch(
                "vntts.pregeneration.ui.dialog.application_voice_library",
                return_value=self._voice_library,
            ),
            patch(
                "vntts.game_narrator_ui.application_voice_library",
                return_value=self._voice_library,
            ),
            patch(
                "vntts.game_narrator.application_voice_library",
                return_value=self._voice_library,
            ),
            patch(
                "vntts.application_directories.default_data_directory",
                return_value=Path(self._voice_library_directory.name) / "data",
            ),
            patch(
                "vntts.games.reverse1999.importer.Reverse1999GameImporter.prepare_voice_candidates",
                return_value=None,
            ),
        )
        for library_patch in self._voice_library_patches:
            library_patch.start()

    def tearDown(self):
        for library_patch in reversed(self._voice_library_patches):
            library_patch.stop()
        self._voice_library_directory.cleanup()

    def _shared_voice_replan_dialog(self, root):
        content = inspect_story_index(write_content(root / "content"))
        manifest = write_manifest(root / "voices")
        write_voice_references(manifest)
        original = AppSettings(voice_manifest=str(manifest))
        selected = original.updated(
            offline_speech_backend="moss-tts",
            offline_tts_model="selected-model.gguf",
        )

        def choose_narrator(*_args, **_kwargs):
            remember_voice_binding(
                self._voice_library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
                method="manual",
            )
            return selected

        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            original,
            discovery=lambda: ContentDiscovery((content,)),
            job_store=PregenerationJobStore(root / "jobs"),
            voice_decisions=VoiceDecisionStore(root / "decisions.json"),
            game_narrator_chooser=Mock(side_effect=choose_narrator),
            thread_pool=pool,
        )
        return dialog, pool, selected

    def _run_tasks(self, pool, count=2):
        for _ in range(count):
            pool.tasks.pop(0).run()
            self.application.processEvents()

    def test_reading_position_reaches_recovery_and_resets_story_readiness_origin(self):
        with TemporaryDirectory() as directory:
            pool = ManualThreadPool()
            recovery = Mock()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
                recovery=recovery,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            self._run_tasks(pool, len(pool.tasks))
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog.progress.snapshot = OfflineGenerationProgress(
                ready_line_ids=("second",)
            )

            dialog.readingLineObserved.emit("second", "digest")
            dialog.readingLineObserved.emit("second", "updated-digest")

            recovery.observe_reading_line.assert_has_calls(
                [call("second", "digest"), call("second", "updated-digest")]
            )
            self.assertEqual(
                dialog._story_readiness().counts(("first", "second")), (1, 1, 1)
            )

            dialog.clear_reading_position()

            recovery.clear_reading_position.assert_called_once_with()
            self.assertEqual(
                dialog._story_readiness().counts(("first", "second")), (1, 0, 0)
            )
            self.assertIs(dialog.workflow.stage, PreparationStage.GENERATING)
            dialog.workflow.finish()

    def test_source_audio_scan_counts_show_phase_and_publication_without_completing_job(
        self,
    ):
        with TemporaryDirectory() as directory:
            dialog, _pool, _ = self._shared_voice_replan_dialog(Path(directory))
            self.addCleanup(dialog.deleteLater)
            dialog.workflow.stage = PreparationStage.PLANNING_VOICES
            dialog.sourceAudioProgress.emit(
                SourceAudioProgress("duration", 12, 111, "analyzing")
            )
            self.assertEqual(dialog.progress_panel.bar.maximum(), 111)
            self.assertEqual(dialog.progress_panel.bar.value(), 12)
            self.assertIn("12 of 111", dialog.progress_panel.counts.text())
            dialog.sourceAudioProgress.emit(
                SourceAudioProgress("semantics", 49, 49, "publishing")
            )
            self.assertEqual(dialog.progress_panel.bar.maximum(), 49)
            self.assertEqual(dialog.progress_panel.bar.value(), 49)
            self.assertIn("Saving", dialog.progress_panel.resume_status.text())
            self.assertTrue(dialog.workflow.matching_voices)
            dialog.sourceAudioProgress.emit(
                SourceAudioProgress("references", 50, 1456, "analyzing")
            )
            self.assertIn(
                "50 of 1456 voice references", dialog.progress_panel.counts.text()
            )
            dialog.sourceAudioProgress.emit(
                SourceAudioProgress("portraits", 2, 12, "publishing")
            )
            self.assertIn("2 of 12 game archives", dialog.progress_panel.counts.text())
            dialog.workflow.request_stop(sequence_active=False)
            dialog.sourceAudioProgress.emit(
                SourceAudioProgress("duration", 1, 2, "analyzing")
            )
            self.assertEqual(dialog.progress_panel.bar.value(), 2)

    def test_optional_sequence_preparation_does_not_block_voice_controls(self):
        with TemporaryDirectory() as directory:
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
                thread_pool=pool,
            )
            dialog.reading.runner.start(lambda: None)
            self.assertTrue(dialog.reading.runner.active)
            self.assertFalse(dialog.has_pending_work())
            dialog.reading.runner.cancel()
            dialog.reject()

    def test_progressive_reading_keeps_manual_fish_context_but_skips_replaced_plan(
        self,
    ):
        from tests.reading.sequence.test_prepare import write_plan, write_story
        from vntts.document_identity import sha256_file

        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, _generated, _items = fixture(root)
            bundle = root / "story.dat"
            bundle.write_bytes(b"source")
            write_story(inputs.story_index, source_bundle=bundle)
            path = inputs.directory / "live-sequence.json"
            write_plan(path, inputs.story_index, bundle, mode="branch")
            inputs = replace(
                inputs,
                story_index_sha256=sha256_file(inputs.story_index),
                fish_context_plan_sha256=sha256_file(path),
            )
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(), discovery=lambda: ContentDiscovery(()), thread_pool=pool
            )
            self._run_tasks(pool, len(pool.tasks))
            dialog._job = replace(job, provider_id=dialog.importer.provider_id)
            dialog._generation_input = inputs
            dialog.reading.prepare_sequence(inputs)
            self._run_tasks(pool, 1)
            self.assertIs(
                dialog.runtime_sequence_unavailable_reason(),
                SequenceUnavailableReason.MANUAL_BOUNDARY,
            )
            settings = dialog.runtime_playback_settings()
            self.assertEqual(settings.live_sequence_plan, str(path))
            self.assertEqual(settings.live_sequence_mode, "off")

            write_plan(path, inputs.story_index, bundle)
            dialog.reading.prepare_sequence(inputs)
            self.assertIs(
                dialog.runtime_sequence_unavailable_reason(),
                SequenceUnavailableReason.NOT_READY,
            )
            self._run_tasks(pool, 1)
            self.assertIs(
                dialog.runtime_sequence_unavailable_reason(),
                SequenceUnavailableReason.INVALID_PLAN,
            )
            self.assertIsNone(dialog.runtime_playback_settings().live_sequence_plan)
            dialog.reject()

    def test_early_publication_keeps_its_reason_after_late_sequence_success(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, generated, _items = fixture(root)
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(
                    (inspect_story_index(inputs.story_index),)
                ),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self._run_tasks(pool, len(pool.tasks))
            dialog._job = job
            dialog._generation_input = inputs
            plan = inputs.directory / "live-sequence.json"
            dialog.job_store.catalog.save_job(job.to_document())
            with patch.object(dialog.generation, "generate", return_value=generated):
                dialog.audio_run.start(
                    GenerationRequest(
                        job,
                        dialog.current_content(),
                        inputs,
                        Mock(),
                        dialog.voice_cancel_event,
                    )
                )
            dialog.reading.runner.start(lambda: PreparedSequenceResult(plan=plan))
            self._run_tasks(pool, 1)
            self.assertIs(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            self._run_tasks(pool, 1)
            self.assertIsNone(dialog.runtime_sequence_unavailable_reason())
            self.assertEqual(dialog.reading.sequence_result().plan, plan)

            self._run_tasks(pool, len(pool.tasks))
            pack = dialog.pack_result()
            self.assertIs(
                reason_from_extension(
                    pack.imported.pack.extensions["vntts.self-service"]
                ),
                SequenceUnavailableReason.NOT_READY,
            )
            self.assertFalse(dialog.progress_panel.resume_status.text())
            dialog.reject()

    def test_previous_input_failure_cannot_replace_the_new_sequence_outcome(self):
        with TemporaryDirectory() as directory:
            _job, inputs, _generated, _items = fixture(Path(directory))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                thread_pool=pool,
            )
            self._run_tasks(pool, len(pool.tasks))
            dialog._generation_input = inputs

            with patch(
                "vntts.pregeneration.ui.story_reading.prepare_runtime_sequence",
                return_value=PreparedSequenceResult(
                    reason=SequenceUnavailableReason.MANUAL_BOUNDARY
                ),
            ) as previous:
                dialog.reading.prepare_sequence(inputs)
            with (
                patch.object(dialog.input_runner, "start"),
                patch.object(dialog.voices, "show"),
            ):
                dialog._start_generation_input(Mock())
            self.assertFalse(dialog.reading.runner.active)
            self.assertIsNone(dialog.runtime_playback_settings())
            dialog._generation_input = inputs
            current = PreparedSequenceResult(
                reason=SequenceUnavailableReason.SOURCE_UNAVAILABLE
            )
            with patch(
                "vntts.pregeneration.ui.story_reading.prepare_runtime_sequence",
                return_value=current,
            ) as replacement:
                dialog.reading.prepare_sequence(inputs)
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertIs(dialog.reading.sequence_result(), current)
            self._run_tasks(pool, 1)
            self.assertTrue(previous.call_args.args[1].is_set())
            self.assertFalse(replacement.call_args.args[1].is_set())
            self.assertIs(dialog.reading.sequence_result(), current)
            dialog.workflow.finish()
            dialog.reject()

    def test_unexpected_sequence_failure_has_safe_reason_without_path_details(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _job, inputs, _generated, _items = fixture(root)
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                thread_pool=pool,
            )
            self._run_tasks(pool, len(pool.tasks))
            dialog._generation_input = inputs
            with self.assertLogs("vntts.pregeneration.ui.story_reading", level="ERROR"):
                dialog.reading.runner.finished.emit(None, RuntimeError("private/path"))
            reason = dialog.runtime_sequence_unavailable_reason()
            self.assertIs(reason, SequenceUnavailableReason.PREPARATION_FAILED)
            self.assertNotIn("private/path", sequence_unavailable_notice(reason))
            dialog.reject()

    def test_sequence_only_native_close_finishes_after_any_terminal_result(self):
        for outcome in (None, Path("sequence.json"), RuntimeError("cancelled")):
            with self.subTest(outcome=outcome), TemporaryDirectory() as directory:
                pool = ManualThreadPool()
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery(()),
                    job_store=PregenerationJobStore(Path(directory) / "jobs"),
                    thread_pool=pool,
                )
                self._run_tasks(pool, len(pool.tasks))

                _job, inputs, _generated, _items = fixture(Path(directory))
                dialog._generation_input = inputs
                with patch(
                    "vntts.pregeneration.ui.story_reading.prepare_runtime_sequence",
                    side_effect=[outcome],
                ) as prepare:
                    dialog.reading.prepare_sequence(inputs)
                finished = Mock()
                dialog.finished.connect(finished)
                dialog.show()
                self.assertFalse(dialog.close())
                self.assertFalse(dialog.has_pending_work())
                self.assertFalse(dialog.cancel_button.isEnabled())
                self.assertTrue(dialog.voice_cancel_event.is_set())
                self._run_tasks(pool, 1)

                self.assertTrue(prepare.call_args.args[1].is_set())
                self.assertFalse(dialog.isVisible())
                finished.assert_called_once_with(QDialog.DialogCode.Rejected)
                self.assertTrue(dialog.cancel_button.isEnabled())
                dialog.deleteLater()

    def test_sequence_close_save_failure_restores_controls_before_retry(self):
        with TemporaryDirectory() as directory:
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
                thread_pool=pool,
            )
            self._run_tasks(pool, len(pool.tasks))
            dialog.reading.runner.start(lambda: None)
            dialog.show()
            self.assertFalse(dialog.close())
            with (
                patch.object(dialog.story_selection, "save", return_value=False),
                patch(
                    "vntts.pregeneration.ui.dialog.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Cancel,
                ),
            ):
                self._run_tasks(pool, 1)
            self.assertTrue(dialog.isVisible())
            self.assertTrue(dialog.cancel_button.isEnabled())
            self.assertTrue(
                dialog.selection_panel.import_game_folder_action.isEnabled()
            )
            dialog.cancel_button.click()
            self.assertFalse(dialog.isVisible())
            dialog.deleteLater()

    def test_sequence_completion_keeps_reading_connected_to_active_generation(self):
        for with_plan in (True, False):
            with (
                self.subTest(with_plan=with_plan),
                TemporaryDirectory() as directory,
                self._open_stories_for_quit(Path(directory)) as context,
            ):
                tray, dialog, _store, _content, pool, _quit = context
                self._run_tasks(pool, len(pool.tasks))
                job, inputs, _generated, _items = fixture(Path(directory))
                dialog._job = job
                dialog._generation_input = inputs
                dialog.workflow.stage = PreparationStage.GENERATING
                dialog.audio_run.runner.start(
                    Mock(side_effect=OfflineGenerationCancelled("stopped"))
                )
                if with_plan:
                    plan = inputs.directory / "live-sequence.json"
                    plan.write_text("{}")
                    result = PreparedSequenceResult(plan=plan)
                else:
                    result = PreparedSequenceResult(
                        reason=SequenceUnavailableReason.PREPARATION_FAILED
                    )
                dialog.reading.runner.start(lambda: result)
                settings = dialog.runtime_playback_settings()
                tray.controller.settings = settings
                tray.preparation_reading.retain(settings)
                tray.preparation_reading.bind()
                description = tray.controller.speech_backend.progress_wait_description
                self.application.processEvents()
                self.assertIsNone(description())
                changed = Mock()
                dialog.activityChanged.connect(changed)

                pool.tasks.pop().run()
                self.application.processEvents()

                changed.assert_called_once_with()
                self.assertFalse(dialog.reading.runner.active)
                self.assertIs(dialog.reading.sequence_result(), result)
                self.assertIsNone(settings.live_sequence_plan)
                if with_plan:
                    self.assertEqual(
                        dialog.runtime_playback_settings().live_sequence_plan, str(plan)
                    )
                self.assertTrue(dialog.audio_run.runner.active)
                self.assertIsNone(description())

                self._run_tasks(pool, 1)
                self.assertFalse(dialog.has_pending_work())
                self.assertIs(tray.pregeneration_dialog, dialog)
                self.assertIn(
                    "Preparation is stopped",
                    description(),
                )

    def test_sequence_terminal_does_not_finish_foreground_cancellation(self):
        with TemporaryDirectory() as directory:
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
                thread_pool=pool,
            )
            self._run_tasks(pool, len(pool.tasks))
            dialog.reading.runner.start(lambda: None)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._set_import_controls(False)
            dialog.show()
            self.assertFalse(dialog.close())
            self.assertIn("Cancelling generation", dialog.progress_panel.phase.text())
            self._run_tasks(pool, 1)
            self.assertTrue(dialog.isVisible())
            self.assertTrue(dialog.has_pending_work())
            self.assertFalse(dialog.cancel_button.isEnabled())
            self.assertFalse(
                dialog.selection_panel.import_game_folder_action.isEnabled()
            )
            dialog.audio_run.runner.finished.emit(None, RuntimeError("cancelled"))
            self.assertFalse(dialog.isVisible())
            dialog.deleteLater()

    def test_foreground_terminal_consumes_close_request_before_late_sequence(self):
        for save_selection in (False, True):
            with (
                self.subTest(save_selection=save_selection),
                TemporaryDirectory() as directory,
            ):
                pool = ManualThreadPool()
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery(()),
                    job_store=PregenerationJobStore(Path(directory) / "jobs"),
                    thread_pool=pool,
                )
                self._run_tasks(pool, len(pool.tasks))
                dialog.reading.runner.start(lambda: None)
                dialog.workflow.stage = PreparationStage.GENERATING
                finished = Mock()
                dialog.finished.connect(finished)
                dialog.show()
                self.assertFalse(dialog.close())
                with (
                    patch.object(
                        dialog.story_selection,
                        "save",
                        return_value=save_selection,
                    ),
                    patch(
                        "vntts.pregeneration.ui.dialog.QMessageBox.question",
                        return_value=QMessageBox.StandardButton.Cancel,
                    ) as question,
                ):
                    dialog.audio_run.runner.finished.emit(
                        None, RuntimeError("cancelled")
                    )
                    self.assertIsNone(dialog.workflow.stop_destination)
                    self._run_tasks(pool, 1)
                    if save_selection:
                        finished.assert_called_once_with(QDialog.DialogCode.Rejected)
                        question.assert_not_called()
                        self.assertFalse(dialog.isVisible())
                    else:
                        finished.assert_not_called()
                        question.assert_called_once()
                        self.assertTrue(dialog.isVisible())
                        self.assertTrue(dialog.cancel_button.isEnabled())
                        self.assertTrue(
                            dialog.selection_panel.import_game_folder_action.isEnabled()
                        )
                if not save_selection:
                    dialog.cancel_button.click()
                    finished.assert_called_once_with(QDialog.DialogCode.Rejected)
                    self.assertFalse(dialog.isVisible())
                dialog.deleteLater()

    def test_optional_sequence_does_not_delay_accept_or_reject(self):
        for result in (QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected):
            with self.subTest(result=result), TemporaryDirectory() as directory:
                pool = ManualThreadPool()
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery(()),
                    job_store=PregenerationJobStore(Path(directory) / "jobs"),
                    thread_pool=pool,
                )
                self._run_tasks(pool, len(pool.tasks))
                dialog.reading.runner.start(lambda: None)
                finished = Mock()
                dialog.finished.connect(finished)
                dialog.done(result)
                finished.assert_called_once_with(result)
                self.assertFalse(dialog.voice_cancel_event.is_set())
                self._run_tasks(pool, 1)
                finished.assert_called_once_with(result)
                dialog.deleteLater()

    def test_generation_exception_keeps_exact_copyable_details(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            error = RuntimeError(
                "<b>model.bin</b> &lt;missing&gt; C:\\models\\"
                + "mlx-model-segment-" * 20
            )

            dialog.workflow.stage = PreparationStage.GENERATING
            dialog.audio_run.runner.finished.emit(None, error)

            details = f"Unable to generate offline audio: {error}"
            self.assertEqual(dialog.progress_panel.resume_status.text(), details)
            self.assertEqual(
                dialog.progress_panel.resume_status.textFormat(),
                Qt.TextFormat.PlainText,
            )
            dialog.copy_resume_error.click()
            self.assertEqual(self.application.clipboard().text(), details)
            self.assertEqual(
                dialog.progress_panel.resume_status.sizePolicy().horizontalPolicy(),
                QSizePolicy.Policy.Ignored,
            )
            dialog.deleteLater()

    def test_recovery_submission_failure_stops_progress_and_preserves_saved_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, generation_input, generated, _items = fixture(root)
            failed = replace(generated, failed=1, other_terminal=0)
            saved = {
                path: path.read_bytes()
                for path in failed.output.rglob("*")
                if path.is_file()
            }
            self.assertTrue(any(path.suffix == ".wav" for path in saved))
            pool = ManualThreadPool()
            recovery = Mock()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(root / "jobs"),
                recovery=recovery,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog._job = job
            dialog._generation_input = generation_input
            with patch.object(dialog.generation, "generate", return_value=failed):
                dialog.audio_run.start(
                    GenerationRequest(
                        job, Mock(), generation_input, Mock(), dialog.voice_cancel_event
                    )
                )
            failure = RuntimeError("recovery pool unavailable")

            with patch.object(pool, "start", side_effect=failure):
                self._run_tasks(pool, 1)

            recovery.recover.assert_not_called()
            self.assertIsNot(dialog.workflow.stage, PreparationStage.GENERATING)
            self.assertIsNot(dialog.workflow.stage, PreparationStage.RECOVERING)
            self.assertFalse(dialog.audio_run.runner.active)
            self.assertFalse(dialog.progress.timer.isActive())
            self.assertEqual(
                dialog.progress_panel.resume_status.text(),
                f"Unable to recover offline audio: {failure}",
            )
            self.assertEqual(
                dialog.progress_panel.phase.text(), "Automatic recovery paused"
            )
            self.assertIs(dialog.generation_result(), failed)
            self.assertEqual(pool.tasks, [])
            self.assertEqual(
                {path: path.read_bytes() for path in saved},
                saved,
            )

    def test_quit_finishes_idle_embedded_preparation(self):
        for action in ("window", "tray"):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                root = Path(directory)
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery(()),
                    job_store=PregenerationJobStore(root / "jobs"),
                    voice_decisions=VoiceDecisionStore(root / "voices.json"),
                    thread_pool=ManualThreadPool(),
                )
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(
                        return_value=Mock(is_ready=False, is_live_running=False)
                    ),
                )
                try:
                    with (
                        patch(
                            "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                            return_value=dialog,
                        ),
                        patch.object(self.application, "quit") as quit_application,
                    ):
                        tray.open_pregeneration()
                        tray.dashboard.show_reading()
                        self.application.processEvents()
                        if action == "window":
                            tray.dashboard.close()
                        else:
                            tray.quit_action.trigger()
                        self.application.processEvents()
                        quit_application.assert_called_once()
                        self.assertIsNone(tray.pregeneration_dialog)
                finally:
                    tray.shutdown()
                    tray.dashboard.deleteLater()
                    tray.compact_controller.deleteLater()

    @contextmanager
    def _open_stories_for_quit(self, root):
        settings = AppSettings(keep_running_on_close=False)
        content = inspect_story_index(write_story_index(root / "content"))
        store = PregenerationJobStore(root / "jobs")
        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            settings,
            discovery=lambda: ContentDiscovery((content,)),
            job_store=store,
            voice_decisions=VoiceDecisionStore(root / "voices.json"),
            thread_pool=pool,
        )
        tray = TrayApplication(
            self.application,
            settings,
            controller_factory=Mock(
                return_value=Mock(is_ready=False, is_live_running=False)
            ),
        )
        try:
            with patch(
                "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                return_value=dialog,
            ):
                tray.open_pregeneration()
            tray.show_dashboard()
            dialog.selection_panel.header.checkbox.click()
            self.assertTrue(dialog.selected_story_ids())
            with patch.object(self.application, "quit") as quit_application:
                yield tray, dialog, store, content, pool, quit_application
        finally:
            tray.shutdown()
            tray.dashboard.deleteLater()
            tray.compact_controller.deleteLater()

    def test_cancelled_story_save_prompt_aborts_quit_and_allows_retry(self):
        for action in ("window", "tray"):
            with (
                self.subTest(action=action),
                TemporaryDirectory() as directory,
                self._open_stories_for_quit(Path(directory)) as session,
            ):
                tray, dialog, store, content, _, quit_application = session
                selection = dialog.selected_story_ids()
                request_quit = (
                    tray.dashboard.close
                    if action == "window"
                    else tray.quit_action.trigger
                )
                tray.dashboard.show_reading()
                with (
                    patch.object(
                        store, "save_selection", side_effect=OSError("Disk full")
                    ),
                    patch.object(
                        QMessageBox,
                        "question",
                        return_value=QMessageBox.StandardButton.Cancel,
                    ) as prompt,
                ):
                    request_quit()
                    self.application.processEvents()
                prompt.assert_called_once()
                quit_application.assert_not_called()
                self.assertTrue(dialog.isVisible())
                self.assertIs(tray.open_pregeneration(), dialog)
                self.assertEqual(dialog.selected_story_ids(), selection)

                self.assertTrue(dialog.cancel_button.isHidden())
                QTest.keyClick(dialog, Qt.Key.Key_Escape)
                self.assertIs(tray.pregeneration_dialog, dialog)
                quit_application.assert_not_called()
                with public_pocket_model_readiness():
                    tray.open_voice_previews()
                    self.assertIsNotNone(tray.narrator_dialog)
                    tray.narrator_dialog.reject()
                    self.application.processEvents()
                quit_application.assert_not_called()

                request_quit()
                request_quit()
                self.application.processEvents()
                self.assertIsNone(tray.pregeneration_dialog)
                self.assertEqual(store.selection_for_content(content), selection)
                quit_application.assert_called_once()

    def test_delayed_stories_veto_releases_quit_after_voice_matching_stops(self):
        for failure in ("save", "rollback"):
            with (
                self.subTest(failure=failure),
                TemporaryDirectory() as directory,
                self._open_stories_for_quit(Path(directory)) as session,
            ):
                tray, dialog, _, _, pool, quit_application = session
                dialog.continue_button.click()
                self.assertTrue(dialog.workflow.matching_voices)
                tray.quit_action.trigger()
                tray.dashboard.close()
                self.application.processEvents()
                self.assertTrue(dialog.voice_cancel_event.is_set())
                self.assertTrue(dialog.isVisible())
                quit_application.assert_not_called()
                with (
                    patch.object(
                        dialog.narrator,
                        "rollback_choice",
                        return_value=OSError("Cannot restore voices")
                        if failure == "rollback"
                        else None,
                    ),
                    patch.object(dialog.story_selection, "save", return_value=False),
                    patch.object(
                        QMessageBox,
                        "question",
                        return_value=QMessageBox.StandardButton.Cancel,
                    ) as prompt,
                ):
                    self._run_tasks(pool, 1)
                self.assertEqual(prompt.call_count, int(failure == "save"))
                quit_application.assert_not_called()
                self.assertIs(tray.open_pregeneration(), dialog)
                self.assertTrue(dialog.cancel_button.isEnabled())
                self.assertTrue(dialog.selection_panel.isVisible())
                tray.request_quit()
                self.application.processEvents()
                self.assertIsNone(tray.pregeneration_dialog)
                quit_application.assert_called_once()

    def test_embedded_escape_waits_for_voice_matching_and_quit_takes_priority(self):
        for quit_during_cancel in (False, True):
            with (
                self.subTest(quit=quit_during_cancel),
                TemporaryDirectory() as directory,
                self._open_stories_for_quit(Path(directory)) as session,
            ):
                tray, dialog, _, _, pool, quit_application = session
                selected = dialog.selected_story_ids()
                dialog.continue_button.click()
                self.assertTrue(dialog.workflow.matching_voices)
                QTest.keyClick(dialog, Qt.Key.Key_Escape)
                self.assertTrue(dialog.voice_cancel_event.is_set())
                self.assertFalse(dialog.cancel_button.isEnabled())
                if quit_during_cancel:
                    tray.request_quit()
                quit_application.assert_not_called()
                self.assertIs(tray.pregeneration_dialog, dialog)
                self._run_tasks(pool, 1)
                if quit_during_cancel:
                    self.assertIsNone(tray.pregeneration_dialog)
                    quit_application.assert_called_once()
                else:
                    self.assertIs(tray.pregeneration_dialog, dialog)
                    self.assertTrue(dialog.selection_panel.isVisible())
                    self.assertEqual(dialog.selected_story_ids(), selected)
                    self.assertTrue(dialog.cancel_button.isHidden())
                    quit_application.assert_not_called()

    def test_quit_waits_for_voice_cleanup_then_finishes_idle_stories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pool = ManualThreadPool()
            previews = Mock()
            narrator = GameNarratorDialog(
                AppSettings(), preview_service=previews, player=Mock(), thread_pool=pool
            )
            preparation = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_decisions=VoiceDecisionStore(root / "voices.json"),
                thread_pool=ManualThreadPool(),
            )
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(
                    return_value=Mock(is_ready=False, is_live_running=False)
                ),
            )
            try:
                with (
                    public_pocket_model_readiness(),
                    patch(
                        "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                        return_value=preparation,
                    ),
                    patch(
                        "vntts.game_narrator_ui.GameNarratorDialog",
                        return_value=narrator,
                    ),
                    patch.object(self.application, "quit") as quit_application,
                ):
                    tray.open_pregeneration()
                    tray.open_voice_previews()
                    self.assertIs(tray.narrator_dialog, narrator)
                    narrator._choose("preset", "preset:alba")
                    narrator.voice_panel.a_play.click()
                    self.assertTrue(narrator.voice_panel.active)
                    tray.dashboard.show_reading()
                    tray.quit_action.trigger()
                    quit_application.assert_not_called()
                    self.assertTrue(narrator.cancellation.is_set())
                    pool.tasks.pop(0).run()
                    self.application.processEvents()
                    previews.close.assert_called()
                    quit_application.assert_called_once()
                    self.assertIsNone(tray.narrator_dialog)
                    self.assertIsNone(tray.pregeneration_dialog)
            finally:
                tray.shutdown()
                tray.dashboard.deleteLater()
                tray.compact_controller.deleteLater()

    def test_cancelled_discovery_can_finish_after_its_ui_is_deleted(self):
        pool = ManualThreadPool()
        runner = LatestTaskRunner(thread_pool=pool)
        received = []
        runner.finished.connect(lambda result, error: received.append(result))
        runner.start(lambda: "obsolete result")
        runner.cancel()
        runner.deleteLater()
        QCoreApplication.sendPostedEvents(runner, QEvent.Type.DeferredDelete)
        with patch("vntts.async_ui.record_background_operation") as timing:
            pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertEqual(received, [])
        self.assertEqual(timing.call_args.args[0], "<lambda>")
        self.assertEqual(timing.call_args.args[2], "complete")

    def test_submission_failure_publishes_once_and_allows_retry(self):
        pool = ManualThreadPool()
        runner = LatestTaskRunner(thread_pool=pool)
        self.addCleanup(runner.deleteLater)
        received = []
        activity = []
        runner.finished.connect(lambda result, error: received.append((result, error)))
        runner.activeChanged.connect(activity.append)
        operation = Mock(return_value="retried")
        failure = RuntimeError("pool unavailable")

        with patch.object(pool, "start", side_effect=failure):
            failed_serial = runner.start(operation)
        self.application.processEvents()

        self.assertFalse(runner.active)
        self.assertEqual(activity, [True, False])
        self.assertEqual(len(received), 1)
        self.assertIsNone(received[0][0])
        self.assertIs(received[0][1], failure)
        operation.assert_not_called()
        self.assertEqual(pool.tasks, [])

        retry_serial = runner.start(operation)
        self.assertGreater(retry_serial, failed_serial)
        self.assertTrue(runner.active)
        pool.run_next()
        self.application.processEvents()

        operation.assert_called_once_with()
        self.assertEqual(received, [(None, failure), ("retried", None)])
        self.assertEqual(activity, [True, False, True, False])
        self.assertFalse(runner.active)

    def test_deleted_thread_pool_reports_submission_failure_without_running_work(self):
        pool = QThreadPool()
        runner = LatestTaskRunner(thread_pool=pool)
        self.addCleanup(runner.deleteLater)
        received = []
        runner.finished.connect(lambda result, error: received.append((result, error)))
        pool.deleteLater()
        QCoreApplication.sendPostedEvents(pool, QEvent.Type.DeferredDelete)
        operation = Mock()

        runner.start(operation)
        self.application.processEvents()

        operation.assert_not_called()
        self.assertFalse(runner.active)
        self.assertEqual(len(received), 1)
        self.assertIsNone(received[0][0])
        self.assertIsInstance(received[0][1], RuntimeError)

    def test_older_submission_failure_preserves_reentrant_newer_launch(self):
        pool = ManualThreadPool()
        runner = LatestTaskRunner(thread_pool=pool)
        self.addCleanup(runner.deleteLater)
        received = []
        runner.finished.connect(lambda result, error: received.append((result, error)))
        old_operation = Mock()
        new_operation = Mock(return_value="new")
        replacement_started = False

        def start_replacement(active):
            nonlocal replacement_started
            if active and not replacement_started:
                replacement_started = True
                runner.start(new_operation)

        def submit(task):
            if task.serial == 1:
                raise RuntimeError("old submission refused")
            pool.tasks.append(task)

        runner.activeChanged.connect(start_replacement)
        with patch.object(pool, "start", side_effect=submit):
            runner.start(old_operation)
        self.application.processEvents()

        self.assertTrue(runner.active)
        self.assertEqual(received, [])
        old_operation.assert_not_called()
        new_operation.assert_not_called()
        self.assertEqual(len(pool.tasks), 1)
        pool.run_next()
        self.application.processEvents()

        old_operation.assert_not_called()
        new_operation.assert_called_once_with()
        self.assertEqual(received, [("new", None)])
        self.assertFalse(runner.active)

    def test_reentrant_restart_drops_completed_task_result(self):
        pool = ManualThreadPool()
        runner = LatestTaskRunner(thread_pool=pool)
        received = []
        replacement_started = False

        def restart_when_idle(active):
            nonlocal replacement_started
            if not active and not replacement_started:
                replacement_started = True
                runner.start(lambda: "new")

        runner.activeChanged.connect(restart_when_idle)
        runner.finished.connect(lambda result, _error: received.append(result))
        runner.start(lambda: "old")
        pool.tasks.pop(0).run()
        self.application.processEvents()

        self.assertTrue(runner.active)
        self.assertEqual(received, [])

        pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertEqual(received, ["new"])

    def test_worker_reports_one_timing_and_completion_on_success_or_failure(self):
        for failure in (None, ValueError("Cannot capture")):
            with self.subTest(failure=failure):
                pool = ManualThreadPool()
                runner = LatestTaskRunner(thread_pool=pool)
                received = []
                runner.finished.connect(
                    lambda result, error: received.append((result, error))
                )

                def capture(value, *, suffix):
                    if failure is not None:
                        raise failure
                    return value + suffix

                runner.start(capture, "Capt", suffix="ured")
                with (
                    patch("vntts.async_ui.perf_counter", side_effect=(1.0, 1.25)),
                    patch("vntts.async_ui.record_background_operation") as timing,
                ):
                    pool.tasks.pop().run()
                self.application.processEvents()
                self.assertEqual(
                    received, [(None if failure is not None else "Captured", failure)]
                )
                timing.assert_called_once_with(
                    "capture",
                    250.0,
                    "failed" if failure is not None else "complete",
                    **(
                        {
                            "error_type": "ValueError",
                            "reason": "ValueError: Invalid operation data",
                        }
                        if failure is not None
                        else {}
                    ),
                )
                self.assertFalse(runner.active)
                runner.deleteLater()

    def test_reentrant_start_keeps_each_task_launch_identity(self):
        pool = ManualThreadPool()
        runner = LatestTaskRunner(thread_pool=pool)
        received = []
        replacement_started = False

        def start_replacement(active):
            nonlocal replacement_started
            if active and not replacement_started:
                replacement_started = True
                runner.start(lambda: "new")

        runner.activeChanged.connect(start_replacement)
        runner.finished.connect(lambda result, _error: received.append(result))
        runner.start(lambda: "old")
        pool.tasks.pop(1).run()
        self.application.processEvents()

        self.assertTrue(runner.active)
        self.assertEqual(received, [])

        pool.tasks.pop(0).run()
        self.application.processEvents()
        self.assertEqual(received, ["new"])

    def test_embedded_preparation_keeps_work_on_navigation_and_waits_before_quit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
                voice_decisions=VoiceDecisionStore(root / "voices.json"),
            )
            controller = Mock(is_ready=False, is_live_running=False)
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
            )
            with (
                patch(
                    "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                    return_value=dialog,
                ),
                patch("vntts.app.check_audio_runtime"),
            ):
                tray.open_pregeneration()
                dialog.selection_panel.header.checkbox.click()
                dialog.continue_button.click()
                self.assertTrue(dialog.has_pending_work())
                tray.dashboard.show_reading()
                self.assertIs(tray.open_pregeneration(), dialog)
                tray.prepare_reading()
                self.assertIsNotNone(tray.reading_setup.wizard)
                self.assertTrue(dialog.has_pending_work())
                tray.reading_setup.wizard.reject()
                self.application.processEvents()
                controller.start.assert_not_called()
                with patch.object(self.application, "quit") as quit_application:
                    tray.quit_action.trigger()
                    quit_application.assert_not_called()
                    self.assertTrue(dialog.voice_cancel_event.is_set())
                    pool.tasks.pop(0).run()
                    self.application.processEvents()
                    quit_application.assert_called_once()
                self.assertIsNone(tray.pregeneration_dialog)
            tray.shutdown()

    def test_empty_stories_open_source_menu_once_and_offer_import(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.model_download_ui.ModelSetup.ready_models", return_value={}),
        ):
            importer = Mock()
            importer.availability.return_value = Mock(available=True, message="Ready")
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                importer=importer,
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            self.addCleanup(dialog.close)
            dialog.resize(900, 690)
            with patch.object(
                dialog.selection_panel.game_source_menu,
                "popup",
                wraps=dialog.selection_panel.game_source_menu.popup,
            ) as popup:
                popup.assert_not_called()
                dialog.show()
                self.application.processEvents()
                popup.assert_called_once()
                self.assertTrue(dialog.selection_panel.game_source_menu.isVisible())
                self.assertEqual(
                    dialog.selection_panel.game_source_button.text(), "Choose game..."
                )
                self.assertTrue(
                    dialog.selection_panel.game_source_button.isVisibleTo(dialog)
                )
                self.assertTrue(dialog.selection_panel.source_summary.isHidden())
                self.assertTrue(dialog.selection_panel.refresh_sources.isHidden())
                self.assertTrue(
                    dialog.selection_panel.engine_controls.isVisibleTo(dialog)
                )
                self.assertIn("Add model", dialog.selection_panel.models_button.text())
                self.assertTrue(dialog.continue_button.isHidden())
                self.assertTrue(dialog.selection_panel.story_browser.isHidden())
                self.assertTrue(dialog.selection_panel.notice_scroll.isHidden())
                for action in (
                    dialog.selection_panel.detect_game_action,
                    dialog.selection_panel.import_game_folder_action,
                    dialog.selection_panel.import_index_action,
                ):
                    self.assertIn(
                        action, dialog.selection_panel.game_source_menu.actions()
                    )
                    self.assertTrue(action.isEnabled())
                    self.assertTrue(action.isVisible())
                QTest.keyClick(
                    dialog.selection_panel.game_source_menu, Qt.Key.Key_Escape
                )
                self.assertFalse(dialog.selection_panel.game_source_menu.isVisible())
                dialog.hide()
                dialog.show()
                self.application.processEvents()
                popup.assert_called_once()
                self.assertFalse(dialog.selection_panel.game_source_menu.isVisible())
            with patch(
                "vntts.pregeneration.ui.game_sources.QFileDialog.getOpenFileName",
                return_value=("", ""),
            ) as choose_index:
                dialog.selection_panel.import_index_action.trigger()
                choose_index.assert_called_once()
            dialog.close()

    def test_import_over_existing_content_keeps_progress_and_cancel_visible(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            importer = Mock()
            importer.availability.return_value = Mock(available=True, message="Ready")
            importer.import_installed.return_value = content
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                importer=importer,
                thread_pool=pool,
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            dialog.sources.import_installed_game()
            self.application.processEvents()
            self.assertIs(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertTrue(dialog.sources.discovery_panel.isVisibleTo(dialog))
            self.assertTrue(dialog.selection_panel.isHidden())
            self.assertTrue(dialog.cancel_button.isVisibleTo(dialog))
            self.assertTrue(dialog.cancel_button.isEnabled())
            self.assertEqual(dialog.cancel_button.text(), "Cancel import")
            pool.tasks.pop(0).run()
            self.application.processEvents()
            self.assertIsNot(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertTrue(dialog.selection_panel.isVisibleTo(dialog))
            dialog.close()

    def test_story_table_grows_with_window_and_sources_are_meaningful(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.selection_panel.header.checkbox.click()
            dialog.resize(900, 600)
            with patch.object(
                dialog.selection_panel.game_source_menu, "popup"
            ) as popup:
                dialog.show()
                self.application.processEvents()
                popup.assert_not_called()
            self.assertTrue(
                dialog.selection_panel.game_source_button.isVisibleTo(dialog)
            )
            self.assertIn(
                content.display_name, dialog.selection_panel.game_source_button.text()
            )
            self.assertIn("2 stories", dialog.selection_panel.source_summary.text())
            self.assertEqual(dialog.selection_panel.refresh_sources.text(), "")
            self.assertTrue(dialog.selection_panel.refresh_sources.accessibleName())
            self.assertTrue(dialog.selection_panel.refresh_sources.isVisibleTo(dialog))
            self.assertTrue(dialog.selection_panel.engine_controls.isVisibleTo(dialog))
            self.application.processEvents()
            initial_height = dialog.selection_panel.stories.height()
            dialog.resize(900, 950)
            self.application.processEvents()
            self.assertGreater(dialog.selection_panel.stories.height(), initial_height)
            self.assertTrue(dialog.selection_panel.stories.isVisibleTo(dialog))
            other = replace(content, story_index_sha256="f" * 64, game="Other game")
            dialog.sources.apply_discovery(ContentDiscovery((content, other)))
            self.assertTrue(
                dialog.selection_panel.game_source_button.isVisibleTo(dialog)
            )
            self.assertEqual(
                [
                    action.data()
                    for action in dialog.selection_panel.game_source_menu.actions()
                    if action.data() is not None
                ],
                [content, other],
            )
            dialog.close()

    def test_story_refresh_preserves_table_scroll_and_focus(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = inspect_story_index(write_story_index(root / "content"))
            content = replace(
                original,
                selections=tuple(
                    replace(
                        original.selections[0],
                        selection_id=f"story-{index}",
                        title=f"Story {index}",
                        parent_story_id=None,
                    )
                    for index in range(60)
                ),
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.selection_panel.header.checkbox.click()
            dialog.resize(850, 600)
            dialog.show()
            dialog.selection_panel.stories.expandAll()
            self.application.processEvents()
            dialog.selection_panel.stories.setCurrentRow(40)
            dialog.selection_panel.stories.scrollToItem(
                dialog.selection_panel.stories.item(40)
            )
            dialog.selection_panel.stories.setFocus()
            self.application.processEvents()
            tree_position = dialog.selection_panel.stories.verticalScrollBar().value()
            dialog.sources.refresh()
            self.application.processEvents()
            self.assertEqual(
                dialog.selection_panel.stories.current_story_item().data(
                    0, Qt.ItemDataRole.UserRole
                ),
                "story-40",
            )
            self.assertEqual(
                dialog.selection_panel.stories.verticalScrollBar().value(),
                tree_position,
            )
            self.assertTrue(dialog.selection_panel.stories.hasFocus())
            dialog.close()

    def test_missing_moss_narrator_is_requested_before_input_preparation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            library = VoiceLibrary(root / "voice-library")
            settings = AppSettings(speech_backend="moss-tts")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                settings,
                manifest_path=write_manifest(root / "voices"),
            )
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                game_narrator_chooser=Mock(),
                voice_library=library,
            )
            self.addCleanup(dialog.deleteLater)
            dialog._job = job

            with patch.object(dialog, "_start_generation_input") as start_input:
                dialog._voice_plan_finished(plan, None)

            start_input.assert_not_called()
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertIn(
                "Choose a narrator in Voices",
                dialog.voice_confirmation.status.toPlainText(),
            )

    def test_character_route_opens_editor_and_saved_choice_invalidates_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            manifest = write_manifest(root / "voices")
            write_voice_references(manifest)
            settings = AppSettings(voice_manifest=str(manifest))
            chooser = Mock(return_value=None)
            player = Mock()
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                game_narrator_chooser=chooser,
                preview_player=player,
                thread_pool=pool,
            )
            self.assertFalse(
                dialog.voice_confirmation.inspect_character_voice.isEnabled()
            )
            dialog.selection_panel.header.checkbox.click()
            dialog.continue_button.click()
            for _ in range(2):
                pool.tasks.pop(0).run()
                self.application.processEvents()
            plan = dialog.voice_plan()
            # This UI check uses a distinct target; persistence is covered by
            # the imported-character save/reload/planning regression.
            plan = replace(
                plan,
                groups=tuple(
                    replace(group, character="Aderyn", routing_role="Aderyn")
                    if group.character == "Rhiannon"
                    else group
                    for group in plan.groups
                ),
            )
            dialog.voices.plan = plan
            dialog.character_voices.render_routes()
            for row in range(dialog.voice_confirmation.routes.count()):
                if (
                    dialog.voice_confirmation.routes.item(row).data(
                        Qt.ItemDataRole.UserRole
                    )
                    == "Aderyn"
                ):
                    dialog.voice_confirmation.routes.setCurrentRow(row)
                    break
            dialog.character_voices.render_routes()
            dialog.voice_confirmation.inspect_character_voice.click()
            chooser.assert_called_once_with(settings, dialog, character="Aderyn")
            player.stop.assert_called()
            self.assertIs(dialog.voice_plan(), plan)
            self.assertIs(dialog.settings, settings)

            def save_aderyn(*_args, **_kwargs):
                remember_voice_binding(
                    self._voice_library,
                    CharacterVoiceRegistry.from_file(manifest),
                    "Aderyn",
                    "character:rhiannon",
                )
                return settings

            chooser.side_effect = save_aderyn
            dialog.voice_confirmation.inspect_character_voice.click()
            self.assertIs(dialog.settings, settings)
            self.assertIsNone(dialog.voice_plan())
            self.assertTrue(dialog.voice_confirmation.isHidden())
            self.assertTrue(dialog.workflow.matching_voices)
            self.assertFalse(dialog.continue_button.isEnabled())
            for _ in range(2):
                pool.tasks.pop(0).run()
                self.application.processEvents()
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertEqual(dialog.step.text(), "Choose voices")
            dialog.reject()
            dialog.deleteLater()

    def test_shared_voice_save_replans_selected_stories_with_the_saved_engine(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog, pool, selected = self._shared_voice_replan_dialog(root)
            dialog.selection_panel.header.checkbox.click()
            stories = dialog.selected_story_ids()
            dialog.continue_button.click()
            self._run_tasks(pool)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.selection_panel.stories.isEnabled())
            old_input = dialog.generation_input()

            dialog.show()
            self.application.processEvents()
            self.assertTrue(dialog.voice_confirmation.confirmed_narrator.isVisible())
            self.assertTrue(
                dialog.voice_confirmation.edit_confirmed_narrator.isVisible()
            )
            dialog.voice_confirmation.edit_confirmed_narrator.click()

            self.assertIs(dialog.settings, selected)
            self.assertEqual(dialog.selected_story_ids(), stories)
            self.assertFalse(dialog.selection_panel.stories.isEnabled())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertIsNone(dialog.generation_input())
            self.assertIsNone(dialog.voice_plan())
            self.assertFalse(dialog.workflow.awaiting_confirmation)
            self.assertTrue(dialog.voice_confirmation.isHidden())
            self.assertEqual(dialog.step.text(), "Choose voices")
            self.assertEqual(
                dialog.selection_panel.engine_choice.currentData(), "moss-tts"
            )
            self.assertEqual(
                dialog.selection_panel.engine_choice.currentText(),
                "MOSS selected-model.gguf",
            )
            self.assertEqual(dialog.settings.offline_tts_model, "selected-model.gguf")

            dialog.continue_button.click()
            self._run_tasks(pool)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertEqual(dialog.voice_plan().synthesis_backend, "moss-tts")
            self.assertEqual(dialog.voice_plan().synthesis_model, "selected-model.gguf")
            self.assertNotEqual(dialog.generation_input().identity, old_input.identity)
            self.assertTrue(old_input.directory.exists())
            self.assertTrue(dialog.voice_confirmation.narrator_controls.isHidden())
            self.assertFalse(dialog.selection_panel.engine_controls.isHidden())
            self.assertFalse(dialog.selection_panel.engine_choice.isEnabled())
            dialog.reject()
            dialog.deleteLater()

    def test_generation_configuration_remains_visible_and_locked_during_work(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            settings = AppSettings()
            self._voice_library.select(
                "Narrator", route="voice", source_id="character:centurion"
            )
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                generator=Mock(),
                thread_pool=ManualThreadPool(),
            )
            dialog.selection_panel.engine_choice.setCurrentIndex(
                dialog.selection_panel.engine_choice.findData("moss-tts")
            )
            dialog.apply_narrator_settings(
                dialog.settings.updated(offline_tts_model="selected-model.gguf")
            )
            self.assertEqual(dialog.settings.offline_tts_model, "selected-model.gguf")
            self.assertEqual(settings.speech_backend, "pocket-tts")
            dialog.selection_panel.header.checkbox.click()
            self.assertIn(
                "Stories:", plain_label_text(dialog.progress_panel.story_context)
            )
            dialog._set_import_controls(False)
            dialog.selection_panel.hide()
            dialog._generation_input = Mock(ready_items=2, progress_items=2)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            dialog.progress.timer.stop()
            dialog.show()
            self.application.processEvents()
            self.assertFalse(dialog.progress_panel.configuration.isVisibleTo(dialog))
            self.assertTrue(dialog.progress_panel.details_toggle.isVisibleTo(dialog))
            dialog.progress_panel.details_toggle.click()
            self.application.processEvents()
            self.assertTrue(dialog.progress_panel.configuration.isVisibleTo(dialog))
            self.assertFalse(dialog.progress_panel.story_context.isVisibleTo(dialog))
            self.assertFalse(dialog.selection_panel.engine_choice.isEnabled())
            self.assertIn(
                "Centurion", plain_label_text(dialog.progress_panel.configuration)
            )
            self.assertIn(
                "Model:", plain_label_text(dialog.progress_panel.configuration)
            )
            self.assertIn(
                "Source:", plain_label_text(dialog.progress_panel.story_context)
            )
            self.assertTrue(
                dialog.progress_panel.copy_configuration.isVisibleTo(dialog)
            )
            dialog.progress_panel.copy_configuration.click()
            self.assertIn(
                "Model: selected-model.gguf", self.application.clipboard().text()
            )
            self.assertIn(str(content.story_index), self.application.clipboard().text())
            self._voice_library.select(
                "Narrator", route="voice", source_id="preset:marius"
            )
            dialog.progress_panel.copy_configuration.click()
            self.assertIn("Centurion", self.application.clipboard().text())
            self.assertNotIn("Marius", self.application.clipboard().text())
            dialog._show_waiting_phase(
                "Saving offline audio", "Saving the pack", "Finished lines are saved."
            )
            self.assertIn(
                "Centurion", plain_label_text(dialog.progress_panel.configuration)
            )
            dialog.progress_panel.copy_configuration.click()
            self.assertIn("Centurion", self.application.clipboard().text())
            self.assertNotIn("Marius", self.application.clipboard().text())
            dialog.workflow.finish()
            dialog.progress.stop()
            dialog.reject()
            dialog.deleteLater()

    def test_unsupported_engine_stays_blocked_after_discovery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(speech_backend="coqui-xtts"),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            dialog.selection_panel.header.checkbox.click()
            dialog.sources._set_loading(False)
            self.assertFalse(dialog.continue_button.isEnabled())
            dialog._save_selection()
            self.assertIsNone(dialog.job())
            self.assertIn(
                "Accept the XTTS model terms",
                plain_label_text(dialog.selection_panel.status),
            )
            dialog.selection_panel.engine_choice.setCurrentIndex(
                dialog.selection_panel.engine_choice.findData("pocket-tts")
            )
            if (
                dialog.selection_panel.header.checkbox.checkState()
                != Qt.CheckState.Checked
            ):
                dialog.selection_panel.header.checkbox.click()
            self.assertTrue(dialog.continue_button.isEnabled())
            dialog.reject()
            dialog.deleteLater()

    def _assert_initial_voice_confirmation(self, dialog, portraits):
        self.assertTrue(dialog.workflow.awaiting_confirmation)
        self.assertTrue(
            dialog.voice_confirmation.generation_estimate.isVisibleTo(
                dialog.voice_confirmation
            )
        )
        self.assertIn(
            "To generate",
            [
                label.text()
                for label in dialog.voice_confirmation.generation_estimate.findChildren(
                    QLabel
                )
            ],
        )
        self.assertTrue(
            all(
                not dialog.voice_confirmation.routes.item(index)
                .data(Qt.ItemDataRole.AccessibleTextRole)
                .startswith("Narrator ->")
                for index in range(dialog.voice_confirmation.routes.count())
            )
        )
        self.assertEqual(
            dialog.voice_confirmation.routes.count(),
            sum(group.character != "Narrator" for group in dialog.voices.plan.groups),
        )

        def role_icons():
            routes = dialog.voice_confirmation.routes
            icons = {}
            for index in range(routes.count()):
                item = routes.item(index)
                self.assertFalse(item.icon().isNull())
                icons[item.data(Qt.ItemDataRole.UserRole)] = (
                    item.icon().pixmap(routes.iconSize()).toImage()
                )
            return icons

        before = role_icons()
        (portraits / "10.png").unlink()
        dialog.character_voices.render_routes()
        after = role_icons()
        self.assertNotEqual(before["Rhiannon"], after["Rhiannon"])
        self.assertEqual(before["Hotelier"], after["Hotelier"])
        self.assertEqual(dialog.step.text(), "Choose voices")
        self.assertEqual(
            dialog.selection_panel.engine_choice.currentData(), "pocket-tts"
        )
        self.assertIn(
            "Pocket TTS", dialog.voice_confirmation.confirmed_narrator.toolTip()
        )
        self.assertFalse(dialog.audition_service._closed)
        self.assertEqual(dialog.continue_button.text(), "Generate audio")
        self.assertFalse(dialog.audio_run.runner.active)

    def test_game_narrator_and_routes_are_confirmed_before_generation(self):
        readiness = self.enterContext(pocket_model_readiness(False))
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            portraits = root / "content" / "portraits"
            portraits.mkdir()
            portrait = QPixmap(40, 80)
            portrait.fill()
            self.assertTrue(portrait.save(str(portraits / "10.png")))
            manifest = write_manifest(root / "voices")
            write_voice_references(manifest)
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(
                    voice_manifest=str(manifest),
                ),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )

            dialog.selection_panel.header.checkbox.click()
            dialog.continue_button.click()
            pool.tasks.pop(0).run()
            self.application.processEvents()

            self.assertIs(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.voice_confirmation.isHidden())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertIsNone(dialog.generation_input())
            pool.tasks.pop(0).run()
            self.application.processEvents()

            self._assert_initial_voice_confirmation(dialog, portraits)
            choices = {
                dialog.voice_confirmation.narrator_choice.itemData(index)
                for index in range(dialog.voice_confirmation.narrator_choice.count())
            }
            self.assertNotIn("character:centurion", choices)
            self.assertIn("preset:alba", choices)
            readiness.return_value = True
            dialog.selection_panel.pocket_setup.refresh()
            self.assertEqual(dialog.continue_button.text(), "Apply voice changes")
            choices = {
                dialog.voice_confirmation.narrator_choice.itemData(index)
                for index in range(dialog.voice_confirmation.narrator_choice.count())
            }
            self.assertIn("character:centurion", choices)
            self.assertIn("character:rhiannon", choices)
            self.assertIn(
                "Rhiannon",
                " ".join(
                    dialog.voice_confirmation.routes.item(index).data(
                        Qt.ItemDataRole.AccessibleTextRole
                    )
                    for index in range(dialog.voice_confirmation.routes.count())
                ),
            )

            dialog.voice_confirmation.narrator_choice.setCurrentIndex(
                dialog.voice_confirmation.narrator_choice.findData(
                    "character:centurion"
                )
            )
            self.assertEqual(
                "Centurion", dialog.voice_confirmation.narrator_choice.currentText()
            )
            dialog.continue_button.click()
            self.assertTrue(pool.tasks)
            pool.tasks.pop(0).run()
            self.application.processEvents()
            pool.tasks.pop(0).run()
            self.application.processEvents()

            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertEqual(
                dialog.voice_confirmation.narrator_choice.currentText(), "Centurion"
            )
            narrator_groups = tuple(
                group
                for group in dialog.voices.plan.groups
                if group.route == "narrator"
            )
            self.assertTrue(narrator_groups)
            self.assertEqual(
                [group.source_character for group in narrator_groups],
                ["Centurion"] * len(narrator_groups),
            )
            self.assertFalse(dialog.input_runner.active)
            from vntts.voices import CharacterVoiceRegistry

            generation_input = dialog.input_store.materialize(
                dialog.job(), dialog.voice_plan()
            )
            narrator = CharacterVoiceRegistry.from_file(
                generation_input.voice_manifest
            ).resolve("Narrator")
            self.assertEqual(narrator.source_character, "Centurion")
            dialog.reject()

    @pocket_model_readiness(True)
    def test_moss_confirmation_ignores_pocket_permission_and_stops_preview(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            manifest = write_manifest(root / "voices")
            write_voice_references(manifest)
            remember_voice_binding(
                self._voice_library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
                method="manual",
            )
            pool = ManualThreadPool()
            player = Mock()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(
                    speech_backend="moss-tts",
                    voice_manifest=str(manifest),
                ),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
                preview_player=player,
            )
            dialog.selection_panel.header.checkbox.click()
            dialog.continue_button.click()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            self.assertTrue(
                dialog.workflow.awaiting_confirmation,
                dialog.progress_panel.resume_status.text(),
            )
            self.assertFalse(dialog.audition_service._closed)
            player.reset_mock()
            dialog.continue_button.click()
            self.assertTrue(
                dialog.workflow.stage is PreparationStage.GENERATING,
                dialog.progress_panel.resume_status.text(),
            )
            self.assertFalse(dialog.workflow.matching_voices)
            player.stop.assert_called()
            self.assertFalse(dialog.audition_service._closed)
            dialog.reject()
            player.reset_mock()
            dialog.reject()
            player.stop.assert_called()

    def test_broken_manifest_after_model_setup_returns_to_retry(self):
        readiness = self.enterContext(pocket_model_readiness(False))
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            manifest = write_manifest(root / "voices")
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(voice_manifest=str(manifest)),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            dialog.selection_panel.header.checkbox.click()
            dialog.continue_button.click()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            Path(dialog.voices.plan.voice_manifest).write_text(
                "broken", encoding="utf-8"
            )
            readiness.return_value = True
            dialog.selection_panel.pocket_setup.refresh()
            self.assertFalse(dialog.workflow.awaiting_confirmation)
            self.assertTrue(dialog.selection_panel.isVisibleTo(dialog))
            self.assertFalse(dialog.voice_confirmation.narrator_choice.signalsBlocked())
            self.assertIn("Unable to show", dialog.selection_panel.status.text())
            self.assertFalse(pool.tasks)
            dialog.reject()

    def test_failed_candidate_import_does_not_silently_assign_narrator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            importer = Mock()
            importer.prepare_source_audio_semantics.return_value = None
            importer.prepare_voice_candidates.side_effect = GameContentImportError(
                "Voice catalog is broken"
            )
            importer.availability.return_value = Mock(
                available=True, message="Available"
            )
            plans = Mock()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                importer=importer,
                voice_plan_store=plans,
            )
            self.addCleanup(dialog.reject)
            job = jobs.create_or_resume(content, ("story",))
            with patch(
                "vntts.pregeneration.jobs.planning.find_default_voice_manifest",
                return_value=None,
            ):
                with self.assertRaisesRegex(
                    GameContentImportError, "Voice catalog is broken"
                ):
                    dialog.voice_planner.create(
                        job, dialog.settings, dialog.voice_cancel_event
                    )
            plans.create.assert_not_called()

    def test_prepared_candidates_are_reused_only_for_the_same_selection(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            importer = Mock()
            importer.prepare_source_audio_semantics.return_value = None
            importer.availability.return_value = Mock(
                available=True, message="Available"
            )
            importer.prepare_voice_candidates.side_effect = (
                root / "first.json",
                root / "second.json",
            )
            plans = Mock()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                importer=importer,
                voice_plan_store=plans,
            )
            first = jobs.create_or_resume(content, ("main-1",))
            second = jobs.create_or_resume(content, ("rhiannon",))
            with (
                patch(
                    "vntts.pregeneration.jobs.planning.find_default_voice_manifest",
                    return_value=None,
                ),
                patch(
                    "vntts.pregeneration.jobs.planning.player_voice_catalog_is_current",
                    return_value=True,
                ),
            ):
                dialog.voice_planner.create(
                    first, dialog.settings, dialog.voice_cancel_event
                )
                dialog.voice_planner.create(
                    first, dialog.settings, dialog.voice_cancel_event
                )
                dialog.voice_planner.create(
                    second, dialog.settings, dialog.voice_cancel_event
                )
            self.assertEqual(importer.prepare_voice_candidates.call_count, 2)
            self.assertEqual(
                plans.create.call_args.kwargs["manifest_path"], root / "second.json"
            )
            dialog.reject()

    def test_rematching_migrates_stale_semantics_when_semantic_flag_is_disabled(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            importer, plans = Mock(), Mock()
            importer.availability.return_value = Mock(
                available=True, message="Available"
            )
            importer.prepare_source_audio_semantics.return_value = None
            importer.prepare_voice_candidates.return_value = None
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                importer=importer,
                voice_plan_store=plans,
            )
            self.addCleanup(dialog.reject)
            job = jobs.create_or_resume(content, ("story",))
            with patch(
                "vntts.pregeneration.jobs.planning.source_audio_semantics_need_migration",
                return_value=True,
            ):
                dialog.voice_planner.create(
                    job,
                    dialog.settings,
                    dialog.voice_cancel_event,
                    semantic_enabled=False,
                )
            importer.prepare_source_audio_semantics.assert_called_once()
            plans.create.assert_called_once()

    def _prepared_synthetic_live_fallback_pack(self, root, *, story=None):
        content = inspect_story_index(story or write_story_index(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        decisions = VoiceDecisionStore(root / "voice-decisions.json")
        voices = VoicePlanStore(jobs, decisions=decisions)
        inputs = PregenerationInputStore(jobs)
        generator = InProcessPocketGenerator()
        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            voice_plan_store=voices,
            input_store=inputs,
            generator=generator,
            recovery=OfflineRecoveryWorker(generator),
            thread_pool=pool,
        )
        visible_text = [
            dialog.selection_panel.status.text(),
            dialog.progress_panel.resume_status.text(),
        ]
        if dialog.selection_panel.header.checkbox.checkState() != Qt.CheckState.Checked:
            dialog.selection_panel.header.checkbox.click()
        dialog.continue_button.click()
        for _step in range(12):
            if dialog.pack_result() is not None:
                break
            if dialog.workflow.awaiting_confirmation:
                self.assertEqual(dialog.continue_button.text(), "Generate audio")
                dialog.continue_button.click()
            self.assertTrue(
                pool.tasks,
                f"step {_step}: {dialog.progress_panel.resume_status.text()}",
            )
            pool.tasks.pop(0).run()
            self.application.processEvents()
            visible_text.extend(
                (
                    dialog.selection_panel.status.text(),
                    dialog.progress_panel.resume_status.text(),
                    dialog.cancel_button.text(),
                )
            )
        self.assertIsNotNone(dialog.pack_result())
        return content, jobs, dialog, generator, visible_text

    def test_audio_cleanup_keeps_inputs_and_cast_for_the_next_generation(self):
        from vntts.storage import (
            apply_pending_cleanup,
            inspect_storage,
            schedule_cleanup,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "data"
            self.enterContext(
                patch(
                    "vntts.application_directories.default_data_directory",
                    return_value=root,
                )
            )
            content, jobs, dialog, *_ = self._prepared_synthetic_live_fallback_pack(
                root / "pregeneration"
            )
            job = dialog.job()
            source = dialog.progress_panel.failures.generation_input
            dialog.reject()
            self.addCleanup(dialog.deleteLater)
            report = inspect_storage(root)
            item = next(i for i in report.items if i.key == job.job_id)
            self.assertIn("Main Story 1 · The Storm", item.contents)
            self.assertIn("Rhiannon · The Wandering Child", item.contents)
            saved_files = {
                p: p.read_bytes()
                for p in (source.voice_manifest, source.queue, source.story_index)
            }
            schedule_cleanup(report, {job.job_id})
            self.assertTrue(jobs.published_packs(job))
            self.assertTrue(jobs.prepared_story_ids(content))
            apply_pending_cleanup()
            self.assertFalse(source.output_directory.exists())
            self.assertFalse(jobs.published_packs(job))
            self.assertFalse(jobs.prepared_story_ids(content))
            self.assertEqual({p: p.read_bytes() for p in saved_files}, saved_files)
            _, _, reopened, *_ = self._prepared_synthetic_live_fallback_pack(
                root / "pregeneration"
            )
            self.addCleanup(reopened.deleteLater)
            self.assertEqual(reopened.job().job_id, job.job_id)
            self.assertTrue(jobs.published_packs(job))
            self.assertTrue(jobs.prepared_story_ids(content))
            reopened.reject()

    def test_restored_evidence_final_coverage_uses_prepared_input_not_job_estimate(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = write_story_index(root / "content")
            evidence = story.parent / "source-audio-semantic-evidence.json"
            payload = evidence.read_bytes()
            evidence.unlink()
            missing = inspect_story_index(story)
            jobs = PregenerationJobStore(root / "jobs")
            planned = jobs.create_or_resume(
                missing, (selection.selection_id for selection in missing.selections)
            )
            self.assertEqual(planned.estimate.original_audio_lines, 0)
            evidence.write_bytes(payload)
            selected = jobs.create_or_resume(
                jobs.selected_content(planned), planned.selected_story_ids
            )
            selected = replace(selected, estimate=planned.estimate)
            jobs.catalog.save_job(selected.to_document())
            content, _jobs, dialog, _generator, _visible = (
                self._prepared_synthetic_live_fallback_pack(root)
            )
            self.addCleanup(dialog.deleteLater)
            try:
                self.assertEqual(
                    content.story_index_sha256, selected.catalog_story_index_sha256
                )
                self.assertEqual(dialog.job().job_id, selected.job_id)
                self.assertEqual(dialog.job().estimate.original_audio_lines, 0)
                self.assertEqual(dialog.job().status, "prepared")
                self.assertEqual(
                    dialog.progress_panel.results_summary.counts["Game audio"], 1
                )
            finally:
                dialog.reject()

    def _assert_player_facing_preparation_copy(self, visible_text):
        player_copy = " ".join(visible_text).casefold()
        for authoring_term in (
            "workspace",
            "queue id",
            "manifest",
            "checksum",
            "seed",
            "per-line review",
        ):
            self.assertNotIn(authoring_term, player_copy)

    def test_generation_results_leave_reading_configuration_intact(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _content, _jobs, dialog, generator, visible_text = (
                self._prepared_synthetic_live_fallback_pack(root)
            )
            self.assertTrue(dialog.continue_button.isHidden())
            self.assertTrue(dialog.progress_panel.bar.isHidden())
            self.assertTrue(generator.rendered)
            self.assertEqual(dialog.voice_plan().audition_count, 0)
            self.assertEqual(dialog.recovery_result().live_fallbacks, 1)
            self.assertEqual(dialog.pack_result().approved, 1)
            self.assertEqual(dialog.pack_result().live_fallbacks, 1)
            self._assert_player_facing_preparation_copy(visible_text)
            controller = Mock(is_ready=False)
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
            )
            with patch(
                "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                return_value=dialog,
            ):
                self.assertIs(tray.open_pregeneration(), dialog)
                self.assertFalse(dialog.isWindow())
                controller.apply_settings.reset_mock()
                dialog.cancel_button.click()
                self.assertIs(tray.pregeneration_dialog, dialog)
                self.assertIs(tray.dashboard.stories_stack.currentWidget(), dialog)
                self.assertTrue(dialog.selection_panel.isVisibleTo(dialog))
                self.assertIsNone(dialog.pack_result())
                controller.apply_settings.assert_not_called()
            self.assertIsNone(tray._runtime_settings().game_pack)
            controller.start.assert_not_called()
            tray.shutdown()

    def test_legacy_pack_is_indexed_once_before_any_selection_and_survives_restart(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, jobs, prepared, *_ = self._prepared_synthetic_live_fallback_pack(root)
        pack = prepared.pack_result()
        prepared.reject()
        self.addCleanup(prepared.deleteLater)
        jobs.save_selection(content, ())
        # Reopen through the lazy story catalogue used for large games.
        with (
            patch("vntts.reading.content.story_index.story_catalog_minimum_bytes", 0),
            patch(
                "vntts.reading.content.story_index._story_catalog_path",
                return_value=root / "catalog.sqlite3",
            ),
        ):
            inspect_story_index(content.story_index)
            content = inspect_story_index(content.story_index)
        with closing(sqlite3.connect(jobs.catalog.path)) as db:
            db.execute("DROP TABLE story_audio")
            db.execute("DROP TABLE story_audio_sources")
            db.execute("PRAGMA user_version=4")
            db.commit()
        pool = ManualThreadPool()
        settings = AppSettings(
            game_pack=str(pack.manifest), audio_source_policy="prefer-game-audio"
        )

        def open_stories():
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(jobs.root),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.selection_panel.status_filter.setCurrentIndex(
                dialog.selection_panel.status_filter.findData("ready")
            )
            return dialog

        first = open_stories()
        self.assertEqual(first.selected_story_ids(), ())
        self.assertFalse(first.continue_button.isEnabled())
        with patch(
            "vntts.story_catalog.LazyLineIds._load",
            side_effect=AssertionError("per-episode query"),
        ):
            self._run_tasks(pool, 1)
        self.assertFalse(first.selection_panel.stories.item(0).isHidden())
        self.assertFalse(first.selection_panel.stories.item(1).isHidden())
        first.reject()
        with (
            patch(
                "vntts.pregeneration.jobs.audio_index.load_saved_pack",
                side_effect=AssertionError("reread pack"),
            ),
            patch.object(
                PregenerationJobStore,
                "published_packs",
                side_effect=AssertionError("scanned folder"),
            ),
            patch.object(
                PregenerationJobStore,
                "jobs_for_content",
                side_effect=AssertionError("read line lists"),
            ),
        ):
            reopened = open_stories()
            self.assertEqual(reopened.selected_story_ids(), ())
            self.assertFalse(reopened.selection_panel.stories.item(0).isHidden())
            self.assertFalse(reopened.selection_panel.stories.item(1).isHidden())
            reopened.selection_panel.header.checkbox.click()
            self.assertEqual(reopened.continue_button.text(), "Start reading")
            reopened.apply_playback_settings(settings.updated(game_pack=None))
            self.assertEqual(reopened.continue_button.text(), "View results")
            self.application.processEvents()
            self.assertEqual(pool.tasks, [])

    def test_saved_pack_reopens_results_without_generation(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content, jobs, prepared, _generator, _visible_text = (
                self._prepared_synthetic_live_fallback_pack(root)
            )
            pack = prepared.pack_result()
            pool = ManualThreadPool()
            planner = Mock()
            generator = Mock()
            # The selected engine cannot generate until its terms are accepted.
            settings = AppSettings(
                offline_speech_backend="coqui-xtts", xtts_terms_accepted=False
            )
            reopened = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=planner,
                generator=generator,
                thread_pool=pool,
            )

            self.assertEqual(pool.tasks, [])
            self.assertEqual(reopened.continue_button.text(), "View results")
            self.assertIsNone(reopened.job())
            self.assertIsNone(reopened.voice_plan())
            prepare_model = Mock()
            reopened.preparationRequested.connect(prepare_model)
            reopened.continue_button.click()
            prepare_model.assert_not_called()
            self.assertIs(reopened.workflow.stage, PreparationStage.LOADING_RESULTS)
            self.assertEqual(len(pool.tasks), 1)
            pool.tasks.pop().run()
            QTest.qWait(1)

            self.assertEqual(
                reopened.progress_panel.results_summary.counts["Fallback to live TTS"],
                1,
            )
            self.assertTrue(reopened.continue_button.isHidden())
            self.assertEqual(reopened.pack_result().identity, pack.identity)
            self.assertIsNone(reopened.job())
            self.assertIsNone(reopened.voice_plan())
            self.assertIsNone(reopened.generation_input())
            self.assertTrue(reopened.play_ready_button.isVisibleTo(reopened))
            read_saved = Mock()
            reopened.readingRequested.connect(read_saved)
            reopened.play_ready_button.click()
            read_saved.assert_called_once_with(False)
            planner.create.assert_not_called()
            generator.generate.assert_not_called()

            active_pool = ManualThreadPool()
            active = OfflineAudioPreparationDialog(
                settings.updated(
                    game_pack=str(pack.manifest),
                    audio_source_policy="prefer-game-audio",
                ),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=active_pool,
            )
            reading_requested = Mock()
            active.readingRequested.connect(reading_requested)
            self.assertEqual(active_pool.tasks, [])
            self.assertEqual(active.continue_button.text(), "Start reading")
            active.continue_button.click()
            reading_requested.assert_called_once_with(False)
            prepared.deleteLater()
            reopened.deleteLater()
            active.deleteLater()

    def test_chapter_success_replaces_failed_take_in_saved_full_story(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, jobs, first, _, _ = self._prepared_synthetic_live_fallback_pack(root)
        self.addCleanup(first.deleteLater)
        full = first.pack_result()
        original = full.manifest.read_bytes()
        (failed,) = full.fallback_line_ids
        chapter = next(s for s in content.selections if failed in s.line_ids)
        other = next(s for s in content.selections if failed not in s.line_ids)
        first.close()

        def reopen(selected, *, regenerate=False):
            pool = ManualThreadPool()
            generator = InProcessPocketGenerator()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(jobs.root),
                generator=generator,
                recovery=OfflineRecoveryWorker(generator),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            while pool.tasks:
                self._run_tasks(pool, 1)
            for row in range(dialog.selection_panel.stories.count()):
                item = dialog.selection_panel.stories.item(row)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked
                    if item.data(0, Qt.ItemDataRole.UserRole) in selected
                    else Qt.CheckState.Unchecked,
                )
            self.assertEqual(set(dialog.selected_story_ids()), set(selected))
            if regenerate:
                dialog.edit_story_voices.click()
            else:
                self.assertEqual(dialog.continue_button.text(), "View results")
                dialog.continue_button.click()
            for _ in range(25):
                if (
                    dialog.workflow.awaiting_confirmation
                    and dialog.continue_button.isEnabled()
                ):
                    self.assertTrue(regenerate)
                    dialog.continue_button.click()
                if not pool.tasks:
                    break
                self._run_tasks(pool, 1)
            self.assertIsNotNone(
                dialog.pack_result(), dialog.progress_panel.resume_status.text()
            )
            self.assertEqual(generator.calls, int(regenerate))
            return dialog

        subset = reopen((other.selection_id,))
        self.assertEqual(
            subset.progress_panel.results_summary.total.text(),
            f"{other.line_count} lines",
        )
        self.assertEqual(
            subset.progress_panel.results_summary.counts["Fallback to live TTS"], 0
        )
        self.assertFalse(subset.progress_panel.failures.failures)
        subset.close()
        retry = reopen((chapter.selection_id,), regenerate=True)
        self.assertIn(failed, retry.pack_result().ready_line_ids)
        chapter_manifest = retry.pack_result().manifest
        retry.close()
        for _ in range(2):
            combined = reopen((other.selection_id, chapter.selection_id))
            self.assertEqual(combined.pack_result().manifest, full.manifest)
            self.assertEqual(
                combined.progress_panel.results_summary.counts["Fallback to live TTS"],
                0,
            )
            self.assertEqual(
                combined.progress_panel.results_summary.counts["Generated audio"], 2
            )
            self.assertIn(failed, combined._story_readiness().ready)
            self.assertFalse(combined.progress_panel.failures.failures)
            self.assertTrue(combined.progress_panel.failures.isHidden())
            self.assertEqual(
                combined.story_selection.audio_index.entries[chapter.selection_id][
                    0
                ].live,
                0,
            )
            combined.close()
        latest = reopen((chapter.selection_id,))
        self.assertEqual(latest.pack_result().manifest, chapter_manifest)
        self.assertEqual(
            latest.progress_panel.results_summary.counts["Generated audio"], 1
        )
        latest.close()
        self.assertEqual(full.manifest.read_bytes(), original)

    def test_chapter_review_and_retake_leave_other_chapter_errors_untouched(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch(
            "tests.pregeneration.job_fixtures.SyntheticRenderer",
            lambda _: SyntheticRenderer([SynthesisCompletion.LIMITED]),
        ):
            content, jobs, first, _, _ = self._prepared_synthetic_live_fallback_pack(
                root
            )
        self.addCleanup(first.deleteLater)
        failures = first.pack_result().fallback_line_ids
        self.assertEqual(len(failures), 2)
        first.close()
        chapter, other = content.selections
        jobs.save_selection(content, (chapter.selection_id,))
        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            thread_pool=pool,
        )
        self.assertEqual(dialog.continue_button.text(), "View results")
        dialog.continue_button.click()
        while pool.tasks:
            self._run_tasks(pool, 1)
        self.assertEqual(
            dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 1
        )
        (retaken,) = self._run_retakes(dialog, SyntheticRenderer())
        self.assertIn(retaken.line_id, chapter.line_ids)
        self.assertEqual(
            dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 0
        )
        self.assertEqual(
            dialog.story_selection.audio_index.entries[chapter.selection_id][0].live, 0
        )
        self.assertEqual(
            dialog.story_selection.audio_index.entries[other.selection_id][0].live, 1
        )
        dialog.close()

    def _cumulative_review(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch(
            "tests.pregeneration.job_fixtures.SyntheticRenderer",
            lambda _: SyntheticRenderer([SynthesisCompletion.LIMITED]),
        ):
            content, jobs, first, _, _ = self._prepared_synthetic_live_fallback_pack(
                root, story=write_story_episodes(root, ("Rhiannon", "Guest"))
            )
            self.addCleanup(first.deleteLater)
            base = first.pack_result()
            first.close()
            chapter, other = content.selections
            jobs.save_selection(content, (chapter.selection_id,))
            pool = ManualThreadPool()
            generator = InProcessPocketGenerator()
            part = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                base_pack=base.manifest,
                generator=generator,
                recovery=OfflineRecoveryWorker(generator),
                thread_pool=pool,
            )
            self.addCleanup(part.deleteLater)
            part.edit_story_voices.click()
            while pool.tasks:
                self._run_tasks(pool, 1)
                if (
                    part.workflow.awaiting_confirmation
                    and part.continue_button.isEnabled()
                ):
                    part.continue_button.click()
            combined = part.pack_result()
            self.assertEqual(combined.fallback_line_ids, base.fallback_line_ids)
            self.assertEqual(
                part.progress_panel.results_summary.counts["Fallback to live TTS"], 1
            )
            part.close()

        jobs.save_selection(content, (chapter.selection_id, other.selection_id))

        def reopen():
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.continue_button.click()
            while pool.tasks:
                self._run_tasks(pool, 1)
            self.assertEqual(dialog.pack_result().manifest, combined.manifest)
            return dialog

        return content, combined, reopen

    def test_cumulative_pack_reviews_and_retakes_use_each_original_queue(self):
        _, combined, reopen = self._cumulative_review()
        dialog = reopen()
        self.assertEqual(len(dialog.progress_panel.failures.review_sources), 2)
        retaken = self._run_retakes(dialog, SyntheticRenderer())
        self.assertEqual({row.line_id for row in retaken}, combined.fallback_line_ids)
        self.assertEqual(
            dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 0
        )
        dialog.close()
        saved = reopen()
        self.assertEqual(
            saved.progress_panel.results_summary.counts["Generated audio"], 2
        )
        self.assertFalse(saved.progress_panel.failures.failures)
        saved.close()

    def test_damaged_retake_does_not_hide_verified_takes_from_the_base_pack(self):
        content, _, reopen = self._cumulative_review()
        dialog = reopen()
        self._run_retakes(dialog, SyntheticRenderer())
        first, base = dialog.progress_panel.failures.review_sources
        directory = first.generation_input.output_directory
        rows = generation_database.read_state(
            generation_database.state_path(directory)
        )["items"]
        (take,) = [row for row in rows.values() if "story_retake" in row]
        dialog.close()
        (directory / take["path"]).write_bytes(b"damaged")
        saved = reopen()
        self.assertEqual(
            saved.results.ready_line_ids().intersection(first.line_ids), set()
        )
        self.assertTrue(base.line_ids.issubset(saved.results.ready_line_ids()))
        for chapter in content.selections:
            coverage = saved.story_selection.audio_index.entries[chapter.selection_id][
                0
            ]
            self.assertEqual(
                coverage.live, len(first.line_ids.intersection(chapter.line_ids))
            )
        self.assertEqual(
            saved.progress_panel.results_summary.counts["Generated audio"], 1
        )
        saved.close()

    def test_cancel_second_source_keeps_the_first_committed_retake(self):
        content, _, reopen = self._cumulative_review()
        dialog = reopen()
        renderer = SyntheticRenderer()

        def cancel_second(_request):
            if len(renderer.requests) == 2:
                dialog.cancel_button.click()

        renderer.inspect_state = cancel_second
        self._run_retakes(dialog, renderer)
        self.assertIn("cancelled", dialog.progress_panel.phase.text())
        self.assertIn("Saved 1 of 2", dialog.progress_panel.phase.text())

        def check_partial(window):
            panel = window.progress_panel
            self.assertEqual(panel.results_summary.counts["Generated audio"], 1)
            self.assertEqual(panel.results_summary.counts["Fallback to live TTS"], 1)
            (remaining,) = panel.failures.failures
            self.assertEqual(remaining.text, renderer.requests[-1].text)
            for chapter in content.selections:
                coverage = window.story_selection.audio_index.entries[
                    chapter.selection_id
                ][0]
                self.assertEqual(
                    coverage.live, int(remaining.line_id in chapter.line_ids)
                )
            self.assertIn("1 of 2 chapters ready", panel.story_readiness_label.text())

        check_partial(dialog)
        dialog.close()
        saved = reopen()
        check_partial(saved)
        saved.close()

    def test_stale_review_credits_only_verified_replacements_from_another_window(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, jobs, first, _, _ = self._prepared_synthetic_live_fallback_pack(root)
        pool = ManualThreadPool()
        second = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            thread_pool=pool,
        )
        second.continue_button.click()
        panel, pool = self._open_retake_review(second)
        self._run_retakes(first, SyntheticRenderer())
        panel.retake.click()
        while pool.tasks:
            self._run_tasks(pool, 1)
        self.assertFalse(panel.failures)
        self.assertEqual(
            second.progress_panel.results_summary.counts["Fallback to live TTS"], 0
        )
        self.assertEqual(
            second.progress_panel.results_summary.counts["Generated audio"], 2
        )
        self.assertTrue(
            all(
                not value[0].live
                for value in second.story_selection.audio_index.entries.values()
            )
        )
        second.close()
        first.close()

    def _open_retake_review(self, dialog):
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        panel = dialog.progress_panel.failures
        pool = panel.inspector.thread_pool
        while pool.tasks:
            self._run_tasks(pool, 1)
        panel.toggle.click()
        while pool.tasks:
            self._run_tasks(pool, 1)
        for row in range(len(panel.failures)):
            panel.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(panel.retake.isVisible())
        return panel, pool

    def _run_retakes(self, dialog, renderer):
        panel, pool = self._open_retake_review(dialog)
        selected = panel.failures
        batches = {
            source.generation_input.identity: {
                row.queue_id for row in selected if source.includes(row)
            }
            for source in panel.review_sources
            if any(source.includes(row) for row in selected)
        }
        renderer.name = renderer.model_name = "pocket-tts"

        def run(arguments, cancel_event, *, generation_input):
            parsed = create_generation_parser().parse_args(
                arguments[arguments.index("generate") :]
            )
            self.assertEqual(
                set(parsed.queue_ids), batches.pop(generation_input.identity)
            )
            self.assertNotEqual(parsed.output, panel.generation_input.output_directory)
            run_generation(
                parsed,
                backend_factory=lambda *_args, **_kwargs: renderer,
                cancellation=cancel_event,
            )

        with patch.object(
            dialog.generator, "_run_subprocess", side_effect=run
        ) as execute:
            panel.retake.click()
            self.assertTrue(dialog.has_pending_work())
            self.assertFalse(panel.table.isEnabled())
            self.assertFalse(dialog.play_ready_button.isEnabled())
            while pool.tasks:
                self._run_tasks(pool, 1)
            self.assertTrue(execute.called)
            self.assertFalse(batches)
        self.assertFalse(dialog.has_pending_work())
        self.assertTrue(dialog.play_ready_button.isEnabled())
        self.assertTrue(panel.table.isEnabled())
        return selected

    def test_selected_retake_survives_reopening_without_changing_pack_or_other_rows(
        self,
    ):
        with TemporaryDirectory() as directory:
            content, jobs, prepared, _, _ = self._prepared_synthetic_live_fallback_pack(
                Path(directory)
            )
            self.addCleanup(prepared.deleteLater)
            pack = prepared.pack_result()
            manifest = pack.manifest.read_bytes()
            source = prepared.progress_panel.failures.generation_input
            path = generation_database.state_path(source.output_directory)
            before = generation_database.read_state(path)["items"]
            prepared.close()

            def reopen():
                pool = ManualThreadPool()
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery((content,)),
                    job_store=jobs,
                    thread_pool=pool,
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                QTest.qWait(1)
                while pool.tasks:
                    self._run_tasks(pool, 1)
                dialog.continue_button.click()
                while pool.tasks:
                    self._run_tasks(pool, 1)
                return dialog

            dialog = reopen()
            renderer = SyntheticRenderer()
            (failure,) = self._run_retakes(dialog, renderer)
            self.assertEqual(
                [request.text for request in renderer.requests], [failure.text]
            )
            self.assertEqual(
                dialog.progress_panel.phase.text(),
                "New take saved",
                dialog.progress_panel.resume_status.text(),
            )
            self.assertTrue(dialog.progress_panel.failures.isHidden())
            self.assertFalse(dialog.progress_panel.readiness_panel.isHidden())
            after = generation_database.read_state(path)["items"]
            self.assertEqual(
                {k for k in before if before[k] != after[k]}, {failure.queue_id}
            )
            take = after[failure.queue_id]
            self.assertEqual(
                take["story_retake"]["previous_result"], before[failure.queue_id]
            )
            self.assertNotIn("accepted_failure", take)
            self.assertEqual(pack.manifest.read_bytes(), manifest)
            self.assertEqual(
                dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 0
            )
            dialog.close()
            reopened = reopen()
            self.assertTrue(
                all(
                    reopened.selection_panel.stories.item(row).text(1) == "Ready"
                    for row in range(reopened.selection_panel.stories.count())
                )
            )
            self.assertEqual(
                reopened.progress_panel.results_summary.counts["Fallback to live TTS"],
                0,
            )
            settings = AppSettings(game_window_title="Reverse: 1999")
            discovered = discover_prepared_audio(jobs).for_settings(settings)
            line = discovered.preloader.line_for_id(failure.line_id)
            voices = CurrentVoiceSnapshot.capture(reopened.voice_library, settings)
            self.assertIsNotNone(
                discovered.library_for(voices).find(line.line_id, line.text_sha256)
            )

    def test_multiple_retakes_keep_the_unsuccessful_line_checked_and_unchanged(self):
        def limited(_outcomes):
            return SyntheticRenderer([SynthesisCompletion.LIMITED])

        with TemporaryDirectory() as directory:
            with patch("tests.pregeneration.job_fixtures.SyntheticRenderer", limited):
                _, _, dialog, _, _ = self._prepared_synthetic_live_fallback_pack(
                    Path(directory)
                )
            source = dialog.progress_panel.failures.generation_input
            path = generation_database.state_path(source.output_directory)
            before = generation_database.read_state(path)["items"]
            renderer = SyntheticRenderer(
                [SynthesisCompletion.COMPLETE, SynthesisCompletion.LIMITED]
            )
            reads = []
            read_state = generation_database.read_state

            def observe(state_path, **kwargs):
                state = read_state(state_path, **kwargs)
                if kwargs.get("selected_queue_ids") is not None:
                    reads.append((state_path == path, set(state["items"])))
                return state

            with patch.object(generation_database, "read_state", side_effect=observe):
                selected = self._run_retakes(dialog, renderer)
            self.assertEqual(len(selected), 2)
            self.assertCountEqual(
                [request.text for request in renderer.requests],
                [row.text for row in selected],
            )
            self.assertEqual(
                dialog.progress_panel.phase.text(), "Saved 1 of 2 new takes"
            )
            panel = dialog.progress_panel.failures
            (remaining,) = panel.failures
            self.assertEqual(remaining.text, renderer.requests[-1].text)
            keys = {row.queue_id for row in selected}
            self.assertEqual(
                reads,
                [(True, keys), (False, keys), (True, keys - {remaining.queue_id})],
            )
            self.assertEqual(panel.table.item(0, 0).checkState(), Qt.CheckState.Checked)
            self.assertEqual(
                dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 1
            )
            after = generation_database.read_state(path)["items"]
            self.assertEqual(after[remaining.queue_id], before[remaining.queue_id])
            self.assertEqual(
                {row["status"] for row in after.values()}, {"approved", "live_fallback"}
            )

    def test_closing_retakes_cancels_and_waits_for_the_owned_worker(self):
        with TemporaryDirectory() as directory:
            _, _, dialog, _, _ = self._prepared_synthetic_live_fallback_pack(
                Path(directory)
            )
            panel, pool = self._open_retake_review(dialog)
            panel.retake.click()
            dialog.close()
            self.assertTrue(dialog.has_pending_work())
            self.assertTrue(dialog.results._retake_cancel.is_set())
            self.assertFalse(dialog.voice_cancel_event.is_set())
            self.assertTrue(dialog.isVisible())
            with patch.object(dialog.generator, "render_retakes") as render:
                while pool.tasks:
                    self._run_tasks(pool, 1)
                render.assert_not_called()
            self.assertFalse(dialog.has_pending_work())
            self.assertFalse(dialog.isVisible())

    def test_stale_retake_cannot_overwrite_a_newer_result(self):
        with TemporaryDirectory() as directory:
            _, _, dialog, _, _ = self._prepared_synthetic_live_fallback_pack(
                Path(directory)
            )
            source = dialog.progress_panel.failures.generation_input
            path = generation_database.state_path(source.output_directory)
            newer = generation_database.read_state(path)
            failed = next(
                row
                for row in newer["items"].values()
                if row["status"] == "live_fallback"
            )
            failed["last_error"] = "Another attempt finished"
            renderer = SyntheticRenderer(
                inspect_state=lambda _: generation_database.write_state(path, newer)
            )
            self._run_retakes(dialog, renderer)
            self.assertEqual(
                dialog.progress_panel.phase.text(), "Could not generate new takes"
            )
            self.assertEqual(generation_database.read_state(path), newer)
            self.assertEqual(
                dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 1
            )
            self.assertFalse(dialog.progress_panel.failures.retake.isVisible())

    def test_failed_or_cancelled_retake_keeps_diagnostic_and_fallback(self):
        with TemporaryDirectory() as directory:
            _, _, dialog, _, _ = self._prepared_synthetic_live_fallback_pack(
                Path(directory)
            )
            source = dialog.progress_panel.failures.generation_input
            path = generation_database.state_path(source.output_directory)
            before = generation_database.read_state(path)
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            selected = self._run_retakes(dialog, renderer)
            self.assertEqual(
                dialog.progress_panel.phase.text(), "No new takes passed the checks"
            )
            panel = dialog.progress_panel.failures
            self.assertEqual(panel.failures, selected)
            self.assertEqual(generation_database.read_state(path), before)
            panel.retake.click()
            dialog.cancel_button.click()
            pool = panel.inspector.thread_pool
            while pool.tasks:
                self._run_tasks(pool, 1)
            self.assertEqual(dialog.progress_panel.phase.text(), "New takes cancelled")
            self.assertTrue(dialog.isVisible())
            self.assertEqual(generation_database.read_state(path), before)
            self.assertEqual(panel.failures, selected)

    def _prepare_long_pause_review(self, root):
        class LongPauseRenderer(SyntheticRenderer):
            def __init__(self, _outcomes):
                super().__init__()

            def render(self, request):
                if request.text == "A child line.":
                    self.pcm = np.concatenate(
                        (
                            audio_samples(),
                            np.zeros(32_000, dtype=np.float32),
                            audio_samples(),
                        )
                    )
                else:
                    self.pcm = None
                return super().render(request)

        with patch(
            "tests.pregeneration.job_fixtures.SyntheticRenderer", LongPauseRenderer
        ):
            return self._prepared_synthetic_live_fallback_pack(root)

    def test_acceptance_updates_the_index_before_leaving_the_results(self):
        for close in (False, True):
            with self.subTest(close=close), TemporaryDirectory() as directory:
                content, _, dialog, _, _ = self._prepare_long_pause_review(
                    Path(directory)
                )
                host = QDialog()
                self.addCleanup(host.deleteLater)
                dialog.setParent(host, Qt.WindowType.Widget)
                host.show()
                dialog.show()
                panel = dialog.progress_panel.failures
                pool = panel.inspector.thread_pool
                while pool.tasks:
                    self._run_tasks(pool, 1)
                panel.toggle.click()
                while pool.tasks:
                    self._run_tasks(pool, 1)
                panel.use_recording.click()
                self.assertTrue(dialog.has_pending_work())
                self.assertFalse(dialog.play_ready_button.isEnabled())
                if close:
                    dialog.close()
                else:
                    dialog.cancel_button.click()
                self.assertTrue(dialog.isVisible())
                self.assertTrue(dialog.has_pending_work())
                self.assertIsNotNone(dialog.pack_result())
                while pool.tasks:
                    self._run_tasks(pool, 1)
                self.assertFalse(dialog.has_pending_work())
                self.assertEqual(dialog.isVisible(), not close)
                if not close:
                    self.assertIsNone(dialog.pack_result())
                    self.assertTrue(dialog.selection_panel.isVisible())
                for chapter in content.selections:
                    coverage = dialog.story_selection.audio_index.entries[
                        chapter.selection_id
                    ][0]
                    self.assertEqual(coverage.live, 0)
                host.close()

    def test_used_recording_survives_reopening_and_is_discovered_by_reading(self):
        with TemporaryDirectory() as directory:
            content, jobs, dialog, _generator, _text = self._prepare_long_pause_review(
                Path(directory)
            )
            self.addCleanup(dialog.deleteLater)
            pool = dialog.progress_panel.failures.inspector.thread_pool
            dialog.show()
            self._run_tasks(pool, len(pool.tasks))
            results = dialog.progress_panel.failures
            results.toggle.click()
            self._run_tasks(pool, len(pool.tasks))
            self.assertEqual(len(results.failures), 1)
            failure = results.failures[0]
            self.assertTrue(failure.live_fallback)
            self.assertTrue(dialog.progress_panel.readiness_panel.isHidden())
            self.assertIn("Line ", results.location.text())
            self.assertTrue(results.use_recording.isVisible())
            self.assertTrue(
                results.use_recording.isEnabled(), failure.acceptance_reason
            )
            packet = dialog.pack_result()
            original_pack = packet.manifest.read_bytes()
            results.use_recording.click()
            while pool.tasks:
                self._run_tasks(pool, 1)
            self.assertEqual(
                dialog.progress_panel.results_summary.counts["Generated audio"], 2
            )
            self.assertEqual(
                dialog.progress_panel.results_summary.counts["Fallback to live TTS"], 0
            )
            self.assertTrue(results.isHidden())
            self.assertFalse(dialog.progress_panel.readiness_panel.isHidden())
            self.assertEqual(packet.manifest.read_bytes(), original_pack)
            dialog.close()

            settings = AppSettings(game_window_title="Reverse: 1999")
            discovered = discover_prepared_audio(jobs).for_settings(settings)
            line = discovered.preloader.line_for_id(failure.line_id)
            self.assertIsNotNone(line)
            voices = CurrentVoiceSnapshot.capture(dialog.voice_library, settings)
            self.assertIsNotNone(
                discovered.library_for(voices).find(line.line_id, line.text_sha256)
            )

            reopened = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=pool,
            )
            self.addCleanup(reopened.deleteLater)
            reopened.show()
            QTest.qWait(1)
            while pool.tasks:
                self._run_tasks(pool, 1)
            self.assertEqual(reopened.continue_button.text(), "View results")
            reopened.continue_button.click()
            while pool.tasks:
                self._run_tasks(pool, 1)
            self.assertEqual(
                reopened.progress_panel.results_summary.counts["Generated audio"], 2
            )
            self.assertEqual(
                reopened.progress_panel.results_summary.counts["Fallback to live TTS"],
                0,
            )

    def test_opening_generation_results_rechecks_saved_files_and_can_be_cancelled(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content, jobs, prepared, _generator, _visible_text = (
                self._prepared_synthetic_live_fallback_pack(root)
            )
            self.addCleanup(prepared.deleteLater)
            pack = prepared.pack_result()
            for cancel in (True, False):
                with self.subTest(cancel=cancel):
                    pool = ManualThreadPool()
                    dialog = OfflineAudioPreparationDialog(
                        AppSettings(),
                        discovery=lambda: ContentDiscovery((content,)),
                        job_store=jobs,
                        thread_pool=pool,
                    )
                    self.addCleanup(dialog.deleteLater)
                    QTest.qWait(1)
                    while pool.tasks:
                        pool.tasks.pop(0).run()
                        QTest.qWait(1)
                    self.assertEqual(dialog.continue_button.text(), "View results")
                    dialog.continue_button.click()
                    if cancel:
                        dialog.cancel_button.click()
                    else:
                        audio = next(
                            (pack.manifest.parent / "generated" / "audio").glob("*.wav")
                        )
                        audio.write_bytes(b"damaged after the first check")
                    pool.tasks.pop(0).run()
                    QTest.qWait(1)
                    self.assertIsNone(dialog.pack_result())
                    self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
                    if not cancel:
                        self.assertIsNot(
                            dialog.workflow.stage, PreparationStage.LOADING_RESULTS
                        )
                        self.assertIn(
                            "Needs attention",
                            dialog.selection_panel.stories.item(0).text(1),
                        )
                        self.assertIn(
                            "Unable to open generation results",
                            plain_label_text(dialog.selection_panel.status),
                        )
                        self.assertFalse(
                            dialog.selection_panel.notice_scroll.isHidden()
                        )
                        self.assertEqual(
                            dialog.continue_button.text(), "Resume generation"
                        )
                        self.assertTrue(dialog.continue_button.isEnabled())

    @pocket_model_readiness(True)
    def test_ambiguous_voice_does_not_require_review_before_generation(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            manifest = write_conflicting_manifest(root / "voices")
            for reference in (manifest.parent / "references").glob("*.wav"):
                sf.write(
                    reference,
                    np.zeros(1_600, dtype=np.float32),
                    16_000,
                    subtype="PCM_16",
                )
            settings = AppSettings(
                voice_manifest=str(manifest),
            )
            jobs = PregenerationJobStore(root / "jobs")
            decisions = VoiceDecisionStore(root / "voice-decisions.json")
            voices = VoicePlanStore(jobs, decisions=decisions)
            pool = ManualThreadPool()
            first = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=voices,
                voice_decisions=decisions,
                audition_service=Mock(),
                preview_player=Mock(),
                thread_pool=pool,
            )

            first.selection_panel.header.checkbox.click()
            first.continue_button.click()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            self.assertIs(first.workflow.stage, PreparationStage.PREPARING_INPUTS)
            interrupted_job_id = first.job().job_id
            first.cancel_button.click()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            self.assertEqual(first.result(), QDialog.DialogCode.Rejected)

            preview = Mock()
            preview.generate.side_effect = lambda _plan, _group, source_id, **_options: (
                Mock(path=root / f"{source_id.removeprefix('character:')}.wav")
            )
            generator = InProcessPocketGenerator()
            second = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=voices,
                voice_decisions=decisions,
                audition_service=preview,
                preview_player=Mock(),
                input_store=PregenerationInputStore(jobs),
                generator=generator,
                recovery=OfflineRecoveryWorker(generator),
                thread_pool=pool,
            )

            second.continue_button.click()
            pool.tasks.pop(0).run()
            self.application.processEvents()
            self.assertEqual(second.job().job_id, interrupted_job_id)
            self.assertIs(second.workflow.stage, PreparationStage.PREPARING_INPUTS)
            pool.tasks.pop(0).run()
            self.application.processEvents()
            for _step in range(8):
                if second.pack_result() is not None:
                    break
                if second.workflow.awaiting_confirmation:
                    second.continue_button.click()
                self.assertTrue(
                    pool.tasks,
                    f"step {_step}: {second.progress_panel.resume_status.text()}",
                )
                pool.tasks.pop(0).run()
                self.application.processEvents()

            self.assertEqual(
                second.progress_panel.phase.text(),
                "Audio saved",
            )
            second.cancel_button.click()
            self.assertEqual(second.result(), QDialog.DialogCode.Rejected)
            self.assertEqual(second.voice_plan().audition_count, 0)
            self.assertTrue(generator.rendered)
            reloaded = VoiceDecisionStore(decisions.path)
            for group in second.voice_plan().groups:
                self.assertIsNone(
                    reloaded.choice_for(group.group_id, group.decision_context_sha256)
                )
            first.deleteLater()
            second.deleteLater()

    def _start_embedded_generation(self, root, *, interrupt=False):
        settings = AppSettings(speech_backend="pocket-tts", tts_profile="default")
        content = inspect_story_index(write_story_index(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        pool = ManualThreadPool()
        generator = InterruptingPocketGenerator(interrupt=interrupt)
        dashboard = ControlDashboard(settings, window_provider=lambda: ())
        self.addCleanup(dashboard.deleteLater)
        dialog = OfflineAudioPreparationDialog(
            settings,
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            voice_decisions=VoiceDecisionStore(root / "voices.json"),
            generator=generator,
            thread_pool=pool,
            parent=dashboard,
        )
        dashboard.embed_preparation(dialog)
        dashboard.show()
        self.application.processEvents()
        finished = Mock()
        dialog.finished.connect(finished)
        self.assertTrue(dialog.cancel_button.isHidden())
        dialog.selection_panel.header.checkbox.click()
        selected = dialog.selected_story_ids()
        dialog.selection_panel.search.setText("Storm")
        dialog.continue_button.click()
        for _ in range(8):
            if dialog.workflow.awaiting_confirmation:
                dialog.continue_button.click()
            if dialog.workflow.stage is PreparationStage.GENERATING:
                break
            self._run_tasks(pool, 1)
        self.assertIs(dialog.workflow.stage, PreparationStage.GENERATING)
        self.assertIn("return to stories", dialog.cancel_button.toolTip())
        return dashboard, dialog, pool, finished, selected

    def test_late_cancel_keeps_published_job_ready_and_returns_to_stories(self):
        with TemporaryDirectory() as directory:
            dashboard, dialog, pool, finished, selected = (
                self._start_embedded_generation(Path(directory))
            )
            for _ in range(8):
                if dialog.workflow.stage is PreparationStage.PUBLISHING_PACK:
                    break
                self._run_tasks(pool, 1)
            self.assertIs(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            publish = dialog.publisher.publish

            def cancel_after_commit(*args, **kwargs):
                pack = publish(*args, **kwargs)
                dialog.cancel_button.click()
                return pack

            with patch.object(
                dialog.publisher, "publish", side_effect=cancel_after_commit
            ):
                self._run_tasks(pool, 1)

            self.assertFalse(dialog.has_pending_work())
            self.assertTrue(dialog.selection_panel.isVisible())
            self.assertEqual(dialog.selected_story_ids(), selected)
            self.assertEqual(dialog.job().status, "prepared")
            self.assertEqual(
                dialog.job_store.load(dialog.job().job_id).status, "prepared"
            )
            self.assertEqual(dialog.continue_button.text(), "View results")
            finished.assert_not_called()
            dialog.reject()
            dashboard.hide()

    def test_status_write_failure_keeps_published_results_available_in_library(self):
        with TemporaryDirectory() as directory:
            dashboard, dialog, pool, _finished, selected = (
                self._start_embedded_generation(Path(directory))
            )
            with patch.object(
                dialog.job_store,
                "mark_prepared",
                side_effect=PregenerationSetupError("status unavailable"),
            ):
                for _ in range(8):
                    if dialog.pack_result() is not None:
                        break
                    self._run_tasks(pool, 1)
            pack = dialog.pack_result()
            self.assertTrue(pack.manifest.is_file())
            self.assertIn("Audio saved", dialog.progress_panel.resume_status.text())
            dialog.cancel_button.click()
            self.assertEqual(dialog.continue_button.text(), "View results")
            manifest = dialog.story_selection.audio_index.manifest_for_selection(
                selected
            )
            self.assertTrue(pack.manifest.samefile(manifest))
            dialog.continue_button.click()
            self.assertIs(dialog.workflow.stage, PreparationStage.LOADING_RESULTS)
            self._run_tasks(pool, len(pool.tasks))
            self.assertTrue(pack.manifest.samefile(dialog.pack_result().manifest))
            dialog.reject()
            dashboard.hide()

    def test_embedded_cancel_returns_to_same_selection_and_resumes_unfinished_audio(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dashboard, dialog, pool, finished, selected = (
                self._start_embedded_generation(root, interrupt=True)
            )
            generator = dialog.generator
            old_cancel = dialog.voice_cancel_event
            render = generator.generate

            def cancel_on_second_line(*args, **kwargs):
                try:
                    return render(*args, **kwargs)
                finally:
                    if len(generator.rendered_texts) == 2:
                        dialog.cancel_button.click()
                        self.assertTrue(old_cancel.is_set())
                        self.assertFalse(dialog.cancel_button.isEnabled())
                        self.assertTrue(dialog.selection_panel.isHidden())

            with patch.object(generator, "generate", side_effect=cancel_on_second_line):
                while dialog.workflow.stage is PreparationStage.GENERATING:
                    self._run_tasks(pool, 1)
            finished.assert_not_called()
            self.assertIs(dashboard.stories_stack.currentWidget(), dialog)
            self.assertTrue(dialog.selection_panel.isVisible())
            self.assertTrue(dialog.cancel_button.isHidden())
            self.assertEqual(dialog.selection_panel.search.text(), "Storm")
            self.assertEqual(dialog.selected_story_ids(), selected)
            self.assertEqual(dialog.continue_button.text(), "Resume generation")
            self.assertIn(
                "Some audio saved",
                [
                    dialog.selection_panel.stories.item(row).text(1)
                    for row in range(dialog.selection_panel.stories.count())
                ],
            )
            generator.interrupt = False
            previous = generator.rendered_texts.copy()
            dialog.continue_button.click()
            self.assertTrue(old_cancel.is_set())
            for _ in range(8):
                if dialog.pack_result() is not None:
                    break
                self.assertFalse(dialog.workflow.awaiting_confirmation)
                self._run_tasks(pool, 1)
            self.assertEqual(generator.rendered_texts, [*previous, previous[-1]])
            self.assertEqual(dialog.pack_result().approved, 2)
            self.assertEqual(dialog.cancel_button.text(), "Back to stories")
            dialog.cancel_button.click()
            self.assertTrue(dialog.selection_panel.isVisible())
            self.assertTrue(dialog.cancel_button.isHidden())
            self.assertIsNone(dialog.pack_result())
            self.assertEqual(dialog.continue_button.text(), "View results")
            finished.assert_not_called()
            dialog.reject()
            finished.assert_called_once()
            dashboard.hide()

    def test_reopened_dialog_resumes_only_the_cancelled_line(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            settings = AppSettings(
                speech_backend="pocket-tts",
                tts_profile="default",
            )
            jobs = PregenerationJobStore(root / "jobs")
            decisions = VoiceDecisionStore(root / "voice-decisions.json")
            voices = VoicePlanStore(jobs, decisions=decisions)
            inputs = PregenerationInputStore(jobs)
            pool = ManualThreadPool()
            interrupted = InterruptingPocketGenerator(interrupt=True)
            first = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=voices,
                input_store=inputs,
                generator=interrupted,
                thread_pool=pool,
            )

            first.selection_panel.header.checkbox.click()
            first.continue_button.click()
            for _step in range(8):
                if first.progress_panel.phase.text() == "Generation paused":
                    break
                if first.workflow.awaiting_confirmation:
                    first.continue_button.click()
                pool.tasks.pop(0).run()
                self.application.processEvents()
            interrupted_job_id = first.job().job_id
            interrupted_input_id = first.generation_input().identity
            self.assertIn(
                "Generation cancelled", first.progress_panel.resume_status.text()
            )
            self.assertEqual(first.progress_panel.phase.text(), "Generation paused")
            self.assertIn(
                "last available progress", plain_label_text(first.progress_panel.timing)
            )
            self.assertIn(
                "generate only unfinished lines",
                first.progress_cancel_consequence.text(),
            )
            self.assertEqual(len(interrupted.rendered_texts), 2)
            output = first.generation_input().directory.parent / (
                f"generation-output-{interrupted_input_id[:16]}"
            )
            self.assertFalse((output / "manifest.json").exists())
            first.reject()
            first.deleteLater()

            resumed = InterruptingPocketGenerator(interrupt=False)
            second = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=voices,
                input_store=inputs,
                generator=resumed,
                recovery=OfflineRecoveryWorker(resumed),
                thread_pool=pool,
            )
            self.assertEqual(second.continue_button.text(), "Resume generation")
            self.assertTrue(
                any(
                    second.selection_panel.stories.item(row).text(1)
                    == "Some audio saved"
                    for row in range(second.selection_panel.stories.count())
                )
            )
            self.assertFalse(second.story_selection.index_runner.active)
            with (
                patch.object(resumed, "generate", wraps=resumed.generate) as generate,
                patch.object(
                    second.voices,
                    "show",
                    wraps=second.voices.show,
                ) as review,
            ):
                second.continue_button.click()
                for _step in range(8):
                    if second.pack_result() is not None:
                        break
                    if second.workflow.awaiting_confirmation:
                        second.continue_button.click()
                    self.assertTrue(
                        pool.tasks,
                        f"step {_step}: {second.progress_panel.resume_status.text()}",
                    )
                    pool.tasks.pop(0).run()
                    self.application.processEvents()
            generate.assert_called_once()
            review.assert_not_called()

            self.assertEqual(second.progress_panel.phase.text(), "Audio saved")
            second.cancel_button.click()
            self.assertEqual(second.result(), QDialog.DialogCode.Rejected)
            self.assertEqual(second.job().job_id, interrupted_job_id)
            self.assertEqual(second.generation_input().identity, interrupted_input_id)
            self.assertEqual(resumed.rendered_texts, interrupted.rendered_texts[-1:])
            self.assertNotIn(interrupted.rendered_texts[0], resumed.rendered_texts)
            self.assertEqual(second.pack_result().approved, 2)
            self.assertEqual(second.pack_result().live_fallbacks, 0)
            second.deleteLater()


if __name__ == "__main__":
    unittest.main()

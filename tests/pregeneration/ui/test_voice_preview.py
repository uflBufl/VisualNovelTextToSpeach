import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.pocket_model_fixtures import installed_speech_models, pocket_model_readiness

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import shiboken6  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QEvent, QEventLoop, QObject, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QTextCursor  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from tests.audio.native_clip_fixtures import FakeClipController  # noqa: E402
from tests.pregeneration.job_fixtures import (  # noqa: E402
    FakeBackend,
    ambiguous_fixture,
    clean_wav_bytes,
)
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from tests.story_fixtures import write_story_index  # noqa: E402
from vntts.audio.clips import PersistentPcmPlayer  # noqa: E402
from vntts.audio.ui.player import QtPcmPlayer  # noqa: E402
from vntts.dashboard_ui import ControlDashboard  # noqa: E402
from vntts.pregeneration.jobs.setup import (  # noqa: E402
    ContentDiscovery,
    PregenerationJobStore,
    inspect_story_index,
)
from vntts.pregeneration.jobs.voices import (  # noqa: E402
    VoiceCandidate,
    VoiceDecisionStore,
)
from vntts.pregeneration.playback.audition import (  # noqa: E402
    COMPARISON_PREVIEW_TEXT,
    VoiceAuditionError,
    VoiceAuditionPreviewService,
)
from vntts.pregeneration.playback.coordinator import (
    VoiceAuditionCoordinator,  # noqa: E402
)
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.pregeneration.ui.voice_preview import StoryVoicePreview  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402


class StoryVoicePreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(installed_speech_models())
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        plan, group, _manifest = ambiguous_fixture(self.root / "voices")
        narrator = VoiceCandidate("preset:marius", "Marius", "marius", ())
        self.group = replace(group, route="voice", narrator_candidate=narrator)
        self.other = replace(
            self.group,
            group_id="other-group",
            character="Other role",
            routing_role="Other role",
            route="needs-audition",
        )
        self.plan = replace(
            plan,
            synthesis_backend="pocket-tts",
            groups=(self.group, self.other),
        )
        payload = clean_wav_bytes()
        path = self.root / "preview.wav"
        path.write_bytes(payload)
        self.preview = SimpleNamespace(
            path=path, audio_sha256=sha256(payload).hexdigest()
        )
        self.service = Mock(supports_prefetch=False)
        self.service.generate.return_value = self.preview
        self.player = Mock()
        self.pool = ManualThreadPool()
        library = VoiceLibrary(self.root / "library")
        library.select("Narrator", route="voice", source_id="preset:marius")
        self.decisions = VoiceDecisionStore(
            self.root / "decisions.json", voice_library=library
        )
        content = inspect_story_index(write_story_index(self.root / "content"))
        self.dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=PregenerationJobStore(self.root / "jobs"),
            voice_decisions=self.decisions,
            audition_service=self.service,
            preview_player=self.player,
            game_narrator_chooser=Mock(),
            thread_pool=self.pool,
            voice_library=library,
        )
        self.addCleanup(self.dialog.deleteLater)
        self.addCleanup(self.dialog.previews.summary.close)
        self.dialog._voice_plan = self.plan
        self.dialog._show_voice_confirmation(self.plan)
        self.pool.tasks.clear()

    def select(self, group):
        for row in range(self.dialog.voice_confirmation.routes.count()):
            item = self.dialog.voice_confirmation.routes.item(row)
            if item.data(int(Qt.ItemDataRole.UserRole) + 1) == group.group_id:
                self.dialog.voice_confirmation.routes.setCurrentItem(item)
                return
        self.fail("Voice role is missing from the summary")

    def row_widget(self, group, widget_type, name):
        for index in range(self.dialog.voice_confirmation.routes.count()):
            item = self.dialog.voice_confirmation.routes.item(index)
            if item.data(int(Qt.ItemDataRole.UserRole) + 1) == group.group_id:
                card = self.dialog.voice_confirmation.routes.itemWidget(item)
                widget = card.findChild(widget_type, name)
                self.assertIsNotNone(widget)
                self.assertEqual(widget.property("voice_group_id"), group.group_id)
                return widget
        self.fail("Voice role is missing from the summary")

    def row_button(self, group):
        return self.row_widget(group, QPushButton, "voice_preview_button")

    def row_status(self, group):
        return self.row_button(group).accessibleDescription()

    def run_tasks(self):
        while self.pool.tasks:
            self.pool.run_next()
            self.application.processEvents()

    def test_missing_model_opens_catalog_without_queuing_preview(self):
        settings = self.dialog.settings
        with (
            patch.object(
                self.dialog.model_setup, "is_ready_for_use", return_value=False
            ),
            patch.object(self.dialog.model_setup, "open_catalog") as catalog,
        ):
            self.row_button(self.group).click()
            catalog.assert_called_once_with()
            self.service.generate.assert_not_called()
            self.assertEqual(self.pool.tasks, [])
            self.assertEqual(self.dialog.settings, settings)
        self.row_button(self.group).click()
        self.run_tasks()
        self.service.generate.assert_called_once()

    def test_unavailable_runtime_fails_before_generation_and_retry_can_start(self):
        preview = self.dialog.previews.summary
        preview.player = None
        self.select(self.group)
        message = "Rust audio worker is missing. Run cargo build --release --locked"
        with patch(
            "vntts.audio.runtime.check_audio_runtime", side_effect=RuntimeError(message)
        ):
            self.row_button(self.group).click()
        self.assertFalse(preview.active)
        self.assertEqual(self.pool.tasks, [])
        self.service.generate.assert_not_called()
        self.assertIn(message, self.dialog.voice_confirmation.status.toPlainText())
        self.assertEqual(self.row_button(self.group).text(), "Play")
        self.assertEqual(
            self.row_button(self.group).accessibleName(),
            f"Play voice for {self.group.character}",
        )
        self.assertIn(message, self.row_button(self.group).toolTip())

        controller = FakeClipController()
        pcm = PersistentPcmPlayer(controller)
        preview.player._player_factory = lambda: pcm
        self.row_button(self.group).click()
        self.run_tasks()
        self.assertTrue(preview.active)
        self.assertEqual(
            self.row_button(self.group).property("playbackState"), "preparing"
        )
        self.assertEqual(
            self.row_button(self.group).accessibleName(),
            f"Preparing voice for {self.group.character}",
        )
        self.assertIn("Preparing voice", self.row_button(self.group).toolTip())
        self.assertIn("Starting", self.row_status(self.group))
        controller.pump(1)
        preview.player._poll()
        self.assertIn("Playing", self.row_status(self.group))
        self.assertEqual(
            self.row_button(self.group).property("playbackState"), "playing"
        )
        self.assertEqual(
            self.row_button(self.group).property("vnttsActionIcon"), "square"
        )

    def test_original_narrator_reference_waits_for_actual_playback_and_toggles_stop(
        self,
    ):
        dialog = self.dialog
        button = dialog.voice_confirmation.play_narrator_reference
        controller = FakeClipController(sample_rate=16000, channels=1)
        pcm = PersistentPcmPlayer(controller)
        self.addCleanup(pcm.close)
        dialog.previews.reference_player = QtPcmPlayer(
            dialog, player_factory=lambda: pcm
        )
        self.addCleanup(dialog.previews.reference_player.stop)
        dialog.voice_confirmation.narrator_choice.addItem(
            "Rhiannon", "character:rhiannon"
        )
        dialog.voice_confirmation.narrator_choice.setCurrentIndex(
            dialog.voice_confirmation.narrator_choice.count() - 1
        )
        button.click()
        self.assertEqual(button.property("playbackState"), "preparing")
        reference = (
            Path(self.plan.voice_manifest).parent / "references" / "rhiannon.wav"
        )
        samples, sample_rate = sf.read(reference)
        self.assertEqual(controller.sample_rate, sample_rate)
        np.testing.assert_allclose(controller.samples[:, 0], samples, atol=1e-6)
        self.service.generate.assert_not_called()
        controller.pump(1)
        dialog.previews.reference_player._poll()
        self.assertEqual(button.property("playbackState"), "playing")
        button.click()
        self.assertFalse(controller.state["playing"])
        self.assertEqual(button.property("playbackState"), "idle")
        dialog.previews.reference_player.playbackStateChanged.emit(
            QtPcmPlayer.PlaybackState.PlayingState
        )
        self.assertEqual(button.property("playbackState"), "idle")
        self.assertEqual(button.text(), "Reference")

        dialog.show()
        button.click()
        self.assertEqual(button.property("playbackState"), "preparing")
        dialog.voice_confirmation.hide()
        self.assertEqual(button.property("playbackState"), "idle")
        self.assertFalse(controller.state["playing"])

    def test_original_reference_error_restores_play_and_keeps_visible_error(self):
        dialog = self.dialog
        dialog.voice_confirmation.narrator_choice.addItem(
            "Rhiannon", "character:rhiannon"
        )
        dialog.voice_confirmation.narrator_choice.setCurrentIndex(
            dialog.voice_confirmation.narrator_choice.count() - 1
        )
        with patch(
            "vntts.pregeneration.ui.confirmation_preview.load_original_reference",
            side_effect=ValueError("invalid recording"),
        ):
            dialog.previews.play_reference()
        self.assertEqual(
            dialog.voice_confirmation.play_narrator_reference.property("playbackState"),
            "idle",
        )
        self.assertIn(
            "invalid recording", dialog.voice_confirmation.status.toPlainText()
        )

    def test_worker_crash_during_start_clears_summary_busy_state(self):
        preview = self.dialog.previews.summary
        preview.player = QtPcmPlayer(
            preview,
            player_factory=Mock(
                side_effect=RuntimeError("Rust audio worker protocol mismatch")
            ),
        )
        preview._connect_player()
        self.select(self.group)
        self.row_button(self.group).click()
        self.run_tasks()
        self.assertFalse(preview.active)
        self.assertIn(
            "protocol mismatch", self.dialog.voice_confirmation.status.toPlainText()
        )
        self.assertNotIn("Preparing", self.row_status(self.group))
        self.assertEqual(self.row_button(self.group).text(), "Play")
        self.assertEqual(
            self.row_button(self.group).accessibleName(),
            f"Play voice for {self.group.character}",
        )

    def test_row_button_selects_and_plays_its_voice_without_saving_choice(self):
        self.select(self.other)
        bindings = self.dialog.voice_library.bindings()

        self.row_button(self.group).click()
        self.run_tasks()

        self.assertFalse(self.dialog.voice_confirmation.isHidden())
        self.assertEqual(
            self.dialog.voice_confirmation.routes.currentItem().data(
                int(Qt.ItemDataRole.UserRole) + 1
            ),
            self.group.group_id,
        )
        self.service.generate.assert_called_once()
        self.assertEqual(
            self.service.generate.call_args.args,
            (self.plan, self.group, self.group.source_id),
        )
        self.assertEqual(
            self.service.generate.call_args.kwargs["text"], COMPARISON_PREVIEW_TEXT
        )
        self.player.play_bytes.assert_called_once_with(
            self.preview.path.read_bytes(), source=str(self.preview.path)
        )
        self.assertEqual(self.dialog.voice_library.bindings(), bindings)
        self.assertIsNone(
            self.decisions.choice_for(
                self.group.group_id, self.group.decision_context_sha256
            )
        )

    def test_playback_messages_do_not_expand_the_voice_row(self):
        self.dialog.resize(860, 560)
        self.dialog.show()
        self.application.processEvents()
        self.dialog.voice_confirmation.routes.resize_rows()
        before = [
            self.dialog.voice_confirmation.routes.sizeHintForRow(row)
            for row in range(self.dialog.voice_confirmation.routes.count())
        ]
        self.row_button(self.group).click()
        self.run_tasks()
        self.dialog.previews.summary.statusChanged.emit(
            "Playing selected voice preview. " * 20
        )
        self.application.processEvents()
        self.assertEqual(
            [
                self.dialog.voice_confirmation.routes.sizeHintForRow(row)
                for row in range(self.dialog.voice_confirmation.routes.count())
            ],
            before,
        )
        self.assertEqual(
            self.row_button(self.group).property("vnttsActionIcon"), "refresh-cw"
        )
        self.assertEqual(self.dialog.voice_confirmation.status.toPlainText(), "")
        self.row_button(self.group).click()
        self.assertEqual(
            self.row_button(self.group).property("vnttsActionIcon"), "play"
        )
        self.assertEqual(self.dialog.voice_confirmation.status.toPlainText(), "")

    def test_long_preview_error_scrolls_inside_a_resizable_stories_window(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        dashboard.embed_preparation(self.dialog)
        dashboard.resize(920, 720)
        dashboard.show()
        self.addCleanup(dashboard.close)
        self.application.processEvents()
        field = self.dialog.voice_confirmation.status
        message = "Failed to compile kernel\n" + (
            "header.hpp(101): error: expected a type <template>\n    ^\n" * 40
            + "x" * 400
            + "\nEnd of diagnostic"
        )
        self.service.generate.side_effect = VoiceAuditionError(message)
        for button in (
            self.row_button(self.group),
            self.dialog.voice_confirmation.play_summary_narrator,
        ):
            with self.subTest(button=button.accessibleName()):
                button.click()
                self.assertFalse(field.isVisibleTo(dashboard))
                with self.assertLogs("vntts.async_ui", level="ERROR"):
                    self.run_tasks()
                dashboard.resize(820, 580)
                self.application.processEvents(
                    QEventLoop.ProcessEventsFlag.AllEvents, 1000
                )
                self.assertLess(dashboard.height(), 720)
                self.assertTrue(self.dialog.cancel_button.isHidden())
                self.assertTrue(
                    self.dialog.voice_confirmation.back_to_story_selection.isEnabled()
                )
                for control in (
                    field,
                    self.dialog.voice_confirmation.copy_confirmation_error,
                    self.dialog.voice_confirmation.routes,
                    self.dialog.continue_button,
                    self.dialog.voice_confirmation.back_to_story_selection,
                ):
                    self.assertTrue(control.isVisible())
                    bounds = control.rect().translated(
                        control.mapTo(dashboard, QPoint())
                    )
                    self.assertTrue(dashboard.rect().contains(bounds))
                self.assertTrue(field.isReadOnly())
                self.assertEqual(
                    field.toPlainText(), f"Unable to preview this voice: {message}"
                )
                self.assertNotIn("End of diagnostic", button.toolTip())
                self.assertEqual(field.horizontalScrollBar().maximum(), 0)
                self.assertEqual(field.verticalScrollBar().value(), 0)
                self.assertGreater(field.verticalScrollBar().maximum(), 0)
                field.moveCursor(QTextCursor.MoveOperation.End)
                self.assertTrue(field.viewport().rect().intersects(field.cursorRect()))
                self.assertGreater(field.verticalScrollBar().value(), 0)
                field.selectAll()
                self.assertEqual(
                    field.textCursor().selection().toPlainText(), field.toPlainText()
                )
                with patch("vntts.ui_text.copy_text") as copy:
                    self.dialog.voice_confirmation.copy_confirmation_error.click()
                    copy.assert_called_once_with(
                        field.toPlainText(),
                        self.dialog.voice_confirmation.copy_confirmation_error,
                    )

    def test_preview_stage_is_visible_and_ignores_late_updates(self):
        stages = []

        def generate(*args, progress, **kwargs):
            progress("Loading the Qwen model...")
            stages.append(
                self.dialog.voice_confirmation.summary_preview_progress.text()
            )
            return self.preview

        self.service.generate.side_effect = generate
        self.row_button(self.group).click()
        self.run_tasks()
        self.assertEqual(stages, ["Loading the Qwen model..."])
        self.service.generate.call_args.kwargs["progress"]("Outdated stage")
        self.assertEqual(
            self.dialog.voice_confirmation.summary_preview_progress.text(), ""
        )

    def test_automatic_voices_prepare_before_manual_choices_and_narrator(self):
        fresh = replace(
            self.group, character="Fresh", resolution="known-character-voice"
        )
        manual = replace(
            self.group,
            group_id="manual",
            character="Manual",
            resolution="saved-player-decision",
        )
        saved_auto = replace(
            self.group,
            group_id="saved-auto",
            character="Automatic",
            resolution="saved-voice-assignment",
        )
        self.dialog.voice_library.select(
            saved_auto.character,
            route="voice",
            source_id=saved_auto.source_id,
            method="automatic",
        )
        self.plan = replace(self.plan, groups=(manual, fresh, saved_auto, self.other))
        self.dialog._voice_plan = self.plan
        session = Mock(supports_prefetch=True)
        self.service.supports_prefetch = True
        self.service.new_session.return_value = session

        self.dialog._prepare_summary_previews()
        self.run_tasks()

        calls = session.generate.call_args_list
        self.assertEqual(
            [call.args[1].character for call in calls[:3]],
            ["Automatic", "Fresh", "Manual"],
        )
        self.assertTrue(all(call.args[2] == "preset:marius" for call in calls[3:]))
        self.assertTrue(all(call.kwargs["automatic"] for call in calls))
        self.assertTrue(
            all(call.kwargs["text"] == COMPARISON_PREVIEW_TEXT for call in calls)
        )
        self.player.play_bytes.assert_not_called()

    def test_editing_another_voice_keeps_ready_and_pending_story_requests(self):
        session = Mock(supports_prefetch=True)
        self.service.supports_prefetch = True
        self.service.new_session.return_value = session
        self.dialog._prepare_summary_previews()
        self.pool.run_next()
        current = self.dialog.previews.summary.preparation_cancellation
        self.dialog.set_voice_editor_open(True)
        self.application.sendEvent(
            self.dialog.voice_confirmation, QEvent(QEvent.Type.Hide)
        )
        self.assertFalse(current.is_set())
        self.run_tasks()
        self.assertEqual(session.generate.call_count, 2)

        narrator = VoiceCandidate("preset:alba", "Alba", "alba", ())
        groups = tuple(
            replace(
                group, narrator_candidate=narrator, decision_context_sha256="a" * 64
            )
            for group in self.plan.groups
        )
        updated = replace(self.plan, groups=groups, synthesis_controls_sha256="b" * 64)
        self.dialog.voice_library.select(
            "Narrator", route="voice", source_id="preset:alba"
        )
        self.dialog._show_voice_confirmation(updated)
        self.dialog.set_voice_editor_open(False)
        self.run_tasks()
        self.assertEqual(
            [call.args[2] for call in session.generate.call_args_list],
            [self.group.source_id, "preset:marius", "preset:alba", "preset:alba"],
        )
        self.dialog._show_voice_confirmation(updated)
        self.assertFalse(self.pool.tasks)
        self.player.play_bytes.assert_not_called()

    def test_replacement_retains_pending_request_and_discards_obsolete_work(self):
        session = Mock(supports_prefetch=True)
        self.service.supports_prefetch = True
        self.service.new_session.return_value = session
        preview = self.dialog.previews.summary
        candidate = self.group.candidates[0]
        request = (self.plan, self.group, candidate.source_id, "First.")
        preview.prepare((request, (*request[:3], "Old.")))
        cancellation = preview.preparation_cancellation
        revised = replace(self.plan, voice_manifest_sha256="b" * 64)
        preview.prepare(((revised, *request[1:]), (revised, *request[1:3], "New.")))
        self.assertFalse(cancellation.is_set())
        self.assertEqual(len(self.pool.tasks), 1)
        self.run_tasks()
        self.assertEqual(
            [call.kwargs["text"] for call in session.generate.call_args_list],
            ["First.", "New."],
        )
        self.assertIs(session.generate.call_args.args[0], revised)
        session.generate.reset_mock()
        for change in (
            {"reference_transcript": "New transcript."},
            {"reference_sha256s": ("c" * 64,)},
            {"source_speaker": "another-speaker"},
        ):
            updated = replace(candidate, **change)
            group = replace(
                self.group, candidates=(updated,), candidate_inventory=(updated,)
            )
            plan = replace(revised, groups=(group,))
            preview.prepare(((plan, group, updated.source_id, "First."),))
            self.run_tasks()
            session.generate.assert_called_once()
            session.generate.reset_mock()
        for change in (
            {"synthesis_language": "French"},
            {"synthesis_model": "different-model"},
            {"synthesis_profile": "another-profile"},
            {"synthesis_backend": "fish-s2-pro"},
            {"pocket_voice_cloning": not plan.pocket_voice_cloning},
        ):
            plan = replace(plan, **change)
            preview.prepare(((plan, group, updated.source_id, "First."),))
            self.run_tasks()
            session.generate.assert_called_once()
            session.generate.reset_mock()
        self.player.play_bytes.assert_not_called()

    def test_background_ready_preview_plays_without_another_worker(self):
        preparing = Mock(supports_prefetch=True)
        preparing.peek.return_value = self.preview
        self.service.supports_prefetch = True
        self.service.peek.return_value = None
        self.service.new_session.return_value = preparing
        self.dialog._prepare_summary_previews()
        self.run_tasks()
        preparing.generate.reset_mock()
        self.select(self.group)

        self.row_button(self.group).click()

        self.assertEqual(self.pool.tasks, [])
        self.service.new_session.assert_called_once_with()
        preparing.generate.assert_not_called()
        self.player.play_bytes.assert_called_once_with(
            self.preview.path.read_bytes(), source=str(self.preview.path)
        )

    def test_stale_ready_preview_is_validated_in_worker_and_reused(self):
        for ready_owner in ("summary", "service"):
            with self.subTest(ready_owner=ready_owner):
                root = self.root / ready_owner
                plan, group, _manifest = ambiguous_fixture(root)
                source = group.candidates[0].source_id
                backend = FakeBackend("moss-tts")
                service = VoiceAuditionPreviewService(
                    root / "previews",
                    backend_factory=lambda *_args, **_kwargs: backend,
                )
                owner = VoiceAuditionCoordinator(service)
                self.addCleanup(owner.close)
                sessions = {name: owner.session() for name in ("summary", "service")}
                ready = sessions[ready_owner].generate(
                    plan, group, source, text=COMPARISON_PREVIEW_TEXT
                )
                metadata = ready.path.stat()
                os.utime(
                    ready.path,
                    ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 1_000_000_000),
                )
                player = Mock()
                preview = StoryVoicePreview(
                    sessions["service"],
                    self.dialog,
                    player=player,
                    thread_pool=self.pool,
                )
                self.addCleanup(preview.close)
                preview.session = sessions["summary"]

                with (
                    patch.object(service, "lookup", wraps=service.lookup) as lookup,
                    patch.object(
                        service,
                        "generate",
                        side_effect=AssertionError("regenerated ready audio"),
                    ),
                ):
                    preview.play(plan, group, source, COMPARISON_PREVIEW_TEXT)

                    lookup.assert_not_called()
                    player.play_bytes.assert_not_called()
                    self.assertEqual(len(self.pool.tasks), 1)
                    self.run_tasks()
                    lookup.assert_called_once()
                    player.play_bytes.assert_called_once_with(
                        ready.path.read_bytes(), source=str(ready.path)
                    )

                    preview.play(plan, group, source, COMPARISON_PREVIEW_TEXT)

                    self.assertEqual(self.pool.tasks, [])
                    lookup.assert_called_once()
                    self.assertEqual(player.play_bytes.call_count, 2)

    def test_leaving_summary_cancels_background_work_without_autoplay(self):
        session = Mock(supports_prefetch=True)
        self.service.supports_prefetch = True
        self.service.new_session.return_value = session
        self.dialog._prepare_summary_previews()
        cancellation = self.dialog.previews.summary.preparation_cancellation

        self.application.sendEvent(
            self.dialog.voice_confirmation, QEvent(QEvent.Type.Hide)
        )
        self.run_tasks()

        self.assertTrue(cancellation.is_set())
        session.close.assert_not_called()
        self.assertFalse(cancellation.stop_requested)
        session.generate.assert_not_called()
        self.player.play_bytes.assert_not_called()
        self.dialog.previews.summary.close()
        session.close.assert_called_once()

    def test_opening_voices_during_fish_synthesis_keeps_the_worker_warm(self):
        for automatic in (True, False):
            with self.subTest(automatic=automatic):
                started, release = Event(), Event()

                def render():
                    started.set()
                    self.assertTrue(release.wait(5))

                backend = FakeBackend("fish-s2-pro", on_render=render)
                factory = Mock(return_value=backend)
                service = VoiceAuditionPreviewService(
                    self.root / f"previews-{automatic}", backend_factory=factory
                )
                owner = VoiceAuditionCoordinator(service)
                self.addCleanup(owner.close)
                preview = self.dialog.previews.summary
                preview.service = owner.session()
                plan = replace(self.plan, synthesis_backend="fish-s2-pro")
                source = self.group.candidates[0].source_id
                request = (plan, self.group, source, "First line.")
                if automatic:
                    preview.prepare((request, (plan, self.group, source, "Queued.")))
                else:
                    preview.play(*request)
                with ThreadPoolExecutor() as pool:
                    task = pool.submit(self.pool.run_next)
                    try:
                        self.assertTrue(started.wait(5))
                        self.application.sendEvent(
                            self.dialog.voice_confirmation, QEvent(QEvent.Type.Hide)
                        )
                        self.assertFalse(backend.requests[0].cancellation_requested())
                    finally:
                        release.set()
                    task.result(timeout=5)

                editor = owner.session()
                editor.generate(plan, self.group, source, text="Different line.")
                factory.assert_called_once()
                self.assertEqual(
                    [item.text for item in backend.requests],
                    ["First line.", "Different line."],
                )
                self.application.processEvents()
                self.player.play_bytes.assert_not_called()
                preview.close()

    def test_explicit_stop_cancels_fish_preparation_and_preserves_loaded_backend(self):
        for automatic in (True, False):
            with self.subTest(automatic=automatic):
                started, release = Event(), Event()

                def render():
                    started.set()
                    self.assertTrue(release.wait(5))

                backend = FakeBackend("fish-s2-pro", on_render=render)
                factory = Mock(return_value=backend)
                owner = VoiceAuditionCoordinator(
                    VoiceAuditionPreviewService(
                        self.root / f"stopped-previews-{automatic}",
                        backend_factory=factory,
                    )
                )
                self.addCleanup(owner.close)
                preview = self.dialog.previews.summary
                preview.service = owner.session()
                plan = replace(self.plan, synthesis_backend="fish-s2-pro")
                source = self.group.candidates[0].source_id
                request = (plan, self.group, source, "First line.")
                if automatic:
                    preview.prepare((request, (plan, self.group, source, "Queued.")))
                else:
                    preview.play(*request)
                with ThreadPoolExecutor() as pool:
                    task = pool.submit(self.pool.run_next)
                    try:
                        self.assertTrue(started.wait(5))
                        if automatic:
                            preview.play(*request)
                        preview.stop(explicit=True)
                        task.result(timeout=2)
                        self.assertTrue(backend.requests[0].cancellation_requested())
                        self.assertIs(owner.service.backend, backend)
                        self.assertEqual(backend.shutdown_count, 0)
                    finally:
                        release.set()
                    task.result(timeout=5)
                owner._pool.submit(lambda: None).result(timeout=5)
                self.assertIsNone(
                    owner.service.lookup(plan, self.group, source, text="First line.")
                )
                backend.on_render = None
                owner.session().generate(plan, self.group, source, text="New line.")
                factory.assert_called_once()
                self.assertEqual(
                    [item.text for item in backend.requests],
                    ["First line.", "New line."],
                )
                self.run_tasks()
                self.player.play_bytes.assert_not_called()
                preview.close()

    def test_background_failure_does_not_skip_later_roles_or_block_navigation(self):
        session = Mock(supports_prefetch=True)
        session.generate.side_effect = [
            VoiceAuditionError("invalid reference"),
            self.preview,
            self.preview,
        ]
        self.service.supports_prefetch = True
        self.service.new_session.return_value = session
        self.dialog._prepare_summary_previews()
        cancellation = self.dialog.previews.summary.preparation_cancellation

        self.select(self.other)
        self.assertFalse(cancellation.is_set())
        self.run_tasks()

        self.assertEqual(
            [
                (call.args[1].group_id, call.args[2])
                for call in session.generate.call_args_list
            ],
            [
                (self.group.group_id, self.group.source_id),
                (self.other.group_id, "preset:marius"),
                (self.group.group_id, "preset:marius"),
            ],
        )
        self.assertTrue(self.dialog.continue_button.isEnabled())
        self.player.play_bytes.assert_not_called()

    def test_destroying_owner_cancels_queued_preparation(self):
        parent = QObject()
        session = Mock(supports_prefetch=True)
        self.service.supports_prefetch = True
        self.service.new_session.return_value = session
        preview = StoryVoicePreview(self.service, parent, thread_pool=self.pool)
        preview.prepare(((self.plan, self.group, self.group.source_id, "Hello."),))
        cancellation = preview.preparation_cancellation

        shiboken6.delete(parent)
        self.run_tasks()

        self.assertTrue(cancellation.is_set())
        session.close.assert_called_once()
        session.generate.assert_not_called()

    def test_unreviewed_role_previews_actual_narrator_fallback(self):
        self.select(self.group)

        self.row_button(self.other).click()
        self.run_tasks()

        self.assertEqual(self.service.generate.call_args.args[2], "preset:marius")

    def test_narrator_button_plays_inline_even_with_voices_editor_available(self):
        self.assertTrue(self.dialog.voice_confirmation.narrator_controls.isHidden())
        self.assertTrue(
            self.dialog.voice_confirmation.play_summary_narrator.isEnabled()
        )

        self.dialog.voice_confirmation.play_summary_narrator.click()
        self.run_tasks()

        self.assertEqual(self.service.generate.call_args.args[2], "preset:marius")
        self.dialog.game_narrator_chooser.assert_not_called()
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.property(
                "playbackState"
            ),
            "preparing",
        )
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.accessibleName(),
            "Preparing narrator preview",
        )
        self.assertIn(
            "Preparing narrator preview",
            self.dialog.voice_confirmation.play_summary_narrator.toolTip(),
        )
        self.dialog.voice_confirmation.play_summary_narrator.click()
        self.assertFalse(self.dialog.previews.summary.active)
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.text(), "Play"
        )
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.accessibleName(),
            "Play narrator preview",
        )
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.toolTip(),
            "Play narrator preview",
        )

    def test_switching_roles_discards_old_result_and_cancels_old_request(self):
        self.select(self.group)
        self.row_button(self.group).click()
        cancelled = self.dialog.previews.summary.cancellation

        self.select(self.other)
        self.assertTrue(cancelled.is_set())
        self.run_tasks()
        self.player.play_bytes.assert_not_called()
        self.assertEqual(self.row_status(self.group), "")
        self.assertEqual(self.row_status(self.other), "")

        self.row_button(self.other).click()
        self.run_tasks()
        self.player.play_bytes.assert_called_once()
        self.assertEqual(self.service.generate.call_args.args[2], "preset:marius")

    def test_row_stop_cancels_queued_result_without_playback(self):
        self.row_button(self.group).click()
        cancellation = self.dialog.previews.summary.cancellation
        self.assertEqual(self.row_button(self.group).text(), "Stop")
        self.assertEqual(self.row_button(self.other).text(), "Play")
        self.assertEqual(
            self.row_button(self.group).property("playbackState"), "preparing"
        )
        self.assertIn("Preparing", self.row_status(self.group))

        self.row_button(self.group).click()
        self.run_tasks()

        self.assertTrue(cancellation.is_set())
        self.assertFalse(self.dialog.previews.summary.active)
        self.assertTrue(cancellation.stop_requested)
        self.assertEqual(self.row_button(self.group).text(), "Play")
        self.assertEqual(self.row_status(self.group), "")
        self.assertEqual(self.row_status(self.other), "")
        self.player.play_bytes.assert_not_called()

    def test_clicking_another_row_does_not_attribute_old_result_to_new_row(self):
        self.row_button(self.group).click()
        cancellation = self.dialog.previews.summary.cancellation

        self.row_button(self.other).click()

        self.assertTrue(cancellation.is_set())
        self.assertEqual(self.row_button(self.group).text(), "Play")
        self.assertEqual(
            self.row_button(self.other).property("playbackState"), "preparing"
        )
        self.assertEqual(self.row_status(self.group), "")
        pending_status = self.row_status(self.other)
        self.assertIn("Preparing", pending_status)
        self.pool.run_next()
        self.application.processEvents()
        self.player.play_bytes.assert_not_called()
        self.assertEqual(self.row_status(self.group), "")
        self.assertEqual(self.row_status(self.other), pending_status)

        self.run_tasks()

        self.player.play_bytes.assert_called_once()
        self.assertEqual(self.service.generate.call_args.args[1], self.other)
        self.assertIn("Starting", self.row_status(self.other))
        self.assertEqual(self.dialog.voice_confirmation.status.toPlainText(), "")

    def test_replacing_plan_cancels_old_result_and_uses_updated_assignment(self):
        self.row_button(self.group).click()
        cancellation = self.dialog.previews.summary.cancellation
        updated_group = replace(self.group, source_id="preset:alba")
        updated_plan = replace(self.plan, groups=(updated_group, self.other))
        self.dialog._voice_plan = updated_plan

        self.dialog._show_voice_confirmation(updated_plan)
        self.run_tasks()

        self.assertTrue(cancellation.is_set())
        self.assertEqual(self.row_button(updated_group).text(), "Play")
        self.assertEqual(self.row_status(updated_group), "")
        self.player.play_bytes.assert_not_called()

        self.row_button(updated_group).click()
        self.run_tasks()

        self.player.play_bytes.assert_called_once()
        self.assertEqual(
            self.service.generate.call_args.args,
            (updated_plan, updated_group, "preset:alba"),
        )

    def test_narrator_and_row_share_one_active_preview(self):
        self.row_button(self.group).click()
        self.run_tasks()
        self.assertEqual(
            self.row_button(self.group).property("playbackState"), "preparing"
        )
        self.player.stop.reset_mock()

        self.dialog.voice_confirmation.play_summary_narrator.click()
        self.run_tasks()

        self.player.stop.assert_called()
        self.assertEqual(self.row_button(self.group).text(), "Play")
        self.assertEqual(self.row_status(self.group), "")
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.property(
                "playbackState"
            ),
            "preparing",
        )
        self.assertIn(
            "Starting",
            self.dialog.voice_confirmation.play_summary_narrator.accessibleDescription(),
        )
        self.assertEqual(self.dialog.voice_confirmation.status.toPlainText(), "")

        self.row_button(self.other).click()
        self.run_tasks()

        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.text(), "Play"
        )
        self.assertEqual(
            self.row_button(self.other).property("playbackState"), "preparing"
        )
        self.assertIn("Starting", self.row_status(self.other))
        self.assertEqual(self.dialog.voice_confirmation.status.toPlainText(), "")

    def test_dirty_plan_blocks_row_and_narrator_preview(self):
        self.enterContext(pocket_model_readiness(not self.plan.pocket_voice_cloning))
        self.dialog._narrator_choice_changed()

        self.assertTrue(
            self.dialog._voice_review().needs_update(self.dialog.voice_library)
        )
        for group in (self.group, self.other):
            self.assertFalse(self.row_button(group).isEnabled())
            self.row_button(group).click()
            self.dialog.previews.play(group.group_id)
        self.assertFalse(
            self.dialog.voice_confirmation.play_summary_narrator.isEnabled()
        )
        self.dialog.voice_confirmation.play_summary_narrator.click()
        self.dialog.previews.play("narrator")
        self.run_tasks()

        self.assertFalse(self.dialog.previews.summary.active)
        self.service.generate.assert_not_called()
        self.player.play_bytes.assert_not_called()

    def test_ready_sample_plays_without_waiting_for_cancelled_worker(self):
        self.service.supports_prefetch = True
        session = Mock(supports_prefetch=True)
        session.peek.return_value = None
        self.service.peek.return_value = None
        self.service.new_session.return_value = session
        self.select(self.group)
        self.row_button(self.group).click()
        old_request = self.dialog.previews.summary.cancellation
        self.assertEqual(len(self.pool.tasks), 1)

        self.select(self.other)
        session.peek.return_value = self.preview
        self.row_button(self.other).click()

        self.assertTrue(old_request.is_set())
        self.assertEqual(len(self.pool.tasks), 1)
        self.player.play_bytes.assert_called_once_with(
            self.preview.path.read_bytes(), source=str(self.preview.path)
        )
        self.run_tasks()
        self.player.play_bytes.assert_called_once_with(
            self.preview.path.read_bytes(), source=str(self.preview.path)
        )

    def test_leaving_summary_cancels_and_suppresses_autoplay(self):
        self.select(self.group)
        self.row_button(self.group).click()
        cancellation = self.dialog.previews.summary.cancellation

        self.application.sendEvent(
            self.dialog.voice_confirmation, QEvent(QEvent.Type.Hide)
        )
        self.run_tasks()

        self.assertTrue(cancellation.is_set())
        self.player.play_bytes.assert_not_called()
        self.assertFalse(self.dialog.previews.summary.active)

    def test_manifest_change_before_queued_result_is_delivered_blocks_playback(self):
        plan, group, manifest = ambiguous_fixture(self.root / "late")
        backend = FakeBackend("moss-tts")
        service = VoiceAuditionPreviewService(
            self.root / "late-previews",
            backend_factory=lambda *_args, **_kwargs: backend,
        )
        self.addCleanup(service.close)
        preview = self.dialog.previews.summary
        preview.service = service
        preview.play(plan, group, group.candidates[0].source_id, group.sample_text)
        with ThreadPoolExecutor() as pool:
            pool.submit(self.pool.run_next).result(timeout=5)
        self.player.play_bytes.assert_not_called()
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with self.assertLogs("vntts.pregeneration.ui.voice_preview", level="ERROR"):
            self.application.processEvents()
        self.player.play_bytes.assert_not_called()
        self.assertFalse(preview.active)
        self.assertIn(
            "inputs changed", self.dialog.voice_confirmation.status.toPlainText()
        )

    def test_changed_preview_is_rejected_before_playback(self):
        self.select(self.group)
        self.row_button(self.group).click()
        self.preview.path.write_bytes(b"changed")

        with self.assertLogs(
            "vntts.pregeneration.ui.voice_preview", level="ERROR"
        ) as logged:
            self.run_tasks()

        self.player.play_bytes.assert_not_called()
        self.assertIn(
            "changed after validation",
            self.dialog.voice_confirmation.status.toPlainText(),
        )
        self.assertIn(
            "Unable to validate or start selected voice preview", logged.output[0]
        )

    def test_missing_narrator_explains_fallback_instead_of_using_candidate(self):
        self.select(self.other)
        self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(0)
        self.assertFalse(
            self.dialog.voice_confirmation.play_summary_narrator.isEnabled()
        )
        self.assertEqual(
            self.dialog.voice_confirmation.play_summary_narrator.toolTip(),
            "Choose a narrator voice in Voices.",
        )

        self.row_button(self.other).click()

        self.assertIn(
            "Choose a narrator", self.dialog.voice_confirmation.status.toPlainText()
        )
        self.service.generate.assert_not_called()
        self.assertEqual(self.pool.tasks, [])

    def test_summary_preview_actions_fit_compact_width_with_larger_font(self):
        font = self.dialog.font()
        font.setPointSizeF(font.pointSizeF() * 2)
        self.dialog.setFont(font)
        self.dialog.resize(620, 440)
        self.dialog.show()
        self.application.processEvents()

        viewport = self.dialog.voice_confirmation
        for button in (
            self.row_button(self.group),
            self.dialog.voice_confirmation.inspect_character_voice,
            self.dialog.voice_confirmation.back_to_story_selection,
            self.dialog.voice_confirmation.play_summary_narrator,
            self.dialog.voice_confirmation.edit_confirmed_narrator,
        ):
            with self.subTest(button=button.text()):
                left = button.mapTo(viewport, QPoint()).x()
                self.assertGreaterEqual(left, 0)
                self.assertLessEqual(left + button.width(), viewport.width())

    def test_confirmation_has_its_own_optional_scroll_from_story_selection(self):
        self.dialog.content_scroll.hide()

        self.dialog._show_voice_confirmation(self.plan)

        self.assertTrue(self.dialog.content_scroll.isHidden())
        self.assertTrue(self.dialog.voice_confirmation.options_scroll.isHidden())
        self.assertFalse(self.dialog.voice_confirmation.isHidden())

        self.dialog.voice_confirmation.more_voice_actions_toggle.setChecked(True)

        self.assertFalse(self.dialog.voice_confirmation.options_scroll.isHidden())

    @patch(
        "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
        return_value=False,
    )
    def test_narrator_configuration_keeps_model_identity_without_duplicate_label(
        self, _native
    ):
        model = "/models/huggingface/openmoss/MOSS-TTS-Local-Transformer-v1.5-MLX-int8"
        self.dialog._voice_plan = replace(
            self.plan, synthesis_backend="moss-tts", synthesis_model=model
        )

        self.dialog._show_voice_confirmation(self.dialog._voice_plan)

        self.assertFalse(hasattr(self.dialog, "voice_engine_details"))
        self.assertNotIn(
            model, self.dialog.voice_confirmation.confirmed_narrator.text()
        )
        self.assertIn(model, self.dialog.narrator.configuration_label())
        self.dialog._narrator_choice_changed()
        self.assertIn(model, self.dialog.narrator.configuration_label())


if __name__ == "__main__":
    unittest.main()

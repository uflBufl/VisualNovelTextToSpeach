"""The public role/source host delegates audio editing to the shared panel."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.pocket_model_fixtures import installed_speech_models, pocket_model_readiness

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtGui import QColor, QPixmap, QRegion
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QLabel,
)
from shiboken6 import isValid
from vntts_artifacts.file_integrity import sha256_file

from tests.pregeneration.job_fixtures import (
    FakeBackend,
    ambiguous_fixture,
    clean_wav_bytes,
)
from tests.qt_task_fixtures import ManualThreadPool
from tests.story_fixtures import write_content
from tests.symlink_support import symlink_or_skip
from tests.voice_manifest_fixtures import (
    write_manifest,
    write_player_candidate_manifest,
)
from vntts.game_narrator import (
    bind_voice_library_selection,
    game_character_preview_plan,
    imported_character_preview_plan,
    load_original_reference,
    narrator_preview_plan,
)
from vntts.game_narrator_ui import GameNarratorDialog
from vntts.inline_notice import ERROR_ACCENT
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore, voice_catalog_for_manifest
from vntts.pregeneration.playback.audition import (
    VoiceAuditionError,
    VoiceAuditionPreviewService,
)
from vntts.pregeneration.ui.audition import ReferenceColumn
from vntts.reading.content.story_index import inspect_story_index
from vntts.reference_quality import analyze_reference_bytes
from vntts.runtime_config import initialize_voice_registry
from vntts.settings import AppSettings
from vntts.speech.backends.fish.model import MODEL_IDENTITY, MODEL_REPO
from vntts.speech.voice_candidate import PregenerationVoiceError
from vntts.voice_library import VoiceLibrary
from vntts.voice_roles import CharacterEntry, VoiceMode
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class GameNarratorTest(unittest.TestCase):
    def test_standalone_pocket_editor_warms_on_show_and_releases_renderer_on_close(
        self,
    ):
        started, released = Event(), Event()
        settings = self.settings.with_live_model("pocket-tts")

        def load(_settings, *, cancel_event):
            started.set()
            cancel_event.wait(5)

        with (
            patch(
                "vntts.game_narrator_ui.VoiceAuditionPreviewService",
                return_value=self.service,
            ),
            patch.object(self.service, "warmup", side_effect=load) as warmup,
            patch.object(self.service, "close", side_effect=released.set) as close,
        ):
            dialog = GameNarratorDialog(
                settings,
                importer=self.importer,
                thread_pool=self.pool,
                player=self.player,
                voice_library=self.library,
                use_offline_engine=False,
                model_setup=Mock(),
            )
            warmup.assert_not_called()
            dialog.show()
            self.assertTrue(started.wait(5))
            self.close_editor(dialog)
            self.assertTrue(warmup.call_args.kwargs["cancel_event"].is_set())
            self.assertTrue(released.wait(5))
            close.assert_called_once()

    def test_pocket_preset_preview_ignores_profile_retained_from_another_engine(self):
        plan = narrator_preview_plan(
            AppSettings(speech_backend="pocket-tts", tts_profile="stable"),
            None,
            "preset:alba",
            "Hello.",
        )
        self.assertEqual(plan.synthesis_profile, "default")

    def test_zonos_preview_uses_automatic_voice_until_a_recording_is_selected(self):
        settings = self.settings.updated(
            speech_backend="zonos3-mini", voice_manifest=None
        )
        dialog = self.editor(settings=settings, wait_for_initial_role=False)
        dialog._catalog = None
        plan = dialog._narrator_plan(settings)
        self.assertIsNone(plan.voice_manifest)
        self.assertEqual(plan.groups[0].candidates[0].source_id, "default")
        recording = self.manifest.parent / "references" / "rhiannon.wav"
        plan = dialog._narrator_plan(settings.updated(tts_speaker_wav=str(recording)))
        self.assertEqual(
            plan.groups[0].candidates[0].reference_sha256s, (sha256_file(recording),)
        )
        with self.assertRaises((ValueError, OSError)):
            dialog._narrator_plan(
                settings.updated(tts_speaker_wav=str(self.root / "missing.wav"))
            )

        binding = self.library.select(
            "Narrator", route="voice", source_id="preset:alba", method="manual"
        )
        saved, source = dialog._saved_role_voice("Narrator", True)
        self.assertEqual((saved, source), (binding, "default"))
        plan = dialog._narrator_plan(settings)
        self.assertEqual(plan.groups[0].candidates[0].source_id, "default")
        self.assertEqual(self.library.binding("Narrator"), binding)

    def test_pocket_assignment_policy_uses_default_profile(self):
        dialog = self.editor(
            settings=self.settings.updated(
                speech_backend="pocket-tts", tts_profile="stable"
            )
        )
        with patch.object(dialog.voice_panel, "start_policy") as show_policy:
            dialog._show_policy("automatic", "Automatic")
        self.assertEqual(show_policy.call_args.args[0].synthesis_profile, "default")

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(installed_speech_models())
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.library = VoiceLibrary(self.root / "library")
        self.pool = ManualThreadPool()
        self.backend = FakeBackend("moss-tts")
        self.service = VoiceAuditionPreviewService(
            self.root / "previews",
            backend_factory=lambda *_args, **_kwargs: self.backend,
        )
        self.addCleanup(self.service.close)
        self.player = Mock()
        self.manifest = self.narrator_manifest(self.root / "voices")
        self.settings = AppSettings(
            speech_backend="moss-tts", voice_manifest=str(self.manifest)
        )
        self.importer = Mock()
        self.importer.selected_installation_root.return_value = None
        self.importer.narrator_characters.return_value = ()
        self.library_patch = patch(
            "vntts.game_narrator.application_voice_library", return_value=self.library
        )
        self.library_patch.start()
        self.addCleanup(self.library_patch.stop)

    def drain(self):
        for _ in range(100):
            self.application.processEvents()
            if not self.pool.tasks:
                return
            self.pool.run_next()
        self.fail("Voice editor did not become idle")

    def editor(
        self,
        *,
        settings=None,
        wait_for_initial_role=True,
        use_offline_engine=False,
        defer_voice_context=False,
    ):
        settings = settings or self.settings
        self.backend.name = (
            settings.offline_speech_backend
            if use_offline_engine
            else settings.speech_backend
        )
        dialog = GameNarratorDialog(
            settings,
            importer=self.importer,
            preview_service=self.service,
            thread_pool=self.pool,
            player=self.player,
            voice_library=self.library,
            use_offline_engine=use_offline_engine,
            defer_voice_context=defer_voice_context,
        )
        self.addCleanup(self.close_editor, dialog)
        if wait_for_initial_role:
            self.application.processEvents()
            self.drain()
        return dialog

    def close_editor(self, dialog):
        dialog.reject()
        self.drain()
        self.assertFalse(dialog.active)
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(dialog))

    def open_voice_menu(self, dialog):
        dialog.voice_menu.popup(
            dialog.voice_heading.mapToGlobal(dialog.voice_heading.rect().bottomLeft())
        )
        self.application.processEvents()
        self.drain()
        self.assertTrue(dialog.voice_menu.isVisible())

    def voice_item(self, dialog, source):
        item = next(
            (
                dialog.voice_choices.item(row)
                for row in range(dialog.voice_choices.count())
                if dialog.voice_choices.item(row).data(Qt.ItemDataRole.UserRole)
                == source
            ),
            None,
        )
        self.assertIsNotNone(item, source)
        return item

    def select(self, dialog, mode, *, role="Narrator", source=None):
        dialog.select_role(role)
        self.drain()
        if mode in {"narrator", "automatic"}:
            button = (
                dialog.use_narrator if mode == "narrator" else dialog.reset_automatic
            )
            button.click()
        else:
            self.assertIn(mode, {"donor", "preset"})
            self.assertIsNotNone(source)
            dialog._populate_voice_menu()
            dialog._pick_voice(self.voice_item(dialog, source))
        self.drain()

    def listen(self, dialog, *, original=False):
        (
            dialog.voice_panel.a_original if original else dialog.voice_panel.a_play
        ).click()
        self.drain()
        self.assertTrue(
            dialog.voice_panel.a_use.isEnabled(),
            dialog.voice_panel.status.toPlainText(),
        )

    def save(self, dialog):
        dialog.voice_panel.a_use.click()
        self.drain()
        self.assertEqual(
            dialog.result(),
            QDialog.DialogCode.Accepted,
            dialog.voice_panel.status.toPlainText(),
        )

    @staticmethod
    def narrator_manifest(root):
        manifest = write_manifest(root, rhiannon=clean_wav_bytes())
        (root / "references" / "centurion.wav").write_bytes(
            clean_wav_bytes(amplitude=0.2)
        )
        return manifest

    def test_footer_transfer_retires_original_layout_items(self):
        build_actions = GameNarratorDialog._build_editor_actions
        valid_after_transfer = []

        def capture_items(dialog, content):
            panel = dialog.voice_panel
            old_items = tuple(
                panel.outcome_actions.itemAt(panel.outcome_actions.indexOf(widget))
                for widget in (panel.retry_save_button, panel.a_use)
            )
            self.assertTrue(all(item is not None for item in old_items))
            build_actions(dialog, content)
            valid_after_transfer.extend(isValid(item) for item in old_items)

        with patch.object(GameNarratorDialog, "_build_editor_actions", capture_items):
            self.editor()

        self.assertEqual(valid_after_transfer, [False, False])

    def test_save_and_cancel_stay_visible_outside_scrolling_content(self):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        font = dialog.font()
        font.setPointSizeF(font.pointSizeF() * 2)
        dialog.setFont(font)
        dialog.resize(860, 560)
        dialog.voice_panel.current_text.body.setText(
            "Long reference transcript. " * 120
        )
        dialog.show()
        self.application.processEvents()
        scroll = dialog.content_scroll
        self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
        for position in (0, scroll.verticalScrollBar().maximum()):
            scroll.verticalScrollBar().setValue(position)
            self.application.processEvents()
            for button in (dialog.cancel_button, dialog.voice_panel.a_use):
                self.assertIs(button.parentWidget(), dialog)
                self.assertTrue(button.isVisible())
                self.assertTrue(dialog.rect().contains(button.geometry()))
                self.assertGreater(
                    button.y(), scroll.mapTo(dialog, scroll.rect().bottomLeft()).y()
                )

    def test_preview_failures_stay_visible_and_independent_above_footer(self):
        self.bind_narrator()
        bindings = self.library.bindings()
        cause = (
            "Unable to start the voice preview model: "
            "zonos3-mini isolated worker failed health check: No module named 'psutil'"
        )
        for font_scale in (1, 2):
            with self.subTest(font_scale=font_scale):
                dialog = self.editor()
                self.select(dialog, "donor", source="character:centurion")
                panel = dialog.voice_panel
                panel.preview_text.setPlainText(
                    f"Compare voices at font scale {font_scale}."
                )
                font = dialog.font()
                font.setPointSizeF(font.pointSizeF() * font_scale)
                dialog.setFont(font)
                dialog.resize(900, 650)
                dialog.show()
                self.application.processEvents()
                self.assertTrue(panel.messages.isHidden())
                with (
                    patch.object(
                        self.service, "generate", side_effect=RuntimeError(cause)
                    ),
                    patch("vntts.support.record_game_import"),
                ):
                    panel.a_play.click()
                    self.drain()
                    candidate_message = panel.status.toPlainText()
                    self.assertIn("Centurion", candidate_message)
                    self.assertIn(cause, candidate_message)
                    self.assertIn("retry", candidate_message)
                    self.assertTrue(panel.current_status.isHidden())
                    self.assertTrue(panel._candidate_notice.icon.isVisible())
                    self.assertEqual(
                        panel._candidate_notice.grab().toImage().pixelColor(1, 1),
                        ERROR_ACCENT,
                    )
                    self.assertEqual(panel.status.verticalScrollBar().maximum(), 0)
                    self.assertGreaterEqual(
                        panel.status.viewport().height(),
                        panel.status.document().size().height(),
                    )
                    panel.current_play.click()
                    self.drain()
                current_message = panel.current_status.toPlainText()
                self.assertIn("Rhiannon", current_message)
                self.assertIn(cause, current_message)
                self.assertEqual(panel.status.toPlainText(), candidate_message)
                self.assertTrue(panel.a_use.isEnabled())
                scroll = dialog.content_scroll
                for position in (0, scroll.verticalScrollBar().maximum()):
                    scroll.verticalScrollBar().setValue(position)
                    panel._refresh_runtime()
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
                    self.application.processEvents()
                    self.assertIs(panel.messages.parentWidget(), dialog)
                    for field in (panel.status, panel.current_status):
                        self.assertTrue(field.isVisible())
                        self.assertEqual(field.visibleRegion(), QRegion(field.rect()))
                        self.assertGreater(
                            field.mapTo(dialog, field.rect().topLeft()).y(),
                            dialog.editor_body.geometry().bottom(),
                        )
                        self.assertLess(
                            field.mapTo(dialog, field.rect().bottomLeft()).y(),
                            dialog.cancel_button.y(),
                        )
                panel.current_play.click()
                self.drain()
                self.assertNotIn(cause, panel.current_status.toPlainText())
                self.assertEqual(panel.status.toPlainText(), candidate_message)
                self.assertTrue(panel.a_use.isEnabled())
                panel.a_play.click()
                self.drain()
                self.assertNotIn(cause, panel.status.toPlainText())
                self.assertTrue(panel.a_use.isEnabled())
                self.assertEqual(self.library.bindings(), bindings)
                dialog.hide()

    def test_candidate_failure_does_not_remain_after_source_becomes_unavailable(self):
        dialog = self.editor()
        dialog.resize(900, 650)
        dialog.show()
        self.select(dialog, "donor", source="character:centurion")
        panel = dialog.voice_panel
        with (
            patch.object(
                self.service, "generate", side_effect=RuntimeError("engine unavailable")
            ),
            patch("vntts.support.record_game_import"),
        ):
            panel.a_play.click()
            self.drain()
        self.assertIn("Centurion", panel.status.toPlainText())
        self.select(dialog, "donor", source="character:rhiannon")
        self.assertTrue(panel.status.isHidden())
        self.assertNotIn("Centurion", panel.status.toPlainText())
        self.select(dialog, "donor", source="character:centurion")
        with (
            patch.object(
                self.service, "generate", side_effect=RuntimeError("engine unavailable")
            ),
            patch("vntts.support.record_game_import"),
        ):
            panel.a_play.click()
            self.drain()
        self.assertIn("Centurion", panel.status.toPlainText())
        dialog._choose("donor")
        self.drain()
        panel._refresh_runtime()
        self.assertTrue(panel.isHidden())
        self.assertTrue(panel.status.isHidden())
        self.assertNotIn("Centurion", panel.status.toPlainText())

    def test_saved_label_stays_separate_from_story_plan_and_current_audition(self):
        plan, group, _manifest = ambiguous_fixture(self.root / "saved-story")
        self.library.select(group.character, route="voice", source_id="preset:alba")
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        dialog.set_voice_context(
            plan, character=group.character, story_titles=("Story one", "Story two")
        )
        self.drain()
        self.assertEqual(
            dialog.voice_panel.current_voice_label.text().casefold(), "alba"
        )
        self.assertIn("Story one", dialog.role_heading.toolTip())
        self.assertNotIn("Story one", dialog.role_heading.text())
        self.select(dialog, "preset", role=group.character, source="preset:marius")
        self.assertEqual(
            dialog.voice_panel.current_voice_label.text().casefold(), "alba"
        )
        self.assertEqual(self.library.binding(group.character).source_id, "preset:alba")
        self.assertTrue(dialog.status.isHidden())

    def test_cancel_after_comparing_voices_keeps_the_character_on_narrator(self):
        self.bind_narrator()
        self.library.select("Bob", route="narrator")
        before = self.library.bindings()
        dialog = self.editor()
        dialog.show()
        dialog.select_role("Bob")
        self.drain()
        self.select(dialog, "donor", role="Bob", source="character:centurion")
        self.assertEqual(dialog.voice_panel.current_voice_label.text(), "Rhiannon")
        self.assertIn("Narrator", dialog.voice_panel.current_voice_label.toolTip())
        selected = dialog.voice_panel.current_selection
        self.assertTrue(dialog.voice_panel.a_use.isEnabled())
        dialog.voice_panel.current_original.click()
        self.drain()
        self.assertEqual(dialog.voice_panel.current_selection, selected)
        self.assertTrue(dialog.voice_panel.a_use.isEnabled())

        self.listen(dialog, original=True)
        references = self.manifest.parent / "references"
        self.assertEqual(
            [call.args[0] for call in self.player.play_bytes.call_args_list],
            [
                (references / name).read_bytes()
                for name in ("rhiannon.wav", "centurion.wav")
            ],
        )
        self.assertEqual(self.library.bindings(), before)
        finished = []
        dialog.finished.connect(finished.append)
        dialog.cancel_button.click()
        self.drain()
        self.assertEqual(finished, [QDialog.DialogCode.Rejected])
        self.assertEqual(self.library.bindings(), before)

    def test_current_audition_rejects_binding_change_during_generation(self):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        dialog.voice_panel.current_play.click()
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        self.drain()
        self.player.play_bytes.assert_not_called()
        self.assertIn(
            "Current voice changed", dialog.voice_panel.current_status.toPlainText()
        )
        self.assertTrue(dialog.voice_panel.a_use.isEnabled())

    def test_current_original_unavailable_does_not_block_new_voice(self):
        self.bind_narrator()
        for reference in self.library.resolve_source_paths("Narrator"):
            reference.unlink()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        self.assertFalse(dialog.voice_panel.current_original.isEnabled())
        self.assertFalse(dialog.voice_panel.current_voice_box.isHidden())
        self.assertTrue(dialog.voice_panel.current_text.body.text())
        self.listen(dialog, original=True)

    def test_saved_voice_auditions_and_returning_to_it_leave_save_disabled(self):
        self.bind_narrator()
        before = self.library.bindings()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:rhiannon")
        panel = dialog.voice_panel
        changed = Mock()
        dialog.settingsChanged.connect(changed)
        self.assertEqual(panel.a_use.toolTip(), "")
        for action in (panel.a_original, panel.a_play, panel.a_play):
            action.click()
            self.drain()
            self.assertFalse(panel.a_use.isEnabled())
            self.assertEqual(panel.a_use.toolTip(), "")
            self.assertFalse(dialog._settings_dirty)
            panel.use_a()
            self.drain()
            self.assertEqual(self.library.bindings(), before)
        changed.assert_not_called()
        self.select(dialog, "donor", source="character:centurion")
        self.assertTrue(dialog._settings_dirty)
        self.assertEqual(panel.a_use.toolTip(), "")
        self.listen(dialog)
        self.assertEqual(panel.a_use.toolTip(), "")
        self.select(dialog, "donor", source="character:rhiannon")
        self.assertFalse(dialog._settings_dirty)
        self.assertFalse(panel.a_use.isEnabled())
        self.assertEqual(panel.a_use.toolTip(), "")
        self.assertEqual(self.library.bindings(), before)

    def test_saved_voice_transcript_edit_and_restore_update_save(self):
        self.bind_narrator()
        dialog = self.editor(settings=self.settings.updated(speech_backend="qwen-tts"))
        self.select(dialog, "donor", source="character:rhiannon")
        panel = dialog.voice_panel
        self.assertFalse(dialog._settings_dirty)
        panel.add_reference_transcript.click()
        panel.reference_transcript.setPlainText("The actual reference words.")
        self.assertTrue(dialog._settings_dirty)
        self.assertTrue(panel.a_use.isEnabled())
        self.listen(dialog, original=True)
        panel.reference_transcript.clear()
        panel.a_original.click()
        self.drain()
        self.assertFalse(dialog._settings_dirty)
        self.assertFalse(panel.a_use.isEnabled())

    def test_audition_waits_for_saved_voice_comparison_to_finish(self):
        self.bind_narrator()
        dialog = self.editor()
        for source, changed in (("rhiannon", False), ("centurion", True)):
            with self.subTest(source=source):
                self.select(dialog, "donor", source=f"character:{source}")
                dialog._load_current_voice()
                current_task = self.pool.tasks.pop(0)
                try:
                    dialog.voice_panel.a_original.click()
                    self.drain()
                    self.assertEqual(dialog.voice_panel.a_use.isEnabled(), changed)
                finally:
                    current_task.run()
                    self.drain()
                self.assertEqual(dialog.voice_panel.a_use.isEnabled(), changed)
                self.assertEqual(dialog._settings_dirty, changed)

    def test_builtin_source_follows_effective_preview_backend(self):
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        saved = self.library.binding("Narrator")
        settings = self.settings.updated(offline_speech_backend="pocket-tts")
        dialog = self.editor(settings=settings)
        self.assertEqual(len(dialog._preset_choices), 0)
        self.assertNotEqual(dialog._mode, "preset")
        self.assertIn("unavailable", dialog.voice_panel.current_text.body.text())
        self.assertEqual(self.library.binding("Narrator"), saved)

        pocket = self.editor(settings=settings, use_offline_engine=True)
        self.assertGreater(len(pocket._preset_choices), 0)
        self.select(pocket, "preset", source="preset:alba")
        self.assertEqual(pocket._selected_preset, "preset:alba")
        self.assertEqual(self.library.binding("Narrator"), saved)

    def test_xtts_builtin_voice_previews_saves_and_reopens_in_stories(self):
        settings = self.settings.updated(
            offline_speech_backend="coqui-xtts", xtts_terms_accepted=True
        )
        dialog = self.editor(settings=settings, use_offline_engine=True)
        source = "preset:Chandra MacFarland"
        self.assertNotIn("preset:alba", dialog._preset_choices)
        self.select(dialog, "preset", source=source)
        self.assertEqual(
            dialog._preset_choices[dialog._selected_preset], "Chandra MacFarland"
        )
        self.assertFalse(dialog.voice_panel.a_original.isEnabled())
        self.listen(dialog)
        self.assertEqual(self.backend.requests[-1].voice, "Chandra MacFarland")
        self.assertIsNone(self.backend.requests[-1].seed)
        self.save(dialog)
        saved = self.library.binding("Narrator")
        self.assertEqual(saved.source_id, source)
        self.assertEqual(saved.source_sha256s, ())

        live = self.editor(settings=settings)
        self.assertEqual(len(live._preset_choices), 0)
        self.assertEqual(self.library.binding("Narrator"), saved)
        again = self.editor(settings=settings, use_offline_engine=True)
        self.assertEqual(again._selected_preset, source)
        self.assertFalse(again.voice_panel.a_use.isEnabled())

    def test_reference_browser_and_comparison_share_existing_preview_controls(self):
        self.library.select("Narrator", route="voice", source_id="preset:marius")
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        self.select(dialog, "donor", source="character:centurion")
        panel = dialog.voice_panel
        self.assertIs(panel.phrase_box.parentWidget(), dialog.editor_body)
        self.assertIs(
            panel.current_voice_box.parentWidget(), dialog.listening_comparison
        )
        self.assertIs(panel.parentWidget(), dialog.listening_comparison)
        self.assertIs(panel.reference_browser.parentWidget(), dialog.editor_body)
        self.assertEqual(panel.a_use.text(), "Save")
        phrase = "A shared comparison phrase."
        panel.preview_text.setPlainText(phrase)
        self.select(dialog, "preset", source="preset:alba")
        self.assertEqual(panel.preview_text.toPlainText(), phrase)
        self.assertTrue(panel.reference_browser.isHidden())
        self.assertFalse(panel.a_original.isEnabled())
        self.assertTrue(panel.a_play.isEnabled())
        with patch.object(
            self.service, "generate", wraps=self.service.generate
        ) as generate:
            panel.current_play.click()
            self.drain()
            panel.a_play.click()
            self.drain()
        self.assertEqual(
            [call.args[2] for call in generate.call_args_list],
            ["preset:marius", "preset:alba"],
        )
        self.assertEqual(
            [request.text for request in self.backend.requests], [phrase, phrase]
        )
        self.select(dialog, "donor", source="character:centurion")
        dialog.show()
        self.application.processEvents()
        self.assertTrue(panel.reference_browser.isHidden())
        self.assertTrue(panel.a_original.isVisible())
        self.assertTrue(dialog.content_scroll.isVisible())
        self.assertLess(
            panel.mapTo(dialog, panel.rect().bottomLeft()).y(),
            panel.phrase_box.mapTo(dialog, QPoint()).y(),
        )
        self.assertLess(
            panel.current_voice_box.geometry().right(), panel.geometry().left()
        )
        self.assertLess(dialog.content_scroll.geometry().bottom(), panel.phrase_box.y())

    def test_embedded_listening_controls_remain_visible_while_details_scroll(self):
        from vntts.dashboard_ui import ControlDashboard
        from vntts.theme import apply_north_theme

        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        panel = dialog.voice_panel
        panel.candidate_text.body.setText("Long candidate transcript. " * 100)
        panel.current_text.body.setText("Long saved transcript. " * 100)
        with patch(
            "vntts.voice_roles.application_voice_library", return_value=self.library
        ):
            dashboard = ControlDashboard(self.settings, window_provider=lambda: ())
        dashboard.embed_narrator(dialog)
        previous_style = self.application.styleSheet()
        previous_palette = self.application.palette()
        try:
            dashboard.show()
            for scheme in (Qt.ColorScheme.Dark, Qt.ColorScheme.Light):
                apply_north_theme(self.application, scheme)
                for width, height in ((860, 560), (620, 500), (1100, 800)):
                    with self.subTest(scheme=scheme, width=width, height=height):
                        dashboard.resize(width, height)
                        self.application.processEvents()
                        self.assertEqual(dashboard.size().toTuple(), (width, height))
                        label = panel.current_voice_label
                        self.assertGreaterEqual(
                            label.width(),
                            label.fontMetrics().horizontalAdvance(label.text()),
                        )
                        scroll = dialog.content_scroll.verticalScrollBar()
                        for position in (0, scroll.maximum()):
                            scroll.setValue(position)
                            self.application.processEvents()
                            for button in (
                                panel.current_original,
                                panel.current_play,
                                panel.a_original,
                                panel.a_play,
                            ):
                                self.assertEqual(
                                    button.visibleRegion(), QRegion(button.rect())
                                )
        finally:
            dashboard.hide()
            dashboard.remove_narrator(dialog)
            dialog.setParent(None)
            dashboard.close()
            dashboard.deleteLater()
            self.application.setStyleSheet(previous_style)
            self.application.setPalette(previous_palette)

    def test_single_recording_shows_scrollable_details_directly(self):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        panel = dialog.voice_panel
        panel.candidate_text.body.setText("A long reference transcript. " * 200)
        panel.current_text.body.setText(
            "The saved reference has a longer transcript. " * 8
        )
        dialog.show()
        for width, height in ((900, 650), (1100, 800), (900, 650)):
            dialog.resize(width, height)
            self.application.processEvents()
            self.assertFalse(panel.reference_table.isVisible())
            self.assertFalse(panel.reference_search.isVisible())
            self.assertTrue(panel.preview_text.isVisible())
            self.assertEqual(dialog.content_scroll.horizontalScrollBar().maximum(), 0)
            for label in (panel.candidate_text.body, panel.current_text.body):
                self.assertGreaterEqual(
                    label.height(), label.heightForWidth(label.width())
                )
            for current, candidate in (
                (panel.current_original, panel.a_original),
                (panel.current_play, panel.a_play),
                (panel.current_text.body, panel.candidate_text.body),
            ):
                self.assertEqual(
                    current.mapTo(dialog, QPoint()).y(),
                    candidate.mapTo(dialog, QPoint()).y(),
                )
            self.assertLess(
                panel.a_play.mapTo(dialog, QPoint()).y() + panel.a_play.height(),
                panel.candidate_text.body.mapTo(dialog, QPoint()).y(),
            )
            for button in (dialog.cancel_button, panel.a_use):
                self.assertTrue(dialog.rect().contains(button.geometry()))
        self.assertGreater(dialog.content_scroll.verticalScrollBar().maximum(), 0)
        for position in (0, dialog.content_scroll.verticalScrollBar().maximum()):
            dialog.content_scroll.verticalScrollBar().setValue(position)
            self.application.processEvents()
            for button in (
                panel.current_original,
                panel.current_play,
                panel.a_original,
                panel.a_play,
            ):
                self.assertEqual(button.visibleRegion(), QRegion(button.rect()))

    def test_role_portrait_and_line_scope_follow_the_recipient(self):
        plan, group, manifest = ambiguous_fixture(self.root / "portraits")
        self.importer.open_game_voice_references.return_value = manifest
        path = self.root / "portrait.png"
        image = QPixmap(32, 32)
        image.fill(QColor("#ff00ff"))
        self.assertTrue(image.save(str(path)))
        group = replace(
            group,
            routing_role=group.character,
            line_ids=("a", "b"),
            portrait_image=str(path),
            portrait_image_sha256=sha256_file(path),
        )
        other = replace(
            group,
            group_id="other",
            character="Other",
            routing_role="Other",
            portrait_image=None,
            portrait_image_sha256=None,
            route="narrator",
            line_ids=("c",),
        )
        dialog = self.editor()
        dialog.set_voice_context(
            replace(plan, groups=(group, other)), character=group.character
        )
        self.drain()

        def portrait_color():
            button = dialog.role_heading
            portrait = button.icon().pixmap(button.iconSize()).toImage()
            return portrait.pixelColor(portrait.rect().center()).name()

        self.assertEqual(portrait_color(), "#ff00ff")
        self.assertIn("future reading and preparation", dialog.save_scope.text())
        self.assertIn("2 lines in selected stories", dialog.save_scope.text())
        dialog.select_role("Other")
        self.drain()
        self.assertFalse(dialog.role.currentItem().icon().isNull())
        self.assertNotEqual(portrait_color(), "#ff00ff")
        self.assertIn("1 line in selected stories", dialog.save_scope.text())
        dialog.select_role("Narrator")
        self.drain()
        self.assertIn("Includes roles using the narrator", dialog.save_scope.text())

    def test_alias_opens_own_recordings_without_changing_automatic_voice(self):
        self.bind_narrator()
        document = json.loads(self.manifest.read_text())
        document["voices"].insert(
            0,
            {
                "character": "Player candidate Rhiannon aaaaaaaaaaaa",
                "speaker": "rhiannon-alternate",
                "aliases": [],
                "references": ["references/rhiannon-alternate.wav"],
            },
        )
        alternate = clean_wav_bytes(seconds=6.5, amplitude=0.2)
        (self.manifest.parent / "references" / "rhiannon-alternate.wav").write_bytes(
            alternate
        )
        self.manifest.write_text(json.dumps(document))
        dialog = self.editor()
        dialog.role_search.setText("adeRYN")
        self.assertEqual(dialog.selected_role, "Narrator")
        self.assertEqual(dialog.role_count.text(), "1")
        QTest.keyClick(dialog.role_search, Qt.Key.Key_Return)
        self.drain()
        self.assertEqual(dialog.selected_role, "Rhiannon")
        self.assertEqual(dialog._mode, "own")
        self.assertEqual(dialog._selected_donor, "character:rhiannon")
        dialog._populate_voice_menu()
        self.assertIn(
            "Own recordings", self.voice_item(dialog, dialog._own_donor).text()
        )
        self.assertEqual(dialog.voice_panel.current_selection[2], "character:rhiannon")
        self.assertTrue(dialog.can_change_context)
        self.assertFalse(dialog.voice_panel.a_use.isEnabled())
        self.player.play_bytes.assert_not_called()
        self.assertIsNone(self.library.binding("Rhiannon"))
        panel = dialog.voice_panel
        self.assertEqual(panel.reference_proxy.rowCount(), 1)
        panel.reference_table.setCurrentIndex(
            panel.reference_proxy.index(0, ReferenceColumn.NUMBER)
        )
        self.listen(dialog, original=True)
        self.assertEqual(self.player.play_bytes.call_args.args[0], alternate)
        self.assertIsNone(self.library.binding("Rhiannon"))
        self.save(dialog)
        self.assertEqual(
            self.library.binding("Rhiannon").source_sha256,
            sha256_file(self.manifest.parent / "references" / "rhiannon-alternate.wav"),
        )

    def test_own_recordings_shortcut_preserves_saved_voice_until_save(self):
        self.bind_narrator()
        self.library.select("Rhiannon", route="narrator", method="manual")
        before = self.library.bindings()
        dialog = self.editor()
        dialog.set_voice_context(character="Rhiannon")
        self.drain()
        self.assertEqual(dialog._mode, "narrator")
        dialog._populate_voice_menu()
        own = self.voice_item(dialog, dialog._own_donor)
        self.assertIn("Own recordings", own.text())
        dialog._pick_voice(own)
        self.drain()
        dialog._populate_voice_menu()
        self.assertIn(
            "Own recordings", self.voice_item(dialog, dialog._own_donor).text()
        )
        self.assertEqual(dialog._selected_donor, "character:rhiannon")
        self.assertFalse(dialog.voice_menu.isVisible())
        self.listen(dialog, original=True)
        dialog.reject()
        self.drain()
        self.assertEqual(self.library.bindings(), before)

    def test_current_voice_uses_live_reference_only_for_the_open_game_role(self):
        source = self.manifest.parent / "references" / "rhiannon.wav"
        voice = CharacterVoice("X", "x", reference=source)
        settings = self.settings.with_live_model("pocket-tts").updated(
            voice_manifest=None
        )
        entries = (
            CharacterEntry("X", (), 0, "", game_voice=True),
            CharacterEntry("Regulus", (), 0, "", game_voice=True),
            CharacterEntry("Intern", (), 0, "Uses narrator", VoiceMode.NO_VOICE),
        )
        with (
            pocket_model_readiness(True),
            patch(
                "vntts.game_narrator_ui.find_default_voice_manifest", return_value=None
            ),
            patch("vntts.game_narrator_ui.find_game_decoder", return_value=self.root),
            patch(
                "vntts.game_narrator_ui.LiveGameVoiceReferences.resolve",
                return_value=voice,
            ) as resolve,
        ):
            dialog = self.editor(settings=settings, defer_voice_context=True)
            dialog.set_voice_context(character="X", characters=entries)
            self.drain()
            panel = dialog.voice_panel
            self.assertEqual(panel.current_voice_label.text(), "X")
            self.assertEqual(
                panel._current_voice[2].reference_sha256s, (sha256_file(source),)
            )
            self.assertTrue(panel.current_recording.text().startswith("Automatic"))
            self.assertEqual(dialog.role.count(), 4)
            dialog.select_role("Intern")
            self.drain()
            resolve.assert_called_once_with("X", cancellation=dialog.cancellation)
            self.assertEqual(self.library.bindings(), ())

    def test_game_only_role_opens_own_recordings_and_saves_a_manual_choice(self):
        role = "Rhiannon"
        source_id = "character:rhiannon"
        session = SimpleNamespace(
            identity="d" * 64,
            references=(
                SimpleNamespace(
                    source_id=source_id,
                    character=role,
                    source_bank="story.bnk",
                    line_ids=("line:1",),
                    transcript="A line from the game.",
                    collection_title="Story dialogue",
                    duration_seconds=6.0,
                ),
            ),
        )
        self.importer.narrator_characters.return_value = (role,)
        self.importer.open_game_voice_references.return_value = session
        self.importer.prepare_game_voice_reference.return_value = self.manifest
        with patch(
            "vntts.game_narrator_ui.find_default_voice_manifest", return_value=None
        ):
            dialog = self.editor(
                settings=self.settings.updated(voice_manifest=None),
                defer_voice_context=True,
            )
            dialog.set_voice_context(character=role)
            self.drain()

        self.importer.narrator_characters.assert_called_once_with(
            dialog.cancellation, None, cached_only=True
        )
        self.importer.open_game_voice_references.assert_called_once()
        self.assertEqual(
            self.importer.open_game_voice_references.call_args.args[0], role
        )
        self.importer.prepare_game_voice_reference.assert_not_called()
        self.assertEqual(dialog._mode, "own")
        self.assertEqual(dialog.voice_panel.current_selection[2], source_id)
        self.assertIsNone(dialog.settings_value.voice_manifest)
        self.assertIsNone(self.library.binding(role))

        self.save(dialog)
        binding = self.library.binding(role)
        self.assertEqual(binding.provenance["method"], "manual")
        self.assertEqual(
            binding.source_sha256,
            sha256_file(self.manifest.parent / "references" / "rhiannon.wav"),
        )

    def test_role_without_recordings_can_choose_donor_or_narrator(self):
        self.importer.narrator_characters.return_value = ("Everecho",)
        dialog = self.editor(defer_voice_context=True)
        dialog.set_voice_context(roles=("Shopkeeper", "Tailor"), character="Shopkeeper")
        self.drain()

        self.assertEqual(dialog.voice_panel.current_selection[2], "automatic")
        self.assertFalse(dialog.voice_panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), ())
        dialog.select_role("Tailor")
        self.drain()
        dialog._populate_voice_menu()
        self.assertIn("Everecho", self.voice_item(dialog, "character:everecho").text())
        self.importer.narrator_characters.assert_called_once_with(
            dialog.cancellation, None, cached_only=True
        )
        self.importer.open_game_voice_references.assert_not_called()

        self.select(dialog, "narrator", role="Tailor")
        self.assertIsNone(self.library.binding("Tailor"))
        self.save(dialog)
        self.assertEqual(self.library.binding("Tailor").route, "narrator")

    def test_character_search_preserves_saved_role_and_discloses_sources(self):
        dialog = self.editor()
        dialog.set_voice_context(roles=("Sonetto", "Regulus"), character="Sonetto")
        self.drain()
        before = self.library.bindings()
        dialog.role_search.setText("unlisted")
        self.assertFalse(dialog.no_roles.isHidden())
        self.assertEqual(dialog.role_count.text(), "0")
        dialog.role_search.setText("reg")
        self.assertTrue(dialog.no_roles.isHidden())
        self.assertEqual(dialog.role_count.text(), "1")
        self.assertEqual(dialog.selected_role, "Sonetto")
        self.assertIn("Sonetto", dialog.save_scope.text())
        self.assertEqual(
            dialog.voice_panel.a_use.accessibleName(), "Save voice for Sonetto"
        )
        self.assertIn(
            dialog.voice_panel.preview_progress.text(), dialog.role_heading.toolTip()
        )
        visible = [
            dialog.role.item(i).text()
            for i in range(dialog.role.count())
            if not dialog.role.item(i).isHidden()
        ]
        self.assertEqual(visible, ["Regulus"])
        self.assertEqual(self.library.bindings(), before)
        self.assertFalse(dialog.voice_menu.isVisible())
        dialog._open_voice_menu()
        self.assertFalse(dialog.voice_heading.isHidden())
        dialog.select_role("Narrator")
        self.drain()
        self.assertEqual(dialog.role_search.text(), "")
        self.assertIn("Narrator", dialog.save_scope.text())
        self.assertNotIn("Sonetto", dialog.save_scope.text())
        self.assertEqual(
            dialog.voice_panel.a_use.accessibleName(), "Save voice for Narrator"
        )
        self.assertTrue(dialog.use_narrator.isHidden())
        self.assertFalse(dialog.voice_heading.isHidden())

    def test_story_narrator_is_a_role_but_not_a_game_voice_donor(self):
        plan, group, manifest = ambiguous_fixture(self.root / "narrator-donor")
        narrator = replace(
            group, group_id="narrator", character="Narrator", routing_role="Narrator"
        )
        self.importer.open_game_voice_references.return_value = manifest
        self.importer.narrator_characters.return_value = (
            "Everecho",
            "Narrator",
            "???",
            "...",
        )
        dialog = self.editor(wait_for_initial_role=False)
        self.importer.reset_mock()
        dialog.set_voice_context(replace(plan, groups=(group, narrator)), "Narrator")
        self.drain()

        self.importer.narrator_characters.assert_called_once()
        self.assertEqual(dialog.selected_role, "Narrator")
        self.assertEqual(dialog._mode, "donor")
        self.assertFalse(hasattr(dialog, "source"))
        self.assertFalse(hasattr(dialog, "catalog_choice"))
        self.assertNotIn("Narrator", dialog._donor_choices.values())
        self.assertNotIn("???", dialog._donor_choices.values())
        self.assertNotIn("...", dialog._donor_choices.values())
        self.assertIn(group.character, dialog._donor_choices.values())
        self.assertIn("Everecho", dialog._donor_choices.values())
        self.assertIsNone(dialog._selected_donor)
        self.importer.open_game_voice_references.assert_not_called()

        dialog.show()
        self.application.processEvents()
        with patch(
            "vntts.game_narrator_ui.game_character_preview_plan", return_value=plan
        ):
            dialog._open_voice_menu()
            QTest.keyClicks(dialog.voice_search, "ever")
            self.application.processEvents()
            self.assertIsNone(dialog._selected_donor)
            self.assertFalse(self.voice_item(dialog, "character:everecho").isHidden())
            self.importer.open_game_voice_references.assert_not_called()
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Return)
            self.drain()

        self.importer.open_game_voice_references.assert_called_once()
        self.assertEqual(
            self.importer.open_game_voice_references.call_args.args[0], "Everecho"
        )
        self.assertFalse(dialog.voice_panel.isHidden())

    def test_named_story_role_loads_more_game_donors_when_source_is_opened(self):
        plan, group, manifest = ambiguous_fixture(self.root / "named-donors")
        self.importer.open_game_voice_references.return_value = manifest
        self.importer.narrator_characters.return_value = ("Everecho", "Narrator", "???")
        dialog = self.editor(wait_for_initial_role=False)
        self.importer.reset_mock()
        dialog.set_voice_context(plan, group.character)
        self.drain()

        self.importer.narrator_characters.assert_not_called()
        self.assertEqual(dialog._selected_character, group.character)
        self.assertFalse(dialog.voice_panel.isHidden())
        self.importer.open_game_voice_references.assert_not_called()

        dialog._open_voice_menu()
        self.drain()
        self.importer.narrator_characters.assert_called_once()
        self.assertEqual(dialog._selected_character, group.character)
        self.assertIn("Everecho", dialog._donor_choices.values())
        self.assertNotIn("Narrator", dialog._donor_choices.values())
        self.assertNotIn("???", dialog._donor_choices.values())
        self.assertFalse(dialog.voice_panel.isHidden())
        self.importer.open_game_voice_references.assert_not_called()

        with patch(
            "vntts.game_narrator_ui.game_character_preview_plan", return_value=plan
        ):
            dialog._choose("donor", "character:everecho")
            self.drain()
        self.importer.open_game_voice_references.assert_called_once()
        self.assertEqual(
            self.importer.open_game_voice_references.call_args.args[0], "Everecho"
        )

    def test_narrator_only_story_ignores_virtual_donors_returned_by_discovery(self):
        plan, group, _manifest = ambiguous_fixture(self.root / "narrator-only-donors")
        narrator = replace(group, character="Narrator", routing_role="Narrator")
        dialog = self.editor(wait_for_initial_role=False)
        self.importer.reset_mock()
        self.importer.narrator_characters.return_value = ("Narrator", "???")

        dialog.set_voice_context(replace(plan, groups=(narrator,)), "Narrator")
        self.drain()

        self.importer.narrator_characters.assert_called_once()
        self.assertNotIn("Narrator", dialog._donor_choices.values())
        self.assertNotIn("???", dialog._donor_choices.values())
        self.assertIn("Rhiannon", dialog._donor_choices.values())
        self.assertIsNone(dialog._selected_donor)
        self.importer.open_game_voice_references.assert_not_called()

    def test_voice_picker_identifies_recording_ownership(
        self,
    ):
        plan, group, _manifest = ambiguous_fixture(self.root / "donor-label")
        group = replace(
            group,
            candidate_inventory=(
                group.candidates[0],
                replace(
                    group.candidates[0],
                    source_id="character:centurion",
                    source_character="Centurion",
                ),
            ),
        )
        plan = replace(plan, groups=(group,))
        dialog = self.editor()
        dialog.set_voice_context(plan, character=group.character)
        self.drain()
        panel = dialog.voice_panel
        self.assertEqual(dialog._selected_character, "Rhiannon")
        self.assertEqual(panel.candidate_voice_label.text(), "Rhiannon")
        self.assertIn("Rhiannon", dialog.voice_heading.toolTip())
        self.assertIn("Centurion", dialog.voice_heading.toolTip())
        self.assertFalse(dialog.voice_heading.isHidden())
        for index in range(panel.reference_model.rowCount()):
            panel.reference_table.setCurrentIndex(
                panel.reference_proxy.mapFromSource(
                    panel.reference_model.index(index, 0)
                )
            )
            self.drain()
            self.assertFalse(panel.candidate_voice_label.isHidden())
        self.select(dialog, "donor", role="Rhiannon", source="character:centurion")
        self.assertEqual(panel.candidate_voice_label.text(), "Centurion")
        self.assertFalse(panel.candidate_voice_label.isHidden())
        self.assertIn("Recordings: Centurion", dialog.voice_heading.toolTip())
        self.assertFalse(dialog.voice_heading.isHidden())
        dialog._open_voice_menu()
        self.assertFalse(dialog.voice_heading.isHidden())
        self.assertFalse(dialog.voice_heading.isHidden())
        self.assertEqual(dialog._selected_character, "Centurion")
        dialog._open_voice_menu()
        self.assertFalse(dialog.voice_heading.isHidden())
        self.select(dialog, "automatic", role="Rhiannon")
        self.assertEqual(dialog.voice_heading.text(), "Automatic")
        self.assertFalse(panel.candidate_voice_label.isHidden())

    def test_narrator_fallback_identifies_the_actual_saved_donor(self):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "narrator", role="Shopkeeper")
        self.assertEqual(dialog.voice_heading.text(), "Narrator")
        self.assertIn("Recordings: Rhiannon", dialog.voice_heading.toolTip())
        self.assertFalse(dialog.voice_heading.isHidden())
        self.assertFalse(dialog.voice_menu.isVisible())
        self.assertFalse(dialog.voice_heading.isHidden())
        self.assertEqual(self.library.binding("Shopkeeper"), None)

    def test_role_change_discards_pending_narrator_reference(self):
        self.bind_narrator()
        self.library.select("Bob", route="narrator")
        bind_voice_library_selection(
            self.settings,
            self.manifest,
            "character:centurion",
            "Centurion",
            root=self.library.root,
            target_character="Centurion",
        )
        before = self.library.bindings()
        for fails in (False, True):
            with self.subTest(fails=fails):
                dialog = self.editor()
                with patch.object(
                    dialog,
                    "_narrator_plan",
                    wraps=dialog._narrator_plan,
                    side_effect=ValueError("Old narrator is unavailable")
                    if fails
                    else None,
                ):
                    dialog.select_role("Bob")
                    self.assertTrue(dialog.runner.active)
                    dialog.select_role("Centurion")
                    self.drain()
                self.assertEqual(dialog._mode, "donor")
                self.assertEqual(
                    dialog.voice_panel.current_selection[2], "character:centurion"
                )
                self.assertFalse(dialog.voice_panel.a_use.isEnabled())
                self.assertTrue(dialog.status.isHidden())
                self.assertEqual(self.library.bindings(), before)

    def test_pending_saved_reference_reloads_for_the_latest_role(self):
        for role, filename in (
            ("Old role", "rhiannon.wav"),
            ("New role", "centurion.wav"),
        ):
            self.library.discover(
                role,
                self.manifest.parent / "references" / filename,
                bind_if_missing=True,
            )
        before = self.library.bindings()
        dialog = self.editor()
        dialog.select_role("Old role")
        self.assertTrue(dialog.runner.active)
        dialog.select_role("New role")
        self.drain()
        self.assertEqual(dialog._mode, "saved")
        group = dialog.voice_panel.current_selection[1]
        self.assertEqual(group.character, "New role")
        self.assertEqual(
            group.candidates[0].reference_sha256s,
            self.library.binding("New role").source_sha256s,
        )
        self.assertFalse(dialog.voice_panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), before)

    def recording_draft_editor(self, *, extra=0):
        document = json.loads(self.manifest.read_text())
        original = document["voices"][0]
        original["vntts.source_character"] = "Rhiannon"
        alternate = dict(original)
        alternate.update(
            character="Rhiannon alternate",
            speaker="rhiannon-alternate",
            aliases=[],
            references=["references/rhiannon-alternate.wav"],
        )
        alternate["vntts.reference_transcript"] = "The last train leaves at dawn."
        document["voices"].append(alternate)
        for i in range(extra):
            name = f"take-{i}"
            path = f"references/{name}.wav"
            take = dict(
                alternate, character=f"Rhiannon {name}", speaker=name, references=[path]
            )
            take["vntts.reference_transcript"] = f"Another line {i}."
            document["voices"].append(take)
            (self.manifest.parent / path).write_bytes(
                clean_wav_bytes(seconds=7, amplitude=0.25 + i / 100)
            )
        self.manifest.write_text(json.dumps(document))
        (self.manifest.parent / "references" / "rhiannon-alternate.wav").write_bytes(
            clean_wav_bytes(seconds=6.5, amplitude=0.2)
        )
        self.bind_narrator()
        bind_voice_library_selection(
            self.settings,
            self.manifest,
            "character:rhiannon",
            "Rhiannon",
            root=self.library.root,
            target_character="Kakania",
        )
        dialog = self.editor()
        self.select(dialog, "donor", role="Kakania", source="character:rhiannon")
        panel = dialog.voice_panel
        panel.reference_proxy.sort(1, Qt.SortOrder.DescendingOrder)
        panel.reference_table.setCurrentIndex(
            panel.reference_proxy.mapFromSource(
                panel.reference_model.index(1, ReferenceColumn.NUMBER)
            )
        )
        self.assertTrue(panel.candidate_recording.text().startswith("Ref 2"))
        return dialog

    def test_saved_recording_stays_above_scrolled_sorted_and_filtered_choices(self):
        dialog = self.recording_draft_editor(extra=4)
        panel = dialog.voice_panel
        table = panel.reference_table
        pin = panel.pinned_recording
        dialog.show()
        table.setFixedHeight(2 * table.rowHeight(0) + 2 * table.frameWidth())
        self.application.processEvents()
        selected = panel.selected_recording
        position = pin.mapTo(dialog, QPoint())
        self.assertTrue(pin.isVisible())
        self.assertLess(pin.geometry().bottom(), table.y())
        self.assertEqual(panel.reference_proxy.rowCount(), 5)
        self.assertFalse(
            panel.reference_proxy.mapFromSource(
                panel.reference_model.index(0, ReferenceColumn.NUMBER)
            ).isValid()
        )
        scroll = table.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        scroll.setValue(scroll.maximum())
        panel.reference_proxy.sort(ReferenceColumn.LENGTH, Qt.SortOrder.AscendingOrder)
        self.application.processEvents()
        self.assertEqual(pin.mapTo(dialog, QPoint()), position)
        panel.reference_search.setText("unlisted")
        self.application.processEvents()
        self.assertTrue(panel.no_recordings.isVisible())
        self.assertTrue(panel.pinned_original.isVisible())
        self.assertTrue(panel.pinned_preview.isVisible())
        self.assertEqual(pin.mapTo(dialog, QPoint()), position)
        self.assertEqual(panel.selected_recording, selected)
        self.assertTrue(panel.a_use.isEnabled())
        panel.select_current.click()
        self.assertTrue(pin.property("selected"))
        self.assertEqual(panel.selected_recording_number, 1)
        self.assertEqual(panel.reference_search.text(), "unlisted")
        self.assertFalse(panel.a_use.isEnabled())

    def test_row_and_pinned_previews_compare_the_same_phrase_without_changing_draft(
        self,
    ):
        from vntts.audio.ui.player import QtPcmPlayer

        dialog = self.recording_draft_editor(extra=1)
        panel = dialog.voice_panel
        table = panel.reference_table
        dialog.show()
        self.application.processEvents()
        before = self.library.bindings()
        phrase = "A shared comparison phrase."
        panel.preview_text.setPlainText(phrase)
        play = panel.reference_proxy.index(0, ReferenceColumn.PLAY)
        preview = panel.reference_proxy.index(0, ReferenceColumn.PREVIEW)
        self.assertEqual(
            table.visualRect(play).right() + 1, table.visualRect(preview).left()
        )
        self.assertEqual(
            panel.pinned_original.geometry().right() + 1, panel.pinned_preview.x()
        )
        with patch.object(
            self.service, "generate", wraps=self.service.generate
        ) as generate:
            button = table.visualRect(preview).center()
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=button)
            self.drain()
            self.assertEqual(panel.selected_recording_number, 3)
            selected = panel.selected_recording
            panel._playback_state_changed(QtPcmPlayer.PlaybackState.PlayingState)
            self.assertEqual(
                preview.data(Qt.ItemDataRole.AccessibleTextRole),
                "Stop preview for recording 3",
            )
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=button)
            self.assertTrue(
                preview.data(Qt.ItemDataRole.AccessibleTextRole).startswith("Preview")
            )
            panel.pinned_preview.click()
            self.drain()
            panel._playback_state_changed(QtPcmPlayer.PlaybackState.PlayingState)
            self.assertEqual(
                panel.pinned_preview.accessibleName(), "Stop current voice preview"
            )
            panel.pinned_preview.click()
        draft, saved = generate.call_args_list
        self.assertEqual(draft.args[2], selected[0])
        self.assertNotEqual(
            draft.args[1].candidates_by_source[draft.args[2]].reference_sha256s,
            saved.args[1].candidates_by_source[saved.args[2]].reference_sha256s,
        )
        self.assertEqual(
            [request.text for request in self.backend.requests], [phrase, phrase]
        )
        self.assertEqual(panel.selected_recording, selected)
        self.assertTrue(panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), before)

    def test_preview_requires_a_phrase_and_shift_enter_uses_the_selected_voice(self):
        dialog = self.recording_draft_editor()
        panel = dialog.voice_panel
        dialog.show()
        self.application.processEvents()
        table = panel.reference_table
        preview = panel.reference_proxy.index(0, ReferenceColumn.PREVIEW)
        original = panel.reference_proxy.index(0, ReferenceColumn.PLAY)
        panel.preview_text.clear()
        self.assertFalse(panel.pinned_preview.isEnabled())
        self.assertFalse(preview.flags() & Qt.ItemFlag.ItemIsEnabled)
        self.assertTrue(panel.pinned_original.isEnabled())
        self.assertTrue(original.flags() & Qt.ItemFlag.ItemIsEnabled)
        phrase = "A new line for the preview."
        panel.preview_text.setPlainText(phrase)
        self.assertTrue(panel.pinned_preview.isEnabled())
        self.assertTrue(preview.flags() & Qt.ItemFlag.ItemIsEnabled)
        QTest.keyClick(table, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        self.drain()
        self.assertEqual(self.backend.requests[-1].text, phrase)

    def test_selected_recording_stays_inside_rounded_frame_when_scrolling(self):
        from vntts.theme import apply_north_theme

        dialog = self.recording_draft_editor(extra=1)
        table = dialog.voice_panel.reference_table
        app = self.application
        previous_style = app.styleSheet()
        previous_palette = app.palette()
        try:
            dialog.show()
            for scheme in (Qt.ColorScheme.Dark, Qt.ColorScheme.Light):
                apply_north_theme(app, scheme)
                app.processEvents()
                table.setFixedHeight(table.rowHeight(0) + 2 * table.frameWidth())
                app.processEvents()
                for row in (0, 1):
                    with self.subTest(scheme=scheme, row=row):
                        table.setCurrentIndex(
                            table.model().index(row, ReferenceColumn.NUMBER)
                        )
                        table.scrollTo(
                            table.currentIndex(), table.ScrollHint.PositionAtTop
                        )
                        app.processEvents()
                        view = table.viewport()
                        self.assertGreater(view.x(), 1)
                        self.assertGreater(view.y(), 1)
                        image = view.grab().toImage()
                        # A fractional scale can leave the outermost device pixel
                        # only partly covered by the viewport.
                        for x in (1, image.width() - 2):
                            self.assertEqual(
                                image.pixelColor(x, image.height() // 2),
                                view.palette().highlight().color(),
                            )
                            for y in (0, image.height() - 1):
                                self.assertEqual(
                                    image.pixelColor(x, y),
                                    view.palette().base().color(),
                                )
        finally:
            dialog.hide()
            app.setStyleSheet(previous_style)
            app.setPalette(previous_palette)

    def test_voice_menu_reserves_space_for_actions_when_discovery_finishes(self):
        dialog = self.recording_draft_editor()
        dialog.show()
        self.application.processEvents()
        self.open_voice_menu(dialog)
        self.assertTrue(dialog.find_game_voices.isVisible())
        bounds = dialog.voice_menu.geometry()
        for text in ("", "cent", "missing-voice", ""):
            dialog.voice_search.setText(text)
            self.application.processEvents()
            results = dialog.voice_results.currentWidget()
            self.assertLess(
                results.mapToGlobal(results.rect().bottomLeft()).y(),
                dialog.use_narrator.mapToGlobal(
                    dialog.use_narrator.rect().topLeft()
                ).y(),
            )
            self.assertEqual(dialog.voice_menu.geometry(), bounds)
        dialog.voice_menu.close()

    def test_portrait_loading_preserves_voice_menu_and_recording_draft(self):
        from vntts.role_portrait import role_portraits

        dialog = self.recording_draft_editor()
        dialog.show()
        self.application.processEvents()
        self.open_voice_menu(dialog)
        dialog.voice_search.setText("cent")
        dialog.voice_choices.setFocus()
        before = (
            dialog.selected_role,
            dialog._voice_source_choice(),
            dialog.voice_panel.selected_recording,
            dialog.voice_panel.preview_text.toPlainText(),
            self.library.bindings(),
            dialog.voice_search.text(),
            dialog.voice_choices.currentRow(),
            dialog.voice_choices.verticalScrollBar().value(),
        )
        selected = dialog.voice_panel.current_selection
        with patch.object(dialog, "_source_changed") as changed:
            role_portraits().changed.emit()
        changed.assert_not_called()
        self.assertEqual(
            (
                dialog.selected_role,
                dialog._voice_source_choice(),
                dialog.voice_panel.selected_recording,
                dialog.voice_panel.preview_text.toPlainText(),
                self.library.bindings(),
                dialog.voice_search.text(),
                dialog.voice_choices.currentRow(),
                dialog.voice_choices.verticalScrollBar().value(),
            ),
            before,
        )
        self.assertEqual(dialog.voice_panel.current_selection, selected)
        self.assertTrue(dialog.voice_choices.hasFocus())
        QTest.keyClick(dialog.voice_choices, Qt.Key.Key_Escape)
        self.assertFalse(dialog.voice_menu.isVisible())
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.voice_search.text(), "")

    def test_role_picker_keeps_the_editor_and_draft_until_activation(self):
        dialog = self.recording_draft_editor()
        dialog.show()
        self.application.processEvents()
        panel = dialog.voice_panel
        original_role = dialog.selected_role
        selected = panel.selected_recording
        panel.preview_text.setPlainText("Same phrase for comparison.")
        self.assertFalse(dialog.role.isVisible())
        self.assertIs(dialog.role_heading.menu(), dialog.role_menu)
        self.assertFalse(dialog.role_heading.icon().isNull())
        self.assertGreater(dialog.role_heading.x(), 0)
        self.assertEqual(
            dialog.editor_body.width(),
            dialog.contentsRect().width(),
        )
        position = dialog.role_heading.mapToGlobal(
            dialog.role_heading.rect().bottomLeft()
        )
        dialog.role_menu.popup(position)
        self.application.processEvents()
        self.assertTrue(dialog.role_search.isVisible())
        menu_size = dialog.role_menu.size()
        viewport = dialog.role.viewport().rect()
        self.assertTrue(
            viewport.contains(dialog.role.visualItemRect(dialog.role.currentItem()))
        )
        self.assertEqual(viewport.height() % dialog.role.sizeHintForRow(0), 0)
        dialog.role_search.setText("no such character")
        self.application.processEvents()
        self.assertTrue(dialog.no_roles.isVisible())
        self.assertEqual(dialog.role_menu.size(), menu_size)
        dialog.role_search.setText("cent")
        QTest.keyClick(dialog.role_search, Qt.Key.Key_Down)
        self.assertEqual(dialog.role.currentItem().text(), "Centurion")
        self.assertEqual(dialog.selected_role, original_role)
        QTest.keyClick(dialog.role, Qt.Key.Key_Escape)
        self.application.processEvents()
        self.assertFalse(dialog.role_menu.isVisible())
        self.assertEqual(dialog.selected_role, original_role)
        self.assertEqual(panel.selected_recording, selected)
        dialog.role_menu.popup(position)
        self.application.processEvents()
        self.assertEqual(dialog.role_search.text(), "")
        self.assertEqual(dialog.role.currentItem().text(), original_role)
        self.assertEqual(dialog.role_menu.size(), menu_size)
        dialog.role_search.setText("cent")
        QTest.keyClick(dialog.role_search, Qt.Key.Key_Return)
        self.drain()
        self.assertFalse(dialog.role_menu.isVisible())
        self.assertEqual(dialog.selected_role, "Centurion")
        dialog.select_role(original_role)
        self.drain()
        self.assertEqual(panel.selected_recording, selected)
        self.assertEqual(
            panel.preview_text.toPlainText(), "Same phrase for comparison."
        )

    def test_playback_keeps_recordings_and_actions_in_place_through_progress(self):
        from vntts.audio.ui.player import QtPcmPlayer
        from vntts.dashboard_ui import ControlDashboard

        dialog = self.recording_draft_editor()
        panel = dialog.voice_panel
        with patch(
            "vntts.voice_roles.application_voice_library", return_value=self.library
        ):
            dashboard = ControlDashboard(self.settings, window_provider=lambda: ())
        dashboard.embed_narrator(dialog)
        dashboard.resize(620, 500)
        dashboard.show()

        def geometry():
            self.application.processEvents()
            table = panel.reference_table
            return (
                dashboard.size(),
                table.verticalScrollBar().value(),
                table.visualRect(table.currentIndex()),
                [
                    (w.mapTo(dashboard, QPoint()), w.size())
                    for w in (
                        panel.pinned_original,
                        panel.pinned_preview,
                        panel.pinned_recording,
                        table,
                        panel.preview_text,
                        panel.a_use,
                        dialog.cancel_button,
                    )
                ],
            )

        try:
            self.application.processEvents()
            self.assertEqual(dialog.editor_body.width(), dashboard.voices_stack.width())
            self.assertTrue(panel.pinned_original.isVisible())
            self.assertFalse(dialog.listening_comparison.isVisible())
            for width in (620, 860):
                dashboard.resize(width, 500)
                self.application.processEvents()
                compact = geometry()
                self.open_voice_menu(dialog)
                self.assertEqual(geometry(), compact)
                self.assertTrue(dialog.voice_search.hasFocus())
                self.assertEqual(dialog.role_heading.y(), dialog.voice_heading.y())
                self.assertGreater(
                    dialog.voice_heading.x(), dialog.role_heading.geometry().right()
                )
                dialog.voice_menu.close()
                self.assertEqual(geometry(), compact)
            dashboard.resize(620, 500)
            self.application.processEvents()
            hint = panel.preview_progress.text()
            for button in (
                panel.a_original,
                panel.pinned_original,
                panel.a_play,
                panel.pinned_preview,
            ):
                with self.subTest(button=button.accessibleName()):
                    initial = geometry()
                    button.click()
                    self.assertEqual(geometry(), initial)
                    progress = "Preparing the original recording for playback. " * 7
                    dialog.playbackProgress.emit(progress)
                    self.assertEqual(geometry(), initial)
                    self.assertEqual(panel.preview_progress.toolTip(), progress)
                    preview = button in (panel.a_play, panel.pinned_preview)
                    if preview:
                        panel.preview_runner.progressChanged.emit("Loading model")
                    dialog.playbackProgress.emit("")
                    self.assertEqual(geometry(), initial)
                    self.assertEqual(
                        panel.preview_progress.text(),
                        "Loading model" if preview else hint,
                    )
                    self.drain()
                    panel._playback_state_changed(
                        QtPcmPlayer.PlaybackState.PlayingState
                    )
                    self.assertEqual(geometry(), initial)
                    self.assertEqual(panel.preview_progress.text(), hint)
                    panel.stop_playback()
                    self.assertEqual(geometry(), initial)
        finally:
            dashboard.hide()
            dashboard.remove_narrator(dialog)
            dialog.setParent(None)
            dashboard.close()
            dashboard.deleteLater()

    def test_transcript_follows_keyboard_selection_without_replacing_recordings(self):
        dialog = self.recording_draft_editor(extra=1)
        panel = dialog.voice_panel
        dialog.show()
        self.application.processEvents()
        table = panel.reference_table
        toggle = dialog.recording_details_button
        self.assertEqual(toggle.text(), "Transcription")
        before = table.height()
        QTest.keyClick(toggle, Qt.Key.Key_Space)
        self.application.processEvents()
        self.assertTrue(toggle.isChecked())
        self.assertEqual(table.height(), before)
        self.assertTrue(table.isVisible())
        self.assertTrue(panel.reference_search.isVisible())
        self.assertEqual(dialog.candidate_reference_details.title(), "Recording 2")
        self.assertEqual(
            panel.candidate_text.body.text(), "The last train leaves at dawn."
        )
        table.setFocus()
        QTest.keyClick(table, Qt.Key.Key_Up)
        self.application.processEvents()
        self.assertEqual(dialog.candidate_reference_details.title(), "Recording 3")
        self.assertNotIn("last train", panel.candidate_text.body.text())
        self.assertEqual(dialog.content_scroll.horizontalScrollBar().maximum(), 0)
        self.assertTrue(table.isVisible())
        self.assertFalse(dialog.listening_comparison.isVisible())
        self.assertTrue(panel.pinned_original.isVisible())
        self.assertTrue(panel.pinned_preview.isVisible())
        self.assertTrue(panel.a_use.isVisible())

    def test_row_play_after_sort_and_transcript_round_trip_preserves_selection(self):
        dialog = self.recording_draft_editor(extra=1)
        panel = dialog.voice_panel
        dialog.show()
        self.application.processEvents()
        before = self.library.bindings()
        table = panel.reference_table
        self.assertTrue(table.isVisible())
        self.assertFalse(dialog.content_scroll.isVisible())
        self.assertTrue(table.horizontalHeader().isHidden())
        self.assertTrue(panel.preview_text.isVisible())
        table.setCurrentIndex(panel.reference_proxy.index(1, ReferenceColumn.NUMBER))
        table.setFixedHeight(table.rowHeight(0) + 2 * table.frameWidth())
        self.application.processEvents()
        self.assertTrue(
            table.viewport().rect().contains(table.visualRect(table.currentIndex()))
        )
        table.setCurrentIndex(panel.reference_proxy.index(0, ReferenceColumn.NUMBER))
        next(
            action
            for action in panel.sort_recordings.menu().actions()
            if action.text() == "Shortest first"
        ).trigger()
        play = panel.reference_proxy.index(0, ReferenceColumn.PLAY)
        table.scrollTo(play)
        self.assertEqual(
            play.data(Qt.ItemDataRole.AccessibleTextRole), "Play recording 2"
        )
        QTest.mouseClick(
            table.viewport(),
            Qt.MouseButton.LeftButton,
            pos=table.visualRect(play).center(),
        )
        self.drain()
        self.assertEqual(
            self.player.play_bytes.call_args.args[0],
            (
                self.manifest.parent / "references" / "rhiannon-alternate.wav"
            ).read_bytes(),
        )
        selected = panel.selected_recording
        panel.reference_search.setText("unlisted")
        self.assertTrue(panel.no_recordings.isVisible())
        dialog.recording_details_button.click()
        self.application.processEvents()
        self.assertTrue(panel.a_box.isVisible())
        self.assertTrue(panel.reference_search.isVisible())
        self.assertTrue(panel.no_recordings.isVisible())
        self.assertEqual(panel.selected_recording, selected)
        self.assertTrue(dialog.content_scroll.isVisible())
        self.assertTrue(panel.pinned_original.isVisible())
        self.assertTrue(panel.preview_text.isVisible())
        dialog.recording_details_button.click()
        self.assertEqual(panel.reference_search.text(), "unlisted")
        panel.reference_search.clear()
        self.assertEqual(panel.selected_recording, selected)
        self.assertTrue(table.currentIndex().isValid())
        self.assertTrue(panel.a_original.isEnabled())
        self.assertEqual(self.library.bindings(), before)

    def test_listen_from_filtered_recordings_respects_playback_gate_and_sort(self):
        dialog = self.recording_draft_editor()
        panel = dialog.voice_panel
        before = self.library.bindings()
        pending = []
        panel.before_playback = pending.append
        table = panel.reference_table
        selected = panel.selected_recording
        panel.pinned_original.click()
        self.assertEqual(panel.selected_recording, selected)
        self.player.play_bytes.assert_not_called()
        pending.pop()()
        self.drain()
        references = self.manifest.parent / "references"
        self.assertEqual(
            self.player.play_bytes.call_args.args[0],
            (references / "rhiannon.wav").read_bytes(),
        )

        panel.reference_search.setText("unlisted")
        QTest.keyClick(panel.reference_search, Qt.Key.Key_Return)
        QTest.keyClick(table, Qt.Key.Key_Return)
        self.assertFalse(pending)
        panel.reference_search.setText("last train")
        self.assertEqual(panel.reference_proxy.rowCount(), 1)
        QTest.keyClick(panel.reference_search, Qt.Key.Key_Return)
        self.assertTrue(panel.candidate_recording.text().startswith("Ref 2"))
        self.assertFalse(pending)
        QTest.keyClick(table, Qt.Key.Key_Return)
        pending.pop()()
        self.drain()
        self.assertEqual(
            self.player.play_bytes.call_args.args[0],
            (references / "rhiannon-alternate.wav").read_bytes(),
        )
        self.assertEqual(self.library.bindings(), before)

    def test_role_roundtrip_keeps_recording_draft_and_phrase_until_save(self):
        dialog = self.recording_draft_editor()
        panel = dialog.voice_panel
        before = self.library.bindings()
        recording = panel.selected_recording
        panel.preview_text.setPlainText("Keep this comparison phrase.")
        dialog.select_role("Narrator")
        self.drain()
        dialog.select_role("Kakania")
        self.drain()
        self.assertEqual(dialog._mode, "donor")
        self.assertEqual(dialog._selected_donor, "character:rhiannon")
        self.assertEqual(panel.selected_recording, recording)
        self.assertEqual(
            panel.preview_text.toPlainText(), "Keep this comparison phrase."
        )
        self.assertTrue(panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), before)
        self.listen(dialog, original=True)
        self.listen(dialog)
        self.assertEqual(panel.selected_recording, recording)
        panel.a_use.click()
        self.drain()
        self.assertEqual(self.library.binding("Kakania").source_sha256s, recording[1])

    def test_pending_role_and_source_changes_restore_only_the_latest_recording(self):
        dialog = self.recording_draft_editor()
        panel = dialog.voice_panel
        recording = panel.selected_recording
        before = self.library.bindings()
        dialog.select_role("Narrator")
        dialog._choose("donor", "character:centurion")
        dialog.select_role("Kakania")
        self.drain()
        self.assertEqual(panel.selected_recording, recording)
        self.select(dialog, "donor", role="Kakania", source="character:centurion")
        self.assertEqual(panel.current_selection[2], "character:centurion")
        dialog.select_role("Narrator")
        self.drain()
        dialog.select_role("Kakania")
        self.drain()
        self.assertEqual(dialog._selected_donor, "character:centurion")
        self.assertEqual(panel.current_selection[2], "character:centurion")
        self.assertEqual(self.library.bindings(), before)

    def test_new_story_context_discards_previous_recording_draft(self):
        dialog = self.recording_draft_editor()
        dialog.select_role("Narrator")
        self.drain()
        dialog.set_voice_context(character="Kakania", story_titles=("Another story",))
        self.drain()
        panel = dialog.voice_panel
        self.assertEqual(panel.current_selection[2], "character:rhiannon")
        self.assertTrue(panel.candidate_recording.text().startswith("Ref 1"))
        self.assertFalse(panel.a_use.isEnabled())

    def test_story_role_roundtrip_restores_game_recording_draft(self):
        dialog = self.recording_draft_editor()
        plan = imported_character_preview_plan(
            self.settings, self.manifest, "character:rhiannon", "Comparison phrase."
        )
        group = replace(plan.groups[0], character="Kakania", routing_role="Kakania")
        dialog.set_voice_context(
            replace(plan, groups=(group,)),
            character="Kakania",
            roles=("Narrator", "Kakania"),
        )
        self.drain()
        panel = dialog.voice_panel
        panel.reference_table.setCurrentIndex(panel.reference_proxy.index(0, 1))
        recording = panel.selected_recording
        self.assertTrue(panel.candidate_recording.text().startswith("Ref 2"))
        before = self.library.bindings()
        dialog.select_role("Narrator")
        self.drain()
        dialog.select_role("Kakania")
        self.drain()
        self.assertEqual(dialog._mode, "story")
        self.assertEqual(panel.selected_recording, recording)
        self.assertTrue(panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), before)

    def test_same_character_replacement_pins_the_original_and_keeps_saved_audio(
        self,
    ):
        old_text = "Good morning, traveller."
        new_text = "The storm has passed."
        original = (self.manifest.parent / "references" / "rhiannon.wav").read_bytes()
        self.settings = bind_voice_library_selection(
            self.settings,
            self.manifest,
            "character:rhiannon",
            "Rhiannon",
            reference_transcript=old_text,
        )
        (self.manifest.parent / "references" / "rhiannon.wav").write_bytes(
            clean_wav_bytes(amplitude=0.2)
        )
        document = json.loads(self.manifest.read_text())
        document["voices"][0]["vntts.reference_transcript"] = new_text
        self.manifest.write_text(json.dumps(document))
        before = self.library.bindings()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:rhiannon")
        dialog.show()
        self.application.processEvents()
        panel = dialog.voice_panel
        self.assertIn("Rhiannon", panel.current_voice_label.text())
        self.assertEqual(panel.candidate_voice_label.text(), "Rhiannon")
        self.assertEqual(panel.current_text.body.text(), old_text)
        self.assertEqual(
            panel.reference_model.item(0, ReferenceColumn.TEXT).text(), old_text
        )
        self.assertFalse(
            panel.reference_model.item(0, ReferenceColumn.STATUS).icon().isNull()
        )
        self.assertFalse(panel.a_use.isEnabled())
        self.assertEqual(panel.reference_model.rowCount(), 2)
        panel.reference_table.setCurrentIndex(
            panel.reference_proxy.index(0, ReferenceColumn.NUMBER)
        )
        self.assertTrue(panel.current_recording.text().startswith("Ref 1"))
        self.assertTrue(panel.candidate_recording.text().startswith("Ref 2"))
        self.assertTrue(panel.select_current.isVisible())
        self.assertEqual(panel.candidate_text.body.text(), new_text)
        dialog.recording_details_button.click()
        self.application.processEvents()
        self.assertFalse(panel.current_text.body.isVisible())
        self.assertTrue(panel.pinned_recording.isVisible())
        self.assertIn(old_text, panel.select_current.accessibleName())
        self.assertTrue(panel.candidate_text.body.isVisible())
        self.assertTrue(panel.reference_table.isVisible())
        self.assertLess(
            panel.reference_table.mapTo(
                dialog, panel.reference_table.rect().topRight()
            ).x(),
            dialog.content_scroll.mapTo(dialog, QPoint()).x(),
        )
        self.assertNotEqual(
            panel._current_voice[2].reference_sha256s,
            panel.current_selection[1]
            .candidates_by_source[panel.current_selection[2]]
            .reference_sha256s,
        )
        panel.pinned_original.click()
        self.drain()
        self.assertEqual(self.player.play_bytes.call_args.args[0], original)
        self.assertTrue(panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), before)

    @patch(
        "vntts.reference_transcripts.cached_observation", return_value="Stop the train!"
    )
    def test_current_story_voice_uses_resolved_speech_for_preview(self, _cached):
        plan, group, _manifest = ambiguous_fixture(self.root / "current-reference")
        candidate = replace(
            group.candidate_inventory[0],
            source_excerpts=("A complete line from the game.",),
            reference_transcript=None,
        )
        group = replace(
            group,
            route="voice",
            source_id=candidate.source_id,
            candidates=(candidate,),
            candidate_inventory=(candidate,),
        )
        plan = replace(plan, groups=(group,), synthesis_backend="fish-s2-pro")
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="fish-s2-pro")
        )
        current, _, _ = dialog._resolve_current_voice(
            dialog.settings_value, group.character, None, None, plan, group, None
        )
        source = current.groups[0].candidates_by_source[candidate.source_id]
        self.assertEqual(source.reference_transcript, "Stop the train!")
        self.assertEqual(source.source_excerpts, candidate.source_excerpts)

    def test_game_reference_text_survives_clearing_an_exact_transcript(self):
        subtitle = "A complete line from the game."
        plan, group, _manifest = ambiguous_fixture(self.root / "game-transcript")
        candidate = replace(
            group.candidate_inventory[0],
            source_excerpts=(subtitle,),
            reference_transcript="The exact recorded words.",
        )
        group = replace(
            group, candidates=(candidate,), candidate_inventory=(candidate,)
        )
        plan = replace(plan, groups=(group,), synthesis_backend="qwen-tts")
        dialog = self.editor(settings=self.settings.updated(speech_backend="qwen-tts"))
        dialog.set_voice_context(plan, character=group.character)
        self.drain()
        panel = dialog.voice_panel
        self.assertEqual(panel.candidate_text.body.text(), subtitle)
        self.assertFalse(panel.reference_transcript.isHidden())
        self.assertEqual(
            panel.reference_transcript.toPlainText(), "The exact recorded words."
        )
        panel.reference_transcript.clear()
        self.assertEqual(panel.candidate_text.body.text(), subtitle)
        self.assertFalse(panel.candidate_text.isHidden())
        self.assertTrue(panel.add_reference_transcript.isHidden())
        self.assertEqual(panel._current_entry()[0].reference_transcript, "")

    def test_game_reference_excerpt_survives_save_and_reopen_without_becoming_transcript(
        self,
    ):
        old_text = "Good morning, traveller."
        new_text = "The storm has passed."
        plan, group, _manifest = ambiguous_fixture(self.root / "game-reference")
        candidate = replace(
            group.candidate_inventory[0],
            source_excerpts=(old_text,),
            reference_transcript=None,
        )
        group = replace(
            group, candidates=(candidate,), candidate_inventory=(candidate,)
        )
        plan = replace(plan, groups=(group,))
        dialog = self.editor()
        dialog.set_voice_context(plan, character=group.character)
        self.drain()
        self.assertEqual(dialog.voice_panel.candidate_text.body.text(), old_text)
        self.listen(dialog, original=True)
        self.save(dialog)
        binding = self.library.binding(group.character)
        self.assertEqual(binding.provenance["evidence"]["source_excerpts"], [old_text])
        self.assertNotIn("reference_transcript", binding.provenance["evidence"])
        document = json.loads(self.manifest.read_text())
        document["voices"][0]["vntts.reference_transcript"] = new_text
        self.manifest.write_text(json.dumps(document))
        reopened = self.editor()
        self.select(
            reopened, "donor", role=group.character, source="character:rhiannon"
        )
        panel = reopened.voice_panel
        self.assertIn("Rhiannon", panel.current_voice_label.text())
        self.assertEqual(panel.candidate_voice_label.text(), "Rhiannon")
        self.assertEqual(panel.current_text.body.text(), old_text)
        self.assertEqual(panel.candidate_text.body.text(), new_text)
        self.assertIsNone(panel._current_voice[2].reference_transcript)

    def test_game_voice_defaults_to_an_eligible_main_voice_recording(self):
        manifest = write_player_candidate_manifest(
            self.root / "game-preview",
            "a" * 64,
            quality_scores=(100, 80, 100),
            admission_policy="audio-only",
        )
        document = json.loads(manifest.read_text())
        variants = document["vntts.player.voice_candidates"]["variants"]
        for index, (variant, voice, duration) in enumerate(
            zip(variants, document["voices"], (1.66, 18.129, 5.513), strict=True)
        ):
            path = manifest.parent / voice["references"][0]
            path.write_bytes(clean_wav_bytes(seconds=duration))
            voice["vntts.source_character"] = "Rhiannon"
            variant["reference_sha256"] = sha256_file(path)
            variant["duration_seconds"] = duration
            if index:
                line_id = f"playable-voice:3146:main:{index}"
                variant["source_bank"] = "hero3146_mainvoc.bnk"
                variant["source_line_ids"] = [line_id]
                variant["source_excerpts"][0]["line_id"] = line_id
        manifest.write_text(json.dumps(document))

        plan = game_character_preview_plan(
            self.settings, manifest, "Rhiannon", "Preview."
        )

        self.assertIsNotNone(plan)
        group = plan.groups[0]
        self.assertEqual(group.source_id, "character:playercandidaterhiannon3")
        imported = imported_character_preview_plan(
            self.settings, manifest, "character:rhiannon", "Preview."
        )
        self.assertEqual(imported.groups[0].source_id, group.source_id)
        self.assertEqual(
            tuple(
                candidate.reference_duration_seconds
                for candidate in group.candidate_inventory
            ),
            (1.66, 18.129, 5.513),
        )

        document["vntts.player.voice_candidates"]["reference_admission_policy"] = (
            "transcript-bound"
        )
        manifest.write_text(json.dumps(document))
        nano = self.settings.updated(speech_backend="chatterbox-nano")
        game = game_character_preview_plan(nano, manifest, "Rhiannon", "Preview.")
        imported = imported_character_preview_plan(
            nano, manifest, "character:rhiannon", "Preview."
        )
        for preview in (game, imported):
            self.assertEqual(
                [
                    candidate.source_id
                    for candidate in preview.groups[0].candidate_inventory
                ],
                [
                    "character:playercandidaterhiannon2",
                    "character:playercandidaterhiannon3",
                ],
            )
        with self.assertRaisesRegex(ValueError, "longer than 5 seconds"):
            bind_voice_library_selection(
                nano,
                manifest,
                "character:playercandidaterhiannon1",
                "Rhiannon",
                root=self.library.root,
            )
        self.assertIsNone(self.library.binding("Narrator"))

    def test_game_voice_inventory_reads_audio_only_when_requested(self):
        manifest = write_player_candidate_manifest(
            self.root / "game-preview", "a" * 64, admission_policy="audio-only"
        )
        document = json.loads(manifest.read_text())
        first, second = (
            manifest.parent / voice["references"][0] for voice in document["voices"]
        )
        second.write_bytes(clean_wav_bytes(seconds=2))

        with patch(
            "vntts.pregeneration.jobs.voices.sha256_file", wraps=sha256_file
        ) as check:
            plan = game_character_preview_plan(
                self.settings, manifest, "Rhiannon", "Preview."
            )
        self.assertIsNotNone(plan)
        self.assertTrue(
            all(call.args[0].suffix != ".wav" for call in check.call_args_list)
        )
        group = plan.groups[0]
        original, changed = group.candidate_inventory
        reference = self.service.reference_audio(plan, group, original.source_id)
        self.assertEqual(reference.payload, first.read_bytes())
        with self.assertRaisesRegex(VoiceAuditionError, "changed after planning"):
            self.service.reference_audio(plan, group, changed.source_id)

    def test_current_reference_stays_visible_while_candidate_loads_or_is_unavailable(
        self,
    ):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        dialog.show()
        self.application.processEvents()
        panel = dialog.voice_panel
        dialog._choose("donor", "character:rhiannon")
        self.assertTrue(dialog.runner.active)
        self.assertTrue(panel.isHidden())
        self.assertTrue(panel.reference_browser.isHidden())
        self.assertIn("Loading references...", dialog.voice_heading.toolTip())
        self.assertTrue(panel.current_voice_box.isVisible())
        self.assertTrue(panel.current_text.body.isVisible())
        self.assertTrue(panel.current_original.isEnabled())
        self.assertTrue(panel.current_play.isEnabled())
        self.drain()
        dialog._donor_choices.clear()
        dialog._choose("donor")
        self.application.processEvents()
        self.assertTrue(panel.isHidden())
        self.assertTrue(panel.reference_browser.isHidden())
        self.assertIn(
            "No reference recordings available", dialog.voice_heading.toolTip()
        )
        self.assertTrue(panel.current_voice_box.isVisible())
        self.assertTrue(panel.current_text.body.isVisible())
        self.assertTrue(panel.current_original.isEnabled())
        self.assertTrue(panel.current_play.isEnabled())
        self.assertFalse(panel.a_use.isEnabled())

    def test_saved_game_voice_label_uses_library_without_the_catalog(self):
        self.bind_narrator()
        dialog = self.editor()
        dialog._catalog = None
        with patch("vntts.game_narrator_ui.registry_with_voice_library") as rebuild:
            dialog._role_changed()
            self.drain()
            rebuild.assert_not_called()
        self.assertEqual(dialog.voice_panel.current_voice_label.text(), "Rhiannon")

    def test_imported_voice_catalog_failure_is_logged(self):
        dialog = self.editor()
        self.manifest.unlink()
        with self.assertLogs("vntts.game_narrator_ui", level="ERROR") as logged:
            dialog.set_voice_context(character="Narrator")

        self.assertIn("Unable to load imported voice catalog", logged.output[0])
        self.assertIsNone(dialog._catalog)

    def test_saved_reference_missing_from_catalog_opens_without_a_new_donor(self):
        for role in ("Narrator", "Aderyn"):
            bind_voice_library_selection(
                self.settings,
                self.manifest,
                "character:rhiannon",
                "Rhiannon",
                root=self.library.root,
                target_character=role,
            )
        expected = self.library.binding("Narrator").source_sha256s
        document = json.loads(self.manifest.read_text())
        document["voices"] = [
            voice for voice in document["voices"] if voice["character"] != "Rhiannon"
        ]
        self.manifest.write_text(json.dumps(document))
        self.importer.narrator_characters.return_value = ("Unrelated",)
        before = self.library.bindings()
        dialog = self.editor()
        for role in ("Narrator", "Aderyn"):
            with self.subTest(role=role):
                dialog.select_role(role)
                self.drain()
                self.assertEqual(dialog._mode, "saved")
                self.assertEqual(
                    dialog.voice_panel.current_voice_label.text(), "Rhiannon"
                )
                self.assertFalse(dialog.voice_panel.isHidden())
                self.assertEqual(
                    dialog.voice_panel.current_group().candidates[0].reference_sha256s,
                    expected,
                )
                self.assertFalse(dialog._settings_dirty)
                self.assertTrue(dialog.status.isHidden(), dialog.status.text())
                for action in (
                    dialog.voice_panel.a_original,
                    dialog.voice_panel.a_play,
                ):
                    action.click()
                    self.drain()
                    self.assertFalse(dialog.voice_panel.a_use.isEnabled())
                    self.assertFalse(dialog._settings_dirty)
        self.importer.narrator_characters.assert_not_called()
        self.importer.open_game_voice_references.assert_not_called()
        self.assertEqual(self.library.bindings(), before)

    def test_saved_reference_without_source_metadata_is_not_an_edit(self):
        self.library.discover(
            "Aderyn",
            self.manifest.parent / "references" / "rhiannon.wav",
            bind_if_missing=True,
        )
        self.assertIsNone(self.library.binding("Aderyn").source_id)
        self.assertIsNone(self.library.binding("Aderyn").provenance["evidence"])
        before = self.library.bindings()
        dialog = self.editor()
        dialog.select_role("Aderyn")
        self.drain()
        self.assertEqual(dialog._mode, "saved")
        for action in (dialog.voice_panel.a_original, dialog.voice_panel.a_play):
            action.click()
            self.drain()
            self.assertFalse(dialog._settings_dirty)
            self.assertFalse(dialog.voice_panel.a_use.isEnabled())
        self.assertEqual(self.library.bindings(), before)

    def test_generated_catalog_donors_are_not_assignment_targets(self):
        document = json.loads(self.manifest.read_text())
        donor = dict(document["voices"][0])
        donor["character"] = "Player candidate Centurion bd3540bbf881"
        donor["aliases"] = []
        library_ref = {
            **donor,
            "character": "Voicelibrary0123456789Abcdef",
            "vntts.source_character": "Rhiannon",
        }
        document["voices"].extend((donor, library_ref))
        self.manifest.write_text(json.dumps(document))
        dialog = self.editor()
        targets = [
            dialog.role.item(index).text() for index in range(dialog.role.count())
        ]
        sources = list(dialog._donor_choices.values())
        self.assertNotIn(donor["character"], targets)
        self.assertNotIn(library_ref["character"], targets)
        self.assertIn("Centurion", sources)
        self.assertIn("Rhiannon", targets)
        stored_reference = dialog._catalog_registry.resolve_source(
            "character:voicelibrary0123456789abcdef"
        )
        self.assertEqual(stored_reference.donor_name, "Rhiannon")

    def test_imported_character_groups_recordings_and_restores_the_saved_choice(self):
        document = json.loads(self.manifest.read_text())
        variants = (
            ("aaaaaaaaaaaa", "Centurion", "centurion-alternate.wav", 0.3),
            ("bbbbbbbbbbbb", None, "centurion-legacy.wav", 0.4),
            ("cccccccccccc", "Rhiannon", "rhiannon-alternate.wav", 0.5),
        )
        for suffix, source_character, name, amplitude in variants:
            (self.manifest.parent / "references" / name).write_bytes(
                clean_wav_bytes(amplitude=amplitude)
            )
            entry = {
                "character": f"Player candidate Centurion {suffix}",
                "speaker": f"candidate-{suffix}",
                "aliases": [],
                "references": [f"references/{name}"],
            }
            if source_character is not None:
                entry["vntts.source_character"] = source_character
            document["voices"].append(entry)
        self.manifest.write_text(json.dumps(document))
        centurion_sources = {
            "character:centurion",
            "character:playercandidatecenturionaaaaaaaaaaaa",
            "character:playercandidatecenturionbbbbbbbbbbbb",
        }
        rhiannon_sources = {
            "character:rhiannon",
            "character:playercandidatecenturioncccccccccccc",
        }
        chosen = "character:playercandidatecenturionaaaaaaaaaaaa"

        def table_sources(panel):
            return {
                panel.reference_model.index(row, 0).data(Qt.ItemDataRole.UserRole)
                for row in range(panel.reference_model.rowCount())
            }

        dialog = self.editor()
        sources = list(dialog._donor_choices.values())
        self.assertEqual(sources.count("Centurion"), 1)
        self.assertEqual(sources.count("Rhiannon"), 1)
        self.select(dialog, "donor", source="character:centurion")
        panel = dialog.voice_panel
        self.assertEqual(table_sources(panel), centurion_sources)
        self.select(dialog, "donor", source="character:rhiannon")
        self.assertEqual(table_sources(panel), rhiannon_sources)
        self.select(dialog, "donor", source="character:centurion")
        row = next(
            row
            for row in range(panel.reference_model.rowCount())
            if panel.reference_model.index(row, 0).data(Qt.ItemDataRole.UserRole)
            == chosen
        )
        panel.reference_table.setCurrentIndex(
            panel.reference_proxy.mapFromSource(panel.reference_model.index(row, 0))
        )
        self.drain()
        self.assertEqual(panel.current_selection[2], chosen)
        self.listen(dialog, original=True)
        expected = self.manifest.parent / "references" / "centurion-alternate.wav"
        self.assertEqual(
            self.player.play_bytes.call_args.args[0], expected.read_bytes()
        )
        self.save(dialog)
        binding = self.library.binding("Narrator")
        self.assertEqual(binding.provenance["evidence"]["source_id"], chosen)
        self.assertEqual(binding.source_sha256s, (sha256_file(expected),))

        reopened = self.editor(settings=dialog.result_settings)
        self.assertEqual(reopened._mode, "donor")
        self.assertEqual(reopened._selected_character, "Centurion")
        self.assertEqual(table_sources(reopened.voice_panel), centurion_sources)
        self.assertEqual(reopened.voice_panel.current_selection[2], chosen)
        self.assertFalse(reopened.voice_panel.a_use.isEnabled())

    def test_one_character_merges_shared_and_unique_game_and_imported_recordings(self):
        manifest = write_player_candidate_manifest(self.root / "game", "a" * 64)
        document = json.loads(manifest.read_text())
        for entry in document["voices"]:
            entry["vntts.source_character"] = "Rhiannon"
        manifest.write_text(json.dumps(document))
        shared = SimpleNamespace(
            source_id="character:shared",
            character="Rhiannon",
            source_bank="rhiannon.bnk",
            line_ids=("line:source:1",),
            transcript="Original line 1.",
            collection_title="Story",
            duration_seconds=4.0,
        )
        extra = SimpleNamespace(
            **{
                **vars(shared),
                "source_id": "character:rhiannon",
                "line_ids": ("line:source:3",),
            }
        )
        self.importer.narrator_characters.return_value = ("Rhiannon",)
        self.importer.open_game_voice_references.return_value = SimpleNamespace(
            identity="e" * 64, references=(shared, extra)
        )
        self.importer.prepare_game_voice_reference.return_value = self.manifest
        dialog = self.editor(
            settings=self.settings.updated(voice_manifest=str(manifest))
        )
        self.select(dialog, "donor", source="character:rhiannon")
        panel = dialog.voice_panel
        self.assertEqual(len(dialog._donor_choices), 1)
        self.assertEqual(panel.reference_model.rowCount(), 3)
        sources = [
            panel.reference_proxy.index(row, 0).data(Qt.ItemDataRole.UserRole)
            for row in range(3)
        ]
        self.assertNotIn("character:shared", sources)
        self.listen(dialog, original=True)
        self.importer.prepare_game_voice_reference.assert_not_called()
        panel.reference_table.setCurrentIndex(
            panel.reference_proxy.index(sources.index("character:rhiannon"), 0)
        )
        self.listen(dialog, original=True)
        expected = self.manifest.parent / "references" / "rhiannon.wav"
        self.assertEqual(
            self.player.play_bytes.call_args.args[0], expected.read_bytes()
        )
        self.save(dialog)
        self.assertEqual(
            self.library.binding("Narrator").source_sha256s, (sha256_file(expected),)
        )
        self.assertEqual(dialog.result_settings.voice_manifest, str(manifest))

    def test_imported_recordings_show_matching_dialogue_and_audio_length(self):
        manifest = write_player_candidate_manifest(self.root / "game", "a" * 64)
        document = json.loads(manifest.read_text())
        variants = document["vntts.player.voice_candidates"]["variants"]
        for voice, variant in zip(document["voices"], variants, strict=True):
            name = f"Player candidate Rhiannon {variant['variant_id'][:12]}"
            voice["character"] = variant["voice_character"] = name
        variants[1]["reference_sha256"] = "0" * 64
        manifest.write_text(json.dumps(document))
        dialog = self.editor(
            settings=self.settings.updated(voice_manifest=str(manifest))
        )
        self.select(dialog, "donor", source="character:rhiannon")
        self.assertFalse(dialog.voice_heading.isHidden())
        self.assertEqual(dialog.voice_heading.text(), "Rhiannon")
        rows = dialog.voice_panel.reference_model
        self.assertEqual(
            {
                (
                    rows.item(i, ReferenceColumn.TEXT).text(),
                    rows.item(i, ReferenceColumn.LENGTH).text(),
                )
                for i in range(rows.rowCount())
            },
            {("Original line 1.", "4.0 s"), ("No transcript", "5.0 s")},
        )

    def test_missing_saved_reference_shows_an_error_without_selecting_a_donor(self):
        self.bind_narrator()
        for reference in self.library.resolve_source_paths("Narrator"):
            reference.unlink()
        document = json.loads(self.manifest.read_text())
        document["voices"] = []
        self.manifest.write_text(json.dumps(document))
        dialog = self.editor()
        self.assertEqual(dialog._mode, "saved")
        self.assertFalse(dialog.status.isHidden())
        self.assertIn("Nothing was assigned", dialog.status.text())
        self.assertTrue(dialog.voice_panel.isHidden())
        self.importer.narrator_characters.assert_not_called()

    def test_host_status_only_shows_progress_and_actionable_messages(self):
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        self.select(dialog, "preset", source="preset:alba")
        self.assertTrue(dialog.status.isHidden())
        dialog.discover()
        self.assertFalse(dialog.status.isHidden())
        self.assertIn("Finding", dialog.status.text())
        self.drain()
        self.assertFalse(dialog.status.isHidden())
        self.assertIn("No voiced characters", dialog.status.text())
        self.select(dialog, "preset", source="preset:marius")
        self.assertTrue(dialog.status.isHidden())

    @patch(
        "vntts.model_download_ui.ModelSetup.ready_models",
        return_value={"qwen-tts": "Qwen"},
    )
    def test_clearing_qwen_transcript_persists_voice_only_binding(self, _options):
        document = json.loads(self.manifest.read_text())
        for voice in document["voices"]:
            voice["vntts.reference_transcript"] = "Existing reference words."
        self.manifest.write_text(json.dumps(document))
        settings = self.settings.updated(speech_backend="qwen-tts")
        dialog = self.editor(settings=settings)
        self.select(dialog, "donor", role="Aderyn", source="character:rhiannon")
        panel = dialog.voice_panel
        self.assertEqual(
            panel.reference_transcript.toPlainText(), "Existing reference words."
        )
        panel.reference_transcript.clear()
        self.assertEqual(
            panel.current_selection[1].candidates[0].reference_transcript, ""
        )
        self.listen(dialog, original=True)
        self.save(dialog)
        binding = self.library.binding("Aderyn")
        self.assertEqual(binding.provenance["evidence"]["reference_transcript"], "")
        saved_voice = initialize_voice_registry(
            dialog.result_settings, voice_library=self.library
        ).resolve("Aderyn")
        self.assertIsNone(saved_voice.reference_transcript)
        self.assertIsNone(self.library.binding("Narrator"))

    def test_retry_saves_the_auditioned_character_voice_and_keeps_the_narrator(self):
        self.bind_narrator()
        narrator = self.library.binding("Narrator")
        previous = self.library.select("Aderyn", route="narrator")
        dialog = self.editor()
        dialog.show()
        dialog.select_role("Aderyn")
        self.drain()
        self.select(dialog, "donor", role="Aderyn", source="character:centurion")
        self.listen(dialog, original=True)
        finished = []
        dialog.finished.connect(finished.append)
        with patch(
            "vntts.voice_library.atomic_write_text", side_effect=OSError("disk full")
        ):
            dialog.voice_panel.a_use.click()
            self.drain()
        self.assertEqual(finished, [])
        self.assertIn("disk full", dialog.voice_panel.status.toPlainText())
        self.assertTrue(dialog.voice_panel.retry_save_button.isVisible())
        self.assertEqual(self.library.binding("Aderyn"), previous)

        dialog.voice_panel.retry_save_button.click()
        self.drain()
        self.assertEqual(finished, [QDialog.DialogCode.Accepted])
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        reference = self.manifest.parent / "references" / "centurion.wav"
        self.assertEqual(
            self.library.binding("Aderyn").source_sha256s, (sha256_file(reference),)
        )
        self.assertEqual(self.library.binding("Narrator"), narrator)
        self.assertEqual(
            initialize_voice_registry(
                dialog.result_settings, voice_library=self.library
            )
            .resolve("Aderyn")
            .source_character,
            "Centurion",
        )
        self.assertEqual(self.backend.requests, [])

    def test_automatic_and_narrator_policy_use_shared_save_without_audio(self):
        for mode in ("automatic", "narrator"):
            with self.subTest(mode=mode):
                self.library.select("Aderyn", route="voice", source_id="preset:marius")
                dialog = self.editor()
                self.select(dialog, mode, role="Aderyn")
                self.assertFalse(dialog.voice_panel.candidate_voice_label.isHidden())
                self.assertTrue(dialog.voice_panel.candidate_voice_label.text())
                self.save(dialog)
                binding = self.library.binding("Aderyn")
                self.assertIsNone(binding) if mode == "automatic" else self.assertEqual(
                    binding.route, "narrator"
                )
                self.assertEqual(self.backend.requests, [])
                # Each editor receives a separate service ownership lifetime.
                self.service = VoiceAuditionPreviewService(
                    self.root / f"previews-{mode}"
                )
                self.addCleanup(self.service.close)

    def test_same_audio_with_a_different_assignment_policy_is_a_change(self):
        self.bind_narrator()
        for route in ("automatic", "narrator", "voice"):
            with self.subTest(route=route):
                if route == "voice":
                    bind_voice_library_selection(
                        self.settings,
                        self.manifest,
                        "character:rhiannon",
                        "Rhiannon",
                        root=self.library.root,
                        target_character="Aderyn",
                    )
                elif route == "narrator":
                    self.library.select("Aderyn", route="narrator")
                dialog = self.editor()
                dialog.select_role("Aderyn")
                self.drain()
                self.select(dialog, "automatic", role="Aderyn")
                self.assertEqual(
                    dialog.voice_panel.a_use.isEnabled(), route != "automatic"
                )
                self.select(dialog, "narrator", role="Aderyn")
                dialog.voice_panel.a_original.click()
                self.drain()
                self.assertEqual(dialog._settings_dirty, route != "narrator")
                self.assertEqual(
                    dialog.voice_panel.a_use.isEnabled(), route != "narrator"
                )
                self.select(dialog, "donor", role="Aderyn", source="character:rhiannon")
                dialog.voice_panel.a_original.click()
                self.drain()
                self.assertEqual(dialog._settings_dirty, route != "voice")
                self.assertEqual(dialog.voice_panel.a_use.isEnabled(), route != "voice")

    def test_character_preset_change_is_restored_when_the_editor_reopens(self):
        self.library.select("Aderyn", route="voice", source_id="preset:alba")
        dialog = self.editor(settings=AppSettings(speech_backend="pocket-tts"))
        dialog.select_role("Aderyn")
        self.drain()
        dialog.voice_panel.a_play.click()
        self.drain()
        self.player.play_bytes.assert_called_once()
        self.assertFalse(dialog.voice_panel.a_use.isEnabled())
        self.select(dialog, "preset", role="Aderyn", source="preset:marius")
        self.listen(dialog)
        self.save(dialog)

        reopened = self.editor(settings=dialog.result_settings)
        (character,) = reopened.role.findItems("Aderyn", Qt.MatchFlag.MatchFixedString)
        reopened.role.itemClicked.emit(character)
        self.drain()
        self.assertEqual(reopened._mode, "preset")
        self.assertEqual(reopened._selected_preset, "preset:marius")
        self.assertIsNone(self.library.binding("Narrator"))
        self.importer.open_game_voice_references.assert_not_called()

    def test_searching_sources_preserves_selection_until_choice(self):
        dialog = self.editor()
        self.select(dialog, "donor", source="character:rhiannon")
        dialog.show()
        self.application.processEvents()
        selected = dialog.voice_panel.current_selection
        bindings = self.library.bindings()
        with patch.object(dialog, "_show_source", wraps=dialog._show_source) as show:
            self.open_voice_menu(dialog)
            QTest.keyClicks(dialog.voice_search, "TURI")
            self.application.processEvents()
            self.assertEqual(dialog._selected_donor, "character:rhiannon")
            self.assertEqual(dialog.voice_panel.current_selection, selected)
            self.assertFalse(self.voice_item(dialog, "character:centurion").isHidden())
            self.assertTrue(self.voice_item(dialog, "character:rhiannon").isHidden())
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Escape)
            self.assertEqual(dialog._selected_donor, "character:rhiannon")
            self.open_voice_menu(dialog)
            QTest.keyClicks(dialog.voice_search, "no such voice")
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Return)
            self.assertEqual(dialog._selected_donor, "character:rhiannon")
            show.assert_not_called()
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Escape)
            self.open_voice_menu(dialog)
            QTest.keyClicks(dialog.voice_search, "TURI")
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Return)
            self.drain()
            self.assertEqual(dialog._selected_donor, "character:centurion")
            show.assert_called_once()
        self.assertEqual(self.library.bindings(), bindings)

    def test_searching_game_donor_prepares_only_after_keyboard_choice(self):
        self.importer.narrator_characters.return_value = ("Rhiannon", "Centurion")
        dialog = self.editor(settings=self.settings.updated(voice_manifest=None))
        self.assertIsNone(dialog._selected_donor)
        self.assertIsNone(dialog.voice_panel.current_selection)
        self.importer.open_game_voice_references.assert_not_called()
        dialog.show()
        self.application.processEvents()
        self.importer.open_game_voice_references.return_value = self.manifest
        self.importer.reset_mock()
        bindings = self.library.bindings()
        selected = dialog.voice_panel.current_selection
        with patch.object(dialog, "_prepare", wraps=dialog._prepare) as prepare:
            self.open_voice_menu(dialog)
            QTest.keyClicks(dialog.voice_search, "TURI")
            self.application.processEvents()
            self.assertIsNone(dialog._selected_donor)
            self.assertEqual(dialog.voice_panel.current_selection, selected)
            self.assertFalse(self.voice_item(dialog, "character:centurion").isHidden())
            self.assertTrue(self.voice_item(dialog, "character:rhiannon").isHidden())
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Escape)
            self.assertIsNone(dialog._selected_donor)
            self.open_voice_menu(dialog)
            QTest.keyClicks(dialog.voice_search, "no such donor")
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Return)
            prepare.assert_not_called()
            self.importer.open_game_voice_references.assert_not_called()
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Escape)
            self.open_voice_menu(dialog)
            QTest.keyClicks(dialog.voice_search, "TURI")
            QTest.keyClick(dialog.voice_search, Qt.Key.Key_Return)
            self.drain()
            self.assertEqual(dialog._selected_character, "Centurion")
            prepare.assert_called_once()
            self.importer.open_game_voice_references.assert_called_once()
            self.assertEqual(
                self.importer.open_game_voice_references.call_args.args[0], "Centurion"
            )
        self.assertEqual(self.library.bindings(), bindings)

    def test_saved_game_narrator_matches_lazy_reference_before_decoding(self):
        source_id = "character:rhiannon"
        transcript = "The original recorded words."
        settings = bind_voice_library_selection(
            self.settings.updated(speech_backend="fish-s2-pro"),
            self.manifest,
            source_id,
            "Rhiannon",
            root=self.library.root,
            reference_transcript=transcript,
        )
        session = SimpleNamespace(
            identity="d" * 64,
            references=tuple(
                SimpleNamespace(
                    source_id=choice,
                    character="Rhiannon",
                    source_bank="story.bnk",
                    line_ids=(f"line:{index}",),
                    transcript=transcript,
                    collection_title="Story dialogue",
                    duration_seconds=None,
                )
                for index, choice in enumerate(("character:otherrecording", source_id))
            ),
        )
        self.importer.narrator_characters.return_value = ("Rhiannon",)
        self.importer.open_game_voice_references.return_value = session
        dialog = self.editor(settings=settings.updated(voice_manifest=None))
        dialog.discover()
        self.drain()
        self.select(dialog, "donor", source="character:rhiannon")
        panel = dialog.voice_panel
        self.assertEqual(panel.current_selection[2], source_id)
        self.assertTrue(panel.current_voice_box.isHidden())
        self.assertEqual(panel.title(), "Current voice")
        self.assertFalse(panel.a_use.isEnabled())
        self.assertTrue(panel.pinned_recording.property("selected"))
        self.assertEqual(panel.reference_proxy.rowCount(), 1)

        panel.reference_transcript.setPlainText("The corrected words.")
        self.assertFalse(panel.current_voice_box.isHidden())
        self.assertEqual(panel.reference_proxy.rowCount(), 2)
        self.assertEqual(panel.reference_table.currentIndex().data(), "1")
        self.assertTrue(panel.a_use.isEnabled())
        panel.reference_transcript.setPlainText(transcript)
        self.assertEqual(panel.reference_proxy.rowCount(), 1)
        self.assertTrue(panel.current_voice_box.isHidden())
        self.assertFalse(panel.a_use.isEnabled())

        other = next(
            index
            for row in range(panel.reference_proxy.rowCount())
            if (index := panel.reference_proxy.index(row, 0)).data(
                Qt.ItemDataRole.UserRole
            )
            == "character:otherrecording"
        )
        panel.reference_table.setCurrentIndex(other)
        self.assertFalse(panel.current_voice_box.isHidden())
        self.assertTrue(panel.a_use.isEnabled())
        self.importer.prepare_game_voice_reference.assert_not_called()

    def test_game_inventory_decodes_only_the_explicit_first_action(self):
        self.bind_narrator()
        selected_source = "character:centurion"
        payload = clean_wav_bytes(amplitude=0.23)
        manifest = write_manifest(self.root / "deferred-game")
        reference = manifest.parent / "references" / "centurion.wav"
        reference.write_bytes(payload)
        document = json.loads(manifest.read_text())
        document["voices"] = [
            voice for voice in document["voices"] if voice["character"] == "Centurion"
        ]
        manifest.write_text(json.dumps(document))
        session = SimpleNamespace(
            identity="d" * 64,
            references=tuple(
                SimpleNamespace(
                    source_id=source_id,
                    character="Centurion",
                    source_bank="story.bnk",
                    line_ids=(f"line:{index}",),
                    transcript=transcript,
                    collection_title="Story dialogue",
                    duration_seconds=duration,
                )
                for index, (source_id, transcript, duration) in enumerate(
                    (
                        ("character:alternate", "A different recording.", 9.0),
                        (selected_source, "The selected recording.", 18.1),
                    )
                )
            ),
        )
        self.importer.narrator_characters.return_value = ("Centurion",)
        self.importer.open_game_voice_references.return_value = session
        self.importer.prepare_game_voice_reference.return_value = manifest

        for action in ("original", "preview", "save"):
            with self.subTest(first_action=action):
                self.service = VoiceAuditionPreviewService(
                    self.root / "previews" / action,
                    backend_factory=lambda *_args, **_kwargs: self.backend,
                )
                self.addCleanup(self.service.close)
                role = f"Deferred {action}"
                dialog = self.editor(
                    settings=self.settings.updated(voice_manifest=None)
                )
                dialog.discover()
                self.drain()
                self.importer.reset_mock()
                self.player.reset_mock()
                self.select(dialog, "donor", role=role, source="character:centurion")
                dialog.show()
                self.application.processEvents()
                panel = dialog.voice_panel
                self.assertTrue(panel.reference_table.isVisible())
                self.assertEqual(
                    panel.reference_model.rowCount(), len(session.references)
                )
                self.assertEqual(
                    {
                        panel.reference_model.index(row, ReferenceColumn.LENGTH).data()
                        for row in range(panel.reference_model.rowCount())
                    },
                    {"9.0 s", "18.1 s"},
                )
                self.importer.open_game_voice_references.assert_called_once()
                self.importer.prepare_game_voice_reference.assert_not_called()
                self.assertNotEqual(panel.current_selection[2], selected_source)

                row = next(
                    row
                    for row in range(panel.reference_model.rowCount())
                    if panel.reference_model.index(row, 0).data(
                        Qt.ItemDataRole.UserRole
                    )
                    == selected_source
                )
                panel.reference_table.setCurrentIndex(
                    panel.reference_proxy.mapFromSource(
                        panel.reference_model.index(row, 0)
                    )
                )
                self.drain()
                self.assertEqual(panel.current_selection[2], selected_source)
                self.assertTrue(panel.a_original.isEnabled())
                self.importer.prepare_game_voice_reference.assert_not_called()

                progress = []

                def prepare(*args, **kwargs):
                    kwargs["progress"]("Decoding game audio")
                    progress.append(
                        (dialog.status.isHidden(), panel.preview_progress.text())
                    )
                    return manifest

                self.importer.prepare_game_voice_reference.side_effect = prepare
                with (
                    patch.object(
                        self.service, "generate", wraps=self.service.generate
                    ) as generate,
                    patch.object(
                        self.service,
                        "reference_audio",
                        wraps=self.service.reference_audio,
                    ) as original,
                ):
                    if action == "save":
                        self.save(dialog)
                    else:
                        self.listen(dialog, original=action == "original")
                    if action != "save":
                        self.assertEqual(progress, [(True, "Decoding game audio")])
                        self.assertNotEqual(
                            panel.preview_progress.text(), "Decoding game audio"
                        )
                    prepared = self.importer.prepare_game_voice_reference.call_args_list
                    self.assertEqual(len(prepared), 1)
                    self.assertIs(prepared[0].args[0], session)
                    self.assertEqual(prepared[0].args[1], selected_source)
                    self.assertEqual(
                        prepared[0].kwargs["for_cloning"], action != "original"
                    )
                    if action == "original":
                        original.assert_called_once()
                        self.assertEqual(original.call_args.args[2], selected_source)
                        generate.assert_not_called()
                        self.assertEqual(
                            self.player.play_bytes.call_args.args[0], payload
                        )
                    elif action == "preview":
                        generate.assert_called_once()
                        original.assert_not_called()
                        checked_plan, checked_group, checked_source = (
                            generate.call_args.args
                        )
                        self.assertEqual(checked_source, selected_source)
                        self.assertEqual(checked_plan.voice_manifest, str(manifest))
                        self.assertEqual(
                            checked_group.reference_sha256s, (sha256_file(reference),)
                        )
                        self.player.play_bytes.assert_called_once()
                    else:
                        generate.assert_not_called()
                        original.assert_not_called()
                    if action != "save":
                        self.save(dialog)

                prepared = self.importer.prepare_game_voice_reference.call_args_list
                self.assertTrue(
                    all(call.args[1] == selected_source for call in prepared)
                )
                self.assertTrue(prepared[-1].kwargs["for_cloning"])
                binding = self.library.binding(role)
                self.assertEqual(binding.source_sha256s, (sha256_file(reference),))
                self.assertEqual(
                    binding.provenance["evidence"]["source_id"], selected_source
                )
                self.assertEqual(
                    self.library.reference_paths(binding)[0].read_bytes(), payload
                )

    def test_cancel_discards_pending_original_and_emits_aggregate_busy(self):
        dialog = self.editor()
        self.select(dialog, "donor", source="character:rhiannon")
        changes = []
        dialog.busyChanged.connect(changes.append)
        dialog.voice_panel.a_original.click()
        self.assertTrue(dialog.active)
        dialog.reject()
        self.drain()
        self.assertTrue(dialog._closed)
        self.assertEqual(changes, [True, False])
        self.player.play_bytes.assert_not_called()

    def test_cancel_during_save_finishes_exact_selected_target(self):
        dialog = self.editor()
        dialog.show()
        self.select(dialog, "donor", role="Aderyn", source="character:centurion")
        self.listen(dialog, original=True)
        finished = []
        dialog.finished.connect(finished.append)
        dialog.voice_panel.a_use.click()
        dialog.cancel_button.click()
        self.assertEqual(finished, [])
        self.assertTrue(dialog.isVisible())
        self.assertIsNone(self.library.binding("Aderyn"))
        self.drain()

        self.assertEqual(finished, [QDialog.DialogCode.Accepted])
        reference = self.manifest.parent / "references" / "centurion.wav"
        self.assertEqual(
            self.library.binding("Aderyn").source_sha256s, (sha256_file(reference),)
        )
        self.assertIsNone(self.library.binding("Narrator"))

    def test_cancel_during_failed_save_closes_without_retry(self):
        previous = self.library.select("Aderyn", route="narrator")
        dialog = self.editor()
        dialog.show()
        self.select(dialog, "automatic", role="Aderyn")
        finished = []
        dialog.finished.connect(finished.append)
        with patch(
            "vntts.voice_library.atomic_write_text", side_effect=OSError("disk full")
        ):
            dialog.voice_panel.a_use.click()
            self.assertTrue(dialog.voice_panel.decision_runner.active)
            dialog.cancel_button.click()
            self.assertEqual(finished, [])
            self.drain()

        self.assertEqual(finished, [QDialog.DialogCode.Rejected])
        self.assertFalse(dialog.isVisible())
        self.assertIsNone(dialog.result_settings)
        self.assertEqual(self.library.binding("Aderyn"), previous)

    def test_missing_catalog_and_changed_recording_preserve_the_saved_voice(self):
        self.bind_narrator()
        previous = self.library.binding("Narrator")
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        self.listen(dialog, original=True)
        moved = self.manifest.rename(self.manifest.with_suffix(".bak"))
        dialog.voice_panel.a_use.click()
        self.drain()
        self.assertIn(
            "Unable to read voice manifest", dialog.voice_panel.status.toPlainText()
        )
        self.assertEqual(self.library.binding("Narrator"), previous)

        moved.rename(self.manifest)

        def replace_after_quality_check(payload, *, path, **options):
            report = analyze_reference_bytes(payload, path=path, **options)
            path.write_bytes(clean_wav_bytes(amplitude=0.31))
            return report

        with patch(
            "vntts.game_narrator.analyze_reference_bytes", replace_after_quality_check
        ):
            dialog.voice_panel.retry_save_button.click()
            self.drain()
        self.assertEqual(self.library.binding("Narrator"), previous)
        self.assertIn("reference changed", dialog.voice_panel.status.toPlainText())
        dialog.voice_panel.retry_save_button.click()
        self.drain()
        self.assertEqual(self.library.binding("Narrator"), previous)
        self.assertIsNone(dialog.result_settings)

    def test_inherited_variant_without_optional_metadata_keeps_defaults(self):
        self.importer.narrator_characters.return_value = ("Rhiannon",)
        self.importer.open_game_voice_references.return_value = self.manifest
        catalog = voice_catalog_for_manifest(self.manifest)
        variants = ({"character": "Rhiannon", "voice_character": "rhiannon"},)
        with patch(
            "vntts.game_narrator.validated_player_voice_catalog",
            return_value=(catalog, variants),
        ):
            dialog = self.editor(settings=self.settings.updated(voice_manifest=None))
            self.select(dialog, "donor", source="character:rhiannon")

        candidate = dialog.voice_panel.current_group().candidate_inventory[0]
        self.assertIsNone(candidate.reference_duration_seconds)
        self.assertIsNone(candidate.source_bank)
        self.assertIsNone(candidate.candidate_origin)
        self.assertEqual(candidate.source_line_ids, ())
        self.assertEqual(candidate.source_voice_ids, ())
        self.assertEqual(candidate.source_excerpts, ())

    def test_story_context_reuses_all_candidates_without_import(self):
        plan, group, _manifest = ambiguous_fixture(self.root / "story")
        dialog = self.editor()
        self.importer.reset_mock()
        with patch.object(CharacterVoiceRegistry, "from_document") as parse:
            dialog.set_voice_context(plan, character=group.character)
            self.drain()
            parse.assert_not_called()
        self.assertIs(dialog._catalog_registry, plan.prepared_registry())
        self.assertEqual(dialog.voice_panel.current_group(), group)
        self.assertEqual(dialog.voice_panel.current_selection[0], plan)
        self.importer.open_game_voice_references.assert_not_called()
        self.assertEqual(dialog._candidate_plan.voice_manifest, plan.voice_manifest)

    def prepared_story_plan(self):
        jobs = PregenerationJobStore(self.root / "jobs")
        story = inspect_story_index(write_content(self.root / "content"))
        job = jobs.create_or_resume(story, ("story",))
        store = VoicePlanStore(jobs, voice_library=VoiceLibrary(self.root / "planning"))
        return store.create(job, self.settings, manifest_path=self.manifest)

    def test_imported_catalog_is_shared_across_donors_preview_and_save(self):
        dialog = self.editor()
        registry = dialog._catalog_registry
        with (
            patch.object(CharacterVoiceRegistry, "from_file") as load,
            patch.object(CharacterVoiceRegistry, "from_document") as parse,
            patch.object(
                registry, "unique_voices", wraps=registry.unique_voices
            ) as scan,
        ):
            for donor in ("character:rhiannon", "character:centurion"):
                self.select(dialog, "donor", source=donor)
                plan = dialog.voice_panel.current_selection[0]
                self.assertIs(plan.prepared_registry(), registry)
                self.listen(dialog, original=True)
            self.save(dialog)
            load.assert_not_called()
            parse.assert_not_called()
            scan.assert_not_called()
        wav = self.manifest.parent / "references" / "centurion.wav"
        self.assertEqual(
            self.library.binding("Narrator").source_sha256s, (sha256_file(wav),)
        )

    def test_imported_save_rejects_changed_metadata_even_with_the_same_wav(self):
        self.bind_narrator()
        before = self.library.bindings()
        with patch(
            "vntts.pregeneration.jobs.voices.reusable_file_signature", return_value=None
        ):
            plan = imported_character_preview_plan(
                self.settings, self.manifest, "character:centurion", "Preview."
            )
            document = json.loads(self.manifest.read_text())
            voice = next(v for v in document["voices"] if v["character"] == "Centurion")
            voice["speaker"] = "Changed speaker"
            self.manifest.write_text(json.dumps(document))
            for choice in (plan, replace(plan, catalog=None)):
                with self.subTest(attached=choice.catalog is not None):
                    with self.assertRaisesRegex(
                        PregenerationVoiceError, "inventory changed"
                    ):
                        bind_voice_library_selection(
                            self.settings,
                            self.manifest,
                            "character:centurion",
                            "Centurion",
                            root=self.library.root,
                            plan=choice,
                            expected_reference_sha256s=choice.groups[
                                0
                            ].reference_sha256s,
                        )
                    self.assertEqual(self.library.bindings(), before)
            fresh = imported_character_preview_plan(
                self.settings, self.manifest, "character:centurion", "Preview."
            )
            self.assertEqual(fresh.groups[0].source_speaker, "Changed speaker")

    def test_imported_catalog_rejects_a_manifest_link_to_identical_bytes(self):
        source = "character:centurion"
        plan = imported_character_preview_plan(
            self.settings, self.manifest, source, "Preview."
        )
        original = self.manifest.rename(self.manifest.with_suffix(".backup"))
        symlink_or_skip(self.manifest, original)
        with self.assertRaisesRegex(VoiceAuditionError, "changed after planning"):
            self.service.reference_audio(plan, plan.groups[0], source)
        with self.assertRaisesRegex(
            PregenerationVoiceError, "Unable to read voice manifest"
        ):
            bind_voice_library_selection(
                self.settings,
                self.manifest,
                source,
                "Centurion",
                root=self.library.root,
                plan=plan,
            )
        self.assertIsNone(self.library.binding("Narrator"))

    def test_imported_catalog_does_not_authorize_a_replaced_second_wav(self):
        document = json.loads(self.manifest.read_text())
        voice = next(v for v in document["voices"] if v["character"] == "Centurion")
        second = self.manifest.parent / "references" / "alternate.wav"
        second.write_bytes(clean_wav_bytes(amplitude=0.3))
        voice["references"].append("references/alternate.wav")
        self.manifest.write_text(json.dumps(document))
        dialog = self.editor()
        self.select(dialog, "donor", source="character:centurion")
        self.listen(dialog, original=True)
        plan, group, source = dialog.voice_panel.current_selection

        second.write_bytes(clean_wav_bytes(amplitude=0.4))
        with self.assertRaisesRegex(VoiceAuditionError, "changed after planning"):
            self.service.reference_audio(plan, group, source)
        dialog.voice_panel.a_use.click()
        self.drain()
        self.assertIn("reference changed", dialog.voice_panel.status.toPlainText())
        self.assertIsNone(self.library.binding("Narrator"))

    def test_story_editor_reuses_the_prepared_catalog_through_save(self):
        plan = self.prepared_story_plan()
        registry = plan.prepared_registry()
        with (
            patch.object(CharacterVoiceRegistry, "from_file") as load,
            patch.object(CharacterVoiceRegistry, "from_document") as parse,
        ):
            dialog = self.editor(defer_voice_context=True)
            dialog.set_voice_context(plan, "Rhiannon")
            self.drain()
            self.assertIs(dialog._catalog_registry, registry)
            self.assertEqual(dialog._mode, "story")
            self.select(dialog, "donor", role="Rhiannon", source="character:centurion")
            self.assertIs(
                dialog.voice_panel.current_selection[0].prepared_registry(), registry
            )
            self.listen(dialog, original=True)
            self.save(dialog)
            load.assert_not_called()
            parse.assert_not_called()
        reference = registry.resolve("Centurion").references[0]
        self.assertEqual(
            self.library.binding("Rhiannon").source_sha256s, (sha256_file(reference),)
        )

    def test_story_save_rechecks_the_catalog_and_selected_recording(self):
        plan = self.prepared_story_plan()
        dialog = self.editor(defer_voice_context=True)
        dialog.set_voice_context(plan, "Rhiannon")
        self.drain()
        panel = dialog.voice_panel
        manifest = Path(plan.voice_manifest)
        document = manifest.read_bytes()
        manifest.write_bytes(document + b" ")
        panel.a_use.click()
        self.drain()
        self.assertIn("inventory changed", panel.status.toPlainText())
        self.assertIsNone(self.library.binding("Rhiannon"))

        manifest.write_bytes(document)
        reference = plan.prepared_registry().resolve("Rhiannon").references[0]
        original = reference.read_bytes()
        reference.write_bytes(clean_wav_bytes(amplitude=0.3))
        with self.assertRaisesRegex(PregenerationVoiceError, "reference changed"):
            imported_character_preview_plan(
                self.settings, manifest, "character:rhiannon", "Hello.", plan=plan
            )
        with patch("vntts.game_narrator.file_sha256") as checksum:
            current = narrator_preview_plan(
                self.settings, manifest, "character:rhiannon", "Hello.", plan=plan
            )
            checksum.assert_not_called()
        with self.assertRaisesRegex(VoiceAuditionError, "changed after planning"):
            self.service.reference_audio(
                current, current.groups[0], "character:rhiannon"
            )
        with self.assertRaisesRegex(ValueError, "reference changed"):
            bind_voice_library_selection(
                self.settings,
                manifest,
                "character:rhiannon",
                "Rhiannon",
                plan=plan,
                root=self.library.root,
            )
        panel.retry_save_button.click()
        self.drain()
        self.assertIn("reference changed", panel.status.toPlainText())
        self.assertIsNone(self.library.binding("Rhiannon"))

        outside = self.root / "outside.wav"
        outside.write_bytes(original)
        reference.unlink()
        symlink_or_skip(reference, outside)
        panel.retry_save_button.click()
        self.drain()
        self.assertIn("symlink", panel.status.toPlainText())
        self.assertIsNone(self.library.binding("Rhiannon"))

    def test_story_custom_binder_receives_only_the_selected_source(self):
        plan = self.prepared_story_plan()
        dialog = self.editor(defer_voice_context=True)
        dialog.binder = Mock(return_value=self.settings)
        dialog.set_voice_context(plan, "Rhiannon")
        self.drain()
        with patch.object(CharacterVoiceRegistry, "from_file") as load:
            self.save(dialog)
            load.assert_not_called()
        dialog.binder.assert_called_once_with(
            self.settings,
            plan.voice_manifest,
            "character:rhiannon",
            "Rhiannon",
            target_character="Rhiannon",
        )

    def test_story_registry_is_not_used_for_an_independent_manifest(self):
        plan = self.prepared_story_plan()
        reference = self.manifest.parent / "references" / "rhiannon.wav"
        reference.write_bytes(clean_wav_bytes(amplitude=0.3))
        bind_voice_library_selection(
            self.settings,
            self.manifest,
            "character:rhiannon",
            "Rhiannon",
            plan=plan,
            root=self.library.root,
            expected_reference_sha256s=(sha256_file(reference),),
        )
        self.assertEqual(
            self.library.binding("Narrator").source_sha256s, (sha256_file(reference),)
        )

    def test_fish_story_current_voice_survives_editor_model_aliases(self):
        settings = self.settings.updated(speech_backend="fish-s2-pro")
        plan, group, manifest = ambiguous_fixture(self.root / "fish-story")
        candidate = group.candidate_inventory[0]
        second = (
            narrator_preview_plan(
                settings, manifest, "character:centurion", group.sample_text
            )
            .groups[0]
            .candidates[0]
        )
        group = replace(
            group,
            route="voice",
            source_id=candidate.source_id,
            candidates=(candidate,),
            candidate_inventory=(candidate, second),
            narrator_candidate=None,
        )
        plan = replace(
            plan,
            groups=(group,),
            synthesis_backend="fish-s2-pro",
            synthesis_model=MODEL_IDENTITY,
            synthesis_language=settings.effective_tts_language,
            synthesis_profile=settings.effective_tts_profile,
        )
        for saved in (False, True):
            with self.subTest(saved=saved):
                if saved:
                    settings = bind_voice_library_selection(
                        settings,
                        manifest,
                        candidate.source_id,
                        group.character,
                        root=self.library.root,
                        target_character=group.character,
                    )
                dialog = self.editor(settings=settings, wait_for_initial_role=False)
                dialog.set_voice_context(plan, character=group.character)
                self.drain()
                panel = dialog.voice_panel
                self.assertEqual(panel.title(), "Current voice")
                self.assertTrue(panel.current_voice_box.isHidden())
                self.assertEqual(panel.a_use.isEnabled(), not saved)
                panel.reference_table.setCurrentIndex(
                    panel.reference_proxy.mapFromSource(
                        panel.reference_model.index(1, 0)
                    )
                )
                self.assertEqual(panel.title(), "New voice")
                self.assertFalse(panel.current_voice_box.isHidden())
                self.assertTrue(panel.a_use.isEnabled())
                for model in (None, MODEL_REPO, MODEL_IDENTITY):
                    panel.start(
                        replace(plan, synthesis_model=model), group_id=group.group_id
                    )
                    self.assertEqual(panel.title(), "Current voice")
                    self.assertTrue(panel.current_voice_box.isHidden())
                    self.assertEqual(panel.a_use.isEnabled(), not saved)

    def test_existing_binding_story_hydration_does_not_start_fresh_import(self):
        plan, group, _manifest = ambiguous_fixture(self.root / "bound-story")
        bind_voice_library_selection(
            self.settings,
            plan.voice_manifest,
            group.candidates[0].source_id,
            group.character,
            root=self.library.root,
            target_character=group.character,
        )
        dialog = GameNarratorDialog(
            self.settings,
            importer=self.importer,
            preview_service=self.service,
            thread_pool=self.pool,
            player=self.player,
            voice_library=self.library,
            use_offline_engine=False,
        )
        self.addCleanup(self.close_editor, dialog)
        dialog.set_voice_context(plan, character=group.character)
        self.drain()
        self.assertEqual(dialog._mode, "story")
        self.assertEqual(dialog.voice_panel.current_group(), group)
        self.assertFalse(dialog.voice_panel.isHidden())
        self.importer.open_game_voice_references.assert_not_called()

    def test_pocket_readiness_has_no_editor_terms_widgets(self):
        for ready in (False, True):
            with self.subTest(ready=ready), pocket_model_readiness(ready):
                settings = self.settings.updated(speech_backend="pocket-tts")
                dialog = self.editor(settings=settings)
                self.select(dialog, "donor", source="character:rhiannon")
                self.assertIs(dialog.settings_value, settings)
                self.assertFalse(
                    any(
                        "Pocket" in widget.text()
                        for widget in dialog.findChildren(QCheckBox)
                    )
                )
                self.assertFalse(
                    any(
                        "model terms" in widget.text()
                        for widget in dialog.findChildren(QLabel)
                    )
                )
                self.assertEqual(self.backend.requests, [])

    def test_pocket_setup_preserves_game_voice_edits_without_saving(self):
        readiness = self.enterContext(pocket_model_readiness(False))
        plan, group, _manifest = ambiguous_fixture(self.root / "pocket-setup")
        plan = replace(plan, synthesis_backend="pocket-tts", pocket_voice_cloning=False)
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        dialog.set_voice_context(plan, character=group.character)
        self.drain()
        dialog.show()
        self.application.processEvents()
        panel = dialog.voice_panel
        panel.reference_table.setCurrentIndex(
            panel.reference_proxy.mapFromSource(panel.reference_model.index(1, 0))
        )
        panel.preview_text.setPlainText("Keep my comparison phrase.")
        self.drain()
        selected_source = panel.current_selection[2]
        donor = dialog._selected_character
        bindings = self.library.bindings()
        self.assertTrue(dialog.pocket_setup.isVisibleTo(dialog))
        self.assertFalse(dialog.voice_menu.isVisible())

        readiness.return_value = True
        dialog.pocket_setup.refresh()
        self.drain()

        self.assertEqual(dialog.selected_role, group.character)
        self.assertEqual(dialog._mode, "story")
        self.assertEqual(dialog._selected_character, donor)
        self.assertEqual(panel.current_selection[2], selected_source)
        self.assertTrue(panel.current_selection[0].pocket_voice_cloning)
        self.assertEqual(panel.preview_text.toPlainText(), "Keep my comparison phrase.")
        self.assertFalse(dialog.pocket_setup.isVisibleTo(dialog))
        self.assertIsNone(dialog.result_settings)
        self.assertEqual(self.library.bindings(), bindings)
        self.assertTrue(panel.a_use.isEnabled())
        self.assertEqual(self.backend.requests, [])

    def test_pocket_setup_unlocks_save_for_the_selected_imported_voice(self):
        readiness = self.enterContext(pocket_model_readiness(False))
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        self.select(dialog, "donor", source="character:rhiannon")
        before = self.library.bindings()
        group = dialog.voice_panel.current_group()
        selections = ((group, "character:rhiannon"),)
        dialog._capture_save(selections)
        with self.assertRaisesRegex(ValueError, "Add voice cloning to Pocket TTS"):
            dialog.remember_many(selections)
        self.assertEqual(self.library.bindings(), before)
        self.assertIsNone(dialog.result_settings)

        readiness.return_value = True
        dialog.pocket_setup.refresh()
        self.drain()
        self.assertEqual(dialog._selected_donor, "character:rhiannon")
        self.assertTrue(dialog.voice_panel.current_selection[0].pocket_voice_cloning)
        self.assertIsNone(dialog.result_settings)
        self.listen(dialog, original=True)
        self.save(dialog)
        narrator = initialize_voice_registry(
            dialog.result_settings, voice_library=self.library
        ).resolve("Narrator")
        self.assertEqual(narrator.source_character, "Rhiannon")
        self.assertEqual(
            narrator.references[0].read_bytes(),
            (self.manifest.parent / "references" / "rhiannon.wav").read_bytes(),
        )

    @pocket_model_readiness(True)
    def test_switching_sources_keeps_model_visible_and_preserves_capability(
        self,
    ):
        self.bind_narrator()
        settings = self.settings.updated(speech_backend="pocket-tts")
        dialog = self.editor(settings=settings)
        dialog.show()
        for mode, source in (
            ("donor", "character:centurion"),
            ("donor", "character:rhiannon"),
            ("preset", "preset:alba"),
            ("automatic", None),
        ):
            with self.subTest(mode=mode, source=source):
                self.select(dialog, mode, role="Aderyn", source=source)
                self.assertEqual(dialog._mode, mode)
                self.assertTrue(dialog.tts_model_label.isVisible())
                self.assertIs(dialog.settings_value, settings)
        self.assertEqual(self.backend.requests, [])

    def test_model_matches_actual_preview_plan_without_reloading_or_changing_current_voice(
        self,
    ):
        plan, group, _manifest = ambiguous_fixture(self.root / "model-preview")
        plan = replace(plan, synthesis_model="selected-preview-model.gguf")
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        self.service.backend_factory = Mock(return_value=self.backend)
        dialog.set_voice_context(plan, character=group.character)
        self.drain()
        dialog.show()
        self.application.processEvents()
        panel = dialog.voice_panel
        self.assertEqual(panel.current_selection[0], plan)
        self.assertEqual(dialog.phrase_title.text(), "Preview phrase")
        self.assertIs(dialog.phrase_title.buddy(), panel.preview_text)
        self.assertEqual(dialog.tts_model_label.text(), "selected-preview-model.gguf")
        self.assertIn(
            "Model: selected-preview-model.gguf",
            dialog.tts_model_label.toolTip(),
        )
        self.assertIs(dialog.tts_model_label.parentWidget(), panel.phrase_box)
        self.assertEqual(dialog.phrase_title.x(), panel.preview_text.x())
        self.assertLess(
            dialog.phrase_title.geometry().right(), dialog.tts_model_label.x()
        )
        self.assertLess(
            dialog.tts_model_label.geometry().bottom(), panel.preview_text.y()
        )
        self.assertLess(
            panel.preview_text.geometry().right(), panel.game_phrase_button.x()
        )
        self.assertEqual(
            panel.game_phrase_button.geometry().top(), panel.preview_text.y()
        )
        self.assertEqual(panel.game_phrase_button.height(), panel.preview_text.height())
        self.backend.name = plan.synthesis_backend
        self.listen(dialog)
        self.assertEqual(
            self.service.backend_factory.call_args.args[0], plan.synthesis_backend
        )
        self.assertEqual(
            self.service.backend_factory.call_args.kwargs["model_name"],
            plan.synthesis_model,
        )
        panel.preview_text.setPlainText("Keep my comparison phrase.")
        self.drain()
        selected, donor = panel.current_selection, dialog._selected_character
        current, dirty, bindings = (
            panel._current_voice,
            dialog._settings_dirty,
            self.library.bindings(),
        )
        requests = len(self.backend.requests)
        self.importer.reset_mock()
        dialog._update()
        dialog._update()
        self.assertEqual(panel.current_selection, selected)
        self.assertEqual(panel._current_voice, current)
        self.assertEqual(dialog._selected_character, donor)
        self.assertEqual(panel.preview_text.toPlainText(), "Keep my comparison phrase.")
        self.assertEqual(dialog._settings_dirty, dirty)
        self.assertEqual(self.library.bindings(), bindings)
        self.assertEqual(len(self.backend.requests), requests)
        self.importer.open_game_voice_references.assert_not_called()
        self.importer.narrator_characters.assert_not_called()

    @pocket_model_readiness(True)
    def test_model_follows_new_source_context_and_pocket_cloning_configuration(self):
        plan, group, _manifest = ambiguous_fixture(self.root / "model-context")
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        dialog.set_voice_context(
            replace(plan, synthesis_model="story-model.gguf"), character=group.character
        )
        self.drain()
        self.assertIn("story-model.gguf", dialog.tts_model_label.text())
        self.select(dialog, "preset", role=group.character, source="preset:alba")
        selected_plan = dialog.voice_panel.current_selection[0]
        self.assertEqual(selected_plan.synthesis_backend, "pocket-tts")
        self.assertFalse(selected_plan.pocket_voice_cloning)
        self.assertIn("Pocket TTS preset-only", dialog.tts_model_label.text())
        self.assertNotIn("story-model", dialog.tts_model_label.toolTip())
        self.select(dialog, "automatic", role=group.character)
        self.assertFalse(dialog.voice_panel.a_use.isEnabled())
        self.assertIn("Pocket TTS with voice cloning", dialog.tts_model_label.text())
        self.assertEqual(self.backend.requests, [])

    def test_loading_uses_resolved_model_and_preserves_known_installation(self):
        installation = self.root / "installed-game"
        self.importer.selected_installation_root.return_value = installation
        dialog = self.editor(
            settings=self.settings.updated(tts_model="configured-model.gguf")
        )
        plan, group, _manifest = ambiguous_fixture(self.root / "loading-model")
        dialog.set_voice_context(
            replace(plan, synthesis_model="story-model.gguf"), character=group.character
        )
        self.drain()
        dialog.show()
        dialog.discover()
        self.assertTrue(dialog.runner.active)
        self.assertEqual(dialog._installation_root, installation)
        self.assertFalse(dialog.voice_panel.isHidden())
        self.assertTrue(dialog.tts_model_label.isVisible())
        self.assertIn("story-model", dialog.tts_model_label.toolTip())
        self.assertFalse(dialog.voice_heading.isEnabled())
        self.drain()
        self.assertEqual(dialog._installation_root, installation)
        self.importer.narrator_characters.assert_called_with(dialog.cancellation, None)
        self.assertIn("No voiced characters", dialog.status.text())

    def test_empty_story_candidates_keep_source_choices_available(self):
        plan, group, _manifest = ambiguous_fixture(self.root / "story")
        empty = replace(
            group, candidates=(), candidate_inventory=(), narrator_candidate=None
        )
        dialog = self.editor()
        dialog.set_voice_context(
            replace(plan, groups=(empty,)), character=group.character
        )
        self.drain()
        self.assertTrue(dialog.voice_panel.isHidden())
        self.assertTrue(dialog.voice_heading.isEnabled())

    def test_discovery_uses_donor_speaker_identity_and_cancellation(self):
        manifest = write_player_candidate_manifest(
            self.root / "game", "a" * 64, admission_policy="audio-only"
        )
        document = json.loads(manifest.read_text())
        for voice in document["voices"]:
            if voice.get("references"):
                (manifest.parent / voice["references"][0]).write_bytes(
                    clean_wav_bytes()
                )
        # Keep evidence checksums tied to the actual usable bytes.
        for variant in document["vntts.player.voice_candidates"]["variants"]:
            source = next(
                voice
                for voice in document["voices"]
                if voice["character"] == variant["voice_character"]
            )
            variant["reference_sha256"] = sha256_file(
                manifest.parent / source["references"][0]
            )
        manifest.write_text(json.dumps(document))
        self.importer.narrator_characters.return_value = ("Rhiannon",)
        self.importer.open_game_voice_references.return_value = manifest
        dialog = self.editor(settings=self.settings.updated(voice_manifest=None))
        self.select(dialog, "donor", source="character:rhiannon")
        group = dialog.voice_panel.current_group()
        candidate = group.candidate_inventory[0]
        registry = CharacterVoiceRegistry.from_file(manifest)
        voice = registry.resolve_source(candidate.source_id)
        self.assertEqual(candidate.source_speaker, voice.speaker)
        self.assertEqual(
            candidate.source_character, voice.source_character or voice.character
        )

    def test_recovery_context_and_quoted_role_identity_are_preserved(self):
        dialog = self.editor(wait_for_initial_role=False)
        dialog.set_voice_context(roles=('"Aderyn"', "Aderyn"), character="Aderyn")
        dialog.set_recovery_context("Aderyn", resume_live=True)
        self.drain()
        self.assertEqual(dialog._mode, "donor")
        self.assertIsNone(dialog._selected_donor)
        self.assertEqual(
            sum(
                dialog.role.item(index).text() == "Aderyn"
                for index in range(dialog.role.count())
            ),
            1,
        )
        self.assertIn("paused", dialog.context_note.text())
        self.assertEqual(dialog.cancel_button.text(), "Back")

    def new_service(self):
        self.service = VoiceAuditionPreviewService(
            self.root / "previews",
            backend_factory=lambda *_args, **_kwargs: self.backend,
        )
        self.addCleanup(self.service.close)

    def bind_narrator(self):
        return bind_voice_library_selection(
            self.settings,
            self.manifest,
            "character:rhiannon",
            "Rhiannon",
            root=self.library.root,
        )

    def test_local_recording_can_be_reassigned_offline_without_saving_a_temporary_catalog(
        self,
    ):
        self.bind_narrator()
        original = self.library.binding("Narrator")
        self.importer.narrator_characters.side_effect = OSError("Game not installed")
        dialog = self.editor(settings=self.settings.updated(voice_manifest=None))
        dialog.select_role("Shopkeeper")
        self.drain()
        dialog._open_voice_menu()
        self.drain()
        self.assertFalse(dialog.find_game_voices.isHidden())
        self.select(dialog, "donor", role="Shopkeeper", source="character:rhiannon")
        self.listen(dialog, original=True)
        self.save(dialog)
        self.assertIsNone(dialog.result_settings.voice_manifest)
        self.assertEqual(
            self.library.binding("Shopkeeper").source_sha256s, original.source_sha256s
        )
        self.assertEqual(self.library.binding("Narrator"), original)
        self.importer.open_game_voice_references.assert_not_called()

    def test_browsing_voice_menu_preserves_preset_and_only_checks_cached_voices(
        self,
    ):
        self.library.select(
            "Narrator", route="voice", source_id="preset:marius", method="manual"
        )
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        self.assertEqual(dialog._mode, "preset")
        self.assertTrue(dialog.voice_panel.a_original.isHidden())
        self.assertTrue(dialog.voice_panel.candidate_text.isHidden())
        self.assertTrue(dialog.voice_panel.game_phrase_button.isHidden())
        selection = dialog.voice_panel.current_selection
        dialog._open_voice_menu()
        self.drain()
        self.importer.narrator_characters.assert_called_once_with(
            dialog.cancellation, None, cached_only=True
        )
        self.assertFalse(dialog.find_game_voices.isHidden())
        self.assertIsNone(dialog._selected_donor)
        self.importer.narrator_characters.return_value = ("Everecho",)
        dialog.find_game_voices.click()
        self.drain()
        self.importer.narrator_characters.assert_called_with(dialog.cancellation, None)
        self.assertIn("Everecho", dialog._donor_choices.values())
        self.assertTrue(dialog.find_game_voices.isHidden())
        dialog.voice_menu.close()
        self.assertEqual(dialog.voice_panel.current_selection, selection)
        self.assertEqual(dialog._selected_preset, "preset:marius")
        self.assertFalse(dialog._settings_dirty)
        self.assertFalse(dialog.voice_panel.a_use.isEnabled())

    def test_narrator_uses_library_bytes_when_original_reference_was_removed(self):
        self.bind_narrator()
        expected = (self.manifest.parent / "references" / "rhiannon.wav").read_bytes()
        (self.manifest.parent / "references" / "rhiannon.wav").unlink()
        dialog = self.editor()
        self.select(dialog, "narrator", role="Aderyn")
        self.listen(dialog, original=True)
        self.assertEqual(self.player.play_bytes.call_args.args[0], expected)
        self.assertIsNone(self.library.binding("Aderyn"))
        self.save(dialog)
        self.assertEqual(self.library.binding("Aderyn").route, "narrator")

    def test_narrator_binding_changed_during_render_is_not_played(self):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "narrator", role="Aderyn")
        dialog.voice_panel.a_play.click()
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        self.drain()
        self.player.play_bytes.assert_not_called()
        self.assertIn("Narrator voice changed", dialog.voice_panel.status.toPlainText())
        self.assertTrue(dialog.voice_panel.a_use.isEnabled())

    def test_narrator_library_reference_changed_during_render_is_not_played(self):
        self.bind_narrator()
        dialog = self.editor()
        self.select(dialog, "narrator", role="Aderyn")
        dialog.voice_panel.a_play.click()
        reference = self.library.resolve_source_paths("Narrator")[0]
        reference.write_bytes(clean_wav_bytes(amplitude=0.37))
        self.drain()
        self.player.play_bytes.assert_not_called()
        self.assertTrue(dialog.voice_panel.a_use.isEnabled())

    @pocket_model_readiness(False)
    def test_pocket_saved_narrator_requires_capability_for_audio_and_preserves_binding(
        self,
    ):
        self.bind_narrator()
        before = self.library.binding("Narrator")
        dialog = self.editor(
            settings=self.settings.updated(speech_backend="pocket-tts")
        )
        self.select(dialog, "narrator", role="Aderyn")
        self.assertIn("Settings > Models", dialog.status.text())
        self.assertFalse(dialog.voice_panel.a_play.isVisibleTo(dialog))
        self.assertEqual(self.library.binding("Narrator"), before)
        self.assertEqual(self.backend.requests, [])

    def test_unaccepted_xtts_shows_engine_guidance(self):
        dialog = self.editor(
            settings=self.settings.updated(
                speech_backend="coqui-xtts", xtts_terms_accepted=False
            )
        )
        self.select(dialog, "donor", source="character:rhiannon")
        self.assertIn("XTTS", dialog.status.text())
        self.assertFalse(dialog.voice_panel.a_play.isEnabled())
        self.assertEqual(len(dialog._preset_choices), 0)
        self.assertEqual(self.backend.requests, [])

    def test_editor_draft_preserves_previous_accepted_editor_save(self):
        from vntts.voice_library import VoiceBindingDraft

        self.library.select("Aderyn", route="voice", source_id="preset:marius")
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        first = self.editor()
        self.select(first, "donor", role="Aderyn", source="character:rhiannon")
        self.listen(first, original=True)
        self.save(first)
        accepted_binding = self.library.binding("Aderyn")
        self.new_service()
        second = self.editor()
        second.voice_draft = VoiceBindingDraft()
        self.select(second, "donor", source="character:centurion")
        self.listen(second, original=True)
        self.save(second)
        self.assertTrue(second.voice_draft)
        self.assertEqual(self.library.binding("Aderyn"), accepted_binding)
        self.assertEqual(self.library.binding("Narrator").source_id, "preset:alba")

    def test_cancel_discards_late_discovery_and_preserves_current_bindings(self):
        dialog = self.editor()
        dialog.discover(Path("/temporary-new-game-folder"))
        cancel = dialog.cancellation
        dialog.reject()
        self.assertTrue(cancel.is_set())
        self.assertFalse(dialog._closed)
        self.drain()
        self.assertTrue(dialog._closed)
        self.assertEqual(self.library.bindings(), ())

    def test_offline_pocket_variant_keeps_its_model_and_checks_its_own_assets(self):
        small = "english_18m_2026-10"
        settings = self.settings.updated(
            tts_model="custom-live.gguf",
            offline_speech_backend="pocket-tts",
            offline_tts_model=small,
        )
        with patch(
            "vntts.model_download_ui.ModelSetup.ready_models",
            return_value={"pocket-tts": "Pocket TTS"},
        ):
            dialog = GameNarratorDialog(
                settings,
                importer=self.importer,
                preview_service=self.service,
                thread_pool=self.pool,
                player=self.player,
                voice_library=self.library,
            )
            self.addCleanup(self.close_editor, dialog)
            self.assertEqual(dialog.settings_value.tts_model, small)
            self.assertEqual(dialog.pocket_setup.model_name, small)
            self.assertFalse(dialog._engine_available())
            with patch.object(
                dialog.model_setup,
                "ready_models",
                return_value={small: "Pocket TTS 18M"},
            ):
                self.assertTrue(dialog._engine_available())
            self.assertEqual(settings.tts_model, "custom-live.gguf")
            self.assertEqual(settings.speech_backend, "moss-tts")

    def test_offline_engine_selection_is_scoped_to_the_editor(self):
        settings = self.settings.updated(
            tts_model="live-model",
            offline_speech_backend="qwen-tts",
            offline_tts_model="offline-model",
        )
        dialog = GameNarratorDialog(
            settings,
            importer=self.importer,
            preview_service=self.service,
            thread_pool=self.pool,
            player=self.player,
            voice_library=self.library,
        )
        self.addCleanup(self.close_editor, dialog)
        self.assertEqual(dialog.settings_value.speech_backend, "qwen-tts")
        self.assertIsNone(dialog.settings_value.tts_model)
        self.assertEqual(dialog.settings_value.tts_profile, "stable")
        self.assertEqual(settings.speech_backend, "moss-tts")
        self.assertEqual(settings.tts_model, "live-model")
        dialog.show()
        self.application.processEvents()
        self.assertTrue(dialog.tts_model_label.isVisible())
        self.assertIn("Qwen", dialog.tts_model_label.text())
        self.assertNotIn("live-model", dialog.tts_model_label.toolTip())
        self.assertNotIn("offline-model", dialog.tts_model_label.toolTip())
        self.assertEqual(self.backend.requests, [])

    def test_imported_alias_preview_identity_uses_authoritative_source_character(self):
        document = json.loads(self.manifest.read_text())
        document["voices"][0]["vntts.source_character"] = "Original donor"
        self.manifest.write_text(json.dumps(document))
        plan = narrator_preview_plan(
            self.settings, self.manifest, "character:rhiannon", "Hello."
        )
        candidate = plan.groups[0].candidates[0]
        self.assertEqual(candidate.source_character, "Original donor")
        self.service.reference_audio(plan, plan.groups[0], candidate.source_id)

    def test_voice_picker_saves_one_library_binding_without_a_manifest_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.narrator_manifest(root / "voices")
            library = VoiceLibrary(root / "library")

            saved = bind_voice_library_selection(
                AppSettings(voice_manifest=str(manifest)),
                manifest,
                "character:centurion",
                "Centurion",
                root=library.root,
            )

            self.assertEqual(saved.voice_manifest, str(manifest))
            self.assertEqual(len(library.resolve_source_paths("Narrator")), 1)
            registry = initialize_voice_registry(saved, voice_library=library)
            self.assertEqual(registry.resolve("Narrator").source_character, "Centurion")

    def test_original_snapshot_keeps_inspected_bytes_if_file_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.narrator_manifest(root)
            with patch("vntts.support.record_game_import") as record:
                original = load_original_reference(manifest, "character:centurion")
            self.assertEqual(record.call_args.args, ("original-reference",))
            self.assertEqual(record.call_args.kwargs["duration_seconds"], 1.2)
            self.assertEqual(
                record.call_args.kwargs["reference_bytes"], len(original.payload)
            )
            self.assertEqual(
                record.call_args.kwargs["reference_sha256"], original.sha256
            )
            expected = original.path.read_bytes()
            original.path.write_bytes(clean_wav_bytes(seconds=0.06))
            self.assertEqual(original.payload, expected)
            self.assertNotEqual(original.sha256, sha256_file(original.path))
            self.assertEqual(original.duration_seconds, 1.2)
            self.assertEqual(original.rejection_reasons, ())

    def test_preview_checksum_disappearance_uses_value_error_boundary(self):
        with TemporaryDirectory() as directory:
            manifest = self.narrator_manifest(Path(directory))
            original_loader = CharacterVoiceRegistry.from_document

            def load_then_disappear(document, path):
                registry = original_loader(document, path)
                manifest.unlink()
                return registry

            with patch(
                "vntts.game_narrator.CharacterVoiceRegistry.from_document",
                side_effect=load_then_disappear,
            ):
                with self.assertRaises(ValueError) as raised:
                    narrator_preview_plan(
                        AppSettings(), manifest, "character:centurion", "Line."
                    )
            self.assertIsInstance(raised.exception.__cause__, FileNotFoundError)

    def test_preview_plan_binds_exact_reference_and_engine(self):
        with TemporaryDirectory() as directory:
            manifest = write_manifest(Path(directory))
            settings = AppSettings(speech_backend="moss-tts", tts_profile="natural")
            plan = narrator_preview_plan(
                settings, manifest, "character:centurion", "Hello."
            )
            self.assertEqual(plan.synthesis_backend, "moss-tts")
            self.assertEqual(plan.synthesis_profile, "natural")
            self.assertEqual(plan.groups[0].candidates[0].source_character, "Centurion")

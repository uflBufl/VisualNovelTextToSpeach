import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from tests.pocket_model_fixtures import installed_speech_models, pocket_model_readiness

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
    QMessageBox,
    QPushButton,
)

from tests.pregeneration.job_fixtures import (  # noqa: E402
    ambiguous_fixture,
    clean_wav_bytes,
    fixture,
)
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from vntts.dashboard_ui import ControlDashboard  # noqa: E402
from vntts.document_identity import sha256_file  # noqa: E402
from vntts.game_content_importer import Reverse1999GameImporter  # noqa: E402
from vntts.pregeneration.jobs.pack import OfflinePreparationChanges  # noqa: E402
from vntts.pregeneration.jobs.setup import (  # noqa: E402
    ContentDiscovery,
    GenerationResourceEstimate,
    PregenerationJobStore,
)
from vntts.pregeneration.jobs.voices import VoiceDecisionStore  # noqa: E402
from vntts.pregeneration.state import PreparationStage  # noqa: E402
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.role_portrait import role_portrait  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402


class VoicePlanOverviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.pocket_readiness = self.enterContext(pocket_model_readiness(True))
        self.enterContext(installed_speech_models())
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        plan, group, _manifest = ambiguous_fixture(self.root / "fixture")
        self.group = group
        self.plan = replace(
            plan,
            synthesis_backend="pocket-tts",
            pocket_voice_cloning=True,
            groups=(group,),
        )
        self.library = VoiceLibrary(self.root / "library")
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        self.pool = ManualThreadPool()
        self.dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery(()),
            job_store=PregenerationJobStore(self.root / "jobs"),
            voice_library=self.library,
            voice_decisions=VoiceDecisionStore(
                self.root / "decisions.json", voice_library=self.library
            ),
            importer=Reverse1999GameImporter(
                output_root=self.root / "imported",
                installation_file=self.root / "installation.json",
            ),
            audition_service=Mock(),
            preview_player=Mock(),
            thread_pool=self.pool,
        )
        self.addCleanup(self.dialog.deleteLater)
        self.addCleanup(self.dialog.previews.summary.close)

    def show_plan(self, groups=None):
        plan = replace(self.plan, groups=tuple(groups)) if groups else self.plan
        self.dialog._voice_plan = plan
        self.dialog._show_voice_confirmation(plan)
        return plan

    def row_values(self, row=0):
        card = self.dialog.voice_confirmation.routes.itemWidget(
            self.dialog.voice_confirmation.routes.item(row)
        )
        return tuple(
            label.text()
            for label in card.findChildren(QLabel)
            if label.isVisibleTo(card)
        )

    def saved_group(self, **changes):
        candidate = self.group.candidates[0]
        return replace(
            self.group,
            route="voice",
            resolution="saved-voice-assignment",
            source_id=candidate.source_id,
            source_character=candidate.source_character,
            reference_sha256s=candidate.reference_sha256s,
            **changes,
        )

    def test_story_narrator_picker_filters_short_nano_clips(self):
        references = Path(self.plan.voice_manifest).parent / "references"
        (references / "centurion.wav").write_bytes(clean_wav_bytes(seconds=5.000125))
        (references / "rhiannon.wav").write_bytes(clean_wav_bytes(seconds=5.0))

        plan = replace(self.plan, synthesis_backend="chatterbox-nano")
        ids = {choice.id for choice in self.dialog.narrator.choices(plan)}
        self.assertIn("character:centurion", ids)
        self.assertNotIn("character:rhiannon", ids)

        ids = {choice.id for choice in self.dialog.narrator.choices(self.plan)}
        self.assertIn("character:rhiannon", ids)

    def test_prepared_narrator_choices_match_the_catalog_without_reopening_it(self):
        from tests.story_fixtures import write_content
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.pregeneration.jobs.setup import inspect_story_index
        from vntts.voices import CharacterVoiceRegistry

        content = inspect_story_index(write_content(self.root / "story"))
        job = self.dialog.job_store.create_or_resume(content, ("story",))
        manifest = write_manifest(self.root / "voices")
        recordings = manifest.parent / "references"
        (recordings / "rhiannon.wav").write_bytes(clean_wav_bytes(seconds=5.0))
        (recordings / "centurion.wav").write_bytes(clean_wav_bytes(seconds=5.000125))
        plan = self.dialog.voice_plan_store.create(
            job, AppSettings(speech_backend="chatterbox-nano"), manifest_path=manifest
        )
        expected = self.dialog.narrator.choices(replace(plan, catalog=None))
        self.assertIn("character:centurion", {item.id for item in expected})
        self.assertNotIn("character:rhiannon", {item.id for item in expected})
        with patch.object(
            CharacterVoiceRegistry, "from_file", side_effect=AssertionError("reread")
        ):
            choices = self.dialog.narrator.choices(plan)
        self.assertEqual(choices, expected)
        self.dialog.narrator.set_choices(choices)
        combo = self.dialog.voice_confirmation.narrator_choice
        with patch.object(combo, "setItemText", wraps=combo.setItemText) as update:
            self.dialog.narrator.set_choices(choices)
            update.assert_not_called()
            changed = replace(choices[0], label="New label")
            self.dialog.narrator.set_choices((changed, *choices[1:]))
            update.assert_called_once_with(1, "New label")
        self.assertEqual(combo.itemText(1), "New label")
        self.dialog.narrator.set_choices(())
        self.assertEqual(combo.count(), 1)

    def test_inline_narrator_reuses_catalog_and_rejects_replaced_recording(self):
        from tests.story_fixtures import write_content
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.game_narrator import load_original_reference
        from vntts.pregeneration.jobs.setup import inspect_story_index
        from vntts.voices import CharacterVoiceRegistry

        content = inspect_story_index(write_content(self.root / "story"))
        job = self.dialog.job_store.create_or_resume(content, ("story",))
        audio = clean_wav_bytes(seconds=6)
        manifest = write_manifest(self.root / "voices", rhiannon=audio)
        plan = self.dialog.voice_plan_store.create(
            job, AppSettings(speech_backend="pocket-tts"), manifest_path=manifest
        )
        self.dialog._job = job
        self.dialog._voice_plan = plan
        source = "character:rhiannon"
        with (
            patch.object(CharacterVoiceRegistry, "from_file") as load,
            patch.object(self.dialog, "_replan_voice_choices") as replan,
        ):
            self.dialog._show_voice_confirmation(plan)
            combo = self.dialog.voice_confirmation.narrator_choice
            combo.setCurrentIndex(combo.findData(source))
            preview, group, _ = self.dialog.previews.narrator_request(
                self.dialog._voice_review()
            )
            self.assertIs(preview.prepared_registry(), plan.prepared_registry())
            original = load_original_reference(plan.voice_manifest, source, plan=plan)
            self.assertEqual(group.reference_sha256s, (original.sha256,))
            original.path.write_bytes(clean_wav_bytes(seconds=7))
            with self.assertRaisesRegex(ValueError, "reference changed"):
                load_original_reference(plan.voice_manifest, source, plan=plan)
            self.dialog._confirm_voice_plan()
            replan.assert_not_called()
            self.assertEqual(self.library.binding("Narrator").source_id, "preset:alba")
            original.path.write_bytes(original.payload)
            self.dialog._confirm_voice_plan()
            replan.assert_called_once_with()
            self.assertEqual(
                self.library.binding("Narrator").source_sha256s, (original.sha256,)
            )
            load.assert_not_called()

    def test_changed_catalog_pauses_narrator_preview_without_closing_review(self):
        self.library.select("Narrator", route="voice", source_id="character:centurion")
        plan = self.show_plan((self.saved_group(narrator_candidate=None),))
        self.assertEqual(
            self.dialog.voice_confirmation.narrator_choice.currentData(),
            "character:centurion",
        )
        manifest = Path(plan.voice_manifest)
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with patch.object(self.dialog.previews.summary, "play") as play:
            self.dialog._prepare_summary_previews()
            with self.assertLogs(
                "vntts.pregeneration.ui.confirmation_preview", level="ERROR"
            ):
                self.dialog.previews.play("narrator")
            play.assert_not_called()
        self.assertIn(
            "inventory changed", self.dialog.voice_confirmation.status.toPlainText()
        )
        self.assertTrue(self.dialog.workflow.awaiting_confirmation)

    def start_narrator_change(self):
        self.show_plan()
        choice = self.dialog.voice_confirmation.narrator_choice
        choice.setCurrentIndex(choice.findData("preset:marius"))
        with patch.object(self.dialog, "_queue_voice_plan") as queue:
            self.dialog.continue_button.click()
            queue.assert_called_once()
        self.assertEqual(self.library.binding("Narrator").source_id, "preset:marius")

    def test_cancelled_narrator_change_rolls_back_even_when_matching_succeeds(self):
        self.start_narrator_change()
        with patch.object(self.dialog, "reject") as reject:
            self.dialog.cancel_button.click()
            reject.assert_not_called()
            self.dialog._voice_plan_finished(self.plan, None)
            reject.assert_called_once()
        self.assertEqual(self.library.binding("Narrator").source_id, "preset:alba")

    def test_cancelled_story_refresh_cannot_undo_narrator_on_later_failure(self):
        self.host = QDialog()
        self.dialog.setParent(self.host, Qt.WindowType.Widget)
        self.start_narrator_change()
        self.assertTrue(self.dialog.workflow.request_refresh())
        self.dialog.cancel_button.click()
        self.dialog._stale_voice_job_finished(None, None)
        self.assertIsNone(self.dialog.workflow.stop_destination)
        self.assertEqual(self.library.binding("Narrator").source_id, "preset:marius")

        self.dialog.workflow.begin_matching()
        self.dialog._voice_plan_finished(None, ValueError("later failure"))
        self.assertEqual(self.library.binding("Narrator").source_id, "preset:marius")

    def test_failed_narrator_change_preserves_a_newer_editor_choice(self):
        self.start_narrator_change()
        peer = VoiceLibrary(self.root / "library")
        peer.select("Narrator", route="voice", source_id="preset:cosette")
        self.dialog._voice_plan_finished(None, ValueError("replan failed"))
        self.assertEqual(self.library.binding("Narrator").source_id, "preset:cosette")
        self.assertIn(
            "changed concurrently", self.dialog.progress_panel.resume_status.text()
        )

    def test_zonos_automatic_narrator_is_available_without_a_saved_recording(self):
        from vntts.voices import default_voice_choice_id

        self.library.clear("Narrator")
        self.dialog.settings = AppSettings(speech_backend="zonos3-mini")
        group = replace(
            self.group,
            route="narrator",
            source_id=default_voice_choice_id,
            source_character=None,
            source_speaker=None,
            reference_sha256s=(),
            narrator_candidate=None,
        )
        plan = replace(
            self.plan,
            synthesis_backend="zonos3-mini",
            synthesis_model=None,
            synthesis_profile="stable",
            groups=(group,),
        )
        self.dialog._show_voice_confirmation(plan)
        self.assertEqual(
            self.dialog.voice_confirmation.narrator_choice.currentData(),
            default_voice_choice_id,
        )
        self.assertEqual(
            self.dialog.voice_confirmation.narrator_choice.currentText(),
            "Automatic voice",
        )
        self.assertTrue(self.dialog.continue_button.isEnabled())
        self.assertIn(
            "Automatic voice", self.dialog.voice_confirmation.confirmed_narrator.text()
        )
        self.assertFalse(
            self.dialog.voice_confirmation.play_narrator_reference.isEnabled()
        )
        with (
            patch.object(
                self.dialog, "_voice_plan_completion_error", return_value=None
            ),
            patch.object(self.dialog, "_start_generation_input") as start,
        ):
            self.dialog._voice_plan_finished(plan, None)
        start.assert_called_once_with(plan)

    def test_voice_plan_appears_before_saved_audio_check_and_updates_in_place(self):
        job, prepared, _result, _items = fixture(self.root / "prepared")
        self.dialog._job = job
        changes = OfflinePreparationChanges(1, 1, 0, 0, 0, 0, 0, 0)
        self.dialog.generation.prepare = Mock(return_value=(prepared, changes))
        with patch.object(
            self.dialog.character_voices,
            "render_routes",
            wraps=self.dialog.character_voices.render_routes,
        ) as render:
            self.dialog._voice_plan_finished(self.plan, None)

            self.assertTrue(
                self.dialog.workflow.stage is PreparationStage.PREPARING_INPUTS
            )
            self.assertFalse(self.dialog.voice_confirmation.isHidden())
            self.assertFalse(self.dialog.continue_button.isEnabled())
            self.assertFalse(self.dialog.voice_confirmation.narrator_choice.isEnabled())
            self.assertFalse(
                self.dialog.voice_confirmation.edit_confirmed_narrator.isEnabled()
            )
            self.assertFalse(
                self.dialog.voice_confirmation.inspect_character_voice.isEnabled()
            )
            self.assertFalse(
                self.dialog.voice_confirmation.back_to_story_selection.isEnabled()
            )
            self.assertIn(
                "Checking saved audio",
                self.dialog.voice_confirmation.status.toPlainText(),
            )
            self.dialog.continue_button.click()
            self.dialog._confirm_voice_plan()
            self.assertFalse(self.dialog.workflow.stage is PreparationStage.GENERATING)
            self.assertEqual(len(self.pool.tasks), 1)
            self.dialog.voice_confirmation.routes.setCurrentRow(0)
            card = self.dialog.voice_confirmation.routes.itemWidget(
                self.dialog.voice_confirmation.routes.item(0)
            )

            self.pool.run_next()
            self.application.processEvents()

            self.assertFalse(
                self.dialog.workflow.stage is PreparationStage.PREPARING_INPUTS
            )
            self.assertIs(self.dialog.generation_input(), prepared)
            self.assertTrue(self.dialog.continue_button.isEnabled())
            self.assertTrue(self.dialog.voice_confirmation.narrator_choice.isEnabled())
            self.assertTrue(
                self.dialog.voice_confirmation.edit_confirmed_narrator.isEnabled()
            )
            self.assertTrue(
                self.dialog.voice_confirmation.inspect_character_voice.isEnabled()
            )
            self.assertTrue(
                self.dialog.voice_confirmation.back_to_story_selection.isEnabled()
            )
            estimate = [
                label.text()
                for label in self.dialog.voice_confirmation.generation_estimate.findChildren(
                    QLabel
                )
            ]
            self.assertIn("Saved recordings", estimate)
            self.assertIn("1 to reuse", estimate)
            self.assertNotIn(
                "Checking saved audio",
                self.dialog.voice_confirmation.status.toPlainText(),
            )
            self.assertIs(
                self.dialog.voice_confirmation.routes.itemWidget(
                    self.dialog.voice_confirmation.routes.item(0)
                ),
                card,
            )
            self.assertEqual(render.call_count, 1)
            self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(
                self.dialog.voice_confirmation.narrator_choice.findData("preset:marius")
            )
            self.assertEqual(render.call_count, 2)
            self.assertIn("Marius", self.row_values()[1])
            self.assertEqual(self.dialog.continue_button.text(), "Apply voice changes")

    def test_cancel_during_visible_voice_plan_waits_for_input_and_closes(self):
        job, prepared, _result, _items = fixture(self.root / "prepared")
        self.dialog._job = job
        self.dialog.generation.prepare = Mock(
            return_value=(
                prepared,
                OfflinePreparationChanges(1, 1, 0, 0, 0, 0, 0, 0),
            )
        )
        self.dialog._voice_plan_finished(self.plan, None)
        self.assertEqual(self.dialog.cancel_button.text(), "Cancel preparation")
        with patch.object(self.dialog, "reject") as reject:
            self.dialog.cancel_button.click()
            self.assertTrue(self.dialog.voice_cancel_event.is_set())
            self.assertFalse(self.dialog.cancel_button.isEnabled())
            self.assertIn(
                "Cancelling", self.dialog.voice_confirmation.status.toPlainText()
            )
            reject.assert_not_called()

            self.pool.run_next()
            self.application.processEvents()

            reject.assert_called_once()
            self.assertIsNone(self.dialog.generation_input())
            self.assertFalse(self.dialog.workflow.stage is PreparationStage.GENERATING)

    def test_unavailable_voice_choices_cannot_enable_generation_after_input_check(self):
        job, prepared, _result, _items = fixture(self.root / "prepared")
        self.dialog._job = job
        self.dialog.generation.prepare = Mock(
            return_value=(
                prepared,
                OfflinePreparationChanges(1, 1, 0, 0, 0, 0, 0, 0),
            )
        )
        with patch.object(
            self.dialog.narrator,
            "choices",
            side_effect=ValueError("Voice is unavailable"),
        ):
            self.dialog._voice_plan_finished(self.plan, None)
            self.assertTrue(
                self.dialog.workflow.stage is PreparationStage.PREPARING_INPUTS
            )
            self.assertFalse(self.dialog.continue_button.isEnabled())

            self.pool.run_next()
            self.application.processEvents()

            self.assertFalse(self.dialog.workflow.awaiting_confirmation)
            self.assertTrue(self.dialog.voice_confirmation.isHidden())
            self.assertEqual(self.dialog.continue_button.text(), "Retry voice matching")
            self.assertFalse(self.dialog.workflow.stage is PreparationStage.GENERATING)

    def test_imported_voice_names_remain_distinct_in_confirmation(self):
        for name in ("Zuzanna", "Everecho"):
            with self.subTest(name=name):
                group = replace(
                    self.saved_group(),
                    source_character=f"Player candidate {name} abcdef123456",
                )
                self.show_plan((group,))
                self.assertIn(name, self.row_values()[1])
                self.assertNotIn("abcdef123456", self.row_values()[1])
                self.assertNotEqual(self.row_values()[1], "Game voice")

    def test_routine_routes_do_not_repeat_summary_or_assignment_explanation(self):
        group = self.saved_group()
        self.show_plan((group,))
        self.assertTrue(self.dialog.voice_confirmation.route_summary.isHidden())
        details = self.dialog.voice_confirmation.route_details.text()
        self.assertIn(group.character, details)
        self.assertIn("reference recording", details)
        self.assertNotIn("Saved character voice assignment", details)
        self.show_plan((replace(group, resolution="automatic-character-match"),))
        self.assertNotIn(
            "Automatic character match",
            self.dialog.voice_confirmation.route_details.text(),
        )

    def test_narrator_only_plan_explains_absent_character_rows(self):
        plan = replace(self.plan, groups=(replace(self.group, character="Narrator"),))
        self.dialog._voice_plan = plan
        self.dialog._show_voice_confirmation(plan)
        self.assertEqual(self.dialog.voice_confirmation.routes.count(), 0)
        self.assertIn(
            "No character voices", self.dialog.voice_confirmation.routes_empty.text()
        )
        self.assertTrue(self.dialog.voice_confirmation.route_summary.isHidden())
        self.assertTrue(
            self.dialog.voice_confirmation.more_voice_actions_toggle.isHidden()
        )

    def test_narrator_reference_count_uses_the_narrator_not_previous_character(self):
        candidate = replace(self.group.candidates[0], reference_duration_seconds=12.5)
        self.library.select("Narrator", route="voice", source_id=candidate.source_id)
        group = replace(
            self.group,
            route="narrator",
            resolution="automatic-narrator-fallback",
            reference_sha256s=("a" * 64,) * 3,
            narrator_candidate=candidate,
        )
        self.show_plan((group,))
        details = self.dialog.voice_confirmation.route_details.text()
        self.assertIn("1 reference recording, 12.5 s", details)
        self.assertNotIn("3 reference", details)

    def test_pending_voice_routes_block_stale_editing_and_reenable_after_revert(self):
        group = self.saved_group()
        self.library.link_person(group.character, "Another name")
        self.show_plan(
            (
                group,
                replace(
                    group, group_id="other", character="Other", routing_role="Other"
                ),
            )
        )
        self.dialog.game_narrator_chooser = Mock()
        for control in ("narrator", "cloning"):
            with self.subTest(control=control):
                if control == "narrator":
                    self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(
                        self.dialog.voice_confirmation.narrator_choice.findData(
                            "preset:marius"
                        )
                    )
                else:
                    self.pocket_readiness.return_value = False
                    self.dialog._pocket_ready_changed(False)
                self.assertEqual(
                    self.dialog.continue_button.text(), "Apply voice changes"
                )
                self.assertIn(
                    "review character voices",
                    self.dialog.voice_confirmation.change_summary.text(),
                )
                self.dialog.voice_confirmation.routes.setCurrentRow(1)
                self.dialog.voice_confirmation.routes.setCurrentRow(0)
                self.dialog.voice_confirmation.routes.setCurrentRow(
                    next(
                        row
                        for row in range(self.dialog.voice_confirmation.routes.count())
                        if self.dialog.voice_confirmation.routes.item(row).data(
                            Qt.ItemDataRole.UserRole
                        )
                        == group.character
                    )
                )
                for action in (
                    self.dialog.voice_confirmation.inspect_character_voice,
                    self.dialog.voice_confirmation.link_identity,
                    self.dialog.voice_confirmation.unlink_identity,
                ):
                    self.assertFalse(action.isEnabled())
                aliases = self.library.person_aliases()
                with patch(
                    "vntts.pregeneration.ui.character_voices.QInputDialog.getItem"
                ) as picker:
                    self.dialog.character_voices.choose_voice()
                    self.dialog.voice_confirmation.routes.itemDoubleClicked.emit(
                        self.dialog.voice_confirmation.routes.currentItem()
                    )
                    self.dialog.character_voices.choose_voice()
                    self.dialog.character_voices.link_person()
                    self.dialog.character_voices.unlink_person()
                    picker.assert_not_called()
                self.assertEqual(self.library.person_aliases(), aliases)
                self.dialog.game_narrator_chooser.assert_not_called()
                if control == "narrator":
                    self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(
                        self.dialog.voice_confirmation.narrator_choice.findData(
                            "preset:alba"
                        )
                    )
                else:
                    self.pocket_readiness.return_value = True
                    self.dialog._pocket_ready_changed(True)
                self.assertEqual(self.dialog.continue_button.text(), "Generate audio")
                self.assertTrue(
                    self.dialog.voice_confirmation.inspect_character_voice.isEnabled()
                )
                self.assertTrue(
                    self.dialog.voice_confirmation.unlink_identity.isEnabled()
                )

    def test_character_without_candidates_opens_the_shared_editor(self):
        group = replace(
            self.saved_group(),
            candidate_inventory=(),
            candidates=(),
            narrator_candidate=None,
        )
        self.show_plan((group,))
        self.dialog.game_narrator_chooser = Mock(return_value=None)
        self.dialog.voice_confirmation.inspect_character_voice.click()
        self.dialog.game_narrator_chooser.assert_called_once_with(
            self.dialog.settings, self.dialog, character=group.character
        )
        self.assertTrue(self.dialog.workflow.awaiting_confirmation)
        self.assertTrue(self.dialog.continue_button.isEnabled())

    def test_editor_context_survives_deferred_initialization(self):
        from vntts.game_narrator_ui import GameNarratorDialog

        group = self.saved_group()
        plan = self.show_plan((group,))
        self.library.select(group.character, route="voice", source_id=group.source_id)
        importer = Mock()
        importer.selected_installation_root.return_value = None
        editor = GameNarratorDialog(
            self.dialog.settings,
            importer=importer,
            preview_service=Mock(),
            player=Mock(),
            thread_pool=ManualThreadPool(),
            voice_library=self.library,
        )
        self.addCleanup(editor.deleteLater)
        self.addCleanup(editor.voice_panel.shutdown)
        editor.set_voice_context(plan, character=group.character)
        self.application.processEvents()
        self.assertIs(editor._voice_context, plan)
        self.assertIs(
            editor._voice_context.prepared_registry(), editor._catalog_registry
        )
        self.assertEqual(editor.selected_role, group.character)
        self.assertFalse(editor.voice_panel.isHidden())
        selection = editor.voice_panel.current_selection
        self.assertIsNotNone(selection)
        self.assertEqual(selection[1].character, group.character)
        self.assertEqual(selection[2], group.source_id)
        importer.open_game_voice_references.assert_not_called()
        importer.narrator_characters.assert_not_called()

    def test_choice_uses_saved_binding_provenance(self):
        group = self.saved_group()
        for method, expected in (
            ("automatic", "automatic"),
            ("manual", "chosen by you"),
        ):
            with self.subTest(method=method):
                self.library.select(
                    group.routing_role or group.character,
                    route="voice",
                    source_id=group.source_id,
                    method=method,
                )
                self.show_plan((group,))
                self.assertEqual(self.row_values()[2], expected)

    def test_unknown_or_unrelated_binding_does_not_imply_manual_choice(self):
        group = self.saved_group()
        self.show_plan((group,))
        self.assertEqual(self.row_values()[2], "saved choice")

        self.library.select(
            group.routing_role or group.character,
            route="voice",
            source_id="preset:marius",
            method="manual",
        )
        self.show_plan((group,))
        self.assertEqual(self.row_values()[2], "saved choice")

        self.show_plan((replace(group, resolution="saved-player-decision"),))
        self.assertEqual(self.row_values()[2], "chosen by you")

    def test_alias_choice_uses_canonical_provenance(self):
        group = self.saved_group(
            character="Canonical person", routing_role="Story alias", variant_key="v1"
        )
        self.library.link_person(group.character, group.routing_role)
        self.library.select(
            group.character,
            route="voice",
            source_id=group.source_id,
            method="manual",
        )
        self.library.select(
            group.routing_role,
            route="voice",
            source_id=group.source_id,
            method="automatic",
        )
        self.show_plan((group,))
        self.assertEqual(self.row_values()[2], "automatic")

        self.library.select(
            group.routing_role,
            variant_key=group.variant_key,
            route="voice",
            source_id=group.source_id,
            method="manual",
        )
        self.show_plan((group,))
        self.assertEqual(self.row_values()[2], "chosen by you")

    def test_one_character_voice_applies_to_all_selected_story_lines(self):
        group = replace(
            self.saved_group(), line_ids=("story-one:line", "story-two:line")
        )
        self.show_plan((group,))
        self.assertEqual(self.dialog.voice_confirmation.routes.count(), 1)
        self.assertEqual(self.row_values()[3], "2")
        self.assertTrue(
            self.dialog.voice_confirmation.route_details.text().startswith(
                f"{group.character}: "
            )
        )
        self.dialog.game_narrator_chooser = Mock(return_value=None)
        self.dialog.character_voices.choose_voice()
        self.dialog.game_narrator_chooser.assert_called_once_with(
            self.dialog.settings, self.dialog, character=group.character
        )

    def test_open_editor_blocks_double_click_and_identity_changes(self):
        plan = self.show_plan((self.saved_group(),))
        panel = self.dialog.voice_confirmation
        self.dialog.game_narrator_chooser = Mock(return_value=None)
        self.dialog.set_voice_editor_open(True)
        with patch(
            "vntts.pregeneration.ui.character_voices.QInputDialog.getItem"
        ) as picker:
            self.assertFalse(panel.inspect_character_voice.isEnabled())
            panel.routes.itemDoubleClicked.emit(panel.routes.currentItem())
            self.dialog.character_voices.link_person()
            picker.assert_not_called()
        self.dialog.game_narrator_chooser.assert_not_called()
        self.assertIs(self.dialog.voice_plan(), plan)

        self.dialog.set_voice_editor_open(False)
        panel.routes.itemDoubleClicked.emit(panel.routes.currentItem())
        self.dialog.game_narrator_chooser.assert_called_once_with(
            self.dialog.settings, self.dialog, character=panel.selected_routing_role()
        )

    def test_standalone_character_editor_only_applies_accepted_settings(self):
        plan = self.show_plan((self.saved_group(),))
        panel = self.dialog.voice_confirmation
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog") as editor,
            patch.object(self.dialog, "apply_narrator_settings") as apply,
        ):
            modal = editor.return_value
            modal.exec.return_value = QDialog.DialogCode.Rejected
            panel.inspect_character_voice.click()
            editor.assert_called_once_with(
                self.dialog.settings,
                self.dialog,
                importer=self.dialog.importer,
                voice_library=self.library,
                model_setup=self.dialog.model_setup,
                defer_voice_context=True,
            )
            modal.set_voice_context.assert_called_once_with(
                plan, character=panel.selected_routing_role()
            )
            apply.assert_not_called()
            modal.exec.return_value = QDialog.DialogCode.Accepted
            modal.result_settings = self.dialog.settings
            panel.inspect_character_voice.click()
            apply.assert_called_once_with(self.dialog.settings, voice_changed=True)

    def test_declined_link_and_cancelled_unlink_leave_the_plan_and_names_intact(self):
        group = self.saved_group()
        plan = self.show_plan((group,))
        panel = self.dialog.voice_confirmation
        with (
            patch(
                "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
                return_value=("Other name", True),
            ) as picker,
            patch(
                "vntts.pregeneration.ui.character_voices.QMessageBox.question",
                return_value=QMessageBox.StandardButton.No,
            ) as confirm,
            patch.object(self.dialog, "_replan_voice_choices") as replan,
        ):
            panel.link_identity.click()
            confirm.assert_called_once()
            self.assertEqual(self.library.person_aliases(), {})
            self.library.link_person(group.character, "Other name")
            self.library.link_person(group.character, "Second name")
            aliases = self.library.person_aliases()
            self.dialog.character_voices.update_actions()
            self.assertTrue(panel.unlink_identity.isEnabled())
            picker.reset_mock()
            picker.return_value = ("othername", False)
            panel.unlink_identity.click()
            picker.assert_called_once()
            self.assertEqual(self.library.person_aliases(), aliases)
            self.assertIs(self.dialog.voice_plan(), plan)
            replan.assert_not_called()

    def test_failed_identity_write_keeps_review_available_for_retry(self):
        group = self.saved_group()
        plan = self.show_plan((group,))
        panel = self.dialog.voice_confirmation
        self.dialog.show()
        self.application.processEvents()
        with (
            patch(
                "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
                return_value=("Other name", True),
            ),
            patch(
                "vntts.pregeneration.ui.character_voices.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ),
            patch.object(self.dialog, "_replan_voice_choices") as replan,
        ):
            for operation, button in (
                ("link_person", panel.link_identity),
                ("unlink_person", panel.unlink_identity),
            ):
                if operation == "unlink_person":
                    self.library.link_person(group.character, "Other name")
                    self.dialog.character_voices.update_actions()
                aliases = self.library.person_aliases()
                with (
                    self.subTest(operation=operation),
                    patch.object(
                        self.library, operation, side_effect=OSError("read only")
                    ),
                    self.assertLogs(
                        "vntts.pregeneration.ui.character_voices", level="ERROR"
                    ),
                ):
                    self.assertTrue(button.isEnabled())
                    button.click()
                    self.application.processEvents()
                    self.assertTrue(panel.status.isVisibleTo(self.dialog))
                    self.assertIn("read only", panel.status.toPlainText())
                    self.assertEqual(self.library.person_aliases(), aliases)
                    self.assertIs(self.dialog.voice_plan(), plan)
                    replan.assert_not_called()
            panel.unlink_identity.click()
            replan.assert_called_once_with()
            self.assertEqual(self.library.person_aliases(), {})

    def test_canonical_row_can_unlink_its_other_name(self):
        group = self.saved_group()
        self.library.link_person(group.character, "Other name")
        self.show_plan((group,))
        self.dialog._replan_voice_choices = Mock()
        self.assertTrue(self.dialog.voice_confirmation.unlink_identity.isEnabled())
        self.assertFalse(self.dialog.voice_confirmation.link_identity.isEnabled())
        self.assertEqual(
            self.dialog.voice_confirmation.identity_suggestion.text(),
            "Linked names: othername",
        )
        self.dialog.voice_confirmation.unlink_identity.click()
        self.assertEqual(self.library.person_aliases(), {})
        self.dialog._replan_voice_choices.assert_called_once()

    def test_canonical_row_can_choose_which_name_to_unlink(self):
        group = self.saved_group()
        self.library.link_person(group.character, "Other name")
        self.library.link_person(group.character, "Second name")
        self.show_plan((group,))
        self.dialog._replan_voice_choices = Mock()
        with patch(
            "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
            return_value=("secondname", True),
        ):
            self.dialog.voice_confirmation.unlink_identity.click()
        self.assertEqual(set(self.library.person_aliases()), {"othername"})
        self.dialog._replan_voice_choices.assert_called_once()

    def test_direct_and_narrator_routes_stay_available_after_refresh(self):
        direct = self.saved_group()
        direct = replace(
            direct,
            character=direct.source_character,
            routing_role=direct.source_character,
            line_ids=("direct-1", "direct-2"),
        )
        fallback = replace(
            direct,
            group_id="f" * 64,
            character="Unknown character",
            routing_role="Unknown character",
            route="narrator",
            resolution="automatic-narrator-fallback",
            line_ids=("fallback",),
        )
        self.show_plan((direct, fallback))
        routes = self.dialog.voice_confirmation.routes
        self.assertEqual(routes.count(), 2)
        routes.setCurrentRow(0)
        self.assertEqual(
            routes.currentItem().data(int(Qt.ItemDataRole.UserRole) + 1),
            direct.group_id,
        )
        routes.setCurrentRow(1)
        self.dialog.character_voices.render_routes()
        self.assertEqual(routes.count(), 2)
        self.assertTrue(all(not routes.item(row).isHidden() for row in range(2)))
        self.assertEqual(
            routes.currentItem().data(int(Qt.ItemDataRole.UserRole) + 1),
            fallback.group_id,
        )
        self.assertTrue(
            self.dialog.voice_confirmation.inspect_character_voice.isEnabled()
        )
        self.assertEqual(
            self.dialog.voice_confirmation.route_details.text(),
            routes.currentItem().data(int(Qt.ItemDataRole.UserRole) + 3),
        )

    def _show_searchable_plan(self):
        automatic = replace(
            self.group,
            group_id="traveler",
            character="Traveler",
            routing_role="Traveler",
        )
        fallback = replace(
            automatic,
            group_id="guide",
            character="Guide",
            routing_role="Guide",
            route="narrator",
        )
        chosen = self.saved_group(
            group_id="visitor", character="Visitor", routing_role="Visitor"
        )
        return self.show_plan((chosen, automatic, fallback))

    def test_voice_filters_only_affect_the_list_and_keep_the_complete_generation_plan(
        self,
    ):
        dialog = self.dialog
        dialog._preparation_changes = OfflinePreparationChanges(3, 10, 0, 0, 0, 0, 0, 0)
        plan = self._show_searchable_plan()
        routes = dialog.voice_confirmation.routes
        self.assertIn(
            "Optional review for 1 role", dialog.voice_confirmation.route_summary.text()
        )
        self.assertFalse(dialog.voice_confirmation.route_summary.isHidden())
        self.assertTrue(dialog.continue_button.isEnabled())
        self.assertEqual(
            dialog.voice_confirmation._generation_values["To generate"][1].text(),
            "10 lines",
        )
        for value, expected in (
            ("narrator", {"Guide", "Traveler"}),
            ("needs-audition", {"Traveler"}),
            ("all", {"Traveler", "Guide", "Visitor"}),
        ):
            dialog.voice_confirmation.route_filter.setCurrentIndex(
                dialog.voice_confirmation.route_filter.findData(value)
            )
            shown = {
                routes.item(row).data(Qt.ItemDataRole.UserRole)
                for row in range(routes.count())
                if not routes.item(row).isHidden()
            }
            self.assertEqual(shown, expected)
        dialog.voice_confirmation.search.setText("gUiDe")
        self.assertEqual(dialog.voice_confirmation.selected_routing_role(), "Guide")
        self.assertIn(
            "Showing 1 of 3 roles", dialog.voice_confirmation.route_summary.text()
        )
        self.assertIn(
            "all selected stories", dialog.voice_confirmation.route_summary.text()
        )
        self.assertEqual(
            dialog.voice_confirmation._generation_values["To generate"][1].text(),
            "10 lines",
        )
        with patch.object(dialog, "_start_generation_input") as prepare:
            dialog.continue_button.click()
            prepare.assert_called_once_with(plan)

    def test_voice_search_targets_the_visible_role_and_never_activates_generate(self):
        dialog = self.dialog
        plan = self._show_searchable_plan()
        dialog.show()
        dialog.activateWindow()
        self.application.processEvents()
        dialog.continue_button.setDefault(True)
        pressed = Mock()
        dialog.continue_button.pressed.connect(pressed)
        search = dialog.voice_confirmation.search
        search.setFocus()
        search.setText(plan.groups[0].source_character.swapcase())
        self.assertEqual(dialog.voice_confirmation.selected_routing_role(), "Visitor")
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertTrue(dialog.voice_confirmation.routes.hasFocus())
        dialog.game_narrator_chooser = Mock(return_value=None)
        dialog.voice_confirmation.inspect_character_voice.click()
        dialog.game_narrator_chooser.assert_called_once_with(
            dialog.settings, dialog, character="Visitor"
        )
        search.setFocus()
        search.setText("No matches")
        self.assertTrue(dialog.voice_confirmation.no_matching_voices.isVisible())
        self.assertIsNone(dialog.voice_confirmation.routes.currentItem())
        self.assertFalse(dialog.voice_confirmation.inspect_character_voice.isEnabled())
        self.assertFalse(
            dialog.voice_confirmation.more_voice_actions_toggle.isEnabled()
        )
        self.assertTrue(dialog.continue_button.isEnabled())
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertTrue(search.hasFocus())
        pressed.assert_not_called()
        QTest.keyClick(search, Qt.Key.Key_Escape)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(search.text(), "")
        self.assertFalse(dialog.voice_confirmation.no_matching_voices.isVisible())
        self.assertTrue(dialog.voice_confirmation.inspect_character_voice.isEnabled())

    def test_voice_filter_survives_refresh_but_resets_for_another_job(self):
        dialog = self.dialog
        plan = self._show_searchable_plan()
        dialog.voice_confirmation.route_filter.setCurrentIndex(
            dialog.voice_confirmation.route_filter.findData("narrator")
        )
        dialog.voice_confirmation.search.setText("Guide")
        dialog.character_voices.render_routes()
        self.assertEqual(dialog.voice_confirmation.selected_routing_role(), "Guide")
        self.assertEqual(
            dialog.voice_confirmation.route_filter.currentData(), "narrator"
        )
        dialog._voice_plan = replace(plan, job_id="new-job")
        dialog.character_voices.render_routes()
        self.assertEqual(dialog.voice_confirmation.route_filter.currentData(), "all")
        self.assertEqual(dialog.voice_confirmation.search.text(), "")
        self.assertEqual(dialog.voice_confirmation.selected_routing_role(), "Traveler")
        self.assertFalse(dialog.voice_confirmation.routes.item(1).isHidden())

    def test_voice_edit_only_replaces_changed_cards_and_preserves_selection(self):
        dialog = self.dialog
        plan = self._show_searchable_plan()
        routes = dialog.voice_confirmation.routes
        dialog.voice_confirmation.search.setText("Visitor")
        selected = routes.currentItem()
        unchanged = routes.itemWidget(routes.item(0))
        buttons = dialog.voice_confirmation.preview_buttons.copy()
        replacement = replace(plan.groups[0], source_character="Another voice")
        updated = replace(plan, groups=(replacement, *plan.groups[1:]))
        with (
            patch.object(
                dialog.voice_confirmation,
                "_set_voice_route_card",
                wraps=dialog.voice_confirmation._set_voice_route_card,
            ) as build,
            patch.object(
                dialog.character_voices,
                "selection_labels",
                wraps=dialog.character_voices.selection_labels,
            ) as labels,
        ):
            dialog._show_voice_confirmation(updated)
            labels.assert_called_once()
            build.assert_called_once()
            self.assertIsNot(routes.currentItem(), selected)
            self.assertIs(routes.itemWidget(routes.item(0)), unchanged)
            self.assertEqual(
                dialog.voice_confirmation.selected_routing_role(), "Visitor"
            )
            self.assertEqual(dialog.voice_confirmation.search.text(), "Visitor")
            self.assertIn("Another voice", routes.currentItem().toolTip())
            self.assertIs(
                dialog.voice_confirmation.preview_buttons["guide"], buttons["guide"]
            )
            self.assertIsNot(
                dialog.voice_confirmation.preview_buttons["visitor"], buttons["visitor"]
            )
            dialog._show_voice_confirmation(updated)
            build.assert_called_once()
        dialog.voice_confirmation.search.clear()
        with patch.object(dialog.previews, "play") as play:
            buttons["guide"].click()
            self.assertEqual(dialog.voice_confirmation.selected_routing_role(), "Guide")
            play.assert_called_once_with("guide")

    def test_narrator_edit_keeps_direct_voice_and_updates_fallback_rows(self):
        dialog = self.dialog
        self._show_searchable_plan()
        buttons = dialog.voice_confirmation.preview_buttons.copy()
        dialog.voice_confirmation.narrator_choice.setCurrentIndex(
            dialog.voice_confirmation.narrator_choice.findData("preset:marius")
        )
        self.assertIs(
            dialog.voice_confirmation.preview_buttons["visitor"], buttons["visitor"]
        )
        for group_id in ("guide", "traveler"):
            self.assertIsNot(
                dialog.voice_confirmation.preview_buttons[group_id], buttons[group_id]
            )
            self.assertFalse(
                dialog.voice_confirmation.preview_buttons[group_id].isEnabled()
            )
        self.assertTrue(dialog.continue_button.isEnabled())
        self.assertEqual(dialog.continue_button.text(), "Apply voice changes")

    def test_keyboard_selection_updates_reference_details(self):
        first = self.saved_group()
        second = replace(
            first,
            group_id="f" * 64,
            character="Other role",
            routing_role="Other role",
            line_ids=("other-line",),
            resolution="known-character-voice",
            reference_sha256s=(),
        )
        self.show_plan((first, second))
        self.dialog.show()
        self.dialog.activateWindow()
        self.application.processEvents()
        self.dialog.voice_confirmation.routes.setCurrentRow(0)
        self.dialog.voice_confirmation.routes.setFocus()
        before = self.dialog.voice_confirmation.route_details.text()
        QTest.keyClick(self.dialog.voice_confirmation.routes, Qt.Key.Key_Down)
        self.assertEqual(self.dialog.voice_confirmation.routes.currentRow(), 1)
        self.assertEqual(
            self.dialog.voice_confirmation.route_details.text(),
            self.dialog.voice_confirmation.routes.currentItem().data(
                int(Qt.ItemDataRole.UserRole) + 3
            ),
        )
        self.assertNotEqual(self.dialog.voice_confirmation.route_details.text(), before)
        details = self.dialog.voice_confirmation.route_details
        self.dialog.voice_confirmation.more_voice_actions_toggle.click()
        self.application.processEvents()
        self.assertTrue(details.isVisible())
        self.dialog.voice_confirmation.routes.setFocus()
        for _ in range(30):
            QTest.keyClick(self.application.focusWidget(), Qt.Key.Key_Tab)
            if self.application.focusWidget() is details:
                break
        self.assertIs(self.application.focusWidget(), details)
        details.setSelection(0, len(details.text()))
        self.application.clipboard().clear()
        QTest.keySequence(details, QKeySequence(QKeySequence.StandardKey.Copy))
        self.assertEqual(self.application.clipboard().text(), details.text())
        QTest.keyClick(details, Qt.Key.Key_Tab)
        self.assertIsNot(self.application.focusWidget(), details)

    def test_card_mouse_selection_double_click_and_keyboard_preview(self):
        first = self.saved_group(character="First", routing_role="First")
        second = replace(
            first, group_id="second", character="Second", routing_role="Second"
        )
        self.show_plan((first, second))
        self.dialog.show()
        self.application.processEvents()
        self.dialog.game_narrator_chooser = Mock(return_value=None)
        self.dialog.voice_confirmation.inspect_character_voice.click()
        routes = self.dialog.voice_confirmation.routes
        second_item = routes.item(1)
        card = routes.itemWidget(second_item)
        label = card.findChildren(QLabel)[0]
        QTest.mouseClick(label, Qt.MouseButton.LeftButton)
        self.assertIs(routes.currentItem(), second_item)
        QTest.mouseDClick(label, Qt.MouseButton.LeftButton)
        self.assertEqual(
            self.dialog.game_narrator_chooser.call_args_list,
            [
                call(self.dialog.settings, self.dialog, character=first.character),
                call(self.dialog.settings, self.dialog, character=second.character),
            ],
        )
        button = self.dialog.voice_confirmation.preview_buttons[second.group_id]
        button.setFocus()
        with patch.object(self.dialog.previews, "play") as preview:
            QTest.keyClick(button, Qt.Key.Key_Space)
            preview.assert_called_once_with(second.group_id)

    def assert_voice_columns_aligned(self):
        routes = self.dialog.voice_confirmation.routes
        header = self.dialog.voice_confirmation.routes_header
        for row in range(routes.count()):
            card = routes.itemWidget(routes.item(row))
            for column in range(5):
                caption = header.layout().itemAtPosition(0, column).widget()
                cell = card.layout().itemAtPosition(0, column).widget()
                self.assertEqual(
                    caption.mapTo(self.dialog, caption.rect().center()).x(),
                    cell.mapTo(self.dialog, cell.rect().center()).x(),
                    (row, caption.text()),
                )

    def test_voice_columns_stay_aligned_with_narrow_and_missing_portraits(self):
        groups = []
        for width in (24, 64, 40):
            portrait = self.root / f"{width}.png"
            picture = QPixmap(width, 64)
            picture.fill()
            self.assertTrue(picture.save(str(portrait)))
            groups.append(
                self.saved_group(
                    group_id=str(width),
                    character=f"Role {width}",
                    routing_role=f"Role {width}",
                    portrait_image=str(portrait),
                    portrait_image_sha256=sha256_file(portrait),
                )
            )
        portrait.unlink()
        groups.append(
            self.saved_group(
                group_id="no-portrait",
                character="Unpictured role",
                routing_role="Unpictured role",
            )
        )
        self.show_plan(groups)
        self.dialog.show()
        self.addCleanup(self.dialog.close)
        for _ in range(3):
            self.application.processEvents()
        routes = self.dialog.voice_confirmation.routes
        self.assertEqual(routes.iconSize().width(), 34)
        for row in range(routes.count()):
            self.assertFalse(routes.item(row).icon().isNull())
            self.assertEqual(
                routes.item(row).icon().actualSize(routes.iconSize()), routes.iconSize()
            )
            self.assertLessEqual(routes.visualItemRect(routes.item(row)).height(), 50)
        self.assert_voice_columns_aligned()

    def test_compact_confirmation_keeps_list_and_actions_reachable(self):
        self.dialog._preparation_changes = OfflinePreparationChanges(
            85,
            118,
            2,
            0,
            0,
            11,
            0,
            0,
            resources=GenerationResourceEstimate(
                total_items=205,
                remaining_items=120,
                total_text_characters=2050,
                remaining_text_characters=1200,
                rough_audio_seconds=205,
                remaining_rough_audio_seconds=120,
                estimated_disk_bytes=10_000_000,
                remaining_disk_bytes=6_000_000,
            ),
        )
        groups = tuple(
            self.saved_group(
                group_id=str(index),
                character=f"Role {index}",
                routing_role=f"Role {index}",
            )
            for index in range(12)
        )
        self.show_plan(groups)
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        dashboard.embed_preparation(self.dialog)
        dashboard.resize(860, 560)
        dashboard.show()
        self.addCleanup(dashboard.close)
        for scale in (1, 2):
            font = self.dialog.font()
            font.setPointSizeF(font.pointSizeF() * scale)
            self.dialog.setFont(font)
            dashboard.resize(1800, 1200)
            self.application.processEvents()
            routes = self.dialog.voice_confirmation.routes
            ordinary_height = routes.visualItemRect(routes.item(0)).height()
            with self.subTest(scale=scale):
                dashboard.resize(620, 440)
                for _ in range(3):
                    self.application.processEvents()
                self.assertGreaterEqual(routes.viewport().height(), 4 * ordinary_height)
                self.assert_voice_columns_aligned()
                self.assertTrue(self.dialog.content_scroll.isHidden())
                self.assertTrue(self.dialog.cancel_button.isHidden())
                self.assertTrue(
                    self.dialog.voice_confirmation.back_to_story_selection.isEnabled()
                )
                for widget in (
                    routes,
                    self.dialog.voice_confirmation.inspect_character_voice,
                    self.dialog.continue_button,
                    self.dialog.voice_confirmation.back_to_story_selection,
                    *self.dialog.voice_confirmation.generation_estimate.findChildren(
                        QLabel
                    ),
                ):
                    self.assertTrue(widget.isVisible())
                    position = widget.mapTo(dashboard, widget.rect().topLeft())
                    self.assertTrue(dashboard.rect().contains(position))
                    self.assertTrue(
                        dashboard.rect().contains(
                            widget.mapTo(dashboard, widget.rect().bottomRight())
                        )
                    )
                    if isinstance(widget, QLabel):
                        self.assertGreaterEqual(
                            widget.height(), widget.heightForWidth(widget.width())
                        )

    def test_confirmation_is_hidden_when_another_phase_takes_over(self):
        transitions = (
            lambda: self.dialog._show_waiting_phase(
                "Planning", "Checking voices", "Cancel keeps the saved selection."
            ),
            lambda: self.dialog._show_voice_plan_error(
                ValueError("Voice is unavailable")
            ),
            lambda: self.dialog.sources._set_loading(True),
            lambda: self.dialog.sources.apply_discovery(ContentDiscovery(())),
        )
        for transition in transitions:
            self.show_plan((self.saved_group(),))
            transition()
            self.assertTrue(self.dialog.voice_confirmation.isHidden())

    def test_estimate_separates_work_counts_from_contextual_warnings(self):
        self.dialog._preparation_changes = OfflinePreparationChanges(
            reused=85,
            new=118,
            failed=2,
            live_fallbacks=3,
            omissions=1,
            original=11,
            replacement_candidates=5,
            preserved=12,
            resources=GenerationResourceEstimate(
                total_items=205,
                remaining_items=120,
                total_text_characters=2050,
                remaining_text_characters=1200,
                rough_audio_seconds=205,
                remaining_rough_audio_seconds=120,
                estimated_disk_bytes=10_000_000,
                remaining_disk_bytes=6_000_000,
            ),
        )
        self.dialog._voice_change_rows = (
            ("Voice changes", "Two voices require review"),
        )
        self.show_plan((self.saved_group(),))
        summary = self.dialog.voice_confirmation.change_summary.text()
        self.assertIn("Two voices", summary)
        for repeated_count in ("saved recordings", "120 lines", "previously failed"):
            self.assertNotIn(repeated_count, summary)
        estimate = [
            label.text()
            for label in self.dialog.voice_confirmation.generation_estimate.findChildren(
                QLabel
            )
        ]
        for expected in (
            "To generate",
            "120 lines",
            "Saved recordings",
            "85 to reuse",
            "Original game audio",
            "11 lines",
            "Additional storage",
            "About 6 MB",
        ):
            self.assertIn(expected, estimate)

    def test_reused_audio_does_not_claim_additional_wav_storage(self):
        self.dialog._preparation_changes = OfflinePreparationChanges(
            reused=85,
            new=0,
            failed=0,
            live_fallbacks=0,
            omissions=0,
            original=11,
            replacement_candidates=0,
            preserved=0,
            resources=GenerationResourceEstimate(
                total_items=85,
                remaining_items=0,
                total_text_characters=850,
                remaining_text_characters=0,
                rough_audio_seconds=85,
                remaining_rough_audio_seconds=0,
                estimated_disk_bytes=4_000_000,
                remaining_disk_bytes=0,
            ),
        )

        self.show_plan((self.saved_group(),))

        estimate = [
            label.text()
            for label in self.dialog.voice_confirmation.generation_estimate.findChildren(
                QLabel
            )
        ]
        self.assertIn("0 lines", estimate)
        self.assertIn("No new WAVs", estimate)
        self.assertTrue(self.dialog.voice_confirmation.change_summary.isHidden())

    def test_long_voice_rows_fit_compact_and_large_font_then_shrink_when_widened(self):
        first = self.saved_group(
            character="A character with a very long name in the selected story " * 3,
            routing_role="A long story role",
        )
        first = replace(
            first,
            source_character="A game reference with a long descriptive name " * 3,
        )
        second = replace(
            first,
            group_id="f" * 64,
            character="Another character with an equally long display name " * 3,
            routing_role="Another long story role",
            line_ids=("other-line",),
            route="narrator",
            resolution="automatic-narrator-fallback",
        )
        self.show_plan((first, second))
        self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(
            self.dialog.voice_confirmation.narrator_choice.findData(
                "character:centurion"
            )
        )
        self.assertEqual(self.row_values(1)[1], "Narrator (Centurion)")
        self.dialog.previews.target = first.group_id
        self.dialog.previews.show_status(
            "Preview unavailable: the selected voice reference could not be loaded. "
            * 3
        )
        self.dialog.resize(620, 440)
        self.dialog.show()
        self.application.processEvents()

        def fitted_row_heights():
            routes = self.dialog.voice_confirmation.routes
            heights = []
            for row in range(routes.count()):
                item = routes.item(row)
                card = routes.itemWidget(item)
                allocated = routes.visualItemRect(item).height()
                self.assertGreaterEqual(allocated, card.height())
                labels = [
                    label for label in card.findChildren(QLabel) if label.isVisible()
                ]
                button = card.findChild(QPushButton, "voice_preview_button")
                self.assertIsNotNone(button)
                bounds = []
                for widget in (*labels, button):
                    rect = widget.rect().translated(
                        widget.mapTo(card, widget.rect().topLeft())
                    )
                    self.assertTrue(card.rect().contains(rect))
                    self.assertTrue(
                        widget.parentWidget().rect().contains(widget.geometry())
                    )
                    for other in bounds:
                        self.assertFalse(rect.intersects(other))
                    bounds.append(rect)
                    if isinstance(widget, QLabel):
                        self.assertGreaterEqual(
                            widget.height(),
                            widget.heightForWidth(widget.width()),
                            widget.text(),
                        )
                heights.append(allocated)
            for label in self.dialog.voice_confirmation.routes_header.findChildren(
                QLabel
            ):
                self.assertGreaterEqual(
                    label.height(), label.heightForWidth(label.width()), label.text()
                )
            return heights

        fitted_row_heights()
        font = self.dialog.font()
        font.setPointSizeF(font.pointSizeF() * 2)
        self.dialog.setFont(font)
        self.application.processEvents()
        compact_heights = fitted_row_heights()
        compact_width = self.dialog.voice_confirmation.routes.viewport().width()

        self.dialog.resize(1040, 760)
        self.application.processEvents()
        wide_heights = fitted_row_heights()
        self.assertTrue(
            all(
                wide <= compact
                for wide, compact in zip(wide_heights, compact_heights, strict=True)
            )
        )
        self.assertTrue(
            any(
                wide < compact
                for wide, compact in zip(wide_heights, compact_heights, strict=True)
            ),
            f"Widths {compact_width} -> {self.dialog.voice_confirmation.routes.viewport().width()}; "
            f"row heights {compact_heights} -> {wide_heights}",
        )

    def test_narrator_draft_does_not_claim_old_references(self):
        group = replace(
            self.group,
            route="narrator",
            resolution="automatic-narrator-fallback",
            reference_sha256s=("a" * 64,) * 3,
        )
        self.show_plan((group,))
        self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(
            self.dialog.voice_confirmation.narrator_choice.findData("preset:marius")
        )
        self.assertIn("Marius", self.row_values()[1])
        details = self.dialog.voice_confirmation.routes.item(0).data(
            int(Qt.ItemDataRole.UserRole) + 3
        )
        self.assertEqual(details, group.character)
        self.assertIn(
            "Apply these changes", self.dialog.voice_confirmation.change_summary.text()
        )
        self.assertNotIn("3 reference", details)
        self.assertEqual(self.dialog.continue_button.text(), "Apply voice changes")

    def test_review_is_optional_and_names_current_narrator(self):
        self.show_plan()
        self.assertIn("Alba", self.row_values()[1])
        self.assertIn("automatic", self.row_values()[2])
        self.assertIn("optional", self.row_values()[2])
        self.assertTrue(self.dialog.continue_button.isEnabled())
        self.assertEqual(self.row_values()[3], str(len(self.group.line_ids)))

    def test_review_only_plan_requests_missing_narrator_before_preparing_audio(self):
        self.library.clear("Narrator")
        self.dialog.settings = AppSettings(speech_backend="moss-tts")
        plan = replace(self.plan, synthesis_backend="moss-tts")
        self.assertEqual(plan.groups[0].route, "needs-audition")
        with patch.object(self.dialog, "_start_generation_input") as start:
            self.dialog._voice_plan_finished(plan, None)
        start.assert_not_called()
        self.assertTrue(self.dialog.workflow.awaiting_confirmation)
        self.assertFalse(self.dialog.continue_button.isEnabled())
        self.assertIn(
            "Choose a narrator", self.dialog.voice_confirmation.status.toPlainText()
        )

    def test_missing_narrator_blocks_both_fallback_routes(self):
        for route in ("narrator", "needs-audition"):
            with self.subTest(route=route):
                self.show_plan((replace(self.group, route=route),))
                self.dialog.voice_confirmation.narrator_choice.setCurrentIndex(0)
                self.assertFalse(self.dialog.continue_button.isEnabled())
                self.assertIn("required", self.row_values()[1].casefold())

    def test_technical_and_advanced_actions_are_available_on_disclosure(self):
        self.dialog._preparation_changes = OfflinePreparationChanges(
            0, len(self.group.line_ids), 0, 0, 0, 0, 0, 0
        )
        self.show_plan()
        self.assertEqual(
            self.dialog.voice_confirmation.confirmed_narrator.text(), "Alba"
        )
        self.assertEqual(
            self.dialog.voice_confirmation.narrator_panel.accessibleName(), "Narrator"
        )
        self.assertTrue(
            self.dialog.voice_confirmation.narrator_panel.isAncestorOf(
                self.dialog.voice_confirmation.edit_confirmed_narrator
            )
        )
        self.assertFalse(
            self.dialog.voice_confirmation.narrator_panel.isAncestorOf(
                self.dialog.voice_confirmation.routes
            )
        )
        self.assertTrue(
            self.dialog.voice_confirmation.generation_estimate.isVisibleTo(
                self.dialog.voice_confirmation
            )
        )
        self.assertTrue(self.dialog.voice_confirmation.more_voice_actions.isHidden())
        self.assertTrue(
            self.dialog.voice_confirmation.more_voice_actions.isAncestorOf(
                self.dialog.voice_confirmation.route_details
            )
        )
        self.assertFalse(
            self.dialog.voice_confirmation.link_identity.isVisibleTo(
                self.dialog.voice_confirmation
            )
        )
        self.dialog.voice_confirmation.more_voice_actions_toggle.click()
        self.assertFalse(self.dialog.voice_confirmation.more_voice_actions.isHidden())
        self.assertTrue(
            self.dialog.voice_confirmation.link_identity.isVisibleTo(
                self.dialog.voice_confirmation
            )
        )
        self.assertTrue(
            self.dialog.voice_confirmation.inspect_character_voice.isEnabled()
        )
        headers = [
            label.text()
            for label in self.dialog.voice_confirmation.routes_header.findChildren(
                QLabel
            )
        ]
        self.assertEqual(
            headers, ["Character", "Voice", "Preview", "Selected by", "Lines"]
        )

    def test_rematching_requires_confirmation_before_replanning(self):
        job, _prepared, _result, _items = fixture(self.root / "rematch")
        self.dialog._job = job
        self.show_plan()
        self.dialog.voice_confirmation.more_voice_actions_toggle.click()
        with (
            patch(
                "vntts.pregeneration.ui.character_voices.QMessageBox.question"
            ) as confirm,
            patch.object(self.dialog, "_replan_voice_choices") as replan,
        ):
            confirm.return_value = QMessageBox.StandardButton.No
            self.dialog.voice_confirmation.rematch_voices.click()
            replan.assert_not_called()

            confirm.return_value = QMessageBox.StandardButton.Yes
            self.dialog.voice_confirmation.rematch_voices.click()
            replan.assert_called_once_with(ignore_decisions=True)


class RolePortraitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_verified_portrait_uses_the_hashed_bytes_and_square_center_crop(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "portrait.png"
            image = QImage(120, 40, QImage.Format.Format_ARGB32)
            image.fill(QColor("red"))
            painter = QPainter(image)
            painter.fillRect(40, 0, 40, 40, QColor("green"))
            painter.end()
            self.assertTrue(image.save(str(path)))
            digest = sha256_file(path)
            data = path.read_bytes()

            def replace_after_read():
                path.write_bytes(b"changed after reading")
                return data

            with patch.object(
                Path, "read_bytes", side_effect=replace_after_read
            ) as read:
                portrait = role_portrait("Role", str(path), digest)
            read.assert_called_once_with()
            self.assertGreaterEqual(portrait.devicePixelRatio(), 2)
            self.assertEqual(portrait.deviceIndependentSize().width(), 32)
            pixels = portrait.toImage()
            for x in (4, pixels.width() // 2, pixels.width() - 5):
                self.assertEqual(
                    pixels.pixelColor(x, pixels.height() // 2), QColor("green")
                )
            self.assertEqual(pixels.pixelColor(0, 0).alpha(), 0)

    def test_untrusted_or_unreadable_images_use_the_same_readable_fallback(self):
        expected = role_portrait("Madam Z").toImage()
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "portrait.png"
            image = QPixmap(32, 32)
            image.fill(QColor("red"))
            self.assertTrue(image.save(str(path)))
            self.assertEqual(
                role_portrait("Madam Z", str(path), "invalid-hash").toImage(),
                expected,
            )
            self.assertEqual(role_portrait("Madam Z", str(path)).toImage(), expected)
            path.write_bytes(b"not an image")
            self.assertEqual(
                role_portrait("Madam Z", str(path), sha256_file(path)).toImage(),
                expected,
            )
            path.unlink()
            self.assertEqual(
                role_portrait("Madam Z", str(path), "missing").toImage(), expected
            )
        self.assertNotEqual(expected, role_portrait("Madam X").toImage())
        self.assertNotEqual(
            role_portrait("Narrator").toImage(),
            role_portrait("Narrator", narrator=True).toImage(),
        )


if __name__ == "__main__":
    unittest.main()

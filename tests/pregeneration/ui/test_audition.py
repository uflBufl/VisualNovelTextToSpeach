import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from unittest.mock import ANY, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt, QThreadPool, QTimer  # noqa: E402
from PySide6.QtGui import QHelpEvent, QKeySequence, QPixmap, QTextDocument  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QLabel,
    QMessageBox,
    QToolTip,
)
from vntts_artifacts.file_integrity import sha256_file  # noqa: E402

from tests.pocket_model_fixtures import installed_speech_models  # noqa: E402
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
from vntts.action_icons import action_icon  # noqa: E402
from vntts.audio.ui.player import QtPcmPlayer  # noqa: E402
from vntts.games.reverse1999.importer import Reverse1999GameImporter  # noqa: E402
from vntts.person_link_suggestions import PersonLinkSuggestion  # noqa: E402
from vntts.pregeneration.jobs.planning import PreparedCandidates  # noqa: E402
from vntts.pregeneration.jobs.queue import PregenerationQueueError  # noqa: E402
from vntts.pregeneration.jobs.setup import (  # noqa: E402
    ContentDiscovery,
    PregenerationJobStore,
)
from vntts.pregeneration.jobs.voices import VoiceDecisionStore  # noqa: E402
from vntts.pregeneration.playback.audition import (  # noqa: E402
    COMPARISON_PREVIEW_TEXT,
    VoiceAuditionCancelled,
    VoiceAuditionPreviewService,
    VoiceAuditionReference,
)
from vntts.pregeneration.playback.coordinator import (
    VoiceAuditionCoordinator,  # noqa: E402
)
from vntts.pregeneration.state import PreparationStage  # noqa: E402
from vntts.pregeneration.ui.audition import (  # noqa: E402
    ReferenceColumn,
    VoiceAuditionPanel,
    VoiceAuditionUIError,
)
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.reading.content.story_index import inspect_story_index  # noqa: E402
from vntts.reading.content.story_source import StoryContentChanged  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.speech.voice_candidate import VoiceCandidate  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402
from vntts.voices import default_voice_choice_id  # noqa: E402


def select_reference(panel, offset):
    panel.reference_table.setCurrentIndex(
        panel.reference_proxy.mapFromSource(panel.reference_model.index(offset, 0))
    )


def reference_text(panel):
    return panel.reference_model.index(
        panel._candidate_offset, ReferenceColumn.NUMBER
    ).data()


def with_second_candidate(plan, group):
    reference = Path(plan.voice_manifest).parent / "references" / "centurion.wav"
    second = VoiceCandidate(
        source_id="character:centurion",
        source_character="Centurion",
        source_speaker="centurion-v1",
        reference_sha256s=(sha256_file(reference),),
    )
    group = replace(
        group,
        candidates=(*group.candidates, second),
        candidate_inventory=(*group.candidate_inventory, second),
    )
    plan = replace(
        plan,
        groups=tuple(
            group if value.group_id == group.group_id else value
            for value in plan.groups
        ),
    )
    return plan, group


def with_second_group(plan, group):
    second = replace(
        group,
        group_id="1" * 64,
        character="Second character",
        line_ids=("second-line",),
        decision_context_sha256="2" * 64,
        control_sha256="3" * 64,
    )
    return replace(plan, groups=(*plan.groups, second)), second


def generated_preview(root: Path):
    path = root / "preview.wav"
    path.write_bytes(clean_wav_bytes())
    return Mock(path=path, audio_sha256=sha256_file(path))


class VoiceAuditionPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)

    def finish_task(self, task):
        task.run()
        self.application.processEvents()

    def test_same_owner_references_use_only_numbers(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            base = replace(
                group.candidate_inventory[0],
                source_character="Player candidate Rhiannon 012345abcdef",
            )
            candidates = tuple(
                replace(base, source_id=f"reference:{index}") for index in range(3)
            )
            group = replace(
                group,
                source_id=candidates[0].source_id,
                candidates=candidates,
                candidate_inventory=candidates,
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            self.assertEqual(panel.reference_source_names, ("Rhiannon",))
            self.assertEqual(
                [
                    panel.reference_model.item(index, ReferenceColumn.NUMBER).text()
                    for index in range(3)
                ],
                ["1", "2", "3"],
            )
            self.assertLess(
                panel.reference_table.columnWidth(ReferenceColumn.STATUS), 40
            )
            self.assertTrue(
                panel.reference_table.isColumnHidden(ReferenceColumn.SOURCE)
            )
            panel.reference_search.setText("Rhiannon")
            self.assertEqual(panel.reference_proxy.rowCount(), 3)

    def test_mixed_reference_owners_include_speaker_unknown_and_narrator(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            base = group.candidate_inventory[0]
            candidates = (
                replace(
                    base, source_id="reference:rhiannon", source_character="Rhiannon"
                ),
                replace(
                    base,
                    source_id="reference:speaker",
                    source_character="",
                    source_speaker="Speaker name",
                ),
                replace(
                    base,
                    source_id="reference:unknown",
                    source_character="",
                    source_speaker="",
                ),
            )
            narrator = replace(
                base, source_id="reference:narrator", source_character="Centurion"
            )
            group = replace(
                group,
                source_id=candidates[0].source_id,
                candidates=candidates,
                candidate_inventory=candidates,
                narrator_candidate=narrator,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            owners = ("Rhiannon", "Speaker name", "Unknown source", "Centurion")
            self.assertEqual(panel.reference_source_names, owners)
            self.assertEqual(
                [
                    panel.reference_model.item(index, ReferenceColumn.SOURCE).text()
                    for index in range(4)
                ],
                [
                    "Rhiannon",
                    "Speaker name",
                    "Unknown source",
                    "Narrator fallback - Centurion",
                ],
            )
            self.assertFalse(
                panel.reference_table.isColumnHidden(ReferenceColumn.SOURCE)
            )
            panel.reference_search.setText("Speaker name")
            self.assertEqual(panel.reference_proxy.rowCount(), 1)
            panel.reference_table.setCurrentIndex(panel.reference_proxy.index(0, 0))
            self.assertEqual(panel._current_entry()[0].source_id, "reference:speaker")
            self.assertEqual(panel.reference_source_names, owners)

    def test_reference_browser_keeps_full_inventory_and_selection_through_search(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            base = group.candidate_inventory[0]
            candidates = tuple(
                replace(
                    base,
                    source_id=f"reference:{index}",
                    source_excerpts=(f"Full reference sentence {index:03d}",),
                    source_titles=(f"Title {index:03d}",),
                    reference_duration_seconds=1 + index / 100,
                )
                for index in range(500)
            )
            group = replace(
                group,
                source_id=candidates[0].source_id,
                candidates=candidates,
                candidate_inventory=candidates,
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            self.assertEqual(panel.reference_model.rowCount(), 500)
            self.assertGreaterEqual(panel.reference_table.minimumHeight(), 200)
            selected = panel._current_entry()[0].source_id
            panel.reference_search.setText("Title 499")
            self.assertEqual(panel.reference_proxy.rowCount(), 1)
            self.assertEqual(panel._current_entry()[0].source_id, selected)
            self.assertFalse(panel.reference_table.currentIndex().isValid())
            panel.reference_table.setCurrentIndex(panel.reference_proxy.index(0, 0))
            self.assertEqual(panel._current_entry()[0].source_id, "reference:499")
            self.assertEqual(
                panel.candidate_text.body.text(), "Full reference sentence 499"
            )
            panel.reference_search.setText("not present")
            self.assertEqual(panel.reference_proxy.rowCount(), 0)
            self.assertEqual(panel._current_entry()[0].source_id, "reference:499")
            panel.reference_search.clear()
            self.assertEqual(
                panel.reference_proxy.mapToSource(
                    panel.reference_table.currentIndex()
                ).row(),
                499,
            )
            self.assertEqual(
                panel.reference_model.index(499, ReferenceColumn.LENGTH).data(),
                "6.0 s",
            )

    def test_reference_browser_hides_clips_rejected_by_duration(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            base = group.candidate_inventory[0]
            too_long = replace(
                base, source_id="reference:long", reference_duration_seconds=34.45
            )
            too_short = replace(
                base, source_id="reference:short", reference_duration_seconds=0.9
            )
            eligible = replace(
                base,
                source_id="reference:eligible",
                reference_duration_seconds=18.13,
                first_reference_duration_seconds=18.13,
            )
            multiple = replace(
                too_long,
                source_id="reference:multiple",
                reference_sha256s=(*too_long.reference_sha256s, "2" * 64),
                first_reference_duration_seconds=5.0,
            )
            candidates = (too_long, too_short, eligible, multiple)
            group = replace(
                group,
                source_id=too_long.source_id,
                candidates=candidates,
                candidate_inventory=candidates,
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            self.assertEqual(panel.reference_model.rowCount(), 2)
            self.assertEqual(panel.current_selection[2], eligible.source_id)
            self.assertTrue(panel.a_use.isEnabled())
            self.assertTrue(panel.status.isHidden())

            nano = replace(plan, synthesis_backend="chatterbox-nano", groups=(group,))
            panel.start(nano, group_id=group.group_id)
            self.assertEqual(panel.reference_model.rowCount(), 1)
            self.assertEqual(panel.current_selection[2], eligible.source_id)

            group = replace(
                group, candidates=(too_long,), candidate_inventory=(too_long,)
            )
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            self.assertEqual(panel.reference_model.rowCount(), 0)
            self.assertIsNone(panel.current_selection)
            self.assertTrue(panel.reference_browser.isHidden())
            self.assertTrue(panel.a_play.isHidden())
            self.assertFalse(panel.a_use.isEnabled())
            self.assertIn("No usable recordings", panel.status.toPlainText())

    def test_sorted_filtered_selection_and_preview_keep_source_identity(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            base = group.candidate_inventory[0]
            candidates = tuple(
                replace(
                    base,
                    source_id=f"reference:{index}",
                    source_excerpts=(f"Match {index}",),
                    reference_duration_seconds=duration,
                )
                for index, duration in enumerate((2.0, 11.0, 3.0))
            )
            group = replace(
                group,
                source_id=candidates[0].source_id,
                candidates=candidates,
                candidate_inventory=candidates,
                narrator_candidate=None,
            )
            service = Mock()
            service.generate.return_value = generated_preview(Path(directory))
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=Mock(), thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            panel.reference_table.sortByColumn(
                ReferenceColumn.LENGTH, Qt.SortOrder.DescendingOrder
            )
            first = panel.reference_proxy.index(0, 0)
            self.assertEqual(first.data(Qt.ItemDataRole.UserRole), "reference:1")
            panel.reference_table.entered.emit(first)
            self.assertEqual(panel._current_entry()[0].source_id, "reference:0")
            panel.reference_search.setText("Match 2")
            panel.reference_table.setCurrentIndex(panel.reference_proxy.index(0, 0))
            self.assertEqual(panel._current_entry()[0].source_id, "reference:2")
            panel.play_a()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(service.generate.call_args.args[2], "reference:2")

    def test_saved_alias_hides_duplicate_comparison_until_reference_changes(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            plan = replace(plan, synthesis_backend="qwen-tts")
            plan, group = with_second_candidate(plan, group)
            original = group.candidate_inventory[0]
            saved = replace(original, source_id="saved-alias")
            saved_group = replace(
                group,
                source_id=saved.source_id,
                candidates=(saved,),
                candidate_inventory=(saved,),
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.set_current_voice(replace(plan, groups=(saved_group,)), "Saved voice")
            panel.start(plan, group_id=group.group_id)
            self.assertTrue(panel.current_voice_box.isHidden())
            self.assertTrue(panel.reference_transcript_label.isHidden())
            self.assertIn("improve voice cloning", panel.candidate_text.body.text())
            self.assertTrue(panel.a_original.isEnabled())
            self.assertTrue(panel.a_play.isEnabled())
            self.assertFalse(panel.reference_model.item(0, 0).icon().isNull())
            self.assertTrue(panel.reference_model.item(0, 0).font().bold())
            select_reference(panel, 1)
            self.assertFalse(panel.current_voice_box.isHidden())
            panel.select_current.click()
            self.assertEqual(panel._current_entry()[0], original)
            self.assertTrue(panel.current_voice_box.isHidden())
            panel.add_reference_transcript.click()
            panel.reference_transcript.setPlainText("Different exact words")
            panel._refresh_sample_previews()
            self.assertFalse(panel.current_voice_box.isHidden())
            self.assertTrue(panel.reference_model.item(0, 0).icon().isNull())
            self.assertFalse(panel.reference_model.item(0, 0).font().bold())

    def test_fish_reference_transcript_edits_change_saved_voice_conditioning(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidate = replace(
                group.candidate_inventory[0],
                reference_transcript="Exact reference words.",
            )
            group = replace(
                group, candidates=(candidate,), candidate_inventory=(candidate,)
            )
            plan = replace(plan, groups=(group,), synthesis_backend="fish-s2-pro")
            saved = replace(candidate, source_id="saved-alias")
            saved_group = replace(
                group,
                source_id=saved.source_id,
                candidates=(saved,),
                candidate_inventory=(saved,),
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.set_current_voice(replace(plan, groups=(saved_group,)), "Saved voice")
            panel.start(plan, group_id=group.group_id)
            self.assertFalse(panel.reference_transcript.isHidden())
            self.assertEqual(
                panel.reference_transcript.toPlainText(), "Exact reference words."
            )
            self.assertTrue(panel.add_reference_transcript.isHidden())
            self.assertEqual(
                panel.reference_transcript_label.text(),
                "Transcription",
            )
            self.assertTrue(panel.candidate_text.isHidden())
            self.assertTrue(panel.current_voice_box.isHidden())
            panel.reference_transcript.setPlainText("Different exact words")
            self.assertFalse(panel.current_voice_box.isHidden())
            self.assertFalse(panel.matches_saved_voice(panel._current_entry()[0]))

    def test_immediate_preview_waits_for_selected_subtitle_without_an_extra_editor(
        self,
    ):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.reference_transcripts.cached_observation") as cached,
        ):
            panel, pool, service = self._draft_panel(Path(directory), subtitles=True)
            selected = panel._current_entry()[0]
            subtitle = selected.source_excerpts[0]
            cached.return_value = subtitle.lower().rstrip(".")
            panel.a_play.click()
            cached.assert_not_called()
            self.assertEqual(len(pool.tasks), 1)
            self.assertEqual(panel.candidate_text.body.text(), subtitle)
            self.assertTrue(panel.reference_transcript.isHidden())
            self.finish_task(pool.tasks.pop(0))
            service.reference_audio.assert_not_called()
            cached.assert_called_once_with(selected.reference_sha256s[0])
            self.assertEqual(panel.candidate_text.body.text(), subtitle)
            self.assertFalse(panel.candidate_text.isHidden())
            self.assertTrue(panel.reference_transcript.isHidden())
            self.assertTrue(panel.reference_transcript_label.isHidden())
            self.assertTrue(panel.add_reference_transcript.isHidden())
            self.assertEqual(
                panel.reference_model.horizontalHeaderItem(ReferenceColumn.TEXT).text(),
                "Game subtitle",
            )
            self.finish_task(pool.tasks.pop(0))
            preview = service.generate.call_args.args[1]
            self.assertEqual(preview.candidates[0].reference_transcript, subtitle)
            self.assertEqual(
                preview.candidate_inventory[0].reference_transcript, subtitle
            )
            self.assertIsNone(preview.candidate_inventory[1].reference_transcript)
            panel.player.play_bytes.assert_called_once()

    def test_preview_keeps_game_text_and_sort_key_when_recognized_words_differ(self):
        spoken = "Something else entirely."
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.reference_transcripts.cached_observation", return_value=spoken
            ),
        ):
            panel, pool, service = self._draft_panel(Path(directory), subtitles=True)
            selected = panel._current_entry()[0]
            subtitle = selected.source_excerpts[0]
            panel.reference_table.sortByColumn(
                ReferenceColumn.TEXT, Qt.SortOrder.AscendingOrder
            )
            row = panel.reference_table.currentIndex().row()
            cell = panel.reference_model.item(0, ReferenceColumn.TEXT)
            panel.a_play.click()
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(cell.text(), subtitle)
            self.assertEqual(cell.toolTip(), subtitle)
            self.assertEqual(
                cell.data(Qt.ItemDataRole.UserRole + 1), subtitle.casefold()
            )
            self.assertEqual(panel.reference_table.currentIndex().row(), row)
            self.assertEqual(panel.candidate_text.heading.text(), "Game subtitle")
            self.assertEqual(panel.candidate_text.body.text(), subtitle)
            self.assertEqual(panel.reference_transcript.toPlainText(), spoken)
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.finish_task(pool.tasks.pop(0))
            preview = service.generate.call_args.args[1]
            self.assertEqual(preview.candidates[0].reference_transcript, spoken)
            for query in (subtitle, spoken):
                panel.reference_search.setText(query)
                self.assertTrue(panel.reference_table.currentIndex().isValid())
            panel.reference_search.clear()
            panel.reference_transcript.setPlainText("Corrected by hand.")
            panel._refresh_sample_previews()
            self.assertEqual(cell.text(), subtitle)
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.assertEqual(
                panel._current_entry()[0].reference_transcript, "Corrected by hand."
            )

    def test_use_subtitle_replaces_only_the_selected_draft_and_saves_game_words(self):
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.reference_transcripts.cached_observation",
                return_value="Other words.",
            ),
        ):
            panel, pool, service = self._draft_panel(Path(directory), subtitles=True)
            subtitle = panel._current_entry()[0].source_excerpts[0]
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(panel.subtitle_action.text(), "Use subtitle")
            self.assertFalse(panel.subtitle_action.isHidden())
            panel.subtitle_action.click()
            self.assertTrue(panel.reference_transcript.isHidden())
            self.assertEqual(panel.candidate_text.body.text(), subtitle)
            self.assertEqual(panel._current_entry()[0].reference_transcript, subtitle)
            self.assertEqual(panel.subtitle_action.text(), "Edit transcription")
            panel.subtitle_action.click()
            self.assertEqual(panel.reference_transcript.toPlainText(), subtitle)
            panel.reference_transcript.setPlainText("A manual correction.")
            panel.subtitle_action.click()
            select_reference(panel, 1)
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            select_reference(panel, 0)
            self.assertTrue(panel.reference_transcript.isHidden())
            panel.a_use.click()
            self.finish_task(pool.tasks.pop(0))
            ((saved, source),) = panel.decisions.remember_many.call_args.args[0]
            self.assertEqual(
                saved.candidates_by_source[source].reference_transcript, subtitle
            )
            self.assertEqual(
                saved.candidate_inventory[1].reference_transcript, "Other words."
            )
            service.generate.assert_not_called()

    def test_immediate_save_uses_spoken_words_from_deferred_reference(self):
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.reference_transcripts.get_local_data_directory",
                return_value=Path(directory),
            ),
            patch(
                "vntts.reference_transcripts.ReferenceTranscriber.recognize"
            ) as recognize,
        ):
            defer = Mock(side_effect=lambda plan, group, *_args, **_kw: (plan, group))
            panel, pool, service = self._draft_panel(
                Path(directory), deferred=defer, subtitles=True, backend="qwen-tts"
            )
            selected = panel._current_entry()[0]
            self.assertFalse(selected.reference_sha256s)
            spoken = "Something else entirely."
            recognize.return_value = spoken
            panel.a_use.click()
            self.assertEqual(len(pool.tasks), 1)
            defer.assert_not_called()
            recognize.assert_not_called()
            self.finish_task(pool.tasks.pop(0))
            recognize.assert_called_once_with(
                service.reference_audio.return_value.payload, ANY
            )
            self.assertFalse(defer.call_args.kwargs["for_cloning"])
            self.assertEqual(defer.call_args.args[2], selected.source_id)
            self.assertEqual(
                panel.candidate_text.body.text(), selected.source_excerpts[0]
            )
            self.assertEqual(panel.reference_transcript.toPlainText(), spoken)
            self.assertFalse(panel.reference_transcript.isHidden())
            self.finish_task(pool.tasks.pop(0))
            ((saved, source),) = panel.decisions.remember_many.call_args.args[0]
            self.assertEqual(source, selected.source_id)
            self.assertEqual(saved.candidate_inventory[0].reference_transcript, spoken)
            service.generate.assert_not_called()

    def test_manual_transcript_or_clear_survives_switch_and_late_resolution(self):
        for edit in ("", "Corrected words."):
            with (
                self.subTest(edit=edit),
                TemporaryDirectory() as directory,
                patch(
                    "vntts.pregeneration.ui.audition.resolve_candidate_transcript"
                ) as resolve,
            ):
                panel, pool, service = self._draft_panel(
                    Path(directory), subtitles=True
                )
                first = panel._current_entry()[0]
                resolve.return_value = replace(
                    first, reference_transcript="Actual words."
                )
                self.finish_task(pool.tasks.pop(0))
                self.assertTrue(panel.reference_transcript.isEnabled())
                panel.reference_transcript.setPlainText(edit)
                select_reference(panel, 1)
                second = panel._current_entry()[0]
                resolve.return_value = replace(
                    second, reference_transcript="Stale words."
                )
                panel.a_use.click()
                select_reference(panel, 0)
                self.finish_task(pool.tasks.pop(0))
                self.assertTrue(resolve.call_args.kwargs["cancellation"].is_set())
                self.assertEqual(pool.tasks, [])
                self.assertEqual(
                    panel.candidate_text.body.text(), first.source_excerpts[0]
                )
                self.assertEqual(panel.reference_transcript.isHidden(), not edit)
                self.assertEqual(panel.reference_transcript.toPlainText(), edit)
                self.assertTrue(panel.add_reference_transcript.isHidden())
                self.assertTrue(panel.a_use.isEnabled())
                panel.a_use.click()
                self.finish_task(pool.tasks.pop(0))
                ((saved, source),) = panel.decisions.remember_many.call_args.args[0]
                self.assertEqual(source, first.source_id)
                self.assertEqual(saved.candidates[0].reference_transcript, edit)
                service.generate.assert_not_called()

    def test_stopped_preview_is_not_resumed_after_transcription(self):
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.pregeneration.ui.audition.resolve_candidate_transcript"
            ) as resolve,
        ):
            panel, pool, service = self._draft_panel(Path(directory), subtitles=True)
            selected = panel._current_entry()[0]
            resolve.return_value = replace(
                selected, reference_transcript="Actual words."
            )
            panel.a_play.click()
            panel.a_play.click()
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(pool.tasks, [])
            self.assertTrue(panel.a_play.isEnabled())
            self.assertTrue(panel.a_use.isEnabled())
            service.generate.assert_not_called()

    def test_reference_read_failure_leaves_subtitle_and_actions_available(self):
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.pregeneration.ui.audition.resolve_candidate_transcript",
                side_effect=ValueError("internal detail"),
            ),
        ):
            panel, pool, _ = self._draft_panel(Path(directory), subtitles=True)
            subtitle = panel._current_entry()[0].source_excerpts[0]
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(panel.candidate_text.body.text(), subtitle)
            self.assertTrue(panel.reference_transcript.isHidden())
            self.assertTrue(panel.a_play.isEnabled())
            self.assertTrue(panel.a_use.isEnabled())
            self.assertNotIn("internal detail", panel.status.toPlainText())

    def test_unknown_reference_text_is_optional_for_transcript_backends_only(self):
        for backend in ("qwen-tts", "fish-s2-pro", "pocket-tts", "moss-tts"):
            with self.subTest(backend=backend), TemporaryDirectory() as directory:
                plan, group, _manifest = ambiguous_fixture(Path(directory))
                candidate = replace(
                    group.candidates[0], source_excerpts=(), reference_transcript=None
                )
                group = replace(
                    group, candidates=(candidate,), candidate_inventory=(candidate,)
                )
                panel = VoiceAuditionPanel(
                    Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.start(
                    replace(plan, groups=(group,), synthesis_backend=backend),
                    group_id=group.group_id,
                )
                supported = backend in {"qwen-tts", "fish-s2-pro"}
                self.assertEqual(
                    panel.add_reference_transcript.isHidden(), not supported
                )
                self.assertTrue(panel.reference_transcript.isHidden())
                self.assertTrue(panel.a_use.isEnabled())
                if supported:
                    self.assertIn("optional", panel.add_reference_transcript.text())
                    self.assertIn(
                        "improve voice cloning", panel.candidate_text.body.text()
                    )
                    self.assertIn("on this device", panel.candidate_text.body.text())
                    self.assertNotIn("Parakeet", panel.candidate_text.body.text())
                    panel.add_reference_transcript.click()
                    self.assertFalse(panel.reference_transcript.isHidden())
                    self.assertEqual(panel.reference_transcript.toPlainText(), "")
                else:
                    self.assertIn(
                        "Transcript unavailable", panel.candidate_text.body.text()
                    )
                self.assertIsNone(panel._current_entry()[0].reference_transcript)

    def _draft_panel(
        self, root, *, deferred=None, subtitles=False, backend="fish-s2-pro"
    ):
        plan, group, manifest = ambiguous_fixture(root)
        plan, group = with_second_candidate(plan, group)
        if subtitles:
            candidates = tuple(
                replace(
                    candidate,
                    source_excerpts=(f"Game line {index}.",),
                    reference_sha256s=() if deferred else candidate.reference_sha256s,
                )
                for index, candidate in enumerate(group.candidates)
            )
            group = replace(
                group, candidates=candidates, candidate_inventory=candidates
            )
            plan = replace(plan, groups=(group,))
        plan = replace(plan, synthesis_backend=backend, deferred_reference=deferred)
        service = Mock(spec=VoiceAuditionPreviewService)
        path = manifest.parent / "references" / "rhiannon.wav"
        service.reference_audio.return_value = VoiceAuditionReference(
            path, path.read_bytes()
        )
        service.generate.return_value = generated_preview(root)
        pool = ManualThreadPool()
        panel = VoiceAuditionPanel(
            Mock(), preview_service=service, player=Mock(), thread_pool=pool
        )
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.shutdown)
        panel.start(plan, group_id=group.group_id)
        return panel, pool, service

    def test_draft_reads_only_requested_original_and_edits_reach_preview_and_save(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.speech.asr_model.resolve_managed_asr_model") as resolve,
            patch("vntts.speech.parakeet.ParakeetTranscriber") as parakeet,
        ):
            defer = Mock(side_effect=lambda plan, group, *_args, **_kw: (plan, group))
            panel, pool, service = self._draft_panel(Path(directory), deferred=defer)
            parakeet.return_value.return_value = "Draft text."
            panel.add_reference_transcript.click()
            service.reference_audio.assert_not_called()
            resolve.assert_not_called()
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.assertIn("Transcribing", panel.transcript_hint.text())
            self.assertEqual(
                panel.reference_transcript.accessibleDescription(),
                panel.transcript_hint.text(),
            )
            self.finish_task(pool.tasks.pop(0))
            self.assertFalse(defer.call_args.kwargs["for_cloning"])
            parakeet.return_value.assert_called_once_with(
                service.reference_audio.return_value.payload
            )
            self.assertEqual(panel.reference_transcript.toPlainText(), "Draft text.")
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.assertEqual(
                panel.reference_transcript.accessibleName(), "Transcription"
            )
            panel.player.play_bytes.assert_not_called()
            self.assertNotIn("Transcribing", panel.transcript_hint.text())
            panel.reference_transcript.setPlainText("Correct words.")
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.assertEqual(
                panel.reference_transcript.accessibleName(), "Transcription"
            )
            select_reference(panel, 1)
            panel.add_reference_transcript.click()
            self.finish_task(pool.tasks.pop(0))
            parakeet.assert_called_once_with(resolve.return_value)
            select_reference(panel, 0)
            self.assertEqual(panel.reference_transcript.toPlainText(), "Correct words.")
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            panel.a_play.click()
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(
                service.generate.call_args.args[1].candidates[0].reference_transcript,
                "Correct words.",
            )
            panel.a_use.click()
            self.finish_task(pool.tasks.pop(0))
            ((saved, _source),) = panel.decisions.remember_many.call_args.args[0]
            self.assertEqual(saved.candidates[0].reference_transcript, "Correct words.")

    def test_late_draft_never_overwrites_an_edit_or_another_selection(self):
        for action in ("edit", "clear", "switch", "hide", "shutdown", "save"):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                panel, pool, _ = self._draft_panel(Path(directory))

                def finish_late(*_args):
                    if action in ("edit", "clear"):
                        panel.reference_transcript.setPlainText("My text")
                        if action == "clear":
                            panel.reference_transcript.clear()
                    elif action == "switch":
                        select_reference(panel, 1)
                    elif action == "hide":
                        panel.hide()
                    elif action == "save":
                        panel.a_use.click()
                    else:
                        panel.shutdown()
                    return "Stale words"

                with patch(
                    "vntts.reference_transcripts.ReferenceTranscriber.draft",
                    side_effect=finish_late,
                ):
                    panel.add_reference_transcript.click()
                    self.finish_task(pool.tasks.pop(0))
                self.assertEqual(
                    panel.reference_transcript.toPlainText(),
                    "My text" if action == "edit" else "",
                )
                self.assertTrue(panel._transcript_cancel.is_set())
                self.assertNotEqual(
                    panel._current_entry()[0].reference_transcript, "Stale words"
                )

    def test_failed_draft_does_not_expose_internal_errors_or_block_editing(self):
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.reference_transcripts.ReferenceTranscriber.draft",
                side_effect=RuntimeError("internal detail"),
            ),
            self.assertLogs("vntts.async_ui", level="ERROR"),
        ):
            panel, pool, _ = self._draft_panel(Path(directory))
            panel.add_reference_transcript.click()
            self.finish_task(pool.tasks.pop(0))
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.assertIn("leave blank", panel.transcript_hint.text())
            self.assertNotIn("internal detail", panel.transcript_hint.text())
            self.assertTrue(panel.reference_transcript.isEnabled())
            self.assertTrue(panel.a_use.isEnabled())

    def test_missing_local_model_leaves_manual_editing_available_without_reading_audio(
        self,
    ):
        from vntts.speech.asr_model import ManagedAsrModelError

        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.speech.asr_model.resolve_managed_asr_model",
                side_effect=ManagedAsrModelError("missing"),
            ),
            patch("vntts.speech.asr_model.install_managed_asr_model") as install,
        ):
            panel, pool, service = self._draft_panel(Path(directory))
            panel.add_reference_transcript.click()
            self.finish_task(pool.tasks.pop(0))
            install.assert_not_called()
            service.reference_audio.assert_not_called()
            self.assertEqual(panel.reference_transcript_label.text(), "Transcription")
            self.assertIn("leave blank", panel.transcript_hint.text())
            self.assertTrue(panel.a_use.isEnabled())
            panel.reference_transcript.setPlainText("Manual text")
            self.assertNotIn("leave blank", panel.transcript_hint.text())
            self.assertEqual(
                panel._current_entry()[0].reference_transcript, "Manual text"
            )

    def test_multiline_transcript_edits_keep_original_and_apply_to_preview_and_save(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, manifest = ambiguous_fixture(root)
            candidate = replace(
                group.candidates[0], reference_transcript="First spoken sentence."
            )
            group = replace(
                group, candidates=(candidate,), candidate_inventory=(candidate,)
            )
            plan = replace(plan, groups=(group,), synthesis_backend="fish-s2-pro")
            service = Mock(spec=VoiceAuditionPreviewService)
            reference = manifest.parent / "references" / "rhiannon.wav"
            service.reference_audio.return_value = VoiceAuditionReference(
                reference, reference.read_bytes()
            )
            service.generate.return_value = generated_preview(root)
            decisions, player, pool = Mock(), Mock(), ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.a_original.click()
            editor = panel.reference_transcript
            QTest.keyClick(editor, Qt.Key.Key_End)
            QTest.keyClick(editor, Qt.Key.Key_Return)
            QTest.keyClicks(editor, "Second spoken sentence.")
            self.finish_task(pool.tasks.pop(0))
            player.play_bytes.assert_called_once_with(
                reference.read_bytes(), source=str(reference)
            )
            player.stop.reset_mock()
            QTest.keyClicks(editor, " Last words.")
            player.stop.assert_not_called()

            transcript = "First spoken sentence.\nSecond spoken sentence. Last words."
            self.assertEqual(editor.toPlainText(), transcript)
            panel.a_play.click()
            self.finish_task(pool.tasks.pop(0))
            preview_group = service.generate.call_args.args[1]
            self.assertEqual(
                preview_group.candidates[0].reference_transcript, transcript
            )

            editor.clear()
            panel.a_use.click()
            self.finish_task(pool.tasks.pop(0))
            ((saved_group, _source),) = decisions.remember_many.call_args.args[0]
            self.assertEqual(saved_group.candidates[0].reference_transcript, "")

    def test_saved_reference_stays_marked_when_preview_configuration_differs(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidate = group.candidate_inventory[0]
            saved = replace(candidate, source_id="saved-alias")
            saved_group = replace(
                group,
                source_id=saved.source_id,
                candidates=(saved,),
                candidate_inventory=(saved,),
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.set_current_voice(replace(plan, groups=(saved_group,)), "Saved voice")
            panel.start(plan, group_id=group.group_id)
            self.assertTrue(panel.current_voice_box.isHidden())
            self.assertEqual(panel.title(), "Current voice")
            for field, value in (
                ("synthesis_backend", "other-backend"),
                ("synthesis_model", "other-model"),
                ("synthesis_language", "other-language"),
                ("synthesis_profile", "other-profile"),
                ("pocket_voice_cloning", not plan.pocket_voice_cloning),
            ):
                with self.subTest(field=field):
                    panel.start(
                        replace(plan, **{field: value}), group_id=group.group_id
                    )
                    self.assertFalse(panel.current_voice_box.isHidden())
                    self.assertEqual(panel.title(), "New voice")
                    self.assertFalse(panel.reference_model.item(0, 0).icon().isNull())
            panel.start(plan, group_id=group.group_id)
            self.assertTrue(panel.current_voice_box.isHidden())
            self.assertEqual(panel.title(), "Current voice")

    def test_empty_reference_transcript_does_not_change_the_selected_voice(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidate = replace(group.candidates[0], reference_transcript=None)
            group = replace(
                group, candidates=(candidate,), candidate_inventory=(candidate,)
            )
            plan = replace(plan, groups=(group,), synthesis_backend="qwen-tts")
            saved = replace(candidate, source_id="saved-alias", reference_transcript="")
            saved_group = replace(
                group,
                source_id=saved.source_id,
                candidates=(saved,),
                candidate_inventory=(saved,),
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.set_current_voice(replace(plan, groups=(saved_group,)), "Saved voice")
            panel.start(plan, group_id=group.group_id)
            changed = Mock()
            panel.selectionChanged.connect(changed)

            panel._reference_transcript_edited()

            self.assertIs(panel.current_selection[0], plan)
            self.assertTrue(panel.matches_saved_voice(candidate))
            changed.assert_not_called()
            panel.add_reference_transcript.click()
            panel.reference_transcript.setPlainText("Different exact words")
            self.assertFalse(panel.matches_saved_voice(panel._current_entry()[0]))

    def test_save_gate_applies_to_selection_policy_and_restored_actions(self):
        for mode in ("original", "generated", "cached", "policy"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                preview = generated_preview(root)
                verifier = VoiceAuditionPreviewService()
                self.addCleanup(verifier.close)
                service, decisions = Mock(), Mock()
                service.supports_prefetch = mode == "cached"
                service.peek.return_value = preview
                service.generate.return_value = preview
                service.reference_audio.side_effect = verifier.reference_audio
                pool = ManualThreadPool()
                panel = VoiceAuditionPanel(
                    decisions, preview_service=service, player=Mock(), thread_pool=pool
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                allowed = Mock(return_value=False)
                panel.can_save_selection = allowed
                if mode == "policy":
                    panel.start_policy(
                        plan,
                        group_id=group.group_id,
                        choice_id="automatic",
                        label="Auto",
                    )
                else:
                    panel.start(plan, group_id=group.group_id)
                    self.assertEqual(panel.a_use.toolTip(), "")
                    allowed.return_value = True
                    panel.refresh_save_action()
                    self.assertTrue(panel.a_use.isEnabled())
                    self.assertEqual(panel.a_use.toolTip(), "")
                    allowed.return_value = False
                    panel.refresh_save_action()
                    self.assertEqual(panel.a_use.toolTip(), "")
                    (panel.a_original if mode == "original" else panel.a_play).click()
                    if mode != "cached":
                        self.finish_task(pool.tasks.pop())

                self.assertIsNotNone(panel.current_selection)
                self.assertFalse(panel.a_use.isEnabled())
                self.assertEqual(panel.a_use.toolTip(), "")
                if mode in {"generated", "cached"}:
                    panel._show_current_candidate()
                    self.assertIsNotNone(panel.current_selection)
                    self.assertFalse(panel.a_use.isEnabled())
                panel._set_decision_actions(False)
                panel._set_decision_actions(True)
                self.assertFalse(panel.a_use.isEnabled())
                allowed.return_value = True
                panel.refresh_save_action()
                self.assertTrue(panel.a_use.isEnabled())
                self.assertEqual(panel.a_use.toolTip(), "")
                panel._set_decision_actions(False)
                panel.refresh_save_action()
                self.assertFalse(panel.a_use.isEnabled())
                panel._set_decision_actions(True)
                self.assertTrue(panel.a_use.isEnabled())

                allowed.return_value = False
                pending_tasks = tuple(pool.tasks)
                panel.use_a()
                self.assertFalse(panel.a_use.isEnabled())
                decisions.remember_many.assert_not_called()
                self.assertEqual(tuple(pool.tasks), pending_tasks)

                allowed.return_value = True
                panel._playback_failed("Playback failed")
                panel.refresh_save_action()
                self.assertTrue(panel.a_use.isEnabled())

    def test_save_gate_cannot_restore_actions_after_cancel_or_shutdown(self):
        for stop, policy in (
            ("cancel", False),
            ("shutdown", False),
            ("cancel", True),
            ("shutdown", True),
        ):
            with (
                self.subTest(stop=stop, policy=policy),
                TemporaryDirectory() as directory,
            ):
                plan, group, _manifest = ambiguous_fixture(Path(directory))
                decisions = Mock()
                panel = VoiceAuditionPanel(
                    decisions, preview_service=Mock(), thread_pool=ManualThreadPool()
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.can_save_selection = lambda: True
                panel.start(plan, group_id=group.group_id)
                self.assertEqual(panel.a_use.toolTip(), "")
                if policy:
                    panel.start_policy(
                        plan,
                        group_id=group.group_id,
                        choice_id="automatic",
                        label="Auto",
                    )
                    self.assertTrue(panel.a_use.isEnabled())
                    self.assertEqual(panel.a_use.toolTip(), "")

                getattr(panel, stop)()
                panel._set_decision_actions(True)
                panel.use_a()

                self.assertFalse(panel.a_use.isEnabled())
                self.assertEqual(panel.a_use.toolTip(), "")
                decisions.remember_many.assert_not_called()

    def test_icons_identify_the_active_playback_control(self):
        panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.shutdown)
        controls = (
            ("original", panel.a_original),
            ("preview", panel.a_play),
            ("current-original", panel.current_original),
            ("current-preview", panel.current_play),
        )
        for source in (
            None,
            "original",
            "preview",
            "current-original",
            "current-preview",
            None,
        ):
            panel._set_playing_source(source)
            if source is not None:
                active = dict(controls)[source]
                self.assertEqual(active.property("playbackState"), "preparing")
                panel._playback_state_changed(QtPcmPlayer.PlaybackState.PlayingState)
            for target, button in controls:
                with self.subTest(source=source, target=target):
                    expected = action_icon("square" if source == target else "play")
                    self.assertEqual(
                        button.icon().pixmap(24).toImage(),
                        expected.pixmap(24).toImage(),
                    )
            with patch("vntts.action_icons.action_icon") as render:
                panel._set_playing_source(source)
                render.assert_not_called()

    def test_one_play_click_generates_if_needed_and_starts_playback(self):
        for cached in (False, True):
            with self.subTest(cached=cached), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                preview = generated_preview(root)
                service, player, decisions = Mock(), Mock(), Mock()
                service.supports_prefetch = cached
                service.peek.return_value = preview if cached else None
                service.generate.return_value = preview
                pool = ManualThreadPool()
                panel = VoiceAuditionPanel(
                    decisions, preview_service=service, player=player, thread_pool=pool
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.start(plan, group_id=group.group_id)
                self.assertEqual(panel.a_play.text(), "Preview")
                panel.a_play.click()
                if not cached:
                    player.play_bytes.assert_not_called()
                    self.assertEqual(
                        panel.a_play.property("playbackState"), "preparing"
                    )
                    self.assertTrue(panel.status.isHidden())
                    pool.run_next()
                    self.application.processEvents()
                    service.generate.assert_called_once()
                else:
                    service.generate.assert_not_called()
                player.play_bytes.assert_called_once()
                self.assertEqual(panel.a_play.text(), "Preview")
                self.assertTrue(panel.a_use.isEnabled())
                decisions.remember_many.assert_not_called()

    def test_both_preview_buttons_show_preparation_without_resizing_cards(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            service = Mock(supports_prefetch=False)
            preview = generated_preview(root)
            displayed = []

            def generate(*args, progress, **kwargs):
                progress("Loading the Qwen model...")
                displayed.append(panel.preview_progress.text())
                return preview

            service.generate.side_effect = generate
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=Mock(), thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            saved_group = replace(
                group,
                candidates=(group.candidates[0],),
                candidate_inventory=(group.candidates[0],),
                narrator_candidate=None,
            )
            panel.set_current_voice(replace(plan, groups=(saved_group,)), "Saved voice")
            panel.start(plan, group_id=group.group_id)
            select_reference(panel, 1)
            panel.show()
            self.application.processEvents()
            controls = (panel.current_play, panel.a_play, panel.candidate_text.body)
            geometry = [control.geometry() for control in controls]
            size = panel.size()
            for current_voice, button in (
                (False, panel.a_play),
                (True, panel.current_play),
            ):
                with self.subTest(current_voice=current_voice):
                    button.click()
                    self.application.processEvents()
                    self.assertEqual(button.text(), "Preview")
                    self.assertEqual(button.property("playbackState"), "preparing")
                    self.assertEqual(
                        button.icon().pixmap(24).toImage(),
                        action_icon("refresh-cw").pixmap(24).toImage(),
                    )
                    self.assertEqual(
                        button.accessibleName(),
                        "Preparing current voice preview"
                        if current_voice
                        else "Preparing voice preview",
                    )
                    self.assertTrue(panel.status.isHidden())
                    self.assertTrue(panel.current_status.isHidden())
                    self.assertEqual(panel.size(), size)
                    self.assertEqual([c.geometry() for c in controls], geometry)
                    self.finish_task(pool.tasks.pop())
                    self.assertEqual(displayed.pop(), "Loading the Qwen model...")
                    service.generate.call_args.kwargs["progress"]("Outdated stage")
                    self.assertEqual(panel.preview_progress.text(), "")
                    self.assertEqual(button.text(), "Preview")
                    self.assertEqual(button.property("playbackState"), "preparing")
                    panel._playback_state_changed(
                        QtPcmPlayer.PlaybackState.PlayingState
                    )
                    self.assertEqual(button.property("playbackState"), "playing")
                    self.assertEqual(button.property("vnttsActionIcon"), "square")
                    panel.stop_playback()
                    self.application.processEvents()
                    self.assertTrue(panel.status.isHidden())
                    self.assertTrue(panel.current_status.isHidden())
                    self.assertEqual(panel.size(), size)
                    self.assertEqual([c.geometry() for c in controls], geometry)

    def test_owner_exception_restores_play_and_keeps_visible_error(self):
        panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.shutdown)
        panel.before_playback = Mock(side_effect=RuntimeError("owner unavailable"))
        panel._request_playback(Mock(), source="preview")
        self.assertEqual(panel.a_play.property("playbackState"), "idle")
        self.assertIn("owner unavailable", panel.status.toPlainText())

    def test_preview_actions_fit_compact_width_with_larger_font(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            font = panel.font()
            font.setPointSizeF(font.pointSizeF() * 2)
            panel.setFont(font)
            panel.start(plan, group_id=group.group_id)
            panel.resize(620, 440)
            panel.show()
            self.application.processEvents()

            self.assertLessEqual(panel.phrase_box.minimumSizeHint().width(), 600)
            self.assertLess(
                panel.preview_text.geometry().right(),
                panel.game_phrase_button.geometry().left(),
            )

    def test_stop_marks_preview_cancellation_as_explicit(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            service = Mock(supports_prefetch=True)
            service.peek.return_value = None
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=Mock(), thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.a_play.click()
            cancellation = panel._preview_request.cancellation
            panel.stop_playback()
            self.assertTrue(cancellation.is_set())
            self.assertFalse(cancellation.stop_requested)
            panel.a_play.click()
            cancellation = panel._queued_preview_request.cancellation
            panel.a_play.click()
            self.assertTrue(cancellation.is_set())
            self.assertTrue(cancellation.stop_requested)

    def test_switching_reference_cancels_render_and_plays_only_the_selected_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            first = generated_preview(root)
            second_path = root / "second.wav"
            second_path.write_bytes(clean_wav_bytes(amplitude=0.2))
            second = Mock(path=second_path, audio_sha256=sha256_file(second_path))
            service = Mock(supports_prefetch=True)
            service.peek.return_value = None
            service.generate.return_value = first
            player, decisions, pool = Mock(), Mock(), ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.a_play.click()
            cancellation = panel._preview_request.cancellation
            self.assertTrue(panel.reference_table.isEnabled())
            select_reference(panel, 1)
            self.assertTrue(cancellation.is_set())
            self.assertFalse(cancellation.stop_requested)
            while pool.tasks:
                self.finish_task(pool.tasks.pop(0))
            player.play_bytes.assert_not_called()
            self.assertTrue(panel.a_use.isEnabled())

            ready = {
                group.candidates[0].source_id: first,
                group.candidates[1].source_id: second,
            }
            service.peek.side_effect = lambda _plan, _group, source, **_: ready.get(
                source
            )
            for index, recording in ((1, second), (0, first)):
                select_reference(panel, index)
                player.play_bytes.assert_not_called()
                panel.a_play.click()
                player.play_bytes.assert_called_once_with(
                    recording.path.read_bytes(), source=str(recording.path)
                )
                self.assertTrue(panel.a_use.isEnabled())
                player.play_bytes.reset_mock()
            panel.stop_playback()
            self.assertEqual(panel.a_play.text(), "Preview")
            service.generate.assert_called_once_with(
                plan,
                group,
                group.candidates[0].source_id,
                text=group.sample_text,
                cancel_event=cancellation,
                progress=ANY,
            )
            decisions.remember_many.assert_not_called()
            panel._set_decision_actions(False)
            self.assertFalse(panel.a_play.isEnabled())

    def test_cached_sample_is_playable_during_render_and_selection_is_saveable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            service, player, pool = Mock(), Mock(), ManualThreadPool()
            service.supports_prefetch = True
            service.peek.return_value = None
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            service.prefetch.assert_not_called()
            panel.play_a()
            select_reference(panel, 1)
            service.peek.return_value = generated_preview(root)
            panel._refresh_runtime()
            self.assertEqual(panel.a_play.text(), "Preview")
            self.assertEqual(panel.a_play.accessibleName(), "Play voice preview")
            self.assertTrue(panel.a_use.isEnabled())
            panel.play_a()
            player.play_bytes.assert_called_once()
            self.assertTrue(panel.a_use.isEnabled())
            self.assertTrue(panel.preview_runner.active)
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertEqual(player.play_bytes.call_count, 1)
            panel.use_a()
            service.cancel.assert_called_once_with()
            pool.tasks.pop().run()
            self.application.processEvents()

    def test_voices_reuses_story_preview_when_other_routes_change(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=lambda *_args, **_kwargs: backend
            )
            owner = VoiceAuditionCoordinator(service)
            self.addCleanup(owner.close)
            ready = owner.session().generate(plan, group, group.candidates[0].source_id)
            player, pool = Mock(), ManualThreadPool()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=owner.session(), player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            updated = replace(group, decision_context_sha256="a" * 64)
            changed = replace(
                plan, groups=(updated,), synthesis_controls_sha256="b" * 64
            )
            with patch.object(service, "lookup", wraps=service.lookup) as lookup:
                panel.start(
                    changed,
                    group_id=updated.group_id,
                    selected_reference_cache_only=True,
                )
                while pool.tasks:
                    self.finish_task(pool.tasks.pop(0))
                panel.play_a()
                lookup.assert_not_called()
            self.assertFalse(pool.tasks)
            player.play_bytes.assert_called_once_with(
                ready.path.read_bytes(), source=str(ready.path)
            )

    def test_selected_reference_cache_restore_discovers_unvisited_previews_on_click(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            service, player, pool = (
                Mock(supports_prefetch=True),
                Mock(),
                ManualThreadPool(),
            )
            recording = generated_preview(root)
            ready = {}

            def restore(_plan, requests, **_options):
                for _group, source, text in requests:
                    ready[source, text] = recording

            service.restore_cached.side_effect = restore
            service.peek.side_effect = lambda _plan, _group, source, **options: (
                ready.get((source, options["text"]))
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(
                plan, group_id=group.group_id, selected_reference_cache_only=True
            )
            self.finish_task(pool.tasks.pop())
            first = panel._candidate_entries[0][0]
            second = panel._candidate_entries[1][0]
            service.restore_cached.assert_called_once_with(
                plan,
                ((group, first.source_id, group.sample_text),),
                cancel_event=ANY,
            )
            self.assertEqual(panel._availability(first), "Ready")
            self.assertEqual(panel._availability(second), "Not prepared")
            player.play_bytes.assert_not_called()

            select_reference(panel, 1)
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                service.restore_cached.call_args.args[1],
                ((group, second.source_id, group.sample_text),),
            )
            self.assertEqual(panel._availability(second), "Ready")
            player.play_bytes.assert_not_called()
            panel.play_a()
            player.play_bytes.assert_called_once_with(
                recording.path.read_bytes(), source=str(recording.path)
            )
            service.generate.assert_not_called()

            panel.game_phrase_button.click()
            panel._text_refresh_timer.stop()
            panel._refresh_sample_previews()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                service.restore_cached.call_args.args[1],
                ((group, second.source_id, group.alternate_sample_text),),
            )
            select_reference(panel, 0)
            self.assertFalse(panel._text_refresh_timer.isActive())
            self.finish_task(pool.tasks.pop())
            self.assertEqual(pool.tasks, [])
            self.assertEqual(
                service.restore_cached.call_args.args[1],
                ((group, first.source_id, group.sample_text),),
            )
            panel.play_a()
            service.generate.assert_not_called()

            panel.preview_text.setPlainText("A custom preview phrase.")
            panel._text_refresh_timer.stop()
            panel._refresh_sample_previews()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                service.restore_cached.call_args.args[1],
                ((group, first.source_id, "A custom preview phrase."),),
            )

            panel.start(plan, group_id=group.group_id)
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                service.restore_cached.call_args.args[1],
                tuple(
                    (group, candidate.source_id, panel._sample_text)
                    for candidate, *_ in panel._candidate_entries
                ),
            )

    def test_replacing_panel_session_ignores_previous_worker(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, _group, _manifest = ambiguous_fixture(root)
            service, player, pool = Mock(), Mock(), ManualThreadPool()
            service.generate.return_value = generated_preview(root)
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.play_a()
            old_request = panel._preview_request
            panel.start(plan, group_id=plan.groups[0].group_id)
            self.assertTrue(old_request.cancellation.is_set())
            pool.tasks.pop().run()
            self.application.processEvents()
            player.play_bytes.assert_not_called()
            self.assertTrue(panel.a_use.isEnabled())

    def test_shutdown_panel_replaces_injected_shared_session_before_restart(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, _group, _manifest = ambiguous_fixture(root)
            old, replacement = Mock(), Mock()
            old.supports_prefetch = replacement.supports_prefetch = True
            old.peek.return_value = replacement.peek.return_value = None
            old.new_session.return_value = replacement
            panel = VoiceAuditionPanel(Mock(), preview_service=old, player=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.shutdown()
            old.close.assert_called_once_with()
            panel.start(plan, group_id=plan.groups[0].group_id)
            self.assertIs(panel.preview_service, replacement)
            old.new_session.assert_called_once_with()
            replacement.prefetch.assert_not_called()

    def test_latest_play_request_starts_after_canceled_worker_finishes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            service, player, pool = Mock(), Mock(), ManualThreadPool()
            service.generate.return_value = generated_preview(root)
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            first_status = panel.reference_model.item(0, ReferenceColumn.STATUS)
            second_status = panel.reference_model.item(1, ReferenceColumn.STATUS)
            self.assertTrue(first_status.icon().isNull())
            self.assertEqual(first_status.toolTip(), "")
            panel.play_a()
            self.assertEqual(first_status.toolTip(), "Preparing preview")
            self.assertFalse(first_status.icon().isNull())
            first = panel._preview_request
            select_reference(panel, 1)
            panel.play_a()
            superseded = panel._queued_preview_request
            self.assertEqual(second_status.toolTip(), "Preview queued")
            self.assertFalse(second_status.icon().isNull())
            self.assertTrue(first_status.icon().isNull())
            self.assertEqual(reference_text(panel), "2")
            self.assertEqual(panel.a_play.property("playbackState"), "preparing")
            self.assertTrue(panel.status.isHidden())
            select_reference(panel, 0)
            panel.play_a()
            latest = panel._queued_preview_request
            self.assertTrue(first.cancellation.is_set())
            self.assertTrue(superseded.cancellation.is_set())
            pool.tasks.pop().run()
            self.application.processEvents()
            player.play_bytes.assert_not_called()
            self.assertIs(panel._preview_request, latest)
            self.assertEqual(first_status.toolTip(), "Preparing preview")
            self.assertTrue(second_status.icon().isNull())
            self.assertEqual(len(pool.tasks), 1)
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertEqual(service.generate.call_count, 2)
            self.assertIs(
                service.generate.call_args.kwargs["cancel_event"], latest.cancellation
            )
            self.assertEqual(
                service.generate.call_args.args[2], group.candidates[0].source_id
            )
            player.play_bytes.assert_called_once()
            self.assertEqual(first_status.toolTip(), "Preview ready")
            self.assertEqual(reference_text(panel), "1")

    def test_cancel_and_reopen_releases_shared_session_ready_pins(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        plan, group, _manifest = ambiguous_fixture(root)
        source = group.candidates[0].source_id
        backend = FakeBackend("moss-tts")
        service = VoiceAuditionPreviewService(
            root / "previews", backend_factory=lambda *_args, **_kwargs: backend
        )
        owner = VoiceAuditionCoordinator(service, background_available=lambda: False)
        self.addCleanup(owner.close)
        panel = VoiceAuditionPanel(
            Mock(), preview_service=owner.session(), player=Mock()
        )
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.shutdown)
        for _ in range(3):
            panel.start(plan, group_id=group.group_id)
            session = panel.preview_service
            session.generate(plan, group, source)
            self.assertIsNotNone(session.peek(plan, group, source, revalidate=False))
            self.assertEqual(len(owner._sessions), 1)
            panel.cancel()
            self.assertEqual(len(owner._sessions), 0)
            self.assertEqual(session._ready, {})
            self.assertTrue(session._closed)

    def test_selected_group_uses_its_game_sample_without_other_groups(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, second = with_second_group(plan, group)
            second = replace(second, sample_text="A different line from another story.")
            plan = replace(plan, groups=(group, second))
            service, pool = Mock(), ManualThreadPool()
            service.generate.return_value = generated_preview(root)
            service.supports_prefetch = True
            service.peek.return_value = None
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=Mock(), thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=second.group_id)
            service.prefetch.assert_not_called()
            service.generate.assert_not_called()
            self.assertEqual(panel.preview_text.toPlainText(), second.sample_text)
            panel.play_a()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                service.generate.call_args.kwargs["text"], second.sample_text
            )

    def test_typing_waits_for_preview_click_and_generation_leaves_qt_responsive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            service, player, pool = Mock(supports_prefetch=True), Mock(), QThreadPool()
            service.peek.return_value = None
            started, release = Event(), Event()
            gui_thread = get_ident()
            recording = generated_preview(root)

            def generate(*_args, **_kwargs):
                self.assertNotEqual(get_ident(), gui_thread)
                started.set()
                self.assertTrue(release.wait(5))
                return recording

            service.generate.side_effect = generate
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            try:
                panel.start(plan, group_id=group.group_id)
                select_reference(panel, 1)
                panel.game_phrase_button.click()
                panel.preview_text.selectAll()
                QTest.keyClicks(panel.preview_text, "A custom preview.")
                QTest.qWait(200)
                service.prefetch.assert_not_called()
                service.generate.assert_not_called()

                panel.a_play.click()
                self.assertTrue(started.wait(2))
                callbacks = []
                QTimer.singleShot(0, lambda: callbacks.append(panel.a_play.text()))
                self.application.processEvents()
                self.assertTrue(callbacks)
                self.assertTrue(panel.preview_runner.active)
                player.play_bytes.assert_not_called()
                self.assertEqual(
                    service.generate.call_args.args[2], group.candidates[1].source_id
                )
                self.assertEqual(
                    service.generate.call_args.kwargs["text"], "A custom preview."
                )
            finally:
                release.set()
                self.assertTrue(pool.waitForDone(5000))
                self.application.processEvents()
            player.play_bytes.assert_called_once()
            service.prefetch.assert_not_called()

    def test_unknown_language_keeps_story_phrase_as_default(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(
                replace(plan, synthesis_language="fr"), group_id=plan.groups[0].group_id
            )
            self.assertEqual(panel.preview_text.toPlainText(), group.sample_text)
            self.assertTrue(panel.game_phrase_button.isEnabled())

    def test_missing_game_text_uses_editable_comparison_fallback(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidates = tuple(
                replace(candidate, source_excerpts=(), reference_transcript=None)
                for candidate in group.candidates
            )
            group = replace(
                group,
                sample_text="",
                alternate_sample_text=None,
                candidates=candidates,
                candidate_inventory=candidates,
            )
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(
                replace(plan, groups=(group,)), group_id=plan.groups[0].group_id
            )
            self.assertEqual(panel.preview_text.toPlainText(), COMPARISON_PREVIEW_TEXT)
            self.assertFalse(panel.game_phrase_button.isEnabled())
            panel.preview_text.setPlainText("My own phrase.")
            self.assertEqual(panel.preview_text.toPlainText(), "My own phrase.")

    def test_game_phrase_button_cycles_all_references_without_playing_or_saving(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            plan, group = with_second_candidate(plan, group)
            candidates = (
                replace(
                    group.candidates[0],
                    source_excerpts=(group.sample_text, " Alpha. ", "  "),
                    reference_transcript="Тихо.",
                ),
                replace(
                    group.candidates[1],
                    source_excerpts=("alpha.", "Alpha.", "Je suis désolée."),
                    reference_transcript=group.alternate_sample_text,
                ),
            )
            group = replace(
                group, candidates=candidates, candidate_inventory=candidates
            )
            decisions, service, player = Mock(), Mock(), Mock()
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            for candidate in candidates:
                chosen = replace(group, source_id=candidate.source_id)
                panel.start(replace(plan, groups=(chosen,)), group_id=chosen.group_id)
                self.assertEqual(panel.preview_text.toPlainText(), group.sample_text)
                for phrase in (
                    group.alternate_sample_text,
                    "Alpha.",
                    "alpha.",
                    "Je suis désolée.",
                    "Тихо.",
                    group.sample_text,
                ):
                    panel.game_phrase_button.click()
                    self.assertEqual(panel.preview_text.toPlainText(), phrase)
            panel.preview_text.setPlainText("My own phrase.")
            panel.game_phrase_button.click()
            self.assertEqual(panel.preview_text.toPlainText(), group.sample_text)
            self.assertEqual(pool.tasks, [])
            service.generate.assert_not_called()
            player.play_bytes.assert_not_called()
            decisions.remember_many.assert_not_called()

    def test_game_phrases_omit_cues_without_changing_source_or_custom_text(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            canonical = "*whimper* ... Doris ..."
            candidates = tuple(
                replace(
                    candidate,
                    source_excerpts=("*sigh*", canonical, "Hello. *gasp*"),
                    reference_transcript="*gurgle*",
                )
                for candidate in group.candidates
            )
            group = replace(
                group,
                sample_text="*whimper*",
                alternate_sample_text=canonical,
                candidates=candidates,
                candidate_inventory=candidates,
            )
            service, player, pool = Mock(), Mock(), ManualThreadPool()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)

            self.assertEqual(panel.preview_text.toPlainText(), "... Doris...")
            self.assertEqual(panel._game_phrases, ("... Doris...", "Hello."))
            panel.game_phrase_button.click()
            self.assertEqual(panel.preview_text.toPlainText(), "Hello.")
            panel.game_phrase_button.click()
            self.assertEqual(panel.preview_text.toPlainText(), "... Doris...")
            custom = "My editable phrase. *sigh*"
            panel.preview_text.setPlainText(custom)
            self.assertEqual(panel.preview_text.toPlainText(), custom)
            self.assertEqual(group.sample_text, "*whimper*")
            self.assertEqual(group.alternate_sample_text, canonical)
            self.assertEqual(candidates[0].reference_transcript, "*gurgle*")
            self.assertEqual(pool.tasks, [])
            service.generate.assert_not_called()
            player.play_bytes.assert_not_called()

    def test_fish_game_phrases_keep_cues_with_dialogue(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            group = replace(
                group,
                sample_text="*panting*",
                alternate_sample_text="*whimper* ... [Doris] ...",
            )
            plan = replace(plan, groups=(group,), synthesis_backend="fish-s2-pro")
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)

            panel.start(plan, group_id=group.group_id)

            self.assertEqual(
                panel.preview_text.toPlainText(), "[whimper] ... Doris ..."
            )
            self.assertNotIn("[panting]", panel._game_phrases)

    def test_cue_only_game_text_uses_editable_comparison_fallback(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidates = tuple(
                replace(
                    candidate,
                    source_excerpts=("*gasp*",),
                    reference_transcript="*tsk*",
                )
                for candidate in group.candidates
            )
            group = replace(
                group,
                sample_text="*whimper*",
                alternate_sample_text="*sigh*",
                candidates=candidates,
                candidate_inventory=candidates,
            )
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            self.assertEqual(panel.preview_text.toPlainText(), COMPARISON_PREVIEW_TEXT)
            self.assertFalse(panel.game_phrase_button.isEnabled())
            panel.preview_text.setPlainText("My own phrase.")
            self.assertEqual(panel.preview_text.toPlainText(), "My own phrase.")

    def test_current_voice_preview_omits_cues_from_default_phrase(self):
        for canonical, expected in (
            ("*whimper* ... Doris ...", "... Doris..."),
            ("*whimper*", COMPARISON_PREVIEW_TEXT),
        ):
            with self.subTest(canonical=canonical), TemporaryDirectory() as directory:
                plan, group, _manifest = ambiguous_fixture(Path(directory))
                group = replace(
                    group,
                    source_id=group.candidates[0].source_id,
                    sample_text=canonical,
                )
                panel = VoiceAuditionPanel(
                    Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.set_current_voice(replace(plan, groups=(group,)), "Saved voice")
                self.assertEqual(panel.preview_text.toPlainText(), expected)
                panel.preview_text.setPlainText("My own phrase.")
                panel.set_current_voice(replace(plan, groups=(group,)), "Saved voice")
                self.assertEqual(panel.preview_text.toPlainText(), "My own phrase.")
                self.assertEqual(group.sample_text, canonical)

    def test_new_reference_context_resets_game_phrase_but_keeps_custom_comparison(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            plan, group = with_second_candidate(plan, group)
            panel = VoiceAuditionPanel(
                Mock(),
                preview_service=Mock(),
                player=Mock(),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.game_phrase_button.click()
            panel.start(plan, group_id=group.group_id)
            self.assertEqual(
                panel.preview_text.toPlainText(), group.alternate_sample_text
            )
            chosen = replace(group, source_id=group.candidates[1].source_id)
            panel.start(replace(plan, groups=(chosen,)), group_id=chosen.group_id)
            self.assertEqual(panel.preview_text.toPlainText(), group.sample_text)
            panel.preview_text.setPlainText("My comparison phrase.")
            panel.start(plan, group_id=group.group_id)
            self.assertEqual(panel.preview_text.toPlainText(), "My comparison phrase.")

    def test_reference_change_resets_game_phrase_and_reuses_previous_previews(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            service, player, pool = Mock(), Mock(), ManualThreadPool()
            service.generate.return_value = generated_preview(root)
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            for index in (0, 1):
                select_reference(panel, index)
                panel.play_a()
                self.finish_task(pool.tasks.pop())
            panel.game_phrase_button.click()
            self.assertEqual(
                panel.preview_text.toPlainText(), group.alternate_sample_text
            )
            panel.play_a()
            self.finish_task(pool.tasks.pop())
            select_reference(panel, 0)
            self.assertEqual(panel.preview_text.toPlainText(), group.sample_text)
            panel.play_a()
            select_reference(panel, 1)
            self.assertEqual(panel.preview_text.toPlainText(), group.sample_text)
            panel.play_a()
            panel.game_phrase_button.click()
            panel.play_a()
            self.assertEqual(service.generate.call_count, 3)
            self.assertEqual(pool.tasks, [])
            self.assertEqual(player.play_bytes.call_count, 6)

    def test_changing_column_in_same_reference_preserves_game_or_custom_phrase(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            panel = VoiceAuditionPanel(
                Mock(),
                preview_service=Mock(),
                player=Mock(),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            for column, text in enumerate(
                (group.alternate_sample_text, "My own phrase."), 1
            ):
                panel.preview_text.setPlainText(text)
                panel.reference_table.setCurrentIndex(
                    panel.reference_proxy.index(0, column)
                )
                self.assertEqual(panel.preview_text.toPlainText(), text)

    def test_game_subtitle_is_identified_without_showing_internal_source_id(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = replace(
                group.candidates[0],
                source_character="Player candidate Rhiannon abcdef123456",
                source_excerpts=("Good morning, traveller.",),
                source_titles=("Morning",),
                source_bank="hero3146_mainvoc.bnk",
                source_line_ids=("playable-voice:3146:main:1",),
            )
            group = replace(
                group,
                candidates=(candidate,),
                candidate_inventory=(candidate,),
            )
            plan = replace(plan, groups=(group,))
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(root / "decisions.json"),
                preview_service=Mock(),
            )
            self.addCleanup(panel.deleteLater)
            panel.start(plan, group_id=group.group_id)

            for query in ("Good morning", "Playable line", "Morning", "Game subtitle"):
                panel.reference_search.setText(query)
                self.assertTrue(panel.reference_table.currentIndex().isValid())
            panel.reference_search.clear()
            self.assertNotIn("abcdef123456", reference_text(panel))
            self.assertNotIn("abcdef123456", panel.candidate_text.body.text())
            self.assertEqual(
                panel.candidate_text.body.text(), "Good morning, traveller."
            )
            self.assertEqual(
                panel.reference_model.horizontalHeaderItem(ReferenceColumn.TEXT).text(),
                "Game subtitle",
            )
            self.assertNotIn("Greeting:", panel.candidate_text.body.text())
            panel.cancel()

    def test_reference_tooltip_wraps_only_clipped_transcript(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            base = group.candidate_inventory[0]
            long_text = "A <literal> phrase & another sentence. " * 12 + "End."
            candidates = tuple(
                replace(
                    base,
                    source_id=f"reference:{index}",
                    reference_transcript=text,
                    source_excerpts=(),
                    reference_duration_seconds=12.3,
                )
                for index, text in enumerate((long_text, "Hello.", ""))
            )
            group = replace(
                group,
                source_id=candidates[0].source_id,
                candidates=candidates,
                candidate_inventory=candidates,
                narrator_candidate=None,
            )
            panel = VoiceAuditionPanel(
                Mock(), preview_service=Mock(), thread_pool=ManualThreadPool()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)
            panel.show()
            QApplication.processEvents()
            table = panel.reference_table
            viewport = table.viewport()

            def hover(row):
                cell = table.visualRect(
                    panel.reference_proxy.index(row, ReferenceColumn.LENGTH)
                )
                point = cell.center()
                QApplication.sendEvent(
                    viewport,
                    QHelpEvent(QEvent.Type.ToolTip, point, viewport.mapToGlobal(point)),
                )

            self.addCleanup(QToolTip.hideText)
            hover(0)
            tooltip = next(
                widget
                for widget in QApplication.topLevelWidgets()
                if widget.objectName() == "qtooltip_label" and widget.isVisible()
            )
            self.assertLess(tooltip.width(), 450)
            self.assertGreater(tooltip.height(), 2 * tooltip.fontMetrics().height())
            document = QTextDocument()
            document.setHtml(QToolTip.text())
            self.assertEqual(document.toPlainText().strip(), long_text)

            with patch.object(QToolTip, "showText") as show:
                hover(1)
                hover(2)
                show.assert_not_called()

    def test_full_preview_text_is_literal_copyable_and_updates_with_phrase(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            text = (
                "<b>This is spoken literally</b>. "
                + "A long sentence for the traveller. " * 8
            ).strip()
            group = replace(group, sample_text=text)
            plan = replace(plan, groups=(group,))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock())
            self.addCleanup(panel.deleteLater)
            panel.start(plan, group_id=group.group_id)
            self.assertEqual(panel.preview_text.toPlainText(), text)
            self.assertFalse(panel.preview_text.isReadOnly())
            panel.preview_text.setFocus()
            panel.preview_text.selectAll()
            QTest.keySequence(
                panel.preview_text, QKeySequence(QKeySequence.StandardKey.Copy)
            )
            self.assertEqual(self.application.clipboard().text(), text)
            panel.preview_text.setPlainText(group.alternate_sample_text)
            self.assertEqual(
                panel.preview_text.toPlainText(), group.alternate_sample_text
            )
            panel.cancel()

    def test_start_requires_one_matching_character(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            for groups in ((), (group, group)):
                with self.subTest(groups=groups):
                    with self.assertRaisesRegex(
                        VoiceAuditionUIError, "one matching character"
                    ):
                        panel.start(
                            replace(plan, groups=groups), group_id=group.group_id
                        )
            self.assertTrue(panel.isHidden())

    def test_multiple_references_name_the_first_playback_sample(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = replace(
                group.candidates[0],
                reference_sha256s=(*group.candidates[0].reference_sha256s, "f" * 64),
            )
            group = replace(
                group, candidates=(candidate,), candidate_inventory=(candidate,)
            )
            plan = replace(plan, groups=(group,))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock(), player=Mock())
            self.addCleanup(panel.deleteLater)
            panel.start(plan, group_id=group.group_id)
            self.assertEqual(panel.a_original.text(), "Original")
            self.assertIn("first original reference", panel.a_original.toolTip())
            panel._set_playing_source("original")
            self.assertEqual(panel.a_original.text(), "Original")
            panel._set_playing_source(None)
            self.assertEqual(panel.a_original.text(), "Original")
            panel.cancel()

    def test_inspection_keeps_selected_story_voice_then_shows_menu_references(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            story = replace(
                group.candidates[0],
                source_id="character:story",
                source_bank="story.bnk",
                source_line_ids=("story:1",),
            )
            other_story = replace(
                story,
                source_id="character:other-story",
                source_excerpts=("Other story line.",),
            )
            menu = replace(
                story,
                source_id="character:menu",
                source_bank="hero3145_mainvoc.bnk",
                source_line_ids=("playable-voice:3145:1314513:22",),
                source_titles=("Hobby",),
                source_excerpts=("Original hobby line.",),
            )
            group = replace(
                group,
                source_id=story.source_id,
                candidates=(story,),
                candidate_inventory=(story, other_story, menu),
            )
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(root / "decisions.json"),
                preview_service=Mock(),
            )
            self.addCleanup(panel.deleteLater)
            panel.start(replace(plan, groups=(group,)), group_id=group.group_id)

            for query, source_row in (("Hobby", 1), ("Other story line", 2)):
                panel.reference_search.setText(query)
                self.assertEqual(panel.reference_proxy.rowCount(), 1)
                match = panel.reference_proxy.index(0, 0)
                self.assertEqual(
                    panel.reference_proxy.mapToSource(match).row(), source_row
                )
            panel.cancel()

    def test_unlinked_game_bank_reference_is_labelled_without_a_transcript(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = replace(
                group.candidates[0],
                source_excerpts=(),
                source_line_ids=(),
                candidate_origin="exact_bank_unrouted_media",
            )
            group = replace(
                group,
                candidates=(),
                candidate_inventory=(candidate,),
            )
            plan = replace(plan, groups=(group,))
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(root / "decisions.json"),
                preview_service=Mock(),
            )
            self.addCleanup(panel.deleteLater)
            panel.start(plan, group_id=group.group_id)

            panel.reference_search.setText("Unlinked game-bank audio")
            self.assertTrue(panel.reference_table.currentIndex().isValid())
            self.assertIn("Transcript unavailable", panel.candidate_text.body.text())
            panel.cancel()

    def test_shutdown_waits_for_save_without_emitting_terminal_signals(self):
        for save_error, preview_active, save_first in (
            (None, False, False),
            (OSError("save failed"), False, False),
            (None, True, False),
            (None, True, True),
        ):
            with self.subTest(
                error=save_error, preview=preview_active, save_first=save_first
            ):
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    plan, _group, _manifest = ambiguous_fixture(root)
                    decisions = Mock()
                    decisions.remember_many.side_effect = save_error
                    service = Mock()
                    service.generate.side_effect = VoiceAuditionCancelled("cancelled")
                    pool = ManualThreadPool()
                    panel = VoiceAuditionPanel(
                        decisions,
                        preview_service=service,
                        thread_pool=pool,
                        player=Mock(),
                    )
                    self.addCleanup(panel.deleteLater)
                    completed, failed = Mock(), Mock()
                    panel.completed.connect(completed)
                    panel.saveFailed.connect(failed)
                    panel.start(plan, group_id=plan.groups[0].group_id)
                    if preview_active:
                        panel.a_play.click()
                    panel._record_choice(plan.groups[0].candidates[0].source_id)
                    panel.shutdown()
                    service.close.assert_not_called()
                    tasks = list(reversed(pool.tasks)) if save_first else pool.tasks
                    for index, task in enumerate(tasks):
                        task.run()
                        self.application.processEvents()
                        if index < len(tasks) - 1:
                            service.close.assert_not_called()
                    service.close.assert_called_once_with()
                    completed.assert_not_called()
                    failed.assert_not_called()
                    self.assertFalse(panel.retry_save_button.isVisible())

    def test_cached_preview_playback_failure_preserves_saveable_selection(self):
        for failure in ("changed", "missing", "unplayable"):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                preview = generated_preview(root)
                service, decisions, player = Mock(), Mock(), Mock()
                service.generate.return_value = preview
                pool = ManualThreadPool()
                panel = VoiceAuditionPanel(
                    decisions, preview_service=service, thread_pool=pool, player=player
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.start(plan, group_id=plan.groups[0].group_id)
                panel.a_play.click()
                pool.tasks.pop().run()
                self.application.processEvents()
                self.assertTrue(panel.a_use.isEnabled())
                panel._stop_player()
                if failure == "changed":
                    preview.path.write_bytes(clean_wav_bytes(amplitude=0.2))
                elif failure == "missing":
                    preview.path.unlink()
                else:
                    player.play_bytes.return_value = None
                player.reset_mock()
                panel.a_play.click()
                self.assertTrue(panel.a_use.isEnabled())
                panel.preview_text.setPlainText(group.alternate_sample_text)
                panel.preview_text.setPlainText(group.sample_text)
                self.assertTrue(panel.a_use.isEnabled())
                decisions.remember_many.assert_not_called()
                self.assertEqual(pool.tasks, [])
                if failure != "unplayable":
                    player.play_bytes.assert_not_called()
                    self.assertEqual(panel.a_play.text(), "Preview")
                else:
                    player.play_bytes.return_value = object()
                    panel.a_play.click()
                    self.assertTrue(panel.a_use.isEnabled())
                    pool.run_next()
                    self.application.processEvents()
                    self.assertTrue(panel.a_use.isEnabled())
                    self.assertEqual(service.generate.call_count, 2)

    def test_original_plays_verified_snapshot_even_if_file_changes_after_preparation(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            service = Mock()
            verifier = VoiceAuditionPreviewService()
            self.addCleanup(verifier.close)

            def replace_reference(*arguments):
                reference = verifier.reference_audio(*arguments)
                reference.path.write_bytes(clean_wav_bytes(amplitude=0.2))
                return reference

            service.reference_audio.side_effect = replace_reference
            player, decisions = Mock(), Mock()
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.a_original.click()
            player.play_bytes.assert_not_called()
            self.assertTrue(panel.a_use.isEnabled())
            service.reference_audio.assert_not_called()
            pool.run_next()
            self.application.processEvents()
            player.play_bytes.assert_called_once()
            self.assertEqual(player.play_bytes.call_args.args[0], clean_wav_bytes())
            self.assertTrue(panel.a_use.isEnabled())
            service.generate.assert_not_called()
            decisions.remember_many.assert_not_called()

    def test_cancelled_preview_completion_preserves_pending_original_status(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, _group, manifest = ambiguous_fixture(root)
            service = Mock(spec=VoiceAuditionPreviewService)
            service.generate.return_value = generated_preview(root)
            reference = manifest.parent / "references" / "rhiannon.wav"
            service.reference_audio.return_value = VoiceAuditionReference(
                reference, reference.read_bytes()
            )
            pool, player = ManualThreadPool(), Mock()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, player=player, thread_pool=pool
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            panel.a_original.click()
            pool.run_next()
            self.application.processEvents()
            player.play_bytes.assert_not_called()
            self.assertEqual(panel.toolTip(), "Preparing original reference...")
            self.assertEqual(panel.a_original.text(), "Original")
            pool.run_next()
            self.application.processEvents()
            player.play_bytes.assert_called_once_with(
                reference.read_bytes(), source=str(reference)
            )

    def test_pending_original_can_be_stopped_or_superseded_without_late_playback(self):
        for action in (
            "stop",
            "select",
            "phrase",
            "preview",
            "cancel",
            "shutdown",
            "restart",
            "save",
        ):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, manifest = ambiguous_fixture(root)
                plan, group = with_second_candidate(plan, group)
                reference = manifest.parent / "references" / "rhiannon.wav"
                service = Mock(spec=VoiceAuditionPreviewService)
                service.reference_audio.return_value = VoiceAuditionReference(
                    reference, reference.read_bytes()
                )
                service.generate.return_value = generated_preview(root)
                pool, player = ManualThreadPool(), Mock()
                panel = VoiceAuditionPanel(
                    Mock(), preview_service=service, player=player, thread_pool=pool
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.start(plan, group_id=plan.groups[0].group_id)
                panel.a_original.click()
                self.assertTrue(panel.original_runner.active)
                self.assertEqual(panel.a_original.text(), "Original")
                self.assertTrue(panel.a_use.isEnabled())
                service.reference_audio.assert_not_called()
                # UI actions remain usable while the disk task has not finished.
                if action == "stop":
                    panel.a_original.click()
                elif action == "select":
                    select_reference(panel, 1)
                elif action == "phrase":
                    panel.preview_text.setPlainText(group.alternate_sample_text)
                elif action == "preview":
                    panel.a_play.click()
                elif action == "restart":
                    panel.start(plan, group_id=plan.groups[0].group_id)
                elif action == "save":
                    panel._record_choice(group.candidates[0].source_id)
                else:
                    getattr(panel, action)()
                self.assertFalse(panel.original_runner.active)
                pool.run_next()
                self.application.processEvents()
                player.play_bytes.assert_not_called()
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                if action == "preview":
                    player.play_bytes.assert_called_once()
                    self.assertEqual(panel.a_play.text(), "Preview")
                else:
                    player.play_bytes.assert_not_called()

    def test_retry_after_shutdown_gets_a_usable_preview_service(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, _group = with_second_candidate(plan, group)
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(root / "decisions.json"),
                player=Mock(),
                thread_pool=pool,
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            self.addCleanup(panel.preview_runner.cancel)
            previous = panel.preview_service
            panel.shutdown()
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            self.assertIsNot(panel.preview_service, previous)
            self.assertFalse(panel.preview_service._closed)
            self.assertTrue(pool.tasks)

    def test_multimedia_output_is_lazy_when_no_audition_is_started(self):
        with (
            TemporaryDirectory() as temporary_directory,
            patch("vntts.pregeneration.ui.audition.QMediaPlayer") as media_player,
        ):
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(Path(temporary_directory) / "decisions.json"),
                preview_service=Mock(),
            )
            self.addCleanup(panel.deleteLater)

            media_player.assert_not_called()
            panel.shutdown()

    def test_automatic_voice_inspector_plays_and_saves_the_selected_original(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, unresolved, manifest = ambiguous_fixture(root)
            plan, unresolved = with_second_candidate(plan, unresolved)
            candidate = unresolved.candidates[0]
            group = replace(
                unresolved,
                route="voice",
                source_id=candidate.source_id,
                source_character=candidate.source_character,
                source_speaker=candidate.source_speaker,
                reference_sha256s=candidate.reference_sha256s,
                resolution="known-character-voice",
                candidates=(candidate,),
            )
            plan = replace(
                plan,
                groups=tuple(
                    group if value.group_id == group.group_id else value
                    for value in plan.groups
                ),
            )
            decisions = VoiceDecisionStore(root / "decisions.json")
            preview_service = Mock()
            verifier = VoiceAuditionPreviewService()
            self.addCleanup(verifier.close)
            preview_service.reference_audio.side_effect = verifier.reference_audio
            pool, player = ManualThreadPool(), Mock()
            panel = VoiceAuditionPanel(
                decisions,
                preview_service=preview_service,
                player=player,
                thread_pool=pool,
            )

            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)

            self.assertEqual(panel.a_play.text(), "Preview")
            self.assertEqual(panel.a_use.text(), "Save")
            self.assertEqual(panel.reference_model.rowCount(), 2)
            self.assertTrue(reference_text(panel).startswith("1"))
            self.assertEqual(
                panel.reference_model.index(
                    panel._candidate_offset, ReferenceColumn.TEXT
                ).data(),
                "No transcript",
            )
            alternative = unresolved.candidate_inventory[1]
            select_reference(panel, 1)
            self.assertTrue(reference_text(panel).startswith("2"))
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(panel.a_use.toolTip(), "")
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            preview_service.reference_audio.assert_called_once_with(
                plan, group, alternative.source_id
            )
            reference = manifest.parent / "references" / "centurion.wav"
            player.play_bytes.assert_called_once()
            playback = player.play_bytes.call_args
            self.assertEqual(
                Path(playback.kwargs["source"]).resolve(), reference.resolve()
            )
            self.assertEqual(playback.args[0], reference.read_bytes())
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(panel.a_use.toolTip(), "")
            self.assertIsNone(
                decisions.choice_for(group.group_id, group.decision_context_sha256)
            )
            panel.a_use.click()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                decisions.choice_for(group.group_id, group.decision_context_sha256),
                alternative.source_id,
            )
            preview_service.generate.assert_not_called()

    def _assert_audition_replay_cycle(self, panel, pool, player, preview_service):
        panel.a_play.click()
        self.assertEqual(panel.a_play.text(), "Preview")
        panel.a_play.click()
        self.assertIn("Starting", panel.toolTip())
        panel._playback_state_changed(QtPcmPlayer.PlaybackState.PlayingState)
        self.assertIn("Playing", panel.toolTip())
        select_reference(panel, 1)
        panel.a_play.click()
        pool.tasks.pop().run()
        self.application.processEvents()
        panel.a_play.click()
        panel.a_play.click()
        self.assertEqual(player.play_bytes.call_count, 4)
        select_reference(panel, 0)
        self.assertTrue(panel.a_use.isEnabled())
        select_reference(panel, 1)
        self.assertTrue(panel.a_use.isEnabled())
        self.assertEqual(preview_service.generate.call_count, 2)

    def test_auto_preview_replay_candidate_cycle_and_persisted_choice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            decisions = VoiceDecisionStore(root / "decisions.json")
            preview_service = Mock()

            def generated_preview(_plan, _group, source, **_options):
                path = root / f"{source.removeprefix('character:')}.wav"
                path.write_bytes(clean_wav_bytes())
                return Mock(path=path, audio_sha256=sha256_file(path))

            preview_service.generate.side_effect = generated_preview
            player = Mock()
            pool = ManualThreadPool()
            completed = Mock()
            panel = VoiceAuditionPanel(
                decisions,
                preview_service=preview_service,
                thread_pool=pool,
                player=player,
            )
            self.addCleanup(panel.deleteLater)
            panel.completed.connect(completed)

            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            self.assertTrue(panel.a_use.isEnabled())
            self.assertTrue(panel.reference_table.isEnabled())
            self.assertTrue(panel.preview_text.isEnabled())
            pool.tasks.pop().run()
            self.application.processEvents()

            self.assertTrue(panel.a_use.isEnabled())
            self.assertTrue(reference_text(panel).startswith("1"))
            self.assertEqual(preview_service.generate.call_count, 1)
            self._assert_audition_replay_cycle(panel, pool, player, preview_service)
            for index in range(panel.reference_model.rowCount()):
                select_reference(panel, index)
            select_reference(panel, 1)
            self.assertIsNone(
                decisions.choice_for(group.group_id, group.decision_context_sha256)
            )
            self.assertTrue(panel.isVisible())
            panel.a_use.click()
            self.assertIn("Saving", panel.status.toPlainText())
            pool.tasks.pop().run()
            self.application.processEvents()

            self.assertEqual(completed.call_count, 1)
            self.assertEqual(
                VoiceDecisionStore(decisions.path).choice_for(
                    group.group_id, group.decision_context_sha256
                ),
                "character:centurion",
            )
            self.assertEqual(preview_service.generate.call_count, 2)
            preview_service.close.assert_not_called()
            panel.shutdown()
            preview_service.close.assert_called_once_with()

    def test_single_candidate_requires_save_and_back_waits_for_the_choice_on_disk(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            (candidate,) = group.candidates
            decisions = VoiceDecisionStore(root / "decisions.json")

            def saved_choice():
                return VoiceDecisionStore(decisions.path).choice_for(
                    group.group_id, group.decision_context_sha256
                )

            previews, pool = Mock(), ManualThreadPool()
            previews.generate.return_value = generated_preview(root)
            panel = VoiceAuditionPanel(
                decisions, preview_service=previews, thread_pool=pool, player=Mock()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            choices_at_completion = []
            panel.completed.connect(
                lambda: choices_at_completion.append(saved_choice())
            )
            cancelled = Mock()
            panel.cancelled.connect(cancelled)

            panel.start(plan, group_id=group.group_id)
            panel.a_play.click()
            self.finish_task(pool.tasks.pop())
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(pool.tasks, [])
            self.assertIsNone(saved_choice())

            panel.a_use.click()
            panel.cancel()
            self.assertIn("Finishing", panel.status.toPlainText())
            self.assertTrue(panel.isVisible())
            self.assertEqual(choices_at_completion, [])
            self.finish_task(pool.tasks.pop())
            self.assertEqual(choices_at_completion, [candidate.source_id])
            cancelled.assert_not_called()

    def test_unavailable_audio_runtime_blocks_preview_and_original_before_preparation(
        self,
    ):
        for original in (False, True):
            with self.subTest(original=original), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                service = Mock(spec=VoiceAuditionPreviewService)
                pool = ManualThreadPool()
                panel = VoiceAuditionPanel(
                    Mock(), preview_service=service, thread_pool=pool
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.start(plan, group_id=group.group_id)
                message = (
                    "Rust audio worker is missing; run cargo build --release --locked"
                )
                with patch(
                    "vntts.audio.runtime.check_audio_runtime",
                    side_effect=RuntimeError(message),
                ):
                    (panel.a_original if original else panel.a_play).click()
                self.assertFalse(panel.active)
                self.assertIn(message, panel.status.toPlainText())
                self.assertTrue(panel.a_use.isEnabled())
                service.generate.assert_not_called()
                service.reference_audio.assert_not_called()
                self.assertIsInstance(panel.player, QtPcmPlayer)
                panel.player = Mock()
                (panel.a_original if original else panel.a_play).click()
                self.assertTrue(panel.active)
                self.assertTrue(pool.tasks)

    def test_worker_start_failure_clears_preview_and_original_playback_state(self):
        for original in (False, True):
            with self.subTest(original=original), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                service = Mock(spec=VoiceAuditionPreviewService)
                service.generate.return_value = generated_preview(root)
                service.reference_audio.side_effect = (
                    VoiceAuditionPreviewService().reference_audio
                )
                pool = ManualThreadPool()
                player = QtPcmPlayer(
                    player_factory=Mock(
                        side_effect=RuntimeError("worker protocol mismatch")
                    )
                )
                panel = VoiceAuditionPanel(
                    Mock(), preview_service=service, thread_pool=pool, player=player
                )
                self.addCleanup(player.deleteLater)
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.start(plan, group_id=group.group_id)
                (panel.a_original if original else panel.a_play).click()
                self.finish_task(pool.tasks.pop())
                self.assertFalse(panel.active)
                self.assertIsNone(panel._playing_source)
                self.assertTrue(panel.a_use.isEnabled())
                self.assertIn("worker protocol mismatch", panel.status.toPlainText())
                self.assertEqual(panel.a_play.text(), "Preview")
                self.assertNotIn("Stop", panel.a_original.text())

    def test_failed_preview_can_recover_through_original_or_preview_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            service = Mock(spec=VoiceAuditionPreviewService)
            service.reference_audio.side_effect = (
                VoiceAuditionPreviewService().reference_audio
            )
            service.generate.side_effect = [
                RuntimeError("engine unavailable"),
                generated_preview(root),
            ]
            player = Mock()
            player.play_bytes.return_value = None
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                Mock(), preview_service=service, thread_pool=pool, player=player
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            self.assertTrue(panel.a_use.isEnabled())
            player.play_bytes.return_value = object()
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            self.assertTrue(panel.a_use.isEnabled())
            panel.a_play.click()
            with patch("vntts.support.record_game_import"):
                self.finish_task(pool.tasks.pop())
            self.assertIn(
                "Listen to the original reference", panel.status.toPlainText()
            )
            status = panel.reference_model.item(
                panel._candidate_offset, ReferenceColumn.STATUS
            )
            self.assertEqual(status.toolTip(), "Preview failed")
            self.assertFalse(status.icon().isNull())
            self.assertEqual(reference_text(panel), "1")
            self.assertIn("engine unavailable", panel.status.toPlainText())
            self.assertTrue(panel.a_original.isEnabled())
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            self.assertTrue(panel.a_use.isEnabled())
            panel.a_play.click()
            self.finish_task(pool.tasks.pop())
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(panel.a_play.text(), "Preview")
            panel.a_play.click()
            self.assertEqual(panel.a_play.text(), "Preview")
            self.assertTrue(panel.a_use.isEnabled())

    def test_keyboard_can_move_from_preview_text_to_game_phrase(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.show()
            panel.activateWindow()
            self.application.processEvents()
            panel.preview_text.setFocus()
            self.assertIs(self.application.focusWidget(), panel.preview_text)
            QTest.keyClick(panel.preview_text, Qt.Key.Key_Tab)
            self.assertIs(self.application.focusWidget(), panel.game_phrase_button)

    def test_long_status_is_copyable_scrollable_and_scales_with_font(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            panel = VoiceAuditionPanel(Mock(), preview_service=Mock())
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            panel.show()
            self.application.processEvents()
            self.assertTrue(panel.messages.isHidden())
            self.assertTrue(panel.status.isHidden())
            self.assertTrue(panel.current_status.isHidden())
            messages = (
                "Unable to prepare preview (Centurion): " + "candidate detail " * 200,
                "Unable to prepare current voice preview (Rhiannon): "
                + "current detail " * 200,
            )
            panel._set_status(messages[0], error=True)
            panel._set_playback_status(messages[1], current_voice=True, error=True)
            self.application.processEvents()
            fields = (panel.status, panel.current_status)
            heights = tuple(field.height() for field in fields)
            self.assertFalse(panel.messages.isHidden())
            for field, message in zip(fields, messages, strict=True):
                self.assertTrue(panel.messages.isAncestorOf(field))
                self.assertTrue(field.isReadOnly())
                self.assertGreater(field.verticalScrollBar().maximum(), 0)
                field.selectAll()
                field.copy()
                self.assertEqual(self.application.clipboard().text(), message)
                field.verticalScrollBar().setValue(field.verticalScrollBar().maximum())
                self.assertEqual(field.toPlainText(), message)
            font = panel.font()
            font.setPointSizeF(font.pointSizeF() * 2)
            panel.setFont(font)
            self.application.processEvents()
            for field, message, height in zip(fields, messages, heights, strict=True):
                self.assertGreater(field.height(), height)
                self.assertGreater(field.verticalScrollBar().maximum(), 0)
                self.assertEqual(field.toPlainText(), message)
            panel._set_status("")
            self.assertTrue(panel.status.isHidden())
            self.assertFalse(panel.current_status.isHidden())
            self.assertFalse(panel.messages.isHidden())
            self.assertEqual(panel.current_status.toPlainText(), messages[1])
            panel._set_playback_status("", current_voice=True)
            self.assertTrue(panel.current_status.isHidden())
            self.assertTrue(panel.messages.isHidden())

    def test_original_buttons_play_exact_references_without_synthesis_and_recheck_files(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, manifest = ambiguous_fixture(root)
            reference_a = manifest.parent / "references" / "rhiannon.wav"
            reference_b = manifest.parent / "references" / "centurion.wav"
            reference_b.write_bytes(clean_wav_bytes(amplitude=0.2))
            plan, group = with_second_candidate(plan, group)
            group = replace(group, narrator_candidate=group.candidates[1])
            plan = replace(plan, groups=(group,))
            service = Mock(spec=VoiceAuditionPreviewService)
            service.reference_audio.side_effect = (
                VoiceAuditionPreviewService().reference_audio
            )
            generated = root / "generated.wav"
            generated.write_bytes(clean_wav_bytes())
            service.generate.return_value = Mock(
                path=generated, audio_sha256=sha256_file(generated)
            )
            player = Mock()
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(root / "decisions.json"),
                preview_service=service,
                thread_pool=pool,
                player=player,
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            self.finish_task(pool.tasks.pop())
            for index, reference in enumerate((reference_a, reference_b)):
                if index:
                    select_reference(panel, index)
                    panel.a_play.click()
                    self.finish_task(pool.tasks.pop())
                calls_before = service.generate.call_count
                self.assertTrue(panel.a_original.isEnabled())
                with patch("vntts.support.record_game_import") as report:
                    panel.a_original.click()
                    self.finish_task(pool.tasks.pop())
                report.assert_any_call(
                    "voice-original-playback",
                    outcome="requested",
                    reference_sha256=sha256_file(reference),
                )
                self.assertEqual(
                    player.play_bytes.call_args.args[0], reference.read_bytes()
                )
                self.assertEqual(
                    Path(player.play_bytes.call_args.kwargs["source"]).resolve(),
                    reference.resolve(),
                )
                self.assertEqual(service.generate.call_count, calls_before)
            self.assertTrue(panel.a_use.isEnabled())
            panel.a_play.click()
            self.assertEqual(
                player.play_bytes.call_args.args[0], generated.read_bytes()
            )
            self.assertEqual(
                Path(player.play_bytes.call_args.kwargs["source"]).resolve(),
                generated.resolve(),
            )

            # Narrator selection stores "default", but its original uses its actual source.
            select_reference(panel, 2)
            panel.a_play.click()
            self.application.processEvents()
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                player.play_bytes.call_args.args[0], reference_b.read_bytes()
            )
            self.assertEqual(
                Path(player.play_bytes.call_args.kwargs["source"]).resolve(),
                reference_b.resolve(),
            )
            self.assertEqual(
                service.reference_audio.call_args.args[2], "character:centurion"
            )
            reference_b.write_bytes(b"changed")
            player.reset_mock()
            panel.a_original.click()
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            player.play_bytes.assert_not_called()
            self.assertIn("changed", panel.status.toPlainText())
            self.assertEqual(service.generate.call_count, 2)
            panel.cancel()
            player.reset_mock()
            panel._play_original()
            player.play_bytes.assert_not_called()

    def test_only_requested_samples_generate_and_cached_candidate_can_be_accepted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            plan, _second = with_second_group(plan, group)
            decisions = Mock()
            previews = Mock()
            previews.generate.return_value = generated_preview(root)
            reference = manifest.parent / "references" / "rhiannon.wav"
            previews.reference_audio.return_value = VoiceAuditionReference(
                reference, reference.read_bytes()
            )
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=previews, thread_pool=pool, player=Mock()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            previews.generate.assert_not_called()
            self.assertEqual(pool.tasks, [])
            panel.a_original.click()
            self.finish_task(pool.tasks.pop())
            previews.generate.assert_not_called()
            previews.reference_audio.assert_called_once_with(
                plan, group, group.candidates[0].source_id
            )
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(pool.tasks, [])
            panel.a_play.click()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(pool.tasks, [])
            select_reference(panel, 1)
            self.assertTrue(panel.a_use.isEnabled())
            select_reference(panel, 0)
            panel.a_play.click()
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(previews.generate.call_count, 1)
            panel.a_use.click()
            self.assertFalse(panel.a_use.isEnabled())
            self.finish_task(pool.tasks.pop())
            decisions.remember_many.assert_called_once_with(
                ((group, group.candidates[0].source_id),)
            )
            self.assertTrue(panel.isHidden())

    def test_failed_alternate_phrase_keeps_selected_voice_saveable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            previews = Mock()

            def generate(_plan, _group, source_id, **options):
                if options.get("text") == group.alternate_sample_text:
                    raise RuntimeError("alternate preview failed")
                return generated_preview(root)

            previews.generate.side_effect = generate
            decisions = Mock()
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=previews, thread_pool=pool, player=Mock()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            select_reference(panel, 1)
            panel.a_play.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            panel.preview_text.setPlainText(group.alternate_sample_text)
            panel.a_play.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertEqual(
                previews.generate.call_args.args[2], group.candidates[1].source_id
            )
            self.assertTrue(panel.a_use.isEnabled())
            self.assertIn("failed", panel.status.toPlainText())
            decisions.remember_many.assert_not_called()

    def test_save_failure_keeps_the_same_decision_available(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            decisions = VoiceDecisionStore(root / "decisions.json")
            preview_service = Mock()
            preview_service.generate.return_value = generated_preview(root)
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions,
                preview_service=preview_service,
                thread_pool=pool,
                player=Mock(),
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            completed = Mock()
            panel.completed.connect(completed)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            pool.tasks.pop().run()
            self.application.processEvents()

            with patch.object(
                decisions, "remember_many", side_effect=OSError("disk unavailable")
            ):
                panel.a_use.click()
                self.finish_task(pool.tasks.pop())

            self.assertIn("Unable to save", panel.status.toPlainText())
            self.assertTrue(panel.retry_save_button.isEnabled())
            self.assertTrue(panel.isVisible())
            completed.assert_not_called()
            self.assertIsNone(
                decisions.choice_for(group.group_id, group.decision_context_sha256)
            )
            panel.retry_save_button.click()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                VoiceDecisionStore(decisions.path).choice_for(
                    group.group_id, group.decision_context_sha256
                ),
                group.candidates[0].source_id,
            )
            completed.assert_called_once_with()
            self.assertTrue(panel.isHidden())

    def test_failed_preview_requires_an_explicit_choice_and_next_sample_can_be_accepted(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, group = with_second_candidate(plan, group)
            decisions = Mock()
            service = Mock()
            service.generate.side_effect = [
                RuntimeError("preview failed"),
                generated_preview(root),
            ]
            pool = ManualThreadPool()
            panel = VoiceAuditionPanel(
                decisions, preview_service=service, thread_pool=pool, player=Mock()
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=plan.groups[0].group_id)
            with patch("vntts.support.record_game_import") as support_event:
                panel.a_play.click()
                pool.tasks.pop().run()
                self.application.processEvents()
            support_event.assert_called_once_with(
                "voice-preview",
                outcome="failed",
                command_kind="preview",
                exception_type="RuntimeError",
                reason="preview failed",
                traceback_tail=ANY,
            )
            self.assertTrue(panel.a_use.isEnabled())
            self.assertIn("failed", panel.status.toPlainText())
            decisions.remember_many.assert_not_called()
            select_reference(panel, 1)
            panel.a_play.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertTrue(panel.a_use.isEnabled())
            decisions.remember_many.assert_not_called()
            panel.a_use.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            decisions.remember_many.assert_called_once_with(
                ((group, group.candidates[1].source_id),)
            )

    def test_retry_plays_the_custom_phrase_with_the_configured_narrator_before_save(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            narrator = VoiceCandidate(
                "preset:alba", "Alba", "alba", (), 120, "Configured narrator"
            )
            group = replace(
                group,
                narrator_candidate=narrator,
                alternate_sample_text="Another story phrase.",
            )
            plan = replace(
                plan,
                groups=(group,),
                synthesis_backend="pocket-tts",
                synthesis_profile="default",
            )
            decisions = VoiceDecisionStore(root / "decisions.json")
            previews, player, pool = Mock(), Mock(), ManualThreadPool()
            recording = generated_preview(root)
            previews.generate.side_effect = [
                RuntimeError("engine unavailable"),
                recording,
            ]
            panel = VoiceAuditionPanel(
                decisions, preview_service=previews, thread_pool=pool, player=player
            )
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.shutdown)
            panel.start(plan, group_id=group.group_id)
            select_reference(panel, panel.reference_model.rowCount() - 1)
            self.assertTrue(
                panel.reference_model.item(
                    panel._candidate_offset, ReferenceColumn.SOURCE
                )
                .text()
                .startswith("Narrator fallback")
            )
            self.assertFalse(panel.a_original.isEnabled())
            panel.preview_text.clear()
            self.assertFalse(panel.a_play.isEnabled())
            self.assertEqual(panel.a_use.toolTip(), "")

            phrase = "Only this custom phrase should be spoken."
            panel.preview_text.setPlainText(phrase)
            self.assertEqual(panel.a_use.toolTip(), "")
            panel.a_play.click()
            self.finish_task(pool.tasks.pop())
            self.assertIn("engine unavailable", panel.status.toPlainText())
            self.assertEqual(panel.preview_text.toPlainText(), phrase)
            self.assertTrue(panel.preview_text.isEnabled())
            self.assertTrue(panel.a_use.isEnabled())
            player.play_bytes.assert_not_called()

            panel.a_play.click()
            self.assertTrue(panel.a_use.isEnabled())
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                [
                    (call.args[2], call.kwargs["text"])
                    for call in previews.generate.call_args_list
                ],
                [("preset:alba", phrase), ("preset:alba", phrase)],
            )
            player.play_bytes.assert_called_once_with(
                recording.path.read_bytes(), source=str(recording.path)
            )
            self.assertTrue(panel.a_use.isEnabled())
            self.assertEqual(panel.a_use.toolTip(), "")
            self.assertIsNone(
                decisions.choice_for(group.group_id, group.decision_context_sha256)
            )
            panel.a_use.click()
            self.finish_task(pool.tasks.pop())
            self.assertEqual(
                VoiceDecisionStore(decisions.path).choice_for(
                    group.group_id, group.decision_context_sha256
                ),
                default_voice_choice_id,
            )

    def test_cancel_waits_for_preview_worker_terminal_result(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan, _group = with_second_candidate(plan, group)
            preview_service = Mock()
            preview_service.generate.side_effect = VoiceAuditionCancelled("cancelled")
            pool = ManualThreadPool()
            cancelled = Mock()
            panel = VoiceAuditionPanel(
                VoiceDecisionStore(root / "decisions.json"),
                preview_service=preview_service,
                thread_pool=pool,
                player=Mock(),
            )
            self.addCleanup(panel.deleteLater)
            panel.cancelled.connect(cancelled)
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()

            panel.cancel()
            self.assertEqual(cancelled.call_count, 0)
            preview_service.cancel.assert_not_called()
            self.assertTrue(panel._preview_request.cancellation.is_set())
            pool.tasks.pop().run()
            self.application.processEvents()

            self.assertEqual(cancelled.call_count, 1)
            preview_service.close.assert_not_called()
            panel.start(plan, group_id=plan.groups[0].group_id)
            panel.a_play.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertIn("Preview preparation stopped", panel.toolTip())
            self.assertNotIn("Preparing", panel.status.toPlainText())
            self.assertNotIn("service is closed", panel.status.toPlainText())
            panel.shutdown()
            preview_service.close.assert_called_once_with()


class OfflineAudioPreparationAuditionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.enterContext(installed_speech_models())
        self._voice_library_directory = TemporaryDirectory()
        self._voice_library_patch = patch(
            "vntts.pregeneration.ui.dialog.application_voice_library",
            return_value=VoiceLibrary(
                Path(self._voice_library_directory.name) / "library"
            ),
        )
        self._importer_patch = patch(
            "vntts.pregeneration.ui.dialog.Reverse1999GameImporter",
            side_effect=lambda: Reverse1999GameImporter(
                output_root=Path(self._voice_library_directory.name) / "game-content",
                installation_file=Path(self._voice_library_directory.name)
                / "installation.json",
            ),
        )
        self._voice_library_patch.start()
        self._importer_patch.start()

    def tearDown(self):
        self._importer_patch.stop()
        self._voice_library_patch.stop()
        self._voice_library_directory.cleanup()

    def _story_voice_dialog(self, root):
        content = inspect_story_index(write_story_index(root / "content"))
        plan, group, _manifest = ambiguous_fixture(root / "voice-fixture")
        plan, group = with_second_candidate(plan, group)
        voice_plan_store = Mock()
        voice_plan_store.create.return_value = plan
        library = VoiceLibrary(root / "voice-library")
        for name in ("rhiannon.wav", "centurion.wav"):
            library.discover(
                group.character,
                Path(plan.voice_manifest).parent / "references" / name,
            )
        library.select("Narrator", route="voice", source_id="preset:marius")
        decisions = VoiceDecisionStore(root / "decisions.json", voice_library=library)
        preview_service = Mock()
        preview_service.generate.return_value = generated_preview(root)
        input_store = Mock()
        input_store.unconfirmed_voice_groups.return_value = None
        input_store.has_saved_confirmation.return_value = False
        input_store.materialize.return_value = Mock(ready_items=1, progress_items=1)
        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=PregenerationJobStore(root / "jobs"),
            voice_plan_store=voice_plan_store,
            voice_decisions=decisions,
            audition_service=preview_service,
            preview_player=Mock(),
            input_store=input_store,
            thread_pool=pool,
            voice_library=library,
        )
        return dialog, pool, plan, group, decisions, voice_plan_store

    def test_voice_confirmation_can_return_to_story_selection(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            plan, _group, _manifest = ambiguous_fixture(root / "voice-fixture")
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.selection_panel.stories.item(0).setCheckState(
                0, Qt.CheckState.Checked
            )
            dialog.voice_planner.cached = PreparedCandidates(
                "prepared-job", root / "prepared-voices.json"
            )
            dialog._generation_input = object()
            dialog.voice_library.select(
                "Narrator", route="voice", source_id="preset:marius"
            )
            dialog.voices.show(plan)
            dialog.voice_confirmation.narrator_choice.setCurrentIndex(1)
            self.assertNotIn(
                "Marius", dialog.voice_confirmation.confirmed_narrator.text()
            )
            dialog.content_scroll.show()

            dialog.voice_confirmation.back_to_story_selection.click()

            self.assertFalse(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.selection_panel.isHidden())
            self.assertTrue(dialog.voice_confirmation.isHidden())
            self.assertTrue(dialog.content_scroll.isHidden())
            self.assertEqual(dialog.step.text(), "Story library")
            self.assertEqual(dialog.cancel_button.text(), "Cancel")
            self.assertEqual(
                dialog.selection_panel.stories.item(0).checkState(0),
                Qt.CheckState.Checked,
            )
            self.assertIsNone(dialog.voice_plan())
            self.assertIsNone(dialog.voice_planner.cached)
            self.assertIsNone(dialog.generation_input())
            self.assertEqual(
                dialog.voice_library.binding("Narrator").source_id, "preset:marius"
            )

    def test_cancelled_shared_editor_keeps_voice_confirmation_and_choices(self):
        with TemporaryDirectory() as temporary_directory:
            dialog, _pool, plan, group, decisions, _store = self._story_voice_dialog(
                Path(temporary_directory)
            )
            self.addCleanup(dialog.deleteLater)
            dialog.voices.show(plan)
            dialog.game_narrator_chooser = Mock(return_value=None)
            dialog.apply_narrator_settings = Mock()
            bindings = dialog.voice_library.bindings()
            dialog.voice_confirmation.inspect_character_voice.click()
            self.assertTrue(dialog.cancel_button.isEnabled())
            self.assertFalse(dialog.voice_confirmation.isHidden())
            self.assertEqual(dialog.voice_plan(), plan)
            self.assertTrue(dialog.continue_button.isDefault())
            self.assertTrue(dialog.cancel_button.autoDefault())
            self.assertEqual(dialog.voice_library.bindings(), bindings)
            dialog.apply_narrator_settings.assert_not_called()
            self.assertIsNone(
                decisions.choice_for(group.group_id, group.decision_context_sha256)
            )

    def test_voice_plan_separates_role_voice_status_and_coverage(self):
        with TemporaryDirectory() as temporary_directory:
            dialog, _pool, plan, group, _decisions, _store = self._story_voice_dialog(
                Path(temporary_directory)
            )
            self.addCleanup(dialog.deleteLater)
            dialog.voices.show(plan)
            item = dialog.voice_confirmation.routes.item(0)
            card = dialog.voice_confirmation.routes.itemWidget(item)
            assert card is not None
            labels = [
                label.text()
                for label in card.findChildren(QLabel)
                if label.objectName() != "voice_preview_status"
            ]
            self.assertEqual(labels[0], group.character)
            self.assertEqual(labels[1], "Narrator required")
            self.assertEqual(labels[2], "automatic (review optional)")
            self.assertEqual(labels[3], str(len(group.line_ids)))
            self.assertEqual(item.text(), "")
            self.assertIn(
                group.character,
                item.data(Qt.ItemDataRole.AccessibleTextRole),
            )

            narrator_fallback = replace(
                group,
                route="narrator",
                resolution="automatic-narrator-fallback",
            )
            saved_fallback = replace(
                narrator_fallback,
                group_id="saved-fallback",
                resolution="saved-player-decision",
            )
            self.assertEqual(
                dialog.character_voices.selection_labels(
                    (narrator_fallback, saved_fallback)
                ),
                {
                    narrator_fallback.group_id: "automatic",
                    saved_fallback.group_id: "chosen by you",
                },
            )

    def test_voice_route_card_supports_mouse_keyboard_and_double_click(self):
        with TemporaryDirectory() as temporary_directory:
            dialog, _pool, plan, group, _decisions, _store = self._story_voice_dialog(
                Path(temporary_directory)
            )
            self.addCleanup(dialog.deleteLater)
            plan, _second = with_second_group(plan, group)
            dialog.voices.show(plan)
            dialog.resize(1000, 760)
            dialog.show()
            self.application.processEvents()

            routes = dialog.voice_confirmation.routes
            routes.scrollToItem(routes.item(1))
            second = routes.visualItemRect(routes.item(1)).center()
            QTest.mouseClick(routes.viewport(), Qt.MouseButton.LeftButton, pos=second)
            self.assertEqual(routes.currentRow(), 1)
            self.assertTrue(
                dialog.voice_confirmation.inspect_character_voice.isEnabled()
            )

            routes.setCurrentRow(0)
            routes.setFocus()
            QTest.keyClick(routes, Qt.Key.Key_Down)
            self.assertEqual(routes.currentRow(), 1)
            second = routes.visualItemRect(routes.item(1)).center()
            self.assertTrue(routes.viewport().rect().contains(second))
            self.assertIs(routes.itemAt(second), routes.item(1))
            double_clicked = Mock()
            dialog.game_narrator_chooser = Mock(return_value=None)
            routes.itemDoubleClicked.connect(double_clicked)
            QTest.mouseClick(routes.viewport(), Qt.MouseButton.LeftButton, pos=second)
            QTest.mouseDClick(routes.viewport(), Qt.MouseButton.LeftButton, pos=second)
            self.assertTrue(double_clicked.called)
            role = routes.currentItem().data(Qt.ItemDataRole.UserRole)
            dialog.game_narrator_chooser.assert_called_once_with(
                dialog.settings, dialog, character=role
            )
            self.assertFalse(dialog.voice_confirmation.isHidden())

    def test_voice_plan_can_link_character_names_without_choosing_a_voice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dialog, pool, plan, group, _decisions, _store = self._story_voice_dialog(
                root
            )
            self.addCleanup(dialog.deleteLater)
            aderyn = replace(
                group,
                group_id="a" * 64,
                character="Aderyn",
                routing_role="Aderyn",
                line_ids=("line:aderyn",),
            )
            plan = replace(plan, groups=(aderyn,))
            dialog._job = Mock(job_id="job", selected_story_ids=("story",))
            dialog.voices.show(plan)
            first_item = dialog.voice_confirmation.routes.item(0)
            original_role = first_item.data(Qt.ItemDataRole.UserRole)
            first_item.setData(Qt.ItemDataRole.UserRole, "Narrator")
            dialog.voice_confirmation.routes.setCurrentRow(0)
            dialog.character_voices.update_actions()
            self.assertFalse(dialog.voice_confirmation.link_identity.isEnabled())
            first_item.setData(Qt.ItemDataRole.UserRole, original_role)
            dialog.character_voices.update_actions()
            for row in range(dialog.voice_confirmation.routes.count()):
                item = dialog.voice_confirmation.routes.item(row)
                if item.data(Qt.ItemDataRole.UserRole) == "Aderyn":
                    dialog.voice_confirmation.routes.setCurrentRow(row)
                    break
            with (
                patch(
                    "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
                    return_value=("Rhiannon", True),
                ),
                patch(
                    "vntts.pregeneration.ui.character_voices.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Yes,
                ),
            ):
                dialog.voice_confirmation.link_identity.click()

            self.assertEqual(dialog.voice_library.canonical_role("Aderyn"), "Rhiannon")
            self.assertTrue(dialog.workflow.matching_voices)
            self.assertEqual(len(pool.tasks), 1)

    def test_voice_plan_suggests_but_does_not_link_matching_names(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dialog, _pool, plan, rhiannon, _decisions, _store = (
                self._story_voice_dialog(root)
            )
            self.addCleanup(dialog.deleteLater)
            aderyn = replace(
                rhiannon,
                group_id="a" * 64,
                character="Aderyn",
                routing_role="Aderyn",
                line_ids=("line:aderyn",),
                route="voice",
                source_id=rhiannon.candidates[0].source_id,
                source_character=rhiannon.candidates[0].source_character,
                resolution="known-character-voice",
            )
            suggestion = PersonLinkSuggestion(
                left_role="Aderyn",
                right_role="Rhiannon",
                shared_portraits=("314612.png", "314623.png"),
                shared_source_banks=("activityvoc_story_hero3146.bnk",),
            )
            plan = replace(
                plan,
                groups=(aderyn, rhiannon),
                person_link_suggestions=(suggestion,),
            )
            dialog._job = Mock(
                job_id=plan.job_id,
                story_index_sha256=plan.story_index_sha256,
                selected_story_ids=(),
            )
            dialog.voices.show(plan)
            self.assertEqual(dialog.voice_confirmation.routes.count(), 2)
            self.assertTrue(dialog.voice_confirmation.route_summary.isHidden())
            self.assertIn(
                "Choose a narrator", dialog.voice_confirmation.status.toPlainText()
            )
            self.assertFalse(dialog.continue_button.isEnabled())
            for row in range(dialog.voice_confirmation.routes.count()):
                item = dialog.voice_confirmation.routes.item(row)
                accessible_text = item.data(Qt.ItemDataRole.AccessibleTextRole)
                if item.data(Qt.ItemDataRole.UserRole) == "Rhiannon":
                    self.assertTrue(accessible_text.startswith("REVIEW VOICE: "))
                    self.assertIn("Narrator required", accessible_text)
                    self.assertTrue(item.font().bold())
                    self.assertIn(
                        "Change voice",
                        item.data(Qt.ItemDataRole.AccessibleDescriptionRole),
                    )
                if item.data(Qt.ItemDataRole.UserRole) == "Aderyn":
                    self.assertTrue(
                        accessible_text.startswith("POSSIBLE SAME PERSON: ")
                    )
                    self.assertIn(
                        "Link same person",
                        item.data(Qt.ItemDataRole.AccessibleDescriptionRole),
                    )
                    dialog.voice_confirmation.routes.setCurrentRow(row)
                    break

            self.assertFalse(dialog.voice_confirmation.identity_suggestion.isHidden())
            self.assertIn(
                "Rhiannon", dialog.voice_confirmation.identity_suggestion.text()
            )
            self.assertIn(
                "2 matching portraits",
                dialog.voice_confirmation.identity_suggestion.text(),
            )
            self.assertEqual(dialog.voice_library.canonical_role("Aderyn"), "Aderyn")
            with patch(
                "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
                return_value=("", False),
            ) as choose:
                dialog.voice_confirmation.link_identity.click()
            self.assertEqual(choose.call_args.args[3][0], "Rhiannon")
            self.assertEqual(choose.call_args.args[4], 0)
            self.assertEqual(dialog.voice_library.canonical_role("Aderyn"), "Aderyn")

            second = replace(suggestion, right_role="Gwyndolyn")
            dialog.voices.plan = replace(
                plan, person_link_suggestions=(suggestion, second)
            )
            dialog.character_voices.update_actions()
            with patch(
                "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
                return_value=("", False),
            ) as choose:
                dialog.voice_confirmation.link_identity.click()
            self.assertEqual(choose.call_args.args[3][0], "")

            dialog.voice_library.link_person("Rhiannon", "Gwyndolyn")
            dialog.character_voices.update_actions()
            with patch(
                "vntts.pregeneration.ui.character_voices.QInputDialog.getItem",
                return_value=("", False),
            ) as choose:
                dialog.voice_confirmation.link_identity.click()
            self.assertEqual(choose.call_args.args[3].count("Rhiannon"), 1)
            self.assertEqual(choose.call_args.args[3][0], "Rhiannon")

            dialog._job.story_index_sha256 = "stale"
            dialog.character_voices.update_actions()
            self.assertTrue(dialog.voice_confirmation.identity_suggestion.isHidden())

    def test_voice_plan_keeps_icons_when_portrait_coverage_is_sparse(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dialog, _pool, plan, group, _decisions, _store = self._story_voice_dialog(
                root
            )
            self.addCleanup(dialog.deleteLater)
            portrait = root / "portrait.png"
            self.assertTrue(QPixmap(2, 2).save(str(portrait)))
            group = replace(
                group,
                portrait_image=str(portrait),
                portrait_image_sha256=sha256_file(portrait),
            )
            plan = replace(plan, groups=(group,))
            dialog.voices.show(plan)
            self.assertFalse(dialog.voice_confirmation.routes.item(0).icon().isNull())

            other = replace(
                group,
                group_id="b" * 64,
                character="Other character",
                routing_role="Other character",
                portrait_image=None,
                portrait_image_sha256=None,
            )
            dialog.voices.show(replace(plan, groups=(group, other)))
            self.assertTrue(
                all(
                    not dialog.voice_confirmation.routes.item(row).icon().isNull()
                    for row in range(dialog.voice_confirmation.routes.count())
                )
            )

    def test_saved_voice_replan_failure_restores_continue_for_enter(self):
        for focus_target in ("dialog", "stories"):
            with self.subTest(focus=focus_target), TemporaryDirectory() as directory:
                dialog, pool, plan, _group, _decisions, store = (
                    self._story_voice_dialog(Path(directory))
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                dialog.activateWindow()
                dialog.selection_panel.stories.item(0).setCheckState(
                    0, Qt.CheckState.Checked
                )
                dialog.continue_button.click()
                pool.tasks.pop().run()
                self.application.processEvents()
                pool.tasks.clear()
                dialog.workflow.finish()
                dialog.voices.show(plan)
                dialog.game_narrator_chooser = Mock(return_value=dialog.settings)
                store.create.side_effect = OSError("voice reference changed")
                dialog.voice_confirmation.inspect_character_voice.click()
                pool.tasks.pop().run()
                self.application.processEvents()
                self.assertFalse(dialog.selection_panel.isHidden())
                self.assertFalse(dialog.workflow.awaiting_confirmation)
                self.assertTrue(dialog.continue_button.isEnabled())
                self.assertTrue(dialog.continue_button.isDefault())
                self.assertTrue(dialog.cancel_button.autoDefault())
                clicked = Mock()
                dialog.continue_button.clicked.connect(clicked)
                target = (
                    dialog
                    if focus_target == "dialog"
                    else dialog.selection_panel.stories
                )
                target.setFocus()
                QTest.keyClick(target, Qt.Key.Key_Return)
                self.assertEqual(clicked.call_count, 1)

    def test_shared_editor_save_runs_general_planning_and_audio_check(self):
        with TemporaryDirectory() as temporary_directory:
            dialog, pool, plan, _group, _decisions, voice_plan_store = (
                self._story_voice_dialog(Path(temporary_directory))
            )
            self.addCleanup(dialog.deleteLater)
            dialog.selection_panel.stories.item(0).setCheckState(
                0, Qt.CheckState.Checked
            )
            dialog.continue_button.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertIs(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            pool.tasks.clear()
            dialog.workflow.finish()
            dialog.voices.show(plan)
            dialog.game_narrator_chooser = Mock(return_value=dialog.settings)
            dialog.voice_confirmation.inspect_character_voice.click()
            self.assertTrue(dialog.workflow.matching_voices)
            pool.tasks.pop().run()
            self.application.processEvents()
            self.assertEqual(voice_plan_store.create.call_count, 2)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.voice_confirmation.isHidden())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertIs(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            self.assertEqual(len(pool.tasks), 1)
            self.assertTrue(dialog.input_runner.active)
            self.assertIn("Checking", dialog.progress_panel.resume_status.text())

    def test_repeated_story_change_stops_until_the_user_retries(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        dialog, pool, *_ = self._story_voice_dialog(root)
        self.addCleanup(dialog.deleteLater)
        dialog.selection_panel.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
        error = PregenerationQueueError("Unable to read selected dialogue")
        error.__cause__ = StoryContentChanged("Story content checksum changed")
        dialog.input_store.materialize.side_effect = error

        for attempt in (1, 2):
            dialog.continue_button.click()
            # Match, prepare, refresh the source, then match and prepare once more.
            for _ in range(5):
                pool.tasks.pop(0).run()
                self.application.processEvents()
            self.assertFalse(pool.tasks)
            self.assertFalse(dialog.has_pending_work())
            self.assertTrue(dialog.continue_button.isEnabled())
            self.assertFalse(dialog.selection_panel.isHidden())
            self.assertEqual(dialog.input_store.materialize.call_count, 2 * attempt)

    def test_deferred_input_check_recovers_a_changed_story(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dialog, pool, _plan, _group, _decisions, _store = self._story_voice_dialog(
                root
            )
            self.addCleanup(dialog.deleteLater)
            dialog.selection_panel.stories.item(0).setCheckState(
                0, Qt.CheckState.Checked
            )
            dialog.continue_button.click()
            pool.tasks.pop().run()
            self.application.processEvents()
            pool.tasks.clear()
            cause = StoryContentChanged("Story content checksum changed")
            error = PregenerationQueueError("Unable to read selected dialogue")
            error.__cause__ = cause

            dialog._generation_input_finished(None, error)

            self.assertTrue(dialog.workflow.stage is PreparationStage.REFRESHING_STORY)
            self.assertTrue(dialog.workflow.matching_voices)
            self.assertEqual(len(pool.tasks), 1)


if __name__ == "__main__":
    unittest.main()

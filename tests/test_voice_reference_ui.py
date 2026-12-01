import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from tests.pregeneration_fixtures import (  # noqa: E402
    ambiguous_fixture,
    clean_wav_bytes,
)
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from tests.test_pregeneration_audition_ui import with_second_candidate  # noqa: E402
from vntts.document_identity import sha256_file  # noqa: E402
from vntts.pregeneration_audition import (  # noqa: E402
    VoiceAuditionCancelled,
    VoiceAuditionPreview,
    VoiceAuditionReference,
    preview_identity,
)
from vntts.pregeneration_audition_ui import VoiceAuditionPanel  # noqa: E402
from vntts.preview_content_advisor import PreviewContentAdvisor  # noqa: E402


class VoiceReferenceUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def fixture(self, root):
        plan, group, manifest = ambiguous_fixture(root)
        plan, group = with_second_candidate(plan, group)
        candidates = (
            group.candidates[0],
            replace(group.candidates[1], match_score=group.candidates[0].match_score),
        )
        group = replace(group, candidates=candidates, candidate_inventory=candidates)
        plan = replace(plan, groups=(group,))
        previews = {
            candidate.source_id: self.preview(root, plan, group, candidate)
            for candidate in candidates
        }
        pool, service, player, decisions = ManualThreadPool(), Mock(), Mock(), Mock()
        ready = {}
        service.root = root
        service.backend = None
        service.preparing = False
        service.supports_prefetch = True
        service.peek.side_effect = lambda _plan, _group, source, **_: ready.get(source)

        def generate(_plan, _group, source, *, text, cancel_event, automatic=False):
            if cancel_event.is_set():
                raise VoiceAuditionCancelled("Cancelled")
            self.assertEqual(text, group.sample_text)
            ready[source] = previews[source]
            return ready[source]

        service.generate.side_effect = generate
        reference = manifest.parent / "references" / "rhiannon.wav"
        service.reference_audio.return_value = VoiceAuditionReference(
            reference, reference.read_bytes()
        )
        panel = VoiceAuditionPanel(
            decisions,
            preview_service=service,
            player=player,
            thread_pool=pool,
        )
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.shutdown)
        return SimpleNamespace(
            panel=panel,
            pool=pool,
            service=service,
            ready=ready,
            previews=previews,
            decisions=decisions,
            player=player,
            candidates=candidates,
            group=group,
            plan=plan,
        )

    @staticmethod
    def preview(root, plan, group, candidate):
        identity = preview_identity(
            candidate,
            group.sample_text,
            backend=plan.synthesis_backend,
            model=plan.synthesis_model,
            language=plan.synthesis_language,
            profile=plan.synthesis_profile,
        )
        path = root / f"{identity}.wav"
        path.write_bytes(clean_wav_bytes())
        checksum = sha256_file(path)
        return VoiceAuditionPreview(
            identity=identity,
            group_id=group.group_id,
            candidate_source_id=candidate.source_id,
            text=group.sample_text,
            backend=plan.synthesis_backend,
            model=plan.synthesis_model,
            generation_profile=plan.synthesis_profile,
            seed=0,
            path=path,
            audio_sha256=checksum,
            sample_rate=24000,
            duration_seconds=1,
            reused=False,
        )

    def drain(self, fixture):
        for _ in range(20):
            self.application.processEvents()
            fixture.panel._refresh_runtime()
            if not fixture.pool.tasks:
                return
            fixture.pool.run_next()
        self.fail("Voice reference tasks did not finish")

    @staticmethod
    def select_reference(fixture, row):
        source_index = fixture.panel.reference_model.index(row, 0)
        fixture.panel.reference_table.setCurrentIndex(
            fixture.panel.reference_proxy.mapFromSource(source_index)
        )

    @staticmethod
    def selected_reference_row(fixture):
        return fixture.panel.reference_proxy.mapToSource(
            fixture.panel.reference_table.currentIndex()
        ).row()

    @staticmethod
    def reference_cell(fixture, row, column):
        value = fixture.panel.reference_model.index(row, column).data(
            Qt.ItemDataRole.DisplayRole
        )
        return str(value or "")

    def test_opening_keeps_existing_choice_without_synthesizing_a_preview(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            group = replace(f.group, source_id=f.candidates[1].source_id)
            f.panel.start(replace(f.plan, groups=(group,)), group_id=group.group_id)
            self.drain(f)
            self.assertEqual(f.panel._current_entry()[0].source_id, group.source_id)
            self.assertEqual(
                f.panel.reference_model.rowCount(), len(group.candidate_inventory)
            )
            f.service.prefetch.assert_not_called()
            f.service.generate.assert_not_called()
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()

    def test_ready_previews_never_run_asr_or_change_manual_choice(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(PreviewContentAdvisor, "check") as check,
            patch.object(PreviewContentAdvisor, "lookup_saved") as lookup,
        ):
            f = self.fixture(Path(directory))
            f.ready.update(f.previews)
            f.panel.start(f.plan, group_id=f.group.group_id)
            self.drain(f)
            self.assertEqual(self.selected_reference_row(f), 0)
            self.assertTrue(f.panel.a_use.isEnabled())
            self.assertEqual(self.reference_cell(f, 0, 0), "1 - Rhiannon - Ready")
            labels = {label.accessibleName() for label in f.panel.findChildren(QLabel)}
            self.assertNotIn("Generated speech content check", labels)
            buttons = {button.text() for button in f.panel.findChildren(QPushButton)}
            self.assertNotIn("Check ready previews", buttons)
            self.assertNotIn("Show suggestion", buttons)
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()
            f.panel.play_a()
            f.player.play_bytes.assert_called_once()
            self.assertEqual(f.panel.current_selection[2], f.candidates[0].source_id)
            self.drain(f)
            check.assert_not_called()
            lookup.assert_not_called()

    def test_font_scaled_playback_buttons_keep_their_size_and_alignment(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.ready.update(f.previews)
            f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
            font = f.panel.font()
            font.setPointSizeF(font.pointSizeF() * 2)
            f.panel.setFont(font)
            f.panel.resize(680, 700)
            f.panel.show()
            self.application.processEvents()
            before = (f.panel.a_play.size(), f.panel.a_original.size())
            for action in (
                f.panel.a_play,
                f.panel.a_play,
                f.panel.a_original,
                f.panel.a_original,
            ):
                action.click()
                self.application.processEvents()
                self.assertEqual(
                    before, (f.panel.a_play.size(), f.panel.a_original.size())
                )
                self.assertEqual(f.panel.a_play.y(), f.panel.a_original.y())
            f.service.generate.assert_not_called()
            f.decisions.remember_many.assert_not_called()

    def test_cached_ready_preview_has_play_action_without_waiting_for_timer(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.ready.update(f.previews)
            f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
            self.assertIn("Ready", self.reference_cell(f, 0, 0))
            self.assertEqual(f.panel.a_play.text(), "Preview")
            f.panel.a_play.click()
            f.service.generate.assert_not_called()
            f.player.play_bytes.assert_called_once()

    def add_inventory(self, f, root):
        candidates = f.candidates + tuple(
            replace(
                f.candidates[1],
                source_id=f"character:extra-{index}",
                source_speaker=f"extra-{index}",
                reference_transcript=f"Original reference {index}.",
            )
            for index in range(16)
        )
        group = replace(f.group, candidate_inventory=candidates)
        f.previews.update(
            (candidate.source_id, self.preview(root, f.plan, group, candidate))
            for candidate in candidates[2:]
        )
        return replace(f.plan, groups=(group,)), group, candidates

    def test_full_inventory_last_reference_plays_matching_original_and_returns(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            f = self.fixture(root)
            plan, group, candidates = self.add_inventory(f, root)
            f.panel.start(plan, group_id=group.group_id)
            self.drain(f)
            self.assertEqual(f.panel.reference_model.rowCount(), 18)
            self.select_reference(f, 17)
            self.assertEqual(f.panel._current_entry()[0], candidates[17])
            original = Path(plan.voice_manifest).parent / "references" / "centurion.wav"
            f.service.reference_audio.return_value = VoiceAuditionReference(
                original, original.read_bytes()
            )
            f.panel.a_original.click()
            self.drain(f)
            f.service.reference_audio.assert_called_once_with(
                plan, group, candidates[17].source_id
            )
            self.assertEqual(
                f.player.play_bytes.call_args.args[0], original.read_bytes()
            )
            self.select_reference(f, 0)
            self.assertEqual(f.panel._current_entry()[0], candidates[0])
            self.assertTrue(f.panel.a_use.isEnabled())
            f.decisions.remember_many.assert_not_called()

    def test_ready_inventory_preserves_selected_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            f = self.fixture(root)
            plan, group, candidates = self.add_inventory(f, root)
            f.panel.start(plan, group_id=group.group_id)
            self.select_reference(f, 4)
            f.service.prefetch.assert_not_called()
            self.assertNotIn("Queued", self.reference_cell(f, 4, 0))
            self.assertNotIn("Not prepared", self.reference_cell(f, 7, 0))
            f.ready.update(
                (candidate.source_id, f.previews[candidate.source_id])
                for candidate in candidates
            )
            self.drain(f)
            self.assertIn("Ready", self.reference_cell(f, 7, 0))
            self.assertNotIn("Content not checked", self.reference_cell(f, 7, 0))
            self.assertEqual(self.selected_reference_row(f), 4)

    def test_hover_and_scroll_do_not_generate_or_change_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            f = self.fixture(root)
            plan, group, candidates = self.add_inventory(f, root)
            f.panel.start(plan, group_id=group.group_id)
            f.service.prefetch.reset_mock()
            for row in range(1, len(candidates)):
                index = f.panel.reference_proxy.index(row, 0)
                f.panel.reference_table.entered.emit(index)
                f.panel.reference_table.scrollTo(index)
            self.assertFalse(f.service.prefetch.called)
            QTest.qWait(220)
            f.panel._refresh_runtime()
            f.service.prefetch.assert_not_called()
            f.service.generate.assert_not_called()
            self.assertEqual(self.selected_reference_row(f), 0)
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()

    def test_cache_completion_after_switch_to_policy_does_not_prepare_references(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.panel.start(f.plan, group_id=f.group.group_id)
            f.panel.start_policy(
                f.plan,
                group_id=f.group.group_id,
                choice_id="automatic",
                label="Automatic",
            )
            f.service.prefetch.reset_mock()
            self.drain(f)
            f.panel._cache_finished(None, None)
            f.service.prefetch.assert_not_called()
            f.service.generate.assert_not_called()

    def test_background_preparation_and_status_keep_compact_geometry(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
            f.panel.resize(680, 700)
            f.panel._set_status("Preparing preview...")
            self.application.processEvents()
            before = (
                f.panel.sizeHint(),
                f.panel.a_play.geometry(),
            )
            f.service.preparing = True
            f.panel._refresh_runtime()
            f.panel.status.setPlainText(
                "Preparing " + "a long progress description " * 30
            )
            self.application.processEvents()
            self.assertEqual(
                before,
                (
                    f.panel.sizeHint(),
                    f.panel.a_play.geometry(),
                ),
            )
            self.assertLess(f.panel.sizeHint().width(), 900)

    def test_cache_completion_preserves_manual_play_and_stop(self):
        for original in (False, True):
            with self.subTest(original=original), TemporaryDirectory() as directory:
                f = self.fixture(Path(directory))
                f.ready.update(f.previews)
                f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
                action = f.panel._play_original if original else f.panel.play_a
                action()
                stops = f.player.stop.call_count
                self.drain(f)
                self.assertEqual(self.selected_reference_row(f), 0)
                self.assertEqual(f.player.stop.call_count, stops)
                f.player.play_bytes.assert_called_once()
                self.assertTrue(f.panel.a_use.isEnabled())
                self.assertEqual(
                    f.panel.current_selection[2], f.candidates[0].source_id
                )
                self.assertEqual(
                    f.panel.a_original.accessibleName()
                    if original
                    else f.panel.a_play.accessibleName(),
                    "Preparing original reference"
                    if original
                    else "Preparing voice preview",
                )
                action()
                self.assertGreater(f.player.stop.call_count, stops)
                self.assertTrue(f.panel.a_use.isEnabled())

    def test_ready_preview_is_playable_before_and_after_state_refresh(self):
        for refresh_first in (False, True):
            with (
                self.subTest(refresh_first=refresh_first),
                TemporaryDirectory() as directory,
            ):
                f = self.fixture(Path(directory))
                f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
                self.drain(f)
                f.ready.update(f.previews)
                f.service.preparing = True
                if refresh_first:
                    f.panel._refresh_runtime()

                f.panel.play_a()
                f.player.play_bytes.assert_called_once()
                self.assertEqual(f.panel._playing_source, "preview")
                f.panel._refresh_runtime()
                self.assertTrue(f.panel.a_play.isEnabled())
                self.assertTrue(f.panel.reference_table.isEnabled())
                f.service.prefetch.assert_not_called()
                f.service.cancel.assert_not_called()

                stops = f.player.stop.call_count
                self.drain(f)
                self.assertEqual(f.player.stop.call_count, stops)
                self.assertEqual(f.panel._playing_source, "preview")

    def test_cached_previews_do_not_reselect_saved_choice(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.ready.update(f.previews)
            saved = replace(
                f.group,
                resolution="saved-player-decision",
                source_id=f.candidates[0].source_id,
            )
            f.panel.start(
                replace(f.plan, groups=(saved,)), group_id=f.plan.groups[0].group_id
            )
            self.drain(f)
            self.assertEqual(self.selected_reference_row(f), 0)
            f.service.generate.assert_not_called()
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()

    def test_cancel_stops_pending_cache_restoration(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.ready.update(f.previews)
            f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
            f.panel._refresh_runtime()
            f.panel.reference_table.entered.emit(f.panel.reference_proxy.index(1, 0))
            f.panel.cancel()
            calls = f.service.prefetch.call_count
            QTest.qWait(220)
            self.drain(f)
            self.assertEqual(f.service.prefetch.call_count, calls)
            f.service.cancel.assert_called()
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()
            self.assertTrue(f.panel.isHidden())

    def test_saving_cancels_pending_cache_restoration(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.ready.update(f.previews)
            f.panel.start(f.plan, group_id=f.plan.groups[0].group_id)
            self.assertTrue(f.panel.cache_runner.active)
            cancellation = f.panel._cache_cancel
            f.panel.play_a()
            f.panel.use_a()
            self.assertTrue(cancellation.is_set())
            self.assertFalse(f.panel.cache_runner.active)
            self.drain(f)
            f.decisions.remember_many.assert_called_once_with(
                ((f.group, f.candidates[0].source_id),)
            )
            self.assertTrue(f.panel.isHidden())

    def test_cache_hydration_restores_off_focus_rows_without_generation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            f = self.fixture(root)
            plan, group, candidates = self.add_inventory(f, root)
            f.service.restore_cached.side_effect = lambda *_args, **_kwargs: (
                f.ready.update(f.previews)
            )
            f.panel.start(plan, group_id=group.group_id)
            self.assertTrue(f.panel.cache_runner.active)
            self.drain(f)
            requests = f.service.restore_cached.call_args.args[1]
            self.assertEqual(len(requests), len(candidates))
            self.assertIn("Ready", self.reference_cell(f, 7, 0))
            self.assertNotIn("Content not checked", self.reference_cell(f, 7, 0))
            f.service.generate.assert_not_called()
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()

    def test_preview_failure_shows_reason_without_playing_or_saving(self):
        with TemporaryDirectory() as directory:
            f = self.fixture(Path(directory))
            f.panel.start(f.plan, group_id=f.group.group_id)
            self.assertTrue(f.panel.status.isHidden())
            self.assertTrue(f.panel.messages.isHidden())
            first = f.candidates[0]
            f.service.generate.side_effect = RuntimeError("Model assets are missing.")
            f.panel.a_play.click()
            self.drain(f)
            message = f.panel.status.toPlainText()
            self.assertFalse(f.panel.status.isHidden())
            self.assertFalse(f.panel.messages.isHidden())
            self.assertIn(first.source_character, message)
            self.assertIn("Model assets are missing", message)
            self.assertIn("retry", message.lower())
            f.panel.status.selectAll()
            f.panel.status.copy()
            self.assertEqual(self.application.clipboard().text(), message)
            self.select_reference(f, 1)
            self.assertTrue(f.panel.status.isHidden())
            self.assertTrue(f.panel.messages.isHidden())
            self.select_reference(f, 0)
            self.assertIn("Model assets are missing", f.panel.status.toPlainText())
            f.panel._set_status("Unable to save choices: disk full")
            f.panel._refresh_runtime()
            self.assertIn("disk full", f.panel.status.toPlainText())
            f.panel.a_play.click()
            self.assertTrue(f.panel.status.isHidden())
            self.assertTrue(f.panel.messages.isHidden())
            f.service.generate.assert_called_once()
            f.player.play_bytes.assert_not_called()
            f.decisions.remember_many.assert_not_called()

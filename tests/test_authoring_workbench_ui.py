import hashlib
import json
import os
import socket
import time
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np
from vntts_artifacts.atomic_io import atomic_write_json
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue
from vntts_artifacts.voice_manifest import VoiceManifestError, write_voice_manifest

import vntts.authoring.workbench as workbench_module
import vntts.authoring.workspace_inspection as workspace_inspection_module
from tests.authoring_fixtures import create_test_workspace, tree_hashes
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring.cohort_bundle import CohortReviewBundle
from vntts.authoring.generation_review import ReviewCommit
from vntts.authoring.workbench import (
    ReviewItem,
    load_workbench_projection_data,
    prepare_review_audio,
    review_workspace_item,
)
from vntts.process_status import process_started_at

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import (
        QByteArray,
        QEvent,
        QPoint,
        QProcess,
        QSettings,
        Qt,
        QTimer,
    )
    from PySide6.QtGui import QCloseEvent, QKeySequence
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtTest import QSignalSpy, QTest
    from PySide6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QMessageBox,
        QPushButton,
    )
    from shiboken6 import isValid

    from vntts.authoring.workbench_ui import (
        PROCESS_LOG_CHARACTER_LIMIT,
        PROCESS_LOG_TRUNCATION_MARKER,
        AuthoringWorkbenchDialog,
        VoiceReferenceController,
        _load_workbench_projection,
        _prepare_review_playback,
    )
except ModuleNotFoundError as error:
    if error.name != "PySide6":
        raise
    QApplication = None
    QProcess = None
    QEvent = None
    QPoint = None
    QSettings = None
    Qt = None
    QTimer = None
    QCloseEvent = None
    QTest = None
    QSignalSpy = None
    QMediaPlayer = None
    QMessageBox = None
    QPushButton = None
    QAbstractItemView = None
    isValid = None
    AuthoringWorkbenchDialog = None
    VoiceReferenceController = None
    _load_workbench_projection = None
    _prepare_review_playback = None
    PROCESS_LOG_CHARACTER_LIMIT = None
    PROCESS_LOG_TRUNCATION_MARKER = None


if AuthoringWorkbenchDialog is not None:
    _ProductionAuthoringWorkbenchDialog = AuthoringWorkbenchDialog

    class AuthoringWorkbenchDialog(_ProductionAuthoringWorkbenchDialog):
        """Keep small unit fixtures synchronous; async behavior has explicit tests."""

        def __init__(self, *arguments, **options):
            options.setdefault("synchronous_projection", True)
            super().__init__(*arguments, **options)


class FakeSignal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def emit(self, *arguments):
        for callback in tuple(self.callbacks):
            callback(*arguments)


class FakeProcess:
    def __init__(self, state):
        self.state_value = state
        self.readyReadStandardOutput = FakeSignal()
        self.readyReadStandardError = FakeSignal()
        self.started = FakeSignal()
        self.finished = FakeSignal()
        self.errorOccurred = FakeSignal()
        self.program = None
        self.arguments = None
        self.cwd = None
        self.environment = None
        self.terminate_calls = 0
        self.kill_calls = 0
        self.start_calls = 0
        self.channel_mode = None

    def state(self):
        return self.state_value

    def processId(self):
        return 4321

    def setWorkingDirectory(self, value):
        self.cwd = value

    def setProcessChannelMode(self, value):
        self.channel_mode = value

    def setProcessEnvironment(self, value):
        self.environment = value

    def setProgram(self, value):
        self.program = value

    def setArguments(self, value):
        self.arguments = value

    def start(self):
        self.start_calls += 1

    def terminate(self):
        self.terminate_calls += 1

    def kill(self):
        self.kill_calls += 1

    def readAllStandardOutput(self):
        return QByteArray()

    def readAllStandardError(self):
        return QByteArray()


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class AuthoringWorkbenchUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.media_player_patcher = patch("vntts.authoring.workbench_ui.QMediaPlayer")
        cls.media_player = cls.media_player_patcher.start()
        cls.media_player.MediaStatus = QMediaPlayer.MediaStatus
        cls.media_player.PlaybackState = QMediaPlayer.PlaybackState
        cls.application = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        cls.media_player_patcher.stop()

    def tearDown(self):
        for widget in self.application.topLevelWidgets():
            if isinstance(widget, AuthoringWorkbenchDialog):
                widget.process = FakeProcess(QProcess.ProcessState.NotRunning)
                widget.close()
                widget.deleteLater()
        self.application.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.application.processEvents()
        # Shared mock call history must not retain deleted Qt wrappers.
        self.media_player.reset_mock()

    def create_workspace(self, root):
        return create_test_workspace(root)[2].directory

    def settings(self, root):
        return QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat)

    def assert_inspector_control_reachable(self, dialog, control):
        content = dialog.inspector_scroll.widget()
        top = control.mapTo(content, QPoint(0, 0)).y()
        bottom = top + control.height()
        viewport_height = dialog.inspector_scroll.viewport().height()
        scrollbar = dialog.inspector_scroll.verticalScrollBar()
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(bottom - viewport_height, scrollbar.maximum() + 2)

    def wait_for(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.application.processEvents()
            if predicate():
                return
            time.sleep(0.005)
        self.fail("Timed out waiting for Qt background work")

    def clear_authoring_state(self, workspace):
        state_path = workspace / "generated-audio" / "generation-state.sqlite3"
        state = generation_database.read_state(state_path)
        state["active"] = None
        state["items"] = {}
        replace_generation_state(state_path, state)

    def mark_fixture_pending_review(self, workspace):
        state_path = workspace / "generated-audio" / "generation-state.sqlite3"
        state = generation_database.read_state(state_path)
        queue_id = next(iter(state["items"]))
        state["active"] = None
        state["items"][queue_id]["status"] = "generated"
        state["items"][queue_id]["review_status"] = "pending_review"
        replace_generation_state(state_path, state)
        return queue_id

    def mark_selected_review_heard(self, dialog):
        selected = dialog._selected_review_item()
        dialog._review_evidence.heard.add(dialog._review_evidence.identity(selected))
        dialog._update_review_actions(preserve_queue_id=True)

    def test_voice_reference_search_navigation_and_duration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            references = root / "references"
            first = references / "ada-1.wav"
            second = references / "ada-2.wav"
            write_pcm16_wav(first, np.zeros(1_600, dtype=np.float32), 16_000)
            write_pcm16_wav(second, np.zeros(3_200, dtype=np.float32), 16_000)
            manifest = root / "manifest.json"
            write_voice_manifest(
                manifest,
                {
                    "version": 2,
                    "voices": [
                        {
                            "character": "Ada",
                            "speaker": "ada",
                            "aliases": ["Narrator Ada"],
                            "references": [
                                "references/ada-1.wav",
                                "references/ada-2.wav",
                            ],
                        },
                        {
                            "character": "Zed",
                            "speaker": "zed",
                            "references": [],
                        },
                    ],
                },
            )

            controller = VoiceReferenceController(manifest)
            current = controller.current("Ada")
            moved = controller.move("Ada", 1)
            second.write_bytes(second.read_bytes()[:-1])
            self.assertIsNone(controller.current("Ada").duration_seconds)

        self.assertEqual(controller.characters(), ("Ada", "Zed"))
        self.assertEqual(controller.characters("narrator"), ("Ada",))
        self.assertEqual(current.index, 0)
        self.assertAlmostEqual(current.duration_seconds, 0.1)
        self.assertEqual(moved.index, 1)
        self.assertAlmostEqual(moved.duration_seconds, 0.2)
        self.assertIsNone(controller.current("Zed"))

    def test_textual_status_accessibility_focus_and_settings_round_trip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            settings = self.settings(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=settings)
            dialog.show()
            self.application.processEvents()

            self.assertIn("INTERRUPTED", dialog.status.text())
            self.assertIn("Resolve source audio:", dialog.outcome_details_text.text())
            self.assertIn("Other actions:", dialog.outcome_details_text.text())
            self.assertEqual(dialog.counts.text().count("<br>"), 0)
            dialog.status.setStyleSheet("")
            self.assertIn("INTERRUPTED", dialog.status.text())
            with patch(
                "vntts.authoring.workbench_ui.QAccessible.updateAccessibility"
            ) as announce:
                dialog.review_action_reason.setText(
                    "Review ready for keyboard decision"
                )
            self.assertEqual(
                announce.call_args.args[0].message(),
                "Review ready for keyboard decision",
            )
            self.assertTrue(dialog.review_table.hasFocus())
            for button in dialog.findChildren(QPushButton):
                self.assertTrue(button.accessibleName(), button.text())
                self.assertTrue(button.accessibleDescription(), button.text())

            self.assertFalse(dialog.technical.isChecked())
            dialog.review_status.setCurrentText("Approved")
            dialog.review_character.setCurrentText("Rhiannon")
            dialog.review_collection.setCurrentText("main")
            dialog.review_search.setText("dialogue")
            dialog.technical.setChecked(True)
            dialog.show_technical_columns.setChecked(True)
            dialog.splitter.setSizes([321, 654])
            dialog._save_settings()
            dialog.close()
            replacement = AuthoringWorkbenchDialog(workspace, settings=settings)

            self.assertTrue(replacement.technical.isChecked())
            self.assertFalse(replacement.review_table.isColumnHidden(6))
            self.assertFalse(replacement.review_table.isColumnHidden(8))
            self.assertGreater(replacement.splitter.sizes()[0], 0)
            self.assertEqual(replacement.review_status.currentText(), "Approved")
            self.assertEqual(replacement.review_character.currentText(), "Rhiannon")
            self.assertEqual(replacement.review_collection.currentText(), "main")
            self.assertEqual(replacement.review_search.text(), "dialogue")
            replacement.close()

    def test_voice_search_preserves_reference_until_choice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = AuthoringWorkbenchDialog(
                self.create_workspace(root), settings=self.settings(root)
            )
            manifest = root / "voices.json"
            for name in ("ada", "zed"):
                write_pcm16_wav(root / f"{name}.wav", np.zeros(1600), 16000)
            write_voice_manifest(
                manifest,
                {
                    "version": 2,
                    "voices": [
                        {
                            "character": "Ada",
                            "speaker": "ada",
                            "references": ["ada.wav"],
                        },
                        {
                            "character": "Zed",
                            "speaker": "zed",
                            "aliases": ["Narrator Zee"],
                            "references": ["zed.wav"],
                        },
                    ],
                },
            )
            dialog._load_voice_controller(VoiceReferenceController(manifest))
            dialog.show()
            self.application.processEvents()
            combo = dialog.voice_character
            initial_reference = dialog._current_reference_key
            initial_recent = dialog._recent_reference_choices
            self.assertEqual(combo.currentText(), "Ada")
            for field in (dialog.review_search, dialog.recent_choice.lineEdit()):
                self.assertTrue(field.isClearButtonEnabled())

            for query in ("ed", "narrator"):
                combo.showPopup()
                QTest.keyClicks(combo.lineEdit(), query)
                self.application.processEvents()
                self.assertTrue(combo.view().isRowHidden(combo.findText("Ada")))
                self.assertFalse(combo.view().isRowHidden(combo.findText("Zed")))
                self.assertEqual(dialog._current_reference_key, initial_reference)
                QTest.keyClick(combo.lineEdit(), Qt.Key.Key_Escape)
                self.assertEqual(combo.currentText(), "Ada")
                self.assertEqual(dialog._current_reference_key, initial_reference)
                self.assertEqual(dialog._recent_reference_choices, initial_recent)

            combo.showPopup()
            QTest.keyClicks(combo.lineEdit(), "no matching voice")
            QTest.keyClick(combo.lineEdit(), Qt.Key.Key_Return)
            self.assertEqual(dialog._current_reference_key, initial_reference)
            QTest.keyClick(combo.lineEdit(), Qt.Key.Key_Escape)
            combo.showPopup()
            QTest.keyClicks(combo.lineEdit(), "narrator")
            QTest.keyClick(combo.lineEdit(), Qt.Key.Key_Return)
            self.application.processEvents()
            self.assertEqual(combo.currentText(), "Zed")
            self.assertEqual(dialog._current_reference_key[0], "Zed")
            self.assertIn(("Zed", 0), dialog._recent_reference_choices)
            selected_reference = dialog._current_reference_key
            dialog.recent_choice.lineEdit().clear()
            self.assertEqual(dialog._current_reference_key, selected_reference)
            dialog.close()

    def test_review_shortcut_tooltips_retain_guard_reasons_after_refresh(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = AuthoringWorkbenchDialog(
                self.create_workspace(root), settings=self.settings(root)
            )
            keys = [shortcut.key() for shortcut in dialog._review_shortcuts]
            self.assertEqual(
                keys,
                [
                    QKeySequence(value)
                    for value in (
                        "Ctrl+Shift+Left",
                        "Ctrl+Shift+Right",
                        "Ctrl+R",
                        "Ctrl+Return",
                        "Ctrl+Enter",
                        "Ctrl+Backspace",
                    )
                ],
            )
            for _ in range(2):
                dialog._update_review_actions(None)
                for button in (
                    dialog.approve,
                    dialog.reject_button,
                    dialog.review_play,
                ):
                    expected = (
                        button.accessibleName()
                        if button is dialog.review_play and button.isEnabled()
                        else dialog.review_action_reason.text()
                    )
                    self.assertIn(expected, button.toolTip())
                    self.assertEqual(button.toolTip().count("Shortcut"), 1)
                    for key in dialog._review_shortcut_keys[button]:
                        self.assertIn(
                            key.toString(QKeySequence.SequenceFormat.NativeText),
                            button.toolTip(),
                        )

    def test_primary_review_hides_technical_controls_and_columns_by_default(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            base_point_size = dialog.font().pointSizeF()
            for scale in (1.5, 2.0):
                font = dialog.font()
                font.setPointSizeF(base_point_size * scale)
                dialog.setFont(font)
                dialog.resize(dialog.minimumSize())
                dialog.show()
                self.application.processEvents()

            self.assertEqual(dialog.review_character.currentText(), "All voice roles")
            self.assertEqual(
                dialog.review_character.accessibleName(), "Filter review by voice role"
            )
            self.assertEqual(dialog.review_filter_labels[0].text(), "Voice role")
            self.assertTrue(dialog.review_table.isColumnHidden(0))
            self.assertTrue(dialog.review_table.isColumnHidden(6))
            self.assertTrue(dialog.review_table.isColumnHidden(8))
            self.assertEqual(dialog.review_table.horizontalHeader().visualIndex(7), 0)
            self.assertEqual(
                dialog.review_actions_layout.indexOf(dialog.reload_authority), -1
            )
            self.assertFalse(dialog.technical.isChecked())
            self.assertIn("line ID", dialog.show_technical_columns.accessibleName())
            self.assertIn(
                "Line ID", dialog.show_technical_columns.accessibleDescription()
            )
            self.assertEqual(dialog.reload_authority.text(), "Reload workspace")
            self.assertEqual(dialog.reset_layout.text(), "Reset layout")
            self.assertEqual(dialog.approve.text(), "Approve")
            self.assertEqual(dialog.reject_button.text(), "Reject")
            self.assertEqual(dialog.review_play.text(), "Recording")
            for label, control in zip(
                dialog.review_filter_labels,
                (
                    dialog.review_character,
                    dialog.review_status,
                    dialog.review_collection,
                    dialog.review_search,
                ),
                strict=True,
            ):
                self.assertIs(label.buddy(), control)
            self.assertIs(
                dialog.specialist_review.nextInFocusChain(),
                dialog.outcome_details.header,
            )
            self.assertIs(
                dialog.outcome_details.header.nextInFocusChain(),
                dialog.generation_section.header,
            )
            self.assertIs(
                dialog.generation_section.header.nextInFocusChain(),
                dialog.collection_tree,
            )
            review_panel = dialog.splitter.widget(0)
            for control in (
                dialog.review_table,
                dialog.approve,
                dialog.reject_button,
                dialog.specialist_section,
            ):
                bottom = control.mapTo(review_panel, QPoint(0, control.height())).y()
                self.assertLessEqual(bottom, review_panel.height())

            dialog.technical.setChecked(True)
            dialog.show_technical_columns.setChecked(True)
            self.assertFalse(dialog.review_table.isColumnHidden(0))
            self.assertFalse(dialog.review_table.isColumnHidden(6))
            self.assertFalse(dialog.review_table.isColumnHidden(8))

    def test_reflow_invalidates_replaced_layout_items(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = AuthoringWorkbenchDialog(
                self.create_workspace(root), settings=self.settings(root)
            )
            layouts = (dialog.review_filters_layout, dialog.review_actions_layout)
            previous_items = [
                layout.itemAt(index)
                for layout in layouts
                for index in range(layout.count())
            ]
            self.assertEqual(len(previous_items), 14)
            self.assertTrue(all(isValid(item) for item in previous_items))

            dialog._reflow_controls()

            self.assertFalse(any(isValid(item) for item in previous_items))
            self.assertEqual([layout.count() for layout in layouts], [8, 6])

    def test_generation_and_saved_outcomes_have_discoverable_entry_points(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            dialog.show()
            self.application.processEvents()

            self.assertEqual(dialog.review_status.currentText(), "All statuses")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(dialog.review_table.item(0, 3).text(), "Approved")
            self.assertTrue(dialog.review_play.isEnabled())
            self.assertIn("Approved recording", dialog.review_action_reason.text())
            self.assertIn(
                "Preserve this generated line exactly.", dialog.review_text.text()
            )
            self.assertFalse(dialog.specialist_section.isChecked())
            self.assertTrue(dialog.choose_collections.isVisible())
            self.assertTrue(dialog.generate.isVisible())
            self.assertTrue(dialog.reload_authority.isVisible())
            self.assertIs(
                dialog.reload_authority.parentWidget(), dialog.workbench_content
            )
            dialog.choose_collections.click()
            self.application.processEvents()
            self.assertTrue(dialog.generation_section.isChecked())
            self.assertTrue(dialog.collection_tree.hasFocus())
            self.assertTrue(dialog.collection_tree.isVisibleTo(dialog))

    def test_enlarged_text_scrolls_without_clipping_review_actions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            font = dialog.font()
            font.setPointSize(max(font.pointSize() + 3, 16))
            dialog.setFont(font)
            dialog.resize(dialog.minimumSize())
            dialog.show()
            self.application.processEvents()

            scrollbar = dialog.workbench_scroll.verticalScrollBar()
            self.assertGreater(scrollbar.maximum(), 0)
            dialog.workbench_scroll.ensureWidgetVisible(dialog.review_play)
            self.application.processEvents()
            top = dialog.review_play.mapTo(
                dialog.workbench_scroll.viewport(), QPoint()
            ).y()
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(
                top + dialog.review_play.height(),
                dialog.workbench_scroll.viewport().height(),
            )
            self.assertTrue(dialog.review_text.isVisible())
            self.assertIn(
                "Preserve this generated line exactly.", dialog.review_text.text()
            )

    def test_failed_only_has_one_retry_action(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            state["active"] = None
            state["items"][queue_id] = {
                "status": "failed",
                "attempts": 3,
                "seed": 2,
                "last_error": "synthesis failed",
                "updated_at": "2026-08-17T00:00:00+00:00",
            }
            replace_generation_state(state_path, state)

            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))

            self.assertFalse(dialog.generate.isEnabled())
            self.assertTrue(dialog.retry_failed.isEnabled())
            self.assertIn("Only failed lines remain", dialog.generate.toolTip())
            self.assertIn("1 failed", dialog.generation_summary.text())

    def test_generate_excludes_failed_lines_from_mixed_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            failed = replace(
                dialog._all_reviews[0],
                queue_id="failed-id",
                status="failed",
                review_status=None,
                audio=None,
                authority=None,
            )
            dialog._all_reviews = (failed,)
            dialog.collection_selection = replace(
                dialog.collection_selection,
                readiness=replace(
                    dialog.collection_selection.readiness,
                    pending=1,
                    failed=1,
                    ready=2,
                    queue_ids=("pending-id", "failed-id"),
                ),
            )
            dialog._start_child = Mock()

            dialog.start_generation()

            dialog._start_child.assert_called_once_with(("pending-id",))

    def test_large_terminal_history_defaults_to_pending_filter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)

            def large_projection(*args):
                projection = _load_workbench_projection(*args)
                original = projection.reviews[0]
                return replace(
                    projection,
                    reviews=tuple(
                        replace(
                            original,
                            queue_id=f"approved-{index:03d}",
                            line_id=f"line-{index:03d}",
                        )
                        for index in range(501)
                    ),
                )

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                projection_loader=large_projection,
                synchronous_projection=True,
            )

            self.assertEqual(dialog.review_status.currentText(), "Awaiting review")
            self.assertEqual(dialog.review_table.rowCount(), 0)
            self.assertIn("501 saved outcome", dialog.review_scope.text())

    def test_approved_recording_can_play_while_another_process_generates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            atomic_write_json(
                workspace / "generated-audio/.generation-lease.json",
                {
                    "schema": "vntts.authoring-generation-lease",
                    "schema_version": 1,
                    "queue_sha256": sha256_file(workspace / "queue.jsonl"),
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "process_started_at": process_started_at(os.getpid()),
                    "lease_id": "other-generation-window",
                    "started_at": "2026-08-17T00:00:00+00:00",
                },
                sort_keys=True,
            )

            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))

            self.assertIn("RUNNING ELSEWHERE", dialog.status.text())
            self.assertTrue(dialog.review_play.isEnabled())
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertIn(
                "You can play this recording", dialog.review_action_reason.text()
            )

    def test_escape_rejects_dialog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            dialog.show()

            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.application.processEvents()

            self.assertEqual(dialog.result(), dialog.DialogCode.Rejected)

    def test_legacy_narrator_filter_migrates_to_single_speaker_scope(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            settings = self.settings(root)
            settings.beginGroup("authoring/workbench")
            settings.setValue("review-character", "Narrator")
            settings.setValue("review-exclude-narrator", True)
            settings.endGroup()

            dialog = AuthoringWorkbenchDialog(workspace, settings=settings)

            self.assertEqual(dialog.review_character.currentText(), "Characters only")
            dialog._save_settings()
            settings.beginGroup("authoring/workbench")
            self.assertEqual(
                settings.value("review-character"), dialog.characters_scope
            )
            self.assertIsNone(settings.value("review-exclude-narrator"))
            settings.endGroup()

    def test_inspector_scroll_callback_does_not_outlive_dialog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = AuthoringWorkbenchDialog(
                self.create_workspace(root), settings=self.settings(root)
            )
            dialog.show()
            self.application.processEvents()
            dialog.generation_section.setChecked(False)
            with patch("sys.excepthook") as exception_hook:
                dialog.generation_section.setChecked(True)
                dialog.close()
                dialog.deleteLater()
                self.application.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
                self.application.processEvents()
            exception_hook.assert_not_called()

    def test_scrollable_inspector_keeps_every_expanded_section_reachable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            settings = self.settings(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=settings)
            dialog.show()
            self.application.processEvents()

            self.assertEqual(dialog.minimumWidth(), 900)
            self.assertEqual(dialog.minimumHeight(), 640)
            self.assertFalse(dialog.generation_section.isChecked())
            self.assertFalse(dialog.outcome_details.isChecked())
            self.assertFalse(dialog.readiness_details.isChecked())
            self.assertFalse(dialog.voice_box.isChecked())
            self.assertFalse(dialog.technical.isChecked())
            self.assertGreaterEqual(dialog.splitter.widget(0).height(), 320)
            for section in (
                dialog.generation_section,
                dialog.outcome_details,
                dialog.readiness_details,
                dialog.voice_box,
                dialog.technical,
            ):
                self.assertTrue(section.header.isCheckable())
                self.assertTrue(section.header.accessibleName())
                self.assert_inspector_control_reachable(dialog, section.header)

            dialog.resize(1_440, 900)
            for section in (
                dialog.generation_section,
                dialog.outcome_details,
                dialog.readiness_details,
                dialog.voice_box,
                dialog.technical,
            ):
                section.setChecked(True)
            self.application.processEvents()
            self.assertGreaterEqual(dialog.splitter.widget(0).height(), 320)
            for control in (
                dialog.narrator,
                dialog.outcome_details_text,
                dialog.readiness_text,
                dialog.recent_choice,
                dialog.process_log,
                dialog.copy_diagnostics,
                dialog.reset_layout,
                dialog.show_technical_columns,
            ):
                self.assertTrue(control.isVisibleTo(dialog.inspector_scroll))
                self.assert_inspector_control_reachable(dialog, control)

            dialog._save_settings()
            dialog.close()
            reopened = AuthoringWorkbenchDialog(workspace, settings=settings)
            reopened.show()
            self.application.processEvents()
            self.assertTrue(reopened.generation_section.isChecked())
            self.assertTrue(reopened.outcome_details.isChecked())
            self.assertTrue(reopened.readiness_details.isChecked())
            self.assertTrue(reopened.voice_box.isChecked())
            self.assertTrue(reopened.technical.isChecked())
            for control in (
                reopened.narrator,
                reopened.outcome_details_text,
                reopened.readiness_text,
                reopened.recent_choice,
                reopened.process_log,
                reopened.reset_layout,
                reopened.show_technical_columns,
            ):
                self.assert_inspector_control_reachable(reopened, control)

            reopened._reset_layout()
            self.assertFalse(reopened.generation_section.isChecked())
            self.assertFalse(reopened.outcome_details.isChecked())
            self.assertFalse(reopened.readiness_details.isChecked())
            self.assertFalse(reopened.voice_box.isChecked())
            self.assertFalse(reopened.technical.isChecked())
            self.assertTrue(reopened.review_table.isColumnHidden(6))
            self.assertTrue(reopened.review_table.isColumnHidden(8))
            self.assertEqual(reopened.inspector_scroll.verticalScrollBar().value(), 0)

    def test_current_attempt_projects_exact_fields_and_live_elapsed_time(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id, item = next(iter(state["items"].items()))
            queue_item = next(
                candidate
                for candidate in VoiceGenerationQueue.load(
                    workspace / "queue.jsonl"
                ).items
                if candidate.queue_id == queue_id
            )
            state["active"] = {
                "queue_id": queue_id,
                "line_id": item["line_id"],
                "speaker": "Rhiannon",
                "text": queue_item.text,
                "phase": "retrying",
                "attempt": 2,
                "attempt_limit": 3,
                "total_attempts": 4,
                "seed": 12,
                "started_at": "2026-08-17T00:00:00+00:00",
                "updated_at": "2026-08-17T00:01:00+00:00",
                "last_error": "Earlier limited render",
            }
            replace_generation_state(state_path, state)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                clock=lambda: datetime(2026, 8, 17, 0, 2, 5, tzinfo=timezone.utc),
            )

            self.assertIn(item["line_id"], dialog.active.text())
            self.assertIn("Rhiannon", dialog.active.text())
            self.assertIn("retrying", dialog.active.text())
            self.assertIn("attempt 2 of 3", dialog.active.text())
            self.assertIn("Earlier limited render", dialog.active.text())
            self.assertIn("elapsed 2:05", dialog.active.text())

    def test_child_program_arguments_cwd_and_failed_retry_are_separate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.clear_authoring_state(workspace)
            process = FakeProcess(QProcess.ProcessState.NotRunning)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                process=process,
            )

            dialog.start_generation()

            self.assertEqual(process.start_calls, 1)
            self.assertEqual(process.program, os.sys.executable)
            self.assertIn("--workspace", process.arguments)
            self.assertEqual(process.cwd, str(workspace))
            self.assertIsNotNone(process.environment)
            self.assertNotIn(
                " ".join([process.program, *process.arguments]), process.arguments
            )

    def test_collection_selection_persists_and_drives_exact_child_filter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.clear_authoring_state(workspace)
            settings = self.settings(root)
            process = FakeProcess(QProcess.ProcessState.NotRunning)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=settings, process=process
            )
            captured = []

            def command(_workspace, *, queue_ids=None, **_kwargs):
                captured.append(queue_ids)
                return (os.sys.executable, "-c", "pass")

            with patch(
                "vntts.authoring.workbench_ui.generation_command",
                side_effect=command,
            ):
                dialog.start_generation()

            self.assertEqual(
                captured, [dialog.collection_selection.readiness.queue_ids]
            )
            self.assertEqual(len(captured[0]), 1)
            process.state_value = QProcess.ProcessState.NotRunning
            dialog.collection_tree.topLevelItem(0).setCheckState(
                0, Qt.CheckState.Unchecked
            )
            self.application.processEvents()
            self.assertEqual(
                dialog.collection_selection.collection_ids, ("source-only",)
            )
            self.assertIn("NO QUEUED ITEMS IN SELECTION", dialog.status.text())
            for index in range(dialog.collection_tree.topLevelItemCount()):
                dialog.collection_tree.topLevelItem(index).setCheckState(
                    0, Qt.CheckState.Unchecked
                )
            self.application.processEvents()

            self.assertEqual(dialog.collection_selection.collection_ids, ())
            self.assertEqual(dialog.collection_selection.queue_ids, ())
            self.assertFalse(dialog.generate.isEnabled())
            self.assertIn("NO COLLECTION SELECTED", dialog.status.text())
            before = process.start_calls
            dialog.start_generation()
            self.assertEqual(process.start_calls, before)
            self.assertIn("no ready pending lines", dialog.status.text())
            dialog.close()

            reopened = AuthoringWorkbenchDialog(workspace, settings=settings)
            self.assertEqual(reopened.collection_selection.collection_ids, ())
            self.assertTrue(
                all(
                    reopened.collection_tree.topLevelItem(index).checkState(0)
                    == Qt.CheckState.Unchecked
                    for index in range(reopened.collection_tree.topLevelItemCount())
                )
            )

    def test_generation_actions_wait_for_current_collection_projection(self):
        for retry in (False, True):
            with self.subTest(retry=retry), TemporaryDirectory() as directory:
                root = Path(directory)
                workspace = self.create_workspace(root)
                if retry:
                    state_path = workspace / "generated-audio/generation-state.sqlite3"
                    state = generation_database.read_state(state_path)
                    queue_id = next(iter(state["items"]))
                    state["active"] = None
                    state["items"][queue_id] = {
                        "status": "failed",
                        "attempts": 1,
                        "seed": 0,
                        "last_error": "synthesis failed",
                        "updated_at": "2026-08-17T00:00:00+00:00",
                    }
                    replace_generation_state(state_path, state)
                else:
                    self.clear_authoring_state(workspace)
                dialog = AuthoringWorkbenchDialog(
                    workspace, settings=self.settings(root)
                )
                action = dialog.start_failed_retry if retry else dialog.start_generation
                button = dialog.retry_failed if retry else dialog.generate
                self.assertTrue(button.isEnabled())
                dialog._start_child = Mock()
                started = Event()
                release = Event()

                def slow_loader(*arguments):
                    started.set()
                    if not release.wait(3):
                        raise TimeoutError("Workspace projection was not released")
                    return _load_workbench_projection(*arguments)

                dialog._synchronous_projection = False
                dialog._projection_loader = slow_loader
                main = next(
                    dialog.collection_tree.topLevelItem(index)
                    for index in range(dialog.collection_tree.topLevelItemCount())
                    if dialog.collection_tree.topLevelItem(index).data(
                        0, Qt.ItemDataRole.UserRole
                    )
                    == "main"
                )
                try:
                    main.setCheckState(0, Qt.CheckState.Unchecked)
                    self.assertTrue(dialog._selection_refresh_pending)
                    self.assertIn("UPDATING", dialog.status.text())
                    self.assertFalse(button.isEnabled())
                    action()
                    dialog._start_child.assert_not_called()

                    self.wait_for(started.is_set)
                    self.assertTrue(dialog._projection_active)
                    self.assertIn("UPDATING", dialog.status.text())
                    self.assertFalse(button.isEnabled())
                    action()
                    dialog._start_child.assert_not_called()
                finally:
                    release.set()
                    self.wait_for(lambda: not dialog._projection_active)

                self.assertEqual(
                    dialog.collection_selection.collection_ids, ("source-only",)
                )
                self.assertFalse(button.isEnabled())
                dialog._synchronous_projection = True
                action()
                dialog._start_child.assert_not_called()

    def test_review_scope_is_independent_from_empty_generation_scope(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            queue_id = self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))

            self.assertEqual(dialog.review_status.currentText(), "Awaiting review")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(dialog._selected_review_item().queue_id, queue_id)
            for index in range(dialog.collection_tree.topLevelItemCount()):
                dialog.collection_tree.topLevelItem(index).setCheckState(
                    0, Qt.CheckState.Unchecked
                )
            self.application.processEvents()

            self.assertEqual(dialog.collection_selection.collection_ids, ())
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertIn(
                "review remains independently available", dialog.status.text()
            )
            self.assertIn("Showing 1 of 1", dialog.review_scope.text())

    def test_successful_empty_review_uses_refresh_not_retry_language(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.clear_authoring_state(workspace)

            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))

            self.assertIsNotNone(dialog.summary)
            self.assertEqual(dialog.review_table.rowCount(), 0)
            self.assertEqual(dialog.reload_authority.text(), "Reload workspace")
            self.assertIn("No generated audio yet", dialog.review_scope.text())
            self.assertIn(
                "No generated audio to review yet", dialog.review_action_reason.text()
            )

    def test_reset_review_filters_restores_all_saved_outcomes_without_editing_them(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            before = tree_hashes(workspace)
            selection = dialog.collection_selection
            outcomes = dialog._all_reviews
            self.assertTrue(outcomes)
            dialog.review_character.setCurrentIndex(dialog.review_character.count() - 1)
            dialog.review_collection.setCurrentIndex(
                dialog.review_collection.count() - 1
            )
            dialog.review_status.setCurrentText("Awaiting review")
            dialog.review_search.setText("no matching line")
            self.assertEqual(dialog.review_table.rowCount(), 0)
            self.assertTrue(dialog.reset_review_filters.isEnabled())
            self.assertIn("Reset filters", dialog.review_scope.text())
            self.assertIn("1 saved outcome.", dialog.review_scope.text())

            dialog.reset_review_filters.click()

            self.assertEqual(
                dialog.review_character.currentData(), dialog.all_speakers_scope
            )
            self.assertEqual(dialog.review_status.currentText(), "All statuses")
            self.assertEqual(dialog.review_collection.currentText(), "All collections")
            self.assertEqual(dialog.review_search.text(), "")
            self.assertEqual(dialog.review_table.rowCount(), len(outcomes))
            self.assertFalse(dialog.reset_review_filters.isEnabled())
            self.assertEqual(dialog._all_reviews, outcomes)
            self.assertEqual(dialog.collection_selection, selection)
            self.assertEqual(tree_hashes(workspace), before)
            dialog._save_settings()
            replacement = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root)
            )
            self.assertEqual(replacement.review_status.currentText(), "All statuses")
            self.assertEqual(replacement.review_table.rowCount(), len(outcomes))

    def test_reset_filters_during_initial_load_overrides_restored_filters(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            settings = self.settings(root)
            settings.beginGroup(AuthoringWorkbenchDialog.settings_group)
            settings.setValue(
                "review-character", AuthoringWorkbenchDialog.characters_scope
            )
            settings.setValue("review-collection", "main")
            settings.setValue("review-status", "Awaiting review")
            settings.setValue("review-search", "missing text")
            settings.endGroup()
            release = Event()

            def held_loader(*arguments):
                release.wait(3)
                return _load_workbench_projection(*arguments)

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=settings,
                projection_loader=held_loader,
                synchronous_projection=False,
            )
            try:
                self.assertTrue(dialog._projection_active)
                self.assertEqual(
                    dialog._stored_review_character_scope, dialog.characters_scope
                )
                self.assertEqual(dialog._stored_review_collection, "main")
                dialog.reset_review_filters.click()
            finally:
                release.set()
            self.wait_for(lambda: not dialog._projection_active)
            self.assertEqual(
                dialog.review_character.currentData(), dialog.all_speakers_scope
            )
            self.assertEqual(dialog.review_collection.currentText(), "All collections")
            self.assertEqual(dialog.review_status.currentText(), "All statuses")
            self.assertEqual(dialog.review_table.rowCount(), len(dialog._all_reviews))
            self.assertFalse(dialog.reset_review_filters.isEnabled())

    def test_review_filters_are_explicit_and_empty_result_never_means_all(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            reviews = (
                ReviewItem(
                    "rhiannon-pending",
                    "line-1",
                    "Rhiannon",
                    "Rhiannon",
                    "A very particular apple line.",
                    "generated",
                    "pending_review",
                    1,
                    0,
                    None,
                    workspace / "generated-audio/audio/rhiannon.wav",
                    "main",
                    duration_seconds=2.5,
                    words_per_minute=144.0,
                    peak=0.99,
                    technical_flags=("near clipping",),
                ),
                ReviewItem(
                    "narrator-pending",
                    "line-2",
                    "???",
                    "Narrator",
                    "A narrator bridge.",
                    "generated",
                    "pending_review",
                    1,
                    0,
                    None,
                    workspace / "generated-audio/audio/narrator.wav",
                    "side",
                ),
                ReviewItem(
                    "rhiannon-approved",
                    "line-3",
                    "Rhiannon",
                    "Rhiannon",
                    "Already accepted.",
                    "approved",
                    "approved",
                    1,
                    0,
                    None,
                    workspace / "generated-audio/audio/approved.wav",
                    "main",
                ),
                ReviewItem(
                    "narrator-failed",
                    "line-4",
                    "???",
                    "Narrator",
                    "A failed narrator bridge.",
                    "failed",
                    None,
                    3,
                    2,
                    "Typed render completed as limited",
                    None,
                    "side",
                    failure_category="audio limit / missed EOS",
                ),
            )
            dialog._all_reviews = reviews
            dialog._populate_review_filter_choices()
            dialog.review_status.setCurrentText("Awaiting review")
            dialog._apply_review_filters()

            self.assertEqual(dialog.review_table.rowCount(), 2)
            dialog.review_status.setCurrentText("Technical attention")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(
                dialog._selected_review_item().queue_id, "rhiannon-pending"
            )
            self.assertIn("near clipping", dialog.review_table.item(0, 6).text())
            dialog.review_status.setCurrentText("Awaiting review")
            dialog.show()
            self.application.processEvents()
            voice_role = dialog.review_character
            voice_role.setFocus()
            QTest.keyClicks(voice_role.lineEdit(), "hIaN")
            self.assertTrue(voice_role.view().isVisible())
            self.assertTrue(voice_role.view().isRowHidden(0))
            self.assertFalse(
                voice_role.view().isRowHidden(voice_role.findText("Rhiannon"))
            )
            self.assertEqual(voice_role.currentData(), dialog.all_speakers_scope)
            self.assertEqual(dialog.review_table.rowCount(), 2)
            selected = dialog._selected_review_item().queue_id
            QTest.keyClick(voice_role.view(), Qt.Key.Key_Escape)
            self.assertEqual(voice_role.currentText(), "All voice roles")
            self.assertEqual(dialog._selected_review_item().queue_id, selected)

            QTest.keyClicks(voice_role.lineEdit(), "missing")
            QTest.keyClick(voice_role.view(), Qt.Key.Key_Return)
            self.assertEqual(voice_role.currentData(), dialog.all_speakers_scope)
            self.assertEqual(dialog.review_table.rowCount(), 2)
            QTest.keyClick(voice_role.view(), Qt.Key.Key_Escape)

            QTest.keyClicks(voice_role.lineEdit(), "hIaN")
            QTest.keyClick(voice_role.view(), Qt.Key.Key_Return)
            self.assertEqual(voice_role.currentData(), "Rhiannon")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(
                dialog._selected_review_item().queue_id, "rhiannon-pending"
            )
            dialog.review_character.setCurrentText("Narrator only")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(
                dialog._selected_review_item().queue_id, "narrator-pending"
            )
            self.assertEqual(dialog.review_table.item(0, 2).text(), "Rhiannon")
            dialog.review_character.setCurrentText("Characters only")
            self.assertEqual(dialog.review_table.rowCount(), 1)

            collection = dialog.review_collection
            collection.setFocus()
            QTest.keyClicks(collection.lineEdit(), "missing")
            QTest.keyClick(collection.view(), Qt.Key.Key_Return)
            self.assertEqual(dialog.review_table.rowCount(), 1)
            QTest.keyClick(collection.view(), Qt.Key.Key_Escape)
            self.assertEqual(collection.currentText(), "All collections")

            QTest.keyClicks(collection.lineEdit(), "iD")
            self.assertTrue(collection.view().isRowHidden(collection.findText("main")))
            self.assertFalse(collection.view().isRowHidden(collection.findText("side")))
            dialog.review_search.setText("apple")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            dialog.review_search.clear()
            dialog._save_settings()
            self.assertEqual(
                dialog.settings.value(f"{dialog.settings_group}/review-collection"),
                "All collections",
            )
            QTest.keyClick(collection.view(), Qt.Key.Key_Return)
            self.assertEqual(collection.currentText(), "side")
            self.assertEqual(dialog.review_table.rowCount(), 0)
            dialog.review_search.setText("not present")
            self.assertEqual(dialog.review_table.rowCount(), 0)
            self.assertIn("No outcomes match", dialog.review_scope.text())
            dialog.review_search.clear()
            dialog.review_character.setCurrentText("All voice roles")
            dialog.review_status.setCurrentText("Failed: audio limit")
            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(dialog._selected_review_item().queue_id, "narrator-failed")
            self.assertIn("missed EOS", dialog.review_table.item(0, 6).text())
            self.assertEqual(dialog.review_table.item(0, 4).text(), "3")
            dialog.close()

    def test_sequential_pending_navigation_and_592_item_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            reviews = tuple(
                ReviewItem(
                    f"queue-{index:03d}",
                    f"line-{index:03d}",
                    "Rhiannon" if index % 2 == 0 else "???",
                    "Rhiannon" if index % 2 == 0 else "Narrator",
                    f"Representative review line {index:03d}",
                    "generated" if index < 590 else "approved",
                    "pending_review" if index < 590 else "approved",
                    1,
                    index,
                    None,
                    workspace / f"generated-audio/audio/{index:03d}.wav",
                    "main" if index % 3 else "side",
                )
                for index in range(592)
            )
            started = time.monotonic()
            dialog._all_reviews = reviews
            dialog._populate_review_filter_choices()
            dialog.review_status.setCurrentText("Awaiting review")
            dialog._apply_review_filters()
            elapsed = time.monotonic() - started

            self.assertEqual(dialog.review_table.rowCount(), 590)
            self.assertEqual(dialog._selected_review_item().queue_id, "queue-000")
            dialog.next_pending.click()
            self.assertEqual(dialog._selected_review_item().queue_id, "queue-001")
            dialog.previous_pending.click()
            self.assertEqual(dialog._selected_review_item().queue_id, "queue-000")
            self.assertLess(elapsed, 2.5)
            self.assertEqual(
                {
                    dialog.review_table.item(row, 0).data(256).queue_id
                    for row in range(dialog.review_table.rowCount())
                },
                {f"queue-{index:03d}" for index in range(590)},
            )

    def test_review_keyboard_shortcuts_invoke_navigation_replay_and_decisions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            first = dialog._selected_review_item()
            second = ReviewItem(
                "second-queue",
                "second-line",
                first.speaker,
                first.voice_character,
                "Second pending line",
                "generated",
                "pending_review",
                first.attempts,
                first.seed,
                None,
                first.audio,
                first.collection_id,
                first.authority,
            )
            dialog._all_reviews = (first, second)
            dialog._apply_review_filters()
            dialog.show()
            dialog.activateWindow()
            dialog.review_table.setFocus()
            self.application.processEvents()
            self.assertEqual(
                dialog.review_table.editTriggers(),
                QAbstractItemView.EditTrigger.NoEditTriggers,
            )
            self.assertEqual(dialog.review_play.text(), "Recording")
            self.assertEqual(dialog.approve.text(), "Approve")
            self.assertEqual(dialog.reject_button.text(), "Reject")
            self.assertIn("Ctrl+R", dialog.review_play.accessibleDescription())
            self.assertIn("Ctrl+Enter", dialog.approve.accessibleDescription())
            self.assertIn(
                "Ctrl+Backspace", dialog.reject_button.accessibleDescription()
            )
            modifiers = (
                Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
            )

            QTest.keyClick(dialog, Qt.Key.Key_Right, modifiers)
            self.application.processEvents()
            self.assertEqual(dialog._selected_review_item().queue_id, "second-queue")
            dialog.play_selected_outcome = Mock()
            dialog.review_play.setEnabled(True)
            QTest.keyClick(
                dialog,
                Qt.Key.Key_R,
                Qt.KeyboardModifier.ControlModifier,
            )
            dialog.play_selected_outcome.assert_called_once_with()
            dialog.review_selected = Mock()
            dialog.approve.setEnabled(True)
            dialog.reject_button.setEnabled(True)
            QTest.keyClick(
                dialog.review_table,
                Qt.Key.Key_Enter,
                Qt.KeyboardModifier.ControlModifier,
            )
            QTest.keyClick(
                dialog.review_table,
                Qt.Key.Key_Return,
                Qt.KeyboardModifier.ControlModifier,
            )
            QTest.keyClick(
                dialog,
                Qt.Key.Key_Backspace,
                Qt.KeyboardModifier.ControlModifier,
            )
            self.assertEqual(
                dialog.review_selected.call_args_list,
                [call("approved"), call("approved"), call("rejected")],
            )

    def test_recent_reference_choices_are_contained_validated_and_searchable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            settings = self.settings(root)
            workspace_hash = sha256_file(workspace / "workspace.json")
            dialog = AuthoringWorkbenchDialog(workspace, settings=settings)

            dialog._move_reference(1)
            stored_key = dialog._workspace_settings_key("recent-references")
            stored = settings.value(stored_key)
            self.assertTrue(any('"index":1' in str(value) for value in stored))
            settings.setValue(
                stored_key,
                [
                    *stored,
                    json.dumps({"character": "../../escape", "index": 0}),
                    json.dumps({"character": "Rhiannon", "index": 99}),
                    "/absolute/path.wav",
                ],
            )
            settings.sync()
            dialog.close()

            reopened = AuthoringWorkbenchDialog(workspace, settings=settings)
            choices = [
                tuple(reopened.recent_choice.itemData(index))
                for index in range(reopened.recent_choice.count())
            ]
            self.assertIn(("Rhiannon", 1), choices)
            self.assertNotIn(("../../escape", 0), choices)
            self.assertNotIn(("Rhiannon", 99), choices)
            choice_index = choices.index(("Rhiannon", 1))
            reopened.recent_choice.setCurrentIndex(choice_index)
            reopened._choose_recent_reference(choice_index)
            reference = reopened.voice_controller.current("Rhiannon")

            self.assertEqual(reference.index, 1)
            self.assertTrue(reference.path.is_relative_to(workspace / "inputs/voice"))
            self.assertEqual(sha256_file(workspace / "workspace.json"), workspace_hash)
            reopened.recent_choice.setEditText("does not exist")
            reopened._choose_typed_recent_reference()
            self.assertIn("RECENT PREVIEW UNAVAILABLE", reopened.status.text())

    def test_transient_external_reference_is_rejected_before_it_can_be_cached(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            manifest = workspace / "inputs/voice/manifest.json"
            original = manifest.read_bytes()
            outside = root / "outside.wav"
            outside.write_bytes(b"external")
            manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "Rhiannon",
                                "reference": str(outside),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                VoiceManifestError, "safe.*relative|POSIX separators"
            ):
                VoiceReferenceController(manifest)
            manifest.write_bytes(original)
            self.assertTrue(
                dialog.voice_controller.current("Rhiannon").path.is_relative_to(
                    workspace / "inputs/voice"
                )
            )

    def test_readiness_details_show_immutable_utc_history_and_persist(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            settings = self.settings(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=settings)

            self.assertIn("Source created: ", dialog.readiness_text.text())
            self.assertIn("Source updated: ", dialog.readiness_text.text())
            self.assertIn("Imported: ", dialog.readiness_text.text())
            self.assertIn("Workspace created: ", dialog.readiness_text.text())
            self.assertIn(" UTC", dialog.readiness_text.text())
            self.assertNotIn(
                "Source job time: unavailable", dialog.readiness_text.text()
            )
            self.assertIn("inputs/story-index.jsonl", dialog.readiness_text.text())
            self.assertTrue(dialog.recent_choice.accessibleName())
            self.assertTrue(dialog.readiness_details.accessibleName())
            dialog.readiness_details.setChecked(True)
            dialog._save_settings()
            dialog.close()

            reopened = AuthoringWorkbenchDialog(workspace, settings=settings)
            self.assertTrue(reopened.readiness_details.isChecked())
            self.assertTrue(reopened.readiness_text.isVisibleTo(reopened))

    def test_stop_escalates_and_close_confirmation_never_orphans_child(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.Running)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                process=process,
                stop_timeout_ms=0,
                clock=lambda: datetime(2026, 8, 17, tzinfo=timezone.utc),
            )

            dialog.stop_child()
            self.application.processEvents()
            self.assertEqual(process.terminate_calls, 1)
            self.assertEqual(process.kill_calls, 1)

            event = QCloseEvent()
            with patch.object(
                QMessageBox,
                "question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                dialog.closeEvent(event)

            self.assertFalse(event.isAccepted())
            self.assertTrue(dialog.close_after_stop)
            self.assertEqual(process.terminate_calls, 1)

    def test_reject_confirms_before_stopping_generation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.Running)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                process=process,
            )

            with patch.object(
                QMessageBox,
                "question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                dialog.reject()

            self.assertTrue(dialog.close_after_stop)
            self.assertEqual(process.terminate_calls, 1)

    def test_stop_remains_visible_and_idempotent_after_refresh(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.Starting)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), process=process
            )

            dialog.stop_child()
            process.state_value = QProcess.ProcessState.Running
            process.started.emit()
            self.assertIn("STOPPING", dialog.status.text())
            self.assertFalse(dialog.stop_generation.isEnabled())
            dialog.refresh()

            self.assertIn("STOPPING", dialog.status.text())
            self.assertFalse(dialog.stop_generation.isEnabled())
            self.assertFalse(dialog.generate.isEnabled())
            self.assertFalse(dialog.retry_failed.isEnabled())
            dialog.stop_child()
            self.assertEqual(process.terminate_calls, 1)

            dialog._kill_if_running(dialog._process_generation)
            dialog.refresh()
            self.assertEqual(process.kill_calls, 1)
            self.assertIn("STOPPING", dialog.status.text())
            self.assertFalse(dialog.stop_generation.isEnabled())

            dialog._synchronous_projection = False
            process.state_value = QProcess.ProcessState.NotRunning
            with patch.object(dialog._projection_runner, "start"):
                process.errorOccurred.emit(QProcess.ProcessError.Crashed)
                self.assertTrue(dialog._forced_kill)
                process.finished.emit(9, QProcess.ExitStatus.CrashExit)
            self.assertIn("FORCIBLY STOPPED", dialog.status.text())
            self.assertEqual(dialog.stop_generation.text(), "Stop")
            self.assertFalse(dialog.stop_generation.isEnabled())
            dialog._projection_finished(None, RuntimeError("Workspace unavailable"))
            self.assertEqual(dialog.stop_generation.text(), "Stop")
            self.assertFalse(dialog.stop_generation.isEnabled())

    def test_stop_and_close_finishes_without_starting_async_projection(self):
        for failed_start in (False, True):
            with (
                self.subTest(failed_start=failed_start),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                workspace = self.create_workspace(root)
                process = FakeProcess(
                    QProcess.ProcessState.Starting
                    if failed_start
                    else QProcess.ProcessState.Running
                )
                dialog = AuthoringWorkbenchDialog(
                    workspace, settings=self.settings(root), process=process
                )
                dialog.show()
                self.application.processEvents()
                self.assertTrue(dialog.review_play.isEnabled())
                dialog._synchronous_projection = False
                dialog._projection_loader = Mock(wraps=_load_workbench_projection)
                with patch.object(
                    QMessageBox,
                    "question",
                    return_value=QMessageBox.StandardButton.Yes,
                ):
                    dialog.close()
                self.assertTrue(dialog.isVisible())
                self.assertTrue(dialog.close_after_stop)
                self.assertFalse(dialog.review_play.isEnabled())
                self.assertFalse(dialog.specialist_review.isEnabled())
                dialog._media_status_changed(QMediaPlayer.MediaStatus.EndOfMedia)
                self.assertIn("Closing", dialog.review_action_reason.text())
                with patch.object(dialog._playback_runner, "start") as playback:
                    dialog.review_play.click()
                    playback.assert_not_called()

                process.state_value = QProcess.ProcessState.NotRunning
                if failed_start:
                    process.errorOccurred.emit(QProcess.ProcessError.FailedToStart)
                else:
                    process.errorOccurred.emit(QProcess.ProcessError.Crashed)
                    self.assertTrue(dialog.close_after_stop)
                    self.assertTrue(dialog.isVisible())
                    process.finished.emit(15, QProcess.ExitStatus.CrashExit)
                    self.assertIn("STOPPED BY USER", dialog.process_outcome)
                self.application.processEvents()

                self.assertFalse(dialog.isVisible())
                self.assertFalse(dialog.close_after_stop)
                self.assertFalse(dialog._stop_requested)
                dialog._projection_loader.assert_not_called()

    def test_output_folder_uses_contained_workspace_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
            )

            with patch(
                "vntts.authoring.workbench_ui.QDesktopServices.openUrl"
            ) as open_url:
                dialog.open_output_folder()

            requested = Path(open_url.call_args.args[0].toLocalFile()).resolve()
            self.assertTrue(requested.is_relative_to(workspace))
            self.assertEqual(requested, workspace / "generated-audio")

    def test_review_save_is_nonblocking_and_updates_only_after_durable_return(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            queue_id = self.mark_fixture_pending_review(workspace)
            worker_started = Event()
            release = Event()

            def reviewer(path, selected_queue_id, decision, authority):
                worker_started.set()
                if not release.wait(3):
                    raise TimeoutError("Review save was not released")
                return review_workspace_item(
                    path, selected_queue_id, decision, authority
                )

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                reviewer=reviewer,
            )
            self.mark_selected_review_heard(dialog)
            heartbeat = []
            QTimer.singleShot(0, lambda: heartbeat.append("painted"))
            try:
                dialog.approve.click()
                self.wait_for(lambda: worker_started.is_set() and bool(heartbeat))

                self.assertTrue(dialog._review_save_active)
                self.assertFalse(dialog.approve.isEnabled())
                self.assertFalse(dialog.reject_button.isEnabled())
                self.assertIn("Saving review", dialog.review_action_reason.text())
                close_event = QCloseEvent()
                dialog.closeEvent(close_event)
                self.assertFalse(close_event.isAccepted())
                self.assertIn("Close deferred", dialog.review_action_reason.text())
                dialog.review_selected("rejected")
                self.assertIn(
                    "wait for the current", dialog.review_action_reason.text()
                )
                state = generation_database.read_state(
                    workspace / "generated-audio/generation-state.sqlite3"
                )
                self.assertEqual(
                    state["items"][queue_id]["review_status"], "pending_review"
                )
            finally:
                release.set()
                self.wait_for(lambda: not dialog._review_save_active)
            self.wait_for(
                lambda: (
                    generation_database.read_state(
                        workspace / "generated-audio/generation-state.sqlite3"
                    )["items"][queue_id]["review_status"]
                    == "approved"
                )
            )
            self.application.processEvents()

            self.assertEqual(dialog.review_table.rowCount(), 1)
            self.assertEqual(dialog._selected_review_item().review_status, "approved")
            self.assertIn("Approved: 1", dialog.counts.text())

    def test_592_item_approve_and_reject_keep_qt_heartbeat_responsive(self):
        for decision in ("approved", "rejected"):
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                root = Path(directory)
                workspace = self.create_workspace(root)
                self.mark_fixture_pending_review(workspace)
                started = Event()
                release = Event()

                def reviewer(_path, queue_id, selected_decision, authority):
                    started.set()
                    if not release.wait(3):
                        raise TimeoutError("Review save was not released")
                    return ReviewCommit(
                        queue_id=queue_id,
                        status=(
                            "approved"
                            if selected_decision == "approved"
                            else "generated"
                        ),
                        review_status=selected_decision,
                        updated_at="2026-08-20T12:00:00+00:00",
                        authority=replace(
                            authority,
                            state_sha256="a" * 64,
                            item_sha256="b" * 64,
                        ),
                    )

                dialog = AuthoringWorkbenchDialog(
                    workspace,
                    settings=self.settings(root),
                    reviewer=reviewer,
                )
                first = dialog._selected_review_item()
                dialog._all_reviews = tuple(
                    replace(
                        first,
                        queue_id=(
                            first.queue_id if index == 0 else f"queue-{index:03d}"
                        ),
                        line_id=f"line-{index:03d}",
                        text=f"Review outcome {index}.",
                    )
                    for index in range(592)
                )
                dialog._apply_review_filters()
                self.mark_selected_review_heard(dialog)
                heartbeat = []
                timer = QTimer()
                timer.setInterval(5)
                timer.timeout.connect(lambda: heartbeat.append(time.monotonic()))
                timer.start()

                try:
                    dialog.review_selected(decision)
                    self.wait_for(lambda: started.is_set() and len(heartbeat) >= 2)

                    self.assertTrue(dialog._review_save_active)
                finally:
                    release.set()
                    self.wait_for(lambda: not dialog._review_save_active)
                    timer.stop()
                self.assertIn(f"Saved {decision}", dialog.review_action_reason.text())

    def test_nonterminal_review_updates_next_row_without_full_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            result = None

            def reviewer(_path, queue_id, decision, authority):
                nonlocal result
                result = ReviewCommit(
                    queue_id=queue_id,
                    status="approved",
                    review_status=decision,
                    updated_at="2026-08-17T20:00:00+00:00",
                    authority=replace(
                        authority,
                        state_sha256="a" * 64,
                        item_sha256="b" * 64,
                    ),
                )
                return result

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                reviewer=reviewer,
            )
            first = dialog._selected_review_item()
            second = replace(
                first,
                queue_id="synthetic-second-pending",
                line_id="synthetic:second",
                text="A second pending outcome.",
            )
            dialog._all_reviews = (first, second)
            dialog._selected_review_queue_id = first.queue_id
            dialog._apply_review_filters()
            projection = Mock(side_effect=AssertionError("unexpected full projection"))
            dialog._projection_loader = projection
            self.mark_selected_review_heard(dialog)

            dialog.approve.click()
            self.wait_for(lambda: not dialog._review_save_active)

            self.assertIsNotNone(result)
            projection.assert_not_called()
            selected = dialog._selected_review_item()
            self.assertEqual(selected.queue_id, second.queue_id)
            self.assertEqual(selected.authority.state_sha256, "a" * 64)
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog._projection_active)

    def test_collection_refresh_deferred_by_review_save_resumes_after_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            first = dialog._selected_review_item()
            dialog._all_reviews = (
                first,
                replace(first, queue_id="another-pending", line_id="another-line"),
            )
            dialog._apply_review_filters()
            self.mark_selected_review_heard(dialog)
            with patch.object(dialog._review_runner, "start"):
                dialog.approve.click()
            self.assertTrue(dialog._review_save_active)
            for index in range(dialog.collection_tree.topLevelItemCount()):
                dialog.collection_tree.topLevelItem(index).setCheckState(
                    0, Qt.CheckState.Unchecked
                )
            self.application.processEvents()
            self.assertTrue(dialog._projection_pending)
            self.assertFalse(dialog.generate.isEnabled())
            committed = workbench_module.review_selected_item(first, "approved")
            dialog._review_save_finished(committed, None)
            self.assertEqual(dialog.summary.generated, 1)
            self.wait_for(lambda: not dialog._projection_pending)
            self.assertEqual(dialog.collection_selection.collection_ids, ())
            self.assertFalse(dialog._generation_refresh_pending())

    def test_large_authority_projection_keeps_qt_heartbeat_responsive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            (workspace / "generated-audio/audio/transitive-large.bin").write_bytes(
                b"x" * 70_000
            )
            started = Event()
            release = Event()

            def slow_loader(*arguments):
                started.set()
                if not release.wait(3):
                    raise TimeoutError("Workspace projection was not released")
                return _load_workbench_projection(*arguments)

            heartbeat = []
            QTimer.singleShot(0, lambda: heartbeat.append("painted"))
            dialog = None
            try:
                dialog = AuthoringWorkbenchDialog(
                    workspace,
                    settings=self.settings(root),
                    projection_loader=slow_loader,
                    synchronous_projection=False,
                )
                self.wait_for(lambda: started.is_set() and bool(heartbeat))

                self.assertTrue(dialog._projection_active)
                self.assertIsNone(dialog.summary)
                close_event = QCloseEvent()
                dialog.closeEvent(close_event)
                self.assertFalse(close_event.isAccepted())
                self.assertIn("Close deferred", dialog.status.text())
            finally:
                release.set()
                if dialog is not None:
                    self.wait_for(lambda: not dialog._projection_active)
            self.assertIsNotNone(dialog.summary)

    def test_transient_review_failure_can_retry_in_dialog_without_file_change(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            queue_id = self.mark_fixture_pending_review(workspace)
            attempts = 0

            def flaky_reviewer(path, selected_queue_id, decision, authority):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("transient review worker failure")
                return review_workspace_item(
                    path, selected_queue_id, decision, authority
                )

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                reviewer=flaky_reviewer,
            )
            self.mark_selected_review_heard(dialog)
            dialog.approve.click()
            self.wait_for(lambda: not dialog._review_save_active)

            self.assertIsNone(dialog.summary)
            self.assertTrue(dialog.reload_authority.isEnabled())
            self.assertEqual(dialog.reload_authority.text(), "Retry workspace load")
            self.assertTrue(dialog.workspace_error.isVisibleTo(dialog))
            self.assertIn(
                "transient review worker failure", dialog.workspace_error.toPlainText()
            )
            dialog.reload_authority.click()

            self.assertIsNotNone(dialog.summary)
            self.assertEqual(dialog.reload_authority.text(), "Reload workspace")
            self.assertEqual(dialog._selected_review_item().queue_id, queue_id)
            self.assertTrue(dialog.approve.isEnabled())

    def test_post_save_authority_projection_does_not_freeze_qt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            load_count = 0
            second_started = Event()
            release_second = Event()

            def loader(*arguments):
                nonlocal load_count
                load_count += 1
                if load_count > 1:
                    second_started.set()
                    if not release_second.wait(3):
                        raise TimeoutError("Workspace projection was not released")
                return _load_workbench_projection(*arguments)

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                projection_loader=loader,
                synchronous_projection=False,
            )
            self.wait_for(lambda: not dialog._projection_active)
            self.mark_selected_review_heard(dialog)
            heartbeat = []
            timer = QTimer()
            timer.setInterval(5)
            timer.timeout.connect(lambda: heartbeat.append(time.monotonic()))
            timer.start()
            try:
                dialog.approve.click()
                self.wait_for(lambda: second_started.is_set() and len(heartbeat) >= 2)

                self.assertTrue(dialog._projection_active)
            finally:
                release_second.set()
                self.wait_for(lambda: not dialog._projection_active)
                timer.stop()
            self.assertIn("Approved: 1", dialog.counts.text())

    def test_new_collection_choice_wins_over_stale_background_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            calls = 0
            first_started = Event()
            release_first = Event()

            def loader(*arguments):
                nonlocal calls
                calls += 1
                if calls == 1:
                    first_started.set()
                    if not release_first.wait(3):
                        raise TimeoutError("Workspace projection was not released")
                return _load_workbench_projection(*arguments)

            dialog._projection_loader = loader
            dialog._synchronous_projection = False
            expected = ("source-only",)
            try:
                dialog.refresh()
                self.wait_for(first_started.is_set)
                main = next(
                    dialog.collection_tree.topLevelItem(index)
                    for index in range(dialog.collection_tree.topLevelItemCount())
                    if dialog.collection_tree.topLevelItem(index).data(
                        0, Qt.ItemDataRole.UserRole
                    )
                    == "main"
                )
                main.setCheckState(0, Qt.CheckState.Unchecked)
                self.application.processEvents()
                self.assertEqual(dialog._selected_collection_ids, expected)
            finally:
                release_first.set()
                self.wait_for(lambda: calls >= 2 and not dialog._projection_active)

            self.assertEqual(dialog._selected_collection_ids, expected)
            self.assertEqual(dialog.collection_selection.collection_ids, expected)

    def test_consecutive_review_decisions_remain_ordered_without_a_working_manifest(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            queue_id = self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            dialog.review_status.setCurrentText("All statuses")
            dialog.review_table.setCurrentCell(0, 0)
            self.mark_selected_review_heard(dialog)

            dialog.approve.click()
            self.wait_for(lambda: not dialog._review_save_active)
            self.application.processEvents()
            self.assertEqual(dialog._selected_review_item().review_status, "approved")
            self.mark_selected_review_heard(dialog)
            dialog.reject_button.click()
            self.wait_for(lambda: not dialog._review_save_active)
            self.application.processEvents()

            state = generation_database.read_state(
                workspace / "generated-audio/generation-state.sqlite3"
            )
            self.assertEqual(state["items"][queue_id]["status"], "generated")
            self.assertEqual(state["items"][queue_id]["review_status"], "rejected")
            self.assertFalse((workspace / "generated-audio/manifest.json").exists())

    def test_stale_visible_row_cannot_overwrite_newer_review_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            queue_id = self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            displayed_authority = dialog._selected_review_item().authority
            self.mark_selected_review_heard(dialog)
            review_workspace_item(workspace, queue_id, "approved")

            dialog.reject_button.click()
            self.wait_for(lambda: not dialog._review_save_active)
            state = generation_database.read_state(
                workspace / "generated-audio/generation-state.sqlite3"
            )

            self.assertIsNotNone(displayed_authority)
            self.assertEqual(state["items"][queue_id]["review_status"], "approved")
            self.assertIsNone(dialog.summary)
            self.assertIn("authority changed", dialog.workspace_error.toPlainText())

    def test_async_review_failure_is_fail_closed_without_stale_actions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            selected = dialog._selected_review_item()
            self.mark_selected_review_heard(dialog)
            selected.audio.write_bytes(selected.audio.read_bytes() + b"tampered")

            dialog.approve.click()
            self.wait_for(lambda: not dialog._review_save_active)
            self.application.processEvents()

            self.assertIsNone(dialog.summary)
            self.assertIn("BLOCKED", dialog.status.text())
            self.assertIn("Unable to save review", dialog.workspace_error.toPlainText())
            self.assertEqual(dialog.review_table.rowCount(), 0)
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertFalse(dialog.review_play.isEnabled())

    def test_review_actions_follow_selection_and_fail_closed_on_integrity_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            dialog.review_status.setCurrentText("All statuses")
            dialog.review_table.setCurrentCell(0, 0)
            self.application.processEvents()

            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.mark_selected_review_heard(dialog)
            self.assertTrue(dialog.approve.isEnabled())
            self.assertTrue(dialog.reject_button.isEnabled())

            (workspace / "queue.jsonl").write_bytes(b"tampered")
            dialog.refresh()

            self.assertIsNone(dialog.summary)
            for action in (
                dialog.approve,
                dialog.reject_button,
                dialog.generate,
                dialog.retry_failed,
                dialog.open_output,
                dialog.reference_play,
            ):
                self.assertFalse(action.isEnabled(), action.accessibleName())

    def test_failed_load_clears_stale_projection_and_recovers_without_error_tooltips(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            self.assertTrue(dialog.counts.text())
            self.assertTrue(dialog.outcome_details_text.text())
            self.assertIsNotNone(dialog.active_started_at)
            self.assertIn("elapsed", dialog.active.text())
            failure = "Transient workspace read failure: detailed diagnostic"
            dialog._projection_loader = Mock(side_effect=RuntimeError(failure))

            dialog.refresh()

            self.assertEqual(
                dialog.status.text(), "BLOCKED: workspace could not be loaded"
            )
            self.assertEqual(
                dialog.review_action_reason.text(), "Reload the workspace to continue"
            )
            self.assertTrue(dialog.workspace_error.isReadOnly())
            self.assertIn(failure, dialog.workspace_error.toPlainText())
            self.assertEqual(dialog.counts.text(), "")
            self.assertEqual(dialog.outcome_details_text.text(), "")
            self.assertIsNone(dialog.active_started_at)
            dialog.update_elapsed()
            self.assertNotIn("elapsed", dialog.active.text())
            self.assertNotIn(failure, dialog.readiness_text.text())
            with patch.object(dialog, "refresh") as refresh:
                dialog._poll_authoritative()
                refresh.assert_not_called()
                control = workspace / "workspace.json"
                control.write_bytes(control.read_bytes() + b"\n")
                dialog._poll_authoritative()
                refresh.assert_called_once_with()
            dialog.copy_diagnostic_text()
            self.assertIn(failure, self.application.clipboard().text())

            dialog._projection_loader = _load_workbench_projection
            dialog.reload_authority.click()

            self.assertIsNotNone(dialog.summary)
            self.assertTrue(dialog.counts.text())
            self.assertTrue(dialog.outcome_details_text.text())
            self.assertIsNotNone(dialog.active_started_at)
            self.assertEqual(dialog.workspace_error.toPlainText(), "")
            for action in (
                dialog.choose_collections,
                dialog.open_output,
                dialog.reference_previous,
                dialog.reference_play,
                dialog.reference_stop,
                dialog.reference_next,
            ):
                self.assertTrue(action.isEnabled(), action.accessibleName())
                self.assertNotIn(failure, action.toolTip())

    def test_mid_refresh_control_mutation_is_caught_and_fail_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))

            def mutate_after_projection(*arguments, **keywords):
                data = load_workbench_projection_data(*arguments, **keywords)
                (workspace / "queue.jsonl").write_bytes(b"tampered after rows")
                return data

            with patch(
                "vntts.authoring.workbench_ui.load_workbench_projection_data",
                side_effect=mutate_after_projection,
            ):
                dialog.refresh()

            self.assertIsNone(dialog.summary)
            self.assertIn("BLOCKED", dialog.status.text())
            self.assertEqual(dialog.review_table.rowCount(), 0)
            for action in (
                dialog.approve,
                dialog.reject_button,
                dialog.review_play,
                dialog.generate,
                dialog.retry_failed,
                dialog.open_output,
                dialog.reference_play,
            ):
                self.assertFalse(action.isEnabled(), action.accessibleName())

    def test_mid_refresh_voice_control_mutation_is_caught_and_fail_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            document = json.loads(
                (workspace / "workspace.json").read_text(encoding="utf-8")
            )
            control = workspace / document["voice_manifest"]["controls"][0]["path"]

            def mutate_after_projection(*arguments, **keywords):
                data = load_workbench_projection_data(*arguments, **keywords)
                control.write_bytes(b"tampered voice control")
                return data

            with patch(
                "vntts.authoring.workbench_ui.load_workbench_projection_data",
                side_effect=mutate_after_projection,
            ):
                dialog.refresh()

            self.assertIsNone(dialog.summary)
            self.assertIn("BLOCKED", dialog.status.text())
            self.assertIn(
                "Voice reference snapshot was modified",
                dialog.workspace_error.toPlainText(),
            )
            self.assertEqual(dialog.review_table.rowCount(), 0)

    def test_refresh_projects_one_bounded_authority_snapshot(self):
        with TemporaryDirectory() as directory:
            workspace = self.create_workspace(Path(directory))
            output = workspace / "generated-audio"
            poll_paths = (
                workspace / "workspace.json",
                workspace / "queue.jsonl",
                workspace / "inputs/story-index.jsonl",
                workspace / "inputs/voice/manifest.json",
                output / "generation-state.sqlite3",
                output / ".generation-lease.json",
                output / ".job-process.json",
            )

            with (
                patch.object(
                    workbench_module,
                    "_load_workspace",
                    wraps=workbench_module._load_workspace,
                ) as workspace_load,
                patch.object(
                    workspace_inspection_module.VoiceGenerationQueue,
                    "from_bytes",
                    wraps=workspace_inspection_module.VoiceGenerationQueue.from_bytes,
                ) as queue_load,
                patch.object(
                    workspace_inspection_module,
                    "load_generation_state_from_snapshot",
                    wraps=workspace_inspection_module.load_generation_state_from_snapshot,
                ) as state_load,
                patch.object(
                    workspace_inspection_module,
                    "load_story_index_snapshot",
                    wraps=workspace_inspection_module.load_story_index_snapshot,
                ) as story_load,
            ):
                projection = _load_workbench_projection(
                    workspace, None, None, None, poll_paths
                )

            self.assertIsNotNone(projection.summary)
            self.assertEqual(len(projection.collections), 2)
            self.assertLessEqual(workspace_load.call_count, 2)
            self.assertLessEqual(queue_load.call_count, 2)
            self.assertEqual(state_load.call_count, 1)
            self.assertEqual(story_load.call_count, 1)

    def test_failed_row_and_external_owner_disable_review_and_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            state["active"] = None
            state["items"][queue_id] = {
                "status": "failed",
                "attempts": 3,
                "seed": 2,
                "last_error": "synthetic failure",
                "updated_at": "2026-08-17T00:00:00+00:00",
            }
            replace_generation_state(state_path, state)
            atomic_write_json(
                workspace / "generated-audio/.generation-lease.json",
                {
                    "schema": "vntts.authoring-generation-lease",
                    "schema_version": 1,
                    "queue_sha256": sha256_file(workspace / "queue.jsonl"),
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "process_started_at": process_started_at(os.getpid()),
                    "lease_id": "external-owner",
                    "started_at": "2026-08-17T00:00:00+00:00",
                },
            )
            process = FakeProcess(QProcess.ProcessState.NotRunning)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), process=process
            )
            dialog.review_table.setCurrentCell(0, 0)
            self.application.processEvents()

            self.assertIn("RUNNING ELSEWHERE", dialog.status.text())
            self.assertFalse(dialog.retry_failed.isEnabled())
            self.assertIn("Another process", dialog.retry_failed.toolTip())
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())

    def test_idle_poll_skips_full_refresh_until_authority_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
            )
            real_refresh = dialog.refresh
            dialog.refresh = Mock()

            dialog.status_timer.timeout.emit()
            dialog.refresh.assert_not_called()

            state = workspace / "generated-audio/generation-state.sqlite3"
            state.write_bytes(state.read_bytes() + b"\n")
            dialog.status_timer.timeout.emit()
            dialog.refresh.assert_called_once_with()
            dialog.refresh = real_refresh

    def test_polling_error_banner_and_stale_stop_token(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.Running)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), process=process
            )

            process.state_value = QProcess.ProcessState.NotRunning
            dialog._process_error(QProcess.ProcessError.FailedToStart)
            self.assertIn("PROCESS ERROR", dialog.status.text())
            self.assertIn("FailedToStart", dialog.process_log.toPlainText())

            process.state_value = QProcess.ProcessState.Running
            dialog.local_process_started_at = "preserved-start"
            dialog._stop_generation_token = 7
            dialog._process_error(QProcess.ProcessError.WriteError)
            self.assertEqual(dialog.local_process_started_at, "preserved-start")
            self.assertEqual(dialog._stop_generation_token, 7)
            self.assertIn("PROCESS I/O ERROR WHILE RUNNING", dialog.status.text())

            dialog._process_generation = 1
            dialog._stop_generation_token = 1
            dialog._process_generation = 2
            dialog._kill_if_running(1)
            self.assertEqual(process.kill_calls, 0)

    def test_generated_review_audio_is_revalidated_and_media_status_persists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            dialog.review_status.setCurrentText("All statuses")
            dialog.review_table.setCurrentCell(0, 0)
            selected = dialog._selected_review_item()
            self.assertIsNotNone(selected.audio)
            dialog.player = Mock()

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            played = dialog.player.play_bytes.call_args.args[0]
            self.assertEqual(
                hashlib.sha256(played).hexdigest(), selected.authority.audio_sha256
            )
            dialog.player.play_bytes.assert_called_once()
            self.assertIn("PLAYING GENERATED REVIEW AUDIO", dialog.status.text())
            dialog.refresh()
            self.assertIn("PLAYING GENERATED REVIEW AUDIO", dialog.status.text())

            dialog.stop_preview()
            selected.audio.write_bytes(selected.audio.read_bytes() + b"tampered")
            dialog.player.reset_mock()
            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)

            self.assertTrue(
                all(
                    invocation.args[0].isEmpty()
                    for invocation in dialog.player.setSource.call_args_list
                )
            )
            self.assertIsNone(dialog.summary)
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertFalse(dialog.review_play.isEnabled())

    def test_review_playback_restores_actions_and_keeps_navigation_fixed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            first = dialog._selected_review_item()
            second = replace(
                first,
                queue_id="second-pending-review",
                line_id="second-line",
                text="A second pending line.",
            )
            dialog._all_reviews = (first, second)
            dialog._apply_review_filters()
            dialog.resize(900, 640)
            dialog.show()
            self.application.processEvents()
            dialog.layout().activate()
            dialog.player = Mock()
            controls = (
                dialog.previous_pending,
                dialog.next_pending,
                dialog.review_play,
                dialog.review_stop,
                dialog.approve,
                dialog.reject_button,
            )
            self.assertEqual(
                [dialog.review_actions_layout.indexOf(control) for control in controls],
                list(range(len(controls))),
            )
            self.assertEqual(
                {control.geometry().y() for control in controls[:4]},
                {controls[0].geometry().y()},
            )
            self.assertEqual(
                {control.geometry().y() for control in controls[4:]},
                {controls[4].geometry().y()},
            )
            self.assertGreater(controls[4].geometry().y(), controls[0].geometry().y())
            self.assertTrue(
                all(
                    control.width() >= control.sizeHint().width()
                    for control in controls
                )
            )
            initial_positions = tuple(control.geometry().x() for control in controls)

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            self.application.processEvents()

            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertTrue(dialog.review_stop.isEnabled())
            self.assertEqual(
                tuple(control.geometry().x() for control in controls), initial_positions
            )

            dialog._media_status_changed(QMediaPlayer.MediaStatus.EndOfMedia)
            self.assertTrue(dialog.approve.isEnabled())
            self.assertTrue(dialog.reject_button.isEnabled())
            self.assertFalse(dialog.review_stop.isEnabled())
            self.assertIsNone(dialog._review_playback_buffer)
            self.assertEqual(
                tuple(control.geometry().x() for control in controls), initial_positions
            )

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            dialog.stop_preview()
            self.assertTrue(dialog.approve.isEnabled())
            self.assertTrue(dialog.reject_button.isEnabled())

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            dialog._media_error(None, "simulated playback failure")
            self.assertTrue(dialog.approve.isEnabled())
            self.assertTrue(dialog.reject_button.isEnabled())
            self.assertIsNone(dialog._review_playback_buffer)

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            dialog.review_table.setCurrentCell(1, 0)
            self.application.processEvents()
            self.assertEqual(
                dialog._selected_review_item().queue_id, "second-pending-review"
            )
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertIsNone(dialog._review_playback_buffer)
            self.assertEqual(
                tuple(control.geometry().x() for control in controls), initial_positions
            )

    def test_stopping_first_review_playback_keeps_decisions_blocked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            selected = dialog._selected_review_item()
            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            dialog.review_stop.click()
            dialog._media_status_changed(QMediaPlayer.MediaStatus.EndOfMedia)
            self.assertFalse(dialog._review_evidence.allows(selected))
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertIsNone(dialog._review_playback_buffer)

    def test_changing_selection_discards_pending_review_playback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            started = Event()
            release = Event()

            def delayed_preparer(path, selected):
                prepared = _prepare_review_playback(path, selected)
                started.set()
                if not release.wait(3):
                    raise TimeoutError("Review playback was not released")
                return prepared

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                playback_preparer=delayed_preparer,
            )
            dialog.player = Mock()
            first = dialog._selected_review_item()
            second = replace(
                first,
                queue_id="second-pending-review",
                line_id="second-line",
                text="A second pending line.",
            )
            dialog._all_reviews = (first, second)
            dialog._apply_review_filters()
            completed = QSignalSpy(dialog._playback_runner._signals.finished)

            try:
                dialog.review_play.click()
                self.wait_for(started.is_set)

                dialog.review_table.setCurrentCell(1, 0)
                self.assertEqual(dialog._selected_review_item(), second)
            finally:
                release.set()

            self.wait_for(lambda: completed.count() > 0)
            dialog.player.play_bytes.assert_not_called()
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            self.assertTrue(dialog.review_play.isEnabled())

    def test_reference_playback_cannot_credit_interrupted_generated_review(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            reviewer = Mock()
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), reviewer=reviewer
            )
            selected = dialog._selected_review_item()
            before = tree_hashes(workspace)

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            self.assertIsNotNone(dialog._review_evidence.active)

            dialog.play_reference()
            self.assertIn("PLAYING REFERENCE", dialog.status.text())
            self.assertIsNone(dialog._review_playback_buffer)
            dialog._media_status_changed(QMediaPlayer.MediaStatus.EndOfMedia)

            self.assertFalse(dialog._review_evidence.allows(selected))
            self.assertFalse(dialog.approve.isEnabled())
            self.assertFalse(dialog.reject_button.isEnabled())
            for decision in ("approved", "rejected"):
                dialog.review_selected(decision)
                self.assertFalse(dialog._review_save_active)
            reviewer.assert_not_called()
            self.assertEqual(tree_hashes(workspace), before)

            dialog.play_selected_outcome()
            self.wait_for(lambda: not dialog._playback_prepare_active)
            dialog._media_status_changed(QMediaPlayer.MediaStatus.EndOfMedia)

            self.assertTrue(dialog._review_evidence.allows(selected))
            self.assertTrue(dialog.approve.isEnabled())
            self.assertTrue(dialog.reject_button.isEnabled())
            reviewer.assert_not_called()
            self.assertEqual(tree_hashes(workspace), before)

    def test_review_playback_uses_captured_bytes_after_source_replacement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))
            selected = dialog._selected_review_item()
            expected = selected.audio.read_bytes()

            def replace_after_validation(item):
                captured = prepare_review_audio(item)
                write_pcm16_wav(
                    selected.audio,
                    np.full(1_600, 0.2, dtype=np.float32),
                    16_000,
                )
                return captured

            with patch(
                "vntts.authoring.workbench_ui.prepare_review_audio",
                side_effect=replace_after_validation,
            ):
                dialog.play_selected_outcome()
                self.wait_for(lambda: not dialog._playback_prepare_active)

            self.assertIsNotNone(dialog.summary)
            self.assertEqual(dialog.player.play_bytes.call_args.args[0], expected)
            self.assertIn("PLAYING GENERATED REVIEW AUDIO", dialog.status.text())

    def test_workbench_builds_and_opens_dedicated_specialist_bundle(self):
        class FakeSpecialistDialog:
            def __init__(self):
                self.finished = FakeSignal()
                self.modal = None
                self.open_calls = 0

            def setModal(self, value):
                self.modal = value

            def open(self):
                self.open_calls += 1

        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            captured = []
            bundle = CohortReviewBundle(
                "a" * 64,
                {"bundle_id": "a" * 64},
            )
            specialist = FakeSpecialistDialog()

            def build(paths):
                captured.append(tuple(paths))
                return bundle

            factory = Mock(return_value=specialist)
            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                cohort_bundle_builder=build,
                specialist_reviewer_factory=factory,
            )

            dialog.specialist_review.click()
            self.wait_for(lambda: not dialog._specialist_active)

            self.assertEqual(captured, [(workspace.resolve(),)])
            factory.assert_called_once_with(bundle, dialog)
            self.assertTrue(specialist.modal)
            self.assertEqual(specialist.open_calls, 1)
            self.assertFalse(dialog.specialist_review.isEnabled())
            self.assertIn("aaaaaaaaaaaa", dialog.specialist_review_status.text())

            with patch.object(dialog, "refresh") as refresh:
                specialist.finished.emit(0)

            refresh.assert_called_once_with()
            self.assertTrue(dialog.specialist_review.isEnabled())

    def test_specialist_bundle_build_failure_is_retriable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)

            def fail(_paths):
                raise RuntimeError("state changed during bundle build")

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                cohort_bundle_builder=fail,
            )

            dialog.specialist_review.click()
            self.wait_for(lambda: not dialog._specialist_active)

            self.assertTrue(dialog.specialist_review.isEnabled())
            self.assertIn("state changed", dialog.specialist_review_status.text())
            self.assertIn("retry", dialog.specialist_review_status.text().lower())

    def test_review_playback_preparation_keeps_qt_heartbeat_responsive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            self.mark_fixture_pending_review(workspace)
            started = Event()
            release = Event()

            def slow_preparer(path, selected):
                started.set()
                if not release.wait(3):
                    raise TimeoutError("Review playback was not released")
                return _prepare_review_playback(path, selected)

            dialog = AuthoringWorkbenchDialog(
                workspace,
                settings=self.settings(root),
                playback_preparer=slow_preparer,
            )
            heartbeat = []
            QTimer.singleShot(0, lambda: heartbeat.append("painted"))
            try:
                dialog.play_selected_outcome()
                self.wait_for(lambda: started.is_set() and bool(heartbeat))

                self.assertTrue(dialog._playback_prepare_active)
                self.assertTrue(dialog.review_play.isEnabled())
                self.assertEqual(
                    dialog.review_play.property("playbackState"), "preparing"
                )
            finally:
                release.set()
                self.wait_for(lambda: not dialog._playback_prepare_active)
            self.assertIsNotNone(dialog._review_playback_buffer)
            self.assertEqual(dialog.review_play.property("playbackState"), "preparing")
            dialog._playback_state_changed(QMediaPlayer.PlaybackState.PlayingState)
            self.assertEqual(dialog.review_play.property("playbackState"), "playing")
            caption = dialog.review_play.text()
            dialog.review_play.click()
            self.assertEqual(dialog.review_play.property("playbackState"), "idle")
            self.assertEqual(dialog.review_play.text(), caption)
            self.assertIsNone(dialog._review_playback_buffer)
            self.assertFalse(dialog.approve.isEnabled())

    def test_empty_focused_retry_never_becomes_unfiltered_generation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.NotRunning)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), process=process
            )

            with (
                patch(
                    "vntts.authoring.workbench_ui.list_review_items",
                    return_value=[],
                ),
                patch("vntts.authoring.workbench_ui.generation_command") as command,
            ):
                dialog.start_failed_retry()

            command.assert_not_called()
            self.assertEqual(process.start_calls, 0)
            self.assertIn("no failed queue IDs remain", dialog.status.text())

    def test_raw_merged_log_preserves_chunk_boundaries_and_split_utf8(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.NotRunning)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), process=process
            )
            process.readAllStandardOutput = Mock(
                side_effect=[
                    QByteArray(chunk)
                    for chunk in (b"abc", b"def\n\xe2", b"\x82\xac", b"")
                ]
            )

            dialog._append_process_output()
            dialog._append_process_output()
            dialog._append_process_output()
            dialog._append_process_output(final=True)

            self.assertEqual(dialog.process_log.toPlainText(), "abcdef\n€")

    def test_raw_merged_log_retains_one_bounded_utf8_tail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            process = FakeProcess(QProcess.ProcessState.NotRunning)
            dialog = AuthoringWorkbenchDialog(
                workspace, settings=self.settings(root), process=process
            )
            process.readAllStandardOutput = Mock(
                side_effect=[
                    QByteArray(chunk)
                    for chunk in (
                        b"a" * PROCESS_LOG_CHARACTER_LIMIT,
                        b"discarded\xe2",
                        b"\x82\xac-tail",
                        b"",
                    )
                ]
            )

            for _index in range(3):
                dialog._append_process_output()
            dialog._append_process_output(final=True)

            retained = dialog.process_log.toPlainText()
            self.assertEqual(len(retained), PROCESS_LOG_CHARACTER_LIMIT)
            self.assertEqual(retained.count(PROCESS_LOG_TRUNCATION_MARKER), 1)
            self.assertTrue(retained.endswith("discarded€-tail"))
            dialog.copy_diagnostic_text()
            self.assertIn(retained, QApplication.clipboard().text())

    def test_reference_startup_error_keeps_error_visible_and_button_idle(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = AuthoringWorkbenchDialog(
                self.create_workspace(root), settings=self.settings(root)
            )
            dialog.player = Mock()
            dialog.player.play.side_effect = lambda: dialog._media_error(
                None, "device unavailable"
            )
            dialog.play_reference()
            self.assertEqual(dialog.reference_play.property("playbackState"), "idle")
            self.assertFalse(dialog._preview_active)
            self.assertIn("device unavailable", dialog.status.text())

    def test_open_and_play_revalidate_paths_at_click_time(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.create_workspace(root)
            dialog = AuthoringWorkbenchDialog(workspace, settings=self.settings(root))

            output = workspace / "generated-audio"
            external_output = root / "external-output"
            output.rename(external_output)
            symlink_or_skip(output, external_output, target_is_directory=True)
            with patch(
                "vntts.authoring.workbench_ui.QDesktopServices.openUrl"
            ) as open_url:
                dialog.open_output_folder()
            open_url.assert_not_called()

            output.unlink()
            external_output.rename(output)
            reference = workspace / "inputs/voice/rhiannon.wav"
            external_reference = root / "external-reference.wav"
            reference.rename(external_reference)
            symlink_or_skip(reference, external_reference)
            dialog.player = Mock()
            dialog.play_reference()

            dialog.player.setSource.assert_not_called()
            self.assertIn("BLOCKED", dialog.status.text())


if __name__ == "__main__":
    unittest.main()

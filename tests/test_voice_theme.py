import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from tests.pregeneration.job_fixtures import ambiguous_fixture
from tests.qt_task_fixtures import ManualThreadPool
from vntts.action_icons import action_icon
from vntts.pregeneration.ui.audition import ReferenceColumn, VoiceAuditionPanel


class VoiceReferencePaletteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_existing_status_icons_follow_table_palette_after_reparenting(self):
        states = (
            "Queued",
            "Preparing",
            "Ready",
            "Preparation failed",
            "Not prepared",
            "Not prepared",
        )
        symbols = ("clock", "refresh-cw", "check", "x", "save", "")
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidates = tuple(
                replace(
                    group.candidates[0],
                    source_id=f"reference:{index}",
                    reference_transcript=f"Reference phrase {index}",
                    reference_duration_seconds=index + 1,
                )
                for index in range(len(states))
            )
            group = replace(
                group,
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
            panel.reference_search.setText("Reference phrase")
            panel.reference_table.sortByColumn(
                ReferenceColumn.LENGTH, Qt.SortOrder.DescendingOrder
            )
            panel.reference_table.setCurrentIndex(
                panel.reference_proxy.index(2, ReferenceColumn.NUMBER)
            )
            with (
                patch.object(
                    panel,
                    "_availability",
                    side_effect=lambda candidate: states[candidates.index(candidate)],
                ),
                patch.object(
                    panel,
                    "matches_saved_voice",
                    side_effect=lambda candidate: candidate == candidates[4],
                ),
            ):
                panel._refresh_reference_state()
            selected = panel._candidate_offset
            previous_order = [
                panel.reference_proxy.index(row, ReferenceColumn.NUMBER).data()
                for row in range(len(states))
            ]
            tooltips = [
                panel.reference_model.item(row, ReferenceColumn.STATUS).toolTip()
                for row in range(len(states))
            ]
            reset = Mock()
            panel.reference_model.modelReset.connect(reset)
            host = QWidget()
            self.addCleanup(host.deleteLater)
            # The editor moves this browser from the panel into its splitter.
            panel.reference_browser.setParent(host)

            for foreground, highlighted in (
                ("#e9f1fb", "#142c4f"),
                ("#25334a", "#e2edfb"),
            ):
                palette = QPalette(panel.reference_table.palette())
                palette.setColor(
                    QPalette.ColorGroup.Active,
                    QPalette.ColorRole.ButtonText,
                    QColor(foreground),
                )
                palette.setColor(
                    QPalette.ColorGroup.Disabled,
                    QPalette.ColorRole.ButtonText,
                    QColor("#778899"),
                )
                palette.setColor(
                    QPalette.ColorGroup.Active,
                    QPalette.ColorRole.HighlightedText,
                    QColor(highlighted),
                )
                panel.reference_table.setPalette(palette)
                for row, symbol in enumerate(symbols):
                    item = panel.reference_model.item(row, ReferenceColumn.STATUS)
                    if not symbol:
                        self.assertTrue(item.icon().isNull())
                        continue
                    for mode in (
                        QIcon.Mode.Normal,
                        QIcon.Mode.Disabled,
                        QIcon.Mode.Selected,
                    ):
                        with self.subTest(
                            foreground=foreground, symbol=symbol, mode=mode
                        ):
                            self.assertEqual(
                                item.icon().pixmap(16, 16, mode).toImage(),
                                action_icon(symbol, palette)
                                .pixmap(16, 16, mode)
                                .toImage(),
                            )
                self.assertEqual(panel._candidate_offset, selected)
                self.assertEqual(
                    [
                        panel.reference_proxy.index(row, ReferenceColumn.NUMBER).data()
                        for row in range(len(states))
                    ],
                    previous_order,
                )
                self.assertEqual(
                    [
                        panel.reference_model.item(
                            row, ReferenceColumn.STATUS
                        ).toolTip()
                        for row in range(len(states))
                    ],
                    tooltips,
                )
            reset.assert_not_called()

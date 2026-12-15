"""Voice confirmation, character filtering and the generation estimate."""

from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.audio.ui.button import PlaybackState, set_playback_button_state
from vntts.person_link_suggestions import PersonLinkSuggestion
from vntts.pregeneration.jobs.pack import OfflinePreparationChanges
from vntts.pregeneration.ui.audition import (
    VoicePreviewNotice,
    preview_tooltip,
    voice_preview_progress_label,
)
from vntts.pregeneration.ui.selection import (
    LibrarySearch,
    ViewedStoryTitle,
    WrappingPanel,
)
from vntts.pregeneration.ui.voice_routes import VoiceRouteList, VoiceRouteRow
from vntts.role_portrait import role_icon, role_portraits
from vntts.section_button import SectionButton
from vntts.ui_text import copy_text_button
from vntts.voices import VoiceChoice, voice_source_label


class VoiceConfirmationPanel(QWidget):
    previewStopRequested = Signal()
    previewRequested = Signal(str)
    routeChanged = Signal()

    def __init__(self, *, uses_chooser: bool) -> None:
        super().__init__()
        self.setVisible(False)
        self.confirmed_narrator = QLabel(
            wordWrap=True, textFormat=Qt.TextFormat.PlainText
        )
        self.confirmed_narrator.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.confirmed_narrator.setAccessibleName("Narrator for generated audio")
        self.edit_confirmed_narrator = QPushButton("Change…")
        self.edit_confirmed_narrator.setAccessibleName("Change narrator voice")
        self.edit_confirmed_narrator.setToolTip(
            "Choose the narrator voice for Stories."
        )
        set_action_icon(self.edit_confirmed_narrator, "settings")
        self.play_summary_narrator = QPushButton("Play")
        set_action_icon(self.play_summary_narrator, "play")
        self.play_summary_narrator.setAccessibleName("Play narrator preview")
        self.play_summary_narrator.setToolTip("Play the narrator preview.")
        self.change_summary = QLabel()
        self.change_summary.setWordWrap(True)
        self.change_summary.setAccessibleName("Changes before generation")
        self._build_generation_estimate()
        self._build_narrator_confirmation_controls()
        self._build_voice_route_confirmation_controls()
        self.notice = VoicePreviewNotice("Story voice selection status", compact=True)
        self.status = self.notice.text
        self.copy_confirmation_error = copy_text_button(
            "Copy",
            self.status.toPlainText,
            self.notice,
        )
        self.copy_confirmation_error.setAccessibleName("Copy voice error details")
        self.copy_confirmation_error.setAutoDefault(False)
        notice_layout = self.notice.layout()
        assert notice_layout is not None
        notice_layout.setContentsMargins(10, 3, 6, 3)
        notice_layout.addWidget(self.copy_confirmation_error)
        self._layout_voice_confirmation()
        self.edit_confirmed_narrator.setVisible(uses_chooser)
        self.confirmed_narrator.setVisible(uses_chooser)
        self.narrator_controls.setVisible(not uses_chooser)

    def configure_tab_order(self) -> None:
        self.route_details.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setTabOrder(self.search, self.route_filter)
        self.setTabOrder(self.route_filter, self.routes)
        self.setTabOrder(self.routes, self.back_to_story_selection)
        self.setTabOrder(self.back_to_story_selection, self.more_voice_actions_toggle)
        self.setTabOrder(self.more_voice_actions_toggle, self.inspect_character_voice)
        self.setTabOrder(self.inspect_character_voice, self.route_details)
        self.setTabOrder(self.route_details, self.link_identity)
        self.setTabOrder(self.link_identity, self.unlink_identity)
        self.setTabOrder(self.unlink_identity, self.rematch_voices)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "options_scroll"):
                self.update_options()

    def _build_generation_estimate(self) -> None:
        self.generation_estimate = WrappingPanel()
        self.generation_estimate.setAccessibleName("Confirmed generation estimate")
        self.generation_estimate.setProperty("storyDetails", True)
        layout = QHBoxLayout(self.generation_estimate)
        layout.setContentsMargins(10, 6, 10, 6)
        self._generation_values: dict[str, tuple[QWidget, QLabel]] = {}
        for caption in (
            "To generate",
            "Saved recordings",
            "Original game audio",
            "Additional storage",
        ):
            metric = QWidget()
            column = QVBoxLayout(metric)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(2)
            title = QLabel(caption, wordWrap=True)
            value = QLabel(wordWrap=True)
            value.setProperty("roleCaption", True)
            value.setAccessibleName(caption)
            column.addWidget(title)
            column.addWidget(value)
            layout.addWidget(metric, 1)
            self._generation_values[caption] = (metric, value)
        self.generation_estimate.hide()

    def _build_narrator_confirmation_controls(self) -> None:
        self.narrator_choice = QComboBox()
        self._narrator_choices: tuple[VoiceChoice, ...] | None = None
        self.narrator_choice.setAccessibleName("Narrator voice for offline generation")
        self.play_narrator_reference = QPushButton("Reference")
        set_playback_button_state(
            self.play_narrator_reference, "idle", label="original game reference"
        )
        narrator_choice_row = QHBoxLayout()
        narrator_choice_row.setContentsMargins(0, 0, 0, 0)
        narrator_choice_row.addWidget(self.narrator_choice, 1)
        narrator_choice_row.addWidget(self.play_narrator_reference)
        self.narrator_controls = QWidget()
        self.narrator_controls.setLayout(narrator_choice_row)

    def _build_voice_route_confirmation_controls(self) -> None:
        self.search = LibrarySearch()
        self.search.setPlaceholderText("Find a character or voice…")
        self.search.setAccessibleName("Find a character or assigned voice")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_routes)
        self.search.returnPressed.connect(self._focus_voice_match)
        self.route_filter = QComboBox()
        self.route_filter.setAccessibleName("Filter character voices")
        self.route_filter.setToolTip(
            "Only the list is filtered. Generation includes all selected stories."
        )
        self.route_filter.currentIndexChanged.connect(self.filter_routes)
        self._voice_list_job: str | None = None
        self.rows: tuple[VoiceRouteRow, ...] = ()
        self.routes = VoiceRouteList()
        role_portraits().changed.connect(self._refresh_route_portraits)
        self.routes.setIconSize(QSize(34, 34))
        self.routes.setAccessibleName("Character voices for selected stories")
        self.preview_buttons: dict[str, QPushButton] = {}
        self.routes.setAlternatingRowColors(True)
        self.routes.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.routes_header = self.routes.header
        self.route_details = QLabel()
        self.route_details.setTextFormat(Qt.TextFormat.PlainText)
        self.route_details.setWordWrap(True)
        self.route_details.setAccessibleName("Selected voice reference details")
        self.routes.currentItemChanged.connect(self._show_voice_route_details)
        self.route_summary = QLabel()
        self.route_summary.setWordWrap(True)
        self.route_summary.setProperty("roleCaption", True)
        self.routes_empty = QLabel(
            "No character voices need to be chosen for these stories."
        )
        self.routes_empty.setWordWrap(True)
        self.routes_empty.setAccessibleName("Character voice list status")
        self.routes_empty.hide()
        self.no_matching_voices = QLabel("No matching characters")
        self.no_matching_voices.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.no_matching_voices.hide()
        empty = QVBoxLayout(self.routes.viewport())
        empty.addWidget(self.no_matching_voices)
        self.inspect_character_voice = QPushButton("Change voice…")
        set_action_icon(self.inspect_character_voice, "settings")
        self.inspect_character_voice.setAccessibleDescription(
            "Listen to a role's game references and choose its voice."
        )
        self.inspect_character_voice.setEnabled(False)
        self.routes.currentItemChanged.connect(
            lambda _item, _previous: self.previewStopRequested.emit()
        )
        self.link_identity = QPushButton("Link same person...")
        set_action_icon(self.link_identity, "link")
        self.unlink_identity = QPushButton("Unlink name")
        set_action_icon(self.unlink_identity, "unlink")
        self.identity_suggestion = QLabel()
        self.identity_suggestion.setTextFormat(Qt.TextFormat.PlainText)
        self.identity_suggestion.setWordWrap(True)
        self.identity_suggestion.setAccessibleName("Possible same-person match")
        self.identity_suggestion.hide()
        self.routes.currentItemChanged.connect(
            lambda _item, _previous: self.routeChanged.emit()
        )
        self._build_more_voice_actions()
        self.back_to_story_selection = QPushButton("Stories")
        set_action_icon(self.back_to_story_selection, "chevron-left")
        self.back_to_story_selection.setAccessibleName("Back to stories")
        self.back_to_story_selection.setToolTip("Back to story selection.")

    def _build_more_voice_actions(self) -> None:
        self.more_voice_actions_toggle = SectionButton("More actions")
        self.more_voice_actions = QWidget()
        actions = QVBoxLayout(self.more_voice_actions)
        actions.setContentsMargins(8, 4, 8, 4)
        actions.addWidget(self.route_details)
        actions.addWidget(self.identity_suggestion)
        buttons = QHBoxLayout()
        buttons.addWidget(self.link_identity)
        buttons.addWidget(self.unlink_identity)
        buttons.addStretch()
        self.rematch_voices = QPushButton("Rematch voices…")
        self.rematch_voices.setAccessibleName(
            "Rematch character voices for selected stories"
        )
        self.rematch_voices.setToolTip(
            "Match character voices again for all selected stories."
        )
        buttons.addWidget(self.rematch_voices)
        actions.addLayout(buttons)
        self.more_voice_actions.hide()
        self.more_voice_actions_toggle.toggled.connect(self.update_options)

    def _layout_voice_confirmation(self) -> None:
        confirmation_layout = QVBoxLayout(self)
        confirmation_layout.setContentsMargins(0, 0, 0, 0)
        self.narrator_panel = QWidget()
        self.narrator_panel.setProperty("storyDetails", True)
        self.narrator_panel.setAccessibleName("Narrator")
        narrator_row = QHBoxLayout(self.narrator_panel)
        narrator_row.setContentsMargins(10, 5, 6, 5)
        narrator_label = QLabel("Narrator")
        narrator_label.setProperty("roleCaption", True)
        narrator_row.addWidget(narrator_label)
        narrator_row.addSpacing(6)
        narrator_row.addWidget(self.confirmed_narrator, 1)
        narrator_row.addWidget(self.narrator_controls, 1)
        narrator_row.addWidget(self.play_summary_narrator)
        narrator_row.addWidget(self.edit_confirmed_narrator)
        confirmation_layout.addWidget(self.narrator_panel)
        self.character_heading = QLabel("Character voices")
        self.character_heading.setProperty("roleCaption", True)
        character_actions = QHBoxLayout()
        character_actions.addWidget(self.character_heading)
        character_actions.addWidget(self.search, 1)
        character_actions.addWidget(self.route_filter)
        confirmation_layout.addLayout(character_actions)
        confirmation_layout.addWidget(self.route_summary)
        confirmation_layout.addWidget(self.routes_header)
        confirmation_layout.addWidget(self.routes, 1)
        confirmation_layout.addWidget(self.routes_empty, 1, Qt.AlignmentFlag.AlignTop)
        actions = QHBoxLayout()
        actions.addWidget(self.back_to_story_selection)
        self.scope = ViewedStoryTitle()
        actions.addWidget(self.scope, 1)
        self.summary_preview_progress = voice_preview_progress_label()
        self.summary_preview_progress.hide()
        actions.addWidget(self.summary_preview_progress, 1)
        actions.addWidget(self.more_voice_actions_toggle)
        actions.addWidget(self.inspect_character_voice)
        confirmation_layout.addLayout(actions)
        self.options_scroll = QScrollArea()
        self.options_scroll.setWidgetResizable(True)
        self.options_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.options_scroll.setWidget(self.more_voice_actions)
        confirmation_layout.addWidget(self.options_scroll)
        confirmation_layout.addWidget(self.generation_estimate)
        confirmation_layout.addWidget(self.change_summary)
        confirmation_layout.addWidget(self.notice)
        self.update_options()

    def show_preview_state(
        self, target: str | None, active: bool, state: PlaybackState
    ) -> None:
        unavailable = (
            self.play_summary_narrator.toolTip()
            if not self.play_summary_narrator.isEnabled()
            else None
        )
        self.play_summary_narrator.setText(
            "Stop" if active and target == "narrator" else "Play"
        )
        set_playback_button_state(
            self.play_summary_narrator,
            state if target == "narrator" else "idle",
            label="narrator preview",
        )
        self.play_summary_narrator.setAccessibleDescription("")
        if unavailable is not None:
            self.play_summary_narrator.setToolTip(unavailable)
        for group_id, button in self.preview_buttons.items():
            button.setText("Stop" if active and group_id == target else "Play")
            set_playback_button_state(
                button,
                state if group_id == target else "idle",
                label=f"voice for {button.property('voice_role')}",
            )
            button.setAccessibleDescription("")

    def show_preview_status(self, target: str | None, message: str) -> None:
        button = (
            self.play_summary_narrator
            if target == "narrator"
            else self.preview_buttons.get(target or "")
        )
        if button is not None:
            button.setToolTip(f"{button.accessibleName()}.\n{preview_tooltip(message)}")
            button.setAccessibleDescription(message)

    def show_identity_suggestions(
        self,
        aliases: tuple[str, ...],
        suggestions: tuple[tuple[str, PersonLinkSuggestion], ...],
    ) -> None:
        if suggestions:
            matches = ", ".join(
                f"{target} ({len(suggestion.shared_portraits)} matching portraits, "
                f"{len(suggestion.shared_source_banks)} shared voice bank"
                f"{'s' if len(suggestion.shared_source_banks) != 1 else ''})"
                for target, suggestion in suggestions
            )
            self.identity_suggestion.setText(
                f"Possible same person: {matches}. Confirm before linking; "
                "Linking shares one voice across both names."
            )
        elif aliases:
            self.identity_suggestion.setText(f"Linked names: {', '.join(aliases)}")
        self.identity_suggestion.setAccessibleName(
            "Linked character names" if aliases else "Possible same-person match"
        )
        self.identity_suggestion.setVisible(bool(suggestions or aliases))
        self.more_voice_actions_toggle.setText(
            "More actions (possible match)" if suggestions else "More actions"
        )

    def show_preview_progress(self, text: str) -> None:
        self.summary_preview_progress.setText(text)
        self.summary_preview_progress.setVisible(bool(text))
        self.scope.setVisible(not text)

    def set_status(self, text: str, *, error: bool = False) -> None:
        self.notice.set_message(text, error=error)
        self.copy_confirmation_error.setVisible(error)
        self.notice.setVisible(bool(text))

    def update_options(self) -> None:
        actions_open = (
            self.routes.currentItem() is not None
            and self.more_voice_actions_toggle.isChecked()
        )
        self.more_voice_actions.setVisible(actions_open)
        self.options_scroll.setVisible(actions_open)
        line_height = self.fontMetrics().height()
        self.options_scroll.setMinimumHeight(
            3 * line_height
            + self.options_scroll.horizontalScrollBar().sizeHint().height()
        )
        self.options_scroll.setMaximumHeight(10 * line_height)

    def selected_routing_role(self) -> str | None:
        item = self.routes.currentItem()
        role = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return role if isinstance(role, str) and role else None

    def set_narrator_choices(
        self, choices: tuple[VoiceChoice, ...], current: str | None
    ) -> None:
        combo = self.narrator_choice
        previous = self._narrator_choices
        with QSignalBlocker(combo):
            if previous is None:
                combo.addItem("Choose voice...", None)
                model = combo.model()
                if isinstance(model, QStandardItemModel):
                    model.item(0).setEnabled(False)
                previous = ()
            for row, choice in enumerate(choices, start=1):
                if row > len(previous):
                    combo.addItem(voice_source_label(choice.label), choice.id)
                elif previous[row - 1] == choice:
                    continue
                else:
                    combo.setItemText(row, voice_source_label(choice.label))
                    combo.setItemData(row, choice.id)
                combo.setItemData(row, choice.description, Qt.ItemDataRole.ToolTipRole)
            for row in range(combo.count() - 1, len(choices), -1):
                combo.removeItem(row)
            self._narrator_choices = choices
            combo.setCurrentIndex(max(0, combo.findData(current)))

    def set_routes(self, job_id: str | None, rows: tuple[VoiceRouteRow, ...]) -> None:
        new_job = job_id != self._voice_list_job
        self._voice_list_job = job_id
        previous = None if new_job else self.routes.currentItem()
        selected_character = (
            previous.data(int(Qt.ItemDataRole.UserRole) + 1) if previous else None
        )
        needs_review = sum(row.route == "needs-audition" for row in rows)
        narrator_count = needs_review + sum(row.route == "narrator" for row in rows)
        with QSignalBlocker(self.search), QSignalBlocker(self.route_filter):
            previous_filter = self.route_filter.currentData()
            if new_job or len(rows) < 2:
                self.search.clear()
            self.route_filter.clear()
            self.route_filter.addItem(f"All ({len(rows)})", "all")
            if 0 < needs_review < len(rows):
                self.route_filter.addItem(f"Review ({needs_review})", "needs-audition")
            if 0 < narrator_count < len(rows) and narrator_count != needs_review:
                self.route_filter.addItem(f"Narrator ({narrator_count})", "narrator")
            if not new_job:
                self.route_filter.setCurrentIndex(
                    max(0, self.route_filter.findData(previous_filter))
                )
        if new_job:
            self.more_voice_actions_toggle.setChecked(False)
        self.search.setVisible(len(rows) > 1)
        self.route_filter.setVisible(self.route_filter.count() > 1)
        self.character_heading.setVisible(bool(rows))
        if new_job or rows != self.rows:
            with QSignalBlocker(self.routes):
                if new_job or [row.group_id for row in rows] != [
                    row.group_id for row in self.rows
                ]:
                    self.preview_buttons.clear()
                    self.routes.clear()
                    self.rows = ()
                for index, row in enumerate(rows):
                    if self.rows:
                        if row == self.rows[index]:
                            continue
                        self.routes.takeItem(index)
                    item = row.item()
                    self.routes.insertItem(index, item)
                    self._set_voice_route_card(item)
                    if row.group_id == selected_character:
                        self.routes.setCurrentItem(item)
            self.rows = rows
            self.routes.resize_rows()
        self.routes.setVisible(bool(rows))
        self.routes_header.setVisible(bool(rows))
        self.routes_empty.setVisible(not rows)
        self.inspect_character_voice.setVisible(bool(rows))
        self.more_voice_actions_toggle.setVisible(bool(rows))
        self.filter_routes(rebuilt=True)

    def filter_routes(self, _value: object = None, *, rebuilt: bool = False) -> None:
        query = self.search.text().strip().casefold()
        scope = self.route_filter.currentData()
        routes = self.routes
        current = routes.currentItem()
        first_row = -1
        shown = needs_review = 0
        with QSignalBlocker(routes):
            for row in range(routes.count()):
                item = routes.item(row)
                role, voice, *_ = item.data(int(Qt.ItemDataRole.UserRole) + 2)
                route = item.data(int(Qt.ItemDataRole.UserRole) + 4)
                matches = (
                    scope == "all"
                    or scope == route
                    or (scope == "narrator" and route == "needs-audition")
                )
                visible = matches and (
                    query in role.casefold() or query in voice.casefold()
                )
                item.setHidden(not visible)
                if visible:
                    shown += 1
                    needs_review += route == "needs-audition"
                    if first_row == -1:
                        first_row = row
            if current is None or current.isHidden():
                routes.setCurrentRow(first_row)
        selected = routes.currentItem()
        self.no_matching_voices.setVisible(bool(routes.count()) and not shown)
        if shown < routes.count():
            summary = f"Showing {shown} of {routes.count()} roles. Generation includes all selected stories."
        elif needs_review and self.narrator_choice.currentData() is not None:
            summary = (
                f"Optional review for {needs_review} {'role' if needs_review == 1 else 'roles'}. "
                "Keep the narrator or choose another voice."
            )
        else:
            summary = ""
        self.route_summary.setText(summary)
        self.route_summary.setVisible(bool(summary))
        if current is selected and not rebuilt:
            return
        if current is not None and not rebuilt:
            self.previewStopRequested.emit()
        self.more_voice_actions_toggle.setEnabled(selected is not None)
        self._show_voice_route_details(selected)
        if not rebuilt:
            self.routeChanged.emit()
        self.update_options()

    def _focus_voice_match(self) -> None:
        if (item := self.routes.currentItem()) is not None:
            self.routes.setFocus()
            self.routes.scrollToItem(item)

    def _refresh_route_portraits(self) -> None:
        for index, row in enumerate(self.rows):
            if not row.portrait_image:
                self.routes.item(index).setIcon(role_icon(row.character, size=34))

    def _show_voice_route_details(
        self, item: QListWidgetItem | None, _previous: QListWidgetItem | None = None
    ) -> None:
        self.route_details.setText(
            item.data(int(Qt.ItemDataRole.UserRole) + 3) if item is not None else ""
        )
        self.route_details.setVisible(item is not None)

    def _set_voice_route_card(self, item: QListWidgetItem) -> None:
        role, voice, status, coverage, _explanation = item.data(
            int(Qt.ItemDataRole.UserRole) + 2
        )
        card = QWidget()
        group_id = item.data(int(Qt.ItemDataRole.UserRole) + 1)
        card.setProperty("voice_group_id", group_id)
        card.installEventFilter(self.routes)
        layout = self.routes.column_layout(card)
        for column, value in ((0, role), (1, voice), (3, status), (4, coverage)):
            label = QLabel(value)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(column != 4)
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
            label.setSizePolicy(policy)
            if column == 4:
                label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            if column == 0:
                font = label.font()
                font.setBold(True)
                label.setFont(font)
            label.setProperty("voice_group_id", group_id)
            label.installEventFilter(self.routes)
            layout.addWidget(label, 0, column)
        button = QPushButton("Play")
        button.setObjectName("voice_preview_button")
        button.setProperty("voice_group_id", group_id)
        button.setProperty("voice_role", role)
        set_playback_button_state(button, "idle", label=f"voice for {role}")
        button.clicked.connect(lambda: self._play_voice_route(item, group_id))
        layout.addWidget(button, 0, 2)
        self.preview_buttons[group_id] = button
        item.setSizeHint(card.sizeHint())
        summary = item.text()
        item.setData(Qt.ItemDataRole.AccessibleTextRole, summary)
        item.setToolTip(summary)
        item.setText("")
        self.routes.setItemWidget(item, card)

    def _play_voice_route(self, item: QListWidgetItem, group_id: str) -> None:
        self.routes.setCurrentItem(item)
        self.previewRequested.emit(group_id)

    def show_estimate(self, changes: OfflinePreparationChanges | None) -> None:
        self.generation_estimate.setVisible(changes is not None)
        if changes is None:
            return
        resources = changes.resources
        storage = ""
        if resources is not None:
            megabytes = max(1, (resources.remaining_disk_bytes + 999_999) // 1_000_000)
            storage = (
                f"About {megabytes} MB" if resources.remaining_items else "No new WAVs"
            )
        line_count = changes.new + changes.failed
        for caption, text in (
            ("To generate", f"{line_count} {'line' if line_count == 1 else 'lines'}"),
            (
                "Saved recordings",
                f"{changes.reused} to reuse" if changes.reused else "",
            ),
            (
                "Original game audio",
                f"{changes.original} {'line' if changes.original == 1 else 'lines'}"
                if changes.original
                else "",
            ),
            ("Additional storage", storage),
        ):
            widget, value = self._generation_values[caption]
            value.setText(text)
            widget.setVisible(bool(text))
        to_generate = self._generation_values["To generate"][1]
        to_generate.setToolTip(
            f"Includes {changes.failed} previously failed" if changes.failed else ""
        )

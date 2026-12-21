"""Story library, model selection and filtering controls."""

from collections.abc import Callable

from PySide6.QtCore import QEvent, QModelIndex, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.game_source_menu import GameSourceMenu
from vntts.inline_notice import InlineNotice
from vntts.model_download_ui import ModelSetup
from vntts.pregeneration.ui.selection import (
    LibrarySearch,
    StorySelectionHeader,
    StoryTree,
    ViewedStoryTitle,
    WrappingPanel,
    story_count_label,
    story_title,
)
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_selections import StorySelection
from vntts.speech.ui.model_picker import InstalledModelPicker, ModelPickerRow
from vntts.speech.ui.pocket_setup import PocketSetupControl
from vntts.theme import set_style_flag

_GROUP_KEY_ROLE = Qt.ItemDataRole.UserRole + 3
_WHOLE_STORY_ROLE = Qt.ItemDataRole.UserRole + 6
_IS_STAGE_ROLE = Qt.ItemDataRole.UserRole + 7
_MINI_GAMES = "Mini-games"
_CAMPAIGNS = {"main_story", "event"}
_MINI_GAME_MODES = {
    "exploration": "The Three Doors",
    "college": "Corner of the Otherworld",
}
_STORY_CHECK_HINT = "Check a story to select its contents, or check individual items."


class StorySelectionPanel(WrappingPanel):
    selectionChanged = Signal()
    viewedStoryChanged = Signal()

    def __init__(self, model_setup: ModelSetup) -> None:
        super().__init__()
        self.content: GameContent | None = None
        self._loading = False
        self._story_groups: dict[str, QTreeWidgetItem] = {}
        self._story_group_expansion: dict[tuple[str, str], bool] = {}
        self._story_filter_key: tuple[str | None, str, str | None] | None = None
        self._filtered_story_group_expansion: dict[str, bool] = {}
        models = self._build_model_controls(model_setup)
        self._build_source_controls()
        self.source_slot = QHBoxLayout()
        self.source_slot.addWidget(self.source_controls)
        self._models = models
        self.toolbar = QFormLayout()
        self.toolbar.setContentsMargins(0, 0, 0, 0)
        self.toolbar.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.toolbar.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint
        )
        self.toolbar.setHorizontalSpacing(24)
        self.toolbar.setLayout(0, QFormLayout.ItemRole.LabelRole, self.source_slot)
        self.toolbar.setWidget(0, QFormLayout.ItemRole.FieldRole, models)
        self.toolbar.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)

        story_filters, selection_actions = self._build_story_selection_controls()
        selection_layout = QVBoxLayout(self)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(4)
        selection_layout.addLayout(self.toolbar)
        selection_layout.addWidget(self.source_status)
        selection_layout.addWidget(self.notice_scroll)
        self.story_browser = QWidget()
        story_browser = self.story_browser
        story_browser.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        story_layout = QVBoxLayout(story_browser)
        story_layout.setContentsMargins(0, 0, 0, 0)
        story_layout.setSpacing(4)
        story_layout.addLayout(story_filters)
        story_layout.addWidget(self.stories, 1)
        story_layout.addWidget(self.story_details)
        story_layout.addLayout(selection_actions)
        story_layout.addWidget(self.hidden_story_notice)
        selection_layout.addWidget(story_browser, 1)

    def _fit_toolbar(self) -> None:
        required = (
            self.source_slot.sizeHint().width()
            + self.toolbar.horizontalSpacing()
            + self._models.sizeHint().width()
        )
        policy = QFormLayout.RowWrapPolicy
        wrap = policy.WrapAllRows if self.width() < required else policy.WrapLongRows
        if self.toolbar.rowWrapPolicy() != wrap:
            self.toolbar.setRowWrapPolicy(wrap)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:
            self._fit_toolbar()
        return super().event(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        if event.size().width() != event.oldSize().width():
            self._fit_toolbar()
        super().resizeEvent(event)

    def configure_tab_order(self) -> None:
        self.setTabOrder(self.search, self.story_order)
        self.setTabOrder(self.story_order, self.status_filter)
        self.setTabOrder(self.status_filter, self.expand_stories_button)
        self.setTabOrder(self.expand_stories_button, self.header.checkbox)
        self.setTabOrder(self.header.checkbox, self.stories)
        self.setTabOrder(self.stories, self.use_prepared_narrator)
        self.setTabOrder(self.use_prepared_narrator, self.clear_selection)

    def set_loading(self, active: bool) -> None:
        self._loading = active

    def _build_model_controls(self, model_setup: ModelSetup) -> QWidget:
        self.engine_choice = InstalledModelPicker()
        self.engine_choice.setAccessibleName("Speech model for Stories")
        self.models_button = QPushButton()
        self.models_button.clicked.connect(model_setup.open_catalog)
        self.engine_controls = ModelPickerRow(self.engine_choice, self.models_button)

        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        fields = QFormLayout()
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        fields.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        fields.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.model_label = QLabel("Speech model")
        self.model_label.setBuddy(self.engine_controls)
        fields.addRow(self.model_label, self.engine_controls)
        layout.addLayout(fields)

        self.pocket_setup = PocketSetupControl(
            self, model_setup=model_setup, catalog_only=True
        )

        layout.addWidget(self.pocket_setup)
        return controls

    def _build_source_controls(self) -> None:
        self.game_source_button = QPushButton("Choose game...")
        self.game_source_button.setAutoDefault(False)
        self.game_source_button.setAccessibleDescription(
            "Switch games or import game content"
        )
        self.game_source_menu = GameSourceMenu(self.game_source_button)
        self.game_source_button.setMenu(self.game_source_menu)
        self.detect_game_action = self.game_source_menu.addAction("Find installed game")
        set_action_icon(self.detect_game_action, "locate-fixed")
        self.import_game_folder_action = self.game_source_menu.addAction(
            "Choose game folder..."
        )
        set_action_icon(self.import_game_folder_action, "folder-open")
        self.import_index_action = self.game_source_menu.addAction(
            "Import extracted story index..."
        )
        set_action_icon(self.import_index_action, "file-text")

        self.source_summary = QLabel()
        self.refresh_sources = QPushButton()
        self.refresh_sources.setAutoDefault(False)
        self.refresh_sources.setAccessibleName("Refresh game content")
        self.refresh_sources.setToolTip("Refresh game content")
        set_action_icon(self.refresh_sources, "refresh-cw")
        self.refresh_sources.setFixedWidth(self.refresh_sources.sizeHint().height() + 8)
        self.refresh_sources.hide()
        self.source_controls = QWidget()
        row = QHBoxLayout(self.source_controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.game_source_button)
        row.addWidget(self.source_summary)
        row.addWidget(self.refresh_sources)
        row.addStretch()

    def _build_story_selection_controls(self) -> tuple[QHBoxLayout, QHBoxLayout]:
        self._build_story_list_controls()
        story_filters = self._build_story_filters()
        selection_actions = self._build_story_selection_actions()
        self._build_story_selection_status()
        return story_filters, selection_actions

    def _build_story_list_controls(self) -> None:
        self.source_status = QLabel()
        self.source_status.setWordWrap(True)
        self.source_status.setAccessibleName("Game content status")
        self.stories = StoryTree()
        self.header = StorySelectionHeader(self.stories)
        self.stories.setHeader(self.header)
        self.stories.setHeaderLabels(("", "Audio status"))
        self.stories.headerItem().setTextAlignment(
            0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.stories.headerItem().setTextAlignment(
            1, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.header.checkbox.clicked.connect(self.set_all_checked)
        self.stories.header().setStretchLastSection(False)
        self.stories.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stories.header().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.stories.setIndentation(18)
        self.stories.setAlternatingRowColors(True)
        self.stories.setAccessibleName("Stories and their contents")
        self.stories.setAccessibleDescription(
            f"{_STORY_CHECK_HINT} Space toggles the focused checkbox."
        )
        self.stories.update_minimum_height()
        self.stories.itemChanged.connect(self._story_item_changed)
        self.stories.currentItemChanged.connect(
            lambda *_: self.viewedStoryChanged.emit()
        )
        self.stories.itemExpanded.connect(self._story_group_expansion_changed)
        self.stories.itemCollapsed.connect(self._story_group_expansion_changed)
        self.story_details = QWidget()
        self.story_details.setProperty("storyDetails", True)
        self.story_details.hide()
        self.viewed_story = ViewedStoryTitle()
        self.viewed_selection = QLabel()
        self.viewed_selection.setProperty("storyMembership", True)
        self.story_audio_status = QLabel()
        self.story_audio_status.setTextFormat(Qt.TextFormat.PlainText)
        self.story_audio_status.setWordWrap(True)
        self.story_audio_status.setAccessibleName("Story audio coverage")
        self.use_prepared_narrator = QPushButton("Use prepared narration")
        self.use_prepared_narrator.hide()
        heading = QHBoxLayout()
        heading.setSpacing(8)
        heading.addWidget(QLabel("Viewing"))
        heading.addWidget(self.viewed_story, 1)
        heading.addWidget(self.viewed_selection)
        audio = QHBoxLayout()
        audio.addWidget(self.story_audio_status, 1)
        audio.addWidget(self.use_prepared_narrator)
        details = QVBoxLayout(self.story_details)
        details.setContentsMargins(10, 5, 10, 5)
        details.setSpacing(2)
        details.addLayout(heading)
        details.addLayout(audio)

    def _build_story_filters(self) -> QHBoxLayout:
        self.search = LibrarySearch()
        self.search.setPlaceholderText("Search stories...")
        self.search.setAccessibleName("Search stories by title, character, or episode")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_stories)
        self.search.returnPressed.connect(self._open_story_match)
        self.story_order = QComboBox()
        self.story_order.setAccessibleName("Story order")
        self.story_order.addItem("By category", "category")
        self.story_order.addItem("Release order", "release")
        self.story_order.setToolTip(
            "Show main chapters and events together in release order"
        )
        self.story_order.currentIndexChanged.connect(self._change_story_order)
        self.story_order.hide()
        self.status_filter = QComboBox()
        self.status_filter.setAccessibleName("Filter stories")
        for label, status in (
            ("All stories", None),
            ("Audio needed", "not_started"),
            ("Preparing", "preparing"),
            ("Selected", "selected"),
            ("Some audio saved", "in_progress"),
            ("Ready", "ready"),
            ("Needs attention", "attention"),
        ):
            self.status_filter.addItem(label, status)
        self.status_filter.currentIndexChanged.connect(self.filter_stories)
        story_filters = QHBoxLayout()
        story_filters.addWidget(self.search, 1)
        story_filters.addWidget(self.story_order)
        story_filters.addWidget(self.status_filter)
        self.expand_stories_button = QPushButton("Expand all")
        set_action_icon(self.expand_stories_button, "expand")
        self.expand_stories_button.setToolTip("Show every story and its contents")
        self.expand_stories_button.clicked.connect(self._toggle_story_expansion)
        story_filters.addWidget(self.expand_stories_button)
        self.filter_status = QLabel()
        self.filter_status.setProperty("storyTotals", True)
        self.filter_status.setWordWrap(True)
        self.filter_status.setAccessibleName("Shown and selected story counts")
        self.no_matching_stories = QLabel("No matching stories")
        self.clear_filters = QPushButton("Clear filters")
        self.clear_filters.setAutoDefault(False)
        self.clear_filters.clicked.connect(self._clear_story_filters)
        empty = QVBoxLayout(self.stories.viewport())
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(self.no_matching_stories, 0, Qt.AlignmentFlag.AlignHCenter)
        empty.addWidget(self.clear_filters, 0, Qt.AlignmentFlag.AlignHCenter)
        self.no_matching_stories.hide()
        self.clear_filters.hide()
        self.hidden_story_notice = QPushButton()
        self.hidden_story_notice.setFlat(True)
        self.hidden_story_notice.clicked.connect(self._show_selected_stories)
        self.hidden_story_notice.hide()
        return story_filters

    def _build_story_selection_actions(self) -> QHBoxLayout:
        selection_actions = QHBoxLayout()
        self.clear_selection = QPushButton("Clear selection")
        set_action_icon(self.clear_selection, "x")
        self.clear_selection.setToolTip(
            "Clear every selected story, including stories hidden by filters"
        )
        self.clear_selection.clicked.connect(
            lambda: self.set_all_checked(False, include_hidden=True)
        )
        self.line_count = QLabel()
        self.line_count.setProperty("storyLines", True)
        self.line_count.setAccessibleName("Lines in the selected stories")
        selection_actions.setSpacing(10)
        selection_actions.addWidget(self.line_count)
        selection_actions.addWidget(self.filter_status, 1)
        selection_actions.addWidget(self.clear_selection)
        return selection_actions

    def _build_story_selection_status(self) -> None:
        self.notice = InlineNotice()
        self.status = self.notice.label
        self.status.setAccessibleName("Preparation error")
        self.notice_scroll = QScrollArea()
        self.notice_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.notice_scroll.setWidgetResizable(True)
        self.notice_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.notice_scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
        )
        self.notice_scroll.setWidget(self.notice)
        self.notice_scroll.hide()
        self._size_selection_notice()

    def _size_selection_notice(self) -> None:
        line_height = self.fontMetrics().height()
        self.notice_scroll.setMinimumHeight(line_height + 16)
        self.notice_scroll.setMaximumHeight(3 * line_height + 16)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "notice_scroll"):
                self._size_selection_notice()

    def show_notice(self, detail: str, *, error: bool = False) -> None:
        if self.status.text() != detail:
            self.notice_scroll.verticalScrollBar().setValue(0)
        symbol = (
            QStyle.StandardPixmap.SP_MessageBoxCritical
            if error
            else QStyle.StandardPixmap.SP_MessageBoxWarning
        )
        self.notice.show_message(detail, symbol)
        self.notice_scroll.setVisible(bool(detail))

    def show_source_status(self, detail: str) -> None:
        self.source_status.setText(detail)
        self.source_status.show()

    def show_source(self, *, refresh: bool, restoring_selection: bool) -> None:
        content = self.content
        self.game_source_menu.select(content)
        self.game_source_button.setText(
            content.display_name.replace("&", "&&") if content else "Choose game..."
        )
        self.source_summary.setText(
            story_count_label(content.selections) if content else ""
        )
        self.source_summary.setVisible(content is not None)
        self.refresh_sources.setVisible(
            content is not None or not self.source_status.isHidden()
        )
        self.story_browser.setVisible(content is not None)
        if content is not None and not refresh:
            self.source_status.hide()
        if restoring_selection:
            self.stories.reveal_checked_story()

    def set_controls_enabled(self, enabled: bool, *, can_change: bool) -> None:
        self.engine_controls.setEnabled(can_change)
        self.stories.setEnabled(enabled)
        self.search.setEnabled(enabled)
        self.story_order.setEnabled(enabled)
        self.status_filter.setEnabled(enabled)
        self.update_expansion_toggle()
        self.header.checkbox.setEnabled(
            enabled
            and any(
                not self.stories.item(row).isHidden()
                for row in range(self.stories.count())
            )
        )
        self.clear_selection.setEnabled(enabled and bool(self.selected_story_ids()))
        self.pocket_setup.setEnabled(can_change)

    def show_current_story(self) -> QTreeWidgetItem | None:
        self.use_prepared_narrator.hide()
        self.story_audio_status.clear()
        self.story_audio_status.hide()
        self.story_audio_status.setToolTip("")
        item = self.stories.current_story_item()
        self.story_details.setVisible(item is not None)
        if item is None:
            return None
        self.viewed_story.set_title(item.toolTip(0))
        self.viewed_story.setAccessibleName(f"Viewing {item.toolTip(0)}")
        checked = item.checkState(0) == Qt.CheckState.Checked
        self.viewed_selection.setText("Selected" if checked else "Not selected")
        self.viewed_selection.setAccessibleName(
            "Highlighted story is selected"
            if checked
            else "Highlighted story is not selected"
        )
        set_style_flag(self.viewed_selection, "included", checked)
        return item

    def selected_story_ids(self) -> tuple[str, ...]:
        return tuple(
            self.stories.item(row).data(0, Qt.ItemDataRole.UserRole)
            for row in range(self.stories.count())
            if self.stories.item(row).checkState(0) == Qt.CheckState.Checked
        )

    def _story_group(
        self,
        content: GameContent,
        parent: QTreeWidgetItem | StoryTree,
        key: str,
        title: str,
        *,
        whole_story: bool = False,
    ) -> QTreeWidgetItem:
        group = self._story_groups.get(key)
        if group is None:
            group = QTreeWidgetItem(parent)
            group.setText(0, title)
            group.setData(0, _GROUP_KEY_ROLE, key)
            group.setData(0, _WHOLE_STORY_ROLE, whole_story)
            group.setFlags(group.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            group.setCheckState(0, Qt.CheckState.Unchecked)
            group_font = group.font(0)
            group_font.setBold(True)
            group.setFont(0, group_font)
            group.setToolTip(
                0,
                "Check to select all items in this story, including those hidden by filters."
                if whole_story
                else "Select or clear matching items in this category. Filters limit this selection.",
            )
            group.setExpanded(
                self._story_group_expansion.get(
                    (content.story_index_sha256, key), not whole_story
                )
            )
            self._story_groups[key] = group
        return group

    def set_stories(self, content: GameContent | None, selected_ids: set[str]) -> None:
        self.content = content
        self.story_order.setVisible(
            bool(
                content
                and any(
                    s.release_label and s.kind in _CAMPAIGNS for s in content.selections
                )
            )
        )
        self._populate_stories(selected_ids, {})

    def _change_story_order(self) -> None:
        # Reparent the existing leaves so audio status, checkboxes and the
        # current row survive switching views without another catalog read.
        current = self.stories.current_story_item()
        with QSignalBlocker(self.stories):
            items = {}
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                items[item.data(0, Qt.ItemDataRole.UserRole)] = item
                parent = item.parent()
                assert parent is not None
                parent.removeChild(item)
            self._populate_stories(set(), items)
            if current is not None:
                self.stories.setCurrentItem(current)
        self.filter_stories()
        if current is not None and not current.isHidden():
            self.stories.scrollToItem(current)

    def _populate_stories(
        self, selected_ids: set[str], items: dict[str, QTreeWidgetItem]
    ) -> None:
        content = self.content
        by_release = (
            self.story_order.currentData() == "release"
            and not self.story_order.isHidden()
        )
        with QSignalBlocker(self.stories):
            self.stories.clear()
            self._story_groups.clear()
            if content is None:
                return
            ordered_selections = sorted(
                content.selections,
                key=lambda value: _story_sort_key(value, by_release),
            )
            for selection in ordered_selections:
                kind = selection.kind
                mode = _MINI_GAME_MODES.get(kind)
                category: QTreeWidgetItem | StoryTree = self.stories
                if mode is not None or kind == "branch_game":
                    category = self._story_group(
                        content, self.stories, "mini_games", _MINI_GAMES
                    )
                title = selection.parent_story_title
                if by_release and kind in _CAMPAIGNS:
                    parent = self._story_group(
                        content, category, "campaigns", "Main story and events"
                    )
                    if title is not None:
                        version = selection.release_label or "Unknown release"
                        title = f"{version} - {title}"
                elif kind == "branch_game":
                    assert isinstance(category, QTreeWidgetItem)
                    parent = category
                else:
                    parent = self._story_group(
                        content,
                        category,
                        f"type:{kind}",
                        mode or _story_type_label(kind),
                    )
                if selection.parent_story_id is not None and title is not None:
                    parent = self._story_group(
                        content,
                        parent,
                        f"story:{kind}:{selection.parent_story_id}",
                        title,
                        whole_story=True,
                    )
                if selection.selection_id in items:
                    self.stories.add_story(parent, items[selection.selection_id])
                    continue
                item = QTreeWidgetItem()
                grouped_title = story_title(selection, grouped=True)
                item.setText(0, grouped_title)
                item.setData(0, Qt.ItemDataRole.UserRole, selection.selection_id)
                item.setData(
                    0,
                    Qt.ItemDataRole.UserRole + 1,
                    " ".join(
                        (
                            selection.title,
                            grouped_title,
                            selection.release_label or "",
                            _story_type_label(kind),
                            *selection.character_names,
                            *selection.playback_speakers,
                            *selection.episode_titles,
                            *(
                                (_MINI_GAMES, mode or "")
                                if mode or kind == "branch_game"
                                else ()
                            ),
                        )
                    ).casefold(),
                )
                item.setData(0, _IS_STAGE_ROLE, selection.is_stage)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked
                    if selection.selection_id in selected_ids
                    else Qt.CheckState.Unchecked,
                )
                self.stories.add_story(parent, item)

    def update_statuses(
        self,
        status_for: Callable[[StorySelection], tuple[str, str, bool]],
    ) -> None:
        if self.content is None:
            return
        selections = {value.selection_id: value for value in self.content.selections}
        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                selection_id = item.data(0, Qt.ItemDataRole.UserRole)
                selection = selections[selection_id]
                status, detail, live = status_for(selection)
                label = {
                    "not_started": "Audio needed",
                    "preparing": "Preparing",
                    "in_progress": "Some audio saved",
                    "ready": "Ready",
                    "attention": "Needs attention",
                }[status]
                if status == "ready" and live:
                    label = "Ready with live speech"
                item.setText(0, story_title(selection, grouped=True))
                item.setText(1, label)
                self.stories.set_status_icon(item, status)
                item.setToolTip(0, story_title(selection))
                item.setToolTip(1, detail)
                item.setData(0, Qt.ItemDataRole.UserRole + 4, detail)
                item.setData(0, Qt.ItemDataRole.UserRole + 5, selection.line_count)
        self.filter_stories()

    def _open_story_match(self) -> None:
        for row in range(self.stories.count()):
            item = self.stories.item(row)
            if not item.isHidden():
                self.stories.setCurrentItem(item)
                self.stories.scrollToItem(item)
                self.stories.setFocus()
                return

    def _story_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        if not isinstance(item.data(0, Qt.ItemDataRole.UserRole), str):
            state = (
                Qt.CheckState.Unchecked
                if item.checkState(0) == Qt.CheckState.Unchecked
                else Qt.CheckState.Checked
            )
            whole_story = item.data(0, _WHOLE_STORY_ROLE)
            with QSignalBlocker(self.stories):
                for child in self.stories.story_descendants(item):
                    if whole_story or not child.isHidden():
                        child.setCheckState(0, state)
        self.selectionChanged.emit()

    def _story_group_expansion_changed(self, item: QTreeWidgetItem) -> None:
        self.update_expansion_toggle()
        content = self.content
        if content is None or not item.childCount():
            return
        expansion_key = item.data(0, _GROUP_KEY_ROLE)
        if self.search.text().strip() or self.status_filter.currentData() is not None:
            self._filtered_story_group_expansion[expansion_key] = item.isExpanded()
        else:
            self._story_group_expansion[(content.story_index_sha256, expansion_key)] = (
                item.isExpanded()
            )
        current = self.stories.current_story_item()
        if (
            not item.isExpanded()
            and current is not None
            and current in self.stories.story_descendants(item)
        ):
            self.stories.setCurrentItem(item)

    def _story_expansion_groups(self) -> list[QTreeWidgetItem]:
        return [group for group in self._story_groups.values() if not group.isHidden()]

    def update_expansion_toggle(self) -> None:
        groups = self._story_expansion_groups()
        expanded = bool(groups) and all(group.isExpanded() for group in groups)
        self.expand_stories_button.setEnabled(bool(groups) and self.stories.isEnabled())
        self.expand_stories_button.setText("Collapse all" if expanded else "Expand all")
        set_action_icon(self.expand_stories_button, "shrink" if expanded else "expand")
        self.expand_stories_button.setToolTip(
            "Show only story types" if expanded else "Show every story and its contents"
        )

    def _toggle_story_expansion(self) -> None:
        groups = self._story_expansion_groups()
        expanded = bool(groups) and all(group.isExpanded() for group in groups)
        for group in groups:
            group.setExpanded(not expanded)
        self.update_expansion_toggle()

    def set_all_checked(self, checked: bool, *, include_hidden: bool = False) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                if include_hidden or not item.isHidden():
                    item.setCheckState(0, state)
        self.selectionChanged.emit()

    def _show_selected_stories(self) -> None:
        with QSignalBlocker(self.search), QSignalBlocker(self.status_filter):
            self.search.clear()
            self.status_filter.setCurrentIndex(self.status_filter.findData("selected"))
        self.filter_stories()
        self.stories.setFocus()

    def _clear_story_filters(self) -> None:
        with QSignalBlocker(self.search), QSignalBlocker(self.status_filter):
            self.search.clear()
            self.status_filter.setCurrentIndex(0)
        self.filter_stories()
        self.search.setFocus()

    def filter_stories(self, _value: object | None = None) -> None:
        query = self.search.text().strip().casefold()
        status = self.status_filter.currentData()
        filtered = bool(query) or status is not None
        content = self.content
        filter_key = (content.story_index_sha256 if content else None, query, status)
        if filter_key != self._story_filter_key:
            self._filtered_story_group_expansion.clear()
            self._story_filter_key = filter_key
        shown = selected = hidden_selected = selected_episodes = selected_nested = 0
        episode_count = 0

        def update_group(
            item: QTreeWidgetItem,
            expansion_key: str,
        ) -> None:
            nonlocal episode_count
            whole_story = item.data(0, _WHOLE_STORY_ROLE)
            leaves = self.stories.story_descendants(item)
            visible = [leaf for leaf in leaves if not leaf.isHidden()]
            matches = len(visible)
            scope = leaves if whole_story else visible
            checked_count = sum(
                leaf.checkState(0) == Qt.CheckState.Checked for leaf in scope
            )
            ready = sum(
                leaf.data(0, Qt.ItemDataRole.UserRole + 2) == "ready" for leaf in scope
            )
            item.setHidden(matches == 0)
            expanded = (
                self._story_group_expansion.get(
                    (content.story_index_sha256, expansion_key), not whole_story
                )
                if content is not None
                else True
            )
            item.setExpanded(
                self._filtered_story_group_expansion.get(expansion_key, True)
                if filtered and matches
                else expanded
            )
            item.setCheckState(
                0,
                Qt.CheckState.Checked
                if scope and checked_count == len(scope)
                else Qt.CheckState.PartiallyChecked
                if checked_count
                else Qt.CheckState.Unchecked,
            )
            item.setText(1, f"{ready}/{len(scope)} ready")
            unit = "selections"
            if whole_story:
                episodes_only = all(leaf.data(0, _IS_STAGE_ROLE) for leaf in leaves)
                unit = "episodes" if episodes_only else "items"
                if episodes_only and checked_count and checked_count == selected:
                    episode_count = len(leaves)
            item.setToolTip(
                1,
                f"{ready} of {len(scope)} {unit} ready; {checked_count} selected"
                + (f"; {matches} match filters" if filtered else ""),
            )

        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                checked = item.checkState(0) == Qt.CheckState.Checked
                visible = query in item.data(0, Qt.ItemDataRole.UserRole + 1) and (
                    status is None
                    or (status == "selected" and checked)
                    or status == item.data(0, Qt.ItemDataRole.UserRole + 2)
                )
                item.setHidden(not visible)
                shown += visible
                selected += checked
                parent = item.parent()
                if checked and parent is not None and parent.data(0, _WHOLE_STORY_ROLE):
                    selected_nested += 1
                    selected_episodes += bool(item.data(0, _IS_STAGE_ROLE))
                hidden_selected += checked and not visible
            for expansion_key, group in self._story_groups.items():
                update_group(group, expansion_key)
            current = self.stories.current_story_item()
            ancestor = current
            while ancestor is not None and not ancestor.isHidden():
                ancestor = ancestor.parent()
            if current is not None and ancestor is not None:
                self.stories.setCurrentIndex(QModelIndex())
        self.viewedStoryChanged.emit()
        no_matches = not shown and bool(self.stories.count())
        loading = self._loading
        self.no_matching_stories.setText(
            "Loading saved audio..." if loading else "No matching stories"
        )
        self.no_matching_stories.setVisible(no_matches)
        self.clear_filters.setVisible(no_matches and not loading)
        if not selected:
            summary = _STORY_CHECK_HINT
        elif episode_count > 1:
            summary = f"{selected} of {episode_count} episodes selected"
        elif selected_nested:
            unit = "episode" if selected_episodes == selected else "item"
            summary = f"{selected} {unit if selected == 1 else unit + 's'} selected"
        else:
            summary = f"{selected} selected"
        self.filter_status.setText(
            (f"{shown}/{self.stories.count()} shown, " if filtered else "") + summary
        )
        if selected_episodes and selected_episodes == selected:
            hidden_unit = "episode is" if hidden_selected == 1 else "episodes are"
        elif selected_nested:
            hidden_unit = "item is" if hidden_selected == 1 else "items are"
        else:
            hidden_unit = "story is" if hidden_selected == 1 else "stories are"
        self.hidden_story_notice.setText(
            f"{hidden_selected} selected {hidden_unit} hidden by filters. Show selected"
        )
        self.hidden_story_notice.setVisible(bool(hidden_selected))
        shown_selected = selected - hidden_selected
        self.header.checkbox.setCheckState(
            Qt.CheckState.Checked
            if shown and shown_selected == shown
            else Qt.CheckState.PartiallyChecked
            if shown_selected
            else Qt.CheckState.Unchecked
        )
        self.header.checkbox.setEnabled(bool(shown) and self.stories.isEnabled())
        self.clear_selection.setEnabled(bool(selected) and self.stories.isEnabled())
        self.clear_selection.setVisible(bool(selected))
        self.update_expansion_toggle()


def _story_sort_key(
    selection: StorySelection, by_release: bool
) -> tuple[int, int, int]:
    kind = selection.kind
    if by_release and kind in _CAMPAIGNS:
        return (
            (0, selection.release_order, selection.order)
            if selection.release_label
            else (1, 0, selection.order)
        )
    category = {
        "main_story": 0,
        "chapter": 0,
        "anecdote": 1,
        "character_story": 2,
        "event": 3,
        "exploration": 4,
        "college": 5,
        "branch_game": 6,
    }.get(kind.replace("-", "_"), 7)
    return (category + 2, 0, selection.order)


def _story_type_label(kind: str) -> str:
    return {
        "main_story": "Main story",
        "chapter": "Chapters",
        "anecdote": "Anecdotes",
        "character_story": "Character stories",
        "event": "Events",
    }.get(kind.replace("-", "_"), "Other stories")

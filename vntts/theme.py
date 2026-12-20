"""North, the shared desktop palette and Qt Widgets styling."""

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QDir, Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QFormLayout, QFrame, QLabel, QWidget


@dataclass(frozen=True)
class _Colors:
    window: str
    panel: str
    field: str
    button: str
    divider: str
    border: str
    text: str
    label: str
    muted: str
    accent: str
    on_accent: str
    selection: str
    on_selection: str
    speaking: str


_DARK = _Colors(
    window="#1b2029",
    panel="#242b37",
    field="#161b23",
    button="#2b3341",
    divider="#394457",
    border="#505e74",
    text="#f1f5fb",
    label="#c3ccdb",
    muted="#94a3bb",
    accent="#a5ccff",
    on_accent="#112339",
    selection="#314b6d",
    on_selection="#dceaff",
    speaking="#9ee3c6",
)
_LIGHT = _Colors(
    window="#f0f4fa",
    panel="#ffffff",
    field="#ffffff",
    button="#ffffff",
    divider="#d6deea",
    border="#b9c6d9",
    text="#192439",
    label="#43526a",
    muted="#64748b",
    accent="#215fb4",
    on_accent="#ffffff",
    selection="#d9eaff",
    on_selection="#163c75",
    speaking="#12694d",
)


def _palette(c: _Colors) -> QPalette:
    palette = QPalette()
    role = QPalette.ColorRole
    for key, color in (
        (role.Window, c.window),
        (role.WindowText, c.label),
        (role.Base, c.field),
        (role.AlternateBase, c.panel),
        (role.Text, c.text),
        (role.PlaceholderText, c.muted),
        (role.Button, c.button),
        (role.ButtonText, c.text),
        (role.Light, c.panel),
        (role.Midlight, c.divider),
        (role.Mid, c.border),
        (role.Dark, c.divider),
        (role.Shadow, c.border),
        (role.Accent, c.accent),
        (role.Highlight, c.selection),
        (role.HighlightedText, c.on_selection),
        (role.Link, c.accent),
        (role.LinkVisited, c.accent),
        (role.ToolTipBase, c.panel),
        (role.ToolTipText, c.text),
    ):
        palette.setColor(key, QColor(color))
    for key in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, key, QColor(c.muted))
    return palette


# Keep variants of the same model visually related in both North palettes.
_MODEL_MARKS = {
    "pocket-tts": ("#e1efff", "#225ca3", "#324e74", "#b6d7ff"),
    "zonos3-mini": ("#ede5ff", "#6241a3", "#473b69", "#d2befc"),
    "chatterbox-nano": ("#d8f6f1", "#146858", "#254f4f", "#96e2cf"),
    "qwen-tts": ("#ffebdb", "#9e4414", "#634238", "#ffccb0"),
    "coqui-xtts": ("#fbeaff", "#824494", "#4c3b55", "#efc2f6"),
    "moss-tts": ("#dff2e3", "#24603a", "#354f3f", "#b1e9b9"),
    "fish-s2-pro": ("#dcf2ff", "#155b87", "#254b63", "#9ddcfc"),
}


def _stylesheet(c: _Colors) -> str:
    offset = 2 if c is _DARK else 0
    marks = "\n".join(
        f'QLabel[modelMark="{family}"] {{ background: {colors[offset]}; color: {colors[offset + 1]}; }}'
        for family, colors in _MODEL_MARKS.items()
    )
    return f"""
    QLabel[heading="true"] {{ color: {c.text}; }}
    QLabel[step="true"] {{ color: {c.accent}; font-weight: 500; }}
    QFrame[divider="true"] {{ background: {c.divider}; }}
    QFrame[readingPlaceholder="true"] {{
        background: {c.panel}; border: 1px solid {c.divider}; border-radius: 12px;
    }}
    QLabel[speaker="true"], QPlainTextEdit[speaker="true"] {{ color: {c.accent}; }}
    QLabel[speaking="true"] {{ color: {c.speaking}; }}
    QFrame[readingDot="true"] {{ background: {c.muted}; border-radius: 4px; }}
    QFrame[readingDot="true"][speaking="true"] {{ background: {c.speaking}; }}
    QPlainTextEdit[previousLine="true"] {{ color: {c.muted}; }}
    QPlainTextEdit[reading="true"], QTextEdit[recent="true"] {{
        background: transparent; border: 1px solid transparent;
    }}
    QTextEdit[recent="true"] {{ color: {c.label}; padding: 6px 1px; }}
    QTextEdit[transcript="true"] {{
        background: {c.panel}; border: 1px solid {c.divider};
        border-radius: 10px; padding: 8px 10px;
    }}

    QTabWidget::pane {{ border: none; border-top: 1px solid {c.divider}; margin-top: 12px; }}
    QTabBar::tab {{
        color: {c.label}; background: {c.button}; border: 1px solid {c.divider};
        padding: 6px 14px;
    }}
    QTabBar[navigation="true"]::tab {{ padding: 6px 21px; min-height: 18px; }}
    QTabBar[compactNav="true"]::tab {{ padding: 6px 9px; }}
    QTabBar::tab:first {{ border-top-left-radius: 8px; border-bottom-left-radius: 8px; }}
    QTabBar::tab:last {{ border-top-right-radius: 8px; border-bottom-right-radius: 8px; }}
    QTabBar::tab:hover {{ border-color: {c.accent}; }}
    QTabBar::tab:selected {{
        background: {c.accent}; border-color: {c.accent}; color: {c.on_accent};
        font-weight: 600;
    }}
    QTabBar::tab:disabled {{ color: {c.muted}; background: {c.window}; }}

    QPushButton, QComboBox, QLineEdit, QSpinBox {{
        background: {c.button}; color: {c.text}; border: 1px solid {c.border};
        border-radius: 8px; padding: 5px 10px; min-height: 18px;
    }}
    QPushButton:flat {{
        color: {c.label}; background: transparent; border-color: transparent;
        padding: 2px 6px; min-height: 16px;
    }}
    QPushButton:has-menu {{ padding-right: 20px; }}
    QPushButton::menu-indicator {{
        image: url(north:chevron-down.svg); width: 14px; height: 14px;
        subcontrol-position: center right; right: 4px;
    }}
    QPushButton[rolePicker="true"] {{
        min-height: 26px; padding: 4px 28px 4px 0px; border-radius: 10px;
    }}
    QPushButton[rolePicker="true"]::menu-indicator {{ right: 8px; }}
    QPushButton:hover, QComboBox:hover {{ border-color: {c.accent}; }}
    QPushButton:pressed, QPushButton:checked:!flat {{ background: {c.selection}; }}
    QPushButton:default {{ border-color: {c.accent}; }}
    QPushButton[mainAction="true"] {{
        background: {c.accent}; border-color: {c.accent}; color: {c.on_accent};
        font-weight: 600; padding-left: 17px; padding-right: 17px;
    }}
    QPushButton[transport="true"] {{ padding-left: 8px; padding-right: 8px; }}
    QPushButton[iconOnly="true"] {{ padding: 0px; }}
    QPushButton[mainAction="true"]:hover {{ border-color: {c.text}; }}
    QPushButton[mainAction="true"]:pressed {{ background: {c.on_selection}; }}
    QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{
        color: {c.muted}; border-color: {c.divider}; background: {c.window};
    }}
    QPushButton:flat:disabled {{ border-color: transparent; background: transparent; }}
    QComboBox {{ padding-right: 26px; }}
    QComboBox::drop-down {{ width: 26px; border: none; }}
    QComboBox::down-arrow {{ image: url(north:chevron-down.svg); width: 15px; height: 15px; }}
    QSlider::groove:horizontal {{
        height: 6px; border-radius: 3px; background: {c.border};
    }}
    QSlider::sub-page:horizontal {{ background: {c.accent}; border-radius: 3px; }}
    QSlider::handle:horizontal {{
        background: {c.accent}; border: 2px solid {c.window};
        width: 16px; margin: -7px 0; border-radius: 10px;
    }}
    QSlider::handle:horizontal:focus, QSlider::handle:horizontal:hover {{
        border-color: {c.text};
    }}
    QSpinBox {{ background: {c.field}; padding-right: 26px; }}
    QSpinBox::up-button, QSpinBox::down-button {{
        subcontrol-origin: border; width: 24px; border: none;
    }}
    QSpinBox::up-button {{ subcontrol-position: top right; }}
    QSpinBox::down-button {{ subcontrol-position: bottom right; }}
    QSpinBox::up-arrow {{ image: url(north:chevron-up.svg); width: 14px; height: 14px; }}
    QSpinBox::down-arrow {{ image: url(north:chevron-down.svg); width: 14px; height: 14px; }}
    QLineEdit, QComboBox:editable, QPlainTextEdit[readOnly="false"],
    QTextEdit[readOnly="false"] {{
        background: {c.field}; border: 1px solid {c.border}; border-radius: 8px;
    }}
    QComboBox QLineEdit, QAbstractSpinBox QLineEdit, QAbstractItemView QLineEdit {{
        background: transparent; border: none; padding: 0px; min-height: 0px;
    }}
    QCheckBox, QRadioButton {{ spacing: 8px; }}
    QRadioButton::indicator {{
        width: 14px; height: 14px; border: 1px solid {c.muted};
        border-radius: 8px; background: {c.field};
    }}
    QRadioButton::indicator:checked {{
        border-color: {c.accent};
        background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
            stop:0.59 {c.accent}, stop:0.67 {c.field});
    }}
    QRadioButton::indicator:hover, QRadioButton::indicator:focus {{ border-color: {c.text}; }}
    QCheckBox::indicator, QTreeWidget[stories="true"]::indicator,
    QTableWidget[stories="true"]::indicator {{
        width: 15px; height: 15px; border: 1px solid {c.muted};
        border-radius: 4px; background: {c.field};
    }}
    QCheckBox::indicator:checked, QTreeWidget[stories="true"]::indicator:checked,
    QTableWidget[stories="true"]::indicator:checked {{
        background: {_DARK.accent}; border-color: {c.accent}; image: url(north:check.svg);
    }}
    QCheckBox::indicator:indeterminate, QTreeWidget[stories="true"]::indicator:indeterminate {{
        border-color: {c.accent};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0.39 {c.field},
            stop:0.40 {c.accent}, stop:0.60 {c.accent}, stop:0.61 {c.field});
    }}
    QCheckBox::indicator:disabled {{ background: {c.border}; border-color: {c.border}; }}
    QCheckBox::indicator:hover, QCheckBox::indicator:focus {{ border-color: {c.text}; }}
    QPlainTextEdit[phrase="true"] {{ padding: 3px 5px; }}
    QGroupBox {{
        background: {c.panel}; border: 1px solid {c.divider}; border-radius: 12px;
        margin-top: 0px; padding-top: 1.4em;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin; subcontrol-position: top left;
        left: 12px; top: 8px; color: {c.text}; font-weight: 600;
    }}
    QGroupBox[currentLine="true"]::title {{ left: 18px; top: 14px; color: {c.label}; }}
    QGroupBox[currentLine="true"][narrow="true"]::title {{ top: 8px; }}
    QGroupBox[candidate="true"] {{ border-color: {c.accent}; }}
    QGroupBox[candidate="true"]::title {{ color: {c.accent}; }}
    QTableView {{ gridline-color: {c.divider}; }}
    QHeaderView {{ background: {c.panel}; border: none; }}
    QHeaderView::section {{
        background: {c.panel}; color: {c.label}; font-weight: 600;
        padding: 5px 2px; border: none; border-bottom: 1px solid {c.divider};
    }}
    QTreeWidget[stories="true"] {{
        border: 1px solid {c.divider}; border-radius: 8px; background: {c.field};
    }}
    QTreeWidget[stories="true"]:focus {{ border-color: {c.accent}; }}
    QTreeWidget[stories="true"] QHeaderView {{ background: transparent; }}
    QTreeWidget[stories="true"] QHeaderView::section:first {{
        border-top-left-radius: 7px; padding-left: 8px;
    }}
    QTreeWidget[stories="true"] QHeaderView::section:last {{
        border-top-right-radius: 7px; padding-left: 8px;
    }}
    QTreeWidget[stories="true"]::item {{ padding: 5px 6px; border: none; }}
    QTreeWidget[stories="true"]::item:selected {{
        background: {c.selection}; color: {c.on_selection};
    }}
    QWidget[storyDetails="true"] {{ background: {c.panel}; border-radius: 8px; }}
    QLabel[storyMembership="true"] {{
        color: {c.label}; background: {c.field}; border: 1px solid {c.border};
        padding: 2px 8px; border-radius: 8px;
    }}
    QLabel[storyMembership="true"][included="true"] {{
        color: {c.on_selection}; background: {c.selection}; border-color: {c.selection};
    }}
    QLabel[storyLines="true"], QLabel[roleCount="true"] {{
        background: {c.panel}; color: {c.accent}; font-weight: 600;
        padding: 3px 8px; border-radius: 6px;
    }}
    QLabel[storyTotals="true"], QLabel[roleCaption="true"] {{ color: {c.text}; font-weight: 600; }}
    QLabel[recordingDetails="true"] {{
        background: {c.field}; color: {c.accent}; border-radius: 6px;
        padding: 2px 7px; font-weight: 500;
    }}
    QFrame[readinessAction="true"], QFrame[narratorCard="true"] {{
        background: {c.panel}; border: 1px solid {c.divider}; border-radius: 10px;
    }}
    QFrame[modelCard="true"] {{
        background: {c.panel}; border: 1px solid {c.divider}; border-radius: 12px;
    }}
    QLabel[modelMark] {{ border-radius: 9px; }}
    {marks}
    QLabel[modelVariant="true"] {{
        background: {c.selection}; color: {c.on_selection}; border-radius: 5px;
        padding: 2px 6px; font-weight: 600;
    }}
    QPushButton[modelInfo="true"] {{ padding: 2px; border-radius: 5px; }}
    QPushButton[modelInfo="true"]:checked {{ background: {c.selection}; }}
    QTableView[readiness="true"] QHeaderView::section {{ padding-left: 9px; }}
    QTableView[readiness="true"]::item {{ padding: 5px 7px; border: none; }}
    QTableView[readiness="true"], QTableView[voiceReferences="true"], QListWidget[voiceRoles="true"],
    QListWidget[voiceRoutes="true"] {{
        border: 1px solid {c.divider}; border-radius: 8px; background: {c.field};
    }}
    QListWidget[voiceRoles="true"] {{ padding: 5px; }}
    QListWidget[voiceRoles="true"]::item {{ border-radius: 8px; padding: 5px 6px; }}
    QTableView[voiceReferences="true"] {{ padding: 5px; }}
    QTableView[voiceReferences="true"]::item {{ padding: 0px 4px; border: none; }}
    QFrame[pinnedRecording="true"] {{
        background: {c.panel}; border: 1px solid {c.border}; border-radius: 8px;
    }}
    QFrame[pinnedRecording="true"][selected="true"] {{ border-color: {c.accent}; }}
    QPushButton[recordingTitle="true"] {{
        text-align: left; font-weight: 600; color: {c.text}; padding: 2px 5px;
    }}
    QFrame[pinnedRecording="true"] QPushButton:flat:hover {{ background: {c.button}; }}
    QGroupBox[previewDock="true"] {{
        background: transparent; padding: 0px; border: none;
    }}
    QListWidget[voiceRoles="true"]::item:selected, QListWidget[voiceRoutes="true"]::item:selected,
    QTableView[readiness="true"]::item:selected, QTableView[voiceReferences="true"]::item:selected {{
        background: {c.selection}; color: {c.on_selection};
    }}
    QMenu {{ background: {c.panel}; color: {c.text}; border: 1px solid {c.border}; }}
    QMenu[rolePicker="true"] {{ margin-top: 4px; border-radius: 12px; }}
    QListWidget[rolePicker="true"] {{ border: none; background: transparent; }}
    QListWidget[rolePicker="true"]::item {{ border-radius: 8px; padding: 6px 8px; }}
    QListWidget[rolePicker="true"]::item:hover {{ background: {c.button}; }}
    QListWidget[rolePicker="true"]::item:selected {{
        background: {c.selection}; color: {c.on_selection};
    }}
    QMenu::item:selected {{ background: {c.selection}; color: {c.on_selection}; }}
    QMenu::item:disabled {{ color: {c.muted}; }}
    QToolTip {{ background: {c.panel}; color: {c.text}; border: 1px solid {c.border}; padding: 4px; }}
    QScrollBar:vertical {{ border: none; background: transparent; width: 12px; margin: 3px; }}
    QScrollBar::handle:vertical {{ background: {c.border}; border-radius: 3px; min-height: 24px; }}
    QScrollBar::handle:vertical:hover {{ background: {c.muted}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}

    QPushButton:focus, QComboBox:focus, QSpinBox:focus, QLineEdit:focus, QPlainTextEdit:focus,
    QTextEdit:focus, QListWidget:focus, QTableView:focus {{
        border-color: {c.accent};
    }}
    QPushButton[mainAction="true"]:focus,
    QTabBar::tab:selected:focus {{ border-color: {c.on_accent}; }}
    """


def heading_label(text: str = "", *, page: bool = False) -> QLabel:
    heading = QLabel(text)
    heading.setProperty("heading", True)
    font = QApplication.font()
    font.setPointSizeF(font.pointSizeF() * (1.55 if page else 1.15))
    font.setWeight(QFont.Weight.DemiBold)
    heading.setFont(font)
    return heading


def section_divider() -> QFrame:
    divider = QFrame()
    divider.setFixedHeight(1)
    divider.setProperty("divider", True)
    return divider


def add_section_heading(form: QFormLayout, text: str, *, divider: bool = False) -> None:
    if divider:
        form.addRow(section_divider())
    form.addRow(heading_label(text))


def set_style_flag(widget: QWidget, name: str, enabled: bool) -> None:
    """Re-evaluate dynamic selectors only when the displayed state changes."""
    if bool(widget.property(name)) == enabled:
        return
    widget.setProperty(name, enabled)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def apply_north_theme(app: QApplication, scheme: Qt.ColorScheme) -> None:
    """Apply a specific palette, including to windows that are already open."""
    # Keep explicit dialog font changes inheritable under the application stylesheet.
    app.setAttribute(Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles)
    colors = _DARK if scheme == Qt.ColorScheme.Dark else _LIGHT
    QDir.setSearchPaths("north", [str(Path(__file__).parent / "icons" / "lucide")])
    palette = _palette(colors)
    if app.palette() != palette:
        app.setPalette(palette)
    # A native scheme change can also arrive as a queued notification. Avoid
    # repolishing every open widget if the preview already applied this style.
    stylesheet = _stylesheet(colors)
    if app.styleSheet() != stylesheet:
        app.setStyleSheet(stylesheet)


_THEME_SCHEMES = {
    "system": Qt.ColorScheme.Unknown,
    "light": Qt.ColorScheme.Light,
    "dark": Qt.ColorScheme.Dark,
}


def _refresh_north_theme(app: QApplication) -> None:
    # Resolve at delivery time. A queued system change can arrive after a
    # manual selection or after the user cancels a preview.
    scheme = _THEME_SCHEMES[app.property("northThemeMode") or "system"]
    if scheme == Qt.ColorScheme.Unknown:
        scheme = app.styleHints().colorScheme()
    apply_north_theme(app, scheme)


def set_north_theme_mode(app: QApplication, mode: str) -> None:
    if (app.property("northThemeMode") or "system") == mode:
        return
    app.setProperty("northThemeMode", mode)
    # Request matching native window chrome. Some platforms ignore this hint,
    # so the application palette also follows the explicit preference.
    app.styleHints().setColorScheme(_THEME_SCHEMES[mode])
    _refresh_north_theme(app)


def install_north_theme(app: QApplication) -> None:
    """Follow platform changes after Qt has installed its new system palette."""
    hints = app.styleHints()
    app.setStyle("Fusion")
    _refresh_north_theme(app)
    hints.colorSchemeChanged.connect(
        lambda _scheme: _refresh_north_theme(app),
        Qt.ConnectionType.QueuedConnection,
    )

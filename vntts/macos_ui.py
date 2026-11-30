from typing import Callable, Literal, TypeAlias, TypedDict

from PySide6.QtCore import QEvent, QEventLoop, QObject, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPalette, QTextOption
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.macos import (
    get_macos_permission_status,
    request_accessibility_permission,
    request_screen_capture_permission,
)

PermissionName: TypeAlias = Literal["screen_capture", "accessibility"]
PermissionGranted: TypeAlias = bool | None
PermissionRequest: TypeAlias = Callable[[], object]
UrlOpener: TypeAlias = Callable[[QUrl], bool]


class PermissionStatus(TypedDict):
    screen_capture: PermissionGranted
    accessibility: PermissionGranted


PermissionStatusProvider: TypeAlias = Callable[[], PermissionStatus]


privacy_urls: dict[PermissionName, str] = {
    "screen_capture": (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
    ),
    "accessibility": (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
    ),
}
permission_labels: dict[PermissionName, str] = {
    "screen_capture": "Screen Recording",
    "accessibility": "Accessibility",
}


class MacOSPermissionsDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        status_provider: PermissionStatusProvider | None = None,
        screen_request: PermissionRequest | None = None,
        accessibility_request: PermissionRequest | None = None,
        url_opener: UrlOpener | None = None,
    ) -> None:
        super().__init__(parent)
        self.status_provider = status_provider or get_macos_permission_status
        self.screen_request = screen_request or request_screen_capture_permission
        self.accessibility_request = (
            accessibility_request or request_accessibility_permission
        )
        self.url_opener = url_opener or QDesktopServices.openUrl
        self._refresh_on_activate = False
        self._request_active = False
        self._screen_granted: PermissionGranted = None
        self._screen_restart_needed = False
        self._visited_screen_permissions = False
        self.setWindowTitle("macOS permissions")
        self.setMinimumWidth(480)

        self.permission_fields = self._create_permission_fields()

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.operation_status = QPlainTextEdit(readOnly=True, tabChangesFocus=True)
        self.operation_status.setAccessibleName("Permission action status")
        self.operation_status.setFrameShape(QFrame.Shape.NoFrame)
        self.operation_status.viewport().setAutoFillBackground(False)
        self.operation_status.setWordWrapMode(
            QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
        )
        self.operation_status.setFixedHeight(
            self.operation_status.fontMetrics().lineSpacing() * 3 + 12
        )
        self.operation_status.hide()
        self.operation_status.installEventFilter(self)
        self.refresh_button = QPushButton("Refresh status")
        set_action_icon(self.refresh_button, "refresh-cw")
        self.refresh_button.setAccessibleName("Refresh macOS permission status")
        self.refresh_button.setToolTip("Refresh macOS permission status")
        self.refresh_button.setAutoDefault(False)
        self.refresh_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.refresh_button.clicked.connect(self.refresh)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        set_action_icon(close_button, "x")
        close_button.setDefault(True)
        buttons.rejected.connect(self.close)
        footer = QHBoxLayout()
        footer.addWidget(self.refresh_button)
        footer.addStretch()
        footer.addWidget(buttons)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(self.permission_fields)
        layout.addWidget(self.note)
        layout.addWidget(self.operation_status)
        layout.addLayout(footer)
        self.operation_status.textChanged.connect(self._update_operation_status)
        self.refresh()
        self.resize(560, self.sizeHint().height())

    def _create_permission_fields(self) -> QWidget:
        self.screen_status = QLabel()
        self.accessibility_status = QLabel()
        self.request_screen_button = QPushButton("Request")
        self.open_screen_button = QPushButton("Open Settings")
        self.request_accessibility_button = QPushButton("Request")
        self.open_accessibility_button = QPushButton("Open Settings")
        self.screen_status.setAccessibleName("Screen recording permission status")
        self.accessibility_status.setAccessibleName("Accessibility permission status")
        self.request_screen_button.setAccessibleDescription(
            "Request screen recording permission from macOS"
        )
        self.open_screen_button.setAccessibleDescription(
            "Open screen recording permissions in System Settings"
        )
        self.request_accessibility_button.setAccessibleDescription(
            "Request accessibility permission from macOS"
        )
        self.open_accessibility_button.setAccessibleDescription(
            "Open accessibility permissions in System Settings"
        )
        for button, icon in (
            (self.request_screen_button, "key-round"),
            (self.request_accessibility_button, "key-round"),
            (self.open_screen_button, "settings"),
            (self.open_accessibility_button, "settings"),
        ):
            set_action_icon(button, icon)
            button.setAutoDefault(False)
            button.setAccessibleName(button.accessibleDescription())
            button.setToolTip(button.accessibleDescription())
        self.request_screen_button.clicked.connect(self.request_screen)
        self.open_screen_button.clicked.connect(
            lambda: self.open_settings("screen_capture")
        )
        self.request_accessibility_button.clicked.connect(self.request_accessibility)
        self.open_accessibility_button.clicked.connect(
            lambda: self.open_settings("accessibility")
        )

        form = QFormLayout()
        for permission, purpose, status, request, settings in (
            (
                "screen_capture",
                "Text capture",
                self.screen_status,
                self.request_screen_button,
                self.open_screen_button,
            ),
            (
                "accessibility",
                "Auto advance",
                self.accessibility_status,
                self.request_accessibility_button,
                self.open_accessibility_button,
            ),
        ):
            identity = QWidget()
            identity_layout = QVBoxLayout(identity)
            identity_layout.setContentsMargins(0, 0, 0, 0)
            identity_layout.setSpacing(2)
            title = QLabel(permission_labels[permission])
            title_font = title.font()
            title_font.setBold(True)
            title.setFont(title_font)
            identity_layout.addWidget(title)
            description = QLabel(purpose)
            description.setForegroundRole(QPalette.ColorRole.PlaceholderText)
            identity_layout.addWidget(description)
            controls = QWidget()
            actions = QHBoxLayout(controls)
            actions.setContentsMargins(0, 0, 0, 0)
            actions.setSpacing(6)
            actions.addWidget(status)
            actions.addSpacing(6)
            actions.addStretch()
            actions.addWidget(request)
            actions.addWidget(settings)
            form.addRow(identity, controls)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setContentsMargins(0, 0, 0, 0)
        fields = QWidget()
        fields.setLayout(form)
        return fields

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.operation_status and event.type() == QEvent.Type.FontChange:
            self.operation_status.setFixedHeight(
                self.operation_status.fontMetrics().lineSpacing() * 3 + 12
            )
        return super().eventFilter(watched, event)

    def _fit_content(self) -> None:
        self.layout().activate()
        height = self.layout().totalHeightForWidth(self.width())
        self.resize(self.width(), max(height, self.minimumSizeHint().height()))

    def _update_operation_status(self) -> None:
        self.operation_status.setVisible(not self.operation_status.document().isEmpty())
        self._fit_content()

    def refresh(self) -> None:
        if self._request_active:
            return
        self.operation_status.clear()
        try:
            status = self.status_provider()
        except Exception as error:
            status = {"screen_capture": None, "accessibility": None}
            self.operation_status.setPlainText(
                f"Could not check permissions. Select Refresh status to retry.\n{error}"
            )
        screen_granted = status["screen_capture"]
        if screen_granted is not None:
            self._screen_restart_needed = screen_granted and (
                self._screen_granted is False or self._screen_restart_needed
            )
            self._screen_granted = screen_granted
        self.screen_status.setText(self._status_text(screen_granted))
        self.accessibility_status.setText(self._status_text(status["accessibility"]))
        restart_confirmed = screen_granted is True and self._screen_restart_needed
        self.note.setText(
            "Restart VNTTS to apply Screen Recording permission."
            if restart_confirmed
            else "If you changed Screen Recording, restart VNTTS."
        )
        self.note.setVisible(restart_confirmed or self._visited_screen_permissions)
        self._set_permission_actions(
            screen_granted,
            self.request_screen_button,
            self.open_screen_button,
        )
        self._set_permission_actions(
            status["accessibility"],
            self.request_accessibility_button,
            self.open_accessibility_button,
        )
        self._fit_content()

    @staticmethod
    def _set_permission_actions(
        granted: PermissionGranted,
        request_button: QPushButton,
        settings_button: QPushButton,
    ) -> None:
        request_button.setVisible(granted is False)
        settings_button.setText(
            "Manage in Settings" if granted is True else "Open Settings"
        )

    def request_screen(self) -> None:
        self._request_permission(self.screen_request, "screen_capture")

    def request_accessibility(self) -> None:
        self._request_permission(self.accessibility_request, "accessibility")

    def _set_request_active(self, active: bool) -> None:
        self._request_active = active
        self.permission_fields.setEnabled(not active)
        self.refresh_button.setEnabled(not active)

    def _request_permission(
        self,
        request: PermissionRequest,
        permission: PermissionName,
    ) -> None:
        if self._request_active:
            return
        permission_label = permission_labels[permission]
        self._refresh_on_activate = False
        self._set_request_active(True)
        self.operation_status.setPlainText(
            f"Requesting {permission_label} permission..."
        )
        try:
            QApplication.processEvents(
                QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
            )
            request()
        except Exception as error:
            self.operation_status.setPlainText(
                f"{permission_label}: request failed. Try Open Settings.\n{error}"
            )
            return
        finally:
            self._set_request_active(False)
        if permission == "screen_capture":
            self._visited_screen_permissions = True
        self._refresh_on_activate = True
        self.refresh()

    def open_settings(self, permission: PermissionName) -> None:
        if self._request_active:
            return
        name = permission_labels[permission]
        try:
            opened = self.url_opener(QUrl(privacy_urls[permission]))
        except Exception as error:
            self.operation_status.setPlainText(
                f"{name}: could not open System Settings. "
                f"Open it manually and search for {name}.\n{error}"
            )
            return
        if opened is False:
            self.operation_status.setPlainText(
                f"{name}: could not open System Settings. "
                f"Open it manually and search for {name}."
            )
            return
        self.operation_status.setPlainText(
            f"{name}: System Settings opened. Status will refresh on return."
        )
        if permission == "screen_capture":
            self._visited_screen_permissions = True
        self._refresh_on_activate = True

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.WindowActivate
            and self._refresh_on_activate
            and not self._request_active
        ):
            QTimer.singleShot(0, self, self._refresh_after_activation)
        return super().event(event)

    def _refresh_after_activation(self) -> None:
        if self._refresh_on_activate and not self._request_active:
            self._refresh_on_activate = False
            self.refresh()

    @staticmethod
    def _status_text(value: PermissionGranted) -> str:
        if value is None:
            return "Could not check"
        return "Granted" if value else "Not granted"

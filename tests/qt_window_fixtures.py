"""Observe even short-lived windows during Qt widget construction."""

from collections.abc import Iterator
from contextlib import contextmanager

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication, QWidget


@contextmanager
def observe_window_shows(application: QApplication) -> Iterator[list[QWidget]]:
    # A control can be shown and reparented before the constructor returns.
    shown: list[QWidget] = []

    class WindowObserver(QObject):
        def eventFilter(self, watched: QObject, event: QEvent) -> bool:
            if (
                event.type() == QEvent.Type.Show
                and isinstance(watched, QWidget)
                and watched.isWindow()
            ):
                shown.append(watched)
            return False

    observer = WindowObserver()
    application.installEventFilter(observer)
    try:
        yield shown
    finally:
        application.removeEventFilter(observer)

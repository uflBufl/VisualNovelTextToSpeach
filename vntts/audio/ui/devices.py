"""Forward Qt device inventory changes without opening the audio output."""

from __future__ import annotations

from threading import current_thread, main_thread
from typing import Any

from vntts.audio.system import request_discovery_refresh

_media_devices: Any = None


def initialize_audio_device_monitor() -> None:
    """Initialize Qt's native device notifications on the application's thread."""
    global _media_devices
    if _media_devices is not None or current_thread() is not main_thread():
        return
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtMultimedia import QMediaDevices

    application = QCoreApplication.instance()
    if application is None:
        return
    _media_devices = QMediaDevices(application)
    _media_devices.audioOutputsChanged.connect(request_discovery_refresh)
    QMediaDevices.defaultAudioOutput()

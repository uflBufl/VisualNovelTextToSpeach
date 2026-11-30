"""Shared capture authority policy for auto-advance controls."""

from vntts.macos import get_macos_permission_status
from vntts.settings import AppSettings

auto_advance_key_labels = {
    "space": "Space",
    "enter": "Enter",
    "right": "Right arrow",
    "down": "Down arrow",
}


def auto_advance_label(key: str) -> str:
    return f"Press {auto_advance_key_labels.get(key, key)} after speech"


def auto_advance_next_step(*, window_selected: bool) -> str:
    if not window_selected:
        return "Select the game window to send keys after speech."
    if get_macos_permission_status()["accessibility"] is False:
        return "Grant Accessibility permission in System Settings to send keys to the game."
    return ""


def auto_advance_allowed(capture_mode: str, sequence_mode: str) -> bool:
    return capture_mode == "window" and sequence_mode != "audio-manual"


def auto_advance_control_state(
    capture_mode: str, sequence_mode: str, checked: bool
) -> tuple[bool, bool, str]:
    allowed = auto_advance_allowed(capture_mode, sequence_mode)
    if capture_mode != "window":
        tooltip = "Switch capture to a selected game window."
    elif sequence_mode == "audio-manual":
        tooltip = (
            "Sequence-first canonical routing never sends advance keys in the "
            "manual recovery mode."
        )
    elif sequence_mode == "audio-auto":
        tooltip = (
            "Guarded sequence control sends at most one key for the current "
            "automatic event, only while the selected game window is focused and "
            "its dialogue frame remains visible and stable."
        )
    else:
        tooltip = ""
    return allowed, bool(checked and allowed), tooltip


def guard_auto_advance_settings(settings: AppSettings) -> AppSettings:
    """Clear impossible auto-advance state at settings publication boundaries."""
    enabled = settings.auto_advance_enabled and auto_advance_allowed(
        settings.capture_mode,
        settings.live_sequence_mode,
    )
    if enabled == settings.auto_advance_enabled:
        return settings
    return settings.updated(auto_advance_enabled=enabled)

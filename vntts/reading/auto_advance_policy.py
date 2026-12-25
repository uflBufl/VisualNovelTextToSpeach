"""Shared capture authority policy for auto-advance controls."""

from vntts.macos import get_macos_permission_status

AUTO_ADVANCE_LABEL = "Auto advance after speech"

auto_advance_key_labels = {
    "space": "Space",
    "enter": "Enter",
    "right": "Right arrow",
    "down": "Down arrow",
}


def auto_advance_next_step(*, window_selected: bool) -> str:
    if not window_selected:
        return "Select the game window to enable auto advance."
    if get_macos_permission_status()["accessibility"] is False:
        return (
            "Grant Accessibility permission in System Settings to enable auto advance."
        )
    return ""


def auto_advance_allowed(
    capture_mode: str, sequence_mode: str, *, read_screen_pages: bool = False
) -> bool:
    return (
        not read_screen_pages
        and capture_mode == "window"
        and sequence_mode != "audio-manual"
    )


def auto_advance_control_state(
    capture_mode: str,
    sequence_mode: str,
    checked: bool,
    *,
    key: str | None = None,
    detect_anecdotes: bool = True,
    read_screen_pages: bool = False,
) -> tuple[bool, bool, str]:
    allowed = auto_advance_allowed(
        capture_mode, sequence_mode, read_screen_pages=read_screen_pages
    )
    if read_screen_pages:
        tooltip = "Scroll and turn pages yourself in scrolling page mode."
    elif capture_mode != "window":
        tooltip = "Switch capture to a selected game window."
    elif sequence_mode == "audio-manual":
        tooltip = (
            "Sequence-first canonical routing never sends advance keys in the "
            "manual recovery mode."
        )
    else:
        key_label = (
            auto_advance_key_labels.get(key, key) if key else "the configured key"
        )
        action = f"After speech, auto advance presses {key_label} for regular dialogue"
        layouts = "anecdotes and " if detect_anecdotes else ""
        action += (
            " or clicks the current text once in Reverse: 1999 "
            f"{layouts}supported map conversations"
        )
        tooltip = (
            f"{action}. "
            "A key press can retry once if the same full line stays visible and "
            "the game keeps focus. Make choices and interact with objects in the game."
        )
    if not allowed:
        tooltip = (
            f"Auto advance is unavailable. {tooltip} "
            f"Saved preference: {'on' if checked else 'off'}."
        )
    return allowed, bool(checked and allowed), tooltip

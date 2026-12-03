import sys
from collections.abc import Mapping

from pynput import keyboard


class HotkeyValidationError(ValueError):
    def __init__(self, message: str, *, label: str | None = None) -> None:
        super().__init__(message)
        self.label = label


_modifier_keys: set[keyboard.Key] = {
    keyboard.Key.alt,
    keyboard.Key.alt_l,
    keyboard.Key.alt_r,
    keyboard.Key.alt_gr,
    keyboard.Key.ctrl,
    keyboard.Key.ctrl_l,
    keyboard.Key.ctrl_r,
    keyboard.Key.cmd,
    keyboard.Key.cmd_l,
    keyboard.Key.cmd_r,
    keyboard.Key.shift,
    keyboard.Key.shift_l,
    keyboard.Key.shift_r,
}

_modifier_key_codes = {keyboard.KeyCode.from_vk(key.value.vk) for key in _modifier_keys}


def default_hotkey(key: str, *, platform: str | None = None) -> str:
    platform = sys.platform if platform is None else platform
    primary_modifier = "<cmd>" if platform == "darwin" else "<ctrl>"
    return f"{primary_modifier}+<shift>+{key}"


def validate_hotkey_assignments(
    assignments: Mapping[str, str], *, platform: str | None = None
) -> None:
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        _validate_macos_assignments(assignments)
        return
    parsed_assignments: dict[str, frozenset[keyboard.Key | keyboard.KeyCode]] = {}
    for label, hotkey in assignments.items():
        try:
            parsed = keyboard.HotKey.parse(hotkey)
        except (TypeError, ValueError) as error:
            raise HotkeyValidationError(f"{label}: {error}", label=label) from error
        if any(key in _modifier_key_codes for key in parsed):
            raise HotkeyValidationError(
                f"{label}: use canonical modifier names, such as <ctrl> or <shift>",
                label=label,
            )
        regular_keys = [key for key in parsed if key not in _modifier_keys]
        if len(regular_keys) != 1 or len(parsed) == 1:
            raise HotkeyValidationError(
                f"{label}: press modifiers together with one regular key", label=label
            )
        parsed_assignments[label] = frozenset(parsed)

    seen: dict[frozenset[keyboard.Key | keyboard.KeyCode], str] = {}
    for label, parsed in parsed_assignments.items():
        if parsed in seen:
            raise HotkeyValidationError(
                f"{label} duplicates the shortcut used by {seen[parsed]}", label=label
            )
        seen[parsed] = label

    reserved = {
        frozenset(keyboard.HotKey.parse(hotkey))
        for hotkey in _reserved_hotkeys(platform)
    }
    for label, parsed in parsed_assignments.items():
        if parsed in reserved:
            raise HotkeyValidationError(
                f"{label}: this shortcut is reserved by the operating system",
                label=label,
            )


def _validate_macos_assignments(assignments: Mapping[str, str]) -> None:
    from vntts.macos_hotkeys import parse_macos_hotkey

    reserved = {
        parse_macos_hotkey(shortcut) for shortcut in _reserved_hotkeys("darwin")
    }
    seen: dict[tuple[str | int, int], str] = {}
    for label, shortcut in assignments.items():
        try:
            parsed = parse_macos_hotkey(shortcut)
        except (TypeError, ValueError) as error:
            raise HotkeyValidationError(f"{label}: {error}", label=label) from error
        if parsed in reserved:
            raise HotkeyValidationError(
                f"{label}: this shortcut is reserved by the operating system",
                label=label,
            )
        if parsed in seen:
            raise HotkeyValidationError(
                f"{label} duplicates the shortcut used by {seen[parsed]}", label=label
            )
        seen[parsed] = label


def _reserved_hotkeys(platform: str) -> tuple[str, ...]:
    if platform == "darwin":
        return (
            "<cmd>+q",
            "<cmd>+w",
            "<cmd>+<space>",
            "<cmd>+<tab>",
        )
    return (
        "<alt>+<f4>",
        "<ctrl>+<alt>+<delete>",
    )

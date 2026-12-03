"""Exclusive Carbon hotkeys; this backend never observes ordinary key events."""

import ctypes
import itertools
import logging
import sys
import threading
from collections.abc import Callable, Mapping
from typing import Any

_log = logging.getLogger(__name__)
_modifier_masks = {
    "<cmd>": 1 << 8,
    "<shift>": 1 << 9,
    "<alt>": 1 << 11,
    "<ctrl>": 1 << 12,
}
_named_codes = {
    "<enter>": 36,
    "<tab>": 48,
    "<space>": 49,
    "<backspace>": 51,
    "<esc>": 53,
    "<insert>": 114,
    "<home>": 115,
    "<page_up>": 116,
    "<delete>": 117,
    "<end>": 119,
    "<page_down>": 121,
    "<left>": 123,
    "<right>": 124,
    "<down>": 125,
    "<up>": 126,
}
_named_codes.update(
    {
        f"<f{number}>": code
        for number, code in enumerate(
            (
                122,
                120,
                99,
                118,
                96,
                97,
                98,
                100,
                101,
                109,
                103,
                111,
                105,
                107,
                113,
                106,
                64,
                79,
                80,
                90,
            ),
            1,
        )
    }
)
_modifier_codes = set(range(54, 64))
_keypad_codes = {65, 67, 69, 71, 75, 76, 78, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91, 92}
_signature = int.from_bytes(b"VNTT", "big")
_ids = itertools.count(1)
# Carbon retains only the C function pointer, so failed cleanup must pin its owner.
_failed_cleanup: set["MacOSHotkeys"] = set()


def parse_macos_hotkey(hotkey: str) -> tuple[str | int, int]:
    if not isinstance(hotkey, str):
        raise ValueError("invalid shortcut")
    tokens = hotkey.casefold().split("+")
    if tokens[-2:] == ["", ""]:
        tokens[-2:] = ["+"]
    if len(tokens) < 2:
        raise ValueError("press modifiers together with one regular key")
    modifiers = 0
    for token in tokens[:-1]:
        if token not in _modifier_masks:
            raise ValueError("use canonical modifier names, such as <ctrl> or <shift>")
        if modifiers & _modifier_masks[token]:
            raise ValueError("duplicate modifier")
        modifiers |= _modifier_masks[token]
    key = tokens[-1]
    if key in _modifier_masks:
        raise ValueError("press modifiers together with one regular key")
    if key in _named_codes:
        return _named_codes[key], modifiers
    if (
        key.startswith("<")
        and key.endswith(">")
        and key[1:-1].isascii()
        and key[1:-1].isdecimal()
    ):
        try:
            code = int(key[1:-1])
        except ValueError:
            raise ValueError("unsupported physical key code") from None
        if code in _modifier_codes:
            raise ValueError("use canonical modifier names, such as <ctrl> or <shift>")
        if 0 <= code <= 127:
            return code, modifiers
    if len(key) == 1 and key.isprintable() and len(key.upper()) == 1:
        return key, modifiers
    raise ValueError(f"unsupported macOS shortcut key {key}")


class _HotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


class _EventType(ctypes.Structure):
    _fields_ = [("event_class", ctypes.c_uint32), ("event_kind", ctypes.c_uint32)]


_EventCallback = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
)


class _CarbonAPI:
    def __init__(self) -> None:
        if sys.platform != "darwin":
            raise OSError("Carbon hotkeys require macOS")
        self.carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        self.core = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        p = ctypes.c_void_p
        u = ctypes.c_uint32
        count = ctypes.c_ulong
        s = ctypes.c_int32
        self._bind(self.carbon, "GetApplicationEventTarget", [], p)
        self._bind(
            self.carbon,
            "InstallEventHandler",
            [p, _EventCallback, u, ctypes.POINTER(_EventType), p, ctypes.POINTER(p)],
            s,
        )
        self._bind(self.carbon, "RemoveEventHandler", [p], s)
        self._bind(
            self.carbon,
            "RegisterEventHotKey",
            [u, u, _HotKeyID, p, u, ctypes.POINTER(p)],
            s,
        )
        self._bind(self.carbon, "UnregisterEventHotKey", [p], s)
        self._bind(
            self.carbon,
            "GetEventParameter",
            [p, u, u, ctypes.POINTER(u), count, ctypes.POINTER(count), p],
            s,
        )
        self._bind(self.carbon, "TISCopyCurrentKeyboardLayoutInputSource", [], p)
        self._bind(
            self.carbon, "TISCopyCurrentASCIICapableKeyboardLayoutInputSource", [], p
        )
        self._bind(self.carbon, "TISGetInputSourceProperty", [p, p], p)
        self._bind(self.carbon, "LMGetKbdType", [], ctypes.c_uint8)
        self._bind(
            self.carbon,
            "UCKeyTranslate",
            [
                p,
                ctypes.c_uint16,
                ctypes.c_uint16,
                u,
                u,
                u,
                ctypes.POINTER(u),
                count,
                ctypes.POINTER(count),
                ctypes.POINTER(ctypes.c_uint16),
            ],
            s,
        )
        self._bind(self.core, "CFDataGetBytePtr", [p], p)
        self._bind(self.core, "CFRelease", [p], None)
        self.layout_property = p.in_dll(self.carbon, "kTISPropertyUnicodeKeyLayoutData")
        self.target = self.carbon.GetApplicationEventTarget()

    @staticmethod
    def _bind(
        library: ctypes.CDLL, name: str, arguments: list[Any], result: Any
    ) -> None:
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = result

    @staticmethod
    def check(status: int, operation: str) -> None:
        if status == -9878:  # eventHotKeyExistsErr
            raise OSError(
                f"{operation}: shortcut already registered by another application "
                "(macOS status -9878)"
            )
        if status:
            raise OSError(f"{operation} failed (macOS status {status})")

    def characters(self) -> dict[str, tuple[int, int]]:
        result: dict[str, tuple[int, int]] = {}
        # ASCII fallback keeps Command+Latin defaults usable in non-Latin layouts.
        for copy_source in (
            self.carbon.TISCopyCurrentKeyboardLayoutInputSource,
            self.carbon.TISCopyCurrentASCIICapableKeyboardLayoutInputSource,
        ):
            source = copy_source()
            if not source:
                continue
            try:
                data = self.carbon.TISGetInputSourceProperty(
                    source, self.layout_property
                )
                if not data:
                    continue
                layout = self.core.CFDataGetBytePtr(data)
                for shift in (0, 1 << 9):
                    for code in range(128):
                        if code in _keypad_codes or code in _modifier_codes:
                            continue
                        dead = ctypes.c_uint32()
                        length = ctypes.c_ulong()
                        output = (ctypes.c_uint16 * 8)()
                        status = self.carbon.UCKeyTranslate(
                            layout,
                            code,
                            0,
                            shift >> 8,
                            self.carbon.LMGetKbdType(),
                            1,
                            ctypes.byref(dead),
                            8,
                            ctypes.byref(length),
                            output,
                        )
                        if not status and length.value:
                            character = (
                                bytes(output)[: length.value * 2]
                                .decode("utf-16-le")
                                .casefold()
                            )
                            if len(character) == 1 and character.isprintable():
                                result.setdefault(character, (code, shift))
            finally:
                self.core.CFRelease(source)
        return result

    def install(self, callback: Callable[[int], bool]) -> tuple[ctypes.c_void_p, Any]:
        @_EventCallback
        def dispatch(_call: Any, event: Any, _data: Any) -> int:
            identity = _HotKeyID()
            status = self.carbon.GetEventParameter(
                event,
                int.from_bytes(b"----", "big"),
                int.from_bytes(b"hkid", "big"),
                None,
                ctypes.sizeof(identity),
                None,
                ctypes.byref(identity),
            )
            if status or identity.signature != _signature:
                return -9874  # eventNotHandledErr
            try:
                return 0 if callback(identity.id) else -9874
            except Exception:
                _log.exception("Global shortcut callback failed")
                return 0

        handler = ctypes.c_void_p()
        event_type = _EventType(int.from_bytes(b"keyb", "big"), 5)
        self.check(
            self.carbon.InstallEventHandler(
                self.target,
                dispatch,
                1,
                ctypes.byref(event_type),
                None,
                ctypes.byref(handler),
            ),
            "Install hotkey handler",
        )
        return handler, dispatch

    def register(self, combination: tuple[int, int], identity: int) -> ctypes.c_void_p:
        reference = ctypes.c_void_p()
        self.check(
            self.carbon.RegisterEventHotKey(
                *combination,
                _HotKeyID(_signature, identity),
                self.target,
                1,
                ctypes.byref(reference),
            ),
            "Register exclusive shortcut",
        )
        return reference

    def unregister(self, reference: ctypes.c_void_p) -> None:
        self.check(self.carbon.UnregisterEventHotKey(reference), "Unregister shortcut")

    def remove(self, handler: ctypes.c_void_p) -> None:
        self.check(self.carbon.RemoveEventHandler(handler), "Remove hotkey handler")

    @staticmethod
    def observe_layout(callback: Callable[[], None]) -> tuple[Any, Any]:
        from Foundation import NSDistributedNotificationCenter, NSOperationQueue

        center = NSDistributedNotificationCenter.defaultCenter()
        observer = center.addObserverForName_object_queue_usingBlock_(
            "com.apple.Carbon.TISNotifySelectedKeyboardInputSourceChanged",
            None,
            NSOperationQueue.mainQueue(),
            lambda notification: callback(),
        )
        return center, observer

    @staticmethod
    def remove_observer(observation: tuple[Any, Any]) -> None:
        center, observer = observation
        center.removeObserver_(observer)


class MacOSHotkeys:
    def __init__(
        self,
        assignments: Mapping[str, Callable[[], object]],
        *,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._assignments = dict(assignments)
        self._on_error = on_error
        self._api: _CarbonAPI | None = None
        self._handler: tuple[ctypes.c_void_p, Any] | None = None
        self._observation: tuple[Any, Any] | None = None
        self._registrations: dict[tuple[int, int], tuple[int, ctypes.c_void_p]] = {}
        self._callbacks: dict[int, Callable[[], object]] = {}
        self._suspended = False
        self._retired: list[ctypes.c_void_p] = []

    @property
    def active(self) -> bool:
        return self._handler is not None and not self._suspended

    @staticmethod
    def _require_main_thread() -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("macOS hotkeys must be changed on the main thread")

    def start(self) -> None:
        self._require_main_thread()
        if self._handler is not None:
            return
        self._api = _CarbonAPI()
        self._handler = self._api.install(self._dispatch)
        try:
            self.replace(self._assignments)
            self._observation = self._api.observe_layout(self._layout_changed)
        except BaseException as error:
            try:
                self.stop()
            except Exception as cleanup_error:
                error.add_note(str(cleanup_error))
            raise

    def replace(self, assignments: Mapping[str, Callable[[], object]]) -> None:
        self._require_main_thread()
        if self._handler is None:
            raise RuntimeError("macOS hotkeys are not started")
        assert self._api is not None
        characters = self._api.characters() if assignments else {}
        reserved = {(code, _modifier_masks["<cmd>"]) for code in (48, 49)}
        for character in ("q", "w"):
            if character in characters:
                code, implicit_modifiers = characters[character]
                reserved.add((code, _modifier_masks["<cmd>"] | implicit_modifiers))
        resolved = {}
        names = {}
        for shortcut, callback in assignments.items():
            key, modifiers = parse_macos_hotkey(shortcut)
            if isinstance(key, str):
                if key not in characters:
                    raise ValueError(
                        f"{shortcut}: key unavailable in the current keyboard layout"
                    )
                key, implicit_modifiers = characters[key]
                modifiers |= implicit_modifiers
            combination = (key, modifiers)
            if combination in reserved:
                raise ValueError(
                    f"{shortcut}: this shortcut is reserved by the operating system"
                )
            if combination in resolved:
                raise ValueError(f"{shortcut}: duplicates a registered shortcut")
            resolved[combination] = callback
            names[combination] = shortcut
        staged = {}
        try:
            for combination in resolved:
                if combination in self._registrations:
                    continue
                identity = next(_ids)
                try:
                    reference = self._api.register(combination, identity)
                except OSError as error:
                    raise OSError(
                        f"{names[combination]}: unable to register this shortcut; "
                        "choose another shortcut or release it in the other application. "
                        f"{error}"
                    ) from error
                staged[combination] = (identity, reference)
        except BaseException as error:
            for _identity, reference in staged.values():
                try:
                    self._api.unregister(reference)
                except OSError as cleanup_error:
                    self._retired.append(reference)
                    error.add_note(str(cleanup_error))
            raise
        registrations = {
            combination: self._registrations[combination]
            if combination in self._registrations
            else staged[combination]
            for combination in resolved
        }
        # Commit callbacks together, so reused keys can swap actions safely.
        self._callbacks = {
            registrations[combination][0]: callback
            for combination, callback in resolved.items()
        }
        old = self._registrations
        self._registrations = registrations
        self._assignments = dict(assignments)
        self._suspended = False
        for combination in old.keys() - registrations.keys():
            reference = old[combination][1]
            try:
                self._api.unregister(reference)
            except OSError as error:
                self._retired.append(reference)
                self._report_error(
                    f"Shortcut updated, but an old registration could not be released: {error}"
                )

    def _dispatch(self, identity: int) -> bool:
        callback = self._callbacks.get(identity)
        if callback is None:
            return False
        if not self._suspended:
            callback()
        return True

    def _layout_changed(self) -> None:
        if self._handler is None:
            return
        try:
            self.replace(self._assignments)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            # Never trigger the old physical key as a different logical shortcut.
            self._suspended = True
            message = f"Global shortcuts paused after keyboard layout change: {error}"
            self._report_error(message)

    def _report_error(self, message: str) -> None:
        if self._on_error is not None:
            try:
                self._on_error(message)
            except Exception:
                _log.exception("Unable to report global shortcut error: %s", message)
        else:
            _log.error(message)

    def stop(self) -> None:
        self._require_main_thread()
        self._suspended = True
        self._callbacks.clear()
        if self._api is None:
            return
        errors = []
        if self._observation is not None:
            try:
                self._api.remove_observer(self._observation)
                self._observation = None
            except Exception as error:
                errors.append(error)
        for reference in tuple(self._retired):
            try:
                self._api.unregister(reference)
                self._retired.remove(reference)
            except OSError as error:
                errors.append(error)
        for combination, (_identity, reference) in tuple(self._registrations.items()):
            try:
                self._api.unregister(reference)
                del self._registrations[combination]
            except OSError as error:
                errors.append(error)
        if self._handler is not None:
            try:
                self._api.remove(self._handler[0])
                self._handler = None
            except OSError as error:
                errors.append(error)
        if errors:
            _failed_cleanup.add(self)
            raise OSError("; ".join(str(error) for error in errors))
        _failed_cleanup.discard(self)

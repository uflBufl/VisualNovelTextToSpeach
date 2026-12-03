import ctypes
import os
import sys
import unittest
from unittest.mock import Mock, patch

from vntts.hotkeys import HotkeyValidationError, validate_hotkey_assignments
from vntts.macos_hotkeys import MacOSHotkeys, _HotKeyID, _signature, parse_macos_hotkey


class MacOSHotkeyValidationTest(unittest.TestCase):
    def test_supported_logical_physical_named_and_plus_keys(self):
        for shortcut, expected in (
            ("<cmd>+<shift>+h", ("h", 768)),
            ("<ctrl>++", ("+", 4096)),
            ("<alt>+я", ("я", 2048)),
            ("<ctrl>+<f20>", (90, 4096)),
            ("<ctrl>+<0>", (0, 4096)),
        ):
            with self.subTest(shortcut=shortcut):
                self.assertEqual(parse_macos_hotkey(shortcut), expected)
                validate_hotkey_assignments({"Read once": shortcut}, platform="darwin")

    def test_macos_rejects_unregistrable_keys_and_modifiers_with_label(self):
        for shortcut in (
            "<cmd>+<media_volume_up>",
            "<cmd>+<caps_lock>",
            "<cmd>+<f21>",
            "<cmd>+<57>",
            "<ctrl_r>+h",
            "<cmd>+<cmd>+h",
            "<cmd>+ß",
            "<cmd>+<128>",
        ):
            with self.subTest(shortcut=shortcut):
                with self.assertRaises(HotkeyValidationError) as raised:
                    validate_hotkey_assignments(
                        {"Read once": shortcut}, platform="darwin"
                    )
                self.assertEqual(raised.exception.label, "Read once")

    def test_validation_does_not_load_native_frameworks(self):
        with patch(
            "vntts.macos_hotkeys._CarbonAPI", side_effect=AssertionError("loaded")
        ):
            validate_hotkey_assignments({"Read once": "<cmd>+h"}, platform="darwin")

    def test_named_and_physical_aliases_are_duplicates(self):
        with self.assertRaisesRegex(HotkeyValidationError, "duplicates"):
            validate_hotkey_assignments(
                {"Read once": "<cmd>+<enter>", "Live reading": "<cmd>+<36>"},
                platform="darwin",
            )


class FakeCarbon:
    def __init__(self):
        self.installed = None
        self.registered = {}
        self.characters_map = {
            "h": (4, 0),
            "j": (38, 0),
            "k": (40, 0),
            "=": (24, 0),
            "+": (24, 512),
            "q": (12, 0),
            "w": (13, 0),
        }
        self.fail_combination = None
        self.next_reference = 1
        self.observer = None
        self.fail_remove = False
        self.fail_unregister = False

    def characters(self):
        return self.characters_map

    def install(self, callback):
        self.installed = callback
        return object(), callback

    def remove(self, handler):
        if self.fail_remove:
            raise OSError("remove failed")
        self.installed = None

    def register(self, combination, identity):
        if combination == self.fail_combination:
            raise OSError("conflict")
        if any(value[0] == combination for value in self.registered.values()):
            raise AssertionError("duplicate native registration")
        reference = self.next_reference
        self.next_reference += 1
        self.registered[reference] = combination, identity
        return reference

    def unregister(self, reference):
        if self.fail_unregister:
            raise OSError("unregister failed")
        del self.registered[reference]

    def observe_layout(self, callback):
        self.observer = callback
        return callback

    def remove_observer(self, observer):
        self.observer = None

    def trigger(self, combination):
        identity = next(
            identity
            for native, identity in self.registered.values()
            if native == combination
        )
        return self.installed(identity)


class MacOSHotkeysTest(unittest.TestCase):
    def setUp(self):
        self.api = FakeCarbon()
        self.patch = patch("vntts.macos_hotkeys._CarbonAPI", return_value=self.api)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.read = Mock()
        self.live = Mock()
        self.errors = Mock()
        self.listener = MacOSHotkeys(
            {"<cmd>+h": self.read, "<cmd>+j": self.live}, on_error=self.errors
        )
        self.addCleanup(self.listener.stop)

    def test_only_registered_ids_are_delivered_and_stop_is_idempotent(self):
        self.listener.start()
        self.assertTrue(self.listener.active)
        self.assertFalse(self.api.installed(0))
        self.assertTrue(self.api.trigger((4, 256)))
        self.read.assert_called_once_with()
        self.live.assert_not_called()
        self.listener.stop()
        self.listener.stop()
        self.assertFalse(self.listener.active)
        self.assertEqual(self.api.registered, {})
        self.assertIsNone(self.api.installed)
        self.assertIsNone(self.api.observer)

    def test_overlapping_replacement_swaps_callbacks_without_re_registering(self):
        self.listener.start()
        registrations = dict(self.api.registered)
        self.listener.replace({"<cmd>+h": self.live, "<cmd>+j": self.read})
        self.assertEqual(self.api.registered, registrations)
        self.api.trigger((4, 256))
        self.live.assert_called_once_with()
        self.read.assert_not_called()

    def test_suspending_for_shortcut_capture_does_not_read_keyboard_layouts(self):
        self.listener.start()
        with patch.object(
            self.api, "characters", side_effect=AssertionError("layout read")
        ):
            self.listener.replace({})
        self.assertEqual(self.api.registered, {})

    def test_failed_registration_preserves_old_bindings_and_callbacks(self):
        self.listener.start()
        registrations = dict(self.api.registered)
        self.api.fail_combination = (40, 256)
        with self.assertRaisesRegex(OSError, "<cmd>\\+k.*choose another"):
            self.listener.replace({"<ctrl>+j": self.live, "<cmd>+k": self.live})
        self.assertEqual(self.api.registered, registrations)
        self.api.trigger((4, 256))
        self.read.assert_called_once_with()

    def test_partial_start_failure_releases_handler_and_registrations(self):
        self.api.fail_combination = (38, 256)
        with self.assertRaisesRegex(OSError, "conflict"):
            self.listener.start()
        self.assertEqual(self.api.registered, {})
        self.assertIsNone(self.api.installed)
        self.assertFalse(self.listener.active)

    def test_resolved_duplicates_and_reserved_physical_keys_are_rejected(self):
        self.listener.start()
        registrations = dict(self.api.registered)
        for assignments, message in (
            ({"<cmd>++": self.read, "<cmd>+<shift>+=": self.live}, "duplicates"),
            ({"<cmd>+<12>": self.read}, "reserved"),
        ):
            with self.subTest(assignments=assignments):
                with self.assertRaisesRegex(ValueError, message):
                    self.listener.replace(assignments)
                self.assertEqual(self.api.registered, registrations)

    def test_layout_notification_rebinds_logical_keys_and_preserves_physical_keys(self):
        self.listener.start()
        self.listener.replace({"<cmd>+h": self.read, "<cmd>+<38>": self.live})
        self.api.characters_map["h"] = (40, 0)
        self.api.observer()
        self.assertEqual(
            {value[0] for value in self.api.registered.values()}, {(40, 256), (38, 256)}
        )
        self.api.trigger((40, 256))
        self.read.assert_called_once_with()

    def test_layout_failure_suspends_old_keys_until_successful_rebind(self):
        self.listener.start()
        self.api.characters_map["h"] = (40, 0)
        self.api.fail_combination = (40, 256)
        self.api.observer()
        self.assertFalse(self.listener.active)
        self.errors.assert_called_once()
        self.api.trigger((4, 256))
        self.read.assert_not_called()
        self.api.fail_combination = None
        self.api.observer()
        self.assertTrue(self.listener.active)
        self.api.trigger((40, 256))
        self.read.assert_called_once_with()

    def test_shutdown_keeps_failed_native_handles_for_retry(self):
        self.listener.start()
        self.api.fail_unregister = True
        self.api.fail_remove = True
        with self.assertRaisesRegex(OSError, "unregister failed.*remove failed"):
            self.listener.stop()
        self.assertFalse(self.listener.active)
        self.api.trigger((4, 256))
        self.read.assert_not_called()
        self.api.fail_unregister = False
        self.api.fail_remove = False
        self.listener.stop()
        self.assertEqual(self.api.registered, {})

    def test_start_preserves_primary_error_when_cleanup_fails(self):
        self.api.fail_combination = (38, 256)
        self.api.fail_remove = True
        with self.assertRaisesRegex(OSError, "conflict") as raised:
            self.listener.start()
        self.assertIn("remove failed", raised.exception.__notes__[0])
        self.api.fail_remove = False


@unittest.skipUnless(
    sys.platform == "darwin" and os.environ.get("VNTTS_TEST_NATIVE_HOTKEYS") == "1",
    "requires an unsandboxed macOS GUI session and explicit native-hotkey test opt-in",
)
class NativeMacOSHotkeysTest(unittest.TestCase):
    def test_exclusive_registration_and_queued_qt_delivery(self):
        from PySide6.QtWidgets import QApplication

        application = QApplication.instance() or QApplication([])
        callback = Mock()
        shortcut = "<cmd>+<ctrl>+<alt>+<shift>+<f20>"
        listener = MacOSHotkeys({shortcut: callback})
        self.addCleanup(listener.stop)
        listener.start()
        api = listener._api
        self.assertTrue(listener.active)
        conflicting = MacOSHotkeys({shortcut: Mock()})
        self.addCleanup(conflicting.stop)
        with self.assertRaisesRegex(OSError, "choose another shortcut"):
            conflicting.start()
        p = ctypes.c_void_p
        u = ctypes.c_uint32
        status = ctypes.c_int32
        api._bind(
            api.carbon,
            "CreateEvent",
            [p, u, u, ctypes.c_double, u, ctypes.POINTER(p)],
            status,
        )
        api._bind(api.carbon, "SetEventParameter", [p, u, u, ctypes.c_ulong, p], status)
        api._bind(api.carbon, "ReleaseEvent", [p], None)
        api._bind(api.carbon, "GetMainEventQueue", [], p)
        api._bind(api.carbon, "PostEventToQueue", [p, p, ctypes.c_int16], status)
        event = p()
        api.check(
            api.carbon.CreateEvent(
                None, int.from_bytes(b"keyb", "big"), 5, 0, 0, ctypes.byref(event)
            ),
            "Create scoped hotkey event",
        )
        try:
            identity = _HotKeyID(
                _signature, next(iter(listener._registrations.values()))[0]
            )
            api.check(
                api.carbon.SetEventParameter(
                    event,
                    int.from_bytes(b"----", "big"),
                    int.from_bytes(b"hkid", "big"),
                    ctypes.sizeof(identity),
                    ctypes.byref(identity),
                ),
                "Set scoped hotkey event",
            )
            # This stays in our application's queue; no system keyboard input is sent.
            api.check(
                api.carbon.PostEventToQueue(api.carbon.GetMainEventQueue(), event, 1),
                "Queue scoped hotkey event",
            )
            for _ in range(10):
                application.processEvents()
            callback.assert_called_once_with()
        finally:
            api.carbon.ReleaseEvent(event)
        listener.replace({})
        self.assertEqual(listener._registrations, {})
        listener.replace({shortcut: callback})
        listener.stop()
        self.assertFalse(listener.active)
        self.assertEqual(listener._registrations, {})


if __name__ == "__main__":
    unittest.main()

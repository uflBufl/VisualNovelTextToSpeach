import json
import os
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil

from vntts.window_capture import (
    LinuxX11WindowBackend,
    MacOSWindowBackend,
    WaylandWindowBackend,
    WindowAmbiguousError,
    WindowCaptureError,
    WindowCaptureTarget,
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
    WindowMinimizedError,
    WindowNotFoundError,
    create_window_backend,
    ensure_screen_capture_supported,
    is_native_wayland_session,
)


class FakeQuartz:
    kCGWindowLayer = "layer"
    kCGWindowBounds = "bounds"
    kCGWindowOwnerName = "owner"
    kCGWindowName = "name"
    kCGWindowNumber = "number"
    kCGWindowOwnerPID = "pid"
    kCGWindowIsOnscreen = "onscreen"
    kCGWindowAlpha = "alpha"
    kCGWindowListOptionAll = 0
    kCGWindowListOptionOnScreenOnly = 1
    kCGWindowListExcludeDesktopElements = 2
    kCGWindowListOptionIncludingWindow = 4
    kCGNullWindowID = 0
    kCGStatusWindowLevelKey = 9

    def __init__(self, windows):
        self.windows = windows

    def CGWindowListCopyWindowInfo(self, option, window_id):
        if option == self.kCGWindowListOptionIncludingWindow:
            return [
                window
                for window in self.windows
                if window[self.kCGWindowNumber] == window_id
            ]
        if option & self.kCGWindowListOptionOnScreenOnly:
            return [window for window in self.windows if window["onscreen"]]
        return self.windows

    def CGGetActiveDisplayList(self, _maximum, _displays, _count):
        return 0, (1,), 1

    def CGWindowLevelForKey(self, key):
        return {self.kCGStatusWindowLevelKey: 25}[key]

    def CGDisplayBounds(self, _display_id):
        return SimpleNamespace(
            origin=SimpleNamespace(x=0, y=0),
            size=SimpleNamespace(width=1920, height=1080),
        )


class FakeX11Window:
    def __init__(self, handle, properties=None, *, geometry=None, map_state=2):
        self.id = handle
        self.properties = properties or {}
        self.geometry = geometry or SimpleNamespace(width=1600, height=900)
        self.map_state = map_state
        self.translations = []

    def get_full_property(self, atom, _property_type):
        value = self.properties.get(atom)
        return None if value is None else SimpleNamespace(value=value)

    def get_wm_name(self):
        return self.properties.get("WM_NAME")

    def get_attributes(self):
        return SimpleNamespace(map_state=self.map_state)

    def get_geometry(self):
        return self.geometry

    def translate_coords(self, source, x, y):
        self.translations.append((source.id, x, y))
        return SimpleNamespace(
            x=120 if self.id == 1 else -120, y=80 if self.id == 1 else -80
        )

    def query_tree(self):
        return SimpleNamespace(children=[])


class FakeX11Display:
    def __init__(self, windows, client_ids):
        self.windows = {window.id: window for window in windows}
        self.root = FakeX11Window(
            1,
            {"_NET_CLIENT_LIST_STACKING": client_ids},
        )

    def screen(self):
        return SimpleNamespace(root=self.root)

    def intern_atom(self, name):
        return name

    def create_resource_object(self, resource_type, handle):
        if resource_type != "window" or handle not in self.windows:
            raise KeyError(handle)
        return self.windows[handle]


class WindowCaptureTargetTest(unittest.TestCase):
    def test_geometry_follows_window_movement_and_resize_for_keyboard_dispatch(self):
        window = WindowInfo(100, "Reverse: 1999", 42)
        backend = Mock()
        backend.list_windows.return_value = [window]
        backend.get_window.return_value = window
        layouts = [
            WindowGeometry(100, 200, 1600, 900),
            WindowGeometry(300, 100, 1920, 1080),
        ]
        backend.get_client_geometry.side_effect = layouts
        target = WindowCaptureTarget("Reverse: 1999", backend)
        self.assertEqual(target.get_geometry(), layouts[0])
        self.assertEqual(target.get_geometry(), layouts[1])

    def test_destroyed_window_cannot_silently_bind_restarted_process(self):
        old_window = WindowInfo(100, "Reverse: 1999", 42)
        new_window = WindowInfo(200, "Reverse: 1999", 84)
        backend = Mock()
        backend.list_windows.side_effect = [[old_window], [new_window]]
        backend.get_window.return_value = None
        backend.get_client_geometry.return_value = WindowGeometry(0, 0, 1920, 1080)
        target = WindowCaptureTarget("Reverse: 1999", backend)
        self.assertEqual(target.get_geometry().width, 1920)
        with self.assertRaisesRegex(WindowNotFoundError, "unavailable"):
            target.get_geometry()
        backend.get_client_geometry.assert_called_once_with(100)

    def test_minimized_window_reports_recoverable_error(self):
        backend = Mock()
        backend.list_windows.return_value = [
            WindowInfo(100, "Reverse: 1999", 42, minimized=True)
        ]
        target = WindowCaptureTarget("Reverse: 1999", backend)

        with self.assertRaisesRegex(WindowMinimizedError, "is minimized"):
            target.get_geometry()

        backend.get_client_geometry.assert_not_called()

    def test_missing_window_reports_selected_title(self):
        backend = Mock()
        backend.list_windows.return_value = []
        target = WindowCaptureTarget("Reverse: 1999", backend)

        with self.assertRaisesRegex(WindowNotFoundError, "Reverse: 1999"):
            target.get_geometry()

    def test_empty_selection_requests_configuration(self):
        target = WindowCaptureTarget("", Mock())

        with self.assertRaisesRegex(WindowNotFoundError, "Select a game window"):
            target.get_geometry()

    def test_duplicate_windows_report_ambiguity_before_reading_geometry(self):
        for retry in (False, True):
            with self.subTest(retry=retry):
                backend = Mock()
                backend.list_windows.return_value = [
                    WindowInfo(100, "Game", 42),
                    WindowInfo(200, "Game", 84),
                ]
                target = WindowCaptureTarget("Game", backend)
                with self.assertRaisesRegex(
                    WindowAmbiguousError, "Multiple game windows"
                ):
                    if retry:
                        target.retry_geometry()
                    else:
                        target.get_geometry()
                backend.get_client_geometry.assert_not_called()

    def test_absent_saved_title_is_enumerated_only_once_at_explicit_retry(self):
        backend = Mock()
        backend.list_windows.return_value = []
        target = WindowCaptureTarget("Game", backend)

        with self.assertRaisesRegex(WindowNotFoundError, "unavailable"):
            target.retry_geometry()
        backend.list_windows.assert_called_once_with()

    def test_explicit_retry_rebinds_stale_title_only_target_and_pins_new_window(self):
        original = WindowInfo(100, "Game - Story", 42)
        reopened = WindowInfo(200, "Game - Story", 84)
        backend = Mock()
        backend.list_windows.return_value = [original]
        backend.get_window.return_value = original
        target = WindowCaptureTarget("Game", backend)
        target.get_geometry()
        backend.get_window.side_effect = lambda handle: (
            reopened if handle == reopened.handle else None
        )
        backend.list_windows.return_value = [
            reopened,
            WindowInfo(300, "Game clone", 85),
        ]

        target.retry_geometry()

        self.assertEqual(target.selected_window, reopened)
        backend.get_client_geometry.assert_called_with(reopened.handle)
        backend.get_window.side_effect = None
        backend.get_window.return_value = None
        with self.assertRaises(WindowNotFoundError):
            target.get_geometry()

    def test_reports_whether_selected_window_is_foreground(self):
        window = WindowInfo(100, "Reverse: 1999", 42)
        backend = Mock()
        backend.list_windows.return_value = [window]
        backend.get_window.return_value = window
        backend.get_foreground_handle.side_effect = [100, 200]
        target = WindowCaptureTarget("Reverse: 1999", backend)

        self.assertTrue(target.is_focused())
        self.assertFalse(target.is_focused())

    def test_input_focus_snapshot_reports_ids_without_changing_selection(self):
        selected = WindowInfo(100, "Reverse: 1999 PRIVATE title", 42)
        other = WindowInfo(200, "PRIVATE other title", 84)
        backend = Mock()
        backend.list_windows.return_value = [selected]
        backend.get_window.side_effect = lambda handle: {100: selected, 200: other}.get(
            handle
        )
        backend.get_foreground_handle.return_value = 200
        target = WindowCaptureTarget("Reverse: 1999", backend)

        self.assertEqual(
            target.input_focus_snapshot(),
            {
                "selected_window_id": 100,
                "selected_pid": 42,
                "foreground_window_id": 200,
                "foreground_pid": 84,
                "focused": False,
            },
        )
        self.assertIsNone(target._handle)
        self.assertIsNone(target.last_window)
        target.get_geometry()
        backend.get_foreground_handle.return_value = 100
        self.assertTrue(target.input_focus_snapshot()["focused"])
        self.assertEqual(target._handle, 100)
        self.assertIs(target.last_window, selected)

    def test_input_focus_snapshot_omits_unknown_foreground_and_propagates_failure(self):
        backend = Mock()
        backend.list_windows.return_value = [WindowInfo(100, "Game", 42)]
        backend.get_foreground_handle.return_value = 0
        target = WindowCaptureTarget("Game", backend)
        self.assertEqual(
            target.input_focus_snapshot(),
            {
                "selected_window_id": 100,
                "selected_pid": 42,
                "focused": False,
            },
        )
        backend.get_foreground_handle.side_effect = OSError("PRIVATE failure")
        with self.assertRaises(OSError):
            target.input_focus_snapshot()
        self.assertIsNone(target.last_window)

    def test_input_focus_snapshot_does_not_retarget_another_process(self):
        selected = WindowInfo(100, "Game", 42)
        backend = Mock()
        backend.list_windows.return_value = [selected]
        backend.get_window.return_value = selected
        target = WindowCaptureTarget("Game", backend)
        target.get_geometry()
        backend.get_window.return_value = None
        backend.list_windows.return_value = [WindowInfo(200, "Game", 84)]

        with self.assertRaises(WindowNotFoundError):
            target.input_focus_snapshot()
        self.assertEqual(target._handle, 100)
        self.assertIs(target.last_window, selected)


class WindowCaptureIdentityTest(unittest.TestCase):
    def setUp(self):
        self.window = WindowInfo(100, "Game", 42)
        self.backend = Mock()
        self.backend.list_windows.return_value = [self.window]
        self.backend.get_window.return_value = self.window
        self.target = WindowCaptureTarget("Game", self.backend)
        self.addCleanup(self.target.close)
        self.worker = Mock(clock_offset=0.0, clock_uncertainty=0.0)
        factory = patch(
            "vntts.window_capture.NativeCaptureSession", return_value=self.worker
        )
        self.create = factory.start()
        self.addCleanup(factory.stop)
        process = patch("vntts.window_capture.psutil.Process")
        self.process = process.start()
        self.addCleanup(process.stop)
        fingerprint = patch(
            "vntts.window_capture.process_fingerprint",
            return_value={"scheme": "test", "token": "original-process"},
        )
        self.fingerprint = fingerprint.start()
        self.addCleanup(fingerprint.stop)

    def test_explicit_selection_pins_native_capture_and_focus_before_first_frame(self):
        self.target.bind_window(self.window)
        self.backend.get_foreground_handle.return_value = self.window.handle
        self.target.capture_native()
        self.assertEqual(
            self.create.call_args.args[0],
            {
                "kind": "window",
                "window_id": self.window.handle,
                "pid": self.window.process_id,
            },
        )
        self.assertTrue(self.target.is_focused())
        self.assertEqual(
            self.target.input_focus_snapshot()["selected_window_id"], self.window.handle
        )
        self.backend.list_windows.assert_not_called()

    def test_explicit_selection_does_not_fall_back_to_reused_title_or_substring(self):
        self.target.bind_window(self.window)
        self.backend.list_windows.return_value = [WindowInfo(200, "Game", 84)]
        for replacement in (
            None,
            WindowInfo(100, "Game", 84),
            WindowInfo(100, "Game clone", 42),
            WindowInfo(200, "Game", 42),
        ):
            with self.subTest(replacement=replacement):
                self.backend.get_window.return_value = replacement
                for action in (
                    self.target.capture_native,
                    self.target.get_geometry,
                    self.target.is_focused,
                    self.target.input_focus_snapshot,
                ):
                    with self.assertRaisesRegex(
                        WindowNotFoundError, "changed or closed"
                    ):
                        action()
        self.backend.list_windows.assert_not_called()
        self.create.assert_not_called()

    def test_explicit_retry_rebinds_reopened_window_and_resets_native_identity(self):
        self.target.bind_window(self.window)
        self.target.capture_native()
        reopened = WindowInfo(200, "Game", 84)
        self.backend.get_window.side_effect = lambda handle: (
            reopened if handle == reopened.handle else None
        )
        self.backend.list_windows.return_value = [reopened]
        self.fingerprint.return_value = {"scheme": "test", "token": "new-process"}

        self.target.retry_geometry()
        self.worker.close.assert_called_once_with()
        self.target.capture_native()

        self.assertEqual(self.target.selected_window, reopened)
        self.assertEqual(
            self.create.call_args.args[0],
            {
                "kind": "window",
                "window_id": reopened.handle,
                "pid": reopened.process_id,
            },
        )

    def test_explicit_retry_keeps_valid_selection_despite_duplicate_titles(self):
        self.target.bind_window(self.window)
        self.target.retry_geometry()
        self.assertEqual(self.target.selected_window, self.window)
        self.backend.list_windows.assert_not_called()

    def test_binding_another_same_title_window_releases_the_old_native_session(self):
        self.target.bind_window(self.window)
        self.target.capture_native()
        other = WindowInfo(200, self.window.title, 84)
        self.backend.get_window.return_value = other
        self.fingerprint.return_value = {"scheme": "test", "token": "other-process"}

        self.target.bind_window(other)
        self.worker.close.assert_called_once_with()
        self.target.capture_native()
        self.assertEqual(
            self.create.call_args.args[0],
            {"kind": "window", "window_id": other.handle, "pid": other.process_id},
        )

    def test_rebind_requires_one_exact_title_and_a_visible_client_area(self):
        self.target.bind_window(self.window)
        self.backend.get_window.return_value = None
        for windows, error in (
            ([], WindowNotFoundError),
            ([WindowInfo(200, "Game clone", 84)], WindowNotFoundError),
            (
                [WindowInfo(200, "Game", 84), WindowInfo(300, "Game", 85)],
                WindowAmbiguousError,
            ),
            ([WindowInfo(200, "Game", 84, minimized=True)], WindowMinimizedError),
        ):
            with self.subTest(windows=windows):
                self.backend.list_windows.return_value = windows
                with self.assertRaises(error):
                    self.target.retry_geometry()
                self.assertEqual(self.target.selected_window, self.window)
        self.backend.get_client_geometry.assert_not_called()
        self.create.assert_not_called()

    def test_failed_replacement_geometry_preserves_selected_owner_and_capture(self):
        self.target.bind_window(self.window)
        self.target.capture_native()
        self.backend.get_window.return_value = None
        self.backend.list_windows.return_value = [WindowInfo(200, "Game", 84)]
        self.backend.get_client_geometry.side_effect = WindowNotFoundError(
            "Replacement closed"
        )

        with self.assertRaisesRegex(WindowNotFoundError, "Replacement closed"):
            self.target.retry_geometry()

        self.assertEqual(self.target.selected_window, self.window)
        self.assertIs(self.target._source, self.worker)
        self.worker.close.assert_not_called()

    def test_wall_clock_adjustment_keeps_selected_process_across_source_reopen(self):
        self.process.return_value.create_time.return_value = 1000.0
        self.target.capture_native()
        self.process.return_value.create_time.return_value = 999.0
        self.target.capture_native()
        self.create.assert_called_once()
        self.target.close()
        self.target.capture_native()
        self.assertEqual(self.create.call_count, 2)
        self.assertEqual(self.fingerprint.call_count, 3)

    def test_pid_reuse_is_rejected_after_source_close_even_for_same_wall_clock_start(
        self,
    ):
        self.process.return_value.create_time.return_value = 1000.0
        self.target.capture_native()
        self.target.close()
        self.fingerprint.return_value = {"scheme": "test", "token": "new-process"}
        with self.assertRaisesRegex(WindowNotFoundError, "process changed"):
            self.target.capture_native()
        self.create.assert_called_once()

    def test_explicit_retry_reopens_capture_when_the_os_reuses_the_same_ids(self):
        self.target.bind_window(self.window)
        self.target.capture_native()
        self.fingerprint.return_value = {"scheme": "test", "token": "new-process"}
        self.target.retry_geometry()
        self.worker.close.assert_called_once()
        self.target.capture_native()
        self.assertEqual(self.create.call_count, 2)

    def test_unavailable_process_discards_source_and_keeps_selected_owner(self):
        for error in (psutil.NoSuchProcess(42), psutil.AccessDenied(42)):
            with self.subTest(error=type(error).__name__):
                self.target.capture_native()
                self.fingerprint.side_effect = error
                with self.assertRaisesRegex(
                    WindowNotFoundError, "unavailable"
                ) as caught:
                    self.target.capture_native()
                self.assertIs(caught.exception.__cause__, error)
                self.assertIsNone(self.target._source)
                self.fingerprint.side_effect = None
                self.target.capture_native()

    def test_minimized_window_does_not_probe_process_or_open_source(self):
        self.backend.list_windows.return_value = [
            WindowInfo(100, "Game", 42, minimized=True)
        ]
        with self.assertRaises(WindowMinimizedError):
            self.target.capture_native()
        self.process.assert_not_called()
        self.fingerprint.assert_not_called()
        self.create.assert_not_called()


class MacOSWindowBackendTest(unittest.TestCase):
    def window(self, number, owner, *, name="", onscreen=True, layer=0):
        return {
            "number": number,
            "owner": owner,
            "name": name,
            "pid": os.getpid() + number,
            "layer": layer,
            "onscreen": onscreen,
            "bounds": {"X": 120, "Y": 80, "Width": 1600, "Height": 900},
        }

    def test_lists_named_application_windows_and_ignores_overlays(self):
        quartz = FakeQuartz(
            [
                self.window(10, "Reverse: 1999", name="Game"),
                self.window(11, "Dock", layer=20),
                self.window(12, "Desktop", onscreen=False),
            ]
        )

        windows = MacOSWindowBackend(quartz).list_windows()

        self.assertEqual(
            windows,
            [WindowInfo(10, "Reverse: 1999 - Game", os.getpid() + 10)],
        )

    def test_lists_named_status_level_fullscreen_window_and_excludes_panels(self):
        fullscreen = self.window(10, "Game", name="Game", layer=25)
        fullscreen["bounds"] = {"X": 0, "Y": 0, "Width": 1920, "Height": 1080}
        panel = self.window(20, "Game", name="Panel", layer=25)
        unnamed_overlay = self.window(30, "Game", layer=25)
        unnamed_overlay["bounds"] = fullscreen["bounds"]
        menu = self.window(40, "Game", name="Menu", layer=101)
        menu["bounds"] = fullscreen["bounds"]
        backend = MacOSWindowBackend(
            FakeQuartz([panel, unnamed_overlay, menu, fullscreen])
        )

        selected = WindowInfo(10, "Game", fullscreen["pid"])
        self.assertEqual(backend.list_windows(), [selected])
        self.assertEqual(backend.get_window(10), selected)
        self.assertEqual(backend.get_foreground_handle(), 10)
        for overlay in (20, 30, 40):
            self.assertIsNone(backend.get_window(overlay))

        fullscreen["onscreen"] = False
        fullscreen["bounds"] = {"X": 0, "Y": -120, "Width": 2000, "Height": 1200}
        self.assertEqual(
            backend.get_window(10),
            WindowInfo(10, "Game", fullscreen["pid"], minimized=True),
        )

    def test_transparent_window_is_excluded_from_listing_lookup_and_focus(self):
        helper = self.window(10, "Game")
        helper["alpha"] = 0.0
        visible = self.window(20, "Game")
        visible["alpha"] = 1.0
        duplicate = self.window(30, "Game")
        helper["pid"] = duplicate["pid"] = visible["pid"]
        backend = MacOSWindowBackend(FakeQuartz([helper, visible, duplicate]))

        self.assertEqual([window.handle for window in backend.list_windows()], [20, 30])
        self.assertIsNone(backend.get_window(10))
        self.assertEqual(backend.get_foreground_handle(), 20)

    def test_returns_quartz_window_geometry(self):
        quartz = FakeQuartz([self.window(10, "Reverse: 1999")])
        backend = MacOSWindowBackend(quartz)

        self.assertEqual(
            backend.get_client_geometry(10),
            WindowGeometry(120, 80, 1600, 900),
        )

    def test_exact_lookup_survives_fullscreen_space_changes_and_rejects_missing_target(
        self,
    ):
        other = self.window(20, "Game")
        selected = self.window(10, "Game")
        selected["bounds"] = {"X": 0, "Y": 0, "Width": 1728, "Height": 1080}
        quartz = FakeQuartz([other, selected])
        quartz.CGWindowListCopyWindowInfo = Mock(
            side_effect=lambda option, window_id: (
                quartz.windows
                if option == quartz.kCGWindowListOptionAll
                and window_id == quartz.kCGNullWindowID
                else []
            )
        )
        backend = MacOSWindowBackend(quartz)

        self.assertEqual(
            backend.get_window(10), WindowInfo(10, "Game", selected["pid"])
        )
        self.assertEqual(
            backend.get_client_geometry(10), WindowGeometry(0, 0, 1728, 1080)
        )
        quartz.windows = [other]
        self.assertIsNone(backend.get_window(10))
        with self.assertRaises(WindowNotFoundError):
            backend.get_client_geometry(10)

    def test_accepts_fullscreen_window_coordinates_outside_primary_display(self):
        window = self.window(10, "Reverse: 1999")
        window["bounds"] = {
            "X": 1919,
            "Y": 1079,
            "Width": 1600,
            "Height": 900,
        }
        backend = MacOSWindowBackend(FakeQuartz([window]))

        self.assertEqual(
            backend.get_client_geometry(10),
            WindowGeometry(1919, 1079, 1600, 900),
        )

    def test_frontmost_quartz_window_is_used_for_focus(self):
        quartz = FakeQuartz(
            [
                self.window(20, "Front game"),
                self.window(10, "Background game"),
            ]
        )

        self.assertEqual(MacOSWindowBackend(quartz).get_foreground_handle(), 20)

    def test_frontmost_application_pid_is_the_keyboard_focus_authority(self):
        application = SimpleNamespace(processIdentifier=lambda: 84)
        workspace = SimpleNamespace(frontmostApplication=lambda: application)
        backend = MacOSWindowBackend(
            FakeQuartz(
                [
                    self.window(20, "Fullscreen game"),
                    self.window(10, "Actually focused app"),
                ]
            ),
            workspace=workspace,
        )

        self.assertEqual(backend.get_foreground_process_id(), 84)

    def test_target_compares_macos_active_process_not_quartz_z_order(self):
        game = self.window(20, "Reverse: 1999")
        game["pid"] = 84
        application = SimpleNamespace(processIdentifier=lambda: 91)
        workspace = SimpleNamespace(frontmostApplication=lambda: application)
        target = WindowCaptureTarget(
            "Reverse: 1999",
            MacOSWindowBackend(FakeQuartz([game]), workspace=workspace),
        )

        self.assertFalse(target.is_focused())

        application.processIdentifier = lambda: 84
        self.assertTrue(target.is_focused())

    def test_input_focus_snapshot_uses_macos_frontmost_pid_not_z_order(self):
        game = self.window(20, "Game")
        game["pid"] = 84
        application = SimpleNamespace(processIdentifier=lambda: 91)
        target = WindowCaptureTarget(
            "Game",
            MacOSWindowBackend(
                FakeQuartz([game]),
                workspace=SimpleNamespace(frontmostApplication=lambda: application),
            ),
        )
        self.assertEqual(
            target.input_focus_snapshot(),
            {
                "selected_window_id": 20,
                "selected_pid": 84,
                "foreground_pid": 91,
                "focused": False,
            },
        )
        application.processIdentifier = lambda: 84
        self.assertTrue(target.input_focus_snapshot()["focused"])
        application.processIdentifier = lambda: 0
        self.assertEqual(
            target.input_focus_snapshot(),
            {
                "selected_window_id": 20,
                "selected_pid": 84,
                "focused": False,
            },
        )

    def test_calibration_switches_workspace_then_focuses_exact_window(self):
        selected = self.window(10, "Game", onscreen=False)
        other = self.window(20, "Game")
        other["pid"] = selected["pid"]
        backend = MacOSWindowBackend(FakeQuartz([selected, other]))
        window = backend.get_window(10)
        listing = json.dumps(
            [
                {"window-id": 20, "app-pid": selected["pid"], "workspace": "other"},
                {"window-id": 10, "app-pid": selected["pid"], "workspace": "game"},
            ]
        )
        with (
            patch.object(backend, "_aerospace_executable", return_value="aerospace"),
            patch.object(
                backend, "_run_aerospace", side_effect=[listing, "", ""]
            ) as run,
            patch.object(backend, "_window_is_on_display", return_value=True),
            patch.object(backend, "_activate_application") as activate,
        ):
            backend.reveal_for_calibration(window)
        self.assertEqual(
            run.call_args_list[1].args, ("aerospace", "workspace", "--", "game")
        )
        self.assertEqual(
            run.call_args_list[2].args, ("aerospace", "focus", "--window-id", "10")
        )
        activate.assert_not_called()

    def test_reading_handoff_reveals_exact_window_from_vntts(self):
        selected = self.window(10, "Game", onscreen=False)
        other = self.window(20, "Game")
        other["pid"] = selected["pid"]
        backend = MacOSWindowBackend(FakeQuartz([selected, other]))
        target = WindowCaptureTarget("Game", backend)
        target.bind_window(backend.get_window(10))
        listing = json.dumps(
            [{"window-id": 10, "app-pid": selected["pid"], "workspace": "game"}]
        )
        with (
            patch.object(target, "_check_process_identity"),
            patch.object(
                backend,
                "get_foreground_process_id",
                side_effect=[999, 999, selected["pid"]],
            ),
            patch("vntts.window_capture.os.getpid", return_value=999),
            patch.object(backend, "_aerospace_executable", return_value="aerospace"),
            patch.object(
                backend, "_run_aerospace", side_effect=[listing, "", ""]
            ) as run,
            patch.object(backend, "_activate_application") as activate,
        ):
            self.assertTrue(target.reveal_for_reading())
        self.assertEqual(
            [call.args[1:] for call in run.call_args_list[1:]],
            [("workspace", "--", "game"), ("focus", "--window-id", "10")],
        )
        activate.assert_not_called()

    def test_stop_during_window_lookup_cancels_handoff_before_switching(self):
        selected = self.window(10, "Game")
        backend = MacOSWindowBackend(FakeQuartz([selected]))
        target = WindowCaptureTarget("Game", backend)
        target.bind_window(backend.get_window(10))
        stopped = Event()

        def lookup(*_args):
            stopped.set()
            return "game"

        with (
            patch.object(target, "_check_process_identity"),
            patch.object(
                backend, "get_foreground_process_id", return_value=os.getpid()
            ),
            patch.object(backend, "_aerospace_executable", return_value="aerospace"),
            patch.object(backend, "_aerospace_workspace", side_effect=lookup),
            patch.object(backend, "_run_aerospace") as run,
            patch.object(backend, "_activate_application") as activate,
        ):
            self.assertFalse(target.reveal_for_reading(cancel=stopped.is_set))
        self.assertTrue(stopped.is_set())
        run.assert_not_called()
        activate.assert_not_called()

    def test_reading_handoff_never_steals_from_another_application(self):
        for foreground in ([0], [777], [999, 777], [999, 999, 777]):
            with self.subTest(foreground=foreground):
                selected = self.window(10, "Game")
                backend = MacOSWindowBackend(FakeQuartz([selected]))
                listing = json.dumps(
                    [{"window-id": 10, "app-pid": selected["pid"], "workspace": "game"}]
                )
                with (
                    patch("vntts.window_capture.os.getpid", return_value=999),
                    patch.object(
                        backend, "get_foreground_process_id", side_effect=foreground
                    ),
                    patch.object(
                        backend, "_aerospace_executable", return_value="aerospace"
                    ),
                    patch.object(
                        backend, "_run_aerospace", side_effect=[listing, ""]
                    ) as run,
                    patch.object(backend, "_activate_application") as activate,
                ):
                    self.assertFalse(
                        backend.reveal_for_reading(
                            backend.get_window(10), cancel=lambda: False
                        )
                    )
                self.assertNotIn("focus", [call.args[1] for call in run.call_args_list])
                if len(foreground) < 3:
                    self.assertNotIn(
                        "workspace", [call.args[1] for call in run.call_args_list]
                    )
                activate.assert_not_called()

    def test_reading_handoff_can_activate_the_only_window_without_aerospace(self):
        backend = MacOSWindowBackend(FakeQuartz([self.window(10, "Game")]))
        application = Mock()
        application.activateWithOptions_.return_value = True
        appkit = SimpleNamespace(
            NSApplicationActivateIgnoringOtherApps=2,
            NSRunningApplication=SimpleNamespace(
                runningApplicationWithProcessIdentifier_=lambda _pid: application,
            ),
        )
        with (
            patch.dict("sys.modules", {"AppKit": appkit}),
            patch("vntts.window_capture.os.getpid", return_value=999),
            patch.object(backend, "get_foreground_process_id", return_value=999),
            patch.object(backend, "_aerospace_executable", return_value=None),
        ):
            self.assertTrue(
                backend.reveal_for_reading(backend.get_window(10), cancel=lambda: False)
            )
        application.activateWithOptions_.assert_called_once_with(2)

    def test_reading_handoff_rechecks_focus_before_appkit_activation(self):
        backend = MacOSWindowBackend(FakeQuartz([self.window(10, "Game")]))
        application = Mock()
        appkit = SimpleNamespace(
            NSApplicationActivateIgnoringOtherApps=2,
            NSRunningApplication=SimpleNamespace(
                runningApplicationWithProcessIdentifier_=lambda _pid: application,
            ),
        )
        with (
            patch.dict("sys.modules", {"AppKit": appkit}),
            patch("vntts.window_capture.os.getpid", return_value=999),
            patch.object(
                backend, "get_foreground_process_id", side_effect=[999, 999, 777]
            ),
            patch.object(backend, "_aerospace_executable", return_value=None),
        ):
            self.assertFalse(
                backend.reveal_for_reading(backend.get_window(10), cancel=lambda: False)
            )
        application.activateWithOptions_.assert_not_called()

    def test_reading_handoff_does_not_activate_ambiguous_same_process(self):
        selected = self.window(10, "Game")
        other = self.window(20, "Other")
        other["pid"] = selected["pid"]
        backend = MacOSWindowBackend(FakeQuartz([selected, other]))
        with (
            patch("vntts.window_capture.os.getpid", return_value=999),
            patch.object(backend, "get_foreground_process_id", return_value=999),
            patch.object(backend, "_aerospace_executable", return_value=None),
        ):
            self.assertFalse(
                backend.reveal_for_reading(backend.get_window(10), cancel=lambda: False)
            )

    def test_reading_handoff_aborts_when_target_changes_during_workspace_switch(self):
        selected = self.window(10, "Game")
        quartz = FakeQuartz([selected])
        backend = MacOSWindowBackend(quartz)
        target = WindowCaptureTarget("Game", backend)
        target.bind_window(backend.get_window(10))
        listing = json.dumps(
            [{"window-id": 10, "app-pid": selected["pid"], "workspace": "game"}]
        )

        def run(_executable, command, *args):
            if command == "list-windows":
                return listing
            target.close()
            return ""

        with (
            patch.object(target, "_check_process_identity"),
            patch("vntts.window_capture.os.getpid", return_value=999),
            patch.object(backend, "get_foreground_process_id", return_value=999),
            patch.object(backend, "_aerospace_executable", return_value="aerospace"),
            patch.object(backend, "_run_aerospace", side_effect=run) as command,
        ):
            self.assertFalse(target.reveal_for_reading())
        self.assertEqual(
            [call.args[1] for call in command.call_args_list],
            ["list-windows", "workspace"],
        )

    def test_reading_handoff_refuses_replaced_window_identity(self):
        selected = self.window(10, "Game")
        quartz = FakeQuartz([selected])
        backend = MacOSWindowBackend(quartz)
        target = WindowCaptureTarget("Game", backend)
        target.bind_window(backend.get_window(10))
        selected["pid"] += 1
        with (
            patch.object(target, "_check_process_identity"),
            patch.object(backend, "_aerospace_executable") as aerospace,
            self.assertRaises(WindowNotFoundError),
        ):
            target.reveal_for_reading()
        aerospace.assert_not_called()

    def test_reading_handoff_requires_a_previously_resolved_exact_title(self):
        backend = MacOSWindowBackend(FakeQuartz([self.window(10, "Game Launcher")]))
        target = WindowCaptureTarget("Game", backend)
        with patch.object(backend, "reveal_for_reading") as reveal:
            self.assertFalse(target.reveal_for_reading())
            target.get_geometry()
            self.assertFalse(target.reveal_for_reading())
        reveal.assert_not_called()

    def test_calibration_prefers_parked_exact_title_over_visible_launcher(self):
        game = self.window(10, "Game", onscreen=False)
        launcher = self.window(20, "Game Launcher")
        backend = MacOSWindowBackend(FakeQuartz([launcher, game]))
        target = WindowCaptureTarget("Game", backend)
        with (
            patch.object(target, "_check_process_identity"),
            patch.object(
                MacOSWindowBackend, "reveal_for_calibration", autospec=True
            ) as reveal,
        ):
            target.prepare_calibration()
        self.assertEqual(reveal.call_args.args[1].handle, 10)
        self.assertEqual(target.selected_window.handle, 10)

    def test_calibration_ignores_hidden_untitled_helpers_of_real_game_window(self):
        for onscreen in (True, False):
            with self.subTest(onscreen=onscreen):
                game = self.window(
                    10, "Reverse: 1999", name="Reverse: 1999", onscreen=onscreen
                )
                helpers = [
                    self.window(handle, "Reverse: 1999", onscreen=False)
                    for handle in (11, 12)
                ]
                for helper, height in zip(helpers, (500, 37), strict=True):
                    helper["pid"] = game["pid"]
                    helper["bounds"].update(Width=500, Height=height)
                quartz = FakeQuartz([*helpers, game])
                backend = MacOSWindowBackend(quartz)
                self.assertEqual(
                    [window.handle for window in backend.list_calibration_windows()],
                    [10],
                )
                target = WindowCaptureTarget("Reverse: 1999", backend)
                with (
                    patch.object(target, "_check_process_identity"),
                    patch.object(
                        MacOSWindowBackend, "reveal_for_calibration", autospec=True
                    ) as reveal,
                ):
                    target.prepare_calibration()
                self.assertEqual(reveal.call_args.args[1].handle, 10)

                application = Mock()
                appkit = SimpleNamespace(
                    NSApplicationActivateIgnoringOtherApps=2,
                    NSRunningApplication=SimpleNamespace(
                        runningApplicationWithProcessIdentifier_=lambda _pid: (
                            application
                        ),
                    ),
                )
                with patch.dict("sys.modules", {"AppKit": appkit}):
                    self.assertTrue(
                        backend._activate_application(backend.get_window(10))
                    )
                application.activateWithOptions_.assert_called_once_with(2)

                duplicate = self.window(20, "Reverse: 1999", name="Reverse: 1999")
                duplicate["pid"] = game["pid"]
                quartz.windows.append(duplicate)
                self.assertFalse(backend._activate_application(backend.get_window(10)))

    def test_unbound_partial_title_remains_capturable_without_activation(self):
        launcher = self.window(20, "Game Launcher")
        backend = MacOSWindowBackend(FakeQuartz([launcher]))
        target = WindowCaptureTarget("Game", backend)
        with patch.object(MacOSWindowBackend, "reveal_for_calibration") as reveal:
            target.prepare_calibration()
            self.assertEqual(target.get_geometry(), WindowGeometry(120, 80, 1600, 900))
            target.prepare_calibration()
        reveal.assert_not_called()
        self.assertIsNone(target.selected_window)

    def test_calibration_does_not_focus_same_process_wrong_window(self):
        selected = self.window(10, "Game")
        other = self.window(20, "Game")
        other["pid"] = selected["pid"]
        backend = MacOSWindowBackend(FakeQuartz([selected, other]))
        listing = json.dumps(
            [{"window-id": 20, "app-pid": selected["pid"], "workspace": "other"}]
        )
        with (
            patch.object(backend, "_aerospace_executable", return_value="aerospace"),
            patch.object(backend, "_run_aerospace", return_value=listing) as run,
        ):
            backend.reveal_for_calibration(backend.get_window(10))
        self.assertEqual(run.call_count, 1)

    def test_calibration_does_not_settle_for_parked_window_with_visible_sliver(self):
        selected = self.window(10, "Game")
        selected["bounds"]["X"] = 1919
        quartz = FakeQuartz([selected])
        backend = MacOSWindowBackend(quartz)

        self.assertFalse(backend._window_is_on_display(backend.get_window(10)))

    def test_calibration_requires_full_coverage_by_the_display_union(self):
        cases = (
            ((-50, 0, 100, 100), ((0, 0, 100, 100),), False),
            ((0, 0, 200, 100), ((0, 0, 150, 100),), False),
            ((0, 0, 200, 100), ((0, 0, 150, 100),) * 2, False),
            ((0, 0, 200, 100), ((0, 0, 90, 100), (110, 0, 90, 100)), False),
            (
                (-100, -100, 200, 100),
                ((-100, -100, 100, 100), (0, -100, 100, 100)),
                True,
            ),
            ((0, 0, 200, 100), ((0, 0, 150, 100), (100, 0, 100, 100)), True),
            ((0, 0, 100, 200), ((0, 0, 100, 100), (0, 100, 100, 100)), True),
        )
        for geometry, displays, expected in cases:
            with self.subTest(geometry=geometry, displays=displays):
                selected = self.window(10, "Game")
                selected["bounds"] = dict(
                    zip(("X", "Y", "Width", "Height"), geometry, strict=True)
                )
                quartz = FakeQuartz([selected])
                quartz.CGGetActiveDisplayList = lambda *_: (
                    0,
                    tuple(range(len(displays))),
                    len(displays),
                )
                quartz.CGDisplayBounds = lambda index: SimpleNamespace(
                    origin=SimpleNamespace(x=displays[index][0], y=displays[index][1]),
                    size=SimpleNamespace(
                        width=displays[index][2], height=displays[index][3]
                    ),
                )
                backend = MacOSWindowBackend(quartz)
                self.assertEqual(
                    backend._window_is_on_display(backend.get_window(10)), expected
                )

    def test_calibration_rejects_unavailable_display_enumeration(self):
        for result in ((1, (), 0), (0, (), 0)):
            with self.subTest(result=result):
                quartz = FakeQuartz([self.window(10, "Game")])
                quartz.CGGetActiveDisplayList = lambda *_: result
                backend = MacOSWindowBackend(quartz)
                self.assertFalse(backend._window_is_on_display(backend.get_window(10)))

    def test_calibration_geometry_rejects_partial_window_without_changing_normal_capture(
        self,
    ):
        selected = self.window(10, "Game")
        selected["bounds"]["X"] = -100
        backend = MacOSWindowBackend(FakeQuartz([selected]))
        target = WindowCaptureTarget("Game", backend)
        target.bind_window(backend.get_window(10))
        with patch.object(target, "_check_process_identity"):
            with self.assertRaisesRegex(WindowCaptureError, "entire game window"):
                target.calibration_geometry()
        self.assertEqual(target.get_geometry().left, -100)

    def test_calibration_cancellation_after_workspace_skips_focus(self):
        from vntts.native_capture import CaptureError

        selected = self.window(10, "Game")
        backend = MacOSWindowBackend(FakeQuartz([selected]))
        cancelled = Event()
        listing = json.dumps(
            [{"window-id": 10, "app-pid": selected["pid"], "workspace": "game"}]
        )

        def run(_executable, command, *args):
            if command == "list-windows":
                return listing
            cancelled.set()
            return ""

        with (
            patch.object(backend, "_aerospace_executable", return_value="aerospace"),
            patch.object(backend, "_run_aerospace", side_effect=run) as command,
            self.assertRaises(CaptureError),
        ):
            backend.reveal_for_calibration(backend.get_window(10), cancel=cancelled)
        self.assertEqual(
            [call.args[1] for call in command.call_args_list],
            ["list-windows", "workspace"],
        )

    def test_reports_window_that_disappeared(self):
        backend = MacOSWindowBackend(FakeQuartz([]))

        with self.assertRaisesRegex(WindowNotFoundError, "no longer available"):
            backend.get_client_geometry(10)

    def test_platform_factory_selects_macos_backend(self):
        backend = Mock()
        with patch(
            "vntts.window_capture.MacOSWindowBackend",
            return_value=backend,
        ) as backend_factory:
            selected = create_window_backend(platform="darwin")

        self.assertIs(selected, backend)
        backend_factory.assert_called_once_with()


class LinuxWindowBackendTest(unittest.TestCase):
    def test_x11_lists_windows_and_returns_root_relative_geometry(self):
        process_id = os.getpid() + 100
        game = FakeX11Window(
            100,
            {
                "_NET_WM_NAME": b"Reverse: 1999",
                "_NET_WM_PID": [process_id],
            },
        )
        display = FakeX11Display([game], [100])
        backend = LinuxX11WindowBackend(display=display)

        self.assertEqual(
            backend.list_windows(),
            [WindowInfo(100, "Reverse: 1999", process_id)],
        )
        self.assertEqual(
            backend.get_client_geometry(100),
            WindowGeometry(120, 80, 1600, 900),
        )
        self.assertEqual(display.root.translations, [(game.id, 0, 0)])
        self.assertEqual(game.translations, [])

    def test_x11_empty_pid_property_defaults_to_zero(self):
        game = FakeX11Window(
            100,
            {
                "_NET_WM_NAME": b"Reverse: 1999",
                "_NET_WM_PID": [],
            },
        )

        self.assertEqual(
            LinuxX11WindowBackend(display=FakeX11Display([game], [100])).list_windows(),
            [WindowInfo(100, "Reverse: 1999", 0)],
        )

    def test_x11_reports_hidden_window_as_minimized(self):
        game = FakeX11Window(
            100,
            {
                "_NET_WM_NAME": b"Reverse: 1999",
                "_NET_WM_PID": [os.getpid() + 100],
                "_NET_WM_STATE": ["_NET_WM_STATE_HIDDEN"],
            },
        )
        backend = LinuxX11WindowBackend(display=FakeX11Display([game], [100]))

        self.assertTrue(backend.get_window(100).minimized)

    def test_x11_reads_active_window_for_focus(self):
        display = FakeX11Display([], [])
        display.root.properties["_NET_ACTIVE_WINDOW"] = [100]

        self.assertEqual(
            LinuxX11WindowBackend(display=display).get_foreground_handle(),
            100,
        )

    def test_factory_selects_x11_for_linux_x11_session(self):
        backend = Mock()
        environment = {"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}
        with patch(
            "vntts.window_capture.LinuxX11WindowBackend",
            return_value=backend,
        ) as backend_factory:
            selected = create_window_backend(
                platform="linux",
                environment=environment,
            )

        self.assertIs(selected, backend)
        backend_factory.assert_called_once_with(environment=environment)

    def test_native_wayland_is_explicitly_refused(self):
        environment = {
            "XDG_SESSION_TYPE": "wayland",
            "WAYLAND_DISPLAY": "wayland-0",
            "DISPLAY": ":0",
        }

        self.assertTrue(
            is_native_wayland_session(
                platform="linux",
                environment=environment,
            )
        )
        self.assertIsInstance(
            create_window_backend(
                platform="linux",
                environment=environment,
            ),
            WaylandWindowBackend,
        )
        with self.assertRaisesRegex(
            WindowCaptureUnavailableError,
            "native Wayland",
        ):
            ensure_screen_capture_supported(
                platform="linux",
                environment=environment,
            )

    def test_xwayland_variable_does_not_override_explicit_x11_session(self):
        self.assertFalse(
            is_native_wayland_session(
                platform="linux",
                environment={
                    "XDG_SESSION_TYPE": "x11",
                    "WAYLAND_DISPLAY": "wayland-0",
                    "DISPLAY": ":0",
                },
            )
        )


if __name__ == "__main__":
    unittest.main()

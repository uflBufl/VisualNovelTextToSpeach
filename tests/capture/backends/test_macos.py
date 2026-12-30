import json
import os
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts.capture.backends.macos import MacOSWindowBackend
from vntts.capture.targets import WindowCaptureTarget, create_window_backend
from vntts.capture.window import (
    WindowCaptureError,
    WindowGeometry,
    WindowInfo,
    WindowNotFoundError,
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

    def test_known_window_looks_up_only_its_id_and_refreshes_geometry(self):
        selected = self.window(10, "Game")
        quartz = FakeQuartz([self.window(20, "Game"), selected])
        lookup = quartz.CGWindowListCopyWindowInfo = Mock(
            wraps=quartz.CGWindowListCopyWindowInfo
        )
        backend = MacOSWindowBackend(quartz)
        self.assertEqual(
            backend.get_window(10), WindowInfo(10, "Game", selected["pid"])
        )
        selected["bounds"]["X"] = -400
        self.assertEqual(
            backend.get_client_geometry(10), WindowGeometry(-400, 80, 1600, 900)
        )
        self.assertEqual(
            [request.args for request in lookup.call_args_list],
            [(quartz.kCGWindowListOptionIncludingWindow, 10)] * 2,
        )

    def test_scoped_lookup_retries_exact_id_but_propagates_unavailable_list(self):
        selected = self.window(10, "Game")
        other = self.window(20, "Game")
        quartz = FakeQuartz([])
        quartz.CGWindowListCopyWindowInfo = Mock(
            side_effect=[None, [selected], [other], [selected], None, None]
        )
        backend = MacOSWindowBackend(quartz)
        self.assertEqual(
            backend.get_window(10), WindowInfo(10, "Game", selected["pid"])
        )
        self.assertEqual(
            backend.get_window(10), WindowInfo(10, "Game", selected["pid"])
        )
        with self.assertRaises(WindowCaptureError):
            backend.get_client_geometry(10)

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
            patch("vntts.capture.backends.macos.os.getpid", return_value=999),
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
                    patch("vntts.capture.backends.macos.os.getpid", return_value=999),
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
            patch("vntts.capture.backends.macos.os.getpid", return_value=999),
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
            patch("vntts.capture.backends.macos.os.getpid", return_value=999),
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
            patch("vntts.capture.backends.macos.os.getpid", return_value=999),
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
            patch("vntts.capture.backends.macos.os.getpid", return_value=999),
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

    def test_target_can_include_other_spaces_without_revealing_another_window(self):
        visible = self.window(10, "Game")
        parked = self.window(20, "Game", onscreen=False)
        backend = MacOSWindowBackend(FakeQuartz([visible, parked]))
        target = WindowCaptureTarget("Game", backend)
        self.assertEqual([w.handle for w in target.list_windows()], [10])
        self.assertEqual(
            [w.handle for w in target.list_windows(include_hidden=True)], [10, 20]
        )
        self.assertIsNone(target.selected_window)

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
                    [w.handle for w in backend.list_windows(include_hidden=True)],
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
        from vntts.capture.native import CaptureError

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
            "vntts.capture.targets.MacOSWindowBackend",
            return_value=backend,
        ) as backend_factory:
            selected = create_window_backend(platform="darwin")

        self.assertIs(selected, backend)
        backend_factory.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

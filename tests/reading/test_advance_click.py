import ctypes
import unittest
from ctypes import wintypes
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from vntts.capture.backends.macos import MacOSWindowBackend
from vntts.capture.backends.windows import Win32WindowBackend
from vntts.capture.provenance import CaptureProvenance
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import (
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
)
from vntts.reading.advance_click import ClickContinueResult, click_continue


class AdvanceClickTest(unittest.TestCase):
    def setUp(self):
        self.window = WindowInfo(51, "Game", 123)
        self.geometry = WindowGeometry(-1200, 100, 800, 600)
        self.provenance = CaptureProvenance(
            "capture",
            None,
            1.0,
            1.1,
            "Game",
            self.window.handle,
            self.window.title,
            self.window.process_id,
            self.geometry.as_monitor(),
            None,
            None,
            success=True,
            mechanism="macos_screencapturekit",
        )

    def _use_platform(self, platform):
        self.enterContext(
            patch("vntts.reading.advance_click.sys", SimpleNamespace(platform=platform))
        )

    def _target(self, backend):
        backend.get_window.return_value = self.window
        target = WindowCaptureTarget(self.window.title, backend)
        target.bind_window(self.window)
        self.enterContext(patch.object(target, "_check_process_identity"))
        return target

    def _use_macos(self):
        self._use_platform("darwin")
        self.ax = Mock(
            kAXErrorSuccess=0,
            kAXErrorAttributeUnsupported=-25205,
            kAXErrorNoValue=-25212,
            kAXWindowAttribute="AXWindow",
            kAXRoleAttribute="AXRole",
            kAXWindowRole="AXWindow",
            kAXSubroleAttribute="AXSubrole",
            kAXStandardWindowSubrole="AXStandardWindow",
            kAXMainAttribute="AXMain",
            kAXPositionAttribute="AXPosition",
            kAXSizeAttribute="AXSize",
            kAXValueCGPointType=1,
            kAXValueCGSizeType=2,
        )
        self.ax.AXIsProcessTrusted.return_value = True
        self.enterContext(patch.dict("sys.modules", {"ApplicationServices": self.ax}))
        backend = Mock(spec=MacOSWindowBackend)
        backend.get_foreground_process_id.return_value = self.window.process_id
        quartz = backend.quartz = Mock(
            kCGMouseButtonLeft=0,
            kCGHIDEventTap=0,
            kCGEventSourceStateCombinedSessionState=0,
            kCGNullWindowID=0,
            kCGWindowListOptionOnScreenOnly=1,
            kCGWindowBounds="bounds",
            kCGWindowNumber="number",
            kCGWindowOwnerPID="pid",
            kCGWindowLayer="layer",
            kCGDockWindowLevelKey="dock",
            kCGMainMenuWindowLevelKey="menu",
            kCGEventMouseMoved="move",
            kCGEventLeftMouseDown="down",
            kCGEventLeftMouseUp="up",
        )
        quartz.CGEventCreateMouseEvent.side_effect = lambda _, event, *_args: event
        quartz.CGGetDisplaysWithPoint.return_value = (0, (1,), 1)
        quartz.CGDisplayBounds.return_value = SimpleNamespace(
            origin=SimpleNamespace(x=-1280, y=0),
            size=SimpleNamespace(width=1280, height=800),
        )
        quartz.CGWindowLevelForKey.side_effect = {"dock": 20, "menu": 24}.__getitem__
        quartz.CGEventSourceButtonState.return_value = False
        quartz.CGWindowListCopyWindowInfo.return_value = [
            {
                "bounds": {"X": -1200, "Y": 100, "Width": 800, "Height": 600},
                "number": self.window.handle,
                "pid": self.window.process_id,
                "layer": 0,
            }
        ]
        return self._target(backend), quartz

    def _fullscreen_system_layer(self):
        return {
            "bounds": {"X": -1280, "Y": 0, "Width": 1280, "Height": 800},
            "pid": 999,
            "number": 66,
            "layer": 23,
        }

    def _prove_macos_accessibility_hit(self):
        self.ax.AXUIElementCreateSystemWide.return_value = "system"
        self.ax.AXUIElementCopyElementAtPosition.return_value = (0, "hit")
        owners = {"hit": self.window.process_id, "window": self.window.process_id}
        self.ax.AXUIElementGetPid.side_effect = lambda element, _: (0, owners[element])
        attributes = {
            ("hit", "AXWindow"): (0, "window"),
            ("window", "AXRole"): (0, "AXWindow"),
            ("window", "AXSubrole"): (0, "AXStandardWindow"),
            ("window", "AXMain"): (0, True),
            ("window", "AXPosition"): (
                0,
                SimpleNamespace(x=self.geometry.left, y=self.geometry.top),
            ),
            ("window", "AXSize"): (
                0,
                SimpleNamespace(width=self.geometry.width, height=self.geometry.height),
            ),
        }
        self.ax.AXUIElementCopyAttributeValue.side_effect = lambda element, name, _: (
            attributes.get(
                (element, name), (self.ax.kAXErrorAttributeUnsupported, None)
            )
        )
        self.ax.AXValueGetValue.side_effect = lambda value, _type, _: (True, value)
        return owners, attributes

    def _use_windows(self):
        self._use_platform("win32")
        backend = Mock(spec=Win32WindowBackend)
        backend.get_foreground_handle.return_value = self.window.handle
        backend.get_client_geometry.return_value = WindowGeometry(-1190, 130, 780, 560)
        backend.user32 = Mock()
        backend.user32.WindowFromPoint.return_value = self.window.handle
        backend.user32.PostMessageW.return_value = 1
        backend.user32.GetAsyncKeyState.return_value = 0
        backend.user32.GetSystemMetrics.return_value = 0

        def surface(_handle, _attribute, output, _size):
            result = ctypes.cast(output, ctypes.POINTER(wintypes.RECT)).contents
            result.left = -1200
            result.top = 100
            result.right = -400
            result.bottom = 700
            return 0

        dwm = Mock()
        dwm.DwmGetWindowAttribute.side_effect = surface
        self.enterContext(patch.object(ctypes, "WinDLL", create=True, return_value=dwm))
        self.provenance = replace(self.provenance, mechanism="windows_graphics_capture")
        return self._target(backend), backend.user32

    def test_refuses_unrelated_or_invalid_capture(self):
        target, quartz = self._use_macos()
        for changes, reason in (
            ({"success": False}, "click-capture-failed"),
            ({"scope": "display"}, "click-capture-scope-mismatch"),
            ({"mechanism": "native"}, "click-capture-mechanism-mismatch"),
            ({"coordinate_space": "screen"}, "click-capture-coordinate-space-mismatch"),
            ({"window_id": 52}, "click-capture-window-mismatch"),
            ({"owner_pid": 124}, "click-capture-window-mismatch"),
            ({"window_bounds": None}, "click-capture-bounds-missing"),
            ({"window_bounds": {}}, "click-capture-bounds-invalid"),
        ):
            with self.subTest(changes=changes):
                self.assertEqual(
                    click_continue(
                        target, replace(self.provenance, **changes), (0.5, 0.5)
                    ),
                    ClickContinueResult(False, reason),
                )
        for point in ((float("nan"), 0.5), (0.5, float("inf")), (1, 0.5), (0.5, -0.5)):
            with self.subTest(point=point):
                self.assertEqual(
                    click_continue(target, self.provenance, point),
                    ClickContinueResult(False, "click-point-invalid"),
                )

        quartz.CGEventPost.assert_not_called()

    def test_macos_maps_retina_content_to_logical_desktop_points(self):
        target, quartz = self._use_macos()

        self.assertEqual(
            click_continue(
                target, self.provenance, (0.5, 0.75), content_size=(1600, 1200)
            ),
            ClickContinueResult(True, "dispatched"),
        )

        self.assertEqual(
            quartz.CGEventCreateMouseEvent.call_args_list,
            [call(None, event, (-800, 550), 0) for event in ("move", "down", "up")],
        )
        self.assertEqual(
            quartz.CGEventPost.call_args_list,
            [call(0, "move"), call(0, "down"), call(0, "up")],
        )

    def test_refuses_when_the_backend_cannot_initialize(self):
        self._use_platform("darwin")
        target = WindowCaptureTarget(self.window.title)
        target.bind_window(self.window)
        with patch(
            "vntts.capture.targets.create_window_backend",
            side_effect=WindowCaptureUnavailableError("backend unavailable"),
        ):
            result = click_continue(target, self.provenance, (0.5, 0.75))

        self.assertEqual(
            result, ClickContinueResult(False, "click-backend-unavailable")
        )

    def test_macos_refuses_when_an_overlay_covers_the_text(self):
        target, quartz = self._use_macos()
        rows = quartz.CGWindowListCopyWindowInfo.return_value
        rows.insert(0, {**rows[0], "pid": 999, "number": 66})

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-occluded"),
        )

        quartz.CGEventPost.assert_not_called()

    def test_macos_verifies_the_hit_below_a_fullscreen_system_layer_twice(self):
        target, quartz = self._use_macos()
        quartz.CGWindowListCopyWindowInfo.return_value.insert(
            0, self._fullscreen_system_layer()
        )
        self._prove_macos_accessibility_hit()

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(True, "dispatched"),
        )
        self.assertEqual(
            self.ax.AXUIElementCopyElementAtPosition.call_args_list,
            [call("system", -800, 550, None)] * 2,
        )
        self.assertEqual(
            quartz.CGEventPost.call_args_list,
            [call(0, "move"), call(0, "down"), call(0, "up")],
        )

    def test_macos_checks_every_occluding_window_before_accessibility(self):
        target, quartz = self._use_macos()
        system_layer = self._fullscreen_system_layer()
        rows = quartz.CGWindowListCopyWindowInfo.return_value
        self._prove_macos_accessibility_hit()
        for blocker in (
            {**system_layer, "layer": 0, "number": 67},
            {
                **system_layer,
                "bounds": {**system_layer["bounds"], "Width": 1279},
                "number": 67,
            },
            {**system_layer, "pid": self.window.process_id, "number": 67},
        ):
            with self.subTest(blocker=blocker):
                quartz.CGWindowListCopyWindowInfo.return_value = [
                    system_layer,
                    blocker,
                    *rows,
                ]
                self.assertEqual(
                    click_continue(target, self.provenance, (0.5, 0.75)),
                    ClickContinueResult(False, "click-window-occluded"),
                )
        self.ax.AXUIElementCopyElementAtPosition.assert_not_called()
        quartz.CGEventPost.assert_not_called()

    def test_macos_refuses_to_verify_a_system_layer_at_an_ambiguous_display_point(self):
        target, quartz = self._use_macos()
        quartz.CGWindowListCopyWindowInfo.return_value.insert(
            0, self._fullscreen_system_layer()
        )
        quartz.CGGetDisplaysWithPoint.side_effect = [(0, (1,), 1), (0, (1, 2), 2)]
        self._prove_macos_accessibility_hit()
        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-occluded"),
        )
        self.ax.AXUIElementCopyElementAtPosition.assert_not_called()
        quartz.CGEventPost.assert_not_called()

    def test_macos_refuses_when_the_game_window_identity_cannot_be_proven(self):
        target, quartz = self._use_macos()
        game_row = quartz.CGWindowListCopyWindowInfo.return_value[0]
        rows = [self._fullscreen_system_layer(), game_row]
        quartz.CGWindowListCopyWindowInfo.return_value = [
            *rows,
            {**game_row, "number": 67},
        ]
        self._prove_macos_accessibility_hit()
        refusal = ClickContinueResult(False, "click-window-occluded")
        self.assertEqual(click_continue(target, self.provenance, (0.5, 0.75)), refusal)
        self.ax.AXUIElementCopyElementAtPosition.assert_not_called()

        quartz.CGWindowListCopyWindowInfo.return_value = rows
        for key, value in (
            (("window", "AXWindowNumber"), (0, 67)),
            (("window", "AXWindowNumber"), (-25204, None)),
            (("window", "AXMain"), (0, False)),
            (("window", "AXSubrole"), (0, "AXDialog")),
            (("window", "AXPosition"), (0, SimpleNamespace(x=-1199, y=100))),
            (("window", "AXSize"), (0, SimpleNamespace(width=799, height=600))),
        ):
            with self.subTest(attribute=key, result=value):
                _owners, attributes = self._prove_macos_accessibility_hit()
                attributes[key] = value
                self.assertEqual(
                    click_continue(target, self.provenance, (0.5, 0.75)), refusal
                )
        for element in ("hit", "window"):
            with self.subTest(foreign_owner=element):
                owners, _attributes = self._prove_macos_accessibility_hit()
                owners[element] = 999
                self.assertEqual(
                    click_continue(target, self.provenance, (0.5, 0.75)), refusal
                )
        quartz.CGEventPost.assert_not_called()

    def test_macos_refuses_when_the_accessibility_hit_changes_after_hover(self):
        target, quartz = self._use_macos()
        quartz.CGWindowListCopyWindowInfo.return_value.insert(
            0, self._fullscreen_system_layer()
        )
        owners, _attributes = self._prove_macos_accessibility_hit()
        owners["overlay"] = 999
        self.ax.AXUIElementCopyElementAtPosition.side_effect = [
            (0, "hit"),
            (0, "overlay"),
        ]
        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-occluded-after-hover"),
        )
        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_rechecks_focus_after_the_accessibility_hit(self):
        target, quartz = self._use_macos()
        quartz.CGWindowListCopyWindowInfo.return_value.insert(
            0, self._fullscreen_system_layer()
        )
        self._prove_macos_accessibility_hit()
        target.backend.get_foreground_process_id.side_effect = [
            self.window.process_id,
            self.window.process_id,
            self.window.process_id,
            999,
        ]
        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-unfocused-after-hover"),
        )
        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_refuses_when_an_overlay_appears_after_hover(self):
        target, quartz = self._use_macos()
        rows = quartz.CGWindowListCopyWindowInfo.return_value
        covered = [{**rows[0], "pid": 999, "number": 66}, *rows]
        quartz.CGWindowListCopyWindowInfo.side_effect = [rows, covered]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-occluded-after-hover"),
        )

        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_refuses_when_the_window_moves_after_hover(self):
        target, quartz = self._use_macos()
        rows = quartz.CGWindowListCopyWindowInfo.return_value
        moved = [{**rows[0], "bounds": {**rows[0]["bounds"], "X": -2200}}]
        quartz.CGWindowListCopyWindowInfo.side_effect = [rows, moved]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-geometry-changed-after-hover"),
        )

        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_refuses_when_the_window_is_unfocused(self):
        target, quartz = self._use_macos()
        target.backend.get_foreground_process_id.return_value = 999

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-unfocused"),
        )

        quartz.CGEventPost.assert_not_called()

    def test_macos_does_not_press_when_the_reader_changes_after_hover(self):
        target, quartz = self._use_macos()
        current = Mock(side_effect=[None, "reading-control-barrier"])
        result = click_continue(target, self.provenance, (0.5, 0.75), refusal=current)
        self.assertEqual(result, ClickContinueResult(False, "reading-control-barrier"))
        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_refuses_if_focus_changes_after_hover(self):
        target, quartz = self._use_macos()
        target.backend.get_foreground_process_id.side_effect = [
            self.window.process_id,
            999,
        ]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-unfocused-after-hover"),
        )

        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_requires_a_display_even_on_recheck(self):
        target, quartz = self._use_macos()
        quartz.CGGetDisplaysWithPoint.side_effect = [
            (0, (), 0),
            (0, (), 0),
            (0, (1,), 1),
        ]
        for _ in range(2):
            self.assertEqual(
                click_continue(target, self.provenance, (0.5, 0.75)),
                ClickContinueResult(False, "click-point-off-display", retryable=True),
            )
            quartz.CGEventPost.assert_not_called()
        self.assertTrue(click_continue(target, self.provenance, (0.5, 0.75)))
        self.assertEqual(
            quartz.CGEventPost.call_args_list,
            [call(0, "move"), call(0, "down"), call(0, "up")],
        )

    def test_macos_transient_refusals_before_posting(self):
        for reason in (
            "click-button-held",
            "click-focus-unavailable",
            "click-window-list-unavailable",
        ):
            with self.subTest(reason=reason):
                target, quartz = self._use_macos()
                if reason == "click-button-held":
                    quartz.CGEventSourceButtonState.return_value = True
                elif reason == "click-focus-unavailable":
                    target.backend.get_foreground_process_id.return_value = 0
                else:
                    quartz.CGWindowListCopyWindowInfo.return_value = None
                self.assertEqual(
                    click_continue(target, self.provenance, (0.5, 0.75)),
                    ClickContinueResult(False, reason, retryable=True),
                )

                quartz.CGEventPost.assert_not_called()

    def test_macos_transient_refusal_when_the_window_list_disappears_after_hover(self):
        target, quartz = self._use_macos()
        quartz.CGWindowListCopyWindowInfo.side_effect = [
            quartz.CGWindowListCopyWindowInfo.return_value,
            None,
        ]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(
                False, "click-window-list-unavailable-after-hover", retryable=True
            ),
        )

        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_refuses_when_the_button_is_pressed_after_hover(self):
        target, quartz = self._use_macos()
        quartz.CGEventSourceButtonState.side_effect = [False, True]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-button-held-after-hover", retryable=True),
        )

        quartz.CGEventPost.assert_called_once_with(0, "move")

    def test_macos_releases_even_on_down_error(self):
        target, quartz = self._use_macos()
        quartz.CGEventPost.side_effect = [None, OSError("down failed"), None]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-mouse-down-uncertain"),
        )

        self.assertEqual(
            quartz.CGEventPost.call_args_list,
            [call(0, "move"), call(0, "down"), call(0, "up")],
        )

    def test_macos_does_not_retry_when_the_button_release_fails(self):
        target, quartz = self._use_macos()
        quartz.CGEventPost.side_effect = [None, None, OSError("up failed")]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-mouse-up-uncertain"),
        )

    def test_windows_posts_client_coordinates_to_selected_hwnd(self):
        target, user32 = self._use_windows()
        # The low bit records a past press rather than the current button state.
        user32.GetAsyncKeyState.return_value = 1

        self.assertTrue(
            click_continue(
                target, self.provenance, (0.5, 0.75), content_size=(780, 560)
            )
        )

        location = user32.WindowFromPoint.call_args.args[0]
        self.assertEqual((location.x, location.y), (-800, 550))
        coordinates = (420 << 16) | 390
        self.assertEqual(
            user32.PostMessageW.call_args_list,
            [call(51, 0x0201, 1, coordinates), call(51, 0x0202, 0, coordinates)],
        )

    def test_windows_retries_only_a_rejected_release(self):
        target, user32 = self._use_windows()
        coordinates = (420 << 16) | 390
        for recovered in (True, False):
            with self.subTest(recovered=recovered):
                user32.PostMessageW.reset_mock()
                user32.PostMessageW.side_effect = [1, 0, int(recovered)]

                self.assertEqual(
                    click_continue(target, self.provenance, (0.5, 0.75)),
                    ClickContinueResult(
                        recovered,
                        "click-mouse-up-recovered"
                        if recovered
                        else "click-mouse-up-uncertain",
                    ),
                )
                self.assertEqual(
                    user32.PostMessageW.call_args_list,
                    [
                        call(51, 0x0201, 1, coordinates),
                        call(51, 0x0202, 0, coordinates),
                        call(51, 0x0202, 0, coordinates),
                    ],
                )

    def test_windows_does_not_repeat_an_uncertain_release(self):
        target, user32 = self._use_windows()
        user32.PostMessageW.side_effect = [1, OSError("uncertain release")]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-mouse-up-uncertain"),
        )
        self.assertEqual(
            [message.args[1] for message in user32.PostMessageW.call_args_list],
            [0x0201, 0x0202],
        )

    def test_windows_skips_both_messages_if_the_request_changed_during_hit_testing(
        self,
    ):
        target, user32 = self._use_windows()
        result = click_continue(
            target,
            self.provenance,
            (0.5, 0.75),
            refusal=lambda: "reading-control-barrier",
        )
        self.assertEqual(result, ClickContinueResult(False, "reading-control-barrier"))
        user32.WindowFromPoint.assert_called_once()
        user32.PostMessageW.assert_not_called()

    def test_windows_does_not_release_after_rejected_press(self):
        target, user32 = self._use_windows()
        user32.PostMessageW.return_value = 0

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-mouse-down-rejected"),
        )
        user32.PostMessageW.assert_called_once_with(51, 0x0201, 1, (420 << 16) | 390)

    def test_windows_does_not_interfere_with_a_held_button(self):
        target, user32 = self._use_windows()
        # With swapped mouse buttons, the physical right button is primary.
        user32.GetSystemMetrics.return_value = 1
        for state, result, messages in (
            ([-32768], ClickContinueResult(False, "click-button-held", True), []),
            (
                [0, -32768],
                ClickContinueResult(False, "click-mouse-up-button-held"),
                [0x0201],
            ),
            (
                [0, 0, -32768],
                ClickContinueResult(False, "click-mouse-up-button-held"),
                [0x0201, 0x0202],
            ),
        ):
            with self.subTest(state=state):
                user32.PostMessageW.reset_mock()
                user32.GetAsyncKeyState.reset_mock()
                user32.GetAsyncKeyState.side_effect = state
                user32.PostMessageW.side_effect = [1, 0]

                self.assertEqual(
                    click_continue(target, self.provenance, (0.5, 0.75)), result
                )
                self.assertEqual(
                    user32.GetAsyncKeyState.call_args_list, [call(0x02)] * len(state)
                )
                self.assertEqual(
                    [message.args[1] for message in user32.PostMessageW.call_args_list],
                    messages,
                )

    def test_windows_does_not_retry_release_to_reassigned_window(self):
        target, user32 = self._use_windows()
        target.backend.get_window.side_effect = [
            self.window,
            replace(self.window, process_id=999),
        ]
        user32.PostMessageW.side_effect = [1, 0]

        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-mouse-up-window-changed"),
        )
        self.assertEqual(
            [message.args[1] for message in user32.PostMessageW.call_args_list],
            [0x0201, 0x0202],
        )

    def test_windows_refuses_content_resize_or_a_different_hit_window(self):
        target, user32 = self._use_windows()
        self.assertEqual(
            click_continue(
                target, self.provenance, (0.5, 0.75), content_size=(800, 600)
            ),
            ClickContinueResult(False, "click-client-size-changed"),
        )
        user32.WindowFromPoint.assert_not_called()

        user32.WindowFromPoint.return_value = 52
        self.assertEqual(
            click_continue(target, self.provenance, (0.5, 0.75)),
            ClickContinueResult(False, "click-window-occluded"),
        )

        user32.PostMessageW.assert_not_called()

    def test_linux_refuses_without_probing_the_window(self):
        self._use_platform("linux")
        backend = Mock()
        target = self._target(backend)

        self.assertFalse(click_continue(target, self.provenance, (0.5, 0.75)))

        backend.get_window.assert_not_called()

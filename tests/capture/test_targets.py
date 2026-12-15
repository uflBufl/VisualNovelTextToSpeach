import unittest
from unittest.mock import Mock, patch

import psutil

from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import (
    WindowAmbiguousError,
    WindowGeometry,
    WindowInfo,
    WindowMinimizedError,
    WindowNotFoundError,
)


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
            "vntts.capture.targets.NativeCaptureSession", return_value=self.worker
        )
        self.create = factory.start()
        self.addCleanup(factory.stop)
        process = patch("vntts.capture.targets.psutil.Process")
        self.process = process.start()
        self.addCleanup(process.stop)
        fingerprint = patch(
            "vntts.capture.targets.process_fingerprint",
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


if __name__ == "__main__":
    unittest.main()

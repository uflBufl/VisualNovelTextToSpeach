import unittest
from unittest.mock import Mock, patch

from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowGeometry, WindowInfo, WindowNotFoundError
from vntts.controller import AppController
from vntts.controller_components import RuntimeLifecycleComponent
from vntts.diagnostics import DiagnosticSnapshot
from vntts.reading.snapshot import SnapshotSource
from vntts.settings import AppSettings


class ReadingCaptureTest(unittest.TestCase):
    def test_title_lookup_keeps_its_process_across_preflight_and_hot_changes(self):
        first = WindowInfo(10, "Game - Chapter", 1)
        next_game = WindowInfo(20, first.title, 2)
        for mode in ("window", "screen"):
            with self.subTest(initial_mode=mode):
                backend = Mock()
                backend.list_windows.return_value = [first]
                backend.get_window.return_value = first
                factory = Mock(
                    side_effect=lambda title: WindowCaptureTarget(title, backend)
                )
                app = AppController(
                    AppSettings(capture_mode=mode, game_window_title="Game"),
                    capture_target_factory=factory,
                )
                self.addCleanup(app.shutdown)
                app.check_reading_window("Game")
                self.assertIsNone(app.selected_game_window)
                backend.get_window.return_value = None
                backend.list_windows.return_value = [next_game]
                app.apply_settings(
                    app.settings.updated(
                        capture_mode="window",
                        game_window_title="game",
                        output_volume_percent=52,
                    )
                )
                factory.assert_called_once()
                with self.assertRaises(WindowNotFoundError):
                    app.check_reading_window("GAME")
                app.check_reading_window("GAME", retry=True)
                self.assertEqual(app.selected_game_window, next_game)

    def test_retry_cannot_overwrite_a_newer_window_choice(self):
        original, reopened, chosen = (WindowInfo(i, "Game", i) for i in (1, 2, 3))
        for step in ("geometry", "close"):
            with self.subTest(step=step):
                backend = Mock()
                app = AppController(
                    AppSettings(capture_mode="window", game_window_title="Game"),
                    capture_target_factory=lambda title: WindowCaptureTarget(
                        title, backend
                    ),
                )
                self.addCleanup(app.shutdown)
                app.select_game_window(original, bind_current=True)
                target = app.capture_target
                backend.get_window.return_value = None
                backend.list_windows.return_value = [reopened]

                def reselect(*_args):
                    app.select_game_window(chosen)

                owner, method = (
                    (backend, "get_client_geometry")
                    if step == "geometry"
                    else (target, "close")
                )
                with (
                    patch.object(owner, method, side_effect=reselect),
                    self.assertRaises(WindowNotFoundError),
                ):
                    app.check_reading_window("Game", retry=True)
                self.assertEqual(app.selected_game_window, chosen)
                self.assertEqual(target.selected_window, original)
                backend.get_window.return_value = chosen
                app.check_reading_window("Game")
                self.assertEqual(app.capture_target.selected_window, chosen)

    def test_recovery_with_reused_ids_retires_old_reads_and_diagnostics(self):
        backend = Mock()
        window = WindowInfo(11, "Game", 42)
        backend.get_window.return_value = window
        backend.list_windows.return_value = [window]
        app = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, backend),
        )
        self.addCleanup(app.shutdown)
        app.select_game_window(window, bind_current=True)
        old = app.commit_diagnostic_snapshot(
            DiagnosticSnapshot(None, text="Before restart")
        )
        read = SnapshotSource.current(app).prepare("inspect")
        # A healthy explicit retry keeps this window and its diagnostics.
        app.check_reading_window("Game", retry=True)
        self.assertIs(app.get_latest_diagnostic(), old)
        self.assertFalse(read.cancelled())

        # The old process exits. The replacement reuses both native IDs.
        backend.get_window.return_value = None
        app.check_reading_window("Game", retry=True)
        self.assertEqual(app.selected_game_window, window)
        self.assertTrue(read.cancelled())
        self.assertIsNone(app.get_latest_diagnostic())

    def test_screen_runtime_captures_without_focus_and_never_auto_advances(self):
        factory = Mock()
        controller = AppController(
            AppSettings(capture_mode="screen", auto_advance_enabled=True),
        )
        controller.live_reader_factory = factory
        controller.thread_pool_executor_factory = Mock()
        lifecycle = RuntimeLifecycleComponent(controller)
        with (
            patch.object(controller.ocr, "configure_native"),
            patch.object(
                controller.capture,
                "is_game_focused",
                side_effect=AssertionError("Window focus"),
            ),
        ):
            lifecycle._construct_live_runtime()
            self.assertTrue(factory.call_args.kwargs["focus_probe"]())
        self.assertIsNone(factory.call_args.kwargs["auto_advance"])
        self.assertFalse(controller.capture.is_game_focused())
        self.assertFalse(controller.navigation.advance.dialogue())
        controller.settings = controller.settings.updated(capture_mode="window")
        with patch.object(
            controller.capture, "is_game_focused", return_value=False
        ) as focus:
            self.assertFalse(factory.call_args.kwargs["focus_probe"]())
        focus.assert_called_once_with()

    def test_explicit_window_binding_survives_runtime_reconfiguration_until_reselected(
        self,
    ):
        selected = WindowInfo(100, "Game", 42)
        backend = Mock()
        backend.get_window.return_value = selected
        backend.get_client_geometry.return_value = WindowGeometry(0, 0, 1280, 720)
        controller = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, backend),
        )
        self.addCleanup(controller.shutdown)
        controller.select_game_window(selected)
        controller.apply_settings(controller.settings)
        bound = controller.capture_target
        self.assertEqual(bound.get_geometry().width, 1280)
        controller.apply_settings(controller.settings.updated(output_volume_percent=25))
        self.assertIs(controller.capture_target, bound)
        self.assertIs(controller.window_capture_target("Game"), bound)
        controller.shutdown()
        controller.apply_settings(
            controller.settings.updated(live_sequence_mode="audio-manual")
        )
        self.assertIs(controller.capture_target, bound)
        replacement = WindowInfo(200, "Game", 84)
        backend.get_window.return_value = replacement
        controller.select_game_window(replacement)
        controller.apply_settings(controller.settings)
        self.assertIsNot(controller.capture_target, bound)
        self.assertEqual(controller.capture_target.get_geometry().width, 1280)
        backend.get_client_geometry.assert_called_with(replacement.handle)
        controller.apply_settings(controller.settings.updated(capture_mode="screen"))
        self.assertIsNone(controller.selected_game_window)

    def test_committing_setup_rebinds_the_target_already_used_by_the_reader(self):
        first, second = (WindowInfo(handle, "Game", 42) for handle in (10, 20))
        controller = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, Mock()),
        )
        self.addCleanup(controller.shutdown)
        reader_target = controller.capture_target
        reader_target.bind_window(first)
        controller.commit_diagnostic_snapshot(DiagnosticSnapshot(None, text="First"))
        controller.select_game_window(second, bind_current=True)

        self.assertIsNone(controller.get_latest_diagnostic())
        self.assertIs(controller.window_capture_target("Game"), reader_target)
        self.assertEqual(reader_target.selected_window, second)

    def test_explicit_retry_refreshes_runtime_and_cached_binding_after_reopen(self):
        for explicit_selection in (False, True):
            with self.subTest(explicit_selection=explicit_selection):
                title = "Game" if explicit_selection else "Game - Story"
                original = WindowInfo(100, title, 42)
                reopened = WindowInfo(200, title, 84)
                backend = Mock()
                backend.list_windows.return_value = [original]
                backend.get_window.return_value = original
                backend.get_client_geometry.return_value = WindowGeometry(
                    0, 0, 1280, 720
                )
                controller = AppController(
                    AppSettings(capture_mode="window", game_window_title="Game"),
                    capture_target_factory=lambda title: WindowCaptureTarget(
                        title, backend
                    ),
                )
                self.addCleanup(controller.shutdown)
                if explicit_selection:
                    controller.select_game_window(original)
                controller.check_reading_window("Game")
                runtime_target = controller.capture_target
                backend.get_window.side_effect = lambda handle: (
                    reopened if handle == reopened.handle else None
                )
                backend.list_windows.return_value = [reopened]

                with (
                    patch.object(controller, "live_reader", Mock(is_running=True)),
                    self.assertRaises(WindowNotFoundError),
                ):
                    controller.check_reading_window("Game", retry=True)
                with self.assertRaises(WindowNotFoundError):
                    controller.check_reading_window("Game")
                controller.check_reading_window("Game", retry=True)

                self.assertIs(controller.capture_target, runtime_target)
                self.assertEqual(controller.selected_game_window, reopened)
                self.assertIs(controller.window_capture_target("Game"), runtime_target)
                self.assertIs(controller.capture.create_target(), runtime_target)
                controller.capture_target.get_geometry()
                backend.get_client_geometry.assert_called_with(reopened.handle)

    def test_explicit_start_honors_reselection_before_runtime_settings_are_applied(
        self,
    ):
        selected = WindowInfo(200, "Game", 84)
        backend = Mock()
        backend.get_window.return_value = selected
        controller = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, backend),
        )
        self.addCleanup(controller.shutdown)
        previous = controller.capture_target
        old = controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(None, text="First")
        )
        controller.select_game_window(selected)
        self.assertIs(controller.get_latest_diagnostic(), old)

        with patch.object(previous, "close") as close:
            controller.check_reading_window("Game")

        close.assert_called_once_with()
        self.assertIsNone(controller.get_latest_diagnostic())
        self.assertEqual(controller.capture_target.selected_window, selected)
        self.assertIs(
            controller.window_capture_target("Game"), controller.capture_target
        )

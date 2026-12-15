"""Compatibility facade and command-line entry point."""

# Re-exports preserve the historical vntts.main import surface.
# ruff: noqa: F401

import sys
from collections.abc import Callable

from pynput import keyboard

from vntts.application_directories import get_local_data_directory
from vntts.capture.backends.windows import enable_windows_dpi_awareness
from vntts.capture.screenshot import (
    ScreenCaptureError,
    capture_dialog,
    create_screenshot_path,
    get_screenshot_directory,
)
from vntts.cleanup import cleanup_on_exit
from vntts.cli import cli_error
from vntts.controller import (
    AppController,
    create_dialog_read_scheduler,
    create_live_toggle,
    read_live_snapshot,
    speak_live_chunk,
)
from vntts.dialog_capture import (
    CapturedDialogFrame,
    OCRError,
    OCRUncertainError,
    TTSInitializationError,
    analyze_dialog_snapshot,
    capture_live_frame,
    dialog_completion_cue_visible,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
    format_runtime_error,
    read_dialog,
    read_dialog_safely,
    recognize_live_frame,
    recognize_screenshot,
    recognize_screenshot_result,
    report_runtime_error,
)
from vntts.fatal_crashes import configure_fatal_crash_log
from vntts.hotkeys import HotkeyValidationError, validate_hotkey_assignments
from vntts.macos_hotkeys import MacOSHotkeys
from vntts.runtime_config import (
    get_hotkey,
    get_live_configuration,
    get_live_hotkey,
    get_tts_configuration,
    initialize_tts,
    initialize_voice_registry,
    initialize_voice_router,
)
from vntts.settings import load_app_settings
from vntts.speech.backends.coqui.engine import TTSEngine


def listen_for_hotkeys(
    hotkey: str,
    live_hotkey: str,
    on_activate: Callable[[], object],
    on_live_toggle: Callable[[], object],
) -> None:
    print(f"Press {hotkey} to read from screen once")
    print(
        f"Press {live_hotkey} to start reading or immediately stop reading and speech"
    )
    assignments = {hotkey: on_activate, live_hotkey: on_live_toggle}
    if sys.platform == "darwin":
        _run_macos_event_loop(MacOSHotkeys(assignments))
        return
    listener = keyboard.GlobalHotKeys(assignments)
    with cleanup_on_exit(listener.stop, description="Hotkey listener cleanup"):
        listener.start()
        listener.wait()
        listener.join()


def _run_macos_event_loop(listener: MacOSHotkeys) -> None:
    from AppKit import (
        NSApplication,
        NSApplicationActivationPolicyProhibited,
        NSEventMaskAny,
    )
    from Foundation import NSDate, NSDefaultRunLoopMode
    from objc import autorelease_pool

    application = NSApplication.sharedApplication()
    application.setActivationPolicy_(NSApplicationActivationPolicyProhibited)
    application.finishLaunching()
    with cleanup_on_exit(listener.stop, description="Hotkey listener cleanup"):
        listener.start()
        while True:
            with autorelease_pool():
                # Return to Python regularly so terminal Ctrl+C can stop the listener.
                event = application.nextEventMatchingMask_untilDate_inMode_dequeue_(
                    NSEventMaskAny,
                    NSDate.dateWithTimeIntervalSinceNow_(0.1),
                    NSDefaultRunLoopMode,
                    True,
                )
                if event is not None:
                    application.sendEvent_(event)


def main(tts_factory: Callable[..., object] = TTSEngine) -> int:
    configure_fatal_crash_log(get_local_data_directory() / "fatal-crashes.log")
    enable_windows_dpi_awareness()
    settings = load_app_settings()
    controller = AppController(settings, tts_factory=tts_factory)
    if not controller.start():
        return 1

    hotkey = get_hotkey(settings)
    live_hotkey = get_live_hotkey(settings)
    try:
        validate_hotkey_assignments(
            {
                "Read once": hotkey,
                "Live reading": live_hotkey,
            }
        )
    except HotkeyValidationError as error:
        controller.shutdown()
        return cli_error(f"Invalid hotkeys: {error}")

    def reading_active() -> bool:
        reader = controller.live_reader
        snapshot = reader.runtime_control_snapshot() if reader is not None else {}
        return bool(
            controller.is_live_running
            or controller.is_one_shot_read_running is True
            or any(snapshot.get(key) for key in ("paused", "speaking", "queued"))
        )

    def read_once() -> None:
        if not reading_active():
            controller.read_once()

    def toggle_reading() -> None:
        if reading_active():
            controller.emergency_stop()
        else:
            controller.toggle_live()

    with cleanup_on_exit(
        controller.shutdown, description="Application controller cleanup"
    ):
        try:
            listen_for_hotkeys(
                hotkey,
                live_hotkey,
                read_once,
                toggle_reading,
            )
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError, ValueError) as error:
            return cli_error(f"Unable to listen for hotkeys: {error}")

    return 0

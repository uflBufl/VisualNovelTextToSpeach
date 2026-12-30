"""Record dialogue crops or page samples from the configured game window."""

from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns, sleep
from uuid import uuid4

from PIL import Image

from vntts.application_directories import get_local_data_directory
from vntts.capture.screenshot import get_screenshot_directory
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowMinimizedError
from vntts.cleanup import cleanup_on_exit
from vntts.dialog_capture import capture_live_frame
from vntts.profiles import GameProfileStore, resolve_capture_calibration
from vntts.reading.areas import CaptureCalibration
from vntts.settings import AppSettings
from vntts.window_replay.recording import DialogueSettings, WindowRecorder


def _default_output() -> Path:
    root = get_local_data_directory() / "replays"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d-%H-%M-%S")
    return root / f"{timestamp}-{uuid4().hex}"


def _focused_image(
    target: WindowCaptureTarget,
    directory: Path,
    calibration: CaptureCalibration,
    *,
    dialogue: bool,
) -> tuple[Image.Image, object | None] | None:
    if not target.is_focused():
        return None
    frame = capture_live_frame(
        directory,
        target,
        region=calibration.dialogue,
        ocr_regions=calibration.ocr_regions if dialogue else None,
        scene_region=None if dialogue else calibration.scene,
        read_screen_pages=not dialogue,
    )
    if not target.is_focused():
        return None
    if dialogue:
        # Keep each poll for stability, even when the same pixels are returned.
        return frame.image, None
    if frame.canonical_image is None:
        raise RuntimeError("Page capture has no full window image")
    return frame.canonical_image, frame.page_buffer_id


def record_window(
    settings: AppSettings,
    *,
    dialogue: bool,
    output: Path | None,
    interval_seconds: float,
    duration_seconds: float | None,
    maximum_frames: int | None,
    max_bytes: int,
) -> Path:
    """Capture each focused sample with its elapsed time and finish on Ctrl+C."""
    mode = "dialogue" if dialogue else "page"
    title = settings.game_window_title
    if settings.capture_mode != "window" or not title or not title.strip():
        raise ValueError("Select a game window in capture settings before recording")
    calibration = resolve_capture_calibration(
        settings, GameProfileStore.load(), include_scene=not dialogue
    )
    region = calibration.dialogue if dialogue else calibration.scene
    if region is None:
        raise ValueError(
            "Select the scene area in Reading areas before recording pages"
        )
    directory = _default_output() if output is None else output.expanduser()
    recorder = WindowRecorder(
        directory,
        region=region,
        dialogue=DialogueSettings(
            calibration.ocr_regions,
            settings.ocr_language,
            settings.live_stability_frames,
            settings.live_min_chunk_characters,
            settings.audio_source_policy != "live-tts-only",
        )
        if dialogue
        else None,
        minimum=settings.ocr_minimum_confidence,
        interval_ms=settings.live_interval_ms,
        idle_flush_ms=settings.live_idle_flush_ms,
        max_bytes=max_bytes,
    )
    screenshot_directory = get_screenshot_directory(settings)
    target = WindowCaptureTarget(title)
    with cleanup_on_exit(target.close, description="Window capture target cleanup"):
        # A recording must not follow a partial title match or switch windows
        # if the game disappears during the session.
        matches = [
            window
            for window in target.list_windows(include_hidden=True)
            if window.title.strip().casefold() == title.strip().casefold()
        ]
        if len(matches) != 1:
            raise ValueError("Recording requires one window matching the exact title")
        target.bind_window(matches[0])
        print("Recording the configured game window. Press Ctrl+C to finish.")
        samples = 0
        started = monotonic_ns()
        with suppress(KeyboardInterrupt):
            while True:
                elapsed = (monotonic_ns() - started) / 1_000_000_000
                if duration_seconds is not None and elapsed >= duration_seconds:
                    break
                try:
                    sample = _focused_image(
                        target, screenshot_directory, calibration, dialogue=dialogue
                    )
                except WindowMinimizedError:
                    # The app can gain focus before its Space becomes visible.
                    sample = None
                except (OSError, RuntimeError) as error:
                    if not samples:
                        raise
                    timeline = recorder.finish(interrupted=True)
                    raise RuntimeError(
                        f"{error}. Saved partial {mode} recording at {timeline}"
                    ) from error
                elapsed_ns = monotonic_ns() - started
                if (
                    duration_seconds is not None
                    and elapsed_ns / 1_000_000_000 >= duration_seconds
                ):
                    break
                at_ms = elapsed_ns // 1_000_000
                if sample is None:
                    saved = recorder.mark_unfocused(at_ms)
                else:
                    image, buffer_id = sample
                    saved = recorder.append(image, at_ms, buffer_id=buffer_id)
                if not saved:
                    print(f"Reached the {mode} recording budget.")
                    break
                if sample is not None:
                    samples += 1
                    if samples == maximum_frames:
                        break
                delay = interval_seconds
                if duration_seconds is not None:
                    elapsed = (monotonic_ns() - started) / 1_000_000_000
                    delay = min(delay, duration_seconds - elapsed)
                    if delay <= 0:
                        break
                sleep(delay)
        return recorder.finish()

import io
import json
import os
import sys
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, RLock, Thread
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import numpy as np
from PIL import Image, ImageDraw
from vntts_artifacts.hashing import text_sha256

from tests.capture.native_fixtures import native_frame
from tests.controller_shutdown_fixtures import start_blocked_worker
from tests.pocket_model_fixtures import pocket_model_readiness
from vntts.audio.control import AudioDeviceChangedError
from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    SilentPlayback,
)
from vntts.capture.native import CaptureError
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.diagnostics import DiagnosticSnapshot
from vntts.generated_audio import (
    GeneratedAudioLibrary,
    LiveFallbackDecision,
    PreparedGeneratedAudio,
)
from vntts.main import (
    AppController,
    CapturedDialogFrame,
    OCRError,
    OCRUncertainError,
    ScreenCaptureError,
    _run_macos_event_loop,
    capture_dialog,
    create_dialog_read_scheduler,
    create_screenshot_path,
    dialog_completion_cue_visible,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
    get_live_configuration,
    get_screenshot_directory,
    get_tts_configuration,
    initialize_tts,
    initialize_voice_router,
    listen_for_hotkeys,
    main,
    read_dialog,
    read_dialog_safely,
    read_live_snapshot,
    recognize_screenshot,
    recognize_screenshot_result,
    speak_live_chunk,
)
from vntts.ocr.layout import detect_standalone_ellipsis_frame
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.areas import CaptureCalibration
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveTTSRoute,
    PreparedSourceAudioPassThrough,
    SourceAudioRoute,
)
from vntts.reading.audio_routing import PreparedLiveChunkRoutes
from vntts.reading.dialogue import ChapterDialogue, ChapterMatch
from vntts.reading.frames import FrameSnapshot, ReaderFrames
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import CanonicalDialogRoute, SilentDialogRoute
from vntts.reading.live_ocr.recognition import LiveOCRCheck
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.sequence.cursor import (
    LiveSequenceChapter,
    LiveSequenceEvent,
    LiveSequencePlan,
    StoryCursorState,
)
from vntts.reading.sequence.status import (
    SequenceUnavailableReason,
    sequence_unavailable_notice,
)
from vntts.reading.sequence.visits import TerminalRoute
from vntts.reading.speech_queue.capacity import AdaptiveSpeechBackpressure
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk
from vntts.settings import AppSettings
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.support import GenerationTimelineLog
from vntts.voice_library import VoiceLibrary
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    registry_with_voice_library,
)


class StubTypedPlaybackBackend:
    name = "typed-test"

    def __init__(self, outcome=None, prepared=None):
        self.outcome = outcome or PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            10.0,
            first_audio_ms=1.0,
            audio_source="live:typed-test",
        )
        self.prepared = prepared or PreparedPlayback(
            SimpleNamespace(voice_key="rhiannon-v2"),
            5.0,
            None,
            "fresh-generation",
            "moss-tts:fresh-generation",
        )

    def prepare_playback(self, _character, _text):
        return self.prepared

    def play_prepared(self, _prepared, *, playback_guard=None):
        if playback_guard is not None and not playback_guard():
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        return self.outcome

    def play_route(self, _route, *, playback_guard=None):
        return self.play_prepared(None, playback_guard=playback_guard)


class RecordingAnnouncementBackend:
    name = "typed-announcement"

    def __init__(self, outcomes=None):
        self.prepare_calls = []
        self.play_calls = []
        self.outcomes = list(outcomes or ())

    def prepare_playback(self, character, text):
        self.prepare_calls.append((character, text))
        return PreparedPlayback(
            SimpleNamespace(
                voice_key=character.casefold(),
                character=character,
                text=text,
            ),
            2.0,
            None,
            "fresh-generation",
            "live:typed-announcement",
        )

    def play_prepared(self, prepared, *, playback_guard=None):
        self.play_calls.append((prepared.payload.character, prepared.payload.text))
        if playback_guard is not None and not playback_guard():
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        from vntts.audio.observer import playback_started_context

        started = playback_started_context.get()
        if started is not None:
            started()
        return PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            4.0,
            first_audio_ms=1.0,
            audio_source="live:typed-announcement",
        )


class FailingAnnouncementPrepareBackend(RecordingAnnouncementBackend):
    def prepare_playback(self, character, text):
        if character == "Narrator":
            raise RuntimeError("announcement preparation crashed")
        return super().prepare_playback(character, text)


def stub_route_trace(source, line_id=None):
    return AudioRouteTrace(
        None,
        source,
        "exact",
        None,
        None,
        line_id,
        "verified",
    )


def stub_live_sequence_plan(*lines):
    events = {}
    line_events = {}
    event_ids = []
    for index, line in enumerate(lines, start=1):
        event_id = f"event-{index}"
        event_ids.append(event_id)
        events[event_id] = LiveSequenceEvent(
            event_id,
            line.chapter,
            line.sequence,
            "speech",
            "terminal",
            (),
            line.line_id,
        )
        line_events[line.line_id] = event_id
    return LiveSequencePlan(
        Path("plan.json"),
        "reverse1999",
        "test",
        "1",
        Path("story.jsonl"),
        "1" * 64,
        "2" * 64,
        (LiveSequenceChapter("1", tuple(event_ids), tuple(event_ids)),),
        events,
        line_events,
    )


def stub_live_reader(*, is_running=False, **attributes):
    reader = Mock(is_running=is_running, **attributes)

    def start(*, prepare, paused=False):
        stop_event = Event()
        if reader.is_running or not prepare(stop_event) or stop_event.is_set():
            return False
        reader.is_running = True
        return True

    def stop():
        was_running = reader.is_running
        reader.is_running = False
        return was_running

    reader.start.side_effect = start
    reader.stop.side_effect = stop
    return reader


class MainTest(unittest.TestCase):
    def setUp(self):
        self.fatal_capture = self.enterContext(
            patch("vntts.main.configure_fatal_crash_log")
        )
        self.enterContext(pocket_model_readiness(False))
        prepare = patch(
            "vntts.reading.ocr_runtime.cached_sparse_ocr_model",
            return_value=Path("models/short-text.onnx"),
        )
        prepare.start()
        self.addCleanup(prepare.stop)
        self.enterContext(patch("vntts.reading.ocr_runtime.configure_sparse_ocr"))

    def test_observation_displays_full_long_text_without_recording_history(self):
        dialogs = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda character, text: dialogs.append((character, text)),
        )
        text = " ".join(["A long accepted dialogue line."] * 8)

        controller.dialogues.observe("Rhiannon", text)

        self.assertEqual(dialogs, [("Rhiannon", text)])
        self.assertEqual(controller.history.snapshot(), [])

    def test_dialog_fingerprint_changes_when_only_the_text_changes(self):
        first = Image.new("RGB", (1200, 240), "#202020")
        second = first.copy()
        ImageDraw.Draw(first).text(
            (60, 100),
            "The first dialogue is visible on screen.",
            fill="white",
        )
        ImageDraw.Draw(second).text(
            (60, 100),
            "A completely different line replaced it.",
            fill="white",
        )

        first_fingerprint = fingerprint_dialog_frame(CapturedDialogFrame(first, 0))
        second_fingerprint = fingerprint_dialog_frame(CapturedDialogFrame(second, 0))

        self.assertNotEqual(first_fingerprint, second_fingerprint)
        self.assertEqual(
            first_fingerprint,
            fingerprint_dialog_frame(CapturedDialogFrame(first.copy(), 0)),
        )

    def test_dialog_fingerprint_ignores_dynamic_background_behind_same_text(self):
        first = Image.new("RGB", (1200, 240), "#202020")
        second = Image.new("RGB", (1200, 240), "#303030")
        first_draw = ImageDraw.Draw(first)
        second_draw = ImageDraw.Draw(second)
        for x in range(0, first.width, 80):
            first_draw.rectangle(
                (x, 0, x + 30, first.height),
                fill=(70 + (x // 80) % 3 * 20, 50, 90),
            )
            shifted_x = (x + 45) % first.width
            second_draw.rectangle(
                (shifted_x, 0, shifted_x + 30, second.height),
                fill=(90, 70 + (x // 80) % 3 * 20, 50),
            )
        text = "Alright, that makes five."
        first_draw.text((60, 100), text, fill="white")
        second_draw.text((60, 100), text, fill="white")

        self.assertEqual(
            fingerprint_dialog_frame(CapturedDialogFrame(first, 0)),
            fingerprint_dialog_frame(CapturedDialogFrame(second, 0)),
        )

    def test_dialog_fingerprint_changes_when_only_the_speaker_changes(self):
        first = Image.new("RGB", (1200, 240), "#202020")
        second = first.copy()
        first_draw = ImageDraw.Draw(first)
        second_draw = ImageDraw.Draw(second)
        first_draw.text((60, 35), "Rhiannon", fill="#d0d0d0")
        second_draw.text((60, 35), "Vertin", fill="#d0d0d0")
        for draw in (first_draw, second_draw):
            draw.text((60, 130), "The same dialogue.", fill="white")

        self.assertNotEqual(
            fingerprint_dialog_frame(CapturedDialogFrame(first, 0)),
            fingerprint_dialog_frame(CapturedDialogFrame(second, 0)),
        )

    def test_dialog_fingerprint_ignores_animated_continue_indicator(self):
        first = Image.new("RGB", (1200, 240), "#202020")
        second = first.copy()
        for image in (first, second):
            ImageDraw.Draw(image).text(
                (60, 100),
                "The completed dialogue remains visible.",
                fill="#fefefe",
            )
        ImageDraw.Draw(first).polygon(
            ((1130, 180), (1170, 180), (1150, 215)),
            outline="#fefefe",
            width=4,
        )
        ImageDraw.Draw(second).polygon(
            ((1130, 188), (1170, 188), (1150, 223)),
            fill="white",
        )

        self.assertEqual(
            fingerprint_dialog_frame(CapturedDialogFrame(first, 0)),
            fingerprint_dialog_frame(CapturedDialogFrame(second, 0)),
        )

    def test_dialog_fingerprint_keeps_bottom_line_glyphs_outside_indicator(self):
        first = Image.new("RGB", (1200, 240), "#202020")
        second = first.copy()
        for image in (first, second):
            ImageDraw.Draw(image).text((60, 100), "Same dialogue", fill="white")
        ImageDraw.Draw(second).rectangle((1040, 180, 1080, 220), fill="white")

        self.assertNotEqual(
            fingerprint_dialog_frame(CapturedDialogFrame(first, 0)),
            fingerprint_dialog_frame(CapturedDialogFrame(second, 0)),
        )

    def test_dialog_glyph_presence_accepts_ellipsis_and_rejects_empty_crop(self):
        empty = Image.new("RGB", (1200, 240), "#202020")
        ellipsis = empty.copy()
        ImageDraw.Draw(ellipsis).text((60, 100), "...", fill="white")

        self.assertFalse(dialog_glyphs_visible(CapturedDialogFrame(empty, 0)))
        self.assertTrue(dialog_glyphs_visible(CapturedDialogFrame(ellipsis, 0)))

    def test_dialog_glyph_presence_rejects_overexposed_crop(self):
        popup = Image.new("RGB", (1200, 240), "white")

        self.assertFalse(dialog_glyphs_visible(CapturedDialogFrame(popup, 0)))

    def test_dialog_completion_cue_detects_reserved_continue_indicator(self):
        image = Image.new("RGB", (1898, 362), "#202020")
        draw = ImageDraw.Draw(image)
        draw.text((60, 140), "Sharpodonties, sir.", fill="white")
        draw.polygon(
            ((1818, 307), (1828, 307), (1823, 316)),
            fill="#d0d0d0",
        )

        for width in (1898, 1200, 861):
            height = round(image.height * width / image.width)
            resized = image.resize((width, height), Image.Resampling.LANCZOS)
            with self.subTest(size=resized.size):
                self.assertTrue(
                    dialog_completion_cue_visible(CapturedDialogFrame(resized, 0))
                )

    def test_dialog_completion_cue_rejects_a_component_touching_crop_bottom(self):
        for bottom, expected in ((228, True), (229, False)):
            with self.subTest(bottom=bottom):
                image = Image.new("RGB", (1200, 240), "#202020")
                draw = ImageDraw.Draw(image)
                draw.text((60, 100), "Same dialogue", fill="white")
                draw.rectangle((1150, 214, 1160, bottom), fill="white")
                self.assertEqual(
                    dialog_completion_cue_visible(CapturedDialogFrame(image, 0)),
                    expected,
                )

    def test_dialog_completion_cue_rejects_text_only_and_bright_popup(self):
        text_only = Image.new("RGB", (1200, 240), "#202020")
        ImageDraw.Draw(text_only).text(
            (60, 100),
            "Sharpodonties, sir.",
            fill="white",
        )
        popup = Image.new("RGB", (1200, 240), "white")
        punctuation = text_only.copy()
        draw = ImageDraw.Draw(punctuation)
        draw.rectangle((1154, 204, 1155, 205), fill="white")
        draw.rectangle((1160, 204, 1161, 205), fill="white")

        self.assertFalse(
            dialog_completion_cue_visible(CapturedDialogFrame(text_only, 0))
        )
        self.assertFalse(dialog_completion_cue_visible(CapturedDialogFrame(popup, 0)))
        self.assertFalse(
            dialog_completion_cue_visible(CapturedDialogFrame(punctuation, 0))
        )

    def test_one_time_read_routes_text_by_detected_character(self):
        voice_router = Mock()
        image = Image.new("RGB", (300, 100))
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(image, Path("capture.png")),
            ),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                return_value=OCRResult("Lucy", "Hello.", 95.0, "balanced", 1),
            ),
            redirect_stdout(io.StringIO()),
        ):
            read_dialog(voice_router, Path("captures"))

        voice_router.speak.assert_called_once_with("Lucy", "Hello.")

    def test_live_chunk_routes_text_by_detected_character(self):
        voice_router = Mock()
        prepared = PreparedPlayback(object(), None, None, None, "test")
        voice_router.prepare_playback.return_value = prepared
        voice_router.play_prepared.return_value = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            1.0,
        )

        with redirect_stdout(io.StringIO()):
            speak_live_chunk(
                voice_router,
                SpeechChunk(1, "Regulus", "Rock and roll!"),
            )

        voice_router.prepare_playback.assert_called_once_with(
            "Regulus", "Rock and roll!"
        )
        voice_router.play_prepared.assert_called_once_with(
            prepared,
            playback_guard=None,
        )
        voice_router.speak.assert_not_called()

    def test_live_chunk_passes_stale_playback_guard(self):
        voice_router = Mock()
        prepared = PreparedPlayback(object(), None, None, None, "test")
        voice_router.prepare_playback.return_value = prepared
        playback_guard = Mock(return_value=True)
        voice_router.play_prepared.return_value = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            1.0,
        )

        with redirect_stdout(io.StringIO()):
            speak_live_chunk(
                voice_router,
                SpeechChunk(2, "Regulus", "Still current."),
                playback_guard,
            )

        voice_router.prepare_playback.assert_called_once_with(
            "Regulus", "Still current."
        )
        voice_router.play_prepared.assert_called_once_with(
            voice_router.prepare_playback.return_value,
            playback_guard=playback_guard,
        )
        voice_router.speak.assert_not_called()

    def test_one_time_read_can_enqueue_speech_in_shared_queue(self):
        voice_router = Mock()
        speech_handler = Mock()
        image = Image.new("RGB", (300, 100))
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(image, Path("capture.png")),
            ),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                return_value=OCRResult("Lucy", "Hello.", 95.0, "balanced", 1),
            ),
            redirect_stdout(io.StringIO()),
        ):
            read_dialog(
                voice_router,
                Path("captures"),
                speech_handler=speech_handler,
            )

        speech_handler.assert_called_once_with("Lucy", "Hello.")
        voice_router.speak.assert_not_called()

    def test_capture_failure_identifies_screen_capture_stage(self):
        with patch.object(
            DisplayCaptureTarget,
            "capture_native",
            side_effect=CaptureError("display unavailable"),
        ):
            with self.assertRaisesRegex(ScreenCaptureError, "display unavailable"):
                capture_dialog(save_screenshot=False)

    def test_capture_creates_configured_directory_and_saves_rgb_image(self):
        frame = native_frame(
            Image.new("RGB", (100, 100), "navy"), window_id=None, pid=None
        )
        with TemporaryDirectory() as temporary_directory:
            screenshot_directory = Path(temporary_directory) / "nested"
            with patch.object(
                DisplayCaptureTarget, "capture_native", return_value=frame
            ) as capture:
                image, output = capture_dialog(
                    screenshot_directory, region=DialogRegion(0.1, 0.6, 0.8, 0.3)
                )
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (80, 30))
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 128))
            self.assertEqual(output.parent, screenshot_directory)
            self.assertTrue(output.is_file())
            capture.assert_called_once_with(keep_open=False, cancel=None)

    def test_capture_crops_selected_native_content_without_desktop_coordinates(self):
        image = Image.new("RGB", (220, 120), "red")
        image.paste("navy", (10, 10, 210, 110))
        frame = native_frame(
            image, content_rect=(10, 10, 200, 100), desktop_bounds=(-300, 700, 100, 50)
        )
        target = WindowCaptureTarget("Selected game", Mock())
        target.last_window = WindowInfo(100, "Selected game", 42)
        cancel = Event()
        with TemporaryDirectory() as directory:
            with patch.object(target, "capture_native", return_value=frame) as capture:
                result, _output = capture_dialog(
                    directory,
                    capture_target=target,
                    cancel=cancel,
                    region=DialogRegion(0.1, 0.6, 0.8, 0.3),
                )
        self.assertEqual(result.size, (160, 30))
        self.assertEqual(result.getcolors(), [(4800, (0, 0, 128))])
        capture.assert_called_once_with(keep_open=False, cancel=cancel)
        target.backend.get_client_geometry.assert_not_called()

    def test_capture_without_saving_does_not_create_screenshot_directory(self):
        frame = native_frame(Image.new("RGB", (100, 100)), window_id=None, pid=None)
        with TemporaryDirectory() as temporary_directory:
            blocked = Path(temporary_directory) / "not-a-directory"
            blocked.write_text("existing file")
            with patch.object(
                DisplayCaptureTarget, "capture_native", return_value=frame
            ):
                image, output = capture_dialog(
                    blocked / "screenshots",
                    save_screenshot=False,
                    region=DialogRegion(0.1, 0.6, 0.8, 0.3),
                )
            self.assertEqual(image.size, (80, 30))
            self.assertIsNone(output)
            self.assertEqual(blocked.read_text(), "existing file")

    def test_ocr_failure_identifies_tesseract_stage(self):
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result",
            side_effect=RuntimeError("tesseract unavailable"),
        ):
            with self.assertRaisesRegex(OCRError, "tesseract unavailable"):
                recognize_screenshot(object())

    def test_recognition_accepts_a_pluggable_ocr_backend(self):
        backend = Mock()
        backend.recognize.return_value = OCRResult(
            "Marcus",
            "Backend result.",
            95.0,
            "custom",
            1,
        )
        image = object()

        result = recognize_screenshot_result(
            image,
            ocr_language="eng+jpn",
            ocr_backend=backend,
        )

        self.assertEqual(result.text, "Backend result.")
        backend.recognize.assert_called_once_with(
            image,
            None,
            minimum_confidence=60.0,
            language="eng+jpn",
        )

    def test_one_time_read_rejects_uncertain_ocr(self):
        result = OCRResult("Marcus", "Garbled text", 32.0, "balanced", 3)
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result", return_value=result
        ):
            with self.assertRaisesRegex(OCRUncertainError, "32%"):
                recognize_screenshot(object(), minimum_confidence=60)

    def test_live_read_withholds_uncertain_text_and_reports_confidence(self):
        result = OCRResult("Marcus", "Garbled text", 42.0, "balanced", 3)
        uncertain_handler = Mock()
        uncertain_frame_recorder = Mock()
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result", return_value=result
            ),
        ):
            snapshot = read_live_snapshot(
                Path("captures"),
                minimum_confidence=60,
                uncertain_handler=uncertain_handler,
                uncertain_frame_recorder=uncertain_frame_recorder,
            )

        self.assertEqual(snapshot, (None, ""))
        uncertain_handler.assert_called_once_with(result, 60)
        uncertain_frame_recorder.record.assert_called_once_with(
            ANY,
            result,
            60,
        )

    def test_live_read_resets_diagnostic_deduplication_after_confident_text(self):
        result = OCRResult("Marcus", "Reliable text", 92.0, "balanced", 1)
        recorder = Mock()
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result", return_value=result
            ),
        ):
            snapshot = read_live_snapshot(
                Path("captures"),
                uncertain_frame_recorder=recorder,
            )

        self.assertEqual(snapshot, ("Marcus", "Reliable text"))
        recorder.reset.assert_called_once_with()

    def test_runtime_failures_are_reported_by_stage(self):
        failures = [
            (ScreenCaptureError("no display"), "Screen capture failed: no display"),
            (OCRError("ocr crashed"), "Tesseract OCR failed: ocr crashed"),
            (
                TTSSynthesisError("model crashed"),
                "TTS model or synthesis failed: model crashed",
            ),
            (
                AudioPlaybackError("device lost"),
                "Audio playback failed: device lost",
            ),
        ]

        for error, expected_message in failures:
            with self.subTest(error=error):
                errors = io.StringIO()
                with (
                    redirect_stderr(errors),
                    patch("vntts.dialog_capture.read_dialog", side_effect=error),
                ):
                    read_dialog_safely(Mock(), Path("captures"))

                self.assertEqual(errors.getvalue().strip(), expected_message)

    def test_scheduler_allows_retry_after_failed_job_finishes(self):
        executor = Mock()
        failed_job = Mock()
        failed_job.done.return_value = True
        retry_job = Mock()
        executor.submit.side_effect = [failed_job, retry_job]
        tts = Mock()
        screenshot_directory = Path("captures")
        schedule_dialog_read = create_dialog_read_scheduler(
            executor,
            tts,
            screenshot_directory,
        )

        schedule_dialog_read()
        schedule_dialog_read()

        self.assertEqual(executor.submit.call_count, 2)
        first, retry = executor.submit.call_args_list
        self.assertTrue(first.args[1].cancelled())
        self.assertFalse(retry.args[1].cancelled())
        run, *args = retry.args
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ) as capture,
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                return_value=OCRResult("Ada", "Retry.", 98, "test", 1),
            ) as ocr,
            redirect_stdout(io.StringIO()),
        ):
            run(*args, **retry.kwargs)
        self.assertEqual(capture.call_args.args[0], screenshot_directory)
        self.assertFalse(capture.call_args.kwargs["save_screenshot"])
        self.assertIs(ocr.call_args.args[1], tts.registry)
        self.assertTrue(ocr.call_args.kwargs["diagnose_missing_sparse_model"])
        tts.speak.assert_called_once_with("Ada", "Retry.")

    def test_one_shot_without_capture_evidence_does_not_reuse_diagnostics(self):
        from tests.test_dialog_capture import glyph_frame
        from vntts.reading.live import LiveDialogReader

        controller = AppController(AppSettings(), tts_factory=Mock())
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        old = glyph_frame("old")
        fresh = glyph_frame("new")
        reader.frames.latest = reader.frames.observed = FrameSnapshot(old)
        controller.live_reader = reader
        controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(fresh.image, character="Name", text="new", capture_ms=1)
        )
        controller.dialogues.observe = Mock(return_value=False)
        self.assertFalse(controller.dialogues.enqueue("Name", "new"))
        self.assertIsNone(reader.frames.observed.frame)
        self.assertIs(reader.frames.latest.frame, old)

    def test_cancelled_one_time_read_stays_pending_until_its_worker_drains(self):
        future = Future()
        future.set_running_or_notify_cancel()
        executor = Mock()
        executor.submit.return_value = future
        schedule = create_dialog_read_scheduler(
            executor, Mock(), Path("captures"), speech_handler=Mock()
        )
        self.assertTrue(schedule())
        schedule.cancel()
        self.assertFalse(schedule.is_running)
        self.assertTrue(schedule.has_pending_work)
        with self.assertRaises(TimeoutError):
            schedule.wait(0.001)
        future.set_result(None)
        schedule.wait(0.1)
        self.assertFalse(schedule.has_pending_work)

    def test_cancelled_one_time_read_drops_late_ocr_speech(self):
        executor = Mock()
        future = Future()
        future.set_running_or_notify_cancel()
        executor.submit.return_value = future
        speech_handler = Mock()
        schedule = create_dialog_read_scheduler(
            executor, Mock(), Path("captures"), speech_handler=speech_handler
        )

        self.assertTrue(schedule())
        self.assertTrue(schedule.is_running)
        self.assertTrue(schedule.cancel())
        self.assertFalse(schedule.is_running)
        executor.submit.call_args.args[1].deliver("Alice", "Late dialogue")

        speech_handler.assert_not_called()

    def test_scheduler_rejects_one_time_read_while_live_mode_is_active(self):
        executor = Mock()
        live_reader = Mock(is_running=True)
        output = io.StringIO()
        schedule_dialog_read = create_dialog_read_scheduler(
            executor,
            Mock(),
            Path("captures"),
            live_reader=live_reader,
        )

        with redirect_stdout(output):
            schedule_dialog_read()

        executor.submit.assert_not_called()
        self.assertIn("Stop live reading", output.getvalue())

    def test_screenshot_directory_is_configurable(self):
        with patch.dict(
            "os.environ",
            {"VNTTS_SCREENSHOT_DIR": "custom/captures"},
        ):
            self.assertEqual(
                get_screenshot_directory(),
                Path("custom/captures"),
            )

    def test_screenshot_names_do_not_collide_within_one_second(self):
        first_id = Mock(hex="first")
        second_id = Mock(hex="second")
        timestamp = Mock()
        timestamp.strftime.return_value = "2026-08-08-12-00-00"

        with (
            patch("vntts.capture.screenshot.datetime") as datetime_module,
            patch("vntts.capture.screenshot.uuid4", side_effect=[first_id, second_id]),
        ):
            datetime_module.now.return_value = timestamp
            first = create_screenshot_path(Path("captures"))
            second = create_screenshot_path(Path("captures"))

        self.assertEqual(
            first,
            Path("captures/dialog-2026-08-08-12-00-00-first.png"),
        )
        self.assertEqual(
            second,
            Path("captures/dialog-2026-08-08-12-00-00-second.png"),
        )
        self.assertNotEqual(first, second)

    def test_initialize_tts_reports_loading_progress(self):
        tts = object()
        tts_factory = Mock(return_value=tts)
        output = io.StringIO()

        with redirect_stdout(output):
            result = initialize_tts(tts_factory)

        self.assertIs(result, tts)
        tts_factory.assert_called_once_with()
        self.assertEqual(
            output.getvalue().splitlines(),
            ["Loading TTS model...", "TTS model loaded"],
        )

    def test_tts_configuration_is_read_from_environment(self):
        with patch.dict(
            "os.environ",
            {
                "VNTTS_TTS_MODEL": "xtts",
                "VNTTS_TTS_SPEAKER": "reverse-1999-lucy",
                "VNTTS_TTS_LANGUAGE": "en",
                "VNTTS_TTS_SPEAKER_WAV": "/path/to/lucy.ogg",
            },
            clear=True,
        ):
            self.assertEqual(
                get_tts_configuration(),
                {
                    "model_name": "xtts",
                    "speaker": "reverse-1999-lucy",
                    "language": "en",
                    "speaker_wav": "/path/to/lucy.ogg",
                },
            )

    def test_initialize_tts_passes_environment_configuration(self):
        tts = object()
        tts_factory = Mock(return_value=tts)

        with (
            patch.dict(
                "os.environ",
                {
                    "VNTTS_TTS_MODEL": "xtts",
                    "VNTTS_TTS_SPEAKER": "reverse-1999-lucy",
                    "VNTTS_TTS_LANGUAGE": "en",
                },
                clear=True,
            ),
            redirect_stdout(io.StringIO()),
        ):
            result = initialize_tts(tts_factory)

        self.assertIs(result, tts)
        tts_factory.assert_called_once_with(
            model_name="xtts",
            speaker="reverse-1999-lucy",
            language="en",
        )

    def test_tts_profile_is_read_from_environment(self):
        with patch.dict(
            "os.environ",
            {"VNTTS_TTS_PROFILE": "expressive"},
            clear=True,
        ):
            configuration = get_tts_configuration()

        self.assertEqual(configuration["synthesis_options"]["temperature"], 0.95)
        self.assertFalse(configuration["synthesis_options"]["split_sentences"])

    def test_saved_speech_controls_configure_synthesis_and_playback(self):
        configuration = get_tts_configuration(
            AppSettings(
                speech_backend="coqui-xtts",
                tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
                output_volume_percent=65,
                speech_rate_percent=115,
            )
        )

        self.assertEqual(configuration["volume"], 0.65)
        self.assertEqual(configuration["synthesis_options"]["speed"], 1.15)

    def test_xtts_configuration_requires_an_explicit_model(self):
        with self.assertRaisesRegex(ValueError, "requires a configured model"):
            get_tts_configuration(AppSettings(speech_backend="coqui-xtts"))

        factory = Mock()
        errors = []
        controller = AppController(
            AppSettings(speech_backend="coqui-xtts"),
            tts_factory=factory,
            error_handler=errors.append,
            model_asset_manager_factory=Mock(return_value=Mock()),
        )
        self.assertFalse(controller.start())
        factory.assert_not_called()
        self.assertIn("requires a configured model", str(errors[0]))
        controller.shutdown()

    def test_xtts_profile_applies_to_custom_model_path(self):
        configuration = get_tts_configuration(
            AppSettings(
                speech_backend="coqui-xtts",
                tts_model="/models/current",
                tts_profile="expressive",
                speech_rate_percent=115,
            )
        )

        self.assertEqual(configuration["model_name"], "/models/current")
        self.assertEqual(configuration["synthesis_options"]["temperature"], 0.95)
        self.assertEqual(configuration["synthesis_options"]["speed"], 1.15)

    def test_invalid_tts_profile_uses_stable_profile(self):
        errors = io.StringIO()
        with (
            patch.dict(
                "os.environ",
                {"VNTTS_TTS_PROFILE": "robot"},
                clear=True,
            ),
            redirect_stderr(errors),
        ):
            configuration = get_tts_configuration()

        self.assertEqual(configuration["synthesis_options"]["temperature"], 0.70)
        self.assertIn("Using 'stable'", errors.getvalue())

    def test_saved_profile_fallback_keeps_speed_local_to_each_configuration(self):
        errors = io.StringIO()
        settings = AppSettings(
            speech_backend="coqui-xtts", tts_model="custom-xtts", tts_profile="robot"
        )
        with redirect_stderr(errors):
            first = get_tts_configuration(settings.updated(speech_rate_percent=115))
            first["synthesis_options"]["temperature"] = 0
            second = get_tts_configuration(settings)

        self.assertEqual(second["synthesis_options"]["temperature"], 0.70)
        self.assertEqual(second["synthesis_options"]["speed"], 1.0)
        self.assertEqual(errors.getvalue().count("Using 'stable'"), 2)
        self.assertEqual(
            get_tts_configuration(AppSettings(tts_profile="robot"))[
                "synthesis_options"
            ],
            {"speed": 1.0},
        )

    def test_voice_router_uses_configured_narrator(self):
        tts = Mock()
        with patch.dict(
            "os.environ",
            {"VNTTS_NARRATOR_SPEAKER": "Claribel Dervla"},
            clear=True,
        ):
            voice_router = initialize_voice_router(tts)

        self.assertIs(voice_router.tts, tts)
        self.assertEqual(voice_router.narrator_speaker, "Claribel Dervla")

    def test_voice_router_uses_discovered_local_voice_pack(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference = root / "fatutu.ogg"
            reference.write_bytes(b"voice")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Fatutu",
                                "speaker": "reverse-1999-fatutu-v2",
                                "reference": reference.name,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with patch(
                "vntts.runtime_config.find_default_voice_manifest",
                return_value=manifest,
            ):
                voice_router = initialize_voice_router(Mock(), AppSettings())

        self.assertEqual(
            voice_router.registry.resolve("Fatutu").speaker,
            "reverse-1999-fatutu-v2",
        )

    def test_main_reports_tts_failure_without_starting_listener(self):
        tts_factory = Mock(side_effect=RuntimeError("model unavailable"))
        output = io.StringIO()
        errors = io.StringIO()

        with (
            redirect_stdout(output),
            redirect_stderr(errors),
            patch(
                "vntts.main.load_app_settings",
                return_value=AppSettings(
                    speech_backend="coqui-xtts",
                    tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
                ),
            ),
            patch("vntts.main.listen_for_hotkeys") as listen_for_hotkeys,
        ):
            result = main(tts_factory)

        self.assertEqual(result, 1)
        self.assertEqual(output.getvalue(), "Loading TTS model...\n")
        self.assertIn(
            "Unable to initialize TTS engine: model unavailable",
            errors.getvalue(),
        )
        listen_for_hotkeys.assert_not_called()

    def test_live_configuration_is_read_from_environment(self):
        with patch.dict(
            "os.environ",
            {
                "VNTTS_LIVE_INTERVAL_MS": "150",
                "VNTTS_LIVE_STABILITY_FRAMES": "3",
                "VNTTS_LIVE_IDLE_FLUSH_MS": "600",
                "VNTTS_LIVE_MIN_CHUNK_CHARACTERS": "12",
            },
            clear=True,
        ):
            self.assertEqual(
                get_live_configuration(),
                {
                    "interval_seconds": 0.15,
                    "tracker_options": {
                        "stability_frames": 3,
                        "idle_flush_seconds": 0.6,
                        "min_chunk_characters": 12,
                    },
                },
            )

    def test_invalid_live_configuration_uses_defaults(self):
        output = io.StringIO()
        with (
            patch.dict(
                "os.environ",
                {
                    "VNTTS_LIVE_INTERVAL_MS": "bad",
                    "VNTTS_LIVE_STABILITY_FRAMES": "1",
                },
                clear=True,
            ),
            redirect_stdout(output),
        ):
            configuration = get_live_configuration()

        self.assertEqual(configuration["interval_seconds"], 0.2)
        self.assertEqual(configuration["tracker_options"]["stability_frames"], 2)
        self.assertIn("Invalid VNTTS_LIVE_INTERVAL_MS", output.getvalue())
        self.assertIn("Invalid VNTTS_LIVE_STABILITY_FRAMES", output.getvalue())

    def test_saved_live_configuration_ignores_unapplied_environment(self):
        settings = AppSettings(
            live_interval_ms=175,
            live_idle_flush_ms=625,
            live_stability_frames=4,
            live_min_chunk_characters=13,
        )
        with patch.dict("os.environ", {"VNTTS_LIVE_INTERVAL_MS": "bad"}):
            self.assertEqual(
                get_live_configuration(settings),
                {
                    "interval_seconds": 0.175,
                    "tracker_options": {
                        "stability_frames": 4,
                        "idle_flush_seconds": 0.625,
                        "min_chunk_characters": 13,
                    },
                },
            )

    def test_artifact_audio_policy_waits_for_one_exact_complete_dialogue(self):
        routed = AppController(AppSettings(audio_source_policy="prefer-generated"))
        live = AppController(AppSettings(audio_source_policy="live-tts-only"))

        self.assertTrue(
            routed.runtime_settings.live_configuration()["tracker_options"][
                "complete_dialogue_only"
            ]
        )
        self.assertFalse(
            live.runtime_settings.live_configuration()["tracker_options"][
                "complete_dialogue_only"
            ]
        )

    def test_live_only_with_originals_waits_for_complete_typewriter_dialogue(self):
        text = "Go. The complete original dialogue takes time to appear."
        controller = AppController(
            AppSettings(audio_source_policy="live-tts-only"),
            dialogue_matcher=DialogueMatcher(
                [
                    ChapterDialogue(
                        "game:1",
                        "1",
                        1,
                        "Ada",
                        text,
                        text_sha256(text),
                        source_audio_status="available",
                        source_audio_authoritative=True,
                        source_audio_completeness="full",
                        source_audio_duration_seconds=1.0,
                    )
                ]
            ),
        )
        options = controller.runtime_settings.live_configuration()["tracker_options"]
        self.assertTrue(options["complete_dialogue_only"])
        self.assertTrue(options["incomplete_dialogue_probe"]("Ada", text[:20]))
        self.assertTrue(options["incomplete_dialogue_probe"]("Ada", "Go."))

    def test_artifact_policy_expands_unique_indexed_prefix_before_routing(self):
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
        )
        live_backend = Mock(
            name="pocket-tts",
            capabilities=SpeechBackendCapabilities(True, True, False),
        )
        live_backend.name = "pocket-tts"
        library = Mock()
        wrapper = GeneratedAudioFallbackBackend(
            live_backend,
            library,
            controller.dialogue_matcher,
            audio_output=Mock(),
        )
        wrapper.reserve_generated_line_for_early_playback = Mock(return_value=True)
        controller.speech_backend = wrapper
        line = ChapterDialogue(
            "early", "chapter", 1, "Rhiannon", "The complete generated dialogue.", None
        )
        controller.dialogue_matcher.resolve_unique_prefix = Mock(return_value=line)

        configuration = controller.runtime_settings.live_configuration()
        resolver = configuration["tracker_options"]["early_dialogue_resolver"]

        self.assertEqual(
            resolver("Rhiannon", "The complete generated"),
            line,
        )
        controller.dialogue_matcher.resolve_unique_prefix.assert_called_once_with(
            "Rhiannon",
            "The complete generated",
            prefer_synthesis=True,
        )
        wrapper.reserve_generated_line_for_early_playback.assert_called_once_with(line)

    def test_artifact_policy_does_not_expand_prefix_without_verified_wav(self):
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
        )
        live_backend = Mock(
            name="pocket-tts",
            capabilities=SpeechBackendCapabilities(True, True, False),
        )
        live_backend.name = "pocket-tts"
        wrapper = GeneratedAudioFallbackBackend(
            live_backend,
            Mock(),
            controller.dialogue_matcher,
            audio_output=Mock(),
        )
        line = ChapterDialogue(
            "early", "chapter", 1, "Rhiannon", "The complete generated dialogue.", None
        )
        controller.dialogue_matcher.resolve_unique_prefix = Mock(return_value=line)
        wrapper.reserve_generated_line_for_early_playback = Mock(return_value=False)
        controller.speech_backend = wrapper

        resolver = controller.runtime_settings.live_configuration()["tracker_options"][
            "early_dialogue_resolver"
        ]

        self.assertIsNone(resolver("Rhiannon", "The complete generated"))

    def test_unique_story_text_recovers_ocr_lost_speaker_before_routing(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.dialogue_matcher.canonical_speaker = Mock(return_value="Narrator")
        controller.dialogue_matcher.resolve_unique_prefix_by_text = Mock(
            return_value=SimpleNamespace(speaker="Hotelier")
        )

        character = controller.recognition.canonical_character(
            "Narrator",
            "You know, we once had a guest who insisted on bringing his horse",
        )

        self.assertEqual(character, "Hotelier")

    def test_corrected_nameplate_reaches_generated_route(self):
        full = "You know, we once had a guest who insisted on bringing his horse."
        partial = "You know, we once had a guest"
        line = ChapterDialogue(
            "line-1", "chapter-1", 1, "Hotelier", full, text_sha256(full)
        )
        matcher = DialogueMatcher((line,))
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller._offer_unknown_speaker_mapping = Mock(return_value=False)
        controller.voice_warmup.observe = Mock()
        live_backend = Mock(
            name="live-test",
            capabilities=SpeechBackendCapabilities(True, False, True),
        )
        library = Mock(runtime_progress=False)
        library.find_audio_event_omission.return_value = None
        library.find_with_preflight.return_value = (
            PreparedGeneratedAudio(
                line.line_id, line.text_sha256, np.zeros(1, dtype=np.float32), 24_000
            ),
            "generated-audio-entry-ready",
        )
        backend = GeneratedAudioFallbackBackend(
            live_backend, library, matcher, audio_output=Mock()
        )
        controller.speech_backend = backend
        tracker = IncrementalDialogTracker(
            **controller.runtime_settings.live_configuration()["tracker_options"]
        )

        observation = controller.dialogues.observe("Hoteller", partial)
        self.assertEqual(observation, ("Hotelier", partial))
        tracker.observe(*observation)
        chunks = tracker.observe(*observation)

        self.assertEqual(
            [(chunk.character, chunk.text) for chunk in chunks],
            [("Hotelier", full)],
        )
        route = backend.prepare_route(chunks[0].character, chunks[0].text)
        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.trace.line_id, line.line_id)
        live_backend.prepare_playback.assert_not_called()

    def test_early_generated_prefix_waits_for_unprepared_ambiguous_line(self):
        prefix = "The long shared introduction goes "
        first_text = prefix + "left."
        second_text = prefix + "right."
        first = ChapterDialogue(
            "line-1", "chapter-1", 1, "Hotelier", first_text, text_sha256(first_text)
        )
        second = ChapterDialogue(
            "line-2", "chapter-1", 2, "Hotelier", second_text, text_sha256(second_text)
        )
        matcher = DialogueMatcher((first, second))
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        live_backend = Mock(
            name="live-test",
            capabilities=SpeechBackendCapabilities(True, False, True),
        )
        backend = GeneratedAudioFallbackBackend(
            live_backend, Mock(), matcher, audio_output=Mock()
        )
        backend.reserve_generated_line_for_early_playback = Mock(
            side_effect=lambda line: line == first
        )
        controller.speech_backend = backend

        self.assertIsNone(
            controller.recognition.resolve_early_dialogue("Hotelier", prefix)
        )
        backend.reserve_generated_line_for_early_playback.assert_not_called()

    def test_controller_can_skip_startup_voice_warmup(self):
        tts = Mock()
        voice_router = Mock()
        statuses = []
        with (
            patch(
                "vntts.controller.initialize_voice_router", return_value=voice_router
            ),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(
                    speech_backend="coqui-xtts",
                    tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
                    warm_up_voices=False,
                ),
                tts_factory=Mock(return_value=tts),
                status_handler=statuses.append,
            )

            self.assertTrue(controller.start())

        voice_router.warm_up.assert_not_called()
        self.assertTrue(any("voice warm-up skipped" in status for status in statuses))
        controller.shutdown()

    def test_controller_loads_only_chatterbox_when_selected(self):
        backend = Mock()
        backend.registry = Mock()
        backend.narrator_speaker = "Chatterbox default"
        backend.capabilities.concurrent_prepare_and_play = False
        backend_factory = Mock(return_value=backend)
        tts_factory = Mock()
        model_assets = Mock()
        registry = CharacterVoiceRegistry()
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch(
                "vntts.controller.LiveDialogReader", return_value=Mock()
            ) as live_reader_factory,
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(speech_backend="chatterbox-nano"),
                tts_factory=tts_factory,
                chatterbox_backend_factory=backend_factory,
                model_asset_manager_factory=Mock(return_value=model_assets),
            )

            self.assertTrue(controller.start())

        tts_factory.assert_not_called()
        model_assets.configure_environment.assert_not_called()
        model_assets.configure_huggingface_environment.assert_called_once_with()
        backend_factory.assert_called_once_with(
            registry,
            narrator_reference=None,
            volume=1.0,
        )
        self.assertIs(controller.tts, backend)
        self.assertIs(controller.voice_router, backend)
        self.assertIs(controller.speech_backend, backend)
        self.assertEqual(
            live_reader_factory.call_args.kwargs["max_speech_jobs"],
            1,
        )
        controller.shutdown()

    @staticmethod
    def _prepared_discovery_factory(library, matcher=None):
        snapshot = Mock()
        snapshot.sources = (Mock(),) if library is not None else ()
        snapshot.catalogs = ()
        snapshot.store = (matcher or DialogueMatcher()).store
        snapshot.for_settings.return_value = snapshot
        snapshot.library_for.return_value = library
        return Mock(return_value=snapshot)

    @staticmethod
    def _prepared_reading_fixture(root, scenario):
        import hashlib
        import wave

        from vntts_artifacts.generated_audio import write_generated_audio_manifest

        audio = root / "line.wav"
        with wave.open(str(audio), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(24_000)
            output.writeframes(b"\x00\x00\x00\x20\x00\xe0\x00\x00")
        manifest = root / "generated.json"
        write_generated_audio_manifest(
            manifest,
            {},
            [
                {
                    "line_id": "game:1",
                    "text_sha256": text_sha256("Hello."),
                    "audio": "line.wav",
                    "audio_format": "wav-pcm16-mono",
                    "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                    "sample_rate": 24_000,
                    "sample_count": 4,
                }
            ],
        )
        if scenario == "corrupt":
            audio.write_bytes(b"corrupt")
        line = ChapterDialogue(
            "game:1", "1", 1, "Narrator", "Hello.", text_sha256("Hello.")
        )
        if scenario == "original":
            line = replace(
                line,
                source_audio_status="available",
                source_audio_authoritative=True,
                source_audio_completeness="full",
                source_audio_duration_seconds=0.001,
                source_audio_id="cue-1",
            )
        return manifest, line

    def test_setup_uses_prepared_audio_without_initializing_any_live_engine(self):
        from tests.audio.output_fixtures import FakeAudioOutput

        for engine in ("pocket-tts", "coqui-xtts", "moss-tts"):
            for scenario in ("generated", "original"):
                with (
                    self.subTest(engine=engine, scenario=scenario),
                    TemporaryDirectory() as directory,
                ):
                    manifest, line = self._prepared_reading_fixture(
                        Path(directory), scenario
                    )
                    device = FakeAudioOutput()
                    live_factory = Mock(
                        side_effect=AssertionError("Unrelated model loaded")
                    )
                    matcher = DialogueMatcher((line,))
                    controller = AppController(
                        AppSettings(
                            speech_backend=engine,
                            story_index="bound-story.jsonl",
                            generated_audio_manifest=str(manifest),
                            audio_source_policy="prefer-generated",
                        ),
                        tts_factory=live_factory,
                        pocket_backend_factory=live_factory,
                        moss_backend_factory=live_factory,
                        dialogue_matcher=matcher,
                        prepared_audio_discovery_factory=self._prepared_discovery_factory(
                            GeneratedAudioLibrary.load_optional(manifest), matcher
                        ),
                        generated_audio_backend_factory=lambda *args, **options: (
                            GeneratedAudioFallbackBackend(
                                *args, audio_output=device, **options
                            )
                        ),
                    )
                    prepare_live = Mock(
                        side_effect=AssertionError("Live initialization requested")
                    )
                    with patch(
                        "vntts.dialog_capture.analyze_dialog_snapshot",
                        return_value=(
                            None,
                            None,
                            OCRResult("Narrator", "Hello.", 95.0, "balanced", 1),
                        ),
                    ):
                        self.assertEqual(
                            controller.test_current_dialog(prepare_live=prepare_live),
                            ("Narrator", "Hello."),
                        )
                    live_factory.assert_not_called()
                    prepare_live.assert_not_called()
                    self.assertFalse(controller.is_ready)
                    self.assertEqual(
                        controller.last_audio_route_trace.effective_source,
                        "game" if scenario == "original" else "generated",
                    )
                    self.assertEqual(
                        len(device.plays), 0 if scenario == "original" else 1
                    )

    def test_setup_unusable_recording_uses_only_the_selected_live_fallback(self):

        for scenario in (
            "missing",
            "corrupt",
            "stale",
            "override",
            "speed",
            "live-only",
        ):
            with self.subTest(scenario=scenario), TemporaryDirectory() as directory:
                root = Path(directory)
                manifest, line = self._prepared_reading_fixture(root, scenario)
                if scenario == "missing":
                    (root / "line.wav").unlink()
                if scenario == "stale":
                    line = replace(
                        line, text="Changed.", text_sha256=text_sha256("Changed.")
                    )
                matcher = DialogueMatcher((line,))
                controller = AppController(
                    AppSettings(
                        story_index="bound-story.jsonl",
                        generated_audio_manifest=str(manifest),
                        audio_source_policy="live-tts-only"
                        if scenario == "live-only"
                        else "prefer-generated",
                        force_live_narrator=scenario == "override",
                        speech_rate_percent=150 if scenario == "speed" else 100,
                    ),
                    tts_factory=Mock(),
                    dialogue_matcher=matcher,
                    prepared_audio_discovery_factory=self._prepared_discovery_factory(
                        GeneratedAudioLibrary.load_optional(manifest), matcher
                    ),
                )
                live = StubTypedPlaybackBackend()
                live.capabilities = SpeechBackendCapabilities(False, False, True)
                live.prepare_playback = Mock(wraps=live.prepare_playback)
                live.play_prepared = Mock(wraps=live.play_prepared)

                def prepare_live():
                    controller.speech_backend = live
                    controller.audio_routing.configure_backend()

                prepare = Mock(side_effect=prepare_live)
                with patch(
                    "vntts.dialog_capture.analyze_dialog_snapshot",
                    return_value=(
                        None,
                        None,
                        OCRResult("Narrator", line.text, 95.0, "balanced", 1),
                    ),
                ):
                    self.assertEqual(
                        controller.test_current_dialog(prepare_live=prepare),
                        ("Narrator", line.text),
                    )
                prepare.assert_called_once_with()
                live.prepare_playback.assert_called_once_with("Narrator", line.text)
                live.play_prepared.assert_called_once()
                if scenario not in {"live-only"}:
                    self.assertNotEqual(
                        controller.last_audio_route_trace.effective_source, "generated"
                    )
                    self.assertIsNotNone(
                        controller.last_audio_route_trace.fallback_reason
                    )

    def test_setup_requires_an_audible_ready_route(self):
        from tests.audio.output_fixtures import FakeAudioOutput
        from vntts.reading.audio_routes import (
            AudioEventOmissionRoute,
            PendingGeneratedAudioRoute,
        )

        controller = AppController(AppSettings())
        trace = AudioRouteTrace(
            None,
            "waiting-for-generation",
            "exact",
            None,
            None,
            "game:1",
            "generation-in-progress",
        )
        for route, message in (
            (
                PendingGeneratedAudioRoute(
                    "game:1", text_sha256("Hello."), "Hello.", "Narrator", trace
                ),
                "Finish offline preparation",
            ),
            (AudioEventOmissionRoute(Mock(), trace), "Show another line"),
        ):
            with self.subTest(route=type(route).__name__):
                backend = GeneratedAudioFallbackBackend(
                    None,
                    None,
                    controller.dialogue_matcher,
                    audio_output=FakeAudioOutput(),
                )
                backend.prepare_route = Mock(return_value=route)
                backend.play_route = Mock()
                prepare_live = Mock()
                with (
                    patch.object(
                        controller.audio_routing,
                        "create_backend",
                        return_value=backend,
                    ),
                    patch(
                        "vntts.dialog_capture.analyze_dialog_snapshot",
                        return_value=(
                            None,
                            None,
                            OCRResult("Narrator", "Hello.", 95.0, "balanced", 1),
                        ),
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, message):
                        controller.test_current_dialog(prepare_live=prepare_live)
                backend.play_route.assert_not_called()
                prepare_live.assert_not_called()

    def test_setup_corrupt_recording_and_unavailable_fallback_does_not_succeed(self):
        from tests.audio.output_fixtures import FakeAudioOutput

        with TemporaryDirectory() as directory:
            manifest, line = self._prepared_reading_fixture(Path(directory), "corrupt")
            device = FakeAudioOutput()
            controller = AppController(
                AppSettings(
                    story_index="bound-story.jsonl",
                    generated_audio_manifest=str(manifest),
                    audio_source_policy="prefer-generated",
                ),
                tts_factory=Mock(),
                dialogue_matcher=DialogueMatcher((line,)),
                generated_audio_backend_factory=lambda *args, **options: (
                    GeneratedAudioFallbackBackend(*args, audio_output=device, **options)
                ),
            )
            prepare_live = Mock(
                side_effect=TTSConfigurationError(
                    "Live fallback needs gated model access"
                )
            )
            with patch(
                "vntts.dialog_capture.analyze_dialog_snapshot",
                return_value=(
                    None,
                    None,
                    OCRResult("Narrator", line.text, 95.0, "balanced", 1),
                ),
            ):
                with self.assertRaisesRegex(
                    TTSConfigurationError, "gated model access"
                ):
                    controller.test_current_dialog(prepare_live=prepare_live)
            prepare_live.assert_called_once_with()
            self.assertFalse(controller.is_ready)
            self.assertEqual(device.plays, [])

    def test_setup_prepared_playback_failure_or_cancellation_is_not_success(self):
        from tests.audio.output_fixtures import FakeAudioOutput

        for scenario in ("failed", "cancelled", "cancel-before-play"):
            with self.subTest(scenario=scenario), TemporaryDirectory() as directory:
                manifest, line = self._prepared_reading_fixture(
                    Path(directory), "generated"
                )
                controller = AppController(
                    AppSettings(
                        story_index="bound-story.jsonl",
                        generated_audio_manifest=str(manifest),
                        audio_source_policy="prefer-generated",
                    ),
                    tts_factory=Mock(),
                    dialogue_matcher=DialogueMatcher((line,)),
                )
                backend = GeneratedAudioFallbackBackend(
                    None,
                    GeneratedAudioLibrary.load_optional(str(manifest)),
                    controller.dialogue_matcher,
                    audio_output=FakeAudioOutput(),
                )
                backend.play_route = Mock(
                    return_value=PlaybackOutcome(
                        PlaybackStatus.FAILED
                        if scenario == "failed"
                        else PlaybackStatus.INTERRUPTED,
                        1.0,
                        error="Output device disconnected"
                        if scenario == "failed"
                        else None,
                    )
                )
                if scenario == "cancel-before-play":
                    controller.shutdown_requested.set()
                prepare = Mock(side_effect=AssertionError("Unexpected fallback"))
                with (
                    patch.object(
                        controller.audio_routing,
                        "create_backend",
                        return_value=backend,
                    ),
                    patch(
                        "vntts.dialog_capture.analyze_dialog_snapshot",
                        return_value=(
                            None,
                            None,
                            OCRResult("Narrator", line.text, 95.0, "balanced", 1),
                        ),
                    ),
                ):
                    with self.assertRaisesRegex(
                        (RuntimeError, AudioPlaybackError),
                        "Output device disconnected|did not complete|cancelled",
                    ):
                        controller.test_current_dialog(prepare_live=prepare)
                prepare.assert_not_called()
                if scenario == "cancel-before-play":
                    backend.play_route.assert_not_called()

    @staticmethod
    def _blocked_startup_factory(entered, release, instances):
        from vntts.speech.worker.client import IsolatedSpeechBackend

        class BlockedBackend(IsolatedSpeechBackend):
            def _prepare_runtime(self, _cancellation):
                pass

            def _start_worker(self, *, cancellation=None):
                entered.set()
                if not release.wait(3):
                    raise AssertionError("Test failed to release model startup")
                if (
                    self._closed
                    or self._startup_cancelled()
                    or (cancellation is not None and cancellation())
                ):
                    raise TTSSynthesisError("Test model startup cancelled")

        def create(registry, **options):
            backend = BlockedBackend("pocket-tts", registry, **options)
            instances.append(backend)
            return backend

        return create

    def _finish_blocked_startup(self, controller, runtime, caller, release, instances):
        controller.request_shutdown()
        release.set()
        caller.join(3)
        controller.shutdown()
        runtime.shutdown()
        for instance in instances:
            startup = instance._startup
            if startup is not None:
                self.assertTrue(startup.finished.wait(3))
        self.assertFalse(caller.is_alive())

    def test_prepared_reading_starts_while_the_retained_fallback_model_is_loading(self):
        from tests.audio.output_fixtures import FakeAudioOutput
        from vntts.generated_audio import GeneratedAudioLibrary
        from vntts.speech.worker.factories import RetainedWorkerRuntime

        for scenario in (
            "generated",
            "original",
            "missing",
            "corrupt",
            "override",
            "speed",
            "live-only",
            "announcements",
        ):
            with self.subTest(scenario=scenario), TemporaryDirectory() as directory:
                root = Path(directory)
                manifest, line = self._prepared_reading_fixture(root, scenario)
                entered, release, finished = Event(), Event(), Event()
                statuses, results, errors, instances = [], [], [], []

                create = self._blocked_startup_factory(entered, release, instances)

                runtime = RetainedWorkerRuntime("pocket-tts", backend_factory=create)
                device = FakeAudioOutput()
                matcher = DialogueMatcher((line,))
                library = (
                    None
                    if scenario == "missing"
                    else GeneratedAudioLibrary.load_optional(manifest)
                )
                discovery_factory = self._prepared_discovery_factory(library, matcher)
                controller = AppController(
                    AppSettings(
                        speech_backend="pocket-tts",
                        story_index="bound-story.jsonl",
                        generated_audio_manifest=str(manifest),
                        audio_source_policy="live-tts-only"
                        if scenario == "live-only"
                        else "prefer-generated",
                        force_live_narrator=scenario == "override",
                        speech_rate_percent=150 if scenario == "speed" else 100,
                        warm_up_voices=True,
                        speaker_announcement_mode="all-speakers"
                        if scenario == "announcements"
                        else "narrator-fallback-roles",
                    ),
                    tts_factory=Mock(),
                    pocket_backend_factory=runtime,
                    dialogue_matcher=matcher,
                    model_asset_manager_factory=Mock(),
                    prepared_audio_discovery_factory=discovery_factory,
                    generated_audio_backend_factory=lambda *args, **options: (
                        GeneratedAudioFallbackBackend(
                            *args, audio_output=device, **options
                        )
                    ),
                    status_handler=statuses.append,
                    error_handler=errors.append,
                )

                controller.voice_registry_initializer = Mock(
                    return_value=CharacterVoiceRegistry()
                )
                controller.live_reader_factory = Mock()

                def start():
                    try:
                        results.append(controller.start())
                    finally:
                        finished.set()

                with (
                    patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
                    patch(
                        "vntts.controller.DialogReadScheduler",
                        return_value=Mock(),
                    ),
                ):
                    caller = Thread(target=start)
                    caller.start()
                    try:
                        self.assertTrue(entered.wait(1), errors)
                        if scenario in {"generated", "original", "corrupt", "speed"}:
                            self.assertTrue(finished.wait(1))
                            self.assertEqual(results, [True])
                            self.assertEqual(errors, [])
                            self.assertIsNotNone(controller.live_reader)
                            self.assertIsNone(instances[0].process)
                            self.assertFalse(release.is_set())
                            backend = controller.speech_backend
                            backend.set_live_mode_active(True)
                            route = backend.prepare_route(
                                "Narrator", "Hello.", line_id="game:1"
                            )
                            self.assertIsInstance(
                                route,
                                SourceAudioRoute
                                if scenario == "original"
                                else LiveTTSRoute
                                if scenario in {"corrupt", "speed"}
                                else GeneratedAudioRoute,
                            )
                            if scenario == "speed":
                                self.assertIn(
                                    "generated-audio-skipped-nondefault-speed",
                                    route.trace.fallback_reason,
                                )
                            if scenario not in {"corrupt", "speed"}:
                                outcome = backend.play_route(
                                    route, playback_guard=lambda: True
                                )
                                self.assertEqual(
                                    outcome.status, PlaybackStatus.COMPLETED
                                )
                            self.assertTrue(
                                any(
                                    "Prepared audio is ready" in status
                                    for status in statuses
                                )
                            )
                        else:
                            self.assertFalse(finished.is_set())
                            self.assertIsNone(controller.live_reader)
                            if scenario == "announcements":
                                self.assertIn(
                                    "Preparing speaker announcements before reading...",
                                    statuses,
                                )
                    finally:
                        self._finish_blocked_startup(
                            controller, runtime, caller, release, instances
                        )

    def test_controller_loads_only_pocket_tts_when_selected(self):
        backend = Mock()
        backend.registry = Mock()
        backend.narrator_speaker = "Pocket TTS default"
        backend.capabilities.concurrent_prepare_and_play = False
        pocket_factory = Mock(return_value=backend)
        chatterbox_factory = Mock()
        tts_factory = Mock()
        model_assets = Mock()
        registry = CharacterVoiceRegistry()
        statuses = []
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(speech_backend="pocket-tts"),
                tts_factory=tts_factory,
                chatterbox_backend_factory=chatterbox_factory,
                pocket_backend_factory=pocket_factory,
                model_asset_manager_factory=Mock(return_value=model_assets),
                status_handler=statuses.append,
            )

            self.assertTrue(controller.start())

        self.assertIn("Loading Pocket TTS...", statuses)
        tts_factory.assert_not_called()
        chatterbox_factory.assert_not_called()
        model_assets.configure_huggingface_environment.assert_called_once_with()
        pocket_factory.assert_called_once_with(
            registry,
            narrator_reference=None,
            volume=1.0,
        )
        self.assertIs(controller.speech_backend, backend)
        controller.shutdown()

    def test_isolated_worker_startup_receives_controller_cancellation(self):
        backend = Mock()
        backend.registry = Mock()
        backend.narrator_speaker = "Pocket TTS default"
        backend.capabilities.concurrent_prepare_and_play = False
        received = {}

        def pocket_factory(registry, **options):
            received["registry"] = registry
            received.update(options)
            return backend

        pocket_factory.supports_startup_cancellation = True
        pocket_factory.supports_startup_progress = True
        registry = CharacterVoiceRegistry()
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(speech_backend="pocket-tts"),
                pocket_backend_factory=pocket_factory,
                model_asset_manager_factory=Mock(),
            )

            self.assertTrue(controller.start())

        self.assertIs(received["registry"], registry)
        self.assertIs(received["startup_cancellation"], controller.shutdown_requested)
        self.assertIs(received["startup_progress"], controller.status_handler)
        self.assertNotIn("allow_gated_model_access", received)
        controller.shutdown()

    def test_requested_shutdown_prevents_backend_startup(self):
        backend_factory = Mock()
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            pocket_backend_factory=backend_factory,
            model_asset_manager_factory=Mock(),
        )
        controller.request_shutdown()

        self.assertFalse(controller.start())

        backend_factory.assert_not_called()

    def test_shutdown_uses_terminal_live_reader_guard(self):
        controller = AppController(AppSettings())
        reader = Mock()
        controller.live_reader = reader

        controller.shutdown()

        reader.shutdown.assert_called_once_with()
        reader.wait.assert_called_once_with(timeout_seconds=5.0)
        reader.stop.assert_not_called()
        reader.clear_queue.assert_not_called()

    def test_shutdown_returns_after_live_reader_timeout_with_blocked_worker(self):
        release = Event()
        worker_done = Event()
        backend_closed = Event()
        used_closed_backend = Event()
        errors = []
        controller = AppController(AppSettings(), error_handler=errors.append)
        backend = Mock()
        backend.shutdown.side_effect = backend_closed.set
        controller.tts = backend
        controller.speech_backend = backend
        reader = Mock()
        reader.wait.side_effect = TimeoutError("reader did not stop")
        controller.live_reader = reader

        def prepare_playback():
            if backend_closed.is_set():
                used_closed_backend.set()
            backend.prepare_playback("Ada", "Still preparing")
            worker_done.set()

        controller.speech_executor = start_blocked_worker(
            self, release, prepare_playback
        )
        finished = Event()
        shutdown_thread = Thread(
            target=lambda: (controller.shutdown(), finished.set()),
        )

        shutdown_thread.start()
        try:
            self.assertTrue(finished.wait(1))
            controller.shutdown()
            controller.prepare_startup()
            self.assertFalse(controller.start())
            self.assertTrue(controller.shutdown_requested.is_set())
            self.assertFalse(backend_closed.is_set())
        finally:
            release.set()
            shutdown_thread.join(1)

        self.assertTrue(worker_done.wait(1))
        self.assertTrue(backend_closed.wait(1))
        self.assertTrue(controller.shutdown_complete.wait(1))
        self.assertFalse(used_closed_backend.is_set())
        self.assertIsNone(controller.speech_executor)
        self.assertEqual(len(errors), 1)
        backend.shutdown.assert_called_once_with()
        controller.prepare_startup()
        self.assertFalse(controller.shutdown_requested.is_set())

    def test_shutdown_after_normal_restart_closes_new_backend(self):
        controller = AppController(AppSettings())
        original_backend = Mock()
        controller.tts = original_backend
        controller.shutdown()

        controller.prepare_startup()
        replacement_backend = Mock()
        controller.tts = replacement_backend
        controller.shutdown()

        original_backend.shutdown.assert_called_once_with()
        replacement_backend.shutdown.assert_called_once_with()

    def test_shutdown_waits_for_worker_when_live_reader_stops(self):
        release = Event()
        finished = Event()
        controller = AppController(AppSettings())
        controller.live_reader = Mock()
        controller.speech_executor = start_blocked_worker(self, release)
        shutdown_thread = Thread(
            target=lambda: (controller.shutdown(), finished.set()),
        )

        shutdown_thread.start()
        try:
            self.assertFalse(finished.wait(0.1))
        finally:
            release.set()
            shutdown_thread.join(1)

        self.assertTrue(finished.is_set())

    @pocket_model_readiness(True)
    def test_controller_uses_local_capability_without_forwarding_access_flag(self):
        backend = Mock()
        backend.registry = Mock()
        backend.narrator_speaker = "Pocket TTS default"
        backend.capabilities.concurrent_prepare_and_play = False
        pocket_factory = Mock(return_value=backend)
        registry = CharacterVoiceRegistry()
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(
                    speech_backend="pocket-tts",
                ),
                pocket_backend_factory=pocket_factory,
                model_asset_manager_factory=Mock(),
            )

            self.assertTrue(controller.start())

        self.assertNotIn("allow_gated_model_access", pocket_factory.call_args.kwargs)
        controller.shutdown()

    @pocket_model_readiness(True)
    def test_controller_uses_pack_narrator_reference(self):
        backend = Mock()
        backend.registry = Mock()
        backend.narrator_speaker = "Centurion"
        backend.capabilities.concurrent_prepare_and_play = False
        pocket_factory = Mock(return_value=backend)
        reference = Path("centurion.wav")
        registry = CharacterVoiceRegistry(
            (CharacterVoice("Narrator", "Centurion", references=(reference,)),)
        )
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(
                    speech_backend="pocket-tts",
                ),
                pocket_backend_factory=pocket_factory,
                model_asset_manager_factory=Mock(),
            )

            self.assertTrue(controller.start())

        self.assertEqual(
            pocket_factory.call_args.kwargs["narrator_reference"], reference
        )
        controller.shutdown()

    @pocket_model_readiness(True)
    def test_pocket_startup_ignores_unknown_saved_presets(self):
        with TemporaryDirectory() as temporary_directory:
            library = VoiceLibrary(Path(temporary_directory) / "library")
            library.select("Narrator", route="voice", source_id="preset:unknown")
            library.select("Ada", route="voice", source_id="preset:unknown")
            library.select("Marius", route="voice", source_id="preset:marius")
            backend = Mock()
            backend.registry = Mock()
            backend.capabilities.concurrent_prepare_and_play = False
            pocket_factory = Mock(return_value=backend)
            with (
                patch(
                    "vntts.runtime_config.find_default_voice_manifest",
                    return_value=None,
                ),
                patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
                patch("vntts.controller.LiveDialogReader", return_value=Mock()),
                patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
            ):
                controller = AppController(
                    AppSettings(
                        speech_backend="pocket-tts",
                    ),
                    voice_library=library,
                    pocket_backend_factory=pocket_factory,
                    model_asset_manager_factory=Mock(),
                )
                self.assertTrue(controller.start())
            registry = pocket_factory.call_args.args[0]
            self.assertIsNone(registry.resolve("Narrator"))
            self.assertIsNone(registry.resolve("Ada"))
            self.assertEqual(registry.resolve("Marius").speaker, "marius")
            self.assertIsNone(pocket_factory.call_args.kwargs["narrator_reference"])
            controller.shutdown()

    def test_pocket_without_cloning_ignores_offline_game_references(self):
        backend = Mock()
        backend.registry = Mock()
        backend.capabilities.concurrent_prepare_and_play = False
        registry = CharacterVoiceRegistry(
            (
                CharacterVoice(
                    "Narrator", "Centurion", references=(Path("centurion.wav"),)
                ),
                CharacterVoice("Ada", "Ada", references=(Path("ada.wav"),)),
            )
        )
        pocket_factory = Mock(return_value=backend)
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(
                    speech_backend="pocket-tts",
                    offline_speech_backend="moss-tts",
                ),
                pocket_backend_factory=pocket_factory,
                model_asset_manager_factory=Mock(),
            )
            self.assertTrue(controller.start())
        self.assertIsNone(registry.resolve("Narrator"))
        self.assertIsNone(registry.resolve("Ada"))
        self.assertIsNone(pocket_factory.call_args.kwargs["narrator_reference"])
        controller.shutdown()

    def test_controller_loads_moss_with_model_language_and_huggingface_cache(self):
        backend = Mock()
        backend.registry = Mock()
        backend.narrator_speaker = "MOSS reference voice"
        backend.capabilities.concurrent_prepare_and_play = False
        moss_factory = Mock(return_value=backend)
        tts_factory = Mock()
        model_assets = Mock()
        registry = CharacterVoiceRegistry()
        statuses = []
        with (
            patch("vntts.controller.initialize_voice_registry", return_value=registry),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(
                    speech_backend="moss-tts",
                    tts_model="local/moss-int8",
                    tts_language="en",
                    tts_speaker_wav="matilda.wav",
                ),
                tts_factory=tts_factory,
                moss_backend_factory=moss_factory,
                model_asset_manager_factory=Mock(return_value=model_assets),
                status_handler=statuses.append,
            )

            self.assertTrue(controller.start())

        self.assertIn("Loading MOSS-TTS...", statuses)
        tts_factory.assert_not_called()
        model_assets.configure_huggingface_environment.assert_called_once_with()
        moss_factory.assert_called_once_with(
            registry,
            narrator_reference="matilda.wav",
            volume=1.0,
            model_name="local/moss-int8",
            language="en",
            generation_profile="stable",
        )
        self.assertIs(controller.speech_backend, backend)
        controller.shutdown()

    def test_voice_warmup_failure_does_not_prevent_startup(self):
        tts = Mock()
        voice_router = Mock()
        voice_router.warm_up.side_effect = RuntimeError("invalid reference")
        statuses = []
        errors = []
        with (
            patch(
                "vntts.controller.initialize_voice_router", return_value=voice_router
            ),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                AppSettings(
                    warm_up_voices=True,
                    speech_backend="coqui-xtts",
                    tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
                ),
                tts_factory=Mock(return_value=tts),
                status_handler=statuses.append,
                error_handler=errors.append,
            )

            self.assertTrue(controller.start())

        self.assertEqual(errors, [voice_router.warm_up.side_effect])
        self.assertTrue(any("load on demand" in status for status in statuses))
        controller.shutdown()

    def test_main_connects_hotkeys_to_controller_and_shuts_it_down(self):
        settings = AppSettings(
            read_hotkey="<ctrl>+h",
            live_hotkey="<ctrl>+l",
        )
        controller = Mock(is_live_running=False)
        controller.start.return_value = True
        controller.live_reader.runtime_control_snapshot.return_value = {}

        with (
            patch("vntts.main.load_app_settings", return_value=settings),
            patch("vntts.main.AppController", return_value=controller),
            patch("vntts.main.listen_for_hotkeys") as listen_for_hotkeys,
        ):
            result = main()

        self.assertEqual(result, 0)
        self.fatal_capture.assert_called_once()
        args = listen_for_hotkeys.call_args.args
        self.assertEqual(args[:2], ("<ctrl>+h", "<ctrl>+l"))
        self.assertEqual(len(args), 4)
        args[2]()
        controller.read_once.assert_called_once_with()
        live_hotkey_callback = args[3]
        live_hotkey_callback()
        controller.toggle_live.assert_called_once_with()
        controller.is_live_running = True
        live_hotkey_callback()
        controller.emergency_stop.assert_called_once_with()
        controller.is_live_running = False
        controller.live_reader.runtime_control_snapshot.return_value = {
            "speaking": True
        }
        args[2]()
        controller.read_once.assert_called_once_with()
        live_hotkey_callback()
        self.assertEqual(controller.emergency_stop.call_count, 2)
        controller.live_reader.runtime_control_snapshot.return_value = {}
        controller.is_one_shot_read_running = True
        args[2]()
        controller.read_once.assert_called_once_with()
        live_hotkey_callback()
        self.assertEqual(controller.emergency_stop.call_count, 3)
        controller.shutdown.assert_called_once_with()

    def test_main_handles_keyboard_interrupt_without_traceback(self):
        settings = AppSettings()
        controller = Mock()
        controller.start.return_value = True
        errors = io.StringIO()

        with (
            redirect_stderr(errors),
            patch("vntts.main.load_app_settings", return_value=settings),
            patch("vntts.main.AppController", return_value=controller),
            patch(
                "vntts.main.listen_for_hotkeys",
                side_effect=KeyboardInterrupt,
            ),
        ):
            result = main()

        self.assertEqual(result, 130)
        self.assertEqual(errors.getvalue(), "")
        controller.shutdown.assert_called_once_with()

    def test_macos_listener_uses_native_hotkeys(self):
        callbacks = {"<cmd>+<insert>": Mock(), "<ctrl>+<shift>+l": Mock()}
        listener = Mock()
        interruption = KeyboardInterrupt()
        with (
            redirect_stdout(io.StringIO()),
            patch("vntts.main.sys.platform", "darwin"),
            patch("vntts.main.MacOSHotkeys", return_value=listener) as native,
            patch("vntts.main.keyboard.GlobalHotKeys") as pynput,
            patch("vntts.main._run_macos_event_loop", side_effect=interruption) as pump,
            self.assertRaises(KeyboardInterrupt) as caught,
        ):
            listen_for_hotkeys(*callbacks, *callbacks.values())
        native.assert_called_once_with(callbacks)
        pynput.assert_not_called()
        pump.assert_called_once_with(listener)
        self.assertIs(caught.exception, interruption)

    def test_macos_event_pump_dispatches_application_events_and_handles_interrupt(self):
        application = Mock()
        event = object()
        interruption = KeyboardInterrupt()
        application.nextEventMatchingMask_untilDate_inMode_dequeue_.side_effect = (
            event,
            None,
            interruption,
        )
        appkit = SimpleNamespace(
            NSApplication=Mock(sharedApplication=Mock(return_value=application)),
            NSApplicationActivationPolicyProhibited=2,
            NSEventMaskAny=0xFFFFFFFFFFFFFFFF,
        )
        foundation = SimpleNamespace(
            NSDate=Mock(), NSDefaultRunLoopMode="NSDefaultRunLoopMode"
        )
        objc = SimpleNamespace(autorelease_pool=lambda: nullcontext())
        listener = Mock()
        lifecycle = Mock()
        lifecycle.attach_mock(application.finishLaunching, "finish_launching")
        lifecycle.attach_mock(listener.start, "start")
        lifecycle.attach_mock(listener.stop, "stop")
        with (
            patch.dict(
                sys.modules,
                {"AppKit": appkit, "Foundation": foundation, "objc": objc},
            ),
            self.assertRaises(KeyboardInterrupt) as caught,
        ):
            _run_macos_event_loop(listener)
        listener.start.assert_called_once_with()
        listener.stop.assert_called_once_with()
        application.setActivationPolicy_.assert_called_once_with(2)
        application.finishLaunching.assert_called_once_with()
        application.sendEvent_.assert_called_once_with(event)
        self.assertEqual(
            lifecycle.mock_calls, [call.finish_launching(), call.start(), call.stop()]
        )
        foundation.NSDate.dateWithTimeIntervalSinceNow_.assert_has_calls(
            [call(0.1)] * 3
        )
        self.assertIs(caught.exception, interruption)

    def test_listener_is_stopped_when_acquisition_or_waiting_is_interrupted(self):
        for stage in ("start", "wait", "join"):
            for cleanup_error in (
                None,
                RuntimeError("cleanup unavailable"),
                SystemExit("cleanup interrupted"),
            ):
                listener = Mock()
                interruption = KeyboardInterrupt()
                getattr(listener, stage).side_effect = interruption
                listener.stop.side_effect = cleanup_error
                with (
                    self.subTest(stage=stage, cleanup_error=cleanup_error),
                    redirect_stdout(io.StringIO()),
                    patch("vntts.main.sys.platform", "linux"),
                    patch("vntts.main.keyboard.GlobalHotKeys", return_value=listener),
                    self.assertRaises(KeyboardInterrupt) as caught,
                ):
                    listen_for_hotkeys("<ctrl>+h", "<ctrl>+l", Mock(), Mock())
                listener.stop.assert_called_once_with()
                self.assertIs(caught.exception, interruption)
                if cleanup_error is not None:
                    self.assertIn(str(cleanup_error), interruption.__notes__[0])

    def test_main_preserves_interrupt_but_reports_normal_listener_cleanup_failure(self):
        for interrupted in (False, True):
            controller = Mock()
            controller.start.return_value = True
            listener = Mock()
            if interrupted:
                listener.join.side_effect = KeyboardInterrupt
            listener.stop.side_effect = RuntimeError("cleanup unavailable")
            errors = io.StringIO()
            with (
                self.subTest(interrupted=interrupted),
                redirect_stdout(io.StringIO()),
                redirect_stderr(errors),
                (
                    self.assertLogs("vntts.cleanup", level="ERROR")
                    if interrupted
                    else nullcontext()
                ),
                patch("vntts.main.load_app_settings", return_value=AppSettings()),
                patch("vntts.main.AppController", return_value=controller),
                patch("vntts.main.sys.platform", "linux"),
                patch("vntts.main.keyboard.GlobalHotKeys", return_value=listener),
            ):
                result = main()
            if interrupted:
                self.assertEqual(result, 130)
                self.assertEqual(errors.getvalue(), "")
            else:
                self.assertNotEqual(result, 0)
                self.assertNotEqual(result, 130)
                self.assertIn("cleanup unavailable", errors.getvalue())
            listener.stop.assert_called_once_with()
            controller.shutdown.assert_called_once_with()

    def test_controller_cleanup_retains_only_propagating_listener_error(self):
        for handled in (False, True):
            primary = (
                KeyboardInterrupt() if handled else SystemExit("listener interrupted")
            )
            cleanup_error = OSError("controller cleanup failed")
            controller = Mock()
            controller.start.return_value = True
            controller.shutdown.side_effect = cleanup_error
            with (
                self.subTest(handled=handled),
                patch("vntts.main.load_app_settings", return_value=AppSettings()),
                patch("vntts.main.AppController", return_value=controller),
                patch("vntts.main.listen_for_hotkeys", side_effect=primary),
                self.assertRaises(BaseException) as caught,
            ):
                main()
            self.assertIs(caught.exception, cleanup_error if handled else primary)
            controller.shutdown.assert_called_once_with()
            if not handled:
                self.assertEqual(
                    primary.__notes__,
                    [
                        "Application controller cleanup failed: controller cleanup failed"
                    ],
                )

    def test_main_reports_listener_failure_and_shuts_down(self):
        controller = Mock()
        controller.start.return_value = True
        for error in (
            OSError("listener unavailable"),
            RuntimeError("thread unavailable"),
            ValueError("key unavailable in the current keyboard layout"),
        ):
            errors = io.StringIO()
            controller.shutdown.reset_mock()
            with (
                self.subTest(error=error),
                redirect_stderr(errors),
                patch("vntts.main.load_app_settings", return_value=AppSettings()),
                patch("vntts.main.AppController", return_value=controller),
                patch("vntts.main.listen_for_hotkeys", side_effect=error),
            ):
                result = main()
            self.assertNotEqual(result, 0)
            self.assertIn(f"Unable to listen for hotkeys: {error}", errors.getvalue())
            controller.shutdown.assert_called_once_with()

    def test_controller_applies_window_capture_settings_without_restart(self):
        capture_target = Mock()
        capture_target_factory = Mock(return_value=capture_target)
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            capture_target_factory=capture_target_factory,
        )

        controller.apply_settings(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
            )
        )

        capture_target_factory.assert_called_once_with("Reverse: 1999")
        self.assertIs(controller.capture_target, capture_target)

    def test_runtime_settings_cancel_releases_only_its_live_wait(self):
        original = AppSettings(game_window_title="Original")
        updated = original.updated(game_window_title="Changed")
        controller = AppController(original, tts_factory=Mock())
        cancellation = Event()
        waiting = Event()
        released = Event()
        live_reader = stub_live_reader(is_running=True)

        def wait(**_kwargs):
            waiting.set()
            released.wait(2)
            live_reader.is_running = False

        live_reader.stop.side_effect = lambda: True
        live_reader.wait.side_effect = wait
        live_reader.release_waiters.side_effect = released.set
        controller.live_reader = live_reader
        result = []
        worker = Thread(
            target=lambda: result.append(
                controller.apply_settings(updated, cancellation=cancellation)
            )
        )

        worker.start()
        self.assertTrue(waiting.wait(1))
        self.assertFalse(controller.cancel_settings_apply(Event()))
        self.assertTrue(controller.cancel_settings_apply(cancellation))
        worker.join(2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [False])
        self.assertIs(controller.settings, original)
        live_reader.release_waiters.assert_called_once_with()
        live_reader.stop.assert_called_once_with()
        live_reader.start.assert_called_once()
        self.assertTrue(live_reader.is_running)

    def test_controller_end_to_end_test_recognizes_and_speaks_dialog(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock()
        controller.voice_router = Mock()
        prepared = PreparedPlayback(object(), None, None, None, "test")
        controller.voice_router.prepare_playback.return_value = prepared
        controller.voice_router.play_prepared.return_value = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            1.0,
        )
        controller.capture_target = Mock()
        from PIL import Image

        image = Image.new("RGB", (100, 100))
        capture_events = []

        @contextmanager
        def capture_context():
            capture_events.append("hide")
            try:
                yield
            finally:
                capture_events.append("restore")

        with (
            patch("vntts.dialog_capture.capture_dialog", return_value=(image, None)),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                return_value=OCRResult(
                    "Marcus",
                    "This is a complete test.",
                    95.0,
                    "balanced",
                    1,
                ),
            ),
        ):
            character, text = controller.test_current_dialog(
                capture_context=capture_context
            )

        self.assertEqual(capture_events, ["hide", "restore"])
        self.assertEqual(character, "Marcus")
        self.assertEqual(text, "This is a complete test.")
        controller.voice_router.prepare_playback.assert_called_once_with(
            "Marcus",
            "This is a complete test.",
        )
        controller.voice_router.play_prepared.assert_called_once_with(
            prepared,
            playback_guard=ANY,
        )
        self.assertTrue(
            controller.voice_router.play_prepared.call_args.kwargs["playback_guard"]()
        )
        controller.voice_router.speak.assert_not_called()

    def test_reading_test_cancellation_interrupts_queued_audio_during_drain(self):
        for shutdown in (False, True):
            with self.subTest(shutdown=shutdown):
                self._interrupt_playback_drain(shutdown)

    def _interrupt_playback_drain(self, shutdown):
        controller = AppController(AppSettings(), tts_factory=Mock())
        cancel = Event()
        backend = controller.voice_router = Mock()
        backend.prepare_playback.return_value = PreparedPlayback(
            object(), None, None, None, "test"
        )
        draining, released = Event(), Event()
        backend.stop.side_effect = released.set

        def drain(_prepared, *, playback_guard):
            self.assertTrue(playback_guard())
            draining.set()
            self.assertTrue(released.wait(3), "test returned only after natural drain")
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, 0)

        backend.play_prepared.side_effect = drain
        with ThreadPoolExecutor(max_workers=1) as pool:
            playback = pool.submit(
                controller.replay_test_dialog,
                "Narrator",
                "Hello.",
                prepare_live=None,
                cancel=cancel,
            )
            try:
                self.assertTrue(draining.wait(2))
                if shutdown:
                    controller.request_shutdown()
                else:
                    cancel.set()
                with self.assertRaisesRegex(RuntimeError, "playback did not complete"):
                    playback.result(timeout=1)
            finally:
                released.set()
        backend.stop.assert_called_once_with()

    def test_preview_discards_cancelled_or_replaced_capture_before_matching_and_audio(
        self,
    ):
        controller = AppController(AppSettings(), tts_factory=Mock())
        image = Image.new("RGB", (100, 100))
        draft = WindowInfo(11, "Game", 42)
        cancel = Event()
        for change in (
            cancel.set,
            lambda: setattr(controller, "capture_target", DisplayCaptureTarget()),
            lambda: setattr(
                controller, "settings", controller.settings.updated(ocr_language="rus")
            ),
        ):
            cancel.clear()

            def recognize(*args, cancelled, **kwargs):
                self.assertFalse(cancelled())
                change()
                self.assertTrue(cancelled())
                return OCRResult("Marcus", "Draft dialogue.", 95, "balanced", 1)

            with (
                self.subTest(change=change),
                patch(
                    "vntts.dialog_capture.capture_dialog", return_value=(image, None)
                ) as capture,
                patch(
                    "vntts.dialog_capture.recognize_dialog_image_result",
                    side_effect=recognize,
                ) as ocr,
                patch.object(WindowCaptureTarget, "close", autospec=True) as close,
                patch.object(controller.recognition, "resolve_text") as resolve,
                patch.object(controller.diagnostics, "publish") as publish,
                patch.object(
                    type(controller.diagnostic_tools), "test_dialog_audio"
                ) as speak,
            ):
                with self.assertRaises(OCRPreviewCancelled):
                    controller.test_current_dialog(
                        prepare_live=Mock(),
                        region=DialogRegion(0, 0.6, 1, 0.4),
                        window=draft,
                        cancel=cancel,
                    )
                ocr.assert_called_once()
                close.assert_called_once_with(
                    capture.call_args.kwargs["capture_target"]
                )
                resolve.assert_not_called()
                publish.assert_not_called()
                speak.assert_not_called()

    def test_controller_preview_uses_draft_dialogue_and_story_regions(self):
        dialogue = DialogRegion(0.2, 0.6, 0.6, 0.3)
        story = DialogRegion(0.1, 0.2, 0.8, 0.8)
        controller = AppController(AppSettings(), tts_factory=Mock())
        image = Image.new("RGB", (100, 100))
        result = OCRResult("Marcus", "Draft dialogue.", 95.0, "balanced", 1)
        first, draft = (WindowInfo(handle, "Game", 42) for handle in (11, 12))
        saved_target = WindowCaptureTarget(first.title)
        saved_target.bind_window(first)
        controller.capture_target = saved_target
        for story_region in (None, story):
            with (
                self.subTest(story_region=story_region),
                patch(
                    "vntts.dialog_capture.analyze_dialog_snapshot",
                    return_value=(image, None, result),
                ) as analyze,
                patch.object(type(controller.diagnostic_tools), "_test_audio_route"),
                patch.object(controller.capture, "calibration") as calibration,
                patch.object(controller.scene, "select") as select,
            ):
                self.assertEqual(
                    controller.test_current_dialog(
                        prepare_live=Mock(),
                        region=dialogue,
                        story_region=story_region,
                        window=draft,
                    ),
                    ("Marcus", "Draft dialogue."),
                )
                options = analyze.call_args.kwargs
                self.assertEqual(options["capture_target"].selected_window, draft)
                self.assertIs(controller.capture_target, saved_target)
                self.assertEqual(saved_target.selected_window, first)
                self.assertEqual(options["region"], dialogue)
                self.assertIsNone(options["ocr_regions"])
                calibration.assert_not_called()
                if story_region is None:
                    self.assertIsNone(options["frame_selector"])
                else:
                    settings = controller.settings
                    controller.settings = settings.updated(ocr_language="rus")
                    options["frame_selector"](image)
                    select.assert_called_once_with(
                        image,
                        require_model=True,
                        request=ANY,
                        calibration=CaptureCalibration(
                            ("window", "game"), dialogue, None, story
                        ),
                    )
                    request = select.call_args.kwargs["request"]
                    self.assertIs(request.settings, settings)
                    self.assertIs(request.corrections, controller.correction_dictionary)
                    self.assertTrue(request.cancellation.is_set())

        controller.settings = controller.settings.updated(discover_text_layouts=True)
        discovery = Mock()
        discovery.detect.return_value = SimpleNamespace(dialogue_text_present=True)
        frame = CapturedDialogFrame(
            image, 0, canonical_image=image, capture_region=dialogue
        )
        with (
            patch.object(controller.ocr, "_worker", return_value=discovery),
            patch.object(controller.capture, "story_region") as persisted_story,
        ):
            controller.scene.select(frame, story_region=story)
        self.assertEqual(discovery.detect.call_args.kwargs["allowed_region"], story)
        self.assertEqual(discovery.detect.call_args.kwargs["covered_region"], dialogue)
        persisted_story.assert_not_called()

    def test_controller_exposes_speech_queue_controls(self):
        statuses = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            status_handler=statuses.append,
        )
        controller.live_reader = Mock(paused=False)

        def pause(*, pause_only):
            controller.live_reader.paused = True
            return True

        controller.live_reader.controls.change_pause.side_effect = pause
        controller.live_reader.skip_current.return_value = True
        controller.live_reader.repeat_last.return_value = True
        controller.live_reader.clear_queue.return_value = True
        controller.live_reader.emergency_stop.return_value = True

        self.assertTrue(controller.toggle_speech_pause())
        self.assertTrue(controller.skip_current_speech())
        self.assertTrue(controller.repeat_last_speech())
        self.assertTrue(controller.clear_speech_queue())
        self.assertTrue(controller.emergency_stop())

        controller.live_reader.controls.change_pause.assert_called_once_with(
            pause_only=True
        )
        controller.live_reader.skip_current.assert_called_once_with()
        controller.live_reader.repeat_last.assert_called_once_with()
        controller.live_reader.clear_queue.assert_called_once_with()
        controller.live_reader.emergency_stop.assert_called_once_with()
        self.assertEqual(
            statuses[-1],
            "Reading and speech stopped",
        )

    def test_controller_lists_and_previews_character_voices_on_speech_executor(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock()
        controller.live_reader.is_running = False
        controller.speech_executor = Mock()
        controller.voice_router = Mock()
        controller.voice_router.registry = CharacterVoiceRegistry(
            (
                CharacterVoice("Marcus", "marcus", aliases=("marcus-alias",)),
                CharacterVoice("Lucy", "lucy"),
            )
        )

        result = controller.preview_voice("Marcus", "  Hello.  ")

        self.assertIs(result, controller.speech_executor.submit.return_value)
        self.assertEqual(
            controller.available_voice_characters(),
            ["Narrator", "Lucy", "Marcus"],
        )
        controller.speech_executor.submit.assert_called_once_with(
            controller.voice_assignments._preview_voice,
            "Marcus",
            "Hello.",
        )

    def test_controller_reports_interrupted_voice_preview(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        )

        self.assertIs(
            controller.voice_assignments._preview_voice("Marcus", "Hello."), False
        )

    def test_controller_lists_pocket_presets_and_assigns_one_immediately(self):
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        voice_library = VoiceLibrary(Path(voice_root.name) / "voices")
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
            voice_library=voice_library,
        )
        controller.live_reader = Mock(is_running=False)
        controller.speech_executor = Mock()
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())

        choices = controller.available_voice_choices()
        self.assertIsNone(controller.voice_assignment_for("Selone"))
        updated = controller.assign_voice("Selone", "preset:alba")

        self.assertIn("preset:alba", [choice.id for choice in choices])
        self.assertIs(updated, controller.settings)
        self.assertEqual(voice_library.binding("Selone").source_id, "preset:alba")
        self.assertEqual(controller.voice_assignment_for("Selone"), "preset:alba")
        self.assertEqual(
            controller.voice_router.registry.resolve("Selone").speaker,
            "alba",
        )
        self.assertFalse(controller._offer_unknown_speaker_mapping("Selone"))

    def test_live_voice_choice_for_linked_name_survives_registry_reload(self):
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        library = VoiceLibrary(Path(voice_root.name) / "voices")
        library.link_person("Rhiannon", "Aderyn")
        library.link_person("Rhiannon", "Gwyndolyn")
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
            voice_library=library,
        )
        controller.live_reader = Mock(is_running=False)
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Rhiannon", "adult"), CharacterVoice("Aderyn", "child")]
        )
        registry.assignments["unavailable"] = None
        controller.voice_router = Mock(registry=registry)

        controller.assign_voice("Aderyn", "preset:alba")

        self.assertEqual(library.binding("Aderyn").source_id, "preset:alba")
        self.assertEqual(library.binding("Rhiannon").source_id, "preset:alba")
        self.assertEqual(controller.voice_assignment_for("Aderyn"), "preset:alba")
        self.assertIs(controller.voice_router.registry, registry)
        for role in ("Aderyn", "Rhiannon", "Gwyndolyn"):
            self.assertEqual(registry.resolve(role).speaker, "alba")
        rebuilt = registry_with_voice_library(CharacterVoiceRegistry(), library)
        self.assertEqual(rebuilt.resolve("Aderyn").speaker, "alba")
        self.assertEqual(rebuilt.resolve("Rhiannon").speaker, "alba")
        controller.assign_voice("Rhiannon", "preset:marius")
        for role in ("Aderyn", "Rhiannon", "Gwyndolyn"):
            self.assertEqual(registry.resolve(role).speaker, "marius")
        controller.clear_voice_assignment("Aderyn")
        self.assertIsNone(library.binding("Aderyn"))
        self.assertIsNone(library.binding("Rhiannon"))
        for role in ("Aderyn", "Rhiannon", "Gwyndolyn"):
            self.assertEqual(registry.resolve(role).speaker, "adult")
        self.assertNotIn("rhiannon", registry.assignments)
        self.assertIsNone(registry.assignments["unavailable"])

    def test_live_voice_changes_preserve_unrelated_unavailable_saved_sources(self):
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        library = VoiceLibrary(Path(voice_root.name) / "voices")
        library.select("Unavailable", route="voice", source_id="character:missing")
        library.select(
            "Narrator", route="voice", source_id="character:missing-narrator"
        )
        library.link_person("Rhiannon", "Aderyn")
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
            voice_library=library,
        )
        controller.live_reader = Mock(is_running=False)
        registry = CharacterVoiceRegistry([CharacterVoice("Rhiannon", "alba")])
        registry.assignments["unavailable"] = None
        registry.assignments["narrator"] = None
        controller.voice_router = Mock(registry=registry)

        controller.assign_voice("Aderyn", "preset:marius")
        for role in ("Rhiannon", "Aderyn"):
            self.assertEqual(registry.resolve(role).speaker, "marius")
        controller.clear_voice_assignment("Aderyn")

        self.assertIs(controller.voice_router.registry, registry)
        for role in ("Rhiannon", "Aderyn"):
            self.assertEqual(registry.resolve(role).speaker, "alba")
        self.assertIsNone(registry.assignments["unavailable"])
        self.assertIsNone(registry.assignments["narrator"])
        self.assertEqual(library.binding("Unavailable").source_id, "character:missing")

    def test_live_narrator_changes_refresh_dependent_character_names(self):
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        library = VoiceLibrary(Path(voice_root.name) / "voices")
        library.select("Rhiannon", route="narrator")
        library.link_person("Rhiannon", "Aderyn")
        library.select("Unavailable", route="voice", source_id="character:missing")
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
            voice_library=library,
        )
        controller.live_reader = Mock(is_running=False)
        registry = CharacterVoiceRegistry()
        registry.assignments["unavailable"] = None
        controller.voice_router = Mock(registry=registry)

        for preset in ("alba", "marius"):
            controller.assign_voice("Narrator", f"preset:{preset}")
            for role in ("Narrator", "Rhiannon", "Aderyn"):
                self.assertEqual(registry.resolve(role).speaker, preset)
        controller.assign_voice("Aderyn", "preset:alba")
        controller.assign_voice("Aderyn", "default")
        for role in ("Rhiannon", "Aderyn"):
            self.assertEqual(registry.resolve(role).speaker, "marius")
        controller.clear_voice_assignment("Narrator")

        self.assertIs(controller.voice_router.registry, registry)
        for role in ("Narrator", "Rhiannon", "Aderyn"):
            self.assertIsNone(registry.resolve(role))
        self.assertIsNone(registry.assignments["unavailable"])
        self.assertEqual(library.binding("Rhiannon").route, "narrator")

    def test_narrator_fallback_voice_and_force_live_are_independent(self):
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        voice_library = VoiceLibrary(Path(voice_root.name) / "voices")
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
            voice_library=voice_library,
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())
        controller.voice_router.audio_cache = Mock()

        assigned = controller.assign_voice("Narrator", "preset:alba")
        self.assertEqual(voice_library.binding("Narrator").source_id, "preset:alba")
        self.assertFalse(controller.audio_routing.has_manual_voice_override("Narrator"))
        forced = controller.set_force_live_narrator(True)
        self.assertTrue(controller.audio_routing.has_manual_voice_override("Narrator"))
        generated_first = controller.set_force_live_narrator(False)
        self.assertFalse(controller.audio_routing.has_manual_voice_override("Narrator"))
        restored = controller.clear_voice_assignment("Narrator")

        self.assertFalse(assigned.force_live_narrator)
        self.assertTrue(forced.force_live_narrator)
        self.assertFalse(generated_first.force_live_narrator)
        self.assertIsNone(voice_library.binding("Narrator"))
        self.assertIsNone(controller.voice_assignment_for("Narrator"))
        self.assertFalse(restored.force_live_narrator)
        self.assertNotIn("narrator", controller.voice_router.registry.assignments)

    def test_voice_changes_publish_only_after_commit_callback_succeeds(self):
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        voice_library = VoiceLibrary(Path(voice_root.name) / "voices")
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
            voice_library=voice_library,
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())
        controller.voice_router.audio_cache = Mock()

        with self.assertRaisesRegex(OSError, "disk full"):
            controller.assign_voice(
                "Selone",
                "preset:alba",
                commit_settings=Mock(side_effect=OSError("disk full")),
            )

        self.assertIsNone(voice_library.binding("Selone"))
        self.assertNotIn("selone", controller.voice_router.registry.assignments)

        controller.assign_voice("Narrator", "preset:alba")
        assigned_settings = controller.settings
        assigned_registry = dict(controller.voice_router.registry.assignments)
        with self.assertRaisesRegex(OSError, "disk full"):
            controller.clear_voice_assignment(
                "Narrator",
                commit_settings=Mock(side_effect=OSError("disk full")),
            )
        self.assertIs(controller.settings, assigned_settings)
        self.assertEqual(
            controller.voice_router.registry.assignments,
            assigned_registry,
        )
        self.assertIsNotNone(voice_library.binding("Narrator"))

        with self.assertRaisesRegex(OSError, "disk full"):
            controller.set_force_live_narrator(
                True,
                commit_settings=Mock(side_effect=OSError("disk full")),
            )
        self.assertIs(controller.settings, assigned_settings)
        self.assertFalse(controller.settings.force_live_narrator)

    def test_controller_stops_only_the_loaded_preview_backend(self):
        controller = AppController(
            AppSettings(speech_backend="pocket-tts"),
            tts_factory=Mock(),
        )
        controller.live_reader = Mock(is_running=False)
        controller.speech_backend = Mock()

        self.assertTrue(controller.stop_voice_preview())

        controller.speech_backend.stop.assert_called_once_with()

    def test_applying_settings_updates_loaded_speech_controls(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.tts = Mock()

        controller.apply_settings(
            AppSettings(output_volume_percent=35, speech_rate_percent=125)
        )

        controller.tts.set_volume.assert_called_once_with(0.35)
        controller.tts.set_speed.assert_called_once_with(1.25)

    def test_applying_settings_keeps_loaded_backend_identity_until_restart(self):
        controller = AppController(
            AppSettings(speech_backend="pocket-tts", tts_model="pocket-tts"),
            tts_factory=Mock(),
        )
        loaded_backend = Mock(name="loaded-pocket-backend")
        controller.speech_backend = loaded_backend

        controller.apply_settings(
            AppSettings(
                speech_backend="moss-tts",
                tts_model="local-moss",
                tts_language="English",
                output_volume_percent=35,
            )
        )

        self.assertIs(controller.speech_backend, loaded_backend)
        self.assertEqual(controller.settings.speech_backend, "pocket-tts")
        self.assertEqual(controller.settings.tts_model, "pocket-tts")
        self.assertIsNone(controller.settings.tts_language)
        self.assertEqual(controller.settings.output_volume_percent, 35)

    def test_controller_reports_current_recognized_dialog(self):
        dialogs = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda character, text: dialogs.append((character, text)),
        )

        controller.dialogues.observe("Marcus", "A line visible in the tray")

        self.assertEqual(dialogs[-1], ("Marcus", "A line visible in the tray"))
        self.assertEqual(controller.history.snapshot(), [])

    def test_sequence_unavailable_reason_is_cached_for_off_mode_status(self):
        reason = SequenceUnavailableReason.NOT_READY
        with patch(
            "vntts.reading.sequence.reporting.load_sequence_unavailable_reason",
            return_value=reason,
        ) as load_reason:
            controller = AppController(
                AppSettings(game_pack="prepared-pack.json", live_sequence_mode="off"),
                tts_factory=Mock(),
            )
            load_reason.assert_called_once_with("prepared-pack.json")
            with patch.object(Path, "open", side_effect=AssertionError("status I/O")):
                for _ in range(2):
                    status = controller.get_live_sequence_status()
                    self.assertEqual(status.mode, "off")
                    self.assertEqual(status.state, "off")
                    self.assertEqual(status.reason, reason.value)
                    self.assertEqual(
                        status.guidance, sequence_unavailable_notice(reason)
                    )
                    self.assertEqual(status.actual_audio_route, "-")
                    self.assertFalse(status.recovery_required)
                    self.assertEqual(status.expected_candidate_count, 0)
            load_reason.assert_called_once()

    def test_progressive_sequence_reason_clears_on_profile_and_content_changes(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        for changes in (
            {"active_profile_id": "other-game"},
            {"game_pack": "other-pack.json"},
            {"generated_audio_manifest": "other-audio.json"},
        ):
            with self.subTest(changes=changes):
                controller.set_sequence_unavailable_reason(
                    SequenceUnavailableReason.NOT_READY
                )
                self.assertEqual(
                    controller.get_live_sequence_status().reason,
                    SequenceUnavailableReason.NOT_READY.value,
                )
                controller.apply_settings(
                    controller.settings.updated(output_volume_percent=75)
                )
                self.assertEqual(
                    controller.get_live_sequence_status().reason,
                    SequenceUnavailableReason.NOT_READY.value,
                )
                with patch(
                    "vntts.reading.sequence.reporting.load_sequence_unavailable_reason",
                    return_value=None,
                ):
                    controller.apply_settings(controller.settings.updated(**changes))
                self.assertIsNone(controller.get_live_sequence_status().reason)

    def test_disabled_sequence_and_legacy_pack_have_no_fake_unavailable_reason(self):
        for settings in (
            AppSettings(live_sequence_mode="off"),
            AppSettings(game_pack="legacy-pack.json", live_sequence_mode="off"),
            AppSettings(
                game_pack="prepared-pack.json",
                live_sequence_plan="plan.json",
                live_sequence_mode="off",
            ),
        ):
            with (
                self.subTest(settings=settings),
                patch(
                    "vntts.reading.sequence.reporting.load_sequence_unavailable_reason",
                    return_value=None,
                ) as load_reason,
            ):
                controller = AppController(settings, tts_factory=Mock())
                if settings.live_sequence_plan:
                    load_reason.assert_not_called()
                    controller.set_sequence_unavailable_reason(
                        SequenceUnavailableReason.NOT_READY
                    )
                status = controller.get_live_sequence_status()
                self.assertIsNone(status.reason)
                self.assertEqual(status.guidance, "Sequence-first routing is off.")

    def test_sequence_shadow_observes_canonical_line_without_changing_speech(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "reverse1999:1:1",
                        "speaker_name": "Rhiannon",
                        "text": "Known canonical line.",
                        "text_sha256": text_sha256("Known canonical line."),
                    }
                ]
            }
        )
        event = LiveSequenceEvent(
            "event-1",
            "1",
            1,
            "speech",
            "terminal",
            (),
            "reverse1999:1:1",
        )
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), ("event-1",)),),
            {"event-1": event},
            {"reverse1999:1:1": "event-1"},
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="shadow",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )

        accepted = controller.dialogues.observe(
            "Rhiannon",
            "Known canonical line.",
        )

        self.assertTrue(accepted)
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.LOCKED)
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        self.assertEqual(pipeline[-1][0][0], "sequence-shadow")
        self.assertEqual(pipeline[-1][1]["line_id"], "reverse1999:1:1")

    def test_sequence_audio_manual_replaces_ocr_with_checksum_bound_line(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "reverse1999:1:1",
                        "speaker_name": "Rhiannon",
                        "text": "Known canonical line.",
                        "text_sha256": text_sha256("Known canonical line."),
                    }
                ]
            }
        )
        event = LiveSequenceEvent(
            "event-1",
            "1",
            1,
            "speech",
            "terminal",
            (),
            "reverse1999:1:1",
        )
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), ("event-1",)),),
            {"event-1": event},
            {"reverse1999:1:1": "event-1"},
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
                auto_advance_enabled=True,
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )

        routed = controller.dialogues.observe(
            "Rhiannon",
            "Known canonical line",
        )

        self.assertEqual(routed, ("Rhiannon", "Known canonical line."))
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.LOCKED)
        self.assertEqual(pipeline[-1][0][0], "sequence-audio-manual")
        self.assertIsNone(pipeline[-1][1]["previous_event_id"])
        unprepared_backend = Mock()
        controller.speech_backend = unprepared_backend
        status = controller.get_live_sequence_status()
        unprepared_backend.prepare_route.assert_not_called()
        self.assertEqual(status.expected_audio_route, "Live TTS fallback")
        self.assertEqual(status.actual_audio_route, "-")
        self.assertIn("OCR observing visible dialogue", status.ocr_activity)
        controller.diagnostics.record_route(
            "Generated audio",
            stub_route_trace(
                "generated-audio",
                "reverse1999:1:1",
            ),
        )
        self.assertEqual(
            controller.get_live_sequence_status().actual_audio_route,
            "generated-audio",
        )
        controller.diagnostics.record_route(
            "Generated audio",
            stub_route_trace(
                "generated-audio",
                "reverse1999:other:9",
            ),
        )
        self.assertEqual(controller.get_live_sequence_status().actual_audio_route, "-")
        self.assertIsNone(controller.navigation.advance.callback())
        with patch("vntts.reading.advance.input.DialogueAdvancer") as advancer:
            self.assertFalse(controller.navigation.advance.dialogue())
        advancer.assert_not_called()
        live_backend = Mock()
        live_backend.name = "typed-test"
        live_backend.capabilities = SpeechBackendCapabilities(True, False, True)
        live_backend.prepare_playback.return_value = PreparedPlayback(
            SimpleNamespace(),
            1.0,
            None,
            "fresh-generation",
            "live:typed-test",
        )
        fallback = GeneratedAudioFallbackBackend(
            live_backend,
            None,
            matcher,
            audio_output=Mock(),
        )

        route = fallback.prepare_route(*routed)

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(route.trace.line_id, "reverse1999:1:1")
        live_backend.prepare_playback.assert_called_once_with(
            "Rhiannon",
            "Known canonical line.",
        )

    def test_sequence_audio_rejects_a_story_line_with_a_stale_text_checksum(self):
        line = ChapterDialogue(
            "reverse1999:1:1",
            "1",
            1,
            "Rhiannon",
            "Canonical words.",
            "0" * 64,
        )
        matcher = DialogueMatcher((line,))
        event = LiveSequenceEvent(
            "event-1",
            "1",
            1,
            "speech",
            "terminal",
            (),
            line.line_id,
        )
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", (event.event_id,), (event.event_id,)),),
            {event.event_id: event},
            {line.line_id: event.event_id},
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )

        self.assertFalse(controller.dialogues.observe("Rhiannon", "Canonical words."))
        self.assertIsNone(matcher.current_match)
        self.assertEqual(
            controller.navigation.cursor.state,
            StoryCursorState.DESYNCHRONIZED,
        )
        self.assertEqual(
            controller.navigation.cursor.reason,
            "canonical-line-integrity-failed",
        )

    def _sequence_controller(self, *, capture_mode="screen"):
        lines = tuple(
            ChapterDialogue(
                f"reverse1999:1:{index}",
                "1",
                index,
                "Rhiannon",
                text,
                text_sha256(text),
            )
            for index, text in enumerate(
                ("First canonical line.", "Next canonical line."), 1
            )
        )
        plan = stub_live_sequence_plan(*lines)
        plan.events["event-1"] = replace(
            plan.events["event-1"], control="automatic", successors=("event-2",)
        )
        pipeline = Mock()
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
                capture_mode=capture_mode,
            ),
            tts_factory=Mock(),
            dialogue_matcher=DialogueMatcher(lines),
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=pipeline,
        )
        return controller, lines, pipeline

    def test_uncertain_old_frame_preserves_valid_owned_prefix_but_cannot_route(self):
        controller, lines, _pipeline = self._sequence_controller()
        backend = GeneratedAudioFallbackBackend(
            Mock(), Mock(), controller.dialogue_matcher, audio_output=Mock()
        )
        backend.reserve_generated_line_for_early_playback = Mock(return_value=True)
        controller.speech_backend = backend
        reader = self._sequence_reader(controller)
        reader.active_generation = 1
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.dispatch_advance()
        lease = SequenceEventLease("event-1", cursor.occurrence_id)
        controller.navigation.advance.dispatch_lease = lease
        controller.recognition.evidence.uncertain(
            OCRResult("Narrator", lines[0].text, 0, "test", 2), 60
        )
        self.assertEqual(controller.navigation.advance.dispatch_lease, lease)
        self.assertIsNone(reader.suppressed_generation)
        self.assertFalse(reader.frames.uncertain)
        self.assertEqual(cursor.current_event_id, "event-1")
        self.assertIsInstance(
            controller.dialogues.observe("Rhiannon", "N"), CanonicalDialogRoute
        )
        self.assertEqual(cursor.current_event_id, "event-2")

    def _sequence_reader(self, controller, **overrides):
        options = dict(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            frame_equivalent=lambda previous, current: previous is current,
            ocr_uncertain=controller.recognition.evidence.admit_uncertain,
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
            focus_probe=lambda: True,
            ocr_purpose=controller.navigation.transitions.ocr_purpose,
            dialog_observed=controller.dialogues.observe,
            stable_frame_owner=controller.navigation.transitions.stable_frame_owner,
            line_id_resolver=controller.navigation.playback.line_id,
            accept_chunk=controller.navigation.playback.accept_chunk,
            reject_chunk=controller.navigation.playback.reject_chunk,
            auto_advance=controller.navigation.advance.dispatch,
            require_visible_auto_advance=True,
        )
        options.update(overrides)
        controller.live_reader = LiveDialogReader(**options)
        return controller.live_reader

    def test_sequence_dispatch_rechecks_controls_after_the_reader_visual_gate(self):
        for barrier in ("uncertain", "clear", "pause", "stop", "shutdown", "new-frame"):
            with self.subTest(barrier=barrier):
                controller, _lines, _pipeline = self._sequence_controller(
                    capture_mode="window"
                )
                reader = self._sequence_reader(controller)
                reader.active_generation = 1
                reader.frames.latest = reader.frames.routed = FrameSnapshot(
                    object(), fingerprint="A", visible=True
                )
                reader.frame_equivalent = Mock(return_value=False)
                cursor = controller.navigation.cursor
                cursor.anchor_event("event-1")
                cursor.begin_playback()
                cursor.finish_playback()
                lease = SequenceEventLease("event-1", cursor.occurrence_id)
                controller.navigation.visits.seal(lease, "generated", visible=True)
                controller.navigation.advance.input = Mock(
                    return_value=AutoAdvanceAttempt(True, "dispatched")
                )

                def focus_with_intervening_control():
                    if barrier == "uncertain":
                        reader.invalidate_observation()
                    elif barrier == "clear":
                        reader.clear_queue()
                    elif barrier == "pause":
                        reader.playback_pause.set_paused(True)
                    elif barrier == "stop":
                        reader.stop_event.set()
                    elif barrier == "shutdown":
                        reader.shutdown_requested.set()
                    else:
                        reader.frames.latest = replace(
                            reader.frames.latest,
                            frame=object(),
                            fingerprint="C",
                            version=reader.frames.latest.version + 1,
                        )
                    return True

                controller.capture.is_game_focused = focus_with_intervening_control
                attempt = controller.navigation.advance.dispatch()
                self.assertFalse(attempt.dispatched)
                self.assertEqual(
                    attempt.reason,
                    "visual-wait"
                    if barrier in {"uncertain", "new-frame"}
                    else "reading-control-barrier",
                )
                controller.navigation.advance.input.assert_not_called()
                self.assertIsNone(controller.navigation.advance.last_dispatched)
                self.assertEqual(cursor.state, StoryCursorState.LOCKED)

    def _ready_for_sequence_advance(self):
        controller, _lines, _pipeline = self._sequence_controller(capture_mode="window")
        reader = self._sequence_reader(controller)
        reader.active_generation = 1
        reader.frames.latest = reader.frames.routed = FrameSnapshot(
            object(), visible=True
        )
        reader.frame_equivalent = Mock(return_value=True)
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        lease = SequenceEventLease("event-1", cursor.occurrence_id)
        controller.navigation.visits.seal(lease, "generated", visible=True)
        controller.navigation.advance.input = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )
        controller.capture.is_game_focused = lambda: True
        return controller, cursor, lease

    def test_manual_boundary_does_not_offer_a_second_key(self):
        for kind in ("choice", "wait", "speech"):
            with self.subTest(kind=kind):
                controller, cursor, _lease = self._ready_for_sequence_advance()
                events = cursor.plan.events
                events["event-2"] = replace(
                    events["event-2"], kind=kind, control="manual"
                )
                attempt = controller.navigation.advance.dispatch()
                self.assertTrue(attempt.dispatched)
                self.assertIsNone(attempt.retry)
                controller.navigation.advance.input.assert_called_once()

    def test_retry_cannot_use_permission_revoked_during_the_focus_probe(self):
        controller, cursor, lease = self._ready_for_sequence_advance()
        attempt = controller.navigation.advance.dispatch()

        def revoke_retry():
            controller.navigation.advance.revoke()
            return True

        controller.capture.is_game_focused = revoke_retry
        retry = attempt.retry()
        self.assertFalse(retry.dispatched)
        self.assertEqual(retry.reason, "dispatch-lease-not-current")
        self.assertIsNone(controller.navigation.advance.dispatch_lease)
        self.assertEqual(controller.navigation.advance.last_dispatched, lease)
        self.assertEqual(cursor.state, StoryCursorState.WAITING_TRANSITION)
        controller.navigation.advance.input.assert_called_once()

    def test_retry_cannot_use_another_dispatch_at_the_same_position_after_reload(self):
        controller, cursor, lease = self._ready_for_sequence_advance()
        nav = controller.navigation
        original = nav.advance.dispatch()
        self.assertTrue(nav.load_plan())
        self.assertIsNot(nav.cursor, cursor)
        nav.cursor.anchor_event(lease.event_id)
        nav.cursor.begin_playback()
        nav.cursor.finish_playback()
        self.assertEqual(nav.cursor.occurrence_id, lease.occurrence_id)
        nav.visits.seal(lease, "generated", visible=True)
        fresh = nav.advance.dispatch()
        self.assertTrue(fresh.dispatched)

        rejected = original.retry()
        self.assertFalse(rejected.dispatched)
        self.assertEqual(rejected.reason, "dispatch-lease-not-current")
        self.assertTrue(fresh.retry().dispatched)
        self.assertEqual(nav.advance.input.call_count, 3)

    def test_retry_reuses_one_sequence_transition_and_rejects_a_new_occurrence(self):
        controller, cursor, lease = self._ready_for_sequence_advance()
        attempt = controller.navigation.advance.dispatch()
        self.assertIsNotNone(attempt.retry)
        self.assertTrue(attempt.retry().dispatched)
        self.assertEqual(cursor.state, StoryCursorState.WAITING_TRANSITION)
        self.assertEqual(cursor.occurrence_id, lease.occurrence_id)
        self.assertEqual(controller.navigation.advance.last_dispatched, lease)
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        new_lease = SequenceEventLease("event-1", cursor.occurrence_id)
        controller.navigation.visits.seal(new_lease, "generated", visible=True)
        self.assertTrue(controller.navigation.advance.dispatch().dispatched)
        self.assertFalse(attempt.retry().dispatched)
        self.assertEqual(controller.navigation.advance.input.call_count, 3)

    def test_sequence_final_dispatch_accepts_equivalent_frame_offset_after_focus(self):
        controller, _lines, _pipeline = self._sequence_controller(capture_mode="window")
        reader = self._sequence_reader(controller)
        reader.active_generation = 1
        reader.frames.latest = reader.frames.routed = FrameSnapshot(
            object(), fingerprint="A", visible=True
        )
        reader.frame_equivalent = Mock(return_value=True)
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        controller.navigation.visits.seal(
            SequenceEventLease("event-1", cursor.occurrence_id),
            "generated",
            visible=True,
        )
        controller.navigation.advance.input = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )

        def focus_with_equivalent_capture():
            reader.frames.latest = replace(
                reader.frames.latest,
                frame=object(),
                fingerprint="A-offset",
                version=reader.frames.latest.version + 1,
            )
            return True

        controller.capture.is_game_focused = focus_with_equivalent_capture

        self.assertTrue(controller.navigation.advance.dispatch().dispatched)

        reader.frame_equivalent.assert_called_once_with(
            reader.frames.routed.frame, reader.frames.latest.frame
        )
        controller.navigation.advance.input.assert_called_once_with(ANY)

    def test_ordinary_final_dispatch_rechecks_changed_and_equivalent_frames(self):
        for equivalent in (False, True):
            with self.subTest(equivalent=equivalent):
                controller = AppController(
                    AppSettings(capture_mode="window", auto_advance_enabled=True),
                    tts_factory=Mock(),
                )
                reader = self._sequence_reader(controller)
                reader.active_generation = 1
                reader.frames.latest = reader.frames.routed = FrameSnapshot(
                    object(), fingerprint="A", visible=True
                )
                reader.frame_equivalent = Mock(return_value=equivalent)

                def capture_before_dispatch():
                    reader.frames.latest = replace(
                        reader.frames.latest,
                        frame=object(),
                        fingerprint="A-offset" if equivalent else "C",
                        version=reader.frames.latest.version + 1,
                    )
                    return True

                controller.capture.is_game_focused = capture_before_dispatch
                with patch("vntts.reading.advance.input.DialogueAdvancer") as advancer:
                    attempt = controller.navigation.advance.dialogue()
                self.assertEqual(bool(attempt), equivalent)
                self.assertEqual(
                    advancer.return_value.advance.call_count, int(equivalent)
                )
                if not equivalent:
                    self.assertEqual(attempt.reason, "visual-wait")

    def test_uncertain_canonical_occurrence_rechecks_then_advances_without_replay(self):
        from tests.reading.test_live import ManualTimerScheduler

        controller, lines, _pipeline = self._sequence_controller(capture_mode="window")
        line = lines[0]
        tracker = IncrementalDialogTracker()
        chunk = tracker.observe_canonical(line.speaker, line.text, line.line_id)[0]
        reader = self._sequence_reader(
            controller,
            tracker_factory=lambda **_: tracker,
            frame_equivalent=lambda *_: True,
        )
        reader.active_generation = chunk.generation
        reader.advance.ready_generation = chunk.generation
        reader.frames.latest = FrameSnapshot(
            object(), fingerprint="current", visible=True, version=1
        )
        reader.bind_current_frame_route()
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        lease = SequenceEventLease("event-1", cursor.occurrence_id)
        controller.navigation.visits.seal(lease, "generated", visible=True)
        controller.capture.is_game_focused = Mock(return_value=True)
        controller.navigation.advance.input = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )
        stopped_worker = Event()

        def recognize(_frame):
            stopped_worker.set()
            return line.speaker, line.text

        reader.recognize_frame = recognize
        scheduler = ManualTimerScheduler()
        with patch("vntts.reading.advance.timers.Timer", side_effect=scheduler.create):
            reader.advance.maybe_schedule()
            timer = reader.advance.timers.current
            self.assertIsNotNone(timer)
            controller.recognition.evidence.uncertain(
                OCRResult("Narrator", "noise", 0, "test", 1), 60
            )
            self.assertIsNone(reader.suppressed_generation)
            self.assertTrue(reader.frames.uncertain)
            self.assertIs(reader.advance.timers.current, timer)
            timer.fire()
            self.assertEqual(reader.advance.frame_request.generation, chunk.generation)
            controller.navigation.advance.input.assert_not_called()
            self.assertEqual(
                controller.navigation.transitions.ocr_purpose(),
                "current-canonical-recheck",
            )
            reader.ocr.run(stopped_worker)
            self.assertFalse(reader.frames.uncertain)
            self.assertEqual(reader.active_generation, chunk.generation)
            self.assertIsNone(reader.advance.timers.current)
            controller.navigation.advance.input.assert_not_called()
            reader.frames.latest = replace(
                reader.frames.latest,
                frame=object(),
                captured_at=reader.advance.frame_request.requested_at,
                version=reader.frames.latest.version + 1,
            )
            stopped_worker.clear()
            reader.ocr.run(stopped_worker)

        reader.speech_executor.submit.assert_not_called()
        controller.navigation.advance.input.assert_called_once_with(ANY)
        self.assertEqual(controller.navigation.advance.last_dispatched, lease)
        self.assertEqual(cursor.state, StoryCursorState.WAITING_TRANSITION)
        reader.report_error.assert_not_called()

    def test_uncertain_canonical_occurrence_keeps_active_speech_and_user_suppression(
        self,
    ):
        for control in ("playing", "clear", "stop"):
            with self.subTest(control=control):
                controller, lines, _pipeline = self._sequence_controller()
                reader = self._sequence_reader(controller, interrupt_speech=Mock())
                reader.active_generation = 4
                cursor = controller.navigation.cursor
                cursor.anchor_event("event-1")
                cursor.begin_playback()
                reader.playback.current = SpeechChunk(
                    4, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
                )
                if control == "clear":
                    controller.clear_speech_queue()
                elif control == "stop":
                    controller.emergency_stop()
                calls = reader.interrupt_speech.call_count
                controller.recognition.evidence.uncertain(
                    OCRResult("Narrator", "noise", 0, "test", 1), 60
                )
                self.assertEqual(reader.interrupt_speech.call_count, calls)
                self.assertEqual(
                    reader.suppressed_generation, None if control == "playing" else 4
                )
                reader.bind_current_frame_route()
                reader.advance.ready_generation = 4
                with patch("vntts.reading.advance.timers.Timer"):
                    reader.advance.maybe_schedule()
                self.assertIsNone(reader.advance.timers.current)

    def _live_ocr_check(self, reader):
        snapshot = FrameSnapshot(object(), visible=True, version=1)
        reader.frames.latest = snapshot
        return LiveOCRCheck(
            reader,
            snapshot,
            reader.run_id,
            reader.frames.epoch,
            reader.ocr_purpose(),
            reader.stable_frame_owner(),
        )

    def test_uncertainty_admission_serializes_pause_resume_with_state_mutation(self):
        for canonical in (False, True):
            with self.subTest(canonical=canonical):
                controller, _lines, _pipeline = self._sequence_controller()
                reader = self._sequence_reader(controller)
                if canonical:
                    controller.navigation.cursor.anchor_event("event-1")
                reader.active_generation = 1
                check = self._live_ocr_check(reader)
                validate = check.state_refusal_locked
                requested, attempted = Event(), Event()
                order = []

                def control():
                    requested.wait(3)
                    acquired = reader.state_lock.acquire(blocking=False)
                    attempted.set()
                    if not acquired:
                        reader.state_lock.acquire()
                    try:
                        order.append("control")
                        reader.toggle_pause()
                        reader.toggle_pause()
                    finally:
                        reader.state_lock.release()

                def validate_locked():
                    refusal = validate()
                    order.append("validated")
                    requested.set()
                    self.assertTrue(attempted.wait(3))
                    return refusal

                mutation_name = "invalidate_observation"
                mutation = getattr(reader, mutation_name)

                def mutate(*args):
                    order.append("mutation")
                    return mutation(*args)

                caller = Thread(target=control)
                caller.start()
                try:
                    with (
                        patch.object(reader, mutation_name, side_effect=mutate),
                        patch.object(
                            LiveOCRCheck,
                            "state_refusal_locked",
                            side_effect=validate_locked,
                        ),
                    ):
                        controller.recognition.evidence.uncertain(
                            OCRResult("Narrator", "noise", 0, "test", 1),
                            60,
                            check=check,
                        )
                finally:
                    requested.set()
                    caller.join(3)
                self.assertFalse(caller.is_alive())
                self.assertEqual(order, ["validated", "mutation", "control"])
                self.assertTrue(reader.frames.uncertain)
                self.assertIsNone(reader.suppressed_generation)

    def test_uncertainty_diagnostics_run_after_story_and_reader_locks(self):
        controller, _lines, _pipeline = self._sequence_controller()
        reader = self._sequence_reader(controller, accept_chunk=lambda chunk: chunk)
        reader.active_generation = 1
        pending = Future()
        reader.speech_executor.submit.return_value = pending
        reader.speech.schedule([SpeechChunk(1, "Narrator", "Line")])
        cleanups = []

        def probe_locks():
            acquired = []
            for lock in (controller.navigation.lock, reader.state_lock):
                available = lock.acquire(blocking=False)
                acquired.append(available)
                if available:
                    lock.release()
            return acquired

        def cleanup(kind):
            with ThreadPoolExecutor(max_workers=1) as executor:
                self.assertEqual(executor.submit(probe_locks).result(3), [True, True])
            cleanups.append(kind)

        pending.add_done_callback(lambda _future: cleanup("future"))
        reader.interrupt_speech = lambda: cleanup("interrupt")
        reader.pipeline.handler = lambda *_args, **_details: cleanup("event")
        controller.recognition.evidence.uncertain(
            OCRResult("Narrator", "noise", 0, "test", 1),
            60,
            check=self._live_ocr_check(reader),
        )
        self.assertFalse(pending.cancelled())
        self.assertEqual(cleanups, ["event"])
        self.assertIsNone(reader.suppressed_generation)
        self.assertTrue(reader.frames.uncertain)

    def _assert_uncertain_audio_events(self, reader, events):
        invalidations = [
            item for item in events if item[0] == "observation-invalidated"
        ]
        self.assertEqual(len(invalidations), 2)
        details = invalidations[-1][2]
        self.assertEqual(details["reason"], "ocr-uncertain")
        self.assertEqual(details["ocr_confidence"], 10)
        self.assertEqual(details["minimum_confidence"], 60)
        self.assertEqual(details["run_id"], reader.run_id)
        self.assertEqual(
            details["playback_id"], reader.playback.last_dispatched.playback_id
        )
        self.assertNotIn("noise", repr(details))

    def test_nonsequence_uncertainty_retains_admitted_audio_and_recovery_deduplicates(
        self,
    ):
        from tests.reading.test_live import QueuedExecutor

        controller = AppController(AppSettings(), tts_factory=Mock())
        speech, playback = QueuedExecutor(), QueuedExecutor()
        tracker = IncrementalDialogTracker()
        advance, interrupt = Mock(), Mock()
        events = []
        played = []
        reader = self._sequence_reader(
            controller,
            speech_executor=speech,
            playback_executor=playback,
            tracker_factory=lambda **_: tracker,
            dialog_observed=lambda *_: None,
            line_id_resolver=lambda *_: "story:1",
            ocr_purpose=lambda: "legacy",
            prepare_chunk=lambda _chunk: "admitted audio",
            interrupt_speech=interrupt,
            auto_advance=advance,
            pipeline_event_handler=lambda stage, generation, at, **details: (
                events.append((stage, generation, details))
            ),
        )
        chunks = tracker.observe_canonical("Alice", "Trusted line.", "story:1")
        reader.requests.schedule_tracked(tracker, chunks)
        generation = reader.active_generation
        controller.recognition.evidence.uncertain(
            OCRResult("Narrator", "noise", 12, "test", 1), 60
        )
        self.assertTrue(reader.frames.uncertain)
        self.assertIsNone(reader.suppressed_generation)
        self.assertFalse(speech.jobs[0][0].cancelled())
        speech.run_next()
        self.assertEqual(len(playback.jobs), 1)

        reader.frames.latest = FrameSnapshot(
            object(), fingerprint="trusted-frame", visible=True, version=1
        )
        stopped_worker = Event()

        def recognize(_frame):
            stopped_worker.set()
            return "Alice", "Trusted line."

        reader.recognize_frame = recognize
        with patch("vntts.reading.advance.timers.Timer"):
            reader.ocr.run(stopped_worker)
        self.assertFalse(reader.frames.uncertain)
        self.assertEqual(reader.active_generation, generation)
        self.assertFalse(speech.jobs)
        self.assertEqual(len(playback.jobs), 1)

        def play(chunk, audio):
            controller.recognition.evidence.uncertain(
                OCRResult("Narrator", "more noise", 10, "test", 1), 60
            )
            self.assertTrue(reader.playback.wait_until_playable(chunk))
            played.append(audio)

        reader.play_prepared = play
        playback.run_next()
        self.assertEqual(played, ["admitted audio"])
        self.assertTrue(reader.frames.uncertain)
        self.assertIsNone(reader.advance.timers.current)
        advance.assert_not_called()
        interrupt.assert_not_called()
        self.assertFalse(any(stage == "queue-cancelled" for stage, _, _ in events))
        self._assert_uncertain_audio_events(reader, events)
        reader.report_error.assert_not_called()

    def test_confirmed_new_line_after_uncertainty_keeps_accepted_speech(self):
        from tests.reading.test_live import QueuedExecutor

        controller = AppController(AppSettings(), tts_factory=Mock())
        speech, playback = QueuedExecutor(), QueuedExecutor()
        prepare = Mock(side_effect=lambda chunk: chunk.text)
        reader = self._sequence_reader(
            controller,
            speech_executor=speech,
            playback_executor=playback,
            prepare_chunk=prepare,
        )
        tracker = IncrementalDialogTracker()
        reader.requests.schedule_tracked(
            tracker, tracker.observe_canonical("Alice", "First line.", "story:1")
        )
        old_preparation = speech.jobs[0][0]
        controller.recognition.evidence.uncertain(
            OCRResult("Narrator", "noise", 10, "test", 1), 60
        )
        reader.requests.schedule_tracked(
            tracker, tracker.observe_canonical("Bob", "Next line.", "story:2")
        )
        self.assertFalse(old_preparation.cancelled())
        for _ in range(2):
            speech.run_next()
            playback.run_next()
        self.assertEqual(
            [c.args[0].text for c in prepare.call_args_list],
            ["First line.", "Next line."],
        )
        self.assertEqual(
            [c.args[1] for c in reader.play_prepared.call_args_list],
            ["First line.", "Next line."],
        )
        reader.report_error.assert_not_called()

    def test_nonsequence_uncertainty_preserves_explicit_cancellation(self):
        from tests.reading.test_live import QueuedExecutor

        for control in ("skip", "clear", "stop", "replacement"):
            with self.subTest(control=control):
                controller = AppController(AppSettings(), tts_factory=Mock())
                speech, playback = QueuedExecutor(), QueuedExecutor()
                reader = self._sequence_reader(
                    controller,
                    speech_executor=speech,
                    playback_executor=playback,
                    prepare_chunk=lambda _chunk: "admitted audio",
                    interrupt_speech=Mock(return_value=True),
                )
                reader.requests.enqueue_line("Alice", "Trusted line.")
                speech.run_next()
                pending, _, (chunk, _) = playback.jobs[0]
                reader.playback.current = chunk
                if control == "skip":
                    reader.skip_current()
                elif control == "clear":
                    reader.clear_queue()
                elif control == "stop":
                    reader.emergency_stop()
                else:
                    reader._set_generation(reader.active_generation + 1)
                controller.recognition.evidence.uncertain(
                    OCRResult("Narrator", "noise", 10, "test", 1), 60
                )
                self.assertEqual(
                    reader.playback.wait_until_playable(chunk), control == "replacement"
                )
                playback.run_next()
                self.assertEqual(
                    reader.play_prepared.call_count, int(control == "replacement")
                )
                if control in {"clear", "stop"}:
                    self.assertTrue(pending.cancelled())
                reader.report_error.assert_not_called()

    def test_terminal_advance_timeout_during_focus_check_rejects_old_uncertainty(self):
        from vntts.reading.advance.confirmation import PendingAdvance

        controller, _lines, _pipeline = self._sequence_controller()
        controller.speech_backend = GeneratedAudioFallbackBackend(
            Mock(), Mock(), controller.dialogue_matcher, audio_output=Mock()
        )
        reader = self._sequence_reader(controller)
        reader.active_generation = reader.advance.last_dispatched_generation = 1
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.dispatch_advance()
        controller.navigation.advance.dispatch_lease = SequenceEventLease(
            "event-1", cursor.occurrence_id
        )
        reader.advance.confirmation.pending = PendingAdvance(
            1, requires_cursor_confirmation=True
        )
        check = self._live_ocr_check(reader)
        self.assertEqual(check.purpose, "expected-successor-prefix")

        def expire_during_probe():
            reader.capture.focus_probe = lambda: True
            reader.advance.confirmation._confirmation_expired(1, 1, terminal=True)
            return True

        reader.capture.focus_probe = expire_during_probe
        controller.status_handler = Mock()
        controller.recognition.evidence.admit_uncertain(
            OCRUncertainError(OCRResult("Narrator", "noise", 0, "test", 1), 60),
            check,
        )

        self.assertEqual(reader.ocr_purpose(), "post-advance-recovery")
        self.assertIsNone(reader.advance.confirmation.pending)
        self.assertFalse(reader.frames.uncertain)
        controller.status_handler.assert_not_called()

    def test_uncertainty_rechecks_the_frame_after_unlocked_focus_probe(self):
        controller, _lines, _pipeline = self._sequence_controller()
        reader = self._sequence_reader(controller)
        check = self._live_ocr_check(reader)
        acquired = []

        def replace_frame():
            navigation = controller.navigation.lock
            if not navigation.acquire(blocking=False):
                return
            navigation.release()
            if not reader.state_lock.acquire(blocking=False):
                return
            try:
                acquired.append(True)
                reader.frames.publish_locked(
                    object(),
                    fingerprint="new",
                    captured_at=None,
                    visible=True,
                    complete=True,
                )
            finally:
                reader.state_lock.release()

        def focus():
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(replace_frame).result(timeout=3)
            return True

        reader.capture.focus_probe = focus
        controller.status_handler = Mock()
        controller.recognition.evidence.admit_uncertain(
            OCRUncertainError(OCRResult("Narrator", "noise", 0, "test", 1), 60),
            check,
        )

        self.assertEqual(acquired, [True])
        self.assertFalse(reader.frames.uncertain)
        controller.status_handler.assert_not_called()

    def test_stale_uncertainty_cannot_invalidate_current_occurrence(self):
        controller, _lines, _pipeline = self._sequence_controller()
        reader = self._sequence_reader(controller)
        controller.navigation.cursor.anchor_event("event-1")
        before = controller.observation_serial
        check = self._live_ocr_check(reader)
        reader.frames.invalidate_locked()
        controller.recognition.evidence.admit_uncertain(
            OCRUncertainError(OCRResult("Narrator", "noise", 0, "test", 1), 60),
            check,
        )
        self.assertEqual(controller.observation_serial, before)
        self.assertFalse(reader.frames.uncertain)
        self.assertIsNone(reader.suppressed_generation)

    def test_other_chapter_indexed_recovery_is_explicit_once_and_manual(self):
        controller, lines, _pipeline = self._sequence_controller()
        third = replace(
            lines[0],
            line_id="reverse1999:2:111",
            chapter="2",
            sequence=111,
            text="An indexed replacement.",
            text_sha256=text_sha256("An indexed replacement."),
        )
        controller.dialogue_matcher = DialogueMatcher((*lines, third))
        plan = controller.navigation.plan
        plan.events["event-111"] = replace(
            plan.events["event-2"],
            event_id="event-111",
            chapter=third.chapter,
            sequence=111,
            line_id=third.line_id,
        )
        plan.event_id_by_line_id[third.line_id] = "event-111"
        controller.live_reader = Mock(
            run_id="run",
            active_generation=1,
            emergency_stopped=False,
            is_running=True,
            frames=ReaderFrames(),
        )
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.cursor.dispatch_advance()
        self.assertFalse(controller.dialogues.observe(third.speaker, third.text))
        self.assertEqual(
            controller.get_live_sequence_status().indexed_current_event_id, "event-111"
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        controller.dialogues.observe(None, "")
        self.assertIsNone(
            controller.get_live_sequence_status().indexed_current_event_id
        )
        self.assertFalse(controller.read_indexed_current_dialogue())
        self.assertFalse(controller.dialogues.observe(third.speaker, third.text))
        self.assertTrue(controller.read_indexed_current_dialogue())
        controller.live_reader.bind_current_frame_route.assert_called_once_with(
            current=ANY
        )
        controller.live_reader.requests.enqueue_line.assert_called_once_with(
            third.speaker,
            third.text,
            current=ANY,
            line_id=third.line_id,
            auto_advance_block_reason="explicit-current-read-manual-continuation",
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-111")
        self.assertFalse(controller.read_indexed_current_dialogue())

    def test_live_playback_preserves_safe_failure_type_and_actual_pcm_clock(self):
        for error_type in (
            TTSConfigurationError,
            TTSSynthesisError,
            AudioPlaybackError,
        ):
            with self.subTest(error_type=error_type):
                controller = AppController(AppSettings(), tts_factory=Mock())
                controller.live_reader = Mock()
                controller.speech_backend = StubTypedPlaybackBackend(
                    PlaybackOutcome(
                        PlaybackStatus.FAILED, 12, error="failed", error_type=error_type
                    )
                )
                with self.assertRaises(error_type):
                    controller.dialogue_playback.play(
                        SpeechChunk(1, "Narrator", "text"),
                        controller.speech_backend.prepared,
                    )
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(
                PlaybackStatus.COMPLETED,
                12,
                first_audio_at=123.456,
                first_audio_ms=999,
                onset_provenance="measured",
            )
        )
        controller.dialogue_playback.play(
            SpeechChunk(2, "Narrator", "text"), controller.speech_backend.prepared
        )
        controller.live_reader.pipeline.first_pcm.assert_called_once()
        self.assertEqual(
            controller.live_reader.pipeline.first_pcm.call_args.args, (123.456,)
        )

    def test_reloading_sequence_plan_clears_prefix_transition_ownership(self):
        controller, _lines, _pipeline = self._sequence_controller()
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.advance.dispatch_lease = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )
        controller.navigation.prefix.pending = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )

        self.assertTrue(controller.navigation.load_plan())

        self.assertIsNone(controller.navigation.advance.dispatch_lease)
        self.assertIsNone(controller.navigation.prefix.pending)
        self.assertEqual(
            controller.navigation.cursor.state, StoryCursorState.UNSYNCHRONIZED
        )

    def test_sequence_timeout_recovers_only_from_bounded_dialogue_ocr(self):
        controller, lines, _pipeline = self._sequence_controller()
        unrelated = replace(
            lines[0],
            line_id="reverse1999:2:1",
            chapter="2",
            text="Unrelated words.",
            text_sha256=text_sha256("Unrelated words."),
        )
        controller.dialogue_matcher = DialogueMatcher((*lines, unrelated))
        reader = Mock(
            active_generation=1,
            advance=Mock(failed_generation=None, last_dispatched_generation=1),
            frames=ReaderFrames(),
        )
        controller.live_reader = reader
        controller.dialog_handler = Mock()
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.cursor.dispatch_advance()

        self.assertEqual(
            controller.navigation.transitions.ocr_purpose(),
            "visible-dialogue-confirmation",
        )
        reader.advance.failed_generation = 1
        reader.advance.last_dispatched_generation = None
        self.assertEqual(
            controller.navigation.transitions.ocr_purpose(),
            "visible-dialogue-confirmation",
        )
        reader.advance.last_dispatched_generation = 1
        self.assertEqual(
            controller.navigation.transitions.ocr_purpose(), "post-advance-recovery"
        )

        self.assertFalse(
            controller.dialogues.observe(unrelated.speaker, unrelated.text)
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        self.assertEqual(
            controller.navigation.cursor.state, StoryCursorState.WAITING_TRANSITION
        )
        self.assertEqual(
            controller.dialogues.observe(lines[1].speaker, lines[1].text),
            (lines[1].speaker, lines[1].text),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        controller.dialog_handler.assert_called_once_with(
            lines[1].speaker, lines[1].text
        )
        self.assertEqual(
            controller.navigation.transitions.ocr_purpose(),
            "visible-dialogue-confirmation",
        )

    def test_short_lookahead_cannot_skip_intervening_speaker_after_old_frame(self):
        texts = (
            (
                "Cornerstone",
                "I'm afraid I won't be handling your make-up assignment. You'll have to ask those old gentlemen in the office when applications open.",
            ),
            (
                "Duvalle",
                "No, Professor. I was just curious: What do you think the buildings of the future will look like?",
            ),
            ("Cornerstone", "Me?"),
        )
        lines = tuple(
            ChapterDialogue(f"line-{i}", "1", i, speaker, text, text_sha256(text))
            for i, (speaker, text) in enumerate(texts, 1)
        )
        plan = stub_live_sequence_plan(*lines)
        for i in (1, 2):
            plan.events[f"event-{i}"] = replace(
                plan.events[f"event-{i}"],
                control="automatic",
                successors=(f"event-{i + 1}",),
            )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialogue_matcher=DialogueMatcher(lines),
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.live_reader = Mock(is_running=True, active_generation=1)
        controller.dialog_handler = Mock()
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()

        old_text = lines[0].text.replace("gentlemen", "gentlernen")
        self.assertEqual(
            controller.dialogues.observe("Cornerstone", old_text), texts[0]
        )
        self.assertEqual(cursor.current_event_id, "event-1")
        controller.dialog_handler.reset_mock()
        self.assertFalse(controller.dialogues.observe("Cornerstone", "No, Professor"))
        self.assertEqual(cursor.current_event_id, "event-1")
        controller.dialog_handler.assert_not_called()

        self.assertEqual(controller.dialogues.observe(*texts[1]), texts[1])
        self.assertEqual(cursor.current_event_id, "event-2")
        controller.dialog_handler.assert_called_once_with(*texts[1])
        cursor.begin_playback()
        cursor.finish_playback()
        self.assertEqual(controller.dialogues.observe(*texts[2]), texts[2])
        self.assertEqual(cursor.current_event_id, "event-3")

    def test_successor_prefetch_rejects_same_event_new_occurrence_before_or_during_work(
        self,
    ):
        from tests.reading.test_live import QueuedExecutor

        for reanchor_before_work in (True, False):
            with self.subTest(reanchor_before_work=reanchor_before_work):
                controller, lines, pipeline = self._sequence_controller()
                backend = Mock()
                pending = PreparedPlayback(object(), None, None, None, "test:fresh")
                backend.prepare_playback.return_value = pending
                controller.speech_backend = backend
                controller.speech_executor = QueuedExecutor()
                controller.navigation.cursor.anchor_event("event-1")
                lease = controller.navigation.playback.begin(
                    SpeechChunk(
                        1, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
                    )
                )
                self.assertEqual(len(controller.speech_executor.jobs), 1)

                def reanchor():
                    with controller.navigation.lock:
                        controller.navigation.cursor.reset("prefetch-race")
                        controller.navigation.cursor.anchor_event(
                            "event-1", "same-event-resync"
                        )

                def materialize(_prepared, *, cancellation):
                    self.assertFalse(cancellation())
                    reanchor()
                    self.assertTrue(cancellation())
                    return replace(pending, generation_completed=True)

                backend.materialize_prepared.side_effect = materialize
                if reanchor_before_work:
                    reanchor()
                self.assertEqual(
                    controller.speech_executor.run_next().result(), "stale"
                )
                if reanchor_before_work:
                    backend.prepare_playback.assert_not_called()
                    backend.materialize_prepared.assert_not_called()
                else:
                    backend.materialize_prepared.assert_called_once_with(
                        pending, cancellation=ANY
                    )
                self.assertFalse(controller.speech_executor.jobs)
                self.assertEqual(
                    pipeline.call_args.args[0], "sequence-successor-prefetch"
                )
                self.assertEqual(pipeline.call_args.kwargs["outcome"], "stale")
                self.assertEqual(
                    controller.navigation.cursor.current_event_id, lease.event_id
                )
                self.assertGreater(
                    controller.navigation.cursor.occurrence_id, lease.occurrence_id
                )
                self.assertEqual(
                    controller.navigation.cursor.state, StoryCursorState.LOCKED
                )
                self.assertIsNone(controller.navigation.visits.terminal)
                self.assertIsNone(controller.navigation.advance.last_dispatched)

    def test_changed_output_keeps_story_position_without_requesting_resync(self):
        controller, lines, pipeline = self._sequence_controller()
        controller.navigation.cursor.anchor_event("event-1")
        line = lines[0]
        lease = controller.navigation.playback.begin(
            SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        )
        controller.navigation.playback.finish(
            lease,
            PlaybackOutcome(
                PlaybackStatus.INTERRUPTED,
                50,
                first_audio_ms=1,
                error_type=AudioDeviceChangedError,
            ),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        self.assertFalse(controller.navigation.cursor.can_auto_advance)
        status = controller.get_live_sequence_status()
        self.assertFalse(status.recovery_required)
        self.assertIn("Audio output changed", status.guidance)
        self.assertEqual(pipeline.call_args.kwargs["outcome"], "interrupted")

    def test_terminal_audio_requires_success_or_actual_first_pcm(self):
        for status, first_audio_ms, sealed in (
            (PlaybackStatus.COMPLETED, None, True),
            (PlaybackStatus.INTERRUPTED, 0.0, True),
            (PlaybackStatus.INTERRUPTED, None, False),
            (PlaybackStatus.INTERRUPTED, True, False),
        ):
            with self.subTest(status=status, first_audio_ms=first_audio_ms):
                controller, lines, _pipeline = self._sequence_controller()
                controller.navigation.cursor.anchor_event("event-1")
                lease = controller.navigation.playback.begin(
                    SpeechChunk(
                        1, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
                    )
                )
                completed = status == PlaybackStatus.COMPLETED
                self.assertEqual(
                    controller.navigation.playback.finish(
                        lease,
                        PlaybackOutcome(
                            status,
                            1.0,
                            first_audio_ms=first_audio_ms,
                            audio_source="generated",
                        ),
                    ),
                    completed,
                )
                self.assertEqual(
                    controller.navigation.visits.route(lease),
                    "generated" if sealed else None,
                )
                self.assertEqual(
                    controller.navigation.cursor.reason,
                    "playback-completed" if completed else "playback-failed",
                )
                if not completed:
                    self.assertFalse(controller.navigation.cursor.can_auto_advance)

    def test_dialogue_setup_failure_releases_sequence_for_the_same_line(self):
        controller, lines, _pipeline = self._sequence_controller()
        line = lines[0]
        controller.navigation.cursor.anchor_event("event-1")
        controller.live_reader = Mock(active_generation=1, run_id="run")
        controller.speech_backend = backend = RecordingAnnouncementBackend()
        chunk = controller.navigation.playback.accept_chunk(
            SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        )
        audio = backend.prepare_playback(line.speaker, line.text)

        with (
            patch.object(
                controller.audio_diagnostics,
                "describe_source",
                side_effect=RuntimeError("Source unavailable"),
            ),
            self.assertRaisesRegex(RuntimeError, "Source unavailable"),
        ):
            controller.dialogue_playback.play(chunk, audio)

        self.assertFalse(controller.navigation.visits.active)
        self.assertIsNone(controller.navigation.visits.terminal)
        self.assertFalse(controller.navigation.cursor.can_auto_advance)
        self.assertEqual(controller.navigation.cursor.reason, "playback-failed")
        self.assertEqual(backend.play_calls, [])
        self.assertTrue(controller.dialogue_playback.play(chunk, audio))
        self.assertEqual(backend.play_calls, [(line.speaker, line.text)])
        self.assertTrue(controller.navigation.cursor.can_auto_advance)

    def test_source_completion_while_paused_keeps_sequence_lease_until_resume(self):
        controller, lines, _pipeline = self._sequence_controller()
        reader = self._sequence_reader(controller)
        controller.navigation.cursor.anchor_event("event-1")
        chunk = SpeechChunk(
            1, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
        )
        reader.active_generation = 1
        chunk = reader.speech.admit(chunk)
        reader.playback.current = chunk
        route = SourceAudioRoute(
            PreparedSourceAudioPassThrough(
                lines[0].line_id, text_sha256(lines[0].text), completion_seconds=1.0
            ),
            stub_route_trace("source-game", lines[0].line_id),
        )
        outcome = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            1.0,
            first_audio_ms=0.0,
            audio_source="source-game",
        )

        def dispatch(*_args):
            reader.toggle_pause()
            return outcome

        def resume(completing):
            self.assertIs(completing, chunk)
            self.assertTrue(reader.paused)
            self.assertEqual(len(controller.navigation.visits.active), 1)
            self.assertIsNone(controller.navigation.visits.terminal)
            self.assertFalse(controller.navigation.cursor.can_auto_advance)
            self.assertIs(reader.playback.current, chunk)
            self.assertNotIn(chunk.attempt, reader.speech.completed)
            reader.toggle_pause()
            return True

        with (
            patch.object(
                controller.dialogue_playback, "dispatch", side_effect=dispatch
            ),
            patch.object(reader.playback, "wait_until_playable", side_effect=resume),
        ):
            self.assertTrue(controller.dialogue_playback.play(chunk, route))
        self.assertFalse(controller.navigation.visits.active)
        self.assertIsNotNone(controller.navigation.visits.terminal)
        self.assertTrue(controller.navigation.cursor.can_auto_advance)

    def test_pause_after_announcement_retains_lease_and_dispatches_dialogue_once(self):
        controller, lines, _pipeline = self._sequence_controller()
        reader = self._sequence_reader(controller)
        controller.navigation.cursor.anchor_event("event-1")
        reader.active_generation = 1
        chunk = reader.speech.admit(
            SpeechChunk(1, lines[0].speaker, lines[0].text, line_id=lines[0].line_id)
        )
        reader.playback.current = chunk
        announcement = LiveTTSRoute(
            PreparedPlayback("announcement", None, None, None, "live:test"),
            stub_route_trace("live-accessibility-announcement"),
        )
        dialogue = PreparedPlayback("dialogue", None, None, None, "live:test")
        played = []

        def play(prepared, *, playback_guard):
            self.assertTrue(playback_guard())
            played.append(prepared.payload)
            if prepared.payload == "announcement":
                reader.toggle_pause()
            else:
                self.assertFalse(reader.paused)
            return PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live")

        controller.speech_backend = SimpleNamespace(play_prepared=play)
        wait = reader.playback.wait_until_playable

        def resume(completing):
            if reader.paused:
                self.assertEqual(played, ["announcement"])
                self.assertEqual(len(controller.navigation.visits.active), 1)
                self.assertIsNone(controller.navigation.visits.terminal)
                self.assertIs(reader.playback.current, chunk)
                self.assertFalse(controller.navigation.cursor.can_auto_advance)
                reader.toggle_pause()
            return wait(completing)

        with patch.object(reader.playback, "wait_until_playable", side_effect=resume):
            self.assertTrue(
                controller.dialogue_playback.play(
                    chunk,
                    PreparedLiveChunkRoutes(dialogue, announcement, chunk.character),
                )
            )
        self.assertEqual(played, ["announcement", "dialogue"])
        self.assertFalse(controller.navigation.visits.active)
        self.assertTrue(controller.navigation.cursor.can_auto_advance)

    def test_terminal_route_conflicts_keep_the_first_route_and_desynchronize(self):
        for silent in (True, False):
            with self.subTest(silent=silent):
                controller, lines, _pipeline = self._sequence_controller()
                if silent:
                    plan = controller.navigation.plan
                    plan.events["event-1"] = replace(
                        plan.events["event-1"], kind="silent", line_id=None
                    )
                    controller.navigation.cursor.anchor_event("event-1")
                    lease = SequenceEventLease(
                        "event-1", controller.navigation.cursor.occurrence_id
                    )
                    with controller.navigation.lock:
                        self.assertTrue(
                            controller.navigation.mark_silence_locked("event-1")
                        )
                        self.assertTrue(
                            controller.navigation.mark_silence_locked("event-1")
                        )
                    self.assertEqual(
                        controller.navigation.visits.route(lease), "silence"
                    )
                else:
                    controller.navigation.cursor.anchor_event("event-1")
                    lease = controller.navigation.playback.begin(
                        SpeechChunk(
                            1, lines[0].speaker, lines[0].text, line_id=lines[0].line_id
                        )
                    )
                controller.navigation.visits.terminal = TerminalRoute(
                    lease, "competing-route"
                )
                if silent:
                    with controller.navigation.lock:
                        accepted = controller.navigation.mark_silence_locked("event-1")
                else:
                    accepted = controller.navigation.playback.finish(
                        lease,
                        PlaybackOutcome(
                            PlaybackStatus.COMPLETED, 1.0, audio_source="game"
                        ),
                    )
                self.assertFalse(accepted)
                self.assertEqual(
                    controller.navigation.cursor.state, StoryCursorState.DESYNCHRONIZED
                )
                self.assertEqual(
                    controller.navigation.cursor.reason,
                    "conflicting-terminal-audio-route",
                )
                self.assertEqual(
                    controller.navigation.visits.route(lease),
                    "competing-route",
                )
                self.assertFalse(controller.navigation.cursor.can_auto_advance)

    def test_explicit_anchor_survives_first_start_and_next_start_invalidates_old_lease(
        self,
    ):
        controller, lines, _pipeline = self._sequence_controller()
        controller.live_reader = stub_live_reader()
        self.assertTrue(controller.live_sequence_picker().select("event-1"))
        self.assertTrue(controller.navigation.explicit_anchor_pending)
        anchored = controller.navigation.cursor.snapshot()
        self.assertTrue(controller.toggle_live())
        self.assertFalse(controller.navigation.explicit_anchor_pending)
        self.assertEqual(controller.navigation.cursor.snapshot(), anchored)
        old_lease = controller.navigation.playback.begin(
            SpeechChunk(1, lines[0].speaker, lines[0].text, line_id=lines[0].line_id)
        )
        playing = controller.navigation.cursor.snapshot()
        self.assertFalse(controller.toggle_live())
        self.assertEqual(controller.navigation.cursor.snapshot(), playing)
        self.assertTrue(controller.toggle_live())
        self.assertEqual(
            controller.navigation.cursor.state, StoryCursorState.UNSYNCHRONIZED
        )
        self.assertEqual(controller.navigation.cursor.reason, "live-session-started")
        self.assertGreater(
            controller.navigation.cursor.occurrence_id, old_lease.occurrence_id
        )
        controller.navigation.cursor.anchor_event("event-1")
        new_lease = controller.navigation.playback.begin(
            SpeechChunk(2, lines[0].speaker, lines[0].text, line_id=lines[0].line_id)
        )
        completed = PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="game")
        self.assertFalse(controller.navigation.playback.finish(old_lease, completed))
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.PLAYING)
        self.assertTrue(controller.navigation.playback.finish(new_lease, completed))
        self.assertEqual(controller.navigation.visits.route(new_lease), "game")

    def test_stale_playback_lease_cannot_finish_a_resynced_same_event(self):
        text = "The same event is explicitly revisited."
        line = ChapterDialogue(
            "reverse1999:1:1",
            "1",
            1,
            "Rhiannon",
            text,
            text_sha256(text),
        )
        matcher = DialogueMatcher((line,))
        plan = stub_live_sequence_plan(line)
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        routed = controller.dialogues.observe("Rhiannon", text)
        chunk = SpeechChunk(1, *routed, line_id=line.line_id)
        stale_lease = controller.navigation.playback.begin(chunk)

        controller.navigation.cursor.anchor_event("event-1", "explicit-user-resync")
        current_lease = controller.navigation.playback.begin(chunk)

        completed = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            1.0,
            audio_source="game",
        )
        self.assertFalse(controller.navigation.playback.finish(stale_lease, completed))
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.PLAYING)
        self.assertTrue(controller.navigation.playback.finish(current_lease, completed))
        self.assertEqual(controller.navigation.cursor.reason, "playback-completed")
        self.assertIsNone(controller.navigation.visits.route(stale_lease))
        self.assertEqual(
            controller.navigation.visits.route(current_lease),
            "game",
        )

        controller.navigation.cursor.anchor_event("event-1", "revisit")
        audible_lease = controller.navigation.playback.begin(chunk)
        interrupted = PlaybackOutcome(
            PlaybackStatus.INTERRUPTED,
            5000.0,
            first_audio_ms=3.0,
            audio_source="generated",
        )

        self.assertFalse(
            controller.navigation.playback.finish(audible_lease, interrupted)
        )
        self.assertEqual(
            controller.navigation.visits.route(audible_lease),
            "generated",
        )
        self.assertIsNone(controller.navigation.playback.begin(chunk))

    @staticmethod
    def _complete_sequence_event(controller, event_id):
        controller.navigation.cursor.anchor_event(event_id)
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.visits.seal(
            SequenceEventLease(event_id, controller.navigation.cursor.occurrence_id),
            "test",
            visible=True,
        )

    def test_sequence_audio_auto_dispatch_is_cursor_and_focus_guarded(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": "Rhiannon",
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, text in (
                (1, "First line."),
                (2, "Second canonical line that remains stable."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            "event-1": LiveSequenceEvent(
                "event-1",
                "1",
                1,
                "speech",
                "automatic",
                ("event-2",),
                "reverse1999:1:1",
            ),
            "event-2": LiveSequenceEvent(
                "event-2",
                "1",
                2,
                "speech",
                "terminal",
                (),
                "reverse1999:1:2",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), tuple(events)),),
            events,
            {
                "reverse1999:1:1": "event-1",
                "reverse1999:1:2": "event-2",
            },
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
                capture_mode="window",
                auto_advance_enabled=True,
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        live_backend = Mock(
            name="pocket-tts",
            capabilities=SpeechBackendCapabilities(True, True, False),
        )
        live_backend.name = "pocket-tts"
        generated_backend = GeneratedAudioFallbackBackend(
            live_backend,
            Mock(),
            matcher,
            audio_output=Mock(),
        )
        generated_backend.reserve_generated_line_for_early_playback = Mock(
            return_value=True
        )
        controller.speech_backend = generated_backend
        controller.live_reader = Mock(active_generation=7)
        controller.live_reader.state_lock = RLock()
        controller.capture_target = Mock()
        controller.capture_target.is_focused.return_value = True
        controller._offer_unknown_speaker_mapping = Mock(return_value=False)
        controller.navigation.advance.input = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )
        self._complete_sequence_event(controller, "event-1")

        callback = controller.navigation.advance.callback()

        self.assertTrue(callback())
        self.assertEqual(
            controller.navigation.cursor.state,
            StoryCursorState.WAITING_TRANSITION,
        )
        self.assertFalse(callback())
        controller.navigation.advance.input.assert_called_once_with(ANY)
        self.assertEqual(pipeline[-1][0][0], "sequence-key-dispatch-authorized")

        self.assertFalse(
            controller.dialogues.observe(
                "Hotelier",
                "A transitional OCR frame that is not the expected successor.",
            )
        )
        self.assertEqual(
            controller.navigation.cursor.state,
            StoryCursorState.WAITING_TRANSITION,
        )
        self.assertFalse(controller.dialogues.observe("Narrator", ""))
        controller.history.add("Rhiannon", "Second canonical line that")

        self.assertEqual(
            controller.dialogues.observe(
                "Rhiannon",
                "Second canonical line that",
            ),
            CanonicalDialogRoute(
                "Rhiannon", "Second canonical line that remains stable."
            ),
        )
        generated_backend.reserve_generated_line_for_early_playback.assert_called_once_with(
            matcher.dialogue[1]
        )
        controller._offer_unknown_speaker_mapping.assert_not_called()
        controller.live_reader.advance.confirm_pending.assert_called_once_with()
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.LOCKED)
        self.assertEqual(
            [entry.text for entry in controller.history.snapshot()],
            ["Second canonical line that"],
        )

        controller.navigation.cursor.reset()
        self._complete_sequence_event(controller, "event-1")
        controller.capture_target = Mock()
        controller.capture_target.is_focused.return_value = False
        controller.navigation.advance.input.reset_mock()

        refusal = callback()

        self.assertFalse(refusal)
        self.assertEqual(refusal.reason, "focus-wait")
        controller.capture_target.is_focused.assert_called_once_with()
        controller.navigation.advance.input.assert_not_called()

    def test_symbols_route_once_and_respect_manual_advance(self):
        image = Image.new("RGB", (200, 80), "#202020")
        for x in (10, 22, 33):
            ImageDraw.Draw(image).rectangle((x, 12, x + 4, 15), fill="white")
        self.assertTrue(detect_standalone_ellipsis_frame(image, dialogue_only=True))
        for mode, symbols in (
            (mode, symbols)
            for mode in ("audio-auto", "audio-manual")
            for symbols in ("...", "?", "?!", "—", "_", "「」", "♪")
        ):
            with self.subTest(mode=mode, symbols=symbols):
                controller, lines, _pipeline = self._sequence_controller()
                controller.settings = replace(
                    controller.settings,
                    live_sequence_mode=mode,
                    capture_mode="window",
                    auto_advance_enabled=True,
                )
                plan = controller.navigation.plan
                plan.events["event-3"] = replace(
                    plan.events["event-2"], event_id="event-3", sequence=3
                )
                plan.events["event-2"] = replace(
                    plan.events["event-2"],
                    kind="silent",
                    line_id=None,
                    control="automatic",
                    successors=("event-3",),
                )
                controller.live_reader = Mock(
                    active_generation=7, frames=ReaderFrames()
                )
                controller.live_reader.state_lock = RLock()
                controller.capture_target = Mock()
                controller.capture_target.is_focused.return_value = True
                controller.navigation.advance.input = Mock(
                    return_value=AutoAdvanceAttempt(True, "dispatched")
                )
                self._complete_sequence_event(controller, "event-1")

                self.assertEqual(
                    controller.dialogues.observe(lines[0].speaker, symbols),
                    SilentDialogRoute("event-2"),
                )
                occurrence = controller.navigation.cursor.occurrence_id
                controller.dialogues.observe(lines[0].speaker, symbols)
                self.assertEqual(controller.navigation.cursor.occurrence_id, occurrence)
                self.assertEqual(controller.history.snapshot(), [])
                self.assertEqual(
                    controller.navigation.visits.route(
                        SequenceEventLease("event-2", occurrence)
                    ),
                    "silence",
                )
                callback = controller.navigation.advance.callback()
                if mode == "audio-auto":
                    self.assertTrue(callback())
                    self.assertFalse(callback())
                    controller.navigation.advance.input.assert_called_once()
                else:
                    self.assertIsNone(callback)
                    self.assertFalse(controller.navigation.advance.dispatch())
                    controller.navigation.advance.input.assert_not_called()

    def test_sequence_audio_auto_confirms_unique_immediate_silent_ellipsis(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": "Mrs. Owen",
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, text in (
                (77, "Your family was prominent back then."),
                (79, "Huh."),
                (80, "A later line prevents terminal-only inference."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            "event-77": LiveSequenceEvent(
                "event-77",
                "1",
                77,
                "speech",
                "automatic",
                ("event-78",),
                "reverse1999:1:77",
            ),
            "event-78": LiveSequenceEvent(
                "event-78",
                "1",
                78,
                "silent",
                "automatic",
                ("event-79",),
                None,
            ),
            "event-79": LiveSequenceEvent(
                "event-79",
                "1",
                79,
                "speech",
                "automatic",
                ("event-80",),
                "reverse1999:1:79",
            ),
            "event-80": LiveSequenceEvent(
                "event-80",
                "1",
                80,
                "speech",
                "terminal",
                (),
                "reverse1999:1:80",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-77",), tuple(events)),),
            events,
            {
                "reverse1999:1:77": "event-77",
                "reverse1999:1:79": "event-79",
                "reverse1999:1:80": "event-80",
            },
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
                capture_mode="window",
                auto_advance_enabled=True,
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        controller.live_reader = Mock(active_generation=20)
        controller.live_reader.frame_route_epoch_is_current.return_value = True
        controller.navigation.cursor.anchor_event("event-77")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.cursor.dispatch_advance()

        routed = controller.dialogues.observe("Mrs. Owen", "...")

        self.assertEqual(routed, SilentDialogRoute("event-78"))
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-78")
        self.assertTrue(controller.navigation.cursor.can_auto_advance)
        controller.live_reader.advance.confirm_pending.assert_called_once_with()
        self.assertEqual(pipeline[-1][0][0], "sequence-audio-auto")
        self.assertEqual(pipeline[-1][1]["match_result"], "expected-silent-symbols")

    def test_sequence_silent_ellipsis_is_not_inferred_from_unchanged_ocr(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": "Mrs. Owen",
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, text in ((77, "Before."), (79, "After."), (80, "Later."))
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            "event-77": LiveSequenceEvent(
                "event-77",
                "1",
                77,
                "speech",
                "automatic",
                ("event-78",),
                "reverse1999:1:77",
            ),
            "event-78": LiveSequenceEvent(
                "event-78",
                "1",
                78,
                "silent",
                "automatic",
                ("event-79",),
                None,
            ),
            "event-79": LiveSequenceEvent(
                "event-79",
                "1",
                79,
                "speech",
                "automatic",
                ("event-80",),
                "reverse1999:1:79",
            ),
            "event-80": LiveSequenceEvent(
                "event-80",
                "1",
                80,
                "speech",
                "terminal",
                (),
                "reverse1999:1:80",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-77",), tuple(events)),),
            events,
            {
                "reverse1999:1:77": "event-77",
                "reverse1999:1:79": "event-79",
                "reverse1999:1:80": "event-80",
            },
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.navigation.cursor.anchor_event("event-77")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()

        controller.dialogues.observe("Mrs. Owen", "Before.")
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-77")

    def test_sequence_transition_accepts_complete_short_successor(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": speaker,
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, speaker, text in (
                (1, "Mrs. Owen", "Come now. We don't make scenes here."),
                (2, "Hotelier", "This ..."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            "event-1": LiveSequenceEvent(
                "event-1",
                "1",
                1,
                "speech",
                "automatic",
                ("event-2",),
                "reverse1999:1:1",
            ),
            "event-2": LiveSequenceEvent(
                "event-2",
                "1",
                2,
                "speech",
                "terminal",
                (),
                "reverse1999:1:2",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), tuple(events)),),
            events,
            {
                "reverse1999:1:1": "event-1",
                "reverse1999:1:2": "event-2",
            },
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
                capture_mode="window",
                auto_advance_enabled=True,
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.live_reader = Mock(active_generation=7)
        controller.live_reader.state_lock = RLock()
        controller.capture_target = Mock()
        controller.capture_target.is_focused.return_value = True
        controller._offer_unknown_speaker_mapping = Mock(return_value=False)
        controller.navigation.advance.input = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.visits.seal(
            SequenceEventLease("event-1", controller.navigation.cursor.occurrence_id),
            "test",
            visible=True,
        )

        self.assertTrue(controller.navigation.advance.callback()())
        self.assertEqual(
            controller.navigation.cursor.state,
            StoryCursorState.WAITING_TRANSITION,
        )

        routed = controller.dialogues.observe("Hotelier", "This ...")

        self.assertEqual(routed, ("Hotelier", "This ..."))
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.LOCKED)
        controller.live_reader.advance.confirm_pending.assert_called_once_with()

    def test_sequence_audio_manual_reanchors_exact_known_active_chapter_line(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": "Rhiannon",
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, text in (
                (1, "Expected line."),
                (9, "Unrelated known line."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            f"event-{sequence}": LiveSequenceEvent(
                f"event-{sequence}",
                "1",
                sequence,
                "speech",
                "terminal",
                (),
                f"reverse1999:1:{sequence}",
            )
            for sequence in (1, 9)
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (
                LiveSequenceChapter(
                    "1",
                    ("event-1", "event-9"),
                    ("event-1", "event-9"),
                ),
            ),
            events,
            {f"reverse1999:1:{sequence}": f"event-{sequence}" for sequence in (1, 9)},
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )

        self.assertEqual(
            controller.dialogues.observe("Rhiannon", "Expected line."),
            ("Rhiannon", "Expected line."),
        )
        self.assertEqual(
            controller.dialogues.observe("Rhiannon", "Unrelated known line."),
            ("Rhiannon", "Unrelated known line."),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-9")
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.LOCKED)
        self.assertEqual(
            controller.dialogues.observe("Rhiannon", "Expected line."),
            ("Rhiannon", "Expected line."),
        )

    def test_sequence_manual_branch_uses_only_unique_expected_candidate(self):
        branch_rows = []
        for sequence, speaker, text in (
            (1, "Rhiannon", "Choose carefully."),
            (2, "Ada", "The left branch."),
            (3, "Bea", "The right branch."),
        ):
            branch_rows.append(
                {
                    "chapter": "1",
                    "sequence": sequence,
                    "line_id": f"reverse1999:1:{sequence}",
                    "speaker_name": speaker,
                    "text": text,
                    "text_sha256": text_sha256(text),
                }
            )
        matcher = DialogueMatcher.from_document({"dialogue": branch_rows})
        events = {
            "intro": LiveSequenceEvent(
                "intro",
                "1",
                1,
                "speech",
                "automatic",
                ("choice",),
                "reverse1999:1:1",
            ),
            "choice": LiveSequenceEvent(
                "choice",
                "1",
                2,
                "choice",
                "manual",
                ("left", "right"),
                None,
            ),
            "left": LiveSequenceEvent(
                "left",
                "1",
                2,
                "speech",
                "automatic",
                (),
                "reverse1999:1:2",
            ),
            "right": LiveSequenceEvent(
                "right",
                "1",
                3,
                "speech",
                "automatic",
                (),
                "reverse1999:1:3",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("intro",), tuple(events)),),
            events,
            {
                "reverse1999:1:1": "intro",
                "reverse1999:1:2": "left",
                "reverse1999:1:3": "right",
            },
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        controller.navigation.cursor.anchor_event("intro")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.cursor.dispatch_advance()
        status = controller.get_live_sequence_status()

        routed = controller.dialogues.observe(
            "corrupted nameplate",
            "The right branch.",
        )

        self.assertEqual(routed, ("Bea", "The right branch."))
        self.assertFalse(status.recovery_required)
        self.assertIn("resumes", status.guidance)
        self.assertEqual(controller.navigation.cursor.current_event_id, "right")
        self.assertEqual(pipeline[-1][1]["match_result"], "expected-text-only")
        self.assertNotIn("text", pipeline[-1][1])

    def test_sequence_audio_manual_requires_ocr_text_for_visible_speech_successor(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": speaker,
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, speaker, text in (
                (1, "Rhiannon", "First canonical line."),
                (3, "Hotelier", "Second canonical line."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            "event-1": LiveSequenceEvent(
                "event-1",
                "1",
                1,
                "speech",
                "automatic",
                ("event-transition",),
                "reverse1999:1:1",
            ),
            "event-transition": LiveSequenceEvent(
                "event-transition",
                "1",
                2,
                "transition",
                "passive",
                ("event-3",),
                None,
            ),
            "event-3": LiveSequenceEvent(
                "event-3",
                "1",
                3,
                "speech",
                "terminal",
                (),
                "reverse1999:1:3",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (
                LiveSequenceChapter(
                    "1",
                    ("event-1",),
                    ("event-1", "event-transition", "event-3"),
                ),
            ),
            events,
            {
                "reverse1999:1:1": "event-1",
                "reverse1999:1:3": "event-3",
            },
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        first = controller.dialogues.observe("Rhiannon", "First canonical line.")
        chunk = SpeechChunk(1, *first)

        event_id = controller.navigation.playback.begin(chunk)

        self.assertEqual(event_id.event_id, "event-1")
        self.assertEqual(controller.navigation.cursor.state, StoryCursorState.PLAYING)
        controller._offer_unknown_speaker_mapping = Mock(return_value=True)
        controller.history = Mock()
        self.assertFalse(
            controller.dialogues.observe(
                "WP",
                "Unmatched decorative OCR while canonical audio is playing.",
            )
        )
        controller._offer_unknown_speaker_mapping.assert_not_called()
        controller.history.add.assert_not_called()
        controller.navigation.playback.finish(
            event_id,
            PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0),
        )
        controller._offer_unknown_speaker_mapping.return_value = False
        self.assertEqual(
            controller.dialogues.observe("Hotelier", "Second canonical line."),
            ("Hotelier", "Second canonical line."),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-3")

    def test_sequence_playback_prefetches_unique_next_generated_line(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": speaker,
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, speaker, text in (
                (1, "Rhiannon", "First canonical line."),
                (2, "Hotelier", "Second canonical line."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            "event-1": LiveSequenceEvent(
                "event-1",
                "1",
                1,
                "speech",
                "automatic",
                ("event-2",),
                "reverse1999:1:1",
            ),
            "event-2": LiveSequenceEvent(
                "event-2",
                "1",
                2,
                "speech",
                "terminal",
                (),
                "reverse1999:1:2",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), tuple(events)),),
            events,
            {
                "reverse1999:1:1": "event-1",
                "reverse1999:1:2": "event-2",
            },
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        live_backend = Mock(
            name="pocket-tts",
            capabilities=SpeechBackendCapabilities(True, True, False),
        )
        live_backend.name = "pocket-tts"
        backend = GeneratedAudioFallbackBackend(
            live_backend,
            Mock(),
            matcher,
            audio_output=Mock(),
        )
        backend.reserve_generated_line_for_early_playback = Mock(return_value=True)
        controller.speech_backend = backend
        from tests.reading.test_live import QueuedExecutor

        controller.speech_executor = QueuedExecutor()
        controller.navigation.cursor.anchor_event("event-1")

        event_id = controller.navigation.playback.begin(
            SpeechChunk(
                1,
                "Rhiannon",
                "First canonical line.",
                line_id="reverse1999:1:1",
            )
        )

        self.assertEqual(event_id.event_id, "event-1")
        self.assertEqual(controller.speech_executor.run_next().result(), "reserved")
        backend.reserve_generated_line_for_early_playback.assert_called_once_with(
            matcher.dialogue[1]
        )
        self.assertEqual(pipeline[-1][0][0], "sequence-successor-prefetch")
        self.assertEqual(pipeline[-1][1]["line_id"], "reverse1999:1:2")
        self.assertEqual(pipeline[-1][1]["outcome"], "reserved")

        pending = PreparedPlayback(object(), None, None, None, "moss-tts:fresh")
        materialized = replace(pending, generation_completed=True)
        backend.reserve_generated_line_for_early_playback.return_value = False
        backend.prepare_route = Mock(
            return_value=LiveTTSRoute(
                pending,
                AudioRouteTrace(
                    None,
                    "live",
                    "exact",
                    None,
                    None,
                    "reverse1999:1:2",
                    "not-applicable",
                ),
            )
        )
        live_backend.materialize_prepared = Mock(return_value=materialized)

        def prefetch_again():
            self.assertTrue(
                controller.navigation.playback.schedule_prefetch(
                    event_id, matcher.dialogue[1]
                )
            )
            return controller.speech_executor.run_next().result()

        self.assertEqual(prefetch_again(), "prepared")
        live_backend.materialize_prepared.assert_called_once_with(
            pending, cancellation=ANY
        )

        def lose_focus(prepared, *, cancellation):
            self.assertFalse(cancellation())
            controller.diagnostics.update_capture(False, 1.6)
            self.assertTrue(cancellation())
            return replace(prepared, generation_completed=False)

        live_backend.materialize_prepared.side_effect = lose_focus
        self.assertEqual(prefetch_again(), "stale")

    def test_wrapped_live_route_materializes_with_chunk_cancellation_and_metadata(self):
        controller, lines, _pipeline = self._sequence_controller()
        controller.settings = controller.settings.updated(
            speaker_announcement_mode="off"
        )
        pending = PreparedPlayback(object(), None, None, "fresh", "moss-tts:fresh")
        materialized = replace(
            pending,
            payload=object(),
            synthesis_ms=12.0,
            first_audio_ms=3.0,
            cache_source="memory-cache",
        )
        line = replace(
            lines[0],
            source_audio_status="available",
            source_audio_authoritative=True,
            source_audio_completeness="partial",
            source_audio_duration_seconds=0.4,
        )
        live_backend = Mock()
        live_backend.prepare_playback.return_value = pending
        backend = GeneratedAudioFallbackBackend(
            live_backend,
            None,
            DialogueMatcher((line,)),
            audio_source_policy="prefer-generated",
            audio_output=Mock(),
        )
        controller.speech_backend = backend
        reader = Mock()
        reader.playback.is_allowed.return_value = True
        controller.live_reader = reader
        chunk = SpeechChunk(
            1, line.speaker, line.text, line_id=line.line_id, first_observed_at=10.0
        )

        def materialize(prepared, *, cancellation):
            self.assertIs(prepared, pending)
            self.assertFalse(cancellation())
            reader.playback.is_allowed.return_value = False
            self.assertTrue(cancellation())
            return materialized

        live_backend.materialize_prepared.side_effect = materialize

        prepared = controller.audio_routing.prepare_chunk(chunk)

        live_backend.materialize_prepared.assert_called_once_with(
            pending, cancellation=ANY
        )
        reader.playback.is_allowed.assert_called_with(chunk)
        self.assertIsInstance(prepared, LiveTTSRoute)
        self.assertIs(prepared.prepared, materialized)
        self.assertEqual(prepared.synthesis_ms, materialized.synthesis_ms)
        self.assertEqual(prepared.first_audio_ms, materialized.first_audio_ms)
        self.assertEqual(prepared.cache_source, materialized.cache_source)
        self.assertEqual(prepared.trace.line_id, line.line_id)
        self.assertGreaterEqual(
            prepared.source_audio_lead_seconds, line.source_audio_duration_seconds
        )
        self.assertEqual(
            prepared.source_audio_lead_deadline,
            chunk.first_observed_at + prepared.source_audio_lead_seconds,
        )

    def test_owned_auto_transition_routes_reserved_generated_successor_from_one_letter(
        self,
    ):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": speaker,
                "text": text,
                "text_sha256": text_sha256(text),
                "source_audio_status": "absent",
            }
            for sequence, speaker, text in (
                (1, "Rhiannon", "The current line."),
                (2, "Narrator", "A long narration starts during typewriter rendering."),
                (3, "Rhiannon", "A later visible line."),
                (4, "Mrs. Owen", "Another later visible line."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            f"event-{sequence}": LiveSequenceEvent(
                f"event-{sequence}",
                "1",
                sequence,
                "speech",
                "automatic" if sequence < 4 else "terminal",
                (f"event-{sequence + 1}",) if sequence < 4 else (),
                f"reverse1999:1:{sequence}",
            )
            for sequence in range(1, 5)
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), tuple(events)),),
            events,
            {
                f"reverse1999:1:{sequence}": f"event-{sequence}"
                for sequence in range(1, 5)
            },
        )
        pipeline = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
                auto_advance_enabled=True,
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        backend = GeneratedAudioFallbackBackend(
            Mock(),
            Mock(),
            matcher,
            audio_output=Mock(),
        )
        backend.reserve_generated_line_for_early_playback = Mock(return_value=True)
        controller.speech_backend = backend
        controller.live_reader = Mock(active_generation=12, frames=ReaderFrames())
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.cursor.dispatch_advance()
        controller.navigation.advance.dispatch_lease = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )

        self.assertEqual(
            controller.navigation.transitions.ocr_purpose(), "expected-successor-prefix"
        )
        matcher.resolve_bounded_among = Mock(
            side_effect=AssertionError(
                "Expected successor must bypass candidate search"
            )
        )
        matcher.resolve_unique_prefix_by_text = Mock(
            side_effect=AssertionError("Expected successor must bypass story search")
        )
        controller.voice_warmup.lookahead = Mock()
        routed = controller.dialogues.observe(None, "A")

        self.assertEqual(
            routed,
            CanonicalDialogRoute(
                "Narrator",
                "A long narration starts during typewriter rendering.",
            ),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(
            controller.navigation.prefix.pending,
            SequenceEventLease("event-2", controller.navigation.cursor.occurrence_id),
        )
        backend.reserve_generated_line_for_early_playback.assert_called_once_with(
            matcher.dialogue[1]
        )
        controller.live_reader.advance.confirm_pending.assert_called_once_with()
        transition = next(
            event for event in pipeline if event[0][0] == "sequence-audio-auto"
        )
        self.assertEqual(transition[1]["match_result"], "expected-owned-prefix")
        controller.voice_warmup.lookahead.assert_not_called()
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.visits.seal(
            SequenceEventLease("event-2", controller.navigation.cursor.occurrence_id),
            "test",
            visible=True,
        )
        self.assertEqual(
            controller.navigation.advance.dispatch().reason,
            "visual-wait",
        )

    def test_expected_prefix_requires_owned_uninterrupted_unambiguous_transition(self):
        for condition in (
            "normal",
            "complete",
            "missing-name",
            "wrong-name",
            "wrong-text",
            "punctuation",
            "manual",
            "focus-lost",
            "timed-out",
            "branch",
            "missing-audio",
            "paused",
            "queue-cleared",
        ):
            with self.subTest(condition=condition):
                controller, lines, _pipeline = self._sequence_controller(
                    capture_mode="window"
                )
                backend = GeneratedAudioFallbackBackend(
                    Mock(),
                    Mock(),
                    controller.dialogue_matcher,
                    audio_output=Mock(),
                )
                backend.reserve_generated_line_for_early_playback = Mock(
                    return_value=condition != "missing-audio"
                )
                controller.speech_backend = backend
                controller.voice_warmup.lookahead = Mock()
                controller.live_reader = Mock(
                    active_generation=12,
                    advance=Mock(failed_generation=None),
                    frames=ReaderFrames(),
                )
                cursor = controller.navigation.cursor
                cursor.anchor_event("event-1")
                cursor.begin_playback()
                cursor.finish_playback()
                lease = SequenceEventLease("event-1", cursor.occurrence_id)
                controller.navigation.visits.seal(lease, "generated", visible=True)
                controller.capture.is_game_focused = Mock(return_value=True)
                controller.navigation.advance.input = Mock(
                    return_value=AutoAdvanceAttempt(True, "dispatched")
                )
                controller.live_reader.state_lock = RLock()
                self.assertTrue(controller.navigation.advance.dispatch())
                self.assertEqual(controller.navigation.advance.dispatch_lease, lease)
                if condition == "manual":
                    controller.navigation.advance.revoke()
                elif condition == "paused":
                    controller.toggle_speech_pause()
                elif condition == "queue-cleared":
                    controller.clear_speech_queue()
                elif condition == "focus-lost":
                    controller.reading_feedback.capture_changed(False, 0.1)
                    controller.reading_feedback.capture_changed(True, 0.1)
                elif condition == "timed-out":
                    controller.live_reader.advance.failed_generation = 12
                elif condition == "branch":
                    cursor.plan.events["event-1"] = replace(
                        cursor.plan.events["event-1"],
                        successors=("event-2", "event-1"),
                    )
                name = (
                    None
                    if condition == "missing-name"
                    else "Someone else"
                    if condition == "wrong-name"
                    else "Rhiannon"
                )
                text = (
                    lines[1].text
                    if condition == "complete"
                    else "X"
                    if condition == "wrong-text"
                    else "..."
                    if condition == "punctuation"
                    else "N"
                )
                routed = controller.dialogues.observe(name, text)
                if condition in {"normal", "missing-name", "complete"}:
                    self.assertEqual(
                        routed,
                        (lines[1].speaker, lines[1].text)
                        if condition == "complete"
                        else CanonicalDialogRoute(lines[1].speaker, lines[1].text),
                    )
                    self.assertEqual(cursor.current_event_id, "event-2")
                    controller.voice_warmup.lookahead.assert_not_called()
                else:
                    self.assertFalse(routed)
                    self.assertEqual(cursor.current_event_id, "event-1")

    def test_sequence_prefix_gate_reports_missing_generated_entry_without_raw_ocr(self):
        controller, _lines, pipeline = self._sequence_controller()
        backend = GeneratedAudioFallbackBackend(
            Mock(), Mock(), controller.dialogue_matcher, audio_output=Mock()
        )
        backend.library.declared_entry.return_value = None
        controller.speech_backend = backend
        controller.live_reader = Mock(
            active_generation=1,
            advance=Mock(failed_generation=None),
            paused=False,
            emergency_stopped=False,
            frames=ReaderFrames(),
        )
        controller.live_reader.stop_event.is_set.return_value = False
        cursor = controller.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.dispatch_advance()
        controller.navigation.advance.dispatch_lease = SequenceEventLease(
            "event-1", cursor.occurrence_id
        )
        controller.navigation.transitions.ocr_purpose()
        controller.navigation.transitions.ocr_purpose()
        gates = [
            call.kwargs
            for call in pipeline.call_args_list
            if call.args[0] == "sequence-prefix-gate"
        ]
        self.assertEqual(len(gates), 1)
        self.assertEqual(gates[0]["reason"], "generated-entry-unavailable")
        self.assertEqual(gates[0]["target_event_id"], "event-2")
        self.assertEqual(gates[0]["occurrence_id"], cursor.occurrence_id)
        self.assertFalse({"text", "character", "speaker"} & gates[0].keys())

    def test_sequence_prefix_gate_distinguishes_text_speaker_and_reservation_failures(
        self,
    ):
        for rejected in ("text", "speaker", "reservation"):
            with self.subTest(rejected=rejected):
                controller, _lines, pipeline = self._sequence_controller()
                backend = GeneratedAudioFallbackBackend(
                    Mock(),
                    Mock(),
                    controller.dialogue_matcher,
                    audio_output=Mock(),
                )
                backend.reserve_generated_line_for_early_playback = Mock(
                    return_value=rejected != "reservation"
                )
                controller.speech_backend = backend
                controller.live_reader = Mock(
                    active_generation=1,
                    advance=Mock(failed_generation=None),
                    paused=False,
                    emergency_stopped=False,
                    frames=ReaderFrames(),
                )
                controller.live_reader.stop_event.is_set.return_value = False
                cursor = controller.navigation.cursor
                cursor.anchor_event("event-1")
                cursor.begin_playback()
                cursor.finish_playback()
                cursor.dispatch_advance()
                controller.navigation.advance.dispatch_lease = SequenceEventLease(
                    "event-1", cursor.occurrence_id
                )
                controller.dialogues.observe(
                    "Wrong name" if rejected == "speaker" else "Rhiannon",
                    "Wrong text" if rejected == "text" else "N",
                )
                gate = next(
                    call.kwargs
                    for call in pipeline.call_args_list
                    if call.args[0] == "sequence-prefix-gate"
                )
                self.assertEqual(
                    gate["reason"],
                    {
                        "text": "prefix-text-mismatch",
                        "speaker": "prefix-speaker-mismatch",
                        "reservation": "generated-reservation-failed",
                    }[rejected],
                )
                self.assertFalse(gate["reservation_ready"])
                self.assertEqual(cursor.current_event_id, "event-1")
                controller.navigation.transitions.ocr_purpose()
                controller.dialogues.observe(
                    "Wrong name" if rejected == "speaker" else "Rhiannon",
                    "Wrong text" if rejected == "text" else "N",
                )
                self.assertEqual(
                    sum(
                        call.args[0] == "sequence-prefix-gate"
                        for call in pipeline.call_args_list
                    ),
                    1,
                )

    def test_sequence_audio_manual_failed_playback_keeps_current_event_closed(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "reverse1999:1:1",
                        "speaker_name": "Rhiannon",
                        "text": "Known canonical line.",
                        "text_sha256": text_sha256("Known canonical line."),
                    }
                ]
            }
        )
        event = LiveSequenceEvent(
            "event-1",
            "1",
            1,
            "speech",
            "terminal",
            (),
            "reverse1999:1:1",
        )
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), ("event-1",)),),
            {"event-1": event},
            {"reverse1999:1:1": "event-1"},
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        first = controller.dialogues.observe("Rhiannon", "Known canonical line.")
        event_id = controller.navigation.playback.begin(SpeechChunk(1, *first))

        controller.navigation.playback.finish(
            event_id,
            PlaybackOutcome(PlaybackStatus.FAILED, None, error="failed"),
        )

        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        self.assertEqual(controller.navigation.cursor.reason, "playback-failed")
        status = controller.get_live_sequence_status()
        self.assertTrue(status.recovery_required)
        self.assertIn("Playback failed", status.guidance)

    def test_sequence_manual_resync_lists_visible_events_and_handles_stopped_or_running(
        self,
    ):
        text = "Known canonical line."
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "reverse1999:1:1",
                        "speaker_name": "Rhiannon",
                        "text": text,
                        "text_sha256": text_sha256(text),
                    }
                ]
            }
        )
        matcher = DialogueMatcher(
            [
                replace(row, story_title="The canonical story")
                for row in matcher.dialogue
            ]
        )
        events = {
            "event-1": LiveSequenceEvent(
                "event-1",
                "1",
                1,
                "speech",
                "automatic",
                ("event-2",),
                "reverse1999:1:1",
            ),
            "event-2": LiveSequenceEvent(
                "event-2",
                "1",
                2,
                "silent",
                "terminal",
                (),
                None,
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), ("event-1", "event-2")),),
            events,
            {"reverse1999:1:1": "event-1"},
        )
        dialogs = []
        statuses = []
        sequence_statuses = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            dialog_handler=lambda *args: dialogs.append(args),
            status_handler=statuses.append,
            sequence_status_handler=sequence_statuses.append,
        )
        stopped_reader = Mock(is_running=False)
        controller.live_reader = stopped_reader

        picker = controller.live_sequence_picker()
        options = picker.page(tuple(picker.visible_events(picker.chapters[0])))

        self.assertEqual(
            [choice.event_id for choice in options], ["event-1", "event-2"]
        )
        self.assertIn("Rhiannon: Known canonical line.", options[0].label)
        self.assertIn("Silent: silent dialogue", options[1].label)
        self.assertFalse(picker.select("missing"))
        self.assertTrue(options[0].select())
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        self.assertTrue(controller.navigation.explicit_anchor_pending)
        self.assertEqual(sequence_statuses[-1].state, "locked")
        self.assertEqual(sequence_statuses[-1].event_id, "event-1")
        self.assertEqual(sequence_statuses[-1].speaker, "Rhiannon")
        self.assertEqual(sequence_statuses[-1].story_title, "The canonical story")
        self.assertEqual(matcher.current_match.chapter, "1")
        self.assertEqual(dialogs[-1], ("Rhiannon", text))
        stopped_reader.requests.replace_queue.assert_not_called()

        playback_event_id = controller.navigation.playback.begin(
            SpeechChunk(1, "Rhiannon", text)
        )
        controller.navigation.playback.finish(
            playback_event_id,
            PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0),
        )
        expected_options = controller.live_sequence_expected_choices()
        self.assertEqual(
            [choice.event_id for choice in expected_options],
            ["event-2"],
        )
        self.assertTrue(expected_options[0].select())
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(
            controller.get_live_sequence_status().story_title, "The canonical story"
        )
        self.assertEqual(dialogs[-1], ("Narrator", "Silent dialogue"))
        self.assertFalse(expected_options[0].select())

        running_reader = Mock(is_running=True)
        controller.live_reader = running_reader

        self.assertTrue(controller.live_sequence_picker().select("event-1"))

        running_reader.requests.replace_queue.assert_called_once_with(
            "explicit-sequence-replacement", current=ANY
        )
        running_reader.bind_current_frame_route.assert_called_once_with(current=ANY)
        running_reader.requests.enqueue_line.assert_called_once_with(
            "Rhiannon",
            text,
            current=ANY,
            auto_advance_block_reason=None,
            line_id="reverse1999:1:1",
        )
        self.assertIn("sequence 1", statuses[-1])

        running_reader.requests.enqueue_line.return_value = False

        self.assertFalse(controller.live_sequence_picker().select("event-1"))
        self.assertEqual(
            controller.navigation.cursor.state,
            StoryCursorState.DESYNCHRONIZED,
        )
        self.assertEqual(controller.navigation.cursor.reason, "explicit-route-failed")
        self.assertEqual(sequence_statuses[-1].state, "desynchronized")
        self.assertIn("could not be queued", statuses[-1])

    def test_explicit_selection_routes_repeated_text_by_canonical_line_id(self):
        repeated = "The same words appear twice."
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": sequence,
                        "line_id": f"reverse1999:1:{sequence}",
                        "speaker_name": "Rhiannon",
                        "text": repeated,
                        "text_sha256": text_sha256(repeated),
                    }
                    for sequence in (1, 2)
                ]
            }
        )
        events = {
            "event-1": LiveSequenceEvent(
                "event-1",
                "1",
                1,
                "speech",
                "automatic",
                ("event-2",),
                "reverse1999:1:1",
            ),
            "event-2": LiveSequenceEvent(
                "event-2",
                "1",
                2,
                "speech",
                "terminal",
                (),
                "reverse1999:1:2",
            ),
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), tuple(events)),),
            events,
            {
                "reverse1999:1:1": "event-1",
                "reverse1999:1:2": "event-2",
            },
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        reader = Mock(is_running=True)
        reader.requests.enqueue_line.return_value = True
        controller.live_reader = reader
        controller.navigation.cursor.anchor_event("event-1")
        controller.history.add("Rhiannon", repeated)
        event_id = controller.navigation.playback.begin(
            SpeechChunk(
                1,
                "Rhiannon",
                repeated,
                line_id="reverse1999:1:1",
            )
        )
        controller.navigation.playback.finish(
            event_id,
            PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0),
        )

        (choice,) = controller.live_sequence_expected_choices()
        self.assertEqual(choice.event_id, "event-2")
        self.assertTrue(choice.select())

        reader.requests.enqueue_line.assert_called_once_with(
            "Rhiannon",
            repeated,
            current=ANY,
            auto_advance_block_reason=None,
            line_id="reverse1999:1:2",
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(matcher.current_match.chapter, "1")
        self.assertEqual(matcher.current_match.sequence, 2)
        self.assertEqual(
            [entry.text for entry in controller.history.snapshot()],
            [repeated],
        )

    def test_manual_multi_line_skip_requires_bounded_recognition(self):
        rows = [
            {
                "chapter": "1",
                "sequence": sequence,
                "line_id": f"reverse1999:1:{sequence}",
                "speaker_name": speaker,
                "text": text,
                "text_sha256": text_sha256(text),
            }
            for sequence, speaker, text in (
                (1, "Ada", "First line."),
                (2, "Bea", "Intermediate line."),
                (3, "Cora", "Actually visible third line."),
            )
        ]
        matcher = DialogueMatcher.from_document({"dialogue": rows})
        events = {
            f"event-{sequence}": LiveSequenceEvent(
                f"event-{sequence}",
                "1",
                sequence,
                "speech",
                "terminal" if sequence == 3 else "automatic",
                () if sequence == 3 else (f"event-{sequence + 1}",),
                f"reverse1999:1:{sequence}",
            )
            for sequence in (1, 2, 3)
        }
        plan = LiveSequencePlan(
            Path("plan.json"),
            "reverse1999",
            "test",
            "1",
            Path("story.jsonl"),
            "1" * 64,
            "2" * 64,
            (LiveSequenceChapter("1", ("event-1",), tuple(events)),),
            events,
            {
                f"reverse1999:1:{sequence}": f"event-{sequence}"
                for sequence in (1, 2, 3)
            },
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-manual",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        first = controller.dialogues.observe("Ada", "First line.")
        event_id = controller.navigation.playback.begin(SpeechChunk(1, *first))
        controller.navigation.playback.finish(
            event_id,
            PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0),
        )

        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")

        routed = controller.dialogues.observe(
            "Cora",
            "Actually visible third line.",
        )

        self.assertEqual(routed, ("Cora", "Actually visible third line."))
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-3")

    def test_controller_identifies_live_scope_without_speaking_or_history(self):
        dialogs = []
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "reverse1999:1:1",
                        "speaker_name": "Rhiannon",
                        "text": "A line visible in the game.",
                        "text_sha256": text_sha256("A line visible in the game."),
                    }
                ]
            }
        )
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda character, text: dialogs.append((character, text)),
            dialogue_matcher=matcher,
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.settings = replace(controller.settings, capture_mode="window")
        controller.capture_target = Mock()
        controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(
                None, confidence=97.237, corrections=("Corrected OCR text",)
            )
        )

        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=("Rhiannon", "A line visible in the game."),
        ) as read_snapshot:
            identified = controller.identify_live_scope()

        self.assertTrue(identified)
        self.assertEqual(matcher.current_match.chapter, "1")
        self.assertEqual(matcher.current_match.sequence, 1)
        self.assertEqual(dialogs, [("Rhiannon", "A line visible in the game.")])
        self.assertEqual(controller.history.snapshot(), [])
        controller.voice_router.speak.assert_not_called()
        read_snapshot.assert_called_once()
        self.assertEqual(
            controller.live_scope_identification_diagnostics["ocr_confidence"], 97.24
        )
        self.assertEqual(
            controller.live_scope_identification_diagnostics["correction_count"], 1
        )

    def test_controller_identifies_complete_plan_line_with_small_ocr_drift(self):
        canonical = (
            "You know, we once had a guest who insisted on bringing his Ceffyl "
            "Dŵr inside. That water horse nearly flooded the whole room!"
        )
        matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "reverse1999:1:20",
                    "1",
                    20,
                    "Hotelier",
                    canonical,
                    text_sha256(canonical),
                ),
            )
        )
        plan = stub_live_sequence_plan(*matcher.dialogue)
        dialogs = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialog_handler=lambda character, text: dialogs.append((character, text)),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.settings = replace(controller.settings, capture_mode="window")
        controller.capture_target = Mock()
        observed = canonical.replace("Dŵr", "DWr")

        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=("Hotelier", observed),
        ):
            identified = controller.identify_live_scope()

        self.assertTrue(identified)
        self.assertIsNone(controller.live_scope_identification_failure)
        self.assertEqual(dialogs, [("Hotelier", canonical)])
        self.assertEqual(
            controller.dialogues.observe("Hotelier", observed),
            ("Hotelier", canonical),
        )
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")

    def test_controller_identifies_plan_line_with_nameplate_in_ocr_text(self):
        canonical = "Pardon?"
        matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "reverse1999:1:20",
                    "1",
                    20,
                    "Mrs. Owen",
                    canonical,
                    text_sha256(canonical),
                ),
            )
        )
        plan = stub_live_sequence_plan(*matcher.dialogue)
        dialogs = []
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialog_handler=lambda character, text: dialogs.append((character, text)),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.settings = replace(controller.settings, capture_mode="window")
        controller.capture_target = Mock()

        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=("Mrs. Owen", "garbled Mrs. Owen Pardon?"),
        ):
            identified = controller.identify_live_scope()

        self.assertTrue(identified)
        self.assertEqual(dialogs, [("Mrs. Owen", canonical)])
        self.assertEqual(
            controller.live_scope_identification_match_result,
            "expected-bounded-speaker-text",
        )

    def test_controller_identifies_pack_line_without_plan_despite_ocr_drift(self):
        canonical = "The water horse nearly flooded the whole room."
        matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "reverse1999:1:21",
                    "1",
                    21,
                    "Hotelier",
                    canonical,
                    text_sha256(canonical),
                ),
            )
        )
        controller = AppController(
            AppSettings(story_index="story.jsonl"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.settings = replace(controller.settings, capture_mode="window")
        controller.capture_target = Mock()

        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=(
                "Hotelier",
                "The water horse nearly floodad the whole room.",
            ),
        ):
            identified = controller.identify_live_scope()

        self.assertTrue(identified)
        self.assertEqual(
            controller.live_scope_identification_match_result,
            "expected-bounded-similarity",
        )
        self.assertEqual(matcher.current_match.chapter, "1")

    def test_controller_rejects_ambiguous_plan_bounded_startup_match(self):
        texts = (
            "Take the lantern into the western hall before midnight.",
            "Take the lantern into the eastern hall before midnight.",
        )
        matcher = DialogueMatcher(
            tuple(
                ChapterDialogue(
                    f"reverse1999:1:{index}",
                    "1",
                    index,
                    "Hotelier",
                    text,
                    text_sha256(text),
                )
                for index, text in enumerate(texts, start=1)
            )
        )
        plan = stub_live_sequence_plan(*matcher.dialogue)
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.settings = replace(controller.settings, capture_mode="window")
        controller.capture_target = Mock()

        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=(
                "Hotelier",
                "Take the lantern into the hall before midnight.",
            ),
        ):
            identified = controller.identify_live_scope()

        self.assertFalse(identified)
        self.assertEqual(
            controller.live_scope_identification_failure,
            "story-line-no-match",
        )
        self.assertIsNone(matcher.current_match)

    def test_unsynchronized_sequence_miss_does_not_enqueue_empty_tts(self):
        canonical = "A complete canonical line that is still being rendered."
        pipeline = []
        matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "reverse1999:1:1",
                    "1",
                    1,
                    "Rhiannon",
                    canonical,
                    text_sha256(canonical),
                ),
            )
        )
        plan = stub_live_sequence_plan(*matcher.dialogue)
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()

        accepted = controller.dialogues.enqueue(
            "Rhiannon",
            "A complete canonical line that is still",
        )

        self.assertFalse(accepted)
        controller.live_reader.requests.enqueue_line.assert_not_called()
        self.assertEqual(
            controller.navigation.cursor.state, StoryCursorState.UNSYNCHRONIZED
        )
        miss = next(
            event for event in pipeline if event[0][0] == "sequence-candidate-miss"
        )
        self.assertEqual(
            miss[1]["candidate_rejection_reason"],
            "incomplete-typewriter-text",
        )
        self.assertRegex(miss[1]["normalized_text_sha256"], r"^[0-9a-f]{64}$")
        self.assertNotIn("A complete canonical", repr(miss))

    def test_full_canonical_ocr_confirms_current_prefix_once_after_playback(self):
        canonical = "A complete line with a persistent OCR substitution."
        line = ChapterDialogue(
            "reverse1999:1:83",
            "1",
            83,
            "Mrs. Owen",
            canonical,
            text_sha256(canonical),
        )
        matcher = DialogueMatcher((line,))
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=stub_live_sequence_plan(line)),
        )
        controller.live_reader = Mock()
        controller.navigation.cursor.anchor_event("event-1")
        controller.navigation.cursor.begin_playback()
        controller.navigation.cursor.finish_playback()
        controller.navigation.prefix.pending = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )

        controller.navigation.transitions.observe(line.speaker, "A complete line with")
        self.assertEqual(
            controller.navigation.prefix.pending,
            SequenceEventLease("event-1", controller.navigation.cursor.occurrence_id),
        )
        controller.live_reader.pipeline.canonical_full_text.assert_not_called()

        observed = controller.navigation.transitions.observe(line.speaker, canonical)

        self.assertIsNotNone(observed)
        self.assertIsNone(controller.navigation.prefix.pending)
        self.assertEqual(controller.navigation.cursor.current_event_id, "event-1")
        controller.navigation.transitions.observe(line.speaker, canonical)
        controller.live_reader.pipeline.canonical_full_text.assert_called_once_with(
            line_id="reverse1999:1:83",
        )

    def test_same_owner_pending_prefix_requests_bounded_ocr_rechecks(self):
        canonical = "You DO have shillings, don't you, miss?"
        matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "reverse1999:1:36",
                    "1",
                    36,
                    "Hotelier",
                    canonical,
                    text_sha256(canonical),
                ),
            )
        )
        plan = stub_live_sequence_plan(*matcher.dialogue)
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                live_sequence_plan="plan.json",
                live_sequence_mode="audio-auto",
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
            live_sequence_plan_factory=Mock(return_value=plan),
        )
        controller.navigation.cursor.anchor_event("event-1")

        self.assertFalse(controller.navigation.prefix.recheck_required())
        controller.navigation.prefix.pending = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )
        self.assertTrue(controller.navigation.prefix.recheck_required())
        controller.navigation.prefix.pending = SequenceEventLease(
            "stale-event", controller.navigation.cursor.occurrence_id
        )
        self.assertFalse(controller.navigation.prefix.recheck_required())

    def test_controller_does_not_claim_scope_for_an_unmatched_dialog(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "reverse1999:1:1",
                        "speaker_name": "Rhiannon",
                        "text": "Known line.",
                        "text_sha256": text_sha256("Known line."),
                    }
                ]
            }
        )
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.settings = replace(controller.settings, capture_mode="window")
        controller.capture_target = Mock()

        with patch(
            "vntts.reading.live_scope.read_scope_snapshot",
            return_value=("Someone", "An unrelated line."),
        ):
            identified = controller.identify_live_scope()

        self.assertFalse(identified)
        self.assertIsNone(matcher.current_match)
        self.assertEqual(
            controller.live_scope_identification_match_result,
            "expected-no-match",
        )
        diagnostics = controller.live_scope_identification_diagnostics
        self.assertNotIn("An unrelated line.", repr(diagnostics))
        self.assertNotIn("Someone", repr(diagnostics))

    def test_controller_can_use_ocr_live_fallback_for_one_session(self):
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                generated_audio_manifest="generated.json",
                audio_source_policy="prefer-generated",
            ),
            tts_factory=Mock(),
            dialogue_matcher=DialogueMatcher(
                (
                    ChapterDialogue(
                        "line-1",
                        "1",
                        1,
                        "Rhiannon",
                        "Known line.",
                        text_sha256("Known line."),
                    ),
                )
            ),
        )
        controller.live_reader = stub_live_reader(max_speech_jobs=1)
        controller.voice_router = Mock()
        controller.speech_backend = Mock()

        self.assertTrue(controller.can_start_live_from_ocr())
        settings = controller.settings
        self.assertTrue(controller.start_live_from_ocr())
        self.assertTrue(controller.allow_unscoped_live_reading)
        self.assertIs(controller.settings, settings)
        self.assertEqual(controller.settings.story_index, "story.jsonl")
        self.assertEqual(controller.settings.generated_audio_manifest, "generated.json")
        self.assertFalse(controller.toggle_live())
        self.assertFalse(controller.allow_unscoped_live_reading)

    def test_ocr_live_fallback_preserves_sequence_and_corpus_requirements(self):
        for mode, corpus in (
            ("audio-auto", ""),
            ("audio-manual", ""),
            ("off", "speakers.json"),
        ):
            for allow_unscoped in (False, True):
                with self.subTest(mode=mode, corpus=corpus, flag=allow_unscoped):
                    line = ChapterDialogue(
                        "reverse1999:1:1",
                        "1",
                        1,
                        "Rhiannon",
                        "Known line.",
                        text_sha256("Known line."),
                    )
                    controller = AppController(
                        AppSettings(
                            story_index="story.jsonl",
                            live_sequence_plan="plan.json",
                            live_sequence_mode=mode,
                            live_speaker_corpus=corpus,
                        ),
                        tts_factory=Mock(),
                        dialogue_matcher=DialogueMatcher((line,)),
                        live_sequence_plan_factory=Mock(
                            return_value=stub_live_sequence_plan(line)
                        ),
                    )
                    controller.live_reader = Mock(is_running=False)
                    controller.allow_unscoped_live_reading = allow_unscoped
                    settings = controller.settings

                    self.assertFalse(controller.can_start_live_from_ocr())
                    self.assertIsNone(controller.unresolved_live_speakers())
                    controller.dialogue_matcher.select_line_id(line.line_id)
                    self.assertEqual(controller.unresolved_live_speakers(), ())
                    self.assertFalse(controller.start_live_from_ocr())

                    controller.live_reader.start.assert_not_called()
                    controller.live_reader.toggle.assert_not_called()
                    self.assertIs(controller.settings, settings)
                    self.assertEqual(
                        controller.allow_unscoped_live_reading, allow_unscoped
                    )

    def test_observed_menu_speaker_is_not_offered_before_speech_preparation(self):
        offered = []
        controller = AppController(
            AppSettings(speaker_announcement_mode="off"),
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.speech_backend = StubTypedPlaybackBackend()

        controller.dialogues.observe("EEE", "Hansel and Gretel E lucevan le stelle")
        self.assertEqual(offered, [])
        self.assertEqual(controller.reported_unknown_speakers, set())
        self.assertEqual(controller.pending_unknown_speakers, set())

        controller.dialogues.observe("Selone", "A completed dialogue.")
        controller.audio_routing.prepare_chunk(
            SpeechChunk(1, "Selone", "A completed dialogue.")
        )
        self.assertEqual(offered, ["Selone"])
        controller.audio_routing.prepare_chunk(
            SpeechChunk(2, "Selone", "Another dialogue.")
        )
        self.assertEqual(offered, ["Selone"])

    def test_cancelled_preparation_does_not_offer_a_voice(self):
        offered = []
        controller = AppController(
            AppSettings(speaker_announcement_mode="off"),
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        reader = self._sequence_reader(controller)
        chunk = reader.speech.admit(SpeechChunk(1, "Selone", "A cancelled line."))
        self.assertIsNotNone(chunk)
        backend = StubTypedPlaybackBackend()

        def prepare(_character, _text):
            reader.emergency_stop()
            return backend.prepared

        backend.prepare_playback = prepare
        controller.speech_backend = backend
        controller.audio_routing.prepare_chunk(chunk)

        self.assertEqual(offered, [])
        self.assertEqual(controller.pending_unknown_speakers, set())

    def test_one_time_read_still_offers_a_voice_after_capture_stop(self):
        offered = []
        controller = AppController(
            AppSettings(speaker_announcement_mode="off"),
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = SimpleNamespace(registry=CharacterVoiceRegistry())
        controller.speech_backend = StubTypedPlaybackBackend()
        reader = self._sequence_reader(controller)
        reader.workers.capture_future = Future()
        self.assertTrue(reader.stop())
        reader.workers.capture_future.set_result(None)
        self.assertTrue(reader.stop_event.is_set())
        chunk = reader.speech.admit(SpeechChunk(1, "Selone", "A one-time read."))
        self.assertIsNotNone(chunk)

        controller.audio_routing.prepare_chunk(chunk)

        self.assertEqual(offered, ["Selone"])

    def test_controller_reports_each_narrator_fallback_once_without_blocking(self):
        offered = []
        statuses = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            status_handler=statuses.append,
            dialog_handler=lambda _character, _text: None,
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve_closest.return_value = None
        controller.voice_router.registry.resolve.return_value = None

        controller._offer_unknown_speaker_mapping("Selone", "First line")
        controller._offer_unknown_speaker_mapping("Selone", "Second line")
        controller._offer_unknown_speaker_mapping("Narrator", "Scene description")

        self.assertEqual(offered, ["Selone"])
        self.assertFalse(any("Using the narrator" in status for status in statuses))

    def test_exact_unknown_label_uses_narrator_without_hiding_named_unknowns(self):
        offered = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda _character, _text: None,
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve_closest.return_value = None
        controller.voice_router.registry.resolve.return_value = None

        self.assertFalse(
            controller._offer_unknown_speaker_mapping("???", "Unattributed line")
        )
        self.assertFalse(
            controller._offer_unknown_speaker_mapping("Selone", "Named line")
        )

        self.assertEqual(offered, ["Selone"])

    def test_nearby_named_speaker_stays_unknown_at_backend_resolution_boundary(self):
        offered = []
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Selene",
                        "text": "This is not Selone.",
                    }
                ]
            }
        )
        matcher.current_match = ChapterMatch("1", 1, 1.0)
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            dialog_handler=lambda _character, _text: None,
            unknown_speaker_handler=offered.append,
            dialogue_matcher=matcher,
        )
        controller.voice_router = SimpleNamespace(
            registry=CharacterVoiceRegistry([CharacterVoice("Selone", "selone-voice")])
        )
        controller.speech_backend = SimpleNamespace()

        self.assertEqual(controller.unresolved_live_speakers(), ("Selene",))
        self.assertFalse(
            controller._offer_unknown_speaker_mapping("Selene", "This is not Selone.")
        )
        self.assertEqual(offered, ["Selene"])

        controller.allow_narrator_fallback("Selone")
        controller.reported_unknown_speakers.clear()
        controller.pending_unknown_speakers.clear()
        self.assertFalse(
            controller._offer_unknown_speaker_mapping("Selene", "This is not Selone.")
        )
        self.assertEqual(offered, ["Selene", "Selene"])

    def test_controller_uses_narrator_for_unknown_voice_without_waiting(self):
        offered = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda _character, _text: None,
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve_closest.return_value = None
        controller.voice_router.registry.resolve.return_value = None

        self.assertFalse(
            controller._offer_unknown_speaker_mapping("Selone", "First line")
        )
        self.assertTrue(controller.allow_narrator_fallback("Selone"))
        self.assertFalse(
            controller._offer_unknown_speaker_mapping("Selone", "First line")
        )

        self.assertEqual(offered, ["Selone"])

    def test_controller_does_not_request_a_voice_for_original_game_audio(self):
        offered = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda _character, _text: None,
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve_closest.return_value = None
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = Mock()
        controller.speech_backend.will_use_source_audio.return_value = True

        self.assertFalse(
            controller._offer_unknown_speaker_mapping("Fledgling", "Coo...")
        )

        self.assertEqual(offered, [])

    def test_controller_does_not_offer_configured_speaker(self):
        offered = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve.return_value = Mock()

        controller._offer_unknown_speaker_mapping("Kamuta", "A line")

        self.assertEqual(offered, [])

    def test_live_session_reports_an_unknown_speaker_again(self):
        offered = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda _character, _text: None,
            unknown_speaker_handler=offered.append,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve_closest.return_value = None
        controller.voice_router.registry.resolve.return_value = None
        controller.live_reader = stub_live_reader()
        controller.speech_backend = Mock()

        controller._offer_unknown_speaker_mapping("Hotelier", "A one-time read.")
        self.assertTrue(controller.toggle_live())
        controller._offer_unknown_speaker_mapping("Hotelier", "The first live line.")

        self.assertEqual(offered, ["Hotelier", "Hotelier"])

    def test_live_voice_preflight_lists_only_named_speakers_needing_tts(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "???",
                        "text": "Unattributed",
                    },
                    {
                        "chapter": "1",
                        "sequence": 2,
                        "speaker_name": "Narrator",
                        "text": "Scene",
                    },
                    {
                        "chapter": "1",
                        "sequence": 3,
                        "speaker_name": "Marcus",
                        "text": "Mapped",
                    },
                    {
                        "chapter": "1",
                        "sequence": 4,
                        "speaker_name": "Fledgling",
                        "text": "Original only",
                    },
                    {
                        "chapter": "1",
                        "sequence": 5,
                        "speaker_name": "Selone",
                        "text": "Original first",
                    },
                    {
                        "chapter": "1",
                        "sequence": 6,
                        "speaker_name": "???",
                        "text": "Unattributed in scope",
                    },
                    {
                        "chapter": "1",
                        "sequence": 7,
                        "speaker_name": "Selone",
                        "text": "Needs TTS",
                    },
                    {
                        "chapter": "1",
                        "sequence": 8,
                        "speaker_name": "Hotelier",
                        "text": "Needs TTS too",
                    },
                    {
                        "chapter": "1",
                        "sequence": 9,
                        "speaker_name": "Distant speaker",
                        "text": "Outside lookahead",
                    },
                ]
            },
        )
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            voice_lookahead_rows=4,
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = Mock()
        controller.speech_backend.will_use_source_audio.side_effect = (
            lambda _character, text: text in {"Original only", "Original first"}
        )

        self.assertIsNone(controller.unresolved_live_speakers())
        matcher.current_match = ChapterMatch("1", 5, 1.0)
        self.assertEqual(
            controller.unresolved_live_speakers(),
            ("Selone", "Hotelier"),
        )

    def test_live_voice_preflight_accepts_an_authorized_exact_audio_route(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Hotelier",
                        "text": "Welcome.",
                    }
                ]
            }
        )
        matcher.current_match = ChapterMatch("1", 1, 1.0)
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = Mock()
        controller.speech_backend.has_resolved_route_in_live_mode.return_value = True

        self.assertEqual(controller.unresolved_live_speakers(), ())
        controller.speech_backend.has_resolved_route_in_live_mode.assert_called_once_with(
            "Hotelier",
            "Welcome.",
        )

    def test_live_narrator_approval_never_blocks_a_later_session(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Selone",
                        "text": "Line",
                    }
                ]
            }
        )
        matcher.current_match = ChapterMatch("1", 1, 1.0)
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = SimpleNamespace()
        controller.live_reader = stub_live_reader()

        self.assertEqual(
            controller.approve_live_narrator_fallbacks(["Selone", "???"]),
            ("Selone",),
        )
        self.assertTrue(controller.toggle_live())
        self.assertFalse(controller._offer_unknown_speaker_mapping("Selone", "Line"))

        self.assertFalse(controller.toggle_live())
        self.assertFalse(controller._offer_unknown_speaker_mapping("Selone", "Line"))

        controller.reported_unknown_speakers.clear()
        controller.pending_unknown_speakers.clear()
        self.assertTrue(controller.toggle_live())
        self.assertEqual(controller.live_reader.start.call_count, 2)
        controller.live_reader.stop.assert_called_once_with()
        self.assertFalse(controller._offer_unknown_speaker_mapping("Selone", "Line"))

    def test_paused_narrator_choice_survives_the_resumed_live_start(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Selone",
                        "text": "Line",
                    }
                ]
            }
        )
        matcher.current_match = ChapterMatch("1", 1, 1.0)
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = SimpleNamespace()
        controller.live_reader = stub_live_reader()

        self.assertTrue(controller.allow_narrator_fallback("Selone"))
        self.assertEqual(
            controller.next_live_narrator_fallback_names,
            {"selone": "Selone"},
        )
        self.assertTrue(controller.toggle_live())
        self.assertIn("selone", controller.narrator_fallback_speakers)
        self.assertEqual(controller.next_live_narrator_fallback_names, {})
        controller.unknown_speaker_handler = Mock()
        controller._offer_unknown_speaker_mapping("Selone", "Line")
        controller.unknown_speaker_handler.assert_not_called()
        self.assertFalse(controller.toggle_live())
        self.assertNotIn("selone", controller.narrator_fallback_speakers)
        self.assertEqual(controller.voice_router.registry.assignments, {})

    def test_explicit_speaker_corpus_preflights_without_story_index(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "speakers.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "speakers": ["Rhiannon", "Hotelier", "Narrator", "???"],
                    }
                ),
                encoding="utf-8",
            )
            controller = AppController(
                AppSettings(live_speaker_corpus=str(path)),
                tts_factory=Mock(),
            )

        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.side_effect = lambda character: (
            object() if character == "Rhiannon" else None
        )
        controller.speech_backend = SimpleNamespace()

        self.assertEqual(controller.unresolved_live_speakers(), ("Hotelier",))

    def test_applying_settings_loads_a_new_explicit_speaker_corpus(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "speakers.json"
            path.write_text(
                json.dumps({"schema_version": 1, "speakers": ["Rhiannon", "Hotelier"]}),
                encoding="utf-8",
            )
            controller = AppController(AppSettings(), tts_factory=Mock())
            controller.voice_router = Mock()
            controller.voice_router.registry.assignments = {}
            controller.voice_router.registry.resolve.side_effect = lambda character: (
                object() if character == "Rhiannon" else None
            )
            controller.speech_backend = SimpleNamespace(name="typed-test")

            controller.apply_settings(AppSettings(live_speaker_corpus=str(path)))

            self.assertEqual(controller.unresolved_live_speakers(), ("Hotelier",))
            self.assertEqual(controller.live_speaker_corpus.path, path.resolve())
            self.assertIsNone(controller.live_speaker_corpus_error)

    def test_live_start_revalidates_the_bound_speaker_corpus(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "speakers.json"
            path.write_text(
                json.dumps({"schema_version": 1, "speakers": ["Rhiannon"]}),
                encoding="utf-8",
            )
            statuses = []
            controller = AppController(
                AppSettings(live_speaker_corpus=str(path)),
                tts_factory=Mock(),
                status_handler=statuses.append,
            )
            controller.live_reader = stub_live_reader()
            path.write_text(
                json.dumps({"schema_version": 1, "speakers": ["Hotelier"]}),
                encoding="utf-8",
            )

            self.assertFalse(controller.toggle_live())

        controller.live_reader.start.assert_called_once()
        self.assertFalse(controller.is_live_running)
        self.assertIn("changed after settings were applied", statuses[-1])

    def test_settings_restart_routes_through_fresh_speaker_preflight(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "speakers.json"
            path.write_text(
                json.dumps({"schema_version": 1, "speakers": ["Rhiannon"]}),
                encoding="utf-8",
            )
            statuses = []
            controller = AppController(
                AppSettings(live_speaker_corpus=str(path)),
                tts_factory=Mock(),
                status_handler=statuses.append,
            )
            controller.live_reader = stub_live_reader(is_running=True)
            controller.capture_executor = Mock()
            controller.voice_router = Mock()

            controller.apply_settings(
                AppSettings(live_speaker_corpus=str(path.with_name("missing.json")))
            )

        controller.live_reader.start.assert_called_once()
        self.assertFalse(controller.is_live_running)
        self.assertIn("configured speaker corpus is invalid", statuses[-1])

    def test_invalid_explicit_speaker_corpus_blocks_live_start(self):
        statuses = []
        controller = AppController(
            AppSettings(live_speaker_corpus="missing-speakers.json"),
            tts_factory=Mock(),
            status_handler=statuses.append,
        )
        controller.live_reader = stub_live_reader()

        self.assertFalse(controller.toggle_live())
        controller.live_reader.start.assert_called_once()
        self.assertFalse(controller.is_live_running)
        self.assertIn("configured speaker corpus is invalid", statuses[-1])

    def test_story_scope_takes_precedence_over_an_invalid_explicit_corpus(self):
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Rhiannon",
                        "text": "Line",
                    }
                ]
            }
        )
        matcher.current_match = ChapterMatch("1", 1, 1.0)
        controller = AppController(
            AppSettings(live_speaker_corpus="missing-speakers.json"),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.return_value = object()
        controller.speech_backend = SimpleNamespace()
        controller.live_reader = stub_live_reader()

        self.assertTrue(controller.toggle_live())
        controller.live_reader.start.assert_called_once()

    def test_direct_live_toggle_requires_scope_but_not_voice_approval(self):
        statuses = []
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Selone",
                        "text": "Line",
                    }
                ]
            }
        )
        controller = AppController(
            AppSettings(audio_source_policy="prefer-generated"),
            tts_factory=Mock(),
            status_handler=statuses.append,
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = SimpleNamespace()
        controller.live_reader = stub_live_reader()

        self.assertFalse(controller.toggle_live())
        self.assertIn("read the current dialog once", statuses[-1])
        controller.live_reader.start.assert_called_once()
        self.assertFalse(controller.is_live_running)

        matcher.current_match = ChapterMatch("1", 1, 1.0)
        self.assertTrue(controller.toggle_live())
        self.assertEqual(controller.live_reader.start.call_count, 2)

    def test_live_tts_only_starts_without_identifying_loaded_story_scope(self):
        offered = []
        matcher = DialogueMatcher.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "speaker_name": "Selone",
                        "text": "Line",
                    }
                ]
            }
        )
        controller = AppController(
            AppSettings(audio_source_policy="live-tts-only", story_index="story.jsonl"),
            tts_factory=Mock(),
            unknown_speaker_handler=offered.append,
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock()
        controller.voice_router.registry.assignments = {}
        controller.voice_router.registry.resolve.return_value = None
        controller.speech_backend = SimpleNamespace()
        controller.live_reader = stub_live_reader()

        self.assertEqual(controller.unresolved_live_speakers(), ())
        self.assertTrue(controller.toggle_live())

        controller.live_reader.start.assert_called_once()
        self.assertIsNone(matcher.current_match)
        self.assertTrue(controller.dialogues.observe("Selone", "Line"))
        self.assertEqual(offered, [])
        controller.speech_backend = StubTypedPlaybackBackend()
        controller.audio_routing.prepare_chunk(SpeechChunk(1, "Selone", "Line"))
        self.assertEqual(offered, ["Selone"])
        self.assertIsNone(matcher.current_match)
        controller.navigation.audio_active = Mock(return_value=True)
        self.assertIsNone(controller.unresolved_live_speakers())
        matcher.current_match = ChapterMatch("1", 1, 1.0)
        self.assertEqual(controller.unresolved_live_speakers(), ("Selone",))

    def test_direct_live_toggle_does_not_require_staged_voice_approval(self):
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
        )
        controller.live_reader = stub_live_reader()
        with patch.object(
            type(controller.voice_assignments),
            "unresolved_live_speakers",
            side_effect=[("Selone",)],
        ):
            self.assertTrue(controller.toggle_live())
        controller.live_reader.start.assert_called_once()

    def test_live_mode_uses_playback_safe_backend_threads(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = stub_live_reader()
        controller.speech_backend = Mock()

        self.assertTrue(controller.toggle_live())
        self.assertFalse(controller.toggle_live())

        self.assertEqual(
            [
                call.args[0]
                for call in controller.speech_backend.set_live_mode_active.call_args_list
            ],
            [True, False],
        )

    def test_automatic_start_resets_the_match_only_after_window_preflight(self):
        controller = AppController(AppSettings(), error_handler=Mock())
        controller.prepared_audio = Mock(active=True)
        controller.live_reader = stub_live_reader()
        target = controller.capture_target = Mock()
        previous = ChapterMatch("chapter", 1, 1.0)
        controller.dialogue_matcher.current_match = previous
        target.get_geometry.side_effect = RuntimeError("Window closed")

        self.assertFalse(controller.toggle_live())
        self.assertIs(controller.dialogue_matcher.current_match, previous)
        controller.error_handler.assert_called_once()

        target.get_geometry.side_effect = None
        self.assertTrue(controller.resume_paused_live())
        self.assertIs(controller.dialogue_matcher.current_match, previous)
        self.assertTrue(controller.stop_live())
        self.assertTrue(controller.toggle_live())
        self.assertIsNone(controller.dialogue_matcher.current_match)

    def test_window_preflight_cannot_start_or_report_for_a_different_selection(self):
        for change in ("window", "window-error", "story"):
            with self.subTest(change=change):
                controller = AppController(
                    AppSettings(), status_handler=Mock(), error_handler=Mock()
                )
                controller.prepared_audio = Mock(active=True)
                controller.live_reader = stub_live_reader()
                previous = ChapterMatch("chapter", 1, 1.0)
                selected = ChapterMatch("chapter", 2, 1.0)
                controller.dialogue_matcher.current_match = previous

                def geometry():
                    if change == "story":
                        controller.dialogue_matcher.current_match = selected
                    else:
                        controller.capture_target = Mock()
                        if change == "window-error":
                            raise RuntimeError("Old window closed")

                controller.capture_target = Mock(get_geometry=geometry)
                self.assertFalse(controller.toggle_live())
                self.assertIs(
                    controller.dialogue_matcher.current_match,
                    selected if change == "story" else previous,
                )
                controller.status_handler.assert_not_called()
                controller.error_handler.assert_not_called()

    def test_live_mode_checks_window_capture_before_starting(self):
        statuses = []
        errors = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            status_handler=statuses.append,
            error_handler=errors.append,
        )
        controller.live_reader = stub_live_reader()
        controller.capture_target = Mock()
        controller.capture_target.get_geometry.side_effect = RuntimeError(
            "Selected game window is not visible"
        )

        self.assertFalse(controller.toggle_live())

        controller.live_reader.start.assert_called_once()
        self.assertFalse(controller.is_live_running)
        self.assertEqual(statuses, ["Live reading could not start"])
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], ScreenCaptureError)
        self.assertEqual(str(errors[0]), "Selected game window is not visible")
        self.assertIs(
            errors[0].__cause__, controller.capture_target.get_geometry.side_effect
        )

    def test_line_audio_uses_scoped_voice_at_dispatch(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        reader = Mock()
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(PlaybackStatus.COMPLETED, 10.0)
        )
        chunk = SpeechChunk(2, "Ada", "Last train.")
        prepared = replace(
            controller.speech_backend.prepared, voice_label="Station announcer"
        )
        controller.dialogue_playback.dispatch(reader, chunk, prepared)
        reader.playback.set_audio.assert_called_once_with(
            chunk,
            controller.audio_diagnostics.describe_source(prepared),
            "Station announcer",
        )

    def test_live_underflow_temporarily_disables_then_restores_prefetch(self):
        statuses = []
        now = [0.0]
        policy = AdaptiveSpeechBackpressure(
            normal_jobs=2,
            cooldown_seconds=10,
            clock=lambda: now[0],
        )
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            status_handler=statuses.append,
            speech_backpressure_factory=Mock(return_value=policy),
        )
        controller.live_reader = Mock()
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(PlaybackStatus.COMPLETED, 10.0, underflowed=True)
        )
        prepared = controller.speech_backend.prepared
        chunk = SpeechChunk(1, "Kamuta", "A line.")

        self.assertTrue(controller.dialogue_playback.play(chunk, prepared))
        self.assertEqual(controller.live_reader.speech.max_jobs, 1)
        self.assertIn("prefetch disabled", statuses[-1])

        controller.speech_backend.outcome = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 10.0
        )
        now[0] = 9.0
        controller.dialogue_playback.play(chunk, prepared)
        self.assertEqual(controller.live_reader.speech.max_jobs, 1)

        now[0] = 10.0
        controller.dialogue_playback.play(chunk, prepared)
        self.assertEqual(controller.live_reader.speech.max_jobs, 2)
        self.assertIn("prefetch restored", statuses[-1])

    def test_source_audio_without_completion_blocks_auto_advance_actionably(self):
        statuses = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            status_handler=statuses.append,
        )
        controller.live_reader = Mock(active_generation=7)
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(PlaybackStatus.PASSTHROUGH_UNOBSERVED, None)
        )
        chunk = SpeechChunk(7, "Rhiannon", "An original voiced line.")
        prepared = SourceAudioRoute(
            PreparedSourceAudioPassThrough(
                "reverse1999:1:2",
                "hash",
                "voice-7",
            ),
            stub_route_trace("game-source", "reverse1999:1:2"),
        )

        self.assertTrue(controller.dialogue_playback.play(chunk, prepared))

        controller.live_reader.advance.block_generation.assert_called_once_with(
            7,
            ANY,
        )
        self.assertIn("duration unknown", statuses[-1])
        self.assertNotIn("reverse1999:1:2", statuses[-1])
        self.assertNotIn("Live TTS only", statuses[-1])
        self.assertIn("advance manually", statuses[-1].casefold())

    def test_original_timing_failure_preserves_game_speech_and_cancellation(self):
        from vntts.games import GameContentImportCancelled, GameContentImportError
        from vntts.reading.content.snapshot import PreparedAudioSnapshot

        controller = AppController(AppSettings(), tts_factory=Mock())
        line = ChapterDialogue(
            "game:1",
            "1",
            1,
            "Ada",
            "Original speech.",
            "hash",
            source_audio_status="available",
            source_audio_main_story=True,
        )
        controller.reading_content = Mock()
        controller.reading_content.prepare_original.side_effect = (
            GameContentImportError("Original audio could not be decoded")
        )
        catalog = SimpleNamespace(store=DialogueMatcher((line,)).store)
        controller.prepared_audio.current = SimpleNamespace(
            snapshot=PreparedAudioSnapshot(catalogs=(catalog,))
        )
        with self.assertLogs("vntts.reading.audio_routing", level="WARNING") as logs:
            self.assertIs(controller.audio_routing.prepare_original(line), line)
        self.assertIn("retaining game speech", logs.output[0])
        controller.reading_content.prepare_original.side_effect = (
            GameContentImportCancelled("Cancelled")
        )
        with self.assertRaises(GameContentImportCancelled):
            controller.audio_routing.prepare_original(line)

    def test_ocr_test_accepts_original_speech_without_completion_timing(self):
        from tests.audio.output_fixtures import FakeAudioOutput

        line = ChapterDialogue(
            "game:1",
            "1",
            1,
            "Ada",
            "Original speech.",
            "hash",
            source_audio_status="available",
            source_audio_main_story=True,
        )
        live = Mock()
        live.name = "live-test"
        live.capabilities = SpeechBackendCapabilities(True, True, False)
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.speech_backend = GeneratedAudioFallbackBackend(
            live, None, DialogueMatcher([line]), audio_output=FakeAudioOutput()
        )

        controller.diagnostic_tools._test_audio_route("Ada", line.text, None)

        live.prepare_playback.assert_not_called()
        live.play_prepared.assert_not_called()
        self.assertIn("Original game audio", controller.last_audio_source_description)

    def test_partial_source_cue_description_explains_delayed_full_reading(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        route = LiveTTSRoute(
            PreparedPlayback("live", 10.0, 5.0, None, "live:pocket-tts"),
            stub_route_trace("live:pocket-tts", "reverse1999:1:2"),
            source_audio_lead_seconds=1.6,
        )

        description = controller.audio_diagnostics.describe_source(route)

        self.assertIn("Original game cue (1.60s including post-roll)", description)
        self.assertIn("then", description)

    def test_partial_source_cue_has_separate_playback_timeline_component(self):
        pipeline = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                pipeline.append((stage, generation, occurred_at, details))
            ),
        )
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend()
        route = LiveTTSRoute(
            PreparedPlayback("live", 10.0, 5.0, None, "live:pocket-tts"),
            stub_route_trace("live:pocket-tts", "reverse1999:1:2"),
            source_audio_lead_seconds=1.6,
        )

        self.assertTrue(
            controller.dialogue_playback.play(
                SpeechChunk(7, "Hotelier", "A partially voiced line."),
                route,
            )
        )

        outcomes = [event for event in pipeline if event[0] == "playback-outcome"]
        self.assertEqual(outcomes[0][3]["source_audio_lead_ms"], 1600)

    def test_playback_events_keep_shared_telemetry_and_completion_metrics(self):
        timeline_events = []
        outcome = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            20.0,
            underflowed=True,
            generation_limited=True,
            first_audio_ms=5.0,
            synthesis_ms=10.0,
            cache_source="fresh-generation",
            audio_source="moss-tts:fresh-generation",
            source_sample_rate=24_000,
            playback_sample_rate=48_000,
            sample_count=960_000,
            expected_playback_ms=20_000.0,
        )
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                timeline_events.append((stage, generation, occurred_at, details))
            ),
        )
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend(outcome)
        chunk = SpeechChunk(4, "Rhiannon", "A line.")

        self.assertTrue(
            controller.dialogue_playback.play(chunk, controller.speech_backend.prepared)
        )

        playback_events = [
            event
            for event in timeline_events
            if event[0] in {"playback-completion", "playback-outcome"}
        ]
        self.assertEqual(
            [event[0] for event in playback_events],
            ["playback-completion", "playback-outcome"],
        )
        completion, playback_outcome = playback_events
        expected_shared_telemetry = {
            "playback_id": chunk.playback_id,
            "capture_id": chunk.capture_id,
            "onset_provenance": "estimated",
            "end_provenance": "unobserved",
            "measurement": "software-output; physical-onset-unobserved",
            "outcome": "completed",
            "underflowed": True,
            "generation_limited": True,
            "synthesis_ms": 10.0,
            "playback_ms": 20.0,
            "first_audio_ms": 5.0,
            "cache_source": "fresh-generation",
            "effective_source": "moss-tts:fresh-generation",
            "source_audio_lead_ms": None,
            "chunk_id": chunk.chunk_id,
            "chunk_ordinal": chunk.ordinal,
            "chunk_characters": len(chunk.text),
        }
        self.assertEqual(playback_outcome[3], expected_shared_telemetry)
        self.assertEqual(
            completion[3],
            expected_shared_telemetry
            | {
                "source_sample_rate": 24_000,
                "playback_sample_rate": 48_000,
                "sample_count": 960_000,
                "expected_playback_ms": 20_000.0,
            },
        )

    def test_sequence_audio_suppresses_a_line_the_cursor_already_played(self):
        statuses = []
        pipeline = []
        controller = AppController(
            AppSettings(live_sequence_mode="audio-auto"),
            tts_factory=Mock(),
            status_handler=statuses.append,
            pipeline_event_handler=lambda *args, **kwargs: pipeline.append(
                (args, kwargs)
            ),
        )
        controller.live_reader = Mock(active_generation=8)
        controller.navigation.playback.begin = Mock(return_value=None)
        controller.navigation.audio_active = Mock(return_value=True)
        controller.speech_backend = Mock()
        chunk = SpeechChunk(
            8,
            "Rhiannon",
            "An already completed line.",
            line_id="reverse1999:1:2",
        )

        self.assertFalse(controller.dialogue_playback.play(chunk, Mock()))

        controller.speech_backend.play_route.assert_not_called()
        self.assertEqual(pipeline[-1][0][0], "sequence-playback-suppressed")
        self.assertIn("Duplicate or stale canonical audio suppressed", statuses[-1])

    def test_source_audio_with_completion_keeps_auto_advance_enabled(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock(active_generation=7)
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend()
        prepared = SourceAudioRoute(
            PreparedSourceAudioPassThrough(
                "reverse1999:1:2",
                "hash",
                "voice-7",
                completion_seconds=2.5,
                completion_source="story-index",
            ),
            stub_route_trace("game-source", "reverse1999:1:2"),
        )

        self.assertTrue(
            controller.dialogue_playback.play(
                SpeechChunk(7, "Rhiannon", "An original voiced line."),
                prepared,
            )
        )

        controller.live_reader.advance.block_generation.assert_not_called()
        controller.live_reader.speech.seal.assert_called_once_with(7)

    def test_explicit_sequence_repeat_does_not_reopen_completed_cursor(self):
        controller = AppController(
            AppSettings(live_sequence_mode="audio-auto"), tts_factory=Mock()
        )
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.navigation.playback.begin = Mock(return_value=None)
        controller.navigation.audio_active = Mock(return_value=True)
        controller.speech_backend = StubTypedPlaybackBackend()
        prepared = GeneratedAudioRoute(
            PreparedGeneratedAudio("reverse1999:1:2", "hash", Mock(), 48_000),
            stub_route_trace("generated-audio", "reverse1999:1:2"),
        )
        chunk = SpeechChunk(
            7, "Rhiannon", "Repeat me.", line_id="reverse1999:1:2", explicit_replay=True
        )
        self.assertTrue(controller.dialogue_playback.play(chunk, prepared))
        controller.navigation.playback.begin.assert_not_called()
        controller.live_reader.speech.seal.assert_not_called()
        controller.live_reader.advance.block_generation.assert_not_called()

    def test_generated_audio_completion_seals_late_ocr_suffixes(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend()
        prepared = GeneratedAudioRoute(
            PreparedGeneratedAudio("reverse1999:314601:41", "hash", Mock(), 48_000),
            stub_route_trace("generated-audio", "reverse1999:314601:41"),
        )

        self.assertTrue(
            controller.dialogue_playback.play(
                SpeechChunk(9, "Rhiannon", "I, erhm ..."),
                prepared,
            )
        )

        controller.live_reader.speech.seal.assert_called_once_with(9)

    def test_streaming_playback_records_reconstructed_first_pcm_timestamp(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(
                PlaybackStatus.COMPLETED,
                20.0,
                first_audio_ms=125.0,
                audio_source="live:typed-test",
            )
        )
        chunk = SpeechChunk(1, "Kamuta", "A line.")

        controller.dialogue_playback.play(chunk, controller.speech_backend.prepared)

        timestamp = controller.live_reader.pipeline.first_pcm.call_args.args[0]
        self.assertIsInstance(timestamp, float)

    def test_interrupted_typed_playback_blocks_auto_advance_and_does_not_seal(self):
        class InterruptedBackend:
            name = "typed-test"

            def play_route(self, _route, *, playback_guard=None):
                self.guard_value = playback_guard()
                return PlaybackOutcome(PlaybackStatus.INTERRUPTED, 5.0)

        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = InterruptedBackend()
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                "a" * 64,
                np.array([0.0], dtype=np.float32),
                24_000,
            ),
            AudioRouteTrace(
                None,
                "generated",
                "exact",
                None,
                None,
                "game:1",
                "generated-audio-entry-ready",
            ),
        )

        result = controller.dialogue_playback.play(
            SpeechChunk(4, "Rhiannon", "A line."), route
        )

        self.assertFalse(result)
        controller.live_reader.speech.seal.assert_not_called()
        controller.live_reader.advance.block_generation.assert_called_once()

    def test_interrupted_playback_after_first_pcm_seals_the_occurrence(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(
                PlaybackStatus.INTERRUPTED,
                5000.0,
                first_audio_ms=4.0,
                audio_source="generated",
            )
        )

        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                "a" * 64,
                np.array([0.0], dtype=np.float32),
                24_000,
            ),
            stub_route_trace("generated", "game:1"),
        )

        result = controller.dialogue_playback.play(
            SpeechChunk(4, "Rhiannon", "A line."),
            route,
        )

        self.assertFalse(result)
        controller.live_reader.speech.seal.assert_called_once_with(4)
        controller.live_reader.advance.block_generation.assert_called_once()

    def test_failed_typed_playback_blocks_auto_advance_before_error_surfaces(self):
        timeline_events = []

        class FailedBackend:
            name = "typed-test"

            def play_route(self, _route, *, playback_guard=None):
                self.guard_value = playback_guard()
                return PlaybackOutcome(
                    PlaybackStatus.FAILED,
                    5.0,
                    error="device failed",
                )

        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                timeline_events.append((stage, details))
            ),
        )
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = FailedBackend()
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                "a" * 64,
                np.array([0.0], dtype=np.float32),
                24_000,
            ),
            AudioRouteTrace(
                None,
                "generated",
                "exact",
                None,
                None,
                "game:1",
                "generated-audio-entry-ready",
            ),
        )

        with self.assertRaisesRegex(AudioPlaybackError, "device failed"):
            controller.dialogue_playback.play(
                SpeechChunk(4, "Rhiannon", "A line."), route
            )

        controller.live_reader.speech.seal.assert_not_called()
        controller.live_reader.advance.block_generation.assert_called_once()
        outcome = next(
            event for event in timeline_events if event[0] == "playback-outcome"
        )
        self.assertEqual(outcome[1]["outcome"], "failed")

    def test_moss_safety_limit_is_visible_and_recorded_without_blocking_completion(
        self,
    ):
        statuses = []
        timeline_events = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            status_handler=statuses.append,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                timeline_events.append((stage, generation, occurred_at, details))
            ),
        )
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speech_backend = StubTypedPlaybackBackend(
            PlaybackOutcome(
                PlaybackStatus.COMPLETED,
                20.0,
                generation_limited=True,
                first_audio_ms=100.0,
                audio_source="moss-tts:fresh-generation",
            )
        )

        self.assertTrue(
            controller.dialogue_playback.play(
                SpeechChunk(4, "Rhiannon", "I, erhm ..."),
                controller.speech_backend.prepared,
            )
        )

        self.assertTrue(any("safety limit" in status for status in statuses))
        completion = next(
            event for event in timeline_events if event[0] == "playback-completion"
        )
        self.assertEqual(completion[1], 4)
        self.assertTrue(completion[3]["generation_limited"])

    def test_controller_primes_a_live_voice_as_soon_as_its_name_is_observed(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.speech_backend = Mock()
        controller.speech_executor = Mock()
        future = Mock()
        controller.speech_executor.submit.return_value = future

        controller.dialogues.observe("Kamuta", "A partial line")
        controller.dialogues.observe("Kamuta", "A partial line still appearing")

        controller.speech_executor.submit.assert_called_once_with(
            controller.speech_backend.prime,
            "Kamuta",
        )
        future.add_done_callback.assert_called_once()
        callback = future.add_done_callback.call_args.args[0]
        self.assertEqual(controller.voice_warmup.pending(), (future,))
        callback(future)
        self.assertEqual(controller.voice_warmup.pending(), ())

    def test_voice_prime_submission_failure_does_not_mark_voice_as_primed(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.speech_backend = Mock()
        controller.speech_executor = Mock()
        failure = RuntimeError("executor unavailable")
        future = Mock()
        controller.speech_executor.submit.side_effect = (failure, future)

        with self.assertLogs("vntts.reading.voice_warmup", level="WARNING") as logs:
            self.assertFalse(controller.voice_warmup.observe("Kamuta", "A live line."))
        self.assertIs(logs.records[0].exc_info[1], failure)
        self.assertIn("Kamuta", logs.output[0])
        self.assertEqual(controller.voice_warmup.pending(), ())
        controller.speech_backend.prime.assert_not_called()

        self.assertTrue(controller.voice_warmup.observe("Kamuta", "A live line."))
        self.assertFalse(controller.voice_warmup.observe("Kamuta", "A live line."))
        self.assertEqual(controller.speech_executor.submit.call_count, 2)
        future.add_done_callback.assert_called_once()
        callback = future.add_done_callback.call_args.args[0]
        self.assertEqual(controller.voice_warmup.pending(), (future,))
        callback(future)
        self.assertEqual(controller.voice_warmup.pending(), ())

    def test_controller_primes_one_likely_chapter_voice_per_observation(self):
        matcher = DialogueMatcher(
            (
                ChapterDialogue(
                    "first",
                    "chapter",
                    1,
                    "Kamuta",
                    "These old ones are enough",
                    "a" * 64,
                ),
                ChapterDialogue("second", "chapter", 2, "Fatutu", "Next.", "b" * 64),
                ChapterDialogue("third", "chapter", 3, "Selone", "Later.", "c" * 64),
            )
        )
        matcher.select_line_id("first")
        registry = CharacterVoiceRegistry(
            [
                CharacterVoice("Fatutu", "fatutu"),
                CharacterVoice("Selone", "selone"),
            ]
        )
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        controller.voice_router = Mock(registry=registry)
        controller.speech_backend = Mock()
        controller.speech_executor = Mock()
        future = Mock()
        controller.speech_executor.submit.return_value = future

        controller.dialogues.observe("Kamuta", "These old ones are enough")

        self.assertEqual(matcher.current_match.sequence, 1)
        controller.speech_executor.submit.assert_called_once_with(
            controller.speech_backend.prime,
            "Fatutu",
        )

    def test_controller_shutdown_cancels_voice_prime_before_waiting_for_executor(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        events = []
        backend = Mock()
        backend.stop.side_effect = lambda: events.append("backend-stop")
        backend.set_live_mode_active.side_effect = lambda _active: events.append(
            "live-mode-off"
        )
        future = Mock()
        future.cancel.side_effect = lambda: events.append("prime-cancel")
        executor = Mock()
        executor.shutdown.side_effect = lambda **_options: events.append(
            "executor-shutdown"
        )
        controller.tts = backend
        controller.speech_backend = backend
        controller.voice_router = backend
        controller.speech_executor = executor
        executor.submit.return_value = future
        self.assertTrue(controller.voice_warmup.observe("Narrator", "A live line."))

        controller.shutdown()

        future.cancel.assert_called_once_with()
        self.assertLess(events.index("prime-cancel"), events.index("backend-stop"))
        self.assertLess(events.index("backend-stop"), events.index("live-mode-off"))
        self.assertLess(
            events.index("live-mode-off"), events.index("executor-shutdown")
        )

    def test_unverified_unknown_source_audio_uses_live_fallback(self):
        text = "An unattributed source line."
        matcher = DialogueMatcher(
            [
                ChapterDialogue(
                    "game:unknown:1",
                    "unknown",
                    1,
                    "???",
                    text,
                    text_sha256(text),
                    "available",
                    "voice-unknown",
                )
            ]
        )
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                audio_source_policy="prefer-generated",
                force_live_narrator=True,
            ),
            tts_factory=Mock(),
            dialogue_matcher=matcher,
        )
        live_backend = Mock()
        live_backend.name = "pocket-tts"
        live_backend.capabilities = SpeechBackendCapabilities(True, True, False)
        controller.speech_backend = live_backend

        self.assertTrue(controller.audio_routing.configure_backend())
        controller.speech_backend.set_live_mode_active(True)
        route = controller.speech_backend.prepare_route("???", text)

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertFalse(controller.speech_backend.voice_override("???"))
        self.assertTrue(controller.speech_backend.voice_override("Narrator"))
        live_backend.prepare_playback.assert_called_once()

    def test_controller_keeps_live_backend_without_story_identity(self):
        statuses = []
        discovery_factory = Mock()
        controller = AppController(
            AppSettings(
                generated_audio_manifest="generated-audio.json",
                audio_source_policy="prefer-generated",
            ),
            tts_factory=Mock(),
            status_handler=statuses.append,
            prepared_audio_discovery_factory=discovery_factory,
        )
        live_backend = Mock()
        controller.speech_backend = live_backend

        self.assertFalse(controller.audio_routing.configure_backend())

        self.assertIs(controller.speech_backend, live_backend)
        discovery_factory.assert_not_called()
        self.assertIn("story index", statuses[-1])

    def test_live_tts_policy_does_not_wrap_generated_audio_without_originals(self):
        line = ChapterDialogue(
            "line", "chapter", 1, "Narrator", "Hello.", text_sha256("Hello.")
        )
        discovery_factory = self._prepared_discovery_factory(
            Mock(), DialogueMatcher((line,))
        )
        backend_factory = Mock()
        controller = AppController(
            AppSettings(
                story_index="story.jsonl",
                generated_audio_manifest="generated-audio.json",
                audio_source_policy="live-tts-only",
            ),
            tts_factory=Mock(),
            prepared_audio_discovery_factory=discovery_factory,
            generated_audio_backend_factory=backend_factory,
        )
        live_backend = Mock(name="moss-tts")
        live_backend.name = "moss-tts"
        controller.speech_backend = live_backend

        self.assertFalse(controller.audio_routing.configure_backend())

        self.assertIs(controller.speech_backend, live_backend)
        discovery_factory.assert_called_once()
        backend_factory.assert_not_called()

    def test_controller_does_not_prime_unknown_speaker_as_narrator(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())
        controller.speech_backend = Mock()
        controller.speech_executor = Mock()

        self.assertFalse(controller.voice_warmup.observe("Unknown NPC", "A live line."))

        controller.speech_executor.submit.assert_not_called()

    def test_controller_primes_exact_unknown_label_as_narrator(self):
        controller = AppController(AppSettings(), tts_factory=Mock())
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())
        controller.speech_backend = Mock()
        controller.speech_executor = Mock()

        self.assertTrue(controller.voice_warmup.observe("???", "A live line."))

        controller.speech_executor.submit.assert_called_once_with(
            controller.speech_backend.prime, "Narrator"
        )

    def test_controller_reports_uncertain_ocr_confidence(self):
        dialogs = []
        statuses = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            dialog_handler=lambda character, text: dialogs.append((character, text)),
            status_handler=statuses.append,
        )
        reader = self._sequence_reader(controller)
        reader.active_generation = 3

        controller.recognition.evidence.uncertain(
            OCRResult("Marcus", "Possibly incorrect", 42.4, "balanced", 3),
            60,
        )

        self.assertEqual(dialogs, [])
        self.assertEqual(
            statuses[-1],
            "OCR uncertain: 42% (requires 60%). Waiting for readable text. Check the reading areas if the text moved.",
        )
        for confidence, displayed in ((59.78, "59.8%"), (59.999, "59.999%")):
            controller.recognition.evidence.uncertain(
                OCRResult("Marcus", "Text", confidence, "balanced", 3), 60
            )
            self.assertIn(f"{displayed} (requires 60%)", statuses[-1])
        controller.settings = controller.settings.updated(discover_text_layouts=False)
        controller.recognition.evidence.uncertain(
            OCRResult("Marcus", "Text", 42, "balanced", 3), 60
        )
        self.assertIn("Check the dialogue box if the text moved", statuses[-1])
        self.assertNotIn("Possibly incorrect", repr(statuses))
        self.assertNotIn("Marcus", repr(statuses))
        self.assertIsNone(reader.suppressed_generation)
        self.assertTrue(reader.frames.uncertain)

    def test_focus_loss_pauses_capture_without_suppressing_live_speech(self):
        for auto_advance_enabled, focus_status in (
            (False, "Game focus lost; live capture paused"),
            (
                True,
                "Game focus lost; live capture and auto advance paused",
            ),
        ):
            with self.subTest(auto_advance_enabled=auto_advance_enabled):
                statuses = []
                controller = AppController(
                    AppSettings(auto_advance_enabled=auto_advance_enabled),
                    tts_factory=Mock(),
                    status_handler=statuses.append,
                )
                reader = self._sequence_reader(controller)
                reader.clear_queue = Mock()
                controller.reading_feedback.capture_changed(False, 1.0)
                controller.reading_feedback.capture_changed(False, 1.0)
                controller.reading_feedback.capture_changed(True, 0.2)

                reader.clear_queue.assert_not_called()
                self.assertEqual(
                    statuses,
                    [focus_status, "Game focus restored; live reading resumed"],
                )

                reader.toggle_pause()
                controller.reading_feedback.capture_changed(False, 1.0)
                controller.reading_feedback.capture_changed(True, 0.2)
                self.assertEqual(statuses[-2], focus_status)
                self.assertEqual(
                    statuses[-1], "Game focus restored. Reading remains paused."
                )
                self.assertTrue(reader.playback_pause.is_paused())

    def test_focus_changes_preserve_current_auto_advance_block_reason(self):
        for auto_advance_enabled in (False, True):
            with self.subTest(auto_advance_enabled=auto_advance_enabled):
                statuses = []
                controller = AppController(
                    AppSettings(auto_advance_enabled=auto_advance_enabled),
                    status_handler=statuses.append,
                )
                reader = self._sequence_reader(controller)
                reader.active_generation = 3
                reader.advance.blocked_generation = 3
                reason = reader.advance.block_reason = "Audio preparation failed"
                reader.toggle_pause()

                controller.reading_feedback.capture_changed(False, 1.0)
                controller.reading_feedback.capture_changed(True, 0.2)

                self.assertTrue(statuses[-2].endswith(f". {reason}"))
                self.assertEqual(statuses[-1], reason)
                self.assertTrue(reader.playback_pause.is_paused())

                reader.active_generation = 4
                controller.reading_feedback.capture_changed(False, 1.0)
                controller.reading_feedback.capture_changed(True, 0.2)

                self.assertNotIn(reason, statuses[-2])
                self.assertEqual(
                    statuses[-1], "Game focus restored. Reading remains paused."
                )

    def test_auto_advance_status_distinguishes_dispatch_failure_and_confirmation(self):
        statuses = []
        controller = AppController(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                auto_advance_enabled=True,
            ),
            capture_target_factory=Mock(
                return_value=Mock(is_focused=Mock(return_value=True))
            ),
            status_handler=statuses.append,
        )

        with patch("vntts.reading.advance.input.DialogueAdvancer") as advancer:
            self.assertTrue(controller.navigation.advance.dialogue())

        advancer.return_value.advance.assert_called_once_with()
        self.assertEqual(statuses, [])

        controller.reading_feedback.advance_changed("dispatched", 4, 1)
        controller.reading_feedback.advance_changed("waiting", 4, 1)
        controller.reading_feedback.advance_changed("failed", 4, 1)
        controller.reading_feedback.advance_changed("confirmed", 4, 1)

        self.assertIn("waiting for dialogue change", statuses[0])
        self.assertIn("continuing to wait", statuses[1])
        self.assertIn("Advance manually", statuses[2])
        self.assertEqual(statuses[3], "Auto advance confirmed by new dialogue")
        controller.reading_feedback.advance_changed("failed", 4, 2)
        self.assertIn("after two attempts", statuses[-1])

    def test_screen_capture_never_authorizes_auto_advance(self):
        controller = AppController(AppSettings(auto_advance_enabled=True))

        with patch("vntts.reading.advance.input.DialogueAdvancer") as advancer:
            self.assertFalse(controller.navigation.advance.dialogue())

        advancer.assert_not_called()

    def test_auto_advance_reports_that_it_is_waiting_for_game_focus(self):
        statuses = []
        controller = AppController(AppSettings(), status_handler=statuses.append)

        controller.reading_feedback.advance_changed("focus-wait", 4, 0)

        self.assertEqual(
            statuses,
            ["Auto advance is waiting; focus the selected game window"],
        )

    def test_disabling_auto_advance_cancels_reader_state_machine(self):
        controller = AppController(AppSettings(auto_advance_enabled=True))
        controller.live_reader = Mock()

        self.assertFalse(controller.set_auto_advance_enabled(False))

        controller.live_reader.advance.set_callback.assert_called_once_with(None)

    def test_preparation_failure_remains_visible_after_focus_returns(self):
        statuses = []
        controller = AppController(AppSettings(), status_handler=statuses.append)
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=lambda: None,
            recognize_frame=lambda _frame: ("Cornerstone", "Hello."),
            prepare_chunk=lambda _chunk: None,
            play_prepared=lambda _chunk, _audio: None,
            report_error=Mock(),
        )
        controller.live_reader = reader
        reader._set_generation(1)
        reader.advance.block_generation(1, "Audio preparation failed after retry")
        controller.reading_feedback.advance_changed("preparation-failed", 1, 2)
        self.assertIn("not played", statuses[-1])
        controller.reading_feedback.capture_changed(False, 1)
        self.assertIn("Audio preparation failed", statuses[-1])
        controller.reading_feedback.capture_changed(True, 0.2)
        self.assertIn("Audio preparation failed", statuses[-1])
        self.assertNotIn("resumed", statuses[-1])
        reader._set_generation(2)
        status_count = len(statuses)
        controller.reading_feedback.advance_changed("preparation-failed", 1, 2)
        self.assertEqual(len(statuses), status_count)
        controller.reading_feedback.capture_changed(False, 1)
        controller.reading_feedback.capture_changed(True, 0.2)
        self.assertIn("resumed", statuses[-1])

    def test_diagnostic_does_not_scrape_legacy_backend_metrics(self):
        diagnostics = []
        controller = AppController(
            AppSettings(),
            diagnostic_handler=diagnostics.append,
        )
        controller.speech_backend = Mock(
            last_synthesis_ms=12.0,
            last_playback_ms=34.0,
            last_first_audio_ms=5.0,
        )
        controller.diagnostics.record_route("MOSS persistent cache", None)

        controller.diagnostics.publish(DiagnosticSnapshot(None))

        self.assertEqual(
            diagnostics[-1].audio_source,
            "Not selected",
        )

    def test_diagnostic_uses_route_bound_outcome_metrics(self):
        diagnostics = []
        controller = AppController(
            AppSettings(),
            diagnostic_handler=diagnostics.append,
        )
        controller.speech_backend = Mock(
            last_synthesis_ms=500.0,
            last_playback_ms=900.0,
            last_first_audio_ms=999.0,
        )
        controller.diagnostics.record_route("Live TTS (moss-tts)", None)
        outcome = PlaybackOutcome(
            PlaybackStatus.COMPLETED,
            20.0,
            first_audio_ms=10.0,
            synthesis_ms=5.0,
            cache_source="fresh-generation",
        )

        controller.commit_diagnostic_snapshot(DiagnosticSnapshot(None))
        target = controller.diagnostics.audio_target(SpeechChunk(1, "Ada", "Hello."))
        controller.diagnostics.refresh(outcome, "Live TTS (moss-tts)", target=target)

        self.assertEqual(diagnostics[-1].synthesis_ms, 5.0)
        self.assertEqual(diagnostics[-1].playback_ms, 20.0)
        self.assertEqual(diagnostics[-1].last_first_audio_ms, 10.0)
        self.assertEqual(diagnostics[-1].cache_source, "fresh-generation")

    def test_route_metrics_do_not_restore_a_superseded_diagnostic(self):
        events = []
        controller = AppController(AppSettings(), diagnostic_handler=events.append)
        controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(None, text="Old capture")
        )

        class InterleavingLock:
            def __init__(self):
                self.lock = Lock()
                self.on_first_release = lambda: controller.diagnostics.publish(
                    DiagnosticSnapshot(None, text="New capture")
                )

            def __enter__(self):
                self.lock.acquire()

            def __exit__(self, *_exc):
                self.lock.release()
                action = self.on_first_release
                self.on_first_release = None
                if action is not None:
                    action()

        controller.diagnostics._lock = InterleavingLock()
        controller.diagnostics.refresh()

        self.assertEqual(controller.get_latest_diagnostic().text, "New capture")
        self.assertEqual([event.text for event in events], ["New capture"])

    def test_diagnostic_publish_preserves_concurrent_focus_update(self):
        controller = AppController(AppSettings())
        controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(None, text="Old capture")
        )

        class InterleavingLock:
            def __init__(self):
                self.lock = Lock()
                self.before_first_acquire = lambda: (
                    controller.reading_feedback.capture_changed(False, 1.6)
                )

            def __enter__(self):
                action = self.before_first_acquire
                self.before_first_acquire = None
                if action is not None:
                    action()
                self.lock.acquire()

            def __exit__(self, *_exc):
                self.lock.release()

        controller.diagnostics._lock = InterleavingLock()
        controller.diagnostics.publish(DiagnosticSnapshot(None, text="New capture"))

        snapshot = controller.get_latest_diagnostic()
        self.assertEqual(snapshot.text, "New capture")
        self.assertFalse(snapshot.game_focused)
        self.assertEqual(snapshot.capture_interval_ms, 1600.0)

    def test_typed_playback_diagnostic_keeps_route_local_source_and_metrics(self):
        diagnostics = []
        controller = AppController(
            AppSettings(),
            tts_factory=Mock(),
            diagnostic_handler=diagnostics.append,
        )
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.commit_diagnostic_snapshot(DiagnosticSnapshot(None))

        class ConcurrentPrepareBackend:
            name = "typed-test"

            def play_route(self, _route, *, playback_guard=None):
                self.guard_value = playback_guard()
                controller.diagnostics.record_route("Live TTS (route B)", None)
                return PlaybackOutcome(
                    PlaybackStatus.COMPLETED,
                    20.0,
                    first_audio_ms=10.0,
                    synthesis_ms=5.0,
                    cache_source="generated-audio",
                    audio_source="generated",
                )

        controller.speech_backend = ConcurrentPrepareBackend()
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                "a" * 64,
                np.array([0.0], dtype=np.float32),
                24_000,
            ),
            AudioRouteTrace(
                None,
                "generated",
                "exact",
                None,
                None,
                "game:1",
                "generated-audio-entry-ready",
            ),
        )

        controller.dialogue_playback.play(SpeechChunk(4, "Rhiannon", "A line."), route)

        self.assertIn("Generated audio (line game:1)", diagnostics[-1].audio_source)
        self.assertIn("model: not recorded", diagnostics[-1].audio_source)
        self.assertEqual(diagnostics[-1].synthesis_ms, 5.0)
        self.assertEqual(diagnostics[-1].playback_ms, 20.0)
        self.assertEqual(diagnostics[-1].last_first_audio_ms, 10.0)
        self.assertEqual(diagnostics[-1].cache_source, "generated-audio")

    def test_live_prepare_reports_generation_scoped_audio_route(self):
        traces = []
        timeline_events = []
        registry = CharacterVoiceRegistry(
            [
                CharacterVoice(
                    "Rhiannon",
                    "rhiannon-v2",
                    references=(Path("rhiannon-reference.wav"),),
                )
            ]
        )
        controller = AppController(
            AppSettings(audio_source_policy="live-tts-only"),
            route_trace_handler=traces.append,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                timeline_events.append((stage, generation, occurred_at, details))
            ),
        )
        controller.voice_router = Mock(registry=registry)
        controller.speech_backend = StubTypedPlaybackBackend()

        controller.audio_routing.prepare_chunk(
            SpeechChunk(9, "Rhiannon", "I, erhm ...")
        )

        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace.generation, 9)
        self.assertEqual(trace.effective_source, "moss-tts:fresh-generation")
        self.assertEqual(trace.fallback_reason, "policy-live-tts-only")
        self.assertEqual(trace.voice_reference_id, "voice:rhiannon-v2:reference-1")
        self.assertEqual(
            trace.artifact_preflight_state, "not-requested-live-tts-policy"
        )
        self.assertEqual(
            [event[0] for event in timeline_events],
            ["route-decision", "voice-resolution"],
        )
        self.assertEqual(timeline_events[0][1], 9)
        self.assertEqual(
            timeline_events[0][3]["effective_source"],
            "moss-tts:fresh-generation",
        )
        self.assertEqual(
            timeline_events[1][3]["voice_reference_id"],
            "voice:rhiannon-v2:reference-1",
        )

    def test_canonical_symbols_skip_direct_and_routed_tts_with_playback_guards(self):
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                controller = AppController(
                    AppSettings(
                        audio_source_policy="live-tts-only",
                        speaker_announcement_mode="off",
                    ),
                    status_handler=Mock(),
                    error_handler=Mock(),
                )
                backend = RecordingAnnouncementBackend()
                backend.capabilities = SpeechBackendCapabilities(True, False, True)
                backend.materialize_prepared = Mock(
                    side_effect=AssertionError("Silent text must not materialize")
                )
                row = ChapterDialogue("symbol", "1", 1, "Ada", "?!", text_sha256("?!"))
                controller.dialogue_matcher = DialogueMatcher((row,))
                controller.speech_backend = (
                    GeneratedAudioFallbackBackend(
                        backend,
                        None,
                        controller.dialogue_matcher,
                        audio_source_policy="live-tts-only",
                        audio_output=Mock(),
                    )
                    if wrapped
                    else backend
                )
                reader = Mock(active_generation=1)
                reader.playback.wait_until_playable.return_value = True
                reader.playback.is_allowed.return_value = True
                controller.live_reader = reader
                chunk = IncrementalDialogTracker().observe_identified(
                    "Ada", "?!", "symbol", exact=True
                )[0]
                with patch.object(
                    controller.navigation, "audio_active", return_value=True
                ):
                    prepared = controller.audio_routing.prepare_chunk(chunk)
                payload = prepared.prepared if wrapped else prepared
                self.assertIsInstance(payload.payload, SilentPlayback)
                outcome = controller.dialogue_playback.dispatch(reader, chunk, prepared)
                self.assertEqual(outcome.status, PlaybackStatus.COMPLETED)
                self.assertIsNone(outcome.onset_observation(1.0))
                self.assertTrue(controller.dialogue_playback.play(chunk, prepared))
                reader.pipeline.first_pcm.assert_not_called()
                controller.settings = replace(
                    controller.settings, live_sequence_mode="audio-auto"
                )
                controller.diagnostics.update_capture(True, 0.2)
                self.assertEqual(
                    controller.audio_routing.prepare_successor(
                        controller.speech_backend, row, cancelled=lambda: False
                    ),
                    "prepared",
                )
                reader.playback.is_allowed.return_value = False
                outcome = controller.dialogue_playback.dispatch(reader, chunk, prepared)
                self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
                self.assertEqual(backend.prepare_calls, [])
                self.assertEqual(backend.play_calls, [])
                backend.materialize_prepared.assert_not_called()
                controller.error_handler.assert_not_called()

    def test_canonical_symbols_complete_and_seal_sequence_once_without_pcm(self):
        controller, lines, _pipeline = self._sequence_controller()
        row = replace(lines[0], text="?!", text_sha256=text_sha256("?!"))
        controller.dialogue_matcher = DialogueMatcher((row, lines[1]))
        backend = RecordingAnnouncementBackend()
        controller.speech_backend = backend
        controller.live_reader = Mock(active_generation=1)
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.navigation.cursor.anchor_event("event-1")
        chunk = IncrementalDialogTracker().observe_canonical(
            row.speaker, row.text, row.line_id
        )[0]
        chunk = controller.navigation.playback.accept_chunk(chunk)
        prepared = controller.audio_routing.prepare_chunk(chunk)
        self.assertTrue(controller.dialogue_playback.play(chunk, prepared))
        lease = SequenceEventLease(
            "event-1", controller.navigation.cursor.occurrence_id
        )
        self.assertEqual(controller.navigation.visits.route(lease), "silence")
        self.assertEqual(
            controller.navigation.cursor.completed_playback_event_id, "event-1"
        )
        self.assertFalse(controller.dialogue_playback.play(chunk, prepared))
        controller.live_reader.pipeline.first_pcm.assert_not_called()
        controller.live_reader.speech.seal.assert_called_once_with(1)
        self.assertEqual(backend.prepare_calls, [])
        self.assertEqual(backend.play_calls, [])

    def test_symbol_silence_keeps_configured_speaker_announcement(self):
        controller = AppController(
            AppSettings(speaker_announcement_mode="all-speakers"),
            status_handler=Mock(),
            error_handler=Mock(),
        )
        backend = RecordingAnnouncementBackend()
        controller.speech_backend = backend
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())
        chunk = SpeechChunk(1, "Ada", "?", ordinal=1, line_id="symbol")
        prepared = controller.audio_routing.prepare_chunk(chunk)
        self.assertIsInstance(prepared, PreparedLiveChunkRoutes)
        self.assertIsInstance(prepared.dialogue.payload, SilentPlayback)
        self.assertIsNotNone(prepared.speaker_announcement)
        self.assertEqual(backend.prepare_calls, [("Narrator", "Ada:")])

    def test_nonverbal_cue_skips_announcement_and_mixed_line_speaks_only_dialogue(self):
        offered = Mock()
        controller = AppController(
            AppSettings(speaker_announcement_mode="all-speakers"),
            status_handler=Mock(),
            error_handler=Mock(),
            unknown_speaker_handler=offered,
        )
        backend = RecordingAnnouncementBackend()
        controller.speech_backend = backend
        controller.voice_router = Mock(registry=CharacterVoiceRegistry())
        cue = SpeechChunk(1, "Ada", "*whimper*", ordinal=1)
        mixed = SpeechChunk(2, "Ada", "*whimper* ... Doris ...", ordinal=1)

        silent = controller.audio_routing.prepare_chunk(cue)
        self.assertIsInstance(silent.payload, SilentPlayback)
        self.assertEqual(backend.prepare_calls, [])
        offered.assert_not_called()
        prepared = controller.audio_routing.prepare_chunk(mixed)
        self.assertIsInstance(prepared, PreparedLiveChunkRoutes)
        self.assertEqual(
            backend.prepare_calls, [("Ada", "... Doris..."), ("Narrator", "Ada:")]
        )
        controller.error_handler.assert_not_called()

    def _retained_playback_lease(self, kind, backend, registry, root):
        backend.capabilities = SpeechBackendCapabilities(True, False, True)
        if kind == "worker":
            from vntts.speech.worker.factories import RetainedWorkerRuntime

            runtime = RetainedWorkerRuntime(
                "pocket-tts", backend_factory=lambda *_args, **_kwargs: backend
            )
            return runtime(registry)
        from vntts.speech.backends.moss.runtime import RetainedMossRuntime

        backend.registry = registry
        backend.narrator_reference = None
        backend.startup_cancellation = None
        backend.startup_progress = None
        backend.runtime_status = "ready"
        for name in (
            "render",
            "load",
            "stop",
            "shutdown",
            "set_volume",
            "set_generation_profile",
        ):
            setattr(backend, name, Mock())
        runtime = RetainedMossRuntime(
            root, backend_factory=lambda *_args, **_kwargs: backend
        )
        self.addCleanup(runtime.shutdown)
        with patch(
            "vntts.speech.backends.moss.runtime.moss_cpp_requested", return_value=True
        ):
            return runtime.backend_for(registry, model_name="test-native")

    def test_retained_leases_preserve_typed_dialogue_announcements_and_cancellation(
        self,
    ):
        for kind in ("worker", "native"):
            for wrapped in (False, True):
                with (
                    self.subTest(kind=kind, wrapped=wrapped),
                    TemporaryDirectory() as root,
                ):
                    registry = CharacterVoiceRegistry(
                        [CharacterVoice("Rhiannon", "rhiannon-v2")]
                    )
                    backend = RecordingAnnouncementBackend()
                    lease = self._retained_playback_lease(kind, backend, registry, root)
                    controller = AppController(
                        AppSettings(
                            audio_source_policy="live-tts-only",
                            speaker_announcement_mode="all-speakers",
                        ),
                        status_handler=Mock(),
                        error_handler=Mock(),
                    )
                    controller.voice_router = Mock(registry=registry)
                    controller.live_reader = Mock(
                        active_generation=1, max_speech_jobs=2
                    )
                    controller.live_reader.playback.wait_until_playable.return_value = (
                        True
                    )
                    controller.live_reader.playback.is_allowed.return_value = True
                    if wrapped:
                        wrapper = GeneratedAudioFallbackBackend(
                            lease,
                            None,
                            controller.dialogue_matcher,
                            audio_source_policy="live-tts-only",
                            audio_output=Mock(),
                        )
                        wrapper.prepare_route = Mock(wraps=wrapper.prepare_route)
                        wrapper.play_route = Mock(wraps=wrapper.play_route)
                        controller.speech_backend = wrapper
                    else:
                        controller.speech_backend = lease
                    chunk = SpeechChunk(
                        1, "Rhiannon", "A line.", ordinal=1, line_id="line-id"
                    )
                    prepared = controller.audio_routing.prepare_chunk(chunk)
                    self.assertIsInstance(prepared, PreparedLiveChunkRoutes)
                    self.assertTrue(controller.dialogue_playback.play(chunk, prepared))
                    self.assertEqual(
                        backend.prepare_calls,
                        [("Rhiannon", "A line."), ("Narrator", "Rhiannon:")],
                    )
                    self.assertEqual(
                        backend.play_calls,
                        [("Narrator", "Rhiannon:"), ("Rhiannon", "A line.")],
                    )
                    if wrapped:
                        wrapper.prepare_route.assert_called_once_with(
                            "Rhiannon",
                            "A line.",
                            line_id="line-id",
                            resolve_unidentified=True,
                            prepared_audio=None,
                            first_observed_at=None,
                            complete_at_start=False,
                        )
                        self.assertEqual(wrapper.play_route.call_count, 2)
                    controller.error_handler.assert_not_called()
                    controller.live_reader.playback.is_allowed.return_value = False
                    cancelled = controller.dialogue_playback.dispatch(
                        controller.live_reader, chunk, prepared.dialogue
                    )
                    self.assertEqual(cancelled.status, PlaybackStatus.INTERRUPTED)
                    controller.live_reader.playback.is_allowed.assert_called_with(chunk)

    def test_retained_leases_reject_untyped_preparation_and_playback(self):
        for kind in ("worker", "native"):
            with self.subTest(kind=kind), TemporaryDirectory() as root:
                registry = CharacterVoiceRegistry()
                backend = RecordingAnnouncementBackend()
                controller = AppController(
                    AppSettings(speaker_announcement_mode="all-speakers"),
                    status_handler=Mock(),
                    error_handler=Mock(),
                )
                controller.speech_backend = self._retained_playback_lease(
                    kind, backend, registry, root
                )
                controller.live_reader = Mock()
                controller.live_reader.playback.wait_until_playable.return_value = True
                chunk = SpeechChunk(1, "Rhiannon", "A line.", ordinal=1)
                dialogue = backend.prepare_playback(chunk.character, chunk.text)
                announcement, label = controller.speaker_announcements.prepare(
                    chunk, dialogue
                )
                backend.outcomes = [True]
                with self.assertRaisesRegex(TypeError, "untyped playback"):
                    controller.dialogue_playback.dispatch(
                        controller.live_reader, chunk, dialogue
                    )
                backend.outcomes = [True]
                with self.assertRaisesRegex(TypeError, "untyped announcement"):
                    controller.speaker_announcements.play(chunk, announcement, label)
                backend.prepare_playback = Mock(return_value=object())
                with self.assertRaisesRegex(TypeError, "untyped speaker announcement"):
                    controller.speaker_announcements.prepare(chunk, dialogue)
                controller.settings = controller.settings.updated(
                    speaker_announcement_mode="off"
                )
                with self.assertRaisesRegex(TypeError, "untyped prepared"):
                    controller.audio_routing.prepare_chunk(chunk)

    def test_speaker_change_announcement_is_separate_live_audio_and_not_repeated(self):
        statuses = []
        timeline = []
        backend = RecordingAnnouncementBackend()
        registry = CharacterVoiceRegistry([CharacterVoice("Rhiannon", "rhiannon-v2")])
        controller = AppController(
            AppSettings(
                audio_source_policy="live-tts-only",
                speaker_announcement_mode="all-speakers",
            ),
            status_handler=statuses.append,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                timeline.append((stage, generation, details))
            ),
        )
        controller.voice_router = Mock(registry=registry, narrator_speaker="Centurion")
        controller.speech_backend = backend
        controller.live_reader = Mock(max_speech_jobs=2)
        controller.live_reader.playback.wait_until_playable.return_value = True

        first = SpeechChunk(1, "Rhiannon", "First line.", ordinal=1)
        prepared = controller.audio_routing.prepare_chunk(first)
        result = controller.dialogue_playback.play(first, prepared)
        same_speaker = controller.audio_routing.prepare_chunk(
            SpeechChunk(2, "Rhiannon", "Second line.", ordinal=1)
        )
        changed_speaker = controller.audio_routing.prepare_chunk(
            SpeechChunk(3, "Hotelier", "Welcome.", ordinal=1)
        )

        self.assertIsInstance(prepared, PreparedLiveChunkRoutes)
        self.assertTrue(result)
        self.assertNotIsInstance(same_speaker, PreparedLiveChunkRoutes)
        self.assertIsInstance(changed_speaker, PreparedLiveChunkRoutes)
        self.assertEqual(
            backend.prepare_calls,
            [
                ("Rhiannon", "First line."),
                ("Narrator", "Rhiannon:"),
                ("Rhiannon", "Second line."),
                ("Hotelier", "Welcome."),
                ("Narrator", "Hotelier:"),
            ],
        )
        self.assertEqual(
            backend.play_calls,
            [("Narrator", "Rhiannon:"), ("Rhiannon", "First line.")],
        )
        self.assertEqual(
            [event[0] for event in timeline].count("speaker-announcement-route"),
            2,
        )
        self.assertEqual(
            [event[0] for event in timeline].count("speaker-announcement-outcome"),
            1,
        )
        self.assertEqual(
            [event[0] for event in timeline].count("playback-outcome"),
            1,
        )
        self.assertIn("Announcing speaker: Rhiannon", statuses)

    def test_speaker_announcement_skips_game_audio_and_maps_unknown_to_unknown(self):
        backend = RecordingAnnouncementBackend()
        controller = AppController(
            AppSettings(announce_speaker_changes=True),
            tts_factory=Mock(),
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry(), narrator_speaker="Centurion"
        )
        controller.speech_backend = backend
        source = SourceAudioRoute(
            PreparedSourceAudioPassThrough("game:1", "a" * 64, "voice-1", 1.0),
            stub_route_trace("game-source", "game:1"),
        )

        announcement, speaker = controller.speaker_announcements.prepare(
            SpeechChunk(1, "Rhiannon", "Original line.", ordinal=1), source
        )
        same_speaker, _same_label = controller.speaker_announcements.prepare(
            SpeechChunk(2, "Rhiannon", "Generated line.", ordinal=1),
            backend.prepare_playback("Rhiannon", "Generated line."),
        )
        narrator_announcement, narrator = controller.speaker_announcements.prepare(
            SpeechChunk(3, "???", "Unknown line.", ordinal=1),
            backend.prepare_playback("???", "Unknown line."),
        )

        self.assertIsNone(announcement)
        self.assertIsNone(speaker)
        self.assertIsNone(same_speaker)
        self.assertIsNotNone(narrator_announcement)
        self.assertEqual(narrator, "Unknown")
        self.assertEqual(backend.prepare_calls[-1], ("Narrator", "Unknown:"))

    def test_fallback_role_mode_announces_only_bound_generated_narrator_roles(self):
        backend = RecordingAnnouncementBackend()
        controller = AppController(
            AppSettings(speaker_announcement_mode="narrator-fallback-roles"),
            tts_factory=Mock(),
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry(), narrator_speaker="Centurion"
        )
        controller.speech_backend = backend

        def generated(role=None):
            return GeneratedAudioRoute(
                PreparedGeneratedAudio(
                    "game:1",
                    "a" * 64,
                    np.array([0.0], dtype=np.float32),
                    24_000,
                    narrator_fallback_role=role,
                ),
                stub_route_trace("generated", "game:1"),
            )

        true_narrator, _ = controller.speaker_announcements.prepare(
            SpeechChunk(1, "Narrator", "Narration.", ordinal=1), generated()
        )
        poacher, poacher_label = controller.speaker_announcements.prepare(
            SpeechChunk(2, "Poacher I", "Stop there.", ordinal=1),
            generated("Poacher I"),
        )
        controller.live_reader = Mock(max_speech_jobs=2)
        controller.live_reader.playback.wait_until_playable.return_value = True
        controller.speaker_announcements.play(
            SpeechChunk(2, "Poacher I", "Stop there.", ordinal=1),
            poacher,
            poacher_label,
        )
        same_poacher, _ = controller.speaker_announcements.prepare(
            SpeechChunk(3, "Poacher I", "Again.", ordinal=1),
            generated("Poacher I"),
        )
        narrator_again, _ = controller.speaker_announcements.prepare(
            SpeechChunk(4, "Narrator", "Narration.", ordinal=1), generated()
        )
        poacher_again, _ = controller.speaker_announcements.prepare(
            SpeechChunk(5, "Poacher I", "Return.", ordinal=1),
            generated("Poacher I"),
        )
        unknown, unknown_label = controller.speaker_announcements.prepare(
            SpeechChunk(6, "???", "Who am I?", ordinal=1), generated("Unknown")
        )

        def live_fallback(queue_id, requested):
            return LiveFallbackRoute(
                backend.prepare_playback("Narrator", "Fallback line."),
                LiveFallbackDecision(
                    "vntts.authoring-live-fallback-decision",
                    1,
                    "reference_unavailable_after_audit",
                    "pocket-tts",
                    "pocket-tts",
                    "default",
                    queue_id,
                    queue_id,
                    "a" * 64,
                    requested,
                    requested,
                    None,
                    "2026-08-28T00:00:00+00:00",
                    "b" * 64,
                ),
                stub_route_trace("live-fallback", queue_id),
            )

        aderyn_fallback, aderyn_label = controller.speaker_announcements.prepare(
            SpeechChunk(7, "Aderyn", "Fallback line.", ordinal=1),
            live_fallback("game:aderyn", "Aderyn"),
        )
        unknown_fallback, unknown_fallback_label = (
            controller.speaker_announcements.prepare(
                SpeechChunk(8, "???", "Fallback line.", ordinal=1),
                live_fallback("game:unknown", "Narrator"),
            )
        )

        self.assertIsNone(true_narrator)
        self.assertIsNotNone(poacher)
        self.assertEqual(poacher_label, "Poacher I")
        self.assertIsNone(same_poacher)
        self.assertIsNone(narrator_again)
        self.assertIsNotNone(poacher_again)
        self.assertIsNotNone(unknown)
        self.assertEqual(unknown_label, "Unknown")
        self.assertIsNotNone(aderyn_fallback)
        self.assertEqual(aderyn_label, "Aderyn")
        self.assertIsNotNone(unknown_fallback)
        self.assertEqual(unknown_fallback_label, "Unknown")
        self.assertEqual(
            backend.prepare_calls,
            [
                ("Narrator", "Poacher I:"),
                ("Narrator", "Poacher I:"),
                ("Narrator", "Unknown:"),
                ("Narrator", "Fallback line."),
                ("Narrator", "Aderyn:"),
                ("Narrator", "Fallback line."),
                ("Narrator", "Unknown:"),
            ],
        )

    def test_fallback_role_mode_does_not_announce_distinct_live_or_game_routes(self):
        backend = RecordingAnnouncementBackend()
        controller = AppController(
            AppSettings(speaker_announcement_mode="narrator-fallback-roles"),
            tts_factory=Mock(),
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry([CharacterVoice("Poacher I", "poacher")]),
            narrator_speaker="Centurion",
        )
        controller.speech_backend = backend
        live = backend.prepare_playback("Narrator", "Line.")
        source = SourceAudioRoute(
            PreparedSourceAudioPassThrough("game:1", "a" * 64, "voice-1", 1.0),
            stub_route_trace("game-source", "game:1"),
        )

        live_announcement, _ = controller.speaker_announcements.prepare(
            SpeechChunk(1, "Poacher I", "Line.", ordinal=1), live
        )
        source_announcement, _ = controller.speaker_announcements.prepare(
            SpeechChunk(2, "Poacher I", "Original.", ordinal=1), source
        )

        self.assertIsNone(live_announcement)
        self.assertIsNone(source_announcement)
        self.assertEqual(backend.prepare_calls, [("Narrator", "Line.")])

    def test_fallback_role_mode_announces_live_narrator_defaults_and_unknown_roles(
        self,
    ):
        from vntts.runtime_config import initialize_voice_registry

        backend = RecordingAnnouncementBackend()
        settings = AppSettings(speaker_announcement_mode="narrator-fallback-roles")
        voice_root = TemporaryDirectory()
        self.addCleanup(voice_root.cleanup)
        voice_library = VoiceLibrary(Path(voice_root.name) / "voices")
        voice_library.select("Ada", route="voice", source_id="preset:anna")
        controller = AppController(settings, voice_library=voice_library)
        with patch(
            "vntts.runtime_config.find_default_voice_manifest", return_value=None
        ):
            controller.voice_router = Mock(
                registry=initialize_voice_registry(
                    settings, voice_library=voice_library
                )
            )
        controller.speech_backend = backend
        for typed in (False, True):
            for role, expected in (
                ("Hotelier", "Hotelier"),
                ("Unassigned", "Unassigned"),
                ("???", "Unknown"),
                ("Ada", None),
                ("Narrator", None),
            ):
                with self.subTest(typed=typed, role=role):
                    controller.speaker_announcements.reset_speaker()
                    prepared = backend.prepare_playback(role, "Line.")
                    route = (
                        LiveTTSRoute(prepared, stub_route_trace("live-tts"))
                        if typed
                        else prepared
                    )
                    announcement, label = controller.speaker_announcements.prepare(
                        SpeechChunk(1, role, "Line.", ordinal=1), route
                    )
                    self.assertEqual(label, expected)
                    self.assertEqual(announcement is not None, expected is not None)
                    if expected is not None:
                        self.assertEqual(
                            backend.prepare_calls[-1], ("Narrator", f"{expected}:")
                        )

    def test_failed_speaker_announcement_does_not_skip_dialogue(self):
        logs = self.enterContext(
            self.assertLogs("vntts.reading.announcements", level="WARNING")
        )
        errors = []
        backend = RecordingAnnouncementBackend(
            outcomes=[
                PlaybackOutcome(
                    PlaybackStatus.FAILED,
                    None,
                    error="announcement device failed",
                ),
                PlaybackOutcome(PlaybackStatus.COMPLETED, 4.0),
                PlaybackOutcome(PlaybackStatus.COMPLETED, 2.0),
                PlaybackOutcome(PlaybackStatus.COMPLETED, 4.0),
            ]
        )
        controller = AppController(
            AppSettings(announce_speaker_changes=True),
            error_handler=errors.append,
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry(), narrator_speaker="Centurion"
        )
        controller.speech_backend = backend
        controller.live_reader = Mock(max_speech_jobs=2)
        controller.live_reader.playback.wait_until_playable.return_value = True
        chunk = SpeechChunk(1, "Rhiannon", "Line.", ordinal=1)

        prepared = controller.audio_routing.prepare_chunk(chunk)
        result = controller.dialogue_playback.play(chunk, prepared)
        retry_chunk = SpeechChunk(2, "Rhiannon", "Next line.", ordinal=1)
        retry_prepared = controller.audio_routing.prepare_chunk(retry_chunk)
        retry_result = controller.dialogue_playback.play(retry_chunk, retry_prepared)

        self.assertTrue(result)
        self.assertTrue(retry_result)
        self.assertEqual(len(backend.play_calls), 4)
        self.assertEqual(
            backend.play_calls,
            [
                ("Narrator", "Rhiannon:"),
                ("Rhiannon", "Line."),
                ("Narrator", "Rhiannon:"),
                ("Rhiannon", "Next line."),
            ],
        )
        self.assertEqual(errors, [])
        self.assertIsInstance(logs.records[0].exc_info[1], AudioPlaybackError)
        self.assertIn("announcement device failed", logs.output[0])

    def test_discarded_speaker_announcement_is_prepared_again(self):
        backend = RecordingAnnouncementBackend()
        controller = AppController(
            AppSettings(announce_speaker_changes=True),
            tts_factory=Mock(),
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry(), narrator_speaker="Centurion"
        )
        controller.speech_backend = backend
        dialogue = backend.prepare_playback("Rhiannon", "Line.")

        first, _ = controller.speaker_announcements.prepare(
            SpeechChunk(1, "Rhiannon", "Line.", ordinal=1), dialogue
        )
        replacement, _ = controller.speaker_announcements.prepare(
            SpeechChunk(2, "Rhiannon", "Replacement.", ordinal=1), dialogue
        )

        self.assertIsNotNone(first)
        self.assertIsNotNone(replacement)
        self.assertIsNone(controller.speaker_announcements.last_visible_speaker_key)

    def test_speaker_announcement_exception_does_not_skip_dialogue(self):
        logs = self.enterContext(
            self.assertLogs("vntts.reading.announcements", level="WARNING")
        )
        errors = []
        statuses = []
        backend = RecordingAnnouncementBackend(
            outcomes=[
                RuntimeError("announcement output crashed"),
                PlaybackOutcome(PlaybackStatus.COMPLETED, 4.0),
            ]
        )
        controller = AppController(
            AppSettings(announce_speaker_changes=True),
            status_handler=statuses.append,
            error_handler=errors.append,
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry(), narrator_speaker="Centurion"
        )
        controller.speech_backend = backend
        controller.live_reader = Mock(max_speech_jobs=2)
        controller.live_reader.playback.wait_until_playable.return_value = True
        chunk = SpeechChunk(1, "Rhiannon", "Line.", ordinal=1)

        prepared = controller.audio_routing.prepare_chunk(chunk)
        result = controller.dialogue_playback.play(chunk, prepared)

        self.assertTrue(result)
        self.assertEqual(len(backend.play_calls), 2)
        self.assertEqual(errors, [])
        self.assertIn("announcement output crashed", logs.output[0])
        self.assertIn("continuing dialogue", statuses[-2])

    def test_speaker_announcement_prepare_exception_keeps_dialogue_route(self):
        logs = self.enterContext(
            self.assertLogs("vntts.reading.announcements", level="WARNING")
        )
        errors = []
        statuses = []
        backend = FailingAnnouncementPrepareBackend()
        controller = AppController(
            AppSettings(announce_speaker_changes=True),
            status_handler=statuses.append,
            error_handler=errors.append,
        )
        controller.voice_router = Mock(
            registry=CharacterVoiceRegistry(), narrator_speaker="Centurion"
        )
        controller.speech_backend = backend

        prepared = controller.audio_routing.prepare_chunk(
            SpeechChunk(1, "Rhiannon", "Line.", ordinal=1)
        )

        self.assertIsInstance(prepared, PreparedPlayback)
        self.assertEqual(prepared.payload.text, "Line.")
        self.assertEqual(errors, [])
        self.assertIn("announcement preparation crashed", logs.output[0])
        self.assertIn("continuing dialogue", statuses[-1])

    def test_live_prepare_keeps_two_chunk_scoped_voice_resolution_events(self):
        registry = CharacterVoiceRegistry(
            [
                CharacterVoice(
                    "Rhiannon",
                    "rhiannon-v2",
                    references=(Path("rhiannon-reference.wav"),),
                )
            ]
        )
        timelines = GenerationTimelineLog()
        controller = AppController(
            AppSettings(audio_source_policy="live-tts-only"),
            pipeline_event_handler=timelines.record,
        )
        controller.voice_router = Mock(registry=registry)
        controller.speech_backend = StubTypedPlaybackBackend()

        controller.audio_routing.prepare_chunk(
            SpeechChunk(9, "Rhiannon", "First chunk.", ordinal=1)
        )
        controller.audio_routing.prepare_chunk(
            SpeechChunk(9, "Rhiannon", "Second chunk.", ordinal=2)
        )

        voice_events = [
            event
            for event in timelines.snapshot()[0]["events"]
            if event["stage"] == "voice-resolution"
        ]
        self.assertEqual(len(voice_events), 2)
        self.assertEqual([event["chunk_ordinal"] for event in voice_events], [1, 2])

    def test_controller_sets_coqui_acceptance_for_approved_xtts_use(self):
        tts = Mock()
        tts_factory = Mock(return_value=tts)
        voice_router = Mock()
        model_assets = Mock()
        settings = AppSettings(
            tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
            xtts_terms_accepted=True,
            speech_backend="coqui-xtts",
        )

        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "vntts.controller.initialize_voice_router", return_value=voice_router
            ),
            patch(
                "vntts.controller.ThreadPoolExecutor",
                side_effect=[Mock(), Mock(), Mock(), Mock()],
            ),
            patch("vntts.controller.LiveDialogReader", return_value=Mock()),
            patch("vntts.controller.DialogReadScheduler", return_value=Mock()),
        ):
            controller = AppController(
                settings,
                tts_factory=tts_factory,
                model_asset_manager_factory=Mock(return_value=model_assets),
            )
            self.assertTrue(controller.start())
            self.assertEqual(os.environ["COQUI_TOS_AGREED"], "1")
            model_assets.configure_environment.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

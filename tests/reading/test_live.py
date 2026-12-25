import sys
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import replace
from queue import Queue
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock, call, patch

from vntts.audio.control import pcm_admission_context
from vntts.capture.screenshot import ScreenCaptureError
from vntts.dialog import ocr_texts_equivalent
from vntts.dialog_capture import OCRError
from vntts.generated_audio import GeneratedAudioReference, PreparedGeneratedAudio
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.advance.confirmation import PendingAdvance
from vntts.reading.advance.request import AutoAdvanceAttempt, FrameRequest
from vntts.reading.audio_routes import AudioRouteTrace, GeneratedAudioRoute
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.documents import ReadingDocument
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import AdaptiveCapturePolicy, LiveDialogReader
from vntts.reading.live_ocr.contracts import (
    CanonicalDialogRoute,
    RecognizedDialog,
    SilentDialogRoute,
)
from vntts.reading.live_ocr.worker import LiveOCRWorker
from vntts.reading.speech_queue.capacity import AdaptiveSpeechBackpressure
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class ImmediateExecutor:
    def submit(self, function, *arguments):
        future = Future()
        try:
            future.set_result(function(*arguments))
        except Exception as error:
            future.set_exception(error)
        return future


class QueuedExecutor:
    def __init__(self):
        self.jobs = []
        self.lock = Lock()
        self.available = Event()

    def submit(self, function, *arguments):
        future = Future()
        with self.lock:
            self.jobs.append((future, function, arguments))
            self.available.set()
        return future

    def run_next(self):
        if not self.available.wait(timeout=1):
            raise AssertionError("Expected an executor job")
        with self.lock:
            future, function, arguments = self.jobs.pop(0)
            if not self.jobs:
                self.available.clear()
        if future.set_running_or_notify_cancel():
            try:
                future.set_result(function(*arguments))
            except Exception as error:
                future.set_exception(error)
        return future


class ManualTimer:
    def __init__(self, interval, function, args=()):
        self.interval = interval
        self.function = function
        self.args = args
        self.started = False
        self.cancelled = False
        self.fired = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.started or self.cancelled or self.fired:
            return False
        self.fired = True
        self.function(*self.args)
        return True


class ManualTimerScheduler:
    def __init__(self):
        self.timers = []

    def create(self, interval, function, args=()):
        timer = ManualTimer(interval, function, args)
        self.timers.append(timer)
        return timer

    def pending(self, function_name):
        return [
            timer
            for timer in self.timers
            if timer.started
            and not timer.cancelled
            and not timer.fired
            and timer.function.__name__ == function_name
        ]

    def fire_next(self, function_name):
        timers = self.pending(function_name)
        if not timers:
            raise AssertionError(f"Expected pending timer for {function_name}")
        self.assert_single_timer(timers, function_name)
        timers[0].fire()
        return timers[0]

    @staticmethod
    def assert_single_timer(timers, function_name):
        if len(timers) != 1:
            raise AssertionError(
                f"Expected one {function_name} timer, found {len(timers)}"
            )


class RecordingCapturePolicy:
    def __init__(self, completed, *, base_interval, **_options):
        self.completed = completed
        self.base_interval = base_interval

    def observe(self, character, text, *, focused=True):
        self.completed.put((character, text, focused))
        return self.base_interval


def process_advance_ocr(reader, *, text="Hello."):
    """Finish one captured OCR cycle after a timer requested continuation."""
    loop_stop = Event()
    tracker = IncrementalDialogTracker(complete_dialogue_only=True)
    tracker.observe_canonical("Alice", "Hello.", "current-line")
    tracker.generation = reader.active_generation
    reader.recognize_frame = Mock(return_value=("Alice", text))

    def observe(*_args, **_options):
        loop_stop.set()
        return reader.interval_seconds

    with reader.pause_condition:
        latest = reader.frames.latest
        reader.frames.publish_locked(
            object() if latest.frame is None else latest.frame,
            fingerprint=latest.fingerprint,
            captured_at=monotonic(),
            visible=latest.visible,
            complete=latest.complete,
        )
    worker = LiveOCRWorker(reader, tracker, SimpleNamespace(observe=observe))
    worker.consume_frames(loop_stop)


class FakeDialogueFrame(dict):
    provenance = None


class AutoAdvanceFakeFrameHarness:
    def __init__(
        self,
        *,
        dialog_observed=None,
        ocr_purpose=None,
        frame_observed=None,
        tracker_options=None,
    ):
        self.clock = FakeClock()
        self.completed_observations = Queue()
        self.speech_executor = QueuedExecutor()
        self.playback_executor = QueuedExecutor()
        self.timer_scheduler = ManualTimerScheduler()
        self.focused = True
        self.frame_owner = "event-1"
        self.advance_calls = []
        self.played = []
        self.states = []
        self.pipeline_events = []
        self.errors = []
        self.recognized_frames = []
        self.reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=self.speech_executor,
            playback_executor=self.playback_executor,
            capture_frame=Mock(),
            recognize_frame=self._recognize,
            frame_presence=lambda frame: frame.get("visible", True),
            frame_equivalent=lambda before, after: (
                before["character"] == after["character"]
                and ocr_texts_equivalent(
                    before["text"], after["text"], punctuation_fallback=True
                )
            ),
            ocr_purpose=ocr_purpose,
            frame_observed=frame_observed,
            stable_frame_owner=lambda: self.frame_owner,
            dialog_observed=dialog_observed,
            prepare_chunk=lambda chunk: f"audio:{chunk.text}",
            play_prepared=self._play,
            report_error=self.errors.append,
            focus_probe=lambda: self.focused,
            adaptive_policy_factory=lambda **options: RecordingCapturePolicy(
                self.completed_observations,
                **options,
            ),
            tracker_options={
                "clock": self.clock,
                "idle_flush_seconds": 0.1,
                **(tracker_options or {}),
            },
            auto_advance=self._advance,
            require_visible_auto_advance=True,
            auto_advance_delay_seconds=0.2,
            auto_advance_confirmation_timeout_seconds=0.5,
            auto_advance_state_changed=lambda state, generation, attempt: (
                self.states.append((state, generation, attempt))
            ),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                self.pipeline_events.append((stage, generation, occurred_at, details))
            ),
        )
        self.stop_event = self.reader.stop_event
        self.worker = Thread(target=self.reader._run_ocr, args=(self.stop_event,))

    def start(self):
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        with self.reader.pause_condition:
            self.reader.pause_condition.notify_all()
        self.worker.join(timeout=1)
        if self.worker.is_alive():
            raise AssertionError("OCR worker did not stop")

    def push(
        self,
        character,
        text,
        *,
        background,
        fingerprint="same-glyphs",
        visible=True,
        complete=False,
        expected=None,
        captured_at=None,
        provenance=None,
    ):
        frame = FakeDialogueFrame(
            {
                "character": character,
                "text": text,
                "background": background,
                "visible": visible,
            }
        )
        frame.provenance = provenance

        with self.reader.pause_condition:
            snapshot = self.reader.frames.publish_locked(
                frame,
                fingerprint=fingerprint,
                captured_at=monotonic() if captured_at is None else captured_at,
                visible=visible,
                complete=complete,
            )
            self.reader.pause_condition.notify_all()
            if not self.reader.pause_condition.wait_for(
                lambda: self.reader.frames.processed_version >= snapshot.version,
                timeout=1,
            ):
                raise AssertionError(
                    f"OCR cycle {snapshot.version} did not finish: {self.errors!r}"
                )
        if not visible and self.completed_observations.empty():
            return
        observed = self.completed_observations.get(timeout=1)
        expected = (character, text) if expected is None else expected
        if observed[:2] != expected:
            raise AssertionError(
                f"Expected processed observation {expected!r}, "
                f"received {observed[:2]!r}"
            )

    def fire_advance(self):
        timer = self.timer_scheduler.fire_next("request")
        frame = self.reader.frames.latest.frame
        self.push(frame["character"], frame["text"], background="advance-recheck")
        return timer

    def prepare_ready_dialogue(self):
        self.push("Rhiannon", "I, erhm ...", background="first")
        self.push("Rhiannon", "I, erhm ...", background="animated-a")
        self.clock.advance(0.2)
        self.push("Rhiannon", "I, erhm ...", background="animated-b")

    def finish_playback(self):
        self.speech_executor.run_next()
        self.playback_executor.run_next()

    def change_recognition_context(self, barrier, purpose):
        reader = self.reader
        mutations = {
            "growth": lambda: setattr(
                reader.frames,
                "latest",
                replace(reader.frames.latest, fingerprint="more-glyphs"),
            ),
            "owner": lambda: setattr(self, "frame_owner", "other"),
            "epoch": lambda: setattr(reader.frames, "epoch", reader.frames.epoch + 1),
            "run": lambda: setattr(reader, "run_id", "different-run"),
            "hidden": lambda: setattr(
                reader.frames, "latest", replace(reader.frames.latest, visible=False)
            ),
            "focus": lambda: setattr(self, "focused", False),
            "focus-cycle": lambda: (
                reader._notify_capture_state(False, 0.1),
                reader._notify_capture_state(True, 0.1),
            ),
            "purpose": lambda: purpose.__setitem__(0, "legacy"),
            "pause": reader.toggle_pause,
            "pause-cycle": lambda: (reader.toggle_pause(), reader.toggle_pause()),
            "clear": reader.clear_queue,
            "stop": reader.stop_event.set,
            "shutdown": reader.shutdown_requested.set,
        }
        mutation = mutations.get(barrier)
        if mutation is not None:
            mutation()

    def _recognize(self, frame):
        self.recognized_frames.append(frame)
        return frame["character"], frame["text"]

    def _play(self, chunk, prepared):
        self.played.append((chunk, prepared))
        return True

    def _advance(self):
        self.advance_calls.append(self.reader.active_generation)
        return True


class AutoAdvanceFakeFrameEndToEndTest(unittest.TestCase):
    def test_capture_failure_with_pending_advance_accepts_next_dialogue_once(self):
        harness = AutoAdvanceFakeFrameHarness(
            tracker_options={"complete_dialogue_only": True}
        )
        requests, captured = Queue(), Queue()
        failure = RuntimeError("Capture temporarily unavailable")
        reader = harness.reader

        def capture_frame():
            result = requests.get(timeout=2)
            if isinstance(result, Exception):
                raise result
            return dict(result)

        def capture(result):
            harness.clock.advance(0.2)
            requests.put(result)
            captured.get(timeout=1)

        reader.capture_frame = capture_frame
        reader.capture_state_changed = lambda *_args: captured.put(None)
        reader.interval_seconds = 0.001
        capture_worker = Thread(target=reader._run_capture, args=(harness.stop_event,))
        first = {"character": "Ada", "text": "The first reply."}
        successor = {"character": "Ada", "text": "A different answer."}
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            capture_worker.start()
            try:
                for _ in range(3):
                    capture(first)
                harness.finish_playback()
                generation = reader.active_generation
                harness.timer_scheduler.fire_next("request")
                self.assertEqual(reader.advance.frame_request.generation, generation)

                capture(failure)

                self.assertEqual(harness.errors, [failure])
                self.assertEqual(harness.advance_calls, [])
                self.assertEqual(harness.speech_executor.jobs, [])
                for _ in range(3):
                    capture(successor)
                self.assertGreater(reader.active_generation, generation)
                self.assertIsNone(reader.advance.frame_request)
                self.assertEqual(harness.advance_calls, [])
                harness.finish_playback()
                capture(successor)
                self.assertEqual(harness.speech_executor.jobs, [])
                self.assertEqual(
                    [chunk.text for chunk, _ in harness.played],
                    [first["text"], successor["text"]],
                )
                self.assertEqual(harness.errors, [failure])
            finally:
                harness.stop()
                requests.put(failure)
                capture_worker.join(timeout=1)
                self.assertFalse(capture_worker.is_alive())

    def test_empty_ocr_withholds_advance_without_replaying_returning_text(self):
        for reject_empty in (False, True):
            with self.subTest(reject_empty=reject_empty):
                harness = AutoAdvanceFakeFrameHarness(
                    dialog_observed=lambda _speaker, text: (
                        bool(text) or not reject_empty
                    ),
                    tracker_options={"complete_dialogue_only": True},
                )
                text = "I ..."
                with patch(
                    "vntts.reading.advance.coordinator.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    try:
                        for _ in range(3):
                            harness.clock.advance(0.2)
                            harness.push("Narrator", text, background="same-dialogue")
                        harness.finish_playback()
                        generation = harness.reader.active_generation
                        pending = harness.timer_scheduler.pending("request")
                        self.assertTrue(pending)
                        harness.push("Narrator", "", background="empty-ocr")
                        self.assertEqual(harness.reader.active_generation, generation)
                        self.assertIsNone(harness.reader.advance.ready_generation)
                        self.assertFalse(pending[0].fire())
                        self.assertEqual(harness.advance_calls, [])
                        self.assertTrue(harness.reader.repeat_last())
                        harness.finish_playback()
                        self.assertIsNone(harness.reader.advance.ready_generation)
                        for _ in range(3):
                            harness.clock.advance(0.2)
                            harness.push("Narrator", text, background="same-dialogue")
                        self.assertEqual(harness.speech_executor.jobs, [])
                        self.assertEqual(
                            [chunk.text for chunk, _ in harness.played], [text, text]
                        )
                        harness.fire_advance()
                        self.assertEqual(harness.advance_calls, [generation])
                        self.assertEqual(harness.errors, [])
                    finally:
                        harness.stop()

    def test_empty_ocr_during_playback_keeps_speech_and_accepts_next_dialogue(self):
        harness = AutoAdvanceFakeFrameHarness(
            tracker_options={"complete_dialogue_only": True}
        )
        started, release = Event(), Event()

        def play(chunk, prepared):
            if chunk.text == "The first reply.":
                started.set()
                self.assertTrue(release.wait(timeout=2))
            return harness._play(chunk, prepared)

        harness.reader.play_prepared = play
        worker = None
        harness.start()
        try:
            for _ in range(3):
                harness.clock.advance(0.2)
                harness.push("Ada", "The first reply.", background="first")
            harness.speech_executor.run_next()
            worker = Thread(target=harness.playback_executor.run_next)
            worker.start()
            self.assertTrue(started.wait(timeout=1))
            current = harness.reader.current_chunk
            harness.push("Narrator", "", background="empty-ocr")
            self.assertIs(harness.reader.current_chunk, current)
            self.assertTrue(harness.reader.is_playback_current(current))
            for _ in range(3):
                harness.clock.advance(0.2)
                harness.push("Ada", "The first reply.", background="first")
            self.assertEqual(harness.speech_executor.jobs, [])
            for _ in range(3):
                harness.clock.advance(0.2)
                harness.push("Ada", "A different answer.", background="next")
            self.assertTrue(harness.reader.is_playback_current(current))
            release.set()
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive())
            harness.finish_playback()
            self.assertEqual(
                [chunk.text for chunk, _ in harness.played],
                ["The first reply.", "A different answer."],
            )
            self.assertEqual(harness.errors, [])
        finally:
            release.set()
            if worker is not None:
                worker.join(timeout=1)
            harness.stop()

    def test_early_identity_keeps_one_playback_and_advance_through_partial_noise(self):
        text = "These old accounts contradict the promise you just made."
        prefix = "These old accounts contradict"
        line = ChapterDialogue("A", "chapter", 1, "Ada", text, None)
        harness = AutoAdvanceFakeFrameHarness(
            tracker_options={
                "complete_dialogue_only": True,
                "early_dialogue_resolver": lambda speaker, partial: (
                    line if speaker == "Ada" and text.startswith(partial) else None
                ),
            },
        )
        harness.reader.recognize_frame = lambda frame: (
            RecognizedDialog("Ada", text, "A")
            if frame["text"] == text
            else (frame["character"], frame["text"])
        )
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                for _ in range(2):
                    harness.push("Ada", prefix, background="prefix")
                for noisy in (
                    prefix + " the promisc",
                    "Ada: " + prefix + " the promise yov",
                ):
                    harness.push("Narrator", noisy, background="noise")
                self.assertEqual(harness.reader.active_generation, 1)
                self.assertEqual(len(harness.speech_executor.jobs), 1)
                chunk = harness.speech_executor.jobs[0][2][0]
                self.assertEqual(
                    (chunk.character, chunk.text, chunk.line_id), ("Ada", text, "A")
                )
                self.assertIsNone(harness.reader.fully_observed_dialog())
                harness.push("Ada", text, background="full", complete=True)
                self.assertEqual(harness.reader.fully_observed_dialog().line_id, "A")
                harness.finish_playback()
                self.assertEqual(harness.reader.fully_observed_dialog().line_id, "A")
                harness.fire_advance()
                self.assertEqual(harness.advance_calls, [1])
                self.assertEqual(len(harness.played), 1)
                harness.reader.clear_queue()
                self.assertIsNone(harness.reader.fully_observed_dialog())
                self.assertEqual(harness.speech_executor.jobs, [])
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_uncertain_ocr_controls_require_current_run_owner_epoch_and_focus(self):
        from vntts.dialog_capture import OCRUncertainError
        from vntts.ocr.result import OCRResult

        for barrier in (
            "current",
            "growth",
            "owner",
            "epoch",
            "run",
            "hidden",
            "focus",
            "focus-cycle",
            "purpose",
            "pause",
            "pause-cycle",
            "clear",
            "stop",
            "shutdown",
        ):
            with self.subTest(barrier=barrier):
                purpose = ["expected-successor-prefix"]
                admitted = Mock()
                harness = AutoAdvanceFakeFrameHarness(ocr_purpose=lambda: purpose[0])
                reader = harness.reader
                reader.ocr_uncertain = admitted
                reader.workers.stop_event = Event()
                reader.frames.latest = FrameSnapshot(
                    object(), fingerprint="prefix", visible=True, version=1
                )
                uncertainty = OCRUncertainError(
                    OCRResult("Narrator", "noise", 0, "test", 1), 60
                )

                def recognize(_frame):
                    harness.change_recognition_context(barrier, purpose)
                    harness.stop_event.set()
                    raise uncertainty

                reader.recognize_frame = recognize
                with patch.object(reader.speech, "schedule_tracked"):
                    reader._run_ocr(harness.stop_event)
                if barrier in {"current", "growth"}:
                    admitted.assert_called_once()
                    self.assertIs(admitted.call_args.args[0], uncertainty)
                    self.assertTrue(admitted.call_args.args[1]())
                else:
                    admitted.assert_not_called()
                self.assertEqual(harness.errors, [])

    def test_ocr_requires_current_owner_epoch_focus_and_purpose(self):
        for change in (
            "growth",
            "legacy",
            "owner",
            "epoch",
            "hidden",
            "focus",
            "purpose",
            "owner-static",
            "epoch-static",
            "focus-static",
            "purpose-static",
        ):
            with self.subTest(change=change):
                purpose = [
                    "legacy" if change == "legacy" else "expected-successor-prefix"
                ]
                observed = Mock(
                    return_value=CanonicalDialogRoute("Ada", "Next canonical line.")
                )
                harness = AutoAdvanceFakeFrameHarness(
                    ocr_purpose=lambda: purpose[0],
                    dialog_observed=observed,
                    tracker_options={"complete_dialogue_only": True},
                )
                reader = harness.reader
                # End this bounded worker loop without cancelling the Reading run.
                reader.workers.stop_event = Event()
                reader.frames.latest = FrameSnapshot(
                    object(), fingerprint="first-letter", visible=True, version=1
                )
                reader.line_id_resolver = lambda *_args: "line-2"

                def recognize(_frame):
                    # Fingerprints are diagnostic; ownership changes invalidate OCR.
                    if not change.endswith("-static"):
                        reader.frames.latest = replace(
                            reader.frames.latest, fingerprint="more-letters"
                        )
                    condition = change.removesuffix("-static")
                    if condition == "owner":
                        harness.frame_owner = "event-2"
                    elif condition == "epoch":
                        reader.frames.epoch += 1
                    elif condition == "hidden":
                        reader.frames.latest = replace(
                            reader.frames.latest, visible=False
                        )
                    elif condition == "focus":
                        harness.focused = False
                    elif condition == "purpose":
                        purpose[0] = "legacy"
                    harness.stop_event.set()
                    return "Ada", "N"

                reader.recognize_frame = recognize
                reader._run_ocr(harness.stop_event)

                if change in {"growth", "legacy"}:
                    observed.assert_called_once_with("Ada", "N")
                    self.assertEqual(len(harness.speech_executor.jobs), 1)
                    chunk = harness.speech_executor.jobs[0][2][0]
                    self.assertEqual(chunk.text, "Next canonical line.")
                else:
                    observed.assert_not_called()
                    self.assertEqual(harness.speech_executor.jobs, [])
                self.assertEqual(harness.errors, [])

    def test_generated_route_rechecks_new_glyphs_with_same_compact_fingerprint(self):
        partial = "ae You DO have shillings ]"
        full = "You DO have shillings, don't you, miss?"
        harness = AutoAdvanceFakeFrameHarness(
            tracker_options={
                "complete_dialogue_only": True,
                "early_dialogue_resolver": (
                    lambda speaker, text: (
                        ChapterDialogue("early", "chapter", 1, speaker, full, None)
                        if text == full
                        else None
                    )
                ),
            },
        )
        harness.start()
        self.addCleanup(harness.stop)

        harness.push("Hotelier", partial, background="partial")
        harness.push("Hotelier", partial, background="partial")
        harness.push("Hotelier", full, background="full")
        harness.push("Hotelier", full, background="full")

        self.assertEqual(
            [frame["text"] for frame in harness.recognized_frames],
            [partial, partial, full, full],
        )
        self.assertEqual(
            harness.speech_executor.jobs[0][2][0].text,
            full,
        )
        self.assertEqual(harness.errors, [])

    def test_live_tts_recognizes_every_frame_during_render_changes(self):
        harness = AutoAdvanceFakeFrameHarness()
        harness.start()
        self.addCleanup(harness.stop)

        harness.push("Alice", "First", background="partial")
        harness.push(
            "Alice",
            "First words appeared",
            background="full",
        )

        self.assertEqual(len(harness.recognized_frames), 2)

    def test_invisible_frame_runs_ocr_without_admitting_dialogue(self):
        harness = AutoAdvanceFakeFrameHarness()
        harness.start()
        self.addCleanup(harness.stop)

        harness.push(
            "bad OCR",
            "popup",
            background="popup",
            fingerprint="popup",
            visible=False,
            expected=(None, ""),
        )

        self.assertEqual(len(harness.recognized_frames), 1)

    def test_timer_requires_ocr_of_a_capture_taken_after_request(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()
            harness.finish_playback()
            harness.timer_scheduler.fire_next("request")
            requested_at = harness.reader.advance.frame_request.requested_at
            self.assertEqual(harness.advance_calls, [])
            harness.push(
                "Rhiannon",
                "I, erhm ...",
                background="old-capture",
                captured_at=requested_at - 1,
            )
            self.assertEqual(harness.advance_calls, [])
            harness.push("Rhiannon", "I, erhm ...", background="fresh-capture")
            self.assertEqual(harness.advance_calls, [1])

    def test_newer_ocr_dialogue_cancels_old_key_even_with_permissive_comparator(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()
            harness.finish_playback()
            harness.reader.frame_equivalent = lambda *_frames: True
            harness.timer_scheduler.fire_next("request")
            harness.push(
                "Rhiannon", "I, erhm ... but there is more.", background="successor"
            )
            self.assertEqual(harness.advance_calls, [])
            self.assertIsNone(harness.reader.advance.frame_request)

    def test_disabling_auto_advance_cancels_delayed_key_press(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()
            harness.speech_executor.run_next()
            harness.playback_executor.run_next()
            pending = harness.timer_scheduler.pending("request")
            self.assertEqual(len(pending), 1)

            self.assertFalse(harness.reader.advance.set_callback(None))

            self.assertTrue(pending[0].cancelled)
            self.assertFalse(pending[0].fire())
            self.assertEqual(harness.advance_calls, [])

    def test_delayed_next_screen_confirms_after_playback_without_duplicate_press(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()

            self.assertEqual(
                harness.timer_scheduler.pending("request"),
                [],
            )
            self.assertEqual(harness.reader.advance.ready_generation, 1)
            harness.speech_executor.run_next()
            self.assertEqual(
                harness.timer_scheduler.pending("request"),
                [],
            )

            harness.playback_executor.run_next()

            self.assertEqual(len(harness.played), 1)
            self.assertIsNotNone(
                harness.reader.pipeline.snapshot().last_playback_completed_at
            )
            self.assertEqual(
                len(harness.timer_scheduler.pending("request")),
                1,
            )
            harness.fire_advance()
            self.assertEqual(harness.advance_calls, [1])
            self.assertEqual(harness.states, [("dispatched", 1, 1)])

            recognized_before_advance = len(harness.recognized_frames)
            harness.push(
                "Rhiannon",
                "I, erhm ...",
                background="delayed-transition-a",
            )
            harness.push(
                "Rhiannon",
                "I, erhm ...",
                background="delayed-transition-b",
            )
            self.assertEqual(
                len(harness.recognized_frames),
                recognized_before_advance + 2,
            )
            self.assertEqual(harness.advance_calls, [1])

            harness.push("Rhiannon", "I, erhm ... again.", background="next-a")
            harness.push("Rhiannon", "I, erhm ... again.", background="next-b")

            self.assertEqual(harness.reader.active_generation, 2)
            self.assertIsNone(harness.reader.advance.pending_generation)
            self.assertEqual(harness.advance_calls, [1])
            self.assertEqual(
                harness.states,
                [("dispatched", 1, 1), ("confirmed", 1, 1)],
            )
            stages = {
                stage
                for stage, generation, _occurred_at, _details in harness.pipeline_events
                if generation == 1
            }
            self.assertTrue(
                {
                    "ocr",
                    "stable-text",
                    "generation-start",
                    "first-pcm",
                    "playback-completion",
                    "key-dispatch",
                    "confirmed-next-dialogue",
                }.issubset(stages)
            )
            self.assertEqual(
                harness.timer_scheduler.pending("_confirmation_expired"),
                [],
            )
            self.assertEqual(harness.errors, [])

    def test_timed_out_advance_recognizes_same_fingerprint_without_another_press(self):
        for stale_text in ("", "I, erhm ..."):
            with self.subTest(stale_text=stale_text):
                harness = AutoAdvanceFakeFrameHarness(
                    dialog_observed=lambda _character, text: bool(text),
                    tracker_options={"complete_dialogue_only": True},
                )
                with patch(
                    "vntts.reading.advance.coordinator.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    try:
                        harness.prepare_ready_dialogue()
                        harness.finish_playback()
                        harness.fire_advance()
                        harness.push(
                            "Rhiannon" if stale_text else None,
                            stale_text,
                            background="unrecognized-next-frame",
                        )
                        harness.timer_scheduler.fire_next("_confirmation_expired")
                        harness.timer_scheduler.fire_next("_confirmation_expired")
                        self.assertIsNone(harness.reader.advance.pending_generation)
                        self.assertEqual(harness.reader.advance.failed_generation, 1)
                        recognized_before_recovery = len(harness.recognized_frames)

                        for background in ("recovery-a", "recovery-b"):
                            harness.push(
                                "Rhiannon",
                                "The recovered line.",
                                background=background,
                            )
                        harness.clock.advance(0.2)
                        harness.push(
                            "Rhiannon",
                            "The recovered line.",
                            background="recovery-complete",
                        )
                        harness.finish_playback()

                        self.assertGreater(
                            len(harness.recognized_frames), recognized_before_recovery
                        )
                        self.assertEqual(harness.reader.active_generation, 2)
                        self.assertEqual(
                            [chunk.text for chunk, _prepared in harness.played],
                            ["I, erhm ...", "The recovered line."],
                        )
                        self.assertEqual(harness.advance_calls, [1])
                        self.assertIsNone(harness.reader.advance.failed_generation)
                        self.assertEqual(harness.errors, [])
                    finally:
                        harness.stop()

    def _waiting_for_advance(self, *, diagnostic=False):
        harness = AutoAdvanceFakeFrameHarness()
        self.enterContext(
            patch(
                "vntts.reading.advance.coordinator.Timer",
                side_effect=harness.timer_scheduler.create,
            )
        )
        harness.start()
        self.addCleanup(harness.stop)
        harness.prepare_ready_dialogue()
        harness.finish_playback()
        if diagnostic:
            harness.reader.advance.request(1, input_origin="user-diagnostic")
            harness.push("Rhiannon", "I, erhm ...", background="diagnostic")
        else:
            harness.fire_advance()
        return harness

    def test_replacing_sender_preserves_confirmation_without_repeating_input(self):
        harness = self._waiting_for_advance()
        advance = harness.reader.advance
        confirmation = advance.timer
        replacement = Mock(return_value=True)
        advance.set_callback(replacement)
        self.assertIs(advance.timer, confirmation)
        harness.timer_scheduler.fire_next("_confirmation_expired")
        for background in ("a", "b"):
            harness.push("Rhiannon", "I, erhm ...", background=background)
        self.assertEqual(harness.advance_calls, [1])
        replacement.assert_not_called()
        self.assertEqual(advance.pending_generation, 1)
        self.assertEqual(harness.errors, [])

    def test_user_diagnostic_press_is_never_repeated(self):
        harness = self._waiting_for_advance(diagnostic=True)
        harness.timer_scheduler.fire_next("_confirmation_expired")
        for background in ("a", "b"):
            harness.push("Rhiannon", "I, erhm ...", background=background)
        self.assertEqual(harness.advance_calls, [1])
        self.assertEqual(harness.errors, [])

    def test_retry_needs_distinct_post_timeout_sources_and_stops_after_two_presses(
        self,
    ):
        harness = self._waiting_for_advance()
        cached = monotonic()
        harness.timer_scheduler.fire_next("_confirmation_expired")
        fresh = monotonic()
        for sequence, source in ((1, cached), (2, fresh), (2, fresh), (2, monotonic())):
            harness.push(
                "Rhiannon",
                "I, erhm ...",
                background="cached",
                provenance=SimpleNamespace(
                    frame_sequence=sequence, source_monotonic=source
                ),
            )
        self.assertEqual(harness.advance_calls, [1])
        harness.push(
            "Rhiannon",
            "I, erhm ...",
            background="fresh",
            provenance=SimpleNamespace(frame_sequence=3, source_monotonic=monotonic()),
        )
        self.assertEqual(harness.advance_calls, [1, 1])
        self.assertEqual(harness.states[-1], ("dispatched", 1, 2))
        harness.timer_scheduler.fire_next("_confirmation_expired")
        for background in ("a", "b", "c"):
            harness.push("Rhiannon", "I, erhm ...", background=background)
        harness.timer_scheduler.fire_next("_confirmation_expired")
        self.assertEqual(harness.states[-1], ("failed", 1, 2))
        self.assertEqual(harness.advance_calls, [1, 1])
        self.assertEqual(len(harness.played), 1)
        self.assertEqual(harness.errors, [])

    def test_single_successor_confirms_retry_without_replaying_original(self):
        harness = self._waiting_for_advance()
        harness.timer_scheduler.fire_next("_confirmation_expired")
        for background in ("a", "b"):
            harness.push("Rhiannon", "I, erhm ...", background=background)
        for background in ("next-a", "next-b"):
            harness.push("Hotelier", "The next line.", background=background)
        self.assertEqual(harness.states[-1], ("confirmed", 1, 2))
        self.assertEqual(harness.reader.active_generation, 2)
        self.assertEqual(len(harness.played), 1)
        self.assertEqual(harness.errors, [])

    def test_transient_partial_line_disarms_retry_even_if_original_returns(self):
        harness = self._waiting_for_advance()
        harness.timer_scheduler.fire_next("_confirmation_expired")
        for text in ("I, erhm ...", "I, er", "I, erhm ...", "I, erhm ..."):
            harness.push("Rhiannon", text, background="changing")
        self.assertEqual(harness.advance_calls, [1])
        self.assertEqual(harness.errors, [])

    def test_unreadable_frame_ends_retry_before_the_original_words_return(self):
        harness = self._waiting_for_advance()
        harness.timer_scheduler.fire_next("_confirmation_expired")
        reader = harness.reader
        self.assertIsNotNone(reader.advance.retry)
        failure = RuntimeError("layout unavailable")

        class UnreadableFrame:
            @property
            def layout_kind(self):
                raise failure

        with reader.pause_condition:
            reader.frames.publish_locked(
                UnreadableFrame(),
                fingerprint=None,
                captured_at=monotonic(),
                visible=True,
                complete=False,
            )
            reader.pause_condition.notify_all()
            self.assertTrue(
                reader.pause_condition.wait_for(
                    lambda: not reader.frames.pending, timeout=1
                )
            )
            self.assertIsNone(reader.advance.retry)

        for background in ("returned", "held"):
            harness.push("Rhiannon", "I, erhm ...", background=background)
        self.assertEqual(harness.advance_calls, [1])
        self.assertEqual(harness.errors, [failure])

    def test_retry_cannot_cross_a_capture_or_control_change(self):
        for change in ("capture", "focus", "owner", "pause", "disabled"):
            with self.subTest(change=change):
                harness = self._waiting_for_advance()
                harness.timer_scheduler.fire_next("_confirmation_expired")
                harness.push("Rhiannon", "I, erhm ...", background="before")
                reader = harness.reader
                if change == "capture":
                    harness.push(
                        "Rhiannon",
                        "I, erhm ...",
                        background="changed",
                        provenance=SimpleNamespace(session_id="replacement"),
                    )
                elif change == "focus":
                    reader._notify_capture_state(False, 0.1)
                elif change == "owner":
                    harness.frame_owner = "other"
                    harness.push("Rhiannon", "I, erhm ...", background="other")
                    harness.frame_owner = "event-1"
                elif change == "pause":
                    reader.toggle_pause()
                    reader.toggle_pause()
                else:
                    reader.advance.set_callback(None)
                    reader.advance.set_callback(harness._advance)
                for background in ("returned", "held"):
                    harness.push("Rhiannon", "I, erhm ...", background=background)
                self.assertEqual(harness.advance_calls, [1])
                self.assertEqual(harness.errors, [])
            self.doCleanups()

    def test_puzzle_after_advance_waits_for_dialogue_without_manual_warning(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()
            harness.finish_playback()
            harness.fire_advance()
            for background in ("puzzle-start", "puzzle-wait", "puzzle-still-open"):
                harness.push(None, "", background=background, visible=False)
                harness.timer_scheduler.fire_next("_confirmation_expired")

            self.assertEqual(
                harness.states,
                [("dispatched", 1, 1), ("dialogue-hidden", 1, 1)],
            )
            self.assertEqual(harness.reader.advance.pending_generation, 1)
            self.assertIsNone(harness.reader.advance.failed_generation)
            self.assertIsNone(harness.reader.pipeline.snapshot().last_auto_advance_at)
            self.assertEqual(harness.advance_calls, [1])

            def timeout_during_recognition(frame):
                harness.timer_scheduler.fire_next("_confirmation_expired")
                return harness._recognize(frame)

            with patch.object(
                harness.reader, "recognize_frame", timeout_during_recognition
            ):
                harness.push("Hotelier", "The recovered line.", background="recovery-a")
            harness.push("Hotelier", "The recovered line.", background="recovery-b")

            self.assertEqual(harness.reader.active_generation, 2)
            self.assertIsNone(harness.reader.advance.pending_generation)
            self.assertEqual(
                [state for state, _, _ in harness.states],
                ["dispatched", "dialogue-hidden", "confirmed"],
            )
            self.assertEqual(harness.advance_calls, [1])
            self.assertEqual(harness.errors, [])

    def test_original_line_returning_after_disappearance_still_warns_without_retry(
        self,
    ):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()
            harness.finish_playback()
            harness.fire_advance()
            harness.push(None, "", background="temporary-hide", visible=False)
            harness.timer_scheduler.fire_next("_confirmation_expired")
            harness.push("Rhiannon", "I, erhm ...", background="original-returns")
            harness.push("Rhiannon", "I, erhm ...", background="still-visible")
            harness.timer_scheduler.fire_next("_confirmation_expired")

            self.assertEqual(harness.states[-1], ("failed", 1, 1))
            self.assertEqual(harness.reader.advance.failed_generation, 1)
            self.assertIsNone(harness.reader.advance.pending_generation)
            self.assertIsNone(harness.reader.pipeline.snapshot().last_auto_advance_at)
            self.assertEqual(harness.advance_calls, [1])
            self.assertEqual(harness.errors, [])

    def test_transient_ocr_after_dispatch_cannot_cancel_unchanged_line_warning(self):
        for speaker, text in (("Rhiannon", "I, er"), ("Unknown", "Noise."), (None, "")):
            with self.subTest(text=text):
                harness = AutoAdvanceFakeFrameHarness()
                with patch(
                    "vntts.reading.advance.coordinator.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    try:
                        harness.prepare_ready_dialogue()
                        harness.finish_playback()
                        harness.fire_advance()
                        harness.push(speaker, text, background="transient")
                        harness.push("Rhiannon", "I, erhm ...", background="unchanged")
                        for _ in range(2):
                            harness.timer_scheduler.fire_next("_confirmation_expired")
                        self.assertEqual(harness.states[-1], ("failed", 1, 1))
                        self.assertIsNone(harness.reader.advance.pending_generation)
                        self.assertEqual(harness.advance_calls, [1])
                        self.assertEqual(harness.errors, [])
                    finally:
                        harness.stop()

    def test_unconfirmed_press_is_not_retried_after_focus_returns(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            self.addCleanup(harness.stop)
            harness.prepare_ready_dialogue()
            harness.finish_playback()
            harness.fire_advance()

            self.assertEqual(harness.advance_calls, [1])
            harness.focused = False
            harness.timer_scheduler.fire_next("_confirmation_expired")
            self.assertEqual(
                len(harness.timer_scheduler.pending("_confirmation_expired")),
                1,
            )

            harness.focused = True
            harness.timer_scheduler.fire_next("_confirmation_expired")
            self.assertEqual(harness.advance_calls, [1])
            self.assertEqual(harness.states[-1], ("waiting", 1, 1))
            harness.push("Rhiannon", "I, erhm ...", background="focus-returned")
            harness.push("Rhiannon", "I, erhm ...", background="same-line")
            self.assertEqual(harness.advance_calls, [1])
            self.assertIsNone(harness.reader.advance.failed_generation)
            harness.timer_scheduler.fire_next("_confirmation_expired")
            self.assertEqual(harness.states[-1], ("failed", 1, 1))
            self.assertEqual(harness.reader.advance.failed_generation, 1)
            self.assertIsNone(harness.reader.advance.pending_generation)
            self.assertEqual(harness.errors, [])

            harness.push(
                "Hotelier",
                "The recovered line.",
                background="recovery-a",
                fingerprint="recovery-a",
            )
            harness.push(
                "Hotelier",
                "The recovered line.",
                background="recovery-b",
                fingerprint="recovery-b",
            )

            self.assertEqual(harness.reader.active_generation, 2)
            self.assertEqual(
                harness.states,
                [
                    ("dispatched", 1, 1),
                    ("waiting", 1, 1),
                    ("failed", 1, 1),
                ],
            )
            self.assertEqual(harness.advance_calls, [1])
            self.assertIsNone(harness.reader.advance.failed_generation)
            timeout_events = [
                event
                for event in harness.pipeline_events
                if event[0] == "auto-advance-timeout" and event[1] == 1
            ]
            self.assertEqual(len(timeout_events), 1)

    def test_completion_only_frame_change_runs_ocr_without_a_stable_route(self):
        harness = AutoAdvanceFakeFrameHarness()
        harness.start()
        self.addCleanup(harness.stop)
        harness.push("Ada", "Same line.", background="first")
        harness.push("Ada", "Same line.", background="with-cue", complete=True)

        self.assertEqual(len(harness.recognized_frames), 2)
        self.assertEqual(harness.errors, [])


class AdaptiveSpeechBackpressureTest(unittest.TestCase):
    def test_underflow_serializes_until_a_clean_cooldown_has_elapsed(self):
        clock = FakeClock()
        policy = AdaptiveSpeechBackpressure(
            normal_jobs=2,
            cooldown_seconds=10,
            clock=clock,
        )

        self.assertEqual(
            policy.observe_playback(underflowed=True),
            (1, True),
        )
        clock.advance(9)
        self.assertEqual(
            policy.observe_playback(underflowed=False),
            (1, False),
        )
        clock.advance(1)
        self.assertEqual(
            policy.observe_playback(underflowed=False),
            (2, True),
        )

    def test_another_underflow_restarts_the_cooldown(self):
        clock = FakeClock()
        policy = AdaptiveSpeechBackpressure(cooldown_seconds=10, clock=clock)

        policy.observe_playback(underflowed=True)
        clock.advance(9)
        policy.observe_playback(underflowed=True)
        clock.advance(2)

        self.assertEqual(
            policy.observe_playback(underflowed=False),
            (1, False),
        )

    def test_serial_backend_never_reports_a_backpressure_transition(self):
        policy = AdaptiveSpeechBackpressure(normal_jobs=1)

        self.assertEqual(
            policy.observe_playback(underflowed=True),
            (1, False),
        )


class IncrementalDialogTrackerTest(unittest.TestCase):
    def test_punctuation_inside_a_sound_cue_does_not_split_the_cue(self):
        tracker = self.create_tracker()
        text = "*whimper. Sob* Doris!"
        tracker.observe("Ada", text)

        self.assertEqual(tracker.observe("Ada", text), [SpeechChunk(1, "Ada", text)])

    def test_equivalent_ocr_after_early_story_audio_allows_auto_advance(self):
        cases = (
            (
                "Clerk",
                "And during that time, the new arrival will stay temporarily in a guest room at the Nowa Miedź office.",
                "And during that time, the new arrival will stay temporarily in a guest room at the Nowa Miedz office.",
                "And during that time, the new arrival will stay temporarily",
            ),
            (
                "Narrator",
                "Now, the Shades have gathered together, surrounding a human in gray-and-white checkered clothing standing in the middle.",
                "Now, the Shades have gathered together, surrounding a human in gray-and- white checkered clothing standing in the middle.",
                "Now, the Shades have gathered together, surrounding a human",
            ),
        )
        for speaker, canonical, observed, prefix in cases:
            with self.subTest(speaker=speaker):
                tracker = self.create_tracker(
                    complete_dialogue_only=True,
                    early_dialogue_resolver=lambda speaker, _text: ChapterDialogue(
                        "early", "chapter", 1, speaker, canonical, None
                    ),
                )
                tracker.observe(speaker, prefix)
                self.assertEqual(
                    tracker.observe(speaker, prefix),
                    [SpeechChunk(1, speaker, canonical)],
                )
                tracker.observe(speaker, observed)
                tracker.observe(speaker, observed)
                self.clock.advance(0.8)
                self.assertEqual(tracker.observe(speaker, observed), [])
                self.assertTrue(tracker.is_idle_complete())
                self.assertEqual(tracker.generation, 1)

    def test_changed_ocr_after_early_story_audio_stays_blocked(self):
        canonical = "The visitor will stay at the Nowa Miedź office."
        tracker = self.create_tracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda speaker, _text: ChapterDialogue(
                "early", "chapter", 1, speaker, canonical, None
            ),
        )
        tracker.observe("Clerk", "The visitor will stay")
        self.assertEqual(
            tracker.observe("Clerk", "The visitor will stay"),
            [SpeechChunk(1, "Clerk", canonical)],
        )
        changed = "The visitor will stay at the Nowa Miedz hotel."
        tracker.observe("Clerk", changed)
        tracker.observe("Clerk", changed)
        self.clock.advance(0.8)
        self.assertEqual(tracker.observe("Clerk", changed), [])
        self.assertFalse(tracker.is_idle_complete())

    def test_cursor_owned_silent_event_is_ready_once_without_speech(self):
        tracker = IncrementalDialogTracker()

        self.assertTrue(tracker.observe_silent("event-silent"))
        self.assertEqual(tracker.generation, 1)
        self.assertTrue(tracker.is_idle_complete())
        self.assertFalse(tracker.observe_silent("event-silent"))
        self.assertEqual(tracker.generation, 1)

        self.assertEqual(tracker.observe("Ada", "Spoken line."), [])
        self.assertEqual(tracker.generation, 2)
        self.assertFalse(tracker.is_idle_complete())

    def test_cursor_owned_canonical_line_emits_once_without_ocr_stability_delay(self):
        tracker = IncrementalDialogTracker()

        chunks = tracker.observe_canonical("Ada", "Canonical line.", "line-1")

        self.assertEqual(
            chunks,
            [
                SpeechChunk(
                    1,
                    "Ada",
                    "Canonical line.",
                    ordinal=1,
                    line_id="line-1",
                )
            ],
        )
        self.assertTrue(tracker.is_idle_complete())
        self.assertEqual(
            tracker.observe_canonical("Ada", "Canonical line.", "line-1"), []
        )
        self.assertEqual(tracker.generation, 1)

    def test_canonical_line_ignores_later_ordinary_ocr_suffix(self):
        tracker = IncrementalDialogTracker()
        canonical = tracker.observe_canonical("Ada", "Canonical line.", "line-1")

        self.assertEqual(tracker.observe("Ada", "Canonical line. OCR junk"), [])
        self.assertEqual(tracker.observe("Ada", "Canonical line. OCR junk"), [])
        self.assertEqual(tracker.flush(), [])
        self.assertEqual(tracker.generation, 1)
        self.assertEqual([chunk.text for chunk in canonical], ["Canonical line."])

        self.assertEqual(tracker.observe("Bea", "Fallback reply."), [])
        self.assertEqual(
            tracker.observe("Bea", "Fallback reply."),
            [SpeechChunk(2, "Bea", "Fallback reply.")],
        )

    def test_canonical_event_keeps_actual_history_without_prefilling_stability(self):
        for stability_frames in (2, sys.maxsize):
            with self.subTest(stability_frames=stability_frames):
                tracker = self.create_tracker(stability_frames=stability_frames)
                chunks = tracker.observe_canonical("Ada", "Canonical line.", "line-1")
                self.assertEqual(len(chunks), 1)
                self.assertEqual(
                    (chunks[0].generation, chunks[0].ordinal, chunks[0].line_id),
                    (1, 1, "line-1"),
                )
                self.assertEqual(tuple(tracker.history), ("Canonical line.",))
                self.assertEqual(tracker.history.maxlen, stability_frames)
                self.assertTrue(tracker.is_idle_complete())
                self.assertEqual(
                    tracker.observe_canonical("Ada", "Canonical line.", "line-1"), []
                )
                self.assertEqual(tracker.observe("Ada", "Canonical line. noise"), [])
                self.assertEqual(tracker.flush(), [])
                self.assertEqual(tracker.generation, 1)
        tracker = self.create_tracker()
        tracker.observe_canonical("Ada", "Canonical line.", "line-1")
        tracker.expect_new_dialog()
        self.assertEqual(tracker.observe("Bea", "A new reply."), [])
        self.assertEqual(
            tracker.observe("Bea", "A new reply."),
            [SpeechChunk(2, "Bea", "A new reply.")],
        )
        self.assertEqual(tuple(tracker.pending_history), ())
        self.assertEqual(tracker.next_chunk_ordinal, 2)

    def test_pending_dialog_reset_discards_conflicting_and_canonical_state(self):
        tracker = self.create_tracker()
        tracker.observe_canonical("Ada", "Original line.", "original")
        tracker.expect_new_dialog()
        self.clock.advance(0.3)
        self.assertEqual(tracker.observe("Bea", "Next line."), [])
        self.assertEqual(tracker.pending_character, "Bea")
        self.assertEqual(tracker.generation, 1)
        self.assertEqual(
            tracker.observe("Bea", "Next line."), [SpeechChunk(2, "Bea", "Next line.")]
        )
        self.assertIsNone(tracker.canonical_line_id)
        self.assertIsNone(tracker.silent_event_id)
        self.assertFalse(tracker.transition_expected)
        self.assertFalse(tracker.conflicting_observation)
        self.assertEqual(tracker.pending_character, None)
        self.assertEqual(tuple(tracker.pending_history), ())
        self.assertEqual(tracker.last_change_at, self.clock())
        self.assertEqual(tracker.last_stable_change_at, self.clock())
        self.assertEqual(tracker.observe("Bea", ""), [])
        self.assertEqual(tracker.generation, 2)
        self.assertEqual(tracker.committed_text, "Next line.")
        self.assertEqual(tracker.history.maxlen, 2)
        self.assertEqual(tuple(tracker.history), ())
        self.assertIsNone(tracker.last_stable_change_at)
        self.assertEqual(tracker.next_chunk_ordinal, 2)
        self.assertTrue(tracker.observe_silent("silent"))
        self.assertEqual(tracker.generation, 3)
        self.assertTrue(tracker.is_idle_complete())

    def test_punctuation_boundaries_preserve_decimals_ellipsis_and_clauses(self):
        for text, sentences in (
            (
                "A 3.14 value. Wait... Yes!\tNext?\nTail",
                ["A 3.14 value.", "Wait...", "Yes!", "Next?", "Tail"],
            ),
            ("internal.word stays", ["internal.word stays"]),
            ("...!? ", ["...!?"]),
        ):
            tracker = self.create_tracker()
            tracker.observe("Ada", text)
            chunks = tracker.observe("Ada", text)
            emitted = [chunk.text for chunk in chunks]
            emitted += [chunk.text for chunk in tracker.flush()]
            self.assertEqual(
                emitted, [part for part in sentences if any(c.isalnum() for c in part)]
            )
        tracker = self.create_tracker(
            complete_sentences_only=False, min_chunk_characters=1
        )
        tracker.observe("Ada", "One, two; three: tail")
        chunks = tracker.observe("Ada", "One, two; three: tail")
        self.assertEqual([chunk.text for chunk in chunks], ["One, two; three:"])
        self.assertEqual([chunk.text for chunk in tracker.flush()], ["tail"])

    def create_tracker(self, **options):
        self.clock = FakeClock()
        return IncrementalDialogTracker(clock=self.clock, **options)

    def test_typewriter_text_is_spoken_after_sentence_becomes_stable(self):
        tracker = self.create_tracker()

        self.assertEqual(tracker.observe("Alice", "Hello"), [])
        self.assertEqual(tracker.observe("Alice", "Hello world."), [])
        self.assertEqual(
            tracker.observe("Alice", "Hello world. How"),
            [SpeechChunk(1, "Alice", "Hello world.")],
        )

    def test_ocr_correction_in_unspoken_text_is_not_repeated(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "The qu1ck brown")
        tracker.observe("Alice", "The quick brown fox")
        self.assertEqual(tracker.observe("Alice", "The quick brown fox."), [])
        self.assertEqual(
            tracker.observe("Alice", "The quick brown fox."),
            [SpeechChunk(1, "Alice", "The quick brown fox.")],
        )

    def test_idle_text_is_flushed_without_sentence_punctuation(self):
        tracker = self.create_tracker(idle_flush_seconds=0.7)

        tracker.observe("Narrator", "A quiet morning")
        tracker.observe("Narrator", "A quiet morning")
        self.clock.advance(0.8)

        self.assertEqual(
            tracker.observe("Narrator", "A quiet morning"),
            [SpeechChunk(1, "Narrator", "A quiet morning")],
        )

    def test_exact_route_mode_emits_one_complete_multi_sentence_dialogue(self):
        tracker = self.create_tracker(
            idle_flush_seconds=0.7,
            complete_dialogue_only=True,
        )
        text = "The road was long. We should rest now."

        tracker.observe("Rhiannon", text)
        self.assertEqual(tracker.observe("Rhiannon", text), [])
        self.clock.advance(0.8)

        self.assertEqual(
            tracker.observe("Rhiannon", text),
            [SpeechChunk(1, "Rhiannon", text)],
        )

    def test_exact_route_mode_can_emit_unique_full_line_before_idle(self):
        full_text = "These old ones are enough to carry everyone."
        resolver = Mock(
            return_value=ChapterDialogue(
                "early", "chapter", 1, "Kamuta", full_text, None
            )
        )
        tracker = self.create_tracker(
            idle_flush_seconds=0.7,
            complete_dialogue_only=True,
            early_dialogue_resolver=resolver,
        )

        tracker.observe("Kamuta", "These old ones are enough")
        chunks = tracker.observe("Kamuta", "These old ones are enough to")

        self.assertEqual(chunks, [SpeechChunk(1, "Kamuta", full_text)])
        resolver.assert_called_once_with("Kamuta", "These old ones are enough")

    def test_exact_route_mode_expands_missing_wav_line_once_before_live_fallback(self):
        full_text = (
            "T-Two?! No, that's too much! Oh, how about this! I'll clean the "
            "room before I go. You won't find so much as a single feather—promise!"
        )
        tracker = self.create_tracker(
            idle_flush_seconds=0.7,
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda speaker, _text: ChapterDialogue(
                "early", "chapter", 1, speaker, full_text, None
            ),
        )
        partial = full_text[:99]

        tracker.observe("Rhiannon", partial)
        chunks = tracker.observe("Rhiannon", partial)

        self.assertEqual(chunks, [SpeechChunk(1, "Rhiannon", full_text)])
        self.clock.advance(0.8)
        self.assertEqual(tracker.observe("Rhiannon", partial), [])
        self.assertTrue(tracker.is_idle_complete())
        self.assertEqual(tracker.observe("Rhiannon", full_text), [])

    def test_symbol_only_dialogue_completes_without_speech(self):
        for symbols in ("...", "?", "?!", "—", "_", "「」", "“”", "،؛؟", "♪"):
            with self.subTest(symbols=symbols):
                tracker = self.create_tracker(
                    idle_flush_seconds=0.7, complete_dialogue_only=True
                )
                tracker.observe("Rhiannon", symbols)
                tracker.observe("Rhiannon", symbols)
                self.clock.advance(0.8)
                self.assertEqual(tracker.observe("Rhiannon", symbols), [])
                self.assertTrue(tracker.is_idle_complete())
                self.assertEqual(tracker.committed_text, symbols)

    def test_unreadable_observations_do_not_become_completed_silence_after_waiting(
        self,
    ):
        for text in ("", "\ufffd", "\ufffc", "\u0301"):
            with self.subTest(text=text):
                tracker = self.create_tracker(
                    idle_flush_seconds=0.7, complete_dialogue_only=True
                )
                for _ in range(3):
                    self.assertEqual(tracker.observe("Rhiannon", text), [])
                    self.clock.advance(60)
                self.assertFalse(tracker.is_idle_complete())
                self.assertEqual(tracker.committed_text, "")

    def test_unreadable_symbol_suffix_revokes_completed_silence(self):
        tracker = self.create_tracker(
            idle_flush_seconds=0.7, complete_dialogue_only=True
        )
        tracker.observe("Rhiannon", "?")
        tracker.observe("Rhiannon", "?")
        self.clock.advance(1)
        tracker.observe("Rhiannon", "?")
        self.assertTrue(tracker.is_idle_complete())
        for _ in range(3):
            self.assertEqual(tracker.observe("Rhiannon", "? \ufffd"), [])
            self.clock.advance(60)
        self.assertFalse(tracker.is_idle_complete())
        self.assertEqual(tracker.committed_text, "?")

    def test_distinct_symbols_and_speakers_are_new_dialogue_occurrences(self):
        tracker = self.create_tracker(
            idle_flush_seconds=0.7, complete_dialogue_only=True
        )
        generations = []
        for speaker, symbols in (("Ada", "?"), ("Ada", "!"), ("Bea", "!")):
            for _ in range(3):
                self.assertEqual(tracker.observe(speaker, symbols), [])
                self.clock.advance(1)
            self.assertTrue(tracker.is_idle_complete())
            self.assertEqual(
                (tracker.character, tracker.committed_text), (speaker, symbols)
            )
            generations.append(tracker.generation)
        self.assertEqual(len(set(generations)), 3)

    def test_exact_route_mode_does_not_emit_unresolved_prefix(self):
        resolver = Mock(return_value=None)
        tracker = self.create_tracker(
            idle_flush_seconds=0.7,
            complete_dialogue_only=True,
            early_dialogue_resolver=resolver,
        )

        tracker.observe("Kamuta", "An ambiguous generated line")

        self.assertEqual(
            tracker.observe("Kamuta", "An ambiguous generated line grows"),
            [],
        )

    def test_exact_route_mode_does_not_idle_flush_known_incomplete_prefix(self):
        incomplete_probe = Mock(return_value=True)
        tracker = self.create_tracker(
            idle_flush_seconds=0.7,
            complete_dialogue_only=True,
            incomplete_dialogue_probe=incomplete_probe,
        )
        partial = "A single room will be four coins"

        tracker.observe("Hotelier", partial)
        tracker.observe("Hotelier", partial)
        self.clock.advance(0.8)

        self.assertEqual(tracker.observe("Hotelier", partial), [])
        self.assertEqual(tracker.committed_position, 0)
        incomplete_probe.assert_called_with("Hotelier", partial)

    def test_short_clause_waits_but_long_clause_is_emitted(self):
        tracker = self.create_tracker(
            min_chunk_characters=10,
            complete_sentences_only=False,
        )

        tracker.observe("Alice", "Wait,")
        self.assertEqual(tracker.observe("Alice", "Wait,"), [])
        tracker.observe("Alice", "Wait, this is long enough,")

        self.assertEqual(
            tracker.observe("Alice", "Wait, this is long enough, next"),
            [SpeechChunk(1, "Alice", "Wait, this is long enough,")],
        )

    def test_live_quality_mode_waits_instead_of_speaking_clause_fragments(self):
        tracker = self.create_tracker(
            min_chunk_characters=10,
            idle_flush_seconds=0.7,
        )

        tracker.observe("Alice", "Wait, this is long enough,")
        self.assertEqual(
            tracker.observe("Alice", "Wait, this is long enough,"),
            [],
        )
        self.clock.advance(0.8)

        self.assertEqual(
            tracker.observe("Alice", "Wait, this is long enough,"),
            [SpeechChunk(1, "Alice", "Wait, this is long enough,")],
        )

    def test_new_speaker_starts_new_generation(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "Hello.")
        tracker.observe("Alice", "Hello.")
        first_generation = tracker.generation
        self.assertEqual(tracker.observe("Bob", "Goodbye."), [])

        self.assertEqual(tracker.generation, first_generation)
        self.assertEqual(
            tracker.observe("Bob", "Goodbye."),
            [SpeechChunk(first_generation + 1, "Bob", "Goodbye.")],
        )

        self.assertGreater(tracker.generation, first_generation)

    def test_unrelated_text_from_same_speaker_starts_new_generation(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "The first dialogue is complete.")
        tracker.observe("Alice", "The first dialogue is complete.")
        first_generation = tracker.generation
        tracker.expect_new_dialog()
        tracker.observe("Alice", "Something entirely different appears.")

        self.assertEqual(tracker.generation, first_generation)
        tracker.observe("Alice", "Something entirely different appears.")

        self.assertGreater(tracker.generation, first_generation)

    def test_committed_text_is_never_sliced_from_a_conflicting_ocr_string(self):
        tracker = self.create_tracker()

        tracker.observe("Ada", "Yes, okay.")
        self.assertEqual(
            tracker.observe("Ada", "Yes, okay."),
            [SpeechChunk(1, "Ada", "Yes, okay.")],
        )

        self.assertEqual(tracker.observe("Ada", "Yes, please."), [])
        self.assertEqual(tracker.observe("Ada", "Yes, please."), [])
        self.assertEqual(tracker.flush(), [])
        self.assertEqual(tracker.generation, 1)
        self.assertFalse(tracker.is_idle_complete())

    def test_committed_text_correction_does_not_reopen_the_dialogue(self):
        tracker = self.create_tracker()
        tracker.observe("Ada", "Hello worldd.")
        tracker.observe("Ada", "Hello worldd.")

        self.assertEqual(tracker.observe("Ada", "Hello world."), [])
        self.assertEqual(tracker.observe("Ada", "Hello world."), [])
        self.assertEqual(tracker.flush(), [])
        self.assertEqual(tracker.generation, 1)

    def test_expected_transition_accepts_similar_same_speaker_dialogue(self):
        tracker = self.create_tracker()
        tracker.observe("Ada", "Yes, okay.")
        tracker.observe("Ada", "Yes, okay.")

        tracker.expect_new_dialog()
        self.assertEqual(tracker.observe("Ada", "Yes, please."), [])
        self.assertEqual(
            tracker.observe("Ada", "Yes, please."),
            [SpeechChunk(2, "Ada", "Yes, please.")],
        )

    def test_shorter_reply_from_new_speaker_is_not_treated_as_ocr_noise(self):
        tracker = self.create_tracker()
        tracker.observe("Ada", "Please come inside.")
        tracker.observe("Ada", "Please come inside.")

        self.assertEqual(tracker.observe("Bea", "Come inside."), [])
        self.assertEqual(
            tracker.observe("Bea", "Come inside."),
            [SpeechChunk(2, "Bea", "Come inside.")],
        )

    def test_empty_ocr_preserves_spoken_text_but_revokes_confirmation(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "Hello.")
        self.assertTrue(tracker.observe("Alice", "Hello."))
        first_generation = tracker.generation
        self.assertEqual(tracker.observe("Narrator", ""), [])

        self.assertEqual(tracker.generation, first_generation)
        self.assertEqual(tracker.committed_text, "Hello.")
        self.assertFalse(tracker.is_idle_complete())
        self.assertEqual(tracker.flush(), [])
        self.assertEqual(tracker.observe("Alice", "Hello."), [])
        self.assertFalse(tracker.is_idle_complete())
        self.assertEqual(tracker.observe("Alice", "Hello."), [])
        self.clock.advance(0.8)
        self.assertTrue(tracker.is_idle_complete())
        self.assertEqual(tracker.generation, first_generation)

    def test_returning_short_raw_text_with_missing_name_is_not_read_again(self):
        tracker = self.create_tracker(complete_dialogue_only=True)
        tracker.observe("Isolde", "I ...")
        tracker.observe("Isolde", "I ...")
        self.clock.advance(0.8)
        self.assertTrue(tracker.observe("Isolde", "I ..."))
        generation = tracker.generation
        tracker.observe("Narrator", "")
        for _ in range(tracker.stability_frames + 2):
            self.assertEqual(tracker.observe("Narrator", "I ..."), [])
        self.clock.advance(0.8)
        self.assertTrue(tracker.is_idle_complete())
        self.assertEqual(tracker.generation, generation)

    def test_empty_ocr_does_not_hide_another_named_speakers_short_reply(self):
        tracker = self.create_tracker()
        tracker.observe("Ada", "Yes.")
        tracker.observe("Ada", "Yes.")
        tracker.observe("Narrator", "")
        self.assertEqual(tracker.observe("Bea", "Yes."), [])
        self.assertEqual(
            [(chunk.character, chunk.text) for chunk in tracker.observe("Bea", "Yes.")],
            [("Bea", "Yes.")],
        )

    def test_empty_ocr_does_not_flush_an_unconfirmed_tail(self):
        tracker = self.create_tracker()
        text = "Hello. Still typing"
        tracker.observe("Ada", text)
        self.assertEqual(
            [chunk.text for chunk in tracker.observe("Ada", text)], ["Hello."]
        )
        tracker.observe("Narrator", "")
        self.assertEqual(tracker.flush(), [])
        self.assertEqual(tracker.observe("Ada", text), [])
        self.assertEqual(tracker.observe("Ada", text), [])
        self.clock.advance(0.8)
        self.assertEqual(
            [chunk.text for chunk in tracker.observe("Ada", text)], ["Still typing"]
        )

    def test_empty_ocr_resets_pending_stability_without_banning_later_repeats(self):
        tracker = self.create_tracker()
        tracker.observe("Ada", "Hello.")
        tracker.observe("Ada", "Hello.")
        self.assertEqual(tracker.observe("Ada", "Goodbye."), [])
        tracker.observe("Narrator", "")
        self.assertEqual(tracker.observe("Ada", "Goodbye."), [])
        self.assertEqual(
            [chunk.text for chunk in tracker.observe("Ada", "Goodbye.")], ["Goodbye."]
        )
        self.assertEqual(tracker.observe("Ada", "Hello."), [])
        self.assertEqual(
            [chunk.text for chunk in tracker.observe("Ada", "Hello.")], ["Hello."]
        )

    def test_canonical_and_silent_confirmation_recover_after_empty_ocr(self):
        tracker = self.create_tracker()
        tracker.observe_canonical("Ada", "Hello.", "line")
        tracker.observe("Narrator", "")
        self.assertFalse(tracker.is_idle_complete())
        self.assertEqual(tracker.observe_canonical("Ada", "Hello.", "line"), [])
        self.assertTrue(tracker.is_idle_complete())
        tracker.observe_silent("silent")
        tracker.observe("Narrator", "")
        self.assertFalse(tracker.is_idle_complete())
        self.assertFalse(tracker.observe_silent("silent"))
        self.assertTrue(tracker.is_idle_complete())

    def test_flush_speaks_remaining_partial_text_once(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "One sentence. Partial ending")
        self.assertEqual(
            tracker.observe("Alice", "One sentence. Partial ending"),
            [SpeechChunk(1, "Alice", "One sentence.")],
        )
        self.assertEqual(
            tracker.flush(),
            [SpeechChunk(1, "Alice", "Partial ending")],
        )
        self.assertEqual(tracker.flush(), [])

    def test_visible_sentences_are_prepared_as_separate_chunks(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "First sentence. Second sentence.")

        self.assertEqual(
            tracker.observe("Alice", "First sentence. Second sentence."),
            [
                SpeechChunk(1, "Alice", "First sentence."),
                SpeechChunk(1, "Alice", "Second sentence."),
            ],
        )

        tracker.observe(
            "Alice",
            "First sentence. Second sentence. Third sentence.",
        )
        chunks = tracker.observe(
            "Alice",
            "First sentence. Second sentence. Third sentence.",
        )
        self.assertEqual([chunk.ordinal for chunk in chunks], [3])
        self.assertIsNotNone(chunks[0].chunk_id)

    def test_noise_only_text_is_committed_without_being_spoken(self):
        tracker = self.create_tracker()

        tracker.observe("Alice", "...")
        tracker.observe("Alice", "...")

        self.assertEqual(tracker.flush(), [])
        self.assertEqual(tracker.committed_position, 3)

    def test_idle_complete_requires_all_visible_text_to_be_committed(self):
        tracker = self.create_tracker(idle_flush_seconds=0.7)
        tracker.observe("Alice", "First sentence. Second")
        tracker.observe("Alice", "First sentence. Second")
        self.assertFalse(tracker.is_idle_complete())

        self.clock.advance(0.8)
        tracker.observe("Alice", "First sentence. Second")

        self.assertTrue(tracker.is_idle_complete())

    def test_changing_ocr_suffix_does_not_block_completed_dialog(self):
        tracker = self.create_tracker(idle_flush_seconds=0.7)

        tracker.observe("Rhiannon", "Alright, that makes five. ae")
        self.assertEqual(
            tracker.observe("Rhiannon", "Alright, that makes five. vee nee"),
            [SpeechChunk(1, "Rhiannon", "Alright, that makes five.")],
        )
        self.clock.advance(0.4)
        tracker.observe("Rhiannon", "Alright, that makes five. oo")
        self.clock.advance(0.4)
        tracker.observe("Rhiannon", "Alright, that makes five. ee")

        self.assertTrue(tracker.is_idle_complete())

    def test_short_ellipsis_line_becomes_ready_for_auto_advance(self):
        tracker = self.create_tracker(idle_flush_seconds=0.4)

        tracker.observe("Adar Llwch Gwin Fledgling", "Coo...")
        self.assertEqual(
            tracker.observe("Adar Llwch Gwin Fledgling", "Coo..."),
            [SpeechChunk(1, "Adar Llwch Gwin Fledgling", "Coo...")],
        )
        self.clock.advance(0.5)
        tracker.observe("Adar Llwch Gwin Fledgling", "Coo...")

        self.assertTrue(tracker.is_idle_complete())

    def test_short_line_is_not_repeated_by_speaker_and_background_ocr_noise(self):
        tracker = self.create_tracker(idle_flush_seconds=0.4)

        tracker.observe("Rhiannon", "I, erhm ... oe in")
        self.assertEqual(
            tracker.observe("Rhiannon", "I, erhm ..."),
            [SpeechChunk(1, "Rhiannon", "I, erhm ...")],
        )
        generation = tracker.generation

        noisy_observations = [
            ("Narrator", "Rhiannon or Coe - I, erhm ..."),
            ("Rhiannon", "I, erhm ..."),
            ("Narrator", "Rhiannon wy ie A I, ethm wd fea ey"),
            ("Rhiannon", "I, erhm ..."),
            ("Narrator", 'Rhiannon i " % a A'),
            ("Rhiannon", "I, erhm ..."),
        ]
        for character, text in noisy_observations:
            self.assertEqual(tracker.observe(character, text), [])

        self.assertEqual(tracker.generation, generation)
        self.clock.advance(0.5)
        self.assertEqual(tracker.observe("Rhiannon", "I, erhm ..."), [])
        self.assertTrue(tracker.is_idle_complete())

    def test_repeated_wrong_speaker_does_not_reopen_committed_dialog(self):
        tracker = self.create_tracker()
        tracker.observe("Rhiannon", "I, erhm ...")
        tracker.observe("Rhiannon", "I, erhm ...")
        generation = tracker.generation

        tracker.observe("Narrator", "Rhiannon - I, erhm ...")
        tracker.observe("Narrator", "Rhiannon - I, erhm ...")

        self.assertEqual(tracker.generation, generation)
        self.assertEqual(tracker.character, "Rhiannon")


class AdaptiveCapturePolicyTest(unittest.TestCase):
    def test_capture_accelerates_while_text_changes_and_slows_when_stable(self):
        policy = AdaptiveCapturePolicy(
            base_interval=0.2,
            fast_interval=0.08,
            idle_interval=0.7,
            unchanged_frames=2,
        )

        self.assertEqual(policy.observe("Alice", "H"), 0.08)
        self.assertEqual(policy.observe("Alice", "Hello"), 0.08)
        self.assertEqual(policy.observe("Alice", "Hello"), 0.2)
        self.assertEqual(policy.observe("Alice", "Hello"), 0.7)

    def test_unfocused_game_uses_slowest_interval(self):
        policy = AdaptiveCapturePolicy(
            base_interval=0.2,
            unfocused_interval=1.8,
        )

        self.assertEqual(policy.observe(None, None, focused=False), 1.8)
        self.assertEqual(policy.observe("Alice", "Welcome", focused=True), 0.1)

    def test_default_unfocused_probe_is_bounded_for_fast_focus_return(self):
        policy = AdaptiveCapturePolicy(base_interval=0.2)

        self.assertEqual(policy.observe(None, None, focused=False), 0.5)


class LiveDialogReaderTest(unittest.TestCase):
    def create_reader(self, **overrides):
        options = {
            "capture_executor": Mock(),
            "ocr_executor": Mock(),
            "speech_executor": ImmediateExecutor(),
            "playback_executor": ImmediateExecutor(),
            "capture_frame": Mock(),
            "recognize_frame": Mock(return_value=("Alice", "Hello.")),
            "prepare_chunk": lambda chunk: chunk,
            "play_prepared": Mock(),
            "report_error": Mock(),
            "interval_seconds": 0.001,
        }
        options.update(overrides)
        return LiveDialogReader(**options)

    def test_worker_health_distinguishes_future_states_and_consumed_frame(self):
        reader = self.create_reader()
        self.assertEqual(reader.pipeline.ocr.snapshot()["worker_state"], "not-started")
        reader.frames.processed_version = 7
        reader.frames.latest = FrameSnapshot(version=12)
        with patch("vntts.reading.pipeline.ocr.monotonic", return_value=10.0):
            reader.pipeline.ocr.progress("recognizing")
        for expected in ("queued", "running", "finished", "failed", "cancelled"):
            with self.subTest(state=expected):
                future = Future()
                if expected == "running":
                    future.set_running_or_notify_cancel()
                elif expected == "finished":
                    future.set_result(None)
                elif expected == "failed":
                    future.set_exception(ValueError("PRIVATE callback input"))
                elif expected == "cancelled":
                    future.cancel()
                reader.workers.ocr_future = future
                with patch("vntts.reading.pipeline.ocr.monotonic", return_value=11.0):
                    health = reader.pipeline.ocr.snapshot()
                self.assertEqual(health["worker_state"], expected)
                self.assertEqual(health["worker_stage"], "recognizing")
                self.assertEqual(health["worker_progress_age_ms"], 1000)
                self.assertEqual(health["worker_frame_version"], 7)
                self.assertEqual(health["latest_frame_version"], 12)
                self.assertEqual(
                    health["worker_error_type"],
                    "ValueError" if expected == "failed" else None,
                )
                self.assertNotIn("PRIVATE", repr(health))

    def test_paused_start_blocks_speech_before_workers_are_submitted(self):
        reader = self.create_reader()

        def submit(*_args):
            self.assertTrue(reader.paused)
            self.assertTrue(reader.playback_pause.is_paused())
            return Future()

        reader.workers.ocr_executor.submit.side_effect = submit
        reader.workers.capture_executor.submit.side_effect = submit
        self.assertTrue(reader.start(paused=True))
        self.assertFalse(reader.toggle_pause())
        self.assertFalse(reader.playback_pause.is_paused())

    def test_restart_resets_health_before_queued_workers_can_begin(self):
        reader = self.create_reader(
            capture_executor=QueuedExecutor(), ocr_executor=QueuedExecutor()
        )
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_result(None)
        reader.workers.ocr_future = Future()
        reader.workers.ocr_future.set_result(None)
        reader.pipeline.ocr.progress("finished")
        reader.frames.latest = FrameSnapshot(version=42)
        reader.frames.processed_version = 42
        previous_run = reader.run_id

        with patch("vntts.reading.pipeline.ocr.monotonic", return_value=20.0):
            self.assertTrue(reader.start())
            health = reader.pipeline.ocr.snapshot()

        self.assertNotEqual(reader.run_id, previous_run)
        self.assertEqual(health["worker_state"], "queued")
        self.assertEqual(health["worker_stage"], "queued")
        self.assertEqual(health["worker_progress_age_ms"], 0)
        self.assertEqual(health["worker_frame_version"], 0)
        self.assertEqual(health["latest_frame_version"], 0)
        self.assertTrue(reader.stop())

    def test_blocked_ocr_keeps_health_and_stop_available_without_more_captures(self):
        blocked = Event()
        release = Event()

        def purpose():
            blocked.set()
            if not release.wait(timeout=2):
                raise AssertionError("OCR callback was not released")
            return "legacy"

        with (
            ThreadPoolExecutor(max_workers=1) as capture,
            ThreadPoolExecutor(max_workers=1) as ocr,
        ):
            capture_executor = Mock(wraps=capture)
            ocr_executor = Mock(wraps=ocr)
            reader = self.create_reader(
                capture_executor=capture_executor,
                ocr_executor=ocr_executor,
                ocr_purpose=purpose,
            )
            try:
                self.assertTrue(reader.start())
                self.assertTrue(blocked.wait(timeout=1))
                self.assertEqual(reader.capture_frame.call_count, 1)
                health = reader.pipeline.ocr.snapshot()
                self.assertEqual(health["worker_state"], "running")
                self.assertEqual(health["worker_stage"], "reading-purpose")
                self.assertGreater(
                    health["latest_frame_version"], health["worker_frame_version"]
                )
                self.assertTrue(reader.stop())
                with self.assertRaises(FutureTimeoutError):
                    reader.wait(timeout_seconds=0.01)
                with patch.object(
                    reader.workers,
                    "wait_until_idle",
                    side_effect=FutureTimeoutError("still draining"),
                ):
                    self.assertFalse(reader.start())
                self.assertEqual(ocr_executor.submit.call_count, 1)
                self.assertEqual(capture_executor.submit.call_count, 1)
            finally:
                reader.stop()
                release.set()
                reader.wait(timeout_seconds=1)
            reader.play_prepared.assert_not_called()

    def test_ocr_initialization_failure_stops_capture_and_reports_original_error(self):
        failure = RuntimeError("OCR tracker initialization failed")
        errors = []
        with (
            ThreadPoolExecutor(max_workers=1) as capture,
            ThreadPoolExecutor(max_workers=1) as ocr,
        ):
            reader = self.create_reader(
                capture_executor=capture,
                ocr_executor=ocr,
                tracker_factory=Mock(side_effect=failure),
                report_error=errors.append,
            )
            reader.start()
            try:
                reader.wait(timeout_seconds=1)
                self.assertTrue(reader.stop_event.is_set())
                capture_job = reader.workers.capture_future
                self.assertTrue(capture_job is None or capture_job.done())
                self.assertFalse(reader.is_running)
                self.assertIs(reader.workers.ocr_future.exception(), failure)
                self.assertEqual(errors, [failure])
                reader.tracker_factory = IncrementalDialogTracker
                self.assertTrue(reader.start())
                self.assertTrue(reader.stop())
                reader.wait(timeout_seconds=1)
            finally:
                reader.stop()

    def test_capture_initialization_failure_wakes_ocr_without_replacing_primary_error(
        self,
    ):
        failure = RuntimeError("capture policy initialization failed")
        reader = self.create_reader(
            adaptive_policy_factory=Mock(side_effect=failure),
            report_error=Mock(side_effect=ValueError("error reporting failed")),
        )
        with self.assertRaisesRegex(
            RuntimeError, "capture policy initialization failed"
        ) as raised:
            reader.workers._run(reader._run_capture, reader.stop_event)
        self.assertIs(raised.exception, failure)
        self.assertTrue(reader.stop_event.is_set())
        self.assertTrue(
            any("error reporting failed" in note for note in failure.__notes__)
        )

    def test_worker_timeout_failure_is_not_a_quiescence_timeout(self):
        reader = self.create_reader()
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_exception(
            TimeoutError("OCR initialization timed out")
        )
        reader.workers.ocr_future = Future()
        reader.workers.ocr_future.set_result(None)

        reader.wait(timeout_seconds=1)

        self.assertTrue(reader.workers.capture_future.done())
        self.assertTrue(reader.workers.ocr_future.done())

    def test_concurrent_restart_claims_the_worker_pair_only_once(self):
        reader = self.create_reader()
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_exception(
            RuntimeError("previous capture failed")
        )
        reader.workers.ocr_future = Future()
        reader.workers.ocr_future.set_result(None)
        reader.workers.capture_executor.submit.side_effect = lambda *_: Future()
        reader.workers.ocr_executor.submit.side_effect = lambda *_: Future()
        draining = Event()
        drained = Event()

        def wait_for_previous(_deadline):
            draining.set()
            self.assertTrue(drained.wait(timeout=1))

        with (
            patch.object(
                reader.speech, "wait_until_idle", side_effect=wait_for_previous
            ),
            patch.object(reader, "clear_queue", wraps=reader.clear_queue) as clear,
            ThreadPoolExecutor(max_workers=2) as callers,
        ):
            first = callers.submit(reader.start)
            try:
                self.assertTrue(draining.wait(timeout=1))
                second = callers.submit(reader.start)
                self.assertFalse(second.result(timeout=1))
                clear.assert_called_once()
            finally:
                drained.set()
            self.assertTrue(first.result(timeout=2))
        self.assertEqual(reader.workers.capture_executor.submit.call_count, 1)
        self.assertEqual(reader.workers.ocr_executor.submit.call_count, 1)
        reader.stop()

    def test_stop_in_observation_callback_rejects_tracked_speech_but_allows_read_once(
        self,
    ):
        speech = QueuedExecutor()
        tracker = Mock(generation=1, character=None, latest_text="")
        tracker.observe_canonical.return_value = [SpeechChunk(1, "Alice", "Hello.")]
        reader = self.create_reader(
            speech_executor=speech,
            tracker_factory=lambda **_: tracker,
            line_id_resolver=lambda *_: "line-1",
        )
        reader.workers.capture_future = Future()
        reader.frames.latest = FrameSnapshot(
            object(), fingerprint="frame", visible=True, version=1
        )

        def stop_after_observation(*_):
            self.assertTrue(reader.stop())
            return CanonicalDialogRoute("Alice", "Hello.")

        reader.dialog_observed = stop_after_observation
        reader._run_ocr(reader.stop_event)

        tracker.observe_canonical.assert_called_once()
        self.assertEqual(speech.jobs, [])
        self.assertEqual(reader.active_generation, 0)
        self.assertTrue(reader.enqueue("Alice", "Explicit read."))
        self.assertEqual(len(speech.jobs), 1)

    def test_canonical_visual_route_uses_its_frame_and_does_not_fabricate_ocr(self):
        from types import SimpleNamespace

        events = []
        reader = self.create_reader(
            pipeline_event_handler=lambda stage, g, t, **d: events.append(
                (stage, g, t, d)
            )
        )
        first = SimpleNamespace(provenance=SimpleNamespace(capture_id="capture-a"))
        second = SimpleNamespace(provenance=SimpleNamespace(capture_id="capture-b"))
        reader._record_route_observation(
            FrameSnapshot(first, captured_at=10, version=1), "ocr"
        )
        snapshot = FrameSnapshot(second, captured_at=20, version=2)
        reader._record_route_observation(snapshot, "canonical")
        reader._set_generation(2)
        reader.speech.schedule([SpeechChunk(2, "Narrator", "canonical")])
        capture = next(e for e in events if e[0] == "capture")
        self.assertEqual((capture[2], capture[3]["capture_id"]), (20, "capture-b"))
        self.assertFalse(any(e[0] == "ocr" for e in events))
        generation = next(e for e in events if e[0] == "generation-start")
        self.assertEqual(generation[3]["capture_id"], "capture-b")
        self.assertIs(reader.frames.observed, snapshot)

    def test_pcm_after_replacement_keeps_old_attempt_and_estimates_do_not_change_measured_clock(
        self,
    ):
        events = []
        reader = self.create_reader(
            pipeline_event_handler=lambda *a, **k: events.append((a, k))
        )
        old = SpeechChunk(1, "Alice", "Old line", run_id=reader.run_id)
        reader.active_generation = 2
        reader.pipeline.first_pcm(20)
        reader.pipeline.first_pcm(10, chunk=old)
        self.assertEqual(events[-1][0][1], 1)
        self.assertEqual(events[-1][1]["playback_id"], old.playback_id)
        self.assertEqual(reader.pipeline.snapshot().last_first_pcm_at, 20)
        reader.pipeline.first_pcm(30, provenance="estimated")
        self.assertEqual(events[-1][0][0], "audio-onset-estimate")
        self.assertEqual(reader.pipeline.snapshot().last_first_pcm_at, 20)

    def test_late_pcm_cannot_borrow_a_restarted_run_with_the_same_generation(self):
        events = []
        reader = self.create_reader(
            pipeline_event_handler=lambda stage, generation, timestamp, **details: (
                events.append((stage, details))
            )
        )
        reader.active_generation = 1
        old = SpeechChunk(1, "Ada", "Old line.", run_id="previous-run")
        reader.pipeline.canonical_full_text(timestamp=20)
        reader.pipeline.first_pcm(21)
        reader.pipeline.first_pcm(19, chunk=old)

        self.assertEqual(reader.pipeline.snapshot().last_first_pcm_at, 21)
        stage, details = events[-1]
        self.assertEqual(stage, "first-pcm")
        self.assertEqual(details["run_id"], old.run_id)
        self.assertNotIn("run_started_at", details)
        self.assertNotIn("from_canonical_full_text_ms", details)

    def test_restarted_reader_uses_fresh_run_and_replays_have_distinct_attempts(self):
        capture, ocr = QueuedExecutor(), QueuedExecutor()
        events = []
        reader = self.create_reader(
            capture_executor=capture,
            ocr_executor=ocr,
            pipeline_event_handler=lambda stage, generation, timestamp, **details: (
                events.append((stage, generation, details))
            ),
        )
        self.assertTrue(reader.start())
        first = reader.run_id
        reader.enqueue("Alice", "Same line.")
        reader.repeat_last()
        reader.stop()
        capture.run_next()
        ocr.run_next()
        self.assertTrue(reader.start())
        second = reader.run_id
        reader.enqueue("Alice", "Same line.")
        self.assertNotEqual(first, second)
        stable_runs = [d["run_id"] for stage, _, d in events if stage == "stable-text"]
        self.assertEqual(stable_runs, [first, second])
        starts = [e[2] for e in events if e[0] == "generation-start"]
        self.assertEqual({e["run_id"] for e in starts}, {first, second})
        self.assertEqual(len({e["playback_id"] for e in starts}), 3)
        reader.stop()
        capture.run_next()
        ocr.run_next()

    def test_visual_transition_waits_for_typing_instead_of_failed_key(self):
        states = []
        reader = self.create_reader(
            auto_advance_state_changed=lambda *args: states.append(args)
        )
        reader.active_generation = 1
        reader.advance.pending = PendingAdvance(1)
        reader.advance.observe_text("Narrator", "New")
        reader.advance.observe_text("Narrator", "New line")
        scheduler = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            reader.advance._confirmation_expired(1, 1, True)
        self.assertEqual(states[-1], ("typing", 1, 1))
        self.assertIsNone(reader.advance.failed_generation)
        self.assertEqual(reader.advance.pending_generation, 1)
        (timer,) = scheduler.pending("_confirmation_expired")
        self.assertEqual(timer.args[:3], (1, 1, True))
        self.assertEqual(timer.interval, reader.advance.confirmation_timeout_seconds)

    def test_failed_capture_submission_quiesces_ocr_and_allows_restart(self):
        with ThreadPoolExecutor(max_workers=1) as ocr_executor:
            capture_executor = Mock()
            capture_executor.submit.side_effect = RuntimeError("capture unavailable")
            reader = self.create_reader(
                ocr_executor=ocr_executor, capture_executor=capture_executor
            )
            try:
                with self.assertRaisesRegex(RuntimeError, "capture unavailable"):
                    reader.start()
                self.assertTrue(reader.stop_event.is_set())
                reader.wait(timeout_seconds=1)
                self.assertTrue(reader.workers.ocr_future.done())
                completed_capture = Future()
                completed_capture.set_result(None)
                capture_executor.submit.side_effect = None
                capture_executor.submit.return_value = completed_capture
                self.assertTrue(reader.start())
                self.assertTrue(reader.stop())
                reader.wait(timeout_seconds=1)
            finally:
                reader.stop_event.set()
                with reader.pause_condition:
                    reader.pause_condition.notify_all()

    def test_stop_quiesces_ocr_after_capture_has_finished(self):
        with ThreadPoolExecutor(max_workers=1) as ocr_executor:
            reader = self.create_reader()
            reader.workers.capture_future = Future()
            reader.workers.capture_future.set_result(None)
            reader.workers.ocr_future = ocr_executor.submit(
                reader._run_ocr, reader.stop_event
            )
            try:
                self.assertTrue(reader.stop())
                reader.wait(timeout_seconds=1)
                self.assertTrue(reader.workers.ocr_future.done())
            finally:
                reader.stop_event.set()
                with reader.pause_condition:
                    reader.pause_condition.notify_all()

    def test_stop_discards_ocr_cancellation_but_retains_recognition_failures(self):
        for stop_method in ("stop", "emergency_stop"):
            for error_type in (OCRPreviewCancelled, OCRError):
                with self.subTest(stop=stop_method, error=error_type.__name__):
                    recognition_started = Event()
                    failure = error_type("recognition interrupted")
                    errors = []
                    tracker = Mock()
                    reader = self.create_reader(
                        tracker_factory=Mock(return_value=tracker),
                        report_error=errors.append,
                    )

                    def recognize(_frame):
                        recognition_started.set()
                        self.assertTrue(reader.stop_event.wait(timeout=1))
                        raise failure

                    reader.recognize_frame = recognize
                    reader.frames.latest = FrameSnapshot(
                        "frame", fingerprint="text", visible=True, version=1
                    )
                    reader.workers.capture_future = Future()
                    reader.workers.capture_future.set_result(None)
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        reader.workers.ocr_future = executor.submit(
                            reader.workers._run,
                            reader._run_ocr,
                            reader.stop_event,
                        )
                        try:
                            self.assertTrue(recognition_started.wait(timeout=1))
                            getattr(reader, stop_method)()
                            reader.wait(timeout_seconds=1)
                        finally:
                            reader.stop()

                    self.assertEqual(
                        errors, [] if error_type is OCRPreviewCancelled else [failure]
                    )
                    self.assertIsNone(reader.workers.ocr_future.exception())
                    self.assertEqual(
                        reader.pipeline.ocr.snapshot()["worker_stage"], "finished"
                    )
                    self.assertEqual(reader.pipeline.snapshot().recognized_frames, 0)
                    tracker.observe.assert_not_called()
                    tracker.flush.assert_not_called()

    def test_cancelled_ocr_frame_does_not_block_the_next_frame(self):
        tracker = Mock(generation=0, character=None, latest_text="")
        errors = []
        reader = self.create_reader(
            tracker_factory=Mock(return_value=tracker), report_error=errors.append
        )

        def recognize(frame):
            if frame == "cancelled frame":
                with reader.pause_condition:
                    reader.frames.publish_locked(
                        "next frame",
                        fingerprint="next text",
                        captured_at=None,
                        visible=True,
                        complete=False,
                    )
                raise OCRPreviewCancelled("recognition interrupted")
            return "Alice", "Next line."

        def observe(_character, _text):
            reader.stop_event.set()
            return []

        reader.recognize_frame = Mock(side_effect=recognize)
        tracker.observe.side_effect = observe
        reader.frames.latest = FrameSnapshot(
            "cancelled frame", fingerprint="cancelled text", visible=True, version=1
        )

        reader._run_ocr(reader.stop_event)

        self.assertEqual(
            reader.recognize_frame.call_args_list,
            [call("cancelled frame"), call("next frame")],
        )
        self.assertEqual(errors, [])
        tracker.observe.assert_called_once_with("Alice", "Next line.")
        self.assertEqual(reader.pipeline.snapshot().recognized_frames, 1)

    def test_runtime_control_snapshot_reports_actual_playback_capabilities(self):
        reader = self.create_reader()
        chunk = SpeechChunk(3, "Alice", "Hello.")
        pending = Future()
        reader.active_generation = 3
        reader.current_chunk = chunk
        reader.record_playback_start(chunk)
        reader.speech.futures[pending] = chunk
        reader.playback_pause.set_paused(True)
        reader.set_playback_audio(chunk, "Live TTS (pocket-tts)", "Alba")
        reader.set_playback_audio(
            SpeechChunk(3, "Alice", "Next."), "Next route", "Other voice"
        )

        self.assertEqual(
            reader.runtime_control_snapshot(),
            {
                "paused": True,
                "speaking": True,
                "game_audio": False,
                "speaking_character": "Alice",
                "speaking_text": "Hello.",
                "audio_source": "Live TTS (pocket-tts)",
                "playback_voice": "Alba",
                "anecdote_active": False,
                "document_title": "",
                "reading_notice": "",
                "queued": True,
                "output_interrupted": False,
            },
        )

        reader.suppressed_generation = 3
        self.assertEqual(reader.runtime_control_snapshot()["audio_source"], "")

    def test_snapshot_keeps_short_completed_line_between_ui_refreshes(self):
        from vntts.audio.observer import playback_started_context

        def play(*_args):
            playback_started_context.get()()
            return True

        reader = self.create_reader(play_prepared=play)
        reader.active_generation = 1
        reader.speech.workers.play(SpeechChunk(1, "Ada", "Oh!"), "prepared")
        snapshot = reader.runtime_control_snapshot()
        self.assertFalse(snapshot["speaking"])
        self.assertEqual(
            (snapshot["speaking_character"], snapshot["speaking_text"]), ("Ada", "Oh!")
        )
        reader.clear_queue()
        self.assertEqual(reader.runtime_control_snapshot()["speaking_text"], "")

    def test_speaking_follows_pcm_onset_and_not_playback_dispatch(self):
        from vntts.audio.observer import playback_started_context

        transitions = []
        reader = self.create_reader(
            playback_state_changed=lambda: transitions.append(
                reader.runtime_control_snapshot()
            )
        )
        reader.active_generation = 1

        def play(current, _prepared):
            self.assertIs(reader.current_chunk, current)
            before = reader.runtime_control_snapshot()
            self.assertFalse(before["speaking"])
            self.assertTrue(before["queued"])
            self.assertEqual(before["speaking_text"], "")
            playback_started_context.get()()
            self.assertTrue(reader.runtime_control_snapshot()["speaking"])
            self.assertTrue(reader.toggle_pause())
            self.assertTrue(reader.runtime_control_snapshot()["paused"])
            self.assertFalse(reader.toggle_pause())
            return True

        reader.play_prepared = play
        reader.speech.schedule([SpeechChunk(1, "Ada", "Hello.")])
        reader.report_error.assert_not_called()
        self.assertEqual([state["speaking"] for state in transitions], [True, False])
        self.assertFalse(transitions[-1]["queued"])
        self.assertFalse(reader.runtime_control_snapshot()["speaking"])

    def test_cancelled_onset_cannot_publish_speaking(self):
        for action in ("skip_current", "clear_queue", "emergency_stop"):
            with self.subTest(action=action):
                changed = Mock()
                interrupt = Mock()
                reader = self.create_reader(
                    playback_state_changed=changed, interrupt_speech=interrupt
                )
                reader.active_generation = 1
                chunk = reader.speech.admit(SpeechChunk(1, "Ada", "Cancelled."))
                reader.current_chunk = chunk
                getattr(reader, action)()
                self.assertFalse(reader.record_playback_start(chunk))
                self.assertFalse(reader.runtime_control_snapshot()["speaking"])
                changed.assert_not_called()
                interrupt.assert_called_once_with()

    def test_completion_without_pcm_never_publishes_speaking(self):
        changed = Mock()
        reader = self.create_reader(
            playback_state_changed=changed,
            play_prepared=lambda *_args: True,
        )
        reader.active_generation = 1
        reader.speech.workers.play(SpeechChunk(1, "Ada", "?!"), "prepared")
        self.assertFalse(reader.runtime_control_snapshot()["speaking"])
        changed.assert_not_called()

    def test_reading_notice_expires_with_its_generation_run_and_queue(self):
        reader = self.create_reader()
        reader.active_generation = 3
        message = "Advance manually in the game."
        for expire in (
            lambda: reader._set_generation(4),
            lambda: setattr(reader, "run_id", "next-run"),
            lambda: reader.clear_queue(),
            lambda: reader.stop_event.set(),
        ):
            with self.subTest(expire=expire):
                reader = self.create_reader()
                reader.active_generation = 3
                reader.notices.set_message(3, message)
                self.assertEqual(
                    reader.runtime_control_snapshot()["reading_notice"], message
                )
                expire()
                self.assertEqual(
                    reader.runtime_control_snapshot()["reading_notice"], ""
                )
        reader.notices.set_message(2, "A stale callback")
        self.assertEqual(reader.runtime_control_snapshot()["reading_notice"], "")

    def test_late_notice_cannot_restore_cleared_generation_attention(self):
        reader = self.create_reader()
        reader.active_generation = 3
        reader.clear_queue()
        reader.notices.set_message(3, "A late auto advance failure")
        self.assertEqual(reader.runtime_control_snapshot()["reading_notice"], "")

    def test_inline_notice_releases_output_before_ready_dialogue_starts(self):
        for kind in ("message", "document"):
            with self.subTest(kind=kind):
                events = []
                reader = self.create_reader(
                    prepare_chunk=lambda chunk: chunk.text,
                    play_prepared=lambda _chunk, audio: events.append(audio),
                )

                def announce(_current):
                    events.append(reader.state_lock._is_owned())
                    reader.enqueue("Ada", "Next.")
                    events.append("notice finished")

                if kind == "message":
                    reader.notices.set_message(0, "Tap", announce=announce)
                else:
                    reader.notices.show_document(
                        ReadingDocument("one", "Letter", "Dear Ada."),
                        announce,
                        cancelled=lambda: False,
                    )

                self.assertEqual(events, [False, "notice finished", "Next."])
                reader.wait(timeout_seconds=0)

    def test_rejected_notice_submission_frees_the_serial_speech_slot(self):
        playback = Mock()
        playback.submit.side_effect = RuntimeError("Executor stopped")
        reader = self.create_reader(playback_executor=playback, max_speech_jobs=1)
        with self.assertLogs("vntts.reading.notices", level="WARNING"):
            reader.notices.set_message(0, "Tap", announce=Mock())
        reader.playback_executor = ImmediateExecutor()
        reader.enqueue("Ada", "Next.")
        reader.play_prepared.assert_called_once()
        reader.wait(timeout_seconds=0)

    def test_returning_to_the_same_hint_text_cannot_restore_its_audio(self):
        playback = QueuedExecutor()
        reader = self.create_reader(playback_executor=playback)
        observed = []

        def announce(current):
            observed.append(current())
            for message in ("Tap", "Wait", "Tap"):
                reader.notices.set_message(0, message, announce=announce)
                observed.append(current())
            pcm_admission_context.get().admit()
            observed.append("stale audio admitted")

        reader.notices.set_message(0, "Tap", announce=announce)
        playback.run_next().result()
        self.assertEqual(observed, [True, True, False, False])
        self.assertEqual(reader.runtime_control_snapshot()["reading_notice"], "Tap")
        self.assertFalse(playback.jobs)

    def test_clear_during_focus_check_prevents_notice_synthesis(self):
        playback = QueuedExecutor()

        def probe():
            reader.clear_queue()
            return True

        reader = self.create_reader(playback_executor=playback, focus_probe=probe)
        announce = Mock()
        reader.notices.set_message(0, "Tap", announce=announce)
        playback.run_next().result()
        announce.assert_not_called()
        self.assertFalse(reader.runtime_control_snapshot()["reading_notice"])

    def test_clearing_paused_document_keeps_pending_audio_in_wait(self):
        playback = QueuedExecutor()
        reader = self.create_reader(playback_executor=playback)
        document = ReadingDocument("one", "Letter", "Dear Ada.")
        read = Mock()
        reader.notices.show_document(document, read, cancelled=lambda: False)
        self.assertTrue(reader.runtime_control_snapshot()["speaking"])
        reader.toggle_pause()
        self.assertFalse(reader.runtime_control_snapshot()["speaking"])
        self.assertIs(reader.notices.open_document, document)

        self.assertTrue(reader.clear_queue())
        self.assertIsNone(reader.notices.open_document)
        reader.wait(timeout_seconds=0, include_speech=False)
        with self.assertRaises(FutureTimeoutError):
            reader.wait(timeout_seconds=0)
        playback.run_next().result()
        reader.wait(timeout_seconds=0)
        read.assert_not_called()

    def test_runtime_snapshot_does_not_expose_cancelled_or_previous_run_text(self):
        reader = self.create_reader()
        chunk = SpeechChunk(3, "Alice", "Previous line.", run_id=reader.run_id)
        reader.active_generation = 3
        reader.current_chunk = chunk
        reader.last_spoken_chunk = chunk
        reader.record_playback_start(chunk)
        self.assertEqual(reader.runtime_control_snapshot()["speaking_text"], chunk.text)
        reader.speech.cancelled.add(chunk.playback_id)
        self.assertEqual(reader.runtime_control_snapshot()["speaking_text"], "")
        self.assertEqual(reader.runtime_control_snapshot()["speaking_character"], "")
        reader.speech.cancelled.clear()
        reader.run_id = "next-run"
        self.assertEqual(reader.runtime_control_snapshot()["speaking_text"], "")
        reader.current_chunk = None
        self.assertEqual(reader.runtime_control_snapshot()["speaking_text"], "")

    def test_output_interruption_pauses_and_resume_restarts_current_line_once(self):
        reader = self.create_reader()
        reader.active_generation = 3
        chunk = SpeechChunk(3, "Alice", "Interrupted words.", line_id="line-3")
        self.assertTrue(reader.mark_output_interrupted(chunk))
        snapshot = reader.runtime_control_snapshot()
        self.assertTrue(snapshot["output_interrupted"])
        self.assertEqual(snapshot["speaking_text"], "Interrupted words.")
        self.assertEqual(snapshot["speaking_character"], "Alice")
        self.assertTrue(reader.paused)
        self.assertTrue(reader.playback_pause.is_paused())
        with patch.object(reader, "prepare_chunk") as prepare:
            self.assertFalse(reader.toggle_pause())
            (replay,) = prepare.call_args.args
            self.assertTrue(replay.explicit_replay)
            self.assertEqual((replay.line_id, replay.text), (chunk.line_id, chunk.text))
            self.assertFalse(reader.runtime_control_snapshot()["output_interrupted"])
            self.assertFalse(reader.playback_pause.is_paused())
            self.assertTrue(reader.toggle_pause())
            self.assertFalse(reader.toggle_pause())
            prepare.assert_called_once()

    def test_interrupted_resume_does_not_replay_stale_or_cancelled_speech(self):
        for invalidate in (
            lambda reader, _chunk: reader._set_generation(4),
            lambda reader, _chunk: reader.stop(),
            lambda reader, _chunk: reader.clear_queue(),
            lambda reader, chunk: reader.speech.cancelled.add(chunk.playback_id),
            lambda reader, _chunk: reader.shutdown(),
        ):
            with self.subTest(invalidate=invalidate):
                reader = self.create_reader()
                reader.workers.capture_future = Future()
                reader.active_generation = 3
                chunk = SpeechChunk(3, "Alice", "Interrupted words.")
                self.assertTrue(reader.mark_output_interrupted(chunk))
                invalidate(reader, chunk)
                self.assertFalse(
                    reader.runtime_control_snapshot()["output_interrupted"]
                )
                with patch.object(reader, "prepare_chunk") as prepare:
                    reader.toggle_pause()
                prepare.assert_not_called()

    def test_output_interruption_cannot_pause_cancelled_or_stopped_playback(self):
        for invalidate in (
            lambda reader, chunk: reader.speech.cancelled.add(chunk.playback_id),
            lambda reader, _chunk: reader.stop_event.set(),
        ):
            reader = self.create_reader()
            chunk = SpeechChunk(0, "Alice", "Cancelled words.")
            invalidate(reader, chunk)
            self.assertFalse(reader.mark_output_interrupted(chunk))
            self.assertFalse(reader.paused)

    def test_interrupted_resume_rechecks_control_changes_during_admission(self):
        for action, paused, scheduled in (
            (lambda reader: reader.clear_queue(), True, False),
            (lambda reader: reader.stop(), False, False),
            (lambda reader: reader.toggle_pause(), False, True),
            (lambda reader: reader._set_generation(4), True, False),
        ):
            with self.subTest(action=action):
                reader = self.create_reader()
                reader.workers.capture_future = Future()
                reader.active_generation = 3
                chunk = SpeechChunk(3, "Alice", "Interrupted words.")
                self.assertTrue(reader.mark_output_interrupted(chunk))
                accepted = []

                def accept(replay):
                    accepted.append(replay)
                    if len(accepted) == 1:
                        action(reader)
                    return replay

                reader.accept_chunk = accept
                reader.reject_chunk = Mock(
                    side_effect=lambda _replay: self.assertFalse(
                        reader.state_lock._is_owned()
                    )
                )
                with patch.object(reader, "prepare_chunk") as prepare:
                    self.assertEqual(reader.toggle_pause(), paused)
                if scheduled:
                    prepare.assert_called_once()
                else:
                    prepare.assert_not_called()
                self.assertEqual(reader.paused, paused)
                reader.reject_chunk.assert_called_once()

    def test_repeat_during_output_interruption_does_not_queue_a_duplicate(self):
        reader = self.create_reader()
        chunk = SpeechChunk(0, "Alice", "Interrupted words.")
        reader.last_spoken_chunk = chunk
        self.assertTrue(reader.mark_output_interrupted(chunk))
        with patch.object(reader, "prepare_chunk") as prepare:
            self.assertFalse(reader.repeat_last())
        prepare.assert_not_called()
        self.assertTrue(reader.runtime_control_snapshot()["output_interrupted"])

    def test_pause_toggle_cannot_clear_a_new_output_interruption(self):
        old = SpeechChunk(0, "Alice", "Old.")
        for current in (old, SpeechChunk(0, "Alice", "Interrupted.")):
            with self.subTest(same_chunk=current is old):
                reader = self.create_reader(prepare_chunk=Mock())
                self.assertTrue(reader.mark_output_interrupted(old))

                def interrupt_during_admission(replay):
                    self.assertTrue(reader.mark_output_interrupted(current))
                    return replay

                reader.accept_chunk = interrupt_during_admission
                reader.reject_chunk = Mock()
                self.assertTrue(reader.toggle_pause())
                snapshot = reader.runtime_control_snapshot()
                self.assertTrue(snapshot["output_interrupted"])
                self.assertEqual(snapshot["speaking_text"], current.text)
                self.assertTrue(reader.playback_pause.is_paused())
                self.assertFalse(reader.speech.accepted)
                reader.reject_chunk.assert_called_once()
                reader.prepare_chunk.assert_not_called()

    def test_wait_includes_pending_playback_futures(self):
        reader = self.create_reader()
        pending = Future()
        reader.speech.futures[pending] = SpeechChunk(1, "Alice", "Hello.")
        pending.add_done_callback(reader.speech._playback_finished)
        completed = Event()

        worker = Thread(
            target=lambda: (reader.wait(timeout_seconds=1), completed.set())
        )
        worker.start()
        self.assertFalse(completed.wait(0.02))
        pending.set_result(None)
        worker.join(1)

        self.assertFalse(worker.is_alive())
        self.assertTrue(completed.is_set())

    def test_calibration_waits_for_capture_but_not_active_speech(self):
        reader = self.create_reader()
        capture = Future()
        reader.workers.capture_future = capture
        pending_speech = Future()
        reader.speech.futures[pending_speech] = SpeechChunk(1, "Alice", "Hello.")
        finished = Event()
        worker = Thread(
            target=lambda: (
                reader.wait(timeout_seconds=1, include_speech=False),
                finished.set(),
            )
        )
        worker.start()
        self.assertFalse(finished.wait(0.02))
        capture.set_result(None)
        worker.join(1)

        self.assertTrue(finished.is_set())
        self.assertFalse(pending_speech.done())

    def test_restart_waits_for_previous_playback_to_quiesce(self):
        reader = self.create_reader()
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_result(None)
        pending = Future()
        pending.set_running_or_notify_cancel()
        reader.speech.futures[pending] = SpeechChunk(1, "Alice", "Hello.")
        pending.add_done_callback(reader.speech._playback_finished)
        started = Event()

        worker = Thread(target=lambda: (reader.start(), started.set()))
        worker.start()
        self.assertFalse(started.wait(0.02))
        pending.set_result(None)
        worker.join(1)

        self.assertFalse(worker.is_alive())
        self.assertTrue(started.is_set())

    def test_explicit_resync_binds_latest_frame_for_locked_routing(self):
        reader = self.create_reader()

        self.assertFalse(reader.bind_current_frame_route())
        snapshot = FrameSnapshot(fingerprint="visible-dialogue")
        reader.frames.latest = snapshot

        self.assertTrue(reader.bind_current_frame_route())
        self.assertIs(reader.frames.routed, snapshot)

    def test_dialog_handler_can_route_a_cursor_owned_silent_event(self):
        reader = self.create_reader(
            dialog_observed=lambda _character, _text: SilentDialogRoute("event-silent")
        )

        routed = reader._report_observation("Rhiannon", "...")

        self.assertEqual(routed, SilentDialogRoute("event-silent"))

    def test_stale_generation_is_not_prepared(self):
        prepare_chunk = Mock()
        reader = self.create_reader(prepare_chunk=prepare_chunk)
        reader.active_generation = 2

        reader.speech.workers.prepare(SpeechChunk(1, "Alice", "Old text."))

        prepare_chunk.assert_not_called()

    def test_playback_failure_is_reported_without_escaping_worker(self):
        report_error = Mock()
        reader = self.create_reader(
            play_prepared=Mock(side_effect=RuntimeError("audio failed")),
            report_error=report_error,
        )
        reader.active_generation = 1

        reader.speech.workers.play(SpeechChunk(1, "Alice", "Hello."), "prepared")

        report_error.assert_called_once()
        self.assertEqual(str(report_error.call_args.args[0]), "audio failed")

    def test_prepared_speech_prefetches_then_plays_on_separate_executor(self):
        prepare_chunk = Mock(return_value="prepared audio")
        play_prepared = Mock()
        reader = self.create_reader(
            playback_executor=ImmediateExecutor(),
            prepare_chunk=prepare_chunk,
            play_prepared=play_prepared,
        )
        chunk = SpeechChunk(1, "Alice", "Two-stage speech.")
        reader.active_generation = 1

        reader.speech.schedule([chunk])

        prepare_chunk.assert_called_once_with(chunk)
        play_prepared.assert_called_once_with(chunk, "prepared audio")
        self.assertEqual(reader.last_spoken_chunk, chunk)
        metrics = reader.pipeline.snapshot()
        self.assertIsNotNone(metrics.last_generation_started_at)
        self.assertIsNotNone(metrics.last_first_pcm_at)
        self.assertIsNotNone(metrics.last_playback_started_at)
        self.assertIsNotNone(metrics.last_playback_completed_at)

    def test_duplicate_tracked_chunk_is_prepared_only_once(self):
        prepare = Mock(return_value="audio")
        events = []
        reader = self.create_reader(
            prepare_chunk=prepare,
            play_prepared=Mock(),
            playback_executor=ImmediateExecutor(),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, details))
            ),
        )
        reader.active_generation = 1
        chunk = SpeechChunk(1, "Alice", "Hello.", ordinal=1)

        self.assertEqual(reader.speech.workers.prepare(chunk), "audio")
        self.assertIsNone(reader.speech.workers.prepare(chunk))

        prepare.assert_called_once_with(chunk)
        events = [
            (
                stage,
                generation,
                {
                    key: value
                    for key, value in details.items()
                    if key
                    not in {"run_id", "run_started_at", "playback_id", "capture_id"}
                },
            )
            for stage, generation, details in events
        ]
        self.assertIn(
            (
                "duplicate-chunk-suppressed",
                1,
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk_ordinal": 1,
                    "chunk_characters": 6,
                },
            ),
            events,
        )

    def test_transient_preparation_failure_retries_before_one_queued_playback(self):
        speech_executor, playback_executor = QueuedExecutor(), QueuedExecutor()
        error = RuntimeError("Temporary audio preparation failure")
        prepare = Mock(side_effect=[error, "audio"])
        play, report_error, events = Mock(), Mock(), []
        reader = self.create_reader(
            speech_executor=speech_executor,
            playback_executor=playback_executor,
            prepare_chunk=prepare,
            play_prepared=play,
            report_error=report_error,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, details))
            ),
        )
        reader.active_generation = 1
        chunk = SpeechChunk(1, "Alice", "Hello.", ordinal=1)

        reader.speech.schedule([chunk])
        speech_executor.run_next()
        play.assert_not_called()
        self.assertEqual(len(playback_executor.jobs), 1)
        playback_executor.run_next()
        reader.speech.schedule([chunk])
        self.assertFalse(speech_executor.jobs)

        self.assertEqual(prepare.call_args_list, [call(chunk), call(chunk)])
        play.assert_called_once_with(chunk, "audio")
        report_error.assert_called_once_with(error)
        self.assertEqual(len(playback_executor.jobs), 0)
        self.assertTrue(
            any(details.get("outcome") == "retrying" for _, _, details in events)
        )

    def test_persistent_preparation_failure_blocks_advance_and_releases_claim(self):
        speech_executor, playback_executor = QueuedExecutor(), QueuedExecutor()
        prepare = Mock(side_effect=RuntimeError("Audio unavailable"))
        advance, state_changed, events = Mock(), Mock(), []
        reader = self.create_reader(
            speech_executor=speech_executor,
            playback_executor=playback_executor,
            prepare_chunk=prepare,
            auto_advance=advance,
            auto_advance_state_changed=state_changed,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, details))
            ),
        )
        tracker = IncrementalDialogTracker()
        chunks = tracker.observe_canonical("Alice", "Hello.", "story:1")
        chunk = chunks[0]

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.speech.schedule_tracked(tracker, chunks)
            speech_executor.run_next()
            reader.speech.schedule_tracked(
                tracker, tracker.observe_canonical("Alice", "Hello.", "story:1")
            )

        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(len(playback_executor.jobs), 0)
        advance.assert_not_called()
        timer.assert_not_called()
        self.assertEqual(reader.advance.blocked_generation, chunk.generation)
        self.assertIn("Audio preparation failed", reader.advance.block_reason)
        self.assertNotIn(chunk.chunk_id, reader.speech.workers.prepared_ids)
        state_changed.assert_called_once_with("preparation-failed", 1, 2)
        self.assertTrue(
            any(
                stage == "auto-advance-withheld"
                and details.get("reason") == "audio-preparation-failed"
                for stage, _, details in events
            )
        )
        prepare.side_effect = None
        prepare.return_value = "recovered audio"
        self.assertIsNone(reader.speech.workers.prepare(chunk))
        reader.enqueue("Alice", "Next accepted line.")
        speech_executor.run_next()
        playback_executor.run_next()
        reader.play_prepared.assert_called_once()
        self.assertEqual(reader.play_prepared.call_args.args[1], "recovered audio")

    def test_replacement_after_preparation_failure_does_not_retry_stale_chunk(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = SpeechChunk(1, "Alice", "Old line.", ordinal=1)
        successor = SpeechChunk(2, "Bob", "New line.", ordinal=1)

        def replace_dialogue(_chunk):
            reader._set_generation(2)
            reader.speech.workers.prepared_ids.add(successor.chunk_id)
            raise RuntimeError("Stale preparation failed")

        prepare = Mock(side_effect=replace_dialogue)
        reader.prepare_chunk = prepare

        self.assertIsNone(reader.speech.workers.prepare(chunk))

        prepare.assert_called_once_with(chunk)
        self.assertEqual(reader.speech.workers.prepared_ids, {successor.chunk_id})
        self.assertIsNone(reader.advance.blocked_generation)

    def test_emergency_stop_after_preparation_failure_prevents_retry(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = SpeechChunk(1, "Alice", "Stopped line.", ordinal=1)

        def stop_preparation(_chunk):
            reader.emergency_stop()
            raise RuntimeError("Preparation interrupted")

        prepare = Mock(side_effect=stop_preparation)
        reader.prepare_chunk = prepare

        self.assertIsNone(reader.speech.workers.prepare(chunk))

        prepare.assert_called_once_with(chunk)
        self.assertNotIn(chunk.chunk_id, reader.speech.workers.prepared_ids)

    def test_intentional_preparation_no_result_is_not_retried(self):
        prepare = Mock(return_value=None)
        reader = self.create_reader(prepare_chunk=prepare)
        reader.active_generation = 1
        chunk = SpeechChunk(1, "Alice", "No result.", ordinal=1)

        self.assertIsNone(reader.speech.workers.prepare(chunk))

        prepare.assert_called_once_with(chunk)
        self.assertIsNone(reader.advance.blocked_generation)

    def test_streaming_backend_records_first_pcm_from_backend_callback(self):
        reader = self.create_reader(first_pcm_on_prepare=False)

        reader.pipeline.first_pcm(123.5)

        self.assertEqual(reader.pipeline.snapshot().last_first_pcm_at, 123.5)

    def test_first_pcm_reports_pipeline_latency_breakdown(self):
        events = []
        reader = self.create_reader(
            first_pcm_on_prepare=False,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, occurred_at, details))
            ),
        )
        reader.active_generation = 3
        reader.current_chunk = SpeechChunk(3, "Alice", "Hello.", ordinal=1)
        with (
            reader.state_lock,
            patch("vntts.reading.pipeline.recorder.monotonic") as clock,
        ):
            clock.return_value = 10.0
            reader.pipeline.text_visible_locked()
            clock.return_value = 10.25
            reader.pipeline.sentence_ready_locked(reader.current_chunk)
            clock.return_value = 10.5
            reader.pipeline.preparing_locked(reader.current_chunk)
            clock.return_value = 10.75
            reader.pipeline.playback_started_locked(reader.current_chunk)

        reader.pipeline.first_pcm(11.0)

        details = events[-1][3]
        self.assertEqual(details["from_text_visible_ms"], 1000)
        self.assertEqual(details["from_ocr_stable_ms"], 750)
        self.assertEqual(details["from_generation_started_ms"], 500)
        self.assertEqual(details["from_playback_started_ms"], 250)

    def test_first_pcm_includes_typewriter_wait_without_backdating_replay(self):
        events = []
        reader = self.create_reader(
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append(details)
            )
        )
        reader.active_generation = 3
        with (
            reader.state_lock,
            patch("vntts.reading.pipeline.recorder.monotonic", return_value=10.5),
        ):
            reader.pipeline.text_visible_locked()
        chunk = SpeechChunk(3, "Ada", "Hello.", first_observed_at=9.0)
        reader.pipeline.first_pcm(11.0, chunk=chunk)
        reader.pipeline.first_pcm(11.0, chunk=replace(chunk, explicit_replay=True))
        self.assertEqual(
            [event["from_text_visible_ms"] for event in events], [2000, 500]
        )

    def test_first_pcm_keeps_origins_owned_by_the_playing_chunk(self):
        events = []
        reader = None

        def play_prepared(_chunk, _prepared):
            with (
                reader.state_lock,
                patch("vntts.reading.pipeline.recorder.monotonic", return_value=10.9),
            ):
                reader.pipeline.text_visible_locked()
            reader.pipeline.first_pcm(11.0)

        reader = self.create_reader(
            first_pcm_on_prepare=False,
            prepare_chunk=Mock(),
            play_prepared=play_prepared,
            playback_executor=ImmediateExecutor(),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, occurred_at, details))
            ),
        )
        reader.active_generation = 3
        chunk = SpeechChunk(3, "Alice", "Hello.", ordinal=1)
        with patch("vntts.reading.pipeline.recorder.monotonic") as clock:
            with reader.state_lock:
                clock.return_value = 10.0
                reader.pipeline.text_visible_locked()
                clock.return_value = 10.5
                reader.pipeline.preparing_locked(chunk)
            clock.return_value = 10.75
            reader.speech.workers.play(chunk, "prepared")

        details = next(event[3] for event in events if event[0] == "first-pcm")
        self.assertEqual(details["from_text_visible_ms"], 1000)
        self.assertEqual(details["from_generation_started_ms"], 500)
        self.assertEqual(details["from_playback_started_ms"], 250)

    def test_prefix_first_pcm_and_later_full_text_report_signed_order_separately(self):
        events = []
        reader = self.create_reader(
            first_pcm_on_prepare=False,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, occurred_at, details))
            ),
        )
        reader.active_generation = 3

        reader.pipeline.first_pcm(10.0)
        reader.pipeline.canonical_full_text(line_id="story:3", timestamp=10.4)

        full_text = next(event for event in events if event[0] == "canonical-full-text")
        self.assertEqual(full_text[1], 3)
        self.assertEqual(full_text[3]["line_id"], "story:3")
        self.assertEqual(full_text[3]["first_pcm_before_canonical_full_ms"], 400)

    def test_full_text_origin_is_added_when_first_pcm_follows_confirmation(self):
        events = []
        reader = self.create_reader(
            first_pcm_on_prepare=False,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, occurred_at, details))
            ),
        )
        reader.active_generation = 3

        reader.pipeline.canonical_full_text(timestamp=10.0)
        reader.pipeline.first_pcm(10.25)

        first_pcm = next(event for event in events if event[0] == "first-pcm")
        self.assertEqual(first_pcm[3]["from_canonical_full_text_ms"], 250)

    def test_retroactive_first_pcm_updates_an_existing_later_full_text_event(self):
        events = []
        reader = self.create_reader(
            first_pcm_on_prepare=False,
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append((stage, generation, occurred_at, details))
            ),
        )
        reader.active_generation = 3

        reader.pipeline.canonical_full_text(timestamp=10.4)
        reader.pipeline.first_pcm(10.0)

        full_text = [event for event in events if event[0] == "canonical-full-text"]
        self.assertEqual(full_text[-1][3]["first_pcm_before_canonical_full_ms"], 400)

    def test_typed_route_does_not_claim_first_pcm_before_player_observes_it(self):
        events = []
        reader = self.create_reader(
            prepare_chunk=Mock(),
            play_prepared=Mock(return_value=False),
            playback_executor=ImmediateExecutor(),
            pipeline_event_handler=lambda stage, generation, occurred_at, **details: (
                events.append(stage)
            ),
            first_pcm_on_prepare=True,
        )
        reader.active_generation = 1
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio("game:1", "a" * 64, (), 24_000),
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

        reader.prepare_chunk = Mock(return_value=route)
        reader.speech.schedule([SpeechChunk(1, "Alice", "Hello.")])

        self.assertIsNone(reader.pipeline.snapshot().last_first_pcm_at)
        self.assertIsNone(reader.pipeline.snapshot().last_playback_at)
        self.assertNotIn("first-pcm", events)
        self.assertIn("playback-completion", events)

    def test_observation_and_stable_sentence_record_pipeline_timestamps(self):
        reader = self.create_reader()

        reader._report_observation("Alice", "Visible text")
        reader.speech.admit(SpeechChunk(1, "Alice", "Visible text"))
        metrics = reader.pipeline.snapshot()

        self.assertIsNotNone(metrics.last_text_visible_at)
        self.assertIsNotNone(metrics.last_speaker_resolved_at)
        self.assertIsNotNone(metrics.last_ocr_stable_at)

    def test_auto_advance_is_confirmed_only_after_generation_changes(self):
        auto_advance = Mock(return_value=True)
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=auto_advance,
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.request(3)

        auto_advance.assert_called_once_with()
        self.assertEqual(reader.advance.last_dispatched_generation, 3)
        self.assertEqual(reader.advance.pending_generation, 3)
        self.assertIsNone(reader.pipeline.snapshot().last_auto_advance_at)
        self.assertIsNotNone(reader.pipeline.snapshot().last_auto_advance_dispatched_at)
        timer.return_value.start.assert_called_once_with()
        state_changed.assert_called_once_with("dispatched", 3, 1)

        reader._set_generation(4)

        self.assertIsNone(reader.advance.pending_generation)
        self.assertIsNotNone(reader.pipeline.snapshot().last_auto_advance_at)
        state_changed.assert_called_with("confirmed", 3, 1)

    def test_timeout_without_fresh_ocr_never_sends_a_second_key(self):
        auto_advance = Mock(return_value=True)
        report_error = Mock()
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=auto_advance,
            report_error=report_error,
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            reader.advance._confirmation_expired(3, 1)
            reader.advance._confirmation_expired(3, 1, True)

        auto_advance.assert_called_once_with()
        self.assertEqual(reader.advance.failed_generation, 3)
        self.assertIsNone(reader.advance.pending_generation)
        self.assertIsNone(reader.advance.timer)
        report_error.assert_not_called()
        state_changed.assert_any_call("waiting", 3, 1)
        state_changed.assert_any_call("failed", 3, 1)

    def test_pre_dispatch_hidden_capture_does_not_suppress_ignored_key_warning(self):
        state_changed = Mock()
        auto_advance = Mock(return_value=True)
        reader = self.create_reader(
            auto_advance=auto_advance,
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3
        reader.frames.latest = FrameSnapshot(captured_at=0.0)

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            reader.advance._confirmation_expired(3, 1, True)

        state_changed.assert_called_with("failed", 3, 1)
        self.assertNotIn(call("dialogue-hidden", 3, 1), state_changed.call_args_list)
        auto_advance.assert_called_once_with()

    def test_generation_reports_and_confirmation_run_outside_reader_lock(self):
        for source in ("tracker", "explicit"):
            with self.subTest(source=source):
                reports = []

                def report(state, *_args, **_details):
                    if state in ("stable-text", "confirmed-next-dialogue", "confirmed"):
                        reports.append((state, reader.state_lock._is_owned()))

                reader = self.create_reader(
                    auto_advance_state_changed=report,
                    pipeline_event_handler=report,
                )
                reader.active_generation = 3
                reader.advance.pending = PendingAdvance(3)
                if source == "tracker":
                    tracker = IncrementalDialogTracker()
                    tracker.generation = 4
                    reader.speech.schedule_tracked(tracker, ())
                else:
                    reader.enqueue("Alice", "A different line.")

                self.assertEqual(
                    reports,
                    [
                        ("stable-text", False),
                        ("confirmed-next-dialogue", False),
                        ("confirmed", False),
                    ],
                )

    def test_repeated_readiness_during_dispatch_preserves_confirmation(self):
        scheduler = ManualTimerScheduler()
        state_changed = Mock()

        def send():
            # Another OCR pass can report the same ready line before we return.
            reader.advance.maybe_schedule()
            return True

        reader = self.create_reader(
            auto_advance=send, auto_advance_state_changed=state_changed
        )
        reader.active_generation = reader.advance.ready_generation = 3
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            reader.advance.maybe_schedule()
            scheduler.fire_next("request")
            self.assertEqual(scheduler.pending("request"), [])
            self.assertTrue(scheduler.pending("_confirmation_expired"))
            reader._set_generation(4)

        self.assertEqual(
            state_changed.call_args_list,
            [call("dispatched", 3, 1), call("confirmed", 3, 1)],
        )
        self.assertIsNone(reader.advance.timer)
        reader.report_error.assert_not_called()

    def test_cancelled_auto_advance_timer_cannot_dispatch_after_replacement(self):
        scheduler = ManualTimerScheduler()
        auto_advance = Mock(return_value=True)
        reader = self.create_reader(auto_advance=auto_advance)
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            reader.advance.maybe_schedule()
            cancelled = reader.advance.timer
            reader.toggle_pause()
            reader.toggle_pause()
            current = reader.advance.timer
            cancelled.function(*cancelled.args)

        self.assertIs(reader.advance.timer, current)
        auto_advance.assert_not_called()

    def test_refused_operator_request_preserves_pending_automatic_timer(self):
        scheduler = ManualTimerScheduler()
        reader = self.create_reader(
            auto_advance=Mock(return_value=True), require_visible_auto_advance=True
        )
        reader.active_generation = reader.advance.ready_generation = 3
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            reader.advance.maybe_schedule()
            timer = reader.advance.timer
            reader.frames.latest = FrameSnapshot(
                SimpleNamespace(navigation_allowed=False)
            )
            reader.advance.request(
                3, reader.advance.timer_serial, input_origin="user-diagnostic"
            )
            self.assertIsNone(reader.advance.frame_request)
            self.assertIs(reader.advance.timer, timer)
            reader.frames.latest = FrameSnapshot(
                SimpleNamespace(navigation_allowed=True)
            )
            self.assertTrue(timer.fire())
        self.assertEqual(reader.advance.frame_request.generation, 3)
        self.assertEqual(reader.advance.input_origin, "automatic")
        reader.advance.callback.assert_not_called()

    def test_cancelled_confirmation_timer_cannot_replace_new_timer(self):
        scheduler = ManualTimerScheduler()
        reader = self.create_reader(auto_advance=Mock(return_value=True))
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            reader.advance.maybe_schedule()
            reader.advance.timer.fire()
            cancelled = reader.advance.timer
            reader.toggle_pause()
            reader.toggle_pause()
            current = reader.advance.timer
            cancelled.function(*cancelled.args)

        self.assertIs(reader.advance.timer, current)

    def test_expired_timeout_cannot_fail_confirmation_resumed_during_clock_read(self):
        scheduler = ManualTimerScheduler()
        states = Mock()
        reader = self.create_reader(
            auto_advance=Mock(return_value=True), auto_advance_state_changed=states
        )
        reader.active_generation = reader.advance.ready_generation = 3

        def resume_while_checking_progress():
            with patch("vntts.reading.advance.coordinator.monotonic", monotonic):
                reader.toggle_pause()
                reader.toggle_pause()
            return monotonic()

        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            reader.advance.maybe_schedule()
            scheduler.fire_next("request")
            scheduler.fire_next("_confirmation_expired")
            reader.advance.observe_text("Narrator", "Next line")
            reader.advance.pending.progress_at = (
                monotonic() - reader.advance.terminal_timeout_seconds
            )
            with patch(
                "vntts.reading.advance.coordinator.monotonic",
                side_effect=resume_while_checking_progress,
            ):
                scheduler.fire_next("_confirmation_expired")
            (replacement,) = scheduler.pending("_confirmation_expired")
            self.assertIs(reader.advance.timer, replacement)
            self.assertEqual(reader.advance.pending_generation, 3)
            self.assertIsNone(reader.advance.failed_generation)
            states.assert_called_with("waiting", 3, 1)
            reader._set_generation(4)
        states.assert_called_with("confirmed", 3, 1)
        reader.advance.callback.assert_called_once_with()

    def test_late_next_dialogue_confirms_without_another_key(self):
        auto_advance = Mock(return_value=True)
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=auto_advance,
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            reader.advance._confirmation_expired(3, 1)
            reader._set_generation(4)

        auto_advance.assert_called_once_with()
        state_changed.assert_called_with("confirmed", 3, 1)
        self.assertIsNone(reader.advance.failed_generation)

    def test_disabling_auto_advance_cancels_pending_confirmation(self):
        reader = self.create_reader(auto_advance=Mock(return_value=True))
        reader.active_generation = 3
        reader.advance.ready_generation = 3
        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            confirmation_timer = reader.advance.timer

            self.assertFalse(reader.advance.set_callback(None))

        confirmation_timer.cancel.assert_called_once_with()
        self.assertIsNone(reader.advance.pending_generation)
        self.assertIsNone(reader.advance.last_dispatched_generation)

    def test_initial_auto_advance_waits_for_focus_without_consuming_the_press(self):
        state_changed = Mock()
        auto_advance = Mock(return_value=True)
        reader = self.create_reader(
            auto_advance=auto_advance,
            focus_probe=Mock(return_value=False),
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.request(3)

        auto_advance.assert_not_called()
        timer.assert_called_once()
        timer.return_value.start.assert_called_once_with()
        state_changed.assert_called_once_with("focus-wait", 3, 0)

    def test_guarded_auto_advance_waits_for_cursor_owned_visible_frame(self):
        state_changed = Mock()
        auto_advance = Mock(return_value=True)
        reader = self.create_reader(
            auto_advance=auto_advance,
            require_visible_auto_advance=True,
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3
        reader.frames.latest = FrameSnapshot(fingerprint="newer", visible=True)
        reader.frames.routed = FrameSnapshot(fingerprint="older")

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.request(3)

        auto_advance.assert_not_called()
        timer.assert_not_called()
        state_changed.assert_not_called()
        self.assertEqual(reader.advance.frame_request.generation, 3)

    def test_quiet_successor_cannot_rebind_previous_prefix_for_auto_advance(self):
        auto_advance = Mock(return_value=True)
        reader = self.create_reader(
            auto_advance=auto_advance,
            require_visible_auto_advance=True,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3
        reader.frames.latest = FrameSnapshot(
            fingerprint="new-dialogue", visible=True, complete=True
        )
        reader.frames.routed = FrameSnapshot(fingerprint="early-prefix")

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)

        auto_advance.assert_not_called()
        self.assertEqual(reader.frames.routed.fingerprint, "early-prefix")
        self.assertEqual(reader.advance.frame_request.generation, 3)
        reader.frame_equivalent = lambda *_: True
        with patch("vntts.reading.advance.coordinator.Timer"):
            process_advance_ocr(reader, text="A different successor line.")
        auto_advance.assert_not_called()
        self.assertIsNone(reader.advance.frame_request)

    def test_focused_callback_refusal_blocks_generation_without_retry(self):
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=Mock(return_value=False),
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.request(3)

        timer.assert_not_called()
        self.assertEqual(reader.advance.failed_generation, 3)
        state_changed.assert_called_once_with("blocked", 3, 0)

    def test_focus_loss_inside_callback_window_reschedules_without_consuming_key(self):
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=Mock(return_value=False),
            focus_probe=Mock(side_effect=[True, False]),
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.request(3)

        timer.assert_called_once()
        timer.return_value.start.assert_called_once_with()
        self.assertIsNone(reader.advance.failed_generation)
        state_changed.assert_called_once_with("focus-wait", 3, 0)

    def test_pausing_during_focus_probe_prevents_auto_advance(self):
        entered = Event()
        release = Event()

        def focus_probe():
            entered.set()
            self.assertTrue(release.wait(1))
            return True

        auto_advance = Mock(return_value=True)
        reader = self.create_reader(auto_advance=auto_advance, focus_probe=focus_probe)
        reader.active_generation = 3
        reader.advance.ready_generation = 3
        worker = Thread(target=reader.advance.request, args=(3, 0))
        worker.start()
        self.assertTrue(entered.wait(1))
        reader.toggle_pause()
        release.set()
        worker.join(1)

        self.assertFalse(worker.is_alive())
        auto_advance.assert_not_called()

    def test_pausing_during_confirmation_focus_probe_does_not_schedule_timer(self):
        entered = Event()
        release = Event()

        def focus_probe():
            entered.set()
            self.assertTrue(release.wait(1))
            return True

        reader = self.create_reader(focus_probe=focus_probe)
        reader.active_generation = 3
        reader.advance.pending = PendingAdvance(3)
        worker = Thread(
            target=reader.advance._confirmation_expired,
            args=(3, 1, False, 0),
        )
        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            worker.start()
            self.assertTrue(entered.wait(1))
            reader.toggle_pause()
            release.set()
            worker.join(1)

        self.assertFalse(worker.is_alive())
        timer.assert_not_called()

    def test_control_barrier_after_visual_gate_preserves_pause_resume_and_clear_stop(
        self,
    ):
        for control in ("pause", "clear", "stop"):
            with self.subTest(control=control):
                scheduler = ManualTimerScheduler()
                dispatched_keys = []
                callback_calls = []
                state_changed = Mock()

                def auto_advance():
                    callback_calls.append(control)
                    # The controller rechecks controls after the reader admits
                    # the visible frame, immediately before dispatching a key.
                    if len(callback_calls) == 1:
                        if control == "pause":
                            reader.toggle_pause()
                        elif control == "clear":
                            reader.clear_queue()
                        else:
                            self.assertTrue(reader.stop())
                        return AutoAdvanceAttempt(False, "reading-control-barrier")
                    dispatched_keys.append("space")
                    return AutoAdvanceAttempt(True, "dispatched")

                reader = self.create_reader(
                    auto_advance=auto_advance,
                    require_visible_auto_advance=True,
                    auto_advance_state_changed=state_changed,
                )
                reader.active_generation = 3
                reader.advance.ready_generation = 3
                reader.workers.capture_future = Future()
                reader.frames.latest = reader.frames.routed = FrameSnapshot(
                    object(), fingerprint="current", visible=True
                )
                reader.last_observation = ("Alice", "Hello.")
                reader.frame_equivalent = lambda *_: True

                with patch(
                    "vntts.reading.advance.coordinator.Timer",
                    side_effect=scheduler.create,
                ):
                    reader.advance.maybe_schedule()
                    scheduler.fire_next("request")
                    process_advance_ocr(reader)

                    self.assertEqual(callback_calls, [control])
                    self.assertEqual(dispatched_keys, [])
                    self.assertIsNone(reader.advance.failed_generation)
                    self.assertIsNone(reader.advance.pending_generation)
                    self.assertEqual(scheduler.pending("request"), [])
                    state_changed.assert_not_called()

                    if control == "pause":
                        self.assertFalse(reader.toggle_pause())
                        scheduler.fire_next("request")
                        process_advance_ocr(reader)
                        reader.advance.maybe_schedule()

                        self.assertEqual(callback_calls, [control, control])
                        self.assertEqual(dispatched_keys, ["space"])
                        self.assertEqual(reader.advance.pending_generation, 3)
                        self.assertEqual(scheduler.pending("request"), [])
                        self.assertEqual(
                            len(scheduler.pending("_confirmation_expired")),
                            1,
                        )
                    else:
                        # Fresh same-owner OCR and Pause/Resume cannot undo a
                        # user's Clear or Stop for this occurrence.
                        self._recheck_stopped_occurrence(reader)

                        self.assertEqual(callback_calls, [control])
                        self.assertEqual(dispatched_keys, [])
                        self.assertEqual(scheduler.pending("request"), [])
                        self.assertIsNone(reader.advance.pending_generation)
                        if control == "clear":
                            self.assertEqual(reader.suppressed_generation, 3)
                        else:
                            self.assertTrue(reader.stop_event.is_set())

    def _recheck_stopped_occurrence(self, reader):
        self.assertTrue(reader.bind_current_frame_route())
        reader._set_generation(3)
        reader.advance.ready_generation = 3
        self.assertTrue(reader.toggle_pause())
        self.assertFalse(reader.toggle_pause())
        reader.advance.maybe_schedule()
        reader.advance.request(3)

    def test_typed_focus_refusal_reschedules_without_probing_after_callback(self):
        state_changed = Mock()
        focus_probe = Mock(side_effect=[True, True])
        reader = self.create_reader(
            auto_advance=Mock(return_value=AutoAdvanceAttempt(False, "focus-wait")),
            focus_probe=focus_probe,
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.request(3)

        self.assertEqual(focus_probe.call_args_list, [call(), call()])
        timer.assert_called_once()
        timer.return_value.start.assert_called_once_with()
        self.assertIsNone(reader.advance.failed_generation)
        state_changed.assert_called_once_with("focus-wait", 3, 0)

    def test_cursor_visual_confirmation_cancels_terminal_retry(self):
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=Mock(return_value=True),
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            confirmation_timer = reader.advance.timer

            self.assertTrue(reader.advance.confirm_pending())

        confirmation_timer.cancel.assert_called_once_with()
        self.assertIsNone(reader.advance.pending_generation)
        state_changed.assert_called_with("confirmed", 3, 1)

    def test_focus_probe_failure_is_fail_closed_and_reported_once(self):
        error = RuntimeError("focus unavailable")
        report_error = Mock()
        reader = self.create_reader(
            focus_probe=Mock(side_effect=error),
            report_error=report_error,
        )

        self.assertFalse(reader._is_focused())
        self.assertFalse(reader._is_focused())

        report_error.assert_called_once_with(error)

    def test_focus_wait_notice_is_not_repeated_for_the_same_generation(self):
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=Mock(return_value=True),
            focus_probe=Mock(return_value=False),
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            reader.advance.request(3)

        state_changed.assert_called_once_with("focus-wait", 3, 0)

    def test_initial_auto_advance_dispatches_once_after_focus_returns(self):
        auto_advance = Mock(return_value=True)
        state_changed = Mock()
        reader = self.create_reader(
            auto_advance=auto_advance,
            focus_probe=Mock(side_effect=[False, True, True]),
            auto_advance_state_changed=state_changed,
        )
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.request(3)
            reader.advance.request(3)

        auto_advance.assert_called_once_with()
        self.assertEqual(
            state_changed.call_args_list,
            [call("focus-wait", 3, 0), call("dispatched", 3, 1)],
        )

    def test_auto_advance_confirmation_options_are_bounded(self):
        with self.assertRaisesRegex(ValueError, "timeout_seconds must be positive"):
            self.create_reader(auto_advance_confirmation_timeout_seconds=0)
        with self.assertRaisesRegex(ValueError, "must be greater"):
            self.create_reader(
                auto_advance_confirmation_timeout_seconds=2,
                auto_advance_terminal_timeout_seconds=2,
            )

    def test_source_audio_without_completion_blocks_only_current_generation(self):
        auto_advance = Mock(return_value=True)
        reader = self.create_reader(auto_advance=auto_advance)
        reader.active_generation = 3
        reader.advance.ready_generation = 3

        self.assertTrue(
            reader.advance.block_generation(
                3,
                "Original game audio completion is unavailable",
            )
        )
        with patch("vntts.reading.advance.coordinator.Timer") as timer:
            reader.advance.maybe_schedule()

        timer.assert_not_called()
        self.assertEqual(reader.advance.blocked_generation, 3)
        self.assertIn("completion", reader.advance.block_reason)

        reader._set_generation(4)

        self.assertIsNone(reader.advance.blocked_generation)
        self.assertIsNone(reader.advance.block_reason)

    def test_new_dialog_allows_active_playback_to_finish_cleanly(self):
        interrupt_speech = Mock(return_value=True)
        reader = self.create_reader(interrupt_speech=interrupt_speech)
        reader.active_generation = 1
        reader.current_chunk = SpeechChunk(1, "Alice", "Old text.")

        reader._set_generation(2)

        interrupt_speech.assert_not_called()
        self.assertEqual(reader.active_generation, 2)

    def test_old_unadmitted_chunk_cannot_follow_visible_generation(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = SpeechChunk(1, "Alice", "Unaccepted line.")
        reader._set_generation(2)
        self.assertFalse(reader.wait_until_playable(chunk))

    def test_visible_change_preserves_admitted_current_and_queued_speech(self):
        reader = self.create_reader(interrupt_speech=Mock())
        reader.active_generation = 1
        current = reader.speech.admit(SpeechChunk(1, "Narrator", "First."))
        reader.current_chunk = current
        reader._set_generation(2)
        queued = reader.speech.admit(SpeechChunk(2, "Alice", "Second."))
        pending = Future()
        reader.speech.futures[pending] = queued
        reader._set_generation(3)
        self.assertTrue(reader.wait_until_playable(current))
        self.assertTrue(reader.wait_until_playable(queued))
        self.assertFalse(reader.wait_until_playable(replace(current)))
        self.assertFalse(pending.cancelled())
        reader.interrupt_speech.assert_not_called()

    def test_only_current_admitted_object_can_claim_first_pcm(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = reader.speech.admit(SpeechChunk(1, "Alice", "Not started."))
        self.assertFalse(reader.speech.corrections.claim_first_pcm(chunk))
        reader.current_chunk = chunk
        self.assertFalse(reader.speech.corrections.claim_first_pcm(replace(chunk)))
        reader._set_generation(2)
        self.assertTrue(reader.speech.corrections.claim_first_pcm(chunk))

    def test_explicit_cancellation_stops_generated_audio_from_previous_dialogue(self):
        for action in ("skip_current", "clear_queue", "emergency_stop", "shutdown"):
            with self.subTest(action=action):
                interrupt_speech = Mock(return_value=True)
                reader = self.create_reader(
                    interrupt_speech=interrupt_speech,
                )
                chunk = SpeechChunk(1, "Alice", "Finish unless cancelled.")
                reader.active_generation = 1
                reader.current_chunk = chunk
                chunk = reader.speech.admit(chunk)
                reader.current_chunk = chunk
                reader._set_generation(2)

                getattr(reader, action)()
                self.assertFalse(reader.wait_until_playable(chunk))
                reader._set_generation(3)
                self.assertFalse(reader.wait_until_playable(chunk))
                self.assertFalse(reader.speech.corrections.claim_first_pcm(chunk))
                interrupt_speech.assert_called_once_with()

    def test_cancelling_paused_old_generated_audio_releases_playback_guard(self):
        for action in ("skip_current", "clear_queue"):
            with self.subTest(action=action):
                reader = self.create_reader()
                chunk = SpeechChunk(1, "Alice", "Paused old line.")
                reader.active_generation = 1
                reader.current_chunk = chunk
                chunk = reader.speech.admit(chunk)
                reader.current_chunk = chunk
                reader._set_generation(2)
                reader.playback_pause.set_paused(True)
                waiting = Event()
                results = []
                wait = reader.pause_condition.wait

                def observed_wait():
                    waiting.set()
                    return wait()

                worker = Thread(
                    target=lambda: results.append(reader.wait_until_playable(chunk))
                )
                with patch.object(reader.pause_condition, "wait", observed_wait):
                    worker.start()
                    try:
                        self.assertTrue(waiting.wait(1))
                        getattr(reader, action)()
                        worker.join(1)
                        self.assertFalse(worker.is_alive())
                        self.assertEqual(results, [False])
                    finally:
                        reader.release_waiters()
                        worker.join(1)

    def test_pending_generated_playback_rechecks_visibility_at_dispatch(self):
        from vntts_artifacts.generated_audio import text_sha256

        from tests.audio.output_fixtures import FakeAudioOutput
        from vntts.controller import AppController
        from vntts.generated_audio import GeneratedAudioLibrary
        from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
        from vntts.reading.audio_routes import PendingGeneratedAudioRoute
        from vntts.reading.matching.matcher import DialogueMatcher
        from vntts.settings import AppSettings

        for change_before_dispatch in (True, False):
            with self.subTest(change_before_dispatch=change_before_dispatch):
                controller = AppController(AppSettings(), status_handler=Mock())
                output = FakeAudioOutput()
                text = "Complete prepared line."
                line = ChapterDialogue(
                    "game:1", "chapter", 1, "Alice", text, text_sha256(text)
                )
                matcher = DialogueMatcher((line,))
                library = Mock(spec=GeneratedAudioLibrary, runtime_progress=True)
                library.find_audio_event_omission.return_value = None
                library.find_live_fallback.return_value = None
                library.progress_description.return_value = None
                library.find_with_preflight.return_value = None, "not-found"
                backend = GeneratedAudioFallbackBackend(
                    None,
                    library,
                    matcher,
                    audio_output=output,
                    audio_source_policy="prefer-generated",
                )
                controller.speech_backend = backend
                playback = QueuedExecutor()
                reader = self.create_reader(
                    playback_executor=playback,
                    prepare_chunk=lambda chunk: backend.prepare_route(
                        chunk.character, chunk.text, line_id=chunk.line_id
                    ),
                    play_prepared=controller.dialogue_playback.play,
                    first_pcm_on_prepare=False,
                )
                controller.live_reader = reader
                reader.enqueue(line.speaker, line.text, line_id=line.line_id)
                chunk, route = playback.jobs[0][2]
                self.assertIsInstance(route, PendingGeneratedAudioRoute)

                def publish(_timeout):
                    if library.find_with_preflight.return_value[0] is not None:
                        return True
                    library.find_with_preflight.return_value = (
                        PreparedGeneratedAudio(
                            route.line_id, route.text_sha256, [0.2] * 240, 24_000
                        ),
                        "ready",
                    )
                    return False

                accepted_after_change = []

                def change_visible_generation(*_args, **_kwargs):
                    reader._set_generation(2)
                    accepted_after_change.append(reader.is_playback_current(chunk))
                    return DEFAULT

                output_method = "query_devices" if change_before_dispatch else "wait"
                with (
                    patch.object(
                        output,
                        output_method,
                        wraps=getattr(output, output_method),
                        side_effect=change_visible_generation,
                    ),
                    patch.object(
                        backend.playback_owner.progress_wait_stop,
                        "wait",
                        side_effect=publish,
                    ) as pending_wait,
                ):
                    playback.run_next()

                pending_wait.assert_called_once()
                reader.report_error.assert_not_called()
                self.assertEqual(accepted_after_change, [True])
                self.assertEqual(reader.active_generation, 2)
                if change_before_dispatch:
                    self.assertEqual(output.plays, [])
                    self.assertIsNone(reader.last_completed_chunk)
                    self.assertNotIn(chunk.generation, reader.speech.sealed)
                else:
                    self.assertEqual(len(output.plays), 1)
                    self.assertIs(reader.last_completed_chunk, chunk)
                    self.assertIn(chunk.generation, reader.speech.sealed)

    def test_generated_completion_starts_after_announcement_and_source_lead(self):
        from itertools import product

        from tests.audio.output_fixtures import FakeAudioOutput
        from vntts.audio.playback import (
            PlaybackOutcome,
            PlaybackStatus,
            PreparedPlayback,
        )
        from vntts.controller import AppController
        from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
        from vntts.reading.audio_routes import (
            LiveFallbackRoute,
            LiveTTSRoute,
            PendingGeneratedAudioRoute,
        )
        from vntts.reading.audio_routing import PreparedLiveChunkRoutes
        from vntts.settings import AppSettings

        for transition, interruptible in product(
            ("announcement", "lead", "pending", "playback", "live-fallback"),
            (False, True),
        ):
            with self.subTest(transition=transition, interruptible=interruptible):
                controller = AppController(AppSettings(), status_handler=Mock())
                output = FakeAudioOutput()
                live_backend = Mock(name="live")
                backend = GeneratedAudioFallbackBackend(
                    live_backend, Mock(), Mock(), audio_output=output
                )
                controller.speech_backend = backend
                reader = self.create_reader(
                    play_prepared=controller.dialogue_playback.play,
                    interrupt_speech=controller._interrupt_speech,
                )
                controller.live_reader = reader
                reader.active_generation = 1
                chunk = reader.speech.admit(
                    SpeechChunk(1, "Alice", "Complete prepared line.")
                )
                trace = AudioRouteTrace(
                    1, "generated", "exact", None, None, "a", "ready"
                )
                route = GeneratedAudioRoute(
                    PreparedGeneratedAudio("a", "hash", [0.2] * 240, 24_000),
                    trace,
                    source_audio_lead_seconds=1,
                )
                if transition in {"pending", "live-fallback"}:
                    route = PendingGeneratedAudioRoute(
                        "a", "hash", chunk.text, chunk.character, trace
                    )
                    backend.resolved_pending_route = Mock(
                        return_value=LiveFallbackRoute(
                            PreparedPlayback("fallback", None, None, None, "live"),
                            Mock(),
                            replace(trace, effective_source="live-fallback"),
                        )
                    )
                announcement = LiveTTSRoute(
                    PreparedPlayback(object(), None, None, None, "live"),
                    replace(trace, effective_source="live-accessibility-announcement"),
                )

                def advance_at(phase):
                    if transition == phase:
                        reader._set_generation(2)

                def announce(_prepared, *, playback_guard):
                    advance_at(
                        "live-fallback"
                        if _prepared.payload == "fallback"
                        else "announcement"
                    )
                    if _prepared.payload == "fallback":
                        self.assertEqual(reader.wait_until_playable(chunk), True)
                    status = (
                        PlaybackStatus.COMPLETED
                        if playback_guard()
                        else PlaybackStatus.INTERRUPTED
                    )
                    return PlaybackOutcome(status, 1.0)

                def lead(_seconds):
                    advance_at("lead")
                    return False

                def playback():
                    advance_at("playback")
                    self.assertTrue(reader.wait_until_playable(chunk))
                    return Mock(output_underflow=False)

                live_backend.play_prepared.side_effect = announce
                output.wait = playback
                backend.progress_wait_status = lambda _status: advance_at("pending")
                future = Future()
                reader.speech.playback_future = future
                reader.speech.futures[future] = chunk
                with patch.object(
                    backend.playback_owner.source_audio_completion_stop,
                    "wait",
                    side_effect=lead,
                ):
                    reader.speech.workers._play(
                        chunk, PreparedLiveChunkRoutes(route, announcement, "Alice")
                    )
                if transition == "pending":
                    self.assertEqual(live_backend.play_prepared.call_count, 1)
                    self.assertNotIn(chunk.generation, reader.speech.sealed)
                    self.assertTrue(reader.wait_until_playable(chunk))
                future.set_result(None)
                reader.speech._playback_finished(future)

                reader.report_error.assert_not_called()
                self.assertEqual(
                    len(output.plays),
                    int(transition not in {"pending", "live-fallback"}),
                )
                self.assertIsNone(reader.current_chunk)
                self.assertIn(chunk.playback_id, reader.speech.completed)
                self.assertFalse(reader.wait_until_playable(chunk))

    def test_equal_text_does_not_make_a_different_chunk_current(self):
        reader = self.create_reader()
        current = SpeechChunk(1, "Alice", "Again.", ordinal=1)
        repeated = SpeechChunk(1, "Alice", "Again.", ordinal=2)
        reader.active_generation = 1
        current = reader.speech.admit(current)
        reader.current_chunk = current
        reader._set_generation(2)

        self.assertTrue(reader.wait_until_playable(current))
        self.assertFalse(reader.wait_until_playable(repeated))

    def test_exact_route_seals_generation_against_late_ocr_suffix(self):
        speech_executor = Mock()
        speech_executor.submit.return_value = Future()
        events = []
        reader = self.create_reader(
            speech_executor=speech_executor,
            pipeline_event_handler=(
                lambda stage, generation, occurred_at, **details: events.append(
                    (stage, generation, details)
                )
            ),
        )
        reader.active_generation = 4
        current = SpeechChunk(4, "Rhiannon", "I, erhm ...", ordinal=1)
        reader.current_chunk = current

        self.assertTrue(reader.speech.seal(4))
        reader.speech.schedule([SpeechChunk(4, "Rhiannon", "oe in", ordinal=2)])

        speech_executor.submit.assert_not_called()
        self.assertEqual(events[0][0], "late-chunk-suppressed")
        self.assertFalse(
            reader.wait_until_playable(SpeechChunk(4, "Rhiannon", "oe in"))
        )

    def test_new_dialog_unseals_previous_exact_route(self):
        reader = self.create_reader()
        reader.active_generation = 4
        reader.speech.sealed.add(4)

        reader._set_generation(5)

        self.assertIn(4, reader.speech.sealed)
        self.assertTrue(reader.wait_until_playable(SpeechChunk(5, "Hotelier", "Next")))

    def test_new_dialog_retains_admitted_queued_speech(self):
        speech = QueuedExecutor()
        reader = self.create_reader(speech_executor=speech)
        reader.active_generation = 1
        reader.speech.schedule([SpeechChunk(1, "Alice", "Old text.")])
        pending = speech.jobs[0][0]
        reader._set_generation(2)
        self.assertFalse(pending.cancelled())

    def test_rapid_dialog_changes_preserve_fifo_with_one_audio_job(self):
        speech, playback = QueuedExecutor(), QueuedExecutor()
        spoken = []
        reader = self.create_reader(
            speech_executor=speech,
            playback_executor=playback,
            prepare_chunk=lambda chunk: chunk.text,
            play_prepared=lambda chunk, audio: spoken.append(audio),
            max_speech_jobs=1,
        )
        for generation, text in enumerate(("First.", "Second.", "Third."), 1):
            reader._set_generation(generation)
            reader.speech.schedule([SpeechChunk(generation, "Alice", text)])
        self.assertEqual(len(speech.jobs), 1)
        self.assertEqual(
            [c.text for c in tuple(reader.speech.waiting_locked())],
            ["Second.", "Third."],
        )
        for _ in range(3):
            speech.run_next()
            playback.run_next()
        self.assertEqual(spoken, ["First.", "Second.", "Third."])
        self.assertFalse(tuple(reader.speech.waiting_locked()))
        reader.report_error.assert_not_called()

    def test_graceful_stop_clears_pause_before_restart(self):
        reader = self.create_reader()
        reader.workers.capture_future = Future()
        reader.workers.ocr_future = Future()

        self.assertTrue(reader.toggle_pause())
        self.assertTrue(reader.stop())
        self.assertFalse(reader.runtime_control_snapshot()["paused"])

        reader.workers.capture_future.set_result(None)
        reader.workers.ocr_future.set_result(None)

        self.assertTrue(reader.start())
        self.assertFalse(reader.runtime_control_snapshot()["paused"])

    def test_graceful_stop_leaves_audio_playing_until_emergency_stop(self):
        interrupt_speech = Mock()
        reader = self.create_reader(interrupt_speech=interrupt_speech)
        reader.active_generation = 1
        reader.workers.capture_future = Future()
        reader.current_chunk = SpeechChunk(1, "Alice", "Current dialogue.")
        reader.record_playback_start(reader.current_chunk)

        self.assertTrue(reader.stop())
        self.assertTrue(reader.runtime_control_snapshot()["speaking"])
        interrupt_speech.assert_not_called()

        self.assertTrue(reader.emergency_stop())
        interrupt_speech.assert_called_once_with()

    def test_paused_playback_survives_visible_change_but_not_explicit_cancellation(
        self,
    ):
        for action in ("skip", "clear", "replace", "stop"):
            with self.subTest(action=action):
                reader = self.create_reader(interrupt_speech=Mock(return_value=True))
                chunk = SpeechChunk(1, "Alice", "Current line.", ordinal=0)
                reader.active_generation = 1
                chunk = reader.speech.admit(chunk)
                reader.current_chunk = chunk
                reader.speech.futures[Future()] = chunk
                reader.speech.workers.prepared_ids.add(chunk.chunk_id)
                reader.toggle_pause()
                self.assertTrue(reader.is_playback_current(chunk))
                if action == "skip":
                    reader.skip_current()
                elif action == "clear":
                    reader.clear_queue()
                elif action == "replace":
                    reader._set_generation(2)
                else:
                    reader.emergency_stop()
                self.assertEqual(reader.is_playback_current(chunk), action == "replace")

    def test_failed_playback_during_pause_finishes_without_waiting_for_resume(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = reader.speech.admit(SpeechChunk(1, "Alice", "Device failed."))

        def play(_chunk, _prepared):
            reader.toggle_pause()
            return False

        reader.play_prepared = play
        with patch.object(reader.pause_condition, "wait") as wait:
            reader.speech.workers.play(chunk, "audio")
        wait.assert_not_called()
        self.assertIsNone(reader.current_chunk)
        self.assertTrue(reader.paused)
        reader.release_waiters()

    def test_stop_request_invalidates_playback_without_resuming_paused_audio(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = reader.speech.admit(SpeechChunk(1, "Alice", "Current dialogue."))
        reader.toggle_pause()

        reader.request_emergency_stop()

        self.assertTrue(reader.stop_event.is_set())
        self.assertFalse(reader.is_playback_current(chunk))
        self.assertTrue(reader.playback_pause.is_paused())
        reader.emergency_stop()
        self.assertFalse(reader.playback_pause.is_paused())

    def test_emergency_stop_releases_paused_playback_completion(self):
        reader = self.create_reader()
        reader.active_generation = 1
        chunk = reader.speech.admit(SpeechChunk(1, "Alice", "Completing."))
        observed = []

        def play(_chunk, _prepared):
            reader.toggle_pause()

        def stop_at_wait():
            observed.append(reader.current_chunk)
            reader.emergency_stop()

        reader.play_prepared = play
        with patch.object(reader.pause_condition, "wait", side_effect=stop_at_wait):
            reader.speech.workers.play(chunk, "audio")

        self.assertEqual(observed, [chunk])
        self.assertIsNone(reader.current_chunk)
        self.assertFalse(reader.paused)
        self.assertFalse(reader.playback_pause.is_paused())
        self.assertFalse(reader.is_playback_current(chunk))

    def test_repeat_queues_last_spoken_chunk_for_current_dialog(self):
        prepare_chunk = Mock(return_value="prepared")
        play_prepared = Mock()
        reader = self.create_reader(
            prepare_chunk=prepare_chunk,
            play_prepared=play_prepared,
        )
        reader.active_generation = 3
        reserved = Mock(spec=GeneratedAudioReference)
        reader.last_spoken_chunk = SpeechChunk(
            1, "Alice", "Repeat me.", prepared_audio=reserved
        )

        self.assertTrue(reader.repeat_last())

        repeated = SpeechChunk(3, "Alice", "Repeat me.", explicit_replay=True)
        prepare_chunk.assert_called_once_with(repeated)
        self.assertIs(prepare_chunk.call_args.args[0].prepared_audio, reserved)
        self.assertIsNone(prepare_chunk.call_args.args[0].line_id)
        play_prepared.assert_called_once_with(
            repeated,
            "prepared",
        )

    def test_explicit_repeat_preserves_seal_and_completed_auto_advance(self):
        played = []
        advance = Mock()
        reader = self.create_reader(
            prepare_chunk=Mock(side_effect=lambda chunk: chunk.text),
            play_prepared=lambda _, text: played.append(text),
            auto_advance=advance,
        )
        reader.active_generation = 4
        reader.last_spoken_chunk = SpeechChunk(4, "Alice", "Repeat me.", line_id="a")
        reader.speech.seal(4)
        reader.advance.last_dispatched_generation = 4
        with patch("vntts.reading.advance.coordinator.Timer"):
            reader.advance.ready_generation = 4
            self.assertTrue(reader.repeat_last())
            reader.advance.request(4)
        self.assertFalse(reader.wait_until_playable(SpeechChunk(4, "Alice", "suffix")))
        reader.speech.schedule([SpeechChunk(4, "Alice", "suffix")])
        self.assertEqual(played, ["Repeat me."])
        reader.prepare_chunk.assert_called_once()
        advance.assert_not_called()

    def test_sequence_replay_completion_preserves_pending_advance_and_cursor(self):
        from vntts.audio.playback import (
            PlaybackOutcome,
            PlaybackStatus,
            PreparedPlayback,
        )
        from vntts.controller import AppController
        from vntts.settings import AppSettings

        played = []

        class Backend:
            def play_prepared(self, prepared, *, playback_guard):
                if not playback_guard():
                    return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
                played.append(prepared)
                return PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0)

        controller = AppController(
            AppSettings(live_sequence_mode="audio-auto"), tts_factory=Mock()
        )
        controller.speech_backend = Backend()
        controller.navigation.playback.begin = Mock(return_value=None)
        controller.navigation.audio_active = Mock(return_value=True)
        queued = QueuedExecutor()
        advance = Mock()
        prepared = PreparedPlayback([0.0], None, None, None, "test")
        reader = self.create_reader(
            speech_executor=queued,
            playback_executor=ImmediateExecutor(),
            prepare_chunk=lambda chunk: prepared,
            play_prepared=controller.dialogue_playback.play,
            auto_advance=advance,
        )
        controller.live_reader = reader
        reader.active_generation = 4
        reader.last_spoken_chunk = SpeechChunk(4, "Alice", "Repeat me.", line_id="a")
        reader.speech.seal(4)
        reader.advance.ready_generation = 4
        reader.advance.last_dispatched_generation = 4
        reader.advance.pending = PendingAdvance(4)
        reader.advance.timer = Mock()

        self.assertTrue(reader.repeat_last())
        reader.advance.request(4)
        queued.run_next()
        reader.advance.request(4)

        self.assertEqual(played, [prepared])
        controller.navigation.playback.begin.assert_not_called()
        self.assertEqual(reader.advance.pending_generation, 4)
        self.assertIn(4, reader.speech.sealed)
        self.assertFalse(reader.speech.cancelled)
        advance.assert_not_called()
        replay = SpeechChunk(4, "Alice", "Repeat me.", explicit_replay=True)
        reader.clear_queue()
        self.assertFalse(reader.wait_until_playable(replay))
        reader._set_generation(5)
        self.assertFalse(reader.wait_until_playable(replay))

    def test_queue_cancellation_reports_cause_and_identity_before_interrupting(self):
        events = []
        interrupt = Mock(side_effect=lambda: events.append(("interrupt", None, {})))
        reader = self.create_reader(
            interrupt_speech=interrupt,
            pipeline_event_handler=lambda stage, generation, at, **details: (
                events.append((stage, generation, details))
            ),
        )
        reader.active_generation = 4
        reader.current_chunk = SpeechChunk(
            4, "Alice", "Private dialogue.", run_id=reader.run_id, playback_id="play-4"
        )
        pending = Future()
        reader.speech.futures[pending] = reader.current_chunk
        pending.add_done_callback(lambda _: events.append(("cancel", None, {})))

        self.assertTrue(reader.clear_queue())

        self.assertEqual(
            [stage for stage, _, _ in events],
            ["queue-cancelled", "cancel", "interrupt"],
        )
        _, generation, details = events[0]
        self.assertEqual(generation, 4)
        self.assertEqual(details["reason"], "clear-queue")
        self.assertEqual(details["run_id"], reader.run_id)
        self.assertEqual(details["playback_id"], "play-4")
        self.assertEqual(details["speech_future_count"], 1)
        self.assertTrue(details["current_chunk_present"])
        self.assertEqual(details["suppressed_generation"], 4)
        self.assertNotIn("Private dialogue", repr(details))
        reader.report_error.assert_not_called()

    def test_emergency_stop_blocks_pending_ocr_until_explicit_resume(self):
        speech_executor = Mock()
        speech_executor.submit.return_value = Future()
        interrupt_speech = Mock()
        reader = self.create_reader(
            speech_executor=speech_executor,
            interrupt_speech=interrupt_speech,
        )
        reader.active_generation = 4
        reader.current_chunk = SpeechChunk(4, "Alice", "Current text.")

        self.assertTrue(reader.emergency_stop())
        reader.speech.schedule([SpeechChunk(5, "Bob", "Pending OCR result.")])

        interrupt_speech.assert_called_once_with()
        speech_executor.submit.assert_not_called()
        self.assertTrue(reader.resume_after_emergency())
        reader.speech.schedule([SpeechChunk(5, "Bob", "Explicit new read.")])
        speech_executor.submit.assert_called_once()

    def test_emergency_stop_cancels_capture_and_delayed_auto_advance(self):
        reader = self.create_reader()
        reader.workers.capture_future = Mock()
        reader.workers.capture_future.done.return_value = False
        timer = Mock()
        reader.advance.timer = timer

        self.assertTrue(reader.emergency_stop())

        self.assertTrue(reader.stop_event.is_set())
        timer.cancel.assert_called_once_with()
        self.assertIsNone(reader.advance.timer)

    def test_emergency_stop_cancels_queued_synthesis(self):
        speech_executor = Mock()
        speech_executor.submit.return_value = Future()
        reader = self.create_reader(speech_executor=speech_executor)
        pending = Future()
        reader.speech.futures[pending] = SpeechChunk(
            3,
            "Alice",
            "Not synthesized yet.",
        )

        self.assertTrue(reader.emergency_stop())

        self.assertTrue(pending.cancelled())

    def test_emergency_stop_interrupts_playback_and_invalidates_guard(self):
        interrupt_speech = Mock(return_value=True)
        reader = self.create_reader(interrupt_speech=interrupt_speech)
        chunk = SpeechChunk(7, "Alice", "Currently playing.")
        reader.active_generation = 7
        reader.current_chunk = chunk

        self.assertTrue(reader.emergency_stop())

        interrupt_speech.assert_called_once_with()
        self.assertFalse(reader.wait_until_playable(chunk))

    def test_speech_jobs_are_bounded_and_pending_phrases_stay_separate(self):
        futures = [Future(), Future(), Future()]
        speech_executor = Mock()
        speech_executor.submit.side_effect = futures
        reader = self.create_reader(
            speech_executor=speech_executor,
            max_speech_jobs=2,
        )
        reader.active_generation = 1
        chunks = [
            SpeechChunk(1, "Alice", "One."),
            SpeechChunk(1, "Alice", "Two."),
            SpeechChunk(1, "Alice", "Three."),
            SpeechChunk(1, "Alice", "Four."),
        ]

        reader.speech.schedule(chunks)

        self.assertEqual(speech_executor.submit.call_count, 2)
        self.assertEqual(
            [c.text for c in tuple(reader.speech.waiting_locked())], ["Three.", "Four."]
        )
        self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 4)

        futures[0].set_result(None)

        self.assertEqual(speech_executor.submit.call_count, 3)
        self.assertEqual(
            [c.text for c in tuple(reader.speech.waiting_locked())], ["Four."]
        )
        self.assertEqual(speech_executor.submit.call_args.args[1].text, "Three.")

    def test_concurrent_speech_admission_preserves_queue_limit(self):
        speech_executor = Mock()
        speech_executor.submit.return_value = Future()
        reader = self.create_reader(
            speech_executor=speech_executor,
            max_speech_jobs=1,
        )
        reader.active_generation = 1
        first = SpeechChunk(1, "Alice", "First.")
        second = SpeechChunk(1, "Alice", "Second.")

        def submit(_prepare, chunk):
            self.assertFalse(reader.state_lock._is_owned())
            if chunk.text == first.text:
                reader.speech.schedule([second])
            return Future()

        speech_executor.submit.side_effect = submit
        reader.speech.schedule([first])

        self.assertEqual(speech_executor.submit.call_count, 1)
        self.assertEqual(
            [c.text for c in tuple(reader.speech.waiting_locked())], ["Second."]
        )

    def test_observed_dialog_is_reported_only_when_it_changes(self):
        dialog_observed = Mock()
        reader = self.create_reader(dialog_observed=dialog_observed)

        reader._report_observation("Alice", "Hello   world")
        reader._report_observation("Alice", "Hello world")
        reader._report_observation("Bob", "Goodbye")

        self.assertEqual(
            dialog_observed.call_args_list,
            [
                unittest.mock.call("Alice", "Hello world"),
                unittest.mock.call("Bob", "Goodbye"),
            ],
        )

    def test_observation_callback_can_replace_ocr_identity_before_tracking(self):
        dialog_observed = Mock(return_value=("Canonical", "Complete sentence."))
        reader = self.create_reader(dialog_observed=dialog_observed)

        first = reader._report_observation("OCR name", "Complete sentnce.")
        repeated = reader._report_observation("OCR name", "Complete sentnce.")

        self.assertEqual(first, ("Canonical", "Complete sentence."))
        self.assertEqual(repeated, first)
        dialog_observed.assert_called_once_with("OCR name", "Complete sentnce.")

    def test_observation_callback_preserves_canonical_route(self):
        canonical = CanonicalDialogRoute("Bea", "Canonical line.")
        dialog_observed = Mock(return_value=canonical)
        reader = self.create_reader(dialog_observed=dialog_observed)

        self.assertEqual(
            reader._report_observation("OCR name", "Wrong line."), canonical
        )
        self.assertEqual(
            reader._report_observation("OCR name", "Wrong line."), canonical
        )
        dialog_observed.assert_called_once_with("OCR name", "Wrong line.")

    def test_failed_route_is_retried_without_reusing_the_previous_decision(self):
        old = ("Alice", "First decision.")
        new = ("Bob", "Next decision.")
        route = Mock(side_effect=[old, RuntimeError("routing failed"), new])
        reader = self.create_reader(dialog_observed=route)
        self.assertEqual(reader._report_observation("OCR", "First"), old)

        with self.assertRaisesRegex(RuntimeError, "routing failed"):
            reader._report_observation("OCR", "Next")

        self.assertEqual(reader._report_observation("OCR", "Next"), new)
        self.assertEqual(reader._report_observation("OCR", "Next"), new)
        self.assertEqual(
            route.call_args_list,
            [call("OCR", "First"), call("OCR", "Next"), call("OCR", "Next")],
        )

    def test_rejected_clear_does_not_authorize_raw_ocr_on_return(self):
        route = Mock(side_effect=[("Alice", "First."), False, False])
        reader = self.create_reader(dialog_observed=route)
        reader._report_observation("OCR", "Same")

        self.assertIsNone(reader._report_observation(None, ""))
        self.assertIsNone(reader._report_observation("OCR", "Same"))
        route.assert_called_with("OCR", "Same")

    def test_rejected_observation_has_no_tracker_identity(self):
        reader = self.create_reader(dialog_observed=Mock(return_value=False))

        self.assertIsNone(reader._report_observation("OCR name", "Unsafe guess."))

    def test_clearing_dialog_reports_session_boundary_once(self):
        dialog_observed = Mock()
        reader = self.create_reader(dialog_observed=dialog_observed)
        reader._report_observation("Alice", "Hello")

        reader._report_observation(None, "")
        reader._report_observation(None, "")

        self.assertEqual(
            dialog_observed.call_args_list,
            [
                unittest.mock.call("Alice", "Hello"),
                unittest.mock.call("Narrator", ""),
            ],
        )

    def test_rejected_empty_transition_keeps_previous_observation(self):
        dialog_observed = Mock(side_effect=[True, False, False])
        reader = self.create_reader(dialog_observed=dialog_observed)
        reader._report_observation("Alice", "Hello")

        first_empty = reader._report_observation(None, "")
        second_empty = reader._report_observation(None, "")

        self.assertIsNone(first_empty)
        self.assertIsNone(second_empty)
        self.assertEqual(reader.last_observation, ("Alice", "Hello"))
        self.assertEqual(
            dialog_observed.call_args_list,
            [
                unittest.mock.call("Alice", "Hello"),
                unittest.mock.call("Narrator", ""),
                unittest.mock.call("Narrator", ""),
            ],
        )

    def test_unfocused_game_skips_capture_and_reports_adaptive_interval(self):
        stop_event = Mock()
        stop_event.is_set.side_effect = [False, True]
        capture_state_changed = Mock()
        capture_frame = Mock()
        reader = self.create_reader(
            capture_frame=capture_frame,
            focus_probe=Mock(return_value=False),
            capture_state_changed=capture_state_changed,
        )

        reader._run_capture(stop_event)

        capture_frame.assert_not_called()
        capture_state_changed.assert_called_once_with(False, 0.0025)
        stop_event.wait.assert_called_once_with(0.0025)

    def test_initial_focus_wait_prepares_layout_before_the_first_focused_frame(self):
        stop = Event()
        calls = []
        focus = iter((False, False, True))

        def capture():
            calls.append("capture")
            stop.set()
            return "frame"

        reader = self.create_reader(
            capture_frame=capture,
            focus_probe=lambda: next(focus),
            capture_state_changed=lambda focused, _: calls.append(focused),
            prepare_layout=lambda event: calls.append(event),
        )
        reader._run_capture(stop)
        self.assertEqual(calls, [False, stop, False, "capture", True])

    def test_stop_during_layout_preparation_never_captures(self):
        reader = self.create_reader(
            focus_probe=Mock(return_value=False), prepare_layout=Event.set
        )
        reader._run_capture(reader.stop_event)
        reader.capture_frame.assert_not_called()
        reader.focus_probe.assert_called_once()

    def test_end_of_capture_flushes_only_the_final_layout_tracker(self):
        end = Event()
        first, last = IncrementalDialogTracker(), IncrementalDialogTracker()
        first.flush = Mock(return_value=[])
        last.flush = Mock(return_value=[])
        reader = self.create_reader(tracker_factory=Mock(side_effect=[first, last]))
        reader.report_error.side_effect = lambda _: end.set()
        reader.frames.latest = FrameSnapshot(
            SimpleNamespace(layout_kind="dialogue"), version=1, visible=True
        )

        def hold_frame(*_args):
            if reader.frames.latest.version == 1:
                with reader.pause_condition:
                    reader.frames.publish_locked(
                        SimpleNamespace(layout_kind="caption"),
                        fingerprint=None,
                        captured_at=monotonic(),
                        visible=True,
                        complete=True,
                    )
            else:
                end.set()
            return False

        reader.dialog_observed = hold_frame
        reader.speech.schedule_tracked = Mock()
        reader._run_ocr(end)

        reader.report_error.assert_not_called()
        first.flush.assert_not_called()
        last.flush.assert_called_once_with()
        reader.speech.schedule_tracked.assert_called_once_with(last, [])

    def test_ocr_worker_prepares_before_waiting_for_capture(self):
        prepare = Mock()

        def create_tracker(**options):
            prepare.assert_called_once_with(reader.stop_event)
            return IncrementalDialogTracker(**options)

        factory = Mock(side_effect=create_tracker)
        reader = self.create_reader(prepare_ocr=prepare, tracker_factory=factory)
        reader.stop_event.set()
        reader._run_ocr(reader.stop_event)
        factory.assert_called_once()

    def test_capture_state_callback_failure_does_not_stop_capture(self):
        stop_event = Event()
        failure = RuntimeError("capture status failed")
        capture_state_changed = Mock(side_effect=[failure, None])
        capture_frame = Mock(side_effect=lambda: (stop_event.set(), "next frame")[1])
        report_error = Mock()
        reader = self.create_reader(
            capture_frame=capture_frame,
            capture_state_changed=capture_state_changed,
            focus_probe=Mock(side_effect=[False, True]),
            report_error=report_error,
        )
        with patch.object(stop_event, "wait"):
            reader._run_capture(stop_event)
        capture_frame.assert_called_once_with()
        self.assertEqual(capture_state_changed.call_count, 2)
        report_error.assert_called_once_with(failure)

    def test_capture_continues_while_speech_is_active(self):
        stop_event = Event()
        capture_frame = Mock(side_effect=lambda: (stop_event.set(), "next frame")[1])
        reader = self.create_reader(capture_frame=capture_frame, interval_seconds=0.2)
        chunk = reader.current_chunk = SpeechChunk(1, "Alice", "Speaking now.")
        reader._run_capture(stop_event)
        capture_frame.assert_called_once_with()
        self.assertIs(reader.current_chunk, chunk)

    def test_capture_skips_cancelled_caption_and_reports_capture_failure(self):
        failure = ScreenCaptureError("Window unavailable")
        capture_frame = Mock(
            side_effect=[
                OCRPreviewCancelled("Story caption selection cancelled"),
                failure,
                "current frame",
            ]
        )

        def stop_after_frame(_focused, _interval):
            if reader.frames.processed_version:
                reader.stop()

        with (
            ThreadPoolExecutor(max_workers=1) as capture,
            ThreadPoolExecutor(max_workers=1) as ocr,
        ):
            reader = self.create_reader(
                capture_executor=capture,
                ocr_executor=ocr,
                capture_frame=capture_frame,
                capture_state_changed=stop_after_frame,
            )
            reader.start()
            try:
                reader.wait(timeout_seconds=2)
            finally:
                reader.stop()
        reader.report_error.assert_called_once_with(failure)
        reader.recognize_frame.assert_called_once_with("current frame")
        self.assertEqual(reader.pipeline.snapshot().captured_frames, 1)

    def test_capture_waits_for_ocr_and_full_admission_before_next_frame(self):
        operations = []
        captured = []

        def capture_frame():
            frame = len(captured) + 1
            captured.append(frame)
            operations.append(("capture", frame))
            return frame

        def recognize_frame(frame):
            operations.append(("ocr", frame))
            return "Alice", f"Line {frame}."

        def observe(_character, text, *, focused=True):
            frame = int(text.split()[1].rstrip("."))
            self.assertEqual(len(captured), frame)
            operations.append(("admission", frame))
            if frame == 3:
                reader.stop_event.set()
            return 0

        from types import SimpleNamespace

        with (
            ThreadPoolExecutor(max_workers=1) as capture,
            ThreadPoolExecutor(max_workers=1) as ocr,
        ):
            reader = self.create_reader(
                capture_executor=capture,
                ocr_executor=ocr,
                capture_frame=capture_frame,
                recognize_frame=recognize_frame,
                frame_fingerprint=lambda _frame: "same animated dialogue",
                adaptive_policy_factory=lambda **_options: SimpleNamespace(
                    observe=observe
                ),
            )
            reader.start()
            reader.wait(timeout_seconds=2)

        self.assertEqual(
            operations,
            [
                (stage, frame)
                for frame in (1, 2, 3)
                for stage in ("capture", "ocr", "admission")
            ],
        )
        self.assertEqual(reader.pipeline.snapshot().replaced_frames, 0)
        self.assertEqual(reader.pipeline.snapshot().recognized_frames, 3)

    def test_ocr_failure_releases_capture_handoff_for_next_cycle(self):
        from types import SimpleNamespace

        captured, errors = [], []
        failure = RuntimeError("OCR failed")

        def capture_frame():
            frame = len(captured) + 1
            captured.append(frame)
            return frame

        def recognize_frame(frame):
            if frame == 1:
                raise failure
            return "Alice", "Recovered line."

        def observe(*_args, **_options):
            reader.stop_event.set()
            return 0

        with (
            ThreadPoolExecutor(max_workers=1) as capture,
            ThreadPoolExecutor(max_workers=1) as ocr,
        ):
            reader = self.create_reader(
                capture_executor=capture,
                ocr_executor=ocr,
                capture_frame=capture_frame,
                recognize_frame=recognize_frame,
                report_error=errors.append,
                adaptive_policy_factory=lambda **_options: SimpleNamespace(
                    observe=observe
                ),
            )
            reader.start()
            reader.wait(timeout_seconds=1)
        self.assertEqual(captured, [1, 2])
        self.assertEqual(errors, [failure])
        self.assertEqual(reader.frames.processed_version, 2)
        self.assertEqual(reader.pipeline.snapshot().recognized_frames, 1)

    def test_ocr_drops_frame_replaced_during_recognition(self):
        stop_event = Event()
        tracker = Mock(generation=0, character=None, latest_text="")
        tracker.observe.return_value = []
        tracker.flush.return_value = []
        tracker.is_idle_complete.return_value = False
        reader = None

        def recognize(frame):
            if frame == "old":
                with reader.pause_condition:
                    reader.frames.publish_locked(
                        "new",
                        fingerprint="new",
                        captured_at=None,
                        visible=True,
                        complete=False,
                    )
                    reader.pause_condition.notify_all()
            else:
                stop_event.set()
            return "Alice", frame

        reader = self.create_reader(
            recognize_frame=recognize,
            tracker_factory=Mock(return_value=tracker),
        )
        with reader.pause_condition:
            reader.frames.latest = FrameSnapshot(
                "old", fingerprint="old", visible=True, version=1
            )

        reader._run_ocr(stop_event)

        self.assertEqual(tracker.observe.call_args_list, [call("Alice", "new")])

    def test_explicit_enqueue_survives_old_ocr_generation_and_next_dialog_advances(
        self,
    ):
        stop_event = Event()
        tracker = IncrementalDialogTracker()
        tracker.observe_canonical("Alice", "Old line.", "old")
        speech_executor = QueuedExecutor()
        survived_old_ocr = []
        reader = None

        def resolve_line(character, _text):
            if character == "Alice":
                reader.enqueue("Alice", "Selected line.", line_id="old")
                with reader.pause_condition:
                    reader.frames.publish_locked(
                        "next",
                        fingerprint="next",
                        captured_at=None,
                        visible=True,
                        complete=False,
                    )
                    reader.pause_condition.notify_all()
                return "old"
            survived_old_ocr.append(not speech_executor.jobs[0][0].cancelled())
            stop_event.set()
            return "next"

        reader = self.create_reader(
            recognize_frame=lambda frame: (
                ("Alice", "Old line.") if frame == "old" else ("Bob", "Next line.")
            ),
            line_id_resolver=resolve_line,
            tracker_factory=lambda **_options: tracker,
            speech_executor=speech_executor,
        )
        reader.active_generation = 1
        with reader.pause_condition:
            reader.frames.latest = FrameSnapshot(
                "old", fingerprint="old", visible=True, version=1
            )

        reader._run_ocr(stop_event)

        self.assertEqual(reader.active_generation, 3)
        self.assertEqual(
            [arguments[0] for _future, _function, arguments in speech_executor.jobs],
            [
                SpeechChunk(2, "Alice", "Selected line.", line_id="old"),
                SpeechChunk(3, "Bob", "Next line.", ordinal=1, line_id="next"),
            ],
        )
        self.assertEqual(survived_old_ocr, [True])

    def test_fresh_advance_request_skips_one_wait_then_pending_request_keeps_cadence(
        self,
    ):
        clock = FakeClock()
        clock.now = 10
        stop_event = Event()
        captures, waits = [], []

        def capture():
            captures.append(clock.now)
            clock.advance(0.05)
            if len(captures) > 2:
                stop_event.set()
            return "unchanged dialogue"

        reader = self.create_reader(capture_frame=capture, interval_seconds=0.2)
        reader.next_capture_interval = 0.6

        def wait(timeout):
            waits.append(timeout)
            if reader.frames.processed_version < reader.frames.latest.version:
                clock.advance(0.15)
                reader.frames.processed_version = reader.frames.latest.version
                if len(captures) == 1:
                    reader.advance.frame_request = FrameRequest(
                        1, clock.now, reader.frames.routed.frame
                    )
            else:
                stop_event.set()

        reader.capture_state_changed = lambda *_: clock.advance(0.001)
        with (
            patch("vntts.reading.live.monotonic", clock),
            patch.object(reader.pause_condition, "wait", side_effect=wait),
        ):
            reader._run_capture(stop_event)
        self.assertEqual(len(captures), 2)
        self.assertEqual(len(waits), 3)
        self.assertAlmostEqual(waits[-1], 0.399)

    def test_capture_interval_includes_ocr_cycle_time_independent_of_pixels(self):
        for previous, current, visible in (
            ("same", "same", True),
            ("old", "new", True),
            ("old", "new", False),
        ):
            with self.subTest(previous=previous, current=current, visible=visible):
                stop_event = Event()
                clock = FakeClock()
                waits = []

                def capture():
                    clock.advance(0.05)
                    return current

                reader = self.create_reader(
                    interval_seconds=0.2,
                    capture_frame=capture,
                    frame_fingerprint=lambda frame: frame,
                    frame_presence=lambda _frame: visible,
                )
                reader.frames.latest = FrameSnapshot(fingerprint=previous)
                reader.next_capture_interval = 0.6

                def wait(timeout):
                    waits.append(timeout)
                    if reader.frames.processed_version < reader.frames.latest.version:
                        clock.advance(0.15)
                        reader.frames.processed_version = reader.frames.latest.version
                    else:
                        stop_event.set()

                with (
                    patch("vntts.reading.live.monotonic", clock),
                    patch.object(reader.pause_condition, "wait", side_effect=wait),
                ):
                    reader._run_capture(stop_event)
                self.assertEqual(len(waits), 2)
                self.assertAlmostEqual(waits[0], 0.2)
                self.assertAlmostEqual(waits[1], 0.4)

    def test_split_ocr_recognizes_unchanged_frames_before_and_after_auto_advance(self):
        stop_event = Event()
        first_observed = Event()
        second_observed = Event()

        class Tracker:
            generation = 1
            character = None
            latest_text = ""
            canonical_line_id = None

            def __init__(self):
                self.observations = 0

            def record_observation(self, _character, _text, _observed_at):
                pass

            def expect_new_dialog(self):
                pass

            def observe(self, _character, _text):
                self.observations += 1
                if self.observations == 1:
                    first_observed.set()
                elif self.observations == 2:
                    second_observed.set()
                else:
                    stop_event.set()
                return []

            def flush(self):
                return []

            def is_idle_complete(self):
                return False

        recognize_frame = Mock(return_value=("Alice", "Unchanged text."))
        reader = self.create_reader(
            ocr_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=recognize_frame,
            frame_fingerprint=Mock(),
            tracker_factory=Tracker,
        )
        worker = Thread(target=reader._run_ocr, args=(stop_event,))
        worker.start()
        with reader.pause_condition:
            reader.frames.publish_locked(
                "frame one",
                fingerprint="same text",
                captured_at=None,
                visible=True,
                complete=False,
            )
            reader.pause_condition.notify_all()
        self.assertTrue(first_observed.wait(timeout=1))
        with reader.pause_condition:
            reader.frames.publish_locked(
                "frame two with animated background",
                fingerprint="same text",
                captured_at=None,
                visible=True,
                complete=False,
            )
            reader.pause_condition.notify_all()
        self.assertTrue(second_observed.wait(timeout=1))
        with reader.pause_condition:
            reader.advance.pending = PendingAdvance(reader.active_generation)
            reader.frames.publish_locked(
                "first frame after auto advance",
                fingerprint="same text",
                captured_at=None,
                visible=True,
                complete=False,
            )
            reader.pause_condition.notify_all()
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(
            recognize_frame.call_args_list,
            [
                unittest.mock.call("frame one"),
                unittest.mock.call("frame two with animated background"),
                unittest.mock.call("first frame after auto advance"),
            ],
        )
        metrics = reader.pipeline.snapshot()
        self.assertEqual(metrics.recognized_frames, 3)
        self.assertEqual(metrics.reused_frames, 0)


if __name__ == "__main__":
    unittest.main()

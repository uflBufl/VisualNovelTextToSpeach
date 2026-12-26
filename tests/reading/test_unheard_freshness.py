import unittest
from dataclasses import replace
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

from tests.reading.test_live import FakeClock, QueuedExecutor
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.tracking import IncrementalDialogTracker


class LiveUnheardFreshnessTest(unittest.TestCase):
    raw = "The damaged story has missng words."
    canonical = "The complete story has the missing words."

    def harness(self, *, qualify_before=False, barrier=None, rewrite=False):
        clock = FakeClock()
        tracker = IncrementalDialogTracker(
            clock=clock,
            complete_dialogue_only=True,
            stability_frames=1,
            idle_flush_seconds=0,
        )
        tracker.observe("Narrator", self.raw)
        initial = tracker.observe("Narrator", self.raw)
        self.assertEqual(len(initial), 1)
        context = {"focused": True, "owner": "owner"}
        executor = QueuedExecutor()
        errors = []
        recognized = RecognizedDialog("Narrator", self.canonical, "canonical")
        recognize = Mock(return_value=recognized)
        observe = Mock(return_value=0)

        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=executor,
            playback_executor=QueuedExecutor(),
            capture_frame=Mock(),
            recognize_frame=recognize,
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=errors.append,
            focus_probe=lambda: context["focused"],
            stable_frame_owner=lambda: context["owner"],
            frame_equivalent=lambda first, second: first == second,
            dialog_observed=(lambda *_args: ("Narrator", "Different dialogue."))
            if rewrite
            else None,
            tracker_factory=lambda **_options: tracker,
            adaptive_policy_factory=lambda **_options: SimpleNamespace(observe=observe),
            auto_advance=lambda: False,
        )
        reader.active_generation = tracker.generation
        reader.frames.latest = FrameSnapshot(
            "canonical frame", fingerprint="canonical glyphs", visible=True, version=1
        )
        reader.speech.schedule(initial)
        candidate = reader.speech.accepted[initial[0].playback_id]
        if qualify_before:
            self.assertTrue(reader.speech.corrections.allow_replacement(candidate))
        loop_stop = Event()
        worker = Thread(target=reader.ocr.run, args=(loop_stop,), daemon=True)
        worker.start()
        try:
            self.wait_for_frame(reader, 1)
            if not qualify_before:
                self.assertTrue(reader.speech.corrections.allow_replacement(candidate))
            self.mutate_barrier(reader, context, barrier)
            if barrier is not None:
                recognize.return_value = ("Narrator", self.canonical)
            self.push_frame(reader, 2)
            if barrier is None and not rewrite:
                self.push_frame(reader, 3)
        finally:
            loop_stop.set()
            with reader.pause_condition:
                reader.pause_condition.notify_all()
            worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertLessEqual(observe.call_count, 3)
        self.assertEqual(errors, [])
        queued = [arguments[0] for _, _, arguments in executor.jobs]
        return reader, tracker, recognize, queued

    def mutate_barrier(self, reader, context, barrier):
        if barrier == "invalidation":
            reader.invalidate_observation()
        elif barrier == "run":
            reader.run_id = "another-run"
        elif barrier == "frame":
            reader.frames.latest = replace(
                reader.frames.latest,
                frame="different frame",
                fingerprint="different glyphs",
            )
        elif barrier == "owner":
            context["owner"] = "another-owner"
        elif barrier == "focus":
            context["focused"] = False
        elif barrier == "stop":
            reader.stop_event.set()
        elif barrier == "pause":
            reader.playback_pause.set_paused(True)

    def push_frame(self, reader, version):
        with reader.pause_condition:
            reader.frames.latest = replace(reader.frames.latest, version=version)
            reader.pause_condition.notify_all()
        self.wait_for_frame(reader, version)

    def wait_for_frame(self, reader, version):
        # Paused and stopped readers consume a publication without running OCR.
        with reader.pause_condition:
            self.assertTrue(
                reader.pause_condition.wait_for(
                    lambda: reader.frames.processed_version >= version, timeout=2
                ),
                f"OCR worker did not handle frame {version}",
            )

    def test_fresh_canonical_ocr_can_replace_late_qualified_candidate_once(self):
        reader, tracker, recognize, queued = self.harness()
        canonical = [chunk for chunk in queued if chunk.line_id == "canonical"]
        self.assertEqual(len(canonical), 1)
        self.assertEqual(canonical[0].text, self.canonical)
        self.assertEqual(tracker.canonical_line_id, "canonical")
        self.assertEqual(reader.active_generation, canonical[0].generation)
        self.assertGreaterEqual(recognize.call_count, 2)

    def test_context_barriers_do_not_reuse_previous_canonical_authority(self):
        for barrier in (
            "invalidation",
            "run",
            "frame",
            "owner",
            "focus",
            "stop",
            "pause",
        ):
            with self.subTest(barrier=barrier):
                _, tracker, recognize, queued = self.harness(barrier=barrier)
                self.assertEqual([chunk for chunk in queued if chunk.line_id], [])
                self.assertIsNone(tracker.canonical_line_id)
                self.assertEqual(
                    recognize.call_count, 1 if barrier in ("stop", "pause") else 2
                )

    def test_callback_rewrite_does_not_reuse_canonical_identity(self):
        _, tracker, _, queued = self.harness(qualify_before=True, rewrite=True)
        self.assertEqual([chunk for chunk in queued if chunk.line_id], [])
        self.assertIsNone(tracker.canonical_line_id)

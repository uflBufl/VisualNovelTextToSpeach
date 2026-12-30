import unittest
from dataclasses import replace
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from PIL import Image

from tests.reading.test_live import QueuedExecutor
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.capture.provenance import CaptureProvenance
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.documents import PageLine
from vntts.reading.frames import FrameContext
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.worker import OCRFrameConsumer
from vntts.reading.observation import ReadingObservation
from vntts.reading.tracking import IncrementalDialogTracker
from vntts.settings import AppSettings
from vntts.speech.contracts import SpeechBackendCapabilities


def page(*lines: str) -> ReadingObservation:
    return ReadingObservation(
        layout_id="example-page",
        layout_kind="page",
        navigation_allowed=False,
        page_lines=tuple(
            PageLine(line, 0.1 * (index + 1), 0.05) for index, line in enumerate(lines)
        ),
    )


def captured_page(
    text: str,
    at: float,
    *,
    sequence: int = 1,
    session: str = "capture",
    prompt: bool = False,
) -> CapturedDialogFrame:
    image = Image.new("RGB", (10, 10))
    return CapturedDialogFrame(
        image,
        0,
        layout_id="example-page",
        layout_kind="page",
        navigation_allowed=False,
        page_lines=(PageLine(text, 0.1, 0.05, continuation_marker=prompt),),
        provenance=CaptureProvenance(
            capture_id=f"request-{at}",
            run_id="run",
            started_monotonic=at,
            completed_monotonic=at,
            requested_window_title=None,
            window_id=1,
            window_title=None,
            owner_pid=2,
            window_bounds=None,
            capture_bounds=None,
            output_dimensions=image.size,
            success=True,
            session_id=session,
            frame_sequence=sequence,
            layout_epoch=1,
            # The worker may have acquired a static buffer well before the
            # first request that delivered it to the reader.
            acquired_monotonic=0.1,
        ),
    )


class PageQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.capture = QueuedExecutor()
        self.ocr = QueuedExecutor()
        self.speech = QueuedExecutor()
        self.playback = QueuedExecutor()
        self.played = []
        self.reader = LiveDialogReader(
            capture_executor=self.capture,
            ocr_executor=self.ocr,
            speech_executor=self.speech,
            playback_executor=self.playback,
            capture_frame=Mock(),
            recognize_frame=Mock(),
            ocr_purpose=Mock(return_value=None),
            prepare_chunk=lambda chunk: chunk.text,
            play_prepared=lambda chunk, prepared: self.played.append(chunk),
            report_error=Mock(),
            accept_chunk=Mock(return_value=None),
            reject_chunk=Mock(),
            frame_routed=Mock(),
            screen_observed=Mock(),
            dialog_observed=Mock(),
            line_id_resolver=Mock(),
            auto_advance=Mock(),
        )
        self.worker = OCRFrameConsumer(self.reader, IncrementalDialogTracker())

    def _consume(self, screen: object) -> None:
        self.reader.capture.publish(screen, None, stop_event=self.reader.stop_event)
        self.worker.consume_next(self.reader.stop_event)
        self.reader.report_error.assert_not_called()

    def _play_all(self) -> None:
        while self.speech.jobs or self.playback.jobs:
            for executor in (self.speech, self.playback):
                if executor.jobs:
                    work = executor.run_next()
                    if not work.cancelled():
                        work.result()

    def test_overlap_queues_only_new_text_after_blank_focus_and_pause(self) -> None:
        first = "The first sentence introduces the topic."
        second = "The shared sentence anchors the two views."
        third = "The last sentence supplies the conclusion."
        self._consume(page(first, second))
        self.assertFalse(self.speech.jobs)
        self._consume(page(first, second))

        self.reader.toggle_pause()
        self._consume(page(second, third))
        self._consume(page())
        self.reader.toggle_pause()
        self.reader.capture.focus_probe = Mock(return_value=False)
        self._consume(page(second, third))
        self.reader.capture.focus_probe = Mock(return_value=True)
        self._consume(page(second, third))
        self._consume(page(second, third))
        self._consume(page(first, second))
        self._consume(page(first, second))
        self._play_all()

        self.assertEqual([chunk.text for chunk in self.played], [first, second, third])
        self.assertTrue(all(chunk.character == "Narrator" for chunk in self.played))
        self.assertTrue(
            all(chunk.screen_page and not chunk.line_id for chunk in self.played)
        )
        self.reader.recognize_frame.assert_not_called()
        self.reader.ocr_purpose.assert_not_called()
        self.reader.dialog_observed.assert_not_called()
        self.reader.line_id_resolver.assert_not_called()
        self.reader.frame_routed.assert_not_called()
        self.reader.accept_chunk.assert_not_called()
        self.reader.advance.callback.assert_not_called()

    def _begin_prompted_tail(self) -> None:
        first = page('"We left.')
        opening = replace(
            first, page_lines=(replace(first.page_lines[0], continuation_marker=True),)
        )
        self._consume(opening)
        self._consume(opening)
        self._play_all()
        self._consume(captured_page('"We left. Night fell.', 1.0))

    def test_repeated_buffer_does_not_confirm_a_partial_first_reply(self) -> None:
        for at in (1.0, 1.1, 1.2):
            self._consume(captured_page('"Night fell.', at))
        self.assertFalse(self.speech.jobs)
        self._consume(captured_page('"Night fell."', 1.3, sequence=2, prompt=True))
        self._play_all()
        self.assertEqual([x.text for x in self.played], ['"Night fell."'])

    def test_generic_capture_preserves_buffer_identity(self) -> None:
        self._begin_prompted_tail()
        repeat = captured_page('"We left. Night fell.', 1.1)
        self._consume(SimpleNamespace(**vars(repeat)))
        self.assertFalse(self.speech.jobs)
        fresh = captured_page('"We left. Night fell.', 1.2, sequence=2)
        self._consume(SimpleNamespace(**vars(fresh)))
        self._play_all()
        self.assertEqual(self.played[-1].text, "Night fell.")

    def test_same_buffer_does_not_confirm_a_missing_closing_quote(self) -> None:
        self._begin_prompted_tail()
        for at in (1.1, 1.2):
            self._consume(captured_page('"We left. Night fell.', at))
        self.assertFalse(self.speech.jobs)
        final = captured_page('"We left. Night fell."', 1.3, sequence=2, prompt=True)
        self._consume(final)
        self._consume(final)
        self._play_all()
        self.assertEqual([x.text for x in self.played], ['"We left.', 'Night fell."'])

    def test_new_buffer_with_the_same_text_confirms_the_ending(self) -> None:
        self._begin_prompted_tail()
        self._consume(captured_page('"We left. Night fell.', 1.1, sequence=2))
        self._play_all()
        self.assertEqual(self.played[-1].text, "Night fell.")

    def test_reopened_source_can_reuse_a_sequence_number(self) -> None:
        self._begin_prompted_tail()
        self._consume(captured_page('"We left. Night fell.', 1.1, session="reopened"))
        self._play_all()
        self.assertEqual(self.played[-1].text, "Night fell.")

    def test_idle_page_with_a_hidden_prompt_can_reuse_a_static_buffer(self) -> None:
        self._begin_prompted_tail()
        for at in (1.1, 1.2):
            self._consume(captured_page('"We left. Night fell.', at))
        self.assertFalse(self.speech.jobs)
        self._consume(captured_page('"We left. Night fell.', 2.0))
        self._play_all()
        self.assertEqual([x.text for x in self.played], ['"We left.', "Night fell."])

    def test_stale_page_frame_cannot_commit_progress(self) -> None:
        screen = page("The text is only stable on two current captures.")
        self._consume(screen)
        observation = self.reader.screen_observed.call_args.args[0]
        self.assertEqual(observation.text, screen.page_lines[0].text)
        self.assertTrue(observation.is_active())
        self.reader.capture.publish(screen, None, stop_event=self.reader.stop_event)
        with self.reader.state_lock:
            context = FrameContext.capture_locked(self.reader)
        self.reader.capture.publish(page(), None, stop_event=self.reader.stop_event)
        self.worker._process(context, screen, None)
        self.assertFalse(self.speech.jobs)
        self.reader.screen_observed.assert_called_once()
        self._consume(screen)
        self.assertFalse(observation.is_active())
        self._play_all()
        self.assertEqual(
            [chunk.text for chunk in self.played], [screen.page_lines[0].text]
        )

    def test_marked_turn_keeps_queued_audio_and_never_advances(self) -> None:
        start = page("Look.")
        full = page("Look. The tide is turning.")
        full = replace(
            full, page_lines=(replace(full.page_lines[0], page_turn_marker=True),)
        )
        following = page("Boats drifted in the harbor.")
        for frame in (start, full, following, following, following):
            self._consume(frame)
        self._play_all()
        self.assertEqual(
            [chunk.text for chunk in self.played],
            ["Look.", "The tide is turning.", "Boats drifted in the harbor."],
        )
        self.reader.advance.callback.assert_not_called()

    def test_changing_page_layout_starts_a_different_document(self):
        page_a = page("A complete sentence.")
        page_b = replace(page_a, layout_id="another-document")
        for frame in (page_a, page_a, page_b, page_b):
            self._consume(frame)
        self._play_all()
        self.assertEqual(
            [chunk.text for chunk in self.played], ["A complete sentence."] * 2
        )

    def test_leaving_page_layout_resets_progress(self) -> None:
        screen = page("The same screen can open again.")
        self._consume(screen)
        self._consume(screen)
        self._consume(ReadingObservation(layout_id="choice", layout_kind="pending"))
        self._consume(screen)
        self._consume(screen)
        self._play_all()
        self.assertEqual(
            [chunk.text for chunk in self.played], [screen.page_lines[0].text] * 2
        )

    def test_stop_cancels_pending_page_and_restart_reads_fresh_capture(self) -> None:
        reader = self.reader
        screen = page("A new run starts at the currently visible text.")

        def start_run() -> Thread:
            self.assertTrue(reader.start())
            thread = Thread(target=self.ocr.run_next)
            thread.start()
            return thread

        def stop_run(thread: Thread) -> None:
            reader.emergency_stop()
            self.capture.run_next().result()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self._play_all()

        def consume_current() -> None:
            reader.capture.publish(screen, None, stop_event=reader.stop_event)
            with reader.pause_condition:
                self.assertTrue(
                    reader.pause_condition.wait_for(
                        lambda: not reader.frames.pending, timeout=2
                    )
                )

        thread = start_run()
        try:
            consume_current()
            consume_current()
            self.assertTrue(self.speech.jobs)
        finally:
            stop_run(thread)
        self.assertEqual(self.played, [])
        self.reader.reject_chunk.assert_not_called()

        thread = start_run()
        try:
            consume_current()
            consume_current()
            self._play_all()
            self.assertEqual(
                [chunk.text for chunk in self.played], [screen.page_lines[0].text]
            )
        finally:
            stop_run(thread)
        reader.report_error.assert_not_called()

    def test_retired_page_preserves_the_new_capture_and_generation(self) -> None:
        reader = self.reader
        previous = reader.frames.observed
        original = reader.run_id

        def fingerprint(_frame):
            reader.run_id = "restarted"
            return "old-page"

        def current():
            self.assertTrue(reader.state_lock._is_owned())
            return reader.run_id == original

        reader.capture.frame_fingerprint = fingerprint
        frame = page("A page from the previous window.")
        self.assertFalse(reader.capture.observe_one_shot(frame, current=current))
        self.assertFalse(reader.requests.enqueue_page(frame, current=current))
        self.assertIs(reader.frames.observed, previous)
        self.assertEqual(reader.active_generation, 0)
        self.assertFalse(reader.speech.accepted)

    def test_one_shot_uses_fifo_and_repeat_preserves_page_routing(self) -> None:
        texts = ("First page paragraph.", "Second page paragraph.")
        self.reader.stop_event.set()
        with patch(
            "vntts.reading.speech_queue.requests.frame_capture_evidence",
            return_value=("snapshot", 0.0),
        ):
            self.assertTrue(self.reader.requests.enqueue_page(page(*texts)))
        self._play_all()
        self.assertFalse(self.reader.speech.accepted)
        self.assertIsNone(self.reader.speech.admit(self.played[-1]))
        self.assertTrue(self.reader.repeat_last())
        self._play_all()

        self.assertEqual([chunk.text for chunk in self.played], [*texts, texts[-1]])
        self.assertTrue(all(chunk.capture_id == "snapshot" for chunk in self.played))
        self.assertTrue(
            all(chunk.screen_page and chunk.one_shot for chunk in self.played)
        )
        self.assertFalse(self.reader.speech.accepted)
        self.reader.accept_chunk.assert_not_called()

    def test_one_shot_recovers_interrupted_output_before_the_next_paragraph(self):
        reader = self.reader
        texts = ("First page paragraph.", "Second page paragraph.")
        reader.stop_event.set()

        def play(chunk, _prepared):
            self.played.append(chunk)
            if len(self.played) == 1:
                reader.mark_output_interrupted(chunk)
                return False
            return True

        reader.play_prepared = play
        self.assertTrue(reader.requests.enqueue_page(page(*texts)))
        while self.speech.jobs:
            self.speech.run_next().result()
        self.playback.run_next().result()

        self.assertTrue(reader.runtime_control_snapshot()["output_interrupted"])
        self.assertEqual([chunk.text for chunk in self.played], [texts[0]])
        self.assertTrue(reader.controls.resume(lambda: True, interrupted_only=True))
        self._play_all()
        self.assertEqual([chunk.text for chunk in self.played], [texts[0], *texts])
        self.assertTrue(self.played[1].explicit_replay)
        self.assertTrue(self.played[1].screen_page)
        reader.report_error.assert_not_called()

    def test_page_audio_bypasses_story_and_announcements_during_live_sequence(
        self,
    ) -> None:
        app = AppController(AppSettings())
        app.live_reader = self.reader
        app.status_handler = Mock()
        self.reader.prepare_chunk = app.audio_routing.prepare_chunk
        self.reader.play_prepared = app.dialogue_playback.play
        backend = Mock(
            spec=["name", "capabilities", "prepare_playback", "play_prepared"]
        )
        backend.name = "pocket-tts"
        backend.capabilities = SpeechBackendCapabilities(False, False, True)
        backend.prepare_playback.return_value = PreparedPlayback(
            object(), None, None, None, "live:pocket-tts"
        )
        backend.play_prepared.return_value = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 1.0
        )
        wrapped = GeneratedAudioFallbackBackend(backend, None, app.dialogue_matcher)
        text = "Page text identical to a *possible story line*."

        for configured in (backend, wrapped):
            with self.subTest(backend=configured.name):
                app.speech_backend = configured
                with (
                    patch.object(app.navigation, "audio_active", return_value=True),
                    patch.object(wrapped, "prepare_route") as story_route,
                    patch.object(app.audio_routing, "materialize_route") as materialize,
                    patch.object(app.navigation.playback, "begin") as story_playback,
                    patch.object(
                        app.audio_diagnostics, "_resolve_trace_line"
                    ) as trace_lookup,
                    patch.object(app.speaker_announcements, "prepare") as announce,
                ):
                    self.assertTrue(self.reader.requests.enqueue_page(page(text)))
                    self._play_all()
                    story_route.assert_not_called()
                    materialize.assert_not_called()
                    story_playback.assert_not_called()
                    trace_lookup.assert_not_called()
                    announce.assert_not_called()
        self.reader.report_error.assert_not_called()
        self.assertEqual(
            backend.prepare_playback.call_args_list, [call("Narrator", text)] * 2
        )
        self.assertEqual(backend.play_prepared.call_count, 2)

    def test_page_mode_releases_the_catalog_and_keeps_the_live_backend(self) -> None:
        app = AppController(
            AppSettings(read_screen_pages=True, game_window_title="Example reader")
        )
        backend = Mock()
        app.speech_backend = GeneratedAudioFallbackBackend(
            backend, None, app.dialogue_matcher
        )
        app.prepared_audio.current = Mock()
        with patch.object(app.prepared_audio, "_discover") as discover:
            self.assertFalse(app.audio_routing.configure_backend())
            app.prepared_audio.refresh(force=True)

        discover.assert_not_called()
        self.assertIs(app.speech_backend, backend)
        self.assertFalse(app.prepared_audio.active)


if __name__ == "__main__":
    unittest.main()

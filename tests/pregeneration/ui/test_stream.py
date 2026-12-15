"""Fish GGUF foreground playback uses the live PCM and caches the validated clip."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import MagicMock, Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QObject, QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from shiboken6 import isValid  # noqa: E402

from tests.pregeneration.job_fixtures import ambiguous_fixture  # noqa: E402
from vntts.pregeneration.playback.audition import (
    VoiceAuditionPreviewService,  # noqa: E402
)
from vntts.pregeneration.playback.coordinator import (
    VoiceAuditionCoordinator,  # noqa: E402
)
from vntts.pregeneration.ui.audition import VoiceAuditionPanel  # noqa: E402
from vntts.pregeneration.ui.voice_preview import StoryVoicePreview  # noqa: E402
from vntts.speech.backends.fish.model import (  # noqa: E402
    MODEL_GGUF,
    MODEL_GGUF_IDENTITY,
)


class StreamingPreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        plan, self.group, _ = ambiguous_fixture(root)
        self.plan = replace(
            plan, synthesis_backend="fish-s2-pro", synthesis_model=MODEL_GGUF_IDENTITY
        )
        self.source = self.group.candidates[0].source_id
        self.prefix = Event()
        self.resume = Event()
        self.cancelled = Event()
        self.draining = Event()
        self.drained = Event()
        self.samples = np.linspace(3200, 9600, 44100, dtype="<i2")
        self.pcm = self.samples.astype(np.float32) / 32768
        self.enterContext(
            patch(
                "vntts.speech.backends.fish.gguf_backend.is_windows_x64",
                return_value=True,
            )
        )
        self.enterContext(
            patch("vntts.speech.backends.fish.gguf_backend.fish_gguf_paths")
        )
        self.server = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_backend.FishServer")
        ).return_value
        self.server.process = None

        def chunks(body, *, streaming, cancelled, queue_id_sha256=None):
            self.assertIsNone(queue_id_sha256)
            self.assertTrue(streaming)
            yield self.samples[:3528].tobytes()
            yield self.samples[3528:7056].tobytes()
            self.prefix.set()
            while not self.resume.wait(0.01):
                if cancelled():
                    self.cancelled.set()
                    return
            yield self.samples[7056:].tobytes()

        self.server.render.side_effect = chunks
        self.output = MagicMock()
        self.output.__enter__.return_value = self.output

        def drain(*_args):
            self.draining.set()
            self.assertTrue(self.drained.wait(5))

        self.output.__exit__.side_effect = drain
        self.output.abort.side_effect = self.drained.set
        self.audio = self.enterContext(
            patch("vntts.pregeneration.playback.stream.resolve_audio_output")
        )
        self.audio.return_value.OutputStream.return_value = self.output
        self.player = Mock()
        self.service = VoiceAuditionPreviewService(root / "previews")
        self.owner = VoiceAuditionCoordinator(self.service)
        self.addCleanup(self.owner.close)

    def _finish_workers(self, parent):
        # Keep the Qt parent alive through shutdown and queued worker results.
        self.resume.set()
        self.drained.set()
        self.assertTrue(QThreadPool.globalInstance().waitForDone(5000))
        self.app.processEvents()
        parent.deleteLater()
        self.app.sendPostedEvents(parent, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(parent))

    def wait(self, condition):
        deadline = monotonic() + 5
        while not condition():
            self.assertLess(monotonic(), deadline)
            self.app.processEvents()
            sleep(0.002)

    def panel(self):
        panel = VoiceAuditionPanel(
            Mock(), preview_service=self.owner.session(), player=self.player
        )
        self.addCleanup(self._finish_workers, panel)
        self.addCleanup(panel.shutdown)
        panel.start(self.plan, group_id=self.group.group_id)
        return panel

    def story_preview(self):
        parent = QObject()
        story = StoryVoicePreview(self.owner.session(), parent, player=self.player)
        self.addCleanup(self._finish_workers, parent)
        self.addCleanup(story.close)
        return story

    def test_voice_preview_starts_before_render_ends_then_drains_and_replays_cache(
        self,
    ):
        panel = self.panel()
        panel.playback_guard = Mock()
        panel.play_a()
        self.wait(lambda: panel.a_play.property("playbackState") == "playing")
        self.assertTrue(panel.preview_runner.active)
        self.assertTrue(self.server.render.call_args.kwargs["streaming"])
        panel.playback_guard.assert_called_once()
        np.testing.assert_array_equal(
            self.output.write.call_args.args[0][:, 0], self.pcm[:7056]
        )
        self.resume.set()
        self.wait(self.draining.is_set)
        self.assertFalse(panel.preview_runner.active)
        self.assertEqual(panel.a_play.property("playbackState"), "playing")
        self.player.play_bytes.assert_not_called()
        self.output.abort.assert_not_called()
        np.testing.assert_array_equal(
            np.concatenate(
                [call.args[0][:, 0] for call in self.output.write.call_args_list]
            ),
            self.pcm,
        )
        self.drained.set()
        self.wait(lambda: panel.a_play.property("playbackState") == "idle")
        panel.play_a()
        self.player.play_bytes.assert_called_once()
        self.server.render.assert_called_once()
        backend = self.service.backend
        with self.service.reserve_generation_backend("fish-s2-pro") as handoff:
            self.assertIsNotNone(backend)
            self.assertIs(handoff.worker, backend)
            self.assertIsNone(self.service.backend)

    def test_story_click_joins_automatic_render_and_stop_aborts_the_drain(self):
        story = self.story_preview()
        request = (
            replace(self.plan, synthesis_model=MODEL_GGUF),
            self.group,
            self.source,
            "Hello.",
        )
        story.prepare([request])
        self.wait(self.prefix.is_set)
        self.audio.assert_not_called()
        story.play(*request)
        self.wait(lambda: story.state == "playing")
        self.assertTrue(story.runner.active)
        np.testing.assert_array_equal(
            self.output.write.call_args.args[0][:, 0], self.pcm[:7056]
        )
        self.resume.set()
        self.wait(self.draining.is_set)
        self.assertTrue(story.active)
        story.stop(explicit=True)
        self.output.abort.assert_called_once()
        self.assertFalse(story.active)
        self.player.play_bytes.assert_not_called()
        self.server.render.assert_called_once()

    def test_short_story_preview_flushes_partial_start_buffer_once(self):
        story = self.story_preview()
        self.samples = self.samples[:4410]
        self.resume.set()
        self.drained.set()
        story.play(self.plan, self.group, self.source, "Hi.")
        self.wait(lambda: not story.active)
        self.output.write.assert_called_once()
        np.testing.assert_array_equal(
            self.output.write.call_args.args[0][:, 0], self.pcm[:4410]
        )
        self.player.play_bytes.assert_not_called()

    def test_explicit_stop_cancels_render_and_blocks_late_audio(self):
        panel = self.panel()
        panel.play_a()
        self.wait(lambda: panel.a_play.property("playbackState") == "playing")
        panel.play_a()
        self.wait(self.cancelled.is_set)
        self.wait(lambda: not panel.preview_runner.active)
        self.assertEqual(panel.a_play.property("playbackState"), "idle")
        self.output.abort.assert_called_once()
        self.player.play_bytes.assert_not_called()
        self.assertFalse(list(self.service.root.glob("*.wav")))

    def test_editing_text_stops_current_voice_and_ignores_its_late_result(self):
        panel = self.panel()
        saved = replace(self.group, source_id=self.source)
        guard = Mock()
        panel.set_current_voice(
            replace(self.plan, groups=(saved,)), "Current voice", playback_guard=guard
        )
        panel.play_current()
        self.wait(lambda: panel.current_play.property("playbackState") == "playing")
        guard.assert_called_once()
        panel.preview_text.setPlainText("New text.")
        self.output.abort.assert_called_once()
        self.resume.set()
        self.wait(lambda: not panel.preview_runner.active)
        self.assertEqual(panel.current_play.property("playbackState"), "idle")
        self.player.play_bytes.assert_not_called()

    def test_changed_voice_is_rejected_before_first_write(self):
        panel = self.panel()
        panel.playback_guard = Mock(side_effect=ValueError("Voice changed"))
        panel.play_a()
        self.wait(self.cancelled.is_set)
        self.audio.assert_not_called()
        self.player.play_bytes.assert_not_called()
        self.assertIn("Voice changed", panel.status.toPlainText())

    def test_rejected_audio_stops_and_retries_with_a_fresh_seed(self):
        panel = self.panel()
        original = self.samples
        self.samples = np.zeros_like(original)
        panel.play_a()
        self.wait(lambda: panel.a_play.property("playbackState") == "playing")
        self.resume.set()
        self.wait(lambda: not panel.preview_runner.active)
        self.output.abort.assert_called_once()
        self.assertIn("failed", panel.status.toPlainText())
        self.assertFalse(list(self.service.root.glob("*.wav")))
        self.samples = original
        panel.play_a()
        self.wait(lambda: not panel.preview_runner.active)
        self.assertEqual(
            [call.args[0]["seed"] for call in self.server.render.call_args_list], [0, 1]
        )
        self.assertTrue(list(self.service.root.glob("*.wav")))
        self.player.play_bytes.assert_not_called()

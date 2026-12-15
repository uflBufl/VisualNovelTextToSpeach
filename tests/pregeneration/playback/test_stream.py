import unittest
from unittest.mock import Mock, patch

import numpy as np

from vntts.pregeneration.playback.stream import PreviewFeed
from vntts.speech.synthesis import SynthesisChunk


class PreviewFeedTest(unittest.TestCase):
    def test_empty_chunks_leave_playback_to_the_cached_clip(self):
        ready = Mock()
        feed = PreviewFeed(ready)
        feed.append(SynthesisChunk(np.empty(0, dtype=np.float32), 24000, 0, 0))
        self.assertFalse(feed.finish())
        ready.assert_not_called()

    def test_stop_before_worker_starts_discards_buffer_and_late_pcm(self):
        ready = Mock()
        feed = PreviewFeed(ready)
        chunk = SynthesisChunk(np.ones(240, dtype=np.float32), 24000, 0, 0)
        feed.append(chunk)
        feed.stop()
        feed.append(chunk)
        ready.assert_called_once_with(feed)

        with patch(
            "vntts.pregeneration.playback.stream.resolve_audio_output"
        ) as output:
            feed.play(progress=Mock())
        output.assert_not_called()

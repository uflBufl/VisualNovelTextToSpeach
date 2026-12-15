import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from tests.pregeneration.job_fixtures import fixture
from vntts.pregeneration.jobs.sequence import prepare_runtime_sequence
from vntts.reading.sequence.status import SequenceUnavailableReason


class RuntimeSequenceTest(unittest.TestCase):
    def test_sequence_worker_preserves_missing_source_and_cancellation(self):
        with TemporaryDirectory() as directory:
            _job, inputs, _generated, _items = fixture(Path(directory))
            result = prepare_runtime_sequence(inputs, Event())
            self.assertIsNone(result.plan)
            self.assertIs(result.reason, SequenceUnavailableReason.SOURCE_UNAVAILABLE)
            cancellation = Event()
            cancellation.set()
            result = prepare_runtime_sequence(inputs, cancellation)
            self.assertIsNone(result.plan)
            self.assertIs(result.reason, SequenceUnavailableReason.CANCELLED)

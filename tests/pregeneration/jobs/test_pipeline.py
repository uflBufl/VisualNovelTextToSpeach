import unittest
from threading import Event
from unittest.mock import Mock, patch

from vntts.pregeneration.contract import OfflineGenerationCancelled
from vntts.pregeneration.jobs.pack import OfflinePackResult
from vntts.pregeneration.jobs.pipeline import GenerationPipeline, GenerationRequest
from vntts.pregeneration.jobs.queue import PregenerationQueueCancelled


class GenerationPipelineTest(unittest.TestCase):
    def setUp(self):
        self.pipeline = GenerationPipeline(Mock(), Mock(), Mock(), Mock())

    def test_cancelled_output_records_progress_without_starting_synthesis(self):
        job, content, source = Mock(), Mock(), Mock()
        cancel = Event()
        cancel.set()
        self.pipeline.input_store.prepare_output.side_effect = (
            PregenerationQueueCancelled("cancelled while preparing")
        )
        with (
            patch(
                "vntts.pregeneration.jobs.pipeline.record_interruption"
            ) as interrupted,
            self.assertRaisesRegex(
                OfflineGenerationCancelled, "cancelled while preparing"
            ),
        ):
            self.pipeline.generate(
                GenerationRequest(job, content, source, Mock(), cancel)
            )

        self.pipeline.input_store.prepare_output.assert_called_once_with(
            source, cancellation=cancel
        )
        interrupted.assert_called_once_with(self.pipeline.job_store, content, job)
        self.pipeline.recovery.generate_and_recover.assert_not_called()

    def test_review_uses_the_same_prepared_input_and_store_as_confirmation(self):
        job, plan, cancel = Mock(), Mock(), Event()
        source, changes = self.pipeline.prepare(job, plan, cancel)
        self.pipeline.input_store.materialize.assert_called_once_with(
            job, plan, cancellation=cancel, defer_recordings=True
        )
        self.pipeline.publisher.inspect_changes.assert_called_once_with(
            job, source, cancel, prepared_by=self.pipeline.input_store
        )
        self.assertIs(changes, self.pipeline.publisher.inspect_changes.return_value)
        self.pipeline.confirm(job, source)
        self.pipeline.input_store.confirm.assert_called_once_with(source)
        self.pipeline.job_store.catalog.invalidate_job_progress.assert_called_once_with(
            job.job_id
        )

    def test_failed_publication_records_progress_without_marking_the_job_prepared(self):
        request = GenerationRequest(Mock(), Mock(), Mock(), Mock(), Event())
        self.pipeline.publisher.publish.side_effect = OSError("disk full")
        with (
            patch(
                "vntts.pregeneration.jobs.pipeline.record_interruption"
            ) as interrupted,
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.pipeline.publish(request, Mock(), Mock())

        interrupted.assert_called_once_with(
            self.pipeline.job_store, request.content, request.job
        )
        self.pipeline.job_store.mark_prepared.assert_not_called()

    def test_committed_pack_is_indexed_and_marked_despite_late_cancellation(self):
        request = GenerationRequest(Mock(), Mock(), Mock(), Mock(), Event())
        pack = Mock(spec=OfflinePackResult)

        def commit(*_args):
            request.cancel.set()
            return pack

        self.pipeline.publisher.publish.side_effect = commit
        with patch("vntts.pregeneration.jobs.pipeline.record_publication") as published:
            result = self.pipeline.publish(request, Mock(), Mock())

        published.assert_called_once_with(
            self.pipeline.job_store, request.content, request.job.job_id, pack
        )
        self.pipeline.job_store.mark_prepared.assert_called_once_with(request.job)
        self.assertIs(result.job, self.pipeline.job_store.mark_prepared.return_value)
        self.assertIs(result.pack, pack)
        self.assertIsNone(result.status_error)

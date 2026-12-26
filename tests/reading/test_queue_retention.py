"""Completed audio must not become an ever-growing second dialogue history."""

import unittest
from dataclasses import replace
from weakref import ref

from tests.reading import test_live as live_tests
from vntts.reading.advance.confirmation import PendingAdvance
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.documents import ReadingDocument
from vntts.reading.tracking import SpeechChunk


class SpeechRetentionTest(unittest.TestCase):
    def reader(self, **options):
        self.played = []

        def play(chunk, _audio):
            self.played.append(ref(chunk))
            return True

        return live_tests.LiveDialogReaderTest().create_reader(
            prepare_chunk=lambda chunk: chunk.text, play_prepared=play, **options
        )

    def test_only_current_identity_and_repeat_target_survive_a_drained_queue(self):
        reader = self.reader()
        for index in range(12):
            text = str(index)
            self.assertTrue(reader.requests.enqueue_line("Ada", text, line_id=text))
            self.assertTrue(reader.speech.seal(reader.active_generation))
            self.assertTrue(reader.repeat_last())
        reader.wait(timeout_seconds=0)
        self.assertFalse(reader.speech.accepted)
        self.assertTrue(all(chunk() is None for chunk in self.played[:-2]))
        original, replay = (chunk() for chunk in self.played[-2:])
        self.assertIs(reader.current_canonical_chunk(), original)
        self.assertIs(reader.playback.last_dispatched, replay)
        self.assertTrue(replay.explicit_replay)
        self.assertEqual(len(reader.speech.completed), 2)
        self.assertEqual(set(reader.speech._generations), {reader.active_generation})
        self.assertTrue(reader.speech.sealed_locked(reader.active_generation))
        reader.report_error.assert_not_called()

    def test_a_long_document_does_not_keep_paragraphs_or_choose_an_ambiguous_line(self):
        reader = self.reader()
        rows = tuple(
            ChapterDialogue(str(i), "chapter", i, "Ada", str(i), None)
            for i in range(16)
        )
        reader.requests.enqueue_document(ReadingDocument("note", "Note", "", rows=rows))
        self.assertEqual(len(self.played), len(rows))
        self.assertFalse(reader.speech.accepted)
        self.assertTrue(all(chunk() is None for chunk in self.played[:-1]))
        self.assertIsNone(reader.current_canonical_chunk())
        self.assertFalse(reader.speech._generations)
        for _ in range(5):
            self.assertTrue(reader.repeat_last())
        self.assertEqual(reader.playback.last_completed.text, rows[-1].text)
        self.assertLessEqual(len(reader.speech.completed), 2)
        reader.report_error.assert_not_called()

    def test_late_ocr_identity_survives_confirmation_without_changing_repeat(self):
        reader = self.reader()
        reader.requests.enqueue_line("Ada", "Raw.")
        with reader.state_lock:
            reader.speech.corrections.remember_identity_locked(
                reader.active_generation, "Ada", "Corrected.", "original"
            )
        self.assertTrue(reader.repeat_last())
        self.assertEqual(reader.playback.last_dispatched.text, "Raw.")
        self.assertEqual(reader.current_canonical_chunk().text, "Corrected.")

        reader.advance.confirmation.pending = PendingAdvance(reader.active_generation)
        reader._set_generation(reader.active_generation + 1)
        self.assertIsNone(reader.current_canonical_chunk())
        origin = reader.current_canonical_chunk(confirmed_advance_origin=True)
        self.assertEqual(origin.line_id, "original")
        reader.requests.enqueue_line("Bob", "Next.", line_id="next")
        self.assertIsNone(reader.current_canonical_chunk(confirmed_advance_origin=True))
        self.assertEqual(reader.current_canonical_chunk().line_id, "next")

    def test_an_outstanding_copy_keeps_its_guard_after_the_payload_is_gone(self):
        reader = self.reader()
        reader._set_generation(1)
        row = SpeechChunk(1, "Ada", "Original.")
        self.assertTrue(reader.speech.schedule([row]))
        copy = replace(row, capture_id="later")
        del row
        reader.speech.schedule([SpeechChunk(1, "Ada", "Next.")])
        self.assertIsNone(self.played[0]())
        self.assertFalse(reader.speech.schedule([copy]))
        reader.speech.workers.play(copy, "stale")
        self.assertEqual(len(self.played), 2)
        self.assertFalse(reader.speech.accepted)

    def test_old_generation_keeps_deduplication_until_its_last_pending_job(self):
        synthesis = live_tests.QueuedExecutor()
        reader = self.reader(speech_executor=synthesis, max_speech_jobs=1)
        reader._set_generation(1)
        first = SpeechChunk(1, "Ada", "First.", ordinal=1)
        duplicate = SpeechChunk(1, "Ada", "First.", ordinal=1)
        reader.speech.schedule([first, duplicate])
        reader.requests.enqueue_line("Bob", "Next.", line_id="next")
        synthesis.run_next().result()
        self.assertIn(first.chunk_id, reader.speech.prepared_ids_locked(1))
        synthesis.run_next().result()
        self.assertNotIn(1, reader.speech._generations)
        self.assertEqual(reader.current_canonical_chunk().line_id, "next")
        synthesis.run_next().result()
        reader.wait(timeout_seconds=0)
        self.assertEqual(len(self.played), 2)
        self.assertEqual(reader.playback.last_completed.text, "Next.")
        reader.report_error.assert_not_called()

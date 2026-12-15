import unittest

from vntts.speaker_mapping import AfterMapping, SpeakerQueue


class SpeakerQueueTest(unittest.TestCase):
    def test_duplicates_keep_the_original_name_and_order(self):
        queue = SpeakerQueue()
        self.assertTrue(queue.offer("Selone"))
        self.assertTrue(queue.offer("Hotelier"))
        self.assertFalse(queue.offer("SELONE"))
        self.assertFalse(queue.offer("hotelier"))
        self.assertEqual(queue.pending, ("Selone", "Hotelier"))
        self.assertIs(
            queue.finish("SELONE", resolved=True, resume_live=True), AfterMapping.ASK
        )
        self.assertEqual(queue.current, "Hotelier")
        self.assertIs(
            queue.finish("Selone", resolved=True, resume_live=True), AfterMapping.IDLE
        )
        self.assertEqual(queue.pending, ("Hotelier",))
        self.assertIs(
            queue.finish("Hotelier", resolved=True, resume_live=True),
            AfterMapping.RESUME,
        )
        self.assertIsNone(queue.current)

    def test_only_interrupted_reading_needs_a_decision(self):
        queue = SpeakerQueue()
        queue.offer("Selone")
        queue.offer("Hotelier")
        self.assertIs(
            queue.finish("Selone", resolved=False, resume_live=True), AfterMapping.ASK
        )
        self.assertIs(
            queue.finish("Selone", resolved=False, resume_live=False), AfterMapping.IDLE
        )
        self.assertEqual(queue.pending, ("Selone", "Hotelier"))
        self.assertIs(
            queue.finish("Selone", resolved=True, resume_live=False), AfterMapping.IDLE
        )
        self.assertEqual(queue.current, "Hotelier")
        self.assertIs(
            queue.finish("Hotelier", resolved=True, resume_live=False),
            AfterMapping.IDLE,
        )
        self.assertFalse(queue.pending)

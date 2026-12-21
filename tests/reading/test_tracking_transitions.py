import unittest
from dataclasses import replace

from vntts_artifacts.generated_audio import text_sha256

from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk


class IdentifiedDialogTransitionsTest(unittest.TestCase):
    def test_confirmed_transition_uses_pending_frames_without_an_extra_ocr(self):
        line = ChapterDialogue("B", "chapter", 2, "Bea", "The river runs deep.", None)
        now = [0.0]
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda *_: line,
            clock=lambda: now[0],
        )
        tracker.observe_canonical("Ada", "Listen.", "A")
        tracker.expect_new_dialog()
        self.assertEqual(tracker.observe("Bea", "The river ru"), [])
        self.assertEqual(tracker.observe("Bea", ""), [])
        self.assertEqual(tracker.observe("Bea", "The river ru"), [])
        chunks = tracker.observe("Bea", "The river runs")
        self.assertEqual([(c.text, c.line_id) for c in chunks], [(line.text, "B")])
        now[0] += 2
        self.assertEqual(tracker.observe("Bea", "The river runs d"), [])
        self.assertFalse(tracker.is_idle_complete())
        self.assertEqual(
            tracker.observe_identified("Bea", line.text, "B", exact=True), []
        )
        self.assertTrue(tracker.is_idle_complete())

    def test_shared_fragment_does_not_override_a_contradictory_longer_frame(self):
        line = ChapterDialogue("B", "chapter", 2, "Bea", "The river runs deep.", None)
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda *_: line,
        )
        tracker.observe("Bea", "The river runs")
        self.assertEqual(tracker.observe("Bea", "The river runs dry"), [])
        self.assertIsNone(tracker.canonical_line_id)
        self.assertFalse(tracker.accepted_line_ids)

    @staticmethod
    def growing_line():
        text = "Their beloved guide has closed her eyes, and she has slipped away."
        return ChapterDialogue("B", "chapter", 2, "Bea", text, text_sha256(text))

    def test_growing_edge_letter_error_admits_the_confirmed_opening_once(self):
        line = self.growing_line()
        for transition in (False, True):
            with self.subTest(transition=transition):
                resolved = []

                def resolve(character, text):
                    resolved.append((character, text))
                    return line

                tracker = IncrementalDialogTracker(
                    complete_dialogue_only=True,
                    early_dialogue_resolver=resolve,
                    clock=lambda: 0,
                )
                if transition:
                    tracker.observe_canonical("Ada", "Listen.", "A")
                    tracker.expect_new_dialog()
                self.assertEqual(tracker.observe("Bea", "Their beloved guide"), [])
                chunks = tracker.observe("Bea", "Their beloved guide has closed hei")
                self.assertEqual(resolved, [("Bea", "Their beloved guide")])
                self.assertEqual(
                    [(chunk.text, chunk.line_id) for chunk in chunks],
                    [(line.text, line.line_id)],
                )
                generation = tracker.generation
                self.assertEqual(
                    tracker.observe_identified("Bea", line.text, "B", exact=True), []
                )
                self.assertEqual(tracker.generation, generation)
                self.assertTrue(tracker.is_idle_complete())

    def test_growing_edge_corrections_can_span_the_stability_window(self):
        line = self.growing_line()
        tracker = IncrementalDialogTracker(
            stability_frames=3,
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda *_: line,
        )
        self.assertEqual(tracker.observe("Bea", "Their beloved guide"), [])
        self.assertEqual(
            tracker.observe("Bea", "Their beloved guide has closed hei"), []
        )
        chunks = tracker.observe(
            "Bea", "Their beloved guide has closed her eyes, and she has slit"
        )
        self.assertEqual([chunk.line_id for chunk in chunks], ["B"])

    def test_edge_tolerance_requires_growth_and_no_internal_disagreement(self):
        line = self.growing_line()
        for previous, latest in (
            ("Their beloved guide", "Their beloved guide had closed her"),
            ("Their beloved guide", "Their beloved guide has closed hxi"),
            ("Their beloved guide", "Their beloved guide has closed hei."),
            ("Their beloved guide", line.text[:-2] + "x"),
            (
                "Their beloved guide has closed hei",
                "Their beloved guide has closed hei",
            ),
            ("Their beloved guide has closed he", "Their beloved guide has closed hi"),
            (
                "Their beloved guide has closed her eyes",
                "Their beloved guide has closed hei",
            ),
            (
                "Their beloved guide has closed hei",
                "Their beloved guide has closed hei eyes",
            ),
        ):
            with self.subTest(previous=previous, latest=latest):
                tracker = IncrementalDialogTracker(
                    complete_dialogue_only=True,
                    early_dialogue_resolver=lambda *_: line,
                    clock=lambda: 0,
                )
                tracker.observe("Bea", previous)
                self.assertEqual(tracker.observe("Bea", latest), [])
                self.assertIsNone(tracker.canonical_line_id)
                self.assertFalse(tracker.accepted_line_ids)

    def test_growing_edge_error_cannot_break_a_real_prefix_tie(self):
        line = self.growing_line()
        text = "Their beloved guide has closed his eyes before the journey."
        competitor = replace(
            line,
            line_id="C",
            sequence=3,
            text=text,
            text_sha256=text_sha256(text),
        )
        opening = "Their beloved guide has closed h"
        for candidate in (line, competitor):
            single = DialogueMatcher((candidate,))
            self.assertEqual(single.resolve_unique_prefix("Bea", opening), candidate)
        matcher = DialogueMatcher((line, competitor))
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=matcher.resolve_unique_prefix,
            clock=lambda: 0,
        )
        tracker.observe("Bea", opening)
        self.assertEqual(
            tracker.observe("Bea", "Their beloved guide has closed hei"), []
        )
        self.assertIsNone(tracker.canonical_line_id)
        self.assertFalse(tracker.accepted_line_ids)

    def test_identification_keeps_first_fragment_capture_time(self):
        now = [10.0]
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True, clock=lambda: now[0]
        )
        tracker.record_observation("Ada", "The garden", 8.0)
        tracker.observe("Ada", "The garden")
        now[0] = 11.0
        tracker.observe("Ada", "The garden is quiet")
        now[0] = 12.0
        chunks = tracker.observe_identified(
            "Ada", "The garden is quiet today.", "A", exact=True
        )
        self.assertEqual(chunks[0].first_observed_at, 8.0)
        self.assertEqual(chunks[0].line_id, "A")

        now[0] = 15.0
        tracker.expect_new_dialog()
        tracker.record_observation("Bea", "Please", 14.0)
        tracker.observe("Bea", "Please")
        now[0] = 16.0
        following = tracker.observe_canonical("Bea", "Please come in.", "B")
        self.assertEqual(following[0].first_observed_at, 14.0)
        self.assertEqual(chunks[0].first_observed_at, 8.0)

    def test_pending_typing_keeps_first_observation_when_admitted(self):
        now = [1.0]
        tracker = IncrementalDialogTracker(clock=lambda: now[0])
        tracker.observe_canonical("Ada", "The meeting is over.", "A")
        tracker.expect_new_dialog()
        now[0] = 3.0
        tracker.observe("Bea", "Come")
        now[0] = 4.0
        tracker.observe("Bea", "Come inside.")
        now[0] = 5.0
        chunks = tracker.observe("Bea", "Come inside.")
        self.assertEqual(chunks[0].first_observed_at, 3.0)
        self.assertGreater(chunks[0].generation, 1)

    def test_next_occurrence_does_not_inherit_time_from_its_common_opening(self):
        now = [1.0]
        tracker = IncrementalDialogTracker(clock=lambda: now[0])
        tracker.observe_canonical("Ada", "The train arrives before sunrise.", "A")
        tracker.expect_new_dialog()
        now[0] = 8.0
        tracker.observe("Ada", "The")
        now[0] = 9.0
        tracker.observe("Ada", "The children are")
        now[0] = 10.0
        chunks = tracker.observe_identified(
            "Ada", "The children are already waiting.", "B", exact=True
        )
        self.assertEqual(chunks[0].first_observed_at, 8.0)

    def test_early_identity_survives_noisy_partial_speakers_and_full_confirmation(self):
        text = "These old accounts contradict the promise you just made."
        line = ChapterDialogue("A", "chapter", 1, "Ada", text, None)
        for observed_speaker in ("Ada", "Narrator"):
            with self.subTest(observed_speaker=observed_speaker):
                tracker = IncrementalDialogTracker(
                    complete_dialogue_only=True,
                    early_dialogue_resolver=lambda *_: line,
                    clock=lambda: 0,
                )
                tracker.observe(observed_speaker, "These old accounts contradict")
                chunks = tracker.observe(
                    observed_speaker, "These old accounts contradict the"
                )
                self.assertEqual(
                    [(c.generation, c.character, c.text, c.line_id) for c in chunks],
                    [(1, "Ada", text, "A")],
                )
                self.assertEqual(tracker.canonical_line_id, "A")
                self.assertIn("A", tracker.accepted_line_ids)
                for noisy in (
                    "These old accounts contradict the promisc",
                    "These old accounts contradict the promise yov",
                ):
                    self.assertEqual(tracker.observe("Narrator", noisy), [])
                    self.assertEqual(tracker.generation, 1)
                    self.assertEqual(tracker.character, "Ada")
                self.assertEqual(
                    tracker.observe_identified("Ada", text, "A", exact=True), []
                )
                self.assertEqual(tracker.generation, 1)
                self.assertTrue(tracker.is_idle_complete())
                for noisy in (
                    "These old accounts contradict the promisc",
                    "Ada: These old accounts contradict the promise yov",
                ):
                    self.assertEqual(tracker.observe("Narrator", noisy), [])
                    self.assertEqual(tracker.generation, 1)
                    self.assertEqual(tracker.canonical_line_id, "A")
                self.assertEqual(
                    tracker.observe_identified("Ada", text, "A", exact=True), []
                )
                self.assertTrue(tracker.is_idle_complete())
                next_chunks = tracker.observe_identified(
                    "Ada", "Another account tells a different story.", "B", exact=True
                )
                self.assertEqual(
                    [(c.generation, c.line_id) for c in next_chunks], [(2, "B")]
                )

    def test_accepted_early_line_cannot_replay_after_a_real_transition(self):
        text = "These old accounts contradict the promise you just made."
        line = ChapterDialogue("A", "chapter", 1, "Ada", text, None)
        now = [0.0]
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda speaker, _text: (
                line if speaker == "Ada" else None
            ),
            clock=lambda: now[0],
        )
        tracker.observe("Ada", "These old accounts contradict")
        chunks = tracker.observe("Ada", "These old accounts contradict")
        self.assertEqual([c.line_id for c in chunks], ["A"])
        tracker.observe_identified("Bea", "A new reply.", "B", exact=True)

        for _ in range(4):
            self.assertEqual(
                tracker.observe("Ada", "These old accounts contradict"), []
            )
        now[0] = 1.0
        for _ in range(2):
            self.assertEqual(
                tracker.observe("Ada", "These old accounts contradict"), []
            )
        self.assertEqual(tracker.admission_reason, "canonical-held")
        next_chunks = tracker.observe_identified(
            "Bea", "Another new reply.", "C", exact=True
        )
        self.assertEqual([c.line_id for c in next_chunks], ["C"])

    def test_early_identity_is_bound_even_when_stability_arrives_after_idle(self):
        text = "These old accounts contradict the promise you just made."
        line = ChapterDialogue("A", "chapter", 1, "Ada", text, None)
        now = [0.0]
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda *_: line,
            clock=lambda: now[0],
        )
        tracker.observe("Ada", "These old accounts contradict")
        now[0] = 1.0
        chunks = tracker.observe("Ada", "These old accounts contradict")
        self.assertEqual([(c.text, c.line_id) for c in chunks], [(text, "A")])
        self.assertEqual(tracker.observe_identified("Ada", text, "A", exact=True), [])

    def test_early_identity_does_not_hide_a_new_shorter_speaker_reply(self):
        line = ChapterDialogue("A", "chapter", 1, "Ada", "Please come inside.", None)
        tracker = IncrementalDialogTracker(
            early_dialogue_resolver=lambda *_: line,
            complete_dialogue_only=True,
            clock=lambda: 0,
        )
        tracker.observe("Ada", "Please come")
        tracker.observe("Ada", "Please come")

        self.assertEqual(tracker.observe("Bea", "Come inside."), [])
        self.assertEqual(tracker.generation, 1)
        chunks = tracker.observe_identified("Bea", "Come inside.", "B", exact=True)
        self.assertEqual([(c.character, c.line_id) for c in chunks], [("Bea", "B")])
        self.assertEqual(tracker.generation, 2)

    def test_expected_transition_releases_the_early_prefix_speaker_guard(self):
        text = "The shared introduction leads to the first ending."
        line = ChapterDialogue("A", "chapter", 1, "Ada", text, None)
        tracker = IncrementalDialogTracker(
            early_dialogue_resolver=lambda *_: line,
            complete_dialogue_only=True,
            clock=lambda: 0,
        )
        tracker.observe("Ada", "The shared introduction")
        tracker.observe("Ada", "The shared introduction")
        tracker.expect_new_dialog()

        next_text = "The shared introduction leads to another ending."
        self.assertEqual(tracker.observe("Bea", next_text), [])
        self.assertFalse(tracker.is_idle_complete())
        chunks = tracker.observe_identified("Bea", next_text, "B", exact=True)
        self.assertEqual([(c.generation, c.line_id) for c in chunks], [(2, "B")])

    def test_exact_line_accepts_one_frame_and_skipped_same_speaker_line(self):
        tracker = IncrementalDialogTracker(stability_frames=4)

        first = tracker.observe_identified("Ada", "The first line.", "A", exact=True)
        third = tracker.observe_identified("Ada", "The third line.", "C", exact=True)

        self.assertEqual(
            [(c.generation, c.line_id) for c in first + third], [(1, "A"), (2, "C")]
        )
        self.assertEqual(
            tracker.observe_identified("Ada", "The third line.", "C", exact=True), []
        )
        self.assertEqual(
            tracker.observe_identified("Ada", "The third line.", "C", exact=False), []
        )
        self.assertEqual(tracker.generation, 2)

    def test_stale_preceding_canonical_frame_does_not_reopen_old_occurrence(self):
        tracker = IncrementalDialogTracker()
        tracker.observe_identified("Ada", "First.", "A", exact=True)
        tracker.observe_identified("Ada", "Third.", "C", exact=True)

        self.assertEqual(
            tracker.observe_identified("Ada", "First.", "A", exact=True), []
        )
        self.assertEqual(tracker.canonical_line_id, "C")
        self.assertEqual(tracker.generation, 2)

    def test_identical_text_with_different_identity_is_another_occurrence(self):
        tracker = IncrementalDialogTracker()

        first = tracker.observe_identified("Ada", "Yes.", "A", exact=True)
        second = tracker.observe_identified("Ada", "Yes.", "B", exact=True)

        self.assertEqual([c.text for c in first + second], ["Yes.", "Yes."])
        self.assertNotEqual(first[0].generation, second[0].generation)

    def test_approximate_identity_requires_consecutive_stable_observations(self):
        tracker = IncrementalDialogTracker()
        tracker.observe_identified("Ada", "First.", "A", exact=True)

        self.assertEqual(
            tracker.observe_identified("Ada", "Second.", "B", exact=False), []
        )
        self.assertEqual(
            tracker.observe_identified("Ada", "Third.", "C", exact=False), []
        )
        chunks = tracker.observe_identified("Ada", "Third.", "C", exact=False)

        self.assertEqual([(c.text, c.line_id) for c in chunks], [("Third.", "C")])
        self.assertEqual(tracker.generation, 2)

    def test_early_expanded_prefix_binds_identity_without_speaking_again(self):
        canonical = "These old ones are enough to carry everyone."
        tracker = IncrementalDialogTracker(
            complete_dialogue_only=True,
            early_dialogue_resolver=lambda speaker, _text: ChapterDialogue(
                "A", "chapter", 1, speaker, canonical, None
            ),
        )
        tracker.observe("Ada", "These old ones are enough")
        chunks = tracker.observe("Ada", "These old ones are enough to")
        self.assertEqual([c.text for c in chunks], [canonical])

        self.assertEqual(
            tracker.observe_identified("Ada", canonical, "A", exact=True), []
        )
        self.assertEqual(tracker.canonical_line_id, "A")
        self.assertEqual(tracker.generation, 1)
        self.assertEqual(tracker.observe("Ada", canonical + " OCR junk"), [])
        self.assertEqual(tracker.flush(), [])

    def test_raw_full_text_binds_canonical_correction_without_replay(self):
        tracker = IncrementalDialogTracker()
        tracker.observe("Ada", "Hello worldd.")
        tracker.observe("Ada", "Hello worldd.")

        self.assertEqual(
            tracker.observe_identified("Ada", "Hello world.", "A", exact=True), []
        )
        self.assertEqual(tracker.canonical_line_id, "A")
        self.assertEqual(tracker.committed_text, "Hello world.")
        self.assertEqual(tracker.generation, 1)

    def test_committed_reply_is_not_a_prefix_of_another_word(self):
        for raw, identified in (
            ("No.", "Now."),
            ("Yes.", "Yet."),
            ("The train arrives.", "The train departs."),
        ):
            with self.subTest(raw=raw, identified=identified):
                tracker = IncrementalDialogTracker()
                tracker.observe("Ada", raw)
                first = tracker.observe("Ada", raw)
                self.assertEqual([chunk.text for chunk in first], [raw])

                second = tracker.observe_identified("Ada", identified, "B", exact=True)

                self.assertEqual([chunk.text for chunk in second], [identified])
                self.assertNotEqual(first[0].generation, second[0].generation)

    def test_binding_canonical_continuation_emits_only_unspoken_suffix(self):
        tracker = IncrementalDialogTracker()
        tracker.observe("Ada", "Hello. More")
        tracker.observe("Ada", "Hello. More")

        chunks = tracker.observe_identified(
            "Ada", "Hello. More follows.", "A", exact=True
        )

        self.assertEqual(
            [(c.text, c.line_id) for c in chunks], [("More follows.", "A")]
        )
        self.assertEqual(tracker.generation, 1)
        self.assertEqual(tracker.flush(), [])

    def test_distinct_raw_text_moves_forward_after_stability_without_key(self):
        for canonical in (False, True):
            with self.subTest(canonical=canonical):
                tracker = IncrementalDialogTracker()
                if canonical:
                    tracker.observe_identified(
                        "Ada", "First dialogue is complete.", "A", exact=True
                    )
                else:
                    tracker.observe("Ada", "First dialogue is complete.")
                    tracker.observe("Ada", "First dialogue is complete.")

                self.assertEqual(
                    tracker.observe("Ada", "Zebras wander beyond mountains."), []
                )
                chunks = tracker.observe("Ada", "Zebras wander beyond mountains.")

                self.assertEqual(
                    [c.text for c in chunks], ["Zebras wander beyond mountains."]
                )
                self.assertEqual(tracker.generation, 2)

    def test_small_raw_corrections_and_shrinking_prefixes_remain_blocked(self):
        for original, correction in (
            ("Hello worldd.", "Hello world."),
            ("Yes, okay.", "Yes, please."),
            ("Already spoken dialogue.", "Already spoken"),
        ):
            with self.subTest(correction=correction):
                tracker = IncrementalDialogTracker()
                tracker.observe("Ada", original)
                tracker.observe("Ada", original)

                self.assertEqual(tracker.observe("Ada", correction), [])
                self.assertEqual(tracker.observe("Ada", correction), [])
                self.assertEqual(tracker.flush(), [])
                self.assertEqual(tracker.generation, 1)

    def test_pending_new_raw_dialogue_withholds_previous_canonical_readiness(self):
        now = [0.0]
        tracker = IncrementalDialogTracker(clock=lambda: now[0])
        tracker.observe_identified(
            "Ada", "First dialogue is complete.", "A", exact=True
        )
        self.assertTrue(tracker.is_idle_complete())

        self.assertEqual(tracker.observe("Ada", "Zebras wander beyond mountains."), [])
        self.assertFalse(tracker.is_idle_complete())
        chunks = tracker.observe("Ada", "Zebras wander beyond mountains.")

        self.assertEqual(
            [chunk.text for chunk in chunks], ["Zebras wander beyond mountains."]
        )
        self.assertEqual(tracker.generation, 2)
        self.assertIsNone(tracker.canonical_line_id)
        now[0] = 0.8
        self.assertTrue(tracker.is_idle_complete())

    def test_current_canonical_evidence_clears_one_noisy_new_candidate(self):
        for route in ("raw", "identified", "canonical"):
            with self.subTest(route=route):
                tracker = IncrementalDialogTracker()
                text = "First dialogue is complete."
                tracker.observe_identified("Ada", text, "A", exact=True)
                tracker.observe("Ada", "Zebras wander beyond mountains.")
                self.assertFalse(tracker.is_idle_complete())

                if route == "raw":
                    chunks = tracker.observe("Ada", text)
                elif route == "identified":
                    chunks = tracker.observe_identified("Ada", text, "A", exact=True)
                else:
                    chunks = tracker.observe_canonical("Ada", text, "A")

                self.assertEqual(chunks, [])
                self.assertTrue(tracker.is_idle_complete())
                self.assertEqual(tuple(tracker.pending_history), ())
                self.assertEqual(tracker.generation, 1)
                tracker.observe("Ada", "Zebras wander beyond mountains.")
                self.assertFalse(tracker.is_idle_complete())
                self.assertEqual(tracker.generation, 1)

    def test_related_prefix_and_ocr_noise_preserve_current_canonical_readiness(self):
        for character, text in (
            ("Ada", "First dialogue"),
            ("Ada", "First dialogue is complete. OCR noise"),
            ("Ada", "First dialogue is complette."),
            ("Narrator", "Ada First dialogue is complete. background"),
        ):
            with self.subTest(character=character, text=text):
                tracker = IncrementalDialogTracker()
                tracker.observe_identified(
                    "Ada", "First dialogue is complete.", "A", exact=True
                )
                tracker.observe("Ada", "Zebras wander beyond mountains.")

                self.assertEqual(tracker.observe(character, text), [])

                self.assertTrue(tracker.is_idle_complete())
                self.assertEqual(tracker.generation, 1)
                self.assertEqual(tuple(tracker.pending_history), ())

    def test_conflict_withholds_canonical_readiness_until_current_evidence(self):
        tracker = IncrementalDialogTracker()
        tracker.observe_identified("Ada", "First.", "A", exact=True)
        tracker.conflicting_observation = True

        self.assertFalse(tracker.is_idle_complete())
        tracker.observe("Ada", "First.")

        self.assertFalse(tracker.conflicting_observation)
        self.assertTrue(tracker.is_idle_complete())

    def test_stale_accepted_identity_does_not_clear_pending_current_transition(self):
        tracker = IncrementalDialogTracker()
        tracker.observe_identified("Ada", "First.", "A", exact=True)
        tracker.observe_identified("Ada", "Third.", "C", exact=True)
        tracker.observe("Ada", "Zebras wander beyond mountains.")

        self.assertEqual(
            tracker.observe_identified("Ada", "First.", "A", exact=True), []
        )

        self.assertFalse(tracker.is_idle_complete())
        self.assertEqual(len(tracker.pending_history), 1)
        self.assertEqual(tracker.canonical_line_id, "C")

    def test_sequence_identity_does_not_change_chunk_identity_or_equality(self):
        chunk = SpeechChunk(1, "Ada", "Hello.", ordinal=1, explicit_replay=True)
        leased = replace(chunk, sequence_event_id="event", sequence_occurrence_id=2)

        self.assertEqual(chunk, leased)
        self.assertEqual(chunk.chunk_id, leased.chunk_id)
        self.assertTrue(leased.explicit_replay)


if __name__ == "__main__":
    unittest.main()

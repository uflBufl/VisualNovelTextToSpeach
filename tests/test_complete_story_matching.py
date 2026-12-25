import hashlib
import itertools
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from vntts.dialog import bounded_levenshtein
from vntts.reading.dialogue import ChapterDialogue, ChapterMatch, StoryMatchingCancelled
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.story_text_matching import compare_text


def dialogue(text, line_id="line", *, speaker="Ada", sequence=1):
    return ChapterDialogue(
        line_id,
        "chapter",
        sequence,
        speaker,
        text,
        hashlib.sha256(text.encode()).hexdigest(),
        story_order=sequence,
    )


class CompleteStoryMatchingTest(unittest.TestCase):
    def test_stopped_matching_query_aborts_before_the_next_candidate(self):
        first = dialogue("The first complete dialogue.", "first", sequence=1)
        second = dialogue("The next complete dialogue.", "second", sequence=2)
        matcher = DialogueMatcher((first, second))
        matcher.select_line_id(first.line_id)
        stopped = Event()
        snapshot = matcher.matching_snapshot(cancelled=stopped.is_set)

        def stop_during_comparison(*args, **kwargs):
            stopped.set()
            return compare_text(*args, **kwargs)

        with patch(
            "vntts.reading.matching.evidence.compare_text",
            side_effect=stop_during_comparison,
        ) as compare:
            with self.assertRaises(StoryMatchingCancelled):
                snapshot.resolve_complete_among(
                    first.speaker, first.text, (first.line_id, second.line_id)
                )
        self.assertEqual(compare.call_count, 1)
        self.assertEqual(matcher.current_match.sequence, first.sequence)
        self.assertEqual(matcher.last_resolution_diagnostics, {})
        self.assertEqual(snapshot.last_resolution_diagnostics, {})

    def test_cancellation_during_last_comparison_preserves_prior_diagnostics(self):
        first = dialogue("The first complete dialogue.", "first", sequence=1)
        second = dialogue("The next complete dialogue.", "second", sequence=2)
        matcher = DialogueMatcher((first, second))
        matcher.resolve_complete_among(first.speaker, first.text, [first.line_id])
        previous = matcher.last_resolution_diagnostics.copy()
        stopped = Event()
        snapshot = matcher.matching_snapshot(cancelled=stopped.is_set)

        def stop_after_comparison(*args, **kwargs):
            evidence = compare_text(*args, **kwargs)
            stopped.set()
            return evidence

        with (
            patch(
                "vntts.reading.matching.evidence.compare_text",
                side_effect=stop_after_comparison,
            ),
            self.assertRaises(StoryMatchingCancelled),
        ):
            snapshot.resolve_complete_among(
                "Ada", "An unrelated sentence.", [second.line_id]
            )
        self.assertEqual(snapshot.last_resolution_diagnostics, previous)
        self.assertEqual(snapshot.current_match, matcher.current_match)

    def test_matching_snapshot_shares_index_without_publishing_query_state(self):
        first = dialogue("The first complete dialogue.", "first", sequence=1)
        second = dialogue("The next complete dialogue.", "second", sequence=2)
        matcher = DialogueMatcher((first, second))
        matcher.select_line_id(first.line_id)
        matcher.last_resolution_diagnostics = {"match_result": "previous"}
        snapshot = matcher.matching_snapshot()
        self.assertIs(snapshot.store, matcher.store)
        self.assertIs(snapshot.line_for_id(second.line_id), second)
        self.assertIs(snapshot.matching_shape(second), matcher.matching_shape(second))
        self.assertIs(snapshot.dialogue, matcher.dialogue)
        previous = matcher.current_match
        selected, _ = snapshot.resolve_complete_among(
            second.speaker, second.text, (first.line_id, second.line_id)
        )
        self.assertIs(selected, second)
        self.assertEqual(snapshot.current_match.sequence, second.sequence)
        self.assertIs(matcher.current_match, previous)
        self.assertEqual(
            matcher.last_resolution_diagnostics, {"match_result": "previous"}
        )
        snapshot.last_resolution_diagnostics["query-only"] = True
        self.assertNotIn("query-only", matcher.last_resolution_diagnostics)
        matcher.select_line_id(first.line_id)
        self.assertEqual(snapshot.current_match.sequence, second.sequence)

    def assert_resolves(self, canonical, observed, *, speaker="Ada"):
        row = dialogue(canonical)
        matcher = DialogueMatcher([row])
        selected, _ = matcher.resolve_complete_among(speaker, observed, [row.line_id])
        self.assertIs(selected, row)

    def assert_rejects(self, canonical, observed):
        row = dialogue(canonical)
        matcher = DialogueMatcher([row])
        previous = ChapterMatch("previous", 9, 1.0)
        matcher.current_match = previous
        selected, _result = matcher.resolve_complete_among(
            "Ada", observed, [row.line_id]
        )
        self.assertIsNone(selected)
        self.assertIs(matcher.current_match, previous)

    def test_normalized_text_only_accepts_hyphenated_line_with_unknown_speaker(self):
        self.assert_resolves(
            "The stack-finally arrangement will keep everything in its place.",
            "The stack finally arrangement will keep everything in its place.",
            speaker="Unknown speaker",
        )

    def test_one_or_two_character_lines_require_exact_text(self):
        self.assert_resolves("No.", "No.")
        self.assert_rejects("No.", "Go.")
        self.assert_rejects("I", "J")
        self.assert_rejects("A 1", "A 2")

    def test_single_word_typos_are_allowed_from_three_characters(self):
        for canonical, observed in (
            ("Yes!", "Yez!"),
            ("Cat.", "Cut."),
            ("Cat.", "Caat."),
            ("Cat.", "Ct."),
        ):
            with self.subTest(canonical=canonical, observed=observed):
                self.assert_resolves(canonical, observed)
        self.assert_resolves("Go home.", "Gc home.")
        self.assert_rejects("Cat.", "Bbt.")
        for observed in ("Cat.", "Ats."):
            self.assert_rejects("Cats.", observed)

    def test_short_word_typos_keep_candidate_ambiguity_for_all_words(self):
        first = dialogue("Cat.", "first")
        second = dialogue("Hat.", "second")
        matcher = DialogueMatcher([first, second])
        selected, result = matcher.resolve_complete_among(
            "Ada", "Bat.", [first.line_id, second.line_id]
        )
        self.assertIsNone(selected)
        self.assertEqual(result, "expected-ambiguous")
        for canonical, observed in (("Not.", "Now."), ("100", "101")):
            self.assert_resolves(canonical, observed)

    def test_edit_budgets_use_normalized_key_length(self):
        for length, budget in (
            (2, 0),
            (3, 1),
            (39, 1),
            (40, 2),
            (59, 2),
            (60, 3),
            (119, 5),
            (120, 6),
        ):
            canonical = "a" * (length - 1) + "z"
            with self.subTest(length=length, edits=budget):
                self.assert_resolves(canonical, "b" * budget + canonical[budget:])
            with self.subTest(length=length, edits=budget + 1):
                self.assert_rejects(
                    canonical, "b" * (budget + 1) + canonical[budget + 1 :]
                )

    def test_normalized_spaces_count_toward_the_five_percent_budget(self):
        canonical = "a " * 19 + "az"
        self.assert_resolves(canonical, "b " + "a " * 18 + "ax")
        self.assert_rejects(canonical, "b b " + "a " * 17 + "ax")

    def test_repeated_letter_deletion_cannot_prove_either_endpoint_is_complete(self):
        for canonical, observed in (
            (
                "Tthe lantern glows beside our home.",
                "The lantern glows beside our home.",
            ),
            (
                "The lantern glows beside our homee.",
                "The lantern glows beside our home.",
            ),
            ("abb.", "ab."),
        ):
            with self.subTest(canonical=canonical, observed=observed):
                self.assert_rejects(canonical, observed)

    def test_word_spacing_changes_spend_ordinary_edits(self):
        for canonical, observed in (
            ("The stack-finally holds.", "The stack - finally holds."),
            ("The stack-finally holds.", "The stack,   finally holds."),
            ("The lantern glows.", "The lan:tern glows."),
            ("Remember Nowa Miedź?", "Remember   Nowa   Mied:z"),
        ):
            with self.subTest(canonical=canonical, observed=observed):
                self.assert_resolves(canonical, observed)
        for observed in ("Thelantern glows.", "The lan tern glows."):
            with self.subTest(observed=observed):
                self.assert_resolves("The lantern glows.", observed)

    def test_punctuation_edits_do_not_remove_a_nearby_fuzzy_competitor(self):
        first = dialogue("The lantern glows.", "first")
        second = dialogue("The lantern glown.", "second")
        matcher = DialogueMatcher([first, second])
        selected, result = matcher.resolve_complete_among(
            "Ada", "The lan:tern glows.", [first.line_id, second.line_id]
        )
        self.assertIsNone(selected)
        self.assertEqual(result, "expected-ambiguous")
        self.assertIsNone(matcher.current_match)

    def test_latin_diacritics_do_not_spend_the_edit_budget(self):
        for canonical, observed in (
            ("Remember Nowa Miedź?", "Remember Nowa Miedz?"),
            ("Miedź", "Miedz"),
            ("é", "e"),
            ("Café.", "Cufe."),
            ("Café déjà vu.", "Cufe deja vu."),
            ("Remember Nowa Miedź?", "Remembcr Nowa Miedz?"),
            ("Café déjà vu.", "Cafe\u0301 de\u0300ja\u0300 vu."),
            ("Cafe\u0301 de\u0301ja\u0300 vu.", "Cafe deja vu."),
            ("The q\u0307uota is 5.", "The quota is 5."),
            ("The q\u0307uota is not met.", "The quota is not met."),
        ):
            with self.subTest(canonical=canonical, observed=observed):
                self.assert_resolves(canonical, observed)
        self.assert_rejects("Café.", "Buxe.")

    def test_speaker_disambiguates_folded_candidates_without_using_position(self):
        first = dialogue("Café.", "first")
        second = dialogue("Cafè.", "second", speaker="Bea", sequence=100)
        matcher = DialogueMatcher([first, second])
        previous = ChapterMatch(first.chapter, first.sequence, 1.0)
        matcher.current_match = previous
        for speaker, expected in (
            ("Ada", first),
            ("Bea", second),
            ("", None),
            ("?", None),
        ):
            with self.subTest(speaker=speaker):
                selected, result = matcher.resolve_complete_among(
                    speaker,
                    "Cafe.",
                    [first.line_id, second.line_id],
                    update_context=False,
                )
                self.assertIs(selected, expected)
                self.assertEqual(
                    result,
                    "expected-complete-diacritic-fold"
                    if expected
                    else "expected-ambiguous",
                )
                self.assertIs(matcher.current_match, previous)

    def test_other_speaker_continuation_does_not_block_exact_short_dialogue(self):
        short = dialogue("Eurus.", "short", speaker="Hedone")
        long = dialogue("Eurus ... Eurus ...", "long", speaker="Elma")
        matcher = DialogueMatcher([short, long])
        for method in (
            matcher.resolve_complete_among,
            matcher.resolve_bounded_among,
        ):
            for speaker in ("Hedone", "hedone"):
                with self.subTest(method=method.__name__, speaker=speaker):
                    selected, _ = method(
                        speaker, short.text, [short.line_id, long.line_id]
                    )
                    self.assertIs(selected, short)
        for speaker in ("", "Unknown", "Elma"):
            with self.subTest(speaker=speaker):
                selected, result = matcher.resolve_complete_among(
                    speaker, short.text, [short.line_id, long.line_id]
                )
                self.assertIsNone(selected)
                self.assertEqual(result, "expected-incomplete")
        same_speaker = replace(long, speaker=short.speaker)
        self.assertIsNone(
            DialogueMatcher([short, same_speaker]).resolve_complete_among(
                short.speaker, short.text, [short.line_id, long.line_id]
            )[0]
        )
        self.assertIsNone(
            matcher.resolve_bounded_among(
                short.speaker,
                short.text,
                [short.line_id, long.line_id],
                allow_speaker_evidence=False,
            )[0]
        )

    def test_expected_short_line_is_complete_despite_distant_continuation(self):
        for text, continuation, speaker in (
            ("Repeat.", "Repeat. This is the 24 hour countdown.", "Communicator"),
            ("Doctor ...", "Doctor, wait! There might be another way!", "Marcus"),
        ):
            previous = dialogue("Previous dialogue.", "previous", sequence=10)
            short = replace(
                dialogue(text, "short", speaker=speaker, sequence=111),
                story_order=12,
                source_audio_status="available",
                source_audio_authoritative=True,
                source_audio_completeness="full",
                source_audio_duration_seconds=0.5,
            )
            following = dialogue("Another dialogue.", "following", sequence=13)
            longer = dialogue(continuation, "longer", speaker=speaker, sequence=16)
            for (
                full_continuation,
                anchor,
                prefer_synthesis,
                allow_prefix,
            ) in itertools.product(
                (False, True), (previous, short), (False, True), (False, True)
            ):
                with self.subTest(
                    text=text,
                    full_continuation=full_continuation,
                    anchor=anchor.line_id,
                    prefer_synthesis=prefer_synthesis,
                    allow_prefix=allow_prefix,
                ):
                    long = replace(
                        longer,
                        source_audio_status=short.source_audio_status,
                        source_audio_authoritative=full_continuation,
                        source_audio_completeness=short.source_audio_completeness,
                        source_audio_duration_seconds=0.5,
                    )
                    resolver = DialogueMatcher((long, short, following, previous))
                    resolver.select_line_id(anchor.line_id)
                    position = resolver.current_match
                    match = resolver.resolve_observation_among(
                        speaker,
                        text,
                        (
                            long.line_id,
                            short.line_id,
                            following.line_id,
                            previous.line_id,
                        ),
                        update_context=False,
                        prefer_synthesis=prefer_synthesis,
                        allow_prefix=allow_prefix,
                    )
                    self.assertIs(match.line, short)
                    self.assertTrue(match.complete)
                    self.assertFalse(match.prefix)
                    self.assertIs(resolver.current_match, position)

    def test_position_does_not_turn_growing_or_recovered_text_into_a_short_line(self):
        earlier = dialogue("Earlier dialogue.", "earlier", sequence=2)
        previous = dialogue("Previous dialogue.", "previous", sequence=10)
        short = dialogue("Repeat.", "short", sequence=12)
        middle = dialogue("Another dialogue.", "middle", sequence=13)
        longer = dialogue("Repeat. This is the full message.", "longer", sequence=16)
        for anchor, observed in (
            (None, "Repeat."),
            (earlier, "Repeat."),
            (middle, "Repeat."),
            (longer, "Repeat."),
            (previous, "Repeot."),
            (previous, "ae Repeat."),
        ):
            with self.subTest(anchor=anchor, observed=observed):
                resolver = DialogueMatcher((earlier, previous, short, middle, longer))
                if anchor is not None:
                    resolver.select_line_id(anchor.line_id)
                position = resolver.current_match
                match = resolver.resolve_observation_among(
                    "Ada",
                    observed,
                    (
                        earlier.line_id,
                        previous.line_id,
                        short.line_id,
                        middle.line_id,
                        longer.line_id,
                    ),
                    recover_crop_noise=True,
                    update_context=False,
                )
                self.assertIsNone(match.line)
                self.assertEqual(match.method, "expected-incomplete")
                self.assertIs(resolver.current_match, position)

        resolver = DialogueMatcher((previous, short, longer))
        resolver.select_line_id(short.line_id)
        match = resolver.resolve_observation_among(
            "Ada",
            short.text,
            (previous.line_id, short.line_id, longer.line_id),
            update_context=False,
        )
        self.assertIsNone(match.line)
        self.assertEqual(match.method, "expected-incomplete")

    def test_fully_observed_current_line_does_not_veto_exact_short_successor(self):
        current = dialogue(
            "I know this is what you want.", "current", speaker="Isolde", sequence=108
        )
        successor = dialogue("I ...", "next", speaker="Isolde", sequence=109)
        resolver = DialogueMatcher((current, successor))
        resolver.select_line_id(current.line_id)
        position = resolver.current_match
        for speaker in ("Isolde", ""):
            with self.subTest(speaker=speaker):
                selected, method = resolver.resolve_complete_among(
                    speaker,
                    successor.text,
                    (current.line_id, successor.line_id),
                    update_context=False,
                )
                self.assertIsNone(selected)
                self.assertEqual(method, "expected-incomplete")
                selected, method = resolver.resolve_complete_among(
                    speaker,
                    successor.text,
                    (current.line_id, successor.line_id),
                    update_context=False,
                    fully_observed_line_id=current.line_id,
                )
                self.assertIs(selected, successor)
                self.assertEqual(
                    method, "expected-exact" if speaker else "expected-text-only"
                )
                for allow_prefix in (False, True):
                    match = resolver.resolve_observation_among(
                        speaker,
                        successor.text,
                        (current.line_id, successor.line_id),
                        allow_prefix=allow_prefix,
                        update_context=False,
                        fully_observed_line_id=current.line_id,
                    )
                    self.assertIs(match.line, successor)
                    self.assertTrue(match.complete)
                    self.assertFalse(match.prefix)
                self.assertIs(resolver.current_match, position)

    def test_ellipsis_spacing_can_vary_but_an_unfinished_letter_cannot_advance(self):
        previous = dialogue("I know what you want.", "previous", sequence=108)
        target = dialogue("I ...", "next", sequence=109)
        matcher = DialogueMatcher((previous, target))
        matcher.select_line_id(previous.line_id)
        for text in ("I", "I.", "I..", "I...", "I…", "I …"):
            with self.subTest(text=text):
                match = matcher.resolve_observation_among(
                    "Ada",
                    text,
                    fully_observed_line_id=previous.line_id,
                    update_context=False,
                )
                self.assertEqual(
                    match.line, target if text not in {"I", "I.", "I.."} else None
                )
        matcher.select_line_id(target.line_id)
        for text in ("I", "I.", "I.."):
            self.assertIsNone(
                matcher.resolve_complete_among(
                    "Ada",
                    text,
                    ("next",),
                    fully_observed_line_id="next",
                )[0]
            )

    def test_prior_complete_owner_keeps_bounded_tail_loss_for_a_named_occurrence(self):
        for source_speaker, observed_speaker, accepted in (
            ("Ada", "Ada", True),
            ("Ada", "", False),
            ("Ada", "Unknown", False),
            ("", "", False),
        ):
            with self.subTest(
                source_speaker=source_speaker, observed_speaker=observed_speaker
            ):
                current = dialogue(
                    "The lantern illuminated the forgotten passage beside our home.",
                    "current",
                    speaker=source_speaker,
                    sequence=108,
                )
                resolver = DialogueMatcher((current,))
                resolver.select_line_id(current.line_id)
                position = resolver.current_match
                observed = current.text[:-3] + "."
                match = resolver.resolve_observation_among(
                    observed_speaker, observed, (current.line_id,), update_context=False
                )
                self.assertIsNone(match.line)
                match = resolver.resolve_observation_among(
                    observed_speaker,
                    observed,
                    (current.line_id,),
                    fully_observed_line_id=current.line_id,
                    update_context=False,
                )
                self.assertIs(match.line, current if accepted else None)
                self.assertEqual(match.complete, accepted)
                self.assertIs(resolver.current_match, position)

    def test_prior_completion_cannot_turn_distance_overflow_into_owner_evidence(self):
        current = dialogue(
            "The lantern illuminated the forgotten passage beside our home. " * 4,
            "current",
            sequence=108,
        )
        resolver = DialogueMatcher((current,))
        resolver.select_line_id(current.line_id)
        position = resolver.current_match
        match = resolver.resolve_observation_among(
            "Ada",
            "Zzz.",
            (current.line_id,),
            fully_observed_line_id=current.line_id,
            update_context=False,
        )
        self.assertIsNone(match.line)
        self.assertFalse(match.complete)
        self.assertIs(resolver.current_match, position)

    def test_completion_evidence_must_identify_the_current_line(self):
        current = dialogue("I know this is what you want.", "current", sequence=108)
        successor = dialogue("I ...", "next", sequence=109)
        foreign = replace(current, chapter="other", line_id="foreign")
        resolver = DialogueMatcher((current, successor, foreign))
        resolver.select_line_id(current.line_id)
        position = resolver.current_match
        for observed_line_id in (successor.line_id, foreign.line_id, "absent"):
            with self.subTest(observed_line_id=observed_line_id):
                match = resolver.resolve_observation_among(
                    "Ada",
                    successor.text,
                    (current.line_id, successor.line_id, foreign.line_id),
                    fully_observed_line_id=observed_line_id,
                    update_context=False,
                )
                self.assertIsNone(match.line)
                self.assertEqual(match.method, "expected-incomplete")
                self.assertIs(resolver.current_match, position)

    def test_completion_evidence_does_not_authorize_backward_or_unknown_position(self):
        current = dialogue("I know this is what you want.", "current", sequence=108)
        successor = dialogue("I ...", "next", sequence=109)
        for candidate, position in (
            (replace(successor, sequence=107, story_order=107), None),
            (successor, ChapterMatch("chapter", 108, 1.0, 999)),
        ):
            with self.subTest(candidate=candidate, position=position):
                resolver = DialogueMatcher((current, candidate))
                resolver.select_line_id(current.line_id)
                if position is not None:
                    resolver.current_match = position
                position = resolver.current_match
                match = resolver.resolve_observation_among(
                    "Ada",
                    candidate.text,
                    (current.line_id, candidate.line_id),
                    fully_observed_line_id=current.line_id,
                    update_context=False,
                )
                self.assertIsNone(match.line)
                self.assertEqual(match.method, "expected-incomplete")
                self.assertIs(resolver.current_match, position)

    def test_completion_evidence_keeps_current_line_and_inexact_successor_guards(self):
        current = dialogue("Repeat. This is the full message.", "current", sequence=108)
        successor = dialogue("Repeat.", "next", sequence=109)
        resolver = DialogueMatcher((current, successor))
        resolver.select_line_id(current.line_id)
        position = resolver.current_match
        for observed in ("Repeot.", "ae Repeat.", "Repea"):
            with self.subTest(observed=observed):
                match = resolver.resolve_observation_among(
                    "Ada",
                    observed,
                    (current.line_id, successor.line_id),
                    recover_crop_noise=True,
                    fully_observed_line_id=current.line_id,
                    update_context=False,
                )
                self.assertIsNone(match.line)
                self.assertFalse(match.complete)
                self.assertIs(resolver.current_match, position)
        selected, method = resolver.resolve_complete_among(
            "Ada",
            current.text,
            (current.line_id, successor.line_id),
            fully_observed_line_id=current.line_id,
            update_context=False,
        )
        self.assertIs(selected, current)
        self.assertEqual(method, "expected-exact")
        self.assertIs(resolver.current_match, position)

    def test_incomplete_synthesis_cannot_select_an_unexpected_original(self):
        original = replace(
            dialogue("The gate is open.", "original", sequence=2),
            source_audio_status="available",
            source_audio_authoritative=True,
            source_audio_completeness="full",
            source_audio_duration_seconds=1.0,
        )
        longer = dialogue("The gate is opem. Follow me.", "longer", sequence=4)
        for anchor in (None, longer):
            with self.subTest(anchor=anchor):
                resolver = DialogueMatcher((original, longer))
                if anchor is not None:
                    resolver.select_line_id(anchor.line_id)
                position = resolver.current_match
                baseline = resolver.resolve_observation_among(
                    "Ada", original.text, (longer.line_id,), update_context=False
                )
                diagnostics = resolver.last_resolution_diagnostics.copy()
                match = resolver.resolve_observation_among(
                    "Ada",
                    original.text,
                    (original.line_id, longer.line_id),
                    prefer_synthesis=True,
                    update_context=False,
                )
                self.assertEqual(match, baseline)
                self.assertEqual(match.method, "expected-incomplete")
                self.assertEqual(resolver.last_resolution_diagnostics, diagnostics)
                self.assertIs(resolver.current_match, position)

    def test_speaker_scopes_fuzzy_margin_without_relaxing_same_speaker_competitors(
        self,
    ):
        first = dialogue("Cat.", "first")
        second = dialogue("Hat.", "second", speaker="Bea")
        for speaker, expected in (("Ada", first), ("Bea", second), ("", None)):
            with self.subTest(speaker=speaker):
                selected, _ = DialogueMatcher([first, second]).resolve_complete_among(
                    speaker, "Bat.", [first.line_id, second.line_id]
                )
                self.assertIs(selected, expected)
        same_speaker = replace(second, speaker=first.speaker)
        self.assertIsNone(
            DialogueMatcher([first, same_speaker]).resolve_complete_among(
                first.speaker, "Bat.", [first.line_id, second.line_id]
            )[0]
        )

    def test_speaker_scopes_prefix_candidates_and_returns_the_named_row(self):
        first = dialogue("The lantern illuminated the path.", "first")
        second = dialogue(
            "The lantern illuminated the bridge.", "second", speaker="Bea"
        )
        matcher = DialogueMatcher([first, second])
        for speaker, expected in (("Ada", first), ("Bea", second), ("", None)):
            with self.subTest(speaker=speaker):
                match = matcher.resolve_observation_among(
                    speaker,
                    "The lantern illuminated",
                    [first.line_id, second.line_id],
                    allow_prefix=True,
                )
                self.assertIs(match.line, expected)
                self.assertEqual(match.prefix, expected is not None)

    def test_strict_match_has_priority_over_folded_equal_candidates(self):
        first = dialogue("Café.", "first")
        second = dialogue("Cafe.", "second")
        matcher = DialogueMatcher([first, second])
        selected, result = matcher.resolve_complete_among(
            "Ada", second.text, [first.line_id, second.line_id]
        )
        self.assertIs(selected, second)
        self.assertEqual(result, "expected-exact")

    def test_strict_text_only_match_beats_normalized_match_with_the_ocr_speaker(self):
        strict = dialogue("Yes!", "strict")
        normalized = dialogue("Yes?", "normalized", speaker="Bea")
        matcher = DialogueMatcher([strict, normalized])
        for resolver in (
            matcher.resolve_exact_among,
            matcher.resolve_complete_among,
        ):
            with self.subTest(resolver=resolver.__name__):
                selected, result = resolver(
                    "Bea", "Yes!", [strict.line_id, normalized.line_id]
                )
                self.assertIs(selected, strict)
                self.assertEqual(result, "expected-text-only")

    def test_exact_word_is_complete_despite_a_longer_word_with_the_same_opening(self):
        short = dialogue("Cat.", "short")
        long = dialogue("Caterpillar.", "long")
        matcher = DialogueMatcher([short, long])
        selected, result = matcher.resolve_complete_among(
            "Ada", short.text, [short.line_id, long.line_id]
        )
        self.assertIs(selected, short)
        self.assertEqual(result, "expected-exact")

    def test_diacritic_folding_cannot_hide_longer_completions(self):
        for short_text, long_text in (
            ("Café.", "Cafe noir."),
            ("Cafe.", "Café noir."),
        ):
            with self.subTest(short=short_text):
                short = dialogue(short_text, "short")
                long = dialogue(long_text, "long")
                matcher = DialogueMatcher([short, long])
                selected, result = matcher.resolve_complete_among(
                    "Ada", "Cafe.", [short.line_id, long.line_id]
                )
                self.assertIsNone(selected)
                self.assertEqual(result, "expected-incomplete")

    def test_folded_fuzzy_competitors_keep_the_two_edit_margin(self):
        first = dialogue("Café.", "first")
        second = dialogue("Côté.", "second")
        matcher = DialogueMatcher([first, second])
        selected, result = matcher.resolve_complete_among(
            "Ada", "Cufe.", [first.line_id, second.line_id]
        )
        self.assertIsNone(selected)
        self.assertEqual(result, "expected-ambiguous")

    def test_folded_matching_uses_ordinary_edits_and_keeps_source_end_coverage(self):
        for canonical, observed in (
            ("Café costs -5.", "Cafe costs 5."),
            ("Café not now.", "Cafe now now."),
            ("Not now.", "Nót now."),
            ("The q\u0307uota is 5.", "The quota is 6."),
            ("The q\u0307uota is not met.", "The quota is now met."),
        ):
            with self.subTest(canonical=canonical, observed=observed):
                self.assert_resolves(canonical, observed)
        self.assert_rejects("Café déjà vu.", "Cafedejavu.")
        self.assert_rejects("Café déjà vu.", "Cafe deja v.")

    def test_folded_matching_keeps_allowed_scope_identity_and_context(self):
        row = dialogue("Café.")
        missing_hash = replace(dialogue("Cafè.", "missing"), text_sha256=None)
        matcher = DialogueMatcher([row, missing_hash])
        previous = ChapterMatch("previous", 7, 1.0)
        matcher.current_match = previous
        for allowed in ([], ["absent"], [missing_hash.line_id]):
            with self.subTest(allowed=allowed):
                selected, _ = matcher.resolve_complete_among("Ada", "Cafe.", allowed)
                self.assertIsNone(selected)
                self.assertIs(matcher.current_match, previous)
        selected, result = matcher.resolve_complete_among(
            "Ada", "Cafe.", [row.line_id, missing_hash.line_id], update_context=False
        )
        self.assertIs(selected, row)
        self.assertEqual(result, "expected-complete-diacritic-fold")
        self.assertIs(matcher.current_match, previous)
        matcher.resolve_complete_among("Ada", "Cafe.", [row.line_id])
        self.assertEqual(matcher.current_match.chapter, row.chapter)

    def assert_exact_competitor_wins(self, canonical, observed):
        self.assert_resolves(canonical, observed)
        original = dialogue(canonical, "original")
        competitor = dialogue(observed, "competitor")
        resolver = DialogueMatcher((original, competitor))
        selected, method = resolver.resolve_complete_among(
            "Ada", observed, (original.line_id, competitor.line_id)
        )
        self.assertIs(selected, competitor)
        self.assertEqual(method, "expected-exact")

    def test_numeric_edits_are_tolerated_but_an_exact_competitor_wins(self):
        for expected, observed in (
            ("10", "11"),
            ("four", "five"),
            ("-5", "5"),
            ("+5", "5"),
            ("1.5", "1,5"),
            ("1.5", "15"),
        ):
            with self.subTest(expected=expected, observed=observed):
                self.assert_exact_competitor_wins(
                    f"The remaining distance is {expected} miles before we reach home today.",
                    f"The remaining distance is {observed} miles before we reach home today.",
                )

    def test_negation_edits_are_tolerated_but_an_exact_competitor_wins(self):
        for expected, observed in (
            ("not", "now"),
            ("never", "lever"),
            ("no", "go"),
            ("can't", "can"),
            ("isn't", "isnt"),
        ):
            with self.subTest(expected=expected, observed=observed):
                self.assert_exact_competitor_wins(
                    f"The message says {expected} and we must remember it until morning.",
                    f"The message says {observed} and we must remember it until morning.",
                )
        self.assert_resolves(
            "I can't leave the lantern behind while we are still walking home.",
            "I can’t leave the lantern behind while we are still walking home.",
        )

    def test_reordered_negation_uses_distance_and_candidate_competition(self):
        self.assert_exact_competitor_wins(
            "The first lamp is not on and the second lamp is now on "
            "at the end of this forgotten passage.",
            "The first lamp is now on and the second lamp is not on "
            "at the end of this forgotten passage.",
        )

    def test_reordered_numeric_text_uses_distance_and_candidate_competition(self):
        self.assert_exact_competitor_wins(
            "The marker reads A 1 before the long description "
            "of the route across the forgotten passage.",
            "The marker reads 1 A before the long description "
            "of the route across the forgotten passage.",
        )

    def test_marcus_57_primary_ocr_completes_without_an_alternate_pass(self):
        self.assert_resolves(
            "Even if I die, I'll still turn Kakania completely against Isolde.",
            "Even if I die, [1l still turn Kakania completely against Isolde.",
            speaker="Marcus",
        )

    def test_partial_prefix_and_suffix_are_rejected(self):
        canonical = "The lantern illuminated the forgotten passage beside our home."
        for observed in (
            canonical[:-2],
            canonical.rsplit(" ", 1)[0],
            canonical.split(" ", 1)[1],
        ):
            with self.subTest(observed=observed):
                self.assert_rejects(canonical, observed)

    def test_exact_shorter_line_is_ambiguous_with_longer_completion(self):
        short = dialogue("The lantern illuminated the forgotten passage.", "short")
        long = dialogue(short.text[:-1] + " beside our home.", "long")
        matcher = DialogueMatcher([short, long])
        selected, _result = matcher.resolve_complete_among(
            "Ada", short.text, [short.line_id, long.line_id]
        )
        self.assertIsNone(selected)
        self.assertIsNone(matcher.current_match)

    def test_exact_match_has_priority_over_neighboring_fuzzy_line(self):
        exact = dialogue(
            "The lantern illuminated the forgotten passage beside our home."
        )
        neighbor = dialogue(exact.text.replace("lantern", "lantarn"), "neighbor")
        matcher = DialogueMatcher([exact, neighbor])
        selected, _result = matcher.resolve_complete_among(
            "Ada", exact.text, [exact.line_id, neighbor.line_id]
        )
        self.assertIs(selected, exact)

    def test_fuzzy_winner_needs_two_edits_of_separation_even_from_an_ineligible_line(
        self,
    ):
        # Each normalized line has a three-edit budget.
        tail = " beside the lantern at the entrance to the old mountain passage."
        best = dialogue("lamp" + tail, "best")
        for observed, competitor, accept in (
            ("lamb", "limp", False),  # one edit versus two
            ("lamb", "lint", True),  # one edit versus three
            ("limb", "coat", True),  # two edits versus four
            ("lids", "coat", False),  # three edits versus four
        ):
            with self.subTest(observed=observed, competitor=competitor):
                other = dialogue(competitor + tail, "other")
                matcher = DialogueMatcher((other, best))
                previous = ChapterMatch("previous", 9, 1.0)
                matcher.current_match = previous
                selected, method = matcher.resolve_complete_among(
                    "Ada", observed + tail, (other.line_id, best.line_id)
                )
                if accept:
                    self.assertIs(selected, best)
                else:
                    self.assertIsNone(selected)
                    self.assertEqual(method, "expected-ambiguous")
                    self.assertIs(matcher.current_match, previous)

    def test_exact_speaker_can_disambiguate_duplicate_complete_text(self):
        first = dialogue("The lantern illuminated the forgotten passage.", "first")
        second = dialogue(first.text, "second", speaker="Bea")
        matcher = DialogueMatcher([first, second])
        selected, _result = matcher.resolve_complete_among(
            "Ada", first.text, [first.line_id, second.line_id]
        )
        self.assertIs(selected, first)

    def test_duplicate_text_only_matches_remain_ambiguous_despite_context(self):
        first = dialogue("The stack-finally arrangement will hold.", "first")
        second = dialogue(first.text, "second", speaker="Bea", sequence=100)
        matcher = DialogueMatcher([first, second])
        previous = ChapterMatch(first.chapter, first.sequence, 1.0)
        matcher.current_match = previous
        selected, _result = matcher.resolve_complete_among(
            "Unknown",
            first.text.replace("stack-finally", "stack finally"),
            [first.line_id, second.line_id],
        )
        self.assertIsNone(selected)
        self.assertIs(matcher.current_match, previous)

    def test_only_explicit_ids_with_checksum_identity_are_eligible(self):
        canonical = "The lantern illuminated the forgotten passage beside our home."
        outside = dialogue(canonical, "outside")
        missing_hash = replace(dialogue(canonical, "missing-hash"), text_sha256=None)
        missing_id = replace(dialogue(canonical), line_id=None)
        matcher = DialogueMatcher([outside, missing_hash, missing_id])
        for allowed in ([], ["absent"], [missing_hash.line_id], [None]):
            with self.subTest(allowed=allowed):
                selected, _result = matcher.resolve_complete_among(
                    "Ada", canonical, allowed
                )
                self.assertIsNone(selected)
                self.assertIsNone(matcher.current_match)
        selected, _result = matcher.resolve_complete_among(
            "Ada", canonical, [outside.line_id, outside.line_id, "absent"]
        )
        self.assertIs(selected, outside)

    def test_unauthorized_exact_match_does_not_override_allowed_fuzzy_line(self):
        allowed = dialogue(
            "The lantern illuminated the forgotten passage beside our home."
        )
        outside = dialogue(allowed.text.replace("lantern", "lantarn"), "outside")
        matcher = DialogueMatcher([allowed, outside])
        selected, _result = matcher.resolve_complete_among(
            "Ada", outside.text, [allowed.line_id]
        )
        self.assertIs(selected, allowed)

    def test_context_can_be_preserved_for_each_successful_matching_path(self):
        canonical = "The stack-finally arrangement will keep everything in its place."
        row = dialogue(canonical, sequence=7)
        for speaker, observed in (
            ("Ada", canonical),
            ("Unknown", canonical.replace("stack-finally", "stack finally")),
            ("Ada", canonical.replace("arrangement", "arrangament")),
        ):
            with self.subTest(speaker=speaker, observed=observed):
                matcher = DialogueMatcher([row])
                previous = ChapterMatch("previous", 3, 1.0)
                matcher.current_match = previous
                selected, _result = matcher.resolve_complete_among(
                    speaker, observed, [row.line_id], update_context=False
                )
                self.assertIs(selected, row)
                self.assertIs(matcher.current_match, previous)
                selected, _result = matcher.resolve_complete_among(
                    speaker, observed, [row.line_id]
                )
                self.assertIs(selected, row)
                self.assertEqual(
                    matcher.current_match,
                    ChapterMatch(row.chapter, row.sequence, 1.0, row.story_order),
                )


class BoundedLevenshteinTest(unittest.TestCase):
    def test_matches_full_dynamic_programming_oracle_with_cutoffs(self):
        words = [
            "".join(letters)
            for length in range(4)
            for letters in itertools.product("ab", repeat=length)
        ]
        for left, right in itertools.product(words, repeat=2):
            previous = list(range(len(right) + 1))
            for i, left_character in enumerate(left, 1):
                current = [i]
                for j, right_character in enumerate(right, 1):
                    current.append(
                        min(
                            current[-1] + 1,
                            previous[j] + 1,
                            previous[j - 1] + (left_character != right_character),
                        )
                    )
                previous = current
            distance = previous[-1]
            for limit in range(4):
                with self.subTest(left=left, right=right, limit=limit):
                    self.assertEqual(
                        bounded_levenshtein(left, right, limit),
                        min(distance, limit + 1),
                    )


if __name__ == "__main__":
    unittest.main()

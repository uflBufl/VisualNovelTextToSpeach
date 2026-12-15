import unittest

from vntts.speech.content_advice import (
    assess_speech_content,
    is_unrelated_speech_transcript,
    normalize_speech_text,
)


class SpeechContentAdviceTest(unittest.TestCase):
    def test_extra_sentence_requires_an_intact_script_and_distinct_speech(self):
        first = "We arrived before sunset."
        last = "Nobody was waiting outside."
        script = f"{first} {last}"
        extra = "She had love."
        for observed in (
            f"{extra} {first} {last}",
            f"{first} {extra} {last}",
            f"{first} {last} {extra}",
            f"{extra} We arrived before sunset, nobody was waiting outside.",
        ):
            with self.subTest(observed=observed):
                self.assertTrue(is_unrelated_speech_transcript(script, observed))

        for observed in (
            f"No, no, no! {script}",
            f"Not now. {script}",
            f"She arrived today. {script}",
            f"She had love, {script}",
            f"{extra} We arrived before sunrise. {last}",
            f"Trains depart at 12:45. {script}",
            f"{script} {last}",
        ):
            with self.subTest(observed=observed):
                self.assertFalse(is_unrelated_speech_transcript(script, observed))

    def test_replaced_sentence_uses_script_boundaries_even_if_asr_merges_lines(self):
        for before, after in (
            ("", " We found the others."),
            ("Doris was the only one left. ", " We found the others."),
            ("Doris was the only one left. ", ""),
        ):
            with self.subTest(before=before, after=after):
                self.assertTrue(
                    is_unrelated_speech_transcript(
                        before + "The tide brought her home." + after,
                        (before + "The soldiers crossed the river." + after)
                        .replace(".", "")
                        .lower(),
                    )
                )

    def test_sentence_check_preserves_names_ambiguous_asr_and_short_exclamations(self):
        prefix = "Doris was the only one left. "
        for expected, observed in (
            (
                "To the Nymphs born on Ephaistonos, it's a history soaked in horror.",
                "I don't even spawn on airfy stunus. It's a history soaked in horror.",
            ),
            ("Lady Hedone came home.", "Lady Heaton came home."),
            ("Where is Ephaistonos?", "Where is a fasten us?"),
            ("Aderyn!", "Add her in!"),
            ("The thunder rolls.", "A stranger walks away."),
            ("The tide brought her home.", "No, no, no!"),
            ("The tide brought her home.", ""),
            ("Trains depart at 12:45.", "Tomorrow someone walks away."),
            ("Sun light. Moon light.", "Sunlight moonlight."),
        ):
            with self.subTest(expected=expected, observed=observed):
                self.assertFalse(
                    is_unrelated_speech_transcript(prefix + expected, prefix + observed)
                )

    def test_case_punctuation_and_curly_apostrophes_preserve_raw_text(self):
        expected = "Wait, DON’T go!"
        observed = "wait don't go."
        advice = assess_speech_content(expected, observed)
        self.assertEqual(advice.status, "no_asr_mismatch")
        self.assertEqual(advice.issues, ())
        self.assertEqual(advice.expected_text, expected)
        self.assertEqual(advice.observed_text, observed)
        self.assertEqual(normalize_speech_text(expected), ("wait", "don't", "go"))

    def test_isolated_english_digits_match_words(self):
        for digit, word in zip(
            "0123456789",
            "zero one two three four five six seven eight nine".split(),
            strict=True,
        ):
            for expected, observed in ((digit, word), (word, digit)):
                with self.subTest(expected=expected, observed=observed):
                    self.assertEqual(
                        assess_speech_content(expected, observed).status,
                        "no_asr_mismatch",
                    )
        for text in ("Wait. 7", "Wait (7)", "Wait [7]", "seven keys six doors"):
            observed = "Wait seven" if text.startswith("Wait") else "7 keys 6 doors"
            self.assertEqual(
                assess_speech_content(text, observed).status, "no_asr_mismatch"
            )

    def test_research_controls_keep_review_categories_conservative(self):
        for expected, observed, status in (
            ("raincloud", "rain cloud", "boundary_variation"),
            ("selfsame", "self-same", "boundary_variation"),
            ("apart", "a part", "boundary_variation"),
            ("nowhere", "now here", "boundary_variation"),
            ("Aderyn", "Add her in", "uncertain_recognition"),
            ("Bechan", "B-chan", "uncertain_recognition"),
            ("Flamo Flurry", "flammoflurry", "uncertain_recognition"),
            ("Wait, what?", "Wait. What? Wine.", "review_possible_content_mismatch"),
            ("Wait what", "Wait what what", "review_possible_content_mismatch"),
            ("not ready", "ready", "review_possible_content_mismatch"),
            ("ready", "not ready", "review_possible_content_mismatch"),
            ("raincloud not ready", "rain cloud ready", "uncertain_recognition"),
            ("Wait what", "Wait which Wine", "uncertain_recognition"),
            ("not ready", "now very ready", "uncertain_recognition"),
            ("can", "can't", "uncertain_recognition"),
            ("closed", "close", "uncertain_recognition"),
            ("Don't", "Dont", "uncertain_recognition"),
            ("6", "7", "uncertain_recognition"),
            ("17", "7", "uncertain_recognition"),
            ("1 2", "12", "uncertain_recognition"),
            ("-7", "7", "uncertain_recognition"),
            ("6.7", "67", "uncertain_recognition"),
        ):
            with self.subTest(expected=expected, observed=observed):
                advice = assess_speech_content(expected, observed)
                self.assertEqual(advice.status, status)
                self.assertTrue(advice.issues)

    def test_issue_spans_show_insertions_deletions_and_mixed_replacements(self):
        added = assess_speech_content("Wait what", "Wait what Wine").issues
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0].kind, "possible_added_content")
        self.assertEqual(added[0].expected_words, ())
        self.assertEqual(added[0].observed_words, ("wine",))
        missing = assess_speech_content("not ready", "ready").issues
        self.assertEqual(missing[0].kind, "possible_missing_content")
        self.assertEqual(missing[0].expected_words, ("not",))
        self.assertEqual(missing[0].observed_words, ())
        mixed = assess_speech_content("Wait what", "Wait which Wine").issues
        self.assertEqual(len(mixed), 1)
        self.assertEqual(mixed[0].kind, "uncertain_recognition")
        self.assertEqual(mixed[0].expected_words, ("what",))
        self.assertEqual(mixed[0].observed_words, ("which", "wine"))

    def test_percentage_unit_is_part_of_the_spoken_amount(self):
        for written, spoken in (
            ("50%", "50 percent"),
            ("5 %", "five per cent"),
            ("2.5%", "2.5 percent"),
        ):
            for expected, observed in ((written, spoken), (spoken, written)):
                with self.subTest(expected=expected, observed=observed):
                    advice = assess_speech_content(expected, observed)
                    self.assertEqual(advice.status, "no_asr_mismatch")
        for expected, observed, issue in (
            ("Power is at 50%.", "Power is at 50.", "possible_missing_content"),
            ("Power is at 50.", "Power is at 50%.", "possible_added_content"),
        ):
            with self.subTest(expected=expected, observed=observed):
                advice = assess_speech_content(expected, observed)
                self.assertEqual(advice.status, "review_possible_content_mismatch")
                self.assertEqual([item.kind for item in advice.issues], [issue])
        self.assertNotEqual(
            assess_speech_content("50% to 80", "50 to 80%").status,
            "no_asr_mismatch",
        )

    def test_numeric_symbols_do_not_disappear_into_a_clean_match(self):
        for expected, observed in (
            ("-7", "+7"),
            ("- 7", "7"),
            ("−7", "seven"),
            (".7", "7"),
            ("6.7", "6,7"),
            ("6.7", "6 7"),
            ("17", "seventeen"),
            ("1 2", "one two"),
            ("+7 (800) 123-45-67", "7 800 123 45 67"),
            ("+7 (800) 123-45-67", "-7 (800) 123-45-67"),
        ):
            with self.subTest(expected=expected, observed=observed):
                advice = assess_speech_content(expected, observed)
                self.assertEqual(advice.status, "uncertain_recognition")
                self.assertIn(
                    "uncertain_numeric_format", {issue.kind for issue in advice.issues}
                )
        self.assertEqual(
            assess_speech_content("-7 and 6.7", "-7 and 6.7").status,
            "no_asr_mismatch",
        )

    def test_empty_or_punctuation_only_transcripts_remain_uncertain(self):
        for expected, observed in (
            ("Wait", ""),
            ("", "Wait"),
            ("", ""),
            ("Wait", "..."),
            ("...", "!"),
        ):
            with self.subTest(expected=expected, observed=observed):
                advice = assess_speech_content(expected, observed)
                self.assertEqual(advice.status, "uncertain_recognition")
                self.assertEqual(advice.issues[0].kind, "empty_transcript")

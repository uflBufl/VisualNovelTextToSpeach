import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.games.reverse1999.anecdote_actions import (
    anecdote_script,
    load_anecdote_script,
)
from vntts.reading.documents import ReadingDocument


class AnecdoteDocumentsTest(unittest.TestCase):
    def test_links_the_letter_to_its_preceding_entry_in_script_order(self):
        rows = [
            [90, 1, "location", "", "", "heading", 0, ""],
            [20, 2, "location", "", "", "heading", 0, ""],
            [11, 1, "v3a7EmailItem", "101", "", "", 0, ""],
            [12, 1, "aside", "", "", "narration", 0, ""],
            [21, 2, "control", "101", "", "action", 1, "9", "", "closed#open"],
        ]
        introductions = [
            [102, "letter-title", "", "other-body"],
            [101, "letter-title", "", "letter-body"],
        ]
        script = anecdote_script(
            rows,
            {
                "heading": "The Observatory",
                "narration": "The stars came out.",
                "action": "Tap to open the notebook",
                "letter-title": "<b>Letter</b>",
                "letter-body": "Dear friend,<br/><br><i>We arrived safely.</i>",
                "other-body": "Another letter in the same archive.",
            },
            introduction_rows=introductions,
        )
        self.assertEqual(
            script.documents_after,
            {
                "reverse1999:hero-story-plot:90": (
                    ReadingDocument(
                        "reverse1999:hero-story-introduce:101",
                        "Letter",
                        "Dear friend,\n\nWe arrived safely.",
                    ),
                )
            },
        )
        self.assertIn("Open the letter", script.hints["reverse1999:hero-story-plot:90"])
        self.assertEqual(
            script.hints["reverse1999:hero-story-plot:20"],
            "Tap to open the notebook.",
        )

    def test_keeps_the_manual_hint_when_the_letter_has_no_localized_body(self):
        script = anecdote_script(
            [
                [10, 1, "location", "", "", "", 0, ""],
                [11, 1, "v3a7EmailItem", "101", "", "", 0, ""],
            ],
            {"letter-title": "Letter"},
            introduction_rows=[[101, "letter-title", "", "letter-body"]],
        )
        self.assertFalse(script.documents_after)
        self.assertIn("Open the letter", script.hints["reverse1999:hero-story-plot:10"])

    def test_loads_plot_and_introduction_from_separate_selected_config_parts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            plot = root / "datacfg_1.dat"
            introduction = root / "datacfg_2.dat"
            plot.touch()
            introduction.touch()
            (root / "reverse1999-installation.json").write_text(
                json.dumps({"config_directory": str(root)}), encoding="utf-8"
            )
            loaded = {
                plot: {
                    "json_hero_story_plot": json.dumps(
                        [
                            "hero_story_plot",
                            [
                                [10, 1, "location", "", "", "", 0, ""],
                                [11, 1, "v3a7EmailItem", "101", "", "", 0, ""],
                            ],
                        ]
                    )
                },
                introduction: {
                    "json_hero_story_introduce": json.dumps(
                        ["hero_story_introduce", [[101, "title", "", "body"]]]
                    )
                },
                root / "language/json_language_en.json.dat": [
                    "language",
                    [["title", "Letter"], ["body", "The telescope is ready."]],
                ],
            }
            with (
                patch(
                    "vntts.games.reverse1999.anecdote_actions.get_config_directory",
                    return_value=root,
                ),
                patch(
                    "r1999extractor.reverse1999_config.load_encrypted_json",
                    side_effect=loaded.__getitem__,
                ),
            ):
                script = load_anecdote_script()
                loaded[introduction]["json_hero_story_introduce"] = "invalid JSON"
                incomplete = load_anecdote_script()

        self.assertEqual(
            script.documents_after["reverse1999:hero-story-plot:10"],
            (
                ReadingDocument(
                    "reverse1999:hero-story-introduce:101",
                    "Letter",
                    "The telescope is ready.",
                ),
            ),
        )
        self.assertFalse(incomplete.documents_after)
        self.assertEqual(incomplete.hints, script.hints)

import unittest

from vntts.games.reverse1999.urban_legends import urban_lines


def _story(story_id, start, title):
    return [12104, story_id, 0, "", 0, 0, "", 0, start, title]


def _step(step_id, story_id, transitions, text):
    return [step_id, story_id, "", transitions, "", text, ""]


class UrbanLegendsTests(unittest.TestCase):
    def test_imports_branches_and_distinct_book_text_under_their_own_stories(self):
        language = {
            "game": "<b>Column 77: Urban Legends</b>",
            "first": "Night Driving",
            "second": "Home Alone",
            "third": "Party Night",
            "start": "The driver checked her mirror.",
            "left": "She pulled over.",
            "right": "She pulled over. Then she called home.",
            "join": "A knock came on the window.",
            "first_ending": 'She heard a shout: "Go!"',
            "second_ending": "The driver recognized her friend.",
            "same_book": "\"She heard a shout: 'Go!'\"",
            "new_book": '"The driver recognized her friend. They took a shortcut home."',
            "unused": "A secret scene.",
            "review": "Worth noting down.",
        }
        tables = {
            "json_activity": [[12104, "game", "game", "", "", "", 165]],
            "json_activity165_story": [
                _story(1, 101, "first"),
                _story(2, 201, "second"),
                _story(3, 301, "third"),
            ],
            "json_activity165_step": [
                _step(109, 1, "-1", "second_ending"),
                _step(101, 1, "103#42|102#41|103#44|", "start"),
                _step(103, 1, "104", "left"),
                _step(102, 1, "104", "right"),
                _step(104, 1, "108|109|101", "join"),
                _step(108, 1, "-1", "first_ending"),
                _step(110, 1, "-1", "unused"),
                _step(201, 2, "-1", "start"),
                _step(301, 3, "-1", "start"),
            ],
            "json_activity165_ending": [
                [1, 1, 108, "same_book", "review"],
                [2, 1, 109, "new_book", "review"],
                [3, 2, 108, "unused", "review"],
                [4, 1, 110, "unused", "review"],
            ],
        }

        rows = list(urban_lines(tables, language))

        self.assertEqual(
            {row["collection_id"] for row in rows},
            {"reverse1999:branch-game:activity165:12104"},
        )
        self.assertEqual(
            {row["collection_title"] for row in rows}, {"Column 77: Urban Legends"}
        )
        self.assertEqual({row["collection_kind"] for row in rows}, {"branch_game"})
        self.assertTrue(all("map_content_kind" not in row for row in rows))
        groups = {}
        for row in rows:
            self.assertEqual(row["chapter"], row["episode_start_chapter"])
            groups.setdefault(row["chapter"], []).append(row)
        first, second, third = groups.values()
        self.assertEqual(
            [group[0]["episode_title"] for group in (first, second, third)],
            ["Night Driving", "Home Alone", "Party Night"],
        )
        self.assertEqual(
            [row["text"] for row in first],
            [
                language["start"],
                language["left"],
                language["right"],
                language["join"],
                language["first_ending"],
                language["second_ending"],
                language["new_book"],
            ],
        )
        for group in (first, second, third):
            self.assertEqual(
                [row["sequence"] for row in group], list(range(1, len(group) + 1))
            )
        self.assertEqual([row["text"] for row in second], [language["start"]])
        self.assertEqual([row["text"] for row in third], [language["start"]])
        self.assertEqual(first[-1]["source"], "json_activity165_ending")
        self.assertEqual(len({row["line_id"] for row in rows}), len(rows))

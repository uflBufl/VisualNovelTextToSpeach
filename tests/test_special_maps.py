import unittest

from vntts.games.reverse1999.special_maps import special_episodes


class SpecialMapTests(unittest.TestCase):
    def setUp(self):
        self.tables = {
            "json_chapter": [[311, "world", 0, 0, "7TH", "", "", "", "", 1]],
            "json_chapter_map": [[31101, 311]],
            "json_chapter_map_element": [
                [311102, 31101] + [""] * 9 + [904, "100602"],
                [311101, 31101] + [""] * 9 + [904, "100601"],
                [311103, 31101] + [""] * 9 + [4, "100601"],
            ],
            "json_hero_invitation": [
                [3, "Other", "9901", "", 311103, 9901, 9902],
                [2, "哑谜", "512901", "", 311102, 808501, 808502],
                [1, "星锑", "302501", "", 311101, 800501, 800502],
            ],
            "json_skin": [[302501, "regulus"]],
            "json_dialog_step": [[31, 31007, 1, "line", "npc", "512901", 1]],
        }
        self.language = {
            "world": "To the New World",
            "regulus": "Regulus",
            "npc": "Enigma",
        }
        self.available = {"9901", "9902", "808501", "808502", "800501", "800502"}

    def test_map_invites_follow_game_order_with_separate_revisit(self):
        links = special_episodes(self.tables, self.language, self.available)

        self.assertEqual(list(links), ["800501", "800502", "808501", "808502"])
        self.assertEqual(
            [episode.title for episode in links.values()],
            ["Regulus", "Regulus (Talk Again)", "Enigma", "Enigma (Talk Again)"],
        )
        self.assertEqual(
            [(episode.order, episode.start) for episode in links.values()],
            [(1, "800501"), (2, "800502"), (3, "808501"), (4, "808502")],
        )
        self.assertEqual(
            links["800501"].parent.collection(),
            {
                "collection_id": "reverse1999:main-story:7SP",
                "title": "7SP: To the New World",
                "kind": "main_story",
                "order": 15,
            },
        )

    def test_a_missing_visit_keeps_other_episode_positions_and_source_ids(self):
        links = special_episodes(
            self.tables, self.language, self.available - {"800501"}
        )
        self.assertEqual(list(links), ["800502", "808501", "808502"])
        visit = links["800502"]
        rows = [
            {"line_id": f"reverse1999:800502:{step}", "text": "Branch reply"}
            for step in (3, 10)
        ]
        for row in rows:
            visit.annotate(row)
        self.assertEqual([row["episode_order"] for row in rows], [2, 2])
        self.assertEqual(
            [row["line_id"] for row in rows],
            ["reverse1999:800502:3", "reverse1999:800502:10"],
        )

    def test_a_chapter_with_regular_levels_is_not_map_only(self):
        self.tables["json_episode"] = [[31101, 311]]

        self.assertEqual(
            special_episodes(self.tables, self.language, self.available), {}
        )

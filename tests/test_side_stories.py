import unittest

from vntts.games.reverse1999.side_stories import side_episodes
from vntts.games.reverse1999.story_parts import StoryParts


class SideEpisodeTests(unittest.TestCase):
    def test_numbered_parts_require_unambiguous_labels_and_consistent_links(self):
        labels = {
            "1": "【5.0】Story03.1",
            "8": "【5.0】Story03.2",
            "7": "【5.0】Story03.3",
        }
        self.assertEqual(StoryParts(labels).expand([1, 0]), ["1", "8", "7"])
        self.assertEqual(StoryParts(labels).expand([7, 1]), ["7", "1"])
        self.assertEqual(StoryParts(labels).expand([1, 2]), ["1", "2"])
        separate = StoryParts(labels, levels=[[1, 2], [8, 0]])
        self.assertEqual(separate.expand([8]), ["8"])
        for extra in ("【5.0】Story03.2", "【5.0】Story03.5"):
            self.assertEqual(StoryParts({**labels, "9": extra}).expand([1]), ["1"])
        duplicate = {**labels, "9": labels["8"]}
        self.assertEqual(
            StoryParts(duplicate, set(labels)).expand([1]), ["1", "8", "7"]
        )

    def test_board_levels_follow_surrounding_stage_links(self):
        tables = {
            "json_activity168_episode": [
                [30, 101, 0, 1, "STAGE 01", "start", 0, 11, 0],
                [30, 102, 0, 3, "STAGE 02", "board", 1001, 0, 0],
                [30, 103, 0, 1, "STAGE 03", "end", 0, 13, 0],
            ]
        }
        labels = {
            "11": "【4.3】Story01",
            "12": "【4.3】Story02.1",
            "20": "【4.3】Story02.2",
            "13": "【4.3】Story03",
        }
        links = side_episodes(
            tables, {"board": "Journey"}, set(labels), StoryParts(labels)
        )
        self.assertEqual(list(links), ["11", "12", "20", "13"])
        self.assertEqual((links["20"].title, links["20"].part), ("Journey", 1))
        self.assertEqual(links["13"].order, 3)
        labels["13"] = "【4.3】Other03"
        links = side_episodes(tables, {}, set(labels), StoryParts(labels))
        self.assertEqual(list(links), ["11", "13"])

    def test_activity_151_prologue_needs_a_named_parent_and_keeps_stage_numbers(self):
        language = {
            "chapter": "Light to the Tavern",
            "stage": "The Third and the Ninth",
        }
        activity = [11605, "", "", "", "", "", 151] + [0] * 12 + [308100]
        chapter = [16601, "chapter"] + [0] * 24 + [11605]
        episode = [1660101, 16601, 4, "stage", "", 0, 0, 308101, 0, 0]
        tables = {
            "json_activity": [activity],
            "json_chapter": [chapter],
            "json_episode": [episode],
        }

        links = side_episodes(tables, language, {"308100", "308101"})
        self.assertEqual(links["308100"].order, 0)
        self.assertEqual(links["308101"].order, 1)
        self.assertEqual(links["308101"].parent.title, "Light to the Tavern")

        episode[9] = 308100
        links = side_episodes(tables, language, {"308100", "308101"})
        self.assertEqual((links["308100"].order, links["308100"].part), (1, 1))
        self.assertEqual(side_episodes(tables, {}, {"308100", "308101"}), {})

    def test_legacy_replay_lists_provide_story_order_and_available_titles(self):
        links = side_episodes(
            {
                "json_activity": [
                    [11102, "melania", "", "", "", "", 108],
                    [11203, "", "tooth_fairy", "", "", "", 115],
                ],
                "json_activity108_story": [
                    [1, "1#1", 306201, 1],
                    [2, "2#101", 306202, 1],
                    [3, "2#102", 306203, 2],
                ],
                "json_activity115_tooth": [
                    [11203, 0, "title", "", 305301],
                    [11203, 1, "second", "", 305302],
                ],
            },
            {
                "melania": "Thief of the Thieves",
                "tooth_fairy": "The Old Teeth & The Worn Marks",
                "title": "Prologue: A Forgotten Place",
                "second": "Bloody Baby Teeth",
            },
            {"306201", "306202", "306203", "305301", "305302"},
        )

        self.assertEqual(
            list(links), ["306201", "306202", "306203", "305301", "305302"]
        )
        self.assertEqual(links["306202"].parent.title, "Thief of the Thieves")
        self.assertEqual((links["306202"].start, links["306202"].part), ("306201", 1))
        self.assertEqual(links["306203"].order, 2)
        self.assertEqual(links["305301"].title, "Prologue: A Forgotten Place")
        self.assertEqual(links["305302"].title, "Bloody Baby Teeth")

    def test_anecdote_continuation_keeps_the_episode_title_and_order(self):
        hero = [1, 1904, "", "", "", 302399, 0, 0, "anecdote", ""]
        episodes = [
            [190401, 1904, 0, "opening", "", 0, 0, 302301, 0, 0],
            [190402, 1904, 0, "second", "", 0, 0, 302302, 0, 302303],
        ]
        links = side_episodes(
            {"json_hero_story": [hero], "json_episode": episodes},
            {
                "anecdote": "After the Good Dream",
                "opening": "A Good Dream",
                "second": "Pointy Stick and Wooden Sword",
            },
            {"302301", "302302", "302303", "302399"},
        )

        self.assertEqual(list(links), ["302301", "302302", "302303"])
        part = links["302303"]
        self.assertEqual(part.parent.id, "reverse1999:anecdote:1904")
        self.assertEqual(part.title, "Pointy Stick and Wooden Sword")
        self.assertEqual((part.start, part.order, part.part), ("302302", 2, 1))

    def test_activity_220_uses_the_after_game_story_field(self):
        links = side_episodes(
            {
                "json_activity": [[13229, "title", "", "", "", "", 220]],
                "json_activity220_episode": [
                    [13229, 1322901, 0, 0, "first", 313501, 0, 2002, 313509],
                    [13229, 1322902, 0, 0, "second", 0, 0, 2003, 313510],
                ],
            },
            {
                "title": "An Unheated Gem",
                "first": "The Pyromancer",
                "second": "Playing God",
            },
            {"313501", "313509", "313510", "2002", "2003"},
        )

        self.assertEqual(list(links), ["313501", "313509", "313510"])
        self.assertEqual(
            links["313501"].parent.id, "reverse1999:character-story:activity220:13229"
        )
        self.assertEqual((links["313509"].start, links["313509"].part), ("313501", 1))
        self.assertEqual((links["313510"].start, links["313510"].order), ("313510", 2))

    def test_specific_character_event_table_prevents_duplicate_script_ownership(self):
        shadow = [0] * 27
        shadow[0], shadow[26] = 23501, 12305
        coastline = [0] * 27
        coastline[0], coastline[26] = 24501, 12405
        links = side_episodes(
            {
                "json_activity": [
                    [12305, "shadow", "", "", "", "", 151],
                    [12405, "coastline", "", "", "", "", 179],
                ],
                "json_chapter": [coastline, shadow],
                "json_episode": [
                    [2450101, 24501, 0, "coastline_stage", "", 0, 0, 310401, 0, 0],
                    [2350101, 23501, 0, "shadow_stage", "", 0, 0, 310401, 0, 0],
                ],
                "json_activity179_episode": [
                    [12405, 1240501, 0, 1, "", "coastline_stage", "", 0, 310801, 0]
                ],
            },
            {
                "shadow": "Shadow of the Sun",
                "shadow_stage": "Slithering Snails",
                "coastline": "Beyond the Coastline",
                "coastline_stage": "VIP Barrel Seat",
            },
            {"310401", "310801"},
        )

        self.assertEqual(links["310401"].parent.title, "Shadow of the Sun")
        self.assertEqual(links["310401"].title, "Slithering Snails")
        self.assertEqual(links["310801"].parent.title, "Beyond the Coastline")
        self.assertEqual(links["310801"].title, "VIP Barrel Seat")

    def test_side_encounters_follow_the_replay_table_order(self):
        links = side_episodes(
            {
                "json_activity": [[11306, "", "title", "", "", "", 120]],
                "json_activity120_episode": [
                    [
                        11306,
                        1,
                        0,
                        "STAGE 01",
                        1,
                        "stage",
                        "",
                        "",
                        "",
                        0,
                        "",
                        "",
                        307029,
                        307033,
                    ]
                ],
                "json_activity120_story": [
                    [11306, script]
                    for script in (307029, 307030, 307032, 307031, 307033)
                ],
            },
            {
                "title": "Between Dusts and Stars",
                "stage": "Celestial Bodies and Mythologies",
            },
            {str(script) for script in range(307029, 307034)},
        )

        self.assertEqual(
            list(links), ["307029", "307030", "307032", "307031", "307033"]
        )
        self.assertEqual(links["307032"].start, "307029")
        self.assertEqual(links["307032"].part, 2)

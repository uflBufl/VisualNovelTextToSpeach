import unittest

from vntts.games.reverse1999.releases import story_releases
from vntts.games.reverse1999.story_episodes import _Episode, _Parent


class StoryReleaseTest(unittest.TestCase):
    def test_versions_follow_maps_and_original_campaign_dates_instead_of_asset_order(
        self,
    ):
        def task(episode, start):
            return [0] * 7 + ["EpisodeFinish", str(episode)] + [0] * 8 + [start]

        def chapter(key, label, previous=0):
            return [key, "name", 0, 0, label, ""] + [0] * 3 + [1] + [0] * 4 + [previous]

        tables = {
            "json_chapter": [chapter(9, "21ST"), chapter(15, "21ST", 9)],
            "json_chapter_map": [[1, 9, 0, "v6a10_new"], [2, 15, 0, "v6a10_side"]],
            "json_episode": [[201, 20], [202, 9], [203, 30], [204, 40]],
            "json_bp_task": [
                task(201, "2031-02-01"),
                task(202, "2030-10-11"),
                task(203, "2030-9-3"),
                task(204, "2030-9-21"),
                task(201, "2030-9-5 04:00:00"),
            ],
        }
        parents = {
            f"reverse1999:main-story:{number}": _Parent(
                f"reverse1999:main-story:{number}", "Title", "main_story", order
            )
            for order, number in enumerate(("0", "1", "21", "21SP"))
        }
        episodes = {}
        for key, chapter_id in (
            ("normal", 30),
            ("first", 20),
            ("second", 40),
            ("unconfirmed", 50),
        ):
            parents[key] = _Parent(key, "Event", "event", chapter_id)
            episodes[key] = _Episode(parents[key], "Intro", 1, key)
        labels = {
            "normal": "【6.9】Adventure01",
            "first": "【S04】Trip01",
            "second": "【S04下篇】Athens01",
            "unconfirmed": "【S05】Future",
        }
        releases = story_releases(tables, {}, parents, episodes, labels)
        self.assertEqual(
            [
                key
                for key, _ in sorted(
                    releases.items(), key=lambda item: item[1]["order"]
                )
            ],
            [*list(parents)[:2], "normal", "first", "second", *list(parents)[2:4]],
        )
        self.assertEqual(
            [r["label"] for r in releases.values()],
            ["1.0", "1.0", "6.9", "S04", "S04", "6.10", "6.10"],
        )

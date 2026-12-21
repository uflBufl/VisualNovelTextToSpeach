import unittest

from vntts.games.reverse1999.branch_stories import branch_episodes

_ACTIVITY = 11202
_ACTIVITY_ROW = [_ACTIVITY, "", "activity_title", "", "", "", 114]
_LANGUAGE = {
    "activity_title": "One Flew Over the Old House",
    "final": "Final Test",
    "midterm": "<nobr>Mid-term</nobr> Exam",
    "classes": "Morning Classes",
    "canteen": "Canteen",
    "observe": "Observe the pot",
    "sonetto": "Sonetto",
}


def _event(
    event_id: int,
    story: int,
    kind: int,
    *,
    action: str = "",
    result: str = "",
    failure: int = 0,
) -> list:
    return (
        [_ACTIVITY, event_id, story, kind, "", action]
        + [0] * 7
        + [
            result,
            "",
            failure,
        ]
    )


class BranchEpisodeTests(unittest.TestCase):
    def test_untriggered_scenes_need_a_unique_authored_series_and_stay_separate(self):
        labels = {
            "3": "School【主框】1.5",
            "12": "School【主框】1.4",
            "23": "School【主框】1.6",
            "24": "Other【主框】1.5",
            "25": "School【主框】4.1",
            "26": "School【主框】4.1",
        }
        links = branch_episodes(
            {
                "json_activity": [_ACTIVITY_ROW],
                "json_activity114_round": [
                    [_ACTIVITY, 1, 1, 2, "classes", "", "", "", "23", 12]
                ],
            },
            _LANGUAGE,
            set(labels),
            labels,
        )
        self.assertEqual(list(links), ["12", "23", "3"])
        self.assertEqual(links["3"].title, "Additional scene 1.5")
        self.assertEqual(links["3"].start, "3")

    def test_exam_includes_all_results_once_in_the_same_scene(self):
        links = branch_episodes(
            {
                "json_activity": [_ACTIVITY_ROW],
                "json_activity114_round": [
                    [_ACTIVITY, 12, 1, 1, "final", "", "", "50003", "", 0],
                    [_ACTIVITY, 6, 1, 1, "midterm", "", "", "50002", "", 0],
                ],
                "json_activity114_event": [
                    _event(50003, 3056114, 5, result="3056116", failure=3056115),
                    _event(50002, 305683, 5, result="305684", failure=305684),
                ],
            },
            _LANGUAGE,
            {"3056114", "3056115", "3056116", "305683", "305684", "305681"},
        )

        self.assertEqual(
            list(links), ["305683", "305684", "3056114", "3056116", "3056115"]
        )
        self.assertEqual(
            [(ep.title, ep.start, ep.part, ep.order) for ep in links.values()],
            [
                ("Day 6 - Mid-term Exam", "305683", 0, 1),
                ("Day 6 - Mid-term Exam", "305683", 1, 1),
                ("Day 12 - Final Test", "3056114", 0, 2),
                ("Day 12 - Final Test", "3056114", 1, 2),
                ("Day 12 - Final Test", "3056114", 2, 2),
            ],
        )
        for scene in links.values():
            self.assertEqual(
                scene.parent.id, "reverse1999:branch-game:activity114:11202"
            )
            self.assertEqual(scene.parent.kind, "branch_game")
            self.assertEqual(scene.parent.title, "One Flew Over the Old House")

    def test_uses_round_and_guide_links_without_treating_other_guide_actions_as_scenes(
        self,
    ):
        links = branch_episodes(
            {
                "json_activity": [_ACTIVITY_ROW],
                "json_activity114_round": [
                    [_ACTIVITY, 2, 1, 2, "classes", "", "", "", "305675", 305674],
                    [_ACTIVITY, 1, 1, 2, "classes", "", "", "", "1#12401", 0],
                ],
                "json_guide_step": [
                    [12401, 10] + [0] * 18 + ["101#305669"],
                    [12401, 1] + [0] * 18 + ["105#305672"],
                    [12401, 2] + [0] * 18 + ["101#305668"],
                ],
            },
            _LANGUAGE,
            {"305668", "305669", "305672", "305674", "305675", "12401"},
        )

        self.assertEqual(
            [(key, scene.title) for key, scene in links.items()],
            [
                ("305668", "Day 1 - Morning Classes - Tutorial 1"),
                ("305669", "Day 1 - Morning Classes - Tutorial 2"),
                ("305674", "Day 2 - Morning Classes"),
                ("305675", "Day 2 - Morning Classes - Interlude"),
            ],
        )

    def test_groups_optional_events_by_location_and_character_and_deduplicates_classes(
        self,
    ):
        links = branch_episodes(
            {
                "json_activity": [_ACTIVITY_ROW],
                "json_activity114_event": [
                    _event(10101, 0, 1, result="3056109#3056144", failure=3056110),
                    _event(10102, 0, 1, result="3056109#3056144", failure=3056110),
                    _event(20101, 305640, 2),
                    _event(
                        20103,
                        3056129,
                        2,
                        action="observe",
                        result="3056131",
                        failure=3056130,
                    ),
                    _event(20107, 3056106, 2),
                    _event(30101, 305602, 3),
                ],
                "json_activity114_travel": [
                    [_ACTIVITY, 1, "canteen", "CANTEEN", "20101#20103", 20107],
                ],
                "json_activity114_meeting": [
                    [_ACTIVITY, 1, "sonetto", "Sonetto", "3023", 0, "30101"],
                ],
            },
            _LANGUAGE,
            {
                "3056109",
                "3056144",
                "3056110",
                "305640",
                "3056129",
                "3056130",
                "3056131",
                "3056106",
                "305602",
            },
        )

        self.assertEqual(
            [(key, scene.title) for key, scene in links.items() if not scene.part],
            [
                ("3056109", "Classes"),
                ("305640", "Canteen - Visit 1"),
                ("3056129", "Canteen - Visit 2 - Observe the pot"),
                ("3056106", "Canteen - Visit 3"),
                ("305602", "Sonetto - Meeting 1"),
            ],
        )
        self.assertEqual(
            [
                (key, scene.start, scene.part)
                for key, scene in links.items()
                if scene.part
            ],
            [
                ("3056144", "3056109", 1),
                ("3056110", "3056109", 2),
                ("3056131", "3056129", 1),
                ("3056130", "3056129", 2),
            ],
        )

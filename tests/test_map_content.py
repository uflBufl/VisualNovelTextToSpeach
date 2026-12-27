import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts import write_story_index_document

from vntts.dialogue_search import MemoryDialogueStore
from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.games.reverse1999.map_chapters import allows_caption, map_index, panel_labels
from vntts.games.reverse1999.map_content import include_map_content
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.reading.content import story_cache
from vntts.reading.content.dialogue_store import PreparedDialogueStore
from vntts.reading.content.story_index import inspect_story_index, open_reading_catalog
from vntts.reading.matching.matcher import DialogueMatcher

MAP_DIALOGUE = "json_chapter_map_element_dialog"
DIALOGUE_STEP = "json_dialog_step"
FRAGMENT = "json_chapter_map_fragment"


def _chapter(chapter_id, title_key, kind):
    row = [None] * 10
    row[0], row[1], row[9] = chapter_id, title_key, kind
    return row


def _episode(episode_id, *, opening=None, continuation=None, legacy=None):
    row = [None] * (46 if legacy else 10)
    row[0], row[7], row[9] = episode_id, opening, continuation
    if legacy:
        row[45] = legacy
    return row


def _marker(marker_id, episode_id, *, action=None, parameter=None, fragment=None):
    row = [None] * 26
    row[0], row[1] = marker_id, episode_id
    row[11], row[12] = action, parameter
    row[15], row[18], row[25] = f"marker_{marker_id}", f"action_{marker_id}", fragment
    return row


def _collection(collection_id, title, kind, order):
    return dict(collection_id=collection_id, title=title, kind=kind, order=order)


def _line(source, chapter, sequence, text, *, collection=None, voiced=False):
    line = dict(
        record_type="line",
        line_id=f"reverse1999:{source}:{chapter}:{sequence}",
        source=source,
        source_kind="story" if collection else "structured_dialogue",
        story_group=f"{source}:{chapter}",
        chapter=str(chapter),
        sequence=sequence,
        speaker="Ada",
        voice_character="Ada",
        text=text,
        speakable=True,
        audio_status="unchecked" if voiced else "no_audio",
        source_audio_status="available" if voiced else "absent",
    )
    if collection:
        line.update(
            collection_id=collection["collection_id"],
            collection_kind=collection["kind"],
        )
    return line


class MapContentImportTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.index = root / "story-index.jsonl"
        self.configs = root / "configs"

    def _write_index(self, lines, collections=()):
        metadata = dict(
            record_type="metadata",
            game="Reverse: 1999",
            language="en",
            line_count=len(lines),
            speakable_count=sum(line["speakable"] for line in lines),
            source_kind_counts=Counter(line["source_kind"] for line in lines),
            audio_status_counts=Counter(line["audio_status"] for line in lines),
        )
        if collections:
            metadata["collections"] = list(collections)
        self.index.write_text(
            "".join(json.dumps(row) + "\n" for row in (metadata, *lines)),
            encoding="utf-8",
        )

    def _import(self, language, tables):
        with patch(
            "vntts.games.reverse1999.map_content._load_tables",
            return_value=(language, tables),
        ):
            include_map_content(self.index, self.configs)
        metadata, *lines = map(json.loads, self.index.read_bytes().splitlines())
        return metadata, lines

    def test_selecting_an_encounter_includes_both_outcomes_in_one_job(self):
        self._write_scenes([22, 21, 20, 10])
        self._import(
            {"name": "School", "exam": "Final Test", "intro": "First day"},
            {
                "json_activity": [[9, "", "name", "", "", "", 114]],
                "json_activity114_round": [
                    [9, 1, 1, 1, "intro", "", "", "", "", 10],
                    [9, 12, 1, 1, "exam", "", "", "5", "", 0],
                ],
                "json_activity114_event": [[9, 5, 20, 5] + [""] * 9 + ["22", "", 21]],
            },
        )
        content = inspect_story_index(self.index)
        intro, exam = content.selections
        self.assertEqual(exam.episode_titles, ("Day 12 - Final Test",))
        store = PregenerationJobStore(self.index.parent / "jobs")
        job = store.create_or_resume(content, [exam.selection_id])
        self.assertEqual(job.selected_line_ids, ("game:20", "game:22", "game:21"))
        self.assertNotIn(intro.line_ids[0], job.selected_line_ids)
        (selected,) = store.selected_content(job).selections
        self.assertEqual(selected.selection_id, exam.selection_id)
        self.assertEqual(selected.line_ids, exam.line_ids)

    def test_roguelike_replays_keep_all_endings_under_each_game_once(self):
        def mode(key, name, function):
            return [key, "", name, "", "", "", 100, 0, "", f"OpenFunction={function}"]

        self._write_scenes([31, 30, 22, 21, 20, 12, 11, 10])
        _, lines = self._import(
            {
                "a": "Mountain",
                "b": "Dusks",
                "c": "Silence",
                "paper": "A story from the city.",
            },
            {
                "json_activity": [
                    mode(1, "a", 72),
                    mode(2, "b", 74),
                    mode(3, "c", 85),
                    mode(4, "b", 74),
                ],
                "json_rogue_const": [[9, "10", ""], [8, "20", ""]],
                "json_rogue_ending": [[1, "First", 12], [2, "Second", 11]],
                "json_rouge_story_list": [
                    [1, 2, "21#22", 2],
                    [1, 1, "20#21", 1],
                ],
                "json_rouge_ending": [[1, "", "First", 21], [2, "", "Second", 22]],
                "json_rouge2_story_list": [
                    [1, "30", ""],
                    [2, "20", "99"],
                    [3, "31", ""],
                ],
                "json_rouge2_illustration_list": [[99, 0, "", "", 2, "", "paper"]],
                "json_rouge2_ending": [[1, "First", 31]],
            },
        )
        content = inspect_story_index(self.index)
        rows = {r["line_id"]: r for r in lines}
        self.assertEqual(
            [
                (s.title, [rows[k]["chapter"] for k in s.line_ids])
                for s in content.selections
            ],
            [
                ("Mountain", ["10", "12", "11"]),
                ("Dusks", ["20", "21", "22"]),
                ("Silence", ["30", "json_rouge2_illustration_list:99", "31"]),
            ],
        )
        self.assertTrue(
            all(s.kind == "branch_game" and not s.is_stage for s in content.selections)
        )
        store = PregenerationJobStore(self.index.parent / "jobs")
        story = content.selections[-1]
        job = store.create_or_resume(content, [story.selection_id])
        self.assertEqual(job.selected_line_ids, story.line_ids)
        self.assertEqual(
            rows[job.selected_line_ids[1]]["text"], "A story from the city."
        )
        self.assertEqual(
            store.selected_content(job).selections[0].selection_id, story.selection_id
        )

    def test_map_panel_labels_survive_both_reading_catalog_paths(self):
        labels = [["Morning news", "Read the newspaper"]]
        write_story_index_document(
            self.index,
            {"game": "Reverse: 1999", "language": "en", "map_panel_labels": labels},
            [
                dict(
                    _line(MAP_DIALOGUE, 41, 1, "The gate is still open."),
                    chapter="map:dialogue:harbor",
                    kind="dialogue",
                )
            ],
        )
        expected = [("Morning news", "Read the newspaper")]
        self.assertEqual(
            list(panel_labels(open_reading_catalog(self.index).store)), expected
        )
        with (
            patch.object(story_cache, "story_catalog_minimum_bytes", 0),
            patch.object(
                story_cache, "get_local_data_directory", return_value=self.index.parent
            ),
        ):
            store = open_reading_catalog(self.index).store
            with store.catalog:
                self.assertEqual(list(panel_labels(store)), expected)

    def test_map_rules_use_admitted_identity_for_both_stores_and_optional_loading(self):
        for metadata, is_reverse in (
            ({"game": "Independent novel"}, False),
            ({"game": "Reverse: 1999", "game_id": "unrelated"}, False),
            ({"game": "Localized name", "game_id": "reverse1999"}, True),
            ({"game": "Reverse: 1999"}, True),
        ):
            write_story_index_document(
                self.index,
                {
                    **metadata,
                    "language": "en",
                    "map_panel_labels": [["Heading", "Open"]],
                },
                [
                    dict(
                        _line(MAP_DIALOGUE, 39, 1, "The gate is still open."),
                        chapter="map:dialogue:harbor",
                        kind="dialogue",
                    ),
                    dict(
                        _line(MAP_DIALOGUE, 40, 1, "This is the prologue."),
                        chapter="map:prologue",
                        kind="dialogue",
                    ),
                ],
            )
            for indexed in (False, True):
                with (
                    self.subTest(metadata=metadata, indexed=indexed),
                    patch.object(
                        story_cache,
                        "story_catalog_minimum_bytes",
                        0 if indexed else 10**6,
                    ),
                    patch.object(
                        story_cache,
                        "get_local_data_directory",
                        return_value=self.index.parent,
                    ),
                ):
                    store = DialogueMatcher.load_optional(self.index).store
                    if indexed:
                        self.addCleanup(store.catalog.close)
                    (dialogue,) = store.chapter_rows("map:dialogue:harbor")
                    (ordinary,) = store.chapter_rows("map:prologue")
                    self.assertEqual(map_index(store) is not None, is_reverse)
                    self.assertEqual(bool(tuple(panel_labels(store))), is_reverse)
                    self.assertEqual(
                        allows_caption(store, dialogue, ()), not is_reverse
                    )
                    self.assertTrue(allows_caption(store, ordinary, ()))

    def test_pack_binding_does_not_change_map_rules_for_other_users_of_cached_rows(
        self,
    ):
        write_story_index_document(
            self.index,
            {"game": "Reverse: 1999", "language": "en"},
            [
                dict(
                    _line(MAP_DIALOGUE, 41, 1, "The gate is still open."),
                    chapter="map:dialogue:harbor",
                    kind="dialogue",
                )
            ],
        )
        with patch.object(
            story_cache, "get_local_data_directory", return_value=self.index.parent
        ):
            for cutoff in (0, 10**6):
                with patch.object(story_cache, "story_catalog_minimum_bytes", cutoff):
                    for binding in ("other", "reverse1999", "Reverse: 1999", None):
                        with self.subTest(game_id=binding, cutoff=cutoff):
                            store = open_reading_catalog(
                                self.index, game_id=binding
                            ).store
                            if not cutoff:
                                self.addCleanup(store.catalog.close)
                            self.assertEqual(
                                map_index(store) is not None, binding != "other"
                            )

    def test_new_reverse_note_only_replaces_archived_reverse_paragraphs(self):
        chapter = "map:note:journal"
        write_story_index_document(
            self.index,
            {"game": "Reverse: 1999", "language": "en"},
            [
                dict(
                    _line(FRAGMENT, 41, 1, "The whole note."),
                    chapter=chapter,
                    kind="dialogue",
                )
            ],
        )
        with (
            patch.object(story_cache, "story_catalog_minimum_bytes", 0),
            patch.object(
                story_cache, "get_local_data_directory", return_value=self.index.parent
            ),
        ):
            current = open_reading_catalog(self.index).store
            self.addCleanup(current.catalog.close)
        (note,) = current.chapter_rows(chapter)
        archived = tuple(
            replace(note, line_id=f"older:{n}", sequence=n) for n in (2, 3)
        )
        other = replace(note, line_id="novel:2", sequence=2)
        mixed = PreparedDialogueStore(
            (
                ("reverse1999", MemoryDialogueStore(archived)),
                ("novel", MemoryDialogueStore((other,))),
            ),
            (current,),
        )
        with patch.object(
            current, "chapter_ids", wraps=current.chapter_ids
        ) as chapters:
            self.assertEqual(mixed.chapter_rows(chapter), (note, other))
            self.assertLessEqual(chapters.call_count, 1)
        self.assertTrue(allows_caption(mixed, other, ()))
        self.assertFalse(allows_caption(mixed, note, ()))

    def test_flat_catalog_keeps_selectable_chapters_with_or_without_notes(self):
        language = {"area": "The Pier", "text": "The gate is still open."}
        for with_note in (False, True):
            with self.subTest(with_note=with_note):
                write_story_index_document(
                    self.index,
                    {"game": "Reverse: 1999", "language": "en"},
                    [
                        dict(
                            _line("json_story_step_101", 101, 1, "Welcome home."),
                            kind="dialogue",
                            line_id="original",
                        )
                    ],
                )
                tables = {
                    "json_chapter": [[8, "area"]],
                    "json_explore_story": [[8, 41, None, None, None, None, "text"]],
                }
                self._import(language, tables if with_note else {})
                self.assertFalse(reverse_catalog.is_outdated(self.index))
                content = inspect_story_index(self.index)
                ids = {s.selection_id for s in content.selections}
                expected = {"chapter:101"}
                if with_note:
                    expected.add("reverse1999:exploration:8:map:all")
                self.assertEqual(ids, expected)
                store = PregenerationJobStore(self.index.parent / "jobs")
                job = store.create_or_resume(content, ("chapter:101",))
                self.assertEqual(job.selected_line_ids, ("original",))
                selected = store.selected_content(job)
                self.assertEqual(
                    [s.selection_id for s in selected.selections], ["chapter:101"]
                )

    def test_fragment_parent_follows_opening_and_legacy_continuation_assets(self):
        harbor = _collection("main:harbor", "The Harbor", "main_story", 1)
        train = _collection("main:train", "The Train", "main_story", 2)
        story = [
            _line("json_story_step_12001", 12001, 1, "We are here.", collection=harbor),
            _line("json_story_step_12002", 12002, 1, "Let's go.", collection=train),
        ]
        self._write_index(story, (harbor, train))
        language = {
            "harbor_body": "Ships must dock before sunset.",
            "train_body": "Repairs continue after midnight.",
        }
        tables = {
            "json_chapter": [_chapter(1, "same_chapter", 1)],
            "json_chapter_map": [[101, 1], [102, 1]],
            "json_episode": [
                _episode(101, opening=12001),
                _episode(102, opening=12001, legacy=103),
                _episode(103, opening=99999, continuation=12002),
            ],
            "json_chapter_map_element": [
                _marker(201, 101, fragment=301),
                _marker(202, 102, fragment=302),
            ],
            FRAGMENT: [
                [301, None, None, 3, "harbor_body"],
                [302, None, None, 3, "train_body"],
            ],
        }

        metadata, lines = self._import(language, tables)

        self.assertEqual(lines[: len(story)], story)
        self.assertEqual(metadata["collections"], [harbor, train])
        self.assertEqual(
            [
                (line["map_marker_id"], line["collection_id"], line["collection_kind"])
                for line in lines[len(story) :]
            ],
            [(201, "main:harbor", "main_story"), (202, "main:train", "main_story")],
        )

    def test_event_campaign_keeps_one_episode_per_game_entry_and_existing_audio(self):
        def campaign(key, name, activity):
            return _chapter(key, name, 201) + [None] * 16 + [activity]

        def activity(key, kind):
            return [key] + [None] * 5 + [kind] + [None] * 12 + [200100]

        def episode(key, owner, title, opening, continuation=0):
            row = _episode(key, opening=opening, continuation=continuation)
            row[1], row[3] = owner, title
            return row

        def scene(asset):
            return dict(
                _line(f"json_story_step_{asset}", asset, 1, "The ferry is ready."),
                line_id=f"game:{asset}",
                source_kind="story",
                story_group=None,
                kind="dialogue",
            )

        ordinary = _collection("original", "Story", "main_story", 1)
        story = dict(
            scene(100101), collection_id="original", collection_kind="main_story"
        )
        # The extractor orders scenes by asset. Continuations need not be
        # adjacent to their opening, or even have a higher asset number.
        original = dict(
            scene(200103),
            audio_status="installed",
            source_audio_status="available",
            source_audio_id="41",
            source_bank="activityvoc_guide.bnk",
            source_event="play_activityvoc_guide_41",
            source_media_ids=[41],
            available_media_ids=[41],
        )
        scenes = [
            story,
            scene(200100),
            scene(200101),
            scene(200102),
            original,
            scene(200104),
            scene(200105),
            scene(300100),
        ]
        write_story_index_document(
            self.index,
            {
                "game": "Reverse: 1999",
                "language": "en",
                "collections": [ordinary],
                "story_group_counts": {},
            },
            scenes,
        )
        language = {
            "event": "The <nobr>Harbor Fair</nobr>",
            "opening": "Setting Out",
            "later": "Home Again",
            "bonus": "The Side Story",
            "body": "The harbor will open tomorrow.",
        }
        tables = {
            "json_activity": [activity(10, 113), activity(11, 202), activity(12, 151)],
            "json_chapter": [
                campaign(7, "event", 10),
                campaign(8, "bonus", 11),
                campaign(9, "other", 12),
            ],
            "json_chapter_map": [[71, 7]],
            "json_episode": [
                episode(71, 7, "opening", 200103, 200101),
                episode(70, 7, "later", 0, 200102),
                episode(72, 7, "later", 200103, 200101),
                episode(73, 7, "later", 100101),
                episode(81, 8, "later", 200104),
                episode(91, 9, "opening", 300100),
            ],
            "json_chapter_map_element": [_marker(1, 71, fragment=5)],
            FRAGMENT: [[5, None, None, 3, "body"]],
        }
        metadata, lines = self._import(language, tables)
        self.assertEqual(
            [r["line_id"] for r in lines[:-1]], [r["line_id"] for r in scenes]
        )
        self.assertEqual(lines[0]["collection_id"], "original")
        self.assertNotIn("event_episode_order", lines[6])
        self.assertNotIn("event_episode_order", lines[7])
        self.assertEqual(lines[4]["source_media_ids"], [41])
        self.assertEqual(lines[4]["source_audio_status"], "available")
        self.assertEqual(lines[2]["episode_start_chapter"], "200103")
        self.assertEqual(lines[2]["episode_title"], "Setting Out")
        self.assertEqual(lines[3]["episode_start_chapter"], "200102")
        self.assertEqual(lines[4]["collection_title"], "The Harbor Fair")
        self.assertEqual(lines[4]["collection_id"], lines[-1]["collection_id"])
        self.assertEqual(metadata["story_group_counts"][lines[4]["story_group"]], 4)
        content = inspect_story_index(self.index)
        event = [s for s in content.selections if s.kind == "event"]
        self.assertEqual(
            [s.title for s in event],
            [
                "The Harbor Fair - Prologue",
                "The Harbor Fair - Episode 1",
                "The Harbor Fair - Episode 2",
                "The Harbor Fair - Map notes",
                "The Side Story - Episode 1",
            ],
        )
        self.assertEqual(event[1].line_ids, ("game:200103", "game:200101"))
        self.assertEqual(
            (event[1].original_audio_lines, event[1].generation_lines), (1, 1)
        )
        store = PregenerationJobStore(self.index.parent / "jobs")
        job = store.create_or_resume(
            content, [event[1].selection_id, event[3].selection_id]
        )
        subset = store.selected_content(job)
        self.assertEqual(
            [s.title for s in subset.selections], [event[1].title, event[3].title]
        )

    def _write_scenes(self, assets):
        write_story_index_document(
            self.index,
            {"game": "Reverse: 1999", "language": "en"},
            [
                dict(
                    _line(f"json_story_step_{asset}", asset, 1, "The ferry is ready."),
                    line_id=f"game:{asset}",
                    source_kind="story",
                    kind="dialogue",
                )
                for asset in assets
            ],
        )

    def test_event_includes_intermediate_scene_in_authored_order(self):
        self._write_scenes([101, 102, 103, 104])
        level = _episode(71, opening=103, continuation=101)
        level[1], level[3] = 7, "name"
        tables = {
            "json_activity": [[8, "", "", "", "", "", 113]],
            "json_chapter": [_chapter(7, "event", 201) + [None] * 16 + [8]],
            "json_episode": [level],
        }
        labels = {
            "101": "【4.9】Festival13.3",
            "102": "【4.8】Festival13.2",
            "103": "【4.9】Festival13.1",
            "104": "【4.9】Festival13.2",
        }
        with patch(
            "vntts.games.reverse1999.map_content.story_labels", return_value=labels
        ):
            self._import({"event": "Festival", "name": "The Fair"}, tables)
        content = inspect_story_index(self.index)
        selection = next(s for s in content.selections if s.kind == "event")
        self.assertEqual(selection.line_ids, ("game:103", "game:104", "game:101"))

    def test_archive_parts_and_new_levels_follow_named_chapters(self):
        def chapter(key, label):
            row = _chapter(key, "chapter", 1)
            row[4] = label
            return row

        def level(key, owner, title, **kwargs):
            row = _episode(key, **kwargs)
            row[1], row[3] = owner, title
            return row

        self._write_scenes([100, 301, 302, 303, 304, 500, 501])
        tables = {
            "json_chapter": [chapter(777, "27TH"), chapter(778, "27SP")],
            "json_episode": [
                level(71, 777, "title", legacy=31),
                level(31, 27, "", opening=303, continuation=301),
                level(70, 777, "second", opening=304),
                level(86, 778, "special", opening=500, continuation=501),
            ],
            "json_handbook_story_chapter": [
                [1, 1, 0, "prologue", ""],
                [21, 1, 0, "chapter", ""],
            ],
            "json_handbook_story_group": [
                [123, 0, 1, 0, "start", "", "", "", "", "100"],
                [211, 0, 21, 31, "short", "", "", "", "", "303#302#301"],
            ],
        }
        language = {
            "chapter": "Harbor",
            "prologue": "Before",
            "start": "The Tide",
            "title": "The Crossing",
            "second": "Arrival",
            "special": "Afterwards",
            "short": "Crossing",
        }
        self._import(language, tables)
        content = inspect_story_index(self.index)
        intro, first, second, special = content.selections
        self.assertEqual(intro.title, "Prologue: Before - Episode 1")
        self.assertEqual(first.title, "Chapter 27: Harbor - Episode 1")
        self.assertEqual(first.episode_titles, ("The Crossing",))
        self.assertEqual(first.line_ids, ("game:303", "game:302", "game:301"))
        self.assertEqual(second.title, "Chapter 27: Harbor - Episode 2")
        self.assertEqual(special.title, "27SP: Harbor - Episode 1")
        self.assertEqual(special.line_ids, ("game:500", "game:501"))
        store = PregenerationJobStore(self.index.parent / "jobs")
        job = store.create_or_resume(content, [second.selection_id])
        (selected,) = store.selected_content(job).selections
        self.assertEqual(
            (selected.title, selected.line_ids), (second.title, second.line_ids)
        )

    def test_college_keeps_named_nodes_including_illustrated_reading_club_text(self):
        self._write_scenes([800841])
        language = {
            "theme": "Winter Seminar",
            "title": "The tutor",
            "card": "A letter",
            "note": "See you tomorrow.",
            "talk": "The classroom",
            "speaker": "Ada",
            "text": "Welcome back.",
        }

        def node(key, title, action, target):
            return [key, 8, title, None, None, None, None, None, None, action, target]

        tables = {
            "json_college_story_theme": [[8, "theme"]],
            "json_college_story_node": [
                node(91, "card", "fragment", 40),
                node(7, "title", "avg#1", 800841),
                node(6, "talk", "imageText1#1", 20),
            ],
            "json_college_story_dialog": [[20, 1, None, None, "speaker", "text", 1]],
            FRAGMENT: [[40, "card", "picture", 1, "note"]],
        }
        metadata, lines = self._import(language, tables)
        self.assertEqual(lines[0]["episode_title"], "The tutor")
        self.assertEqual(lines[0]["collection_id"], lines[-1]["collection_id"])
        self.assertEqual(metadata["map_panel_labels"], [])
        self.assertIn(language["note"], [row["text"] for row in lines])
        content = inspect_story_index(self.index)
        card, scene, talk = content.selections
        self.assertEqual({s.kind for s in content.selections}, {"college"})
        self.assertEqual(
            [s.title for s in content.selections],
            [
                "Winter Seminar - A letter",
                "Winter Seminar - The tutor",
                "Winter Seminar - The classroom",
            ],
        )
        self.assertTrue(card.is_map_content)
        self.assertTrue(scene.is_stage)
        self.assertEqual(talk.speakers, ("Ada",))
        store = PregenerationJobStore(self.index.parent / "jobs")
        job = store.create_or_resume(content, [card.selection_id, talk.selection_id])
        self.assertEqual(
            [s.title for s in store.selected_content(job).selections],
            [card.title, talk.title],
        )

    def test_note_keeps_long_paragraphs_and_splits_oversized_prose_at_sentences(self):
        self._write_index([])
        sentence = "The road was long and the air was still."
        paragraph = " ".join([sentence] * 10)
        _, rows = self._import(
            {
                "name": "Island",
                "title": "The journey",
                "scene": f"{paragraph}\n\nSubject: The road\nAnalysis:\n{paragraph} {paragraph}",
            },
            {
                "json_chapter": [_chapter(1, "name", 1)],
                "json_chapter_map": [[2, 1]],
                "json_chapter_map_element": [_marker(3, 2, fragment=4)],
                FRAGMENT: [[4, "title", None, 101, "scene"]],
            },
        )
        title, first, subject, second, last = (row["text"] for row in rows)
        self.assertEqual((title, first), ("The journey", paragraph))
        self.assertEqual(subject, "Subject: The road")
        self.assertTrue(second.startswith("Analysis: "))
        self.assertTrue(second.endswith(sentence))
        self.assertEqual(f"{second} {last}", f"Analysis: {paragraph} {paragraph}")

    def test_note_layout_survives_import_without_splitting_inline_emphasis(self):
        self._write_index([])
        _, rows = self._import(
            {
                "name": "The island",
                "title": "The rehearsal",
                "scene": (
                    "<b>Thursday, May 2</b><br><b>Act one</b>\n"
                    "<b>Jo:</b> Was <i>that</i> you?\n"
                    "<b>Lee:</b> Of course! <i>(Exit.)</i>\n"
                    "<i>[Another hand] Check the date.</i>\n"
                    "<b>1936</b>\nA new start."
                ),
                "letter": "Dear Lee,\u200b\n<br>Thanks for the\nletter.\n\n"
                '2. Recordings\n    No. 00-1-1 "Wait."\n    No. 00-1-2 "Why?"',
            },
            {
                "json_chapter": [_chapter(1, "name", 1)],
                "json_chapter_map": [[2, 1]],
                "json_chapter_map_element": [_marker(3, 2, fragment=4)],
                FRAGMENT: [[4, "title", None, 101, "scene"]],
                "json_explore_story": [[1, 5, "", None, None, None, "letter"]],
            },
        )
        self.assertEqual(
            [row["text"] for row in rows],
            [
                "The rehearsal",
                "Thursday, May 2",
                "Act one",
                "Jo: Was that you?",
                "Lee: Of course!",
                "(Exit.)",
                "[Another hand]",
                "Check the date.",
                "1936 A new start.",
                "Dear Lee, Thanks for the letter.",
                "2. Recordings",
                'No. 00-1-1 "Wait."',
                'No. 00-1-2 "Why?"',
            ],
        )
        self.assertTrue(all(row["speaker"] == "Narrator" for row in rows))
        self.assertEqual(rows[4]["next_text"], "(Exit.)")
        self.assertEqual(rows[5]["previous_text"], "Lee: Of course!")

    def test_event_and_exploration_notes_get_clean_ordered_text_and_collections(self):
        original = _line(MAP_DIALOGUE, 41, 1, "An unrelated conversation.")
        self._write_index([original])
        language = {
            "event_name": "<b>The Harbor Fair</b>",
            "marker_201": "Morning news",
            "action_201": "Read the newspaper",
            "exploration_name": "Northern Pier",
            "gazette_title": "  <b>Harbor   Gazette</b>  ",
            "gazette_body": "<line-height=135%><i>Sa\u200blt &amp; iron.</i></line-height=135%><br/>The ferry<space=5>stopped at ████."
            "{p}{img}<Ferry> Passengers waited until dawn.",
            "exploration_title": "Dock Rules",
            "exploration_body": "Dock Rules{p}{p}Ring the bell on arrival.",
        }
        tables = {
            "json_chapter": [
                _chapter(7, "event_name", 2),
                _chapter(8, "exploration_name", 1),
            ],
            "json_chapter_map": [[101, 7]],
            "json_episode": [_episode(101, opening=99999)],
            "json_chapter_map_element": [
                _marker(201, 101, fragment=3701),
                _marker(202, 101, action=3701, parameter=3701),
            ],
            FRAGMENT: [[3701, "gazette_title", None, 101, "gazette_body"]],
            "json_explore_story": [
                [8, 303, "exploration_title", None, None, None, "exploration_body"],
            ],
        }

        metadata, (unchanged, *notes) = self._import(language, tables)

        event = "reverse1999:event:chapter:7"
        exploration = "reverse1999:exploration:8"
        self.assertEqual(unchanged, original)
        self.assertEqual(
            metadata["collections"],
            [
                _collection(event, "The Harbor Fair", "event", 7),
                _collection(exploration, "Northern Pier", "exploration", 8),
            ],
        )
        self.assertEqual(
            [
                (
                    row["collection_id"],
                    row["map_marker_id"],
                    row["sequence"],
                    row["text"],
                )
                for row in notes
            ],
            [
                (event, 201, 0, "Harbor Gazette"),
                (event, 201, 1, "Salt & iron. The ferry stopped at ..."),
                (event, 201, 2, "<Ferry> Passengers waited until dawn."),
                (exploration, 303, 1, "Dock Rules"),
                (exploration, 303, 2, "Ring the bell on arrival."),
            ],
        )
        self.assertEqual(notes[0]["map_marker_title"], "Morning news")
        self.assertIn(
            ["Morning news", "Read the newspaper"], metadata["map_panel_labels"]
        )
        self.assertEqual(notes[0]["episode_title"], "Harbor Gazette")
        self.assertEqual(notes[1]["previous_text"], "Harbor Gazette")
        self.assertEqual(notes[1]["next_text"], "<Ferry> Passengers waited until dawn.")
        self.assertEqual(
            metadata["source_kind_counts"],
            {"structured_dialogue": 1, "map_note": len(notes)},
        )
        self.assertEqual(metadata["line_count"], 1 + len(notes))
        self.assertEqual(metadata["speakable_count"], metadata["line_count"])
        self.assertEqual(metadata["audio_status_counts"], {"no_audio": 1 + len(notes)})

        first_import = self.index.read_bytes()
        with patch("vntts.games.reverse1999.map_content._load_tables") as load_tables:
            include_map_content(self.index, self.configs)
        load_tables.assert_not_called()
        self.assertEqual(self.index.read_bytes(), first_import)

    def test_dialogue_reuses_line_ids_and_leaves_voiced_and_service_rows_unassigned(
        self,
    ):
        direct = _line(MAP_DIALOGUE, 41, 1, "The gate is still open.")
        linked = _line(DIALOGUE_STEP, 93, 9301, "Head to the ferry.")
        voiced_direct = _line(MAP_DIALOGUE, 41, 2, "Wait here.", voiced=True)
        voiced_linked = _line(DIALOGUE_STEP, 93, 9302, "Follow me.", voiced=True)
        non_speakable = dict(_line(MAP_DIALOGUE, 41, 3, "..."), speakable=False)
        service = _line(DIALOGUE_STEP, 93, 9303, "Select a destination.")
        dialog_id_as_group = _line(DIALOGUE_STEP, 82, 8201, "An unrelated line.")
        lines = [
            direct,
            voiced_direct,
            non_speakable,
            linked,
            voiced_linked,
            service,
            dialog_id_as_group,
        ]
        self._write_index(lines)
        language = {
            "event_name": "The Harbor Fair",
            "marker_201": "At the Gate",
            "marker_202": " <b>At the Ferry</b> ",
        }
        tables = {
            "json_chapter": [_chapter(7, "event_name", 2)],
            "json_chapter_map": [[101, 7]],
            "json_chapter_map_element": [
                _marker(201, 101, action=4, parameter=41),
                _marker(202, 101, action=18, parameter=82),
            ],
            "json_dialog": [[82, 93]],
            "json_dialog_group": [[93, "dialog_group"]],
            DIALOGUE_STEP: [[93, 9301, 1], [93, 9302, 2], [93, 9303, 3], [82, 8201, 1]],
        }

        metadata, updated = self._import(language, tables)

        self.assertEqual(metadata["line_count"], len(lines))
        self.assertEqual(
            [row["line_id"] for row in updated], [row["line_id"] for row in lines]
        )
        for original, row in zip(lines, updated, strict=True):
            with self.subTest(line=row["line_id"]):
                if original != linked:
                    self.assertEqual(row, original)
                    continue
                marker, title = 202, "At the Ferry"
                self.assertEqual(
                    row,
                    dict(
                        original,
                        chapter=f"map:dialogue:{original['source']}:{original['chapter']}",
                        collection_id="reverse1999:event:chapter:7",
                        collection_title="The Harbor Fair",
                        collection_kind="event",
                        collection_order=7,
                        map_marker_id=marker,
                        map_content_kind="dialogue",
                        story_title=title,
                        episode_title=title,
                    ),
                )

    def test_illustrated_notes_are_read_but_choices_and_empty_cards_stay_in_game(self):
        self._write_scenes([])
        language = {
            "name": "The Port",
            "marker_201": "A parcel",
            "action_201": "Read it",
            "heading": "Letter from home",
            "other_heading": "Handbook",
            "body": "We should reach the harbor by sunrise.",
            "other_body": "Wait until the storm has passed.",
            "empty": "Picture gallery",
            "voiced": "What would you say?",
        }
        tables = {
            "json_chapter": [_chapter(1, "name", 1)],
            "json_chapter_map": [[101, 1]],
            "json_chapter_map_element": [
                _marker(201, 101, action=1, fragment=701),
                _marker(202, 101, action=2, fragment=702),
                _marker(203, 101, action=4, parameter="64", fragment=703),
                _marker(204, 101, action=1, fragment=704),
            ],
            FRAGMENT: [
                [701, "heading", "picture", 1, "body"],
                [702, "other_heading", "picture", 0, "other_body"],
                [703, "heading", "picture", 1, "voiced"],
                [704, "empty", "picture", 1, ""],
            ],
        }
        metadata, lines = self._import(language, tables)
        self.assertEqual(
            [row["text"] for row in lines],
            [language[k] for k in ("heading", "body", "other_heading", "other_body")],
        )
        self.assertTrue(all(row["map_content_kind"] == "note" for row in lines))
        (notes,) = inspect_story_index(self.index).selections
        self.assertTrue(notes.is_map_content)
        self.assertEqual(notes.generation_lines, len(lines))
        self.assertEqual(
            metadata["map_panel_labels"],
            [["A parcel", "Read it"], ["Picture gallery", ""]],
        )

    def test_event_nodes_and_special_chapter_turns_only_include_linked_speech(self):
        self._write_index([])
        language = {
            "theme": "Winter Seminar",
            "title": "Library",
            "body": "The book was returned this morning.",
            "label": "Ada",
            "reply": "Meet me at the library.",
            "chapter": "Poems",
            "verse": "We had barely reached the shore.",
        }

        def node(key, action, target):
            return [key, 8, "title", None, None, None, None, None, None, action, target]

        tables = {
            "json_college_story_theme": [[8, "theme"]],
            "json_college_story_node": [
                node(1, "imageText1#1", 30),
                node(2, "fragment", 40),
                node(3, "avg", 31),
            ],
            "json_college_story_dialog": [
                [30, 1, None, None, "label", "reply", 1],
                [30, 2, None, None, "label", "reply", 3],
                [31, 1, None, None, "label", "reply", 1],
            ],
            FRAGMENT: [[40, "title", None, 5, "body"]],
            "json_chapter": [_chapter(4, "chapter", 1)],
            "json_chapter_map": [[100, 4]],
            "json_chapter_map_element": [_marker(5, 100, action=4001)],
            "json_sonnet_dialog": [[5, 1, "verse"], [6, 1, "verse"]],
        }
        _, lines = self._import(language, tables)
        self.assertEqual(
            [(r["collection_title"], r["speaker"], r["text"]) for r in lines],
            [
                ("Winter Seminar", "Narrator", "Library"),
                ("Winter Seminar", "Narrator", language["body"]),
                ("Winter Seminar", "Ada", language["reply"]),
            ],
        )

import unittest
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch

from vntts.dialogue_search import MemoryDialogueStore
from vntts.games.reverse1999.map_chapters import allows_caption, map_index, panel_labels
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import TextLine
from vntts.reading.content.dialogue_store import PreparedDialogueStore
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher


def map_store(rows=(), *, metadata=None):
    return MemoryDialogueStore(rows, game_id="reverse1999", metadata=metadata)


def row(chapter, order, text, *, speaker="Narrator", audio="absent"):
    return ChapterDialogue(
        f"{chapter}:{order}",
        chapter,
        order,
        speaker,
        text,
        sha256(text.encode()).hexdigest(),
        source_audio_status=audio,
    )


def line(text, *, y=0.45, x=0.20, width=0.55, height=0.03, confidence=98):
    return TextLine(DialogRegion(x, y, width, height), text, confidence)


class MapTextIndexTest(unittest.TestCase):
    def setUp(self):
        self.note_id = "map:note:journal"
        self.title = row(self.note_id, 0, "The Lighthouse Keeper's Journal")
        self.first = row(
            self.note_id,
            1,
            "The lighthouse keeper recorded three strange lights offshore.",
        )
        self.second = row(
            self.note_id,
            2,
            "He returned before dawn with a waterlogged compass and a brass key.",
        )
        self.dialogue = row(
            "map:dialogue:harbor",
            1,
            "We should reach the harbor well before sunrise.",
            speaker="Ferry Pilot",
        )

    def test_panel_labels_follow_all_catalogs_and_ignore_malformed_metadata(self):
        def catalog(labels):
            return map_store(metadata={"map_panel_labels": labels})

        old = catalog([["On the pier", "Read the log"], ["bad"], ["invalid", 3]])
        current = catalog([["Letter from home", ""], "not a pair"])
        merged = PreparedDialogueStore(
            (("game", old),), (old, catalog("bad metadata"), current)
        )
        self.assertEqual(
            tuple(panel_labels(merged)),
            (("On the pier", "Read the log"), ("Letter from home", "")),
        )

    def test_old_silent_heading_does_not_hide_an_imported_note(self):
        old = map_store(metadata={"map_panel_labels": [[self.title.text, ""]]})
        current = map_store((self.title, self.first))
        index = map_index(PreparedDialogueStore((("game", old),), (current,)))
        heading = line(self.title.text, y=0.25, height=0.05)
        body = line(self.first.text, y=0.34)
        self.assertIsNone(index.resolve((heading,), 60, current_id=None))
        opened = index.resolve((heading, body), 60, current_id=None)
        self.assertEqual(opened.rows, (self.title, self.first))
        menu = (line("Paper Trail"), line("1 On the pier"), heading, body)
        self.assertEqual(index.resolve(menu, 60, current_id=None), "pending")

    def test_imported_note_supersedes_segments_from_an_older_pack(self):
        old_rows = (self.title, self.first, self.second)
        old = map_store(old_rows)
        combined = row(self.note_id, 1, f"{self.first.text} {self.second.text}")
        current = map_store((self.title, combined))
        visible = (line("a waterlogged compass and a brass key."),)

        for catalogs, expected in (
            ((), old_rows),
            ((map_store((self.dialogue,)),), old_rows),
            ((current,), (self.title, combined)),
            ((old, current), (self.title, combined)),
        ):
            with self.subTest(expected=expected):
                store = PreparedDialogueStore((("game", old),), catalogs)
                index = map_index(store)
                self.assertEqual(index.match(visible, 70).rows, expected)
                self.assertEqual(
                    store.exact_rows(self.second.text),
                    (self.second,) if self.second in expected else (),
                )

    def test_foreign_catalog_cannot_enable_panels_or_retire_archive_paragraphs(self):
        journal = MemoryDialogueStore(
            (self.title,),
            metadata={"game": "Other novel", "map_panel_labels": [["Foreign", "Open"]]},
        )
        self.assertIsNone(map_index(journal))
        self.assertEqual(tuple(panel_labels(journal)), ())
        for game, archive, current, expected_map in (
            ("other", MemoryDialogueStore((self.second,)), journal, False),
            (
                "other",
                MemoryDialogueStore((self.second,)),
                map_store((self.title,)),
                False,
            ),
            ("reverse1999", MemoryDialogueStore((self.second,)), journal, True),
        ):
            with self.subTest(game=game, current=current):
                merged = PreparedDialogueStore(((game, archive),), (current,))
                self.assertEqual(merged.line_for_id(self.second.line_id), self.second)
                self.assertEqual(merged.exact_rows(self.second.text), (self.second,))
                self.assertEqual(tuple(panel_labels(merged)), ())
                self.assertEqual(bool(map_index(merged)), expected_map)
                self.assertEqual(
                    allows_caption(merged, self.second, ()), not expected_map
                )

    def test_mixed_chapter_keeps_panel_rows_separate_from_ordinary_captions(self):
        regular = replace(self.second, line_id="novel:2")
        journal = MemoryDialogueStore((regular,), metadata={"game_id": "novel"})
        reverse = map_store((self.title, self.first))
        merged = PreparedDialogueStore((), (reverse, journal))
        result = map_index(merged).match((line(self.first.text),), 70)
        self.assertEqual(result.rows, (self.title, self.first))
        self.assertIsNone(map_index(merged).match((line(regular.text),), 70))
        self.assertTrue(allows_caption(merged, regular, ()))
        self.assertFalse(allows_caption(merged, self.first, (regular,)))
        self.assertTrue(allows_caption(merged, None, (self.first, regular)))
        self.assertFalse(allows_caption(merged, None, (self.first,)))

    def test_current_text_owns_caption_rules_when_a_pack_supplies_audio(self):
        recorded = replace(
            self.first,
            source_audio_authoritative=True,
            source_audio_duration_seconds=2.0,
        )
        for pack_game, current, allowed in (
            ("reverse1999", MemoryDialogueStore((self.first,)), True),
            ("other", map_store((self.first,)), False),
        ):
            with self.subTest(game=pack_game):
                store = PreparedDialogueStore(
                    ((pack_game, MemoryDialogueStore((recorded,))),), (current,)
                )
                selected = store.line_for_id(self.first.line_id)
                self.assertIs(selected, recorded)
                self.assertEqual(allows_caption(store, selected, ()), allowed)

    def test_document_loading_keeps_game_identity_separate_from_the_chapter_name(self):
        for identity in ("reverse1999", "other"):
            with self.subTest(game_id=identity):
                matcher = DialogueMatcher.from_document(
                    {
                        "game": "Reverse: 1999",
                        "game_id": identity,
                        "dialogue": [
                            {
                                "line_id": self.first.line_id,
                                "speaker_name": self.first.speaker,
                                "chapter": self.first.chapter,
                                "sequence": self.first.sequence,
                                "text": self.first.text,
                            }
                        ],
                    }
                )
                selected = matcher.line_for_id(self.first.line_id)
                self.assertEqual(
                    allows_caption(matcher.store, selected, ()), identity == "other"
                )

    def test_retiring_an_archived_paragraph_needs_only_newer_chapter_metadata(self):
        old = MemoryDialogueStore(
            (self.second, row(self.note_id, 3, "Another paragraph."))
        )
        current = MemoryDialogueStore((self.first,))
        store = PreparedDialogueStore(
            (("reverse1999", old), ("reverse1999", current)), (current,)
        )
        with (
            patch.object(
                current, "chapter_rows", side_effect=AssertionError("full chapter read")
            ),
            patch.object(
                current, "chapter_ids", side_effect=AssertionError("chapter scan")
            ),
        ):
            for paragraph in old.rows:
                self.assertIsNone(store.line_for_id(paragraph.line_id))

    def test_map_reader_and_its_absence_are_cached_per_source(self):
        other = row("story", 1, "Our town has always relied on the harbor.")
        for rows, available in (((self.first,), True), ((other,), False)):
            with self.subTest(available=available):
                matcher = DialogueMatcher(map_store(rows))
                store = matcher.store
                with patch.object(
                    store, "chapter_ids", wraps=store.chapter_ids
                ) as chapters:
                    reader = matcher.map_reader
                    self.assertEqual(reader is not None, available)
                    self.assertIs(matcher.map_reader, reader)
                    self.assertIs(matcher.matching_snapshot().map_reader, reader)
                    chapters.assert_called_once_with()

    def test_scoped_index_loads_only_map_chapters_and_skips_voiced_rows(self):
        voiced = row(
            "map:dialogue:harbor",
            2,
            "Stay away from the northern lighthouse.",
            audio="available",
        )
        other = row("story", 1, "Our town has always relied on the harbor.")
        store = map_store((self.first, other, voiced))
        with (
            patch.object(
                store, "iter_rows", side_effect=AssertionError("unscoped read")
            ),
            patch.object(
                store, "chapter_rows", wraps=store.chapter_rows
            ) as chapter_rows,
        ):
            index = map_index(store)
        self.assertEqual(
            {call.args[0] for call in chapter_rows.call_args_list},
            {self.note_id, voiced.chapter},
        )
        self.assertTrue(index)
        self.assertFalse(map_index(map_store((voiced,))))
        self.assertIsNone(index.match((line(voiced.text),), 70))
        self.assertIsNone(index.match((line(other.text),), 70))

    def test_visible_wrapped_fragment_returns_whole_note_in_order(self):
        index = map_index(map_store((self.second, self.title, self.first)))
        # A map control is outside the visible note text column.
        first = line("keeper recorded three", width=0.25)
        second = line("strange lights offshore.", y=0.49)
        close = line("Close", x=0.88, width=0.10)
        result = index.match((close, second, first), 70)
        self.assertIsNotNone(result)
        self.assertEqual((result.kind, result.id), ("note", self.note_id))
        self.assertEqual(result.rows, (self.title, self.first, self.second))
        self.assertEqual(result.lines, (first, second))
        scrolled = line("a waterlogged corpass and a brass key.")
        result = index.match((scrolled,), 70, current_id=self.note_id)
        self.assertIsNotNone(result)
        self.assertEqual(result.rows, (self.title, self.first, self.second))
        self.assertEqual(result.lines, (scrolled,))

    def test_note_requires_body_evidence_and_resolves_unambiguous_heading(self):
        other_id = "map:note:duplicate-body"
        other_title = row(other_id, 0, "Pages from the Harbor Register")
        other_body = row(other_id, 1, self.first.text)
        index = map_index(map_store((self.title, self.first, other_title, other_body)))
        title = line(self.title.text, y=0.40, width=0.30)
        body = line(self.first.text)
        self.assertIsNone(index.match((title,), 70, current_id=self.note_id))
        self.assertIsNone(index.match((body,), 70, current_id=self.note_id))
        self.assertIsNone(index.match((line("Take a look"),), 70))
        self.assertIsNone(
            index.match((title, line(self.first.text, confidence=35)), 70)
        )
        result = index.match((title, body), 70)
        self.assertIsNotNone(result)
        self.assertEqual(result.id, self.note_id)
        self.assertEqual(result.lines, (title, body))

    def test_two_visible_distinct_notes_do_not_use_current_note_as_tiebreak(self):
        other = row(
            "map:note:telegram",
            1,
            "The train departs from the western terminal tomorrow.",
        )
        index = map_index(map_store((self.first, other)))
        self.assertIsNone(
            index.match(
                (line(self.first.text), line(other.text, y=0.10)),
                70,
                current_id=self.note_id,
            )
        )

    def test_scrolling_current_note_can_keep_identity_with_a_short_exact_fragment(self):
        index = map_index(map_store((self.first, self.second)))
        fragment = line("with a waterlogged")
        self.assertIsNone(index.match((fragment,), 70))
        result = index.match((fragment,), 70, current_id=self.note_id)
        self.assertIsNotNone(result)
        self.assertEqual(result.rows, (self.first, self.second))

        other = row(
            "map:note:log",
            1,
            "A visitor with a waterlogged notebook knocked on the door.",
        )
        ambiguous = map_index(map_store((self.first, self.second, other)))
        self.assertIsNone(ambiguous.match((fragment,), 70, current_id=self.note_id))

    def test_dialogue_requires_complete_text_and_corrects_minor_ocr_error(self):
        index = map_index(map_store((self.dialogue,)))
        for text in (
            "We should reach the harbor well before",
            "We should reach the harbor well before sunris",
            "We should reach the harbor well before sunrisa",
        ):
            with self.subTest(text=text):
                self.assertIsNone(index.match((line(text),), 70))
        first = line("We should reach the harhor well")
        second = line("before sunrise.", y=0.49, width=0.20)
        result = index.match((second, first), 70)
        self.assertIsNotNone(result)
        self.assertEqual((result.kind, result.id), ("dialogue", self.dialogue.line_id))
        self.assertEqual(result.rows, (self.dialogue,))
        self.assertEqual(result.lines, (first, second))

    def test_scrolling_transcript_never_replays_history_or_mixes_dialogues(self):
        follow = row(self.dialogue.chapter, 2, "All aboard!", speaker="Ferry Pilot")
        other = row("map:dialogue:castle", 1, "Sound the alarm!", speaker="Guard")
        index = map_index(map_store((self.dialogue, follow, other)))
        top = (line("Ferry Pilot", y=0.22), line(self.dialogue.text, y=0.25))
        bottom = (line("Ferry Pilot", y=0.34), line(follow.text, y=0.37))
        self.assertEqual(index.match(top + bottom, 70).rows, (follow,))
        for unfinished in (
            bottom[:1],
            (bottom[0], line("All ab", y=0.37)),
            (bottom[0], line(follow.text, confidence=20, y=0.37)),
            (line("Guard", y=0.34), line(other.text, y=0.37)),
        ):
            self.assertIsNone(index.match(top + unfinished, 70))

    def test_middle_bubble_excludes_footer_and_keeps_wrapped_lines(self):
        reply = row(
            self.dialogue.chapter, 2, "All aboard! We are leaving now.", speaker="Ada"
        )
        index = map_index(map_store((self.dialogue, reply)))
        history = (line("Ferry Pilot", y=0.12), line(self.dialogue.text, y=0.16))
        bubble = (
            line(reply.speaker, x=0.67, y=0.40, width=0.08),
            line("All aboard!", y=0.44, width=0.28, height=0.05),
            line("We are leaving now.", y=0.475, height=0.05),
        )
        footer = (line("Continue", y=0.91),)
        match = index.match(history + bubble + footer, 70)
        self.assertEqual(match.rows, (reply,))
        self.assertEqual(match.lines, bubble)
        self.assertIsNone(index.match(history + bubble[:-1] + footer, 70))

    def test_detached_right_label_requires_a_known_adjacent_reply(self):
        reply = row(self.dialogue.chapter, 2, "All aboard!", speaker="Ada")
        later = row(self.dialogue.chapter, 3, "Too late!", speaker="Ada")
        index = map_index(map_store((self.dialogue, reply, later)))
        history = (line("Ferry Pilot", y=0.12), line(self.dialogue.text, y=0.16))
        label = line(reply.speaker, x=0.68, y=0.40, width=0.08)
        bubble = (label, line(reply.text, y=0.44, width=0.21))
        self.assertIsNone(index.match(bubble, 70))
        self.assertEqual(index.match(history + bubble, 70).rows, (reply,))
        self.assertIsNone(
            index.match(history + (label, line(later.text, y=0.44, width=0.21)), 70)
        )
        for current in (self.dialogue, reply):
            self.assertEqual(
                index.match(bubble, 70, current_id=current.line_id).rows, (reply,)
            )

    def test_unsigned_narration_in_an_event_chat_uses_the_conversation_order(self):
        chapter = self.dialogue.chapter
        scene = row(chapter, 2, "The pilot lowers the anchor.")
        pause = row(chapter, 4, "The boat falls silent.")
        reply = row(chapter, 5, "Wait!", speaker="Ada")
        index = map_index(map_store((self.dialogue, scene, pause, reply)))
        history = [
            line(self.dialogue.speaker, y=0.20),
            line(self.dialogue.text, y=0.23),
        ]
        for previous, turn, bubble in (
            (self.dialogue, scene, [line(scene.text, y=0.36)]),
            (scene, pause, [line(pause.text, y=0.49)]),
            (pause, reply, [line("Ada", y=0.57), line(reply.text, y=0.60)]),
        ):
            history.extend(bubble)
            for current in (previous, turn):
                result = index.match(history, 70, current_id=current.line_id)
                self.assertEqual(result.rows, (turn,))

    def test_only_a_detached_central_continue_icon_can_follow_a_complete_bubble(self):
        index = map_index(map_store((self.dialogue,)))
        bubble = (line(self.dialogue.speaker, y=0.55), line(self.dialogue.text, y=0.59))
        mark = line("V", x=0.49, y=0.67, width=0.02, height=0.018)
        for icon in (mark, replace(mark, text=".")):
            match = index.match((*bubble, icon), 70, current_id=self.dialogue.line_id)
            self.assertEqual(match.lines, bubble)
        for text in (
            replace(mark, text="I"),
            line("V", x=0.20, y=0.67),
            line("Wait!", y=0.67),
        ):
            self.assertIsNone(
                index.match((*bubble, text), 70, current_id=self.dialogue.line_id)
            )

    def test_faint_label_does_not_hide_an_independent_narrator_paragraph(self):
        narration = row(
            self.dialogue.chapter,
            2,
            "The pilot lowers the anchor behind the lighthouse.",
        )
        index = map_index(map_store((self.dialogue, narration)))
        faint = line(self.dialogue.speaker, y=0.20, confidence=20)
        body = line(narration.text, y=0.57)
        self.assertEqual(index.match((faint, body), 70).rows, (narration,))
        self.assertIsNone(index.match((faint, line(self.dialogue.text, y=0.24)), 70))

    def test_ordinary_story_line_is_not_a_typing_prefix_in_the_previous_chat(self):
        story = row("story", 1, "We.", speaker="Ada")
        next_turn = row(self.dialogue.chapter, 2, "We leave at sunrise.", speaker="Ada")
        index = map_index(map_store((self.dialogue, next_turn, story)))
        ordinary = (line(story.speaker, y=0.74), line(story.text, y=0.80))
        self.assertIsNone(index.resolve(ordinary, 70, current_id=self.dialogue.line_id))

    def test_short_dialogue_requires_nearby_speaker_and_unique_line(self):
        ferry = row(self.dialogue.chapter, 2, "No chance!", speaker="Ferry Pilot")
        keeper = row(self.dialogue.chapter, 3, "No chance!", speaker="Harbor Keeper")
        index = map_index(map_store((ferry, keeper)))
        body = line(ferry.text, width=0.12)
        self.assertIsNone(index.match((body,), 70))
        self.assertIsNone(index.match((line(ferry.speaker, y=0.10), body), 70))
        self.assertIsNone(
            index.match((line(ferry.speaker, y=0.40, confidence=35), body), 70)
        )
        label = line(keeper.speaker, y=0.40, width=0.18)
        result = index.match((label, line("Continue", y=0.9), body), 70)
        self.assertIsNotNone(result)
        self.assertEqual(result.rows, (keeper,))
        self.assertEqual(result.lines, (label, body))
        inline = line("Ferry Pilot: No chance!")
        result = index.match((inline,), 70)
        self.assertIsNotNone(result)
        self.assertEqual(result.rows, (ferry,))
        self.assertEqual(result.lines, (inline,))

    def test_adjacent_turn_resolves_a_short_reply_only_with_its_printed_ending(self):
        short = row(self.dialogue.chapter, 2, "Yes.", speaker="Ada")
        longer = row(self.dialogue.chapter, 5, "Yes. I saw it too.", speaker="Ada")
        other = row("map:dialogue:other", 2, "Yes.", speaker="Ada")
        index = map_index(map_store((self.dialogue, short, longer, other)))
        actor = line("Ada", y=0.40)
        self.assertIsNone(index.match((actor, line("Yes.")), 70))
        self.assertIsNone(
            index.match((actor, line("Yes")), 70, current_id=self.dialogue.line_id)
        )
        for current in (self.dialogue, short):
            match = index.match((actor, line("Yes.")), 70, current_id=current.line_id)
            self.assertEqual(match.rows, (short,))
        full = index.match(
            (actor, line("Yes."), line("I saw it too.", y=0.49)),
            70,
            current_id=short.line_id,
        )
        self.assertEqual(full.rows, (longer,))

    def test_turn_shared_with_regular_story_needs_context_or_a_distinct_speaker(self):
        story = row("story", 1, "Right, Captain!", speaker="Ada")
        same = row(self.dialogue.chapter, 2, story.text, speaker="Ada")
        other = row(self.dialogue.chapter, 3, story.text, speaker="Kay")
        index = map_index(map_store((self.dialogue, story, same, other)))
        lines = (line("Ada", y=0.40), line(story.text))
        self.assertIsNone(index.match(lines, 70))
        self.assertIsNone(index.resolve(lines, 70, current_id=None))
        self.assertEqual(
            index.match(lines, 70, current_id=self.dialogue.line_id).rows, (same,)
        )
        self.assertEqual(
            index.match((line("Kay", y=0.4), line(story.text)), 70).rows, (other,)
        )

    def test_opening_interjection_needs_its_distinguishing_punctuation(self):
        ordinary = row("story", 1, "Hmm ...", speaker="X", audio="available")
        opening = row(self.dialogue.chapter, 1, "Hmm ...?", speaker="X")
        index = map_index(map_store((ordinary, opening)))
        actor = line("X", y=0.40)
        for text in ("Hmm", ordinary.text):
            lines = (actor, line(text))
            self.assertIsNone(index.match(lines, 70))
            self.assertIsNone(index.resolve(lines, 70, current_id=None))
        self.assertEqual(index.match((actor, line(opening.text)), 70).rows, (opening,))

    def test_named_turn_is_distinct_from_a_quote_in_an_article(self):
        article = row(self.note_id, 1, 'She asked, "What are you talking about?"')
        turn = row(
            self.dialogue.chapter, 2, "What are you talking about?", speaker="Ada"
        )
        index = map_index(map_store((article, turn)))
        self.assertIsNone(index.match((line(turn.text),), 70))
        self.assertEqual(
            index.match((line("Ada", y=0.40), line(turn.text)), 70).rows, (turn,)
        )
        self.assertEqual(index.match((line(article.text),), 70).rows, (article,))

    def test_complete_match_cannot_also_be_a_typewriter_prefix_or_voiced_line(self):
        longer = row(
            self.dialogue.chapter,
            2,
            f"{self.dialogue.text} Bring an umbrella.",
            speaker=self.dialogue.speaker,
        )
        voiced = row(
            self.dialogue.chapter,
            3,
            self.dialogue.text,
            speaker=self.dialogue.speaker,
            audio="available",
        )
        body = line(self.dialogue.text)
        for alternative in (longer, voiced):
            with self.subTest(alternative=alternative.line_id):
                index = map_index(map_store((self.dialogue, alternative)))
                self.assertIsNone(index.match((body,), 70))
        index = map_index(map_store((self.dialogue, longer)))
        result = index.match((line(longer.text),), 70)
        self.assertIsNotNone(result)
        self.assertEqual(result.rows, (longer,))

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_manifest import write_voice_manifest

from vntts.character_portraits import character_portraits
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings


class StoryPortraitTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.index = self.root / "story-index.jsonl"
        self.portraits = self.root / "portraits"
        self.portraits.mkdir()
        self.face = self.portraits / "story-1.png"
        self.other = self.portraits / "story-2.png"
        for path, color in ((self.face, "green"), (self.other, "blue")):
            Image.new("RGB", (32, 32), color).save(path)
        self.manifest = self.root / "voices.json"
        write_voice_manifest(self.manifest, {"version": 2, "voices": []})
        self.jobs = PregenerationJobStore(self.root / "jobs")
        self.plans = VoicePlanStore(self.jobs)

    def publish(self, lines, *, names=None):
        rows = [
            {
                "record_type": "line",
                "line_id": f"line:{i}",
                "collection_id": chapter[0],
                "chapter": chapter,
                "sequence": i,
                "speaker": speaker,
                "voice_character": speaker if speaker != "???" else "Narrator",
                "text": f"Welcome to the fair, visitor number {i}.",
                "kind": "dialogue",
                "portrait": picture,
                "source_audio_status": "absent",
            }
            for i, (chapter, speaker, picture) in enumerate(lines, start=1)
        ]
        write_story_index_document(
            self.index,
            {
                "game": "Reverse: 1999",
                "language": "en",
                "collections": [
                    {
                        "collection_id": key,
                        "title": key,
                        "kind": "character_story",
                        "order": i,
                    }
                    for i, key in enumerate(
                        dict.fromkeys(row["collection_id"] for row in rows)
                    )
                ],
            },
            rows,
        )
        self.content = inspect_story_index(self.index, provider_id="reverse1999")
        self.data = {
            "schema": "r1999.story-portraits",
            "schema_version": 1,
            "story_index_sha256": self.content.story_index_sha256,
            "characters": names or {},
            "portraits": {
                path.name: sha256_file(path) for path in (self.face, self.other)
            },
        }
        self.save_manifest()

    def save_manifest(self):
        (self.portraits / "characters.json").write_text(json.dumps(self.data))

    def group(self, *selection_ids):
        job = self.jobs.create_or_resume(self.content, selection_ids)
        plan = self.plans.create(job, AppSettings(), manifest_path=self.manifest)
        return next(g for g in plan.groups if g.character == "Guest")

    def test_selecting_one_stage_still_uses_the_entire_story_and_keeps_voice_identity(
        self,
    ):
        self.publish([("a1", "Guest", "1.png"), ("a2", "Guest", "1.png")])
        self.assertEqual(
            character_portraits(self.index, self.content.story_index_sha256), {}
        )
        first = self.group("a:stage:a1")
        self.assertEqual(first.portrait_image, str(self.face))
        self.assertEqual(first.portrait_image_sha256, sha256_file(self.face))
        with patch(
            "vntts.character_portraits.open_regular_binary", side_effect=AssertionError
        ):
            self.assertEqual(self.group("a:stage:a2").portrait_image, str(self.face))
        self.data["portraits"].clear()
        self.save_manifest()
        missing = self.group("a:stage:a1")
        self.assertIsNone(missing.portrait_image)
        self.assertEqual(missing.decision_context_sha256, first.decision_context_sha256)
        self.assertEqual(missing.source_id, first.source_id)
        self.assertEqual(missing.group_id, first.group_id)

    def test_different_portraits_for_same_name_in_two_stories_do_not_leak(self):
        self.publish([("a1", "Guest", "1.png")] * 2 + [("b1", "Guest", "2.png")] * 2)
        self.assertEqual(self.group("a").portrait_image, str(self.face))
        self.assertEqual(self.group("b").portrait_image, str(self.other))
        self.assertIsNone(self.group("a", "b").portrait_image)

    def test_ambiguous_faces_are_not_guessed_from_just_the_selected_stage(self):
        for other_lines in (
            [("a2", "Listener", "1.png")],
            [("a2", "Guest", "2.png")] * 2,
        ):
            with self.subTest(other_lines=other_lines):
                self.publish([("a1", "Guest", "1.png")] * 2 + other_lines)
                self.assertIsNone(self.group("a:stage:a1").portrait_image)

    def test_confirmed_characters_take_priority_and_keep_their_own_faces(self):
        rows = [("a1", "Guest", "1.png")] * 2
        self.publish(rows, names={"Guest": self.other.name})
        self.assertEqual(self.group("a").portrait_image, str(self.other))
        self.data["characters"] = {"Listener": self.face.name}
        self.save_manifest()
        self.assertIsNone(self.group("a").portrait_image)

    def test_identical_images_under_different_asset_ids_share_the_same_owners(self):
        guest = [("a1", "Guest", "1.png")] * 2
        self.publish(guest + [("a2", "Listener", "2.png")])
        self.assertEqual(self.group("a:stage:a1").portrait_image, str(self.face))
        self.other.write_bytes(self.face.read_bytes())
        self.data["portraits"][self.other.name] = sha256_file(self.other)
        self.save_manifest()
        self.assertIsNone(self.group("a:stage:a1").portrait_image)
        self.publish([("a1", "Guest", "1.png"), ("a2", "Guest", "2.png")])
        self.assertEqual(
            self.group("a:stage:a1", "a:stage:a2").portrait_image_sha256,
            sha256_file(self.face),
        )

    def test_conflicting_catalog_names_reserve_both_images(self):
        self.publish(
            [("a1", "Guest", "2.png")] * 2,
            names={"Another Name": self.face.name, "Another-Name": self.other.name},
        )
        self.assertIsNone(self.group("a").portrait_image)

    def test_repeated_dominant_expression_is_allowed_but_unverified_art_is_not(self):
        self.publish([("a1", "Guest", "1.png")] * 2 + [("a1", "Guest", "2.png")])
        self.assertEqual(self.group("a").portrait_image, str(self.face))
        self.data["story_index_sha256"] = "0" * 64
        self.save_manifest()
        self.assertIsNone(self.group("a").portrait_image)
        self.publish([("a1", "Guest", "1.png")])
        self.assertIsNone(self.group("a").portrait_image)

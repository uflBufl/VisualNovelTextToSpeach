import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.audit_story_scripts import audit_scripts, main


def _step(sequence, text, *, hidden_name=False):
    payload = [None] * 16
    payload[0] = 1
    payload[9] = not hidden_name
    payload[10] = hidden_name
    payload[11] = ["", "", "Ada"]
    payload[15] = ["", "", text]
    return [sequence, "", payload]


def _asset(name, document):
    return Mock(
        type=SimpleNamespace(name="TextAsset"),
        **{
            "read.return_value": SimpleNamespace(
                m_Name=name, m_Script=json.dumps(document)
            )
        },
    )


def _line(sequence, text, story_order, **overrides):
    return {
        "record_type": "line",
        "source": "json_story_step_1000",
        "source_kind": "story",
        "chapter": "1000",
        "line_id": f"reverse1999:1000:{sequence}",
        "sequence": sequence,
        "speaker": "Ada",
        "text": text,
        "story_order": story_order,
        **overrides,
    }


class AuditStoryScriptsTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.index = directory / "story-index.jsonl"
        self.bundle = directory / "story.dat"
        self.load_bundle = self.enterContext(
            patch("scripts.audit_story_scripts._load_unity_environment")
        )
        self.load_bundle.return_value = SimpleNamespace(
            objects=[
                _asset(
                    "json_story_step_1000",
                    [
                        "",
                        "",
                        [
                            _step(3, ""),
                            _step(10, "Second."),
                            _step(20, "<b>First.</b>", hidden_name=True),
                        ],
                    ],
                ),
                _asset("json_story_group_1000", [[[20, 3, ""]], [[3, 10, ""]]]),
                _asset("json_story_step_2000", ["", "", [_step(1, "")]]),
                _asset("json_story_group_2000", []),
            ]
        )

    def write_index(self, *rows):
        metadata = {
            "record_type": "metadata",
            "schema": "vntts.story-index",
            "schema_version": 1,
            "game": "Reverse: 1999",
            "language": "en",
            "line_count": len(rows),
        }
        self.index.write_text(
            "".join(json.dumps(row) + "\n" for row in (metadata, *rows)),
            encoding="utf-8",
        )

    def run_cli(self):
        with (
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            result = main(
                ["--story-index", str(self.index), "--bundle", str(self.bundle)]
            )
        return result, out.getvalue(), err.getvalue()

    def test_graph_order_accepts_offsets_and_ignores_non_unity_rows(self):
        self.write_index(
            _line(10, "Second.", 10003),
            _line(20, "First.", 10001, speaker="Narrator"),
            _line(
                1,
                "From configs.",
                1,
                source="json_config_story",
                source_kind="structured",
            ),
        )

        status, output, errors = self.run_cli()

        self.assertEqual(status, 0, errors)
        self.assertIn("Compared 2 lines across 1 of 2 Unity scripts.", output)
        self.assertIn("json_story_step_2000", output)
        self.assertIn("structured = 1", output)
        self.assertTrue(output.endswith("PASS\n"))

    def test_reports_differences_even_when_another_script_has_no_graph(self):
        self.load_bundle.return_value.objects.extend(
            [_asset("json_story_step_3000", ["", "", [_step(1, "Missing graph.")]])]
        )
        self.write_index(
            _line(20, "Changed.", 8, line_id="wrong"),
            _line(10, "Second.", 7),
            _line(10, "Duplicate.", 7),
            _line(9, "Extra step.", 9),
            _line(1, "Extra script.", 1, source="json_story_step_4000"),
        )

        status, output, errors = self.run_cli()

        self.assertEqual(status, 1, errors)
        for finding in (
            "Different graph order",
            "Different line_id",
            "Different speaker",
            "Different text",
            "Duplicate index step ID",
            "Extra index step",
            "Index script missing from Unity bundle",
            "Skipped Unity script with unusable source",
        ):
            self.assertIn(f"{finding} = 1", output)
        self.assertTrue(output.endswith("FAIL\n"))

    def test_missing_line_and_missing_order_are_independent_differences(self):
        self.write_index(_line(20, "First.", None, speaker="Narrator"))

        result = audit_scripts(self.index, self.bundle)

        self.assertEqual(
            result.issues, {"Invalid index graph order": 1, "Missing index step": 1}
        )

    def test_rejects_an_invalid_index(self):
        self.index.write_text("{}\n", encoding="utf-8")

        status, _, errors = self.run_cli()

        self.assertEqual(status, 2)
        self.assertIn("Expected an English Reverse: 1999 story index", errors)

    def test_catalog_detects_an_ending_split_from_its_encounter(self):
        from vntts_artifacts.story_index import write_story_index_document

        from scripts.audit_story_catalog import audit_catalog

        parent = "reverse1999:branch-game:activity114:9"
        tables = {
            "json_handbook_story_chapter": [],
            "json_handbook_story_group": [],
            "json_activity": [],
            "json_episode": [],
            "json_hero_story": [],
            "json_chapter": [],
            "json_activity114_event": [[9, 5, 20, 5] + [""] * 9 + ["22", "", 21]],
        }
        rows = [
            _line(
                1,
                "Hello.",
                1,
                line_id=f"game:{key}",
                chapter=str(key),
                collection_id=parent,
                source=f"json_story_step_{key}",
                episode_start_chapter="20",
                episode_order=1,
                episode_part=part,
                speakable=True,
                audio_status="no_audio",
                source_audio_status="absent",
            )
            for part, key in enumerate((20, 22, 21))
        ]
        metadata = {
            "game": "Reverse: 1999",
            "language": "en",
            "collections": [
                dict(collection_id=parent, title="School", kind="branch_game", order=1)
            ],
        }
        with (
            patch(
                "scripts.audit_story_catalog.load_config_directory",
                return_value=({}, tables),
            ),
            redirect_stdout(io.StringIO()),
        ):
            issue = Mock()
            write_story_index_document(self.index, metadata, rows)
            audit_catalog(self.index, self.index.parent, issue)
            issue.assert_not_called()
            rows[-1]["episode_start_chapter"] = "21"
            write_story_index_document(self.index, metadata, rows)
            audit_catalog(self.index, self.index.parent, issue)
            issue.assert_called_once_with("Missing or split activity outcomes", "5")

    def test_catalog_cross_checks_replay_order_and_known_empty_scripts(self):
        from vntts_artifacts.story_index import write_story_index_document

        from scripts.audit_story_catalog import audit_catalog

        tables = {
            "json_handbook_story_chapter": [[1, 1]],
            "json_handbook_story_group": [[1, 0, 1, 0, "", "", "", "", "", "20#10"]],
            "json_activity": [],
            "json_episode": [],
            "json_hero_story": [],
            "json_chapter": [],
            "json_activity220_episode": [[1, 7, 0, 0, "", 42, 0, 0, 43]],
        }
        stages = [(20, "main", 20, 0), (10, "main", 20, 1), (43, "other", 43, 0)]
        write_story_index_document(
            self.index,
            {
                "game": "Reverse: 1999",
                "language": "en",
                "collections": [
                    dict(
                        collection_id="main",
                        title="Chapter",
                        kind="main_story",
                        order=1,
                    ),
                    dict(
                        collection_id="other",
                        title="Tale",
                        kind="character_story",
                        order=2,
                    ),
                ],
            },
            [
                _line(
                    1,
                    "Hello.",
                    1,
                    line_id=f"game:{key}",
                    chapter=str(key),
                    collection_id=owner,
                    source=f"json_story_step_{key}",
                    episode_start_chapter=str(first),
                    episode_order=1,
                    episode_part=part,
                    speakable=True,
                    audio_status="no_audio",
                    source_audio_status="absent",
                )
                for key, owner, first, part in stages
            ],
        )
        with (
            patch(
                "scripts.audit_story_catalog.load_config_directory",
                return_value=({}, tables),
            ),
            redirect_stdout(io.StringIO()),
        ):
            issue = Mock()
            audit_catalog(
                self.index,
                self.index.parent,
                issue,
                empty_scripts=frozenset({"json_story_step_42"}),
            )
            issue.assert_not_called()
            tables["json_handbook_story_group"][0][9] = "10#20"
            audit_catalog(self.index, self.index.parent, issue)
            self.assertEqual(
                [call.args[0] for call in issue.call_args_list],
                [
                    "Main story differs from replay",
                    "Main chapter order differs from replay",
                    "Character story differs from level",
                ],
            )

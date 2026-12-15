import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from PIL import Image, ImageDraw
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.live_sequence import write_live_sequence_plan

import vntts.live_replay_capture_recover as recovery
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from vntts.authoring.publication import AtomicPublicationError
from vntts.chapter_voice_preload import ChapterVoicePreloader
from vntts.dialog_capture import CapturedDialogFrame
from vntts.live_replay_capture import (
    LiveReplayCaptureSession,
    ellipsis_speaker_hint,
)
from vntts.live_replay_capture_recover import (
    LiveReplayCaptureRecoveryError,
    recover_live_replay_capture,
)
from vntts.live_replay_sequence_seal import (
    SequenceReplaySealError,
    seal_sequence_replay,
)
from vntts.ocr.layout import detect_standalone_ellipsis_frame
from vntts.reading.sequence.cursor import LiveSequencePlan


class LiveReplayCaptureRecoverTest(unittest.TestCase):
    @staticmethod
    def write_story(root, lines):
        story = root / "story.jsonl"
        records = [
            {
                "record_type": "metadata",
                "schema": "vntts.story-index",
                "schema_version": 1,
                "line_count": len(lines),
            },
            *({"record_type": "line", "kind": "dialogue", **line} for line in lines),
        ]
        story.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )
        return story

    @staticmethod
    def write_plan(root, story, events):
        plan = root / "live-sequence.json"
        write_live_sequence_plan(
            plan,
            {
                "game_id": "capture-recovery-test",
                "producer": {"name": "tests", "version": "1"},
                "source_extract_sha256": hashlib.sha256(b"fixture").hexdigest(),
                "chapters": [
                    {
                        "chapter": "1",
                        "entry_event_ids": [events[0]["event_id"]],
                        "events": events,
                    }
                ],
            },
            story,
        )
        return plan

    @staticmethod
    def frame(marker, *, ellipsis=False):
        image = Image.new("RGB", (80, 40), "black")
        image.putpixel((0, 0), marker)
        draw = ImageDraw.Draw(image)
        if ellipsis:
            for left in (2, 8, 14):
                draw.rectangle((left, 24, left + 1, 25), fill="white")
        else:
            draw.rectangle((12, 22, 48, 28), fill="white")
        return CapturedDialogFrame(image, 0.0)

    def capture(self, root, story, observations):
        resolver = ChapterVoicePreloader.load_optional(story)
        session = LiveReplayCaptureSession(
            root / "raw",
            story_resolver=resolver,
            story_index_path=story,
            story_index_sha256=sha256_file(story),
        )
        recognition = {}
        for value in observations:
            marker, character, text, *options = value
            frame = self.frame(marker, ellipsis=bool(options and options[0]))
            session.observe(frame, character, text)
            recognition[marker] = (character, text)
        result = session.finish()

        def recognize(frame):
            character, text = recognition[frame.image.getpixel((0, 0))]
            if detect_standalone_ellipsis_frame(frame.image):
                return ellipsis_speaker_hint(character, text, resolver), "..."
            return character, text

        return result, recognize

    def test_recovery_detects_native_body_ellipsis_with_empty_ocr(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = self.write_story(
                root,
                [
                    {
                        "line_id": f"story:{index}",
                        "chapter": "1",
                        "sequence": index,
                        "speaker": "Ada",
                        "text": text,
                    }
                    for index, text in enumerate(("First line.", "Last line."), 1)
                ],
            )
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "first",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "automatic",
                        "successors": ["silent"],
                        "line_id": "story:1",
                    },
                    {
                        "event_id": "silent",
                        "sequence": 2,
                        "kind": "silent",
                        "control": "automatic",
                        "successors": ["last"],
                    },
                    {
                        "event_id": "last",
                        "sequence": 3,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:2",
                    },
                ],
            )
            resolver = ChapterVoicePreloader.load_optional(story)
            session = LiveReplayCaptureSession(
                root / "raw",
                story_resolver=resolver,
                story_index_path=story,
                story_index_sha256=sha256_file(story),
            )
            session.observe(self.frame((255, 0, 0)), "Ada", "First line.")
            for top in (None, 105, 140):
                image = Image.new("RGB", (640, 240), "#202020")
                draw = ImageDraw.Draw(image)
                draw.line((0, 125, 639, 125), fill="#707070")
                if top is not None:
                    for left in (12, 30, 48):
                        draw.rectangle((left, top, left + 5, top + 5), fill="white")
                session.observe(CapturedDialogFrame(image, 0.0), "Ada", "")
            session.observe(self.frame((0, 255, 0)), "Ada", "Last line.")
            captured = session.finish()

            recovered = recover_live_replay_capture(
                captured.corpus,
                root / "recovered",
                story_index=story,
                sequence_plan=plan,
                minimum_events=3,
            )
            report = json.loads(recovered.report.read_text(encoding="utf-8"))

            self.assertTrue(recovered.sufficient)
            self.assertTrue(recovered.contains_silent)
            self.assertEqual(recovered.event_count, 3)
            self.assertEqual(
                report["visually_classified_ellipsis_observations"],
                [
                    {
                        "observation_index": 4,
                        "speaker_hint": "Ada",
                        "method": "isolated-three-dot-glyph",
                    }
                ],
            )

    def test_recovery_keeps_distinct_symbols_and_absorbs_only_matching_repeats(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = self.write_story(
                root,
                [
                    {
                        "line_id": f"story:{index}",
                        "chapter": "1",
                        "sequence": index,
                        "speaker": "Ada",
                        "text": text,
                    }
                    for index, text in enumerate(("First line.", "Last line."), 1)
                ],
            )
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": name,
                        "sequence": index,
                        "kind": "speech" if line_id else "silent",
                        "control": "automatic" if successor else "terminal",
                        "successors": [successor] if successor else [],
                        **({"line_id": line_id} if line_id else {}),
                    }
                    for index, (name, line_id, successor) in enumerate(
                        (
                            ("first", "story:1", "question"),
                            ("question", None, "exclamation"),
                            ("exclamation", None, "last"),
                            ("last", "story:2", None),
                        ),
                        1,
                    )
                ],
            )
            captured, recognize = self.capture(
                root,
                story,
                (
                    ((255, 0, 0), "Ada", "First line."),
                    ((0, 255, 0), "Ada", "?"),
                    ((0, 0, 255), "Ada", ""),
                    ((255, 255, 0), "Ada", " ？ "),
                    ((255, 0, 255), "Ada", "!"),
                    ((0, 255, 255), "Ada", "Last line."),
                ),
            )
            recovered = recover_live_replay_capture(
                captured.corpus,
                root / "recovered",
                story_index=story,
                sequence_plan=plan,
                minimum_events=4,
            )
            corpus = json.loads(recovered.corpus.read_bytes())
            self.assertTrue(recovered.sufficient)
            self.assertEqual(recovered.event_count, 4)
            self.assertEqual(
                [item["text"] for item in corpus["dialogue"]],
                ["First line.", "?", "!", "Last line."],
            )
            sealed = seal_sequence_replay(
                recovered.corpus,
                root / "sealed",
                story_index=story,
                sequence_plan=plan,
                recognizer=recognize,
                interval_seconds=0.002,
                timeout_seconds=5,
            )
            self.assertTrue(sealed.corpus.is_file())

    def test_legacy_canonical_symbol_retains_speech_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = self.write_story(
                root,
                [
                    {
                        "line_id": "story:1",
                        "chapter": "1",
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "?",
                    }
                ],
            )
            plan_path = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "spoken-symbol",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:1",
                    }
                ],
            )
            resolver = ChapterVoicePreloader.load_optional(story)
            plan = LiveSequencePlan.load(plan_path, story)
            observation = recovery._Observation(
                1, (), "Ada", "?", "story:1", "legacy-dialogue", True, 100
            )
            candidates = recovery._candidate_events([observation], resolver, plan)
            self.assertEqual(candidates[0][1], plan.event_for_line("story:1"))
            self.assertEqual(candidates[0][2], "exact-canonical-observation")

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_recovery_ledger_hash_refuses_fifo_cleans_staging_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            story = self.write_story(
                root,
                [
                    {
                        "line_id": "story:1",
                        "chapter": "1",
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "Captured speech.",
                    }
                ],
            )
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "first",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:1",
                    }
                ],
            )
            captured, _recognize = self.capture(
                root, story, (((255, 0, 0), "Ada", "Captured speech."),)
            )
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }
            output = root / "recovered"
            original_hash = recovery.sha256_file
            refused = []

            def checksum(candidate):
                selected = Path(candidate)
                self.assertEqual(selected.name, "observation-ledger.json")
                self.assertNotEqual(selected.parent, captured.directory)
                gate: RegularFileGate = {"path": selected, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    original_hash(candidate)
                refused.append(caught.exception)
                raise caught.exception

            def recover():
                return recover_live_replay_capture(
                    captured.corpus,
                    output,
                    story_index=story,
                    sequence_plan=plan,
                    minimum_events=1,
                    require_silent=False,
                )

            with (
                mock.patch.object(recovery, "sha256_file", checksum),
                self.assertRaisesRegex(OSError, "regular file") as caught,
            ):
                recover()
            self.assertEqual(len(refused), 1)
            self.assertIs(caught.exception, refused[0])
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(".recovered.*")), [])
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )
            result = recover()
            self.assertTrue(result.sufficient)
            self.assertEqual(result.event_count, 1)
            document = json.loads(result.corpus.read_text())
            binding = document["capture"]["observation_ledger"]
            self.assertEqual(
                binding["sha256"],
                hashlib.sha256((output / binding["path"]).read_bytes()).hexdigest(),
            )
            self.assertEqual(document["dialogue"][0]["line_id"], "story:1")
            self.assertEqual(list(root.glob(".recovered.*")), [])
            for path, payload in before.items():
                self.assertEqual(path.read_bytes(), payload)

    def test_rejects_noninteger_minimum_events_before_reading_inputs(self):
        for value in (True, 1.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    LiveReplayCaptureRecoveryError, "minimum_events must be positive"
                ):
                    recover_live_replay_capture(
                        "unread-capture.json",
                        "unwritten-output",
                        story_index="unread-story.jsonl",
                        sequence_plan="unread-plan.json",
                        minimum_events=value,
                    )

    def test_rejects_invalid_ledger_status_and_other_plan_recovery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lines = [
                {
                    "line_id": "story:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Ada",
                    "text": "Captured speech.",
                }
            ]
            story = self.write_story(root, lines)
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "first",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:1",
                    }
                ],
            )
            captured, _recognize = self.capture(
                root,
                story,
                (((255, 0, 0), "Ada", "Captured speech."),),
            )
            raw = json.loads(captured.corpus.read_text(encoding="utf-8"))
            binding = raw["capture"]["observation_ledger"]
            ledger_path = captured.directory / binding["path"]
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            ledger["observations"][0]["status"] = "invalid-status"
            ledger_payload = (json.dumps(ledger, indent=2) + "\n").encode("utf-8")
            ledger_path.write_bytes(ledger_payload)
            binding["sha256"] = hashlib.sha256(ledger_payload).hexdigest()
            captured.corpus.write_text(
                json.dumps(raw, indent=2) + "\n", encoding="utf-8"
            )

            with self.assertRaisesRegex(
                LiveReplayCaptureRecoveryError, "ledger status is invalid"
            ):
                recover_live_replay_capture(
                    captured.corpus,
                    root / "invalid-ledger",
                    story_index=story,
                    sequence_plan=plan,
                    minimum_events=1,
                    require_silent=False,
                )

            ledger["observations"][0]["status"] = "canonical"
            ledger_payload = (json.dumps(ledger, indent=2) + "\n").encode("utf-8")
            ledger_path.write_bytes(ledger_payload)
            binding["sha256"] = hashlib.sha256(ledger_payload).hexdigest()
            captured.corpus.write_text(
                json.dumps(raw, indent=2) + "\n", encoding="utf-8"
            )
            recovered = recover_live_replay_capture(
                captured.corpus,
                root / "recovered",
                story_index=story,
                sequence_plan=plan,
                minimum_events=1,
                require_silent=False,
            )
            other_plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "other",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:1",
                    }
                ],
            )

            with self.assertRaisesRegex(
                LiveReplayCaptureRecoveryError,
                "not bound to the selected sequence-plan",
            ):
                recover_live_replay_capture(
                    recovered.corpus,
                    root / "other-plan",
                    story_index=story,
                    sequence_plan=other_plan,
                    minimum_events=1,
                    require_silent=False,
                )

    def test_recovers_nonmonotonic_graph_and_preserves_concurrent_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lines = [
                {
                    "line_id": "story:1",
                    "chapter": "1",
                    "sequence": 24,
                    "speaker": "Ada",
                    "text": "First line.",
                },
                {
                    "line_id": "story:2",
                    "chapter": "1",
                    "sequence": 26,
                    "speaker": "Bea",
                    "text": "Second line.",
                },
            ]
            story = self.write_story(root, lines)
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "event-1",
                        "sequence": 24,
                        "kind": "speech",
                        "control": "automatic",
                        "successors": ["event-hidden"],
                        "line_id": "story:1",
                    },
                    {
                        "event_id": "event-hidden",
                        "sequence": 25,
                        "kind": "transition",
                        "control": "passive",
                        "successors": ["event-silent"],
                    },
                    {
                        "event_id": "event-silent",
                        "sequence": 111,
                        "kind": "silent",
                        "control": "automatic",
                        "successors": ["event-silent-2"],
                    },
                    {
                        "event_id": "event-silent-2",
                        "sequence": 26,
                        "kind": "silent",
                        "control": "automatic",
                        "successors": ["event-2"],
                    },
                    {
                        "event_id": "event-2",
                        "sequence": 27,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:2",
                    },
                ],
            )
            captured, recognize = self.capture(
                root,
                story,
                (
                    ((255, 0, 0), "Ada", "First line."),
                    ((0, 255, 0), "Narrator", "Ada nameplate noise", True),
                    ((0, 0, 255), "Narrator", "Bea nameplate noise", True),
                    ((255, 0, 255), "Narrator", "Second"),
                    ((255, 255, 0), "Bea", "Second line."),
                ),
            )
            raw_payload = captured.corpus.read_bytes()
            for version in (True, 1.0):
                with self.subTest(version=version):
                    forged = json.loads(raw_payload)
                    forged["schema_version"] = version
                    captured.corpus.write_text(json.dumps(forged), encoding="utf-8")
                    with self.assertRaisesRegex(
                        LiveReplayCaptureRecoveryError, "requires raw"
                    ):
                        recover_live_replay_capture(
                            captured.corpus,
                            root / f"invalid-{type(version).__name__}",
                            story_index=story,
                            sequence_plan=plan,
                        )
            captured.corpus.write_bytes(raw_payload)
            raw_sha256 = sha256_file(captured.corpus)
            with self.assertRaisesRegex(
                SequenceReplaySealError, "recover one explicit sequence"
            ):
                seal_sequence_replay(
                    captured.corpus,
                    root / "unsafe-seal",
                    story_index=story,
                    sequence_plan=plan,
                    recognizer=recognize,
                )

            recovered = recover_live_replay_capture(
                captured.corpus,
                root / "recovered",
                story_index=story,
                sequence_plan=plan,
                minimum_events=4,
            )
            complete = recover_live_replay_capture(
                captured.corpus,
                root / "recovered-complete",
                story_index=story,
                sequence_plan=plan,
                complete_visible_chapter=True,
            )
            document = json.loads(recovered.corpus.read_text(encoding="utf-8"))
            analysis = json.loads(recovered.report.read_text(encoding="utf-8"))
            sealed = seal_sequence_replay(
                recovered.corpus,
                root / "sealed",
                story_index=story,
                sequence_plan=plan,
                recognizer=recognize,
                interval_seconds=0.002,
                timeout_seconds=5,
            )

            self.assertTrue(recovered.sufficient)
            self.assertTrue(complete.sufficient)
            self.assertEqual(complete.event_count, 4)
            self.assertEqual(
                json.loads(complete.report.read_text(encoding="utf-8"))[
                    "acceptance_gate"
                ],
                {
                    "kind": "complete-visible-chapter",
                    "expected_visible_event_count": 4,
                    "selected_visible_event_count": 4,
                    "complete_visible_chapter": True,
                    "missing_event_ids": [],
                },
            )
            self.assertTrue(recovered.contains_silent)
            self.assertEqual(recovered.event_count, 4)
            self.assertEqual(
                [item["line_id"] for item in document["dialogue"]],
                ["story:1", "capture:2", "capture:3", "story:2"],
            )
            self.assertEqual(document["capture"]["unresolved_observation_count"], 0)
            self.assertEqual(analysis["raw_observation_count"], 5)
            self.assertEqual(
                [
                    item["speaker_hint"]
                    for item in analysis["visually_classified_ellipsis_observations"]
                ],
                ["Ada", "Bea"],
            )
            self.assertEqual(
                [
                    item["observation_index"]
                    for item in analysis["absorbed_transient_observations"]
                ],
                [4],
            )
            self.assertEqual(sha256_file(captured.corpus), raw_sha256)
            self.assertTrue(sealed.corpus.is_file())

            output = root / "concurrent-recovered"

            def concurrent_publish(_staging, destination):
                destination.mkdir()
                (destination / "sentinel").write_text("existing", encoding="utf-8")
                raise AtomicPublicationError("Publication destination already exists")

            with mock.patch(
                "vntts.live_replay_capture_recover.rename_directory_no_replace",
                side_effect=concurrent_publish,
            ):
                with self.assertRaisesRegex(
                    LiveReplayCaptureRecoveryError, "already exists"
                ):
                    recover_live_replay_capture(
                        captured.corpus,
                        output,
                        story_index=story,
                        sequence_plan=plan,
                        minimum_events=4,
                    )
            self.assertEqual(
                (output / "sentinel").read_text(encoding="utf-8"), "existing"
            )

    def test_recovers_plan_frontier_from_nameplate_and_truncated_ocr(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lines = [
                {
                    "line_id": "story:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Ada",
                    "text": "First line.",
                },
                {
                    "line_id": "story:2",
                    "chapter": "1",
                    "sequence": 2,
                    "speaker": "Bea",
                    "text": "Huh.",
                },
                {
                    "line_id": "story:3",
                    "chapter": "1",
                    "sequence": 3,
                    "speaker": "Narrator",
                    "text": "The old woman raises a finger to her lips.",
                },
            ]
            story = self.write_story(root, lines)
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": f"event-{sequence}",
                        "sequence": sequence,
                        "kind": "speech",
                        "control": "terminal" if sequence == 3 else "automatic",
                        "successors": []
                        if sequence == 3
                        else [f"event-{sequence + 1}"],
                        "line_id": f"story:{sequence}",
                    }
                    for sequence in (1, 2, 3)
                ],
            )
            captured, _recognize = self.capture(
                root,
                story,
                (
                    ((255, 0, 0), "Ada", "First line."),
                    ((0, 255, 0), "Narrator", "Bea Huh."),
                    (
                        (0, 0, 255),
                        "Narrator",
                        "r RPA The old woman raises a fin",
                    ),
                ),
            )

            recovered = recover_live_replay_capture(
                captured.corpus,
                root / "recovered-frontier",
                story_index=story,
                sequence_plan=plan,
                minimum_events=3,
                require_silent=False,
            )
            suffix = recover_live_replay_capture(
                captured.corpus,
                root / "recovered-frontier-suffix",
                story_index=story,
                sequence_plan=plan,
                minimum_events=1,
                require_silent=False,
                start_event_id="event-3",
                end_event_id="event-3",
            )
            report = json.loads(recovered.report.read_text(encoding="utf-8"))

            self.assertTrue(recovered.sufficient)
            self.assertEqual(recovered.event_count, 3)
            self.assertEqual(
                [item["mapping_method"] for item in report["selected"]],
                [
                    "exact-canonical-observation",
                    "expected-frontier-speaker-text",
                    "expected-bounded-prefix",
                ],
            )
            self.assertEqual(suffix.event_count, 1)
            self.assertEqual(
                json.loads(suffix.report.read_text(encoding="utf-8"))[
                    "requested_start_event_id"
                ],
                "event-3",
            )
            self.assertEqual(
                json.loads(suffix.report.read_text(encoding="utf-8"))[
                    "requested_end_event_id"
                ],
                "event-3",
            )

    def test_insufficient_branch_capture_publishes_only_analysis(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lines = [
                {
                    "line_id": f"story:{index}",
                    "chapter": "1",
                    "sequence": index,
                    "speaker": speaker,
                    "text": text,
                }
                for index, speaker, text in (
                    (1, "Ada", "First line."),
                    (2, "Bea", "Missing middle line."),
                    (3, "Cora", "Third line."),
                )
            ]
            story = self.write_story(root, lines)
            plan = self.write_plan(
                root,
                story,
                [
                    {
                        "event_id": "event-1",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "manual",
                        "successors": ["event-2", "event-3"],
                        "line_id": "story:1",
                    },
                    {
                        "event_id": "event-2",
                        "sequence": 2,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:2",
                    },
                    {
                        "event_id": "event-3",
                        "sequence": 3,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:3",
                    },
                ],
            )
            captured, _recognize = self.capture(
                root,
                story,
                (
                    ((255, 0, 0), "Ada", "First line."),
                    ((0, 0, 255), "Cora", "Third line."),
                ),
            )

            result = recover_live_replay_capture(
                captured.corpus,
                root / "insufficient",
                story_index=story,
                sequence_plan=plan,
                minimum_events=2,
                require_silent=False,
            )
            report = json.loads(result.report.read_text(encoding="utf-8"))

            self.assertFalse(result.sufficient)
            self.assertEqual(result.event_count, 1)
            self.assertIsNone(result.corpus)
            self.assertFalse((result.directory / "corpus.json").exists())
            self.assertFalse(report["sufficient"])
            self.assertEqual(report["recommended_follow_up_capture"]["events"], [])

            with self.assertRaisesRegex(
                LiveReplayCaptureRecoveryError, "one deterministic path"
            ):
                recover_live_replay_capture(
                    captured.corpus,
                    root / "invalid-complete",
                    story_index=story,
                    sequence_plan=plan,
                    complete_visible_chapter=True,
                )
            self.assertFalse((root / "invalid-complete").exists())

            raw = json.loads(captured.corpus.read_text(encoding="utf-8"))
            frame = captured.directory / raw["dialogue"][0]["frames"][0]["path"]
            frame.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "frame checksum changed"):
                recover_live_replay_capture(
                    captured.corpus,
                    root / "changed",
                    story_index=story,
                    sequence_plan=plan,
                    minimum_events=1,
                    require_silent=False,
                )


if __name__ == "__main__":
    unittest.main()

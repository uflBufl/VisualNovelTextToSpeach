import hashlib
import json
import os
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.generated_audio import text_sha256, write_generated_audio_manifest
from vntts_artifacts.live_sequence import write_live_sequence_plan

from tests.ocr import test_adaptive as ocr_fixtures
from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from tests.replay_fixtures import write_sequence_replay_corpus
from tests.story_fixtures import write_verified_source_story
from tests.symlink_support import symlink_or_skip
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.live_replay import (
    LiveReplayRunner,
    LiveReplaySequenceBinding,
    LiveReplaySequenceExpectation,
    ReplayDialogue,
    ReplayFileBinding,
    ReplayFrameSource,
    _live_sequence_snapshot,
    _load_frame,
    _recognize_replay_frame,
    _sequence_replay_metrics,
    _sequence_route_integrity,
    load_live_replay_corpus,
    main,
)
from vntts.live_replay_capture import LiveReplayCaptureSession
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.reading.live import LiveDialogReader
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.settings import AppSettings


class LiveReplayTest(unittest.TestCase):
    def test_smoke_marcus_resolver_requires_measured_source_audio(self):
        path = Path(__file__).resolve().parent.parent / "samples/live-replay-smoke.json"
        corpus = load_live_replay_corpus(path)
        marcus = next(item for item in corpus.dialogue if item.character == "Marcus")
        self.assertEqual(marcus.line_id, "reverse1999:100628:69")
        self.assertEqual(marcus.expected_source, "game")

        document = corpus.story_document
        resolver = DialogueMatcher.from_document(document)
        line = resolver.resolve_exact(marcus.character, marcus.text)
        self.assertIsNotNone(line)
        self.assertEqual(line.line_id, marcus.line_id)
        self.assertTrue(line.has_full_source_audio)

        row = next(
            row for row in document["dialogue"] if row["line_id"] == marcus.line_id
        )
        row.pop("source_audio_duration_sample_count")
        resolver = DialogueMatcher.from_document(document)
        line = resolver.resolve_exact(marcus.character, marcus.text)
        self.assertIsNotNone(line)
        self.assertFalse(line.has_full_source_audio)

    def test_ordered_capture_retains_layout_without_changing_frame_receipts(self):
        before, _ = ocr_fixtures.AdaptiveOCRTest.frame(name="X", text="A")
        after, _ = ocr_fixtures.AdaptiveOCRTest.frame(
            lines=2, name="Adar Llwch Gwin", text="I"
        )
        images = (before, Image.new("RGB", before.size, "black"), after)
        for index, image in enumerate(images):
            image.info["vntts_replay_declared_identity"] = (0, index)
        frames = tuple(CapturedDialogFrame(image, 0) for image in images)
        item = ReplayDialogue(
            frames,
            ("first", "blank", "last"),
            ("0" * 64,) * 3,
            ("ocr",) * 3,
            "X",
            "A",
            None,
            None,
            True,
            None,
        )
        source = ReplayFrameSource((item,))
        first = source.capture()
        source.acknowledge(first)
        blank = source.capture()
        self.assertIsNone(frames[1].ocr_regions)
        self.assertIs(blank.image, frames[1].image)
        self.assertIs(blank.ocr_regions, first.ocr_regions)
        source.acknowledge(blank)
        self.assertEqual(source.consumed, [[True, True, False]])
        last = source.capture()
        self.assertIs(last, frames[2])
        self.assertNotEqual(
            last.ocr_regions.dialogue.top, first.ocr_regions.dialogue.top
        )
        self.assertGreater(
            last.ocr_regions.speaker.width, first.ocr_regions.speaker.width
        )

        independent = ReplayFrameSource((item,))
        independent.frame_index = 1
        self.assertIsNone(independent.capture().ocr_regions)

    def test_recorded_ocr_regions_are_local_to_the_saved_crop_and_frame(self):
        regions = OCRRegions(
            DialogRegion(0, 0, 0.5, 0.25),
            DialogRegion(0, 0.5, 1, 0.5),
        )
        image = Image.new("RGB", (96, 64), "black")
        with TemporaryDirectory() as directory:
            session = LiveReplayCaptureSession(Path(directory) / "capture")
            session.observe(CapturedDialogFrame(image, 0, regions), "Ada", "Hi")
            session.observe(image, "Ada", "Hi there.")
            result = session.finish()
            corpus = load_live_replay_corpus(result.corpus)

            document = json.loads(result.corpus.read_bytes())
            crop = DialogRegion(0.5, 0, 0.5, 1)
            document["dialog_region"] = crop.to_json()
            result.corpus.write_text(json.dumps(document), encoding="utf-8")
            recropped = load_live_replay_corpus(result.corpus).dialogue[0].frames[0]

        self.assertEqual(recropped.image.size, (48, 64))
        self.assertIsNone(recropped.ocr_regions)
        source = ReplayFrameSource(corpus.dialogue)
        first = source.capture()
        self.assertEqual(first.ocr_regions, regions)
        source.acknowledge(first)
        self.assertIsNone(source.capture().ocr_regions)

    def test_sequence_metrics_preserve_one_shot_input_counters(self):
        events = [
            {
                "stage": "sequence-playback-state",
                "outcome": "completed",
                "event_id": "event-1",
                "line_id": "story:1",
            },
            {
                "stage": "sequence-audio-auto",
                "reason": "observation-bounded-lookahead",
                "event_id": "event-1",
                "line_id": "story:1",
            },
        ]
        advances = [{"state": "dispatched"}, {"state": "confirmed"}]
        expected = {
            "event_ids": ["event-1"],
            "line_ids": ["story:1"],
            "ocr_calls": 1,
            "bounded_recoveries": 1,
            "key_dispatch_attempts": 1,
            "confirmed_key_dispatches": 1,
        }
        for one_shot in (False, True):
            with self.subTest(one_shot=one_shot):
                self.assertEqual(
                    _sequence_replay_metrics(
                        "audio-auto",
                        iter(events) if one_shot else events,
                        iter([{"dialogue_index": 1, "frame_index": 1}]),
                        iter(advances) if one_shot else advances,
                    ),
                    expected,
                )

    def test_replay_limits_are_validated_before_running(self):
        corpus = SimpleNamespace(dialogue=(object(),))
        for field in ("interval_seconds", "timeout_seconds"):
            for value in (float("nan"), float("inf"), 0.0, -1.0):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "finite and positive"):
                        LiveReplayRunner(corpus, **{field: value})

    def test_audio_stack_uses_one_strict_source_audio_contract(self):
        runner = object.__new__(LiveReplayRunner)
        runner.corpus = SimpleNamespace(
            dialogue=(SimpleNamespace(character="Rhiannon"),)
        )
        runner.audio_source_policy = "prefer-generated"
        resolver = object()

        library = SimpleNamespace(live_fallbacks={})
        live_backend = object()
        audio_output = object()
        router = Mock()
        with (
            patch("vntts.live_replay.GeneratedAudioLibrary", return_value=library),
            patch(
                "vntts.live_replay.ReplayLiveSpeechBackend",
                return_value=live_backend,
            ),
            patch("vntts.live_replay.ReplayAudioOutput", return_value=audio_output),
            patch(
                "vntts.live_replay.GeneratedAudioFallbackBackend",
                return_value=router,
            ) as fallback_backend,
        ):
            result = runner._create_audio_stack(object(), resolver)

        self.assertEqual(result, (live_backend, library, audio_output, router))
        fallback_backend.assert_called_once_with(
            live_backend,
            library,
            resolver,
            audio_source_policy="prefer-generated",
            audio_output=audio_output,
        )
        router.set_live_mode_active.assert_called_once_with(True)

    def test_ocr_replay_uses_production_confidence_profile_search(self):
        frame = CapturedDialogFrame(Image.new("RGB", (80, 40), "black"), 0.0)
        with patch(
            "vntts.live_replay.recognize_live_frame",
            return_value=("Rhiannon", "Stop it."),
        ) as recognize:
            result = _recognize_replay_frame(frame)

        self.assertEqual(result, ("Rhiannon", "Stop it."))
        recognize.assert_called_once_with(frame, ellipsis_speaker_resolver=None)

        resolver = object()
        with patch(
            "vntts.live_replay.recognize_live_frame",
            return_value=("Rhiannon", "..."),
        ) as recognize:
            result = _recognize_replay_frame(
                frame,
                ellipsis_speaker_resolver=resolver,
            )

        self.assertEqual(result, ("Rhiannon", "..."))
        recognize.assert_called_once_with(
            frame,
            ellipsis_speaker_resolver=resolver,
        )

    def create_corpus(self, directory):
        directory = Path(directory)
        first = Image.new("RGB", (320, 120), "black")
        first.putpixel((0, 0), (255, 0, 0))
        ImageDraw.Draw(first).rectangle((20, 15, 200, 35), fill="white")
        first.save(directory / "first.png")
        second = Image.new("RGB", (320, 120), "black")
        second.putpixel((0, 0), (0, 0, 255))
        ImageDraw.Draw(second).rectangle((50, 65, 300, 90), fill="white")
        second.save(directory / "second.png")
        path = directory / "corpus.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "Rhiannon deterministic smoke",
                    "dialogue": [
                        {
                            "frames": ["first.png", "first.png"],
                            "character": "Rhiannon",
                            "text": "I, erhm ...",
                            "line_id": "reverse1999:rhiannon:1",
                            "source_audio_status": "available",
                            "source_audio_duration_seconds": 0.001,
                            "expected_source": "live:replay-live-tts",
                        },
                        {
                            "frames": ["second.png", "second.png"],
                            "character": "Hotelier",
                            "text": "So, you haven't any then.",
                            "line_id": "reverse1999:rhiannon:2",
                            "source_audio_status": "missing",
                            "expected_source": "live:replay-live-tts",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def recognize(frame):
        marker = frame.image.getpixel((0, 0))
        if marker == (255, 0, 0):
            return "Rhiannon", "I, erhm ..."
        return "Hotelier", "So, you haven't any then."

    def test_replays_fingerprint_route_playback_and_auto_advance_pipeline(self):
        with TemporaryDirectory() as temporary_directory:
            corpus = load_live_replay_corpus(self.create_corpus(temporary_directory))

            report = LiveReplayRunner(
                corpus,
                recognizer=self.recognize,
                interval_seconds=0.002,
                timeout_seconds=2,
            ).run()

        self.assertTrue(report["successful"], report)
        self.assertEqual(
            report["route_sources"],
            ["live:replay-live-tts", "live:replay-live-tts"],
        )
        self.assertEqual(report["advance_requests"], 2)
        startup = next(row for row in report["timelines"] if row["generation"] == 0)
        self.assertTrue(
            any(event["stage"] == "ocr-attempt" for event in startup["events"])
        )
        first = next(row for row in report["timelines"] if row["generation"] == 1)
        first_stages = {event["stage"] for event in first["events"]}
        self.assertEqual(
            first_stages,
            {
                "ocr-attempt",
                "tracker-admission",
                "capture",
                "ocr",
                "stable-text",
                "route-decision",
                "voice-resolution",
                "generation-start",
                "playback-start",
                "first-pcm",
                "playback-completion",
                "playback-outcome",
                "key-dispatch",
                "confirmed-next-dialogue",
                "auto-advance-withheld",
            },
        )

    def test_sequence_shadow_runs_production_controller_and_reports_gate_metrics(self):
        with TemporaryDirectory() as temporary_directory:
            story_lines = [
                {
                    "line_id": "story:shadow:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Rhiannon",
                    "text": "...",
                    "source_audio_status": "available",
                    "source_audio_duration_seconds": 0.001,
                    "expect_playback": False,
                },
                {
                    "line_id": "story:shadow:2",
                    "chapter": "1",
                    "sequence": 2,
                    "speaker": "Centurion",
                    "text": "The generated storm passes.",
                    "source_audio_status": "absent",
                },
                {
                    "line_id": "story:shadow:3",
                    "chapter": "1",
                    "sequence": 3,
                    "speaker": "Hotelier",
                    "text": "A live fallback closes the scene.",
                    "source_audio_status": "absent",
                },
            ]
            events = [
                {
                    "event_id": "shadow-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["shadow-2"],
                    "line_id": "story:shadow:1",
                },
                {
                    "event_id": "shadow-2",
                    "sequence": 2,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["shadow-3"],
                    "line_id": "story:shadow:2",
                },
                {
                    "event_id": "shadow-3",
                    "sequence": 3,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:shadow:3",
                },
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="shadow",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=tuple(line["line_id"] for line in story_lines),
                observations={
                    "story:shadow:1": [("Rhiannon", "...")],
                    "story:shadow:2": [
                        ("Centurion", "The generated"),
                        ("Centurion", "The generated storm passes."),
                    ],
                    "story:shadow:3": [
                        ("Hotelier", "A live fallback closes the scene.")
                    ],
                },
                expected_counts={
                    "ocr_calls": 4,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 2,
                    "confirmed_key_dispatches": 2,
                },
                focus_probes=(False, True),
                generated_line_id="story:shadow:2",
            )

            corpus = load_live_replay_corpus(path)
            report = LiveReplayRunner(
                corpus,
                interval_seconds=0.002,
                timeout_seconds=4,
            ).run()

            self.assertEqual(report["provenance"]["corpus_sha256"], sha256_file(path))
            self.assertEqual(
                report["provenance"]["story_index_sha256"],
                sha256_file(corpus.live_sequence.story_index.path),
            )
            self.assertEqual(
                report["provenance"]["live_sequence_plan_sha256"],
                sha256_file(corpus.live_sequence.plan.path),
            )

        self.assertTrue(report["successful"], report)
        self.assertTrue(report["sequence"]["successful"])
        self.assertEqual(report["sequence"]["mode"], "shadow")
        self.assertEqual(
            report["route_sources"],
            ["generated", "live:replay-live-tts"],
        )
        self.assertGreaterEqual(
            report["media_integrity"]["frame_consumption"]["focus_probe_calls"],
            2,
        )
        self.assertEqual(
            report["media_integrity"]["frame_consumption"]["skipped_count"],
            0,
        )

    def test_sequence_audio_manual_fails_closed_on_ambiguous_identical_anchor(self):
        with TemporaryDirectory() as temporary_directory:
            repeated = "The same words appear twice."
            story_lines = [
                {
                    "line_id": "story:repeat:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Rhiannon",
                    "text": repeated,
                },
                {
                    "line_id": "story:repeat:2",
                    "chapter": "1",
                    "sequence": 2,
                    "speaker": "Rhiannon",
                    "text": repeated,
                },
            ]
            events = [
                {
                    "event_id": "repeat-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["repeat-2"],
                    "line_id": "story:repeat:1",
                },
                {
                    "event_id": "repeat-2",
                    "sequence": 2,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:repeat:2",
                },
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="audio-manual",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=("story:repeat:1", "story:repeat:2"),
                expected_counts={
                    "ocr_calls": 1,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )

            report = LiveReplayRunner(
                load_live_replay_corpus(path),
                interval_seconds=0.002,
                timeout_seconds=0.2,
            ).run()

        self.assertFalse(report["successful"])
        self.assertIn("completion", report["failed_gates"])
        self.assertIn("errors", report["failed_gates"])
        self.assertEqual(report["errors"], ["Live replay timed out after 0.2 seconds"])
        self.assertEqual(report["observed_dialogue"], [])
        self.assertEqual(report["route_sources"], [])
        self.assertEqual(report["sequence"]["observed"]["event_ids"], [])
        self.assertEqual(report["manual_advance_requests"], 0)
        self.assertEqual(report["advance_requests"], 0)

    def test_sequence_audio_auto_prefetches_and_routes_a_typewriter_prefix(self):
        with TemporaryDirectory() as temporary_directory:
            long_narration = (
                "The generated narration keeps rendering after playback starts, "
                "while the hotel lamps flicker and the final words take their time "
                "to settle into a complete and readable sentence."
            )
            story_lines = [
                {
                    "line_id": "story:prefix:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Rhiannon",
                    "text": "The first source line is already complete.",
                    "source_audio_status": "available",
                    "source_audio_duration_seconds": 0.001,
                },
                {
                    "line_id": "story:prefix:2",
                    "chapter": "1",
                    "sequence": 2,
                    "speaker": "Centurion",
                    "text": long_narration,
                    "source_audio_status": "absent",
                },
                {
                    "line_id": "story:prefix:3",
                    "chapter": "1",
                    "sequence": 3,
                    "speaker": "Rhiannon",
                    "text": "The terminal source line is complete.",
                    "source_audio_status": "available",
                    "source_audio_duration_seconds": 0.001,
                },
            ]
            events = [
                {
                    "event_id": "prefix-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["prefix-2"],
                    "line_id": "story:prefix:1",
                },
                {
                    "event_id": "prefix-2",
                    "sequence": 2,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["prefix-3"],
                    "line_id": "story:prefix:2",
                },
                {
                    "event_id": "prefix-3",
                    "sequence": 3,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:prefix:3",
                },
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="audio-auto",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=tuple(line["line_id"] for line in story_lines),
                observations={
                    "story:prefix:1": [
                        ("Rhiannon", "The first source line is already complete.")
                    ],
                    "story:prefix:2": [
                        ("Centurion", "T"),
                        ("corrupted nameplate", "The generated narration keeps"),
                        ("corrupted nameplate", "The generated narration keeps"),
                        ("Centurion", long_narration[:-42]),
                        ("???", long_narration),
                    ],
                    "story:prefix:3": [
                        ("Rhiannon", "The terminal source line is complete.")
                    ],
                },
                expected_counts={
                    "ocr_calls": 7,
                    "bounded_recoveries": 1,
                    "key_dispatch_attempts": 2,
                    "confirmed_key_dispatches": 2,
                },
                generated_line_id="story:prefix:2",
            )

            report = LiveReplayRunner(
                load_live_replay_corpus(path),
                interval_seconds=0.002,
                timeout_seconds=4,
            ).run()

        self.assertTrue(report["successful"], report)
        self.assertEqual(
            report["route_integrity"],
            {
                "successful": True,
                "wrong_line_routes": 0,
                "wrong_speaker_routes": 0,
                "duplicate_event_routes": 0,
                "stale_routes": 0,
                "app_skipped_dialogue": 0,
                "expected_line_ids": [
                    "story:prefix:1",
                    "story:prefix:2",
                    "story:prefix:3",
                ],
                "observed_line_ids": [
                    "story:prefix:1",
                    "story:prefix:2",
                    "story:prefix:3",
                ],
            },
        )
        self.assertEqual(
            report["route_sources"],
            ["live:replay-live-tts", "generated", "live:replay-live-tts"],
        )
        recognized_frame_identities = {
            (frame["dialogue_index"], frame["frame_index"])
            for frame in report["media_integrity"]["recognized_frames"]
        }
        self.assertEqual(
            recognized_frame_identities,
            {(1, 1), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (3, 1)},
        )
        self.assertTrue(
            all(
                frame["route_kind"] == "ocr"
                for dialogue in report["media_integrity"]["frame_consumption"][
                    "dialogues"
                ]
                for frame in dialogue["frames"]
            )
        )
        generated_route = next(
            route for route in report["routes"] if route["line_id"] == "story:prefix:2"
        )
        self.assertEqual(
            generated_route["artifact_preflight_state"],
            "generated-audio-entry-reserved",
        )
        prefetch = next(
            event
            for event in report["sequence"]["events"]
            if event["stage"] == "sequence-successor-prefetch"
            and event.get("line_id") == "story:prefix:2"
        )
        self.assertEqual(prefetch["outcome"], "reserved")
        self.assertEqual(prefetch["target_event_id"], "prefix-2")
        self.assertEqual(len(report["media_integrity"]["generated_playback"]), 1)
        canonical_full = next(
            event
            for timeline in report["timelines"]
            for event in timeline["events"]
            if event["stage"] == "canonical-full-text"
        )
        self.assertGreater(canonical_full["first_pcm_before_canonical_full_ms"], 0)

    def test_sequence_branch_uses_bounded_ocr_without_sending_a_key(self):
        with TemporaryDirectory() as temporary_directory:
            story_lines = [
                {
                    "line_id": f"story:branch:{index}",
                    "chapter": "1",
                    "sequence": index,
                    "speaker": speaker,
                    "text": text,
                }
                for index, speaker, text in (
                    (1, "Ada", "First visible line."),
                    (2, "Bea", "Skipped intermediate line."),
                    (3, "Cora", "Actually visible third line."),
                    (4, "Dora", "Left choice result."),
                    (5, "Eira", "Right choice result."),
                )
            ]
            events = [
                {
                    "event_id": "branch-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["branch-2"],
                    "line_id": "story:branch:1",
                },
                {
                    "event_id": "branch-2",
                    "sequence": 2,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["branch-3"],
                    "line_id": "story:branch:2",
                },
                {
                    "event_id": "branch-3",
                    "sequence": 3,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["branch-choice"],
                    "line_id": "story:branch:3",
                },
                {
                    "event_id": "branch-choice",
                    "sequence": 4,
                    "kind": "choice",
                    "control": "manual",
                    "successors": ["branch-left", "branch-right"],
                },
                {
                    "event_id": "branch-left",
                    "sequence": 5,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:branch:4",
                },
                {
                    "event_id": "branch-right",
                    "sequence": 6,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:branch:5",
                },
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="audio-manual",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=(
                    "story:branch:1",
                    "story:branch:3",
                    "story:branch:5",
                ),
                observations={
                    "story:branch:1": [("Ada", "First visible line.")],
                    "story:branch:3": [("Cora", "Actually visible third line.")],
                    "story:branch:5": [("Narrator", "Right choice result.")],
                },
                expected_counts={
                    "ocr_calls": 3,
                    "bounded_recoveries": 2,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )

            report = LiveReplayRunner(
                load_live_replay_corpus(path),
                interval_seconds=0.002,
                timeout_seconds=4,
            ).run()

        self.assertTrue(report["successful"], report)
        self.assertTrue(report["route_integrity"]["successful"])
        self.assertFalse(
            any(
                value
                for key, value in report["route_integrity"].items()
                if key
                in {
                    "wrong_line_routes",
                    "wrong_speaker_routes",
                    "duplicate_event_routes",
                    "stale_routes",
                    "app_skipped_dialogue",
                }
            )
        )
        self.assertEqual(report["sequence"]["observed"]["bounded_recoveries"], 2)
        self.assertEqual(report["sequence"]["observed"]["key_dispatch_attempts"], 0)
        self.assertEqual(report["sequence"]["observed"]["confirmed_key_dispatches"], 0)
        self.assertEqual(
            report["sequence"]["observed"]["event_ids"],
            ["branch-1", "branch-3", "branch-right"],
        )

    def test_tracked_sequence_rollout_corpora_pass(self):
        native_input = self.enterContext(
            patch(
                "vntts.reading.advance.dispatch.send_input",
                side_effect=AssertionError("Replay must not control a real window"),
            )
        )
        root = Path(__file__).resolve().parents[1] / "samples"
        reports = []
        for corpus_name in (
            "sequence-live-replay-shadow.json",
            "sequence-live-replay-audio-manual.json",
            "sequence-live-replay-audio-auto.json",
            "sequence-live-replay-audio-auto-safety.json",
        ):
            corpus = load_live_replay_corpus(root / corpus_name)
            report = LiveReplayRunner(
                corpus,
                interval_seconds=0.002,
                timeout_seconds=30,
            ).run()
            native_input.assert_not_called()
            reports.append(report)
            recognized_dialogues = {
                frame["dialogue_index"]
                for frame in report["media_integrity"]["recognized_frames"]
            }
            self.assertTrue(
                {
                    index
                    for index, dialogue in enumerate(corpus.dialogue, 1)
                    if dialogue.expect_playback
                }.issubset(recognized_dialogues),
                {"corpus": corpus_name, "recognized_dialogues": recognized_dialogues},
            )
            diagnostics = {
                "corpus": corpus_name,
                "failed_gates": report["failed_gates"],
                "errors": report["errors"],
            }
            if "dialogue" in report["failed_gates"]:
                diagnostics["dialogue"] = (
                    report["expected_dialogue"],
                    report["observed_dialogue"],
                )
            if "route_sources" in report["failed_gates"]:
                diagnostics["route_sources"] = report["route_sources"]
            if "advance_requests" in report["failed_gates"]:
                diagnostics["advance_requests"] = report["advance_requests"]
            if "sequence" in report["failed_gates"]:
                diagnostics["sequence"] = {
                    key: report["sequence"][key]
                    for key in ("mode", "expected", "observed")
                }
            if "route_integrity" in report["failed_gates"]:
                diagnostics["route_integrity"] = report["route_integrity"]
            if "frame_consumption" in report["failed_gates"]:
                diagnostics["frame_consumption"] = report["media_integrity"][
                    "frame_consumption"
                ]
            self.assertTrue(
                report["successful"],
                diagnostics,
            )

        self.assertTrue(
            all(report["route_integrity"]["successful"] for report in reports),
            reports,
        )
        safety = reports[-1]
        self.assertEqual(safety["advance_requests"], 3)
        self.assertEqual(
            safety["sequence"]["observed"]["line_ids"],
            [
                "fixture:rhiannon:1",
                None,
                "fixture:fledgling:1",
                "fixture:narrator:1",
            ],
        )

        self.assertEqual(
            [report["sequence"]["mode"] for report in reports],
            ["shadow", "audio-manual", "audio-auto", "audio-auto"],
        )
        self.assertEqual(
            [
                report["sequence"]["observed"]["key_dispatch_attempts"]
                for report in reports
            ],
            [3, 0, 3, 3],
        )
        self.assertEqual(
            [
                report["sequence"]["observed"]["bounded_recoveries"]
                for report in reports
            ],
            [0, 3, 2, 1],
        )

    def test_tracked_checksum_bound_text_uses_binary_fixtures(self):
        root = Path(__file__).resolve().parents[1]
        self.assertIn(
            "samples/*.fixture -text -eol",
            (root / ".gitattributes").read_text(encoding="utf-8").splitlines(),
        )
        for path in sorted((root / "samples").glob("sequence-live-replay-*.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            sequence = document.get("live_sequence")
            if sequence is None:
                continue
            for binding in (
                document["generated_audio_manifest"],
                sequence["story_index"],
                sequence["plan"],
            ):
                self.assertEqual(Path(binding["path"]).suffix, ".fixture", path)

    def test_sequence_route_integrity_reports_every_unsafe_outcome(self):
        dialogue = (
            SimpleNamespace(
                expect_playback=True,
                line_id="line-1",
                character="Ada",
            ),
            SimpleNamespace(
                expect_playback=True,
                line_id="line-2",
                character="Bea",
            ),
            SimpleNamespace(
                expect_playback=True,
                line_id="line-3",
                character="Cora",
            ),
        )
        played = [
            {
                "generation": 1,
                "line_id": "line-2",
                "character": "Wrong Bea",
                "text": "second",
            },
            {
                "generation": 2,
                "line_id": "line-2",
                "character": "Bea",
                "text": "second again",
            },
            {
                "generation": 3,
                "line_id": "stale-line",
                "character": "Old",
                "text": "stale",
            },
        ]

        integrity = _sequence_route_integrity(dialogue, played)

        self.assertFalse(integrity["successful"])
        self.assertEqual(integrity["wrong_line_routes"], 2)
        self.assertEqual(integrity["wrong_speaker_routes"], 1)
        self.assertEqual(integrity["duplicate_event_routes"], 1)
        self.assertEqual(integrity["stale_routes"], 1)
        self.assertEqual(integrity["app_skipped_dialogue"], 2)

    def test_sequence_contract_rejects_mode_and_canonical_identity_mismatches(self):
        with TemporaryDirectory() as temporary_directory:
            story_lines = [
                {
                    "line_id": "story:contract:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Ada",
                    "text": "Canonical text.",
                }
            ]
            events = [
                {
                    "event_id": "contract-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:contract:1",
                }
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="shadow",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=("story:contract:1",),
                expected_counts={
                    "ocr_calls": 1,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )
            document = json.loads(path.read_text(encoding="utf-8"))
            document["live_sequence"]["mode"] = "automatic"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported.*mode"):
                load_live_replay_corpus(path)

            document["live_sequence"]["mode"] = "shadow"
            document["dialogue"][0]["text"] = "Changed text."
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with.*canonical"):
                load_live_replay_corpus(path)

            document["dialogue"][0]["text"] = "Canonical text."
            document["dialogue"][0].pop("expected_source")
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must declare expected_source"):
                load_live_replay_corpus(path)

            document["dialogue"][0]["expected_source"] = "live:replay-live-tts"
            document["dialogue"][0].pop("event_id")
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no sequence event_id"):
                load_live_replay_corpus(path)

            document["dialogue"][0]["event_id"] = 42
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "event_id must be a string"):
                load_live_replay_corpus(path)

    def test_sequence_contract_rejects_out_of_order_dialogue(self):
        with TemporaryDirectory() as temporary_directory:
            story_lines = [
                {
                    "line_id": "story:ordered:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Ada",
                    "text": "First.",
                },
                {
                    "line_id": "story:ordered:2",
                    "chapter": "1",
                    "sequence": 2,
                    "speaker": "Bea",
                    "text": "Second.",
                },
            ]
            events = [
                {
                    "event_id": "ordered-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "automatic",
                    "successors": ["ordered-2"],
                    "line_id": "story:ordered:1",
                },
                {
                    "event_id": "ordered-2",
                    "sequence": 2,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:ordered:2",
                },
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="shadow",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=("story:ordered:1", "story:ordered:2"),
                expected_counts={
                    "ocr_calls": 2,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )
            document = json.loads(path.read_text(encoding="utf-8"))
            document["dialogue"].reverse()
            document["live_sequence"]["expected"]["event_ids"].reverse()
            document["live_sequence"]["expected"]["line_ids"].reverse()
            path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "bounded visible sequence path"):
                load_live_replay_corpus(path)

    def test_sequence_story_and_plan_remain_bound_after_corpus_load(self):
        with TemporaryDirectory() as temporary_directory:
            story_lines = [
                {
                    "line_id": "story:bound:1",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Ada",
                    "text": "Bound bytes.",
                }
            ]
            events = [
                {
                    "event_id": "bound-1",
                    "sequence": 1,
                    "kind": "speech",
                    "control": "terminal",
                    "successors": [],
                    "line_id": "story:bound:1",
                }
            ]
            path = write_sequence_replay_corpus(
                temporary_directory,
                mode="shadow",
                story_lines=story_lines,
                events=events,
                dialogue_line_ids=("story:bound:1",),
                expected_counts={
                    "ocr_calls": 1,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )
            corpus = load_live_replay_corpus(path)
            plan = Path(temporary_directory) / "live-sequence.json"
            original_plan = plan.read_bytes()
            plan.write_bytes(original_plan + b"\n")
            with self.assertRaisesRegex(ValueError, "plan changed"):
                LiveReplayRunner(corpus).run()

            plan.write_bytes(original_plan)
            corpus = load_live_replay_corpus(path)
            story = Path(temporary_directory) / "story.jsonl"
            story.write_bytes(story.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "story index changed"):
                LiveReplayRunner(corpus).run()

    def test_sequence_snapshot_preserves_verified_source_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            story = root / "story-index.jsonl"
            write_verified_source_story(story)
            plan = root / "live-sequence.json"
            write_live_sequence_plan(
                plan,
                {
                    "game_id": "replay-test",
                    "producer": {"name": "tests", "version": "1"},
                    "source_extract_sha256": hashlib.sha256(b"fixture").hexdigest(),
                    "chapters": [
                        {
                            "chapter": "24006",
                            "entry_event_ids": ["event-1"],
                            "events": [
                                {
                                    "event_id": "event-1",
                                    "sequence": 1,
                                    "kind": "speech",
                                    "control": "terminal",
                                    "successors": [],
                                    "line_id": "test:0",
                                }
                            ],
                        }
                    ],
                },
                story,
            )
            binding = LiveReplaySequenceBinding(
                "shadow",
                ReplayFileBinding(root, story.name, story, sha256_file(story)),
                ReplayFileBinding(root, plan.name, plan, sha256_file(plan)),
                LiveReplaySequenceExpectation(("event-1",), ("test:0",), 1, 0, 0, 0),
            )
            with _live_sequence_snapshot(binding) as snapshot:
                self.assertIsNotNone(snapshot)
                line = snapshot[1].dialogue[0]
            self.assertTrue(line.source_audio_authoritative)
            self.assertEqual(line.source_audio_completeness, "full")

    def test_sequence_validation_uses_captured_plan_bytes(self):
        with TemporaryDirectory() as directory:
            path = write_sequence_replay_corpus(
                directory,
                mode="shadow",
                story_lines=[
                    {
                        "line_id": "story:1",
                        "chapter": "1",
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "Bound bytes.",
                    }
                ],
                events=[
                    {
                        "event_id": "event-1",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:1",
                    }
                ],
                dialogue_line_ids=("story:1",),
                expected_counts={
                    "ocr_calls": 1,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )
            plan_path = Path(directory) / "live-sequence.json"
            original = plan_path.read_bytes()
            document = json.loads(original)
            expected_game_id = document["game_id"]
            document["game_id"] = "unbound replacement"
            observed_game_ids = []
            from vntts.reading.sequence.cursor import LiveSequencePlan

            load = LiveSequencePlan.load

            def load_during_replacement(selected_plan, selected_story):
                plan_path.write_text(json.dumps(document), encoding="utf-8")
                try:
                    plan = load(selected_plan, selected_story)
                    observed_game_ids.append(plan.game_id)
                    return plan
                finally:
                    plan_path.write_bytes(original)

            with patch(
                "vntts.live_replay.LiveSequencePlan.load",
                side_effect=load_during_replacement,
            ):
                load_live_replay_corpus(path)

            self.assertEqual(observed_game_ids, [expected_game_id])

    def test_unverified_game_audio_falls_back_without_blocking_auto_advance(self):
        with TemporaryDirectory() as temporary_directory:
            path = self.create_corpus(temporary_directory)
            document = json.loads(path.read_text(encoding="utf-8"))
            document["dialogue"][0].pop("source_audio_duration_seconds")
            path.write_text(json.dumps(document), encoding="utf-8")
            corpus = load_live_replay_corpus(path)

            report = LiveReplayRunner(
                corpus,
                recognizer=self.recognize,
                interval_seconds=0.002,
                timeout_seconds=2,
            ).run()

        self.assertTrue(report["successful"], report)
        self.assertEqual(report["errors"], [])
        self.assertEqual(
            report["route_sources"],
            ["live:replay-live-tts", "live:replay-live-tts"],
        )
        self.assertEqual(report["advance_requests"], 2)

    def test_shadow_input_releases_reader_until_the_last_frame_is_consumed(self):
        with TemporaryDirectory() as directory:
            corpus = load_live_replay_corpus(self.create_corpus(directory))
        source = ReplayFrameSource(corpus.dialogue)
        controller = AppController(
            AppSettings(
                capture_mode="window",
                live_sequence_mode="shadow",
                auto_advance_enabled=True,
            ),
            capture_target_factory=lambda _title: source,
        )
        controller.navigation.advance.input = source.dispatch_input
        harness = AutoAdvanceFakeFrameHarness()
        reader = controller.live_reader = harness.reader
        reader.advance.callback = controller.navigation.advance.callback()
        reader.advance.require_visible = False
        with (
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
            patch.object(
                source.condition,
                "wait",
                side_effect=AssertionError("waiting under reader lock"),
            ),
        ):
            harness.start()
            try:
                source.acknowledge(source.capture())
                harness.prepare_ready_dialogue()
                harness.finish_playback()
                harness.timer_scheduler.fire_next("request")
                self.assertEqual(source.advance_requests, 0)
                self.assertIsNone(reader.advance.failed_generation)
                self.assertEqual(harness.errors, [])
                source.acknowledge(source.capture())
                harness.timer_scheduler.fire_next("request")
                self.assertEqual(source.advance_requests, 1)
                self.assertEqual(source.dialogue_index, 1)
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def test_advance_waits_until_every_declared_frame_is_acknowledged(self):
        with TemporaryDirectory() as temporary_directory:
            corpus = load_live_replay_corpus(self.create_corpus(temporary_directory))
            source = ReplayFrameSource(corpus.dialogue)
            first = source.acknowledge(source.capture())
            started = Event()
            result = []

            def advance():
                started.set()
                result.append(source.advance())

            thread = Thread(target=advance)
            thread.start()
            self.assertTrue(started.wait(1))
            thread.join(0.05)
            self.assertTrue(thread.is_alive())

            second = source.acknowledge(source.capture())
            thread.join(1)

        self.assertFalse(thread.is_alive())
        self.assertEqual(result, [True])
        self.assertTrue(first["consumed"])
        self.assertEqual(first["frame_index"], 1)
        self.assertTrue(second["consumed"])
        self.assertEqual(second["frame_index"], 2)

    def test_route_replaces_prefix_observation_without_duplicate_skip(self):
        with TemporaryDirectory() as temporary_directory:
            corpus = load_live_replay_corpus(self.create_corpus(temporary_directory))
            source = ReplayFrameSource(corpus.dialogue)
            frame = source.capture()

            observed = source.acknowledge_observation(
                frame, route_kind="prefix-observation"
            )
            routed = source.acknowledge_route(frame, route_kind="generated")
            repeated = source.acknowledge_observation(frame, route_kind="ocr")
            snapshot = source.snapshot()

        self.assertTrue(observed["consumed"])
        self.assertTrue(routed["consumed"])
        self.assertTrue(repeated["consumed"])
        self.assertEqual(
            snapshot["dialogues"][0]["frames"][0]["route_kind"], "generated"
        )
        self.assertEqual(snapshot["skipped_count"], 0)

    def test_stop_unblocks_an_incomplete_frame_wait_without_completion(self):
        with TemporaryDirectory() as temporary_directory:
            corpus = load_live_replay_corpus(self.create_corpus(temporary_directory))
            source = ReplayFrameSource(corpus.dialogue)
            source.acknowledge(source.capture())
            started = Event()
            result = []

            def advance():
                started.set()
                result.append(source.advance())

            thread = Thread(target=advance)
            thread.start()
            self.assertTrue(started.wait(1))
            thread.join(0.05)
            self.assertTrue(thread.is_alive())

            source.stop()
            thread.join(1)
            consumption = source.snapshot()

        self.assertFalse(thread.is_alive())
        self.assertEqual(result, [False])
        self.assertFalse(source.completed.is_set())
        self.assertFalse(consumption["complete"])
        self.assertLess(consumption["consumed_count"], consumption["declared_count"])

    def test_hundred_declared_frames_are_all_consumed_before_success(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame = root / "frame.png"
            Image.new("RGB", (20, 20), "black").save(frame)
            frame_sha256 = sha256_file(frame)
            frame_spec = {
                "path": frame.name,
                "sha256": frame_sha256,
                "observed_character": "Rhiannon",
                "observed_text": "I, erhm ...",
            }
            path = root / "corpus.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "fixture_kind": "declared-frame-ledger-regression",
                        "dialogue": [
                            {
                                "frames": [dict(frame_spec) for _index in range(100)],
                                "character": "Rhiannon",
                                "text": "I, erhm ...",
                                "line_id": "fixture:rhiannon:100",
                                "source_audio_status": "available",
                                "source_audio_duration_seconds": 0.001,
                                "expected_source": "live:replay-live-tts",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = LiveReplayRunner(
                load_live_replay_corpus(path),
                interval_seconds=0.001,
                timeout_seconds=3,
            ).run()

        consumption = report["media_integrity"]["frame_consumption"]
        consumed_events = [
            event
            for event in report["media_integrity"]["recognized_frames"]
            if event["consumed"]
        ]
        self.assertTrue(report["successful"], report)
        self.assertTrue(consumption["complete"])
        self.assertEqual(consumption["declared_count"], 100)
        self.assertEqual(consumption["consumed_count"], 100)
        self.assertEqual(
            [event["frame_index"] for event in consumed_events],
            list(range(1, 101)),
        )
        self.assertTrue(
            all(
                event["path"] == "frame.png" and event["sha256"] == frame_sha256
                for event in consumed_events
            )
        )

    def test_sequence_frame_failure_still_shuts_down_controller_once(self):
        with TemporaryDirectory() as directory:
            line = {
                "line_id": "story:cleanup:1",
                "chapter": "1",
                "sequence": 1,
                "speaker": "Rhiannon",
                "text": "Hello.",
                "source_audio_status": "absent",
            }
            path = write_sequence_replay_corpus(
                directory,
                mode="shadow",
                story_lines=[line],
                events=[
                    {
                        "event_id": "cleanup-1",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": line["line_id"],
                    }
                ],
                dialogue_line_ids=(line["line_id"],),
                expected_counts={
                    "ocr_calls": 1,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
            )
            corpus = load_live_replay_corpus(path)
            primary = OSError("frame stop failed")
            released = []

            def stop_frames(_source):
                released.append("frames")
                raise primary

            def shutdown(_controller):
                released.append("controller")
                raise KeyboardInterrupt("controller cleanup failed")

            with (
                patch("vntts.live_replay.ReplayFrameSource.stop", stop_frames),
                patch("vntts.live_replay.AppController.shutdown", shutdown),
                patch("vntts.live_replay.LiveDialogReader", return_value=Mock()),
                patch(
                    "vntts.live_replay.ThreadPoolExecutor",
                    side_effect=lambda **_kwargs: Mock(),
                ),
                patch("vntts.live_replay.Event.wait", return_value=True),
                # This ordering test submits no work: explicitly release its
                # snapshots rather than leave a fake controller's gate pending.
                patch(
                    "vntts.live_replay._ReplaySnapshots.close",
                    lambda owner: owner._remove_directories(),
                ),
                self.assertRaises(OSError) as caught,
            ):
                LiveReplayRunner(corpus).run()
            self.assertIs(caught.exception, primary)
            self.assertEqual(released, ["frames", "controller"])
            self.assertEqual(
                primary.__notes__,
                ["Replay controller cleanup failed: controller cleanup failed"],
            )

    def test_legacy_timeout_drains_pending_ocr_before_executor_cancellation(self):
        release = Event()
        entered = Event()
        normal_wait = LiveDialogReader.wait
        with ThreadPoolExecutor(max_workers=1) as ocr_executor:

            def occupy_worker():
                entered.set()
                release.wait()

            ocr_executor.submit(occupy_worker)
            normal_shutdown = ocr_executor.shutdown

            def shutdown(*, wait=True, cancel_futures=False):
                normal_shutdown(wait=False, cancel_futures=cancel_futures)
                release.set()
                normal_shutdown(wait=wait)

            def executor_factory(*args, **kwargs):
                if kwargs.get("thread_name_prefix") == "replay-ocr":
                    return ocr_executor
                return ThreadPoolExecutor(*args, **kwargs)

            def wait_for_reader(reader, **kwargs):
                release.set()
                return normal_wait(reader, **kwargs)

            try:
                self.assertTrue(entered.wait(timeout=2))
                with (
                    TemporaryDirectory() as temporary_directory,
                    patch(
                        "vntts.live_replay.ThreadPoolExecutor",
                        side_effect=executor_factory,
                    ),
                    patch.object(ocr_executor, "shutdown", side_effect=shutdown),
                    patch.object(LiveDialogReader, "wait", wait_for_reader),
                ):
                    path = self.create_corpus(temporary_directory)
                    report = LiveReplayRunner(
                        load_live_replay_corpus(path),
                        interval_seconds=0.002,
                        timeout_seconds=0.01,
                    ).run()
                self.assertFalse(report["successful"])
                self.assertTrue(any("timed out" in error for error in report["errors"]))
            finally:
                release.set()

    def test_cli_refuses_reports_over_loaded_inputs_before_replay(self):
        with TemporaryDirectory() as directory:
            path = write_sequence_replay_corpus(
                directory,
                mode="shadow",
                story_lines=[
                    {
                        "line_id": "story:1",
                        "chapter": "1",
                        "sequence": 1,
                        "speaker": "Rhiannon",
                        "text": "A generated line.",
                    }
                ],
                events=[
                    {
                        "event_id": "event-1",
                        "sequence": 1,
                        "kind": "speech",
                        "control": "terminal",
                        "successors": [],
                        "line_id": "story:1",
                    }
                ],
                dialogue_line_ids=("story:1",),
                expected_counts={
                    "ocr_calls": 1,
                    "bounded_recoveries": 0,
                    "key_dispatch_attempts": 0,
                    "confirmed_key_dispatches": 0,
                },
                generated_line_id="story:1",
            )
            root = path.parent
            sources = [
                path,
                root / "sequence-0-0.png",
                root / "sequence-generated.json",
                root / "sequence-generated.wav",
                root / "story.jsonl",
                root / "live-sequence.json",
            ]
            original = {source: source.read_bytes() for source in sources}
            for source in sources:
                for alias in ("direct", "hardlink", "symlink"):
                    with self.subTest(input=source.name, alias=alias):
                        output = source if alias == "direct" else root / "report.json"
                        if alias == "hardlink":
                            os.link(source, output)
                        elif alias == "symlink":
                            symlink_or_skip(output, source)
                        errors = StringIO()
                        with (
                            patch("vntts.live_replay.LiveReplayRunner") as runner,
                            redirect_stderr(errors),
                        ):
                            self.assertEqual(
                                main([str(path), "--output", str(output)]), 1
                            )
                        self.assertIn(
                            "Output must differ from input files", errors.getvalue()
                        )
                        runner.assert_not_called()
                        self.assertEqual(
                            {item: item.read_bytes() for item in sources}, original
                        )
                        self.assertEqual(output.read_bytes(), original[source])
                        if alias != "direct":
                            output.unlink()

    def test_cli_refuses_default_report_alias_of_loaded_frame(self):
        with TemporaryDirectory() as directory:
            path = self.create_corpus(directory)
            image = path.parent / "first.png"
            original = image.read_bytes()
            output = path.with_suffix(".report.json")
            os.link(image, output)
            with (
                patch("vntts.live_replay.LiveReplayRunner") as runner,
                redirect_stderr(StringIO()),
            ):
                self.assertEqual(main([str(path)]), 1)
            runner.assert_not_called()
            self.assertEqual(image.read_bytes(), original)
            self.assertEqual(output.read_bytes(), original)

    def test_cli_replaces_an_existing_report(self):
        with TemporaryDirectory() as directory:
            path = self.create_corpus(directory)
            original = path.read_bytes()
            output = path.parent / "report.json"
            output.write_text("old report", encoding="utf-8")
            with (
                patch(
                    "vntts.live_replay.LiveReplayRunner.run",
                    return_value={"successful": True},
                ) as run,
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(main([str(path), "--output", str(output)]), 0)
            run.assert_called_once()
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")), {"successful": True}
            )
            self.assertEqual(path.read_bytes(), original)

    def test_cli_reports_output_publication_failure(self):
        with TemporaryDirectory() as temporary_directory:
            path = self.create_corpus(temporary_directory)
            output = Path(temporary_directory) / "report.json"
            output.write_text("old report", encoding="utf-8")
            errors = StringIO()
            with (
                patch(
                    "vntts.live_replay.LiveReplayRunner.run",
                    return_value={"successful": True},
                ),
                patch(
                    "vntts.live_replay.atomic_write_json",
                    side_effect=PermissionError("output is read-only"),
                ),
                redirect_stderr(errors),
            ):
                result = main([str(path), "--output", str(output)])
            self.assertEqual(result, 1)
            self.assertIn("output is read-only", errors.getvalue())
            self.assertEqual(output.read_text(encoding="utf-8"), "old report")

    def test_corpus_rejects_noninteger_schema_versions_as_format_errors(self):
        with TemporaryDirectory() as temporary_directory:
            path = self.create_corpus(temporary_directory)
            document = json.loads(path.read_text(encoding="utf-8"))
            for version in (True, 1.0, [], {}, None, "1"):
                with self.subTest(version=version):
                    document["schema_version"] = version
                    path.write_text(json.dumps(document), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError, "schema version|schema_version"
                    ):
                        load_live_replay_corpus(path)

    def test_cli_rejects_an_empty_corpus(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "empty.json"
            path.write_text(
                json.dumps({"schema_version": 1, "dialogue": []}),
                encoding="utf-8",
            )
            errors = StringIO()

            with redirect_stderr(errors):
                exit_code = main([str(path)])

        self.assertEqual(exit_code, 1)
        self.assertIn("no dialogue entries", errors.getvalue())

    def test_corpus_rejects_non_string_identity_and_route_fields(self):
        with TemporaryDirectory() as temporary_directory:
            path = self.create_corpus(temporary_directory)
            original = json.loads(path.read_text(encoding="utf-8"))
            for field, invalid in (
                ("name", {"wrong": "type"}),
                ("fixture_kind", ["wrong"]),
                ("character", 23),
                ("text", ["not", "speech"]),
                ("expected_source", 42),
                ("line_id", False),
                ("source_audio_status", ["available"]),
                ("source_audio_id", 123),
                ("source_audio_completeness", {"full": True}),
            ):
                with self.subTest(field=field):
                    document = json.loads(json.dumps(original))
                    target = (
                        document
                        if field in {"name", "fixture_kind"}
                        else document["dialogue"][0]
                    )
                    target[field] = invalid
                    path.write_text(json.dumps(document), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError, f"{field} must be a string"
                    ):
                        load_live_replay_corpus(path)

            original["name"] = ""
            original["fixture_kind"] = ""
            for field in ("character", "line_id", "source_audio_status"):
                original["dialogue"][0][field] = ""
            path.write_text(json.dumps(original), encoding="utf-8")
            corpus = load_live_replay_corpus(path)
            self.assertEqual(corpus.name, path.stem)
            self.assertEqual(corpus.fixture_kind, "saved-frame-ocr-replay")
            self.assertEqual(corpus.dialogue[0].character, "Narrator")
            self.assertEqual(corpus.dialogue[0].line_id, "replay:1")

    def test_representative_matrix_gates_prefixes_and_routes_exact_media(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame_specs = []
            observations = [
                ("Rhiannon", "I, erhm ..."),
                ("Hotelier", "A single room will be four coins"),
                ("Hotelier", "A single room will be four coins per night."),
                ("Adar Llwch Gwin Fledgling", "The old forest remembers every"),
                ("Narrator", "Night settles over the lake."),
            ]
            for observation_index, (character, text) in enumerate(observations):
                for repeat in range(4):
                    marker = observation_index * 4 + repeat
                    image = Image.new("RGB", (80, 40), "black")
                    left = (marker * 11) % 60
                    ImageDraw.Draw(image).rectangle(
                        (left, 4, min(79, left + 18), 35), fill="white"
                    )
                    frame_path = root / f"frame-{marker}.png"
                    image.save(frame_path)
                    frame_specs.append(
                        {
                            "path": frame_path.name,
                            "sha256": sha256_file(frame_path),
                            "observed_character": character,
                            "observed_text": text,
                        }
                    )

            generated_text = "The old forest remembers every footstep."
            generated_wav = root / "generated.wav"
            with wave.open(str(generated_wav), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(24_000)
                output.writeframes(b"\0\0\1\0\0\0")
            generated_wav_sha256 = sha256_file(generated_wav)
            manifest = root / "generated.json"
            write_generated_audio_manifest(
                manifest,
                {"fixture": "representative-device-free"},
                [
                    {
                        "line_id": "fixture:fledgling:1",
                        "text_sha256": text_sha256(generated_text),
                        "audio": generated_wav.name,
                        "audio_format": "wav-pcm16-mono",
                        "audio_sha256": generated_wav_sha256,
                        "sample_rate": 24_000,
                        "sample_count": 3,
                    }
                ],
            )
            manifest_sha256 = sha256_file(manifest)
            path = root / "corpus.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "Representative Rhiannon route matrix",
                        "fixture_kind": "representative-declared-observations",
                        "generated_audio_manifest": {
                            "path": manifest.name,
                            "sha256": manifest_sha256,
                        },
                        "dialogue": [
                            {
                                "frames": frame_specs[0:4],
                                "character": "Rhiannon",
                                "text": "I, erhm ...",
                                "line_id": "fixture:rhiannon:1",
                                "source_audio_status": "available",
                                "source_audio_duration_seconds": 0.001,
                                "expected_source": "live:replay-live-tts",
                            },
                            {
                                "frames": frame_specs[4:12],
                                "character": "Hotelier",
                                "text": "A single room will be four coins per night.",
                                "line_id": "fixture:hotelier:1",
                                "source_audio_status": "missing",
                                "expected_source": "live:replay-live-tts",
                            },
                            {
                                "frames": frame_specs[12:16],
                                "character": "Adar Llwch Gwin Fledgling",
                                "text": generated_text,
                                "line_id": "fixture:fledgling:1",
                                "source_audio_status": "missing",
                                "expected_source": "generated",
                            },
                            {
                                "frames": frame_specs[16:20],
                                "character": "Narrator",
                                "text": "Night settles over the lake.",
                                "line_id": "fixture:narrator:1",
                                "source_audio_status": "missing",
                                "expected_source": "live:replay-live-tts",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = LiveReplayRunner(
                load_live_replay_corpus(path),
                interval_seconds=0.002,
                timeout_seconds=3,
            ).run()
            document = json.loads(path.read_text(encoding="utf-8"))
            for item in document["dialogue"]:
                item.pop("expected_source")
            for expected_source, expected_success in (
                ("generated", True),
                ("live:replay-live-tts", False),
            ):
                with self.subTest(expected_source=expected_source):
                    document["dialogue"][2]["expected_source"] = expected_source
                    path.write_text(json.dumps(document), encoding="utf-8")
                    optional_report = LiveReplayRunner(
                        load_live_replay_corpus(path),
                        interval_seconds=0.002,
                        timeout_seconds=3,
                    ).run()
                    self.assertEqual(
                        optional_report["observed_dialogue"],
                        report["observed_dialogue"],
                    )
                    self.assertEqual(
                        optional_report["route_sources"], report["route_sources"]
                    )
                    self.assertEqual(
                        optional_report["successful"], expected_success, optional_report
                    )
                    self.assertEqual(
                        optional_report["provenance"],
                        report["provenance"] | {"corpus_sha256": sha256_file(path)},
                    )

        self.assertTrue(report["successful"], report)
        self.assertEqual(
            report["route_sources"],
            [
                "live:replay-live-tts",
                "live:replay-live-tts",
                "generated",
                "live:replay-live-tts",
            ],
        )
        self.assertEqual(report["advance_requests"], 4)
        self.assertEqual(len(report["media_integrity"]["frame_sha256s"]), 20)
        frame_consumption = report["media_integrity"]["frame_consumption"]
        self.assertTrue(frame_consumption["complete"])
        self.assertEqual(frame_consumption["declared_count"], 20)
        self.assertEqual(frame_consumption["consumed_count"], 20)
        generated = report["media_integrity"]["generated_playback"]
        self.assertEqual(generated[0]["sample_count"], 3)
        self.assertEqual(len(generated[0]["pcm_sha256"]), 64)
        self.assertEqual(report["fixture_kind"], "representative-declared-observations")
        self.assertEqual(
            report["provenance"]["generated_audio_manifest_sha256"],
            manifest_sha256,
        )
        self.assertEqual(
            report["provenance"]["recognition_sources"],
            ["declared-observation"],
        )
        self.assertEqual(
            report["provenance"]["generated_audio_artifacts"],
            [{"path": "generated.wav", "sha256": generated_wav_sha256}],
        )

    def test_checksum_bound_fixture_rejects_modified_frame(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame = root / "frame.png"
            Image.new("RGB", (20, 20), "black").save(frame)
            path = root / "corpus.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dialogue": [
                            {
                                "frames": [
                                    {
                                        "path": frame.name,
                                        "sha256": hashlib.sha256(b"stale").hexdigest(),
                                        "observed_character": "Rhiannon",
                                        "observed_text": "I, erhm ...",
                                    }
                                ],
                                "character": "Rhiannon",
                                "text": "I, erhm ...",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "checksum does not match"):
                load_live_replay_corpus(path)

    def test_frame_is_decoded_from_the_exact_bytes_that_were_hashed(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame = root / "frame.png"
            Image.new("RGB", (20, 20), "black").save(frame)
            expected_sha256 = sha256_file(frame)
            original_open = open
            swapped = False

            class SwapAfterRead:
                def __init__(self, source):
                    self.source = source

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self.source.__exit__(*args)

                def fileno(self):
                    return self.source.fileno()

                def read(self):
                    nonlocal swapped
                    payload = self.source.read()
                    swapped = True
                    Image.new("RGB", (20, 20), "white").save(frame)
                    return payload

            def open_with_swap(path, *args, **kwargs):
                source = original_open(path, *args, **kwargs)
                if Path(path).resolve() == frame.resolve() and "r" in args[0]:
                    return SwapAfterRead(source)
                return source

            with patch("vntts.live_replay.open", open_with_swap, create=True):
                captured, relative_path, digest, source = _load_frame(
                    root,
                    {
                        "path": frame.name,
                        "sha256": expected_sha256,
                        "observed_character": "Rhiannon",
                        "observed_text": "I, erhm ...",
                    },
                    None,
                )

        self.assertTrue(swapped)
        self.assertEqual(relative_path, "frame.png")
        self.assertEqual(digest, expected_sha256)
        self.assertEqual(captured.image.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(source, "declared-observation")

    def test_declared_observation_requires_a_checksum(self):
        with TemporaryDirectory() as temporary_directory:
            path = self.create_corpus(temporary_directory)
            document = json.loads(path.read_text(encoding="utf-8"))
            document["dialogue"][0]["frames"] = [
                {
                    "path": "first.png",
                    "observed_character": "Rhiannon",
                    "observed_text": "I, erhm ...",
                }
            ]
            path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "observation sha256"):
                load_live_replay_corpus(path)

    def test_incomplete_dialog_region_is_a_validation_error(self):
        with TemporaryDirectory() as temporary_directory:
            path = self.create_corpus(temporary_directory)
            document = json.loads(path.read_text(encoding="utf-8"))
            document["dialog_region"] = {"left": 0}
            path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "coordinates must be numbers"):
                load_live_replay_corpus(path)

    def test_serialized_media_paths_are_contained_and_not_symlinks(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            outside = root.parent / f"{root.name}-outside.png"
            Image.new("RGB", (20, 20), "black").save(outside)
            try:
                path = self.create_corpus(root)
                document = json.loads(path.read_text(encoding="utf-8"))
                document["dialogue"][0]["frames"] = [f"../{outside.name}"]
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "contained relative path"):
                    load_live_replay_corpus(path)

                link = root / "linked.png"
                symlink_or_skip(link, outside)
                document["dialogue"][0]["frames"] = [link.name]
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "must not contain symlinks"):
                    load_live_replay_corpus(path)

                outside_manifest = outside.with_suffix(".json")
                outside_manifest.write_text("{}", encoding="utf-8")
                document["dialogue"][0]["frames"] = ["first.png"]
                document["generated_audio_manifest"] = {
                    "path": f"../{outside_manifest.name}",
                    "sha256": sha256_file(outside_manifest),
                }
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "contained relative path"):
                    load_live_replay_corpus(path)

                manifest_link = root / "linked-generated.json"
                symlink_or_skip(manifest_link, outside_manifest)
                document["generated_audio_manifest"]["path"] = manifest_link.name
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "must not contain symlinks"):
                    load_live_replay_corpus(path)

                outside_audio = outside.with_suffix(".wav")
                outside_audio.write_bytes(b"bound-audio")
                generated_manifest = root / "generated.json"
                generated_document = {
                    "schema": "vntts.generated-audio",
                    "schema_version": 1,
                    "entry_count": 1,
                    "entries": [
                        {
                            "line_id": "fixture:1",
                            "text_sha256": hashlib.sha256(b"text").hexdigest(),
                            "audio": f"../{outside_audio.name}",
                            "audio_format": "wav-pcm16-mono",
                            "audio_sha256": sha256_file(outside_audio),
                            "sample_rate": 24_000,
                            "sample_count": 1,
                        }
                    ],
                }
                generated_manifest.write_text(
                    json.dumps(generated_document), encoding="utf-8"
                )
                document["generated_audio_manifest"] = {
                    "path": generated_manifest.name,
                    "sha256": sha256_file(generated_manifest),
                }
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "contained relative path"):
                    load_live_replay_corpus(path)

                audio_link = root / "linked.wav"
                symlink_or_skip(audio_link, outside_audio)
                generated_document["entries"][0]["audio"] = audio_link.name
                generated_manifest.write_text(
                    json.dumps(generated_document), encoding="utf-8"
                )
                document["generated_audio_manifest"]["sha256"] = sha256_file(
                    generated_manifest
                )
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "must not contain symlinks"):
                    load_live_replay_corpus(path)
            finally:
                outside.unlink(missing_ok=True)
                outside.with_suffix(".json").unlink(missing_ok=True)
                outside.with_suffix(".wav").unlink(missing_ok=True)

    def test_generated_manifest_and_wav_remain_bound_after_corpus_load(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame = root / "frame.png"
            Image.new("RGB", (20, 20), "black").save(frame)
            text = "The old forest remembers every footstep."
            audio = root / "generated.wav"
            with wave.open(str(audio), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(24_000)
                output.writeframes(b"\0\0\1\0\0\0")
            manifest = root / "generated.json"
            write_generated_audio_manifest(
                manifest,
                {"fixture": "bound"},
                [
                    {
                        "line_id": "fixture:generated:1",
                        "text_sha256": text_sha256(text),
                        "audio": audio.name,
                        "audio_format": "wav-pcm16-mono",
                        "audio_sha256": sha256_file(audio),
                        "sample_rate": 24_000,
                        "sample_count": 3,
                    }
                ],
            )
            corpus_path = root / "corpus.json"
            corpus_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "fixture_kind": "declared-observation",
                        "generated_audio_manifest": {
                            "path": manifest.name,
                            "sha256": sha256_file(manifest),
                        },
                        "dialogue": [
                            {
                                "frames": [
                                    {
                                        "path": frame.name,
                                        "sha256": sha256_file(frame),
                                        "observed_character": "Rhiannon",
                                        "observed_text": text,
                                    }
                                ],
                                "character": "Rhiannon",
                                "text": text,
                                "line_id": "fixture:generated:1",
                                "source_audio_status": "missing",
                                "expected_source": "generated",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            corpus = load_live_replay_corpus(corpus_path)

            original_audio = audio.read_bytes()
            audio.write_bytes(original_audio + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum does not match|changed"):
                LiveReplayRunner(corpus).run()

            audio.write_bytes(original_audio)
            corpus = load_live_replay_corpus(corpus_path)
            manifest_document = json.loads(manifest.read_text(encoding="utf-8"))
            manifest_document["mutated_after_load"] = True
            manifest.write_text(json.dumps(manifest_document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                LiveReplayRunner(corpus).run()


if __name__ == "__main__":
    unittest.main()

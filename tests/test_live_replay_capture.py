import hashlib
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image, ImageDraw

import vntts.live_replay_capture as live_replay_capture
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts.dialog_capture import CapturedDialogFrame, recognize_live_frame
from vntts.dialogue_search import MemoryDialogueStore
from vntts.live_replay import load_live_replay_corpus
from vntts.live_replay_capture import (
    LiveReplayCaptureError,
    LiveReplayCaptureSession,
    capture_replay_session,
)
from vntts.ocr.layout import detect_standalone_ellipsis_frame
from vntts.ocr.regions import (
    DialogRegion,
    OCRRegions,
    save_dialog_region,
    save_story_region,
)
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.profiles import GameProfile
from vntts.settings import AppSettings


class FakeStoryResolver:
    def __init__(self):
        self.calls = []
        self.known = {
            ("Rhiannon", "Hello there."): self._line(
                "story:1", "1", "Rhiannon", "Hello there."
            ),
            ("Hotelier", "A room?"): self._line("story:2", "1", "Hotelier", "A room?"),
            ("Narrator", "He"): self._line("other:1", "2", "Narrator", "He"),
        }
        self.by_chapter = {
            chapter: [line for line in self.known.values() if line.chapter == chapter]
            for chapter in {line.chapter for line in self.known.values()}
        }
        self.dialogue = tuple(self.known.values())
        self.store = MemoryDialogueStore()
        self.speaker_names = {
            "rhiannon": "Rhiannon",
            "hotelier": "Hotelier",
            "narrator": "Narrator",
        }

    @property
    def has_dialogue(self):
        return bool(self.dialogue)

    def chapter_rows(self, chapter):
        return self.by_chapter.get(chapter, ())

    @staticmethod
    def _line(line_id, chapter, speaker, text):
        return SimpleNamespace(
            speaker=speaker,
            text=text,
            line_id=line_id,
            chapter=chapter,
            source_audio_status="available",
            source_audio_id=f"event:{line_id[-1]}",
            source_audio_duration_seconds=1.25,
        )

    def resolve_exact_with_result(self, character, text):
        self.calls.append((character, text))
        line = self.known.get((character, text))
        if line is None:
            return None, "no-match"
        return line, "exact"

    def resolve_exact_among(self, character, text, line_ids):
        line, result = self.resolve_exact_with_result(character, text)
        if line is None or line.line_id not in set(line_ids):
            return None, "expected-no-match"
        return line, result


def frame(color):
    return CapturedDialogFrame(Image.new("RGB", (20, 10), color), 0.0)


class LiveReplayCaptureTest(unittest.TestCase):
    def test_cli_caption_discovery_passes_current_covered_dialogue_region(self):
        caption = ScreenTextDetection(
            (TextLine(DialogRegion(0.1, 0.3, 0.8, 0.1), "A caption.", 95),)
        )
        selected = self.capture_cli_scene(caption, detect_anecdotes=False)
        self.assertEqual(selected.layout_kind, "caption")
        self.assertEqual(selected.recognized_result.text, "A caption.")
        self.assertFalse(selected.navigation_allowed)

    def test_cli_keeps_a_page_spanning_the_lower_dialogue_without_a_catalog(self):
        page = ScreenTextDetection(
            (
                TextLine(DialogRegion(0.15, 0.55, 0.25, 0.05), "Ada", 95),
                TextLine(DialogRegion(0.15, 0.63, 0.6, 0.05), "The last train", 91),
                TextLine(DialogRegion(0.15, 0.72, 0.4, 0.05), "has left.", 93),
            ),
            anecdote="dialogue",
        )
        selected = self.capture_cli_scene(page, detect_anecdotes=True)
        self.assertEqual(selected.layout_kind, "anecdote")
        self.assertEqual(selected.recognized_result.character, "Ada")
        self.assertEqual(selected.recognized_result.text, "The last train has left.")
        self.assertEqual(selected.recognized_result.confidence, 91)

    def capture_cli_scene(self, detection, *, detect_anecdotes):
        image = Image.new("RGB", (200, 100), "white")
        covered = DialogRegion(0, 0.7, 1, 0.3)
        allowed = DialogRegion(0, 0.1, 1, 0.9)
        next_allowed = DialogRegion(0, 0.4, 1, 0.6)
        captured = CapturedDialogFrame(
            covered.crop(image), 0, canonical_image=image, capture_region=covered
        )
        worker, target = Mock(), Mock()
        worker.detect.side_effect = [detection, ScreenTextDetection((), True)]
        selected = None
        with TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            region_file = output.with_name("dialog-region.json")
            save_dialog_region(covered, region_file)
            save_story_region(
                allowed, region_file, capture_mode="screen", game_window_title=None
            )
            result = SimpleNamespace(
                dialogue_count=1,
                frame_count=1,
                boundary_review_count=0,
                corpus=output / "corpus.json",
                report=output / "report.json",
            )

            def capture_session(_session, **kwargs):
                nonlocal selected
                selected = kwargs["capture_frame"]()
                save_story_region(
                    next_allowed,
                    region_file,
                    capture_mode="screen",
                    game_window_title=None,
                )
                lower_dialogue = kwargs["capture_frame"]()
                self.assertIs(lower_dialogue, captured)
                self.assertEqual(lower_dialogue.layout_kind, "dialogue")
                return result

            with (
                patch.object(
                    live_replay_capture,
                    "load_app_settings",
                    return_value=AppSettings(
                        discover_text_layouts=True, detect_anecdotes=detect_anecdotes
                    ),
                ),
                patch.object(live_replay_capture.GameProfileStore, "load") as profiles,
                patch.dict(
                    os.environ,
                    {
                        "VNTTS_DIALOG_REGION_FILE": str(region_file),
                        "VNTTS_DIALOG_REGION": "",
                    },
                ),
                patch.object(live_replay_capture.OCRCorrectionStore, "load"),
                patch.object(
                    live_replay_capture, "DisplayCaptureTarget", return_value=target
                ),
                patch.object(
                    live_replay_capture, "capture_live_frame", return_value=captured
                ) as capture,
                patch.object(
                    live_replay_capture,
                    "cached_text_detection_models",
                    return_value=("detector", "recognizer"),
                ),
                patch.object(
                    live_replay_capture, "TextDetectionWorker", return_value=worker
                ),
                patch.object(
                    live_replay_capture,
                    "capture_replay_session",
                    side_effect=capture_session,
                ),
            ):
                profiles.return_value.get.return_value = None
                self.assertEqual(live_replay_capture.main([str(output)]), 0)
            self.assertEqual(
                [c.kwargs["scene_region"] for c in capture.call_args_list],
                [allowed, next_allowed],
            )
            self.assertEqual(
                worker.detect.call_args_list,
                [
                    call(
                        image,
                        allowed_region=scene,
                        covered_region=covered,
                        dialogue_region=covered,
                        detect_anecdotes=detect_anecdotes,
                    )
                    for scene in (allowed, next_allowed)
                ],
            )
            worker.close.assert_called_once()
            target.close.assert_called_once()
            return selected

    def test_cli_preserves_split_regions_and_ignores_ellipsis_outside_dialogue(self):
        region = DialogRegion(0, 0.5, 1, 0.5)
        regions = OCRRegions(
            DialogRegion(0.1, 0.1, 0.2, 0.1),
            DialogRegion(0.4, 0.4, 0.5, 0.4),
        )
        image = Image.new("RGB", (200, 100), "#202020")
        draw = ImageDraw.Draw(image)
        for left in (8, 14, 20):
            draw.rectangle((left, 60, left + 1, 61), fill="white")
        captured = CapturedDialogFrame(image, 0.0, regions)
        self.assertTrue(detect_standalone_ellipsis_frame(image))
        settings = AppSettings()
        profile = GameProfile.from_settings(
            "Test game",
            settings,
            region=region,
            ocr_regions=regions,
        )
        settings = profile.apply(settings)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            result = SimpleNamespace(
                dialogue_count=1,
                frame_count=1,
                boundary_review_count=0,
                corpus=output / "corpus.json",
                report=output / "capture-report.json",
            )

            def capture_session(_session, **kwargs):
                frame = kwargs["capture_frame"]()
                self.assertEqual(
                    kwargs["recognize_frame"](frame), ("Rhiannon", "Hello there.")
                )
                body_image = Image.new("RGB", image.size, "#202020")
                body_draw = ImageDraw.Draw(body_image)
                for left in (82, 92, 102):
                    body_draw.rectangle((left, 44, left + 3, 47), fill="white")
                recognize.return_value = OCRResult("Rhiannon", "", 0, "split", 1)
                self.assertEqual(
                    kwargs["recognize_frame"](
                        CapturedDialogFrame(body_image, 0.0, regions)
                    ),
                    ("Rhiannon", "..."),
                )
                return result

            with (
                patch.object(
                    live_replay_capture, "load_app_settings", return_value=settings
                ),
                patch.object(live_replay_capture.GameProfileStore, "load") as profiles,
                patch.dict(os.environ, {"VNTTS_DIALOG_REGION": ""}),
                patch.object(live_replay_capture.OCRCorrectionStore, "load"),
                patch.object(
                    live_replay_capture, "capture_live_frame", return_value=captured
                ) as capture,
                patch.object(
                    live_replay_capture,
                    "recognize_screenshot_result",
                    return_value=OCRResult("Rhiannon", "Hello there.", 95, "split", 1),
                ) as recognize,
                patch.object(
                    live_replay_capture,
                    "capture_replay_session",
                    side_effect=capture_session,
                ),
            ):
                profiles.return_value.get.return_value = profile
                self.assertEqual(live_replay_capture.main([str(output)]), 0)
                self.assertEqual(capture.call_args.kwargs["region"], region)
                self.assertEqual(capture.call_args.kwargs["ocr_regions"], regions)
                self.assertEqual(recognize.call_args.kwargs["ocr_regions"], regions)
                self.assertTrue(recognize.call_args.kwargs["layout_resolved"])

    def test_capture_story_loader_uses_one_snapshot_and_keeps_optional_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story.jsonl"
            story.write_bytes(b"original story")
            evidence = story.with_name("source-audio-semantic-evidence.json")
            evidence.write_bytes(b"optional evidence")
            original = story.read_bytes()

            def load_during_replacement(snapshot, **_kwargs):
                story.write_bytes(b"unbound replacement")
                try:
                    self.assertEqual(snapshot.read_bytes(), original)
                    self.assertEqual(
                        snapshot.with_name(evidence.name).read_bytes(),
                        b"optional evidence",
                    )
                    return FakeStoryResolver()
                finally:
                    story.write_bytes(original)

            output = root / "capture"
            result = SimpleNamespace(
                dialogue_count=1,
                frame_count=1,
                boundary_review_count=0,
                corpus=output / "corpus.json",
                report=output / "capture-report.json",
            )
            with (
                patch(
                    "vntts.live_replay_capture.DialogueMatcher.load_optional",
                    side_effect=load_during_replacement,
                ),
                patch(
                    "vntts.live_replay_capture.load_app_settings",
                    return_value=AppSettings(),
                ),
                patch("vntts.live_replay_capture.GameProfileStore.load") as profiles,
                patch("vntts.live_replay_capture.OCRCorrectionStore.load"),
                patch(
                    "vntts.live_replay_capture.capture_replay_session",
                    return_value=result,
                ) as capture,
            ):
                profiles.return_value.get.return_value = None
                self.assertEqual(
                    live_replay_capture.main(
                        [str(output), "--story-index", str(story)]
                    ),
                    0,
                )
            session = capture.call_args.args[0]
            self.assertTrue(session.story_resolver.dialogue)
            self.assertEqual(
                session.story_index_sha256, hashlib.sha256(original).hexdigest()
            )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_capture_story_acquisitions_refuse_fifo_before_session_and_recover(self):
        for phase in ("initial capture", "final hash"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                story = root / "story.jsonl"
                payload = b"captured original story"
                story.write_bytes(payload)
                story.chmod(0o444)
                mode = story.stat().st_mode
                output = root / "capture"
                alias = (
                    "read_regular_bytes"
                    if phase == "initial capture"
                    else "sha256_file"
                )
                original_acquisition = getattr(live_replay_capture, alias)
                refused = []

                def checksum(candidate):
                    self.assertEqual(Path(candidate), story)
                    gate: RegularFileGate = {"path": story, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original_acquisition(candidate)
                    refused.append(caught.exception)
                    raise caught.exception

                def capture(session, **_kwargs):
                    session.observe(frame("red"), "Rhiannon", "Hello there.")
                    return session.finish()

                with (
                    patch.object(
                        live_replay_capture,
                        "load_app_settings",
                        return_value=AppSettings(),
                    ),
                    patch.object(
                        live_replay_capture.GameProfileStore, "load"
                    ) as profiles,
                    patch.object(live_replay_capture.OCRCorrectionStore, "load"),
                    patch.object(
                        live_replay_capture.DialogueMatcher,
                        "load_optional",
                        return_value=FakeStoryResolver(),
                    ) as load_story,
                    patch.object(
                        live_replay_capture,
                        "capture_replay_session",
                        side_effect=capture,
                    ) as run_capture,
                    patch.object(
                        live_replay_capture, "cli_error", return_value=1
                    ) as cli_failure,
                ):
                    profiles.return_value.get.return_value = None
                    with patch.object(live_replay_capture, alias, checksum):
                        self.assertEqual(
                            live_replay_capture.main(
                                [str(output), "--story-index", str(story)]
                            ),
                            1,
                        )
                    self.assertEqual(len(refused), 1)
                    cli_failure.assert_called_once_with(refused[0])
                    run_capture.assert_not_called()
                    self.assertEqual(
                        load_story.call_count, 0 if phase == "initial capture" else 1
                    )
                    self.assertFalse(output.exists())
                    self.assertEqual(story.read_bytes(), payload)
                    self.assertEqual(story.stat().st_mode, mode)
                    self.assertEqual(list(root.iterdir()), [story])
                    self.assertEqual(
                        live_replay_capture.main(
                            [str(output), "--story-index", str(story)]
                        ),
                        0,
                    )
                    run_capture.assert_called_once()
                document = json.loads((output / "corpus.json").read_text())
                self.assertEqual(
                    document["capture"]["story_index_sha256"],
                    hashlib.sha256(payload).hexdigest(),
                )
                self.assertEqual(
                    len(load_live_replay_corpus(output / "corpus.json").dialogue), 1
                )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_capture_finish_hashes_refuse_fifo_preserve_frames_and_recover(self):
        for role in ("story", "dialogue-frame", "observation-frame"):
            with self.subTest(role=role), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                story = root / "story.jsonl"
                payload = b"bound story"
                story.write_bytes(payload)
                session = LiveReplayCaptureSession(
                    root / "capture",
                    story_resolver=FakeStoryResolver(),
                    story_index_path=story,
                    story_index_sha256=hashlib.sha256(payload).hexdigest(),
                )
                session.observe(frame("red"), "Rhiannon", "Hello there.")
                if role == "observation-frame":
                    session.note_uncertain_observation(frame("blue"))
                selected = (
                    story
                    if role == "story"
                    else sorted(session.frames_directory.iterdir())[-1]
                )
                selected.chmod(0o444)
                mode = selected.stat().st_mode
                before = {
                    path: path.read_bytes()
                    for path in root.rglob("*")
                    if path.is_file()
                }
                original_hash = live_replay_capture.sha256_file
                refused = []

                def checksum(candidate):
                    if Path(candidate) != selected:
                        return original_hash(candidate)
                    gate: RegularFileGate = {"path": selected, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original_hash(candidate)
                    refused.append(caught.exception)
                    raise caught.exception

                with (
                    patch.object(live_replay_capture, "sha256_file", checksum),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    session.finish()
                self.assertEqual(len(refused), 1)
                self.assertIs(caught.exception, refused[0])
                self.assertFalse(session.finished)
                self.assertEqual(
                    {
                        path: path.read_bytes()
                        for path in root.rglob("*")
                        if path.is_file()
                    },
                    before,
                )
                self.assertEqual(selected.stat().st_mode, mode)
                self.assertEqual(
                    list(session.directory.iterdir()), [session.frames_directory]
                )
                result = session.finish()
                self.assertTrue(session.finished)
                self.assertEqual(
                    result.frame_count, 2 if role == "observation-frame" else 1
                )
                self.assertEqual(
                    len(load_live_replay_corpus(result.corpus).dialogue), 1
                )
                ledger_payload = result.observation_ledger.read_bytes()
                document = json.loads(result.corpus.read_text())
                self.assertEqual(
                    document["capture"]["observation_ledger"]["sha256"],
                    hashlib.sha256(ledger_payload).hexdigest(),
                )
                for path, content in before.items():
                    self.assertEqual(path.read_bytes(), content)

    def test_invalid_capture_limits_fail_before_capturing(self):
        invalid = (
            *(
                dict(interval_seconds=value)
                for value in (float("nan"), float("inf"), -1, 10**400)
            ),
            *(
                dict(duration_seconds=value)
                for value in (float("nan"), float("inf"), 0, -1, 10**400)
            ),
            *(dict(maximum_frames=value) for value in (True, 1.5, 0)),
        )
        for options in invalid:
            with self.subTest(options=options), TemporaryDirectory() as directory:
                session = LiveReplayCaptureSession(Path(directory) / "capture")
                capture = Mock(side_effect=AssertionError("must not capture"))
                clock = Mock(side_effect=AssertionError("must not start clock"))
                with self.assertRaises(LiveReplayCaptureError):
                    capture_replay_session(
                        session,
                        capture_frame=capture,
                        recognize_frame=lambda _frame: ("Ada", "Line."),
                        clock=clock,
                        **(dict(interval_seconds=0) | options),
                    )
                capture.assert_not_called()
                clock.assert_not_called()
                self.assertEqual(session.frame_count, 0)
                self.assertFalse((session.directory / "corpus.json").exists())

    def test_capture_limits_keep_bool_zero_and_large_comparison_duration(self):
        for interval, duration in (
            (False, True),
            (True, 10**300),
            (np.float32(0.25), np.int64(2)),
            (Decimal("0.25"), Decimal("2")),
        ):
            with self.subTest(interval=interval), TemporaryDirectory() as directory:
                session = LiveReplayCaptureSession(Path(directory) / "capture")
                frames = iter((frame("red"), frame("blue")))
                sleeps = []
                result = capture_replay_session(
                    session,
                    capture_frame=lambda: next(frames),
                    recognize_frame=lambda _frame: ("Narrator", "A line."),
                    fingerprint_frame=lambda value: value.image.getpixel((0, 0)),
                    interval_seconds=interval,
                    duration_seconds=duration,
                    maximum_frames=2,
                    clock=lambda: 0,
                    sleep=sleeps.append,
                )
                self.assertEqual(sleeps, [float(interval)])
                self.assertEqual(result.frame_count, 2)
                self.assertEqual(result.dialogue_count, 1)

    def test_capture_normalizes_each_numeric_scalar_once(self):
        class Once(float):
            calls = 0

            def __float__(self):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError("numeric scalar converted twice")
                return super().__float__()

        with TemporaryDirectory() as directory:
            interval, duration = Once(0.25), Once(2)
            session = LiveReplayCaptureSession(Path(directory) / "capture")
            frames = iter((frame("red"), frame("blue")))
            sleeps = []
            result = capture_replay_session(
                session,
                capture_frame=lambda: next(frames),
                recognize_frame=lambda _frame: ("Narrator", "A line."),
                fingerprint_frame=lambda value: value.image.getpixel((0, 0)),
                interval_seconds=interval,
                duration_seconds=duration,
                maximum_frames=2,
                clock=lambda: 0,
                sleep=sleeps.append,
            )
            self.assertEqual((interval.calls, duration.calls), (1, 1))
            self.assertEqual(sleeps, [0.25])
            self.assertEqual(result.frame_count, 2)

    def test_canonical_ellipsis_precedes_punctuation_and_noise_keeps_groups(self):
        with TemporaryDirectory() as directory:
            resolver = FakeStoryResolver()
            ellipsis = resolver._line("story:3", "1", "Narrator", "...")
            resolver.known[("Narrator", "...")] = ellipsis
            resolver.by_chapter["1"].append(ellipsis)
            session = LiveReplayCaptureSession(
                Path(directory) / "capture", story_resolver=resolver
            )
            for color, character, text in (
                ("red", "Rhiannon", "Hello there."),
                ("green", "Narrator", "..."),
                ("blue", "Narrator", "Unresolved noise"),
                ("yellow", "Narrator", ". . ."),
                ("purple", "Narrator", ".  .  ."),
            ):
                session.observe(frame(color), character, text)
            result = session.finish()
            corpus = json.loads(result.corpus.read_bytes())
            ledger = json.loads(result.observation_ledger.read_bytes())
            report = json.loads(result.report.read_bytes())
            self.assertEqual(
                [entry["status"] for entry in ledger["observations"]],
                [
                    "canonical",
                    "canonical",
                    "unresolved",
                    "punctuation-only",
                    "punctuation-only",
                ],
            )
            self.assertEqual(
                [item["line_id"] for item in corpus["dialogue"]],
                ["story:1", "story:3", "capture:3"],
            )
            self.assertEqual(
                [len(item["frames"]) for item in corpus["dialogue"]], [1, 1, 2]
            )
            self.assertEqual(report["unresolved_observation_count"], 1)
            self.assertEqual(result.boundary_review_count, 0)
            self.assertEqual(session.recognized_observation_count, 5)
            self.assertEqual(len(load_live_replay_corpus(result.corpus).dialogue), 3)

    def test_capture_groups_prefixes_and_publishes_loadable_exact_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            resolver = FakeStoryResolver()
            session = LiveReplayCaptureSession(root, story_resolver=resolver)

            session.observe(frame("red"), "Rhiannon", "Hello")
            session.observe(frame("green"), "Rhiannon", "Hello there.")
            session.observe(frame("yellow"), "Narrator", "???")
            session.observe(frame("purple"), "Narrator", "...")
            session.observe(frame("blue"), "Hotelier", "A room?")
            result = session.finish()

            document = json.loads(result.corpus.read_text(encoding="utf-8"))
            report = json.loads(result.report.read_text(encoding="utf-8"))
            loaded = load_live_replay_corpus(result.corpus)

            self.assertEqual(result.dialogue_count, 4)
            self.assertEqual(result.frame_count, 5)
            self.assertEqual(result.boundary_review_count, 0)
            self.assertEqual(document["fixture_kind"], "saved-frame-ocr-replay-capture")
            self.assertEqual(document["dialogue"][0]["line_id"], "story:1")
            self.assertIsNone(document["dialogue"][0]["expected_source"])
            self.assertEqual(document["dialogue"][1]["line_id"], "capture:2")
            self.assertEqual(document["dialogue"][1]["text"], "???")
            self.assertEqual(document["dialogue"][2]["text"], "...")
            self.assertEqual(document["dialogue"][3]["line_id"], "story:2")
            self.assertFalse(report["boundary_review_required"])
            self.assertEqual(report["unresolved_observation_count"], 1)
            ledger = json.loads(result.observation_ledger.read_text(encoding="utf-8"))
            self.assertEqual(ledger["observation_count"], 5)
            self.assertEqual(
                [entry["status"] for entry in ledger["observations"]],
                [
                    "unresolved",
                    "canonical",
                    "punctuation-only",
                    "punctuation-only",
                    "canonical",
                ],
            )
            self.assertEqual(loaded.dialogue[0].character, "Rhiannon")
            self.assertEqual(loaded.dialogue[0].text, "Hello there.")
            self.assertEqual(loaded.dialogue[0].frame_recognition_sources, ("ocr",))
            for dialogue in document["dialogue"]:
                for specification in dialogue["frames"]:
                    payload = root.joinpath(
                        *Path(specification["path"]).parts
                    ).read_bytes()
                    self.assertEqual(
                        hashlib.sha256(payload).hexdigest(), specification["sha256"]
                    )

    def test_capture_round_trips_effective_ocr_regions(self):
        image = Image.new("RGB", (96, 64), "black")
        ImageDraw.Draw(image).line((0, 25, 95, 25), fill="white")
        regions = OCRRegions(
            DialogRegion(0, 0.125, 0.25, 0.125),
            DialogRegion(0, 0.5, 1, 0.5),
            _resolved=True,
        )
        captured = CapturedDialogFrame(image, 0, regions)
        self.assertNotEqual(CapturedDialogFrame(image, 0).ocr_regions, regions)
        with TemporaryDirectory() as directory:
            session = LiveReplayCaptureSession(Path(directory) / "capture")
            session.observe(captured, "Ada", "Hello.")
            result = session.finish()
            loaded = load_live_replay_corpus(result.corpus).dialogue[0].frames[0]

        self.assertEqual(loaded.image.size, captured.image.size)
        self.assertEqual(loaded.image.tobytes(), captured.image.tobytes())
        self.assertEqual(loaded.ocr_regions, regions)
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result",
            return_value=OCRResult("Ada", "Hello.", 100, "balanced", 1),
        ) as recognize:
            self.assertEqual(recognize_live_frame(loaded), ("Ada", "Hello."))
        self.assertEqual(recognize.call_args.kwargs["ocr_regions"], regions)

    def test_symbols_group_by_speaker_and_normalized_identity(self):
        for resolver in (None, FakeStoryResolver()):
            with (
                self.subTest(bound=resolver is not None),
                TemporaryDirectory() as directory,
            ):
                session = LiveReplayCaptureSession(
                    Path(directory) / "capture", story_resolver=resolver
                )
                for color, character, text in (
                    ("red", "Ada", "?"),
                    ("green", "Ada", "？"),
                    ("yellow", "Ada", " ? "),
                    ("blue", "Ada", "??"),
                    ("purple", "Ada", "!"),
                    ("orange", "Bea", "!"),
                    ("white", "Bea", "★ ♥"),
                ):
                    session.observe(frame(color), character, text)
                result = session.finish()
                corpus = json.loads(result.corpus.read_bytes())
                self.assertEqual(
                    [(item["character"], item["text"]) for item in corpus["dialogue"]],
                    [
                        ("Ada", "?"),
                        ("Ada", "??"),
                        ("Ada", "!"),
                        ("Bea", "!"),
                        ("Bea", "★ ♥"),
                    ],
                )
                self.assertEqual(
                    [len(item["frames"]) for item in corpus["dialogue"]],
                    [3, 1, 1, 1, 1],
                )

    def test_capture_locks_exact_resolution_to_first_canonical_chapter(self):
        with TemporaryDirectory() as directory:
            session = LiveReplayCaptureSession(
                Path(directory) / "capture", story_resolver=FakeStoryResolver()
            )
            session.observe(frame("green"), "Rhiannon", "Hello there.")
            session.observe(frame("red"), "Narrator", "He")
            result = session.finish()
            ledger = json.loads(result.observation_ledger.read_text(encoding="utf-8"))

            self.assertEqual(result.dialogue_count, 1)
            self.assertEqual(
                [entry["status"] for entry in ledger["observations"]],
                ["canonical", "unresolved"],
            )

    def test_visual_ellipsis_detector_rejects_other_glyph_counts(self):
        image = Image.new("RGB", (100, 60), "black")
        draw = ImageDraw.Draw(image)
        for left in (2, 8, 14):
            draw.rectangle((left, 34, left + 1, 35), fill="white")

        self.assertTrue(detect_standalone_ellipsis_frame(image))
        self.assertFalse(detect_standalone_ellipsis_frame(frame("black").image))
        draw.rectangle((20, 34, 21, 35), fill="white")
        self.assertFalse(detect_standalone_ellipsis_frame(image))

    def test_visual_ellipsis_connects_diagonal_pixels_and_keeps_color_thresholds(self):
        for color, expected in (((150, 150, 195), True), ((150, 150, 196), False)):
            with self.subTest(color=color):
                image = Image.new("RGB", (100, 60))
                for left in (2, 8, 14):
                    image.putpixel((left, 34), color)
                    image.putpixel((left + 1, 35), color)
                self.assertEqual(detect_standalone_ellipsis_frame(image), expected)

    def test_visual_ellipsis_preserves_checksum_bound_nameplate_speaker(self):
        image = Image.new("RGB", (100, 60), "black")
        draw = ImageDraw.Draw(image)
        for left in (2, 8, 14):
            draw.rectangle((left, 34, left + 1, 35), fill="white")
        frame_value = CapturedDialogFrame(image, 0.0)
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result",
            return_value=OCRResult(
                "Narrator",
                "Rhiannon nameplate noise",
                90.0,
                "balanced",
                1,
            ),
        ):
            character, text = recognize_live_frame(
                frame_value,
                minimum_confidence=60,
                ellipsis_speaker_resolver=FakeStoryResolver(),
            )

        self.assertEqual((character, text), ("Rhiannon", "..."))

    def test_capture_loop_counts_duplicates_and_uncertain_observations(self):
        with TemporaryDirectory() as directory:
            session = LiveReplayCaptureSession(Path(directory) / "capture")
            frames = [
                frame("red"),
                frame("red"),
                frame("green"),
                frame("black"),
                frame("blue"),
            ]
            observations = iter(
                [
                    ("Rhiannon", "First line."),
                    None,
                    ("Narrator", ""),
                    ("Hotelier", "Second line."),
                ]
            )

            result = capture_replay_session(
                session,
                capture_frame=lambda: frames.pop(0),
                recognize_frame=lambda _frame: next(observations),
                fingerprint_frame=lambda value: value.image.getpixel((0, 0)),
                interval_seconds=0,
                maximum_frames=2,
                sleep=lambda _seconds: None,
            )
            report = json.loads(result.report.read_text(encoding="utf-8"))

            self.assertEqual(result.frame_count, 4)
            self.assertEqual(result.dialogue_count, 2)
            self.assertEqual(report["duplicate_fingerprints_skipped"], 1)
            self.assertEqual(report["uncertain_observations_skipped"], 2)
            ledger = json.loads(result.observation_ledger.read_text(encoding="utf-8"))
            self.assertEqual(ledger["observation_count"], 4)

    def test_capture_rejects_existing_output_and_changed_frame(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            root.mkdir()
            with self.assertRaisesRegex(LiveReplayCaptureError, "already exists"):
                LiveReplayCaptureSession(root)

        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            session.observe(frame("red"), "Narrator", "A line.")
            captured = next((root / "frames").iterdir())
            captured.write_bytes(b"changed")
            with self.assertRaisesRegex(LiveReplayCaptureError, "frame changed"):
                session.finish()

        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            session.observe(frame("red"), "Narrator", "A line.")
            (root / "corpus.json").write_text("occupied", encoding="utf-8")
            with self.assertRaisesRegex(LiveReplayCaptureError, "already exists"):
                session.finish()

    def test_capture_validates_dialogue_and_observation_frames_before_publication(self):
        for observation_only in (False, True):
            for failure in ("changed", "missing", "symlink"):
                with self.subTest(observation=observation_only, failure=failure):
                    with TemporaryDirectory() as directory:
                        root = Path(directory) / "capture"
                        session = LiveReplayCaptureSession(root)
                        session.observe(frame("red"), "Narrator", "A line.")
                        if observation_only:
                            session.note_uncertain_observation(frame("blue"))
                        captured = sorted((root / "frames").iterdir())[-1]
                        if failure == "changed":
                            captured.write_bytes(b"changed")
                        else:
                            captured.unlink()
                            if failure == "symlink":
                                outside = Path(directory) / "outside.png"
                                outside.write_bytes(b"outside")
                                symlink_or_skip(captured, outside)
                        label = "observation" if observation_only else "replay"
                        reason = "changed" if failure == "changed" else "is unavailable"
                        with self.assertRaisesRegex(
                            LiveReplayCaptureError, f"Captured {label} frame {reason}"
                        ):
                            session.finish()
                        self.assertFalse((root / "corpus.json").exists())
                        self.assertFalse((root / "capture-report.json").exists())
                        self.assertFalse((root / "observation-ledger.json").exists())

    def test_capture_retries_after_frames_directory_creation_failure(self):
        with TemporaryDirectory() as directory:
            requested = Path(directory) / "capture"
            root = requested.parent.resolve() / requested.name
            original_mkdir = Path.mkdir

            def fail_frames_directory(path, *arguments, **keywords):
                if path == root / "frames":
                    raise OSError("injected frames directory failure")
                return original_mkdir(path, *arguments, **keywords)

            with patch.object(Path, "mkdir", fail_frames_directory):
                with self.assertRaisesRegex(
                    LiveReplayCaptureError, "frames directory failure"
                ):
                    LiveReplayCaptureSession(requested)

            self.assertFalse(root.exists())
            LiveReplayCaptureSession(requested)

    def test_capture_retries_after_partial_frame_write(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            original_named_temporary_file = tempfile.NamedTemporaryFile

            class PartialWriter:
                def __init__(self, stream):
                    self.stream = stream
                    self.name = stream.name

                def __enter__(self):
                    self.stream.__enter__()
                    return self

                def __exit__(self, *arguments):
                    return self.stream.__exit__(*arguments)

                def write(self, payload):
                    self.stream.write(payload[:1])
                    raise OSError("injected partial write")

                def __getattr__(self, name):
                    return getattr(self.stream, name)

            with patch(
                "vntts.live_replay_capture.tempfile.NamedTemporaryFile",
                side_effect=lambda **kwargs: PartialWriter(
                    original_named_temporary_file(**kwargs)
                ),
            ):
                with self.assertRaisesRegex(LiveReplayCaptureError, "partial write"):
                    session.note_uncertain_observation(frame("red"))

            self.assertEqual(session.frame_count, 0)
            self.assertEqual(session.uncertain_observations, 0)
            self.assertEqual(list((root / "frames").iterdir()), [])
            session.note_uncertain_observation(frame("red"))
            self.assertEqual(session.frame_count, 1)
            self.assertEqual(session.uncertain_observations, 1)
            self.assertEqual(
                [path.name for path in (root / "frames").iterdir()],
                ["frame-000001.png"],
            )

    def test_temporary_stream_close_keeps_original_publication_failure(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output.json"
            primary = OSError("publication fsync failed")
            streams = []

            def stream_factory(*args, **kwargs):
                stream = NamedTemporaryFile(*args, **kwargs)
                streams.append(stream)
                original_close = stream.close

                def close_then_fail():
                    original_close()
                    raise OSError("publication close failed")

                stream.close = close_then_fail
                return stream

            with (
                patch(
                    "vntts.live_replay_capture.tempfile.NamedTemporaryFile",
                    side_effect=stream_factory,
                ),
                patch("vntts.live_replay_capture.os.fsync", side_effect=primary),
                self.assertRaises(LiveReplayCaptureError) as caught,
            ):
                live_replay_capture._write_payload_no_replace(output, b"{}")
            self.assertIs(caught.exception.__cause__, primary)
            self.assertEqual(
                primary.__notes__,
                [
                    "Publication temporary stream cleanup failed: publication close failed"
                ],
            )
            self.assertTrue(all(stream.file.closed for stream in streams))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_capture_keeps_frame_when_temp_cleanup_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            with patch(
                "vntts.live_replay_capture.Path.unlink",
                side_effect=OSError("injected cleanup failure"),
            ):
                session.observe(frame("red"), "Narrator", "A line.")

            self.assertEqual(session.frame_count, 1)
            self.assertTrue((root / "frames" / "frame-000001.png").is_file())

    def test_capture_retries_after_partial_result_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            session.observe(frame("red"), "Narrator", "A line.")
            original_write = live_replay_capture._write_payload_no_replace
            calls = 0

            def fail_after_ledger(path, payload):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise LiveReplayCaptureError("injected result write failure")
                return original_write(path, payload)

            with patch(
                "vntts.live_replay_capture._write_payload_no_replace",
                side_effect=fail_after_ledger,
            ):
                with self.assertRaisesRegex(
                    LiveReplayCaptureError, "injected result write failure"
                ):
                    session.finish()

            self.assertFalse(session.finished)
            for name in (
                "observation-ledger.json",
                "capture-report.json",
                "corpus.json",
            ):
                self.assertFalse((root / name).exists())
            result = session.finish()
            self.assertTrue(result.observation_ledger.is_file())
            self.assertTrue(result.report.is_file())
            self.assertTrue(result.corpus.is_file())

    def test_capture_retries_after_interrupted_result_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            session.observe(frame("red"), "Narrator", "A line.")
            original_unlink = Path.unlink
            interrupted = False

            def interrupt_report_temp_cleanup(path, *arguments, **keywords):
                nonlocal interrupted
                if not interrupted and path.name.startswith(".capture-report.json."):
                    interrupted = True
                    raise KeyboardInterrupt("injected result interruption")
                return original_unlink(path, *arguments, **keywords)

            with patch.object(Path, "unlink", interrupt_report_temp_cleanup):
                with self.assertRaisesRegex(KeyboardInterrupt, "result interruption"):
                    session.finish()

            self.assertFalse(session.finished)
            for name in (
                "observation-ledger.json",
                "capture-report.json",
                "corpus.json",
            ):
                self.assertFalse((root / name).exists())
            result = session.finish()
            self.assertTrue(result.observation_ledger.is_file())
            self.assertTrue(result.report.is_file())
            self.assertTrue(result.corpus.is_file())

    def test_capture_rollback_keeps_replaced_result(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            session.observe(frame("red"), "Narrator", "A line.")
            replacement = root / "replacement.json"
            replacement.write_bytes(b"other writer")
            original_link = live_replay_capture.os.link

            def replace_then_interrupt(source, destination):
                original_link(source, destination)
                if Path(destination).name == "capture-report.json":
                    replacement.replace(destination)
                    raise KeyboardInterrupt("injected replacement interruption")

            with patch(
                "vntts.live_replay_capture.os.link",
                side_effect=replace_then_interrupt,
            ):
                with self.assertRaisesRegex(
                    KeyboardInterrupt, "replacement interruption"
                ):
                    session.finish()

            self.assertEqual(
                (root / "capture-report.json").read_bytes(), b"other writer"
            )

    def test_capture_rejects_a_story_index_symlink(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story.jsonl"
            story.write_text("{}", encoding="utf-8")
            alias = root / "story-alias.jsonl"
            symlink_or_skip(alias, story)
            with self.assertRaisesRegex(LiveReplayCaptureError, "cannot be a symlink"):
                LiveReplayCaptureSession(
                    root / "capture",
                    story_index_path=alias,
                    story_index_sha256=hashlib.sha256(story.read_bytes()).hexdigest(),
                )

    def test_capture_requires_accepted_dialogue(self):
        with TemporaryDirectory() as directory:
            session = LiveReplayCaptureSession(Path(directory) / "capture")
            session.observe(frame("black"), "Narrator", "")
            with self.assertRaisesRegex(LiveReplayCaptureError, "no accepted"):
                session.finish()

    def test_capture_rejects_mutation_after_finish(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            session = LiveReplayCaptureSession(root)
            session.observe(frame("red"), "Narrator", "A line.")
            result = session.finish()
            frames = sorted((root / "frames").iterdir())

            with self.assertRaisesRegex(LiveReplayCaptureError, "already finished"):
                session.note_uncertain_observation(frame("blue"))

            self.assertEqual(sorted((root / "frames").iterdir()), frames)
            self.assertEqual(
                json.loads(result.observation_ledger.read_text(encoding="utf-8"))[
                    "observation_count"
                ],
                1,
            )


if __name__ == "__main__":
    unittest.main()

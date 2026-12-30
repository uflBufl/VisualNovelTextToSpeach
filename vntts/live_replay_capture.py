"""Capture checksum-bound real OCR frames for deterministic live replay."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NotRequired, Protocol, TypedDict, runtime_checkable

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from vntts.capture.screenshot import get_screenshot_directory
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.cleanup import cleanup_on_exit
from vntts.cli import cli_error, cli_messages
from vntts.dialog import is_symbol_only_text, symbol_text_key
from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogLayoutSession,
    capture_live_frame,
    dialog_ellipsis_visible,
    ellipsis_speaker_hint,
    fingerprint_dialog_frame,
    frame_ocr_regions,
    recognize_screenshot_result,
)
from vntts.document_identity import sha256_file
from vntts.games.captions import select_caption
from vntts.numeric_values import optional_finite_scalar, optional_milliseconds_seconds
from vntts.ocr.corrections import OCRCorrectionStore
from vntts.ocr.detection import cached_text_detection_models
from vntts.ocr.detection_worker import TextDetectionWorker
from vntts.ocr.layout import detect_standalone_ellipsis_frame
from vntts.path_safety import read_regular_bytes
from vntts.profiles import GameProfileStore, resolve_capture_calibration
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.settings import load_app_settings

LIVE_REPLAY_CAPTURE_VERSION = 1
REPLAY_FRAME_OCR_REGIONS_KEY = "vntts_replay_ocr_regions"
DEFAULT_WINDOW_CAPTURE_MAX_MIB = 512

PathInput = str | os.PathLike[str]


class StoryLine(Protocol):
    @property
    def line_id(self) -> str | None: ...

    @property
    def chapter(self) -> str: ...

    @property
    def speaker(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def source_audio_status(self) -> str: ...

    @property
    def source_audio_id(self) -> str | None: ...

    @property
    def source_audio_duration_seconds(self) -> float | None: ...


class StoryResolver(Protocol):
    @property
    def dialogue(self) -> Sequence[StoryLine]: ...

    @property
    def has_dialogue(self) -> bool: ...

    def chapter_rows(self, chapter: str) -> Sequence[StoryLine]: ...

    def resolve_exact_with_result(
        self, character: str, text: str
    ) -> tuple[StoryLine | None, str]: ...


@runtime_checkable
class ChapterBoundStoryResolver(Protocol):
    def resolve_exact_among(
        self, character: str, text: str, line_ids: Sequence[str]
    ) -> tuple[StoryLine | None, str]: ...


@runtime_checkable
class CapturedImageFrame(Protocol):
    @property
    def image(self) -> Image.Image: ...


class FrameSpecification(TypedDict):
    path: str
    sha256: str
    layout_kind: NotRequired[str]
    observed_character: NotRequired[str]
    observed_text: NotRequired[str]


class DialogueItem(TypedDict):
    observed_character: str
    observed_text: str
    frames: list[FrameSpecification]
    group_identity: NotRequired[str]
    story_line: StoryLine | None
    story_match: str


class FinalizedDialogueItem(DialogueItem):
    boundary_reason: str


class ObservationRecord(TypedDict):
    observation_index: int
    frame: FrameSpecification
    status: str
    observed_character: str | None
    observed_text: str | None
    story_line_id: str | None
    story_match: str


class CorpusRecord(TypedDict):
    frames: list[FrameSpecification]
    character: str
    text: str
    line_id: str | None
    source_audio_status: str
    source_audio_id: NotRequired[str | None]
    source_audio_duration_seconds: NotRequired[float | None]
    source_audio_completeness: NotRequired[str]
    expected_source: str | None
    capture_boundary: str
    story_match: str


@dataclass(frozen=True)
class CapturedReplayResult:
    directory: Path
    corpus: Path
    report: Path
    observation_ledger: Path
    dialogue_count: int
    frame_count: int
    boundary_review_count: int


class LiveReplayCaptureError(RuntimeError):
    """Real replay evidence could not be captured without guessing."""


class LiveReplayCaptureSession:
    """Persist accepted OCR frames and conservative dialogue groupings."""

    def __init__(
        self,
        output_directory: PathInput,
        *,
        name: object = "Captured live replay",
        story_resolver: StoryResolver | None = None,
        story_index_path: PathInput | None = None,
        story_index_sha256: str | None = None,
    ) -> None:
        selected_story: Path | None = None
        if story_index_path is not None:
            selected_story = Path(story_index_path).expanduser()
            if selected_story.is_symlink():
                raise LiveReplayCaptureError("Story index cannot be a symlink")
        selected = Path(output_directory).expanduser()
        if selected.exists() or selected.is_symlink():
            raise LiveReplayCaptureError(
                f"Replay capture output already exists: {selected}"
            )
        parent = selected.parent.resolve()
        self.directory = parent / selected.name
        created_directory = False
        try:
            self.directory.mkdir(mode=0o700)
            created_directory = True
            self.frames_directory = self.directory / "frames"
            self.frames_directory.mkdir(mode=0o700)
        except OSError as error:
            if created_directory:
                try:
                    self.directory.rmdir()
                except OSError:
                    pass
            raise LiveReplayCaptureError(
                f"Unable to create replay capture output: {error}"
            ) from error
        self.name = str(name).strip() or "Captured live replay"
        self.story_resolver = story_resolver
        self.story_index_path = (
            selected_story.resolve() if selected_story is not None else None
        )
        self.story_index_sha256 = story_index_sha256
        self.story_chapter: str | None = None
        self.story_chapter_line_ids: tuple[str, ...] = ()
        self.dialogue: list[FinalizedDialogueItem] = []
        self.active: DialogueItem | None = None
        self.frame_count: int = 0
        self.recognized_observation_count: int = 0
        self.duplicate_fingerprints: int = 0
        self.uncertain_observations: int = 0
        self.unresolved_observations: int = 0
        self.observations: list[ObservationRecord] = []
        self.boundaries: list[dict[str, object]] = []
        self.finished: bool = False

    def note_duplicate_fingerprint(self) -> None:
        self._ensure_open()
        self.duplicate_fingerprints += 1

    def note_uncertain_observation(
        self, frame: Image.Image | CapturedImageFrame | None = None
    ) -> None:
        self._ensure_open()
        if frame is not None:
            frame_spec = self._write_frame(frame)
            self.uncertain_observations += 1
            self._record_observation(
                frame_spec,
                status="uncertain",
                character=None,
                text=None,
                story_line=None,
                story_match="ocr-uncertain",
            )
            return
        self.uncertain_observations += 1

    def observe(
        self,
        frame: Image.Image | CapturedImageFrame,
        character: object,
        text: object,
    ) -> bool:
        """Record one accepted OCR observation and its exact cropped pixels."""
        self._ensure_open()
        character = str(character or "Narrator").strip() or "Narrator"
        text = " ".join(str(text or "").split())
        frame_spec = self._write_frame(frame)
        if not text:
            self.uncertain_observations += 1
            self._record_observation(
                frame_spec,
                status="uncertain",
                character=character,
                text=None,
                story_line=None,
                story_match="observed-empty-dialogue",
            )
            if self.story_resolver is None:
                self._finalize_active("observed-empty-dialogue")
            return False
        self.recognized_observation_count += 1
        if self.story_resolver is not None:
            line, match_result = self._resolve_story_line(character, text)
            if line is not None:
                status = "canonical"
            elif is_symbol_only_text(text):
                status = "punctuation-only"
                match_result = "punctuation-only"
            else:
                status = "unresolved"
                self.unresolved_observations += 1
            self._record_observation(
                frame_spec,
                status=status,
                character=character,
                text=text,
                story_line=line,
                story_match=match_result,
            )
            if status != "unresolved":
                self._observe_resolved_group(
                    character,
                    text,
                    frame_spec,
                    story_line=line,
                    story_match=match_result,
                )
            return True
        self._record_observation(
            frame_spec,
            status="accepted-unbound",
            character=character,
            text=text,
            story_line=None,
            story_match="story-index-unavailable",
        )
        if self.active is None:
            self.active = self._new_dialogue(character, text, frame_spec)
            return True
        same_character = (
            self.active["observed_character"].casefold() == character.casefold()
        )
        previous = self.active["observed_text"]
        prefix_related = (
            symbol_text_key(text) == symbol_text_key(previous)
            if is_symbol_only_text(text) or is_symbol_only_text(previous)
            else text.startswith(previous) or previous.startswith(text)
        )
        if same_character and prefix_related:
            self.active["frames"].append(frame_spec)
            if len(text) > len(previous):
                self.active["observed_text"] = text
            return True
        self._finalize_active("inferred-observation-replacement")
        self.active = self._new_dialogue(character, text, frame_spec)
        return True

    def _resolve_story_line(
        self, character: str, text: str
    ) -> tuple[StoryLine | None, str]:
        assert self.story_resolver is not None
        if self.story_chapter_line_ids and isinstance(
            self.story_resolver, ChapterBoundStoryResolver
        ):
            line, match_result = self.story_resolver.resolve_exact_among(
                character,
                text,
                self.story_chapter_line_ids,
            )
        else:
            line, match_result = self.story_resolver.resolve_exact_with_result(
                character, text
            )
        if line is None:
            return None, match_result
        chapter = getattr(line, "chapter", None)
        if self.story_chapter is not None and chapter != self.story_chapter:
            return None, "outside-capture-chapter"
        if self.story_chapter is None and chapter is not None:
            self.story_chapter = chapter
            rows = self.story_resolver.chapter_rows(chapter)
            self.story_chapter_line_ids = tuple(
                row.line_id for row in rows if row.line_id is not None
            )
        return line, match_result

    def _observe_resolved_group(
        self,
        character: str,
        text: str,
        frame_spec: FrameSpecification,
        *,
        story_line: StoryLine | None,
        story_match: str,
    ) -> None:
        identity = (
            f"line:{story_line.line_id}"
            if story_line is not None
            else f"punctuation:{character.casefold()}:{symbol_text_key(text)}"
        )
        if self.active is not None and self.active.get("group_identity") == identity:
            self.active["frames"].append(frame_spec)
            return
        self._finalize_active("canonical-successor")
        self.active = {
            **self._new_dialogue(character, text, frame_spec),
            "group_identity": identity,
            "story_line": story_line,
            "story_match": story_match,
        }

    def _record_observation(
        self,
        frame_spec: FrameSpecification,
        *,
        status: str,
        character: str | None,
        text: str | None,
        story_line: StoryLine | None,
        story_match: str,
    ) -> None:
        self.observations.append(
            {
                "observation_index": len(self.observations) + 1,
                "frame": frame_spec,
                "status": status,
                "observed_character": character,
                "observed_text": text,
                "story_line_id": (None if story_line is None else story_line.line_id),
                "story_match": story_match,
            }
        )

    def finish(self) -> CapturedReplayResult:
        """Validate captured bytes and publish a replay corpus plus review report."""
        self._ensure_open()
        self._finalize_active("capture-finished")
        if not self.dialogue:
            raise LiveReplayCaptureError("Replay capture contains no accepted dialogue")
        self._validate_bound_inputs()
        records = [
            self._corpus_record(index, value)
            for index, value in enumerate(self.dialogue, 1)
        ]
        ledger_document = {
            "schema": "vntts.live-replay-capture-observations",
            "schema_version": LIVE_REPLAY_CAPTURE_VERSION,
            "story_index_sha256": self.story_index_sha256,
            "observation_count": len(self.observations),
            "observations": self.observations,
        }
        ledger_payload = _json_payload(ledger_document)
        ledger_binding = {
            "path": "observation-ledger.json",
            "sha256": hashlib.sha256(ledger_payload).hexdigest(),
            "observation_count": len(self.observations),
        }
        capture = {
            "schema_version": LIVE_REPLAY_CAPTURE_VERSION,
            "frame_count": self.frame_count,
            "dialogue_count": len(records),
            "boundary_review_required": bool(self.boundaries),
            "boundary_review_count": len(self.boundaries),
            "story_index_sha256": self.story_index_sha256,
            "observation_ledger": ledger_binding,
            "unresolved_observation_count": self.unresolved_observations,
        }
        corpus_document = {
            "schema_version": 1,
            "name": self.name,
            "fixture_kind": "saved-frame-ocr-replay-capture",
            "capture": capture,
            "dialogue": records,
        }
        report_document = {
            "schema": "vntts.live-replay-capture-report",
            **capture,
            "duplicate_fingerprints_skipped": self.duplicate_fingerprints,
            "uncertain_observations_skipped": self.uncertain_observations,
            "boundaries": self.boundaries,
            "dialogue": [
                {
                    "dialogue_index": index,
                    "character": record["character"],
                    "text": record["text"],
                    "line_id": record["line_id"],
                    "story_match": value["story_match"],
                    "frame_count": len(record["frames"]),
                    "boundary_reason": value["boundary_reason"],
                }
                for index, (record, value) in enumerate(
                    zip(records, self.dialogue, strict=True), 1
                )
            ],
        }
        corpus = self.directory / "corpus.json"
        report = self.directory / "capture-report.json"
        observation_ledger = self.directory / "observation-ledger.json"
        if (
            corpus.exists()
            or corpus.is_symlink()
            or report.exists()
            or report.is_symlink()
            or observation_ledger.exists()
            or observation_ledger.is_symlink()
        ):
            raise LiveReplayCaptureError("Replay capture result already exists")
        _write_payloads_no_replace(
            (
                (observation_ledger, ledger_payload),
                (report, _json_payload(report_document)),
                (corpus, _json_payload(corpus_document)),
            )
        )
        self.finished = True
        return CapturedReplayResult(
            self.directory,
            corpus,
            report,
            observation_ledger,
            len(records),
            self.frame_count,
            len(self.boundaries),
        )

    def _new_dialogue(
        self, character: str, text: str, frame_spec: FrameSpecification
    ) -> DialogueItem:
        return {
            "observed_character": character,
            "observed_text": text,
            "frames": [frame_spec],
            "story_line": None,
            "story_match": "story-index-unavailable",
        }

    def _ensure_open(self) -> None:
        if self.finished:
            raise LiveReplayCaptureError("Replay capture is already finished")

    def _finalize_active(self, reason: str) -> None:
        if self.active is None:
            return
        item: FinalizedDialogueItem = {**self.active, "boundary_reason": reason}
        item.pop("group_identity", None)
        self.dialogue.append(item)
        if reason == "inferred-observation-replacement":
            self.boundaries.append(
                {
                    "after_dialogue": len(self.dialogue),
                    "reason": reason,
                    "requires_operator_review": True,
                }
            )
        self.active = None

    def _write_frame(
        self, frame: Image.Image | CapturedImageFrame
    ) -> FrameSpecification:
        image = frame if isinstance(frame, Image.Image) else frame.image
        if not isinstance(image, Image.Image):
            raise LiveReplayCaptureError("Replay capture frame must be a PIL image")
        payload = io.BytesIO()
        png_metadata = PngInfo()
        if isinstance(frame, CapturedDialogFrame) and frame.ocr_regions is not None:
            png_metadata.add_text(
                REPLAY_FRAME_OCR_REGIONS_KEY, json.dumps(frame.ocr_regions.to_json())
            )
        image.convert("RGB").save(payload, format="PNG", pnginfo=png_metadata)
        content = payload.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        relative = PurePosixPath("frames") / f"frame-{self.frame_count + 1:06d}.png"
        path = self.directory.joinpath(*relative.parts)
        try:
            _write_payload_no_replace(path, content)
        except LiveReplayCaptureError as error:
            raise LiveReplayCaptureError(
                f"Unable to save replay frame: {error}"
            ) from error
        self.frame_count += 1
        specification: FrameSpecification = {
            "path": relative.as_posix(),
            "sha256": digest,
        }
        if isinstance(frame, CapturedDialogFrame) and frame.layout_kind != "dialogue":
            specification["layout_kind"] = frame.layout_kind
            if frame.recognized_result is not None:
                specification["observed_character"] = (
                    frame.recognized_result.character or "Narrator"
                )
                specification["observed_text"] = frame.recognized_result.text
        return specification

    def _corpus_record(self, index: int, item: FinalizedDialogueItem) -> CorpusRecord:
        line = item["story_line"]
        if line is None:
            return {
                "frames": item["frames"],
                "character": item["observed_character"],
                "text": item["observed_text"],
                "line_id": f"capture:{index}",
                "source_audio_status": "unknown",
                "expected_source": None,
                "capture_boundary": item["boundary_reason"],
                "story_match": item["story_match"],
            }
        source_status = line.source_audio_status
        return {
            "frames": item["frames"],
            "character": line.speaker,
            "text": line.text,
            "line_id": line.line_id,
            "source_audio_status": source_status,
            "source_audio_id": line.source_audio_id,
            "source_audio_duration_seconds": line.source_audio_duration_seconds,
            "source_audio_completeness": getattr(
                line,
                "source_audio_completeness",
                "unknown",
            ),
            "expected_source": (
                "game"
                if source_status == "available"
                and getattr(line, "source_audio_authoritative", False)
                and getattr(line, "source_audio_completeness", "unknown") == "full"
                else None
            ),
            "capture_boundary": item["boundary_reason"],
            "story_match": item["story_match"],
        }

    def _validate_bound_inputs(self) -> None:
        if (
            self.directory.is_symlink()
            or self.frames_directory.is_symlink()
            or self.frames_directory.resolve() != self.directory / "frames"
        ):
            raise LiveReplayCaptureError("Replay capture directory became unsafe")
        if self.story_index_path is not None:
            if (
                self.story_index_path.is_symlink()
                or not self.story_index_path.is_file()
            ):
                raise LiveReplayCaptureError("Story index became unavailable or unsafe")
            digest = sha256_file(self.story_index_path)
            if digest != self.story_index_sha256:
                raise LiveReplayCaptureError(
                    "Story index changed during replay capture"
                )
        for item in self.dialogue:
            for frame in item["frames"]:
                self._validate_frame(frame, "Captured replay frame")
        for observation in self.observations:
            self._validate_frame(observation["frame"], "Captured observation frame")

    def _validate_frame(self, frame: FrameSpecification, label: str) -> None:
        path = self.directory.joinpath(*PurePosixPath(frame["path"]).parts)
        if path.is_symlink() or not path.is_file():
            raise LiveReplayCaptureError(f"{label} is unavailable")
        if sha256_file(path) != frame["sha256"]:
            raise LiveReplayCaptureError(f"{label} changed")


def capture_replay_session(
    session: LiveReplayCaptureSession,
    *,
    capture_frame: Callable[[], CapturedImageFrame],
    recognize_frame: Callable[[CapturedImageFrame], tuple[object, object] | None],
    interval_seconds: float,
    maximum_frames: int | None = None,
    duration_seconds: float | None = None,
    fingerprint_frame: Callable[
        [CapturedImageFrame], object
    ] = fingerprint_dialog_frame,
    sleep: Callable[[float], object] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    focused: Callable[[], bool] = lambda: True,
) -> CapturedReplayResult:
    """Capture distinct accepted observations until a bound software limit."""
    interval = optional_finite_scalar(interval_seconds)
    if interval is None or interval < 0:
        raise LiveReplayCaptureError("Capture interval must be finite and non-negative")
    interval_seconds = interval
    duration = optional_finite_scalar(duration_seconds)
    if duration_seconds is not None and (duration is None or duration <= 0):
        raise LiveReplayCaptureError("Capture duration must be finite and positive")
    duration_seconds = duration
    if maximum_frames is not None and (
        type(maximum_frames) is not int or maximum_frames < 1
    ):
        raise LiveReplayCaptureError("Accepted-frame limit must be a positive integer")
    started = clock()
    last_fingerprint = object()
    while True:
        if duration_seconds is not None and clock() - started >= duration_seconds:
            break
        if not focused():
            sleep(interval_seconds)
            continue
        frame = capture_frame()
        fingerprint = fingerprint_frame(frame)
        if fingerprint == last_fingerprint:
            session.note_duplicate_fingerprint()
        else:
            last_fingerprint = fingerprint
            observation = recognize_frame(frame)
            if observation is None:
                session.note_uncertain_observation(frame)
            else:
                session.observe(frame, *observation)
                if (
                    maximum_frames is not None
                    and session.recognized_observation_count >= maximum_frames
                ):
                    break
        sleep(interval_seconds)
    return session.finish()


def _json_payload(document: object) -> bytes:
    return (
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _write_payload_no_replace(path: Path, payload: bytes) -> tuple[int, int]:
    temporary: Path | None = None
    identity: tuple[int, int] | None = None
    try:
        stream = tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        )
        with cleanup_on_exit(
            stream.close, description="Publication temporary stream cleanup"
        ):
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            metadata = os.fstat(stream.fileno())
            identity = metadata.st_dev, metadata.st_ino
        os.link(temporary, path)
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        temporary = None
    except FileExistsError as error:
        raise LiveReplayCaptureError(
            f"Replay capture result already exists: {path}"
        ) from error
    except OSError as error:
        raise LiveReplayCaptureError(
            f"Unable to publish replay capture result {path}: {error}"
        ) from error
    except BaseException:
        if identity is not None:
            try:
                current = path.lstat()
                if (current.st_dev, current.st_ino) == identity:
                    path.unlink()
            except OSError:
                pass
        raise
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    assert identity is not None
    return identity


def _write_payloads_no_replace(payloads: Sequence[tuple[Path, bytes]]) -> None:
    published: list[tuple[Path, tuple[int, int]]] = []
    try:
        for path, payload in payloads:
            published.append((path, _write_payload_no_replace(path, payload)))
    except BaseException:
        for path, identity in reversed(published):
            try:
                current = path.lstat()
                if (current.st_dev, current.st_ino) == identity:
                    path.unlink()
            except OSError:
                pass
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture live dialogue or page frames for vntts-replay-live"
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="new recording directory (optional with --pages or --dialogue)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dialogue",
        action="store_true",
        help="record every focused sample of the configured dialogue crop for "
        "offline OCR. Press Ctrl+C to finish. The default destination is a new "
        "directory under the local application data replays folder. Review "
        "expected.json before running vntts-replay-live --dialogue",
    )
    mode.add_argument(
        "--pages",
        action="store_true",
        help=(
            "record the configured game window and scene area for page replay. "
            "Press Ctrl+C to finish. With no output, save to a new directory under "
            "the local application data replays folder"
        ),
    )
    parser.add_argument(
        "--max-mib",
        type=int,
        help=f"window recording budget in MiB (default: {DEFAULT_WINDOW_CAPTURE_MAX_MIB})",
    )
    parser.add_argument("--name", default="Captured live replay")
    parser.add_argument("--story-index", type=Path)
    parser.add_argument("--interval-ms", type=int)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument(
        "--max-accepted-frames",
        type=int,
        help="limit accepted dialogue or page samples",
    )
    return parser


def _load_capture_story(story_path: Path) -> tuple[StoryResolver, str]:
    payload = read_regular_bytes(story_path)
    digest = hashlib.sha256(payload).hexdigest()
    resolver = DialogueMatcher.load_snapshot(story_path, payload)
    if not resolver.has_dialogue:
        raise LiveReplayCaptureError("Story index has no usable dialogue")
    if sha256_file(story_path) != digest:
        raise LiveReplayCaptureError("Story index changed while loading")
    return resolver, digest


def _capture_interval_seconds(milliseconds: int) -> float:
    if milliseconds < 1:
        raise LiveReplayCaptureError("interval-ms must be positive")
    seconds = optional_milliseconds_seconds(milliseconds)
    if seconds is None:
        raise LiveReplayCaptureError("interval-ms cannot be represented in seconds")
    return seconds


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    window_recording = arguments.pages or arguments.dialogue
    if not window_recording:
        if arguments.output is None:
            parser.error("the following arguments are required: output")
        if arguments.max_mib is not None:
            parser.error("--max-mib requires --pages or --dialogue")
    elif arguments.story_index is not None:
        parser.error("--story-index is unavailable with --pages or --dialogue")
    if arguments.max_mib is not None and arguments.max_mib < 1:
        return cli_error("max-mib must be positive")
    if arguments.duration_seconds is not None and (
        not math.isfinite(arguments.duration_seconds) or arguments.duration_seconds <= 0
    ):
        return cli_error("duration-seconds must be finite and positive")
    if arguments.max_accepted_frames is not None and arguments.max_accepted_frames < 1:
        return cli_error("max-accepted-frames must be positive")
    settings = load_app_settings()
    try:
        interval_seconds = _capture_interval_seconds(
            settings.live_interval_ms
            if arguments.interval_ms is None
            else arguments.interval_ms
        )
    except LiveReplayCaptureError as error:
        return cli_error(error)
    if window_recording:
        from vntts.window_replay.capture import record_window

        try:
            timeline = record_window(
                settings,
                dialogue=arguments.dialogue,
                output=arguments.output,
                interval_seconds=interval_seconds,
                duration_seconds=arguments.duration_seconds,
                maximum_frames=arguments.max_accepted_frames,
                max_bytes=(arguments.max_mib or DEFAULT_WINDOW_CAPTURE_MAX_MIB)
                * 1024**2,
            )
        except (OSError, RuntimeError, ValueError) as error:
            return cli_error(error)
        return cli_messages((timeline,))
    profile_store = GameProfileStore.load()
    story_index = arguments.story_index or settings.story_index
    resolver: StoryResolver | None = None
    story_path: Path | None = None
    story_sha256: str | None = None
    if story_index:
        selected_story = Path(story_index).expanduser()
        try:
            if selected_story.is_symlink():
                raise LiveReplayCaptureError("Story index cannot be a symlink")
            story_path = selected_story.resolve()
            if not story_path.is_file():
                raise LiveReplayCaptureError("Story index is unavailable or unsafe")
            resolver, story_sha256 = _load_capture_story(story_path)
        except (OSError, RuntimeError, ValueError) as error:
            return cli_error(error)
    try:
        session = LiveReplayCaptureSession(
            arguments.output,
            name=arguments.name,
            story_resolver=resolver,
            story_index_path=story_path,
            story_index_sha256=story_sha256,
        )
        correction_store = OCRCorrectionStore.load()
        corrections = correction_store.dictionary_for(settings.active_profile_id)
        capture_target = (
            WindowCaptureTarget(settings.game_window_title)
            if settings.capture_mode == "window"
            else DisplayCaptureTarget()
        )

        def recognize(frame: CapturedImageFrame) -> tuple[str, str]:
            if isinstance(frame, CapturedDialogFrame):
                if frame.layout_kind == "pending":
                    return "Narrator", ""
                if frame.recognized_result is not None:
                    result = corrections.correct_result(frame.recognized_result)
                    return result.character or "Narrator", result.text
            regions = frame_ocr_regions(frame)
            result = recognize_screenshot_result(
                frame.image,
                minimum_confidence=settings.ocr_minimum_confidence,
                ocr_language=settings.ocr_language,
                correction_dictionary=corrections,
                ocr_regions=regions,
                layout_resolved=True,
            )
            # Capture evidence is intentionally broader than live playback.
            # Keep low-confidence OCR in the immutable observation ledger so a
            # later exact story/sequence recovery can accept or reject it. The
            # capture session only promotes exact canonical text or standalone
            # punctuation to dialogue groups.
            if not is_symbol_only_text(result.text) and dialog_ellipsis_visible(
                frame, regions
            ):
                return (
                    ellipsis_speaker_hint(result.character, result.text, resolver),
                    "...",
                )
            return result.character or "Narrator", result.text

        layout_session = DialogLayoutSession()
        text_worker: TextDetectionWorker | None = None

        def capture() -> CapturedDialogFrame:
            nonlocal text_worker
            calibration = resolve_capture_calibration(settings, profile_store)
            frame = capture_live_frame(
                get_screenshot_directory(settings),
                capture_target,
                region=calibration.dialogue,
                ocr_regions=calibration.ocr_regions,
                layout_session=layout_session,
                layout_context=calibration,
                scene_region=calibration.scene,
            )
            if calibration.scene is not None and frame.canonical_image is not None:
                if text_worker is None:
                    paths = cached_text_detection_models()
                    text_worker = TextDetectionWorker(*paths)
                return select_caption(
                    frame,
                    text_worker.detect(
                        frame.canonical_image,
                        allowed_region=calibration.scene,
                        covered_region=frame.capture_region,
                        dialogue_region=frame.dialogue_text_region,
                        detect_anecdotes=settings.detect_anecdotes,
                    ),
                    settings.ocr_minimum_confidence,
                )
            return frame

        print("Capturing accepted OCR frames; press Ctrl+C to finish and validate")
        try:
            result = capture_replay_session(
                session,
                capture_frame=capture,
                recognize_frame=recognize,
                interval_seconds=interval_seconds,
                maximum_frames=arguments.max_accepted_frames,
                duration_seconds=arguments.duration_seconds,
                focused=(
                    capture_target.is_focused
                    if settings.capture_mode == "window"
                    else (lambda: True)
                ),
            )
        except KeyboardInterrupt:
            result = session.finish()
        finally:
            try:
                if text_worker is not None:
                    text_worker.close()
            finally:
                capture_target.close()
    except (OSError, RuntimeError, ValueError) as error:
        return cli_error(error)
    return cli_messages(
        (
            f"Captured {result.dialogue_count} dialogue groups and "
            f"{result.frame_count} exact frames",
            f"Boundary decisions requiring review: {result.boundary_review_count}",
            result.corpus,
            result.report,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CapturedReplayResult",
    "LIVE_REPLAY_CAPTURE_VERSION",
    "LiveReplayCaptureError",
    "LiveReplayCaptureSession",
    "build_parser",
    "capture_replay_session",
    "detect_standalone_ellipsis_frame",
    "ellipsis_speaker_hint",
    "main",
]

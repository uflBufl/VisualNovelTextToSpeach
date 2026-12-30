"""Lossless window samples and independently reviewed speech checkpoints."""

from __future__ import annotations

import io
import json
import sys
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from operator import attrgetter
from pathlib import Path
from typing import Literal, TypedDict

from PIL import Image

from vntts.document_identity import is_lowercase_sha256
from vntts.json_types import decode_json, has_schema_version, is_json_object
from vntts.numeric_values import optional_finite_number
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.path_safety import contained_regular_file, read_regular_bytes
from vntts.settings import AppSettings, valid_numeric_setting


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _create(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


class DialogueLine(TypedDict):
    speaker: str
    text: str


type Utterance = str | DialogueLine


@dataclass(frozen=True)
class DialogueSettings:
    regions: OCRRegions | None
    language: str
    stability_frames: int
    min_chunk_characters: int
    complete_dialogue_only: bool

    def to_json(self) -> dict[str, object]:
        return {
            "ocr_regions": self.regions.to_json() if self.regions else None,
            "ocr_language": self.language,
            "live_stability_frames": self.stability_frames,
            "live_min_chunk_characters": self.min_chunk_characters,
            "complete_dialogue_only": self.complete_dialogue_only,
        }

    @classmethod
    def from_json(cls, settings: dict[str, object]) -> DialogueSettings:
        regions = settings.get("ocr_regions")
        language = settings.get("ocr_language")
        complete = settings.get("complete_dialogue_only")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Invalid dialogue OCR language")
        if not isinstance(complete, bool):
            raise ValueError("Expected complete_dialogue_only to be true or false")
        return cls(
            OCRRegions.from_mapping(regions) if regions is not None else None,
            language,
            _integer(settings, "live_stability_frames", 2, sys.maxsize),
            _integer(settings, "live_min_chunk_characters"),
            complete,
        )


class WindowRecorder:
    """Keep every observation time, storing identical RGB windows only once."""

    def __init__(
        self,
        directory: Path,
        *,
        region: DialogRegion,
        minimum: float,
        max_bytes: int,
        interval_ms: int = AppSettings.live_interval_ms,
        idle_flush_ms: int = AppSettings.live_idle_flush_ms,
        dialogue: DialogueSettings | None = None,
    ) -> None:
        self.directory = directory.expanduser()
        if self.directory.exists() or self.directory.is_symlink():
            raise ValueError(f"Recording already exists: {directory}")
        self._settings = _json(
            {
                "dialogue_region" if dialogue else "scene_region": region.to_json(),
                **(dialogue.to_json() if dialogue else {}),
                "ocr_minimum_confidence": minimum,
                "live_interval_ms": interval_ms,
                "live_idle_flush_ms": idle_flush_ms,
            }
        )
        self._previous_buffer: object | None = None
        self._images: dict[tuple[tuple[int, int], bytes], tuple[str, str]] = {}
        self._samples: list[dict[str, object]] = []
        # A run can extend past a power of ten. Its final frame number
        # cannot have more digits than the byte budget.
        self._checkpoint_bytes = len(_json({"frame": max_bytes, "say": None})) + 1
        timeline = self._timeline()
        self._remaining = (
            max_bytes
            - len(self._settings)
            - len(timeline)
            - len(self._template(timeline))
        )

    def _timeline(self, *, interrupted: bool = False) -> bytes:
        return _json(
            {
                "schema_version": 1,
                "interrupted": interrupted,
                "settings_sha256": sha256(self._settings).hexdigest(),
                "samples": self._samples,
            }
        )

    def append(
        self, image: Image.Image, at_ms: int, *, buffer_id: object | None = None
    ) -> bool:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        key = rgb.size, sha256(rgb.tobytes()).digest()
        existing = self._images.get(key)
        payload = b""
        if existing is None:
            buffer = io.BytesIO()
            rgb.save(buffer, format="PNG", compress_level=2)
            payload = buffer.getvalue()
            path = f"frames/{len(self._images) + 1:06}.png"
            digest = sha256(payload).hexdigest()
        else:
            path, digest = existing
        sample = {"at_ms": at_ms, "path": path, "sha256": digest}
        # Only the relationship between samples belongs in the recording.
        if buffer_id is not None and buffer_id == self._previous_buffer:
            sample["same_buffer"] = True
        cost = len(payload) + len(_json(sample)) + 1
        changed = not self._samples or self._samples[-1]["path"] != path
        if changed:
            cost += self._checkpoint_bytes
        if cost > self._remaining:
            return False
        if not self._samples:
            self.directory.mkdir(mode=0o700, parents=True)
            (self.directory / "frames").mkdir()
            _create(self.directory / "settings.json", self._settings)
        if existing is None:
            _create(self.directory / path, payload)
            self._images[key] = path, digest
        self._remaining -= cost
        self._previous_buffer = buffer_id
        self._samples.append(sample)
        return True

    def mark_unfocused(self, at_ms: int) -> bool:
        """Only store the first missed focus check until a new focused sample."""
        if not self._samples or "focus_lost_ms" in self._samples[-1]:
            return True
        cost = len(_json({"focus_lost_ms": at_ms}))
        if cost > self._remaining:
            return False
        self._samples[-1]["focus_lost_ms"] = at_ms
        self._remaining -= cost
        return True

    def _template(self, timeline: bytes) -> bytes:
        # Ctrl+C can interrupt append. Derive the end of each run from
        # committed samples so the final checkpoint always covers the tail.
        checkpoints = [
            {"frame": i, "say": None}
            for i, sample in enumerate(self._samples, 1)
            if i == len(self._samples) or sample["path"] != self._samples[i]["path"]
        ]
        return _json(
            {
                "timeline_sha256": sha256(timeline).hexdigest(),
                "comparison": "exact",
                "checkpoints": checkpoints,
            }
        )

    def finish(self, *, interrupted: bool = False) -> Path:
        if not self._samples:
            raise ValueError("No window samples were recorded within the size limit")
        timeline = self._timeline(interrupted=interrupted)
        _create(self.directory / "expected.json", self._template(timeline))
        path = self.directory / "timeline.json"
        _create(path, timeline)
        return path


@dataclass(frozen=True)
class WindowSample:
    at_ms: int
    path: Path
    sha256: str
    buffer_id: int
    focus_lost_ms: int | None = None

    def focused_at(self, at_ms: int) -> bool:
        return self.focus_lost_ms is None or at_ms < self.focus_lost_ms

    def verified_png(self) -> bytes:
        payload = read_regular_bytes(self.path)
        if sha256(payload).hexdigest() != self.sha256:
            raise ValueError(f"Frame checksum mismatch: {self.path.name}")
        return payload

    def image(self) -> Image.Image:
        with Image.open(io.BytesIO(self.verified_png()), formats=("PNG",)) as image:
            if image.width * image.height > 32 * 1024 * 1024:
                raise ValueError("Recorded frame exceeds the pixel limit")
            return image.convert("RGB")


@dataclass(frozen=True)
class WindowRecording:
    region: DialogRegion
    minimum: float
    samples: tuple[WindowSample, ...]
    timeline_sha256: str
    interrupted: bool
    interval_seconds: float
    idle_flush_seconds: float
    dialogue: DialogueSettings | None = None

    def focused_at(self, at_ms: int) -> bool:
        # A long OCR request can span several newer captures. Check the
        # latest available focus evidence at admission, even for skipped PNGs.
        end = bisect_right(self.samples, at_ms, key=attrgetter("at_ms"))
        return end > 0 and self.samples[end - 1].focused_at(at_ms)


def _document(data: bytes, name: str) -> dict[str, object]:
    value = decode_json(data)
    if not is_json_object(value):
        raise ValueError(f"Invalid {name} document")
    return value


def _integer(
    settings: dict[str, object],
    key: str,
    minimum: int = 1,
    maximum: int | None = None,
    *,
    default: int | None = None,
) -> int:
    value = settings.get(key, default)
    if not isinstance(value, int) or not valid_numeric_setting(
        key, value, minimum, maximum
    ):
        raise ValueError(f"Invalid recording setting: {key}")
    return value


def load_recording(directory: Path) -> WindowRecording:
    timeline = read_regular_bytes(
        contained_regular_file(directory, "timeline.json", "timeline")
    )
    data = _document(timeline, "timeline")
    rows = data.get("samples")
    if not has_schema_version(data, 1) or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a version 1 timeline with samples")
    settings = read_regular_bytes(
        contained_regular_file(directory, "settings.json", "settings")
    )
    if sha256(settings).hexdigest() != data.get("settings_sha256"):
        raise ValueError("Recording settings checksum mismatch")
    calibration = _document(settings, "settings")
    if ("dialogue_region" in calibration) == ("scene_region" in calibration):
        raise ValueError("Recording must contain one dialogue or scene region")
    dialogue = None
    if "dialogue_region" in calibration:
        dialogue = DialogueSettings.from_json(calibration)
        region = DialogRegion.from_mapping(calibration["dialogue_region"])
    else:
        region = DialogRegion.from_mapping(calibration["scene_region"])
    minimum = optional_finite_number(calibration.get("ocr_minimum_confidence"))
    if minimum is None or not 0 <= minimum <= 100:
        raise ValueError("Invalid OCR confidence")
    interval = _integer(
        calibration, "live_interval_ms", default=AppSettings.live_interval_ms
    )
    idle = _integer(
        calibration, "live_idle_flush_ms", default=AppSettings.live_idle_flush_ms
    )
    samples: list[WindowSample] = []
    for index, row in enumerate(rows, 1):
        if not is_json_object(row):
            raise ValueError(f"Invalid sample {index}")
        at, digest = row.get("at_ms"), row.get("sha256")
        if type(at) is not int or at < 0 or (samples and at < samples[-1].at_ms):
            raise ValueError(f"Invalid timestamp at sample {index}")
        lost = row.get("focus_lost_ms")
        if lost is not None and (type(lost) is not int or lost < at):
            raise ValueError(f"Invalid focus loss at sample {index}")
        if (
            samples
            and (previous_loss := samples[-1].focus_lost_ms) is not None
            and previous_loss > at
        ):
            raise ValueError(f"Focus loss overlaps sample {index}")
        if not is_lowercase_sha256(digest):
            raise ValueError(f"Invalid checksum at sample {index}")
        name = row.get("path")
        if (
            not isinstance(name, str)
            or not name.startswith("frames/")
            or not name.endswith(".png")
        ):
            raise ValueError("Expected a PNG in frames/")
        path = contained_regular_file(directory, name, "frame")
        # Older recordings only know about pixel reuse. Each observation
        # can confirm the preceding one unless the capture source says otherwise.
        same = row.get("same_buffer", False)
        if not isinstance(same, bool) or (
            same and (not samples or samples[-1].sha256 != digest)
        ):
            raise ValueError(f"Invalid buffer reuse at sample {index}")
        buffer_id = samples[-1].buffer_id if same else index
        samples.append(WindowSample(at, path, digest, buffer_id, lost))
    return WindowRecording(
        region,
        minimum,
        tuple(samples),
        sha256(timeline).hexdigest(),
        data.get("interrupted") is True,
        interval / 1000,
        idle / 1000,
        dialogue,
    )


@dataclass(frozen=True)
class Checkpoint:
    frame: int
    say: list[Utterance]
    page_end: bool | None


@dataclass(frozen=True)
class Expectations:
    checkpoints: tuple[Checkpoint, ...]
    comparison: Literal["exact", "words"]
    sha256: str


def _utterance(value: object, dialogue: bool) -> Utterance:
    if dialogue:
        if is_json_object(value):
            speaker, text = value.get("speaker"), value.get("text")
            if (
                isinstance(speaker, str)
                and speaker.strip()
                and isinstance(text, str)
                and text.strip()
            ):
                return DialogueLine(speaker=speaker, text=text)
        raise ValueError("Each dialogue utterance needs a speaker and text")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Each page utterance must be a nonempty string")
    return value


def load_expectations(directory: Path, recording: WindowRecording) -> Expectations:
    """Each one-based checkpoint covers the samples since the previous one."""
    path = contained_regular_file(directory, "expected.json", "expectations")
    payload = read_regular_bytes(path)
    data = _document(payload, "expectations")
    if data.get("timeline_sha256") != recording.timeline_sha256:
        raise ValueError("Expectations belong to another timeline")
    comparison = data.get("comparison", "exact")
    if comparison != "exact" and comparison != "words":
        raise ValueError("Comparison must be 'exact' or 'words'")
    rows = data.get("checkpoints")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing checkpoints")
    previous = 0
    checkpoints = []
    for row in rows:
        if not is_json_object(row):
            raise ValueError("Invalid checkpoint")
        frame, say = row.get("frame"), row.get("say")
        if type(frame) is not int or not previous < frame <= len(recording.samples):
            raise ValueError("Checkpoint frames must increase within the recording")
        if not isinstance(say, list):
            raise ValueError(
                f"Review expected.json for frame {frame}. Set say to a list of utterances or [] for silence"
            )
        page_end = row.get("page_end")
        if recording.dialogue and "page_end" in row:
            raise ValueError("page_end is only valid for pages")
        if page_end is not None and type(page_end) is not bool:
            raise ValueError(f"Expected page_end to be true or false at frame {frame}")
        utterances = [_utterance(item, recording.dialogue is not None) for item in say]
        checkpoints.append(Checkpoint(frame, utterances, page_end))
        previous = frame
    if previous != len(recording.samples):
        raise ValueError("The final checkpoint must cover the last frame")
    return Expectations(tuple(checkpoints), comparison, sha256(payload).hexdigest())

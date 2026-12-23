"""Typed, provenance-safe plans for inline non-verbal audio events."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import TypedDict

from vntts.dialog import is_symbol_only_text
from vntts.document_identity import canonical_document_sha256

AUDIO_EVENT_PLAN_FIELD = "vntts.authoring.audio_event_plan"
AUDIO_EVENT_PLAN_SCHEMA = "vntts.authoring-audio-event-plan"
AUDIO_EVENT_PLAN_VERSION = 1
FISH_AUDIO_EVENTS_VERSION = 2
FISH_AUDIO_EVENTS_TRANSFORM = f"fish-audio-events-v{FISH_AUDIO_EVENTS_VERSION}"
FISH_AUDIO_EVENTS_TRANSFORMS = ("fish-audio-events-v1", FISH_AUDIO_EVENTS_TRANSFORM)
FISH_SPOKEN_TRANSFORM = "fish-spoken-projection-v1"
STORY_AUDIO_CUES_FIELD = "story_audio_cues"

_MISSING = object()
_CUE_STATUS_MAP = {
    "unchecked": "unknown",
    "installed": "available",
    "no_audio": "absent",
    "configured_unavailable": "unavailable",
    "unresolved": "unknown",
}
_CUE_INTEGER_FIELDS = ("parameter_code_1", "parameter_code_3", "parameter_code_6")
_CUE_NUMBER_FIELDS = (
    "localized_parameter_2",
    "scalar_parameter_4",
    "localized_parameter_5",
)

_STAGE_EVENT_PATTERN = re.compile(r"\*(?P<label>[^*\n]+)\*")
_FISH_STAGE_EVENT_PATTERN = re.compile(
    r"\*\*[^*\n]+\*\*|" + _STAGE_EVENT_PATTERN.pattern
)
_TSK_PATTERN = re.compile(r"^\s*(?P<token>tsk)(?:[.!…]+)?\s*$", re.IGNORECASE)
_EVENT_DEFINITIONS = {
    "gasp": ("human-gasp", "sound-effect-model-candidate"),
    "gasps": ("human-gasp", "sound-effect-model-candidate"),
    "gurgle": ("human-gurgle", "sound-effect-model-candidate"),
    "gurgles": ("human-gurgle", "sound-effect-model-candidate"),
    "tsk": ("tongue-click", "tts-pronunciation-candidate"),
}


class _InlineAudioEvent(TypedDict):
    event_index: int
    source: str
    label: str
    kind: str
    synthesis_policy: str
    start: int
    end: int


@dataclass(frozen=True)
class AudioEventPlan:
    """Canonical text split into speech and ordered non-verbal events."""

    canonical_text: str
    spoken_text: str
    events: tuple[_InlineAudioEvent, ...]

    @property
    def requires_composition(self) -> bool:
        return bool(self.events)

    def to_document(self, *, story_audio_cues: object = _MISSING) -> dict[str, object]:
        body = {
            "schema": AUDIO_EVENT_PLAN_SCHEMA,
            "schema_version": AUDIO_EVENT_PLAN_VERSION,
            "canonical_text_sha256": _sha256(self.canonical_text),
            "spoken_text": self.spoken_text,
            "spoken_text_sha256": _sha256(self.spoken_text),
            "event_count": len(self.events),
            "events": [dict(value) for value in self.events],
            "requires_composition": self.requires_composition,
        }
        if story_audio_cues is not _MISSING:
            cues = validate_story_audio_cues(story_audio_cues)
            body["story_audio_cue_count"] = len(cues)
            body["story_audio_cues_sha256"] = canonical_document_sha256(cues)
        return {**body, "plan_sha256": canonical_document_sha256(body)}


def plan_inline_audio_events(text: object) -> AudioEventPlan:
    """Return a deterministic plan without changing canonical story text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Audio-event source text must be non-empty text")
    matches = list(_STAGE_EVENT_PATTERN.finditer(text))
    events: list[_InlineAudioEvent] = []
    for index, match in enumerate(matches, start=1):
        label = " ".join(match.group("label").split())
        normalized = label.casefold()
        kind, policy = _EVENT_DEFINITIONS.get(
            normalized, ("unsupported-stage-direction", "unsupported")
        )
        events.append(
            {
                "event_index": index,
                "source": match.group(0),
                "label": label,
                "kind": kind,
                "synthesis_policy": policy,
                "start": match.start(),
                "end": match.end(),
            }
        )
    spoken_text = _normalize_spoken_text(_STAGE_EVENT_PATTERN.sub(" ", text))
    if not events:
        tsk = _TSK_PATTERN.fullmatch(text)
        if tsk is not None:
            events.append(
                {
                    "event_index": 1,
                    "source": text.strip(),
                    "label": tsk.group("token"),
                    "kind": "tongue-click",
                    "synthesis_policy": "tts-pronunciation-candidate",
                    "start": len(text) - len(text.lstrip()),
                    "end": len(text.rstrip()),
                }
            )
            spoken_text = ""
    return AudioEventPlan(text, spoken_text, tuple(events))


def spoken_text_for_tts(text: str) -> str:
    """Remove asterisk-delimited sound cues without rewriting ordinary dialogue."""
    if "*" not in text:
        return text
    plan = plan_inline_audio_events(text)
    if not plan.events:
        return text
    return "" if is_symbol_only_text(plan.spoken_text) else plan.spoken_text


def fish_audio_event_text(text: str) -> str:
    """Render asterisk cues, preserving native tags in an authored Fish prompt."""

    def replace_event(match: re.Match[str]) -> str:
        label = match["label"]
        if label is None:
            return match[0]
        label = label.strip()
        return f"[{label}]" if label else " "

    return _FISH_STAGE_EVENT_PATTERN.sub(replace_event, text)


_CLOCK_ENTRY = re.compile(r"([01]\d|2[0-3]):([0-5]\d) (?=[A-Z][a-z]*\b)")
_RECORDING_NUMBER = re.compile(r'No\. ([0-9]+(?:-[0-9]+){2,}) (?=["“])')
_CALENDAR_HEADING = re.compile(
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), "
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December) "
    r"([1-9]|[12]\d|3[01])"
)
_SMALL_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()


def _clock_part(digits: str, prefix: str) -> str:
    tens, units = map(int, digits)
    if not tens:
        return f"{prefix} {_SMALL_NUMBERS[units]}"
    if tens == 1:
        return _SMALL_NUMBERS[int(digits)]
    word = ("twenty", "thirty", "forty", "fifty")[tens - 2]
    return f"{word} {_SMALL_NUMBERS[units]}" if units else word


def _document_numbers(text: str) -> str:
    """Disambiguate explicit English log entries, recording IDs and calendar headers."""
    if clock := _CLOCK_ENTRY.match(text):
        hour = _clock_part(clock[1], "zero").capitalize()
        minutes = "hundred" if clock[2] == "00" else _clock_part(clock[2], "oh")
        return f"{hour} {minutes}. {text[clock.end() :]}"
    if code := _RECORDING_NUMBER.match(text):
        groups = (
            " ".join(_SMALL_NUMBERS[int(d)] for d in group)
            for group in code[1].split("-")
        )
        return f"Number {', '.join(groups)}. {text[code.end() :]}"
    if date := _CALENDAR_HEADING.fullmatch(text):
        day = int(date[1])
        suffix = (
            "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        )
        return f"{text}{suffix}."
    return text


def fish_literal_text(text: str) -> str:
    """Keep written numbers and literal brackets distinct from Fish controls."""
    # A marginal mark can introduce a list item or frame a section heading.
    if text.startswith("※"):
        text = text.strip("※").strip()
    text = _document_numbers(text)
    if "[" not in text:
        return text
    # Keep adjacent labels and surrounding words distinct.
    text = re.sub(r"(?<=\w)[\[\]]+(?=\w)", " ", text)
    return text.replace("[", "").replace("]", "")


def fish_story_text(text: str) -> str:
    """Project source text once, before introducing Fish's own brackets."""
    return fish_audio_event_text(fish_literal_text(text))


def stale_fish_text(text: str, provider: object, transform: object) -> bool:
    """Only invalidate old takes where the spoken projection has changed."""
    return (
        provider == "fish-s2-pro"
        and transform not in (FISH_AUDIO_EVENTS_TRANSFORM, FISH_SPOKEN_TRANSFORM)
        and fish_literal_text(text) != text
    )


def fish_audio_event_renderable(value: object) -> bool:
    """Admit nonempty Fish directions without repeating authoritative native cues."""
    document = value.document if hasattr(value, "document") else value
    if not isinstance(document, dict):
        raise ValueError("Audio-event source record must be an object")
    if (
        document.get("speakable") is False
        or document.get("source_audio_completeness") == "partial"
    ):
        return False
    text = document.get("text")
    if not isinstance(text, str):
        return False
    transformed = fish_audio_event_text(text).strip()
    return bool(
        transformed
        and transformed != text.strip()
        and not is_symbol_only_text(transformed)
    )


def voice_sample_text(text: str, backend: str) -> str:
    """Keep automatically suggested voice samples anchored in spoken dialogue."""
    speech = spoken_text_for_tts(text)
    return fish_story_text(text) if speech and backend == "fish-s2-pro" else speech


def audio_event_plan_document(
    text: object, *, story_audio_cues: object = _MISSING
) -> dict[str, object] | None:
    """Return an additive queue document only when composition is required."""
    plan = plan_inline_audio_events(text)
    if plan.requires_composition:
        return plan.to_document(story_audio_cues=story_audio_cues)
    if story_audio_cues is not _MISSING:
        validate_story_audio_cues(story_audio_cues)
    return None


def audio_event_plan_for_record(value: object) -> dict[str, object] | None:
    """Plan from exact record text and optional producer-owned story cues."""
    document = value.document if hasattr(value, "document") else value
    if not isinstance(document, dict):
        raise ValueError("Audio-event source record must be an object")
    text = document.get("text")
    if STORY_AUDIO_CUES_FIELD in document:
        return audio_event_plan_document(
            text,
            story_audio_cues=document[STORY_AUDIO_CUES_FIELD],
        )
    return audio_event_plan_document(text)


def requires_audio_event_composition(value: object) -> bool:
    """Recognize current plans and legacy queue text without trusting extensions."""
    document = value.document if hasattr(value, "document") else value
    if isinstance(document, dict):
        recorded = document.get(AUDIO_EVENT_PLAN_FIELD)
        expected = audio_event_plan_for_record(document)
        if recorded is not None and recorded != expected:
            raise ValueError("Recorded audio-event plan does not match canonical text")
        return expected is not None
    return audio_event_plan_document(value) is not None


def validate_story_audio_cues(value: object) -> tuple[dict[str, object], ...]:
    """Validate extractor cue provenance without assigning event semantics."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("story_audio_cues must be a list")
    return tuple(
        _validate_story_audio_cue(source, expected_index)
        for expected_index, source in enumerate(value, start=1)
    )


def _validate_story_audio_cue(source: object, expected_index: int) -> dict[str, object]:
    if not isinstance(source, dict):
        raise ValueError(f"story_audio_cues[{expected_index}] must be an object")
    cue = dict(source)
    if type(cue.get("cue_index")) is not int or cue["cue_index"] != expected_index:
        raise ValueError("story_audio_cues must have consecutive source-order indices")
    audio_id = cue.get("source_audio_id")
    if not isinstance(audio_id, str) or not audio_id.isdecimal():
        raise ValueError(
            f"story_audio_cues[{expected_index}] source_audio_id is invalid"
        )
    _validate_cue_numbers(cue, expected_index)
    status = _validate_cue_status(cue, expected_index)
    _validate_cue_text(cue, expected_index)
    media_ids = _cue_media_ids(cue, expected_index, "source_media_ids")
    available_ids = _cue_media_ids(cue, expected_index, "available_media_ids")
    if not set(available_ids).issubset(media_ids):
        raise ValueError(
            f"story_audio_cues[{expected_index}] available media is not declared"
        )
    if status == "installed" and (
        not cue.get("source_event")
        or not cue.get("source_bank")
        or not media_ids
        or not available_ids
    ):
        raise ValueError(
            f"story_audio_cues[{expected_index}] installed provenance is incomplete"
        )
    return cue


def _validate_cue_numbers(cue: dict[str, object], cue_index: int) -> None:
    for field in _CUE_INTEGER_FIELDS:
        field_value = cue.get(field)
        if not isinstance(field_value, int) or isinstance(field_value, bool):
            raise ValueError(f"story_audio_cues[{cue_index}] {field} is invalid")
    for field in _CUE_NUMBER_FIELDS:
        field_value = cue.get(field)
        if not isinstance(field_value, (int, float)) or isinstance(field_value, bool):
            raise ValueError(f"story_audio_cues[{cue_index}] {field} is invalid")
        try:
            finite = math.isfinite(field_value)
        except OverflowError as error:
            raise ValueError(
                f"story_audio_cues[{cue_index}] {field} is invalid"
            ) from error
        if not finite:
            raise ValueError(f"story_audio_cues[{cue_index}] {field} is invalid")


def _validate_cue_status(cue: dict[str, object], cue_index: int) -> str:
    status = cue.get("audio_status")
    if not isinstance(status, str) or status not in _CUE_STATUS_MAP:
        raise ValueError(f"story_audio_cues[{cue_index}] audio_status is invalid")
    if cue.get("source_audio_status") != _CUE_STATUS_MAP[status]:
        raise ValueError(
            f"story_audio_cues[{cue_index}] source_audio_status is inconsistent"
        )
    return status


def _validate_cue_text(cue: dict[str, object], cue_index: int) -> None:
    reason = cue.get("audio_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"story_audio_cues[{cue_index}] audio_reason is invalid")
    for field in ("source_event", "source_bank"):
        field_value = cue.get(field)
        if field_value is not None and (
            not isinstance(field_value, str) or not field_value.strip()
        ):
            raise ValueError(f"story_audio_cues[{cue_index}] {field} is invalid")


def _cue_media_ids(
    cue: dict[str, object], cue_index: int, field: str
) -> tuple[int, ...]:
    value = cue.get(field)
    if not isinstance(value, list) or any(
        not isinstance(media_id, int) or isinstance(media_id, bool)
        for media_id in value
    ):
        raise ValueError(f"story_audio_cues[{cue_index}] {field} is invalid")
    if len(set(value)) != len(value):
        raise ValueError(f"story_audio_cues[{cue_index}] {field} contains duplicates")
    return tuple(value)


def _normalize_spoken_text(text: str) -> str:
    value = " ".join(text.split())
    return re.sub(r"\s+([,.;:!?])", r"\1", value)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


__all__ = [
    "AUDIO_EVENT_PLAN_FIELD",
    "AUDIO_EVENT_PLAN_SCHEMA",
    "AUDIO_EVENT_PLAN_VERSION",
    "FISH_AUDIO_EVENTS_TRANSFORM",
    "FISH_AUDIO_EVENTS_TRANSFORMS",
    "FISH_AUDIO_EVENTS_VERSION",
    "FISH_SPOKEN_TRANSFORM",
    "STORY_AUDIO_CUES_FIELD",
    "AudioEventPlan",
    "audio_event_plan_document",
    "audio_event_plan_for_record",
    "fish_audio_event_renderable",
    "fish_audio_event_text",
    "fish_literal_text",
    "fish_story_text",
    "plan_inline_audio_events",
    "requires_audio_event_composition",
    "spoken_text_for_tts",
    "stale_fish_text",
    "validate_story_audio_cues",
    "voice_sample_text",
]

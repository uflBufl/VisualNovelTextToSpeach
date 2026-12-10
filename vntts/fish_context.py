"""Build bounded Fish style instructions from a validated story sequence."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from textwrap import shorten
from typing import Protocol

from vntts_artifacts.live_sequence import LiveSequenceEvent, LiveSequencePlan

from vntts.authoring.audio_events import spoken_text_for_tts
from vntts.dialog import is_symbol_only_text

FISH_CONTEXT_VERSION = 1
FISH_CONTEXT_INSTRUCTION_FIELD = "vntts.fish_context_instruction"
MAX_FISH_INSTRUCTION_LENGTH = 1800

_NEIGHBOR_COUNT = 2
_PROMPT = (
    "Use the script context below to infer the natural delivery of this scene. "
    "Produce speech only for the user message, in the assigned speaker's voice. "
    "The script context is for reference and should be left unspoken."
)
_BRACKETED_DIRECTIONS = re.compile(r"\[[^\[\]\n]+\]")
_MODEL_TOKENS = re.compile(r"<\|[^<>\n]*\|>")


class ContextLine(Protocol):
    @property
    def line_id(self) -> str | None: ...

    @property
    def speaker(self) -> str: ...

    @property
    def text(self) -> str: ...


def validate_fish_instruction(value: object) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > MAX_FISH_INSTRUCTION_LENGTH
        or "<|" in value
    ):
        raise ValueError("Invalid Fish scene instruction")
    return value


def fish_context_instructions(
    plan: LiveSequencePlan, lines: Iterable[ContextLine]
) -> dict[str, str]:
    """Use explicit sequence edges and stop where the path cannot be inferred."""
    dialogue: dict[str, str] = {}
    for line in lines:
        if line.line_id is None or line.line_id not in plan.event_id_by_line_id:
            continue
        text = _shorten(
            _BRACKETED_DIRECTIONS.sub(" ", spoken_text_for_tts(line.text)), 280
        )
        if text and not is_symbol_only_text(text):
            dialogue[line.line_id] = (
                f"{_shorten(line.speaker, 64) or 'Narrator'}: {text}"
            )

    predecessors: dict[str, list[str]] = {}
    successors: dict[str, tuple[str, ...]] = {}
    for event in plan.events.values():
        for successor in event.successors:
            predecessors.setdefault(successor, []).append(event.event_id)
        if event.kind not in {"choice", "wait"} and event.control != "manual":
            successors[event.event_id] = event.successors

    instructions: dict[str, str] = {}
    for line_id in dialogue:
        event = plan.events[plan.event_id_by_line_id[line_id]]
        if event.kind != "speech":
            continue
        previous = _neighbors(plan, event, predecessors, dialogue)
        following = _neighbors(plan, event, successors, dialogue)
        if not (previous or following):
            continue
        sections = [_PROMPT]
        if previous:
            sections.extend(("Previous lines:", *reversed(previous)))
        if following:
            sections.extend(("Following lines:", *following))
        instructions[line_id] = "\n".join(sections)
    return instructions


def _shorten(text: str, width: int) -> str:
    return shorten(
        _MODEL_TOKENS.sub(" ", text).replace("<|", "<"),
        width=width,
        placeholder="…",
    )


def _neighbors(
    plan: LiveSequencePlan,
    target: LiveSequenceEvent,
    edges: Mapping[str, Sequence[str]],
    dialogue: Mapping[str, str],
) -> list[str]:
    neighbors: list[str] = []
    seen = {target.event_id}
    event = target
    while len(neighbors) < _NEIGHBOR_COUNT:
        candidates = edges.get(event.event_id, ())
        if len(candidates) != 1 or candidates[0] in seen:
            break
        event = plan.events[candidates[0]]
        if event.chapter != target.chapter:
            break
        seen.add(event.event_id)
        if event.kind == "speech" and event.line_id in dialogue:
            neighbors.append(dialogue[event.line_id])
    return neighbors

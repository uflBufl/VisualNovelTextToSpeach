"""Build bounded Fish style instructions from a validated story sequence."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from textwrap import shorten
from typing import Protocol

from vntts_artifacts.live_sequence import LiveSequenceEvent, LiveSequencePlan

from vntts.audio.events import spoken_text_for_tts
from vntts.dialog import is_symbol_only_text

FISH_CONTEXT_VERSION = 2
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
_WORD_PATTERN = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")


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


def _shorten(text: str, width: int) -> str:
    return shorten(
        _MODEL_TOKENS.sub(" ", text).replace("<|", "<"),
        width=width,
        placeholder="…",
    )


@dataclass(frozen=True, slots=True)
class _Dialogue:
    text: str
    can_use_context: bool


def _dialogue(line: ContextLine) -> _Dialogue | None:
    text = _shorten(_BRACKETED_DIRECTIONS.sub(" ", spoken_text_for_tts(line.text)), 280)
    if not text or is_symbol_only_text(text):
        return None
    return _Dialogue(
        f"{_shorten(line.speaker, 64) or 'Narrator'}: {text}",
        len(_WORD_PATTERN.findall(text)) > 1,
    )


class FishContextIndex:
    """Only a unique predecessor can supply context. Never guess at a merge."""

    def __init__(self, plan: LiveSequencePlan) -> None:
        self.plan = plan
        self._previous: dict[str, LiveSequenceEvent | None] = {}
        for event in plan.events.values():
            for successor in event.successors:
                self._previous[successor] = (
                    None if successor in self._previous else event
                )

    def instruction(
        self,
        line_id: str,
        lookup: Callable[[LiveSequenceEvent], ContextLine | None],
    ) -> str | None:
        """Read just the target and prior dialogue on its unambiguous path."""

        def project(event: LiveSequenceEvent) -> _Dialogue | None:
            line = lookup(event)
            return _dialogue(line) if line is not None else None

        return self._render(line_id, project)

    def instructions(self, lines: Iterable[ContextLine]) -> dict[str, str]:
        """Project each row once when preparing a complete story."""
        dialogue: dict[str, _Dialogue] = {}
        for line in lines:
            if (
                line.line_id is not None
                and line.line_id in self.plan.event_id_by_line_id
            ):
                projected = _dialogue(line)
                if projected is not None:
                    dialogue[line.line_id] = projected

        def project(event: LiveSequenceEvent) -> _Dialogue | None:
            return dialogue.get(event.line_id) if event.line_id is not None else None

        return {
            line_id: instruction
            for line_id in dialogue
            if (instruction := self._render(line_id, project)) is not None
        }

    def _render(
        self,
        line_id: str,
        project: Callable[[LiveSequenceEvent], _Dialogue | None],
    ) -> str | None:
        target = self.plan.event_for_line(line_id)
        if target is None or target.kind != "speech":
            return None
        line = project(target)
        if line is None or not line.can_use_context:
            return None
        previous: list[str] = []
        seen = {target.event_id}
        event = target
        while len(previous) < _NEIGHBOR_COUNT:
            parent = self._previous.get(event.event_id)
            if (
                parent is None
                or parent.chapter != target.chapter
                or parent.event_id in seen
            ):
                break
            event = parent
            seen.add(event.event_id)
            if event.kind == "speech" and (neighbor := project(event)) is not None:
                previous.append(neighbor.text)
        if not previous:
            return None
        return "\n".join((_PROMPT, "Previous lines:", *reversed(previous)))


def fish_context_instructions(
    plan: LiveSequencePlan, lines: Iterable[ContextLine]
) -> dict[str, str]:
    """Use previous dialogue on a unique story path for targets with multiple words."""
    return FishContextIndex(plan).instructions(lines)

"""Ordered voice assignments for named speakers already read by the narrator."""

from enum import Enum, auto

from vntts.voices import normalize_character_name


class AfterMapping(Enum):
    IDLE = auto()
    ASK = auto()
    RESUME = auto()


class SpeakerQueue:
    def __init__(self) -> None:
        # Keep the first spelling for display, including while its editor is open.
        self._names: dict[str, str] = {}

    @property
    def current(self) -> str | None:
        return next(iter(self._names.values()), None)

    @property
    def pending(self) -> tuple[str, ...]:
        return tuple(self._names.values())

    def offer(self, speaker: str) -> bool:
        key = normalize_character_name(speaker)
        if key in self._names:
            return False
        self._names[key] = speaker
        return True

    def finish(
        self, speaker: str, *, resolved: bool, resume_live: bool
    ) -> AfterMapping:
        key = normalize_character_name(speaker)
        if key != next(iter(self._names), None):
            return AfterMapping.IDLE
        if resolved:
            del self._names[key]
        if not resume_live:
            return AfterMapping.IDLE
        return AfterMapping.ASK if self._names else AfterMapping.RESUME

    def clear(self) -> None:
        self._names.clear()

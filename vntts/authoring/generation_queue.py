"""Reusable selection data for one admitted generation queue."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
)

from vntts.authoring.generation_lease import BulkGenerationError
from vntts.speech.backends.fish.context import (
    FISH_CONTEXT_INSTRUCTION_FIELD,
    validate_fish_instruction,
)
from vntts.speech.backends.fish.model import fish_supports_scene_instructions
from vntts.voices import synthesis_character_for_line


def scene_instruction(item: VoiceGenerationQueueItem) -> str | None:
    try:
        return validate_fish_instruction(
            item.document.get(FISH_CONTEXT_INSTRUCTION_FIELD)
        )
    except ValueError as error:
        raise BulkGenerationError(
            f"Invalid Fish context for queue item {item.queue_id!r}: {error}"
        ) from error


def generation_item_instruction(
    item: VoiceGenerationQueueItem, provider: str, model: str | None
) -> str | None:
    """Keep replay, validation and generation on the same effective prompt."""
    instruction = scene_instruction(item)
    if provider == "fish-s2-pro" and fish_supports_scene_instructions(model):
        return instruction
    return None


class GenerationQueueIndex:
    """Index the checked rows once. Voice routing and provider decisions stay live."""

    def __init__(self, queue: VoiceGenerationQueue) -> None:
        self.queue = queue
        rows: dict[str, VoiceGenerationQueueItem] = {}
        self._positions: dict[str, int] = {}
        self._actions: Counter[str] = Counter()
        self._characters: dict[str, Counter[str]] = {}
        self.generation_text_characters = 0
        for position, item in enumerate(queue.items):
            # Invalid scene context is an input error even on unselected lines
            # and providers that do not apply Fish instructions.
            scene_instruction(item)
            rows[item.queue_id] = item
            self._positions[item.queue_id] = position
            role = synthesis_character_for_line(item.speaker, item.voice_character)
            if role not in self._characters:
                self._characters[role] = Counter()
            self._characters[role][item.action] += 1
            self._actions[item.action] += 1
            if item.action == "generate":
                self.generation_text_characters += len(item.text)
        self.by_id: Mapping[str, VoiceGenerationQueueItem] = MappingProxyType(rows)
        self.ids = frozenset(rows)
        self.characters = tuple(self._characters)

    def ordered(self, ids: Iterable[str]) -> list[VoiceGenerationQueueItem]:
        """Restore source order, omitting unknown lookahead IDs."""
        present = self.ids.intersection(ids)
        return [
            self.by_id[key] for key in sorted(present, key=self._positions.__getitem__)
        ]

    def count(self, actions: set[str], characters: set[str] | None = None) -> int:
        if characters is None:
            return sum(self._actions[action] for action in actions)
        return sum(
            self._characters[role][action]
            for role in characters
            if role in self._characters
            for action in actions
        )

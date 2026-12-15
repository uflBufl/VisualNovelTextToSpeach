"""Prepare the optional live sequence alongside offline generation."""

import logging
from threading import Event

from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.reading.sequence.prepare import (
    PreparedSequenceCancelled,
    PreparedSequenceError,
    SequencePreparation,
)
from vntts.reading.sequence.status import (
    PreparedSequenceResult,
    SequenceUnavailableReason,
)


def prepare_runtime_sequence(
    generation_input: PregenerationInput,
    cancellation: Event,
    playback: SequencePreparation | None = None,
) -> PreparedSequenceResult:
    """Keep offline generation available when the live sequence is unavailable."""
    try:
        plan = (playback or SequencePreparation()).prepare(
            generation_input.story_index,
            generation_input.directory / "live-sequence.json",
            generation_input.story_index_sha256,
            generation_input.fish_context_plan_sha256,
            cancellation=cancellation,
        )
    except PreparedSequenceCancelled:
        return PreparedSequenceResult(reason=SequenceUnavailableReason.CANCELLED)
    except PreparedSequenceError as error:
        logging.getLogger(__name__).info("Story order is unavailable: %s", error)
        return PreparedSequenceResult(reason=error.reason)
    return PreparedSequenceResult(plan=plan)

"""Interpret a recognized sheet without opening game data or sending input."""

from dataclasses import dataclass

from vntts.ocr.screen_text import ScreenTextDetection, TextBlock, TextLine


@dataclass(frozen=True, slots=True)
class AnecdoteCaption:
    body: TextBlock
    speaker: TextLine | None
    continue_point: tuple[float, float] | None


def requires_script(detection: ScreenTextDetection) -> bool:
    """A visible choice result or pause needs evidence from the preceding event."""
    return detection.anecdote in ("confirmation", "ellipsis")


def select_anecdote(
    detection: ScreenTextDetection,
    minimum_confidence: float,
    *,
    has_story_source: bool,
    silent_event_id: str | None,
) -> AnecdoteCaption | None:
    """Keep the current entry pending until the entire reply can be read."""
    if detection.anecdote_covered and not has_story_source:
        return None
    if requires_script(detection) and silent_event_id is None:
        return None
    speaker = None
    body = detection.lines
    if detection.anecdote == "dialogue" and body:
        speaker, body = body[0], body[1:]
    if not body or (speaker and speaker.confidence < minimum_confidence):
        return None
    point = None
    if not detection.anecdote_covered:
        # The last body row stays inside the entry when earlier rows scroll
        # away or a speaker label extends past a short reply.
        row = body[-1].box
        point = (row.left + row.width / 2, row.top + row.height / 2)
    return AnecdoteCaption(TextBlock(body), speaker, point)

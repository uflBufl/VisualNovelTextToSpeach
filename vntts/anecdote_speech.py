"""Shared voice composition for live and prepared anecdote speech."""

import re

from vntts.voices import is_narrator, synthesis_character

ANECDOTE_LINE_PREFIX = "reverse1999:hero-story-plot:"
ANECDOTE_SPEECH_FIELD = "vntts.anecdote_speech"
ANECDOTE_SPEECH_VERSION = 1

_QUOTED = re.compile(r'("[^"“”«»]+"|“[^"“”«»]+”|«[^"“”«»]+»)([.,!?…]*)')


def anecdote_parts_for_line(
    line_id: str, speaker: str | None, text: str
) -> list[tuple[str, str]]:
    # Older anecdotes also contain ordinary dialogue with quoted words.
    # Only full-screen plot entries use quotes to separate the author's voice.
    if not line_id.startswith(ANECDOTE_LINE_PREFIX):
        return []
    return anecdote_voice_parts(synthesis_character(speaker), text)


def anecdote_voice_parts(character: str, text: str) -> list[tuple[str, str]]:
    """Split only balanced dialogue with an actual authorial aside."""
    if is_narrator(character):
        return []
    parts: list[tuple[str, str]] = []
    end = 0
    for match in _QUOTED.finditer(text):
        aside = text[end : match.start()].strip()
        if any(q in aside for q in '"“”«»'):
            return []
        if any(c.isalnum() for c in aside):
            parts.append(("Narrator", aside))
        speech = match[1][1:-1].strip() + match[2]
        if any(c.isalnum() for c in speech):
            parts.append((character, speech))
        end = match.end()
    tail = text[end:].strip()
    if not end or any(q in tail for q in '"“”«»'):
        return []
    if any(c.isalnum() for c in tail):
        parts.append(("Narrator", tail))
    return parts if any(role == "Narrator" for role, _ in parts) else []

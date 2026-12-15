"""Spoken names and narration cues shared by Stories and live Reading."""

from dataclasses import dataclass

from vntts.voices import is_unattributed_speaker

MOSS_ANNOUNCEMENT_INSTRUCTION = "Calm audiobook narration."
_FISH_ANNOUNCEMENT_INSTRUCTION = (
    "Read only the speaker's name once, in the calm, natural voice of an audiobook "
    "narrator. Let the name lead gently into the dialogue that follows, with a "
    "slight pause and an open, continuing intonation."
)


@dataclass(frozen=True)
class AnnouncementCue:
    text: str
    instruction: str | None = None
    generation_profile: str | None = None


def announcement_label(speaker: str) -> str:
    speaker = speaker.strip() or "Narrator"
    if is_unattributed_speaker(speaker):
        return "Unknown"
    return speaker.rstrip(" .,:;!?…") or speaker


def announcement_cue(
    backend: str, label: str, *, native: bool = False
) -> AnnouncementCue:
    """Keep directions separate from speech. Native GGUF uses punctuation only."""
    if native:
        return AnnouncementCue(f"{label}:")
    if backend == "moss-tts":
        # A trailing colon can make MOSS repeat the name or read the cue aloud.
        return AnnouncementCue(f"{label}.", instruction=MOSS_ANNOUNCEMENT_INSTRUCTION)
    if backend == "fish-s2-pro":
        return AnnouncementCue(f"{label}:", instruction=_FISH_ANNOUNCEMENT_INSTRUCTION)
    if backend == "zonos3-mini":
        from vntts.speech.backends.zonos.backend import ZONOS_ANNOUNCEMENT_PROFILE

        return AnnouncementCue(
            f"{label}:", generation_profile=ZONOS_ANNOUNCEMENT_PROFILE
        )
    # Pocket converts a trailing colon to a period but keeps its continuation token.
    ending = "..." if backend == "pocket-tts" else ":"
    return AnnouncementCue(label + ending)

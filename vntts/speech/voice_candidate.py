"""Voice sources and binding evidence shared by live and offline synthesis."""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from vntts.document_identity import canonical_document_sha256
from vntts.path_safety import open_regular_binary
from vntts.reference_quality import cloning_duration_rejection_reason
from vntts.voice_library import VoiceBinding, voice_binding_matches_references


class PregenerationVoiceError(RuntimeError):
    """Offline preparation cannot establish trustworthy voice routes."""


@dataclass(frozen=True)
class VoiceCandidate:
    """One immutable synthesis source that may be auditioned for a group."""

    source_id: str
    source_character: str
    source_speaker: str
    reference_sha256s: tuple[str, ...]
    match_score: int = 0
    recommendation: str = "Available character voice"
    portrait: str | None = None
    source_bank: str | None = None
    source_voice_ids: tuple[str, ...] = ()
    source_line_ids: tuple[str, ...] = ()
    reference_duration_seconds: float | None = None
    source_excerpts: tuple[str, ...] = ()
    source_titles: tuple[str, ...] = ()
    candidate_origin: str | None = None
    reference_transcript: str | None = None
    # Nano conditions on the first clip. Keep its exact duration alongside the display total.
    first_reference_duration_seconds: float | None = None

    def with_binding(self, binding: VoiceBinding) -> VoiceCandidate:
        evidence = binding.provenance.get("evidence")
        if not isinstance(evidence, dict) or not voice_binding_matches_references(
            binding, self.reference_sha256s
        ):
            return self
        # An empty string records an explicit choice to use only the audio.
        return replace(
            self,
            reference_transcript=evidence.get(
                "reference_transcript", self.reference_transcript
            ),
            source_excerpts=self.source_excerpts
            or candidate_text_values(evidence.get("source_excerpts")),
            source_line_ids=self.source_line_ids
            or candidate_text_values(evidence.get("source_line_ids")),
            source_bank=self.source_bank
            or optional_voice_variant(evidence.get("source_bank")),
        )

    def supports_cloning_with(self, speech_backend: str) -> bool:
        return not cloning_duration_rejection_reason(
            speech_backend, self.first_reference_duration_seconds
        )

    def to_document(self) -> dict[str, object]:
        value = asdict(self)
        # The duration is derived anew from the reference WAV when planning.
        del value["first_reference_duration_seconds"]
        if value["reference_transcript"] is None:
            del value["reference_transcript"]
        for field in (
            "reference_sha256s",
            "source_voice_ids",
            "source_line_ids",
            "source_excerpts",
            "source_titles",
        ):
            value[field] = list(value[field])
        return value


def candidate_text_values(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) for item in value
    ):
        raise PregenerationVoiceError("Voice candidate text values are invalid")
    return tuple(value)


def optional_voice_variant(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return canonical_document_sha256(value, allow_nan=True)


def reference_duration_seconds(reference: Path) -> float | None:
    try:
        with open_regular_binary(reference) as source, wave.open(source, "rb") as audio:
            return audio.getnframes() / audio.getframerate()
    except EOFError, OSError, ValueError, wave.Error, ZeroDivisionError:
        return None

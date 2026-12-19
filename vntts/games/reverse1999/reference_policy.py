"""Reference eligibility shared by live and prepared Reverse: 1999 voices."""

UNLINKED_BANK_MEDIA = "exact_bank_unrouted_media"
STORY_LINE_ROUTE = "story_line_route"
_MAX_AUTOMATIC_REFERENCE_SECONDS = 12.0


def is_playable_main_voice_source(source_bank: object, source_line_ids: object) -> bool:
    if not isinstance(source_bank, str) or not isinstance(
        source_line_ids, (list, tuple)
    ):
        return False
    bank = source_bank.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".bnk")
    return (bank.startswith("mianvoc_hero") or bank.endswith("_mainvoc")) and any(
        isinstance(line_id, str) and line_id.startswith("playable-voice:")
        for line_id in source_line_ids
    )


def automatic_voice_reference_is_eligible(
    *,
    candidate_origin: str | None,
    source_bank: object,
    source_line_ids: object,
    duration_seconds: float | None,
) -> bool:
    """Apply the same automatic admission rules to prepared and live voices."""
    return candidate_origin != UNLINKED_BANK_MEDIA and (
        not is_playable_main_voice_source(source_bank, source_line_ids)
        or duration_seconds is None
        or duration_seconds <= _MAX_AUTOMATIC_REFERENCE_SECONDS
    )

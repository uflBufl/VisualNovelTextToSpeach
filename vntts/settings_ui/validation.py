"""Settings rules. Field names let the dialog reveal the first invalid control."""

from collections.abc import Iterator

from vntts.settings import (
    AppSettings,
    content_file_exists,
    content_path_import_errors,
    content_path_setting_names,
)

type FieldError = tuple[str, str]


def _file_error(label: str, value: str | None) -> str | None:
    if value and not content_file_exists(value):
        return f"{label}: the selected file does not exist."
    return None


def settings_errors(
    original: AppSettings,
    draft: AppSettings,
    effective: AppSettings | None,
    *,
    pack_error: str | None,
) -> Iterator[FieldError]:
    if draft.capture_mode == "window" and not draft.game_window_title:
        yield "game_window", "Capture source: select the game window."
    if not draft.ocr_language:
        yield "ocr_language", "Choose the OCR language shown in the game."
    # The draft retains configured models even when the installed pickers are empty.
    uses_xtts = (
        draft.live_model_selected and draft.speech_backend == "coqui-xtts"
    ) or draft.offline_speech_backend == "coqui-xtts"
    if uses_xtts and not draft.xtts_terms_accepted:
        yield "xtts_terms", "XTTS license: accept the CPML terms."

    values = effective or draft
    imports = content_path_import_errors(
        {name: getattr(values, name) or "" for name in content_path_setting_names},
        original,
        pack_pending=effective is None,
    )
    yield from imports
    if not any(name == "game_pack" for name, _ in imports):
        if message := _file_error("Game pack", draft.game_pack) or pack_error:
            yield "game_pack", message
    if message := _file_error("Live speaker corpus", draft.live_speaker_corpus):
        yield "live_speaker_corpus", message
    if effective is None:
        return

    for name, label in (
        ("voice_manifest", "Voice manifest"),
        ("story_index", "Story index"),
        ("live_sequence_plan", "Live sequence plan"),
        ("generated_audio_manifest", "Generated audio manifest"),
    ):
        if message := _file_error(label, getattr(effective, name)):
            yield name, message

    mode = effective.live_sequence_mode
    if (
        effective.read_screen_pages
        or mode == "off"
        or (
            mode == "audio-auto"
            and not (effective.live_sequence_plan or effective.story_index)
        )
    ):
        return
    if not effective.live_sequence_plan:
        yield (
            "live_sequence_plan",
            "Sequence-first rollout: choose a live sequence plan for the selected mode.",
        )
    if not effective.story_index:
        yield (
            "story_index",
            "Story index: choose the exact index bound by the live sequence plan.",
        )

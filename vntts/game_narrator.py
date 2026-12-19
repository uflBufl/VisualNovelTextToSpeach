"""Local, explicit narrator selection without changing existing character routes."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from vntts.document_identity import file_sha256, is_sha256
from vntts.games.reverse1999.reference_policy import (
    automatic_voice_reference_is_eligible,
    is_playable_main_voice_source,
)
from vntts.pregeneration.jobs.voices import (
    Cancellation,
    VoiceCatalog,
    VoiceGroup,
    VoicePlan,
    imported_voice_candidates,
    validated_player_voice_catalog,
    voice_catalog_for_manifest,
)
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.voice_candidate import VoiceCandidate, reference_duration_seconds

if TYPE_CHECKING:
    from vntts.games.reverse1999.voice_inventory import GameVoiceReferenceSession
from vntts.reference_quality import (
    analyze_reference_bytes,
    cloning_duration_rejection_reason,
)
from vntts.settings import AppSettings
from vntts.voice_library import VoiceBindingRollback, VoiceLibrary
from vntts.voices import (
    ZONOS_AUTO_SPEAKER,
    CharacterVoiceRegistry,
    application_voice_library,
    built_in_speakers,
    default_voice_choice_id,
    normalize_character_name,
    read_voice_reference_bytes,
    remember_voice_binding,
)


@dataclass(frozen=True)
class OriginalReference:
    source_id: str
    character: str
    path: Path
    payload: bytes
    sha256: str
    duration_seconds: float
    rejection_reasons: tuple[str, ...]


def load_original_reference(
    manifest: str | Path | None, source_id: str, *, plan: VoicePlan | None = None
) -> OriginalReference:
    """Inspect and play the same bytes; cloning suitability does not gate listening."""
    if manifest is None:
        raise ValueError("The selected game reference is unavailable")
    catalog = voice_catalog_for_manifest(manifest, plan)
    voice = catalog.registry.resolve_source(source_id)
    if voice is None or not voice.references:
        raise ValueError("The selected game reference is unavailable")
    path = voice.references[0]
    payload = read_voice_reference_bytes(voice, path)
    report = analyze_reference_bytes(payload, path=path)
    expected = catalog.published_hashes(voice)
    if expected is not None and report["sha256"] != expected[0]:
        raise ValueError("Selected voice reference changed. Reopen the voice editor.")
    from vntts.support import record_game_import

    record_game_import(
        "original-reference",
        path=path,
        reference_bytes=len(payload),
        duration_seconds=report["duration_seconds"],
        reference_sha256=report["sha256"],
        reason=report["rejection_reasons"],
    )
    return OriginalReference(
        source_id=source_id,
        character=voice.source_character or voice.character,
        path=path,
        payload=payload,
        sha256=report["sha256"],
        duration_seconds=report["duration_seconds"],
        rejection_reasons=tuple(report["rejection_reasons"]),
    )


def narrator_preview_plan(
    settings: AppSettings,
    manifest: str | Path | VoiceCatalog | None,
    source_id: str,
    text: str,
    reference_transcript: str | None = None,
    *,
    plan: VoicePlan | None = None,
) -> VoicePlan:
    if (
        source_id == default_voice_choice_id
        and settings.speech_backend == "zonos3-mini"
    ):
        candidate = VoiceCandidate(source_id, "Narrator", ZONOS_AUTO_SPEAKER, ())
        identity = hashlib.sha256(ZONOS_AUTO_SPEAKER.encode()).hexdigest()
        return _preview_plan(settings, None, identity, text, candidate)
    preset = isinstance(source_id, str) and source_id.startswith("preset:")
    catalog = None
    if preset:
        if source_id.removeprefix("preset:") not in built_in_speakers(
            settings.speech_backend, settings.effective_tts_model
        ):
            raise ValueError(
                "This built-in voice is unavailable with the selected model. Choose another voice."
            )
        registry = CharacterVoiceRegistry()
        identity = hashlib.sha256(source_id.encode()).hexdigest()
    else:
        if manifest is None:
            raise ValueError("The selected game reference is unavailable")
        catalog = voice_catalog_for_manifest(manifest, plan)
        registry = catalog.registry
        identity = catalog.sha256
    voice = registry.resolve_source(source_id)
    if voice is None or (not preset and not voice.references):
        raise ValueError("The selected game reference is unavailable")
    duration = (
        reference_duration_seconds(voice.references[0]) if voice.references else None
    )
    candidate = VoiceCandidate(
        source_id=source_id,
        source_character=voice.source_character or voice.character,
        source_speaker=voice.speaker,
        # Published story references are content-addressed. Playback checks
        # the current bytes against the original digest even after a swap.
        reference_sha256s=(catalog.published_hashes(voice) if catalog else None)
        or tuple(file_sha256(path) for path in voice.references),
        reference_duration_seconds=duration if len(voice.references) == 1 else None,
        first_reference_duration_seconds=duration,
        reference_transcript=(
            reference_transcript
            if reference_transcript is not None
            else voice.reference_transcript
        ),
    )
    return _preview_plan(settings, catalog, identity, text, candidate)


def imported_character_preview_plan(
    settings: AppSettings,
    manifest: Path | VoiceCatalog,
    donor_id: str,
    text: str,
    *,
    plan: VoicePlan | None = None,
) -> VoicePlan:
    catalog = voice_catalog_for_manifest(manifest, plan)
    candidates = tuple(
        candidate
        for candidate in imported_voice_candidates(catalog, donor_id)
        if candidate.supports_cloning_with(settings.speech_backend)
    )
    if not candidates:
        raise ValueError("No reference recordings are available for this character.")
    return _preview_plan(
        settings,
        catalog,
        catalog.sha256,
        text,
        _default_audition_reference(candidates),
        candidates,
    )


def game_character_preview_plan(
    settings: AppSettings,
    manifest: Path,
    character: str,
    text: str,
) -> VoicePlan | None:
    catalog, variants = validated_player_voice_catalog(
        manifest,
        speech_backend=settings.speech_backend,
        verify_audio=False,
    )
    registry = catalog.registry
    candidates = []
    target = normalize_character_name(character)
    for variant in variants:
        if normalize_character_name(str(variant.get("character", ""))) != target:
            continue
        voice_name = normalize_character_name(variant["voice_character"])
        source = f"character:{voice_name}"
        voice = registry.voices.get(voice_name)
        if voice is None:
            continue
        excerpts = cast(Sequence[dict[str, object]], variant.get("source_excerpts", ()))
        duration = cast(float | None, variant.get("duration_seconds"))
        digest = variant.get("reference_sha256")
        # Older selected variants did not record reference facts.
        reference_digests: tuple[str, ...]
        if is_sha256(digest) and len(voice.references) == 1:
            reference_digests = (digest,)
        else:
            registry.resolve_source(source)
            reference_digests = tuple(file_sha256(path) for path in voice.references)
        first_duration = duration
        # Published durations are rounded to milliseconds.
        if (
            settings.speech_backend == "chatterbox-nano"
            and voice.references
            and duration in {None, 5.0}
        ):
            registry.resolve_source(source)
            first_duration = reference_duration_seconds(voice.references[0])
        candidate = VoiceCandidate(
            source_id=source,
            source_character=voice.source_character or voice.character,
            source_speaker=voice.speaker,
            reference_sha256s=reference_digests,
            reference_duration_seconds=duration,
            first_reference_duration_seconds=first_duration,
            source_bank=cast(str | None, variant.get("source_bank")),
            source_line_ids=tuple(
                cast(Sequence[str], variant.get("source_line_ids", ()))
            ),
            source_voice_ids=tuple(
                cast(Sequence[str], variant.get("source_voice_ids", ()))
            ),
            source_excerpts=tuple(str(value.get("text", "")) for value in excerpts),
            candidate_origin=cast(str | None, variant.get("candidate_origin")),
            reference_transcript=voice.reference_transcript,
        )
        if candidate.supports_cloning_with(settings.speech_backend):
            candidates.append(candidate)
    if not candidates:
        return None
    return _preview_plan(
        settings,
        catalog,
        catalog.sha256,
        text,
        _default_audition_reference(candidates),
        tuple(candidates),
    )


def game_character_inventory_plan(
    settings: AppSettings,
    session: GameVoiceReferenceSession,
    text: str,
    prepare: Callable[[str, bool, Cancellation | None], Path],
) -> VoicePlan:
    candidates = tuple(
        VoiceCandidate(
            source_id=reference.source_id,
            source_character=reference.character,
            source_speaker=reference.source_id,
            reference_sha256s=(),
            source_bank=reference.source_bank,
            source_line_ids=reference.line_ids,
            reference_duration_seconds=reference.duration_seconds,
            source_excerpts=(reference.transcript,) if reference.transcript else (),
            source_titles=(reference.collection_title,)
            if reference.collection_title
            else (),
            candidate_origin="story_line_route",
        )
        for reference in session.references
    )
    if not candidates:
        raise ValueError("No reference recordings are available for this character.")

    def resolve(
        plan: VoicePlan,
        group: VoiceGroup,
        source_id: str,
        *,
        for_cloning: bool,
        cancel_event: Cancellation | None = None,
    ) -> tuple[VoicePlan, VoiceGroup]:
        selected = group.candidates_by_source.get(source_id)
        if selected is None:
            raise ValueError("The selected game reference is unavailable")
        manifest = prepare(source_id, for_cloning, cancel_event)
        prepared = narrator_preview_plan(
            settings,
            manifest,
            source_id,
            group.sample_text,
            reference_transcript=selected.reference_transcript,
        )
        actual = prepared.groups[0].candidates[0]
        if for_cloning:
            duration_reason = cloning_duration_rejection_reason(
                plan.synthesis_backend, actual.first_reference_duration_seconds
            )
            if duration_reason:
                raise ValueError(duration_reason)
        checked = replace(
            selected,
            source_speaker=actual.source_speaker,
            reference_sha256s=actual.reference_sha256s,
            first_reference_duration_seconds=actual.first_reference_duration_seconds,
        )
        group = replace(
            group,
            source_id=source_id,
            source_character=checked.source_character,
            source_speaker=checked.source_speaker,
            reference_sha256s=checked.reference_sha256s,
            candidates=(checked,),
            candidate_inventory=(),
        )
        return replace(
            plan,
            voice_manifest=prepared.voice_manifest,
            voice_manifest_sha256=prepared.voice_manifest_sha256,
            catalog=prepared.catalog,
            groups=(group,),
            deferred_reference=None,
        ), group

    return replace(
        _preview_plan(
            settings,
            None,
            session.identity,
            text,
            _default_audition_reference(candidates),
            candidates,
        ),
        deferred_reference=resolve,
    )


def merge_voice_plans(primary: VoicePlan, *others: VoicePlan) -> VoicePlan:
    """Combine one donor's audition recordings without opening their manifests.

    Candidate ids belong to the combined inventory; resolving a selection returns
    its original manifest and source id for playback, synthesis and persistence.
    """
    plans = (primary, *others)
    reserved_ids = {
        candidate.source_id
        for plan in plans
        for candidate in (
            *plan.groups[0].candidates,
            *plan.groups[0].candidate_inventory,
        )
    }
    candidates: list[VoiceCandidate] = []
    origins: dict[str, tuple[VoicePlan, VoiceGroup, str]] = {}
    transcripts: dict[str, set[str]] = {}

    for plan_index, plan in enumerate(plans):
        group = plan.groups[0]
        for candidate in group.candidates_by_source.values():
            transcript = " ".join((candidate.reference_transcript or "").split())
            duplicate = None
            for index, existing in enumerate(candidates if plan_index else ()):
                previous_plan, _group, original_id = origins[existing.source_id]
                known_transcripts = transcripts[existing.source_id]
                if (
                    transcript
                    and known_transcripts
                    and transcript not in known_transcripts
                ):
                    continue
                same_origin = (
                    previous_plan is plan and original_id == candidate.source_id
                )
                same_audio = bool(candidate.reference_sha256s) and (
                    existing.reference_sha256s == candidate.reference_sha256s
                )
                same_game_reference = (
                    (
                        previous_plan.deferred_reference is not None
                        or plan.deferred_reference is not None
                    )
                    and not (existing.reference_sha256s and candidate.reference_sha256s)
                    and bool(candidate.source_bank)
                    and candidate.source_bank == existing.source_bank
                    and bool(candidate.source_line_ids)
                    and sorted(candidate.source_line_ids)
                    == sorted(existing.source_line_ids)
                )
                if same_origin or same_audio or same_game_reference:
                    # The library copy can predate subtitle or source metadata.
                    # Recover the cue without treating its text as verified speech.
                    if (
                        candidate.candidate_origin != "saved"
                        and candidate.source_excerpts
                        and candidate.source_bank
                        and candidate.source_line_ids
                        and existing.source_bank in (None, candidate.source_bank)
                        and existing.source_line_ids in ((), candidate.source_line_ids)
                        and existing.source_excerpts in ((), candidate.source_excerpts)
                    ):
                        existing = replace(
                            existing,
                            source_excerpts=candidate.source_excerpts,
                            source_bank=candidate.source_bank,
                            source_line_ids=candidate.source_line_ids,
                        )
                        candidates[index] = existing
                    # The imported WAV can arrive before its exact game transcript.
                    # Keep the original route and any explicitly chosen text (even
                    # an empty string). A saved voice is a separate user decision.
                    if (
                        transcript
                        and existing.reference_transcript is None
                        and existing.candidate_origin != "saved"
                        and (same_audio or same_game_reference)
                    ):
                        candidates[index] = replace(
                            existing,
                            reference_transcript=candidate.reference_transcript,
                        )
                    duplicate = existing.source_id
                    break
            if duplicate is not None:
                if transcript:
                    transcripts[duplicate].add(transcript)
                continue
            source_id = candidate.source_id
            if source_id in origins:
                suffix = len(candidates)
                source_id = f"merged:{suffix}:{candidate.source_id}"
                while source_id in reserved_ids:
                    suffix += 1
                    source_id = f"merged:{suffix}:{candidate.source_id}"
            reserved_ids.add(source_id)
            origins[source_id] = plan, group, candidate.source_id
            transcripts[source_id] = {transcript} if transcript else set()
            candidates.append(replace(candidate, source_id=source_id))

    if candidates == list(primary.groups[0].candidates_by_source.values()):
        return primary

    def resolve(
        plan: VoicePlan,
        group: VoiceGroup,
        source_id: str,
        *,
        for_cloning: bool,
        cancel_event: Cancellation | None = None,
    ) -> tuple[VoicePlan, VoiceGroup]:
        original_plan, original_group, original_id = origins[source_id]
        selected = replace(group.candidates_by_source[source_id], source_id=original_id)
        selected_group = replace(
            original_group,
            sample_text=group.sample_text,
            source_id=original_id,
            source_character=selected.source_character,
            source_speaker=selected.source_speaker,
            reference_sha256s=selected.reference_sha256s,
            candidates=(selected,),
            candidate_inventory=(),
        )
        if original_plan.deferred_reference is not None:
            return original_plan.deferred_reference(
                original_plan,
                selected_group,
                original_id,
                for_cloning=for_cloning,
                cancel_event=cancel_event,
            )
        return replace(original_plan, groups=(selected_group,)), selected_group

    inventory = tuple(candidates)
    return replace(
        primary,
        groups=(
            replace(
                primary.groups[0], candidates=inventory, candidate_inventory=inventory
            ),
        ),
        deferred_reference=resolve,
    )


def _default_audition_reference(candidates: Sequence[VoiceCandidate]) -> VoiceCandidate:
    eligible = [
        candidate
        for candidate in candidates
        if automatic_voice_reference_is_eligible(
            candidate_origin=candidate.candidate_origin,
            source_bank=candidate.source_bank,
            source_line_ids=candidate.source_line_ids,
            duration_seconds=(
                candidate.reference_duration_seconds
                if candidate.reference_sha256s
                else None
            ),
        )
    ]
    return next(
        (
            candidate
            for candidate in eligible
            if is_playable_main_voice_source(
                candidate.source_bank, candidate.source_line_ids
            )
        ),
        (eligible or candidates)[0],
    )


def _preview_plan(
    settings: AppSettings,
    catalog: VoiceCatalog | None,
    identity: str,
    text: str,
    candidate: VoiceCandidate,
    inventory: tuple[VoiceCandidate, ...] = (),
) -> VoicePlan:
    source_id = candidate.source_id
    preset = source_id.startswith("preset:")
    controls = hashlib.sha256(
        repr(
            (
                settings.speech_backend,
                settings.effective_tts_model,
                settings.effective_tts_profile,
                settings.speech_backend == "pocket-tts"
                and pocket_model.pocket_model_ready(settings.effective_tts_model),
            )
        ).encode()
    ).hexdigest()
    group = VoiceGroup(
        group_id=identity,
        character="Narrator",
        speakers=("Narrator",),
        portrait=None,
        source_bank=None,
        source_voice_id=None,
        line_ids=(),
        sample_text=text,
        alternate_sample_text=None,
        route="needs-audition",
        source_id=source_id,
        source_character=candidate.source_character,
        source_speaker=candidate.source_speaker,
        reference_sha256s=candidate.reference_sha256s,
        decision_context_sha256=identity,
        control_sha256=controls,
        resolution="player-narrator-choice",
        candidates=inventory or (candidate,),
        candidate_inventory=inventory,
    )
    return VoicePlan(
        job_id="game-narrator",
        created_at="",
        story_index_sha256=identity,
        voice_manifest=str(catalog.manifest) if catalog else None,
        voice_manifest_sha256=catalog.sha256 if catalog else None,
        synthesis_backend=settings.speech_backend,
        synthesis_model=settings.effective_tts_model,
        synthesis_language=settings.effective_tts_language,
        synthesis_profile=settings.effective_tts_profile,
        pocket_voice_cloning=settings.speech_backend == "pocket-tts"
        and pocket_model.pocket_model_ready(settings.effective_tts_model)
        and not preset,
        xtts_terms_accepted=settings.xtts_terms_accepted,
        synthesis_controls_sha256=controls,
        groups=(group,),
        catalog=catalog,
    )


def bind_voice_library_selection(
    settings: AppSettings,
    manifest: str | Path | None,
    source_id: str,
    character: str,
    *,
    root: str | Path | None = None,
    additional_manifest: str | Path | None = None,
    target_character: str = "Narrator",
    rollback: VoiceBindingRollback | None = None,
    reference_transcript: str | None = None,
    source_excerpts: Sequence[str] = (),
    source_line_ids: Sequence[str] = (),
    source_bank: str | None = None,
    expected_reference_sha256s: tuple[str, ...] | None = None,
    plan: VoicePlan | None = None,
) -> AppSettings:
    """Save a role once in the authoritative library, not another manifest."""
    del additional_manifest
    if manifest is None:
        raise ValueError("Choose an available game voice")
    target_character = target_character.strip()
    if not normalize_character_name(target_character):
        raise ValueError("Choose a narrator or character role")
    catalog = voice_catalog_for_manifest(manifest, plan)
    registry = catalog.registry
    selected = registry.resolve_source(source_id)
    if selected is None or not selected.references:
        raise ValueError("Choose an available game voice")
    if expected_reference_sha256s is None:
        expected_reference_sha256s = catalog.published_hashes(selected)
    checked_sha256s = []
    for index, path in enumerate(selected.references, 1):
        try:
            report = analyze_reference_bytes(
                read_voice_reference_bytes(selected, path),
                path=path,
                speech_backend=settings.speech_backend if index == 1 else "",
            )
            if report["objective_preflight"] != "pass":
                raise ValueError(", ".join(report["rejection_reasons"]))
            checked_sha256s.append(report["sha256"])
        except ValueError as error:
            raise ValueError(
                f"Cannot save {character}: reference {index} is unusable ({error}). "
                "Choose another spoken reference."
            ) from error
    if (
        expected_reference_sha256s is not None
        and tuple(checked_sha256s) != expected_reference_sha256s
    ):
        raise ValueError("Selected voice reference changed. Reopen the voice editor.")
    library = VoiceLibrary(root) if root is not None else application_voice_library()
    remember_voice_binding(
        library,
        registry,
        target_character,
        source_id,
        variant_key=library.linked_variant_key(target_character),
        method="manual",
        evidence={"selected_character": character},
        reference_transcript=reference_transcript,
        source_excerpts=source_excerpts,
        source_line_ids=source_line_ids,
        source_bank=source_bank,
        algorithm="voice-picker-v1",
        rollback=rollback,
        expected_reference_sha256s=tuple(checked_sha256s),
    )
    return settings.updated(
        voice_manifest=settings.voice_manifest or str(manifest),
        tts_speaker_wav=(
            None
            if normalize_character_name(target_character) == "narrator"
            else settings.tts_speaker_wav
        ),
    )

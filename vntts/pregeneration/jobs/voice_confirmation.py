"""Use confirmed cast choices across episodes of the same story."""

from collections.abc import Collection, Iterator
from pathlib import Path

from vntts.document_identity import canonical_document_sha256, is_lowercase_sha256
from vntts.pregeneration.jobs.setup import PregenerationJob, PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.versioned_json import read_versioned_json

generation_input_schema_version = 4


def voice_groups(plan: VoicePlan) -> list[dict[str, str]]:
    # control_sha256 includes the synthesis settings and the selected speaker,
    # recording hashes and transcript, including the narrator for fallback roles.
    return [
        {
            "group_id": group.group_id,
            "control_sha256": group.control_sha256,
            "route": group.route,
            "source_id": group.source_id,
        }
        for group in plan.groups
    ]


def voice_input_identity(
    job: PregenerationJob,
    groups: list[dict[str, str]],
    *,
    fish_context_version: object,
    fish_context_sha256: object,
    fish_audio_events: object = 1,
    extra_narrator_sha256: object = None,
    anecdote_speech_version: object = None,
    story_effects_sha256: object = None,
) -> str:
    return canonical_document_sha256(
        {
            "generation_input_schema_version": generation_input_schema_version,
            "job_id": job.job_id,
            "story_index_sha256": job.story_index_sha256,
            "selected_line_ids": job.selected_line_ids,
            **(
                {"story_effects_sha256": story_effects_sha256}
                if story_effects_sha256 is not None
                else {}
            ),
            **(
                {"extra_narrator_sha256": extra_narrator_sha256}
                if extra_narrator_sha256 is not None
                else {}
            ),
            **(
                {"anecdote_speech_version": anecdote_speech_version}
                if anecdote_speech_version is not None
                else {}
            ),
            **(
                {
                    "fish_audio_events": fish_audio_events,
                    "fish_context_version": fish_context_version,
                    "fish_context_sha256": fish_context_sha256,
                }
                if fish_context_version is not None
                else {}
            ),
            "groups": groups,
        }
    )


def confirmation_matches(directory: Path, expected: dict[str, object]) -> bool:
    try:
        receipt = read_versioned_json(
            directory / "voice-confirmation.json",
            schema_version=1,
            document_name="voice confirmation",
        )
    except OSError, ValueError:
        return False
    return receipt.get("confirmed") is True and receipt == expected


def _confirmed_casts(
    store: PregenerationJobStore,
    job: PregenerationJob,
    story_ids: Collection[str],
    *,
    controls: str | None = None,
    covering: bool = False,
) -> Iterator[tuple[PregenerationJob, list[dict[str, str]]]]:
    selected, story = set(job.selected_story_ids), set(story_ids)
    if not selected <= story or (covering and selected == story):
        return
    candidates = []
    for saved in store.catalog.story_jobs(job.catalog_story_index_sha256):
        episodes = set(saved.selected_story_ids)
        if episodes <= story and (not covering or selected < episodes):
            candidates.append(saved.job_id)
    inputs = store.catalog.story_voice_inputs(candidates, controls)
    # Release the catalog read transaction before a caller acts on a candidate.
    # An existing exact match takes precedence over overlapping selections.
    previous = None
    for document, groups in sorted(
        inputs, key=lambda row: row[0]["job_id"] != job.job_id
    ):
        identity = document["identity"]
        if not is_lowercase_sha256(identity) or (
            document["schema_version"] != generation_input_schema_version
        ):
            continue
        job_id = str(document["job_id"])
        directory = store.directory_for(job_id) / f"generation-input-{identity[:16]}"
        if any(
            path.is_symlink() or path.is_junction()
            for path in (directory, directory.parent)
        ):
            continue
        if not confirmation_matches(
            directory,
            {
                "schema_version": 1,
                "confirmed": True,
                "identity": identity,
                "story_index_sha256": document["story_index_sha256"],
                "voice_manifest_sha256": document["voice_manifest_sha256"],
                "queue_sha256": document["queue_sha256"],
                "source_audio_semantic_evidence_sha256": document.get(
                    "source_audio_semantic_evidence_sha256"
                ),
            },
        ):
            continue
        if previous is None or previous.job_id != job_id:
            previous = job if job_id == job.job_id else store.load(job_id)
        if (
            previous.game != job.game
            or previous.provider_id != job.provider_id
            or previous.game_id != job.game_id
        ):
            continue
        if identity == voice_input_identity(
            previous,
            groups,
            fish_context_version=document.get("fish_context_version"),
            fish_context_sha256=document.get("fish_context_sha256"),
            fish_audio_events=document.get("fish_audio_events"),
            extra_narrator_sha256=document.get("extra_narrator_sha256"),
            anecdote_speech_version=document.get("anecdote_speech_version"),
            story_effects_sha256=document.get("story_effects_sha256"),
        ):
            yield previous, groups


def confirmed_covering_jobs(
    store: PregenerationJobStore,
    job: PregenerationJob,
    story_ids: Collection[str],
) -> Iterator[PregenerationJob]:
    """Candidate sources only. Today's voice assignments still need matching."""
    seen = set()
    for previous, _groups in _confirmed_casts(store, job, story_ids, covering=True):
        if previous.job_id not in seen:
            seen.add(previous.job_id)
            yield previous


def unconfirmed_voice_groups(
    store: PregenerationJobStore,
    job: PregenerationJob,
    plan: VoicePlan,
    *,
    story_ids: Collection[str],
) -> frozenset[str] | None:
    """Return pending roles, or None to keep the exact-input confirmation path."""
    pending = {group["group_id"]: group for group in voice_groups(plan)}
    if not pending:
        return None
    confirmed = other_selection = False
    for previous, groups in _confirmed_casts(
        store, job, story_ids, controls=plan.synthesis_controls_sha256
    ):
        confirmed = True
        for group in groups:
            key = group["group_id"]
            if pending.get(key) == group:
                del pending[key]
                other_selection |= previous.job_id != job.job_id
        if not pending:
            return frozenset() if other_selection else None
    return frozenset(pending) if confirmed else None

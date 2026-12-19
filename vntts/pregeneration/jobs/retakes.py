"""Fresh takes for selected live lines, isolated from the saved Stories output."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from vntts import generation_database
from vntts.authoring.generation_lease import GenerationLease
from vntts.authoring.generation_state import load_generation_state_from_snapshot
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.path_safety import contained_regular_file, read_regular_bytes
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationError,
)
from vntts.pregeneration.jobs.failures import (
    FailureReview,
    PreparationFailure,
    ReviewSource,
    load_review_selection,
    store_approved_audio,
)
from vntts.pregeneration.jobs.generation import OfflineGenerationWorker
from vntts.pregeneration.jobs.queue import (
    PregenerationInput,
    load_generation_input_metadata,
)
from vntts.pregeneration.jobs.voices import (
    VoicePlan,
    VoicePlanStore,
    voice_plan_schema_version,
)
from vntts.process_status import process_is_alive


class StoryRetakeError(OfflineGenerationError):
    """The displayed story or the original synthesis settings changed."""


@dataclass(frozen=True)
class RetakeResult:
    saved: frozenset[str]
    cancelled: bool = False


def _saved_plan(source: PregenerationInput, plans: VoicePlanStore) -> VoicePlan:
    metadata = load_generation_input_metadata(source.directory)
    settings = plans.job_store.catalog.plan_settings(str(metadata["job_id"]))
    if (
        settings is None
        or settings["schema_version"] != voice_plan_schema_version
        or settings["synthesis_controls_sha256"]
        != metadata["voice_plan_controls_sha256"]
        or metadata["identity"] != source.identity
        or metadata["queue_sha256"] != source.queue_sha256
        or metadata["voice_manifest_sha256"] != source.voice_manifest_sha256
        or sha256_file(source.voice_manifest) != source.voice_manifest_sha256
    ):
        raise StoryRetakeError("The original voice settings are no longer available.")
    # The materialized manifest already contains the confirmed cast.
    values = dict(settings)
    del values["schema_version"]
    for field in ("pocket_voice_cloning", "xtts_terms_accepted"):
        values[field] = bool(values[field])
    return VoicePlan(**values, groups=())


def _check_cancelled(cancel: Event) -> None:
    if cancel.is_set():
        raise OfflineGenerationCancelled("New takes cancelled")


def generate_story_retakes(
    generator: OfflineGenerationWorker,
    plans: VoicePlanStore,
    sources: tuple[ReviewSource, ...],
    selected: tuple[PreparationFailure, ...],
    cancel: Event,
    *,
    progress: Callable[[str], None],
) -> RetakeResult:
    """Run each batch against its original queue and synthesis settings."""
    resolved: set[str] = set()
    for source in sources:
        rows = tuple(row for row in selected if source.includes(row))
        if not rows:
            continue
        try:
            resolved.update(
                _retake_batch(
                    generator,
                    plans,
                    source.generation_input,
                    rows,
                    cancel,
                    progress=progress,
                )
            )
        except OfflineGenerationCancelled:
            # Each source commits independently. Cancelling a later source
            # cannot roll back earlier replacements.
            return RetakeResult(frozenset(resolved), cancelled=True)
        except OfflineGenerationError, ValueError, OSError:
            if not resolved:
                raise
            # Earlier batches have already committed. Keep them visible.
            logging.getLogger(__name__).exception("Could not finish story retakes")
            break
    return RetakeResult(frozenset(resolved))


def _retake_batch(
    generator: OfflineGenerationWorker,
    plans: VoicePlanStore,
    source: PregenerationInput,
    selected: tuple[PreparationFailure, ...],
    cancel: Event,
    *,
    progress: Callable[[str], None],
) -> frozenset[str]:
    """Keep the original results until the selected new audio passes validation."""
    _check_cancelled(cancel)
    if not selected or any(not row.live_fallback for row in selected):
        raise StoryRetakeError("Selected lines changed. Review them again.")
    review = FailureReview(source, frozenset(row.queue_id for row in selected))
    if not all(review.matches(row) for row in selected):
        raise StoryRetakeError("Selected lines changed. Review them again.")
    plan = _saved_plan(source, plans)
    with TemporaryDirectory(prefix=".retakes-", dir=source.directory.parent) as temp:
        # Keep the original queue, references and manifest. Only the derived output
        # and synthesis cache live under an unregistered temporary parent.
        staged = replace(source, directory=Path(temp) / source.directory.name)
        generator.render_retakes(
            staged,
            plan,
            tuple(row.queue_id for row in selected),
            cancel,
            progress=progress,
        )
        _check_cancelled(cancel)
        progress("Checking new takes...")
        resolved = _publish_retakes(review, staged, selected, cancel)
    if resolved:
        generator.refresh_progress(source)
    return resolved


def _publish_retakes(
    review: FailureReview,
    staged: PregenerationInput,
    selected: tuple[PreparationFailure, ...],
    cancel: Event,
) -> frozenset[str]:
    source, queue = review.source, review.queue
    digest = source.queue_sha256
    if sha256_file(source.queue) != digest:
        raise StoryRetakeError("The story queue changed.")
    staged_state = load_review_selection(
        staged,
        queue,
        frozenset(row.queue_id for row in selected),
        validate_files=True,
    )
    candidates = staged_state["items"]
    assert isinstance(candidates, dict)
    approved = {
        row.queue_id: candidates[row.queue_id]
        for row in selected
        if candidates.get(row.queue_id, {}).get("status") == "approved"
    }
    if not approved:
        return frozenset()

    output = source.output_directory
    path = generation_database.state_path(output)
    with GenerationLease(output, digest, process_checker=process_is_alive) as lease:
        state = load_review_selection(
            source, queue, frozenset(approved), validate_files=False
        )
        items = state["items"]
        controls = state["synthesis_controls"]
        staged_controls = staged_state["synthesis_controls"]
        assert (
            isinstance(items, dict)
            and isinstance(controls, dict)
            and isinstance(staged_controls, dict)
        )
        changes = {}
        expected_controls = {}
        new_controls = {}
        resolved = set()
        for row in selected:
            _check_cancelled(cancel)
            key = row.queue_id
            take = approved.get(key)
            if take is None:
                continue
            previous = items.get(key)
            if not previous or canonical_document_sha256(previous) != row.result_sha256:
                raise StoryRetakeError("Selected lines changed. Review them again.")
            provenance = take["synthesis_provenance_sha256"]
            snapshots = staged_controls[provenance]
            original_key = previous.get("synthesis_provenance_sha256")
            if (
                snapshots != controls.get(original_key)
                or canonical_document_sha256(snapshots) != row.controls_sha256
                or any(
                    previous.get(field) != take.get(field)
                    for field in (
                        "provider",
                        "model",
                        "generation_profile",
                        "voice_character",
                    )
                )
            ):
                raise StoryRetakeError("The original voice or model changed.")
            expected_controls[original_key] = snapshots
            payload = read_regular_bytes(
                contained_regular_file(
                    staged.output_directory, Path(take["path"]), "New story recording"
                )
            )
            relative, _checksum = store_approved_audio(output, payload)
            replacement = {
                **take,
                "path": relative.as_posix(),
                "story_retake": {
                    "schema_version": 1,
                    "queue_sha256": digest,
                    "result_sha256": row.result_sha256,
                    "audio_sha256": take["file_sha256"],
                    "previous_result": previous,
                },
            }
            changes[key] = (row.result_sha256, replacement)
            items[key] = replacement
            controls[provenance] = new_controls[provenance] = snapshots
            resolved.add(row.line_id)
        load_generation_state_from_snapshot(
            path,
            queue,
            digest,
            state_document=state,
            selected_line_ids=frozenset(resolved),
        )
        if (
            sha256_file(source.queue) != digest
            or sha256_file(source.voice_manifest) != source.voice_manifest_sha256
        ):
            raise StoryRetakeError("Story or voice inputs changed.")
        _check_cancelled(cancel)
        lease.assert_owned()
        generation_database.replace_items_if_current(
            path,
            digest,
            changes,
            expected_controls=expected_controls,
            new_controls=new_controls,
        )
        lease.mark_committed()
    return frozenset(resolved)

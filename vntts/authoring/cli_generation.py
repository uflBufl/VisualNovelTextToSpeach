"""Generation, state and bounded-repair command family."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from vntts_artifacts import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
)

from vntts import generation_database
from vntts.authoring.audio_events import FISH_AUDIO_EVENTS_TRANSFORM
from vntts.authoring.bulk_generation import (
    BulkGenerationResult,
    FishBatchPrefetch,
    GenerationProgressEvent,
    GenerationQueueSnapshot,
    _assert_workspace_output_identity,
    audio_event_spoken_projection,
    fish_generation_text,
    is_spoken_queue_item,
    load_generation_state,
    normalize_short_trailing_ellipsis,
    run_bulk_generation,
    sha256_control_path,
)
from vntts.authoring.cli_generation_options import (
    add_failure_repair_arguments,
    add_missing_voice_policy_arguments,
    failure_repair_policy,
    missing_voice_policy,
)
from vntts.authoring.failure_repair import FailureRepairPolicy
from vntts.authoring.generation_failures import (
    generation_failure_repair_plan,
    generation_failure_report,
)
from vntts.authoring.generation_fallback import (
    authorize_live_fallback,
)
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_manifest import (
    GenerationVoiceManifest,
    RetainedVoiceReferences,
)
from vntts.authoring.generation_queue import GenerationQueueIndex
from vntts.authoring.generation_review import review_generation_item
from vntts.authoring.generation_state import LIVE_FALLBACK_REASONS
from vntts.authoring.missing_voice_policy import (
    MissingVoicePolicy,
    generation_voice_ready,
    narrator_fallback_overrides,
)
from vntts.authoring.source_reference_bindings import (
    SourceReferenceBindingError,
    queue_voice_overrides_from_manifest,
)
from vntts.cleanup import temporary_directory
from vntts.cli import print_json
from vntts.document_identity import file_sha256
from vntts.speech.lifecycle import shutdown_speech_backend
from vntts.speech.synthesis import SynthesisCancellation
from vntts.tts_benchmark import create_backend
from vntts.voices import (
    CharacterVoiceRegistry,
    synthesis_character_for_line,
)

if TYPE_CHECKING:
    from vntts.authoring.workspace_voice_runtime import (
        CheckedWorkspaceVoices,
        FailureReferenceRuntimeBinding,
    )

COMMANDS = frozenset(
    {
        "generate",
        "review",
        "live-fallback",
        "status",
        "failure-report",
        "specialist-failure-plan",
        "failure-repair-plan",
        "pending-resolution-plan",
        "pending-regeneration-command",
        "failure-regeneration-plan",
        "failure-regeneration-command",
    }
)


def configure_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    _configure_generate_parser(subparsers)
    _configure_review_parser(subparsers)
    _configure_live_fallback_parser(subparsers)
    _configure_state_parsers(subparsers)
    _configure_regeneration_parsers(subparsers)


def _configure_generate_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    generate = subparsers.add_parser(
        "generate", help="Resume typed device-independent generation from a queue"
    )
    generate.add_argument("--queue", type=Path, required=True)
    generate.add_argument("--expected-queue-sha256", help=argparse.SUPPRESS)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument(
        "--workspace",
        type=Path,
        help="Canonical config-addressed workspace that binds this child run",
    )
    generate.add_argument("--voice-manifest", type=Path, required=True)
    generate.add_argument(
        "--backend",
        required=True,
        choices=(
            "pocket-tts",
            "chatterbox-nano",
            "moss-tts",
            "qwen-tts",
            "fish-s2-pro",
            "zonos3-mini",
            "coqui-xtts",
        ),
    )
    generate.add_argument("--model")
    generate.add_argument("--language")
    generate.add_argument("--accept-xtts-terms", action="store_true")
    generate.add_argument(
        "--cache-directory",
        type=Path,
        help=(
            "Persistent content-addressed synthesis cache; omitted for an "
            "isolated temporary authoring cache"
        ),
    )
    generate.add_argument(
        "--narrator-character",
        default="Narrator",
        help="Manifest character whose first reference voices queue Narrator lines",
    )
    generate.add_argument("--generation-profile")
    generate.add_argument(
        "--speaker-announcements",
        choices=("off", "all-speakers", "narrator-fallback-roles"),
        default="off",
        help=argparse.SUPPRESS,
    )
    add_missing_voice_policy_arguments(generate)
    add_failure_repair_arguments(generate)
    generate.add_argument("--limit", type=int)
    generate.add_argument("--retries", type=int, default=2)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument(
        "--capture-silence-failure",
        type=Path,
        help=(
            "Publish one selected, one-attempt speech-silence rejection as "
            "non-reviewable checksum-bound evidence outside generated output"
        ),
    )
    generate.add_argument("--include-prefer-source", action="store_true")
    generate.add_argument(
        "--approve-validated-audio", action="store_true", help=argparse.SUPPRESS
    )
    generate.add_argument("--character", action="append", dest="characters")
    generate.add_argument(
        "--regenerate-existing",
        action="store_true",
        help=(
            "Re-render existing pending-review outcomes only within an explicit "
            "--character or --queue-id scope; approved/rejected items remain protected"
        ),
    )
    generate.add_argument(
        "--queue-id",
        action="append",
        dest="queue_ids",
        help="Generate only one exact queue ID; repeat for a focused retry",
    )
    generate.add_argument(
        "--audio-event-spoken-projection",
        action="append",
        dest="audio_event_spoken_projection_queue_ids",
        help=(
            "Synthesize only spoken text from this exact mixed audio-event item; "
            "repeat for multiple IDs"
        ),
    )


def _configure_review_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    review = subparsers.add_parser(
        "review", help="Approve or reject one generated queue item"
    )
    review.add_argument("--state", type=Path, required=True)
    review.add_argument("queue_id")
    review.add_argument("decision", choices=("approved", "rejected"))


def _configure_live_fallback_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    live_fallback = subparsers.add_parser(
        "live-fallback",
        help="Authorize exact terminal Pocket live synthesis for one queue item",
    )
    live_fallback.add_argument("--state", type=Path, required=True)
    live_fallback.add_argument("--queue", type=Path, required=True)
    live_fallback.add_argument("queue_id")
    live_fallback.add_argument(
        "--reason", choices=tuple(sorted(LIVE_FALLBACK_REASONS)), required=True
    )
    live_fallback.add_argument("--provider", default="pocket-tts")
    live_fallback.add_argument("--model", required=True)
    live_fallback.add_argument("--generation-profile", default="default")
    live_fallback.add_argument(
        "--evidence-workspace",
        action="append",
        default=[],
        type=Path,
        help=(
            "Bind one immutable failed repair workspace; repeat for "
            "generation_hypotheses_exhausted"
        ),
    )
    live_fallback.add_argument(
        "--evidence-review",
        action="append",
        default=[],
        type=Path,
        help=(
            "Bind one terminal need_different render-hypothesis review; repeat "
            "for generation_hypotheses_exhausted"
        ),
    )


def _configure_state_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    status = subparsers.add_parser("status", help="Inspect resumable generation state")
    status.add_argument("--state", type=Path, required=True)
    status.add_argument("--queue", type=Path)

    failures = subparsers.add_parser(
        "failure-report",
        help="Group failed generation outcomes into stable typed cohorts",
    )
    failures.add_argument("--state", type=Path, required=True)
    failures.add_argument("--queue", type=Path, required=True)

    specialist_failures = subparsers.add_parser(
        "specialist-failure-plan",
        help="Cluster terminal repair failures into checksum-bound next actions",
    )
    specialist_failures.add_argument(
        "--workspace", action="append", type=Path, required=True
    )
    specialist_failures.add_argument("--output", type=Path)

    repairs = subparsers.add_parser(
        "failure-repair-plan",
        help="Plan exact-ID bounded repairs without changing generation state",
    )
    repairs.add_argument("--state", type=Path, required=True)
    repairs.add_argument("--queue", type=Path, required=True)


def _configure_regeneration_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    pending_resolution = subparsers.add_parser(
        "pending-resolution-plan",
        help="Bind cohort-blocked pending WAVs to conservative next actions",
    )
    pending_resolution.add_argument("workspace", type=Path)
    pending_resolution.add_argument(
        "--output",
        type=Path,
        help="Publish the immutable plan without replacing an existing file",
    )

    pending_regeneration = subparsers.add_parser(
        "pending-regeneration-command",
        help="Print one bounded exact-ID command from a current pending plan",
    )
    pending_regeneration.add_argument("workspace", type=Path)
    pending_regeneration.add_argument("plan", type=Path)
    pending_regeneration.add_argument("--batch-index", type=int, required=True)
    pending_regeneration.add_argument("--batch-size", type=int, default=10)

    failure_regeneration = subparsers.add_parser(
        "failure-regeneration-plan",
        help="Bind provenance-unbound failures to exact-ID regeneration",
    )
    failure_regeneration.add_argument("workspace", type=Path)
    failure_regeneration.add_argument("--output", type=Path)

    failure_command = subparsers.add_parser(
        "failure-regeneration-command",
        help="Print one bounded exact-ID command from a current failure plan",
    )
    failure_command.add_argument("workspace", type=Path)
    failure_command.add_argument("plan", type=Path)
    failure_command.add_argument("--batch-index", type=int, required=True)
    failure_command.add_argument("--batch-size", type=int, default=10)


def _load_stable_voice_registry(
    manifest_path: str | Path,
) -> tuple[CharacterVoiceRegistry, GenerationVoiceManifest]:
    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = GenerationVoiceManifest.load(path, strict_utf8=True)
    except OSError as error:
        raise BulkGenerationError(
            f"Unable to read voice manifest {path}: {error}"
        ) from error
    registry = CharacterVoiceRegistry.from_validated_manifest(
        manifest.document, manifest.entries, path
    )
    return registry, manifest


def _workspace_generation_inputs(
    arguments: argparse.Namespace,
    missing_policy: MissingVoicePolicy,
    repair_policy: FailureRepairPolicy,
    voice_manifest: Path,
    projection_ids: tuple[object, ...],
) -> tuple[CheckedWorkspaceVoices, dict[str, str | int]]:
    from vntts.authoring.workbench_contracts import AuthoringWorkbenchError
    from vntts.authoring.workspace_inspection import (
        load_generation_workspace_voices,
        workspace_output_identity,
    )

    try:
        identity = workspace_output_identity(
            Path(arguments.workspace).expanduser().resolve()
        )
        voices = load_generation_workspace_voices(
            arguments.workspace,
            queue=arguments.queue,
            output=arguments.output,
            voice_manifest=voice_manifest,
            backend=arguments.backend,
            model=arguments.model,
            generation_profile=arguments.generation_profile,
            narrator_character=arguments.narrator_character,
            missing_voice_policy=missing_policy,
            failure_repair_policy=repair_policy,
            audio_event_spoken_projection_queue_ids=projection_ids,
        )
        return voices, identity
    except (AuthoringWorkbenchError, OSError) as error:
        raise BulkGenerationError(str(error)) from error


def _queue_voice_overrides(
    manifest: GenerationVoiceManifest,
    index: GenerationQueueIndex,
    runtime_binding: FailureReferenceRuntimeBinding | None,
) -> dict[str, str]:
    try:
        overrides = queue_voice_overrides_from_manifest(
            manifest.document,
            queue_ids=index.ids,
            voices=manifest.entries,
        )
    except SourceReferenceBindingError as error:
        raise BulkGenerationError(str(error)) from error
    if runtime_binding is not None:
        overrides.update(runtime_binding.queue_voice_overrides)
    return overrides


def _add_voice_reference_controls(
    control_files: dict[str, tuple[Path, str]],
    registry: CharacterVoiceRegistry,
    expected_workspace_controls: dict[Path, str] | None,
    retained_references: RetainedVoiceReferences | None,
) -> dict[Path, str]:
    references = {
        path: path.resolve()
        for voice in registry.unique_voices()
        for path in voice.references
    }
    checksums = {}
    for index, reference in enumerate(
        sorted(set(references.values()), key=str),
        start=1,
    ):
        if expected_workspace_controls is None:
            try:
                reference.lstat()
            except FileNotFoundError:
                continue
            reference_sha256 = (
                retained_references.digest(reference)
                if retained_references is not None
                else file_sha256(reference, error_type=BulkGenerationError)
            )
        else:
            # Workspace inputs are rechecked together immediately before startup.
            if reference not in expected_workspace_controls:
                raise BulkGenerationError(
                    f"Workspace voice reference changed: {reference}"
                )
            reference_sha256 = expected_workspace_controls[reference]
        control_files[f"voice_reference:{index:04d}"] = (reference, reference_sha256)
        checksums[reference] = reference_sha256
    if retained_references is not None:
        retained_references.bind(checksums)
    return {
        path: checksums[resolved]
        for path, resolved in references.items()
        if resolved in checksums
    }


def _add_runtime_binding_controls(
    control_files: dict[str, tuple[Path, str]],
    runtime_binding: FailureReferenceRuntimeBinding | None,
) -> None:
    if runtime_binding is None:
        return
    binding_path = runtime_binding.directory / "binding.json"
    control_files["failure_reference_binding"] = (
        binding_path,
        runtime_binding.controls[binding_path],
    )
    for index, path in enumerate(
        sorted(
            (path for path in runtime_binding.controls if path != binding_path), key=str
        ),
        start=1,
    ):
        control_files[f"failure_reference_selected:{index:04d}"] = (
            path,
            runtime_binding.controls[path],
        )


def _generation_control_files(
    arguments: argparse.Namespace,
    registry: CharacterVoiceRegistry,
    runtime_binding: FailureReferenceRuntimeBinding | None,
    expected_workspace_controls: dict[Path, str] | None,
    manifest: GenerationVoiceManifest,
    retained_references: RetainedVoiceReferences | None,
) -> tuple[dict[str, tuple[Path, str]], dict[Path, str]]:
    control_files = {"voice_manifest": (manifest.path, manifest.sha256)}
    reference_checksums = _add_voice_reference_controls(
        control_files, registry, expected_workspace_controls, retained_references
    )
    _add_runtime_binding_controls(control_files, runtime_binding)
    if expected_workspace_controls is not None:
        observed_paths = {path for path, _ in control_files.values()}
        if observed_paths != set(expected_workspace_controls):
            raise BulkGenerationError(
                "Workspace voice control inventory differs from the manifest"
            )
    if arguments.model:
        model_path = Path(arguments.model).expanduser()
        if model_path.exists():
            model_path = model_path.resolve()
            control_files["model_artifact"] = (
                model_path,
                sha256_control_path(model_path),
            )
    return control_files, reference_checksums


def _narrator_reference(
    arguments: argparse.Namespace,
    registry: CharacterVoiceRegistry,
    control_files: dict[str, tuple[Path, str]],
    reference_checksums: Mapping[Path, str],
) -> Path | str | None:
    narrator_voice = registry.resolve(arguments.narrator_character)
    if narrator_voice is not None and generation_voice_ready(
        narrator_voice,
        arguments.backend,
        reference_checksums.__contains__,
        model_name=arguments.model,
    ):
        if not narrator_voice.references:
            return (
                None if arguments.backend == "zonos3-mini" else narrator_voice.speaker
            )
        reference = narrator_voice.references[0]
        control_files[f"narrator_selection:{arguments.narrator_character}"] = (
            reference,
            reference_checksums[reference],
        )
        return reference
    if arguments.backend == "pocket-tts" and narrator_voice is None:
        return "alba"
    if arguments.backend == "zonos3-mini" and narrator_voice is None:
        return None
    if arguments.backend in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}:
        raise BulkGenerationError(
            f"Narrator voice {arguments.narrator_character!r} has no reference"
        )
    return None


def _ready_spoken_item(
    item: VoiceGenerationQueueItem,
    *,
    backend: str,
    model_name: str | None,
    registry: CharacterVoiceRegistry,
    narrator_reference: Path | str | None,
    projection_ids: tuple[object, ...],
    synthesis_overrides: dict[str, str],
    queue_overrides: dict[str, str],
    reference_available: Callable[[Path], bool] = Path.is_file,
) -> bool:
    if not (
        is_spoken_queue_item(item, backend=backend) or item.queue_id in projection_ids
    ):
        return False
    requested = synthesis_character_for_line(item.speaker, item.voice_character)
    character = queue_overrides.get(
        item.queue_id,
        synthesis_overrides.get(requested, requested),
    )
    if character == "Narrator":
        return narrator_reference is not None or backend == "zonos3-mini"
    return generation_voice_ready(
        registry.resolve(character), backend, reference_available, model_name=model_name
    )


def _generation_text_transform(
    backend: str,
    projection_ids: tuple[object, ...],
) -> tuple[Callable[[str], str] | None, str | None]:
    if projection_ids:
        return audio_event_spoken_projection, "audio-event-spoken-projection-v1"
    if backend == "fish-s2-pro":
        return fish_generation_text, FISH_AUDIO_EVENTS_TRANSFORM
    if backend in {"moss-tts", "qwen-tts", "zonos3-mini"}:
        return normalize_short_trailing_ellipsis, "short-trailing-ellipsis-v1"
    return None, None


def _run_bulk_generation(
    arguments: argparse.Namespace,
    backend_factory: Callable[..., object],
    cancellation: SynthesisCancellation,
    startup_progress: object,
    registry: CharacterVoiceRegistry,
    reference_available: Callable[[Path], bool],
    narrator_reference: Path | str | None,
    control_files: dict[str, tuple[Path, str]],
    workspace_output_identity: dict[str, str | int] | None,
    projection_ids: tuple[object, ...],
    synthesis_overrides: dict[str, str],
    queue_overrides: dict[str, str],
    missing_policy: MissingVoicePolicy,
    repair_policy: FailureRepairPolicy,
    progress_callback: Callable[[dict[str, object]], None] | None,
    progress_observer: Callable[[GenerationProgressEvent], None] | None,
    batch_render: bool = False,
    transcribe_fish_batch: Callable[[bytes], str | None] | None = None,
    fish_prefetch: FishBatchPrefetch | None = None,
    *,
    snapshot: GenerationQueueSnapshot,
    manifest: GenerationVoiceManifest,
    fresh_output: bool,
    workspace_voices: CheckedWorkspaceVoices | None = None,
    retained_references: RetainedVoiceReferences | None = None,
) -> BulkGenerationResult:
    ready = partial(
        _ready_spoken_item,
        backend=arguments.backend,
        model_name=arguments.model,
        registry=registry,
        narrator_reference=narrator_reference,
        projection_ids=projection_ids,
        synthesis_overrides=synthesis_overrides,
        queue_overrides=queue_overrides,
        reference_available=reference_available,
    )
    # Stories supplies the exact first group before the isolated worker starts.
    # On resume, wait for the renderer to exclude already completed rows.
    if (
        fresh_output
        and arguments.backend == "fish-s2-pro"
        and arguments.queue_ids
        and fish_prefetch is not None
        and transcribe_fish_batch is not None
        and snapshot.queue.metadata.get("language") == "en"
    ):
        items = [
            item
            for item in snapshot.index.ordered(arguments.queue_ids)
            if item.action == "generate" and ready(item)
        ]
        fish_prefetch.prepare_speech_check(items, cancellation=cancellation)
    cache_context = (
        nullcontext(arguments.cache_directory.expanduser().resolve())
        if arguments.cache_directory is not None
        else temporary_directory()
    )
    with cache_context as cache_directory:
        Path(cache_directory).mkdir(parents=True, exist_ok=True)
        if workspace_voices is not None:
            from vntts.authoring.workbench_contracts import AuthoringWorkbenchError

            try:
                workspace_voices.assert_current()
            except AuthoringWorkbenchError as error:
                raise BulkGenerationError(str(error)) from error
            snapshot.assert_current()
            _assert_workspace_output_identity(
                arguments.output, workspace_output_identity
            )
        backend = backend_factory(
            arguments.backend,
            registry,
            cache_directory,
            model_name=arguments.model,
            language=arguments.language,
            narrator_reference=narrator_reference,
            terms_accepted=arguments.accept_xtts_terms,
            persistent_audio_cache_max_entries=0,
            startup_cancellation=cancellation,
            startup_progress=startup_progress,
        )
        primary_error: BaseException | None = None
        try:
            profile = arguments.generation_profile or getattr(
                backend, "generation_profile", "stable"
            )
            model = str(
                getattr(backend, "model_identity", None)
                or getattr(backend, "model_name", None)
                or arguments.backend
            )
            text_transform, text_transform_id = _generation_text_transform(
                arguments.backend, projection_ids
            )
            return run_bulk_generation(
                snapshot,
                arguments.output,
                backend,
                provider=arguments.backend,
                model=model,
                generation_profile=profile,
                limit=arguments.limit,
                retries=arguments.retries,
                include_prefer_source=arguments.include_prefer_source,
                include_characters=arguments.characters,
                include_queue_ids=arguments.queue_ids,
                regenerate_existing=arguments.regenerate_existing,
                item_filter=ready,
                seed=arguments.seed,
                control_files=control_files,
                voice_manifest=manifest,
                retained_references=retained_references,
                text_transform=text_transform,
                text_transform_id=text_transform_id,
                workspace_output_identity=workspace_output_identity,
                synthesis_character_overrides=synthesis_overrides,
                queue_voice_overrides=queue_overrides,
                missing_voice_policy=missing_policy.to_document(),
                narrator_character=arguments.narrator_character,
                failure_repair_policy=repair_policy.to_document(),
                silence_failure_evidence=arguments.capture_silence_failure,
                audio_event_spoken_projection_queue_ids=projection_ids,
                audio_store_directory=(
                    Path(cache_directory).parent / "audio-store"
                    if arguments.cache_directory is not None
                    else arguments.output.expanduser().resolve().parent / "audio-store"
                ),
                synthesis_cache_policy=(
                    "refresh" if arguments.regenerate_existing else "use"
                ),
                cancellation=cancellation,
                approve_validated_audio=arguments.approve_validated_audio,
                speaker_announcement_mode=arguments.speaker_announcements,
                progress_callback=progress_callback,
                progress_observer=progress_observer,
                batch_render=batch_render,
                transcribe_fish_batch=transcribe_fish_batch,
                fish_prefetch=fish_prefetch,
            )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            shutdown_speech_backend(backend, primary_error=primary_error)


def _preflight_generation_output(output: Path) -> str | None:
    """Return the saved queue digest before opening a renderer, or None for a fresh run."""
    output = output.expanduser()
    try:
        generation_database.require_registered_output(output)
        path = generation_database.state_path(output)
        if not path.is_file():
            return None
        return generation_database.read_progress_queue_sha256(path)
    except (OSError, ValueError) as error:
        raise BulkGenerationError(str(error)) from error


def run_generation(
    arguments: argparse.Namespace,
    *,
    checked_queue: Callable[[], VoiceGenerationQueue | GenerationQueueIndex]
    | None = None,
    retained_references: RetainedVoiceReferences | None = None,
    backend_factory: Callable[..., object] | None = None,
    cancellation: SynthesisCancellation = None,
    startup_progress: object = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    progress_observer: Callable[[GenerationProgressEvent], None] | None = None,
    batch_render: bool = False,
    transcribe_fish_batch: Callable[[bytes], str | None] | None = None,
    fish_prefetch: FishBatchPrefetch | None = None,
) -> BulkGenerationResult:
    saved_sha256 = _preflight_generation_output(arguments.output)
    expected_sha256 = arguments.expected_queue_sha256
    if saved_sha256 is not None and expected_sha256 not in (None, saved_sha256):
        raise BulkGenerationError(
            "Generation queue changed; use a new output directory"
        )
    snapshot = GenerationQueueSnapshot.capture(
        arguments.queue,
        expected_sha256=saved_sha256 if saved_sha256 is not None else expected_sha256,
        checked_queue=checked_queue,
    )
    missing_policy = missing_voice_policy(arguments)
    repair_policy = failure_repair_policy(arguments)
    projection_ids = tuple(arguments.audio_event_spoken_projection_queue_ids or ())
    voice_manifest = arguments.voice_manifest.expanduser().resolve()
    workspace_voices = None
    workspace_output_identity = None
    runtime_binding = None
    expected_controls = None
    if arguments.workspace is None:
        registry, manifest = _load_stable_voice_registry(voice_manifest)
    else:
        workspace_voices, workspace_output_identity = _workspace_generation_inputs(
            arguments, missing_policy, repair_policy, voice_manifest, projection_ids
        )
        manifest = workspace_voices.manifest
        registry = workspace_voices.registry
        runtime_binding = workspace_voices.failure_binding
        if runtime_binding is not None:
            registry = CharacterVoiceRegistry(
                (*registry.unique_voices(), *runtime_binding.voices)
            )
        expected_controls = workspace_voices.control_bindings()
    queue_overrides = _queue_voice_overrides(manifest, snapshot.index, runtime_binding)
    control_files, reference_checksums = _generation_control_files(
        arguments,
        registry,
        runtime_binding,
        expected_controls,
        manifest,
        retained_references,
    )
    narrator_reference = _narrator_reference(
        arguments, registry, control_files, reference_checksums
    )
    synthesis_overrides = narrator_fallback_overrides(
        snapshot.index,
        registry,
        registry.resolve(arguments.narrator_character),
        missing_policy,
        arguments.backend,
        reference_checksums.__contains__,
        model_name=arguments.model,
    )
    return _run_bulk_generation(
        arguments,
        backend_factory or create_backend,
        cancellation,
        startup_progress,
        registry,
        reference_checksums.__contains__,
        narrator_reference,
        control_files,
        workspace_output_identity,
        projection_ids,
        synthesis_overrides,
        queue_overrides,
        missing_policy,
        repair_policy,
        progress_callback,
        progress_observer,
        batch_render,
        transcribe_fish_batch,
        fish_prefetch,
        snapshot=snapshot,
        manifest=manifest,
        workspace_voices=workspace_voices,
        fresh_output=saved_sha256 is None,
        retained_references=retained_references,
    )


def _generate(arguments: argparse.Namespace) -> int:
    result = run_generation(arguments)
    print_json(result.to_dict())
    return 0


def _handle_review(arguments: argparse.Namespace) -> int:
    review_generation_item(arguments.state, arguments.queue_id, arguments.decision)
    print_json(
        {
            "queue_id": arguments.queue_id,
            "decision": arguments.decision,
            "state": str(arguments.state.expanduser().resolve()),
        }
    )
    return 0


def _handle_live_fallback(arguments: argparse.Namespace) -> int:
    decision = authorize_live_fallback(
        arguments.state,
        arguments.queue,
        arguments.queue_id,
        reason=arguments.reason,
        provider=arguments.provider,
        model=arguments.model,
        generation_profile=arguments.generation_profile,
        evidence_workspaces=arguments.evidence_workspace,
        evidence_reviews=arguments.evidence_review,
    )
    print_json(decision)
    return 0


def _handle_status(arguments: argparse.Namespace) -> int:
    state = load_generation_state(arguments.state, arguments.queue)
    items = state.get("items")
    if not isinstance(items, dict) or not all(
        isinstance(queue_id, str) and isinstance(item, dict)
        for queue_id, item in items.items()
    ):
        raise BulkGenerationError("Generation state items are malformed")
    counts: dict[str, int] = {
        "failed": 0,
        "generated": 0,
        "approved": 0,
        "omitted": 0,
    }
    for item in items.values():
        status = item.get("status")
        if isinstance(status, str) and status != "live_fallback":
            counts[status] += 1
    counts["live_fallback"] = sum(
        isinstance(item.get("live_fallback"), dict) for item in items.values()
    )
    print_json(
        {
            **counts,
            "active": state.get("active"),
            "queue_sha256": state["queue_sha256"],
            "schema": state["schema"],
            "state": str(arguments.state.expanduser().resolve()),
        }
    )
    return 0


def _handle_failure_report(arguments: argparse.Namespace) -> int:
    print_json(
        generation_failure_report(arguments.state, arguments.queue), ensure_ascii=False
    )
    return 0


def _handle_specialist_failure_plan(arguments: argparse.Namespace) -> int:
    from vntts.authoring.specialist_failure_plan import (
        build_specialist_failure_plan,
        write_specialist_failure_plan,
    )

    plan = build_specialist_failure_plan(arguments.workspace)
    if arguments.output is not None:
        write_specialist_failure_plan(plan, arguments.output)
    print_json(plan.to_dict(), ensure_ascii=False)
    return 0


def _handle_failure_repair_plan(arguments: argparse.Namespace) -> int:
    print_json(
        generation_failure_repair_plan(arguments.state, arguments.queue),
        ensure_ascii=False,
    )
    return 0


def _handle_pending_resolution_plan(arguments: argparse.Namespace) -> int:
    from vntts.authoring.pending_resolution import (
        build_pending_resolution_plan,
        write_pending_resolution_plan,
    )

    plan = build_pending_resolution_plan(arguments.workspace)
    if arguments.output is not None:
        write_pending_resolution_plan(plan, arguments.output)
    print_json(plan.to_dict(), ensure_ascii=False)
    return 0


def _handle_pending_regeneration_command(arguments: argparse.Namespace) -> int:
    from vntts.authoring.pending_resolution import (
        build_pending_regeneration_command,
        load_pending_resolution_plan,
    )

    command = build_pending_regeneration_command(
        arguments.workspace,
        load_pending_resolution_plan(arguments.plan),
        batch_index=arguments.batch_index,
        batch_size=arguments.batch_size,
    )
    print_json(command.to_dict(), ensure_ascii=False)
    return 0


def _handle_failure_regeneration_plan(arguments: argparse.Namespace) -> int:
    from vntts.authoring.failure_regeneration import (
        build_failure_regeneration_plan,
        write_failure_regeneration_plan,
    )

    plan = build_failure_regeneration_plan(arguments.workspace)
    if arguments.output is not None:
        write_failure_regeneration_plan(plan, arguments.output)
    print_json(plan.to_dict(), ensure_ascii=False)
    return 0


def _handle_failure_regeneration_command(arguments: argparse.Namespace) -> int:
    from vntts.authoring.failure_regeneration import (
        build_failure_regeneration_command,
        load_failure_regeneration_plan,
    )

    command = build_failure_regeneration_command(
        arguments.workspace,
        load_failure_regeneration_plan(arguments.plan),
        batch_index=arguments.batch_index,
        batch_size=arguments.batch_size,
    )
    print_json(command.to_dict(), ensure_ascii=False)
    return 0


COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "generate": _generate,
    "review": _handle_review,
    "live-fallback": _handle_live_fallback,
    "status": _handle_status,
    "failure-report": _handle_failure_report,
    "specialist-failure-plan": _handle_specialist_failure_plan,
    "failure-repair-plan": _handle_failure_repair_plan,
    "pending-resolution-plan": _handle_pending_resolution_plan,
    "pending-regeneration-command": _handle_pending_regeneration_command,
    "failure-regeneration-plan": _handle_failure_regeneration_plan,
    "failure-regeneration-command": _handle_failure_regeneration_command,
}


def handle(arguments: argparse.Namespace) -> int:
    handler = COMMAND_HANDLERS.get(arguments.command)
    if handler is None:
        raise AssertionError(f"Unhandled generation command: {arguments.command}")
    return handler(arguments)


def create_generation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VNTTS offline audio generation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _configure_generate_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = create_generation_parser()
    arguments = parser.parse_args(argv)
    if arguments.workspace is None:
        return _generate(arguments)
    try:
        return _generate(arguments)
    except Exception as error:
        # Workspace commands use the authoring CLI error contract. Keep its
        # other workflows out of player startup and successful generation.
        from vntts.authoring.cli_errors import USER_ERRORS

        if isinstance(error, USER_ERRORS):
            parser.error(str(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())

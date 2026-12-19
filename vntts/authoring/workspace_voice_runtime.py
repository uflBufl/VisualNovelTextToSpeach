"""Validated runtime voice projections for immutable authoring workspaces."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from vntts_artifacts.voice_manifest import VoiceManifestEntry, VoiceManifestError

from vntts.authoring.failure_reference_binding_records import (
    FailureReferenceBindingError,
    FailureReferenceSnapshot,
    load_failure_reference_snapshot,
)
from vntts.authoring.generation_manifest import GenerationVoiceManifest
from vntts.authoring.source_reference_bindings import (
    SourceReferenceBindingError,
    queue_voice_overrides_from_manifest,
)
from vntts.authoring.workbench_contracts import (
    AuthoringWorkbenchError,
    VoiceControl,
    verify_voice_controls,
)
from vntts.authoring.workspace_config import (
    WorkspaceVoiceSnapshot,
    load_workspace_voice_snapshot,
)
from vntts.authoring.workspace_foundation import (
    contained_regular_file,
    require_sha256,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


@dataclass(frozen=True)
class FailureReferenceRuntimeBinding:
    directory: Path
    document: dict[str, object]
    voices: tuple[CharacterVoice, ...]
    queue_voice_overrides: dict[str, str]
    controls: dict[Path, str]


# Preserve the established public workbench pickle and introspection identity.
FailureReferenceRuntimeBinding.__module__ = "vntts.authoring.workbench"


def load_workspace_failure_reference_snapshot(
    directory: str | Path,
    workspace: Mapping[str, object],
    *,
    error_type: type[Exception] = ValueError,
) -> FailureReferenceSnapshot | None:
    config = workspace.get("failure_reference_binding")
    if config is None:
        return None
    if not isinstance(config, dict):
        raise error_type("Failure-reference binding is malformed")
    if config.get("path") != "inputs/failure-reference-binding/binding.json":
        raise error_type("Workspace failure-reference binding path was modified")
    binding_path = contained_regular_file(
        directory,
        config.get("path"),
        "Failure-reference binding",
        error_type=error_type,
    )
    try:
        snapshot = load_failure_reference_snapshot(
            binding_path.parent,
            expected_sha256=require_sha256(
                config.get("sha256"),
                "Failure-reference binding SHA-256",
                error_type=error_type,
            ),
        )
    except FailureReferenceBindingError as error:
        raise error_type(str(error)) from error
    if snapshot.binding.binding_id != config.get("binding_id"):
        raise error_type("Workspace failure-reference binding identity was modified")
    if config.get("controls") != snapshot.inventory(Path(config["path"]).parent):
        raise error_type("Workspace failure-reference control inventory was modified")
    return snapshot


def project_failure_reference_binding(
    snapshot: FailureReferenceSnapshot | None,
) -> FailureReferenceRuntimeBinding | None:
    if snapshot is None:
        return None
    directory = snapshot.binding.directory
    controls = {directory / "binding.json": snapshot.sha256}
    controls.update((item.path, item.sha256) for item in snapshot.selections)
    voices = tuple(
        CharacterVoice(
            character=item.character,
            speaker="failure-reference:" + item.group_id,
            references=(item.path,),
        )
        for item in snapshot.selections
    )
    return FailureReferenceRuntimeBinding(
        directory, snapshot.document, voices, snapshot.overrides, controls
    )


@dataclass(frozen=True)
class WorkspaceVoiceRouting:
    """Voices and exact queue routes from one checked workspace selection."""

    manifest: GenerationVoiceManifest
    catalog: tuple[CharacterVoice, ...]
    registry: CharacterVoiceRegistry
    overrides: dict[str, str]
    failure_binding: FailureReferenceRuntimeBinding | None
    references: dict[Path, str]

    _resolved: dict[str, CharacterVoice | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def resolve(self, character: str) -> CharacterVoice | None:
        # Keep ownership checks local to this projection. Playback, generation
        # and publication check their inputs independently.
        if character not in self._resolved:
            self._resolved[character] = self.registry.resolve(character)
        return self._resolved[character]

    def controls(self) -> dict[Path, str]:
        controls = {self.manifest.path: self.manifest.sha256, **self.references}
        if self.failure_binding is not None:
            controls.update(self.failure_binding.controls)
        return controls

    def reference_sha256(self, path: Path) -> str:
        if self.failure_binding is not None and path in self.failure_binding.controls:
            return self.failure_binding.controls[path]
        return self.references[path]


def load_workspace_voice_routing(
    directory: str | Path,
    workspace: Mapping[str, object],
    *,
    error_type: type[Exception] = ValueError,
) -> WorkspaceVoiceRouting:
    snapshot = load_workspace_voice_snapshot(
        directory, workspace, error_type=error_type
    )
    if snapshot is None:
        raise error_type("Workspace has no voice manifest snapshot")
    return project_voice_routing(directory, workspace, snapshot, error_type=error_type)


@dataclass(frozen=True)
class CheckedWorkspaceVoices:
    """One workspace read owns the parsed catalog and any derived routes."""

    directory: Path
    workspace: Mapping[str, object]
    manifest: GenerationVoiceManifest
    references: dict[Path, str]
    catalog_controls: tuple[VoiceControl, ...]
    repair: FailureReferenceSnapshot | None = None

    @cached_property
    def repair_controls(self) -> tuple[VoiceControl, ...]:
        repair = self.repair
        if repair is None:
            return ()
        return (
            VoiceControl(
                repair.binding.directory / "binding.json",
                repair.sha256,
                repair.signature,
                "Failure-reference binding snapshot",
            ),
            *(
                VoiceControl(
                    item.path,
                    item.sha256,
                    item.signature,
                    "Selected reference snapshot",
                )
                for item in {item.path: item for item in repair.selections}.values()
            ),
        )

    @property
    def controls(self) -> tuple[VoiceControl, ...]:
        return self.catalog_controls + self.repair_controls

    @cached_property
    def failure_binding(self) -> FailureReferenceRuntimeBinding | None:
        return project_failure_reference_binding(self.repair)

    @cached_property
    def registry(self) -> CharacterVoiceRegistry:
        return _workspace_registry(self.manifest, self.references)

    @property
    def versioned_manifest(self) -> GenerationVoiceManifest:
        # Display and historical narrator selection also accept unversioned catalogs.
        if self.manifest.document.get("version") is None:
            raise VoiceManifestError("Voice manifest requires version 2")
        return self.manifest

    def reference_sha256s(self, entry: VoiceManifestEntry) -> list[str]:
        root = self.manifest.path.parent
        return sorted({self.references[root / name] for name in entry.references})

    @cached_property
    def routing(self) -> WorkspaceVoiceRouting:
        return project_voice_routing(
            self.directory, self.workspace, self, error_type=AuthoringWorkbenchError
        )

    def control_bindings(self) -> dict[Path, str]:
        return {control.path: control.digest for control in self.controls}

    def assert_current(self, *, final: bool = True) -> None:
        verify_voice_controls(self.controls, final=final)


def _workspace_registry(
    manifest: GenerationVoiceManifest, references: dict[Path, str]
) -> CharacterVoiceRegistry:
    registry = CharacterVoiceRegistry.from_validated_manifest(
        manifest.document, manifest.entries, manifest.path
    )
    if {
        ref for voice in registry.unique_voices() for ref in voice.references
    } != references.keys():
        raise VoiceManifestError(
            "Workspace voice control inventory does not match the manifest snapshot"
        )
    return registry


def project_voice_routing(
    directory: str | Path,
    workspace: Mapping[str, object],
    snapshot: WorkspaceVoiceSnapshot | CheckedWorkspaceVoices | Path,
    *,
    error_type: type[Exception] = ValueError,
) -> WorkspaceVoiceRouting:
    """Resolve paths once, applying failure overrides after manifest overrides."""
    try:
        if isinstance(snapshot, Path):
            # External readiness has no bound WAV inventory.
            if snapshot.is_symlink():
                raise VoiceManifestError("Voice manifest cannot be a symlink")
            manifest = GenerationVoiceManifest.load(
                snapshot.resolve(), strict_utf8=True, allow_legacy=False
            )
            registry = CharacterVoiceRegistry.from_validated_manifest(
                manifest.document, manifest.entries, manifest.path
            )
            references: dict[Path, str] = {}
        elif isinstance(snapshot, CheckedWorkspaceVoices):
            manifest = snapshot.versioned_manifest
            registry = snapshot.registry
            references = snapshot.references
        else:
            manifest = GenerationVoiceManifest.from_snapshot(
                snapshot.path,
                snapshot.payload,
                snapshot.sha256,
                strict_utf8=True,
                allow_legacy=False,
            )
            references = snapshot.references
            registry = _workspace_registry(manifest, references)
        overrides = queue_voice_overrides_from_manifest(
            manifest.document, voices=manifest.entries
        )
    except (SourceReferenceBindingError, VoiceManifestError, OSError) as error:
        raise error_type(f"Unable to load voice manifest: {error}") from error
    catalog = registry.unique_voices()
    binding = (
        snapshot.failure_binding
        if isinstance(snapshot, CheckedWorkspaceVoices)
        else project_failure_reference_binding(
            load_workspace_failure_reference_snapshot(
                directory, workspace, error_type=error_type
            )
        )
    )
    if binding is not None:
        try:
            registry = CharacterVoiceRegistry((*catalog, *binding.voices))
        except VoiceManifestError as error:
            raise error_type(str(error)) from error
        overrides.update(binding.queue_voice_overrides)
    return WorkspaceVoiceRouting(
        manifest, catalog, registry, overrides, binding, references
    )


__all__ = [
    "CheckedWorkspaceVoices",
    "FailureReferenceRuntimeBinding",
    "load_workspace_failure_reference_snapshot",
    "WorkspaceVoiceRouting",
    "load_workspace_voice_routing",
    "project_voice_routing",
]

"""Validated runtime voice projections for immutable authoring workspaces."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from vntts_artifacts.voice_manifest import VoiceManifestError

from vntts.authoring.failure_reference_binding_records import (
    FailureReferenceBindingError,
    load_failure_reference_binding_document,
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
    contained_path,
    read_regular_file,
    safe_relative_path,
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


def load_failure_reference_runtime_binding(
    directory: str | Path,
    workspace: Mapping[str, object],
    *,
    error_type: type[Exception] = ValueError,
) -> FailureReferenceRuntimeBinding | None:
    """Load the exact synthetic voices bound to failed queue items."""
    config = workspace.get("failure_reference_binding")
    if config is None:
        return None
    if not isinstance(config, dict):
        raise error_type("Failure-reference binding is malformed")
    binding_path = contained_path(
        directory,
        safe_relative_path(
            config["path"], "Failure-reference binding", error_type=error_type
        ),
        "Failure-reference binding",
        error_type=error_type,
    )
    try:
        document = load_failure_reference_binding_document(binding_path.parent)
    except FailureReferenceBindingError as error:
        raise error_type(str(error)) from error
    controls = {
        binding_path: _text(
            config.get("sha256"),
            "Failure-reference binding SHA-256",
            error_type=error_type,
        )
    }
    voices = []
    groups = _object_list(
        document.get("groups"), "Failure-reference groups", error_type=error_type
    )
    config_controls = _object_list(
        config.get("controls"), "Selected references", error_type=error_type
    )
    for group, control in zip(groups, config_controls, strict=True):
        reference = contained_path(
            directory,
            safe_relative_path(
                _text(
                    control.get("path"),
                    "Selected reference path",
                    error_type=error_type,
                ),
                "Selected reference",
                error_type=error_type,
            ),
            "Selected reference",
            error_type=error_type,
        )
        reference_sha256 = _text(
            control.get("sha256"),
            "Selected reference SHA-256",
            error_type=error_type,
        )
        _read_bound_bytes(
            reference,
            reference_sha256,
            "Selected reference",
            error_type=error_type,
        )
        controls[reference] = reference_sha256
        voices.append(
            CharacterVoice(
                character=_text(
                    group.get("voice_character"),
                    "Failure-reference voice character",
                    error_type=error_type,
                ),
                speaker=(
                    "failure-reference:"
                    + _text(
                        group.get("group_id"),
                        "Failure-reference group ID",
                        error_type=error_type,
                    )
                ),
                references=(reference,),
            )
        )
    return FailureReferenceRuntimeBinding(
        binding_path.parent,
        document,
        tuple(voices),
        _text_mapping(
            document.get("queue_voice_overrides"),
            "Failure-reference queue voice overrides",
            error_type=error_type,
        ),
        controls,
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
    controls: tuple[VoiceControl, ...]

    @cached_property
    def registry(self) -> CharacterVoiceRegistry:
        return _workspace_registry(self.manifest, self.references)

    @cached_property
    def routing(self) -> WorkspaceVoiceRouting:
        return project_voice_routing(
            self.directory, self.workspace, self, error_type=AuthoringWorkbenchError
        )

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
            manifest = snapshot.manifest
            # Input validation accepts older unversioned catalogs for display.
            if manifest.document.get("version") is None:
                raise VoiceManifestError("Voice manifest requires version 2")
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
    binding = load_failure_reference_runtime_binding(
        directory, workspace, error_type=error_type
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


def _read_bound_bytes(
    path: str | Path,
    expected_sha256: str,
    label: str,
    *,
    error_type: type[Exception],
) -> bytes:
    payload = read_regular_file(path, label, error_type=error_type)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise error_type(f"{label} was modified")
    return payload


def _object_list(
    value: object, label: str, *, error_type: type[Exception] = ValueError
) -> list[dict[str, object]]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise error_type(f"{label} are invalid")
    return value


def _text(
    value: object, label: str, *, error_type: type[Exception] = ValueError
) -> str:
    if not isinstance(value, str) or not value:
        raise error_type(f"{label} is invalid")
    return value


def _text_mapping(
    value: object, label: str, *, error_type: type[Exception] = ValueError
) -> dict[str, str]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in value.items()
    ):
        raise error_type(f"{label} are invalid")
    return value


__all__ = [
    "CheckedWorkspaceVoices",
    "FailureReferenceRuntimeBinding",
    "load_failure_reference_runtime_binding",
    "WorkspaceVoiceRouting",
    "load_workspace_voice_routing",
    "project_voice_routing",
]

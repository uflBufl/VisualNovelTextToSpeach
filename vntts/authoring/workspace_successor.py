"""Transfer one inactive workspace into an immutable authoring successor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from vntts_artifacts import VoiceGenerationQueue

from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_state import StateItems
from vntts.authoring.workbench_contracts import (
    AuthoringWorkbenchError,
    WorkspaceCreationResult,
)
from vntts.authoring.workspace_authority import (
    load_workspace_authority,
    load_workspace_transfer_inputs,
    validate_workspace_provenance_extensions,
    validate_workspace_state_extensions,
)
from vntts.authoring.workspace_foundation import (
    StagedWavs,
    copy_workspace_tree_snapshot,
    load_json_object,
)
from vntts.authoring.workspace_state import (
    assert_workspace_state_current,
    audit_workspace_recordings,
    load_workspace_transfer_state,
    share_workspace_generation_state,
    shared_workspace_state_reads,
)
from vntts.document_identity import file_sha256
from vntts.path_safety import read_regular_bytes


@dataclass(frozen=True)
class SuccessorBase:
    """Bound metadata. Both publication paths must still audit the recordings."""

    directory: Path
    document: dict[str, object]
    workspace_sha256: str
    workspace_payload: bytes
    queue_payload: bytes
    queue: VoiceGenerationQueue
    state: dict[str, object]
    state_payload: bytes
    state_sha256: str

    @classmethod
    def load(cls, workspace: str | Path, label: str) -> SuccessorBase:
        directory = Path(workspace).expanduser().resolve()
        document, digest, payload = load_workspace_transfer_inputs(directory)
        state = load_workspace_transfer_state(
            directory, document, label, error_type=AuthoringWorkbenchError
        )
        # Capture the queue for copying before creating any output. The
        # destination must bind it to the validated state's queue digest.
        queue_path = directory / "queue.jsonl"
        if queue_path.is_symlink():
            raise AuthoringWorkbenchError("Workspace queue is unsafe")
        try:
            queue_payload = read_regular_bytes(queue_path)
        except OSError as error:
            raise AuthoringWorkbenchError(str(error)) from error
        return cls(directory, document, digest, payload, queue_payload, *state)

    @property
    def queue_sha256(self) -> str:
        return cast(str, self.state["queue_sha256"])

    @property
    def items(self) -> StateItems:
        return cast(StateItems, self.state["items"])

    def projected_state(self) -> dict[str, object]:
        """Successors replace whole rows. Only the two edited maps need copies."""
        return {**self.state, "items": self.items.copy()}

    def _audit(self, destinations: dict[str, StagedWavs], label: str) -> None:
        audit_workspace_recordings(
            self.directory / "generated-audio", self.items, destinations, label=label
        )
        # Nested extension checks may only see the fully audited state, and
        # only within this publication. Never inherit a UI reader's snapshot.
        with shared_workspace_state_reads(fresh=True):
            share_workspace_generation_state(
                self.directory,
                self.document,
                (self.queue, self.state, self.state_payload, self.state_sha256),
            )
            validate_workspace_state_extensions(
                self.directory, self.document, self.state
            )

    def existing_result(
        self,
        destination: Path,
        field: str,
        batch: dict[str, object],
        label: str,
    ) -> WorkspaceCreationResult | None:
        if not destination.exists():
            return None
        # No copy will run, so audit the base here. Reopen the destination
        # independently, even if a UI reader previously opened this workspace.
        try:
            self._audit({}, f"{label} WAV")
        except (BulkGenerationError, OSError, ValueError) as error:
            raise AuthoringWorkbenchError(str(error)) from error
        with shared_workspace_state_reads(fresh=True):
            _, existing, _ = load_workspace_authority(destination)
        if existing.get(field) != batch:
            raise AuthoringWorkbenchError(f"{label} destination conflicts")
        for name, digest in (
            ("workspace.json", self.workspace_sha256),
            ("queue.jsonl", self.queue_sha256),
        ):
            if (
                file_sha256(self.directory / name, error_type=AuthoringWorkbenchError)
                != digest
            ):
                raise AuthoringWorkbenchError(f"{label} base {name} changed")
        assert_workspace_state_current(
            self.directory / "generated-audio",
            self.state,
            self.state_sha256,
            label,
            AuthoringWorkbenchError,
        )
        return WorkspaceCreationResult(destination, False)

    def stage(
        self, staging: Path, input_name: str, label: str
    ) -> tuple[Path, list[tuple[Path, str]]]:
        source = self.directory / "generated-audio"
        workspace_path = self.directory / "workspace.json"
        queue_path = self.directory / "queue.jsonl"
        snapshots = [
            (workspace_path, self.workspace_sha256),
            (source / "generation-state.sqlite3", self.state_sha256),
            (queue_path, self.queue_sha256),
        ]
        for tree_name in ("provenance", "inputs"):
            copy_workspace_tree_snapshot(
                self.directory / tree_name,
                staging / tree_name,
                snapshots,
                error_type=AuthoringWorkbenchError,
            )
        inputs = staging / "inputs" / input_name
        inputs.mkdir(parents=True)
        (inputs / "base-workspace.json").write_bytes(self.workspace_payload)
        (inputs / "base-generation-state.sqlite3").write_bytes(self.state_payload)
        (staging / "queue.jsonl").write_bytes(self.queue_payload)
        output = staging / "generated-audio"
        output.mkdir()
        staged = StagedWavs(output, snapshots, error_type=AuthoringWorkbenchError)
        self._audit(dict.fromkeys(self.items, staged), f"{label} WAV")
        return output, snapshots


def validate_staged_successor(
    staging: Path, workspace: dict[str, object], label: str
) -> None:
    """Each successor extension reads back and audits the persisted state."""
    snapshot = load_json_object(
        staging / "provenance/import.json",
        f"{label} import",
        error_type=AuthoringWorkbenchError,
    )
    with shared_workspace_state_reads(fresh=True):
        validate_workspace_provenance_extensions(staging, workspace, snapshot)

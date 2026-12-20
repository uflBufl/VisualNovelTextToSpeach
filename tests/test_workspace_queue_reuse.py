import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    write_voice_generation_queue,
)

from tests.authoring_fixtures import (
    create_carry_source_workspace,
    create_explicit_fallback_merge_fixture,
    create_outcome_merge_repair,
    create_reviewed_waveform_fixture,
)
from tests.bulk_generation_fixtures import additive_queue_item
from vntts import path_safety
from vntts.authoring import workspace_authority as authority
from vntts.authoring.explicit_fallback_merge import (
    merge_explicit_live_fallbacks,
    validate_explicit_fallback_merge_workspace,
)
from vntts.authoring.queue_extension import publish_additive_generation_queue
from vntts.authoring.reviewed_waveform_publication import (
    create_reviewed_waveform_publication_workspace,
)
from vntts.authoring.workbench import AuthoringWorkbenchError, create_resume_workspace
from vntts.authoring.workspace_state import (
    cached_workspace_generation_state,
    shared_workspace_state_reads,
)


def _stable_workspace(root):
    base, _ = create_reviewed_waveform_fixture(root / "source")
    return create_reviewed_waveform_publication_workspace(
        base, root / "workspaces"
    ).directory


def _direct_workspace(root):
    _, _, repaired, _ = create_outcome_merge_repair(root)
    return repaired.directory


def _fallback_workspace(root):
    base, source, queue_id = create_explicit_fallback_merge_fixture(root)
    return merge_explicit_live_fallbacks(
        base, source, (queue_id,), root / "outputs"
    ).directory


class WorkspaceQueueReuseTests(unittest.TestCase):
    def test_carry_from_stable_extension_still_requires_inactive_source(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        source = _stable_workspace(root)
        imported = next((root / "source" / "imports").glob("legacy-*"))
        for marker, error in (
            (".generation-lease.json", "generation lease"),
            ("unfinished.partial.wav", "partial generation artifact"),
        ):
            with self.subTest(marker=marker):
                path = source / "generated-audio" / marker
                path.touch()
                with self.assertRaisesRegex(AuthoringWorkbenchError, error):
                    create_resume_workspace(
                        imported,
                        root / "resumed",
                        story_index=source / "inputs/story-index.jsonl",
                        voice_manifest=source / "inputs/voice/manifest.json",
                        backend="moss-tts",
                        model="model",
                        generation_profile="stable",
                        narrator_character="Centurion",
                        carry_forward_from=source,
                        carry_forward_characters=("Rhiannon",),
                    )
                path.unlink()

    def test_extensions_validate_one_live_queue_capture(self):
        for create in (_stable_workspace, _direct_workspace, _fallback_workspace):
            with self.subTest(create=create.__name__), TemporaryDirectory() as temp:
                directory = create(Path(temp).resolve())
                path = directory / "queue.jsonl"
                acquire = path_safety.open_regular_candidate
                reads = []

                def track(source, flags):
                    if Path(source) == path:
                        reads.append(source)
                    return acquire(source, flags)

                with (
                    shared_workspace_state_reads(),
                    patch.object(path_safety, "open_regular_candidate", track),
                    patch.object(
                        authority, "reusable_file_signature", return_value=(1,)
                    ),
                ):
                    _, workspace, _ = authority.load_workspace_authority(directory)
                    queue, state, _, _ = cached_workspace_generation_state(
                        directory, workspace
                    )
                self.assertEqual(len(reads), 1)
                self.assertEqual(queue.path, path)
                self.assertEqual(state["queue_sha256"], authority.sha256_file(path))

                path.write_bytes(b"changed")
                with (
                    patch.object(VoiceGenerationQueue, "from_bytes") as parse,
                    self.assertRaisesRegex(AuthoringWorkbenchError, "queue"),
                ):
                    authority.load_workspace_authority(directory)
                parse.assert_not_called()

    def test_explicit_fallback_rechecks_the_queue_for_caller_supplied_state(self):
        with TemporaryDirectory() as temp, shared_workspace_state_reads():
            directory = _fallback_workspace(Path(temp).resolve())
            _, workspace, _ = authority.load_workspace_authority(directory)
            _, state, _, _ = cached_workspace_generation_state(directory, workspace)
            (directory / "queue.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(AuthoringWorkbenchError, "queue changed"):
                validate_explicit_fallback_merge_workspace(
                    directory, workspace, state=state.copy()
                )

    def test_replacement_during_validation_invalidates_the_snapshot(self):
        for create in (_stable_workspace, _direct_workspace):
            with self.subTest(create=create.__name__), TemporaryDirectory() as temp:
                directory = create(Path(temp).resolve())
                path = directory / "queue.jsonl"
                original = path.read_bytes()
                before = path.stat()
                validate = authority.validate_workspace_state_extensions

                def swap(*args, **kwargs):
                    validate(*args, **kwargs)
                    changed = original[:-1] + b" "
                    self.assertNotEqual(original, changed)
                    if create is _stable_workspace:
                        replacement = directory / "replacement"
                        replacement.write_bytes(changed)
                        replacement.replace(path)
                    else:
                        path.write_bytes(changed)
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

                with (
                    nullcontext()
                    if create is _stable_workspace
                    else patch.object(
                        authority, "reusable_file_signature", return_value=None
                    ),
                    patch.object(
                        authority, "validate_workspace_state_extensions", swap
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, "immutable queue"),
                ):
                    authority.load_workspace_authority(directory)

    def test_cached_state_cannot_authorize_a_replaced_queue(self):
        with TemporaryDirectory() as temp, shared_workspace_state_reads():
            directory = _stable_workspace(Path(temp).resolve())
            authority.load_workspace_authority(directory)
            (directory / "queue.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(AuthoringWorkbenchError, "immutable queue"):
                authority.load_workspace_authority(directory)

    def test_metadata_streams_extended_queue_and_checks_its_independent_snapshot(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            fixture, imported, base = create_carry_source_workspace(root)
            with patch.object(VoiceGenerationQueue, "from_bytes") as parse:
                authority.load_workspace_authority(base.directory)
            parse.assert_not_called()
            addition = write_voice_generation_queue(
                root / "addition.jsonl",
                {"game": "Reverse: 1999", "language": "en"},
                [additive_queue_item(8)],
            )
            combined = publish_additive_generation_queue(
                fixture["queue"], addition, root / "combined.jsonl"
            )
            directory = create_resume_workspace(
                imported, root / "extended", generation_queue=combined
            ).directory
            path = directory / "queue.jsonl"
            with (
                patch.object(
                    authority, "sha256_file", wraps=authority.sha256_file
                ) as checksum,
                patch.object(
                    path_safety,
                    "open_regular_candidate",
                    wraps=path_safety.open_regular_candidate,
                ) as opened,
            ):
                _, workspace, _ = authority.load_workspace_authority(directory)
            checksum.assert_any_call(path)
            snapshot = directory / workspace["queue_extension"]["queue_path"]
            original = directory / workspace["queue_extension"]["base_queue_path"]
            reads = [Path(call.args[0]) for call in opened.call_args_list]
            for source in (path, snapshot, original):
                self.assertEqual(reads.count(source), 1, source.name)
            path.write_bytes(fixture["queue"].read_bytes())
            with self.assertRaisesRegex(AuthoringWorkbenchError, "immutable queue"):
                authority.load_workspace_authority(directory)
            path.write_bytes(combined.read_bytes())
            snapshot.write_bytes(fixture["queue"].read_bytes())
            with self.assertRaisesRegex(AuthoringWorkbenchError, "extension snapshot"):
                authority.load_workspace_authority(directory)

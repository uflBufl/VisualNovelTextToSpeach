import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vntts.authoring.workbench_contracts import (
    AuthoringWorkbenchError,
    _OutcomeMergeSources,
)
from vntts.authoring.workspace_foundation import StagedWavs, copy_generation_wavs
from vntts.authoring.workspace_outcome_merge import _overlay_outcome_merge_items


def _outcome_sources(
    source: Path, outcomes: dict[str, tuple[Path, bytes]]
) -> _OutcomeMergeSources:
    sources = _OutcomeMergeSources(items={}, records=[], snapshots=[], audio={})
    for queue_id, (relative, payload) in outcomes.items():
        digest = hashlib.sha256(payload).hexdigest()
        sources.items[queue_id] = (
            {"path": relative.as_posix(), "file_sha256": digest},
            {"queue_id": queue_id, "audio_sha256": digest},
        )
        sources.audio[queue_id] = (source / relative, payload, relative)
    return sources


class WorkspaceAudioPathOwnershipTest(unittest.TestCase):
    def test_new_outcomes_cannot_overwrite_each_other(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            relative = Path("shared.wav")
            staged = StagedWavs(output, [], error_type=AuthoringWorkbenchError)
            sources = _outcome_sources(
                output / "outcomes",
                {"first": (relative, b"first"), "second": (relative, b"second")},
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "collides with 'first'"
            ):
                _overlay_outcome_merge_items({"items": {}}, staged, sources)
            self.assertEqual((output / relative).read_bytes(), b"first")

    def test_outcome_replacement_preserves_shared_wav_until_last_owner_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            output = root / "output"
            original_payload = b"shared audio"
            original_digest = hashlib.sha256(original_payload).hexdigest()
            original_relative = Path("audio") / f"{original_digest}.wav"
            original_wav = base / "generated-audio" / original_relative
            original_wav.parent.mkdir(parents=True)
            original_wav.write_bytes(original_payload)
            items = {
                queue_id: {
                    "path": original_relative.as_posix(),
                    "file_sha256": original_digest,
                }
                for queue_id in ("first", "second")
            }
            target_state = {"items": items}
            staged = copy_generation_wavs(
                base,
                output,
                target_state,
                [],
                "Merged base WAV",
                AuthoringWorkbenchError,
            )

            _overlay_outcome_merge_items(
                target_state,
                staged,
                _outcome_sources(
                    root / "outcome",
                    {"first": (Path("first.wav"), b"first replacement")},
                ),
            )
            self.assertEqual(items["first"]["path"], "first.wav")
            self.assertEqual((output / "first.wav").read_bytes(), b"first replacement")
            self.assertEqual(items["second"]["path"], original_relative.as_posix())
            self.assertEqual(
                (output / original_relative).read_bytes(), original_payload
            )

            _overlay_outcome_merge_items(
                target_state,
                staged,
                _outcome_sources(
                    root / "outcome",
                    {"second": (Path("second.wav"), b"second replacement")},
                ),
            )
            self.assertEqual(items["second"]["path"], "second.wav")
            self.assertEqual(
                (output / "second.wav").read_bytes(), b"second replacement"
            )
            self.assertFalse((output / original_relative).exists())


if __name__ == "__main__":
    unittest.main()

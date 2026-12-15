import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vntts.authoring.workbench_contracts import AuthoringWorkbenchError
from vntts.authoring.workspace_foundation import StagedWavs, copy_generation_wavs


def _replace(staged, queue_id, previous, relative, payload):
    staged.replace(
        queue_id,
        previous,
        relative,
        payload,
        hashlib.sha256(payload).hexdigest(),
        label="Replacement WAV",
    )


class WorkspaceAudioPathOwnershipTest(unittest.TestCase):
    def test_new_outcomes_cannot_overwrite_each_other(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            relative = Path("shared.wav")
            staged = StagedWavs(output, [], error_type=AuthoringWorkbenchError)
            _replace(staged, "first", None, relative, b"first")
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "collides with 'first'"
            ):
                _replace(staged, "second", None, relative, b"second")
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

            _replace(
                staged, "first", items["first"], Path("first.wav"), b"first replacement"
            )
            self.assertEqual((output / "first.wav").read_bytes(), b"first replacement")
            self.assertEqual(items["second"]["path"], original_relative.as_posix())
            self.assertEqual(
                (output / original_relative).read_bytes(), original_payload
            )

            _replace(
                staged,
                "second",
                items["second"],
                Path("second.wav"),
                b"second replacement",
            )
            self.assertEqual(
                (output / "second.wav").read_bytes(), b"second replacement"
            )
            self.assertFalse((output / original_relative).exists())


if __name__ == "__main__":
    unittest.main()

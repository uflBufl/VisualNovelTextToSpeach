import hashlib
import io
import json
import os
import unittest
import wave
from array import array
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.authoring import generation_manifest as manifest
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.path_safety import read_regular_bytes


def pcm_wav(value=8192, sample_count=2400):
    with io.BytesIO() as output:
        with wave.open(output, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24000)
            writer.writeframes(array("h", [value] * sample_count).tobytes())
        return output.getvalue()


class GeneratedWavSnapshotTest(unittest.TestCase):
    def setUp(self):
        manifest._audio_quality_cache.clear()
        manifest._speech_quality_cache.clear()

    def test_legacy_recording_attribution_retains_json_byte_encodings(self):
        for encoding in ("utf-8-sig", "utf-16"):
            with self.subTest(encoding=encoding), TemporaryDirectory() as directory:
                path = Path(directory) / "voices.json"
                payload = '{"voices":[{"character":"Ada","speaker":"marius"}]}'.encode(
                    encoding
                )
                path.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                controls = [
                    {
                        "role": "voice_manifest",
                        "kind": "file",
                        "path": path,
                        "sha256": digest,
                    }
                ]
                for captured in (
                    manifest.generation_voice_manifest(controls, payload),
                    manifest.GenerationVoiceManifest.load(path, expected_sha256=digest),
                ):
                    voices = manifest.snapshot_recorded_voices(
                        controls,
                        captured,
                        backend="pocket-tts",
                        model_name="pocket-tts",
                    )
                    self.assertEqual(voices["ada"]["speaker"], "marius")
                with self.assertRaises(BulkGenerationError):
                    manifest.generation_voice_manifest(
                        controls, payload, require_fallback=True
                    )

    def test_xtts_preset_attribution_is_bound_to_the_generating_model(self):
        from vntts.speech.backends.coqui.models import DEFAULT_XTTS

        with TemporaryDirectory() as directory:
            path = Path(directory) / "voices.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Ada",
                                "speaker": "Ana Florence",
                                "references": [],
                            }
                        ],
                    }
                )
            )
            controls = [
                {
                    "role": "voice_manifest",
                    "kind": "file",
                    "path": path,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            ]
            captured = manifest.GenerationVoiceManifest.load(path)
            self.assertEqual(
                manifest.snapshot_recorded_voices(
                    controls, captured, backend="coqui-xtts", model_name=DEFAULT_XTTS
                ),
                {
                    "ada": {
                        "source_character": "Ada",
                        "speaker": "Ana Florence",
                        "reference_sha256s": [],
                    }
                },
            )
            for backend, model in (
                ("pocket-tts", "pocket-tts"),
                ("coqui-xtts", "custom-model"),
            ):
                with self.subTest(backend=backend, model=model):
                    self.assertEqual(
                        manifest.snapshot_recorded_voices(
                            controls, captured, backend=backend, model_name=model
                        ),
                        {},
                    )

    def test_repeated_quality_checks_hash_each_capture_but_reuse_only_derived_metrics(
        self,
    ):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(pcm_wav())
            result = self.result(path)
            with (
                patch.object(
                    manifest, "read_regular_bytes", wraps=manifest.read_regular_bytes
                ) as capture,
                patch.object(
                    manifest,
                    "inspect_generated_wav_with_samples",
                    wraps=manifest.inspect_generated_wav_with_samples,
                ) as decode,
                patch.object(
                    manifest,
                    "measure_generated_speech_samples",
                    wraps=manifest.measure_generated_speech_samples,
                ) as measure,
            ):
                for version in (1, 1, 2, 2):
                    quality, speech = (
                        manifest.validate_success_file_with_speech_quality(
                            "q", result, path, analysis_version=version
                        )
                    )
                    self.assertEqual(speech.analysis_version, version)
                    self.assertEqual(asdict(quality), result["quality"])
                manifest.validate_success_file("q", result, path)
            self.assertEqual(capture.call_count, 5)
            self.assertEqual(decode.call_count, 2)
            self.assertEqual(measure.call_count, 2)
            for invalid in (True, 0, 3, "2"):
                with (
                    self.subTest(version=invalid),
                    self.assertRaises(BulkGenerationError),
                ):
                    manifest.validate_success_file_with_speech_quality(
                        "q", result, path, analysis_version=invalid
                    )

    def test_repeated_story_audit_rechecks_bytes_without_decoding_again(self):
        recordings = {Path(f"{i}.wav"): pcm_wav(8192 + i) for i in range(768)}
        results = {
            path: {
                "file_sha256": hashlib.sha256(payload).hexdigest(),
                "quality": asdict(manifest.inspect_generated_wav(io.BytesIO(payload))),
            }
            for path, payload in recordings.items()
        }

        def audit():
            for path, result in results.items():
                manifest.validate_success_file_with_speech_quality(
                    path.stem, result, path, analysis_version=2
                )

        with patch.object(manifest, "read_regular_bytes", recordings.__getitem__):
            audit()
            with patch.object(
                manifest,
                "inspect_generated_wav_with_samples",
                side_effect=AssertionError,
            ):
                audit()
                recordings[Path("0.wav")] = pcm_wav(-8192)
                with self.assertRaisesRegex(BulkGenerationError, "checksum mismatch"):
                    audit()

    def test_cached_quality_still_checks_current_bytes_metrics_and_truncation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            payload = pcm_wav()
            path.write_bytes(payload)
            result = self.result(path)
            manifest.validate_success_file("q", result, path)
            saved = path.stat()
            path.write_bytes(pcm_wav(-8192))
            os.utime(path, ns=(saved.st_atime_ns, saved.st_mtime_ns))
            with self.assertRaisesRegex(BulkGenerationError, "checksum mismatch"):
                manifest.validate_success_file("q", result, path)
            result["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(
                manifest,
                "inspect_generated_wav_with_samples",
                wraps=manifest.inspect_generated_wav_with_samples,
            ) as decode:
                manifest.validate_success_file("q", result, path)
                decode.assert_called_once()
            result["quality"]["peak"] = 0.125
            with self.assertRaisesRegex(BulkGenerationError, "quality peak mismatch"):
                manifest.validate_success_file("q", result, path)
            result["quality"]["peak"] = 0.25
            path.write_bytes(payload[:-2])
            os.utime(path, ns=(saved.st_atime_ns, saved.st_mtime_ns))
            result["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(
                BulkGenerationError, "not a readable PCM16 mono WAV"
            ):
                manifest.validate_success_file("q", result, path)

    def result(self, path, **options):
        return {
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "quality": asdict(manifest.inspect_generated_wav(path, **options)),
        }

    def test_trusted_projection_uses_stored_quality_without_reading_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio.wav"
            audio.write_bytes(pcm_wav())
            result = {
                **self.result(audio),
                "status": "approved",
                "review_status": "approved",
                "path": audio.name,
                "line_id": "game:1",
                "text_sha256": "a" * 64,
                "provider": "pocket-tts",
                "model": "pocket-tts",
                "prompt_sha256": "0" * 64,
                "seed": None,
                "synthesis_text_sha256": "b" * 64,
            }
            state = {"queue_sha256": "0" * 64, "items": {"q": result}}
            audio.unlink()
            with patch.object(
                manifest,
                "validate_success_file",
                side_effect=AssertionError("trusted projection read WAV"),
            ):
                entries = manifest.approved_manifest_entries(
                    state, root, validate_files=False
                )
            entry = entries[0]
            self.assertEqual(entry["sample_rate"], result["quality"]["sample_rate"])
            self.assertEqual(entry["sample_count"], result["quality"]["sample_count"])
            self.assertEqual(entry["synthesis_text_sha256"], "b" * 64)
            with self.assertRaises(BulkGenerationError):
                manifest.approved_manifest_entries(state, root)
            result["quality"]["sample_count"] = True
            with self.assertRaisesRegex(BulkGenerationError, "must be an integer"):
                manifest.approved_manifest_entries(state, root, validate_files=False)

    def test_verified_samples_come_from_hashed_bytes_after_path_replacement(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(pcm_wav())
            result = self.result(path)
            original = manifest.inspect_generated_wav_with_samples

            def replace_before_decode(source, **options):
                path.write_bytes(pcm_wav(-8192))
                return original(source, **options)

            with patch.object(
                manifest,
                "inspect_generated_wav_with_samples",
                side_effect=replace_before_decode,
            ):
                quality, samples = manifest.validate_success_file_with_samples(
                    "q", result, path
                )
            self.assertEqual(asdict(quality), result["quality"])
            self.assertEqual(list(samples), [8192] * 2400)
            with self.assertRaisesRegex(BulkGenerationError, "checksum mismatch"):
                manifest.validate_success_file("q", result, path)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_swapped_fifo_is_rejected_before_read_and_valid_file_recovers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            payload = pcm_wav()
            path.write_bytes(payload)
            result = self.result(path)
            original_open = os.open
            descriptors = []
            refused = []

            def swap_before_acquisition(candidate):
                self.assertEqual(candidate, path)
                path.unlink()
                os.mkfifo(path)
                try:
                    return read_regular_bytes(candidate)
                except OSError as error:
                    refused.append(error)
                    raise

            def nonblocking_open(candidate, flags, mode=0o777, *, dir_fd=None):
                self.assertTrue(flags & os.O_NONBLOCK)
                descriptor = original_open(candidate, flags, mode, dir_fd=dir_fd)
                descriptors.append(descriptor)
                return descriptor

            with (
                patch.object(
                    manifest, "read_regular_bytes", side_effect=swap_before_acquisition
                ) as capture,
                patch("vntts.path_safety.os.open", side_effect=nonblocking_open),
            ):
                with self.assertRaisesRegex(
                    BulkGenerationError, "not a regular file"
                ) as caught:
                    manifest.validate_success_file_with_samples("q", result, path)
            capture.assert_called_once_with(path)
            self.assertEqual(len(refused), 1)
            self.assertIs(caught.exception.__cause__, refused[0])
            self.assertEqual(len(descriptors), 1)
            with self.assertRaises(OSError):
                os.fstat(descriptors[0])
            path.unlink()
            path.write_bytes(payload)
            self.assertEqual(
                manifest.validate_success_file("q", result, path).sample_count, 2400
            )

    def test_quality_and_provider_contracts_remain_strict(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "event.wav"
            path.write_bytes(pcm_wav(sample_count=480))
            result = self.result(path, allow_short_audio_event=True)
            with self.assertRaisesRegex(BulkGenerationError, "duration is implausible"):
                manifest.validate_success_file("q", result, path)
            result["provider"] = "original-game-audio-event"
            self.assertEqual(
                manifest.validate_success_file("q", result, path).sample_count, 480
            )
            result.pop("provider")
            with self.assertRaisesRegex(BulkGenerationError, "duration is implausible"):
                manifest.validate_success_file("q", result, path)
            result["provider"] = "original-game-audio-event"
            result["quality"]["channels"] = True
            with self.assertRaisesRegex(
                BulkGenerationError, "quality channels mismatch"
            ):
                manifest.validate_success_file("q", result, path)

    def test_missing_and_bad_pcm_keep_domain_errors(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.wav"
            with self.assertRaisesRegex(BulkGenerationError, "missing"):
                manifest.validate_success_file("q", {}, path)
            for payload in (b"not WAV", pcm_wav()[:-1], pcm_wav()[:-2]):
                with self.subTest(size=len(payload)):
                    path.write_bytes(payload)
                    result = {"file_sha256": hashlib.sha256(payload).hexdigest()}
                    with self.assertRaisesRegex(
                        BulkGenerationError, "not a readable PCM16 mono WAV"
                    ):
                        manifest.validate_success_file("q", result, path)

import copy
import io
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from vntts_artifacts.voice_manifest import write_voice_manifest

from tests.bulk_generation_fixtures import (
    SyntheticRenderer,
    audio_samples,
    queue_item,
    write_queue,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring.bulk_generation import run_bulk_generation
from vntts.authoring.failed_audio import retain_failed_audio
from vntts.authoring.generation_failures import (
    SpeechCheckIncomplete,
    SpeechContentMismatch,
    failure_record,
)
from vntts.authoring.generation_fallback import authorize_live_fallback
from vntts.authoring.generation_lease import BulkGenerationError, GenerationLease
from vntts.authoring.generation_manifest import (
    approved_manifest_entries,
    snapshot_recorded_voices,
)
from vntts.authoring.generation_state import load_generation_state
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.generated_audio import recorded_voice_identity
from vntts.pregeneration.contract import PlannedLiveFallback
from vntts.pregeneration.jobs.failures import (
    ReviewSource,
    accept_preparation_failure,
    accepted_preparation_line_ids,
    inspect_preparation_failures,
    load_preparation_failure_audio,
)
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.process_status import process_is_alive
from vntts.speech.synthesis import SynthesisCompletion


def _inputs(root, extra=()):
    directory = root / "input"
    directory.mkdir()
    item = queue_item(text="First sentence. Another sentence.")
    queue = write_queue(directory / "queue.jsonl", [item, *extra])
    inputs = PregenerationInput(
        identity="a" * 64,
        directory=directory,
        story_index=directory / "story-index.jsonl",
        voice_manifest=directory / "voice-manifest.json",
        queue=queue,
        queue_sha256=sha256_file(queue),
        queue_items=1 + len(extra),
        ready_items=1 + len(extra),
        narrator_fallback_roles=(),
        story_index_sha256="b" * 64,
        voice_manifest_sha256="c" * 64,
        source_audio_semantic_evidence_sha256=None,
    )
    return inputs, item


def _save(inputs, item, result, **metadata):
    replace_generation_state(
        inputs.output_directory / "generation-state.sqlite3",
        {
            "schema": "vntts.authoring-generation-state",
            "schema_version": 1,
            "queue_sha256": inputs.queue_sha256,
            "items": {item["queue_id"]: result},
            **metadata,
        },
    )


def _failure(kind="backend_error", **values):
    return {
        "status": "failed",
        "last_error": "Original provider error",
        "failure": {"schema_version": 1, "kind": kind},
        **values,
    }


def _generated_pause_failure(root, *, speaker="alba", extra=()):
    inputs, item = _inputs(root, extra)
    write_voice_manifest(
        inputs.voice_manifest,
        {
            "version": 2,
            "voices": [
                {
                    "character": "Hero",
                    "speaker": speaker,
                    "aliases": [],
                    "references": [],
                }
            ],
        },
    )
    inputs = replace(inputs, voice_manifest_sha256=sha256_file(inputs.voice_manifest))
    pcm = np.concatenate(
        (audio_samples(), np.zeros(32_000, dtype=np.float32), audio_samples())
    )
    renderer = SyntheticRenderer(pcm=pcm)
    renderer.name = renderer.model_name = "pocket-tts"
    run_bulk_generation(
        inputs.queue,
        inputs.output_directory,
        renderer,
        provider="pocket-tts",
        model="pocket-tts",
        generation_profile="stable",
        retries=0,
        control_files={
            "voice_manifest": (inputs.voice_manifest, inputs.voice_manifest_sha256)
        },
    )
    return inputs, item


class PregenerationFailuresTest(unittest.TestCase):
    def test_missing_state_is_empty(self):
        with TemporaryDirectory() as directory:
            inputs, _item = _inputs(Path(directory))
            self.assertEqual(inspect_preparation_failures(inputs), ())

    def test_measured_silence_uses_rejection_limits_and_exact_queue_text(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            result = _failure("speech_silence")
            result["failure"]["speech_quality"] = {
                "leading_silence_seconds": 0.96,
                "trailing_silence_seconds": 1.04,
                "longest_internal_silence_seconds": 1.68,
                "silence_ratio": 0.64,
            }
            result["failure"]["pause_diagnosis"] = {
                "classification": "sentence_boundary_pause_candidate",
                "threshold_seconds": 0.5,
            }
            _save(inputs, item, result)
            failure = inspect_preparation_failures(inputs)[0]
            self.assertEqual(failure.text, item["text"])
            self.assertEqual(failure.line_id, item["line_id"])
            self.assertEqual(failure.speaker, "Hero")
            self.assertEqual(
                failure.reason,
                "Leading silence (0.96 s), Trailing silence (1.04 s), "
                "Long pause (1.68 s), Silence (64%)",
            )
            self.assertEqual(failure.details, "Original provider error")

    def test_small_threshold_excess_is_not_rounded_away(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            result = _failure("speech_silence")
            result["failure"]["speech_quality"] = {
                "leading_silence_seconds": 0.801,
                "silence_ratio": 0.5001,
            }
            _save(inputs, item, result)
            self.assertEqual(
                inspect_preparation_failures(inputs)[0].reason,
                "Leading silence (0.801 s), Silence (50.01%)",
            )

    def test_other_reasons_preserve_details_and_limits(self):
        for kind, phrase in (
            ("missed_eos_audio_limit", "Possible cutoff"),
            ("reference_unavailable", "Voice reference unavailable"),
            ("interrupted", "Generation interrupted"),
            ("backend_error", "Generation failed"),
            ("speech_silence", "Unexpected silence"),
        ):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                inputs, item = _inputs(Path(directory))
                result = _failure(kind)
                result["failure"]["render"] = {
                    "max_audio_seconds": 30,
                    "max_tokens": 200,
                }
                result["last_error"] = "Provider failed at /private/provider/output.wav"
                _save(inputs, item, result)
                failure = inspect_preparation_failures(inputs)[0]
                self.assertIn(phrase, failure.reason)
                self.assertNotIn("/private", failure.reason)
                self.assertIn(result["last_error"], failure.details)
                self.assertIn('"max_tokens": 200', failure.details)

    def test_legacy_and_explicit_no_audio_are_distinct(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            _save(inputs, item, {"status": "failed", "last_error": "Missing reference"})
            failure = inspect_preparation_failures(inputs)[0]
            self.assertIn("reference", failure.reason)
            self.assertEqual(failure.audio_status, "unavailable")
            _save(inputs, item, _failure(failure_audio={"created": False}))
            self.assertEqual(
                inspect_preparation_failures(inputs)[0].audio_status, "not_created"
            )

    def test_fallback_preserves_failure_but_resolved_outputs_disappear(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            _save(
                inputs,
                item,
                _failure(status="live_fallback", review_status="live_fallback"),
            )
            (fallback,) = inspect_preparation_failures(inputs)
            self.assertTrue(fallback.live_fallback)
            for status, review in (
                ("generated", "pending_review"),
                ("approved", "approved"),
            ):
                _save(inputs, item, _failure(status=status, review_status=review))
                self.assertEqual(inspect_preparation_failures(inputs), ())
            _save(
                inputs,
                item,
                {"status": "live_fallback", "review_status": "live_fallback"},
            )
            self.assertEqual(inspect_preparation_failures(inputs), ())

    def test_cancellation_only_displays_preserved_defect(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            result = _failure("cancelled")
            _save(inputs, item, result)
            self.assertEqual(inspect_preparation_failures(inputs), ())
            result["failure"]["previous_failure"] = _failure("interrupted")
            _save(inputs, item, result)
            (prior,) = inspect_preparation_failures(inputs)
            self.assertIn("interrupted", prior.reason)
            self.assertFalse(prior.live_fallback)

    def test_queue_state_digest_and_presented_identities_must_match(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            _save(inputs, item, _failure())
            with self.assertRaises(ValueError):
                inspect_preparation_failures(replace(inputs, queue_sha256="f" * 64))
            _save(inputs, item, _failure(), queue_sha256="f" * 64)
            with self.assertRaises(ValueError):
                inspect_preparation_failures(inputs)
            for name in ("queue_id", "line_id", "text_sha256", "speaker", "text"):
                _save(inputs, item, _failure(**{name: "wrong"}))
                with self.subTest(field=name), self.assertRaises(ValueError):
                    inspect_preparation_failures(inputs)
            _save(inputs, {**item, "queue_id": "unknown"}, _failure())
            with self.assertRaises(ValueError):
                inspect_preparation_failures(inputs)

    def test_audio_is_read_only_on_play_and_tampering_is_rejected(self):
        with TemporaryDirectory() as directory:
            inputs, item = _inputs(Path(directory))
            inputs.output_directory.mkdir()
            source = inputs.output_directory / "partial.wav"
            payload = io.BytesIO()
            with wave.open(payload, "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                output.writeframes(b"\x00\x01" * 160)
            source.write_bytes(payload.getvalue())
            metadata = retain_failed_audio(
                inputs.output_directory, item["queue_id"], source
            )
            _save(inputs, item, _failure(failure_audio=metadata))
            with patch(
                "vntts.pregeneration.jobs.failures.read_failed_audio",
                side_effect=AssertionError,
            ):
                failure = inspect_preparation_failures(inputs)[0]
            self.assertEqual(failure.audio_status, "available")
            self.assertEqual(
                load_preparation_failure_audio(inputs, failure), payload.getvalue()
            )
            retained = inputs.output_directory / metadata["path"]
            retained.write_bytes(payload.getvalue() + b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_preparation_failure_audio(inputs, failure)
            retained.unlink()
            self.assertEqual(
                inspect_preparation_failures(inputs)[0].audio_status, "unavailable"
            )
            with self.assertRaises(ValueError):
                load_preparation_failure_audio(inputs, failure)
            retained.write_bytes(payload.getvalue())
            _save(inputs, item, {"status": "approved", "review_status": "approved"})
            with self.assertRaises(ValueError):
                load_preparation_failure_audio(inputs, failure)


class PreparationRecordingAcceptanceTest(unittest.TestCase):
    def test_acceptance_preserves_the_exact_selected_voice_instead_of_defaulting_to_narrator(
        self,
    ):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory), speaker="marius")
            failure = inspect_preparation_failures(inputs)[0]
            accept_preparation_failure(inputs, failure)
            state = load_generation_state(
                generation_database.state_path(inputs.output_directory), inputs.queue
            )
            entry = approved_manifest_entries(state, inputs.output_directory)[0]
            voice = recorded_voice_identity(entry)
            self.assertIsNotNone(voice)
            self.assertEqual(voice["speaker"], "marius")
            self.assertEqual(entry["voice_character"], item["voice_character"])

    def test_missing_original_voice_controls_do_not_guess_a_playable_voice(self):
        with TemporaryDirectory() as directory:
            inputs, _item = _generated_pause_failure(Path(directory))
            path = generation_database.state_path(inputs.output_directory)
            state = generation_database.read_state(path)
            state.pop("synthesis_controls")
            generation_database.write_state(path, state)
            failure = inspect_preparation_failures(inputs)[0]
            self.assertFalse(failure.acceptance_available)
            self.assertIn("voice identity", failure.acceptance_reason)
            with self.assertRaisesRegex(ValueError, "voice identity"):
                accept_preparation_failure(inputs, failure)

    def test_terminal_live_fallback_can_be_replaced_by_its_retained_recording(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            failed = generation_database.read_state(state_path)["items"][
                item["queue_id"]
            ]
            authorize_live_fallback(
                state_path,
                inputs.queue,
                item["queue_id"],
                reason="automatic_recovery_exhausted",
                model="pocket-tts",
                planned=PlannedLiveFallback(
                    item["queue_id"],
                    "backend_diagnosis",
                    canonical_document_sha256(failed),
                ),
            )
            failure = inspect_preparation_failures(inputs)[0]
            self.assertTrue(failure.acceptance_available, failure.acceptance_reason)
            accept_preparation_failure(inputs, failure)
            accepted = load_generation_state(state_path, inputs.queue)["items"][
                item["queue_id"]
            ]
            self.assertEqual(accepted["status"], "approved")
            self.assertNotIn("live_fallback", accepted)
            self.assertEqual(
                accepted["accepted_failure"]["previous_result"]["status"],
                "live_fallback",
            )

    def test_cancelled_retry_keeps_the_exact_preceding_completed_failure_reviewable(
        self,
    ):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            state = generation_database.read_state(state_path)
            previous = copy.deepcopy(state["items"][item["queue_id"]])
            cancelled = state["items"][item["queue_id"]]
            cancelled["failure"] = {
                "schema_version": 1,
                "kind": "cancelled",
                "completion": "cancelled",
                "attempt_counted": False,
                "error_type": "CancelledGenerationProcess",
                "text_features": copy.deepcopy(previous["failure"]["text_features"]),
                "previous_failure": previous,
            }
            cancelled["failure_audio"] = {"created": False}
            generation_database.write_state(state_path, state)
            failure = inspect_preparation_failures(inputs)[0]
            self.assertTrue(failure.acceptance_available, failure.acceptance_reason)
            accept_preparation_failure(inputs, failure)
            accepted = load_generation_state(state_path, inputs.queue)["items"][
                item["queue_id"]
            ]
            self.assertEqual(accepted["status"], "approved")
            self.assertEqual(accepted["accepted_failure"]["previous_result"], cancelled)

    def test_legacy_quality_analysis_is_remeasured_when_the_exact_wav_is_accepted(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            state = generation_database.read_state(state_path)
            typed = state["items"][item["queue_id"]]["failure"]
            typed["speech_quality"].pop("analysis_version")
            typed.pop("pause_diagnosis", None)
            typed.pop("completion", None)
            generation_database.write_state(state_path, state)
            failure = inspect_preparation_failures(inputs)[0]
            self.assertTrue(failure.acceptance_available, failure.acceptance_reason)
            accept_preparation_failure(inputs, failure)
            accepted = load_generation_state(state_path, inputs.queue)["items"][
                item["queue_id"]
            ]
            self.assertEqual(accepted["speech_quality"]["analysis_version"], 2)

    def test_accepted_line_ids_require_the_approved_wav_and_review_receipt(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            self.assertEqual(accepted_preparation_line_ids(inputs), frozenset())
            accept_preparation_failure(inputs, inspect_preparation_failures(inputs)[0])
            state_path = generation_database.state_path(inputs.output_directory)
            state = generation_database.read_state(state_path)
            accepted = state["items"][item["queue_id"]]
            accepted["accepted_failure"]["audio_sha256"] = "0" * 64
            generation_database.write_state(state_path, state)
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                accepted_preparation_line_ids(inputs)
            accepted["accepted_failure"]["audio_sha256"] = accepted["file_sha256"]
            generation_database.write_state(state_path, state)
            (inputs.output_directory / accepted["path"]).unlink()
            with self.assertRaises((ValueError, BulkGenerationError)):
                accepted_preparation_line_ids(inputs)

    def test_review_credits_the_intact_recording_beside_a_damaged_receipt(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        inputs, _ = _generated_pause_failure(root, extra=(queue_item("other"),))
        first, second = inspect_preparation_failures(inputs)
        accept_preparation_failure(inputs, first)
        accept_preparation_failure(inputs, second)
        path = generation_database.state_path(inputs.output_directory)
        state = generation_database.read_state(path)
        receipt = state["items"][first.queue_id]["accepted_failure"]
        receipt["audio_sha256"] = "0" * 64
        generation_database.write_state(path, state)

        selected = frozenset({first.line_id, second.line_id})
        with self.assertLogs("vntts.pregeneration.jobs.failures", "WARNING"):
            self.assertEqual(
                ReviewSource(inputs).verified_lines(selected), {second.line_id}
            )
        with self.assertRaisesRegex(ValueError, "receipt changed"):
            accepted_preparation_line_ids(inputs)

    def test_acceptance_preserves_exact_audio_and_failure_and_survives_retry(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            failure = inspect_preparation_failures(inputs)[0]
            self.assertTrue(failure.acceptance_available, failure.acceptance_reason)
            payload = load_preparation_failure_audio(inputs, failure)
            state_path = generation_database.state_path(inputs.output_directory)
            before = generation_database.read_state(state_path)
            original = copy.deepcopy(before["items"][item["queue_id"]])
            historical = inputs.directory / "published-pack.json"
            historical.write_bytes(b"historical pack remains unchanged")
            accept_preparation_failure(inputs, failure)

            state = load_generation_state(state_path, inputs.queue)
            accepted = state["items"][item["queue_id"]]
            self.assertEqual(
                (accepted["status"], accepted["review_status"]),
                ("approved", "approved"),
            )
            self.assertEqual(accepted["accepted_failure"]["previous_result"], original)
            self.assertEqual(
                accepted["accepted_failure"]["result_sha256"], failure.result_sha256
            )
            self.assertEqual(inspect_preparation_failures(inputs), ())
            entries = approved_manifest_entries(state, inputs.output_directory)
            self.assertEqual(entries[0]["audio_sha256"], failure.audio["sha256"])
            (inputs.output_directory / failure.audio["path"]).unlink()
            self.assertEqual(
                (inputs.output_directory / accepted["path"]).read_bytes(), payload
            )
            self.assertEqual(
                accepted_preparation_line_ids(inputs), frozenset({item["line_id"]})
            )
            self.assertEqual(
                historical.read_bytes(), b"historical pack remains unchanged"
            )

            renderer = SyntheticRenderer()
            renderer.name = renderer.model_name = "pocket-tts"
            run_bulk_generation(
                inputs.queue,
                inputs.output_directory,
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="stable",
                retries=0,
            )
            self.assertEqual(renderer.requests, [])
            self.assertEqual(
                load_generation_state(state_path, inputs.queue)["items"][
                    item["queue_id"]
                ],
                accepted,
            )

    def test_completed_text_mismatch_is_reviewable_and_requires_explicit_acceptance(
        self,
    ):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            state = load_generation_state(state_path, inputs.queue)
            result = state["items"][item["queue_id"]]
            text = str(item["text"])
            result["failure"] = failure_record(
                SpeechContentMismatch("Other words entirely.", text),
                text=text,
                completion=SynthesisCompletion.COMPLETE,
            )
            replace_generation_state(state_path, state)
            (failure,) = inspect_preparation_failures(inputs)
            self.assertEqual(failure.reason, "Possible text mismatch")
            self.assertEqual(failure.recognized_speech, "Other words entirely.")
            self.assertTrue(failure.acceptance_available, failure.acceptance_reason)
            self.assertEqual(
                approved_manifest_entries(state, inputs.output_directory), []
            )

            accept_preparation_failure(inputs, failure)
            accepted = load_generation_state(state_path, inputs.queue)
            entries = approved_manifest_entries(accepted, inputs.output_directory)
            self.assertEqual(entries[0]["audio_sha256"], failure.audio["sha256"])

    def test_incomplete_speech_check_has_no_acceptable_transcript(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            state = load_generation_state(state_path, inputs.queue)
            result = state["items"][item["queue_id"]]
            result["failure"] = failure_record(
                SpeechCheckIncomplete("Incomplete transcription"),
                text=item["text"],
                completion=SynthesisCompletion.COMPLETE,
            )
            replace_generation_state(state_path, state)
            (failure,) = inspect_preparation_failures(inputs)
            self.assertEqual(failure.reason, "Speech check incomplete")
            self.assertEqual(failure.recognized_speech, "")
            self.assertFalse(failure.acceptance_available)

    def test_limits_unknown_failures_and_missing_identity_cannot_be_accepted(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            initial = generation_database.read_state(state_path)
            for kind, completion in (
                ("missed_eos_audio_limit", "limited"),
                ("interrupted", None),
                ("backend_error", "complete"),
                ("speech_silence", "limited"),
                ("speech_silence", "cancelled"),
            ):
                with self.subTest(kind=kind, completion=completion):
                    state = copy.deepcopy(initial)
                    typed = state["items"][item["queue_id"]]["failure"]
                    typed["kind"], typed["completion"] = kind, completion
                    generation_database.write_state(state_path, state)
                    failure = inspect_preparation_failures(inputs)[0]
                    self.assertFalse(failure.acceptance_available)
                    with self.assertRaises(ValueError):
                        accept_preparation_failure(inputs, failure)
                    self.assertEqual(generation_database.read_state(state_path), state)
            state = copy.deepcopy(initial)
            state["items"][item["queue_id"]].pop("synthesis_provenance_sha256")
            generation_database.write_state(state_path, state)
            self.assertFalse(
                inspect_preparation_failures(inputs)[0].acceptance_available
            )

    def test_play_and_accept_reuse_the_queue_and_read_only_the_selected_failure(self):
        with TemporaryDirectory() as directory:
            extra = queue_item("other")
            inputs, item = _generated_pause_failure(Path(directory), extra=(extra,))
            path = generation_database.state_path(inputs.output_directory)
            before = generation_database.read_state(path)["items"][extra["queue_id"]]
            with patch(
                "vntts.pregeneration.jobs.failures.snapshot_recorded_voices",
                wraps=snapshot_recorded_voices,
            ) as capture_voices:
                first, second = inspect_preparation_failures(inputs)
            capture_voices.assert_called_once()
            self.assertEqual(
                (first.queue_id, second.queue_id), (item["queue_id"], extra["queue_id"])
            )
            read = generation_database.read_state
            observed = []

            def capture(*args, **kwargs):
                state = read(*args, **kwargs)
                observed.append(set(state["items"]))
                return state

            with (
                patch(
                    "vntts.pregeneration.jobs.queue.load_stable_generation_queue",
                    side_effect=AssertionError,
                ),
                patch.object(generation_database, "read_state", side_effect=capture),
            ):
                audio = load_preparation_failure_audio(inputs, first)
                accept_preparation_failure(inputs, first)
            self.assertEqual(observed, [{first.queue_id}, {first.queue_id}])
            items = read(path)["items"]
            self.assertEqual(items[second.queue_id], before)
            self.assertEqual(
                (inputs.output_directory / items[first.queue_id]["path"]).read_bytes(),
                audio,
            )
            self.assertEqual(inspect_preparation_failures(inputs), (second,))
            observed.clear()
            with patch.object(generation_database, "read_state", side_effect=capture):
                self.assertEqual(
                    accepted_preparation_line_ids(
                        inputs, line_ids=frozenset({second.line_id})
                    ),
                    frozenset(),
                )
                self.assertEqual(
                    accepted_preparation_line_ids(
                        inputs, line_ids=frozenset({first.line_id})
                    ),
                    frozenset({first.line_id}),
                )
            self.assertEqual(observed, [{second.queue_id}, {first.queue_id}])

    def test_checked_queue_and_diagnostic_cannot_be_redirected(self):
        with TemporaryDirectory() as directory:
            inputs, _ = _generated_pause_failure(Path(directory))
            (failure,) = inspect_preparation_failures(inputs)
            queue = inputs.queue.read_bytes()
            inputs.queue.write_bytes(queue + b" ")
            with self.assertRaisesRegex(ValueError, "queue changed"):
                load_preparation_failure_audio(inputs, failure)
            inputs.queue.write_bytes(queue)
            retained = inputs.output_directory / failure.audio["path"]
            target = retained.rename(Path(directory) / "same-audio.wav")
            symlink_or_skip(retained, target)
            for action in (load_preparation_failure_audio, accept_preparation_failure):
                with self.subTest(action=action), self.assertRaises(ValueError):
                    action(inputs, failure)

    def test_changed_voice_controls_before_or_during_acceptance_prevent_publication(
        self,
    ):
        with TemporaryDirectory() as directory:
            inputs, _ = _generated_pause_failure(Path(directory))
            (failure,) = inspect_preparation_failures(inputs)
            path = generation_database.state_path(inputs.output_directory)
            initial = generation_database.read_state(path)
            changed = copy.deepcopy(initial)
            controls = next(iter(changed["synthesis_controls"].values()))
            controls.append(
                {
                    "role": "extra",
                    "kind": "file",
                    "path": "other.wav",
                    "sha256": "d" * 64,
                }
            )
            generation_database.write_state(path, changed)
            with self.assertRaisesRegex(ValueError, "changed"):
                accept_preparation_failure(inputs, failure)
            generation_database.write_state(path, initial)
            commit = generation_database.replace_items_if_current

            def race(*args, **kwargs):
                generation_database.write_state(path, changed)
                return commit(*args, **kwargs)

            with patch.object(
                generation_database, "replace_items_if_current", side_effect=race
            ):
                with self.assertRaisesRegex(ValueError, "controls changed"):
                    accept_preparation_failure(inputs, failure)
            self.assertEqual(generation_database.read_state(path), changed)

    def test_changed_result_queue_or_wav_cannot_be_accepted(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            failure = inspect_preparation_failures(inputs)[0]
            state_path = generation_database.state_path(inputs.output_directory)
            initial = generation_database.read_state(state_path)
            changed = copy.deepcopy(initial)
            changed["items"][item["queue_id"]]["attempts"] += 1
            generation_database.write_state(state_path, changed)
            with self.assertRaisesRegex(ValueError, "changed"):
                accept_preparation_failure(inputs, failure)
            generation_database.write_state(state_path, initial)
            retained = inputs.output_directory / failure.audio["path"]
            payload = retained.read_bytes()
            retained.write_bytes(payload + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                accept_preparation_failure(inputs, failure)
            retained.write_bytes(payload)
            queue_payload = inputs.queue.read_bytes()
            inputs.queue.write_bytes(b" " + queue_payload)
            with self.assertRaisesRegex(ValueError, "queue changed"):
                accept_preparation_failure(inputs, failure)
            self.assertEqual(generation_database.read_state(state_path), initial)

    def test_invalid_and_missing_audio_cannot_be_accepted(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            state_path = generation_database.state_path(inputs.output_directory)
            state = generation_database.read_state(state_path)
            result = state["items"][item["queue_id"]]
            retained = inputs.output_directory / result["failure_audio"]["path"]
            retained.write_bytes(b"invalid WAV")
            result["failure_audio"]["sha256"] = sha256_file(retained)
            generation_database.write_state(state_path, state)
            failure = inspect_preparation_failures(inputs)[0]
            with self.assertRaises(ValueError):
                accept_preparation_failure(inputs, failure)
            retained.unlink()
            failure = inspect_preparation_failures(inputs)[0]
            self.assertFalse(failure.acceptance_available)
            with self.assertRaises(ValueError):
                accept_preparation_failure(inputs, failure)

    def test_generation_lease_and_transaction_cas_prevent_overwriting_new_result(self):
        with TemporaryDirectory() as directory:
            inputs, item = _generated_pause_failure(Path(directory))
            failure = inspect_preparation_failures(inputs)[0]
            state_path = generation_database.state_path(inputs.output_directory)
            initial = generation_database.read_state(state_path)
            with GenerationLease(
                inputs.output_directory,
                inputs.queue_sha256,
                process_checker=process_is_alive,
            ):
                with self.assertRaises(BulkGenerationError):
                    accept_preparation_failure(inputs, failure)

            replace_current = generation_database.replace_items_if_current
            newer = copy.deepcopy(initial)
            # Numeric 1 compares equal to True in a Python dictionary.
            newer["items"][item["queue_id"]]["failure_audio"]["created"] = 1

            def race(*args, **kwargs):
                generation_database.write_state(state_path, newer)
                return replace_current(*args, **kwargs)

            with patch(
                "vntts.pregeneration.jobs.failures.generation_database.replace_items_if_current",
                side_effect=race,
            ):
                with self.assertRaisesRegex(ValueError, "changed"):
                    accept_preparation_failure(inputs, failure)
            self.assertEqual(generation_database.read_state(state_path), newer)


if __name__ == "__main__":
    unittest.main()

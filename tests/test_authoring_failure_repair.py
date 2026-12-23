import unittest
from itertools import combinations

import numpy as np

from vntts.authoring.failure_repair import (
    BOUNDED_SEED_RETRY,
    EDGE_SILENCE_TRIM,
    INLINE_PAUSE_MARKER,
    OFFLINE_FALLBACK_BACKEND,
    SENTENCE_BOUNDARY_SEGMENTATION,
    FailureRepairPolicy,
    FailureRepairPolicyError,
    compress_single_sentence_boundary_silence,
    inline_sentence_pause_prompt,
    render_sentence_segments,
    safe_sentence_segments,
    trim_excess_edge_silence,
)
from vntts.speech.synthesis import (
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)


class AuthoringFailureRepairTest(unittest.TestCase):
    def test_pause_boundaries_preserve_abbreviations_and_reject_long_runs(self):
        for prefix in ("A" * 4096 + "3.", "A." * 4096 + "3."):
            text = prefix + " Next sentence starts here."
            with self.subTest(prefix_length=len(prefix)):
                self.assertEqual(
                    inline_sentence_pause_prompt(text),
                    (prefix + " [pause 0.18s] Next sentence starts here.", 1),
                )
        for prefix in ("Dr.", "Mr.", "A.B.", "Long.A.B.", "2A.B.C.", "éA.B.C."):
            text = prefix + " Next sentence starts here."
            with (
                self.subTest(prefix=prefix),
                self.assertRaisesRegex(ValueError, "requires a sentence boundary"),
            ):
                inline_sentence_pause_prompt(text)

    def test_policy_is_canonical_exact_and_round_trips(self):
        policy = FailureRepairPolicy(
            ("line:b", "line:a"),
            ("line:c",),
            200,
            ("line:d",),
            ("line:e",),
            ("line:f",),
            220,
        )

        self.assertEqual(
            policy.queue_ids,
            ("line:a", "line:b", "line:c", "line:d", "line:e", "line:f"),
        )
        self.assertEqual(policy.strategy_for("line:a"), SENTENCE_BOUNDARY_SEGMENTATION)
        self.assertEqual(policy.strategy_for("line:c"), EDGE_SILENCE_TRIM)
        self.assertEqual(policy.strategy_for("line:d"), BOUNDED_SEED_RETRY)
        self.assertEqual(policy.strategy_for("line:e"), OFFLINE_FALLBACK_BACKEND)
        self.assertEqual(policy.strategy_for("line:f"), INLINE_PAUSE_MARKER)
        self.assertEqual(
            FailureRepairPolicy.from_document(policy.to_document()), policy
        )
        with self.assertRaisesRegex(FailureRepairPolicyError, "two"):
            FailureRepairPolicy(("line:a",), (), 180, ("line:a",))
        with self.assertRaisesRegex(FailureRepairPolicyError, "two"):
            FailureRepairPolicy(
                inline_pause_queue_ids=("line:a",),
                sentence_segment_queue_ids=("line:a",),
            )
        with self.assertRaisesRegex(FailureRepairPolicyError, "requires"):
            FailureRepairPolicy(segment_pause_ms=200)
        with self.assertRaisesRegex(FailureRepairPolicyError, "exactly one"):
            FailureRepairPolicy(inline_pause_queue_ids=("line:a", "line:b"))
        malformed = policy.to_document()
        malformed["sentence_segment_queue_ids"] = "line:a"
        with self.assertRaisesRegex(FailureRepairPolicyError, "JSON lists"):
            FailureRepairPolicy.from_document(malformed)
        legacy = policy.to_document()
        legacy["schema_version"] = 1
        legacy.pop("bounded_seed_retry_queue_ids")
        legacy.pop("offline_fallback_queue_ids")
        legacy.pop("inline_pause_queue_ids")
        legacy.pop("inline_pause_ms")
        self.assertEqual(
            FailureRepairPolicy.from_document(legacy).bounded_seed_retry_queue_ids,
            (),
        )
        for version in (True, 1.0, [], {}):
            malformed_version = dict(legacy)
            malformed_version["schema_version"] = version
            with (
                self.subTest(version=version),
                self.assertRaisesRegex(FailureRepairPolicyError, "malformed"),
            ):
                FailureRepairPolicy.from_document(malformed_version)

    def test_policy_versions_require_json_lists_for_all_strategies(self):
        for policy, version in (
            (FailureRepairPolicy(), 1),
            (FailureRepairPolicy(bounded_seed_retry_queue_ids=("line:b",)), 2),
            (FailureRepairPolicy(offline_fallback_queue_ids=("line:f",)), 3),
            (FailureRepairPolicy(inline_pause_queue_ids=("line:i",)), 4),
        ):
            document = policy.to_document()
            self.assertEqual(document["schema_version"], version)
            self.assertEqual(FailureRepairPolicy.from_document(document), policy)
            for field in document:
                if not field.endswith("queue_ids"):
                    continue
                for value in ("x", {"line:x": False}, None, False, 0, ("line:x",), [1]):
                    with (
                        self.subTest(version=version, field=field, value=value),
                        self.assertRaisesRegex(FailureRepairPolicyError, "JSON lists"),
                    ):
                        FailureRepairPolicy.from_document({**document, field: value})

    def test_all_repair_strategies_are_mutually_exclusive(self):
        fields = (
            "sentence_segment_queue_ids",
            "edge_silence_queue_ids",
            "bounded_seed_retry_queue_ids",
            "offline_fallback_queue_ids",
            "inline_pause_queue_ids",
        )
        for first, second in combinations(fields, 2):
            with (
                self.subTest(first=first, second=second),
                self.assertRaisesRegex(FailureRepairPolicyError, "strategies: line:a$"),
            ):
                FailureRepairPolicy(**{first: ("line:a",), second: ("line:a",)})
        with self.assertRaisesRegex(
            FailureRepairPolicyError, "strategies: line:a, line:z$"
        ):
            FailureRepairPolicy(
                sentence_segment_queue_ids=("line:z", "line:a"),
                edge_silence_queue_ids=("line:z",),
                bounded_seed_retry_queue_ids=("line:a",),
            )

    def test_repair_parameters_reject_nonfinite_values_before_editing(self):
        speech = np.full(800, 0.2, dtype=np.float32)
        pcm = np.concatenate((speech, np.zeros(1_600), speech))
        pcm[1_500] = 0.01
        original = pcm.copy()
        for value in (float("nan"), float("inf"), float("-inf")):
            for field in ("trigger_seconds", "padding_seconds", "silence_dbfs"):
                with self.subTest(repair="edge", field=field, value=value):
                    with self.assertRaises(ValueError):
                        trim_excess_edge_silence(pcm, 1_000, **{field: value})
            for field in (
                "trigger_seconds",
                "target_seconds",
                "silence_dbfs",
                "removal_dbfs",
            ):
                with self.subTest(repair="internal", field=field, value=value):
                    with self.assertRaises(ValueError):
                        compress_single_sentence_boundary_silence(
                            pcm,
                            1_000,
                            "The gate is already open. We should leave before dawn.",
                            **{field: value},
                        )
        np.testing.assert_array_equal(pcm, original)

    def test_inline_pause_prompt_is_exact_and_bounded(self):
        prompt, count = inline_sentence_pause_prompt(
            "What happened? You're hurt.", pause_ms=180
        )

        self.assertEqual(prompt, "What happened? [pause 0.18s] You're hurt.")
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(ValueError, "sentence boundary"):
            inline_sentence_pause_prompt("Only one complete sentence.")
        with self.assertRaisesRegex(ValueError, "50 to 1000"):
            inline_sentence_pause_prompt("First. Second.", pause_ms=10)

    def test_sentence_segments_use_distinct_seeds_and_bounded_pause(self):
        requests = []

        def render(request):
            requests.append(request)
            pcm = np.full(100, len(requests), dtype=np.float32)

            def produce():
                yield SynthesisChunk(pcm, 1_000, 0, 1.0)
                return SynthesisResult(
                    pcm,
                    1_000,
                    SynthesisCompletion.COMPLETE,
                    SynthesisLimits(10, 1.0),
                    SynthesisTiming(1.0, 2.0),
                    SynthesisDiagnostics(
                        "synthetic",
                        "fresh-generation",
                        request.generation_profile,
                        request.seed,
                        1,
                        len(pcm),
                    ),
                )

            return SynthesisChunkStream(produce())

        request = SynthesisRequest("Hero", "Combined", seed=7)
        result = render_sentence_segments(
            render,
            request,
            ("First complete sentence.", "Second complete sentence."),
            pause_ms=180,
        )

        self.assertEqual(
            [value.text for value in requests],
            [
                "First complete sentence.",
                "Second complete sentence.",
            ],
        )
        self.assertEqual([value.seed for value in requests], [7, 8])
        self.assertEqual(len(result.pcm), 380)
        self.assertTrue(np.all(result.pcm[100:280] == 0))
        self.assertEqual(result.diagnostics.seed, 7)
        self.assertEqual(result.diagnostics.sample_count, 380)

    def test_sentence_segments_reject_inner_seed_drift_and_total_limit(self):
        def rendered(request, *, sample_count=100, seed=None):
            pcm = np.ones(sample_count, dtype=np.float32) * 0.2

            def produce():
                yield SynthesisChunk(pcm, 1_000, 0, 1.0)
                return SynthesisResult(
                    pcm,
                    1_000,
                    SynthesisCompletion.COMPLETE,
                    SynthesisLimits(10, 20.0),
                    SynthesisTiming(1.0, 2.0),
                    SynthesisDiagnostics(
                        "synthetic",
                        "fresh-generation",
                        request.generation_profile,
                        request.seed if seed is None else seed,
                        1,
                        len(pcm),
                    ),
                )

            return SynthesisChunkStream(produce())

        request = SynthesisRequest("Hero", "Combined", seed=7)
        with self.assertRaisesRegex(ValueError, "diagnostics"):
            render_sentence_segments(
                lambda value: rendered(value, seed=999),
                request,
                ("First complete sentence.", "Second complete sentence."),
                pause_ms=180,
            )
        limited = render_sentence_segments(
            lambda value: rendered(value, sample_count=11_000),
            request,
            ("First complete sentence.", "Second complete sentence."),
            pause_ms=0,
        )
        self.assertIs(limited.completion, SynthesisCompletion.LIMITED)
        self.assertEqual(limited.limits.max_audio_seconds, 3.0)

        sentences = ("The bell rang. " * 10, "The clock stopped. " * 10)
        complete = render_sentence_segments(
            lambda value: rendered(value, sample_count=11_000),
            SynthesisRequest("Hero", "".join(sentences), seed=7),
            sentences,
            pause_ms=180,
        )
        self.assertIs(complete.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(len(complete.pcm), 22_180)

    def test_sentence_split_requires_complete_substantial_boundaries(self):
        self.assertEqual(
            safe_sentence_segments(
                "The gate is already open. We should leave before dawn."
            ),
            ("The gate is already open.", "We should leave before dawn."),
        )
        self.assertEqual(
            safe_sentence_segments("Mrs. Owen waits beside the gate."),
            ("Mrs. Owen waits beside the gate.",),
        )
        self.assertEqual(
            safe_sentence_segments(
                "As a daughter, she ought to defend her mother. "
                "But she knows Mrs. Owen is right."
            ),
            (
                "As a daughter, she ought to defend her mother.",
                "But she knows Mrs. Owen is right.",
            ),
        )
        self.assertEqual(
            safe_sentence_segments(
                "Dr. Evans waits beside the gate. We should leave before dawn."
            ),
            (
                "Dr. Evans waits beside the gate.",
                "We should leave before dawn.",
            ),
        )
        self.assertEqual(
            safe_sentence_segments(
                "A. D. Owen waits beside the gate. We should leave before dawn."
            ),
            (
                "A. D. Owen waits beside the gate.",
                "We should leave before dawn.",
            ),
        )
        self.assertEqual(
            safe_sentence_segments("Wait here, and listen carefully."),
            ("Wait here, and listen carefully.",),
        )
        self.assertEqual(
            safe_sentence_segments("Stop! Go."),
            ("Stop! Go.",),
        )

    def test_inline_pause_does_not_split_honorific(self):
        prompt, count = inline_sentence_pause_prompt(
            "Mrs. Owen waits beside the gate. We should leave before dawn."
        )

        self.assertEqual(count, 1)
        self.assertEqual(
            prompt,
            "Mrs. Owen waits beside the gate. [pause 0.18s] "
            "We should leave before dawn.",
        )

    def test_edge_trim_removes_only_excess_boundary_silence(self):
        sample_rate = 1_000
        speech = np.full(500, 0.2, dtype=np.float32)
        internal = np.zeros(300, dtype=np.float32)
        samples = np.concatenate(
            (
                np.zeros(1_000, dtype=np.float32),
                speech,
                internal,
                speech,
                np.zeros(900, dtype=np.float32),
            )
        )

        result = trim_excess_edge_silence(samples, sample_rate)

        self.assertEqual(result.leading_trimmed_samples, 920)
        self.assertEqual(result.trailing_trimmed_samples, 820)
        self.assertEqual(len(result.pcm), len(samples) - 1_740)
        self.assertTrue(np.array_equal(result.pcm[580:880], internal))
        self.assertTrue(np.all(result.pcm[:80] == 0))
        self.assertTrue(np.all(result.pcm[-80:] == 0))

    def test_short_edges_and_all_silence_are_not_changed(self):
        short = np.concatenate(
            (
                np.zeros(100, dtype=np.float32),
                np.ones(200, dtype=np.float32) * 0.2,
                np.zeros(100, dtype=np.float32),
            )
        )
        untouched = trim_excess_edge_silence(short, 1_000)
        silent = np.zeros(2_000, dtype=np.float32)
        silent_result = trim_excess_edge_silence(silent, 1_000)

        self.assertEqual(untouched.leading_trimmed_samples, 0)
        self.assertEqual(untouched.trailing_trimmed_samples, 0)
        self.assertTrue(np.array_equal(untouched.pcm, short))
        self.assertTrue(np.array_equal(silent_result.pcm, silent))

        notable = np.concatenate(
            (np.ones(480, dtype=np.float32) * 0.2, np.zeros(640, dtype=np.float32))
        )
        repaired = trim_excess_edge_silence(notable, 1_000, trigger_seconds=0.5)
        self.assertEqual(repaired.trailing_trimmed_samples, 560)

    def test_internal_compression_removes_only_unique_silent_center(self):
        speech = np.full(800, 0.2, dtype=np.float32)
        samples = np.concatenate((speech, np.zeros(1_600), speech))

        result = compress_single_sentence_boundary_silence(
            samples,
            1_000,
            "The gate is already open. We should leave before dawn.",
        )

        self.assertEqual(result.source_span_start_sample, 800)
        self.assertEqual(result.source_span_end_sample, 2_400)
        self.assertEqual(result.removed_start_sample, 1_100)
        self.assertEqual(result.removed_end_sample, 2_100)
        self.assertEqual(result.removed_samples, 1_000)
        self.assertEqual(result.source_pause_seconds, 1.6)
        self.assertEqual(result.repaired_pause_seconds, 0.6)
        self.assertEqual(len(result.pcm), 2_200)
        self.assertTrue(np.all(result.pcm[800:1_400] == 0))
        self.assertTrue(np.array_equal(result.pcm[:800], speech))
        self.assertTrue(np.array_equal(result.pcm[-800:], speech))

    def test_internal_compression_fails_closed_for_ambiguous_audio_or_text(self):
        speech = np.full(800, 0.2, dtype=np.float32)
        one_pause = np.concatenate((speech, np.zeros(1_600), speech))
        with self.assertRaisesRegex(ValueError, "exactly one safe"):
            compress_single_sentence_boundary_silence(
                one_pause,
                1_000,
                "The gate is already open. We should leave before dawn. Stay alert.",
            )

        two_pauses = np.concatenate(
            (speech, np.zeros(1_600), speech, np.zeros(1_600), speech)
        )
        with self.assertRaisesRegex(ValueError, "exactly one notable"):
            compress_single_sentence_boundary_silence(
                two_pauses,
                1_000,
                "The gate is already open. We should leave before dawn.",
            )

        quiet_transient = one_pause.copy()
        quiet_transient[1_500] = 0.01
        with self.assertRaisesRegex(ValueError, "safe removal threshold"):
            compress_single_sentence_boundary_silence(
                quiet_transient,
                1_000,
                "The gate is already open. We should leave before dawn.",
            )


if __name__ == "__main__":
    unittest.main()

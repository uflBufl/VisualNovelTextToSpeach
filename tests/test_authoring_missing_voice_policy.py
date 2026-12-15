import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
)

from vntts.authoring.generation_queue import GenerationQueueIndex
from vntts.authoring.missing_voice_policy import (
    BLOCK_MISSING_VOICE,
    NARRATOR_ALL_UNRESOLVED,
    NARRATOR_ROLES,
    MissingVoicePolicy,
    MissingVoicePolicyError,
    generation_voice_configured,
    narrator_fallback_overrides,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class MissingVoicePolicyTest(unittest.TestCase):
    def test_default_is_explicit_block(self):
        policy = MissingVoicePolicy.from_document(None)

        self.assertEqual(policy.mode, BLOCK_MISSING_VOICE)
        self.assertFalse(policy.applies_to("Hotelier"))
        self.assertEqual(
            policy.to_document(),
            {"schema_version": 1, "mode": "block", "roles": []},
        )

    def test_exact_role_policy_is_normalized_but_not_broadened(self):
        policy = MissingVoicePolicy(NARRATOR_ROLES, ("Poacher II", "Poacher I"))

        self.assertTrue(policy.applies_to("poacher i"))
        self.assertTrue(policy.applies_to("Poacher II"))
        self.assertFalse(policy.applies_to("Poacher"))
        self.assertFalse(policy.applies_to("Narrator"))

    def test_all_unresolved_excludes_narrator_itself(self):
        policy = MissingVoicePolicy(NARRATOR_ALL_UNRESOLVED)

        self.assertTrue(policy.applies_to("Glyndŵr"))
        self.assertFalse(policy.applies_to("Narrator"))

    def test_fallback_preserves_configured_voices_and_requires_a_ready_narrator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            narrator_path = root / "narrator.wav"
            narrator = CharacterVoice("Narrator", "narrator", reference=narrator_path)
            registry = CharacterVoiceRegistry(
                (
                    narrator,
                    CharacterVoice("Built-in", "alba"),
                    CharacterVoice(
                        "Missing WAV", "missing", reference=root / "missing.wav"
                    ),
                )
            )
            policy = MissingVoicePolicy(NARRATOR_ALL_UNRESOLVED)
            queue = VoiceGenerationQueue(
                root / "queue.jsonl",
                {},
                tuple(
                    VoiceGenerationQueueItem(
                        queue_id=str(index),
                        line_id=str(index),
                        text_sha256="a" * 64,
                        text="Text",
                        action="generate",
                        speaker=role,
                        voice_character=role,
                        source_audio_status=None,
                        source_audio_reason=None,
                        state="pending",
                        document={},
                    )
                    for index, role in enumerate(
                        ("Narrator", "Built-in", "Unknown", "Missing WAV", "Unknown")
                    )
                ),
            )
            index = GenerationQueueIndex(queue)
            self.assertEqual(
                narrator_fallback_overrides(
                    index, registry, narrator, policy, "pocket-tts"
                ),
                {},
            )
            narrator_path.write_bytes(b"narrator")
            for source in (queue, index):
                self.assertEqual(
                    narrator_fallback_overrides(
                        source, registry, narrator, policy, "pocket-tts"
                    ),
                    {"Unknown": "Narrator"},
                )
                self.assertEqual(
                    narrator_fallback_overrides(
                        source, registry, narrator, policy, "qwen-tts"
                    ),
                    {"Built-in": "Narrator", "Unknown": "Narrator"},
                )
            updated = CharacterVoiceRegistry(
                (narrator, CharacterVoice("Unknown", "alba"))
            )
            self.assertEqual(
                narrator_fallback_overrides(
                    index, updated, narrator, policy, "pocket-tts"
                ),
                {"Built-in": "Narrator", "Missing WAV": "Narrator"},
            )

    def test_builtin_readiness_accepts_only_the_matching_backend_and_model(self):
        from vntts.speech.backends.coqui.models import DEFAULT_XTTS

        for backend, model, speaker, expected in (
            ("coqui-xtts", DEFAULT_XTTS, "Ana Florence", True),
            ("coqui-xtts", "custom-model", "Ana Florence", False),
            ("coqui-xtts", DEFAULT_XTTS, "alba", False),
            ("pocket-tts", "pocket-tts", "Ana Florence", False),
        ):
            with self.subTest(backend=backend, model=model, speaker=speaker):
                self.assertEqual(
                    generation_voice_configured(backend, speaker, (), model_name=model),
                    expected,
                )
                self.assertTrue(
                    generation_voice_configured(
                        backend, speaker, ("reference.wav",), model_name=model
                    )
                )

    def test_malformed_or_ambiguous_documents_fail_closed(self):
        with self.assertRaises(MissingVoicePolicyError):
            MissingVoicePolicy(NARRATOR_ROLES, ())
        with self.assertRaises(MissingVoicePolicyError):
            MissingVoicePolicy(BLOCK_MISSING_VOICE, ("Hotelier",))
        with self.assertRaises(MissingVoicePolicyError):
            MissingVoicePolicy(NARRATOR_ROLES, ("Mrs. Owen", '"Mrs. Owen"'))
        with self.assertRaises(MissingVoicePolicyError):
            MissingVoicePolicy.from_document(
                {"schema_version": 2, "mode": BLOCK_MISSING_VOICE, "roles": []}
            )


if __name__ == "__main__":
    unittest.main()

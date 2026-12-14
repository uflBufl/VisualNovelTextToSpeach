import json
import os
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tests.symlink_support import symlink_or_skip
from vntts.voice_library import VoiceBinding, VoiceLibrary, VoiceLibraryError
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    CharacterVoiceRouter,
    VoiceManifestError,
    _immutable_voice_reference_snapshots,
    _read_owned_voice_reference,
    find_default_voice_manifest,
    is_narrator,
    normalize_character_name,
    read_voice_reference_bytes,
    registry_with_voice_library,
    remember_voice_binding,
    synthesis_character,
    synthesis_character_for_line,
    voice_binding_label,
    voice_source_label,
)


class CharacterVoiceRegistryTest(unittest.TestCase):
    def test_reference_choice_publishes_once_and_reuses_unchanged_inventory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            with wave.open(str(reference), "wb") as audio:
                audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00" * 24)
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Local", "local", references=(reference,))]
            )
            library = VoiceLibrary(root / "library")
            other = library.discover("Other", reference)
            previous = library.read_snapshot()
            with (
                patch.object(library, "_write", wraps=library._write) as write,
                patch.object(
                    library, "_validate_blob", wraps=library._validate_blob
                ) as verify,
                patch(
                    "vntts.voice_library._validate_document", side_effect=AssertionError
                ),
            ):
                for transcript in ("First", "Revised"):
                    binding = remember_voice_binding(
                        library,
                        registry,
                        "Role",
                        "character:local",
                        reference_transcript=transcript,
                    )
                    self.assertEqual(binding.source_sha256, other.sha256)
                    verify.assert_called_once_with(other.sha256)
                    write.assert_called_once()
                    verify.reset_mock()
                    write.reset_mock()
                    current = library.read_snapshot()
                    self.assertIs(
                        current._read_document()["alternatives"]["other:"],
                        previous._read_document()["alternatives"]["other:"],
                    )
            self.assertIsNone(previous.binding("Role"))
            self.assertFalse(previous.alternatives("Role"))
            self.assertEqual(library.binding("Role"), binding)
            self.assertEqual(
                binding.provenance["evidence"]["reference_transcript"], "Revised"
            )
            other.path.unlink()
            with patch.object(library, "_write", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    remember_voice_binding(library, registry, "Role", "character:local")
            self.assertEqual(other.path.read_bytes(), reference.read_bytes())
            self.assertEqual(library.binding("Role"), binding)

    def test_remember_binding_preserves_a_manual_choice_after_automatic_planning(self):
        for source in ("character:local", "character:preset", "default"):
            with self.subTest(source=source), TemporaryDirectory() as directory:
                root = Path(directory)
                reference = root / "voice.wav"
                with wave.open(str(reference), "wb") as audio:
                    audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\x00\x00")
                registry = CharacterVoiceRegistry(
                    [
                        CharacterVoice("Local", "local", references=(reference,)),
                        CharacterVoice("Preset", "preset"),
                    ]
                )
                library = VoiceLibrary(root / "library")
                observed = library.select("Role", route="narrator", method="automatic")
                manual = VoiceLibrary(library.root).select(
                    "Role", route="voice", source_id="preset:manual"
                )

                with self.assertRaisesRegex(VoiceLibraryError, "Voice binding changed"):
                    remember_voice_binding(
                        library,
                        registry,
                        "Role",
                        source,
                        method="automatic",
                        expected_binding=observed,
                    )

                self.assertEqual(library.binding("Role"), manual)
                self.assertFalse(library.alternatives("Role"))
                self.assertFalse(list(library.blobs_path.glob("*.wav")))

    def test_saved_voice_label_uses_readable_donor_without_changing_identity(self):
        binding = VoiceBinding(
            role="Narrator",
            variant_key=None,
            route="voice",
            source_sha256s=(),
            source_id="character:playercandidatecenturionbd3540bbf881",
            provenance={
                "evidence": {
                    "source_character": "Player candidate Centurion bd3540bbf881"
                }
            },
        )
        self.assertEqual(voice_binding_label(binding), "Centurion")
        self.assertEqual(
            binding.source_id, "character:playercandidatecenturionbd3540bbf881"
        )
        self.assertEqual(
            voice_source_label("Player candidate My own voice"),
            "Player candidate My own voice",
        )
        self.assertEqual(voice_source_label("Agent 47"), "Agent 47")

    def test_library_projection_reads_one_index_for_all_bindings(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            for index in range(6):
                library.select(f"Role {index}", route="voice", source_id="preset:alba")
            with (
                patch.dict("vntts.voice_library._INDEX_READS", clear=True),
                patch.object(library, "_read_index", wraps=library._read_index) as read,
            ):
                projected = registry_with_voice_library(
                    CharacterVoiceRegistry(), library
                )
            read.assert_called_once()
            for index in range(6):
                self.assertEqual(projected.resolve(f"Role {index}").speaker, "alba")

    def test_owned_voice_references_are_snapshotted_one_at_a_time(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory).resolve()
            references = (root / "first.wav", root / "second.wav")
            for index, reference in enumerate(references):
                reference.write_bytes(bytes((index + 1,)))
            staging_root = root / "staging"
            staging_root.mkdir()
            reads = 0

            def read_reference(owned_root, reference):
                nonlocal reads
                reads += 1
                if reads == 2:
                    self.assertEqual(
                        len(
                            list(
                                staging_root.glob(
                                    "vntts-voice-reference-*/reference-1.wav"
                                )
                            )
                        ),
                        1,
                    )
                return _read_owned_voice_reference(owned_root, reference)

            with (
                patch(
                    "vntts.cleanup.TemporaryDirectory",
                    side_effect=lambda *, prefix, dir=None: TemporaryDirectory(
                        prefix=prefix, dir=staging_root
                    ),
                ),
                patch(
                    "vntts.voices._read_owned_voice_reference",
                    side_effect=read_reference,
                ),
            ):
                with _immutable_voice_reference_snapshots(
                    CharacterVoice(
                        "Lucy", "lucy", references=references, reference_root=root
                    )
                ) as snapshots:
                    self.assertEqual(
                        tuple(path.read_bytes() for path in snapshots),
                        (b"\x01", b"\x02"),
                    )
            self.assertEqual(reads, 2)

    def test_voice_library_binding_is_the_runtime_assignment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "centurion.wav"
            with wave.open(str(reference), "wb") as audio:
                audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00" * 24_000)
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Centurion",
                        "centurion",
                        references=(reference,),
                        reference_root=root,
                        source_character="Centurion",
                    )
                ]
            )
            library = VoiceLibrary(root / "library")

            remember_voice_binding(
                library,
                registry,
                "Narrator",
                "character:centurion",
                reference_transcript="The exact original line.",
            )
            remember_voice_binding(
                library,
                registry,
                "Gardener",
                "character:centurion",
                reference_transcript="A different transcription.",
            )
            projected = registry_with_voice_library(registry, library)

            narrator = projected.resolve("Narrator")
            self.assertEqual(
                projected.resolve("Gardener").reference_transcript,
                "A different transcription.",
            )
            self.assertEqual(narrator.source_character, "Centurion")
            self.assertEqual(narrator.reference_transcript, "The exact original line.")
            self.assertEqual(
                tuple(path.read_bytes() for path in narrator.references),
                (reference.read_bytes(),),
            )

    def test_linked_names_share_the_canonical_runtime_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            adult, child = root / "adult.wav", root / "child.wav"
            for path in (adult, child):
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                    audio.writeframes(
                        (b"\x00\x00" if path == adult else b"\x01\x00") * 24_000
                    )
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice("Rhiannon", "adult", references=(adult,)),
                    CharacterVoice("ChildVoice", "child", references=(child,)),
                ]
            )
            library = VoiceLibrary(root / "library")
            remember_voice_binding(library, registry, "Rhiannon", "character:rhiannon")
            remember_voice_binding(library, registry, "Aderyn", "character:childvoice")
            library.link_person("Rhiannon", "Aderyn")

            projected = registry_with_voice_library(registry, library)

            self.assertEqual(projected.resolve("Rhiannon").speaker, "adult")
            self.assertEqual(projected.resolve("Aderyn").speaker, "adult")
            library.unlink_person("Aderyn")
            self.assertEqual(
                registry_with_voice_library(registry, library)
                .resolve("Aderyn")
                .speaker,
                "child",
            )

    def test_linked_name_inherits_canonical_manifest_voice_without_a_binding(self):
        with TemporaryDirectory() as directory:
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Rhiannon", "adult"), CharacterVoice("Aderyn", "cry")]
            )
            library = VoiceLibrary(Path(directory) / "library")
            library.link_person("Rhiannon", "Aderyn")

            projected = registry_with_voice_library(registry, library)

            self.assertEqual(projected.resolve("Aderyn").speaker, "adult")

    def test_reference_descriptor_cleanup_preserves_read_error(self):
        native_close, native_fstat = os.close, os.fstat
        for primary_type in (OSError, KeyboardInterrupt, None):
            with self.subTest(primary=primary_type), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                reference = root / "voice.wav"
                reference.write_bytes(b"\x00\x00")
                voice = CharacterVoice(
                    "Role", "role", references=(reference,), reference_root=root
                )
                primary = (
                    primary_type("reference read failed") if primary_type else None
                )
                if primary is not None:
                    primary.add_note("original read note")
                cleanup_error = OSError("descriptor close failed")
                cleanup_error.add_note("nested close note")

                def fail_close(descriptor):
                    native_close(descriptor)
                    raise cleanup_error

                with (
                    patch("vntts.cleanup.logging.getLogger"),
                    patch("vntts.voices.os.close", side_effect=fail_close) as close,
                    patch(
                        "vntts.voices.os.fstat",
                        wraps=native_fstat,
                        side_effect=primary,
                    ),
                    self.assertRaises(primary_type or OSError) as raised,
                ):
                    read_voice_reference_bytes(voice, reference)

                self.assertIs(raised.exception, primary or cleanup_error)
                close.assert_called_once()
                if primary is not None:
                    self.assertEqual(
                        primary.__notes__,
                        [
                            "original read note",
                            "Voice reference descriptor cleanup failed: "
                            "descriptor close failed",
                            "nested close note",
                        ],
                    )

    def test_reference_snapshot_preserves_windows_control_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "voice.wav"
            with wave.open(str(reference), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x1a\x20\x0d\x0a" * 24000)
            expected = reference.read_bytes()
            voice = CharacterVoice(
                "Centurion", "centurion", references=(reference,), reference_root=root
            )
            native_open = os.open
            native_binary = getattr(os, "O_BINARY", 0)
            binary_flag = native_binary or (1 << 29)

            def open_binary(path, flags):
                self.assertTrue(
                    flags & binary_flag, "WAV must use binary mode on Windows"
                )
                return native_open(
                    path, flags if native_binary else flags & ~binary_flag
                )

            with (
                patch.object(os, "O_BINARY", binary_flag, create=True),
                patch("vntts.voices.os.open", side_effect=open_binary),
            ):
                actual = read_voice_reference_bytes(voice, reference)
            self.assertEqual(actual, expected)
            from vntts.reference_quality import analyze_reference_bytes

            self.assertEqual(
                analyze_reference_bytes(actual, path=reference)["duration_seconds"], 2.0
            )
            with patch("vntts.voices.os.read", side_effect=[expected[:100], b""]):
                with self.assertRaisesRegex(VoiceManifestError, "incomplete bytes"):
                    read_voice_reference_bytes(voice, reference)

    def test_exact_unknown_label_uses_narrator_identity_only(self):
        narrator = CharacterVoice("Narrator", "narrator-speaker")
        registry = CharacterVoiceRegistry([narrator])

        self.assertEqual(synthesis_character("???"), "Narrator")
        self.assertTrue(is_narrator("???"))
        self.assertIs(registry.resolve("???"), narrator)
        self.assertEqual(synthesis_character("Unknown NPC"), "Unknown NPC")
        self.assertFalse(is_narrator("Unknown NPC"))

    def test_quoted_character_label_uses_same_voice_identity(self):
        self.assertEqual(synthesis_character('"Mrs. Owen"'), "Mrs. Owen")
        self.assertEqual(
            synthesis_character_for_line('"Mrs. Owen"', '"Mrs. Owen"'),
            "Mrs. Owen",
        )

    def test_captured_document_registry_preserves_legacy_metadata_and_root(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "manifest.json"
                document = {
                    "voices": [
                        {
                            "character": "Voice",
                            "speaker": "original",
                            "aliases": ["Alias"],
                            "reference": "references/source.wav",
                            "vntts.source_character": " Display identity ",
                            "vntts.reference_transcript": " Exact original line. ",
                        }
                    ]
                }
                if not legacy:
                    document["version"] = 2
                path.write_text(json.dumps(document), encoding="utf-8")
                expected = CharacterVoiceRegistry.from_file(path)
                path.write_text("{}", encoding="utf-8")
                captured = CharacterVoiceRegistry.from_document(document, path)
                self.assertEqual(captured.unique_voices(), expected.unique_voices())
                voice = captured.resolve("Alias")
                self.assertEqual(voice.speaker, "original")
                self.assertEqual(voice.reference_root, root.resolve())
                self.assertEqual(voice.source_character, "Display identity")
                self.assertEqual(voice.reference_transcript, "Exact original line.")
                outside = root / "outside.wav"
                outside.write_bytes(b"reference")
                (root / "references").mkdir()
                symlink_or_skip(root / "references/source.wav", outside)
                with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                    CharacterVoiceRegistry.from_document(document, path)

    def test_manifest_must_be_an_object(self):
        with TemporaryDirectory() as temporary_directory:
            manifest_path = Path(temporary_directory) / "manifest.json"
            manifest_path.write_text("[]", encoding="utf-8")

            with self.assertRaisesRegex(
                VoiceManifestError,
                "Voice manifest must be a JSON object",
            ):
                CharacterVoiceRegistry.from_file(manifest_path)

    def test_names_are_normalized_for_ocr_variations(self):
        registry = CharacterVoiceRegistry(
            [
                CharacterVoice(
                    "Ms. NewBabel",
                    "reverse-1999-ms-newbabel",
                    aliases=("MS NEWBABEL",),
                )
            ]
        )

        self.assertEqual(
            registry.resolve("  Ms NewBabel  ").speaker,
            "reverse-1999-ms-newbabel",
        )
        self.assertEqual(
            registry.resolve("MS. NEWBABEL").speaker,
            "reverse-1999-ms-newbabel",
        )

    def test_manifest_resolves_reference_relative_to_manifest(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Lucy",
                                "speaker": "reverse-1999-lucy",
                                "reference": "references/lucy.ogg",
                                "aliases": ["LUCY"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            registry = CharacterVoiceRegistry.from_file(manifest_path)

            self.assertEqual(
                registry.resolve("Lucy").reference,
                (directory / "references" / "lucy.ogg").resolve(),
            )

    def test_manifest_resolves_multiple_references(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Marcus",
                                "speaker": "reverse-1999-marcus-v2",
                                "references": [
                                    "references/marcus-01.ogg",
                                    "references/marcus-02.ogg",
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            voice = CharacterVoiceRegistry.from_file(manifest_path).resolve("Marcus")

            self.assertEqual(
                voice.references,
                (
                    (directory / "references" / "marcus-01.ogg").resolve(),
                    (directory / "references" / "marcus-02.ogg").resolve(),
                ),
            )

    def test_manifest_rejects_reference_outside_its_directory(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            outside = root / "outside.wav"
            outside.write_bytes(b"outside")
            manifest_path = manifest_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Lucy",
                                "speaker": "lucy",
                                "references": ["../outside.wav"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(VoiceManifestError, "safe.*relative"):
                CharacterVoiceRegistry.from_file(manifest_path)

    def test_manifest_rejects_symlinked_reference(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            outside = root / "outside.wav"
            outside.write_bytes(b"outside")
            symlink_or_skip(manifest_root / "linked.wav", outside)
            manifest_path = manifest_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Lucy",
                                "speaker": "lucy",
                                "references": ["linked.wav"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                CharacterVoiceRegistry.from_file(manifest_path)

    def test_loaded_manifest_rechecks_reference_ownership_at_use_time(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            reference = manifest_root / "voice.wav"
            reference.write_bytes(b"original")
            manifest_path = manifest_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Lucy",
                                "speaker": "lucy",
                                "references": ["voice.wav"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            registry = CharacterVoiceRegistry.from_file(manifest_path)
            outside = root / "outside.wav"
            outside.write_bytes(b"replacement")
            reference.unlink()
            symlink_or_skip(reference, outside)

            with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                registry.resolve("Lucy")
            with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                registry.resolve_source("character:lucy")

    def test_duplicate_normalized_names_are_rejected(self):
        with self.assertRaisesRegex(VoiceManifestError, "Duplicate voice"):
            CharacterVoiceRegistry(
                [
                    CharacterVoice("APPLe", "first"),
                    CharacterVoice("apple", "second"),
                ]
            )

    def test_normalization_preserves_letters_and_numbers(self):
        self.assertEqual(normalize_character_name(" 37 "), "37")
        self.assertEqual(normalize_character_name("An-an Lee"), "ananlee")

    def test_manual_assignment_can_use_a_preset_or_an_imported_voice(self):
        marcus = CharacterVoice("Marcus", "local-marcus", Path("marcus.wav"))
        registry = CharacterVoiceRegistry([marcus])

        registry.set_assignment("Selone", "preset:alba")
        registry.set_assignment("Narrator", "character:marcus")

        self.assertEqual(registry.resolve("Selone").speaker, "alba")
        self.assertIs(registry.resolve("Narrator"), marcus)

    def test_closest_character_keeps_role_separate_from_assigned_voice(self):
        voice = CharacterVoice(
            "Player candidate Rhiannon 420a10dbcd77",
            "candidate",
            aliases=("Rhiannon",),
        )
        registry = CharacterVoiceRegistry([voice])
        registry.set_assignment(
            "Rhiannon", "character:playercandidaterhiannon420a10dbcd77"
        )

        self.assertEqual(registry.resolve_closest_character("Rhianon"), "Rhiannon")
        self.assertEqual(registry.resolve_closest_character("Rhiannon"), "Rhiannon")

    def test_default_assignment_overrides_a_manifest_voice(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Marcus", "local-marcus", Path("marcus.wav"))]
        )

        registry.set_assignment("Marcus", "default")

        self.assertIsNone(registry.resolve("Marcus"))

    def test_discovers_a_complete_default_voice_pack(self):
        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            pack = project_root / "data" / "voice-packs" / "default"
            references = pack / "references"
            references.mkdir(parents=True)
            (references / "ada.ogg").write_bytes(b"voice")
            manifest = pack / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Ada",
                                "speaker": "ada-v2",
                                "reference": "references/ada.ogg",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                find_default_voice_manifest(project_root),
                manifest.resolve(),
            )

    def test_ignores_an_incomplete_default_voice_pack(self):
        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            pack = project_root / "data" / "voice-packs" / "default"
            pack.mkdir(parents=True)
            (pack / "manifest.json").write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Ada",
                                "speaker": "ada-v2",
                                "reference": "references/missing.ogg",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            self.assertIsNone(find_default_voice_manifest(project_root))


class CharacterVoiceRouterTest(unittest.TestCase):
    def test_manifest_reference_swap_during_cache_probe_never_reaches_backend(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            reference = manifest_root / "voice.wav"
            reference.write_bytes(b"owned voice")
            manifest_path = manifest_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Lucy",
                                "speaker": "lucy",
                                "references": ["voice.wav"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            outside = root / "outside.wav"
            outside.write_bytes(b"outside voice")
            tts = Mock()

            def replace_with_symlink(_speaker):
                reference.unlink()
                symlink_or_skip(reference, outside)
                return False

            tts.has_speaker.side_effect = replace_with_symlink
            router = CharacterVoiceRouter(
                tts,
                CharacterVoiceRegistry.from_file(manifest_path),
            )

            with self.assertRaisesRegex(
                VoiceManifestError, "without following|symlink"
            ):
                router.speak("Lucy", "Hello.")

            tts.speak.assert_not_called()

    def test_manifest_reference_backend_receives_private_immutable_snapshot(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            reference = manifest_root / "voice.wav"
            reference.write_bytes(b"owned\x1a\r\nvoice")
            manifest_path = manifest_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Lucy",
                                "speaker": "lucy",
                                "references": ["voice.wav"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            outside = root / "outside.wav"
            outside.write_bytes(b"outside voice")
            captured = {}
            tts = Mock()
            tts.has_speaker.return_value = False

            def consume(_text, *, speaker, speaker_wav):
                snapshot = Path(speaker_wav)
                reference.unlink()
                symlink_or_skip(reference, outside)
                captured.update(
                    speaker=speaker,
                    path=snapshot,
                    payload=snapshot.read_bytes(),
                )

            tts.speak.side_effect = consume
            router = CharacterVoiceRouter(
                tts,
                CharacterVoiceRegistry.from_file(manifest_path),
            )

            router.speak("Lucy", "Hello.")

            self.assertEqual(captured["speaker"], "lucy")
            self.assertEqual(captured["payload"], b"owned\x1a\r\nvoice")
            self.assertNotEqual(captured["path"], reference)
            self.assertFalse(captured["path"].exists())

    def test_narrator_uses_configured_default_voice(self):
        tts = Mock()
        router = CharacterVoiceRouter(
            tts,
            narrator_speaker="Claribel Dervla",
        )

        router.speak("Narrator", "The storm is coming.")

        tts.speak.assert_called_once_with(
            "The storm is coming.",
            speaker="Claribel Dervla",
        )

    def test_unknown_character_uses_narrator_voice(self):
        tts = Mock()
        router = CharacterVoiceRouter(tts)

        router.speak("Unknown Person", "Hello.")

        tts.speak.assert_called_once_with("Hello.", speaker=None)

    def test_selected_narrator_voice_is_also_the_unknown_character_fallback(self):
        tts = Mock()
        tts.has_speaker.return_value = True
        narrator = CharacterVoice("Marcus", "local-marcus")
        router = CharacterVoiceRouter(tts, narrator_voice=narrator)

        router.speak("Unknown Person", "Hello.")

        tts.speak.assert_called_once_with(
            "Hello.", speaker="local-marcus", speaker_wav=None
        )

    def test_cached_character_voice_does_not_reload_reference(self):
        tts = Mock()
        tts.has_speaker.return_value = True
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Lucy", "reverse-1999-lucy", Path("unused.ogg"))]
        )
        router = CharacterVoiceRouter(tts, registry)

        router.speak("LUCY", "Hello.")

        tts.speak.assert_called_once_with(
            "Hello.",
            speaker="reverse-1999-lucy",
            speaker_wav=None,
        )

    def test_character_voice_forwards_playback_guard(self):
        tts = Mock()
        tts.has_speaker.return_value = True
        playback_guard = Mock(return_value=True)
        registry = CharacterVoiceRegistry([CharacterVoice("Lucy", "reverse-1999-lucy")])

        CharacterVoiceRouter(tts, registry).speak(
            "Lucy",
            "Hello.",
            playback_guard=playback_guard,
        )

        tts.speak.assert_called_once_with(
            "Hello.",
            speaker="reverse-1999-lucy",
            speaker_wav=None,
            playback_guard=playback_guard,
        )

    def test_uncached_character_is_cloned_from_local_reference(self):
        with TemporaryDirectory() as temporary_directory:
            reference = Path(temporary_directory) / "lucy.ogg"
            reference.touch()
            tts = Mock()
            tts.has_speaker.return_value = False
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Lucy", "reverse-1999-lucy", reference)]
            )
            router = CharacterVoiceRouter(tts, registry)

            router.speak("Lucy", "Hello.")

            tts.speak.assert_called_once_with(
                "Hello.",
                speaker="reverse-1999-lucy",
                speaker_wav=str(reference),
            )

    def test_uncached_character_uses_all_local_references(self):
        with TemporaryDirectory() as temporary_directory:
            references = tuple(
                Path(temporary_directory) / filename
                for filename in ("marcus-01.ogg", "marcus-02.ogg")
            )
            for reference in references:
                reference.touch()
            tts = Mock()
            tts.has_speaker.return_value = False
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Marcus",
                        "reverse-1999-marcus-v2",
                        references=references,
                    )
                ]
            )

            CharacterVoiceRouter(tts, registry).speak("Marcus", "Hello.")

            tts.speak.assert_called_once_with(
                "Hello.",
                speaker="reverse-1999-marcus-v2",
                speaker_wav=[str(reference) for reference in references],
            )

    def test_offline_comparison_forces_exact_references_without_named_cache(self):
        with TemporaryDirectory() as temporary_directory:
            reference = Path(temporary_directory) / "rhiannon.wav"
            reference.touch()
            tts = Mock()
            tts.has_speaker.return_value = True
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Rhiannon", "stale-named-cache", reference)]
            )

            CharacterVoiceRouter(
                tts,
                registry,
                force_reference_audio=True,
            ).speak("Rhiannon", "Hello.")

            tts.speak.assert_called_once_with(
                "Hello.",
                speaker=None,
                speaker_wav=str(reference),
            )
            tts.has_speaker.assert_not_called()

    def test_offline_comparison_routes_xtts_speakers_without_a_reference(self):
        tts = Mock()
        tts.has_speaker.return_value = True
        registry = CharacterVoiceRegistry()
        registry.set_assignment("Rhiannon", "preset:Ana Florence")
        CharacterVoiceRouter(tts, registry, force_reference_audio=True).speak(
            "Rhiannon", "Hello."
        )
        tts.speak.assert_called_once_with(
            "Hello.", speaker="Ana Florence", speaker_wav=None
        )

    def test_warm_up_synthesizes_narrator_and_every_character_without_playback(self):
        with TemporaryDirectory() as temporary_directory:
            reference = Path(temporary_directory) / "marcus.wav"
            reference.touch()
            tts = Mock()
            tts.has_speaker.return_value = False
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice("Marcus", "reverse-1999-marcus", reference),
                    CharacterVoice("Narrator", "stored-narrator", reference),
                ]
            )
            progress = Mock()
            router = CharacterVoiceRouter(
                tts,
                registry,
                narrator_speaker="Claribel Dervla",
            )

            count = router.warm_up(progress=progress)

        self.assertEqual(count, 2)
        self.assertEqual(
            tts.synthesize.call_args_list,
            [
                unittest.mock.call(
                    "Voice ready.",
                    speaker="Claribel Dervla",
                ),
                unittest.mock.call(
                    "Voice ready.",
                    speaker="reverse-1999-marcus",
                    speaker_wav=str(reference),
                ),
            ],
        )
        tts.speak.assert_not_called()
        self.assertEqual(
            progress.call_args_list,
            [
                unittest.mock.call(1, 2, "Narrator"),
                unittest.mock.call(2, 2, "Marcus"),
            ],
        )


if __name__ == "__main__":
    unittest.main()

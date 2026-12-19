"""Merged donor recordings retain their original resolution and audio identity."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from tests.pregeneration.job_fixtures import clean_wav_bytes
from tests.voice_manifest_fixtures import write_manifest
from vntts.game_narrator import (
    _preview_plan,
    bind_voice_library_selection,
    merge_voice_plans,
    narrator_preview_plan,
)
from vntts.pregeneration.jobs.voices import VoiceCatalog
from vntts.pregeneration.playback.audition import VoiceAuditionPreviewService
from vntts.settings import AppSettings
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoiceRegistry


class VoiceRecordingPlansTest(unittest.TestCase):
    def candidate(self, source_id, digest="a", **values):
        return VoiceCandidate(
            source_id=source_id,
            source_character="Rhiannon",
            source_speaker="rhiannon-v1",
            reference_sha256s=(digest * 64,) if digest else (),
            **values,
        )

    def plan(self, *candidates, selected=0, deferred_reference=None):
        plan = _preview_plan(
            AppSettings(speech_backend="qwen-tts"),
            VoiceCatalog(
                Path(f"{candidates[0].source_id.removeprefix('character:')}.json"),
                "a" * 64,
                None,
                CharacterVoiceRegistry(),
            ),
            "a" * 64,
            "Preview.",
            candidates[selected],
            candidates,
        )
        return replace(plan, deferred_reference=deferred_reference)

    def test_merge_preserves_primary_selection_order_and_does_not_read_audio(self):
        primary = self.plan(
            self.candidate("character:first"),
            self.candidate("character:selected", "b"),
            selected=1,
        )
        deferred = Mock()
        other = self.plan(
            self.candidate("character:other", "c"), deferred_reference=deferred
        )
        with (
            patch(
                "vntts.game_narrator.file_sha256",
                side_effect=AssertionError("disk read"),
            ),
            patch.object(Path, "read_bytes", side_effect=AssertionError("disk read")),
        ):
            merged = merge_voice_plans(primary, other)
        self.assertEqual(merged.groups[0].source_id, "character:selected")
        self.assertEqual(
            [candidate.source_id for candidate in merged.groups[0].candidate_inventory],
            ["character:first", "character:selected", "character:other"],
        )
        self.assertEqual(merged.voice_manifest, primary.voice_manifest)
        deferred.assert_not_called()

    def test_deduplicate_exact_audio_but_keep_incompatible_transcripts_and_audio(self):
        primary = self.plan(
            self.candidate("character:original", reference_transcript="Hello there.")
        )
        repeated = self.plan(
            self.candidate("character:repeat", reference_transcript="  Hello\nthere. ")
        )
        variant = self.plan(
            self.candidate("character:variant", reference_transcript="Different words.")
        )
        other_audio = self.plan(self.candidate("character:other", "b"))
        merged = merge_voice_plans(primary, repeated, variant, other_audio)
        self.assertEqual(
            [candidate.source_id for candidate in merged.groups[0].candidates],
            ["character:original", "character:variant", "character:other"],
        )
        self.assertIs(merge_voice_plans(primary, repeated), primary)

    def test_missing_transcript_does_not_hide_distinct_meaningful_variants(self):
        primary = self.plan(self.candidate("character:unknown"))
        first = self.plan(
            self.candidate("character:first", reference_transcript="First words.")
        )
        second = self.plan(
            self.candidate("character:second", reference_transcript="Other words.")
        )
        merged = merge_voice_plans(primary, first, second)
        self.assertEqual(
            [candidate.source_id for candidate in merged.groups[0].candidates],
            ["character:unknown", "character:second"],
        )
        self.assertEqual(
            [
                candidate.reference_transcript
                for candidate in merged.groups[0].candidates
            ],
            ["First words.", "Other words."],
        )

    def test_duplicate_game_recording_supplies_subtitle_without_overwriting_edit(self):
        game = self.candidate(
            "character:game",
            source_bank="same.bnk",
            source_line_ids=("line:1",),
            source_excerpts=("A displayed subtitle.",),
        )
        for text in (None, "", "Edited words."):
            saved = self.candidate(
                "character:library", candidate_origin="saved", reference_transcript=text
            )
            plan = merge_voice_plans(self.plan(saved), self.plan(game))
            (merged,) = plan.groups[0].candidates
            self.assertEqual(merged.source_id, saved.source_id)
            self.assertEqual(merged.reference_transcript, text)
            self.assertEqual(merged.source_excerpts, game.source_excerpts)
            self.assertEqual(merged.source_bank, game.source_bank)
            self.assertEqual(merged.source_line_ids, game.source_line_ids)

    def test_merge_recovers_exact_recording_words_without_overriding_saved_choices(
        self,
    ):
        source = self.candidate(
            "character:imported",
            source_bank="same.bnk",
            source_line_ids=("line:1",),
            source_excerpts=("A displayed subtitle.",),
        )
        game = replace(
            source,
            source_id="character:game",
            reference_sha256s=(),
            reference_transcript="Actual words.",
        )
        deferred = self.plan(game, deferred_reference=Mock())
        primary = self.plan(source)
        merged = merge_voice_plans(primary, deferred)
        group = merged.groups[0]
        self.assertEqual(len(group.candidates), 1)
        self.assertEqual(group.source_id, source.source_id)
        self.assertEqual(group.candidates[0].source_excerpts, source.source_excerpts)
        _, selected = merged.deferred_reference(
            merged, group, source.source_id, for_cloning=True
        )
        self.assertEqual(selected.candidates[0].reference_transcript, "Actual words.")
        for unchanged in (
            replace(source, reference_transcript=""),
            replace(source, candidate_origin="saved"),
        ):
            original = self.plan(unchanged)
            self.assertIs(merge_voice_plans(original, deferred), original)

    def test_game_identity_matches_imported_audio_only_with_nonempty_bank_and_lines(
        self,
    ):
        source = self.candidate(
            "character:game", "", source_bank="main.bnk", source_line_ids=("b", "a")
        )
        primary = self.plan(source, deferred_reference=Mock())
        imported = self.plan(
            replace(
                source,
                source_id="character:imported",
                reference_sha256s=("a" * 64,),
                source_line_ids=("a", "b"),
            )
        )
        self.assertIs(merge_voice_plans(primary, imported), primary)
        for values in (
            {"source_bank": None},
            {"source_line_ids": ()},
            {"source_line_ids": ("different",)},
            {"reference_transcript": "Different exact transcript."},
        ):
            with self.subTest(values=values):
                original = replace(
                    source, reference_transcript="Original exact transcript."
                )
                changed = replace(imported.groups[0].candidates[0], **values)
                merged = merge_voice_plans(
                    self.plan(original, deferred_reference=Mock()), self.plan(changed)
                )
                self.assertEqual(len(merged.groups[0].candidates), 2)

    def test_game_identity_does_not_merge_different_known_audio(self):
        first = self.candidate(
            "character:one", "a", source_bank="main.bnk", source_line_ids=("line",)
        )
        second = replace(
            first, source_id="character:two", reference_sha256s=("b" * 64,)
        )
        primary = self.plan(first, deferred_reference=Mock())
        self.assertEqual(
            len(merge_voice_plans(primary, self.plan(second)).groups[0].candidates), 2
        )

    def test_collision_resolves_original_deferred_source_and_edited_transcript(self):
        primary = self.plan(self.candidate("character:shared"))
        callback = Mock(
            side_effect=lambda plan, group, source_id, **kwargs: (
                replace(plan, groups=(group,), deferred_reference=None),
                group,
            )
        )
        deferred = self.plan(
            self.candidate("character:shared", ""), deferred_reference=callback
        )
        merged = merge_voice_plans(primary, deferred)
        selected = merged.groups[0].candidates[-1]
        self.assertNotEqual(selected.source_id, "character:shared")
        edited = replace(selected, reference_transcript="Edited exact transcript.")
        group = replace(
            merged.groups[0], candidates=(edited,), candidate_inventory=(edited,)
        )
        cancellation = Event()
        prepared, resolved = merged.deferred_reference(
            merged,
            group,
            selected.source_id,
            for_cloning=True,
            cancel_event=cancellation,
        )
        self.assertIs(callback.call_args.args[0], deferred)
        self.assertEqual(callback.call_args.args[2], "character:shared")
        self.assertTrue(callback.call_args.kwargs["for_cloning"])
        self.assertIs(callback.call_args.kwargs["cancel_event"], cancellation)
        self.assertEqual(resolved.source_id, "character:shared")
        self.assertEqual(
            resolved.candidates[0].reference_transcript, "Edited exact transcript."
        )
        self.assertEqual(prepared.voice_manifest, deferred.voice_manifest)

    def test_colliding_manifest_sources_play_and_save_their_own_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = AppSettings(speech_backend="qwen-tts")
            first_audio = clean_wav_bytes(amplitude=0.1)
            second_audio = clean_wav_bytes(amplitude=0.2)
            first_manifest = write_manifest(root / "first", rhiannon=first_audio)
            second_manifest = write_manifest(root / "second", rhiannon=second_audio)
            first = narrator_preview_plan(
                settings, first_manifest, "character:rhiannon", "Preview."
            )
            second = narrator_preview_plan(
                settings, second_manifest, "character:rhiannon", "Preview."
            )
            merged = merge_voice_plans(first, second)
            group = merged.groups[0]
            library = VoiceLibrary(root / "library")
            service = VoiceAuditionPreviewService(root / "previews")
            self.addCleanup(service.close)
            for candidate, manifest, payload in zip(
                group.candidates,
                (first_manifest, second_manifest),
                (first_audio, second_audio),
                strict=True,
            ):
                with self.subTest(manifest=manifest):
                    prepared, resolved = merged.deferred_reference(
                        merged, group, candidate.source_id, for_cloning=False
                    )
                    self.assertEqual(prepared.voice_manifest, str(manifest))
                    self.assertEqual(resolved.source_id, "character:rhiannon")
                    reference = service.reference_audio(
                        prepared, resolved, resolved.source_id
                    )
                    self.assertEqual(reference.payload, payload)
                    bind_voice_library_selection(
                        settings,
                        prepared.voice_manifest,
                        resolved.source_id,
                        "Rhiannon",
                        root=library.root,
                        expected_reference_sha256s=resolved.reference_sha256s,
                    )
                    binding = library.binding("Narrator")
                    self.assertEqual(binding.source_sha256s, resolved.reference_sha256s)
                    self.assertEqual(
                        library.reference_paths(binding)[0].read_bytes(), payload
                    )


if __name__ == "__main__":
    unittest.main()

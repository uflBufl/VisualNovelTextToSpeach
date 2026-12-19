import hashlib
import json
import os
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from r1999extractor.reverse1999_index import index_version
from r1999extractor.story_audio import wwise_event_id
from r1999extractor.story_voice_candidates import BankSnapshot, StoryVoiceCandidateError

from tests.pregeneration.job_fixtures import clean_wav_bytes
from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.games.reverse1999.voice_inventory import GameVoiceReferenceSession
from vntts.voices import CharacterVoiceRegistry


class GameVoiceReferenceSessionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "reverse1999"
        self.output.mkdir()
        self.bank = self.root / "mianvoc_hero1.bnk"
        self.bank.write_bytes(b"bank snapshot fixture")
        self.bank_digest = hashlib.sha256(self.bank.read_bytes()).hexdigest()
        self.text = "The precise transcript from the installed game catalog."
        self.rows = [self.line("playable-voice:1:main:1", 1, 11)]
        self.write_inputs()
        self.snapshot = BankSnapshot(
            self.bank,
            self.bank_digest,
            {11: b"exact media", 22: b"another media"},
            {wwise_event_id("voice_1"): (11,), wwise_event_id("voice_2"): (22,)},
        )
        self.decoder = Mock(return_value=Path("decoder"))

    def line(
        self, line_id, audio_id, media_id, *, text=None, character="Rhiannon", bank=None
    ):
        text = self.text if text is None else text
        return {
            "record_type": "line",
            "line_id": line_id,
            "voice_character": character,
            "speaker": character,
            "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "source_audio_status": "available",
            "source_audio_id": str(audio_id),
            "source_event": f"voice_{audio_id}",
            "source_bank": bank or self.bank.name,
            "source_media_ids": [media_id],
        }

    def write_inputs(self):
        payload = "\n".join(json.dumps(row) for row in self.rows) + "\n"
        for name in ("story-index.jsonl", "narrator-index.jsonl"):
            (self.output / name).write_text(payload, encoding="utf-8")
        (self.output / "english-bank-index.json").write_text(
            json.dumps(
                {
                    "version": index_version,
                    "game_audio_directory": str(self.root),
                    "banks": [
                        {
                            "filename": self.bank.name,
                            "path": self.bank.name,
                            "size": self.bank.stat().st_size,
                            "mtime_ns": self.bank.stat().st_mtime_ns,
                            "embedded_media_ids": [11, 22],
                            "events": [
                                {
                                    "event_id": wwise_event_id("voice_1"),
                                    "media_ids": [11],
                                },
                                {
                                    "event_id": wwise_event_id("voice_2"),
                                    "media_ids": [22],
                                },
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    def session(self, policy="transcript-bound"):
        return GameVoiceReferenceSession(self.root, "Rhiannon", admission_policy=policy)

    def decode(self, payload, output, media_id, decoder, **kwargs):
        Path(output).write_bytes(clean_wav_bytes())

    def test_cold_catalog_uses_installed_routes_without_audio_or_decoder(self):
        self.rows += [
            self.line("playable-voice:1:main:copy", 1, 11),
            self.line("playable-voice:1:battle:1", 2, 22, bank="hero1_battle.bnk"),
        ]
        self.write_inputs()
        with (
            patch("vntts.games.reverse1999.voice_inventory.snapshot_bank") as snapshot,
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data"
            ) as decode,
        ):
            session = self.session()
            (reference,) = session.references
            self.assertEqual(reference.character, "Rhiannon")
            self.assertEqual(reference.transcript, self.text)
            self.assertEqual(
                reference.line_ids,
                ("playable-voice:1:main:1", "playable-voice:1:main:copy"),
            )
            snapshot.assert_not_called()
            decode.assert_not_called()
        with patch(
            "r1999extractor.story_voice_candidates._scan_story_voice_inventory",
            side_effect=AssertionError("repeated full catalog scan"),
        ):
            self.assertEqual(self.session().references, session.references)

    def test_persisted_durations_use_wem_headers_and_ignore_streamed_prefetch(self):
        def chunk(name, data):
            return struct.pack("<4sI", name, len(data)) + data

        def wem(samples):
            fmt = bytearray(66)
            struct.pack_into("<HHI", fmt, 0, 0xFFFF, 1, 24_000)
            struct.pack_into("<I", fmt, 24, samples)
            return chunk(b"RIFF", b"WAVE" + chunk(b"fmt ", fmt))

        local = wem(432_000)
        prefetch = wem(24_000)
        entries = struct.pack(
            "<IIIIII", 11, 0, len(local), 22, len(local), len(prefetch)
        )
        self.bank.write_bytes(
            chunk(b"DIDX", entries) + chunk(b"DATA", local + prefetch)
        )
        self.rows.append(self.line("playable-voice:1:main:2", 2, 22))
        self.write_inputs()
        index_path = self.output / "english-bank-index.json"
        index = json.loads(index_path.read_text())
        bank = index["banks"][0]
        bank["media_directory"] = "Media"
        bank["events"][1]["streamed_media_ids"] = [22]
        index_path.write_text(json.dumps(index))
        media = self.root / "Media"
        media.mkdir()
        (media / "22.wem").write_bytes(wem(192_000))

        (self.output / "narrator-banks.json").write_text('["Rhiannon"]')
        self.assertTrue(
            all(ref.duration_seconds is None for ref in self.session().references)
        )
        importer = Reverse1999GameImporter(output_root=self.root)
        self.addCleanup(importer.close)
        with (
            patch("vntts.games.reverse1999.voice_inventory.snapshot_bank") as snapshot,
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data"
            ) as decode,
            patch.object(importer, "_bank_index_is_stale", return_value=False),
            patch.object(
                importer,
                "_cached_narrator_character_voices",
                return_value=(("Rhiannon",), frozenset()),
            ),
        ):
            importer.narrator_characters()
            with patch(
                "vntts.games.reverse1999.voice_inventory._wem_duration",
                side_effect=AssertionError("audio reread"),
            ):
                importer.narrator_characters()
                self.assertEqual(
                    {
                        ref.line_ids[0]: ref.duration_seconds
                        for ref in self.session().references
                    },
                    {"playable-voice:1:main:1": 18.0, "playable-voice:1:main:2": 8.0},
                )
        snapshot.assert_not_called()
        decode.assert_not_called()
        index_path.write_text(json.dumps(index) + "\n")
        self.assertTrue(
            all(ref.duration_seconds is None for ref in self.session().references)
        )

    def test_selected_only_decode_and_digest_bound_reuse(self):
        self.rows.append(self.line("playable-voice:1:main:2", 2, 22))
        self.write_inputs()
        session = self.session()
        reference = next(
            item
            for item in session.references
            if item.line_ids == (self.rows[0]["line_id"],)
        )
        runner = Mock()
        with (
            patch(
                "vntts.games.reverse1999.voice_inventory.snapshot_bank",
                return_value=self.snapshot,
            ),
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data",
                side_effect=self.decode,
            ) as decode,
        ):
            manifest = session.prepare(
                reference.source_id, decoder=self.decoder, runner=runner
            )
            (voice,) = CharacterVoiceRegistry.from_file(manifest).unique_voices()
            self.assertEqual(voice.source_character, "Rhiannon")
            self.assertIsNone(voice.reference_transcript)
            saved = json.loads(manifest.read_text())["voices"][0]
            self.assertEqual(saved["vntts.game_reference"]["subtitle"], self.text)
            self.assertEqual(
                CharacterVoiceRegistry.from_file(manifest).resolve_source(
                    reference.source_id
                ),
                voice,
            )
            self.assertEqual(decode.call_args.args[0], b"exact media")
            self.assertIs(decode.call_args.kwargs["runner"], runner)
            with (
                patch(
                    "vntts.games.reverse1999.voice_inventory.snapshot_bank",
                    side_effect=AssertionError("bank reread"),
                ),
                patch(
                    "vntts.games.reverse1999.voice_inventory.analyze_reference_bytes",
                    side_effect=AssertionError("WAV reanalyzed"),
                ),
            ):
                self.assertEqual(
                    session.prepare(
                        reference.source_id, decoder=self.decoder, for_cloning=False
                    ),
                    manifest,
                )
                self.assertEqual(
                    session.prepare(reference.source_id, decoder=self.decoder), manifest
                )
            self.assertEqual(
                self.session().prepare(reference.source_id, decoder=self.decoder),
                manifest,
            )
            self.decoder.assert_called_once()
            decode.assert_called_once()
            voice.reference.write_bytes(b"altered cache")
            session.prepare(reference.source_id, decoder=self.decoder)
            self.assertEqual(decode.call_count, 2)

    def test_cached_game_route_matches_the_saved_audio_across_catalog_revisions(self):
        session = self.session()
        original = session.references[0].source_id
        with (
            patch(
                "vntts.games.reverse1999.voice_inventory.snapshot_bank",
                return_value=self.snapshot,
            ),
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data",
                side_effect=self.decode,
            ),
        ):
            manifest = session.prepare(original, decoder=self.decoder)
        digest = hashlib.sha256(
            (manifest.parent / "reference.wav").read_bytes()
        ).hexdigest()
        self.rows.append(self.line("playable-voice:1:main:2", 2, 22))
        self.write_inputs()
        reopened = self.session()
        current = next(
            ref.source_id
            for ref in reopened.references
            if ref.line_ids == (self.rows[0]["line_id"],)
        )
        self.assertNotEqual(original, current)
        self.assertEqual(reopened.previous_recording_ids, {(original, digest): current})
        manifest.write_text("invalid")
        self.assertFalse(self.session().previous_recording_ids)

    def test_short_recording_is_listenable_but_cannot_be_cloned(self):
        session = self.session()
        source_id = session.references[0].source_id

        def short_decode(payload, output, *args, **kwargs):
            Path(output).write_bytes(clean_wav_bytes(seconds=0.5))

        with (
            patch(
                "vntts.games.reverse1999.voice_inventory.snapshot_bank",
                return_value=self.snapshot,
            ),
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data",
                side_effect=short_decode,
            ),
        ):
            manifest = session.prepare(
                source_id, decoder=self.decoder, for_cloning=False
            )
            self.assertTrue(manifest.is_file())
            with self.assertRaisesRegex(
                StoryVoiceCandidateError, "at least one second"
            ):
                session.prepare(source_id, decoder=self.decoder)
            self.decoder.assert_called_once()

    def test_conflicting_owner_is_never_offered_and_transcripts_follow_policy(self):
        self.rows.append(
            self.line("another-owner", 1, 11, character="Another character")
        )
        self.write_inputs()
        self.assertEqual(self.session("audio-only").references, ())
        self.rows[-1] = self.line(
            "other-transcript", 1, 11, text="A different transcript."
        )
        self.write_inputs()
        self.assertEqual(self.session().references, ())
        self.assertIsNone(self.session("audio-only").references[0].transcript)

    def test_changed_route_or_input_does_not_invoke_decoder(self):
        session = self.session()
        source_id = session.references[0].source_id
        snapshot = BankSnapshot(self.bank, self.bank_digest, {11: b"exact media"}, {})
        with patch(
            "vntts.games.reverse1999.voice_inventory.snapshot_bank",
            return_value=snapshot,
        ):
            with self.assertRaisesRegex(StoryVoiceCandidateError, "route changed"):
                session.prepare(source_id, decoder=self.decoder)
        (self.output / "narrator-index.jsonl").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(StoryVoiceCandidateError, "catalog changed"):
            session.prepare(source_id, decoder=self.decoder)
        self.decoder.assert_not_called()

    def test_selected_streamed_recording_reads_full_external_media(self):
        path = self.output / "english-bank-index.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["banks"][0]["events"][0]["streamed_media_ids"] = [11]
        document["banks"][0]["media_directory"] = "Media"
        path.write_text(json.dumps(document), encoding="utf-8")
        media = self.root / "Media"
        media.mkdir()
        (media / "11.wem").write_bytes(b"complete streamed recording")
        session = self.session()
        snapshot = BankSnapshot(
            self.bank,
            self.bank_digest,
            {11: b"prefetch"},
            {wwise_event_id("voice_1"): (11,)},
            {wwise_event_id("voice_1"): (11,)},
        )
        with (
            patch(
                "vntts.games.reverse1999.voice_inventory.snapshot_bank",
                return_value=snapshot,
            ),
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data",
                side_effect=self.decode,
            ) as decode,
        ):
            session.prepare(session.references[0].source_id, decoder=self.decoder)
            self.assertEqual(decode.call_args.args[0], b"complete streamed recording")

    def test_overlapping_sessions_publish_one_reference(self):
        first, second = self.session(), self.session()
        started, release = Event(), Event()

        def delayed_decode(*args, **kwargs):
            started.set()
            self.assertTrue(release.wait(5))
            self.decode(*args, **kwargs)

        with (
            patch(
                "vntts.games.reverse1999.voice_inventory.snapshot_bank",
                return_value=self.snapshot,
            ),
            patch(
                "vntts.games.reverse1999.voice_inventory.decode_reference_data",
                side_effect=delayed_decode,
            ) as decode,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first_result = pool.submit(
                first.prepare, first.references[0].source_id, decoder=self.decoder
            )
            self.assertTrue(started.wait(5))
            second_result = pool.submit(
                second.prepare, second.references[0].source_id, decoder=self.decoder
            )
            release.set()
            self.assertEqual(first_result.result(5), second_result.result(5))
            decode.assert_called_once()
            self.decoder.assert_called_once()

    def test_missing_indexed_bank_has_a_useful_error(self):
        path = self.output / "english-bank-index.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["banks"] = []
        path.write_text(json.dumps(document), encoding="utf-8")
        session = self.session()
        with self.assertRaisesRegex(StoryVoiceCandidateError, "bank is absent"):
            session.prepare(session.references[0].source_id, decoder=self.decoder)
        self.decoder.assert_not_called()

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires FIFO support")
    def test_nonregular_bank_is_rejected_before_snapshot(self):
        session = self.session()
        self.bank.unlink()
        os.mkfifo(self.bank)
        with patch("vntts.games.reverse1999.voice_inventory.snapshot_bank") as snapshot:
            with self.assertRaisesRegex(RuntimeError, "regular file"):
                session.prepare(session.references[0].source_id, decoder=self.decoder)
            snapshot.assert_not_called()
        self.decoder.assert_not_called()


if __name__ == "__main__":
    unittest.main()

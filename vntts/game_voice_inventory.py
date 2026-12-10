"""List installed spoken recordings before decoding the selected reference."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from durable_file import atomic_write_json
from r1999extractor.playable_voice import validate_bank_index_document
from r1999extractor.player_voice_cache import player_voice_cache
from r1999extractor.reverse1999_index import (
    bank_external_media_root,
    bank_source_path,
)
from r1999extractor.reverse1999_voice_import import (
    REFERENCE_DECODE_VERSION,
    decode_reference_data,
)
from r1999extractor.story_audio import (
    AudioConfiguration,
    StoryAudioResolver,
    wwise_event_id,
)
from r1999extractor.story_voice_candidates import (
    StoryVoiceCandidateError,
    StoryVoiceLine,
    _collect_story_voice_inventory,
    is_playable_main_voice_reference,
    snapshot_bank,
)
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.authoring.advisory_lock import exclusive_advisory_lock
from vntts.content_revision import SourceSignature, source_signature
from vntts.path_safety import (
    contained_no_replace_destination,
    contained_regular_file,
    read_regular_bytes,
)
from vntts.reference_quality import analyze_reference_bytes


def _identity(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class GameVoiceReference:
    source_id: str
    character: str
    transcript: str | None
    source_bank: str
    line_ids: tuple[str, ...]
    collection_title: str | None = None


@dataclass(frozen=True)
class _PreparedReference:
    manifest: Path
    sources: dict[Path, SourceSignature]
    files: dict[Path, SourceSignature]
    rejection_reasons: tuple[str, ...]


class GameVoiceReferenceSession:
    """Keep a cold catalog; validate and decode only the chosen exact route."""

    def __init__(
        self, data_directory: Path, character: str, *, admission_policy: str
    ) -> None:
        self.character = character
        self.admission_policy = admission_policy
        root = Path(data_directory).expanduser().resolve() / "reverse1999"
        target = contained_regular_file(root, "story-index.jsonl", "Story index")
        bank_index = contained_regular_file(
            root, "english-bank-index.json", "Bank index"
        )
        reference_index = root / "narrator-index.jsonl"
        if reference_index.exists() or reference_index.is_symlink():
            contained_regular_file(root, reference_index.name, "Reference index")
        else:
            reference_index = target
        self._inputs = {
            path: source_signature(path)
            for path in {target, reference_index, bank_index}
        }
        cache = player_voice_cache(
            roles=(character,),
            data_directory=data_directory,
            reference_admission_policy=admission_policy,
        )
        offsets = reference_index.with_suffix(".voices.json")
        if offsets.exists() or offsets.is_symlink():
            contained_regular_file(root, offsets.name, "Reference inventory cache")
            source_signature(offsets)
        lines, digest, _, _, _, owners = _collect_story_voice_inventory(
            cache.reference_story_index,
            cache.roles,
            reference_index_cache=(offsets, cache.reference_story_sha256),
        )
        if digest != cache.reference_story_sha256:
            raise StoryVoiceCandidateError(
                "Game reference catalog changed. Reload the voices."
            )
        self._bank_index = bank_index
        self.identity = _identity(
            (cache.manifest_path.parent.name, REFERENCE_DECODE_VERSION)
        )
        self._output = contained_no_replace_destination(
            root, "voice-recordings", "Voice cache"
        )
        grouped: dict[tuple[str, str | None, int], list[StoryVoiceLine]] = {}
        for line in lines:
            if len(line.source_media_ids) != 1:
                continue
            if line.line_id.startswith(
                "playable-voice:"
            ) and not is_playable_main_voice_reference(line.line_id, line.source_bank):
                continue
            media_id = line.source_media_ids[0]
            if owners.get((line.source_bank, media_id), set()) != {
                (normalize_character_name(line.character), line.portrait)
            }:
                continue
            grouped.setdefault((line.source_bank, line.portrait, media_id), []).append(
                line
            )
        references = []
        self._lines: dict[str, tuple[StoryVoiceLine, ...]] = {}
        for key, group in sorted(grouped.items(), key=lambda item: str(item[0])):
            group = sorted(group, key=lambda line: line.line_id)
            transcript = (
                group[0].text
                if len({line.text_sha256 for line in group}) == 1
                else None
            )
            if transcript is None and admission_policy == "transcript-bound":
                continue
            identity = _identity(
                (
                    self.identity,
                    key,
                    [(line.line_id, line.text_sha256) for line in group],
                )
            )
            source_id = (
                f"character:{normalize_character_name(f'Game reference {identity}')}"
            )
            self._lines[source_id] = tuple(group)
            references.append(
                GameVoiceReference(
                    source_id,
                    group[0].character,
                    transcript,
                    group[0].source_bank,
                    tuple(line.line_id for line in group),
                    group[0].collection_title,
                )
            )
        self.references = tuple(references)
        self._prepared: dict[str, _PreparedReference] = {}
        self._validate_inputs()

    @cached_property
    def _index(self) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            validate_bank_index_document(
                json.loads(read_regular_bytes(self._bank_index))
            ),
        )

    def _validate_inputs(self) -> None:
        if any(
            source_signature(path) != signature
            for path, signature in self._inputs.items()
        ):
            raise StoryVoiceCandidateError(
                "Game reference catalog changed. Reload the voices."
            )

    def prepare(
        self,
        source_id: str,
        *,
        decoder: Callable[[], Path],
        runner: Callable[..., object] | None = None,
        for_cloning: bool = True,
    ) -> Path:
        self._validate_inputs()
        selected = self._lines.get(source_id)
        if not selected:
            raise StoryVoiceCandidateError(
                "Selected game recording is no longer available"
            )
        reference = next(
            item for item in self.references if item.source_id == source_id
        )
        previous = self._prepared.get(source_id)
        if previous is not None:
            self._validate_sources(previous.sources)
            try:
                unchanged = all(
                    source_signature(path) == signature
                    for path, signature in previous.files.items()
                )
            except OSError:
                unchanged = False
            if unchanged:
                self._check_cloning(previous.rejection_reasons, for_cloning)
                return previous.manifest
        line = selected[0]
        bank_entry = next(
            (
                entry
                for entry in self._index["banks"]
                if entry["filename"].casefold() == line.source_bank.casefold()
            ),
            None,
        )
        if bank_entry is None:
            raise StoryVoiceCandidateError(
                f"Selected recording bank is absent from the installed index: {line.source_bank}"
            )
        bank_path = bank_source_path(self._index, bank_entry)
        bank_signature = source_signature(bank_path)
        snapshot = snapshot_bank(self._index, line.source_bank)
        resolver = StoryAudioResolver(
            {
                item.source_audio_id: AudioConfiguration(
                    item.source_audio_id,
                    item.source_event,
                    item.source_bank,
                    "game_reference",
                )
                for item in selected
            },
            self._index,
        )
        media_id = line.source_media_ids[0]
        resolutions = []
        for item in selected:
            resolution = resolver.resolve(item.source_audio_id)
            event_id = wwise_event_id(item.source_event)
            if (
                snapshot.routes.get(event_id) != item.source_media_ids
                or resolution.status != "installed"
                or resolution.bank != item.source_bank
                or resolution.event != item.source_event
                or resolution.media_ids != item.source_media_ids
                or resolution.available_media_ids != item.source_media_ids
                or snapshot.streamed_routes.get(event_id, ())
                != resolution.streamed_media_ids
            ):
                raise StoryVoiceCandidateError(
                    f"Exact bank route changed for {item.line_id}"
                )
            resolutions.append(resolution)
        source_modes = {
            media_id in item.streamed_media_ids or media_id not in snapshot.media
            for item in resolutions
        }
        if len(source_modes) != 1:
            raise StoryVoiceCandidateError(
                "Conflicting embedded and streamed game recording routes"
            )
        signatures = {bank_path: bank_signature}
        if True in source_modes:
            external_root = bank_external_media_root(self._index, bank_entry)
            external = contained_regular_file(
                external_root, f"{media_id}.wem", "Game recording"
            )
            signatures[external] = source_signature(external)
        payload = resolver.read_media(
            resolutions[0], media_id, embedded_media=snapshot.media
        )
        self._validate_sources(signatures)
        evidence = {
            "version": 1,
            "source_id": source_id,
            "catalog_identity": self.identity,
            "source_bank": line.source_bank,
            "source_bank_sha256": snapshot.sha256,
            "source_sha256": hashlib.sha256(payload).hexdigest(),
            "media_id": media_id,
            "line_ids": list(reference.line_ids),
            "decode_version": REFERENCE_DECODE_VERSION,
            "admission_policy": self.admission_policy,
        }
        self._output.mkdir(exist_ok=True)
        directory = contained_no_replace_destination(
            self._output, _identity(evidence), "Voice cache"
        )
        directory.mkdir(exist_ok=True)
        manifest = contained_no_replace_destination(
            directory, "manifest.json", "Voice manifest"
        )
        wav = contained_no_replace_destination(
            directory, "reference.wav", "Voice reference"
        )
        voice = {
            "character": f"Game reference {source_id.removeprefix('character:gamereference')}",
            "speaker": source_id.removeprefix("character:"),
            "aliases": [],
            "references": ["reference.wav"],
            "vntts.source_character": reference.character,
            "vntts.reference_transcript": reference.transcript,
            "vntts.game_reference": evidence,
        }
        expected = {"version": 2, "voices": [voice]}
        guard = contained_no_replace_destination(
            directory, ".prepare.guard", "Voice cache guard"
        )
        with exclusive_advisory_lock(guard, blocking=True):
            decoded = self._cached_reference(manifest, wav, expected)
            if decoded is None:
                with TemporaryDirectory(
                    prefix=".reference-", dir=directory
                ) as temporary:
                    staged = Path(temporary) / "reference.wav"
                    decode_reference_data(
                        payload,
                        staged,
                        media_id,
                        decoder(),
                        bank=line.source_bank,
                        **({"runner": runner} if runner is not None else {}),
                    )
                    decoded = read_regular_bytes(staged)
                    self._validate_sources(signatures)
                    # Publish playable audio even if cloning preflight will reject it.
                    quality = analyze_reference_bytes(decoded, path=wav)
                    evidence["reference_sha256"] = quality["sha256"]
                    os.replace(staged, wav)
                    atomic_write_json(manifest, expected)
            else:
                quality = analyze_reference_bytes(decoded, path=wav)
            self._validate_sources(signatures)
            self._prepared[source_id] = _PreparedReference(
                manifest,
                signatures,
                {path: source_signature(path) for path in (manifest, wav)},
                tuple(quality["rejection_reasons"]),
            )
        self._check_cloning(tuple(quality["rejection_reasons"]), for_cloning)
        return manifest

    @staticmethod
    def _check_cloning(reasons: tuple[str, ...], for_cloning: bool) -> None:
        if for_cloning and reasons:
            if "duration-under-1-second" in reasons:
                message = "Choose a recording at least one second long."
            elif "duration-over-30-seconds" in reasons:
                message = "Choose a recording up to 30 seconds long."
            else:
                message = "This recording did not pass the audio quality check. Choose another recording."
            error = StoryVoiceCandidateError(message)
            error.add_note(", ".join(reasons))
            raise error

    def _validate_sources(self, signatures: dict[Path, SourceSignature]) -> None:
        self._validate_inputs()
        if any(
            source_signature(path) != signature
            for path, signature in signatures.items()
        ):
            raise StoryVoiceCandidateError(
                "Installed game audio changed. Reload the voices."
            )

    @staticmethod
    def _cached_reference(manifest: Path, wav: Path, expected: dict) -> bytes | None:
        try:
            source_signature(manifest)
            source_signature(wav)
            saved = json.loads(read_regular_bytes(manifest))
            digest = saved["voices"][0]["vntts.game_reference"].pop("reference_sha256")
            if saved == expected:
                decoded = read_regular_bytes(wav)
                if hashlib.sha256(decoded).hexdigest() == digest:
                    return decoded
        except OSError, ValueError, KeyError, TypeError, IndexError, AttributeError:
            pass
        return None

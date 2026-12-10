"""List installed spoken recordings before decoding the selected reference."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from functools import cached_property
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from durable_file import atomic_write_json
from r1999extractor.playable_voice import validate_bank_index_document
from r1999extractor.player_voice_cache import player_voice_cache
from r1999extractor.reverse1999_index import (
    Reverse1999IndexError,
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
    open_regular_binary,
    read_regular_bytes,
)
from vntts.reference_quality import analyze_reference_bytes


def _identity(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _chunks(
    source: BufferedReader, start: int, end: int, *, word_aligned: bool = False
) -> Iterator[tuple[bytes, int, int]]:
    while start + 8 <= end:
        source.seek(start)
        header = source.read(8)
        if len(header) != 8:
            return
        name, size = struct.unpack("<4sI", header)
        offset = start + 8
        if offset + size > end:
            return
        yield name, offset, size
        start = offset + size + (size % 2 if word_aligned else 0)


def _wem_duration(source: BufferedReader, start: int, size: int) -> float | None:
    if size < 12:
        return None
    source.seek(start)
    header = source.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return None
    end = start + 8 + struct.unpack_from("<I", header, 4)[0]
    if end > start + size:
        return None
    rate = encoding = block_align = samples = 0
    for name, offset, length in _chunks(source, start + 12, end, word_aligned=True):
        if name == b"fmt " and length >= 16:
            source.seek(offset)
            fmt = source.read(min(length, 28))
            if len(fmt) < 16:
                return None
            encoding, _channels, rate, _bitrate, block_align = struct.unpack_from(
                "<HHIIH", fmt
            )
            # Modern Wwise Vorbis stores the sample count inside the fmt extension.
            if encoding == 0xFFFF and length == 66 and len(fmt) == 28:
                samples = struct.unpack_from("<I", fmt, 24)[0]
        elif name == b"vorb" and length >= 4:
            source.seek(offset)
            count = source.read(4)
            if len(count) == 4:
                samples = int.from_bytes(count, "little")
        elif name == b"data" and encoding == 1 and block_align:
            samples = length // block_align
        if rate and samples and encoding in (1, 0xFFFF):
            return samples / rate
    return None


def _embedded_durations(path: Path, media_ids: set[int]) -> dict[int, float]:
    if not media_ids:
        return {}
    with open_regular_binary(path) as source:
        sections = {
            name: (offset, size)
            for name, offset, size in _chunks(
                source, 0, os.fstat(source.fileno()).st_size
            )
        }
        if b"DIDX" not in sections or b"DATA" not in sections:
            return {}
        directory, directory_size = sections[b"DIDX"]
        start, size = sections[b"DATA"]
        if directory_size % 12:
            return {}
        source.seek(directory)
        entries = source.read(directory_size)
        if len(entries) != directory_size:
            return {}
        return {
            media_id: duration
            for media_id, offset, length in struct.iter_unpack("<III", entries)
            if media_id in media_ids
            and offset + length <= size
            and (duration := _wem_duration(source, start + offset, length)) is not None
        }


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

    def reference_durations(self) -> dict[str, float]:
        """Read exact source duration metadata independently of voice preparation."""
        self._validate_inputs()
        index = self._index
        banks = {bank["filename"].casefold(): bank for bank in index["banks"]}
        grouped: dict[str, list[tuple[str, tuple[StoryVoiceLine, ...]]]] = {}
        for source_id, lines in self._lines.items():
            grouped.setdefault(lines[0].source_bank.casefold(), []).append(
                (source_id, lines)
            )
        durations = {}
        for name, references in grouped.items():
            bank = banks.get(name)
            if bank is None:
                continue
            try:
                bank_path = bank_source_path(index, bank)
                installed = bank_path.stat()
            except OSError, Reverse1999IndexError:
                continue
            if (installed.st_size, installed.st_mtime_ns) != (
                bank["size"],
                bank["mtime_ns"],
            ):
                continue
            embedded_ids = set(bank.get("embedded_media_ids", ()))
            routes = {route["event_id"]: route for route in bank.get("events", ())}
            embedded = {}
            for source_id, lines in references:
                media_id = lines[0].source_media_ids[0]
                events = [
                    routes.get(wwise_event_id(line.source_event), {}) for line in lines
                ]
                if any(event.get("media_ids") != [media_id] for event in events):
                    continue
                modes = {
                    media_id not in embedded_ids
                    or media_id in event.get("streamed_media_ids", ())
                    for event in events
                }
                if modes == {False}:
                    embedded[media_id] = source_id
                elif modes == {True}:
                    with suppress(OSError, ValueError, Reverse1999IndexError):
                        path = contained_regular_file(
                            bank_external_media_root(index, bank),
                            f"{media_id}.wem",
                            "Game recording",
                        )
                        with open_regular_binary(path) as media:
                            duration = _wem_duration(
                                media, 0, os.fstat(media.fileno()).st_size
                            )
                        if duration is not None:
                            durations[source_id] = duration
            if embedded:
                with suppress(OSError):
                    timings = _embedded_durations(bank_path, set(embedded))
                    durations.update(
                        (embedded[media_id], value)
                        for media_id, value in timings.items()
                    )
        self._validate_inputs()
        return durations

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

"""Snapshot a saved English Fish job for repeatable private Stories trials."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import soundfile as sf
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
    write_voice_generation_queue,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestError,
    normalize_character_name,
    validate_voice_manifest,
)

from vntts.anecdote_speech import ANECDOTE_LINE_PREFIX, ANECDOTE_SPEECH_FIELD
from vntts.audio.events import FISH_AUDIO_EVENTS_TRANSFORM
from vntts.authoring.bulk_generation import _speech_check_text, is_spoken_queue_item
from vntts.authoring.generation_state import (
    BulkGenerationError,
    generation_state_items,
    load_stable_generation_queue,
)
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.generation_database import read_snapshot, state_path
from vntts.path_safety import contained_regular_file, read_regular_bytes
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.speech.backends.fish.gguf_installation import fish_gguf_ready
from vntts.speech.backends.fish.model import fish_gguf_requested
from vntts.speech.content_advice import normalize_speech_text
from vntts.speech.runtime.platform import is_windows_x64
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    read_voice_reference_bytes,
    synthesis_character_for_line,
)

_BACKEND = "fish-s2-pro"
_TARGET_ROWS = 12
_MIN_ROWS = 8
_MAX_WARMUP_LENGTH = 60
_ENGLISH_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


class StoriesSampleError(RuntimeError):
    """No suitable saved input is available for a paired Stories trial."""


@dataclass(frozen=True)
class _Line:
    item: VoiceGenerationQueueItem
    voice: CharacterVoice
    text: str
    recording: dict[str, object]

    @property
    def reference(self) -> Path:
        return self.voice.references[0]


def _bound_control(queue: VoiceGenerationQueue, name: str, key: str) -> bytes:
    path = contained_regular_file(queue.path.parent, name, "saved Stories control")
    payload = read_regular_bytes(path)
    if sha256(payload).hexdigest() != queue.metadata.get(key):
        raise ValueError(f"Saved {name} has changed")
    return payload


def _saved_recordings(output: Path, queue_digest: str) -> dict[str, dict[str, object]]:
    database = contained_regular_file(
        output, state_path(output).name, "saved generation state"
    )
    sidecars = [
        database.with_name(database.name + suffix)
        for suffix in ("-wal", "-shm", "-journal")
    ]
    if any(path.exists(follow_symlinks=False) for path in sidecars):
        raise ValueError("Saved job has an active SQLite journal")
    state = read_snapshot(read_regular_bytes(database))
    if (
        any(path.exists(follow_symlinks=False) for path in sidecars)
        or state.get("active") is not None
        or state.get("queue_sha256") != queue_digest
    ):
        raise ValueError("Saved recordings do not bind this committed queue")
    return generation_state_items(state)


def _voice_registry(path: Path, payload: bytes) -> CharacterVoiceRegistry:
    manifest = json.loads(payload)
    entries = validate_voice_manifest(manifest)
    voices = []
    for entry, raw in zip(entries, manifest["voices"], strict=True):
        try:
            registry = CharacterVoiceRegistry.from_validated_manifest(
                {**manifest, "voices": [raw]}, (entry,), path
            )
            voice = registry.resolve(entry.character)
        except OSError, VoiceManifestError:
            continue
        if (
            voice
            and voice.references
            and voice.references[0] == path.parent / entry.references[0]
        ):
            voices.append(voice)
    return CharacterVoiceRegistry(voices)


def _ordinary_speech(item: VoiceGenerationQueueItem) -> str | None:
    if (
        item.action != "generate"
        or item.document.get("kind") not in {"dialogue", "narration"}
        or item.line_id.startswith(ANECDOTE_LINE_PREFIX)
        or ANECDOTE_SPEECH_FIELD in item.document
        or item.document.get("source_audio_completeness") == "partial"
        or item.source_audio_status in {"available", "unknown"}
        or not is_spoken_queue_item(item)
    ):
        return None
    text = _speech_check_text(item.text)
    if text is not None and len(_ENGLISH_WORD.findall(text)) >= 3:
        return text
    return None


def _candidate_groups(
    queue: VoiceGenerationQueue,
    recordings: dict[str, dict[str, object]],
    registry: CharacterVoiceRegistry,
) -> dict[tuple[str, str], list[_Line]]:
    groups: dict[tuple[str, str], list[_Line]] = defaultdict(list)
    for item in queue.items:
        row = recordings.get(item.queue_id, {})
        model, profile = row.get("model"), row.get("generation_profile")
        if (
            row.get("provider") != _BACKEND
            or row.get("status") != "approved"
            or row.get("review_status") != "approved"
            or row.get("line_id") != item.line_id
            or row.get("text_sha256") != item.text_sha256
            or row.get("text_transform") not in {None, FISH_AUDIO_EVENTS_TRANSFORM}
            or not isinstance(model, str)
            or not model
            or (is_windows_x64() and not fish_gguf_requested(model))
            or not isinstance(profile, str)
            or not profile
        ):
            continue
        try:
            text = _ordinary_speech(item)
            voice = registry.resolve(
                synthesis_character_for_line(item.speaker, item.voice_character)
            )
        except BulkGenerationError, VoiceManifestError:
            continue
        recorded_voice = normalize_character_name(str(row.get("voice_character") or ""))
        if (
            text
            and voice
            and recorded_voice == normalize_character_name(voice.character)
        ):
            groups[model, profile].append(_Line(item, voice, text, row))
    return groups


def _read_reference(voice: CharacterVoice) -> tuple[str, bytes] | None:
    # Offline Fish conditions on the first clip.
    try:
        clip = read_voice_reference_bytes(voice, voice.references[0])
        if sf.info(BytesIO(clip)).frames:
            return sha256(clip).hexdigest(), clip
    except OSError, ValueError, sf.LibsndfileError:
        pass
    return None


def _verified_recording(output: Path, line: _Line, reference_digest: str) -> bool:
    evidence = line.recording.get("vntts.recorded_voice")
    if isinstance(evidence, dict) and evidence.get("reference_sha256s") != [
        reference_digest
    ]:
        return False
    try:
        wav = contained_regular_file(output, line.recording.get("path"), "approved WAV")
        return wav.suffix.casefold() == ".wav" and sha256_file(
            wav
        ) == line.recording.get("file_sha256")
    except OSError, ValueError:
        return False


def _sample_rows(
    lines: list[_Line], admit: Callable[[_Line], bool]
) -> tuple[_Line, ...]:
    ordered = sorted(lines, key=lambda row: (len(row.text), row.item.queue_id))
    taken: list[_Line] = []
    spoken: set[tuple[str, ...]] = set()
    usage: Counter[Path] = Counter()

    def take(candidates: list[_Line]) -> bool:
        for line in candidates:
            words = normalize_speech_text(line.text)
            if words not in spoken and admit(line):
                spoken.add(words)
                taken.append(line)
                usage[line.reference] += 1
                return True
        return False

    short = [line for line in ordered if len(line.text) <= _MAX_WARMUP_LENGTH]
    if not take(short) or not take(sorted(short, key=lambda row: usage[row.reference])):
        return ()
    usage.clear()
    ordered = [
        line for line in ordered if normalize_speech_text(line.text) not in spoken
    ]
    bands = [
        ordered[i * len(ordered) // 3 : (i + 1) * len(ordered) // 3] for i in range(3)
    ]
    targets = [len(band[len(band) // 2].text) if band else 0 for band in bands]
    while len(taken) < _TARGET_ROWS + 2:
        before = len(taken)
        for band, target in zip(bands, targets, strict=True):
            take(
                sorted(
                    band,
                    key=lambda row: (usage[row.reference], abs(len(row.text) - target)),
                )
            )
            if len(taken) == _TARGET_ROWS + 2:
                break
        if len(taken) == before:
            break
    return tuple(taken) if len(taken) >= _MIN_ROWS + 2 else ()


def _snapshot_job(
    root: Path, directory: Path, output: Path
) -> tuple[PregenerationInput, VoicePlan]:
    queue, queue_digest = load_stable_generation_queue(
        contained_regular_file(directory, "queue.jsonl", "saved Stories queue")
    )
    if str(queue.metadata.get("language", "")).casefold() not in {
        "en",
        "english",
        "en-us",
        "en-gb",
    }:
        raise ValueError("Saved queue is not marked English")
    recordings = _saved_recordings(output, queue_digest)
    manifest_payload = _bound_control(
        queue, "voice-manifest.json", "source_voice_manifest_sha256"
    )
    registry = _voice_registry(directory / "voice-manifest.json", manifest_payload)
    # The generation CLI requires the original narrator even for all-dialogue jobs.
    narrator = registry.resolve("Narrator")
    if not narrator or not (narrator_clip := _read_reference(narrator)):
        raise ValueError("No usable narrator reference in this job")
    groups = _candidate_groups(queue, recordings, registry)
    clips: dict[Path, tuple[str, bytes] | None] = {
        narrator.references[0]: narrator_clip
    }
    admitted: dict[str, bool] = {}

    def admit(line: _Line) -> bool:
        if line.item.queue_id not in admitted:
            if line.reference not in clips:
                clips[line.reference] = _read_reference(line.voice)
            clip = clips[line.reference]
            admitted[line.item.queue_id] = clip is not None and _verified_recording(
                output, line, clip[0]
            )
        return admitted[line.item.queue_id]

    ordered_settings = sorted(
        groups,
        key=lambda setting: max(
            str(line.recording.get("updated_at", "")) for line in groups[setting]
        ),
        reverse=True,
    )
    for model, profile in ordered_settings:
        if is_windows_x64() and not fish_gguf_ready(model):
            continue
        rows = _sample_rows(groups[model, profile], admit)
        if rows:
            break
    else:
        platform = "GGUF " if is_windows_x64() else ""
        raise ValueError(
            f"Saved job has too few eligible English Fish {platform}lines with an installed model, local references and approved WAVs"
        )

    story_payload = _bound_control(
        queue, "story-index.jsonl", "source_story_index_sha256"
    )
    identity = canonical_document_sha256(
        [queue_digest, model, profile, [row.item.queue_id for row in rows]]
    )
    destination = root / f"generation-input-{identity[:16]}"
    destination.mkdir()
    story, manifest, sample_queue = (
        destination / name
        for name in ("story-index.jsonl", "voice-manifest.json", "queue.jsonl")
    )
    story.write_bytes(story_payload)
    manifest.write_bytes(manifest_payload)
    selected_references = {narrator.references[0], *(row.reference for row in rows)}
    for path, clip in clips.items():
        if path in selected_references and clip is not None:
            target = destination / path.relative_to(directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(clip[1])
    story_digest = sha256(story_payload).hexdigest()
    manifest_digest = sha256(manifest_payload).hexdigest()
    metadata = {
        "language": "en",
        "source_story_index": story.name,
        "source_story_index_sha256": story_digest,
        "source_voice_manifest": manifest.name,
        "source_voice_manifest_sha256": manifest_digest,
    }
    game = queue.metadata.get("game")
    if isinstance(game, str):
        metadata["game"] = game
    write_voice_generation_queue(
        sample_queue, metadata, [row.item.document for row in rows]
    )
    return PregenerationInput(
        identity=identity,
        directory=destination,
        story_index=story,
        voice_manifest=manifest,
        queue=sample_queue,
        queue_sha256=sha256_file(sample_queue),
        queue_items=len(rows),
        ready_items=len(rows),
        narrator_fallback_roles=(),
        story_index_sha256=story_digest,
        voice_manifest_sha256=manifest_digest,
        source_audio_semantic_evidence_sha256=None,
    ), VoicePlan(
        job_id=directory.parent.name,
        created_at=str(queue.metadata.get("generated_at") or ""),
        story_index_sha256=story_digest,
        voice_manifest=str(manifest),
        voice_manifest_sha256=manifest_digest,
        synthesis_backend=_BACKEND,
        synthesis_model=model,
        synthesis_language="en",
        synthesis_profile=profile,
        pocket_voice_cloning=False,
        synthesis_controls_sha256=canonical_document_sha256(
            [_BACKEND, model, profile, "en"]
        ),
        groups=(),
    )


def prepare_sample(root: Path) -> tuple[PregenerationInput, VoicePlan]:
    """Write a private sample with two warmup rows followed by the timed rows."""
    root = root.resolve(strict=True)
    if not root.is_dir() or any(root.iterdir()):
        raise StoriesSampleError("Stories sample requires an empty temporary directory")
    jobs = PregenerationJobStore().root.resolve()
    options = []
    for queue in jobs.glob("*/generation-input-*/queue.jsonl"):
        directory = queue.parent
        output = directory.with_name(
            directory.name.replace("generation-input-", "generation-output-", 1)
        )
        if directory.resolve() != directory or output.resolve() != output:
            continue
        try:
            if state_path(output).is_file():
                options.append((queue.stat().st_mtime_ns, directory, output))
        except OSError:
            continue
    reason = "No saved generation queues with SQLite output were found"
    for _, directory, output in sorted(options, reverse=True):
        try:
            return _snapshot_job(root, directory, output)
        except (OSError, ValueError, BulkGenerationError) as error:
            if any(root.iterdir()):
                raise
            reason = str(error)
    raise StoriesSampleError(
        f"No usable English Fish Stories job was found. {reason}. "
        "Close Stories and keep a saved English Fish job with approved WAVs and local references."
    )

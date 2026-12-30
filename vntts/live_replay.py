"""Deterministic live-mode replay from saved game frames."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import stat
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import mkdtemp
from threading import TIMEOUT_MAX, Condition, Event, Lock, RLock, Thread
from time import monotonic
from typing import NotRequired, Protocol, TypeAlias, TypedDict

from durable_file import atomic_write_json
from PIL import Image
from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    GeneratedAudioManifestError,
)

from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    outcome_for_prepared,
)
from vntts.capture.window import WindowGeometry
from vntts.cleanup import cleanup_on_exit
from vntts.cleanup import temporary_directory as owned_temporary_directory
from vntts.cli import cli_error, cli_messages
from vntts.controller import AppController
from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogLayoutSession,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
    recognize_live_frame,
)
from vntts.document_identity import is_lowercase_sha256
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.json_types import decode_json
from vntts.live_replay_capture import REPLAY_FRAME_OCR_REGIONS_KEY
from vntts.numeric_values import optional_finite_number
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRResult
from vntts.path_safety import ensure_separate_output, open_regular_candidate
from vntts.reading.advance.input import InputRequest
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import AudioRouteTrace, RouteDecision, SourceAudioRoute
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    LiveSequencePlan,
    StoryCursor,
)
from vntts.reading.sequence.status import LiveSequenceStatus
from vntts.reading.tracking import SpeechChunk
from vntts.release_backends import POCKET_18M_MODEL, POCKET_DEFAULT_MODEL
from vntts.replay_audio import ReplayAudioOutput
from vntts.settings import (
    AppSettings,
    audio_source_policies,
    default_audio_source_policy,
    normalize_audio_source_policy,
)
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.support import GenerationTimelineLog, generation_timeline_stages
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

_REPLAY_TERMINAL_TIMEOUT_SECONDS = 10.0

LIVE_REPLAY_CORPUS_VERSION = 2
LIVE_REPLAY_CORPUS_VERSIONS = frozenset({1, LIVE_REPLAY_CORPUS_VERSION})
LIVE_REPLAY_SEQUENCE_MODES = frozenset({"shadow", "audio-manual", "audio-auto"})

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
ReplayFrameIdentity: TypeAlias = tuple[int, int]
ReplayRecognition: TypeAlias = tuple[str, str]
ReplayRecognizer: TypeAlias = Callable[[CapturedDialogFrame], ReplayRecognition]
ReplayReport: TypeAlias = dict[str, object]


class ReplayPlayed(TypedDict):
    generation: int
    character: str
    text: str
    line_id: str | None


class SequenceMetrics(TypedDict):
    event_ids: list[str]
    line_ids: list[str | None]
    ocr_calls: int
    bounded_recoveries: int
    key_dispatch_attempts: int
    confirmed_key_dispatches: int


class ReplayLedgerEvent(TypedDict):
    dialogue_index: int | None
    frame_index: int | None
    path: str | None
    sha256: str | None
    consumed: NotRequired[bool]
    skip_reason: NotRequired[str | None]


class ReplayFrameSnapshot(TypedDict):
    frame_index: int
    path: str
    sha256: str
    consumed: bool
    route_kind: str | None


class ReplayDialogueSnapshot(TypedDict):
    dialogue_index: int
    declared_count: int
    consumed_count: int
    skipped_count: int
    frames: list[ReplayFrameSnapshot]


class ReplayFrameSourceSnapshot(TypedDict):
    complete: bool
    declared_count: int
    consumed_count: int
    skipped_count: int
    unmapped_skipped_count: int
    automatic_advance_requests: int
    manual_advance_requests: int
    focus_probe_calls: int
    dialogues: list[ReplayDialogueSnapshot]


class EllipsisSpeakerResolver(Protocol):
    @property
    def speaker_names(self) -> Mapping[str, str]: ...


@dataclass(frozen=True)
class ReplayDialogue:
    frames: tuple[CapturedDialogFrame, ...]
    frame_paths: tuple[str, ...]
    frame_sha256s: tuple[str, ...]
    frame_recognition_sources: tuple[str, ...]
    character: str
    text: str
    event_id: str | None
    line_id: str | None
    expect_playback: bool
    expected_source: str | None


@dataclass(frozen=True)
class GeneratedAudioArtifactBinding:
    relative_path: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class GeneratedAudioManifestBinding:
    root: Path
    relative_path: str
    path: Path
    sha256: str
    artifacts: tuple[GeneratedAudioArtifactBinding, ...]


@dataclass(frozen=True)
class ReplayFileBinding:
    root: Path
    relative_path: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class LiveReplaySequenceExpectation:
    event_ids: tuple[str, ...]
    line_ids: tuple[str | None, ...]
    ocr_calls: int
    bounded_recoveries: int
    key_dispatch_attempts: int
    confirmed_key_dispatches: int

    def to_dict(self) -> SequenceMetrics:
        return {
            "event_ids": list(self.event_ids),
            "line_ids": list(self.line_ids),
            "ocr_calls": self.ocr_calls,
            "bounded_recoveries": self.bounded_recoveries,
            "key_dispatch_attempts": self.key_dispatch_attempts,
            "confirmed_key_dispatches": self.confirmed_key_dispatches,
        }


@dataclass(frozen=True)
class LiveReplaySequenceBinding:
    mode: str
    story_index: ReplayFileBinding
    plan: ReplayFileBinding
    expectation: LiveReplaySequenceExpectation
    focus_probes: tuple[bool, ...] = ()


@dataclass(frozen=True)
class LiveReplayCorpus:
    schema_version: int
    name: str
    fixture_kind: str
    source_sha256: str
    dialogue: tuple[ReplayDialogue, ...]
    story_document: JsonObject
    generated_audio_manifest: GeneratedAudioManifestBinding | None = None
    live_sequence: LiveReplaySequenceBinding | None = None


class ReplayLiveSpeechBackend:
    """No-audio backend used after the production route decision is exercised."""

    name = "replay-live-tts"
    capabilities = SpeechBackendCapabilities(True, False, True)

    def __init__(self, characters: Sequence[object] = ()) -> None:
        unique_characters = tuple(
            dict.fromkeys(
                str(character or "Narrator").strip() or "Narrator"
                for character in characters
            )
        )
        self.registry = CharacterVoiceRegistry(
            [
                CharacterVoice(character, f"replay:{character.casefold()}")
                for character in unique_characters
                if character.casefold() != "narrator"
            ]
        )
        self.narrator_speaker = "Replay Narrator"
        self.narrator_voice: CharacterVoice | None = None

    def prepare_playback(self, character: str, text: str) -> PreparedPlayback:
        return PreparedPlayback(
            (character, text),
            0.0,
            0.0,
            "replay",
            "live:replay-live-tts",
        )

    def play_prepared(
        self,
        prepared: PreparedPlayback,
        *,
        playback_guard: Callable[[], bool] | None = None,
    ) -> PlaybackOutcome:
        completed = playback_guard is None or bool(playback_guard())
        return outcome_for_prepared(
            prepared,
            PlaybackStatus.COMPLETED if completed else PlaybackStatus.INTERRUPTED,
            0.0,
            first_audio_ms=prepared.first_audio_ms if completed else None,
            first_audio_at=monotonic() if completed else None,
        )

    def stop(self) -> bool:
        return False

    def warm_up(self, *, progress: Callable[[int, int, str], None]) -> int:
        return 0

    def has_speaker(self, speaker: str) -> bool:
        return self.registry.resolve(speaker) is not None

    def prepare_synthesis(self, text: str, **options: object) -> PreparedPlayback:
        return self.prepare_playback(str(options.get("character") or "Narrator"), text)

    def synthesize(self, text: str, **options: object) -> PreparedPlayback:
        return self.prepare_synthesis(text, **options)

    def speak(self, text: str, **options: object) -> object:
        playback_guard = options.get("playback_guard")
        if playback_guard is not None and not callable(playback_guard):
            raise TypeError("Replay playback_guard must be callable")
        return self.play_prepared(
            self.prepare_synthesis(text, **options),
            playback_guard=playback_guard,
        )

    def play(self, audio: object, **options: object) -> object:
        if not isinstance(audio, PreparedPlayback):
            raise TypeError("Replay playback requires a PreparedPlayback")
        playback_guard = options.get("playback_guard")
        if playback_guard is not None and not callable(playback_guard):
            raise TypeError("Replay playback_guard must be callable")
        return self.play_prepared(audio, playback_guard=playback_guard)


class ReplayFrameSource:
    def __init__(
        self,
        dialogue: Sequence[ReplayDialogue],
        *,
        focus_probes: Sequence[bool] = (),
    ) -> None:
        self.dialogue = tuple(dialogue)
        self.layout_session = DialogLayoutSession()
        self.dialogue_index = 0
        self.frame_index = 0
        self.advance_requests = 0
        self.manual_advance_requests = 0
        self.focus_probes = list(focus_probes)
        self.focus_probe_calls = 0
        self.completed = Event()
        self.condition = Condition(Lock())
        self.stopped = False
        self.consumed: list[list[bool]] = [
            [False for _frame in item.frames] for item in self.dialogue
        ]
        self.route_kinds: list[list[str | None]] = [
            [None for _frame in item.frames] for item in self.dialogue
        ]
        self.skipped: list[int] = [0 for _item in self.dialogue]
        self.unmapped_skipped = 0

    def capture(self) -> CapturedDialogFrame:
        with self.condition:
            current = self.dialogue[self.dialogue_index]
            frame = current.frames[self.frame_index]
            return self.layout_session.apply(
                frame, context=REPLAY_FRAME_OCR_REGIONS_KEY in frame.image.info
            )

    def get_geometry(self) -> WindowGeometry:
        image = self.capture().image
        return WindowGeometry(0, 0, image.width, image.height)

    def acknowledge(
        self,
        frame: CapturedDialogFrame,
        *,
        route_kind: str = "ocr",
    ) -> ReplayLedgerEvent:
        """Consume one exact declared frame and return its ledger event."""
        identity = _replay_frame_identity(frame)
        with self.condition:
            event = self._event_for_identity(identity)
            expected = self.dialogue_index, self.frame_index
            if identity == expected and not self.consumed[identity[0]][identity[1]]:
                self.consumed[identity[0]][identity[1]] = True
                self.route_kinds[identity[0]][identity[1]] = str(route_kind)
                event["consumed"] = True
                event["skip_reason"] = None
                if self.frame_index + 1 < len(
                    self.dialogue[self.dialogue_index].frames
                ):
                    self.frame_index += 1
                self.condition.notify_all()
                return event
            event["consumed"] = False
            if identity is None or event["dialogue_index"] is None:
                event["skip_reason"] = "not-declared"
            elif self.consumed[identity[0]][identity[1]]:
                event["skip_reason"] = "already-consumed"
            elif identity[0] != self.dialogue_index:
                event["skip_reason"] = "different-dialogue"
            else:
                event["skip_reason"] = "out-of-order"
            if event["dialogue_index"] is not None:
                self.skipped[event["dialogue_index"] - 1] += 1
            else:
                self.unmapped_skipped += 1
            return event

    def acknowledge_route(
        self, frame: CapturedDialogFrame, *, route_kind: str
    ) -> ReplayLedgerEvent:
        """Record a route, preserving an earlier prefix-observation receipt."""
        return self._acknowledge_receipt(frame, route_kind, replace_route_kind=True)

    def acknowledge_observation(
        self, frame: CapturedDialogFrame, *, route_kind: str
    ) -> ReplayLedgerEvent:
        """Record an OCR receipt without penalizing an already routed frame."""
        return self._acknowledge_receipt(frame, route_kind, replace_route_kind=False)

    def _acknowledge_receipt(
        self,
        frame: CapturedDialogFrame,
        route_kind: str,
        *,
        replace_route_kind: bool,
    ) -> ReplayLedgerEvent:
        identity = _replay_frame_identity(frame)
        with self.condition:
            event = self._event_for_identity(identity)
            if (
                identity is not None
                and event["dialogue_index"] is not None
                and self.consumed[identity[0]][identity[1]]
            ):
                if replace_route_kind:
                    self.route_kinds[identity[0]][identity[1]] = str(route_kind)
                event["consumed"] = True
                event["skip_reason"] = None
                return event
        return self.acknowledge(frame, route_kind=route_kind)

    def advance(self) -> bool:
        return self._advance(manual=False)

    def dispatch_input(self, _request: InputRequest) -> AutoAdvanceAttempt:
        """Capture needs the reader lock held by dispatch to publish the next frame."""
        with self.condition:
            if (
                not self.stopped
                and not self.completed.is_set()
                and not self._current_dialogue_consumed()
            ):
                return AutoAdvanceAttempt(False, "visual-wait")
            sent = self._advance_locked(manual=False)
        return AutoAdvanceAttempt(sent, "dispatched" if sent else "dispatch-disabled")

    def manual_advance(self) -> bool:
        return self._advance(manual=True)

    def complete_terminal(self) -> bool:
        with self.condition:
            if (
                self.dialogue_index + 1 == len(self.dialogue)
                and self._current_dialogue_consumed()
            ):
                self.completed.set()
                self.condition.notify_all()
                return True
            return False

    def _advance(self, *, manual: bool) -> bool:
        with self.condition:
            if self.completed.is_set():
                return False
            while not self._current_dialogue_consumed() and not self.stopped:
                self.condition.wait()
            return self._advance_locked(manual=manual)

    def _advance_locked(self, *, manual: bool) -> bool:
        if self.stopped or self.completed.is_set():
            return False
        if manual:
            self.manual_advance_requests += 1
        else:
            self.advance_requests += 1
        if self.dialogue_index + 1 >= len(self.dialogue):
            self.completed.set()
            return False
        self.dialogue_index += 1
        self.frame_index = 0
        return True

    def focus_probe(self) -> bool:
        with self.condition:
            self.focus_probe_calls += 1
            return self.focus_probes.pop(0) if self.focus_probes else True

    is_focused = focus_probe

    def is_final_declared_frame(self, frame: object) -> bool:
        identity = _replay_frame_identity(_replay_frame(frame))
        if identity is None:
            return False
        dialogue_index, frame_index = identity
        return frame_index + 1 == len(self.dialogue[dialogue_index].frames)

    def stop(self) -> None:
        with self.condition:
            self.stopped = True
            self.condition.notify_all()

    def snapshot(self) -> ReplayFrameSourceSnapshot:
        with self.condition:
            dialogues: list[ReplayDialogueSnapshot] = []
            for dialogue_index, dialogue in enumerate(self.dialogue):
                frames: list[ReplayFrameSnapshot] = [
                    {
                        "frame_index": frame_index + 1,
                        "path": dialogue.frame_paths[frame_index],
                        "sha256": dialogue.frame_sha256s[frame_index],
                        "consumed": self.consumed[dialogue_index][frame_index],
                        "route_kind": self.route_kinds[dialogue_index][frame_index],
                    }
                    for frame_index in range(len(dialogue.frames))
                ]
                dialogues.append(
                    {
                        "dialogue_index": dialogue_index + 1,
                        "declared_count": len(frames),
                        "consumed_count": sum(frame["consumed"] for frame in frames),
                        "skipped_count": self.skipped[dialogue_index],
                        "frames": frames,
                    }
                )
            declared_count = sum(item["declared_count"] for item in dialogues)
            consumed_count = sum(item["consumed_count"] for item in dialogues)
            return {
                "complete": consumed_count == declared_count,
                "declared_count": declared_count,
                "consumed_count": consumed_count,
                "skipped_count": sum(item["skipped_count"] for item in dialogues)
                + self.unmapped_skipped,
                "unmapped_skipped_count": self.unmapped_skipped,
                "automatic_advance_requests": self.advance_requests,
                "manual_advance_requests": self.manual_advance_requests,
                "focus_probe_calls": self.focus_probe_calls,
                "dialogues": dialogues,
            }

    def _current_dialogue_consumed(self) -> bool:
        return all(self.consumed[self.dialogue_index])

    def _event_for_identity(self, identity: object) -> ReplayLedgerEvent:
        if (
            not isinstance(identity, tuple)
            or len(identity) != 2
            or not all(isinstance(value, int) for value in identity)
            or identity[0] < 0
            or identity[0] >= len(self.dialogue)
            or identity[1] < 0
            or identity[1] >= len(self.dialogue[identity[0]].frames)
        ):
            return {
                "dialogue_index": None,
                "frame_index": None,
                "path": None,
                "sha256": None,
            }
        dialogue = self.dialogue[identity[0]]
        return {
            "dialogue_index": identity[0] + 1,
            "frame_index": identity[1] + 1,
            "path": dialogue.frame_paths[identity[1]],
            "sha256": dialogue.frame_sha256s[identity[1]],
        }


def _replay_frame(frame: object) -> CapturedDialogFrame:
    if not isinstance(frame, CapturedDialogFrame):
        raise TypeError("Live replay callback received a non-dialog frame")
    return frame


def _replay_frame_identity(frame: CapturedDialogFrame) -> ReplayFrameIdentity | None:
    identity = frame.image.info.get("vntts_replay_declared_identity")
    if (
        not isinstance(identity, tuple)
        or len(identity) != 2
        or not all(isinstance(value, int) for value in identity)
    ):
        return None
    return identity[0], identity[1]


class ReplayPipelineRecorder:
    """Split production timelines from sequence-specific replay evidence."""

    def __init__(self, maximum_entries: int) -> None:
        self.timelines = GenerationTimelineLog(maximum_entries=maximum_entries)
        self.events: list[JsonObject] = []
        self.lock = RLock()

    def record(
        self,
        stage: str,
        generation: int,
        occurred_at: float,
        **details: object,
    ) -> bool:
        if stage in generation_timeline_stages:
            return bool(
                self.timelines.record(stage, generation, occurred_at, **details)
            )
        event = {
            "stage": str(stage),
            "generation": int(generation),
            **{key: _json_safe(value) for key, value in details.items()},
        }
        with self.lock:
            self.events.append(event)
        return True

    def sequence_snapshot(self) -> list[JsonObject]:
        with self.lock:
            return list(self.events)


class _ReplaySnapshots:
    """Retain replay files until the worker owner confirms safe release."""

    def __init__(self) -> None:
        self.directories: list[str] = []
        self.wait_for: Event | None = None

    def create_directory(self, prefix: str) -> str:
        directory = mkdtemp(prefix=prefix)
        self.directories.append(directory)
        return directory

    def close(self) -> None:
        if not self.directories:
            return
        completed = self.wait_for
        if completed is None or completed.is_set():
            self._remove_directories()
            return
        try:
            Thread(
                target=partial(self._close_after_drain, completed),
                name="replay-snapshot-release",
                daemon=True,
            ).start()
        except BaseException as error:
            error.add_note(f"Replay snapshots retained: {self.directories}")
            raise

    def _close_after_drain(self, completed: Event) -> None:
        if completed.wait() and completed.is_set():
            self._remove_directories()

    def _remove_directories(self) -> None:
        with ExitStack() as cleanup:
            for directory in reversed(tuple(self.directories)):
                cleanup.enter_context(
                    cleanup_on_exit(
                        partial(self._remove_directory, directory),
                        description=f"Replay snapshot {directory}",
                    )
                )

    def _remove_directory(self, directory: str) -> None:
        try:
            shutil.rmtree(directory)
        except BaseException as error:
            error.add_note(f"Replay snapshot retained: {directory}")
            raise
        self.directories.remove(directory)


@contextmanager
def _replay_snapshot_directory(
    prefix: str, snapshots: _ReplaySnapshots | None
) -> Generator[str, None, None]:
    if snapshots is None:
        with owned_temporary_directory(prefix=prefix) as directory:
            yield directory
    else:
        yield snapshots.create_directory(prefix)


def _shutdown_replay_executors(
    executors: Sequence[ThreadPoolExecutor], *, wait: bool, cancel_futures: bool
) -> None:
    with ExitStack() as cleanup:
        for executor in reversed(executors):
            cleanup.enter_context(
                cleanup_on_exit(
                    partial(
                        executor.shutdown, wait=wait, cancel_futures=cancel_futures
                    ),
                    description="Replay executor shutdown",
                )
            )


def _shutdown_legacy_replay(
    frame_source: ReplayFrameSource,
    reader: LiveDialogReader,
    executors: Sequence[ThreadPoolExecutor],
    router: GeneratedAudioFallbackBackend,
    completed: Event,
) -> None:
    stops_succeeded = False
    reader_stop_confirmed = False

    def seal_reader() -> None:
        nonlocal reader_stop_confirmed
        try:
            reader.shutdown()
        finally:
            reader_stop_confirmed = (
                reader.shutdown_started is True and reader.stop_event.is_set() is True
            )

    def stop_reader() -> None:
        nonlocal reader_stop_confirmed
        reader.stop()
        reader_stop_confirmed = True

    def finish(*, cancel_futures: bool = True) -> None:
        _shutdown_replay_executors(executors, wait=True, cancel_futures=cancel_futures)
        if reader_stop_confirmed:
            # Joined workers no longer use snapshots, even if router.stop fails.
            with cleanup_on_exit(completed.set, description="Replay drain completion"):
                router.stop()

    def defer() -> None:
        with cleanup_on_exit(
            lambda: Thread(
                target=partial(finish, cancel_futures=False),
                name="replay-shutdown-drain",
                daemon=True,
            ).start(),
            description="Background replay drain",
        ):
            _shutdown_replay_executors(executors, wait=False, cancel_futures=True)

    def drain() -> None:
        wait_succeeded = False

        def finish_or_defer() -> None:
            if wait_succeeded:
                finish()
            else:
                with cleanup_on_exit(defer, description="Deferred replay shutdown"):
                    seal_reader()

        with cleanup_on_exit(finish_or_defer, description="Replay pipeline drain"):
            if stops_succeeded:
                reader.wait()
                wait_succeeded = True

    with cleanup_on_exit(drain, description="Legacy replay drain"):
        with cleanup_on_exit(stop_reader, description="Legacy reader stop"):
            frame_source.stop()
        stops_succeeded = True


def _positive_replay_seconds(value: float, name: str) -> float:
    message = f"Live replay {name} must be finite and positive"
    try:
        seconds = optional_finite_number(float(value))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if seconds is None or seconds <= 0:
        raise ValueError(message)
    return seconds


def _replay_timeout_seconds(value: float) -> float:
    seconds = _positive_replay_seconds(value, "timeout")
    if seconds > TIMEOUT_MAX:
        raise ValueError("Live replay timeout exceeds the thread timeout range")
    return seconds


def _replay_confirmation_seconds(interval_seconds: float) -> float:
    interval = _positive_replay_seconds(interval_seconds, "interval")
    confirmation = max(5.0, interval * 10)
    if confirmation >= _REPLAY_TERMINAL_TIMEOUT_SECONDS:
        raise ValueError(
            "Live replay interval must keep confirmation before terminal timeout"
        )
    return confirmation


class LiveReplayRunner:
    def __init__(
        self,
        corpus: LiveReplayCorpus,
        *,
        recognizer: ReplayRecognizer | None = None,
        interval_seconds: float = 0.01,
        timeout_seconds: float = 30.0,
        audio_source_policy: str = default_audio_source_policy,
    ) -> None:
        if not corpus.dialogue:
            raise ValueError("Live replay corpus has no dialogue frames")
        self.corpus = corpus
        self.uses_default_recognizer = recognizer is None
        self.recognizer = recognizer or _recognize_replay_frame
        self.interval_seconds = _positive_replay_seconds(interval_seconds, "interval")
        self.timeout_seconds = _replay_timeout_seconds(timeout_seconds)
        _replay_confirmation_seconds(self.interval_seconds)
        self.audio_source_policy = normalize_audio_source_policy(audio_source_policy)

    def run(self) -> ReplayReport:
        _replay_confirmation_seconds(self.interval_seconds)
        _replay_timeout_seconds(self.timeout_seconds)
        snapshots = _ReplaySnapshots()
        with cleanup_on_exit(snapshots.close, description="Replay snapshot cleanup"):
            with (
                _generated_audio_index_snapshot(
                    self.corpus.generated_audio_manifest, snapshots=snapshots
                ) as generated_audio_index,
                _live_sequence_snapshot(
                    self.corpus.live_sequence, snapshots=snapshots
                ) as sequence,
            ):
                if sequence is not None:
                    return self._run_sequence(
                        generated_audio_index, *sequence, snapshots
                    )
                return self._run_legacy(generated_audio_index, snapshots)

    def _provenance(self) -> dict[str, object]:
        manifest = self.corpus.generated_audio_manifest
        return {
            "corpus_sha256": self.corpus.source_sha256,
            "generated_audio_manifest_sha256": manifest.sha256 if manifest else None,
            "generated_audio_artifacts": (
                [
                    {"path": artifact.relative_path, "sha256": artifact.sha256}
                    for artifact in manifest.artifacts
                ]
                if manifest
                else []
            ),
            "recognition_sources": sorted(
                {
                    source
                    for dialogue in self.corpus.dialogue
                    for source in dialogue.frame_recognition_sources
                }
            ),
        }

    def _create_audio_stack(
        self,
        generated_audio_index: GeneratedAudioIndex | None,
        resolver: DialogueMatcher,
    ) -> tuple[
        ReplayLiveSpeechBackend,
        GeneratedAudioLibrary | None,
        ReplayAudioOutput,
        GeneratedAudioFallbackBackend,
    ]:
        library = (
            GeneratedAudioLibrary(generated_audio_index)
            if generated_audio_index is not None
            and self.audio_source_policy != "live-tts-only"
            else None
        )
        live_backend = ReplayLiveSpeechBackend(
            _replay_voice_characters(self.corpus.dialogue, library)
        )
        audio_output = ReplayAudioOutput()
        router = GeneratedAudioFallbackBackend(
            live_backend,
            library,
            resolver,
            audio_source_policy=self.audio_source_policy,
            audio_output=audio_output,
        )
        router.set_live_mode_active(True)
        return live_backend, library, audio_output, router

    def _run_legacy(
        self,
        generated_audio_index: GeneratedAudioIndex | None,
        snapshots: _ReplaySnapshots,
    ) -> ReplayReport:
        frame_source = ReplayFrameSource(self.corpus.dialogue)
        resolver = DialogueMatcher.from_document(self.corpus.story_document)
        _live_backend, library, audio_output, router = self._create_audio_stack(
            generated_audio_index,
            resolver,
        )
        timelines = GenerationTimelineLog(maximum_entries=len(self.corpus.dialogue) + 1)
        played: list[ReplayPlayed] = []
        routes: list[dict[str, object]] = []
        errors: list[Exception] = []
        advance_states: list[dict[str, object]] = []
        recognized_frames: list[dict[str, object]] = []

        def recognize(frame: object) -> ReplayRecognition:
            replay_frame = _replay_frame(frame)
            result = self.recognizer(replay_frame)
            ledger_event = frame_source.acknowledge(replay_frame)
            recognized_frames.append(
                {
                    "character": str(result[0]),
                    "text": str(result[1]),
                    "source": replay_frame.image.info.get(
                        "vntts_replay_recognition_source", "ocr"
                    ),
                    **ledger_event,
                }
            )
            return result

        def prepare(chunk: SpeechChunk) -> RouteDecision:
            prepared = router.prepare_route(chunk.character, chunk.text)
            trace = prepared.trace
            routes.append(
                dict(trace.support_fields()) | {"generation": chunk.generation}
            )
            occurred_at = monotonic()
            reader.pipeline.report(
                "route-decision",
                chunk.generation,
                occurred_at,
                **trace.support_details(),
            )
            reader.pipeline.report(
                "voice-resolution",
                chunk.generation,
                occurred_at,
                voice_reference_id=f"replay:{chunk.character.casefold()}",
            )
            return prepared

        def play(chunk: SpeechChunk, prepared: object) -> bool:
            if not isinstance(prepared, RouteDecision):
                raise TypeError("Replay playback requires an audio route")
            playback_started = monotonic()
            outcome = router.play_route(
                prepared,
                playback_guard=lambda: reader.playback.is_allowed(chunk),
            )
            if (
                isinstance(prepared, SourceAudioRoute)
                and outcome.status is PlaybackStatus.PASSTHROUGH_UNOBSERVED
            ):
                reader.advance.block_generation(
                    chunk.generation,
                    "Replay cannot observe original game-audio completion",
                )
            elif not outcome.successful:
                reader.advance.block_generation(
                    chunk.generation,
                    "Replay playback was interrupted or failed",
                )
            if outcome.successful and isinstance(prepared, SourceAudioRoute):
                reader.speech.seal(chunk.generation)
            onset = outcome.onset_observation(playback_started)
            if onset is not None:
                reader.pipeline.first_pcm(onset[0], provenance=onset[1], chunk=chunk)
            reader.pipeline.report(
                "playback-outcome",
                chunk.generation,
                monotonic(),
                outcome=outcome.status.value,
                underflowed=outcome.underflowed,
                generation_limited=outcome.generation_limited,
                synthesis_ms=outcome.synthesis_ms,
                playback_ms=outcome.playback_ms,
                first_audio_ms=outcome.first_audio_ms,
                cache_source=outcome.cache_source,
                effective_source=outcome.audio_source,
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )
            if outcome.status is PlaybackStatus.FAILED:
                raise RuntimeError(outcome.error or "Replay playback failed")
            played.append(
                {
                    "generation": chunk.generation,
                    "character": chunk.character,
                    "text": chunk.text,
                    "line_id": chunk.line_id,
                }
            )
            return bool(outcome.successful)

        executors = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"replay-{name}")
            for name in ("capture", "ocr", "speech", "playback")
        ]
        tracker_options: dict[str, object] = {
            "idle_flush_seconds": max(0.5, self.interval_seconds * 10),
            "min_chunk_characters": 1,
            "complete_dialogue_only": self.audio_source_policy != "live-tts-only"
            or resolver.has_original_speech,
        }
        if tracker_options["complete_dialogue_only"]:
            tracker_options["incomplete_dialogue_probe"] = (
                resolver.is_unique_incomplete_prefix
            )
        if library is not None:

            def early_dialogue(character: str, text: str) -> ChapterDialogue | None:
                line = resolver.resolve_unique_prefix(
                    character, text, prefer_synthesis=resolver.current_match is None
                )
                return (
                    line
                    if line is not None
                    and router.reserve_generated_line_for_early_playback(line)
                    else None
                )

            tracker_options["early_dialogue_resolver"] = early_dialogue
        reader = LiveDialogReader(
            capture_executor=executors[0],
            ocr_executor=executors[1],
            speech_executor=executors[2],
            playback_executor=executors[3],
            capture_frame=frame_source.capture,
            recognize_frame=recognize,
            frame_fingerprint=_fingerprint_replay_frame,
            prepare_chunk=prepare,
            play_prepared=play,
            report_error=errors.append,
            interval_seconds=self.interval_seconds,
            tracker_options=tracker_options,
            adaptive_options={
                "fast_interval": self.interval_seconds,
                "idle_interval": self.interval_seconds,
                "unfocused_interval": self.interval_seconds,
            },
            auto_advance=frame_source.advance,
            auto_advance_delay_seconds=self.interval_seconds,
            auto_advance_confirmation_timeout_seconds=_replay_confirmation_seconds(
                self.interval_seconds
            ),
            auto_advance_terminal_timeout_seconds=_REPLAY_TERMINAL_TIMEOUT_SECONDS,
            auto_advance_state_changed=lambda state, generation, attempt: (
                advance_states.append(
                    {
                        "state": state,
                        "generation": generation,
                        "attempt": attempt,
                    }
                )
            ),
            pipeline_event_handler=timelines.record,
            max_speech_jobs=1,
            first_pcm_on_prepare=True,
        )
        drained = Event()
        snapshots.wait_for = drained
        with cleanup_on_exit(
            partial(
                _shutdown_legacy_replay,
                frame_source,
                reader,
                executors,
                router,
                drained,
            ),
            description="Legacy replay shutdown",
        ):
            reader.start()
            completed = frame_source.completed.wait(self.timeout_seconds)
            if not completed:
                errors.append(
                    TimeoutError(
                        f"Live replay timed out after {self.timeout_seconds:g} seconds"
                    )
                )

        frame_consumption = frame_source.snapshot()
        observed = _group_played_dialogue(played)
        expected = [
            {"character": item.character, "text": item.text}
            for item in self.corpus.dialogue
            if item.expect_playback
        ]
        route_sources = [route["effective_source"] for route in routes]
        successful = bool(
            completed
            and frame_consumption["complete"]
            and not errors
            and observed == expected
            and _legacy_route_sources_match(self.corpus.dialogue, route_sources)
            and frame_source.advance_requests == len(self.corpus.dialogue)
        )
        return {
            "schema_version": 1,
            "corpus": self.corpus.name,
            "fixture_kind": self.corpus.fixture_kind,
            "successful": successful,
            "expected_dialogue": expected,
            "observed_dialogue": observed,
            "route_sources": route_sources,
            "routes": routes,
            "advance_requests": frame_source.advance_requests,
            "advance_states": advance_states,
            "errors": [str(error) for error in errors],
            "media_integrity": {
                "frame_sha256s": [
                    digest
                    for dialogue in self.corpus.dialogue
                    for digest in dialogue.frame_sha256s
                ],
                "generated_playback": audio_output.played,
                "recognized_frames": recognized_frames,
                "frame_consumption": frame_consumption,
            },
            "provenance": self._provenance(),
            "timelines": timelines.snapshot(),
        }

    def _run_sequence(
        self,
        generated_audio_index: GeneratedAudioIndex | None,
        plan: LiveSequencePlan,
        resolver: DialogueMatcher,
        story_index_path: Path,
        plan_path: Path,
        snapshots: _ReplaySnapshots,
    ) -> ReplayReport:
        binding = self.corpus.live_sequence
        if binding is None:
            raise RuntimeError("Sequence replay requires a sequence binding")
        mode = binding.mode
        frame_source = ReplayFrameSource(
            self.corpus.dialogue,
            focus_probes=binding.focus_probes,
        )
        live_backend, _library, audio_output, router = self._create_audio_stack(
            generated_audio_index,
            resolver,
        )
        pipeline = ReplayPipelineRecorder(len(self.corpus.dialogue) + 1)
        routes: list[dict[str, object]] = []
        errors: list[Exception] = []
        statuses: list[str] = []
        sequence_statuses: list[LiveSequenceStatus] = []
        advance_states: list[dict[str, object]] = []
        recognized_frames: list[dict[str, object]] = []
        routed_frames: list[dict[str, object]] = []
        played: list[ReplayPlayed] = []

        def recognize(frame: object) -> ReplayRecognition:
            record_evidence = controller.recognition.evidence.begin(frame)
            replay_frame = _replay_frame(frame)
            result = (
                _recognize_replay_frame(
                    replay_frame,
                    ellipsis_speaker_resolver=resolver,
                )
                if self.uses_default_recognizer
                else self.recognizer(replay_frame)
            )
            ledger_event = frame_source._event_for_identity(
                replay_frame.image.info.get("vntts_replay_declared_identity")
            )
            if controller.navigation.prefix.recheck_required():
                # In the game, later typewriter frames arrive independently of
                # whether they are routed to speech. The deterministic replay
                # source advances only when a frame is acknowledged, so record
                # the OCR receipt here and let frame_routed reclassify the final
                # canonical frame without double-counting it.
                ledger_event = frame_source.acknowledge_observation(
                    replay_frame,
                    route_kind="ocr-prefix-observation",
                )
            recognized_frames.append(
                {
                    "character": str(result[0]),
                    "text": str(result[1]),
                    "source": replay_frame.image.info.get(
                        "vntts_replay_recognition_source", "ocr"
                    ),
                    **ledger_event,
                }
            )
            if record_evidence is not None:
                record_evidence(*result)
            return result

        def frame_routed(
            snapshot: FrameSnapshot,
            route_kind: str,
            character: str | None,
            text: str,
        ) -> None:
            controller.recognition.evidence.bind_route(
                snapshot, route_kind, character, text
            )
            replay_frame = _replay_frame(snapshot.frame)
            ledger_event = frame_source.acknowledge_route(
                replay_frame,
                route_kind=route_kind,
            )
            routed_frames.append(
                {
                    "character": str(character or "Narrator"),
                    "text": str(text),
                    "route_kind": route_kind,
                    **ledger_event,
                }
            )
            if mode == "audio-manual":
                with controller.navigation.lock:
                    cursor = controller.navigation.cursor
                    event = None if cursor is None else cursor.current_event
                    silent_event = event is not None and event.kind == "silent"
                if silent_event:
                    frame_source.manual_advance()
            elif mode == "audio-auto":
                with controller.navigation.lock:
                    cursor = controller.navigation.cursor
                    event = None if cursor is None else cursor.current_event
                    terminal_silent = bool(
                        event is not None
                        and event.kind == "silent"
                        and not event.successors
                    )
                if terminal_silent:
                    frame_source.complete_terminal()

        def frame_observed(
            snapshot: FrameSnapshot,
            observation_kind: str,
        ) -> None:
            frame_source.acknowledge_observation(
                _replay_frame(snapshot.frame),
                route_kind=observation_kind,
            )

        def record_route(trace: AudioRouteTrace) -> None:
            routes.append(dict(trace.support_fields()))

        settings = AppSettings(
            story_index=str(story_index_path),
            live_sequence_plan=str(plan_path),
            live_sequence_mode=mode,
            auto_advance_enabled=mode in {"shadow", "audio-auto"},
            capture_mode="window",
            audio_source_policy=self.audio_source_policy,
            live_interval_ms=max(1, round(self.interval_seconds * 1000)),
            live_idle_flush_ms=max(1, round(self.interval_seconds * 10_000)),
            live_min_chunk_characters=1,
            warm_up_voices=False,
        )
        controller = AppController(
            settings,
            status_handler=statuses.append,
            dialog_handler=lambda _character, _text: None,
            sequence_status_handler=sequence_statuses.append,
            unknown_speaker_handler=lambda speaker: errors.append(
                RuntimeError(f"Replay unexpectedly requires a voice for {speaker}")
            ),
            error_handler=errors.append,
            dialogue_matcher=resolver,
            route_trace_handler=record_route,
            pipeline_event_handler=pipeline.record,
            live_sequence_plan_factory=lambda _plan, _story: plan,
            capture_target_factory=lambda _title: frame_source,
        )
        controller.tts = live_backend
        controller.voice_router = live_backend
        controller.speech_backend = router
        controller.navigation.advance.input = frame_source.dispatch_input

        executors = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"replay-{name}")
            for name in ("capture", "ocr", "speech", "playback")
        ]
        controller.capture_executor = executors[0]
        controller.ocr_executor = executors[1]
        controller.speech_executor = executors[2]
        controller.playback_executor = executors[3]
        live_configuration = controller.runtime_settings.live_configuration()

        def play(chunk: SpeechChunk, prepared: object) -> bool:
            result = controller.dialogue_playback.play(chunk, prepared)
            if result:
                played.append(
                    {
                        "generation": chunk.generation,
                        "character": chunk.character,
                        "text": chunk.text,
                        "line_id": chunk.line_id,
                    }
                )
                if mode == "audio-manual":
                    frame_source.manual_advance()
                elif mode == "audio-auto":
                    with controller.navigation.lock:
                        cursor = controller.navigation.cursor
                        event = None if cursor is None else cursor.current_event
                        terminal = bool(event is not None and not event.successors)
                    if terminal:
                        frame_source.complete_terminal()
            return bool(result)

        def auto_advance_state_changed(
            state: str, generation: int, attempt: int
        ) -> None:
            advance_states.append(
                {
                    "state": state,
                    "generation": generation,
                    "attempt": attempt,
                }
            )
            controller.reading_feedback.advance_changed(state, generation, attempt)

        def line_id_resolver(character: str | None, text: str) -> str | None:
            if character is None:
                return None
            return controller.navigation.playback.line_id(character, text)

        reader = LiveDialogReader(
            capture_executor=executors[0],
            ocr_executor=executors[1],
            speech_executor=executors[2],
            playback_executor=executors[3],
            capture_frame=frame_source.capture,
            recognize_frame=recognize,
            frame_fingerprint=_fingerprint_replay_frame,
            frame_equivalent=controller.recognition.evidence.new_comparison(),
            frame_presence=dialog_glyphs_visible,
            frame_completion=frame_source.is_final_declared_frame,
            stable_frame_owner=controller.navigation.transitions.stable_frame_owner,
            ocr_purpose=controller.navigation.transitions.ocr_purpose,
            frame_routed=frame_routed,
            frame_observed=frame_observed,
            line_id_resolver=line_id_resolver,
            prepare_chunk=controller.audio_routing.prepare_chunk,
            play_prepared=play,
            accept_chunk=controller.navigation.playback.accept_chunk,
            reject_chunk=controller.navigation.playback.reject_chunk,
            report_error=errors.append,
            interrupt_speech=controller._interrupt_speech,
            dialog_observed=controller.dialogues.observe,
            focus_probe=frame_source.focus_probe,
            capture_state_changed=controller.reading_feedback.capture_changed,
            auto_advance=controller.navigation.advance.callback(),
            require_visible_auto_advance=mode == "audio-auto",
            auto_advance_delay_seconds=self.interval_seconds,
            auto_advance_confirmation_timeout_seconds=_replay_confirmation_seconds(
                self.interval_seconds
            ),
            auto_advance_terminal_timeout_seconds=_REPLAY_TERMINAL_TIMEOUT_SECONDS,
            auto_advance_state_changed=auto_advance_state_changed,
            pipeline_event_handler=pipeline.record,
            max_speech_jobs=1,
            first_pcm_on_prepare=False,
            interval_seconds=live_configuration["interval_seconds"],
            tracker_options=dict(live_configuration["tracker_options"]),
        )
        controller.live_reader = reader
        snapshots.wait_for = controller.shutdown_complete
        with cleanup_on_exit(
            controller.shutdown, description="Replay controller cleanup"
        ):
            with cleanup_on_exit(
                frame_source.stop, description="Replay frame source cleanup"
            ):
                reader.start()
                completed = frame_source.completed.wait(self.timeout_seconds)
                if not completed:
                    errors.append(
                        TimeoutError(
                            f"Live replay timed out after {self.timeout_seconds:g} seconds"
                        )
                    )
            reader.stop()
            reader.wait()
            metrics = reader.pipeline.snapshot()
            final_cursor = controller.navigation.cursor
            if final_cursor is None:
                raise RuntimeError(
                    "Replay sequence did not initialize its story cursor"
                )
            final_cursor_snapshot = final_cursor.snapshot()

        frame_consumption = frame_source.snapshot()
        observed = _group_played_dialogue(played)
        expected = [
            {"character": item.character, "text": item.text}
            for item in self.corpus.dialogue
            if item.expect_playback
        ]
        route_sources = [route["effective_source"] for route in routes]
        expected_sources = [
            item.expected_source
            for item in self.corpus.dialogue
            if item.expect_playback
        ]
        sequence_events = pipeline.sequence_snapshot()
        observed_sequence = _sequence_replay_metrics(
            mode,
            sequence_events,
            recognized_frames,
            advance_states,
        )
        expected_sequence = binding.expectation.to_dict()
        sequence_successful = _sequence_matches(observed_sequence, expected_sequence)
        route_integrity = _sequence_route_integrity(
            self.corpus.dialogue,
            played,
            routes,
        )
        gates = {
            "completion": completed,
            "frame_consumption": frame_consumption["complete"],
            "errors": not errors,
            "dialogue": observed == expected,
            "route_sources": route_sources == expected_sources,
            "sequence": sequence_successful,
            "route_integrity": route_integrity["successful"],
            "advance_requests": (
                frame_source.manual_advance_requests == len(self.corpus.dialogue)
                if mode == "audio-manual"
                else (
                    frame_source.advance_requests
                    == expected_sequence["key_dispatch_attempts"]
                    if mode == "audio-auto"
                    else frame_source.advance_requests == len(self.corpus.dialogue)
                )
            ),
        }
        failed_gates = [name for name, passed in gates.items() if not passed]
        return {
            "schema_version": 2,
            "corpus": self.corpus.name,
            "fixture_kind": self.corpus.fixture_kind,
            "successful": not failed_gates,
            "failed_gates": failed_gates,
            "expected_dialogue": expected,
            "observed_dialogue": observed,
            "route_sources": route_sources,
            "advance_requests": frame_source.advance_requests,
            "manual_advance_requests": frame_source.manual_advance_requests,
            "advance_states": advance_states,
            "errors": [str(error) for error in errors],
            "sequence": {
                "mode": mode,
                "successful": sequence_successful,
                "expected": expected_sequence,
                "observed": observed_sequence,
                "ocr_invocations": metrics.recognized_frames,
                "final_cursor": {
                    **asdict(final_cursor_snapshot),
                    "state": final_cursor_snapshot.state.value,
                },
                "events": sequence_events,
                "statuses": [asdict(status) for status in sequence_statuses],
            },
            "route_integrity": route_integrity,
            "routes": routes,
            "media_integrity": {
                "frame_sha256s": [
                    digest
                    for dialogue in self.corpus.dialogue
                    for digest in dialogue.frame_sha256s
                ],
                "generated_playback": audio_output.played,
                "recognized_frames": recognized_frames,
                "routed_frames": routed_frames,
                "frame_consumption": frame_consumption,
            },
            "provenance": self._provenance()
            | {
                "story_index_sha256": binding.story_index.sha256,
                "live_sequence_plan_sha256": binding.plan.sha256,
            },
            "statuses": statuses,
            "timelines": pipeline.timelines.snapshot(),
        }


def load_live_replay_corpus(path: str | Path) -> LiveReplayCorpus:
    path, payload, document, schema_version = _read_replay_document(path)
    name = _replay_string(document.get("name"), "Live replay name", path.stem)
    fixture_kind = _replay_string(
        document.get("fixture_kind"),
        "Live replay fixture_kind",
        "saved-frame-ocr-replay",
    )
    if not fixture_kind:
        raise ValueError("Live replay fixture_kind must be non-empty")
    region = _decode_region(document.get("dialog_region"))
    dialogue: list[ReplayDialogue] = []
    story_rows: list[JsonObject] = []
    generated_audio_manifest = _generated_audio_manifest_binding(
        path, document.get("generated_audio_manifest")
    )
    raw_dialogue = document.get("dialogue", ())
    if not isinstance(raw_dialogue, list):
        raise ValueError("Live replay dialogue must be a list")
    for index, item in enumerate(raw_dialogue, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Live replay dialogue {index} must be an object")
        character = (
            _replay_string(
                item.get("character"),
                f"Live replay dialogue {index} character",
                "Narrator",
            )
            or "Narrator"
        )
        text = " ".join(
            _replay_string(
                item.get("text"), f"Live replay dialogue {index} text"
            ).split()
        )
        if not text:
            raise ValueError(f"Live replay dialogue {index} has no expected text")
        declared_frame_paths = item.get("frames")
        if not isinstance(declared_frame_paths, list) or not declared_frame_paths:
            raise ValueError(f"Live replay dialogue {index} has no frames")
        loaded_frames: list[tuple[CapturedDialogFrame, str, str, str]] = []
        for frame_index, frame_spec in enumerate(declared_frame_paths):
            loaded = _load_frame(path.parent, frame_spec, region)
            loaded[0].image.info["vntts_replay_declared_identity"] = (
                index - 1,
                frame_index,
            )
            loaded_frames.append(loaded)
        loaded_frame_records = tuple(loaded_frames)
        frames = tuple(frame for frame, _path, _digest, _source in loaded_frame_records)
        frame_paths = tuple(
            frame_path for _frame, frame_path, _digest, _source in loaded_frame_records
        )
        frame_sha256s = tuple(
            digest for _frame, _path, digest, _source in loaded_frame_records
        )
        frame_recognition_sources = tuple(
            source for _frame, _path, _digest, source in loaded_frame_records
        )
        expected_source = (
            _replay_string(
                item.get("expected_source"),
                f"Live replay dialogue {index} expected_source",
            )
            or None
        )
        expect_playback = item.get("expect_playback", True)
        if not isinstance(expect_playback, bool):
            raise ValueError(
                f"Live replay dialogue {index} expect_playback must be a boolean"
            )
        if not expect_playback and expected_source is not None:
            raise ValueError(
                f"Live replay dialogue {index} cannot expect an audio source when "
                "playback is disabled"
            )
        if schema_version == 2 and expect_playback and expected_source is None:
            raise ValueError(
                f"Live replay dialogue {index} must declare expected_source when "
                "playback is enabled in schema version 2"
            )
        raw_line_id = item.get("line_id")
        line_id: str | None
        if schema_version == 1:
            line_id = _replay_string(
                raw_line_id, f"Live replay dialogue {index} line_id", f"replay:{index}"
            )
            event_id = None
        else:
            line_id = (
                _replay_string(raw_line_id, f"Live replay dialogue {index} line_id")
                or None
            )
            event_id = (
                _replay_string(
                    item.get("event_id"), f"Live replay dialogue {index} event_id"
                )
                or None
            )
            if event_id is None:
                raise ValueError(
                    f"Live replay dialogue {index} has no sequence event_id"
                )
        if schema_version == 1 and not line_id:
            raise ValueError(f"Live replay dialogue {index} has no line_id")
        dialogue.append(
            ReplayDialogue(
                frames,
                frame_paths,
                frame_sha256s,
                frame_recognition_sources,
                character,
                text,
                event_id,
                line_id,
                expect_playback,
                expected_source,
            )
        )
        source_evidence = {
            key: value
            for key, value in item.items()
            if key.startswith("source_audio_")
            or key in ("collection_kind", "source_media_ids", "available_media_ids")
        }
        story_rows.append(
            {
                **source_evidence,
                "line_id": line_id,
                "chapter": name,
                "sequence": index,
                "speaker_name": character,
                "text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "source_audio_status": _replay_string(
                    item.get("source_audio_status"),
                    f"Live replay dialogue {index} source_audio_status",
                    "missing",
                ),
                "source_audio_id": _replay_string(
                    item.get("source_audio_id"),
                    f"Live replay dialogue {index} source_audio_id",
                )
                or None,
                "source_audio_completeness": _replay_string(
                    item.get("source_audio_completeness"),
                    f"Live replay dialogue {index} source_audio_completeness",
                )
                or None,
            }
        )
    if not dialogue:
        raise ValueError("Live replay corpus has no dialogue entries")
    live_sequence = _live_sequence_binding(
        path,
        document.get("live_sequence"),
        schema_version=schema_version,
        dialogue=tuple(dialogue),
    )
    return LiveReplayCorpus(
        schema_version,
        name,
        fixture_kind,
        hashlib.sha256(payload).hexdigest(),
        tuple(dialogue),
        {
            "source_audio_completion": _replay_string(
                document.get("source_audio_completion"),
                "Live replay source_audio_completion",
                "duration-seconds",
            ),
            "dialogue": [_json_safe(row) for row in story_rows],
        },
        generated_audio_manifest,
        live_sequence,
    )


def _replay_string(value: JsonValue | None, label: str, default: str = "") -> str:
    if value is None or value == "":
        return default
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value.strip()


def _decode_region(value: JsonValue | None) -> DialogRegion | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Live replay dialog_region must be an object")
    left = _region_coordinate(value.get("left"))
    top = _region_coordinate(value.get("top"))
    width = _region_coordinate(value.get("width"))
    height = _region_coordinate(value.get("height"))
    return DialogRegion(left, top, width, height)


def _region_coordinate(value: JsonValue | None) -> int | float:
    if not isinstance(value, (int, float)):
        raise ValueError("Live replay dialog_region coordinates must be numbers")
    return value


def _load_frame(
    root: Path,
    frame_spec: JsonValue,
    region: DialogRegion | None,
) -> tuple[CapturedDialogFrame, str, str, str]:
    expected_sha256: object | None = None
    observation: ReplayRecognition | None = None
    layout_kind = "dialogue"
    relative_path: object
    if isinstance(frame_spec, str):
        relative_path = frame_spec
    elif isinstance(frame_spec, dict):
        raw_layout_kind = frame_spec.get("layout_kind", "dialogue")
        if not isinstance(raw_layout_kind, str) or raw_layout_kind not in {
            "dialogue",
            "caption",
            "anecdote",
            "pending",
        }:
            raise ValueError("Replay frame has an unsupported layout kind")
        layout_kind = raw_layout_kind
        relative_path = frame_spec.get("path")
        raw_expected_sha256 = frame_spec.get("sha256")
        expected_sha256 = raw_expected_sha256
        observed_character = frame_spec.get("observed_character")
        observed_text = frame_spec.get("observed_text")
        if observed_character is not None or observed_text is not None:
            expected_sha256 = _required_sha256(
                expected_sha256,
                "Replay frame observation sha256",
            )
            if (
                not isinstance(observed_character, str)
                or not observed_character.strip()
            ):
                raise ValueError("Replay frame observed_character must be non-empty")
            if not isinstance(observed_text, str) or not observed_text.strip():
                raise ValueError("Replay frame observed_text must be non-empty")
            observation = observed_character.strip(), " ".join(observed_text.split())
        if layout_kind in ("caption", "anecdote") and observation is None:
            raise ValueError(
                "Caption replay frames require the captured OCR observation"
            )
    else:
        raise ValueError("Live replay frame must be a path or an object")
    if expected_sha256 is not None:
        expected_sha256 = _required_sha256(
            expected_sha256,
            "Replay frame sha256",
        )
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Live replay frame path must be non-empty")
    path, relative, payload = _read_contained_file(
        root,
        relative_path,
        "Live replay frame",
    )
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and expected_sha256 != digest:
        raise ValueError(f"Live replay frame checksum does not match: {path}")
    with Image.open(io.BytesIO(payload)) as source:
        image = source.convert("RGB")
    if region is not None:
        image = region.crop(image)
    ocr_regions = None
    if region is not None or layout_kind != "dialogue":
        image.info.pop(REPLAY_FRAME_OCR_REGIONS_KEY, None)
    elif REPLAY_FRAME_OCR_REGIONS_KEY in image.info:
        try:
            value = decode_json(image.info[REPLAY_FRAME_OCR_REGIONS_KEY])
            ocr_regions = replace(OCRRegions.from_mapping(value), _resolved=True)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Replay frame has invalid OCR regions: {path}") from error
    if observation is not None:
        image.info["vntts_replay_observation"] = observation
    recognition_source = "declared-observation" if observation is not None else "ocr"
    image.info["vntts_replay_recognition_source"] = recognition_source
    return (
        CapturedDialogFrame(
            image,
            0.0,
            ocr_regions=ocr_regions,
            layout_id=layout_kind,
            layout_kind=layout_kind,
            navigation_allowed=layout_kind == "dialogue",
            recognized_result=OCRResult(
                observation[0], observation[1], 0, "replay-declared-caption", 0
            )
            if layout_kind in ("caption", "anecdote") and observation is not None
            else None,
        ),
        relative,
        digest,
        recognition_source,
    )


def _recognize_replay_frame(
    frame: object,
    *,
    ellipsis_speaker_resolver: EllipsisSpeakerResolver | None = None,
) -> ReplayRecognition:
    replay_frame = _replay_frame(frame)
    observation = replay_frame.image.info.get("vntts_replay_observation")
    if (
        isinstance(observation, tuple)
        and len(observation) == 2
        and all(isinstance(value, str) for value in observation)
    ):
        return observation[0], observation[1]
    character, text = recognize_live_frame(
        replay_frame,
        ellipsis_speaker_resolver=ellipsis_speaker_resolver,
    )
    return str(character), str(text)


def _fingerprint_replay_frame(
    frame: object,
) -> tuple[object, object, object]:
    replay_frame = _replay_frame(frame)
    fingerprint = fingerprint_dialog_frame(replay_frame)
    observation = replay_frame.image.info.get("vntts_replay_observation")
    identity = replay_frame.image.info.get("vntts_replay_declared_identity")
    return fingerprint, observation, identity


def _read_replay_document(value: str | Path) -> tuple[Path, bytes, JsonObject, int]:
    selected_path = Path(value).expanduser()
    if selected_path.is_symlink():
        raise ValueError(f"Live replay corpus must not be a symlink: {selected_path}")
    path, _relative, payload = _read_contained_file(
        selected_path.parent,
        selected_path.name,
        "Live replay corpus",
    )
    document = _decode_json_object(payload, "live replay corpus")
    version = document.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in LIVE_REPLAY_CORPUS_VERSIONS
    ):
        raise ValueError(f"unsupported live replay corpus schema version: {version}")
    return path, payload, document, version


def _decode_json_object(payload: bytes, document_name: str) -> JsonObject:
    document = decode_json(payload.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{document_name} root must be an object")
    return {str(key): _json_safe(value) for key, value in document.items()}


def _required_sha256(value: object, label: str) -> str:
    if not is_lowercase_sha256(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _contained_regular_file(
    root: str | Path, value: object, label: str
) -> tuple[Path, str]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} path must be non-empty")
    if "\\" in value or "\x00" in value:
        raise ValueError(f"{label} path must use a contained relative path")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"{label} path must use a contained relative path")
    root = Path(root).resolve()
    candidate = root.joinpath(*relative.parts)
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} path must not contain symlinks: {value}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} path leaves the corpus directory") from error
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist: {resolved}")
    return resolved, relative.as_posix()


def _read_contained_file(
    root: str | Path, value: object, label: str
) -> tuple[Path, str, bytes]:
    path, relative = _contained_regular_file(root, value, label)
    with open(path, "rb", opener=open_regular_candidate) as source:
        opened = os.fstat(source.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError(f"{label} is not a regular file: {path}")
        payload = source.read()
    current, current_relative = _contained_regular_file(root, value, label)
    current_stat = current.stat(follow_symlinks=False)
    if (
        current_relative != relative
        or current != path
        or (opened.st_dev, opened.st_ino) != (current_stat.st_dev, current_stat.st_ino)
    ):
        raise ValueError(f"{label} changed while it was being read: {path}")
    return path, relative, payload


def _generated_audio_manifest_binding(
    document_path: Path, value: JsonValue | None
) -> GeneratedAudioManifestBinding | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            "generated_audio_manifest must bind a relative path and sha256"
        )
    path, relative, payload = _read_contained_file(
        document_path.parent,
        value.get("path"),
        "Generated audio manifest",
    )
    expected_sha256 = _required_sha256(
        value.get("sha256"),
        "Generated audio manifest sha256",
    )
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Generated audio manifest checksum does not match")
    manifest_document = _decode_json_object(payload, "generated audio manifest")
    artifacts = _generated_audio_artifact_bindings(path, manifest_document)
    binding = GeneratedAudioManifestBinding(
        document_path.parent.resolve(),
        relative,
        path,
        expected_sha256,
        artifacts,
    )
    try:
        with _generated_audio_index_snapshot(binding):
            pass
    except GeneratedAudioManifestError as error:
        raise ValueError(f"Generated audio manifest is invalid: {error}") from error
    return binding


def _live_sequence_binding(
    document_path: Path,
    value: JsonValue | None,
    *,
    schema_version: int,
    dialogue: Sequence[ReplayDialogue],
) -> LiveReplaySequenceBinding | None:
    if schema_version == 1:
        if value is not None:
            raise ValueError("live_sequence requires live replay schema version 2")
        return None
    if not isinstance(value, dict) or set(value) != {
        "mode",
        "story_index",
        "plan",
        "expected",
        "focus_probes",
    }:
        raise ValueError(
            "schema v2 live_sequence must contain mode, story_index, plan, "
            "expected and focus_probes"
        )
    mode = value.get("mode")
    if not isinstance(mode, str) or mode not in LIVE_REPLAY_SEQUENCE_MODES:
        raise ValueError(f"Unsupported live replay sequence mode: {mode!r}")
    story_index = _replay_file_binding(
        document_path,
        value.get("story_index"),
        "Live replay story index",
    )
    plan_binding = _replay_file_binding(
        document_path,
        value.get("plan"),
        "Live replay sequence plan",
    )
    expectation = _live_sequence_expectation(value.get("expected"), len(dialogue))
    focus_probes = value.get("focus_probes")
    if not isinstance(focus_probes, list) or any(
        not isinstance(item, bool) for item in focus_probes
    ):
        raise ValueError("Live replay focus_probes must be a list of booleans")
    binding = LiveReplaySequenceBinding(
        mode,
        story_index,
        plan_binding,
        expectation,
        tuple(item for item in focus_probes if isinstance(item, bool)),
    )
    with _live_sequence_snapshot(binding) as snapshot:
        assert snapshot is not None
        plan, resolver, _story_path, _plan_path = snapshot
    dialogue_event_ids = tuple(item.event_id for item in dialogue)
    dialogue_line_ids = tuple(item.line_id for item in dialogue)
    if expectation.event_ids != dialogue_event_ids:
        raise ValueError(
            "Live replay expected event_ids must exactly match dialogue event_id order"
        )
    if expectation.line_ids != dialogue_line_ids:
        raise ValueError(
            "Live replay expected line_ids must exactly match dialogue line_id order"
        )
    mapped_events: list[LiveSequenceEvent] = []
    for index, item in enumerate(dialogue, start=1):
        event = plan.events.get(item.event_id)
        if event is None:
            raise ValueError(
                f"Live replay dialogue {index} event_id is not bound by the exact "
                "sequence plan"
            )
        if item.line_id is None:
            if event.line_id is not None or event.kind != "silent":
                raise ValueError(
                    f"Live replay dialogue {index} without line_id must bind a "
                    "line-less silent event"
                )
            if item.expect_playback:
                raise ValueError(
                    f"Live replay dialogue {index} silent event cannot expect playback"
                )
        else:
            line = resolver.line_for_id(item.line_id)
            if not event.is_speech or line is None or event.line_id != item.line_id:
                raise ValueError(
                    f"Live replay dialogue {index} line_id is not bound by its exact "
                    "story index and speech sequence event"
                )
            if (line.speaker, line.text) != (item.character, item.text):
                raise ValueError(
                    f"Live replay dialogue {index} disagrees with its canonical story "
                    "line"
                )
        if item.line_id is None and item.expected_source is not None:
            raise ValueError(
                f"Live replay dialogue {index} silent event cannot expect an audio "
                "source"
            )
        mapped_events.append(event)
    if expectation.event_ids != tuple(event.event_id for event in mapped_events):
        raise ValueError(
            "Live replay expected event_ids do not match the sequence-plan bindings"
        )
    for current, following in zip(mapped_events, mapped_events[1:], strict=False):
        cursor = StoryCursor(plan)
        cursor.anchor_event(current.event_id)
        if following.event_id not in {
            event.event_id for event in cursor.bounded_visible_successors()
        }:
            raise ValueError(
                "Live replay dialogue must follow a bounded visible sequence path"
            )
    return binding


def _replay_file_binding(
    document_path: Path, value: JsonValue | None, label: str
) -> ReplayFileBinding:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{label} must bind exactly path and sha256")
    path, relative, payload = _read_contained_file(
        document_path.parent,
        value.get("path"),
        label,
    )
    digest = _required_sha256(value.get("sha256"), f"{label} sha256")
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{label} checksum does not match")
    return ReplayFileBinding(document_path.parent.resolve(), relative, path, digest)


def _live_sequence_expectation(
    value: JsonValue | None, dialogue_count: int
) -> LiveReplaySequenceExpectation:
    fields = {
        "event_ids",
        "line_ids",
        "ocr_calls",
        "bounded_recoveries",
        "key_dispatch_attempts",
        "confirmed_key_dispatches",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(
            "Live replay sequence expected metrics must declare exact identities and "
            "all counters"
        )

    def identities(name: str, *, nullable: bool = False) -> tuple[str | None, ...]:
        raw = value.get(name)
        if (
            not isinstance(raw, list)
            or len(raw) != dialogue_count
            or any(
                item is not None and (not isinstance(item, str) or not item.strip())
                for item in raw
            )
            or (not nullable and any(item is None for item in raw))
        ):
            raise ValueError(
                f"Live replay sequence expected {name} must contain one identity per "
                "dialogue"
            )
        result: list[str | None] = []
        for item in raw:
            if item is None:
                result.append(None)
            elif isinstance(item, str):
                result.append(item.strip())
        return tuple(result)

    def count(name: str) -> int:
        raw = value.get(name)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ValueError(
                f"Live replay sequence expected {name} must be a non-negative integer"
            )
        return raw

    event_ids = identities("event_ids")
    if any(item is None for item in event_ids):
        raise ValueError("Live replay sequence expected event_ids cannot be null")
    return LiveReplaySequenceExpectation(
        tuple(item for item in event_ids if item is not None),
        identities("line_ids", nullable=True),
        count("ocr_calls"),
        count("bounded_recoveries"),
        count("key_dispatch_attempts"),
        count("confirmed_key_dispatches"),
    )


def _generated_audio_artifact_bindings(
    manifest_path: Path, document: JsonObject
) -> tuple[GeneratedAudioArtifactBinding, ...]:
    entries = document.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Generated audio manifest must contain an entries list")
    artifacts: dict[str, GeneratedAudioArtifactBinding] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Generated audio entry {index} must be an object")
        path, relative, payload = _read_contained_file(
            manifest_path.parent,
            entry.get("audio"),
            f"Generated audio entry {index}",
        )
        expected_sha256 = _required_sha256(
            entry.get("audio_sha256"),
            f"Generated audio entry {index} audio_sha256",
        )
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError(
                f"Generated audio entry {index} checksum does not match: {path}"
            )
        previous = artifacts.get(relative)
        if previous is not None and previous.sha256 != expected_sha256:
            raise ValueError(
                f"Generated audio path {relative!r} has conflicting checksums"
            )
        artifacts[relative] = GeneratedAudioArtifactBinding(
            relative,
            path,
            expected_sha256,
        )
    return tuple(artifacts[key] for key in sorted(artifacts))


@contextmanager
def _generated_audio_index_snapshot(
    binding: GeneratedAudioManifestBinding | None,
    *,
    snapshots: _ReplaySnapshots | None = None,
) -> Generator[GeneratedAudioIndex | None, None, None]:
    if binding is None:
        yield None
        return
    _manifest_path, _relative, manifest_payload = _read_contained_file(
        binding.root,
        binding.relative_path,
        "Generated audio manifest",
    )
    if hashlib.sha256(manifest_payload).hexdigest() != binding.sha256:
        raise ValueError("Generated audio manifest changed after corpus validation")
    manifest_document = _decode_json_object(
        manifest_payload,
        "generated audio manifest",
    )
    current_artifacts = _generated_audio_artifact_bindings(
        binding.path,
        manifest_document,
    )
    if current_artifacts != binding.artifacts:
        raise ValueError("Generated audio inventory changed after corpus validation")
    with _replay_snapshot_directory(
        "vntts-live-replay-", snapshots
    ) as temporary_directory:
        snapshot_root = Path(temporary_directory)
        snapshot_manifest = snapshot_root / "generated-audio.json"
        for artifact in binding.artifacts:
            _path, _relative, payload = _read_contained_file(
                binding.path.parent,
                artifact.relative_path,
                "Generated audio",
            )
            if hashlib.sha256(payload).hexdigest() != artifact.sha256:
                raise ValueError(
                    f"Generated audio changed after corpus validation: {artifact.path}"
                )
            destination = snapshot_root.joinpath(
                *PurePosixPath(artifact.relative_path).parts
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
        snapshot_manifest.write_bytes(manifest_payload)
        yield GeneratedAudioIndex.load(snapshot_manifest)


@contextmanager
def _live_sequence_snapshot(
    binding: LiveReplaySequenceBinding | None,
    *,
    snapshots: _ReplaySnapshots | None = None,
) -> Generator[
    tuple[LiveSequencePlan, DialogueMatcher, Path, Path] | None,
    None,
    None,
]:
    if binding is None:
        yield None
        return
    story_path, _story_relative, story_payload = _read_contained_file(
        binding.story_index.root,
        binding.story_index.relative_path,
        "Live replay story index",
    )
    plan_path, _plan_relative, plan_payload = _read_contained_file(
        binding.plan.root,
        binding.plan.relative_path,
        "Live replay sequence plan",
    )
    if hashlib.sha256(story_payload).hexdigest() != binding.story_index.sha256:
        raise ValueError("Live replay story index changed after corpus validation")
    if hashlib.sha256(plan_payload).hexdigest() != binding.plan.sha256:
        raise ValueError("Live replay sequence plan changed after corpus validation")
    if story_path != binding.story_index.path or plan_path != binding.plan.path:
        raise ValueError("Live replay sequence authority changed after validation")
    with _replay_snapshot_directory(
        "vntts-live-replay-sequence-", snapshots
    ) as directory:
        root = Path(directory)
        snapshot_story = root / "story-index.jsonl"
        snapshot_plan = root / "live-sequence.json"
        snapshot_story.write_bytes(story_payload)
        snapshot_plan.write_bytes(plan_payload)
        try:
            plan = LiveSequencePlan.load(snapshot_plan, snapshot_story)
        except Exception as error:
            raise ValueError(
                f"Live replay sequence snapshot is invalid: {error}"
            ) from error
        resolver = DialogueMatcher.load_snapshot(story_path, story_payload)
        yield plan, resolver, snapshot_story, snapshot_plan


def _legacy_route_sources_match(
    dialogue: Sequence[ReplayDialogue], route_sources: Sequence[object]
) -> bool:
    expected_sources = (
        item.expected_source for item in dialogue if item.expect_playback
    )
    return all(
        expected_source is None
        or (index < len(route_sources) and route_sources[index] == expected_source)
        for index, expected_source in enumerate(expected_sources)
    )


def _group_played_dialogue(
    played: Iterable[ReplayPlayed],
) -> list[dict[str, str]]:
    grouped: list[ReplayPlayed] = []
    for item in played:
        if grouped and grouped[-1]["generation"] == item["generation"]:
            grouped[-1]["text"] = f"{grouped[-1]['text']} {item['text']}"
        else:
            grouped.append(
                {
                    "generation": item["generation"],
                    "character": item["character"],
                    "text": item["text"],
                    "line_id": item["line_id"],
                }
            )
    return [
        {"character": item["character"], "text": " ".join(item["text"].split())}
        for item in grouped
    ]


def _sequence_route_integrity(
    dialogue: Sequence[ReplayDialogue],
    played: Iterable[ReplayPlayed],
    routes: Iterable[dict[str, object]] = (),
) -> ReplayReport:
    expected = [item for item in dialogue if item.expect_playback]
    routed_line_ids: dict[int, str] = {}
    for route in routes:
        generation = route.get("generation")
        line_id = route.get("line_id")
        if isinstance(generation, int) and isinstance(line_id, str):
            routed_line_ids.setdefault(generation, line_id)
    actual: list[ReplayPlayed] = []
    for item in played:
        if actual and actual[-1]["generation"] == item["generation"]:
            actual[-1]["text"] = f"{actual[-1]['text']} {item['text']}"
        else:
            actual_item: ReplayPlayed = {
                "generation": item["generation"],
                "character": item["character"],
                "text": item["text"],
                "line_id": item["line_id"],
            }
            if actual_item.get("line_id") is None:
                actual_item["line_id"] = routed_line_ids.get(item["generation"])
            actual.append(actual_item)

    expected_line_ids = [item.line_id for item in expected]
    actual_line_ids = [item.get("line_id") for item in actual]
    expected_counts = Counter(expected_line_ids)
    actual_counts = Counter(actual_line_ids)
    expected_speakers = {item.line_id: item.character for item in expected}
    counters = {
        "wrong_line_routes": sum(
            actual_line_id != expected_line_id
            for actual_line_id, expected_line_id in zip(
                actual_line_ids, expected_line_ids, strict=False
            )
        ),
        "wrong_speaker_routes": sum(
            item["line_id"] in expected_speakers
            and item["character"] != expected_speakers[item["line_id"]]
            for item in actual
        ),
        "duplicate_event_routes": sum(
            max(0, count - expected_counts.get(line_id, 0))
            for line_id, count in actual_counts.items()
            if line_id in expected_counts
        ),
        "stale_routes": sum(
            count
            for line_id, count in actual_counts.items()
            if line_id not in expected_counts
        ),
        "app_skipped_dialogue": sum(
            max(0, count - actual_counts.get(line_id, 0))
            for line_id, count in expected_counts.items()
        ),
    }
    return {
        "successful": not any(counters.values()),
        **counters,
        "expected_line_ids": expected_line_ids,
        "observed_line_ids": actual_line_ids,
    }


def _replay_voice_characters(
    dialogue: Sequence[ReplayDialogue], library: GeneratedAudioLibrary | None
) -> tuple[str, ...]:
    characters = [item.character for item in dialogue]
    if library is not None:
        characters.extend(
            decision.requested_voice_character
            for decision in library.live_fallbacks.values()
        )
    return tuple(dict.fromkeys(characters))


def _sequence_replay_metrics(
    mode: str,
    events: Iterable[JsonObject],
    recognized_frames: Iterable[dict[str, object]],
    advance_states: Iterable[dict[str, object]],
) -> SequenceMetrics:
    events = tuple(events)
    if mode == "shadow":
        identity_events = [
            event
            for event in events
            if event["stage"] in {"sequence-shadow", "sequence-visual-transition"}
        ]
    else:
        identity_events = [
            event
            for event in events
            if (
                event["stage"] == "sequence-playback-state"
                and event.get("outcome") == "completed"
            )
            or (
                event["stage"] == "sequence-visual-transition"
                and event.get("route") == "silent"
            )
            or (
                event["stage"] in {"sequence-audio-manual", "sequence-audio-auto"}
                and event.get("line_id") is None
                and event.get("match_result") == "expected-silent-symbols"
            )
        ]
    identities: list[tuple[str, str | None]] = []
    for event in identity_events:
        event_id = event.get("event_id")
        line_id = event.get("line_id")
        if (
            isinstance(event_id, str)
            and event_id
            and (
                not identities
                or identities[-1]
                != (event_id, line_id if isinstance(line_id, str) else None)
            )
        ):
            identities.append((event_id, line_id if isinstance(line_id, str) else None))
    recovered_event_ids = {
        event.get("event_id")
        for event in events
        if event["stage"] in {"sequence-audio-manual", "sequence-audio-auto"}
        and event.get("reason") == "observation-bounded-lookahead"
        and event.get("match_result")
        not in {"expected-owned-prefix", "expected-owned-exact"}
        and event.get("event_id")
    }
    ocr_frame_identities = {
        (frame.get("dialogue_index"), frame.get("frame_index"))
        for frame in recognized_frames
        if frame.get("dialogue_index") is not None
        and frame.get("frame_index") is not None
    }
    advances = Counter(state["state"] for state in advance_states)
    return {
        "event_ids": [event_id for event_id, _line_id in identities],
        "line_ids": [line_id for _event_id, line_id in identities],
        "ocr_calls": len(ocr_frame_identities),
        "bounded_recoveries": len(recovered_event_ids),
        "key_dispatch_attempts": advances["dispatched"],
        "confirmed_key_dispatches": advances["confirmed"],
    }


def _sequence_matches(observed: SequenceMetrics, expected: SequenceMetrics) -> bool:
    return observed["ocr_calls"] <= expected["ocr_calls"] and (
        observed["event_ids"] == expected["event_ids"]
        and observed["line_ids"] == expected["line_ids"]
        and observed["bounded_recoveries"] == expected["bounded_recoveries"]
        and observed["key_dispatch_attempts"] == expected["key_dispatch_attempts"]
        and observed["confirmed_key_dispatches"] == expected["confirmed_key_dispatches"]
    )


def _json_safe(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    enum_value = getattr(value, "value", None)
    return _json_safe(enum_value) if enum_value is not None else str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay saved visual-novel frames through the live pipeline"
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout in seconds. With --pages or --dialogue this applies separately to worker "
        "startup and each OCR or Pocket request.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dialogue",
        action="store_true",
        help="Recognize saved dialogue crops without a story index, personal OCR "
        "corrections or voice aliases. In expected.json each checkpoint has a final "
        "frame (1-based) and an ordered 'say' list of objects like "
        '{"speaker": "Alice", "text": "Hello."} since the last checkpoint. '
        "Use Narrator for narration and [] for silence. With comparison 'words', "
        "speakers still match exactly.",
    )
    mode.add_argument(
        "--pages",
        action="store_true",
        help="Replay a window recording directory or timeline.json against expected.json. "
        "Each checkpoint lists a final frame (1-based) and the ordered 'say' "
        "utterances since the previous checkpoint. Use [] for silence. "
        "Optionally set page_end to true or false to check the final frame's page marker. "
        "Comparison is exact by default. Set comparison to 'words' in expected.json "
        "to check ordered words and report case or punctuation differences separately.",
    )
    pacing = parser.add_mutually_exclusive_group()
    pacing.add_argument(
        "--paced",
        dest="ocr_ms",
        action="store_const",
        const="measured",
        help="For --pages or --dialogue, use live polling and measured OCR time after model "
        "startup. Read the latest available sample at most once. Check that "
        "speech enters the queue by the final timestamp of each checkpoint "
        "and, for pages, check the latest marker recognized by then. This measures "
        "queue admission, excluding speech synthesis and device latency.",
    )
    pacing.add_argument(
        "--ocr-ms",
        type=int,
        help="Like --paced, with a fixed delay per observed frame including "
        "repeats. Still runs OCR. Both modes simulate time without sleeping.",
    )
    parser.add_argument(
        "--playback-ms",
        type=int,
        help="For --pages or --dialogue, simulate this much time per utterance without playing sound. "
        "Playback delays are reported separately and do not change the queue verdict.",
    )
    parser.add_argument(
        "--pocket-audio",
        type=Path,
        metavar="DIR",
        help="After --pages or --dialogue passes, replay with local Pocket TTS. Save each utterance "
        "and replay-report.json in a new directory without opening an audio device. "
        "Simulated starts use PCM lengths and exclude synthesis and device latency.",
    )
    parser.add_argument(
        "--pocket-model",
        choices=(POCKET_18M_MODEL, POCKET_DEFAULT_MODEL),
        help=f"Installed English model for --pocket-audio (default: {POCKET_18M_MODEL})",
    )
    mode.add_argument(
        "--audio-source-policy",
        type=normalize_audio_source_policy,
        choices=audio_source_policies,
        default=default_audio_source_policy,
        help="Choose the audio source for a story corpus. Window recordings "
        "use their saved reading settings.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        timeout_seconds = _replay_timeout_seconds(arguments.timeout)
        corpus_path = arguments.corpus.expanduser()
        if arguments.pocket_model and not arguments.pocket_audio:
            return cli_error("--pocket-model requires --pocket-audio")
        window_replay = arguments.pages or arguments.dialogue
        if arguments.pocket_audio:
            if not window_replay:
                return cli_error("--pocket-audio requires --pages or --dialogue")
            if arguments.output is not None or arguments.playback_ms is not None:
                return cli_error(
                    "--pocket-audio sets its own report path and playback durations"
                )
        if window_replay:
            from vntts.window_replay.report import summary
            from vntts.window_replay.runner import run_window_replay

            root = corpus_path if corpus_path.is_dir() else corpus_path.parent
            output = (
                arguments.output
                or (arguments.pocket_audio or root) / "replay-report.json"
            )
            output = output.expanduser()
            result = run_window_replay(
                corpus_path,
                output,
                timeout_seconds=timeout_seconds,
                dialogue=arguments.dialogue,
                playback_ms=arguments.playback_ms or 0,
                ocr_ms=arguments.ocr_ms,
                pocket_model=(arguments.pocket_model or POCKET_18M_MODEL)
                if arguments.pocket_audio
                else None,
            )
            passed = result["successful"]
            return cli_messages(
                (*summary(result, dialogue=arguments.dialogue), output),
                exit_code=0 if passed else 1,
                error=not passed,
            )
        if arguments.ocr_ms is not None:
            return cli_error("--paced and --ocr-ms require --pages or --dialogue")
        if arguments.playback_ms is not None:
            return cli_error("--playback-ms requires --pages or --dialogue")
        output = arguments.output or arguments.corpus.with_suffix(".report.json")
        ensure_separate_output(output, [corpus_path])
        corpus = load_live_replay_corpus(arguments.corpus)
        inputs = [
            corpus_path.parent.resolve() / frame_path
            for dialogue in corpus.dialogue
            for frame_path in dialogue.frame_paths
        ]
        if corpus.generated_audio_manifest is not None:
            inputs.append(corpus.generated_audio_manifest.path)
            inputs.extend(
                artifact.path for artifact in corpus.generated_audio_manifest.artifacts
            )
        if corpus.live_sequence is not None:
            inputs.extend(
                (corpus.live_sequence.story_index.path, corpus.live_sequence.plan.path)
            )
        ensure_separate_output(output, inputs)
        report = LiveReplayRunner(
            corpus,
            timeout_seconds=timeout_seconds,
            audio_source_policy=arguments.audio_source_policy,
        ).run()
        atomic_write_json(output, report)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        return cli_error(error)
    return cli_messages(
        (
            f"Live replay {'passed' if report['successful'] else 'failed'}",
            output,
        ),
        exit_code=0 if report["successful"] else 1,
        error=not bool(report["successful"]),
    )


if __name__ == "__main__":
    raise SystemExit(main())

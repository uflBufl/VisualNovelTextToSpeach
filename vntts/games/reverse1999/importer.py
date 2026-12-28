"""Import Reverse: 1999 content and prepare installed-game voice references."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeAlias

from durable_file import atomic_write_json
from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexRecord,
    load_story_index_document,
    write_story_index_document,
)
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.advisory_lock import AdvisoryLockBusyError
from vntts.application_directories import get_config_directory, get_local_data_directory
from vntts.bounded_cache import BoundedCache
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.content_revision import ContentRevision, SourceSignature, source_signature
from vntts.document_identity import (
    canonical_document_sha256,
    is_lowercase_sha256,
    sha256_file,
)
from vntts.game_audio_decoder import Cancellation, ProgressCallback, ensure_game_decoder
from vntts.games import GameContentImportCancelled, GameContentImportError
from vntts.games.reverse1999 import GAME_ID, GAME_NAME, extractor_available
from vntts.games.reverse1999.map_content import MAP_CONTENT_VERSION, include_map_content
from vntts.games.reverse1999.source_audio import (
    has_full_story_source_audio,
    importing_story_effects,
    is_event_episode_source,
)
from vntts.json_types import decode_json
from vntts.path_safety import (
    contained_regular_file,
    open_regular_text,
    read_regular_bytes,
    read_regular_text,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.original_speech import (
    has_authoritative_source_audio,
    has_source_media_identity,
    validated_source_audio_coverage,
    verified_source_audio_timing,
)
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_index import inspect_story_index
from vntts.reading.content.story_source import load_verified_story_index_document
from vntts.source_audio_process import SourceAudioProcess
from vntts.source_audio_progress import (
    SOURCE_AUDIO_STAGES,
    STORY_IMPORT_STAGES,
    SourceAudioProgress,
    SourceAudioProgressReader,
)
from vntts.source_audio_semantics import (
    SourceAudioSemanticEvidenceError,
    load_source_audio_semantic_evidence,
    reset_stale_source_audio_semantics,
    semantic_preprocessing_is_current,
)
from vntts.source_audio_worker import (
    SourceAudioSemanticWorker,
    SourceAudioWorkerCancelled,
    SourceAudioWorkerError,
)
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.subprocess_utils import finish_captured_process, last_output_line
from vntts.voice_candidate_cache import voice_candidate_cache_guard
from vntts.voices import (
    CharacterVoiceRegistry,
    is_narrator,
    load_voice_manifest,
    reference_admission_policy,
    synthesis_character_for_line,
)

if TYPE_CHECKING:
    from r1999extractor.source_audio_progress import (
        SourceAudioProgress as ExtractorProgress,
    )

    from vntts.games.reverse1999.voice_inventory import GameVoiceReferenceSession
    from vntts.pregeneration.jobs.setup import PregenerationJob
    from vntts.pregeneration.jobs.voices import VoiceCatalog


@dataclass(frozen=True)
class ImporterAvailability:
    available: bool
    message: str


PathInput: TypeAlias = str | PathLike[str]
InstallationRoots: TypeAlias = tuple[Path, Path, Path]
InstallationParts: TypeAlias = tuple[Path | None, Path | None, Path | None]
PopenFactory: TypeAlias = Callable[..., subprocess.Popen[str]]


_CandidateRevisions: TypeAlias = tuple[
    SourceSignature, SourceSignature | None, SourceSignature
]
_NARRATOR_TRANSCRIPT_WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?")
_MISSING_EXTRACTOR = "Reverse: 1999 import support is not installed in this build."
# The extractor owns the disk cache. Remember successful calls while the same
# process, command line and published game indexes are in use.
_prepared_candidates = BoundedCache[
    tuple[Path, tuple[str, ...], _CandidateRevisions], tuple[Path, SourceSignature]
](64)


def _candidate_index_revisions(
    indexes: Path, target: Path
) -> _CandidateRevisions | None:
    try:
        narrator = None
        with suppress(FileNotFoundError):
            narrator = source_signature(indexes / "narrator-index.jsonl")
        return (
            source_signature(target),
            narrator,
            source_signature(indexes / "english-bank-index.json"),
        )
    except OSError, StoryIndexError:
        return None


def _require_extractor() -> None:
    if not extractor_available():
        raise GameContentImportError(_MISSING_EXTRACTOR)


@dataclass(frozen=True)
class CoveringVoiceCatalog:
    """Admitted references for one selection, still bound to their original report."""

    job: PregenerationJob
    catalog: VoiceCatalog
    variants: tuple[dict[str, object], ...]
    original_index: Path
    revisions: _CandidateRevisions

    @property
    def manifest(self) -> Path:
        return self.catalog.manifest

    def applies_to(self, job: PregenerationJob, backend: str) -> bool:
        player = self.catalog.player_candidates
        return (
            self.job == job
            and isinstance(player, dict)
            and player["reference_admission_policy"]
            == reference_admission_policy(backend)
            and self.catalog.matches(self.manifest)
            and sha256_file(self.manifest.with_name("report.json"))
            == player["candidate_report_sha256"]
            and _candidate_index_revisions(
                self.manifest.parents[2], self.original_index
            )
            == self.revisions
        )


class NarratorReference(Protocol):
    collection_title: str | None
    line_id: str
    text: str
    source_bank: str


class NarratorDecoderRunner(Protocol):
    def __call__(
        self,
        arguments: Sequence[str],
        *,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]: ...


class NarratorReferenceSession(Protocol):
    role: str
    references: tuple[NarratorReference, ...]

    def prepare(
        self,
        *,
        line_id: str | None = None,
        decoder: Path | None = None,
        runner: NarratorDecoderRunner | None = None,
    ) -> Path: ...


class GameImportRecorder(Protocol):
    def __call__(self, stage: str, **details: object) -> None: ...


class Reverse1999GameImporter:
    provider_id: str = GAME_ID
    display_name: str = GAME_NAME

    def __init__(
        self,
        *,
        command: Sequence[str] | None = None,
        output_root: PathInput | None = None,
        installation_file: PathInput | None = None,
        popen_factory: PopenFactory = subprocess.Popen,
    ) -> None:
        self._configured_command = tuple(command) if command else None
        self.output_root = Path(
            output_root or get_local_data_directory() / "game-content" / "reverse1999"
        ).expanduser()
        self.installation_file = Path(
            installation_file
            or get_config_directory() / "reverse1999-installation.json"
        ).expanduser()
        self.popen_factory = popen_factory
        self.allow_decoder_homebrew = False
        self._narrator_session: NarratorReferenceSession | None = None
        self._operation_id = uuid.uuid4().hex[:12]
        self._semantic_worker = SourceAudioSemanticWorker(popen_factory)

    def close(self) -> None:
        try:
            self._semantic_worker.close()
        except (OSError, SourceAudioWorkerError, subprocess.SubprocessError) as error:
            self._record(
                "source-audio-worker-shutdown",
                outcome="failed",
                reason=str(error),
                exception_type=type(error).__name__,
            )

    def _record(self, stage: str, **details: object) -> None:
        from vntts.support import record_game_import

        record_game_import(stage, operation_id=self._operation_id, **details)

    @contextmanager
    def _stage(
        self, stage: str, *, log_start: bool = True, **details: object
    ) -> Iterator[None]:
        started = time.monotonic()
        if log_start:
            self._record(stage, outcome="started")
        try:
            yield
        except BaseException as error:
            self._record(
                stage,
                outcome="cancelled"
                if isinstance(error, GameContentImportCancelled)
                else "failed",
                elapsed_ms=(time.monotonic() - started) * 1000,
                exception_type=type(error).__name__,
                **details,
            )
            raise
        else:
            self._record(
                stage,
                outcome="complete",
                elapsed_ms=(time.monotonic() - started) * 1000,
                **details,
            )

    def availability(self) -> ImporterAvailability:
        command = self.command()
        if command is None:
            return ImporterAvailability(False, _MISSING_EXTRACTOR)
        return ImporterAvailability(True, "Installed game import is available.")

    def command(self) -> tuple[str, ...] | None:
        if self._configured_command:
            return self._configured_command
        if not extractor_available():
            return None
        if getattr(sys, "frozen", False):
            return (
                sys.executable,
                "--game-content-import-worker",
                self.provider_id,
            )
        executable = shutil.which("r1999-bootstrap")
        if executable:
            return (executable,)
        return (sys.executable, "-m", "r1999extractor.bootstrap")

    def import_installed(
        self,
        cancel_event: Cancellation | None = None,
        installation_root: PathInput | None = None,
        *,
        progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> GameContent:
        with self._stage("import-preflight"):
            command = self.command()
            package_version: str | None
            package_revision: str | None
            try:
                package = importlib.metadata.distribution("reverse1999-extractor")
                direct_url = json.loads(package.read_text("direct_url.json") or "{}")
                package_version = package.version
                package_revision = direct_url.get("vcs_info", {}).get("commit_id")
            except (
                importlib.metadata.PackageNotFoundError,
                OSError,
                ValueError,
                AttributeError,
            ):
                package_version = package_revision = None
            self._record(
                "import-start",
                path=self.output_root,
                resource_root=installation_root,
                executable=command[0] if command else None,
                command_kind="configured" if self._configured_command else "automatic",
                package_version=package_version,
                package_revision=package_revision,
            )
            if command is None:
                raise GameContentImportError(self.availability().message)
            self.output_root.mkdir(parents=True, exist_ok=True)
            arguments = [
                *command,
                "--data-directory",
                str(self.output_root),
                "--game-version",
                "installed",
            ]
            roots = (
                resolve_reverse1999_installation(installation_root)
                if installation_root is not None
                else self._previous_installation()
            )
            if roots is None and self._configured_command is None:
                from r1999extractor.reverse1999_config import find_game_config_directory
                from r1999extractor.reverse1999_voice_import import (
                    find_game_audio_directory,
                )
                from r1999extractor.story_index import find_game_resource_root

                # The extractor can discover the story, config and audio in
                # separate resource trees. Share its choices with the map pass.
                resources = find_game_resource_root()
                configs = find_game_config_directory()
                audio = find_game_audio_directory()
                if resources and configs and audio:
                    roots = resources, configs, audio
            if roots is not None:
                resource_root, config_directory, audio_directory = roots
                arguments.extend(("--resource-root", str(resource_root)))
                arguments.extend(("--config-directory", str(config_directory)))
                arguments.extend(("--game-audio-directory", str(audio_directory)))
                self._record(
                    "import-roots",
                    resource_root=resource_root,
                    config_directory=config_directory,
                    audio_directory=audio_directory,
                )
            else:
                self._record(
                    "import-roots",
                    reason="no usable saved source; auto-discovery required",
                )
        story_index, result = self._replace_story_catalog(
            arguments, cancel_event, progress, roots=roots
        )
        if roots is None:
            roots = self._previous_installation()
        if roots is not None:
            self._remember_installation(roots)
            self._remember_story_inputs(story_index, roots)
        self._record("import-result", outcome="complete", index=story_index)
        return result

    def _replace_story_catalog(
        self,
        arguments: Sequence[str],
        cancel_event: Cancellation | None,
        progress: Callable[[SourceAudioProgress], None] | None = None,
        *,
        roots: InstallationRoots | None = None,
    ) -> tuple[Path, GameContent]:
        """Run the extractor as one rollback-safe story-catalog replacement."""
        story_index = self.output_root / "reverse1999" / "story-index.jsonl"
        backup = story_index.with_name(f".story-index-{uuid.uuid4().hex}.backup")
        if story_index.is_file():
            try:
                # The extractor atomically replaces the index. A hard link keeps
                # the previous 243 MB catalog usable without copying its bytes.
                os.link(story_index, backup)
            except OSError as error:
                raise GameContentImportError(
                    f"Unable to preserve the previous story catalog: {error}"
                ) from error

        def catalog_progress(processed: int, total: int) -> None:
            self._raise_if_cancelled(cancel_event, message="Game import was cancelled")
            if progress is not None:
                progress(SourceAudioProgress("catalog", processed, total, "analyzing"))

        try:
            if progress is None:
                self._run(arguments, cancel_event)
            else:
                self._run(
                    (*arguments, "--progress-stdout"),
                    cancel_event,
                    scan_progress=progress,
                    progress_stages=STORY_IMPORT_STAGES,
                )
            if not story_index.is_file():
                self._record(
                    "import-result", outcome="missing-story-index", index=story_index
                )
                raise GameContentImportError(
                    "The game importer finished without producing story content."
                )
            roots = roots or self._previous_installation()
            if roots is not None:
                with self._stage("map-content"):
                    _require_extractor()
                    from r1999extractor.reverse1999_config import Reverse1999ConfigError
                    from r1999extractor.story_index import Reverse1999StoryError

                    try:
                        revised = include_map_content(
                            story_index, roots[1], resource_root=roots[0]
                        )
                    except (
                        Reverse1999ConfigError,
                        Reverse1999StoryError,
                        OSError,
                        ValueError,
                        KeyError,
                        TypeError,
                    ) as error:
                        raise GameContentImportError(
                            f"Unable to import story and map text: {error}"
                        ) from error
                if revised:
                    self._refresh_story_portraits(story_index, cancel_event, progress)
            self._index_reference_durations(story_index.parent, cancel_event, progress)
            catalog_progress(0, 0)
            with (
                self._stage("story-catalog-validation"),
                importing_story_effects(roots[2] if roots is not None else None),
            ):
                result = inspect_story_index(
                    story_index,
                    provider_id=self.provider_id,
                    catalog_progress=catalog_progress,
                )
            self._raise_if_cancelled(cancel_event, message="Game import was cancelled")
        except BaseException as error:
            if backup.is_file():
                attempt_cleanup(
                    lambda: os.replace(backup, story_index),
                    description="story catalog rollback",
                    primary_error=error,
                )
            else:
                attempt_cleanup(
                    lambda: story_index.unlink(missing_ok=True),
                    description="story catalog rollback",
                    primary_error=error,
                )
            if isinstance(error, PregenerationSetupError):
                self._raise_if_cancelled(
                    cancel_event, message="Game import was cancelled"
                )
            raise
        try:
            backup.unlink(missing_ok=True)
        except OSError as error:
            self._record("story-backup-cleanup", reason=str(error))
        return story_index, result

    def _refresh_story_portraits(
        self,
        story_index: Path,
        cancel_event: Cancellation | None,
        progress: Callable[[SourceAudioProgress], None] | None,
    ) -> None:
        # Bootstrap bound the character map to the pre-enrichment index. The
        # final index can also introduce speakers, so rebuild before voice planning.
        from r1999extractor.story_portraits import (
            StoryPortraitError,
            prepare_story_portraits,
        )

        def advance(event: ExtractorProgress) -> None:
            self._raise_if_cancelled(cancel_event, message="Game import was cancelled")
            if progress is not None:
                progress(
                    SourceAudioProgress(
                        "portraits", event["processed"], event["total"], event["state"]
                    )
                )

        try:
            prepare_story_portraits(story_index, progress=advance)
        except (OSError, ValueError, StoryPortraitError) as error:
            # Missing optional art must not block reading or voice generation.
            self._record("story-portraits-error", reason=str(error))

    def _index_reference_durations(
        self,
        indexes: Path,
        cancel_event: Cancellation | None,
        progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> None:
        if not extractor_available():
            return
        from vntts.games.reverse1999.voice_inventory import (
            index_voice_reference_durations,
        )

        def advance(processed: int, total: int) -> None:
            self._raise_if_cancelled(cancel_event, message="Game import was cancelled")
            if progress is not None and (processed % 32 == 0 or processed == total):
                progress(
                    SourceAudioProgress(
                        "voice-durations", processed, total, "analyzing"
                    )
                )

        try:
            with self._stage("voice-reference-durations", log_start=False):
                index_voice_reference_durations(
                    indexes / "english-bank-index.json", advance
                )
        except GameContentImportCancelled:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            self._record("voice-reference-durations-error", reason=str(error))

    def installed_story_changed(self) -> bool:
        """Check known source metadata without scanning or parsing game archives."""
        story_index = self.output_root / "reverse1999" / "story-index.jsonl"
        if not story_index.is_file() or not extractor_available():
            return False
        from r1999extractor import STORY_TEXT_POLICY

        try:
            metadata = _read_story_metadata(story_index)
        except OSError, ValueError:
            metadata = {}
        if (
            metadata.get("game") == "Reverse: 1999"
            and metadata.get("story_text_policy") != STORY_TEXT_POLICY
        ):
            self._record("story-update-check", changed=True, index=story_index)
            return True
        state_path = story_index.parent / "source-inputs.json"
        try:
            saved = decode_json(read_regular_text(state_path, encoding="utf-8"))
        except FileNotFoundError:
            roots = self._previous_installation()
            if roots is None:
                return False
            if (
                metadata.get("game") == "Reverse: 1999"
                and metadata.get("source_kind_counts")
                and metadata.get("map_content_version") != MAP_CONTENT_VERSION
            ):
                return True
            try:
                paths = self._story_input_paths(story_index, roots)
                changed = any(
                    path.stat().st_mtime_ns > story_index.stat().st_mtime_ns
                    for path in paths
                )
            except OSError, ValueError, KeyError, TypeError:
                return False
        except OSError, ValueError:
            changed = True
        else:
            changed = self._saved_story_inputs_changed(story_index, saved)
        bank_index = story_index.parent / "english-bank-index.json"
        if not changed:
            changed = not bank_index.is_file() or self._bank_index_is_stale(bank_index)
        self._record("story-update-check", changed=changed, index=story_index)
        return changed

    def _saved_story_inputs_changed(self, story_index: Path, saved: object) -> bool:
        """Validate persisted source signatures before using them for refresh."""
        from r1999extractor.source_audio_policy import SOURCE_AUDIO_COMPLETENESS_POLICY

        try:
            if not isinstance(saved, dict):
                raise ValueError("Invalid saved import inputs")
            inputs = saved.get("inputs")
            if (
                type(saved.get("version")) is not int
                or saved.get("version") != 5
                or saved.get("map_content_version") != MAP_CONTENT_VERSION
                or saved.get("source_audio_completeness_policy")
                != SOURCE_AUDIO_COMPLETENESS_POLICY
                or not isinstance(inputs, dict)
                or len(inputs) < 4
            ):
                raise ValueError("Invalid saved import inputs")
            if not self._matches_file_signature(saved.get("story_index"), story_index):
                return True
            for raw_path, signature in inputs.items():
                if not isinstance(raw_path, str) or not raw_path:
                    raise ValueError("Invalid saved import input path")
                if not self._matches_file_signature(signature, Path(raw_path)):
                    return True
        except OSError, ValueError, TypeError:
            return True
        return False

    @staticmethod
    def _file_signature(path: Path) -> list[int]:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

    @classmethod
    def _matches_file_signature(cls, value: object, path: Path) -> bool:
        return (
            isinstance(value, list)
            and len(value) == 3
            and all(type(component) is int for component in value)
            and value == cls._file_signature(path)
        )

    @staticmethod
    def _story_input_paths(
        story_index: Path, roots: InstallationRoots
    ) -> tuple[Path, ...]:
        metadata = _read_story_metadata(story_index)
        source = metadata.get("source_bundle")
        if not isinstance(source, str) or not source:
            raise ValueError("Imported story source is missing")
        bundle = Path(source).resolve()
        if bundle.parent != (roots[0] / "bundles").resolve():
            raise ValueError("Imported story source is outside the selected game")
        configs = roots[1]
        return (
            bundle,
            configs,
            *sorted(configs.glob("datacfg_*.dat")),
            configs / "language/json_language_en.json.dat",
        )

    def _remember_story_inputs(
        self, story_index: Path, roots: InstallationRoots
    ) -> None:
        from r1999extractor.source_audio_policy import SOURCE_AUDIO_COMPLETENESS_POLICY

        try:
            inputs = {
                str(path): self._file_signature(path)
                for path in self._story_input_paths(story_index, roots)
            }
            atomic_write_json(
                story_index.parent / "source-inputs.json",
                {
                    "version": 5,
                    "map_content_version": MAP_CONTENT_VERSION,
                    "source_audio_completeness_policy": SOURCE_AUDIO_COMPLETENESS_POLICY,
                    "story_index": self._file_signature(story_index),
                    "inputs": inputs,
                },
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._record("story-inputs-save", outcome="failed", reason=str(error))

    def _remember_installation(self, roots: InstallationRoots) -> None:
        resources, configs, audio = roots
        try:
            atomic_write_json(
                self.installation_file,
                {
                    "resource_root": str(resources),
                    "config_directory": str(configs),
                    "audio_directory": str(audio),
                },
            )
            self._record(
                "installation-save", path=self.installation_file, outcome="complete"
            )
        except OSError as error:
            # Import remains useful even if settings cannot be persisted.
            self._record(
                "installation-save",
                path=self.installation_file,
                outcome="failed",
                reason=str(error),
            )

    def _previous_installation(self) -> InstallationRoots | None:
        """Prefer durable selection; an existing index can recover older imports."""
        try:
            saved = decode_json(
                read_regular_text(self.installation_file, encoding="utf-8")
            )
            if not isinstance(saved, dict):
                raise ValueError("Invalid saved installation paths")
            values: list[Path] = []
            for key in ("resource_root", "config_directory", "audio_directory"):
                value = saved[key]
                if not isinstance(value, str) or not value:
                    raise ValueError("Invalid saved installation paths")
                values.append(Path(value))
            resources, configs, audio = values
            roots = resources, configs, audio
            if not (
                all(path.is_absolute() for path in roots)
                and (resources / "bundles").is_dir()
                and not _missing_config_files(configs)
                and any(audio.glob("*.bnk"))
            ):
                raise ValueError("Saved installation files are no longer available")
            self._record(
                "installation-load",
                path=self.installation_file,
                outcome="complete",
                resource_root=resources,
                config_directory=configs,
                audio_directory=audio,
            )
            return roots
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._record(
                "installation-load",
                path=self.installation_file,
                outcome="rejected",
                reason=str(error),
            )
        story_index = self.output_root / "reverse1999" / "story-index.jsonl"
        self._record("saved-source", index=story_index, exists=story_index.is_file())
        try:
            metadata = _read_story_metadata(story_index)
            source = metadata.get("source_bundle")
            if not isinstance(source, str) or not source:
                self._record("saved-source", reason="source_bundle missing or invalid")
                return None
            bundle = Path(source)
            exists = bundle.is_file()
            self._record("saved-source", source_bundle=bundle, exists=exists)
            if not exists or bundle.parent.name != "bundles":
                self._record(
                    "saved-source",
                    reason="bundle absent or not inside bundles directory",
                )
                return None
            return resolve_reverse1999_installation(bundle.parent.parent)
        except (OSError, ValueError, AttributeError, GameContentImportError) as error:
            # Removed/moved sources must not prevent a fresh automatic import.
            self._record(
                "saved-source",
                outcome="rejected",
                exception_type=type(error).__name__,
                reason=str(error),
            )
            return None

    def selected_installation_root(self) -> Path | None:
        """Return the resource root currently reused for automatic imports."""
        roots = self._previous_installation()
        return roots[0] if roots is not None else None

    def owns_prepared_voice_catalog(self, manifest: Path) -> bool:
        command = self.command()
        return (
            command is not None
            and self._uses_bundled_command(command)
            and manifest.resolve().is_relative_to(
                self.output_root.resolve() / "reverse1999" / "voice-candidates"
            )
        )

    def _uses_bundled_command(self, command: Sequence[str]) -> bool:
        return self._configured_command is None and (
            len(command) > 1
            or Path(command[0]).resolve().parent
            == Path(sysconfig.get_path("scripts")).resolve()
        )

    def prepare_voice_candidates(
        self,
        job: PregenerationJob,
        cancel_event: Cancellation | None = None,
        *,
        speech_backend: str = "",
        progress: ProgressCallback | None = None,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> Path | None:
        """Prepare only candidate references needed by the selected stories."""
        if job.game != self.display_name or not extractor_available():
            return None
        with self._stage("voice-candidates-selection"):
            roles = _candidate_roles(
                job, self.output_root / "reverse1999" / "narrator-index.jsonl"
            )
        if not roles:
            return None
        return self.prepare_voice_roles(
            roles,
            cancel_event,
            speech_backend=speech_backend,
            progress=progress,
            target_story_index=job.story_index,
            scan_progress=scan_progress,
        )

    def find_covering_voice_candidates(
        self,
        job: PregenerationJob,
        confirmed_jobs: Iterable[PregenerationJob],
        cancel_event: Cancellation | None = None,
        *,
        speech_backend: str = "",
    ) -> CoveringVoiceCatalog | None:
        """Reuse only an existing, complete extractor result for a larger selection."""
        from vntts.speech.voice_candidate import PregenerationVoiceError

        command = self.command()
        indexes = self.output_root.resolve() / "reverse1999"
        references = indexes / "narrator-index.jsonl"
        if (
            job.provider_id != self.provider_id
            or job.game != self.display_name
            or not command
            or not self._uses_bundled_command(command)
            or not references.is_file()
            or not (indexes / "voice-candidates").is_dir()
        ):
            return None
        for original in confirmed_jobs:
            self._raise_if_cancelled(
                cancel_event, message="Voice preparation was cancelled"
            )
            if (
                original.provider_id != job.provider_id
                or original.game != job.game
                or original.game_id != job.game_id
                or original.catalog_story_index_sha256 != job.catalog_story_index_sha256
                or original.catalog_story_index != job.catalog_story_index
                or not set(job.selected_story_ids) < set(original.selected_story_ids)
                or not set(job.selected_line_ids) < set(original.selected_line_ids)
            ):
                continue
            target = Path(original.story_index).expanduser()
            revisions = _candidate_index_revisions(indexes, target)
            if revisions is None or revisions[1] is None:
                continue
            try:
                available = _cached_playable_voice_roles(references)
                requested = set(_candidate_roles(job, available=available))
                if not requested:
                    return None
                roles = _candidate_roles(original, available=available)
                if not requested.issubset(roles):
                    continue
                with voice_candidate_cache_guard(indexes / "voice-candidates") as cache:
                    manifest = self._find_prepared_role_voice_catalog(
                        cache.root,
                        roles,
                        target,
                        reference_admission_policy(speech_backend),
                    )
                    if manifest is None:
                        continue
                    result = _covering_voice_catalog(
                        job,
                        original,
                        manifest,
                        revisions,
                        roles,
                        requested,
                        speech_backend,
                        cancel_event,
                    )
                    if (
                        result is not None
                        and _candidate_index_revisions(indexes, target) == revisions
                    ):
                        cache.claim(manifest)
                        return result
            except GameContentImportCancelled:
                raise
            except (
                GameContentImportError,
                PregenerationVoiceError,
                OSError,
                TypeError,
                ValueError,
            ):
                # The larger selection is optional. Prepare the current one normally.
                continue
        return None

    def prepare_source_audio_semantics(
        self,
        job: PregenerationJob,
        cancel_event: Cancellation | None = None,
        *,
        progress: ProgressCallback | None = None,
        provision_model: bool = False,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> GameContent | None:
        """Publish an offline semantic successor for the selected story stages.

        The caller must replace the old content/job with the returned successor
        before preparing its queue.  This method never changes the job's source
        index, so a cancelled or failed authoring run cannot affect playback.
        """
        if job.provider_id != self.provider_id or job.game != self.display_name:
            return None
        with self._stage("source-audio-semantic-preflight"):
            self._raise_if_cancelled(cancel_event)
            has_extractor = extractor_available()
            if has_extractor:
                document = self._selected_source_audio_snapshot(job)
            else:
                try:
                    document = load_verified_story_index_document(
                        job.story_index, job.story_index_sha256
                    )
                except (OSError, StoryIndexError, ValueError) as error:
                    raise GameContentImportError(
                        f"Unable to inspect selected source audio: {error}"
                    ) from error
            source = document.path
            selected = set(job.selected_line_ids)
            selected_records = tuple(
                record for record in document.records if record.line_id in selected
            )
            if len(selected_records) != len(selected):
                raise GameContentImportError("Selected story lines changed before ASR")
            chapters = tuple(sorted({record.chapter for record in selected_records}))
            if not chapters:
                raise GameContentImportError("Choose at least one story stage first")
            if not has_extractor:
                from vntts.games.reverse1999.source_audio import declares_source_audio

                if any(
                    declares_source_audio(record.document, reverse_story=True)
                    for record in selected_records
                ):
                    raise GameContentImportError(_MISSING_EXTRACTOR)
                return None
            if not any(
                record.source_audio_status == "available" for record in selected_records
            ):
                return inspect_story_index(source, provider_id=self.provider_id)
            if self._semantic_evidence_is_current(source, document, selected):
                return inspect_story_index(source, provider_id=self.provider_id)

            root = self._semantic_output_root(job)
            timed_story = root / "timed-story-index.jsonl"
            semantic_story = root / "story-index.jsonl"
            evidence = root / "source-audio-semantic-evidence.json"
            if self._semantic_success_is_current(
                semantic_story, evidence, selected, source_snapshot=document
            ):
                timed_story.unlink(missing_ok=True)
                return inspect_story_index(semantic_story, provider_id=self.provider_id)
            # These are only private, derived outputs.  A semantic publisher can
            # atomically leave either destination behind if its sibling fails;
            # remove that incomplete pair and reuse the expensive timed successor.
            semantic_story.unlink(missing_ok=True)
            evidence.unlink(missing_ok=True)
            root.mkdir(parents=True, exist_ok=True)
            if timed_story.exists() and not self._matches_selected_snapshot(
                timed_story, document, selected
            ):
                timed_story.unlink()
        decoder, bank_index = self._prepare_timed_source_audio(
            source,
            timed_story,
            chapters,
            cancel_event,
            progress=progress,
            scan_progress=scan_progress,
        )
        asr_chapters = self._timed_story_asr_chapters(timed_story, selected)
        if not asr_chapters:
            return inspect_story_index(timed_story, provider_id=self.provider_id)
        self._publish_source_audio_semantics(
            timed_story,
            semantic_story,
            evidence,
            bank_index,
            decoder,
            asr_chapters,
            cancel_event,
            progress=progress,
            provision_model=provision_model,
            scan_progress=scan_progress,
        )
        self._raise_if_cancelled(cancel_event)
        if not self._semantic_success_is_current(
            semantic_story, evidence, selected, source_snapshot=document
        ):
            raise GameContentImportError(
                "Source-audio semantic publisher produced unverifiable evidence."
            )
        timed_story.unlink(missing_ok=True)
        return inspect_story_index(semantic_story, provider_id=self.provider_id)

    def _selected_source_audio_snapshot(
        self, job: PregenerationJob
    ) -> StoryIndexDocument:
        from vntts.selected_story_snapshot import create_selected_story_snapshot

        source = Path(job.story_index).expanduser().resolve()
        try:
            source = create_selected_story_snapshot(
                source,
                job.story_index_sha256,
                job.selected_line_ids,
                job.selected_story_ids,
                self._semantic_output_root(job) / "selected",
            )
            document = load_verified_story_index_document(source, sha256_file(source))
            return reset_stale_source_audio_semantics(
                document,
                self._semantic_output_root(job) / "input" / "story-index.jsonl",
            )
        except (
            OSError,
            StoryIndexError,
            SourceAudioSemanticEvidenceError,
            ValueError,
        ) as error:
            raise GameContentImportError(
                f"Unable to inspect selected source audio: {error}"
            ) from error

    def prepare_reading_source_audio(
        self,
        revision: ContentRevision,
        chapter: str,
        cancel_event: Cancellation | None,
        *,
        progress: ProgressCallback | None = None,
    ) -> Path:
        """Prepare one chapter of installed story speech without a generation job."""
        self._raise_if_cancelled(cancel_event)
        _require_extractor()
        from r1999extractor.source_audio_policy import (
            SOURCE_AUDIO_COMPLETENESS_POLICY,
            apply_main_story_source_audio_policy,
        )

        bank_index = self.output_root / "reverse1999" / "english-bank-index.json"
        try:
            fingerprint = {
                "version": 2,
                "source_audio_completeness_policy": SOURCE_AUDIO_COMPLETENESS_POLICY,
                "source_sha256": revision.source_sha256,
                "bank_sha256": sha256_file(bank_index),
                "chapter": chapter,
            }
            document = revision.read_chapter(chapter)
            selected = document.records
            if not selected or any(
                row.document.get("collection_kind") != "main_story"
                and not is_event_episode_source(row.document)
                for row in selected
            ):
                raise GameContentImportError(
                    "Reading source-audio timing requires a main-story chapter "
                    "or an event episode."
                )
            if not any(
                has_full_story_source_audio(row.document, reverse_story=True)
                for row in selected
            ):
                raise GameContentImportError(
                    "This chapter has no installed source audio."
                )
            if self._bank_index_is_stale(bank_index):
                raise GameContentImportError(
                    "Installed game audio index is stale; import the game again."
                )
            root = (
                self.output_root
                / "reverse1999"
                / "reading-source-audio"
                / canonical_document_sha256(fingerprint)
            )
            timed_story = root / "story-index.jsonl"
            try:
                if self._reading_source_audio_is_current(timed_story, selected):
                    self._raise_if_cancelled(cancel_event)
                    return timed_story
            except OSError, StoryIndexError, ValueError:
                pass
            root.mkdir(parents=True, exist_ok=True)
            timed_story.unlink(missing_ok=True)
            metadata = dict(document.metadata)
            metadata.pop("selection_origin", None)
            records = [row.to_record() for row in selected]
            apply_main_story_source_audio_policy(metadata, records)
            chapter_source = root / "input" / "story-index.jsonl"
            chapter_source.parent.mkdir(exist_ok=True)
            write_story_index_document(chapter_source, metadata, records)
            self._prepare_timed_source_audio(
                chapter_source, timed_story, (chapter,), cancel_event, progress=progress
            )
            self._raise_if_cancelled(cancel_event)
            if not self._reading_source_audio_is_current(timed_story, selected):
                raise GameContentImportError(
                    "Source-audio timing changed or produced unverifiable game audio."
                )
            self._raise_if_cancelled(cancel_event)
            return timed_story
        except (OSError, StoryIndexError, ValueError) as error:
            raise GameContentImportError(
                f"Unable to measure reading source audio: {error}"
            ) from error

    @staticmethod
    def _reading_source_audio_is_current(
        timed_story: Path, selected: Sequence[StoryIndexRecord]
    ) -> bool:
        from r1999extractor.source_audio_policy import (
            apply_main_story_source_audio_policy,
        )

        timed = load_story_index_document(timed_story)
        identity_fields = (
            "line_id",
            "chapter",
            "speaker",
            "text_sha256",
            "collection_kind",
            "event_episode_order",
            "source_kind",
            "source",
            "source_audio_status",
            "source_audio_id",
            "source_audio_cue_index",
            "source_bank",
            "source_event",
            "source_media_ids",
            "available_media_ids",
        )
        if len(timed.records) != len(selected):
            return False
        originals = [row.to_record() for row in selected]
        apply_main_story_source_audio_policy({}, originals)
        for original, measured in zip(originals, timed.records, strict=True):
            if any(
                original.get(field) != measured.document.get(field)
                for field in identity_fields
            ):
                return False
            if (
                measured.source_audio_status == "available"
                and verified_source_audio_timing(
                    measured.document,
                    completion_contract=str(
                        timed.metadata.get("source_audio_completion") or ""
                    ),
                )
                is None
            ):
                return False
        return True

    def _prepare_timed_source_audio(
        self,
        source: Path,
        timed_story: Path,
        chapters: tuple[str, ...],
        cancel_event: Cancellation | None,
        *,
        progress: ProgressCallback | None,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> tuple[Path, Path]:
        with self._stage("decoder-preparation"):
            decoder = ensure_game_decoder(
                cancellation=cancel_event,
                progress=progress,
                allow_homebrew=self.allow_decoder_homebrew,
            )
        self._raise_if_cancelled(cancel_event)
        bank_index = self.output_root / "reverse1999" / "english-bank-index.json"
        if not bank_index.is_file():
            raise GameContentImportError(
                "Installed game audio index is missing; import the game again."
            )
        duration_command = self._publisher_command(
            "r1999-source-audio-duration", "r1999extractor.source_audio_duration"
        )
        if duration_command is None:
            raise GameContentImportError(
                "Reverse: 1999 source-audio duration publisher is not installed."
            )
        if not timed_story.exists():
            if progress is not None:
                progress("Measuring selected game speech...")
            duration_arguments = [
                *duration_command,
                "--story-index",
                str(source),
                "--bank-index",
                str(bank_index),
                "--output",
                str(timed_story),
                "--decoder",
                str(decoder),
                "--cache-dir",
                str(self.output_root / "reverse1999" / "source-audio-analysis-cache"),
            ]
            for chapter in chapters:
                duration_arguments.extend(("--chapter", chapter))
            self._run_source_audio_publisher(
                duration_arguments, cancel_event, scan_progress
            )
        self._raise_if_cancelled(cancel_event)
        return decoder, bank_index

    def _timed_story_asr_chapters(
        self, timed_story: Path, selected: set[str]
    ) -> tuple[str, ...]:
        try:
            timed_document = load_story_index_document(timed_story)
        except (OSError, StoryIndexError, ValueError) as error:
            raise GameContentImportError(
                f"Source-audio timing publisher produced an invalid story index: {error}"
            ) from error
        completion = str(timed_document.metadata.get("source_audio_completion") or "")
        coverage = validated_source_audio_coverage(timed_story, timed_document)
        return tuple(
            sorted(
                {
                    record.chapter
                    for record in timed_document.records
                    if record.line_id in selected
                    and record.source_audio_status == "available"
                    and has_source_media_identity(record.document)
                    and record.document.get("source_audio_completeness") == "unknown"
                    and not has_authoritative_source_audio(record, completion, coverage)
                }
            )
        )

    def _publish_source_audio_semantics(
        self,
        timed_story: Path,
        semantic_story: Path,
        evidence: Path,
        bank_index: Path,
        decoder: Path,
        chapters: tuple[str, ...],
        cancel_event: Cancellation | None,
        *,
        progress: ProgressCallback | None,
        provision_model: bool,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> None:
        with self._stage("source-audio-model-preparation"):
            model = self._resolve_asr_model(
                cancel_event, progress=progress, provision_model=provision_model
            )
        if progress is not None:
            progress("Classifying selected game speech with offline ASR...")
        semantic_arguments = [
            "--story-index",
            str(timed_story),
            "--bank-index",
            str(bank_index),
            "--model",
            str(model),
            "--evidence-output",
            str(evidence),
            "--story-output",
            str(semantic_story),
            "--decoder",
            str(decoder),
            "--cache-dir",
            str(self.output_root / "reverse1999" / "source-audio-analysis-cache"),
        ]
        for chapter in chapters:
            semantic_arguments.extend(("--chapter", chapter))
        environment = dict(os.environ)
        if (
            "OMP_NUM_THREADS" not in environment
            and "MKL_NUM_THREADS" not in environment
        ):
            # Short ASR cues slow down with oversized CPU thread pools.
            threads = str(min(4, os.cpu_count() or 1))
            environment["OMP_NUM_THREADS"] = threads
            environment["MKL_NUM_THREADS"] = threads
        command = (
            (sys.executable, "--source-audio-publisher-worker", "semantics")
            if getattr(sys, "frozen", False)
            else (sys.executable, "-m", "vntts.source_audio_worker")
        )
        started = time.monotonic()
        with self._stage("source-audio-semantic-publisher"):
            try:
                state, load_ms = self._semantic_worker.run(
                    command,
                    semantic_arguments,
                    cancel_event,
                    self._source_audio_progress_reporter(scan_progress, started),
                    environment=environment,
                )
            except SourceAudioWorkerCancelled as error:
                raise GameContentImportCancelled(str(error)) from error
            except (SourceAudioWorkerError, OSError, ValueError) as error:
                raise GameContentImportError(
                    f"Could not classify original game speech: {error}"
                ) from error
            self._record("source-audio-parakeet", outcome=state, elapsed_ms=load_ms)

    def _run_source_audio_publisher(
        self,
        arguments: Sequence[str],
        cancel_event: Cancellation | None,
        scan_progress: Callable[[SourceAudioProgress], None] | None,
        *,
        environment: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        return self._run(
            (*arguments, "--progress-stdout")
            if scan_progress is not None
            else arguments,
            cancel_event,
            scan_progress=scan_progress,
            environment=environment,
            source_audio=True,
        )

    def _resolve_asr_model(
        self,
        cancel_event: Cancellation | None,
        *,
        progress: ProgressCallback | None,
        provision_model: bool,
    ) -> Path:
        from vntts.speech.asr_model import (
            ManagedAsrModelError,
            install_managed_asr_model,
            resolve_managed_asr_model,
        )

        self._raise_if_cancelled(cancel_event)
        try:
            return resolve_managed_asr_model()
        except ManagedAsrModelError as error:
            if not provision_model:
                raise GameContentImportError(
                    f"Offline source-audio ASR model is unavailable: {error}"
                ) from error
            if progress is not None:
                progress("Installing the pinned offline ASR model...")
            try:
                result = install_managed_asr_model()
            except ManagedAsrModelError as install_error:
                raise GameContentImportError(
                    f"Unable to install offline source-audio ASR model: {install_error}"
                ) from install_error
            self._raise_if_cancelled(cancel_event)
            return Path(result["model_directory"])

    @staticmethod
    def _raise_if_cancelled(
        cancel_event: Cancellation | None,
        *,
        message: str = "Source-audio semantic preparation cancelled",
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GameContentImportCancelled(message)

    @staticmethod
    def _publisher_command(executable: str, module: str) -> tuple[str, ...] | None:
        if getattr(sys, "frozen", False):
            worker = {
                "r1999-source-audio-duration": "duration",
            }.get(executable)
            return (
                (sys.executable, "--source-audio-publisher-worker", worker)
                if worker is not None
                else None
            )
        command = shutil.which(executable)
        if command:
            return (command,)
        try:
            module_available = importlib.util.find_spec(module) is not None
        except ImportError, ModuleNotFoundError, ValueError:
            module_available = False
        return (sys.executable, "-m", module) if module_available else None

    def _semantic_output_root(self, job: PregenerationJob) -> Path:
        from r1999extractor.source_audio_policy import SOURCE_AUDIO_COMPLETENESS_POLICY

        return (
            self.output_root
            / "reverse1999"
            / "source-audio-semantics"
            / job.job_id
            / "parakeet-v3-16k-bounded-v1"
            / str(SOURCE_AUDIO_COMPLETENESS_POLICY)
        )

    @staticmethod
    def _semantic_evidence_is_current(
        story: Path, document: StoryIndexDocument, selected: set[str]
    ) -> bool:
        selected_available = tuple(
            record
            for record in document.records
            if record.line_id in selected and record.source_audio_status == "available"
        )
        story_originals = {
            record.line_id
            for record in selected_available
            if has_full_story_source_audio(record.document, reverse_story=True)
        }
        if any(
            record.line_id in story_originals
            and verified_source_audio_timing(
                record.document,
                completion_contract=str(
                    document.metadata.get("source_audio_completion") or ""
                ),
            )
            is None
            for record in selected_available
        ):
            return False
        if story_originals and len(story_originals) == len(selected_available):
            return True
        evidence = story.parent / "source-audio-semantic-evidence.json"
        try:
            authority = load_source_audio_semantic_evidence(evidence, document)
        except OSError, SourceAudioSemanticEvidenceError, ValueError:
            return False
        if not semantic_preprocessing_is_current(authority):
            return False
        selected_source_records = tuple(
            record
            for record in selected_available
            if record.line_id not in story_originals
            and has_source_media_identity(record.document)
        )
        return bool(selected_source_records) and all(
            record.document.get("source_audio_completeness") != "unknown"
            and (
                record.document.get("source_audio_completeness") != "full"
                or record.document.get("source_audio_semantic_evidence_entry_id")
            )
            and (
                record.document.get("source_audio_completeness_reason")
                not in ("asr-transcript-mismatch", "asr-no-transcript")
                or record.document.get("source_audio_semantic_evidence_entry_id")
            )
            for record in selected_source_records
        )

    @classmethod
    def _semantic_success_is_current(
        cls,
        story: Path,
        evidence: Path,
        selected: set[str],
        *,
        source_snapshot: StoryIndexDocument | None = None,
    ) -> bool:
        try:
            document = load_verified_story_index_document(story, sha256_file(story))
        except OSError, StoryIndexError, ValueError:
            return False
        if evidence != story.parent / "source-audio-semantic-evidence.json":
            return False
        if source_snapshot is not None and (
            {record.line_id for record in document.records} != selected
            or document.metadata.get("selection_origin")
            != source_snapshot.metadata.get("selection_origin")
        ):
            return False
        return cls._semantic_evidence_is_current(story, document, selected)

    @staticmethod
    def _matches_selected_snapshot(
        story: Path, source_snapshot: StoryIndexDocument, selected: set[str]
    ) -> bool:
        try:
            document = load_verified_story_index_document(story, sha256_file(story))
        except OSError, StoryIndexError, ValueError:
            return False
        return {
            record.line_id for record in document.records
        } == selected and document.metadata.get(
            "selection_origin"
        ) == source_snapshot.metadata.get("selection_origin")

    def cached_character_voices(self) -> tuple[tuple[str, ...], set[str]]:
        """Return known names and roles with an installed live reference candidate."""
        names, automatic = self._narrator_character_voices(cached_only=True)
        return names, set(automatic)

    def narrator_characters(
        self,
        cancel_event: Cancellation | None = None,
        installation_root: PathInput | None = None,
        *,
        cached_only: bool = False,
    ) -> tuple[str, ...]:
        """List character voices, optionally without starting a game import."""
        names, _automatic = self._narrator_character_voices(
            cancel_event, installation_root, cached_only=cached_only
        )
        return names

    def _narrator_character_voices(
        self,
        cancel_event: Cancellation | None = None,
        installation_root: PathInput | None = None,
        *,
        cached_only: bool,
    ) -> tuple[tuple[str, ...], frozenset[str]]:
        if not extractor_available():
            if cached_only:
                return (), frozenset()
            raise GameContentImportError(_MISSING_EXTRACTOR)
        story_index = self.output_root / "reverse1999" / "narrator-index.jsonl"
        bank_index = story_index.parent / "english-bank-index.json"
        narrator_banks = story_index.parent / "narrator-banks.json"
        self._record(
            "narrator-cache",
            index=story_index,
            cache_state={
                "narrator_index": story_index.is_file(),
                "bank_index": bank_index.is_file(),
                "narrator_banks": narrator_banks.is_file(),
                "explicit_selection": installation_root is not None,
            },
        )
        if (
            installation_root is not None
            or not story_index.is_file()
            or not bank_index.is_file()
            or not narrator_banks.is_file()
            or self._bank_index_is_stale(bank_index)
        ):
            if cached_only:
                return (), frozenset()
            self.import_installed(cancel_event, installation_root)
        elif not cached_only:
            self._index_reference_durations(story_index.parent, cancel_event)
        try:
            sources = (story_index, narrator_banks)
            signatures = tuple(source_signature(path) for path in sources)
            checksums = tuple(
                self._narrator_source_sha256(path, signature)
                for path, signature in zip(sources, signatures, strict=True)
            )
            names, automatic = self._cached_narrator_character_voices(
                *sources, *checksums
            )
            if tuple(source_signature(path) for path in sources) != signatures:
                raise GameContentImportError(
                    "Narrator sources changed while being read"
                )
        except (OSError, StoryIndexError, ValueError) as error:
            raise GameContentImportError(str(error)) from error
        self._record(
            "narrator-result",
            characters=len(names),
            outcome="complete" if names else "empty",
        )
        return names, automatic

    @staticmethod
    @lru_cache(maxsize=8)
    def _cached_narrator_source_sha256(path: Path, signature: SourceSignature) -> str:
        from r1999extractor.index_checksums import verified_index_sha256

        checksum: str = verified_index_sha256(path, signature)
        return checksum

    @classmethod
    def _narrator_source_sha256(cls, path: Path, signature: SourceSignature) -> str:
        from r1999extractor import index_checksums

        # The in-memory cache needs the same change-time guarantee as the sidecar.
        checksum: Callable[[Path, SourceSignature], str] = (
            cls._cached_narrator_source_sha256
            if index_checksums.reusable_index_signature(path) == signature
            else index_checksums.verified_index_sha256
        )
        return checksum(path, signature)

    @staticmethod
    @lru_cache(maxsize=4)
    def _cached_narrator_character_voices(
        story_index: Path,
        narrator_banks: Path,
        index_sha256: str,
        banks_sha256: str,
    ) -> tuple[tuple[str, ...], frozenset[str]]:
        cache = story_index.parent / "narrator-characters.json"
        try:
            saved = decode_json(read_regular_text(cache, encoding="utf-8"))
            if not isinstance(saved, dict):
                raise ValueError("Narrator character cache must be an object")
            names = saved["characters"]
            automatic = saved["automatic_roles"]
            if (
                type(saved["version"]) is int
                and saved["version"] == 3
                and saved["story_index_sha256"] == index_sha256
                and saved["narrator_banks_sha256"] == banks_sha256
                and isinstance(names, list)
                and all(isinstance(name, str) and name.strip() for name in names)
                and isinstance(automatic, list)
                and all(
                    isinstance(role, str)
                    and role
                    and normalize_character_name(role) == role
                    for role in automatic
                )
            ):
                return tuple(names), frozenset(automatic)
        except OSError, ValueError, KeyError, TypeError:
            pass
        signatures = (source_signature(story_index), source_signature(narrator_banks))
        banks_payload = read_regular_bytes(narrator_banks)
        if hashlib.sha256(banks_payload).hexdigest() != banks_sha256:
            raise GameContentImportError("Narrator banks changed while being read")
        banks = decode_json(banks_payload.decode("utf-8"))
        if not isinstance(banks, (dict, list)) or not all(
            isinstance(name, str) for name in banks
        ):
            raise GameContentImportError(
                "Narrator banks must be an object or list of names"
            )
        characters = {
            normalize_character_name(name): name
            for name in banks
            if not is_narrator(name)
        }
        names, automatic = Reverse1999GameImporter._narrator_index_character_voices(
            story_index,
            index_sha256,
            {normalize_character_name(name) for name in banks},
        )
        for character in names:
            characters.setdefault(normalize_character_name(character), character)
        if (
            source_signature(story_index),
            source_signature(narrator_banks),
        ) != signatures:
            raise GameContentImportError("Narrator sources changed while being read")
        result = tuple(sorted(characters.values(), key=str.casefold))
        with suppress(OSError):
            atomic_write_json(
                cache,
                {
                    "version": 3,
                    "story_index_sha256": index_sha256,
                    "narrator_banks_sha256": banks_sha256,
                    "characters": result,
                    "automatic_roles": sorted(automatic),
                },
            )
        return result, automatic

    @staticmethod
    def _narrator_index_character_voices(
        path: Path, expected_sha256: str, bank_roles: set[str]
    ) -> tuple[tuple[str, ...], frozenset[str]]:
        from r1999extractor.story_voice_candidates import (
            is_playable_main_voice_reference,
        )

        # Reuse the pinned contract's validators without building authoring records.
        from vntts_artifacts.story_index import (
            _canonical_text,
            _load_strict_json,
            _optional_canonical_text,
            _strict_source_audio_status,
            _validate_metadata,
        )

        from vntts.path_safety import open_regular_binary

        digest = hashlib.sha256()
        characters: dict[str, str] = {}
        line_ids = set()
        playable_roles = bank_roles.copy()
        invalid_roles: set[str] = set()
        groups: dict[tuple[str, bool, str, int], str | None] = {}
        try:
            with open_regular_binary(path) as stream:
                raw = next(stream)
                digest.update(raw)
                metadata = _load_strict_json(raw.decode("utf-8"))
                _validate_metadata(metadata)
                if type(metadata.get("line_count")) is not int:
                    raise ValueError("Narrator-index line count must be an integer")
                for raw in stream:
                    digest.update(raw)
                    record = _load_strict_json(raw.decode("utf-8"))
                    if (
                        not isinstance(record, dict)
                        or record.get("record_type") != "line"
                    ):
                        raise ValueError("Expected a narrator-index line")
                    line_id = _canonical_text(record.get("line_id"), "line_id")
                    if line_id in line_ids:
                        raise ValueError("Duplicate narrator-index line identity")
                    line_ids.add(line_id)
                    speaker = _canonical_text(record.get("speaker"), "speaker")
                    voice = _optional_canonical_text(
                        record.get("voice_character"), "voice_character"
                    )
                    status = _strict_source_audio_status(record)
                    if status != "available":
                        continue
                    character = synthesis_character_for_line(speaker, voice or speaker)
                    if not is_narrator(character):
                        characters.setdefault(
                            normalize_character_name(character), character
                        )
                    role = normalize_character_name(voice or "")
                    if not role or record.get("source_audio_status") != "available":
                        continue
                    reference = _narrator_reference_fields(record)
                    if reference is None:
                        invalid_roles.add(role)
                        continue
                    bank, media_ids, transcript, checksum = reference
                    playable = line_id.startswith("playable-voice:")
                    if playable:
                        playable_roles.add(role)
                        if not is_playable_main_voice_reference(line_id, bank):
                            continue
                    if len(media_ids) != 1:
                        continue
                    group = role, playable, bank, media_ids[0]
                    if group in groups:
                        if groups[group] != checksum:
                            groups[group] = None
                    else:
                        words = _NARRATOR_TRANSCRIPT_WORD.findall(transcript.casefold())
                        groups[group] = (
                            checksum
                            if len(words) >= 6 and len(set(words)) >= 4
                            else None
                        )
                if metadata["line_count"] != len(line_ids):
                    raise ValueError("Narrator-index line count mismatch")
        except (
            OSError,
            ValueError,
            StoryIndexError,
            StopIteration,
            RecursionError,
        ) as error:
            raise GameContentImportError(
                f"Unable to read narrator index {path}: {error}"
            ) from error
        if digest.hexdigest() != expected_sha256:
            raise GameContentImportError("Narrator index changed while being read")
        # Match the extractor's single-role list_narrator_references in one pass.
        # Known playable roles cannot use story audio when playable speech is absent.
        automatic = frozenset(
            role
            for (role, playable, _bank, _media), checksum in groups.items()
            if checksum is not None
            and role not in invalid_roles
            and (playable or role not in playable_roles)
        )
        return tuple(characters.values()), automatic

    @staticmethod
    @lru_cache(maxsize=1)
    def _cached_bank_index_document(path: Path, signature: SourceSignature) -> object:
        document = decode_json(read_regular_text(path, encoding="utf-8"))
        if source_signature(path) != signature:
            raise GameContentImportError("Audio bank index changed while being read")
        # Version 6 embeds the entire media inventory alongside source fingerprints.
        # Keep the fields used for staleness checks without retaining that inventory.
        if (
            isinstance(document, dict)
            and document.get("version") == 6
            and isinstance(document.get("banks"), list)
        ):
            return {
                "version": 6,
                "game_audio_directory": document.get("game_audio_directory"),
                "bank_count": document.get("bank_count"),
                "banks": [
                    {
                        key: bank.get(key)
                        for key in ("path", "size", "mtime_ns", "source_directory")
                    }
                    if isinstance(bank, dict)
                    else bank
                    for bank in document["banks"]
                ],
            }
        return document

    @staticmethod
    def _bank_index_is_stale(path: Path) -> bool:
        from r1999extractor.reverse1999_index import bank_index_staleness_reasons

        from vntts.support import record_game_import

        try:
            signature = source_signature(path)
            document = Reverse1999GameImporter._cached_bank_index_document(
                path, signature
            )
        except (OSError, ValueError, StoryIndexError, GameContentImportError) as error:
            record_game_import(
                "bank-index", index=path, reason=str(error), cache_state="unreadable"
            )
            return True
        reasons = bank_index_staleness_reasons(document)
        record_game_import(
            "bank-index",
            index=path,
            reason=reasons,
            cache_state="stale" if reasons else "current",
        )
        return bool(reasons)

    def narrator_references(self, character: str) -> tuple[NarratorReference, ...]:
        _require_extractor()
        from r1999extractor.narrator_references import NarratorReferenceSession

        root = self.output_root / "reverse1999"
        self._narrator_session = NarratorReferenceSession(
            root / "narrator-index.jsonl",
            root / "english-bank-index.json",
            character,
            root / "voice-candidates",
        )
        self._record(
            "narrator-references",
            references=len(self._narrator_session.references),
            outcome="complete",
        )
        return self._narrator_session.references

    def open_game_voice_references(
        self,
        character: str,
        cancel_event: Cancellation | None = None,
        *,
        speech_backend: str = "",
        progress: ProgressCallback | None = None,
    ) -> Path | GameVoiceReferenceSession:
        """Use a prepared catalog or list installed references without decoding."""
        command = self.command()
        game_root = self.output_root / "reverse1999"
        if (
            command is None
            or not self._uses_bundled_command(command)
            or not (game_root / "narrator-index.jsonl").is_file()
        ):
            return self.prepare_voice_roles(
                (character,),
                cancel_event,
                speech_backend=speech_backend,
                progress=progress,
            )

        from vntts.games.reverse1999.voice_inventory import GameVoiceReferenceSession

        policy = reference_admission_policy(speech_backend)
        self._raise_if_cancelled(cancel_event, message="Voice selection was cancelled")
        with suppress(AdvisoryLockBusyError):
            with voice_candidate_cache_guard(
                game_root / "voice-candidates", blocking=False
            ) as cache:
                prepared = self._find_prepared_role_voice_catalog(
                    cache.root, (character,), game_root / "story-index.jsonl", policy
                )
                if prepared is not None:
                    cache.claim(prepared)
                    return prepared
        try:
            with self._stage("voice-reference-inventory"):
                session = GameVoiceReferenceSession(
                    self.output_root, character, admission_policy=policy
                )
        except (OSError, RuntimeError, ValueError) as error:
            raise GameContentImportError(str(error)) from error
        self._raise_if_cancelled(cancel_event, message="Voice selection was cancelled")
        return session

    def prepare_game_voice_reference(
        self,
        session: GameVoiceReferenceSession,
        source_id: str,
        cancel_event: Cancellation | None = None,
        *,
        for_cloning: bool,
        progress: ProgressCallback | None = None,
    ) -> Path:
        """Resolve one selected recording using the cancellable decoder runner."""
        self._raise_if_cancelled(
            cancel_event, message="Voice preparation was cancelled"
        )
        with self._stage("voice-reference-selected"):
            return session.prepare(
                source_id,
                decoder=partial(
                    ensure_game_decoder,
                    cancellation=cancel_event,
                    progress=progress,
                    allow_homebrew=self.allow_decoder_homebrew,
                ),
                runner=partial(self._decode_narrator, cancel_event=cancel_event),
                for_cloning=for_cloning,
            )

    def prepare_voice_roles(
        self,
        roles: Sequence[str],
        cancel_event: Cancellation | None = None,
        *,
        speech_backend: str = "",
        progress: ProgressCallback | None = None,
        narrator: bool = False,
        narrator_line_id: str | None = None,
        target_story_index: PathInput | None = None,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
    ) -> Path:
        """Reuse the extractor's checksum-bound, per-role reference cache."""
        if not roles:
            raise GameContentImportError("Choose a game character first")
        command = None if narrator else self.command()
        if not narrator and command is None:
            raise GameContentImportError(self.availability().message)
        if narrator:
            _require_extractor()
            with self._stage("decoder-preparation"):
                decoder = ensure_game_decoder(
                    cancellation=cancel_event,
                    progress=progress,
                    allow_homebrew=self.allow_decoder_homebrew,
                )
            return self._prepare_narrator_voice(
                roles, decoder, cancel_event, narrator_line_id
            )
        assert command is not None
        return self._prepare_role_voice_candidates(
            roles,
            command,
            cancel_event,
            progress,
            narrator_line_id,
            target_story_index,
            scan_progress,
            reference_admission_policy(speech_backend),
        )

    def _prepare_narrator_voice(
        self,
        roles: Sequence[str],
        decoder: Path,
        cancel_event: Cancellation | None,
        narrator_line_id: str | None,
    ) -> Path:
        if len(roles) != 1:
            raise GameContentImportError("Choose one narrator character at a time")
        if self._narrator_session is None or self._narrator_session.role != roles[0]:
            self.narrator_references(roles[0])
        if cancel_event is not None and cancel_event.is_set():
            raise GameContentImportCancelled("Narrator preparation cancelled")
        session = self._narrator_session
        if session is None:
            raise GameContentImportError("Narrator references could not be prepared")
        return session.prepare(
            line_id=narrator_line_id,
            decoder=decoder,
            runner=partial(self._decode_narrator, cancel_event=cancel_event),
        )

    def _prepare_role_voice_candidates(
        self,
        roles: Sequence[str],
        command: Sequence[str],
        cancel_event: Cancellation | None,
        progress: ProgressCallback | None,
        narrator_line_id: str | None,
        target_story_index: PathInput | None,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
        admission_policy: str = "transcript-bound",
    ) -> Path:
        arguments = [
            *command,
            "--data-directory",
            str(self.output_root),
            "--prepare-voice-candidates-only",
            "--reference-admission-policy",
            admission_policy,
        ]
        if target_story_index is not None:
            arguments.extend(("--target-story-index", str(target_story_index)))
        if narrator_line_id is not None:
            arguments.extend(("--narrator-line-id", narrator_line_id))
        for role in roles:
            arguments.extend(("--voice-candidate-role", role))
        root = (self.output_root / "reverse1999" / "voice-candidates").absolute()
        self._record("voice-candidates-cache-wait", outcome="started")
        cache_wait_started = time.monotonic()
        with voice_candidate_cache_guard(root) as cache:
            with self._stage(
                "voice-candidates-cache-validation",
                log_start=False,
                cache_state={"wait_ms": (time.monotonic() - cache_wait_started) * 1000},
            ):
                self._raise_if_cancelled(
                    cancel_event, message="Voice preparation was cancelled"
                )
                target = (
                    Path(target_story_index).expanduser()
                    if target_story_index is not None
                    else root.parent / "story-index.jsonl"
                )
                revisions = _candidate_index_revisions(root.parent, target)
                request = (
                    (cache.root, tuple(arguments), revisions)
                    if revisions is not None
                    else None
                )
                cached = (
                    _prepared_candidates.get(request) if request is not None else None
                )
                if cached is not None:
                    manifest, revision = cached
                    try:
                        if source_signature(manifest) == revision:
                            cache.claim(manifest)
                            return manifest
                    except OSError, ValueError, StoryIndexError:
                        pass
                if (
                    request is not None
                    and os.name == "posix"
                    and self._uses_bundled_command(command)
                ):
                    disk_manifest = self._find_prepared_role_voice_catalog(
                        cache.root, roles, target, admission_policy
                    )
                    self._raise_if_cancelled(
                        cancel_event, message="Voice preparation was cancelled"
                    )
                    if (
                        disk_manifest is not None
                        and _candidate_index_revisions(root.parent, target) == revisions
                    ):
                        try:
                            revision = source_signature(disk_manifest)
                            cache.claim(disk_manifest)
                        except OSError, ValueError, StoryIndexError:
                            pass
                        else:
                            _prepared_candidates.put(request, (disk_manifest, revision))
                            return disk_manifest
            with self._stage("decoder-preparation"):
                decoder = ensure_game_decoder(
                    cancellation=cancel_event,
                    progress=progress,
                    allow_homebrew=self.allow_decoder_homebrew,
                )
            environment = dict(os.environ)
            environment["PATH"] = os.pathsep.join(
                (str(decoder.parent), environment.get("PATH", ""))
            )
            if progress is not None:
                progress("Extracting game voice references. Please wait...")
            stdout, _stderr = self._run_source_audio_publisher(
                arguments, cancel_event, scan_progress, environment=environment
            )
            try:
                result = json.loads(last_output_line(stdout) or "")
                selected = Path(result["voice_manifest"]).expanduser().absolute()
                relative = selected.relative_to(root)
            except (KeyError, TypeError, ValueError) as error:
                raise GameContentImportError(
                    "Reverse: 1999 voice preparation returned an invalid result"
                ) from error
            try:
                manifest = contained_regular_file(
                    cache.root,
                    relative.as_posix(),
                    "voice candidate manifest",
                    error_type=GameContentImportError,
                )
                cache.claim(manifest)
                if request is not None and revisions == _candidate_index_revisions(
                    root.parent, target
                ):
                    _prepared_candidates.put(
                        request, (manifest, source_signature(manifest))
                    )
                return manifest
            except (GameContentImportError, OSError, ValueError) as error:
                raise GameContentImportError(
                    "Reverse: 1999 voice preparation produced no usable manifest"
                ) from error

    def _find_prepared_role_voice_catalog(
        self, root: Path, roles: Sequence[str], target: Path, admission_policy: str
    ) -> Path | None:
        from r1999extractor.player_voice_cache import (
            PlayerVoiceCacheError,
            player_voice_cache,
        )

        try:
            cache = player_voice_cache(
                roles=roles,
                data_directory=self.output_root,
                target_story_index=target,
                reference_admission_policy=admission_policy,
            )
            manifest = cache.existing_manifest(
                load_cached_manifest=load_voice_manifest,
            )
            if manifest is not None:
                return contained_regular_file(
                    root,
                    manifest.relative_to(root).as_posix(),
                    "voice candidate manifest",
                    error_type=GameContentImportError,
                )
        except PlayerVoiceCacheError, GameContentImportError, OSError, ValueError:
            pass
        return None

    def _decode_narrator(
        self,
        arguments: Sequence[str],
        *,
        capture_output: bool,
        text: bool,
        cancel_event: Cancellation | None,
    ) -> subprocess.CompletedProcess[str]:
        stdout, stderr = self._run(arguments, cancel_event)
        return subprocess.CompletedProcess(arguments, 0, stdout, stderr)

    def _run(
        self,
        arguments: Sequence[str],
        cancel_event: Cancellation | None,
        *,
        environment: dict[str, str] | None = None,
        scan_progress: Callable[[SourceAudioProgress], None] | None = None,
        source_audio: bool = False,
        progress_stages: tuple[str, ...] = SOURCE_AUDIO_STAGES,
    ) -> tuple[str, str]:
        self._raise_if_cancelled(cancel_event, message="Game import was cancelled")
        started = time.monotonic()
        self._record("process-start", executable=arguments[0])
        stop_process: Callable[[], object]
        try:
            if source_audio:
                owner = SourceAudioProcess(
                    arguments,
                    popen_factory=self.popen_factory,
                    environment=environment,
                )
                process = owner.process
                stop_process = owner.close
            else:
                process = self.popen_factory(
                    tuple(arguments),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=environment,
                )
                stop_process = partial(finish_captured_process, process)
        except OSError as error:
            self._record(
                "process-start",
                outcome="failed",
                exception_type=type(error).__name__,
                reason=str(error),
            )
            raise GameContentImportError(
                f"Unable to start the Reverse: 1999 importer: {error}"
            ) from error
        stdout, stderr = self._communicate(
            process, cancel_event, scan_progress, started, stop_process, progress_stages
        )
        self._record(
            "process-exit",
            exit_code=process.returncode,
            elapsed_ms=round((time.monotonic() - started) * 1000),
            outcome="failed" if process.returncode else "complete",
        )
        if stdout:
            self._record(
                "process-stdout",
                stdout_tail=stdout[-6000:],
                reason="tail truncated" if len(stdout) > 6000 else None,
            )
        if stderr:
            self._record(
                "process-stderr",
                stderr_tail=stderr[-12000:],
                reason="tail truncated" if len(stderr) > 12000 else None,
            )
        if process.returncode:
            detail = last_output_line(stderr) or last_output_line(stdout)
            raise GameContentImportError(
                "Reverse: 1999 content could not be imported"
                + (f": {detail}" if detail else ".")
            )
        return stdout, stderr

    def _communicate(
        self,
        process: subprocess.Popen[str],
        cancel_event: Cancellation | None,
        scan_progress: Callable[[SourceAudioProgress], None] | None,
        started: float,
        stop_process: Callable[[], object],
        progress_stages: tuple[str, ...],
    ) -> tuple[str, str]:
        cancelled = False
        reader: SourceAudioProgressReader | None = None
        report_progress = self._source_audio_progress_reporter(
            scan_progress, started, progress_stages
        )

        try:
            with (
                cleanup_on_exit(
                    lambda: reader.finish() if reader is not None else None,
                    description="Source-audio progress reader cleanup",
                ),
                cleanup_on_exit(
                    stop_process,
                    description="Game importer process cleanup",
                ),
            ):
                if scan_progress is not None:
                    if process.stdout is None:
                        raise GameContentImportError("Importer stdout pipe is missing")
                    reader = SourceAudioProgressReader(process.stdout)
                    process.stdout = None
                    reader.start()
                while True:
                    if (
                        cancel_event is not None
                        and cancel_event.is_set()
                        and process.poll() is None
                    ):
                        cancelled = True
                        raise GameContentImportCancelled("Game import was cancelled")
                    try:
                        stdout, stderr = process.communicate(timeout=0.1)
                        break
                    except subprocess.TimeoutExpired:
                        if reader is not None:
                            reader.report(report_progress)
        finally:
            if cancelled:
                self._record(
                    "process-exit",
                    outcome="cancelled",
                    cancelled=True,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                )
        if reader is not None:
            reader.report(report_progress)
            stdout = reader.output()
        return stdout, stderr

    def _source_audio_progress_reporter(
        self,
        scan_progress: Callable[[SourceAudioProgress], None] | None,
        started: float,
        stages: tuple[str, ...] = SOURCE_AUDIO_STAGES,
    ) -> Callable[[SourceAudioProgress], None]:
        previous_progress: SourceAudioProgress | None = None

        def report_progress(current: SourceAudioProgress) -> None:
            nonlocal previous_progress
            if scan_progress is None or current.stage not in stages:
                return
            if current == previous_progress:
                return
            gaining_total = (
                stages == STORY_IMPORT_STAGES
                and previous_progress is not None
                and previous_progress.total == 0
                and current.processed == 0
                and current.total > 0
            )
            if previous_progress is not None and (
                current.stage == previous_progress.stage
                and (
                    (current.total != previous_progress.total and not gaining_total)
                    or current.processed < previous_progress.processed
                    or previous_progress.state == "publishing"
                    and current.state != "publishing"
                )
                or current.stage != previous_progress.stage
                and (
                    stages.index(current.stage) <= stages.index(previous_progress.stage)
                    if stages == STORY_IMPORT_STAGES
                    else (previous_progress.stage, current.stage)
                    != ("references", "portraits")
                )
            ):
                return
            if (
                previous_progress is None
                or current.stage != previous_progress.stage
                or current.state == "publishing"
                and previous_progress.state != "publishing"
            ):
                self._record(
                    "story-import-progress"
                    if stages == STORY_IMPORT_STAGES
                    else "source-audio-progress",
                    command_kind=current.stage,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                    cache_state={
                        "processed": current.processed,
                        "total": current.total,
                        "state": current.state,
                    },
                )
            previous_progress = current
            scan_progress(current)

        return report_progress


def _read_story_metadata(story_index: Path) -> dict[str, object]:
    with open_regular_text(story_index, encoding="utf-8") as stream:
        metadata = decode_json(stream.readline())
    if not isinstance(metadata, dict):
        raise ValueError("Imported story metadata must be a JSON object")
    return metadata


def _covering_voice_catalog(
    job: PregenerationJob,
    original: PregenerationJob,
    manifest: Path,
    revisions: _CandidateRevisions,
    roles: Sequence[str],
    requested: set[str],
    backend: str,
    cancel_event: Cancellation | None,
) -> CoveringVoiceCatalog | None:
    from r1999extractor import index_checksums
    from r1999extractor.player_voice_cache import CANDIDATE_ADMISSION_POLICY_VERSION
    from r1999extractor.story_voice_candidates import REPORT_SCHEMA, REPORT_VERSION

    from vntts.pregeneration.jobs.voices import validated_player_voice_catalog

    catalog, variants = validated_player_voice_catalog(
        manifest, speech_backend=backend, verify_audio=False
    )
    player = catalog.player_candidates
    if (
        not isinstance(player, dict)
        or player["story_index_sha256"] != original.story_index_sha256
        or player["candidate_report"] != "report.json"
        or len(variants) != len(player["variants"])
    ):
        return None
    payload = read_regular_bytes(manifest.with_name("report.json"))
    if hashlib.sha256(payload).hexdigest() != player["candidate_report_sha256"]:
        return None
    report = decode_json(payload)
    indexes = manifest.parents[2]
    _, narrator, bank = revisions
    if (
        not isinstance(report, dict)
        or report.get("schema") != REPORT_SCHEMA
        or report.get("schema_version") != REPORT_VERSION
        or report.get("admission_policy_version") != CANDIDATE_ADMISSION_POLICY_VERSION
        or report.get("story_index_sha256")
        != index_checksums.verified_index_sha256(
            indexes / "narrator-index.jsonl", narrator
        )
        or report.get("bank_index_sha256")
        != index_checksums.verified_index_sha256(
            indexes / "english-bank-index.json", bank
        )
        or report.get("roles") != sorted(roles, key=str.casefold)
        or report.get("reference_admission_policy")
        != reference_admission_policy(backend)
        or not isinstance(report.get("candidates"), list)
        or report.get("candidate_count") != len(report["candidates"])
    ):
        return None
    # Even unpublished variants can affect speaker and transcript conflicts. Removing
    # a role must never change the evidence for any of the retained recordings.
    retained: set[tuple[str, str]] = set()
    removed: set[str] = set()
    role_names = set(roles)
    for row in report["candidates"]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("character"), str)
            or row["character"] not in role_names
            or not is_lowercase_sha256(row.get("reference_sha256"))
        ):
            return None
        if row["character"] in requested:
            retained.add((row["character"], row["reference_sha256"]))
        else:
            removed.add(row["reference_sha256"])
    if any(checksum in removed for _, checksum in retained):
        return None
    selected = tuple(row for row in variants if row["character"] in requested)
    if {row["character"] for row in selected} != requested:
        return None
    voices = []
    for row in selected:
        Reverse1999GameImporter._raise_if_cancelled(
            cancel_event, message="Voice preparation was cancelled"
        )
        voice = catalog.registry.voices[
            normalize_character_name(str(row["voice_character"]))
        ]
        if (row["character"], row["reference_sha256"]) not in retained or sha256_file(
            voice.references[0]
        ) != row["reference_sha256"]:
            return None
        voices.append(voice)
    return CoveringVoiceCatalog(
        job,
        replace(catalog, registry=CharacterVoiceRegistry(voices)),
        selected,
        Path(original.story_index).expanduser(),
        revisions,
    )


def _candidate_roles(
    job: PregenerationJob,
    reference_index: Path | None = None,
    *,
    available: set[str] | None = None,
) -> tuple[str, ...]:
    story_index = Path(job.story_index).expanduser().resolve()
    try:
        document = load_verified_story_index_document(
            story_index, job.story_index_sha256
        )
        if available is None:
            available = (
                _cached_playable_voice_roles(Path(reference_index))
                if reference_index is not None and Path(reference_index).exists()
                else _playable_voice_roles(document)
            )
    except (OSError, StoryIndexError, ValueError) as error:
        raise GameContentImportError(
            f"Unable to inspect selected character voices: {error}"
        ) from error
    selected = set(job.selected_line_ids)
    authoritative_source_lines = validated_source_audio_coverage(story_index, document)
    source_completion = document.metadata.get("source_audio_completion")
    requested: dict[str, str] = {}
    for record in document.records:
        character = synthesis_character_for_line(
            record.speaker,
            record.voice_character,
        )
        normalized = normalize_character_name(character)
        if (
            record.line_id in selected
            and not has_authoritative_source_audio(
                record, source_completion, authoritative_source_lines
            )
            and record.speakable
            and not is_narrator(character)
        ):
            requested.setdefault(normalized, character)
    return tuple(
        sorted(
            (character for key, character in requested.items() if key in available),
            key=str.casefold,
        )
    )


def _narrator_reference_fields(
    record: dict[str, object],
) -> tuple[str, list[int], str, str] | None:
    bank = record.get("source_bank")
    media_ids = record.get("source_media_ids")
    text = record.get("text")
    checksum = record.get("text_sha256")
    if (
        not isinstance(bank, str)
        or not (bank := bank.strip())
        or not isinstance(media_ids, list)
        or not media_ids
        or any(type(media_id) is not int or media_id < 0 for media_id in media_ids)
        or not isinstance(text, str)
        or not (text := text.strip())
        or not isinstance(checksum, str)
        or hashlib.sha256(text.encode("utf-8")).hexdigest() != checksum.strip()
        or not all(
            isinstance(value, str) and value.strip()
            for value in (
                record.get("source_audio_id") or record.get("source_voice_id"),
                record.get("source_event"),
            )
        )
    ):
        return None
    return bank, media_ids, text, checksum.strip()


def _playable_voice_roles(document: StoryIndexDocument) -> set[str]:
    from r1999extractor.story_voice_candidates import is_playable_main_voice_reference

    return {
        normalize_character_name(
            synthesis_character_for_line(record.speaker, record.voice_character)
        )
        for record in document.records
        if record.source_audio_status == "available"
        and (
            not record.line_id.startswith("playable-voice:")
            or is_playable_main_voice_reference(
                record.line_id, record.producer_fields.get("source_bank")
            )
        )
    }


def _cached_playable_voice_roles(index: Path) -> set[str]:
    checksum = sha256_file(index)
    cache = index.parent / "playable-voice-roles.json"
    try:
        saved = decode_json(read_regular_text(cache, encoding="utf-8"))
        if isinstance(saved, dict):
            roles = saved.get("roles")
            if (
                type(saved.get("version")) is int
                and saved.get("version") == 2
                and saved.get("index_sha256") == checksum
                and isinstance(roles, list)
                and all(
                    isinstance(role, str) and normalize_character_name(role) == role
                    for role in roles
                )
                and len(roles) == len(set(roles))
            ):
                return set(roles)
    except OSError, ValueError, TypeError:
        pass
    payload = read_regular_bytes(index)
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise GameContentImportError("Voice reference index changed while being read")
    available = _playable_voice_roles(load_story_index_snapshot(index, payload))
    if sha256_file(index) != checksum:
        raise GameContentImportError("Voice reference index changed while being read")
    with suppress(OSError):
        atomic_write_json(
            cache,
            {"version": 2, "index_sha256": checksum, "roles": sorted(available)},
        )
    return available


def resolve_reverse1999_installation(path: PathInput) -> InstallationRoots:
    """Resolve one installation, including its split Windows resource folders."""
    from vntts.support import record_game_import

    started = time.perf_counter()
    root = Path(path).expanduser().resolve()
    record_game_import("folder-selection", path=root, exists=root.is_dir())
    if not root.is_dir():
        raise GameContentImportError(f"The selected game folder does not exist: {root}")
    search_roots = [root]
    if root.parent.name.casefold() == "streamingassets":
        sibling_name = {"persistentroot": "Windows", "windows": "PersistentRoot"}.get(
            root.name.casefold()
        )
        if sibling_name:
            sibling = (root.parent / sibling_name).resolve()
            if sibling.is_dir() and sibling.parent == root.parent:
                search_roots.append(sibling)
    record_game_import("folder-search", roots=search_roots)
    resource_root, config_directory, audio_directory = _find_installation_parts(
        root, search_roots, record_game_import
    )
    missing = []
    if resource_root is None:
        missing.append("story bundles")
    if config_directory is None:
        missing.append("game configuration")
    if audio_directory is None:
        missing.append("English voice banks")
    record_game_import(
        "folder-result",
        resource_root=resource_root,
        config_directory=config_directory,
        audio_directory=audio_directory,
        missing=missing,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
    )
    if missing:
        raise GameContentImportError(
            "The selected folder is not a complete Reverse: 1999 installation; "
            f"missing {', '.join(missing)}."
        )
    assert resource_root is not None
    assert config_directory is not None
    assert audio_directory is not None
    return resource_root, config_directory, audio_directory


def _missing_config_files(directory: Path) -> list[str]:
    return [
        name
        for name in ("datacfg_1.dat", "language/json_language_en.json.dat")
        if not (directory / name).is_file()
    ]


def _find_installation_parts(
    root: Path,
    search_roots: Sequence[Path],
    record: GameImportRecorder,
) -> InstallationParts:
    resource_root = root if (root / "bundles").is_dir() else None
    config_directory = None
    audio_directory = root if any(root.glob("*.bnk")) else None
    checked_configs = set()

    for search_root in search_roots:
        for directory, names, files in os.walk(search_root):
            current = Path(directory)
            if resource_root is None and "bundles" in names:
                resource_root = current.resolve()
            if current.name == "configs":
                checked_configs.add(current)
                missing = _missing_config_files(current)
                record("config-candidate", path=current, missing=missing)
                if not missing:
                    config_directory = current.resolve()
            if (
                audio_directory is None
                and current.name.casefold() == "en"
                and any(name.casefold().endswith(".bnk") for name in files)
            ):
                audio_directory = current.resolve()
            # Asset bundles are huge and cannot contain another installation part.
            names[:] = [name for name in names if name != "bundles"]
            if resource_root and config_directory and audio_directory:
                return resource_root, config_directory, audio_directory

    direct_config = root / "configs"
    if config_directory is None and direct_config not in checked_configs:
        missing = _missing_config_files(direct_config)
        record("config-candidate", path=direct_config, missing=missing)
    return resource_root, config_directory, audio_directory


__all__ = [
    "CoveringVoiceCatalog",
    "GameContentImportCancelled",
    "GameContentImportError",
    "ImporterAvailability",
    "Reverse1999GameImporter",
    "resolve_reverse1999_installation",
]

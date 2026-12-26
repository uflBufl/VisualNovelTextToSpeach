"""Paired headless Stories trials. Only the numeric report leaves this process."""

import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from vntts_artifacts.voice_generation_queue import write_voice_generation_queue

from scripts.stories_report import (
    CACHED,
    FRESH,
    LABEL,
    PAIRS,
    PHASES,
    PROBE,
    RESUME,
    Metrics,
    check_trial,
    read_comparison,
    summarize,
)
from scripts.stories_sample import prepare_sample
from vntts.authoring.bulk_generation import GenerationProgressEvent
from vntts.authoring.generation_state import (
    completed_generation_attempts,
    generation_state_items,
)
from vntts.document_identity import sha256_file
from vntts.generation_database import measure_generation_run, state_path, write_state
from vntts.generation_profile import (
    FISH_SCALAR_PREFETCH,
    PROFILE_DIRECTORY,
    read_metrics,
)
from vntts.path_safety import copy_regular_file
from vntts.pregeneration.jobs.generation import OfflineGenerationWorker, _load_whisper
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.recovery import OfflineRecoveryWorker
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.tts_benchmark import create_backend


@dataclass
class _Take:
    settings: tuple[object, ...]
    wav: str
    transcript: str | None
    attempts: tuple[object, ...]


class _TimedWorker(OfflineGenerationWorker):
    def __init__(self, pending: set[str]) -> None:
        super().__init__(
            backend_factory=create_backend,
            retain_isolated_backend=True,
            single_line_fish=True,
            load_whisper=self._verifier,
        )
        self.pending = pending
        self.checks: dict[str, deque[str]] = defaultdict(deque)
        self.publications_ns: list[int] = []

    def _verifier(self) -> Callable[[bytes], str]:
        whisper = _load_whisper()

        def verify(wav: bytes) -> str:
            text = whisper(wav)
            self.checks[hashlib.sha256(wav).hexdigest()].append(text)
            return text

        return verify

    def _record_progress(
        self, event: GenerationProgressEvent, generation_input: PregenerationInput
    ) -> None:
        super()._record_progress(event, generation_input)
        for item in event.items:
            if item.status == "approved" and item.queue_id in self.pending:
                self.pending.remove(item.queue_id)
                self.publications_ns.append(perf_counter_ns())


def _copy_input(
    original: PregenerationInput, root: Path, pilot: bool
) -> PregenerationInput:
    directory = root / original.directory.name
    shutil.copytree(original.directory, directory, copy_function=copy_regular_file)
    queue = directory / original.queue.name
    sample = original.checked_queue()
    items = sample.items[:2] if pilot else sample.items[2:]
    write_voice_generation_queue(
        queue, sample.metadata, [item.document for item in items]
    )
    return replace(
        original,
        directory=directory,
        queue=queue,
        queue_items=len(items),
        ready_items=len(items),
        queue_sha256=sha256_file(queue),
        voice_manifest=directory / original.voice_manifest.name,
        story_index=directory / original.story_index.name,
    )


def _prepare_resume(
    source: PregenerationInput, previous: PregenerationInput
) -> dict[str, dict[str, object]]:
    # Start every resume from precisely the same approved rows. Build a fresh
    # SQLite database and copy only their WAVs, never the source audio store.
    if source.queue_sha256 != previous.queue_sha256:
        raise ValueError("Resume queue changed")
    state = previous.load_state(
        state_path(previous.output_directory), validate_files=True
    )
    records = generation_state_items(state)
    saved = {
        item.queue_id: records[item.queue_id]
        for item in source.checked_queue().items[1::2]
    }
    source.output_directory.mkdir()
    for row in saved.values():
        relative = str(row["path"])
        target = source.output_directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_regular_file(previous.output_directory / relative, target)
    write_state(state_path(source.output_directory), dict(state, items=saved))
    return saved


def _trial(
    source: PregenerationInput,
    plan: VoicePlan,
    case: int,
    mode: int,
    saved: dict[str, dict[str, object]],
) -> tuple[Metrics, dict[str, _Take]]:
    directory = source.directory.parent / "metrics"
    directory.mkdir()
    os.environ[PROFILE_DIRECTORY] = str(directory)
    os.environ[FISH_SCALAR_PREFETCH] = str(mode)
    rows = source.checked_queue().items
    pending = {item.queue_id for item in rows} - saved.keys()
    worker = _TimedWorker(set(pending))
    scheduler = OfflineRecoveryWorker(worker)
    plan = replace(plan, voice_manifest=str(source.voice_manifest))
    # Keep profiler setup and export outside the comparison. The scheduler
    # and every publication must share the same start, even after preemption.
    with measure_generation_run():
        started = perf_counter_ns()
        result = scheduler.generate_and_recover(source, plan)
        total_us = (perf_counter_ns() - started) // 1000
    times = [(stamp - started) // 1000 for stamp in worker.publications_ns]
    state = source.load_state(result.generation.state, validate_files=True)
    records = generation_state_items(state)
    if (
        worker.pending
        or state.get("active") is not None
        or set(records) != pending | saved.keys()
        or result.generation.generated != len(rows)
        or any(records[key] != value for key, value in saved.items())
    ):
        raise RuntimeError(
            "Missing or altered Stories recordings. Check generation and recovery."
        )
    takes = {}
    audio_us = retries = verified = 0
    for key in pending:
        row = records[key]
        digest = str(row["file_sha256"])
        checks = worker.checks.get(digest)
        transcript = checks.popleft() if checks else None
        if row.get("status") != "approved" or row.get("review_status") != "approved":
            raise RuntimeError("The generated recording was not approved.")
        if transcript and transcript.strip():
            verified += 1
        quality = row["quality"]
        if not isinstance(quality, dict):
            raise ValueError("Missing WAV quality")
        audio_us += round(quality["sample_count"] * 1_000_000 / quality["sample_rate"])
        retries += completed_generation_attempts(row) - 1
        takes[key] = _Take(
            tuple(
                row.get(k)
                for k in (
                    "text_sha256",
                    "voice_character",
                    "provider",
                    "model",
                    "generation_profile",
                    "prompt_sha256",
                    "synthesis_text_sha256",
                    "synthesis_provenance_sha256",
                )
            ),
            digest,
            transcript,
            tuple(
                row.get(k)
                for k in (
                    "seed",
                    "seed_applied",
                    "attempts",
                    "attempts_by_provider",
                    "failure_repair",
                )
            ),
        )
    (path,) = directory.glob("*.json")
    raw = read_metrics(path)
    metrics = {
        k: v
        for k, v in raw.items()
        if k.rsplit("_", 1)[0] in PHASES
        or k in ("selected_items", "selected_batches", "failed_runs")
    }
    metrics.update(
        case=case,
        overlap=mode,
        lines=len(pending),
        preserved=len(saved),
        total_us=total_us,
        first_us=times[0],
        last_us=times[-1],
        max_gap_us=max(b - a for a, b in pairwise(times)),
        audio_us=audio_us,
        retries=retries,
        recovery_actions=result.attempted_actions,
        verified=verified,
        settings_diffs=0,
    )
    return metrics, takes


def _compare(
    metrics: Metrics,
    takes: dict[str, _Take],
    baseline: dict[str, _Take] | None,
    prefix: str = "",
) -> None:
    if baseline is not None and takes.keys() != baseline.keys():
        raise ValueError("The set of measured lines changed")
    pairs = (
        [(value, baseline[key]) for key, value in takes.items()]
        if baseline is not None
        else []
    )
    metrics["settings_diffs"] += sum(a.settings != b.settings for a, b in pairs)
    metrics[prefix + "wav_diffs"] = sum(a.wav != b.wav for a, b in pairs)
    metrics[prefix + "transcript_diffs"] = sum(
        a.transcript != b.transcript for a, b in pairs
    )
    metrics[prefix + "attempt_diffs"] = sum(a.attempts != b.attempts for a, b in pairs)


def compare(root: Path, output: Path, partial: Path) -> None:
    template, plan = prepare_sample(root)
    template.verify_files()
    size = template.queue_items - 2
    print(
        f"Using {size} English lines and a separate two-line pilot. Keep game load stable.",
        flush=True,
    )
    previous: dict[tuple[int, int], dict[str, _Take]] = {}
    cold: PregenerationInput | None = None
    store: Path | None = None
    trials: list[Metrics] = []
    for case, first in PAIRS:
        partner = None
        for mode in (first, 1 - first):
            number = len(trials) + 1
            name = "overlap" if mode else "sequential"
            print(f"[{number}/{len(PAIRS) * 2}] {LABEL[case]} {name}", flush=True)
            work = root / f"run-{number}"
            work.mkdir()
            source = _copy_input(template, work, case in (PROBE, CACHED))
            saved = {}
            if case == CACHED:
                assert store is not None
                shutil.copytree(
                    store, work / "audio-store", copy_function=copy_regular_file
                )
            elif case == RESUME:
                assert cold is not None
                saved = _prepare_resume(source, cold)
            metrics, takes = _trial(source, plan, case, mode, saved)
            _compare(metrics, takes, partner)
            repeat = previous.get((case, mode))
            metrics["has_repeat"] = int(repeat is not None)
            _compare(metrics, takes, repeat, "repeat_")
            check_trial(metrics, case, mode, size)
            if case == PROBE and store is None:
                store = work / "audio-store"
            if case == FRESH and cold is None:
                cold = source
            previous.setdefault((case, mode), takes)
            trials.append(metrics)
            partner = takes
            print(
                f"  {metrics['total_us'] / 1e6:.2f}s, {metrics['verified']} checked, {metrics['fish-prefetch-hit_count']} background, {metrics['saved-wav-reuse_count']} cached",
                flush=True,
            )
        # A partial report is for local diagnosis only. Keep the last complete
        # experiment intact, including when a later session or Git fails.
        pending = output.with_suffix(".pending.json")
        pending.write_text(
            json.dumps({"comparison_version": 1, "trials": trials}), encoding="ascii"
        )
        pending.replace(partial)
    summary = summarize(read_comparison(partial))
    partial.replace(output)
    print(summary)


def main() -> None:
    from vntts.speech.asr_model import ManagedAsrModelError, resolve_managed_asr_model

    try:
        resolve_managed_asr_model()
    except ManagedAsrModelError as error:
        raise SystemExit(
            "Install the local English Whisper model before comparing. Run "
            "uv run --no-sync python -m vntts.authoring.cli asr-model-install"
        ) from error
    output = Path(sys.argv[1]).resolve()
    with TemporaryDirectory(prefix="stories-") as work:
        compare(Path(work).resolve(), output, Path(sys.argv[2]).resolve())


if __name__ == "__main__":
    main()

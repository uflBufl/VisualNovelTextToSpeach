"""Opt-in Stories metrics. Phase totals are inclusive and use microseconds."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

PROFILE_DIRECTORY = "VNTTS_STORIES_PROFILE_DIR"
_PHASES = (
    "total",
    "database-read",
    "database-write",
    "database-initialize",
    "sqlite-check-path",
    "sqlite-open-read",
    "sqlite-open-write",
    "sqlite-begin",
    "sqlite-verify",
    "sqlite-commit",
    "sqlite-close",
    "render-wait",
    "saved-wav-reuse",
    "wav-store",
    "wav-quality",
    "speech-content",
)
_FIELDS = {"selected_batches", "selected_items", "failed_runs"} | {
    f"{name}_{suffix}" for name in _PHASES for suffix in ("count", "us")
}


def write_sample(
    directory: Path,
    batches: int,
    items: int,
    phases: dict[str, tuple[int, float]],
    *,
    failed: bool,
) -> None:
    """Emit one bounded record per outer run, including worker processes."""
    sample = {
        "selected_batches": batches,
        "selected_items": items,
        "failed_runs": int(failed),
    }
    for name in _PHASES:
        count, seconds = phases.get(name, (0, 0.0))
        sample[f"{name}_count"] = count
        sample[f"{name}_us"] = round(seconds * 1_000_000)
    try:
        with NamedTemporaryFile(
            mode="w", encoding="ascii", dir=directory, suffix=".json", delete=False
        ) as stream:
            json.dump(sample, stream)
    except OSError:
        # A diagnostic write must never fail a generation or hide its error.
        pass


def read_metrics(path: Path) -> dict[str, int]:
    """Admit only known counters and durations at the Git export boundary."""
    data = json.loads(path.read_bytes())
    if (
        not isinstance(data, dict)
        or data.keys() != _FIELDS
        or any(type(value) is not int or value < 0 for value in data.values())
    ):
        raise ValueError("Invalid Stories measurements")
    return data

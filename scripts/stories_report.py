"""Anonymous paired Stories measurements and a conservative decision rule.

The primary outcome is the complete recovery session including model startup.
First publication and the span between first and last publication are separate
guardrails. Inclusive background synthesis time must never be added to wall time.
"""

import json
from pathlib import Path
from statistics import median

# A pair always uses the same rows, cache and initial state. Reverse the order
# equally often per scenario. The two short probes never enter the timing vote.
PROBE, CACHED, FRESH, RESUME = range(4)
LABEL = ("pilot", "cached pilot", "fresh", "resume")
PAIRS = (
    (PROBE, 0),
    (CACHED, 1),
    (FRESH, 0),
    (RESUME, 1),
    (FRESH, 1),
    (FRESH, 1),
    (RESUME, 0),
    (FRESH, 0),
)
PHASES = (
    "total",
    "render-wait",
    "fish-prefetch-render",
    "fish-prefetch-hit",
    "fish-prefetch-wait",
    "speech-content",
    "wav-store",
    "saved-wav-reuse",
    "database-read",
    "database-write",
    "sqlite-open-read",
    "sqlite-open-write",
    "fish-scalar-overlap",
    "fish-scalar-sequential",
)
DIFFERENCES = ("wav_diffs", "transcript_diffs", "attempt_diffs")
WORK = (
    "selected_items",
    "selected_batches",
    "retries",
    "recovery_actions",
    "speech-content_count",
    "render-wait_count",
    "audio_us",
)
_FIELDS = {f"{name}_{suffix}" for name in PHASES for suffix in ("count", "us")} | {
    "case",
    "overlap",
    "lines",
    "preserved",
    "first_us",
    "last_us",
    "max_gap_us",
    "audio_us",
    "verified",
    "retries",
    "recovery_actions",
    "selected_batches",
    "selected_items",
    "failed_runs",
    "settings_diffs",
    *DIFFERENCES,
    *("repeat_" + name for name in DIFFERENCES),
    "has_repeat",
}
type Metrics = dict[str, int]


def check_trial(row: Metrics, case: int, mode: int, size: int) -> None:
    saved = size // 2 if case == RESUME else 0
    count = 2 if case in (PROBE, CACHED) else size - saved
    cached = count if case == CACHED else 0
    if (
        row["case"] != case
        or row["overlap"] != mode
        or row["fish-scalar-overlap_count"] != mode
        or row["fish-scalar-sequential_count"] != 1 - mode
    ):
        raise ValueError(f"Unexpected Fish mode for {LABEL[case]}.")
    if (
        row["total_count"] != 1
        or row["failed_runs"]
        or not 0 < row["first_us"] < row["last_us"] <= row["total_us"]
        or not row["max_gap_us"]
        or not row["audio_us"]
        or row["lines"] != count
        or row["preserved"] != saved
        or row["wav-store_count"] != count
        or row["selected_items"] < count
        or row["selected_batches"] < count
        or row["verified"] > count
        or row["speech-content_count"] < count
        or row["settings_diffs"] > count * 2
    ):
        raise ValueError(
            f"Unusable {LABEL[case]} measurements. Expected {count} verified publications on the same inputs."
        )
    if case == PROBE and row["verified"] != count:
        raise RuntimeError(
            "Whisper did not verify both pilot WAVs. Check the installed English model."
        )
    # A rejected seed can be rendered before reusing the accepted seed's WAV.
    # Only successful takes populate the shared store.
    reused = row["saved-wav-reuse_count"]
    rendered = row["render-wait_count"]
    if (
        reused != cached
        or rendered < count - cached
        or (cached and rendered > row["retries"])
    ):
        raise ValueError(
            f"Unexpected WAV cache in {LABEL[case]}. Expected {cached} hits, observed {reused} with {rendered} renders."
        )
    launches = row["fish-prefetch-render_count"]
    hits = row["fish-prefetch-hit_count"]
    if (
        launches != row["fish-prefetch-wait_count"]
        or hits > launches
        or (not mode and launches)
        or (cached and launches > row["retries"])
        or (mode and case == PROBE and not hits)
    ):
        raise ValueError(
            f"Unexpected background work in {LABEL[case]}. Used {hits} results from {launches} requests."
        )


def read_comparison(path: Path) -> list[Metrics]:
    """Accept only a complete ordered experiment with fixed numeric fields."""
    data = json.loads(path.read_bytes())
    if (
        not isinstance(data, dict)
        or set(data) != {"comparison_version", "trials"}
        or type(data["comparison_version"]) is not int
        or data["comparison_version"] != 1
    ):
        raise ValueError("Invalid Stories comparison version")
    trials = data["trials"]
    if (
        not isinstance(trials, list)
        or len(trials) != len(PAIRS) * 2
        or any(
            not isinstance(row, dict)
            or row.keys() != _FIELDS
            or any(type(n) is not int or not 0 <= n < 2**63 for n in row.values())
            for row in trials
        )
    ):
        raise ValueError("Invalid Stories comparison fields")
    size = trials[2 * PAIRS.index((FRESH, 0))]["lines"]
    if not 8 <= size <= 12:
        raise ValueError("Invalid Stories sample size")
    seen = set()
    for i, (case, first) in enumerate(PAIRS):
        for j in (0, 1):
            row = trials[2 * i + j]
            mode = first ^ j
            check_trial(row, case, mode, size)
            if row["has_repeat"] != int((case, mode) in seen) or any(
                row[key] > row["lines"] * j
                or row["repeat_" + key] > row["lines"] * row["has_repeat"]
                for key in DIFFERENCES
            ):
                raise ValueError("Invalid paired checks")
            seen.add((case, mode))
    return trials


def _steady(row: Metrics) -> int:
    return row["last_us"] - row["first_us"]


def summarize(trials: list[Metrics]) -> str:
    """Compare matched wall times. Do not turn a noisy lead into a default."""
    messages = []
    reasons = []
    if any(row["verified"] != row["lines"] for row in trials):
        reasons.append("incomplete Whisper checks")
    if any(row["settings_diffs"] for row in trials):
        reasons.append("different synthesis settings")
    if any(
        row["overlap"] and row["case"] != CACHED and not row["fish-prefetch-hit_count"]
        for row in trials
    ):
        reasons.append("overlap was not exercised")
    for k in DIFFERENCES:
        if any(row[k] for row in trials):
            reasons.append(f"paired {k}")
        if any(row["repeat_" + k] for row in trials):
            reasons.append(f"within-mode {k}")
    if any(
        row["fish-prefetch-hit_count"] != row["fish-prefetch-render_count"]
        for row in trials
    ):
        reasons.append("unused background work")
    verdicts = []
    for case in (FRESH, RESUME):
        a, b = (
            [r for r in trials if r["case"] == case and r["overlap"] == mode]
            for mode in (0, 1)
        )
        pairs = list(zip(a, b, strict=True))
        if any(row[k] != a[0][k] for row in a + b for k in WORK):
            reasons.append(f"different work in {LABEL[case]}")
        left, right = (median(r["total_us"] for r in group) for group in (a, b))
        gains = [1 - y["total_us"] / x["total_us"] for x, y in pairs]
        messages.append(
            f"{LABEL[case]} ({a[0]['lines']} lines)  median sequential {left / 1e6:.2f}s, overlap {right / 1e6:.2f}s, paired time saved {median(gains):+.1%} (range {min(gains):+.1%} to {max(gains):+.1%})"
        )
        for group, name in ((a, "sequential"), (b, "overlap")):
            first = median(r["first_us"] for r in group)
            steady = median(map(_steady, group))
            messages.append(
                f"  {name}  first {first / 1e6:.2f}s, first to last {steady / 1e6:.2f}s, longest gap {max(r['max_gap_us'] for r in group) / 1e6:.2f}s"
            )
        # Require a consistent lead in both orders, beyond typical run-to-run
        # variation, including steady work. Flag a systematic first-line penalty.
        noise = max(
            median(abs(r["total_us"] - center) for r in group)
            for group, center in ((a, left), (b, right))
        )
        winner = 0
        for sign in (1, -1):
            if not (
                sign * (left - right) > noise
                and all(sign * g > 0 for g in gains)
                and all(sign * (_steady(x) - _steady(y)) > 0 for x, y in pairs)
            ):
                continue
            winner = sign
            faster = "overlap" if sign == 1 else "sequential"
            for key, label in (
                ("first_us", "delays the first recording"),
                ("max_gap_us", "increases the longest gap"),
            ):
                # The difference of the group medians can hide a delay in every pair.
                delays = [sign * (y[key] - x[key]) / 1000 for x, y in pairs]
                if min(delays) > 0:
                    winner = 0
                    messages.append(
                        f"  {LABEL[case]}  {faster} finishes sooner but "
                        f"{label} in every pair (median +{median(delays):.1f} ms, "
                        f"range +{min(delays):.1f} to +{max(delays):.1f} ms)."
                    )
        verdicts.append(winner)
    if reasons:
        messages.append("No recommendation. Check " + ", ".join(reasons) + ".")
    elif verdicts == [1, 1]:
        messages.append("Overlap consistently faster on this sample.")
    elif verdicts == [-1, -1]:
        messages.append("Sequential consistently faster on this sample.")
    else:
        messages.append(
            "No clear winner across both orders, startup and steady work. Keep the current default."
        )
    return "\n".join(messages)

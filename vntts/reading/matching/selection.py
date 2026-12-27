"""Choose one canonical occurrence or withhold it when a competitor still fits."""

from itertools import chain

from vntts.reading import dialogue_keys
from vntts.reading.dialogue import (
    ChapterDialogue,
    StoryObservationMatch,
    story_position,
)
from vntts.reading.matching.evidence import Comparison, Scores
from vntts.reading.matching.query import Observation


def select_match(scores: Scores) -> StoryObservationMatch:
    query = scores.query
    comparisons = scores.comparisons
    if scores.full:
        best = _full_winner(scores)
        if best is None:
            return StoryObservationMatch(None, "expected-ambiguous")

        # Even lines that failed coverage compete within the supported speaker scope.
        rows = scores.rows
        named = bool(
            query.speaker
            and dialogue_keys.normalized(best.line.speaker) == query.speaker
        )
        if named:
            rows = tuple(
                row
                for row in rows
                if dialogue_keys.normalized(row.speaker) == query.speaker
            )
        if best.evidence.distance and any(
            row != best.line
            and scores.compare(best.observed, row).distance < best.evidence.distance + 2
            for row in rows
        ):
            return StoryObservationMatch(None, "expected-ambiguous")
        if not _has_continuation(scores, best, rows, named):
            return StoryObservationMatch(
                best.line, _full_method(query, best), complete=True
            )
        if not query.allow_prefix:
            return StoryObservationMatch(None, "expected-incomplete")
        if named:
            speaker_rows = set(rows)
            comparisons = tuple(
                item for item in comparisons if item.line in speaker_rows
            )

    if query.allow_prefix:
        return _select_prefix(scores, comparisons)
    if any(scores.incomplete(item) for item in comparisons):
        return StoryObservationMatch(None, "expected-incomplete")
    return StoryObservationMatch(None, "expected-no-match")


def _full_winner(scores: Scores) -> Comparison | None:
    query = scores.query
    ranked = [(scores.priority(item), item) for item in scores.full]
    best = min(rank for rank, _ in ranked)
    peers = {item.line for rank, item in ranked if rank == best}
    if query.speaker:
        named = {
            row
            for row in peers
            if dialogue_keys.normalized(row.speaker) == query.speaker
        }
        if named:
            peers = named
    if len(peers) > 1 and len({dialogue_keys.exact(row.text) for row in peers}) == 1:
        # Only an identical repeated line can be disambiguated by position.
        peers = {row for row in peers if query.expected(row)}
    if len(peers) != 1:
        return None
    return next(item for rank, item in ranked if rank == best and item.line in peers)


def _has_continuation(
    scores: Scores,
    best: Comparison,
    rows: tuple[ChapterDialogue, ...],
    named: bool,
) -> bool:
    query = scores.query
    row = best.line
    exact = not best.noise and dialogue_keys.visible(
        query.text
    ) == dialogue_keys.visible(row.text)
    length = query.source.matching_shape(row).alphanumeric_length
    others = scores.candidates.continuations(
        query, best.observed, best.evidence.distance
    )
    for other in chain(rows, others):
        query.source._check_matching_cancelled()
        if (
            other == row
            or (named and dialogue_keys.normalized(other.speaker) != query.speaker)
            or query.source.matching_shape(other).alphanumeric_length <= length
        ):
            continue
        evidence = scores.compare(best.observed, other)
        if (
            evidence.prefix_distance is None
            or evidence.prefix_distance > best.evidence.distance
            or not evidence.prefix_ends_at_boundary
        ):
            continue
        # Resolving story positions can load the entire chapter. Only a real
        # continuation needs the exception for a strict current/next match.
        if (
            exact
            and query.expected(row)
            and (
                not query.expected(other)
                or (
                    query.already_seen(other)
                    and story_position(row) > story_position(other)
                )
            )
        ):
            continue
        return True
    return False


def _full_method(query: Observation, best: Comparison) -> str:
    if best.noise:
        return (
            "expected-bounded-speaker-text"
            if best.speaker_in_crop
            else "expected-bounded-ocr-suffix"
        )
    named = dialogue_keys.normalized(best.line.speaker) == query.speaker
    if dialogue_keys.exact(query.text) == dialogue_keys.exact(best.line.text):
        return "expected-exact" if named else "expected-text-only"
    if query.normalized == query.source.store.normalized_text(best.line):
        return "expected-normalized-exact" if named else "expected-normalized-text-only"
    if best.evidence.distance == 0:
        return "expected-complete-diacritic-fold"
    return (
        "expected-bounded-similarity"
        if query.recover_crop_noise
        else "expected-complete-edit-distance"
    )


def _select_prefix(
    scores: Scores, comparisons: tuple[Comparison, ...]
) -> StoryObservationMatch:
    prefixes = [item for item in comparisons if scores.supports_prefix(item)]
    if not prefixes:
        return StoryObservationMatch(None, "expected-no-match")

    def priority(item: Comparison) -> tuple[int, bool]:
        return item.evidence.prefix_distance or 0, item.noise

    best = min(prefixes, key=priority)
    speaker = scores.query.speaker
    if speaker:
        named = [
            item
            for item in prefixes
            if dialogue_keys.normalized(item.line.speaker) == speaker
        ]
        if named:
            named_best = min(named, key=priority)
            if priority(named_best) == priority(best):
                prefixes = named
                best = named_best
    distance, _ = priority(best)
    if any(
        item.line != best.line and priority(item)[0] <= distance + 1
        for item in prefixes
    ):
        return StoryObservationMatch(None, "expected-ambiguous")
    method = (
        "expected-bounded-speaker-prefix" if distance else "expected-bounded-prefix"
    )
    return StoryObservationMatch(best.line, method, prefix=True)

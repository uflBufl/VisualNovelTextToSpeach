"""Resolve one observation without publishing tentative matches to the reader."""

from dataclasses import dataclass
from hashlib import sha256

from vntts.dialog import is_symbol_only_text
from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ResolutionDiagnostics, StoryObservationMatch
from vntts.reading.matching.candidates import Candidates, indexed_candidates
from vntts.reading.matching.evidence import Scores
from vntts.reading.matching.query import Observation
from vntts.reading.matching.selection import select_match


@dataclass(frozen=True)
class Resolution:
    match: StoryObservationMatch
    diagnostics: ResolutionDiagnostics


def resolve(query: Observation) -> Resolution:
    line_ids = query.line_ids
    if line_ids is None:
        rows = indexed_candidates(query)
        if is_symbol_only_text(query.text) and not rows and query.source.has_dialogue:
            return Resolution(
                StoryObservationMatch(None, "expected-no-match"),
                query.source.last_resolution_diagnostics,
            )
        line_ids = (row.line_id for row in rows)
    candidates = Candidates.from_ids(query.source, line_ids)
    if not query.prefer_synthesis:
        return _resolve_group(query, candidates)

    # Originals remain trackable, but cannot compete for synthesis.
    eligible = tuple(row for row in candidates.rows if not row.has_original_speech)
    originals = tuple(row for row in candidates.rows if row.has_original_speech)
    preferred = _resolve_group(query, Candidates(eligible, original=False))
    match = preferred.match
    if match.method == "expected-no-match" and (
        originals or (query.indexed and query.recover_crop_noise)
    ):
        return _resolve_group(query, Candidates(originals, original=True))

    if not query.speaker or not (
        match.method == "expected-incomplete"
        or (
            match.line is not None
            and dialogue_keys.normalized(match.line.speaker) != query.speaker
        )
    ):
        return preferred
    named = tuple(
        row
        for row in originals
        if dialogue_keys.normalized(row.speaker) == query.speaker
    )
    if not named:
        return preferred
    canonical = _resolve_group(
        query, Candidates((*eligible, *named), named_original=query.speaker)
    )
    if _prefer_canonical(query, match, canonical.match):
        return canonical
    return preferred


def _prefer_canonical(
    query: Observation,
    preferred: StoryObservationMatch,
    canonical: StoryObservationMatch,
) -> bool:
    # Synthesis filtering must not hide an expected original or a conflict.
    if canonical.line is None:
        return preferred.line is not None
    if not canonical.line.has_original_speech:
        return False
    if preferred.method == "expected-incomplete":
        return canonical.method == "expected-exact" and query.expected(canonical.line)
    return True


def _resolve_group(query: Observation, candidates: Candidates) -> Resolution:
    query.source._check_matching_cancelled()
    scores = None
    if is_symbol_only_text(query.text):
        row, method = query.source.resolve_exact_among(
            query.speaker,
            query.text,
            (row.line_id for row in candidates.rows),
            update_context=False,
        )
        match = StoryObservationMatch(row, method, complete=row is not None)
    elif not query.shape.alphanumeric_length:
        match = StoryObservationMatch(None, "expected-no-match")
    else:
        scores = Scores(query, candidates)
        if query.indexed and scores.needs_crops:
            candidates = candidates.with_crops(query)
            scores = Scores(query, candidates)
        match = select_match(scores)

    diagnostics = _diagnostics(query, candidates, scores)
    diagnostics["match_result"] = match.method
    if match.line is None:
        diagnostics["candidate_rejection_reason"] = _rejection_reason(match, candidates)
    return Resolution(match, diagnostics)


def _diagnostics(
    query: Observation, candidates: Candidates, scores: Scores | None
) -> ResolutionDiagnostics:
    normalized = query.normalized
    diagnostics: ResolutionDiagnostics = {
        "indexed_chapter_count": len(query.source.store.chapter_ids()),
        "allowed_line_count": len(candidates.rows) + candidates.missing,
        "eligible_line_count": len(candidates.rows),
        "normalized_text_characters": len(normalized),
        "normalized_text_tokens": len(normalized.split()),
        "normalized_text_sha256": sha256(normalized.encode()).hexdigest(),
        "normalized_speaker_sha256": sha256(query.speaker.encode()).hexdigest(),
        "speaker_candidate_count": sum(
            dialogue_keys.normalized(row.speaker) == query.speaker
            for row in candidates.rows
        ),
        "missing_identity_candidate_count": candidates.missing,
    }
    if query.source._indexed_line_count is not None:
        diagnostics["indexed_line_count"] = query.source._indexed_line_count
    if scores is not None and scores.raw:
        nearest = min(scores.raw, key=lambda item: item.evidence.distance)
        diagnostics.update(
            bounded_candidate_count=len({item.line for item in scores.full}),
            best_candidate_line_id=nearest.line.line_id or "",
            best_candidate_edit_distance=nearest.evidence.distance,
            best_candidate_covered_characters=nearest.evidence.covered_characters,
        )
    return diagnostics


def _rejection_reason(match: StoryObservationMatch, candidates: Candidates) -> str:
    if match.method == "expected-ambiguous":
        return "competing-candidates"
    if match.method == "expected-incomplete":
        return "incomplete-typewriter-text"
    if candidates.rows or candidates.missing:
        return "bounded-threshold-not-met"
    return "no-expected-candidates"

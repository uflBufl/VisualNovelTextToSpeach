"""Bounded preview content advice before a story voice plan is published."""

from collections.abc import Callable
from typing import Protocol, cast

from vntts.pregeneration.jobs.voices import (
    Cancellation,
    PregenerationVoiceCancelled,
    VoiceGroup,
    VoicePlan,
    automatic_reference_candidates,
)
from vntts.pregeneration.playback.audition import (
    COMPARISON_PREVIEW_TEXT,
    VoiceAuditionCancelled,
    VoiceAuditionPreview,
    VoiceAuditionPreviewService,
)
from vntts.preview_content_advisor import (
    PreviewContentAdvisor,
    PreviewContentCheck,
    PreviewContentCheckCancelled,
)
from vntts.preview_content_worker import open_preview_content_worker
from vntts.reference_recommendation import (
    cached_reference_checks,
    recommended_reference,
)
from vntts.speech.voice_candidate import VoiceCandidate


class ReferencePreviewer(Protocol):
    def close(self) -> None: ...

    def generate(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
        cancel_event: Cancellation | None = None,
        progress: Callable[[str], object] | None = None,
    ) -> VoiceAuditionPreview: ...


def _check_cancelled(cancellation: Cancellation | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise PregenerationVoiceCancelled("Reference qualification was cancelled")


def qualify_for_planning(
    plan: VoicePlan,
    cancellation: Cancellation,
    *,
    preview_service: ReferencePreviewer,
    content_advisor: PreviewContentAdvisor,
    progress: Callable[[str], object],
) -> dict[str, str]:
    """Own a separate planning session when the inspector can close its renderer."""
    new_session = getattr(preview_service, "new_session", None)
    owned: ReferencePreviewer | None = None
    if getattr(preview_service, "supports_prefetch", False) is True and callable(
        new_session
    ):
        owned = cast(ReferencePreviewer, new_session())
    elif isinstance(preview_service, VoiceAuditionPreviewService):
        owned = VoiceAuditionPreviewService(
            preview_service.root, backend_factory=preview_service.backend_factory
        )
    try:
        return qualify_story_references(
            plan,
            preview_service=owned if owned is not None else preview_service,
            content_advisor=content_advisor,
            cancellation=cancellation,
            progress=progress,
        )
    finally:
        if owned is not None:
            owned.close()


def qualify_story_references(
    plan: VoicePlan,
    *,
    preview_service: ReferencePreviewer,
    content_advisor: PreviewContentAdvisor,
    cancellation: Cancellation | None = None,
    progress: Callable[[str], object] | None = None,
) -> dict[str, str]:
    """Keep character identity authoritative and checker failures unknown."""
    notify = progress or (lambda _message: None)
    selections: dict[str, str] = {}
    groups = [
        (group, candidates)
        for group in plan.groups
        if (
            candidates := automatic_reference_candidates(
                group.candidates, group.route, group.resolution
            )
        )
    ]
    total = len(groups)
    if total:
        notify(f"Checking automatic voice references. Characters: {total}.")
    with open_preview_content_worker(content_advisor.root) as worker:
        _check_cancelled(cancellation)
        for index, (group, candidates) in enumerate(groups, start=1):
            _check_cancelled(cancellation)
            context = f"Checking voice {index} of {total}: {group.character}"

            def notify_group(message: str, context: str = context) -> object:
                return notify(f"{context}. {message}")

            notify(context)
            baseline = candidates[0].source_id
            selections[group.group_id] = baseline
            if len(candidates) < 2 or plan.synthesis_language not in {
                None,
                "en",
                "English",
            }:
                continue
            checks = cached_reference_checks(
                candidates,
                COMPARISON_PREVIEW_TEXT,
                backend=plan.synthesis_backend,
                model=plan.synthesis_model,
                language=plan.synthesis_language,
                profile=plan.synthesis_profile,
                advisor=content_advisor,
            )
            previews = _prepare_previews(
                plan,
                group,
                candidates,
                checks,
                preview_service,
                cancellation,
                notify_group,
            )
            if previews:
                _check_cancelled(cancellation)
                notify_group("Checking preview speech...")
                try:
                    checks.update(
                        (check.source_id, check)
                        for check in content_advisor.check(
                            tuple(previews),
                            install_model=True,
                            cancel_event=cancellation,
                            worker=worker,
                        )
                    )
                except PreviewContentCheckCancelled as error:
                    raise PregenerationVoiceCancelled(str(error)) from error
                except Exception as error:
                    _check_cancelled(cancellation)
                    notify_group(f"Reference content advice unavailable: {error}")
                    # A later failed check must not discard earlier exact cached evidence.
                    checks.update(
                        cached_reference_checks(
                            candidates,
                            COMPARISON_PREVIEW_TEXT,
                            backend=plan.synthesis_backend,
                            model=plan.synthesis_model,
                            language=plan.synthesis_language,
                            profile=plan.synthesis_profile,
                            advisor=content_advisor,
                        )
                    )
            _check_cancelled(cancellation)
            selections[group.group_id] = (
                recommended_reference(candidates, checks) or baseline
            )
    return selections


def _prepare_previews(
    plan: VoicePlan,
    group: VoiceGroup,
    candidates: tuple[VoiceCandidate, ...],
    checks: dict[str, PreviewContentCheck],
    preview_service: ReferencePreviewer,
    cancellation: Cancellation | None,
    notify: Callable[[str], object],
) -> tuple[VoiceAuditionPreview, ...]:
    previews: list[VoiceAuditionPreview] = []
    for index, candidate in enumerate(candidates, start=1):
        _check_cancelled(cancellation)
        if candidate.source_id in checks:
            continue
        context = f"Reference {index} of {len(candidates)}"

        def notify_reference(message: str, context: str = context) -> object:
            return notify(f"{context}. {message}")

        notify_reference("Preparing preview...")
        try:
            previews.append(
                preview_service.generate(
                    plan,
                    group,
                    candidate.source_id,
                    text=COMPARISON_PREVIEW_TEXT,
                    cancel_event=cancellation,
                    progress=notify_reference,
                )
            )
        except VoiceAuditionCancelled as error:
            raise PregenerationVoiceCancelled(str(error)) from error
        except Exception as error:
            _check_cancelled(cancellation)
            notify_reference(f"Reference check unavailable: {error}")
    return tuple(previews)

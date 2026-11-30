"""Conservative removal of pinned speech snapshots in the application's cache."""

from dataclasses import replace
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub.utils import CacheNotFound, DeleteCacheStrategy

from vntts.application_directories import get_local_data_directory
from vntts.pocket_model import model_assets, pocket_model_cache, public_model_assets
from vntts.qwen_backend import (
    QWEN_CUDA_MODEL,
    QWEN_CUDA_REVISION,
    QWEN_MODEL,
    QWEN_REVISION,
)


def _eligible_snapshots(
    backend: str, cache_dir: Path, snapshots: set[tuple[str, str]] | None
) -> tuple[Path, set[tuple[str, str]]]:
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    root = get_local_data_directory().absolute() / "models" / "huggingface" / "hub"
    cache_dir = cache_dir.expanduser().absolute()
    if cache_dir != root or any(
        path.is_symlink() or path.is_junction()
        for path in (root.parents[2], root.parent.parent, root.parent, root)
    ):
        return root, set()
    if snapshots is None:
        if backend == "pocket-tts":
            snapshots = {
                (repo, revision)
                for repo, revision, _filename in (
                    *public_model_assets(),
                    *model_assets(),
                )
            }
        elif backend == "qwen-tts":
            snapshots = {
                (QWEN_MODEL, QWEN_REVISION),
                (QWEN_CUDA_MODEL, QWEN_CUDA_REVISION),
            }
        else:
            return root, set()
    eligible = set()
    for source, revision in snapshots:
        try:
            validate_repo_id(source)
        except HFValidationError:
            continue
        if len(revision) != 40 or any(
            char not in "0123456789abcdef" for char in revision
        ):
            continue
        repo = root / f"models--{source.replace('/', '--')}"
        directory = repo / "snapshots" / revision
        if directory.is_dir() and not any(
            path.is_symlink() or path.is_junction()
            for path in (repo, directory.parent, directory)
        ):
            eligible.add((source, revision))
    return root, eligible


def managed_model_removable(
    backend: str, cache_dir: Path, *, snapshots: set[tuple[str, str]] | None = None
) -> bool:
    """Cheap display eligibility; the removal worker validates every deletion target."""
    return bool(_eligible_snapshots(backend, cache_dir, snapshots)[1])


def managed_snapshot_removal(
    backend: str, cache_dir: Path, *, snapshots: set[tuple[str, str]] | None = None
) -> DeleteCacheStrategy | None:
    """Validate owned revisions and shared blob references only for explicit removal."""
    root, snapshots = _eligible_snapshots(backend, cache_dir, snapshots)
    if not snapshots:
        return None
    try:
        cache = scan_cache_dir(root)
    except CacheNotFound:
        return None
    repos = frozenset(
        repo
        for repo in cache.repos
        if any((repo.repo_id, rev.commit_hash) in snapshots for rev in repo.revisions)
    )
    if any(
        not file.blob_path.resolve().is_relative_to(root.resolve())
        for repo in repos
        for rev in repo.revisions
        for file in rev.files
    ):
        return None
    revisions = {
        rev.commit_hash
        for repo in repos
        for rev in repo.revisions
        if (repo.repo_id, rev.commit_hash) in snapshots
    }
    if not revisions:
        return None
    strategy = replace(cache, repos=repos).delete_revisions(*revisions)
    for path in (
        *strategy.blobs,
        *strategy.refs,
        *strategy.repos,
        *strategy.snapshots,
        *getattr(strategy, "files", ()),
    ):
        if not path.resolve().is_relative_to(root.resolve()):
            return None
    return strategy


def remove_managed_model(backend: str, cache_dir: Path) -> None:
    strategy = managed_snapshot_removal(backend, cache_dir)
    if strategy is None:
        raise ValueError("Only models in the application's own cache can be removed.")
    strategy.execute()
    if backend == "pocket-tts":
        pocket_model_cache.cache_clear()

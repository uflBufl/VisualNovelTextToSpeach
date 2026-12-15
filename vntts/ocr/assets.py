"""Fixed recognition resources staged with the application."""

from pathlib import Path

from vntts.application_bundle import get_bundle_root
from vntts.asset_integrity import asset_manifest_name
from vntts.model_assets import ModelAssetManager


def _source_staging_directory() -> Path | None:
    project = Path(__file__).resolve().parents[2]
    if (project / "packaging" / "pyinstaller").is_dir():
        return project / "build" / "ocr-assets"
    return None


class RecognitionFilesUnavailable(RuntimeError):
    """Keep installation details in diagnostics and give desktop users a recovery."""

    recovery = (
        "Text recognition files are missing or damaged. "
        "Install a VNTTS desktop build to restore them, then check the area again."
    )


def recognition_assets(fallback: ModelAssetManager | None = None) -> ModelAssetManager:
    bundle = get_bundle_root()
    if bundle:
        return ModelAssetManager(bundle / "ocr-assets")
    if fallback is not None:
        return fallback
    staged = _source_staging_directory()
    return ModelAssetManager(staged if staged and staged.is_dir() else None)


def recognition_repair_hint() -> str:
    if get_bundle_root():
        return "Reinstall VNTTS to restore its text recognition files."
    return "Run `uv run python -m vntts.ocr.assets` to prepare text recognition."


def stage_recognition_assets(storage: Path | None = None) -> list[tuple[str, str]]:
    from vntts.ocr.detection import prepare_text_detection_models
    from vntts.ocr.sparse import prepare_sparse_ocr_model

    manager = ModelAssetManager(storage or _source_staging_directory())
    detector, _bundled_recognizer = prepare_text_detection_models(manager)
    sparse = prepare_sparse_ocr_model(manager)
    return [
        (
            str(file),
            str(Path("ocr-assets") / model.parent.relative_to(manager.storage_root)),
        )
        for model in (detector, sparse)
        for file in (model, model.parent / asset_manifest_name)
    ]


if __name__ == "__main__":
    stage_recognition_assets()

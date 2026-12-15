"""Activate a speech environment in the current interpreter for direct callers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from vntts.application_bundle import is_bundled_path
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.paths import PathInput, resolve_speech_runtime_root

if TYPE_CHECKING:
    from vntts.speech.runtime.ownership import RuntimeUse

_managed_runtime_uses: dict[str, RuntimeUse] = {}


def activate_backend_runtime(
    runtime_directory: PathInput | None,
    *,
    environment_variable: str,
    backend_directory: str,
    missing_message: str,
) -> Path:
    """Expose one standalone backend environment to the current interpreter."""
    configured = runtime_directory or os.environ.get(environment_variable, "")
    runtime_directory, bundle_root = resolve_speech_runtime_root(
        backend_directory, configured
    )
    if sys.platform == "win32":
        site_packages = runtime_directory / "Lib" / "site-packages"
    else:
        site_packages = (
            runtime_directory
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
    if not site_packages.is_dir():
        if bundle_root is not None:
            raise TTSConfigurationError(
                f"{backend_directory} runtime is missing from the application "
                "package. Reinstall the application from a complete release package."
            )
        raise TTSConfigurationError(missing_message)
    if bundle_root is not None and not is_bundled_path(site_packages, bundle_root):
        raise TTSConfigurationError(
            f"{backend_directory} bundled site-packages leaves its owning directory"
        )
    site_packages_text = str(site_packages)
    if bundle_root is None and site_packages_text not in _managed_runtime_uses:
        from vntts.speech.runtime.ownership import claim_runtime

        use = claim_runtime(backend_directory, runtime_directory)
        if use is not None:
            # sys.path can load these modules lazily for the rest of this process.
            _managed_runtime_uses[site_packages_text] = use
    if site_packages_text not in sys.path:
        sys.path.insert(0, site_packages_text)
    return site_packages

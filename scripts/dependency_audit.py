"""Audit every lock, including Git revisions unsupported by ``uv audit``."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path
from subprocess import run as run_process
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dependency_report import RUNTIME_PLATFORMS  # noqa: E402
from vntts.path_safety import read_regular_text  # noqa: E402

OSV_QUERY_BATCH = "https://api.osv.dev/v1/querybatch"
COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
# uv targets Apple Silicon for macos and x86_64 for linux and windows.
UV_PLATFORMS = {"darwin": "macos", "linux": "linux", "win32": "windows"}

# Pillow 13.0.0 has no fix yet. VNTTS does not run ImageMath integer arithmetic.
# Remove from the affected locks when a patched release is available.
PILLOW_IMAGEMATH = "GHSA-rr9w-vmjp-9cg9"

# Limit exceptions to unused code paths in the affected environments.
IGNORES = {
    ".": (PILLOW_IMAGEMATH,),
    # Perth needs pkg_resources (removed in setuptools 82); this Apple-only
    # runtime never builds sdists or uses setuptools' legacy wheel installer.
    # Remove when Perth migrates to importlib.resources.
    "backends/chatterbox-nano-mlx": (
        PILLOW_IMAGEMATH,
        "GHSA-h35f-9h28-mq5c",  # MANIFEST.in exclusions while building sdists
        "GHSA-xmj3-9gf7-h52w",  # Windows legacy Wheel.install_as_egg
    ),
    "backends/chatterbox-nano": (
        PILLOW_IMAGEMATH,
        "GHSA-7wx4-6vff-v64p",  # custom DiffusionPipeline loading
        "GHSA-98h9-4798-4q5v",  # custom DiffusionPipeline loading
        "PYSEC-2026-41",  # custom DiffusionPipeline loading
    ),
    "backends/moss-soundeffect-v2": (
        PILLOW_IMAGEMATH,
        "GHSA-rrmf-rvhw-rf47",  # torch.jit.script
    ),
    # CI audit exceptions for the current pinned Qwen runtime: upstream pins
    # Transformers 4.57.3 / Accelerate 1.12.0; CUDA pins torch 2.11.0 (<82
    # setuptools). Remove these findings' exceptions on a qualified upgrade.
    "backends/qwen-tts": (
        "GHSA-4j2p-28q2-5m79",  # Accelerate checkpoint shard paths
        "GHSA-h35f-9h28-mq5c",  # setuptools sdist creation
        "GHSA-xmj3-9gf7-h52w",  # setuptools legacy wheel installation
        "GHSA-rrmf-rvhw-rf47",  # torch.jit.script
        "GHSA-69w3-r845-3855",  # Trainer checkpoint loading
        "GHSA-29pf-2h5f-8g72",  # untrusted AutoModel configuration
        "GHSA-fgcw-684q-jj6r",  # LightGlue model loading
        "GHSA-xrqw-3rrv-vx5w",  # save_pretrained chat templates
        "GHSA-x9r9-c232-4q39",  # custom-generation code before trust consent
        "GHSA-p9cj-vqc4-6qf6",  # Qwen runs locally without transformers serve
        "PYSEC-2025-217",  # no fixed release in the feed
    ),
}


def projects() -> tuple[Path, ...]:
    return (
        ROOT,
        *(path.parent for path in sorted((ROOT / "backends").glob("*/uv.lock"))),
    )


def project_label(project: Path) -> str:
    return "." if project == ROOT else project.relative_to(ROOT).as_posix()


def locked_git_commits(lock_paths: tuple[Path, ...]) -> tuple[str, ...]:
    commits: set[str] = set()
    for lock_path in lock_paths:
        document = tomllib.loads(read_regular_text(lock_path, encoding="utf-8"))
        for package in document.get("package", ()):
            git = package.get("source", {}).get("git")
            if git is None:
                continue
            commit = urlsplit(git).fragment
            if COMMIT_PATTERN.fullmatch(commit) is None:
                raise ValueError(f"Git dependency is not locked to a commit: {git}")
            commits.add(commit)
    return tuple(sorted(commits))


def query_osv(commits: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    if not commits:
        return {}
    request = urllib.request.Request(
        OSV_QUERY_BATCH,
        data=json.dumps({"queries": [{"commit": value} for value in commits]}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    return {
        commit: tuple(item["id"] for item in result.get("vulns", ()))
        for commit, result in zip(commits, payload["results"], strict=True)
        if result.get("vulns")
    }


def main() -> None:
    resolved_projects = projects()
    package_failures: list[str] = []
    for project in resolved_projects:
        label = project_label(project)
        command = [
            "uv",
            "audit",
            "--project",
            str(project),
            "--frozen",
            "--preview-features",
            "audit-command",
        ]
        for target in RUNTIME_PLATFORMS.get(project.name, tuple(UV_PLATFORMS)):
            audit = [*command, "--python-platform", UV_PLATFORMS[target]]
            for advisory in IGNORES.get(label, ()):
                audit.extend(("--ignore", advisory))
            try:
                run_process(audit, cwd=ROOT, check=True)
            except subprocess.CalledProcessError as error:
                package_failures.append(
                    f"{label} [{target}] (exit status {error.returncode})"
                )

    commits = locked_git_commits(
        tuple(project / "uv.lock" for project in resolved_projects)
    )
    findings: list[str] = []
    if package_failures:
        findings.append("Package audit failures: " + ", ".join(package_failures))
    if vulnerabilities := query_osv(commits):
        details = ", ".join(
            f"{commit}: {', '.join(advisories)}"
            for commit, advisories in vulnerabilities.items()
        )
        findings.append(f"Vulnerable Git dependencies: {details}")
    if findings:
        raise SystemExit("Dependency audit failed:\n- " + "\n- ".join(findings))
    print(f"Audited {len(resolved_projects)} locks and {len(commits)} Git revisions")


if __name__ == "__main__":
    main()

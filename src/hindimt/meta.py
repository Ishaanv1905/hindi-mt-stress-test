"""Run metadata recorded in every results file."""

from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import hindimt

# Recorded when installed; looked up via metadata only, so nothing heavy is imported.
TRACKED_PACKAGES = ("pyyaml", "sacrebleu", "torch", "transformers", "sentencepiece")


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def run_metadata() -> dict[str, Any]:
    return {
        "hindimt_version": hindimt.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

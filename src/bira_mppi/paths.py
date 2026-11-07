"""Project path discovery shared by command-line entry points.

The package uses a ``src`` layout, while experiment manifests and generated
outputs remain repository-level resources. ``PROJECT_ROOT`` lets local commands
declare an explicit checkout; local development falls back to locating the
nearest ``pyproject.toml``.
"""

from __future__ import annotations

import os
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Return the repository root containing ``pyproject.toml``.

    ``PROJECT_ROOT`` or ``BIRA_MPPI_PROJECT_ROOT`` takes precedence so an
    installed CLI can still address experiment manifests in a checkout.
    """

    configured = (
        os.environ.get("PROJECT_ROOT")
        or os.environ.get("BIRA_MPPI_PROJECT_ROOT")
    )
    if configured:
        return Path(configured).expanduser().resolve()

    origin = (start or Path(__file__)).expanduser().resolve()
    search_from = origin if origin.is_dir() else origin.parent
    search = (search_from, *search_from.parents)
    for candidate in search:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = find_project_root()

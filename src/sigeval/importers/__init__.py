"""Import results produced by other evaluation tools as sigeval runs.

Keep the tool you already use to *run* your evals; use sigeval to decide whether the
difference between two of its runs is real::

    sigeval import promptfoo results.json -o runs/candidate.json
    sigeval compare baselines/main.json runs/candidate.json

From Python::

    from sigeval.importers import load_runs
    runs = load_runs("deepeval", "test_run_20260101_120000.json")
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sigeval.importers import deepeval, promptfoo, table
from sigeval.importers.base import (
    CaseIdStrategy,
    ExternalSystem,
    ImportFormatError,
    ImportOptions,
    build_run,
)
from sigeval.types import RunResult

Reader = Callable[[Path, ImportOptions], list[ExternalSystem]]

FORMATS: dict[str, Reader] = {
    "promptfoo": promptfoo.read,
    "deepeval": deepeval.read,
    "table": table.read,
}


def read_systems(
    fmt: str, path: str | Path, options: ImportOptions | None = None
) -> list[ExternalSystem]:
    """Parse ``path`` with the ``fmt`` importer; one entry per system found."""
    if fmt not in FORMATS:
        raise ImportFormatError(f"unknown format {fmt!r}; choose one of {', '.join(FORMATS)}")
    source = Path(path)
    if not source.exists():
        raise ImportFormatError(f"{source} does not exist.")
    if source.is_dir() and fmt != "deepeval":
        raise ImportFormatError(f"{source} is a directory; give the {fmt} results file.")
    return FORMATS[fmt](source, options or ImportOptions())


def select(systems: list[ExternalSystem], wanted: str | None) -> list[ExternalSystem]:
    """All systems, or the one matching ``wanted`` (name, label, provider id or index)."""
    if wanted is None:
        return systems
    found = [s for s in systems if s.matches(wanted)]
    if not found:
        names = ", ".join(repr(s.name) for s in systems)
        raise ImportFormatError(f"no system matches {wanted!r}; found: {names}")
    if len(found) > 1:
        names = ", ".join(repr(s.name) for s in found)
        raise ImportFormatError(f"{wanted!r} matches several systems ({names}); be more specific.")
    return found


def load_runs(
    fmt: str,
    path: str | Path,
    options: ImportOptions | None = None,
    system: str | None = None,
    name: str | None = None,
) -> list[RunResult]:
    """Import ``path`` and return one :class:`RunResult` per (selected) system."""
    opts = options or ImportOptions()
    chosen = select(read_systems(fmt, path, opts), system)
    if name is not None and len(chosen) > 1:
        raise ImportFormatError("a run name can only be given when one system is imported.")
    return [build_run(s, Path(path), opts, name)[0] for s in chosen]


__all__ = [
    "FORMATS",
    "CaseIdStrategy",
    "ExternalSystem",
    "ImportFormatError",
    "ImportOptions",
    "build_run",
    "load_runs",
    "read_systems",
    "select",
]

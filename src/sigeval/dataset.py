"""Dataset loading with line-precise validation errors."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from sigeval.types import Case, Document


class DatasetError(ValueError):
    """Raised when a dataset file is malformed."""


@dataclass(frozen=True)
class Dataset:
    cases: tuple[Case, ...]
    path: str
    hash: str

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[Case]:
        return iter(self.cases)

    @property
    def tags(self) -> list[str]:
        return sorted({t for c in self.cases for t in c.tags})

    def filter(self, tags: Sequence[str] | None = None, limit: int | None = None) -> Dataset:
        cases = [c for c in self.cases if not tags or set(tags) & set(c.tags)]
        if limit is not None:
            cases = cases[:limit]
        return Dataset(tuple(cases), self.path, self.hash)


def load_dataset(path: str | Path) -> Dataset:
    """Load a JSONL dataset. Blank lines and ``//`` comment lines are ignored."""
    p = Path(path)
    if not p.exists():
        raise DatasetError(f"dataset not found: {p}")
    raw = p.read_bytes()
    cases: list[Case] = []
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{p}:{lineno}: invalid JSON ({exc.msg})") from exc
        if "context" in obj:
            obj["context"] = [Document(**d) if isinstance(d, dict) else d for d in obj["context"]]
        try:
            cases.append(Case(**obj))
        except (ValidationError, TypeError) as exc:
            raise DatasetError(f"{p}:{lineno}: {exc}") from exc

    if not cases:
        raise DatasetError(f"{p}: dataset is empty")
    dupes = [cid for cid, n in Counter(c.id for c in cases).items() if n > 1]
    if dupes:
        raise DatasetError(f"{p}: duplicate case ids: {', '.join(sorted(dupes))}")
    return Dataset(tuple(cases), str(p), hashlib.sha256(raw).hexdigest()[:16])

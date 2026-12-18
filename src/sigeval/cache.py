"""SQLite prediction cache.

Keyed by ``(target fingerprint, case fingerprint)``: changing the prompt, model, or any
target parameter — or editing the case — invalidates exactly the affected entries.
Only successful predictions are cached, so transient errors are always retried.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from sigeval.types import Prediction

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    target_fp TEXT NOT NULL,
    case_fp   TEXT NOT NULL,
    payload   TEXT NOT NULL,
    created   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (target_fp, case_fp)
)
"""


class PredictionCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(_SCHEMA)
        self.hits = 0
        self.misses = 0

    def get(self, target_fp: str, case_fp: str) -> Prediction | None:
        row = self._db.execute(
            "SELECT payload FROM predictions WHERE target_fp=? AND case_fp=?",
            (target_fp, case_fp),
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return Prediction.model_validate_json(row[0]).model_copy(update={"cached": True})

    def put(self, target_fp: str, case_fp: str, pred: Prediction) -> None:
        if not pred.ok:
            return
        self._db.execute(
            "INSERT OR REPLACE INTO predictions (target_fp, case_fp, payload) VALUES (?, ?, ?)",
            (target_fp, case_fp, pred.model_dump_json()),
        )
        self._db.commit()

    def clear(self) -> int:
        n = self._db.execute("DELETE FROM predictions").rowcount
        self._db.commit()
        return n

    def close(self) -> None:
        self._db.close()

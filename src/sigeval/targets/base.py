"""System-under-test abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from sigeval.types import Case, Prediction, stable_hash


class RetryableError(RuntimeError):
    """Transient failure (rate limit, 5xx, timeout) — the runner will retry it."""


class Target(ABC):
    """Anything that turns a :class:`Case` into a :class:`Prediction`.

    ``config`` must capture every setting that changes outputs: it is hashed into the
    cache key and stored in the run metadata for reproducibility.
    """

    kind: str = "abstract"

    def __init__(self, **config: Any) -> None:
        self.config: dict[str, Any] = {"kind": self.kind, **config}

    @property
    def fingerprint(self) -> str:
        return stable_hash(self.config)

    @abstractmethod
    async def predict(self, case: Case) -> Prediction:
        """Return a prediction. Raise :class:`RetryableError` for transient failures."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""

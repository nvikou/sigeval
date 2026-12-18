"""Metric interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, TypeVar

from sigeval.types import Case, MetricScore, Prediction


class Metric(ABC):
    """A per-case scoring function.

    Contract:
    * return ``MetricScore(value=None)`` when the metric is undefined for the case
      (e.g. no reference answer) — undefined cases are excluded, never scored as 0;
    * ``higher_is_better`` drives the direction of regression tests;
    * ``bounded`` metrics live in [0, 1]; unbounded ones (latency, cost) are reported raw.
    """

    name: ClassVar[str]
    higher_is_better: ClassVar[bool] = True
    bounded: ClassVar[bool] = True
    description: ClassVar[str] = ""
    #: Parameters that distinguish two instances of the metric in results
    #: (e.g. ``k`` for recall@k). Only those explicitly set by the user enter the id.
    id_params: ClassVar[tuple[str, ...]] = ()

    def __init__(self, **params: Any) -> None:
        self.params = params
        self._id: str | None = None

    @property
    def id(self) -> str:
        """Unique key in results, e.g. ``recall_at_k@3`` or a user-provided ``id``."""
        return self._id or self.name

    def with_id(self, metric_id: str) -> Metric:
        self._id = metric_id
        return self

    @abstractmethod
    async def score(self, case: Case, pred: Prediction) -> MetricScore: ...

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release resources (HTTP clients for judge metrics)."""


_REGISTRY: dict[str, type[Metric]] = {}
M = TypeVar("M", bound=type[Metric])


def register(cls: M) -> M:
    if cls.name in _REGISTRY:
        raise ValueError(f"metric {cls.name!r} registered twice")
    _REGISTRY[cls.name] = cls
    return cls


def available() -> dict[str, type[Metric]]:
    return dict(sorted(_REGISTRY.items()))


def build_metric(spec: str | dict[str, Any]) -> Metric:
    """Build a metric from ``"name"`` or ``{"name": ..., "id": ..., **params}``."""
    if isinstance(spec, str):
        name, params, explicit_id = spec, {}, None
    else:
        spec = dict(spec)
        name, explicit_id = spec.pop("name"), spec.pop("id", None)
        params = spec
    if name not in _REGISTRY:
        raise ValueError(f"unknown metric {name!r}; available: {', '.join(_REGISTRY)}")
    cls = _REGISTRY[name]
    metric = cls(**params)
    if explicit_id is None:
        parts = [str(params[k]) for k in cls.id_params if k in params]
        explicit_id = f"{name}@{','.join(parts)}" if parts else name
    return metric.with_id(str(explicit_id))

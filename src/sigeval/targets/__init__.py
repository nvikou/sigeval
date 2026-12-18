"""Target registry."""

from __future__ import annotations

from typing import Any

from sigeval.targets.base import RetryableError, Target
from sigeval.targets.openai_compat import OpenAICompatTarget
from sigeval.targets.python_callable import PythonTarget

_KINDS: dict[str, type[Target]] = {
    "python": PythonTarget,
    "openai": OpenAICompatTarget,
}


def build_target(config: dict[str, Any]) -> Target:
    cfg = dict(config)
    kind = cfg.pop("kind", None)
    if kind not in _KINDS:
        raise ValueError(f"unknown target kind {kind!r}; expected one of {sorted(_KINDS)}")
    return _KINDS[kind](**cfg)


__all__ = ["OpenAICompatTarget", "PythonTarget", "RetryableError", "Target", "build_target"]

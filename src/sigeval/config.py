"""Experiment configuration (YAML) with ``${ENV}`` interpolation and dotted overrides."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sigeval.gate import GatePolicy
from sigeval.runner import RunOptions

_ENV = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


class RunSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concurrency: int = Field(8, ge=1, le=256)
    timeout_s: float = Field(120.0, gt=0)
    max_retries: int = Field(3, ge=0)
    seed: int = 0

    def options(self) -> RunOptions:
        return RunOptions(
            concurrency=self.concurrency,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            seed=self.seed,
        )


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "run"
    dataset: str
    target: dict[str, Any]
    metrics: list[str | dict[str, Any]]
    run: RunSection = Field(default_factory=RunSection)
    cache: str | None = ".sigeval/cache.sqlite"
    tags: list[str] | None = None
    limit: int | None = Field(None, ge=1)
    gate: GatePolicy = Field(default_factory=GatePolicy)


def _interpolate(value: Any) -> Any:
    if isinstance(value, str):

        def sub(m: re.Match[str]) -> str:
            env = os.environ.get(m.group(1))
            if env is not None:
                return env
            if m.group(2) is not None:
                return m.group(2)
            raise KeyError(f"environment variable {m.group(1)} is not set")

        return _ENV.sub(sub, value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def apply_override(data: dict[str, Any], dotted: str) -> None:
    """Apply ``a.b.c=value`` (value parsed as YAML) to a nested dict, in place."""
    if "=" not in dotted:
        raise ValueError(f"override must be key=value, got {dotted!r}")
    key, raw = dotted.split("=", 1)
    parts = key.strip().split(".")
    node = data
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot override {key!r}: {p!r} is not a mapping")
    node[parts[-1]] = yaml.safe_load(raw)


def _resolve(path: str, base: Path) -> str:
    candidate = base / path
    return str(candidate) if not Path(path).is_absolute() and candidate.exists() else path


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for o in overrides or []:
        apply_override(data, o)
    data = _interpolate(data)
    cfg = ExperimentConfig.model_validate(data)

    base = path.parent
    cfg.dataset = _resolve(cfg.dataset, base)
    ref = cfg.target.get("callable")
    if isinstance(ref, str) and ":" in ref:
        module, func = ref.rsplit(":", 1)
        if module.endswith(".py"):
            cfg.target["callable"] = f"{_resolve(module, base)}:{func}"
    if isinstance(cfg.target.get("watch"), list):
        cfg.target["watch"] = [_resolve(w, base) for w in cfg.target["watch"]]
    return cfg

"""Evaluate any Python function: ``module:function`` or ``path/to/file.py:function``."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import inspect
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sigeval.targets.base import Target
from sigeval.types import Case, Document, Prediction


def _load_callable(ref: str) -> Callable[..., Any]:
    if ":" not in ref:
        raise ValueError(f"callable reference must look like 'module:function', got {ref!r}")
    module_ref, func_name = ref.rsplit(":", 1)
    if module_ref.endswith(".py"):
        path = Path(module_ref).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        mod_name = f"_sigeval_user_{path.stem}_{abs(hash(path)) & 0xFFFF:x}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_ref)
    func = getattr(module, func_name, None)
    if not callable(func):
        raise AttributeError(f"{module_ref} has no callable {func_name!r}")
    return func  # type: ignore[no-any-return]


def coerce_prediction(out: Any, latency_ms: float) -> Prediction:
    """Accept a Prediction, a plain string, or a dict with Prediction fields."""
    if isinstance(out, Prediction):
        return out.model_copy(update={"latency_ms": out.latency_ms or latency_ms})
    if isinstance(out, str):
        return Prediction(answer=out, latency_ms=latency_ms)
    if isinstance(out, dict):
        data = dict(out)
        data["retrieved"] = tuple(
            d if isinstance(d, Document) else Document(**d) for d in data.get("retrieved", ())
        )
        data.setdefault("latency_ms", latency_ms)
        return Prediction(**data)
    raise TypeError(f"target returned unsupported type {type(out).__name__}")


def _files_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.encode())
        h.update(Path(path).read_bytes())
    return h.hexdigest()[:16]


class PythonTarget(Target):
    """Wraps a Python function.

    The cache key covers the function's source file (when given as ``file.py:func``)
    and every file listed in ``watch`` (e.g. the corpus or prompt templates), so editing
    the system under test invalidates its cached predictions automatically.
    """

    kind = "python"

    def __init__(
        self,
        callable: str,
        params: dict[str, Any] | None = None,
        watch: list[str] | None = None,
    ) -> None:
        watched = list(watch or [])
        module_ref = callable.rsplit(":", 1)[0]
        if module_ref.endswith(".py"):
            watched.append(module_ref)
        super().__init__(
            callable=callable,
            params=params or {},
            code_hash=_files_hash(watched) if watched else None,
        )
        self._func = _load_callable(callable)
        self._params = params or {}
        self._is_async = inspect.iscoroutinefunction(self._func)

    async def predict(self, case: Case) -> Prediction:
        start = time.perf_counter()
        if self._is_async:
            out = await self._func(case, **self._params)
        else:
            out = await asyncio.to_thread(self._func, case, **self._params)
        return coerce_prediction(out, (time.perf_counter() - start) * 1000)

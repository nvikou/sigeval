"""A tiny importable system-under-test used by the runner tests."""

from sigeval.types import Case


async def async_answer(case: Case) -> str:
    return f"async:{case.question}"

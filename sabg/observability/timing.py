from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def timed_stage(
    timings_ms: dict[str, float],
    stage: str,
) -> Iterator[None]:
    started_at = perf_counter()

    try:
        yield
    finally:
        timings_ms[stage] = round(
            (perf_counter() - started_at) * 1000.0,
            3,
        )

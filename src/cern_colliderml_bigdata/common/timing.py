"""Wall-clock and epoch-timestamp stage timer."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass
class StageRecord:
    """Timing record for one named pipeline stage."""

    name: str
    start_ts: float
    end_ts: float
    wall_sec: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "wall_sec": self.wall_sec,
        }


class StageTimer:
    """Collects ordered stage timing records safely even across exceptions."""

    def __init__(self) -> None:
        self._records: list[StageRecord] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start_ts = time.time()
        perf_start = time.perf_counter()
        try:
            yield
        finally:
            end_ts = time.time()
            wall_sec = time.perf_counter() - perf_start
            self._records.append(
                StageRecord(
                    name=name,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    wall_sec=wall_sec,
                )
            )

    def get(self, name: str) -> StageRecord | None:
        for rec in self._records:
            if rec.name == name:
                return rec
        return None

    def to_list(self) -> list[dict[str, float | str]]:
        return [rec.to_dict() for rec in self._records]

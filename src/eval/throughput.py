"""Throughput and cost tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


# Rough on-demand $/hr for common single-GPU nodes (update when provider chosen)
PROVIDER_HOURLY_USD = {
    "aws_g5_xlarge": 1.006,
    "aws_g6_xlarge": 0.804,
    "runpod_4090": 0.50,
    "lambda_a10": 0.75,
}


@dataclass
class ThroughputTracker:
    provider: str = "aws_g5_xlarge"
    hourly_usd: float | None = None
    total_tokens: int = 0
    total_samples: int = 0
    elapsed_sec: float = 0.0
    _start: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.hourly_usd is None:
            self.hourly_usd = PROVIDER_HOURLY_USD.get(self.provider, 1.0)

    def start(self) -> None:
        self._start = time.perf_counter()

    def stop(self) -> None:
        if self._start is not None:
            self.elapsed_sec += time.perf_counter() - self._start
            self._start = None

    def record_batch(self, num_tokens: int, num_samples: int) -> None:
        self.total_tokens += num_tokens
        self.total_samples += num_samples

    @property
    def elapsed_live(self) -> float:
        if self._start is None:
            return self.elapsed_sec
        return self.elapsed_sec + (time.perf_counter() - self._start)

    @property
    def tokens_per_sec(self) -> float:
        elapsed = self.elapsed_live
        if elapsed <= 0:
            return 0.0
        return self.total_tokens / elapsed

    @property
    def gpu_hours(self) -> float:
        return self.elapsed_live / 3600.0

    @property
    def estimated_cost_usd(self) -> float:
        return self.gpu_hours * (self.hourly_usd or 0.0)

    def summary(self) -> dict[str, float | int | str]:
        return {
            "provider": self.provider,
            "total_tokens": self.total_tokens,
            "total_samples": self.total_samples,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "gpu_hours": round(self.gpu_hours, 4),
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
        }

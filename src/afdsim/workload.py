"""Request streams: Poisson arrivals with configurable prompt and output lengths."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LengthDist:
    """A distribution over token counts.

    kind: fixed | uniform | lognormal | exponential.
    ``mean`` is the mean for every kind; ``cv`` (std / mean) applies to
    lognormal; ``low``/``high`` to uniform. Samples are clipped to
    [minimum, maximum] and rounded to at least 1.
    """

    kind: str = "fixed"
    mean: float = 1024
    cv: float = 1.0
    low: int = 1
    high: int = 2048
    minimum: int = 1
    maximum: int = 1 << 20

    def sample(self, rng: np.random.Generator) -> int:
        if self.kind == "fixed":
            x = self.mean
        elif self.kind == "uniform":
            x = rng.integers(self.low, self.high + 1)
        elif self.kind == "lognormal":
            sigma2 = np.log(1 + self.cv**2)
            mu = np.log(self.mean) - sigma2 / 2
            x = rng.lognormal(mu, np.sqrt(sigma2))
        elif self.kind == "exponential":
            x = rng.exponential(self.mean)
        else:
            raise ValueError(f"unknown length distribution {self.kind!r}")
        return int(min(self.maximum, max(self.minimum, round(float(x)))))


@dataclass(frozen=True)
class Workload:
    arrival_rate: float  # requests per second
    prompt: LengthDist
    output: LengthDist
    n_requests: int = 200
    seed: int = 0

    def requests(self) -> Iterator[Request]:
        rng = np.random.default_rng(self.seed)
        t = 0.0
        for i in range(self.n_requests):
            t += rng.exponential(1 / self.arrival_rate)
            yield Request(i, t, self.prompt.sample(rng), self.output.sample(rng))

    def describe(self) -> str:
        return (
            f"{self.n_requests} requests, Poisson {self.arrival_rate:g}/s, "
            f"prompt {self.prompt.kind} mean {self.prompt.mean:g}, "
            f"output {self.output.kind} mean {self.output.mean:g}, seed {self.seed}"
        )


@dataclass
class Request:
    id: int
    arrival: float
    prompt: int
    output: int
    prefilled: int = 0
    generated: int = 0
    first_token: float | None = None
    last_token: float | None = None
    finished: float | None = None
    emitted: int = 0  # tokens sent before a failure, now part of the prompt

    def restart(self) -> None:
        """The KV cache is gone. What was already sent becomes prompt."""
        self.prompt += self.generated
        self.output -= self.generated
        self.emitted += self.generated
        self.generated = self.prefilled = 0

    @property
    def kv_tokens_reserved(self) -> int:
        return self.prompt + self.output

    @property
    def ttft(self) -> float:
        assert self.first_token is not None
        return self.first_token - self.arrival

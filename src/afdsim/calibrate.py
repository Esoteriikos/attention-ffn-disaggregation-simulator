"""Fit the overhead constants to published runs, and judge them elsewhere.

There are measured runs of two models on GB200 NVL72, each served co-located
and attention-FFN. A fit sees both kinds of run for one model, and its error is
taken on the other model. The constants that ship are fitted to both, and their
expected error is the one from the two held-out halves.
"""

from __future__ import annotations

import dataclasses
import statistics
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from afdsim.cost import AttentionTimer
from afdsim.hardware import Efficiency, Pool, load_pool_preset
from afdsim.model import ModelSpec
from afdsim.published import CONTEXTS, afd_measured_step, colocated_step, fastafd, gb200_model

MODELS = ("minimax-m2.5", "qwen3-235b-a22b")

# field: (start, lowest, highest)
RANGES = {
    "memory": (0.85, 0.3, 1.0),
    "expert_mfu": (0.4, 0.05, 1.0),
    "attention_fixed_us": (30.0, 0.1, 500.0),
    "exchange_fixed_us": (30.0, 0.1, 500.0),
    "expert_skew": (0.5, 0.01, 10.0),
}

# Kernel profiles in arXiv:2611.07149v1, Appendix C.1.
PROFILED = {"memory": 0.89, "expert_mfu": 0.335}


@dataclass(frozen=True)
class Variant:
    """Which constants are fitted, and how the expert stage overlaps."""

    name: str
    fitted: tuple[str, ...]
    streaming: bool

    def given(self) -> dict[str, Any]:
        profiled = {k: v for k, v in PROFILED.items() if k not in self.fitted}
        return profiled | {"additive": True, "streaming": self.streaming}


_FIXED = ("attention_fixed_us", "exchange_fixed_us")
_SETS = {
    "fixed costs": _FIXED,
    "fixed costs, skew": (*_FIXED, "expert_skew"),
    "fixed costs, expert efficiency": (*_FIXED, "expert_mfu"),
    "fixed costs, skew, expert efficiency": (*_FIXED, "expert_skew", "expert_mfu"),
    "all": tuple(RANGES),
}
VARIANTS = [
    Variant(f"{name}; {'streaming' if streaming else 'in turn'}", fitted, streaming)
    for name, fitted in _SETS.items()
    for streaming in (False, True)
]
CHOSEN = next(v for v in VARIANTS if v.name == "fixed costs, skew, expert efficiency; streaming")


def auxiliary_ms(model: ModelSpec, pool: Pool, batch: float) -> float:
    timer = AttentionTimer(model, pool.gpu, model.weight_dtype, pool.efficiency)
    return model.layers * timer.auxiliary(batch) * 1e3


def colocated_log_errors(preset: str, pool: Pool) -> list[float]:
    """log(predicted / measured) time for a model's co-located rows: the
    auxiliary kernels alone, then whole steps."""
    model, data = gb200_model(preset), fastafd()[preset]
    errors = [np.log(auxiliary_ms(model, pool, batch) / ms) for _, batch, ms in data["auxiliary"]]
    for ep, measured in data["colocated"].items():
        for prompt, tokens_per_s in zip(CONTEXTS, measured, strict=True):
            batch, step = colocated_step(model, pool, ep, prompt)
            errors.append(np.log(step.total * tokens_per_s / batch))
    return [float(e) for e in errors]


def afd_log_errors(preset: str, pool: Pool) -> list[float]:
    model = gb200_model(preset)
    return [
        float(np.log(afd_measured_step(model, pool, prompt, r, batch).total * 1e3 / ms))
        for prompt, r, batch, ms in fastafd()[preset]["steps"]
    ]


def least_squares(
    residuals: Callable[[np.ndarray], np.ndarray], x: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """Damped Gauss-Newton on bounded parameters."""
    damping, r = 1e-2, residuals(x)
    for _ in range(60):
        jac = np.stack([(residuals(x + h) - r) / 1e-5 for h in np.eye(len(x)) * 1e-5], axis=1)
        step = np.linalg.solve(jac.T @ jac + damping * np.eye(len(x)), -jac.T @ r)
        trial = np.clip(x + step, lo, hi)
        r_trial = residuals(trial)
        if r_trial @ r_trial < r @ r:
            moved = np.abs(trial - x).max()
            x, r, damping = trial, r_trial, damping / 3
            if moved < 1e-4:
                break
        else:
            damping *= 5
            if damping > 1e9:
                break
    return x


_gb200 = cache(lambda: load_pool_preset("gb200-nvl72"))


def _pool(eff: Efficiency) -> Pool:
    return dataclasses.replace(_gb200(), efficiency=eff)


@cache
def fit(presets: tuple[str, ...], variant: Variant = CHOSEN) -> Efficiency:
    """Fit a variant to every published run of ``presets``. The constants are
    positive and span decades, so the fit works on their logarithms."""
    start, lo, hi = np.log(np.array([RANGES[k] for k in variant.fitted])).T

    def efficiency(x: np.ndarray) -> Efficiency:
        values = dict(zip(variant.fitted, (float(v) for v in np.exp(x)), strict=True))
        return Efficiency(**variant.given(), **values)

    def residuals(x: np.ndarray) -> np.ndarray:
        pool = _pool(efficiency(x))
        return np.array([e for p in presets for e in _log_errors(p, pool)])

    return efficiency(least_squares(residuals, start, lo, hi))


def _log_errors(preset: str, pool: Pool) -> Iterable[float]:
    return [*colocated_log_errors(preset, pool), *afd_log_errors(preset, pool)]


def other(preset: str) -> str:
    return next(p for p in MODELS if p != preset)


def held_out_fits() -> dict[str, Efficiency]:
    """For each model, constants fitted without any of its runs."""
    return {p: fit((other(p),)) for p in MODELS}


def as_fields(eff: Efficiency) -> dict[str, Any]:
    """The non-default fields, rounded to what the data supports."""
    fields = {k: float(f"{getattr(eff, k):.3g}") for k in RANGES}
    return fields | {"additive": eff.additive, "streaming": eff.streaming}


def score(job: tuple[Variant, str]) -> dict[str, Any]:
    """Error of a variant on the model its fit did not see."""
    variant, held_out = job
    pool = _pool(fit((other(held_out),), variant))
    colocated = statistics.fmean(abs(e) for e in colocated_log_errors(held_out, pool)) * 100
    afd = statistics.fmean(abs(e) for e in afd_log_errors(held_out, pool)) * 100
    return {
        "variant": variant.name,
        "chosen": variant == CHOSEN,
        "fitted_on": other(held_out),
        "parameters": len(variant.fitted),
        "held_out_colocated_pct": round(colocated, 2),
        "held_out_afd_pct": round(afd, 2),
        "held_out_mean_pct": round((colocated + afd) / 2, 2),
        "constants": as_fields(pool.efficiency),
    }


def report(variants: bool = False) -> dict[str, Any]:
    fits = {f"without {p}": as_fields(e) for p, e in held_out_fits().items()}
    fits["both models (shipped)"] = as_fields(fit(MODELS))
    out: dict[str, Any] = {"source": "arXiv:2611.07149v1", "fits": fits}
    if variants:
        with ProcessPoolExecutor(4) as pool:
            out["variants"] = list(pool.map(score, [(v, p) for v in VARIANTS for p in MODELS]))
    return out

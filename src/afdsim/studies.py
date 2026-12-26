"""Studies that run the search or the simulator many times: how far the answer
moves with each assumption, and how the winners behave under load and failure."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from afdsim.hardware import LinkSpec, Pool
from afdsim.model import ModelSpec
from afdsim.search import Estimate, Targets, search
from afdsim.sim import Failure, Simulation
from afdsim.workload import LengthDist, Workload


def _run(worker: Callable[..., Any], jobs: Iterable[Any]) -> list[Any]:
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool:
        return list(pool.map(worker, jobs))


# ---- sensitivity ----------------------------------------------------------------


def _slower(link: LinkSpec, factor: float) -> LinkSpec:
    spine = link.spine_latency_us
    return dataclasses.replace(
        link,
        latency_us=link.latency_us * factor,
        spine_latency_us=None if spine is None else spine * factor,
    )


def changed(pool: Pool, knob: str, factor: float) -> Pool:
    """``pool`` with one assumption multiplied. Efficiencies stop at 1."""
    if knob == "link latency":
        return dataclasses.replace(
            pool,
            intra_node_link=_slower(pool.intra_node_link, factor),
            inter_node_link=_slower(pool.inter_node_link, factor),
        )
    eff = pool.efficiency
    name = KNOBS[knob]
    value = getattr(eff, name)
    if value is None:  # expert_mfu falls back to mfu
        value = eff.mfu
    value *= factor
    if name in ("memory", "expert_mfu", "link"):
        value = min(value, 1.0)
    return dataclasses.replace(pool, efficiency=dataclasses.replace(eff, **{name: value}))


KNOBS = {
    "link latency": "",
    "exchange overhead": "exchange_fixed_us",
    "attention overhead": "attention_fixed_us",
    "expert skew": "expert_skew",
    "expert compute efficiency": "expert_mfu",
    "memory efficiency": "memory",
    "link efficiency": "link",
}
FACTORS = {
    "link latency": (0.0, 0.5, 2.0, 5.0),
    "memory efficiency": (0.9, 1.1),
    "link efficiency": (0.75, 1.25),
}


def _best(job: tuple[ModelSpec, Pool, Targets, str, float]) -> dict[str, float]:
    model, pool, targets, knob, factor = job
    pool = changed(pool, knob, factor) if knob else pool
    found = search(model, pool, None, targets).best_per_kind
    return {kind: round(e.tokens_per_s_per_gpu, 1) for kind, e in found.items()}


def sensitivity(model: ModelSpec, pool: Pool, targets: Targets) -> list[dict[str, Any]]:
    """The best of each kind with every assumption changed, one at a time."""
    settings = [("", 1.0)] + [(k, f) for k in KNOBS for f in FACTORS.get(k, (0.5, 2.0))]
    results = _run(_best, [(model, pool, targets, *s) for s in settings])
    return [
        {
            "assumption": knob or "as shipped",
            "factor": factor,
            "winner": max(best, key=lambda k: best[k]),
            "tokens_per_s_per_gpu": best,
        }
        for (knob, factor), best in zip(settings, results, strict=True)
    ]


# ---- load and failure -----------------------------------------------------------

LOAD_SECONDS = 100.0  # of arrivals; the second half is measured
LOADS = (0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25)
FAIL_AT, DOWN, END = 60.0, 60.0, 200.0  # seconds
BEFORE = 20.0  # seconds before the failure that the outage is compared with
FAIL_LOAD = 0.7
ROLES = {
    "colocated": ("colocated",),
    "prefill-decode": ("prefill", "decode"),
    "attention-ffn": ("prefill", "attention", "ffn"),
}


def _simulation(
    model: ModelSpec, pool: Pool, e: Estimate, targets: Targets, load: float, seconds: float, **kw
) -> Simulation:
    """An estimate's placement under ``load`` times its predicted capacity.
    Output lengths vary: with equal ones the batch finishes in lockstep and
    throughput swings by 20% from one residence time to the next."""
    rate = e.tokens_per_s * load / targets.output
    output = LengthDist("lognormal", targets.output, cv=0.5)
    workload = Workload(
        rate, LengthDist("fixed", targets.prompt), output, n_requests=round(rate * seconds)
    )
    return Simulation(
        model, pool, e.deployment, workload, max_requests_per_instance=e.batch_per_instance, **kw
    )


def _load(job: tuple[ModelSpec, Pool, Estimate, Targets, float]) -> dict[str, Any]:
    model, pool, e, targets, load = job
    r = _simulation(model, pool, e, targets, load, LOAD_SECONDS).run()
    return {
        "kind": e.deployment.kind,
        "load": load,
        "served_over_capacity": round(r["steady_tokens_per_s"] / e.tokens_per_s, 3),
        "served_tokens_per_s": round(r["steady_tokens_per_s"]),
        "ttft_p50_ms": round(r["ttft_ms"]["p50"], 1),
        "ttft_p99_ms": round(r["ttft_ms"]["p99"], 1),
        "itl_mean_ms": round(r["itl_ms"]["mean"], 1),
        "itl_p99_ms": round(r["itl_ms"]["p99"], 1),
        "completed": r["completed"] == r["requests"],
    }


def _failure(job: tuple[ModelSpec, Pool, Estimate, Targets, str]) -> dict[str, Any]:
    """Lose one instance of ``role`` (none when empty) and watch the service."""
    model, pool, e, targets, role = job
    failures = [Failure(role, 0, FAIL_AT, DOWN)] if role else []
    sim = _simulation(model, pool, e, targets, FAIL_LOAD, END, failures=failures)
    r = sim.run()

    def served(start: float, end: float) -> float:
        return sum(n for t, n in sim.metrics.token_log if start < t <= end) / (end - start)

    late = [q for q in sim.metrics.requests if q.ttft * 1e3 > targets.ttft_ms]
    return {
        "kind": e.deployment.kind,
        "deployment": e.deployment.describe(),
        "lost": role or "nothing",
        "served_during_outage_pct": round(
            served(FAIL_AT, FAIL_AT + DOWN) / served(FAIL_AT - BEFORE, FAIL_AT) * 100, 1
        ),
        "restarted_requests": r["restarts"],
        "recomputed_tokens": r["recomputed_tokens"],
        "late_first_tokens_pct": round(len(late) / r["requests"] * 100, 2),
        "ttft_p99_ms": round(r["ttft_ms"]["p99"], 1),
        "longest_gap_s": round(max(gap for gap, _ in sim.metrics.itl), 2),
        "late_until_s": round(max(q.arrival for q in late) - FAIL_AT, 1) if late else None,
        "completed": r["completed"] == r["requests"],
    }


def stress(model: ModelSpec, pool: Pool, targets: Targets) -> dict[str, Any]:
    """Load sweep and single failures for the best placement of each kind."""
    best = search(model, pool, None, targets).best_per_kind
    loads = [(model, pool, e, targets, load) for e in best.values() for load in LOADS]
    losses = [(model, pool, e, targets, r) for k, e in best.items() for r in ("", *ROLES[k])]
    return {
        "arrivals_s": LOAD_SECONDS,
        "failure": {
            "load": FAIL_LOAD,
            "at_s": FAIL_AT,
            "down_s": DOWN,
            "arrivals_end_s": END,
            "ttft_target_ms": targets.ttft_ms,
        },
        "loads": _run(_load, loads),
        "failures": _run(_failure, losses),
    }

"""Placement search: enumerate deployments on a GPU budget and rank them by
output tokens per second under latency targets.

The search uses closed-form steady-state estimates (one decode step at a
fixed batch and context), which is what makes enumerating hundreds of
placements cheap. The discrete-event simulator confirms the winners.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from afdsim.deployments import (
    ALONE,
    AttentionFFN,
    Breakdown,
    Colocated,
    Deployment,
    Fleet,
    InstanceShape,
    PrefillDecode,
    afd_attention_kv_capacity,
    afd_memory_ok,
    afd_step,
    instance_iteration,
    instance_kv_capacity,
    instance_memory_ok,
    kv_transfer_time,
)
from afdsim.hardware import Pool
from afdsim.model import ModelSpec
from afdsim.sim import simulate
from afdsim.workload import LengthDist, Workload


@dataclass(frozen=True)
class Targets:
    prompt: int = 1024
    output: int = 256
    tpot_ms: float = 50.0
    ttft_ms: float = 1000.0
    # Share of saturation that counts as capacity. It applies to every kind of
    # deployment and every resource alike, or the comparison would be skewed.
    busy_max: float = 0.9

    @property
    def mean_context(self) -> float:
        """Average context during decode: the prompt plus half the output."""
        return self.prompt + self.output / 2


@dataclass
class Estimate:
    deployment: Deployment
    batch_per_instance: int
    tpot_ms: float
    ttft_ms: float
    tokens_per_s: float
    tokens_per_s_per_gpu: float
    prefill_busy: float
    stage_ms: dict[str, float] = field(default_factory=dict)
    link_utilisation: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    spine_traffic: tuple[float, float] = (0.0, 0.0)  # bytes/s of one prefill, one decode instance

    def as_dict(self) -> dict[str, Any]:
        return {
            "deployment": self.deployment.describe(),
            "kind": self.deployment.kind,
            "gpus": self.deployment.gpus,
            "batch_per_instance": self.batch_per_instance,
            "tpot_ms": self.tpot_ms,
            "ttft_ms": self.ttft_ms,
            "tokens_per_s": self.tokens_per_s,
            "tokens_per_s_per_gpu": self.tokens_per_s_per_gpu,
            "prefill_busy": self.prefill_busy,
            "stage_ms": self.stage_ms,
            "link_utilisation": self.link_utilisation,
            "reason": self.reason,
        }


MAX_TP = 8


def _powers_of_two(limit: int) -> Iterator[int]:
    g = 1
    while g <= limit:
        yield g
        g *= 2


def candidates(
    model: ModelSpec, pool: Pool, budget: int, micro_batches: tuple[int, ...] = (2, 3, 4)
) -> Iterator[Deployment]:
    """Every placement considered. Instance sizes and expert pools are powers
    of two; both disaggregated families get the same range of prefill sizes and
    counts, so neither is favoured. An AFD attention instance is one tensor-
    parallel group, because grouping data-parallel ranks changes nothing here.
    """
    node = pool.gpus_per_node

    def splits(gpus: int) -> tuple[int, ...]:
        """On a pool of several nodes, a node can split each expert between its GPUs."""
        return (1, node) if model.moe and gpus % node == 0 and node < budget else (1,)

    sizes = [g for g in _powers_of_two(budget) if instance_memory_ok(model, pool, InstanceShape(g))]
    prefills = [InstanceShape(g, 1, split) for g in sizes for split in splits(g)]
    tps = list(_powers_of_two(min(MAX_TP, node)))
    shapes = [
        InstanceShape(g, tp, split)
        for g in sizes
        for tp in tps
        for split in splits(g)
        if tp <= g and instance_memory_ok(model, pool, InstanceShape(g, tp))
    ]
    for shape in shapes:
        yield Colocated(shape, budget // shape.gpus)
    for pre in prefills:
        for n_pre in range(1, budget // pre.gpus + 1):
            left = budget - n_pre * pre.gpus
            for shape in shapes:
                if shape.gpus <= left:
                    yield PrefillDecode(pre, n_pre, shape, left // shape.gpus)
    if model.moe is None:
        return
    pools = [
        (f, tp, split)
        for f in _powers_of_two(budget)
        for tp in tps
        for split in splits(f)
        if afd_memory_ok(model, pool, AttentionFFN(InstanceShape(1), 0, 1, tp, f, 3, tp))
    ]
    for pre in prefills:
        for n_pre in range(1, budget // pre.gpus + 1):
            left = budget - n_pre * pre.gpus
            for f, tp, split in pools:
                if left - f < tp:
                    continue
                for m in micro_batches:
                    yield AttentionFFN(pre, n_pre, (left - f) // tp, tp, f, m, tp, split)


SPINE_ROUNDS = 6


class Estimator:
    """Closed-form steady-state estimates. The decode side of a placement does
    not depend on its prefill side, so decode results are cached and shared."""

    def __init__(self, model: ModelSpec, pool: Pool, targets: Targets) -> None:
        self.model, self.pool, self.t = model, pool, targets
        self._decode: dict[Any, tuple[int, Breakdown] | None] = {}
        self._prefill: dict[Any, tuple[Breakdown, int]] = {}

    def _place(self, shape: InstanceShape, instances: int, offset: int = 0) -> Fleet:
        """Placement matters only to an instance that spans nodes, and only up
        to where it falls within a leaf."""
        pool = self.pool
        if pool.fabric is None or shape.gpus <= pool.gpus_per_node:
            return ALONE
        if pool.fabric.scattered:
            return Fleet(instances, offset)
        return Fleet(instances, offset % (pool.gpus_per_node * pool.fabric.nodes_per_leaf))

    def prefill_step(
        self, shape: InstanceShape, fleet: Fleet = ALONE, spine_busy: float = 0.0
    ) -> tuple[Breakdown, int]:
        """(iteration, prompts in it) when an instance packs as many prompts as
        fit in its token budget."""
        key = (shape, fleet, spine_busy)
        if key not in self._prefill:
            k = max(1, shape.max_tokens_per_iter // self.t.prompt)
            chunks = [(self.t.prompt, 0)] * k
            it = instance_iteration(
                self.model, self.pool, shape, 0, 0, chunks, fleet, spine_busy=spine_busy
            )
            self._prefill[key] = (it, k)
        return self._prefill[key]

    def _spine_busy(self, traffic: float) -> float:
        """Share of the spine that ``traffic`` bytes/s take, in steps of 2% so
        that decode results can be reused."""
        assert self.pool.net is not None
        busy = traffic / self.pool.net.spine_capacity() / self.pool.efficiency.link
        return min(round(busy * 50) / 50, 0.9)

    def _largest_batch(
        self, key: Any, max_batch: int, step: Callable[[int], Breakdown]
    ) -> tuple[int, Breakdown] | None:
        """Largest batch per instance whose step meets the TPOT target. Step
        time grows with batch, so bisection finds it."""
        if key in self._decode:
            return self._decode[key]
        limit = self.t.tpot_ms / 1e3
        found: tuple[int, Breakdown] | None = None
        if max_batch >= 1:
            top = step(max_batch)
            if top.total <= limit:
                found = (max_batch, top)
            else:
                lo, hi = 0, max_batch
                while hi - lo > max(1, lo // 100):
                    mid = (lo + hi) // 2
                    b = step(mid)
                    if b.total <= limit:
                        lo, found = mid, (mid, b)
                    else:
                        hi = mid
        self._decode[key] = found
        return found

    def estimate(self, dep: Deployment) -> Estimate | None:
        if isinstance(dep, Colocated):
            return self._colocated(dep)
        if not instance_memory_ok(self.model, self.pool, dep.prefill):
            return None
        return self._disaggregated(dep)

    def _colocated(self, dep: Colocated) -> Estimate | None:
        t, shape = self.t, dep.shape
        if not instance_memory_ok(self.model, self.pool, shape):
            return None
        # At steady state every decoded token is matched by prompt/output
        # prefill tokens in the same iteration.
        per_decode = t.prompt / t.output
        fleet = self._place(shape, dep.instances)
        cap = instance_kv_capacity(self.model, self.pool, shape) // (t.prompt + t.output)
        cap = min(cap, int(shape.max_tokens_per_iter / (1 + per_decode)))
        busy, found = 0.0, None
        for _ in range(SPINE_ROUNDS):

            def step(b: int, busy: float = busy) -> Breakdown:
                # The scheduler packs whole prompts, so some iterations carry one
                # more than others. A part of a prompt would look too cheap,
                # because attention costs more the further into it a token is.
                ctx, (whole, rest) = b * t.mean_context, divmod(b, t.output)
                fewer, more = (
                    instance_iteration(
                        self.model,
                        self.pool,
                        shape,
                        b,
                        ctx,
                        [(t.prompt, 0)] * n,
                        fleet,
                        spine_busy=busy,
                    )
                    for n in (whole, whole + 1)
                )
                return fewer.mixed(more, rest / t.output)

            found = self._largest_batch(("co", shape, fleet, busy), cap, step)
            if found is None:
                return None
            sent = found[1].spine_bytes / found[1].total
            if not sent:
                break
            busy = self._spine_busy((busy_traffic(self, busy) + (dep.instances - 1) * sent) / 2)
        assert found is not None
        b, br = found
        ttft = self.prefill_step(shape, fleet, busy)[0].total + br.total
        return self._finish(dep, b, br, ttft, t.busy_max * dep.instances * b / br.total)

    def _disaggregated(self, dep: PrefillDecode | AttentionFFN) -> Estimate | None:
        """The step depends on how much NIC time KV transfers take and how much
        of the spine the other instances take, and both depend on the step. A
        few rounds from an idle network settle it."""
        nic = prefill_sees = decode_sees = 0.0
        e = None
        n_p = dep.prefill_instances
        n_d = dep.decode_instances if isinstance(dep, PrefillDecode) else 1
        for _ in range(SPINE_ROUNDS):
            e = self._with_network(dep, nic, prefill_sees, decode_sees)
            if e is None or self.pool.fabric is None or dep.gpus <= self.pool.gpus_per_node:
                return e
            nic = min(math.ceil(e.link_utilisation["kv-transfer"] * 100) / 100, 0.9)
            sent_p, sent_d = e.spine_traffic
            if not sent_p + sent_d:
                return self._with_network(dep, nic, 0.0, 0.0)
            old_p, old_d = busy_traffic(self, prefill_sees), busy_traffic(self, decode_sees)
            prefill_sees = self._spine_busy((old_p + (n_p - 1) * sent_p + n_d * sent_d) / 2)
            decode_sees = self._spine_busy((old_d + n_p * sent_p + (n_d - 1) * sent_d) / 2)
        return e

    def _with_network(
        self,
        dep: PrefillDecode | AttentionFFN,
        nic_busy: float,
        prefill_sees: float,
        decode_sees: float,
    ) -> Estimate | None:
        t, model, pool = self.t, self.model, self.pool
        first_gpu = dep.prefill_instances * dep.prefill.gpus
        if isinstance(dep, PrefillDecode):
            shape = dep.decode
            if not instance_memory_ok(model, pool, shape):
                return None
            cap, n = instance_kv_capacity(model, pool, shape), dep.decode_instances
            fleet = self._place(shape, n, first_gpu)
            key: Any = ("pd", shape, fleet, nic_busy, decode_sees)

            def step(b: int) -> Breakdown:
                ctx = b * t.mean_context
                return instance_iteration(
                    model, pool, shape, b, ctx, (), fleet, nic_busy, decode_sees
                )
        else:
            if model.moe is None or not afd_memory_ok(model, pool, dep):
                return None
            cap, n = afd_attention_kv_capacity(model, pool, dep), dep.attention_instances
            group = InstanceShape(n * dep.attention_gpus + dep.ffn_gpus)
            key = (
                "afd",
                n,
                dep.attention_gpus,
                dep.attention_tp,
                dep.ffn_gpus,
                dep.ffn_tp,
                dep.micro_batches,
                self._place(group, 1, first_gpu),
                nic_busy,
                decode_sees,
            )

            def step(b: int) -> Breakdown:
                per_instance = [(b, b * t.mean_context)] * n
                return afd_step(model, pool, dep, per_instance, nic_busy, decode_sees)

        found = self._largest_batch(key, cap // (t.prompt + t.output), step)
        if found is None:
            return None
        b, br = found
        prefill = self._place(dep.prefill, dep.prefill_instances)
        it, k = self.prefill_step(dep.prefill, prefill, prefill_sees)
        per_request = it.total / k
        dst = dep.decode if isinstance(dep, PrefillDecode) else dep.attention_shape
        t_kv = kv_transfer_time(model, pool, dep, t.prompt, dep.prefill, dst)
        nics = min(dep.prefill_instances * dep.prefill.dp, n * dst.dp)
        limits = {
            "": n * b / br.total / t.output,
            "prefill-bound": dep.prefill_instances / per_request,
            "kv-link-bound": nics / t_kv,
        }
        reason = min(limits, key=lambda k: limits[k])
        rate = t.busy_max * limits[reason]
        links = {"kv-transfer": rate * t_kv / nics}
        if isinstance(dep, AttentionFFN):
            links["afd-dispatch"] = br.link_dispatch / br.total
            links["afd-combine"] = br.link_combine / br.total
        return self._finish(
            dep,
            b,
            br,
            it.total + t_kv + br.total,
            rate * t.output,
            prefill_busy=rate * per_request / dep.prefill_instances,
            links=links,
            reason=reason,
            spine_traffic=(
                rate * it.spine_bytes / k / dep.prefill_instances,
                br.spine_bytes / br.total,
            ),
        )

    def _finish(
        self,
        dep: Deployment,
        b: int,
        br: Breakdown,
        ttft: float,
        tokens: float,
        prefill_busy: float = 0.0,
        links: dict[str, float] | None = None,
        reason: str = "",
        spine_traffic: tuple[float, float] = (0.0, 0.0),
    ) -> Estimate | None:
        if ttft * 1e3 > self.t.ttft_ms:
            return None
        return Estimate(
            dep,
            b,
            br.total * 1e3,
            ttft * 1e3,
            tokens,
            tokens / dep.gpus,
            prefill_busy,
            stage_ms={k: v for k, v in br.as_dict().items() if k != "total_ms"},
            link_utilisation=links or {},
            reason=reason,
            spine_traffic=spine_traffic,
        )


def busy_traffic(e: Estimator, busy: float) -> float:
    """The traffic that ``_spine_busy`` turned into ``busy``."""
    assert e.pool.net is not None
    return busy * e.pool.net.spine_capacity() * e.pool.efficiency.link


@dataclass
class SearchResult:
    targets: Targets
    budget: int
    evaluated: int
    best: list[Estimate]
    best_per_kind: dict[str, Estimate]

    def as_dict(self) -> dict[str, Any]:
        return {
            "targets": self.targets.__dict__,
            "budget": self.budget,
            "evaluated": self.evaluated,
            "best": [e.as_dict() for e in self.best],
            "best_per_kind": {k: e.as_dict() for k, e in self.best_per_kind.items()},
        }


def search(
    model: ModelSpec,
    pool: Pool,
    budget: int | None,
    targets: Targets,
    top: int = 10,
    micro_batches: tuple[int, ...] = (2, 3, 4),
) -> SearchResult:
    """Rank placements by total tokens per second on the budget, so GPUs a
    placement leaves idle count against it."""
    budget = budget or pool.gpu_count
    estimator = Estimator(model, pool, targets)
    ests: list[Estimate] = []
    n = 0
    for dep in candidates(model, pool, budget, micro_batches):
        n += 1
        e = estimator.estimate(dep)
        if e is not None:
            ests.append(e)
    ests.sort(key=lambda e: e.tokens_per_s, reverse=True)
    per_kind: dict[str, Estimate] = {}
    for e in ests:
        per_kind.setdefault(e.deployment.kind, e)
    return SearchResult(targets, budget, n, ests[:top], per_kind)


def confirm(
    model: ModelSpec, pool: Pool, est: Estimate, targets: Targets, load: float, seed: int = 0
) -> dict[str, Any]:
    """Run an estimate's placement in the event simulator at ``load`` times its
    predicted capacity, long enough to fill the batch: arrivals span four
    request residence times and the second half of them is measured."""
    rate = est.tokens_per_s * load / targets.output
    residence = (est.ttft_ms + est.tpot_ms * targets.output) / 1e3
    n = max(50, math.ceil(4 * residence * rate))
    workload = Workload(
        rate, LengthDist("fixed", targets.prompt), LengthDist("fixed", targets.output), n, seed
    )
    r = simulate(
        model, pool, est.deployment, workload, max_requests_per_instance=est.batch_per_instance
    )
    r["kind"] = est.deployment.kind
    r["offered_tokens_per_s"] = rate * targets.output
    r["predicted_tokens_per_s"] = est.tokens_per_s
    r["predicted_tpot_ms"] = est.tpot_ms
    return r


# ---- the closed-form ratio from arXiv:2601.21351 ---------------------------------


def optimal_attention_ratio(
    *,
    alpha_a: float,
    beta_a: float,
    alpha_f: float,
    beta_f: float,
    alpha_c: float,
    beta_c: float,
    batch: float,
    token_load: float,
) -> dict[str, float]:
    """Optimal attention-to-FFN instance ratio r* for affine stage costs.

    Attention time t_A = alpha_a * T + beta_a over token load T; FFN time
    t_F = alpha_f * r * B + beta_f over the r attention instances' batch;
    communication t_C = alpha_c * B + beta_c. Throughput per instance is
    r B / ((r + 1) max(t_A, t_C, t_F)). The optimum is the largest of the
    boundary ratios where FFN becomes the bottleneck and the FFN-regime peak
    (arXiv:2601.21351 v1, Theorem 4.4).
    """
    t_a = alpha_a * token_load + beta_a
    t_c = alpha_c * batch + beta_c
    r_a = (t_a - beta_f) / (alpha_f * batch)
    r_c = (t_c - beta_f) / (alpha_f * batch)
    r_peak = math.sqrt(beta_f / (alpha_f * batch))
    r_star = max(r_a, r_c, r_peak)
    thr = r_star * batch / ((r_star + 1) * (alpha_f * r_star * batch + beta_f))
    return {"r_a": r_a, "r_c": r_c, "r_peak": r_peak, "r_star": r_star, "throughput": thr}

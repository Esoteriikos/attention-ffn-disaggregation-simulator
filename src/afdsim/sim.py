"""Discrete-event simulation of a request stream under one deployment.

Instances are SimPy processes that run iterations whose length comes from
the analytical model. Links are SimPy resources: a KV-cache transfer holds
the sender's and the receiver's NIC for its duration, so transfers queue.
Per-layer activation traffic of the AFD group is accounted as link busy
time (an event per layer per micro-batch would be hundreds of events per
decode step).
"""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import simpy

from afdsim import cost
from afdsim.deployments import (
    AttentionFFN,
    Colocated,
    Deployment,
    InstanceShape,
    PrefillDecode,
    afd_attention_kv_capacity,
    afd_memory_ok,
    afd_step,
    group_lanes,
    instance_iteration,
    instance_kv_capacity,
)
from afdsim.hardware import Pool
from afdsim.model import ModelSpec
from afdsim.workload import Request, Workload


@dataclass
class LinkStat:
    name: str
    busy: float = 0.0
    bytes: float = 0.0
    transfers: int = 0
    wait: float = 0.0  # time transfers spent queued for the link


@dataclass
class Metrics:
    requests: list[Request] = field(default_factory=list)
    gpu_busy: dict[str, float] = field(default_factory=dict)  # role -> busy GPU-seconds
    gpu_count: dict[str, int] = field(default_factory=dict)
    links: dict[str, LinkStat] = field(default_factory=dict)
    iterations: dict[str, int] = field(default_factory=dict)
    stage_time: dict[str, dict[str, float]] = field(default_factory=dict)

    def add_busy(self, role: str, seconds: float, gpus: int) -> None:
        self.gpu_busy[role] = self.gpu_busy.get(role, 0.0) + seconds * gpus
        self.iterations[role] = self.iterations.get(role, 0) + 1

    def add_stage(self, role: str, b: Any) -> None:
        st = self.stage_time.setdefault(
            role, {"attention": 0.0, "ffn": 0.0, "comm": 0.0, "total": 0.0, "n": 0.0}
        )
        st["attention"] += b.attention
        st["ffn"] += b.ffn
        st["comm"] += b.comm
        st["total"] += b.total
        st["n"] += 1

    def link(self, name: str) -> LinkStat:
        return self.links.setdefault(name, LinkStat(name))


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


class Scheduler:
    """Continuous batching state of one instance: waiting queue, running set,
    KV accounting. Shared by co-located, prefill, decode and AFD-attention
    instances."""

    def __init__(self, kv_capacity: int, max_requests: int) -> None:
        self.kv_capacity = kv_capacity
        self.max_requests = max_requests
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.kv_used = 0

    @property
    def load(self) -> int:
        return self.kv_used + sum(r.kv_tokens_reserved for r in self.waiting)

    def admit(self) -> list[Request]:
        """Move waiting requests into running while KV and batch limits allow."""
        admitted = []
        while self.waiting and len(self.running) < self.max_requests:
            r = self.waiting[0]
            need = r.kv_tokens_reserved
            if self.kv_used + need > self.kv_capacity:
                if not self.running and need > self.kv_capacity:
                    raise RuntimeError(
                        f"request {r.id} needs {need} KV tokens, instance holds {self.kv_capacity}"
                    )
                break
            self.waiting.popleft()
            self.running.append(r)
            self.kv_used += need
            admitted.append(r)
        return admitted

    def release(self, r: Request) -> None:
        self.running.remove(r)
        self.kv_used -= r.kv_tokens_reserved

    @property
    def idle(self) -> bool:
        return not self.running and not self.waiting


class Wakeable:
    def __init__(self, env: simpy.Environment) -> None:
        self.env = env
        self._wake = env.event()

    def wake(self) -> None:
        if not self._wake.triggered:
            self._wake.succeed()

    def sleep(self) -> simpy.Event:
        self._wake = self.env.event()
        return self._wake


class Simulation:
    def __init__(
        self,
        model: ModelSpec,
        pool: Pool,
        deployment: Deployment,
        workload: Workload,
        *,
        max_tokens_per_iter: int = 8192,
        max_requests_per_instance: int = 1024,
    ) -> None:
        self.model, self.pool, self.deployment, self.workload = model, pool, deployment, workload
        self.max_tokens_per_iter = max_tokens_per_iter
        self.max_requests = max_requests_per_instance
        self.env = simpy.Environment()
        self.metrics = Metrics()
        self.start_time = 0.0
        self.end_time = 0.0
        self._build()

    # ---- construction ----------------------------------------------------------

    def _build(self) -> None:
        d = self.deployment
        if d.gpus > self.pool.gpu_count:
            raise ValueError(f"deployment needs {d.gpus} GPUs, pool has {self.pool.gpu_count}")
        self.prefillers: list[CoInstance] = []
        self.decoders: list[CoInstance] = []
        self.afd: AFDGroup | None = None
        if isinstance(d, Colocated):
            self.mixed = [
                CoInstance(self, f"colocated-{i}", d.shape, "mixed") for i in range(d.instances)
            ]
            self.metrics.gpu_count["mixed"] = d.gpus
        elif isinstance(d, PrefillDecode):
            self.mixed = []
            self.prefillers = [
                CoInstance(self, f"prefill-{i}", d.prefill, "prefill")
                for i in range(d.prefill_instances)
            ]
            self.decoders = [
                CoInstance(self, f"decode-{i}", d.decode, "decode")
                for i in range(d.decode_instances)
            ]
            self.metrics.gpu_count["prefill"] = d.prefill.gpus * d.prefill_instances
            self.metrics.gpu_count["decode"] = d.decode.gpus * d.decode_instances
        elif isinstance(d, AttentionFFN):
            self.mixed = []
            if not afd_memory_ok(self.model, self.pool, d):
                raise ValueError("expert or attention weights do not fit the AFD GPUs")
            self.prefillers = [
                CoInstance(self, f"prefill-{i}", d.prefill, "prefill")
                for i in range(d.prefill_instances)
            ]
            self.afd = AFDGroup(self, d)
            self.metrics.gpu_count["prefill"] = d.prefill.gpus * d.prefill_instances
            self.metrics.gpu_count["attention"] = d.attention_instances * d.attention_gpus
            self.metrics.gpu_count["ffn"] = d.ffn_gpus
        else:
            raise TypeError(type(d))
        self.env.process(self._arrivals())

    # ---- arrivals ----------------------------------------------------------------

    def _arrivals(self):
        first = True
        for req in self.workload.requests():
            yield self.env.timeout(req.arrival - self.env.now)
            if first:
                self.start_time = self.env.now
                first = False
            self.metrics.requests.append(req)
            target = self._route(req)
            target.sched.waiting.append(req)
            target.wake()

    def _route(self, req: Request) -> CoInstance | AFDAttention:
        if self.mixed:
            return min(self.mixed, key=lambda i: i.sched.load)
        return min(self.prefillers, key=lambda i: i.sched.load)

    def decode_target(self, req: Request) -> CoInstance | AFDAttention:
        if self.afd is not None:
            return min(self.afd.attention, key=lambda a: a.sched.load)
        return min(self.decoders, key=lambda i: i.sched.load)

    # ---- KV transfer ------------------------------------------------------------

    def transfer_kv(self, req: Request, src: CoInstance, dst: CoInstance | AFDAttention):
        """Move a request's KV cache over the inter-node link, holding both NICs."""
        nbytes = cost.kv_transfer_bytes(self.model, req.prompt)
        link = self.pool.inter_node_link
        eff = self.pool.efficiency.link
        lanes_src = self.pool.nics_per_gpu * src.shape.gpus
        lanes_dst = self.pool.nics_per_gpu * dst.gpus
        t = link.transfer_time(nbytes, eff, min(lanes_src, lanes_dst))
        stat = self.metrics.link("kv-transfer")
        t0 = self.env.now
        with src.nic.request() as a, dst.nic.request() as b:
            yield a & b
            stat.wait += self.env.now - t0
            yield self.env.timeout(t)
        stat.busy += t
        stat.bytes += nbytes
        stat.transfers += 1
        dst.sched.waiting.append(req)
        dst.wake()

    # ---- run ---------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        self.env.run()
        self.end_time = self.env.now
        return self.report()

    def report(self) -> dict[str, Any]:
        reqs = self.metrics.requests
        done = [r for r in reqs if r.finished is not None]
        span = self.end_time - self.start_time if done else float("nan")
        out_tokens = sum(r.generated for r in done)
        ttft = [r.ttft * 1e3 for r in done]
        itl = [x * 1e3 for r in done if r.itls for x in r.itls]
        tpot = [
            (r.finished - r.first_token) / (r.generated - 1) * 1e3
            for r in done
            if r.generated > 1 and r.first_token is not None and r.finished is not None
        ]
        gpus = self.deployment.gpus
        busy = {
            role: (self.metrics.gpu_busy.get(role, 0.0) / (self.metrics.gpu_count[role] * span))
            for role in self.metrics.gpu_count
        }
        links = {}
        for name, st in self.metrics.links.items():
            links[name] = {
                "utilisation": st.busy / span if span else float("nan"),
                "GB": st.bytes / 1e9,
                "transfers": st.transfers,
                "mean_queue_wait_ms": (st.wait / st.transfers * 1e3) if st.transfers else 0.0,
            }
        stages = {
            role: {k: v / st["n"] * 1e3 for k, v in st.items() if k != "n"}
            for role, st in self.metrics.stage_time.items()
        }
        return {
            "deployment": self.deployment.describe(),
            "gpus": gpus,
            "requests": len(reqs),
            "completed": len(done),
            "sim_seconds": span,
            "output_tokens_per_s": out_tokens / span if span else float("nan"),
            "output_tokens_per_s_per_gpu": out_tokens / span / gpus if span else float("nan"),
            "requests_per_s": len(done) / span if span else float("nan"),
            "ttft_ms": {
                "mean": statistics.fmean(ttft) if ttft else float("nan"),
                "p50": _pct(ttft, 0.5),
                "p99": _pct(ttft, 0.99),
            },
            "itl_ms": {
                "mean": statistics.fmean(itl) if itl else float("nan"),
                "p50": _pct(itl, 0.5),
                "p99": _pct(itl, 0.99),
            },
            "tpot_ms_mean": statistics.fmean(tpot) if tpot else float("nan"),
            "gpu_busy": busy,
            "iteration_stage_ms": stages,
            "links": links,
        }


class CoInstance(Wakeable):
    """A co-located instance in one of three roles: mixed (prefill and decode
    together), prefill only, or decode only."""

    def __init__(self, sim: Simulation, name: str, shape: InstanceShape, role: str) -> None:
        super().__init__(sim.env)
        self.sim, self.name, self.shape, self.role = sim, name, shape, role
        cap = instance_kv_capacity(sim.model, sim.pool, shape)
        if cap <= 0:
            raise ValueError(f"{name}: weights do not leave room for KV cache on {shape}")
        self.sched = Scheduler(cap, sim.max_requests)
        self.nic = simpy.Resource(sim.env, capacity=1)
        self.gpus = shape.gpus
        sim.env.process(self.run())

    def run(self):
        env, sim, sched = self.env, self.sim, self.sched
        while True:
            sched.admit()
            if not sched.running:
                yield self.sleep()
                continue
            budget = sim.max_tokens_per_iter
            decode_ctx: list[int] = []
            chunks: list[tuple[int, int]] = []
            prefilling: list[tuple[Request, int]] = []
            decoding: list[Request] = []
            for r in sched.running:
                if r.prefilled < r.prompt:
                    chunk = min(r.prompt - r.prefilled, budget)
                    if chunk <= 0:
                        continue
                    chunks.append((chunk, r.prefilled))
                    prefilling.append((r, chunk))
                    budget -= chunk
                elif self.role != "prefill":
                    decode_ctx.append(r.context)
                    decoding.append(r)
                    budget -= 1
            if not chunks and not decoding:
                yield self.sleep()
                continue
            b = instance_iteration(sim.model, sim.pool, self.shape, decode_ctx, chunks)
            yield env.timeout(b.total)
            sim.metrics.add_busy(self.role, b.total, self.gpus)
            sim.metrics.add_stage(self.role, b)
            now = env.now
            for r, chunk in prefilling:
                r.prefilled += chunk
                if r.prefilled >= r.prompt:
                    if self.role == "prefill":
                        # The first token is produced by the prefill pass; the
                        # KV cache then moves to a decode instance.
                        r.emit_token(now)
                        sched.release(r)
                        dst = sim.decode_target(r)
                        env.process(sim.transfer_kv(r, self, dst))
                    else:
                        r.emit_token(now)
            for r in decoding:
                r.emit_token(now)
            for r in list(sched.running):
                if r.done:
                    sched.release(r)


class AFDAttention(Wakeable):
    """One attention instance of the AFD group: holds requests and KV cache.
    Its steps are driven by the group."""

    def __init__(self, sim: Simulation, name: str, cfg: AttentionFFN) -> None:
        super().__init__(sim.env)
        self.sim, self.name = sim, name
        self.shape = cfg.attention_shape
        self.gpus = cfg.attention_gpus
        cap = afd_attention_kv_capacity(sim.model, sim.pool, cfg)
        self.sched = Scheduler(cap, sim.max_requests)
        self.nic = simpy.Resource(sim.env, capacity=1)
        self.group: AFDGroup | None = None

    def wake(self) -> None:
        super().wake()
        if self.group is not None:
            self.group.wake()


class AFDGroup(Wakeable):
    """Attention instances stepping in lockstep with one FFN pool."""

    def __init__(self, sim: Simulation, cfg: AttentionFFN) -> None:
        super().__init__(sim.env)
        self.sim, self.cfg = sim, cfg
        self.attention = [
            AFDAttention(sim, f"attention-{i}", cfg) for i in range(cfg.attention_instances)
        ]
        for a in self.attention:
            a.group = self
        self.lanes = group_lanes(
            sim.pool, cfg.attention_instances * cfg.attention_gpus + cfg.ffn_gpus
        )
        sim.env.process(self.run())

    def run(self):
        env, sim, cfg = self.env, self.sim, self.cfg
        while True:
            per_instance = []
            decoding: list[Request] = []
            for a in self.attention:
                a.sched.admit()
                reqs = [r for r in a.sched.running if r.prefilled >= r.prompt]
                per_instance.append((len(reqs), float(sum(r.context for r in reqs))))
                decoding.extend(reqs)
            if not decoding:
                yield self.sleep()
                continue
            b = afd_step(sim.model, sim.pool, cfg, per_instance)
            yield env.timeout(b.total)
            n_a = cfg.attention_instances * cfg.attention_gpus
            sim.metrics.add_busy("attention", b.attention, n_a)
            sim.metrics.add_busy("ffn", b.ffn, cfg.ffn_gpus)
            sim.metrics.add_stage("afd-step", b)
            # the wall time of the step is what the GPUs are reserved for
            sim.metrics.gpu_busy["afd-wall"] = sim.metrics.gpu_busy.get("afd-wall", 0.0) + b.total
            d = sim.metrics.link("afd-dispatch")
            d.busy += b.link_dispatch
            d.bytes += b.bytes_dispatch
            d.transfers += 1
            c = sim.metrics.link("afd-combine")
            c.busy += b.link_combine
            c.bytes += b.bytes_combine
            c.transfers += 1
            now = env.now
            for r in decoding:
                r.emit_token(now)
            for a in self.attention:
                for r in list(a.sched.running):
                    if r.done:
                        a.sched.release(r)


def simulate(
    model: ModelSpec,
    pool: Pool,
    deployment: Deployment,
    workload: Workload,
    **kwargs: Any,
) -> dict[str, Any]:
    return Simulation(model, pool, deployment, workload, **kwargs).run()

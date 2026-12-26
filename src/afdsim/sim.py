"""Discrete-event simulation of a request stream under one deployment.

Instances are SimPy processes that run iterations whose length comes from
the analytical model. Links are SimPy resources: a KV-cache transfer holds
the NICs of one sending and one receiving rank, so transfers queue.
Per-layer activation traffic of the AFD group is accounted as link busy
time (an event per layer per micro-batch would be hundreds of events per
decode step).

An instance that fails loses its KV cache. Its requests go to another instance
and recompute their prompt and every token they had already produced. The expert
pool of an AFD group holds no request state, so when it fails the group stalls
and then carries on.
"""

from __future__ import annotations

import heapq
import statistics
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import simpy

from afdsim import cost
from afdsim.deployments import (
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
    group_lanes,
    instance_iteration,
    instance_kv_capacity,
    kv_transfer_time,
)
from afdsim.hardware import Pool
from afdsim.model import ModelSpec
from afdsim.workload import Request, Workload


@dataclass(frozen=True)
class Failure:
    """One instance is lost at ``at`` seconds and serves again ``down`` later."""

    role: str  # colocated, prefill, decode, attention or ffn
    index: int
    at: float
    down: float

    @classmethod
    def parse(cls, text: str) -> Failure:
        """``decode:0@30+60``: decode instance 0, at 30 s, for 60 s."""
        try:
            where, when = text.split("@")
            role, index = where.split(":")
            at, down = when.split("+")
            return cls(role, int(index), float(at), float(down))
        except ValueError:
            raise ValueError(f"{text!r} is not ROLE:INDEX@SECONDS+DOWN") from None


@dataclass
class LinkStat:
    name: str
    busy: float = 0.0
    bytes: float = 0.0
    transfers: int = 0
    wait: float = 0.0  # time transfers spent queued for the link
    lanes: int = 1  # independent senders the busy time is spread over


@dataclass
class Metrics:
    requests: list[Request] = field(default_factory=list)
    gpu_busy: dict[str, float] = field(default_factory=dict)  # role -> busy GPU-seconds
    gpu_count: dict[str, int] = field(default_factory=dict)
    links: dict[str, LinkStat] = field(default_factory=dict)
    iterations: dict[str, int] = field(default_factory=dict)
    stage_time: dict[str, dict[str, float]] = field(default_factory=dict)
    itl: list[tuple[float, int]] = field(default_factory=list)  # (gap, tokens with that gap)
    token_log: list[tuple[float, int]] = field(default_factory=list)  # (time, tokens emitted)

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


def _weighted_pct(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    k = np.searchsorted(cum, round(q * (cum[-1] - 1)), side="right")
    return float(values[order][min(k, len(order) - 1)])


class DecodeSet:
    """Requests that decode together, one token each per iteration.

    Members only matter when they join or finish, so an iteration costs time
    proportional to those, not to the batch.
    """

    def __init__(self, metrics: Metrics) -> None:
        self.metrics = metrics
        self.size = 0
        self.context = 0  # cached tokens over all members
        self._step = 0
        self._last = 0.0
        self._joined: list[Request] = []
        self._finish: list[tuple[int, int, Request]] = []

    def add(self, r: Request) -> None:
        self.size += 1
        self.context += r.prompt + r.generated
        self._joined.append(r)
        heapq.heappush(self._finish, (self._step + r.output - r.generated, r.id, r))

    def drain(self) -> list[Request]:
        """Drop every member, with the tokens each has produced."""
        joined = {r.id for r in self._joined}
        members = []
        for finish, _, r in self._finish:
            r.generated = r.output - (finish - self._step)
            if r.id not in joined:
                r.last_token = self._last
            members.append(r)
        self._joined.clear()
        self._finish.clear()
        self.size = self.context = 0
        return sorted(members, key=lambda r: r.id)

    def tick(self, now: float) -> list[Request]:
        """Every member emits a token at ``now``; returns those that finished."""
        self._step += 1
        for r in self._joined:
            assert r.last_token is not None
            self.metrics.itl.append((now - r.last_token, 1))
        old = self.size - len(self._joined)
        if old:
            self.metrics.itl.append((now - self._last, old))
        self.metrics.token_log.append((now, self.size))
        self._joined.clear()
        self._last = now
        self.context += self.size
        done = []
        while self._finish and self._finish[0][0] <= self._step:
            r = heapq.heappop(self._finish)[2]
            r.generated = r.output
            r.last_token = r.finished = now
            self.size -= 1
            self.context -= r.prompt + r.output
            done.append(r)
        return done


class Scheduler:
    """Continuous batching state of one instance: waiting queue, KV and batch
    accounting. Shared by co-located, prefill, decode and AFD-attention
    instances."""

    def __init__(self, kv_capacity: int, max_requests: int) -> None:
        self.kv_capacity = kv_capacity
        self.max_requests = max_requests
        self.waiting: deque[Request] = deque()
        self.running = 0
        self.kv_used = 0
        self.kv_waiting = 0

    @property
    def load(self) -> int:
        """KV tokens held plus those queued; routing sends work to the least loaded."""
        return self.kv_used + self.kv_waiting

    def enqueue(self, r: Request) -> None:
        self.waiting.append(r)
        self.kv_waiting += r.kv_tokens_reserved

    def admit(self) -> list[Request]:
        """Start waiting requests while KV and batch limits allow."""
        admitted = []
        while self.waiting and self.running < self.max_requests:
            r = self.waiting[0]
            need = r.kv_tokens_reserved
            if need > self.kv_capacity:
                raise RuntimeError(
                    f"request {r.id} needs {need} KV tokens, instance holds {self.kv_capacity}"
                )
            if self.kv_used + need > self.kv_capacity:
                break
            self.waiting.popleft()
            self.kv_waiting -= need
            self.running += 1
            self.kv_used += need
            admitted.append(r)
        return admitted

    def release(self, r: Request) -> None:
        self.running -= 1
        self.kv_used -= r.kv_tokens_reserved

    def drain(self) -> list[Request]:
        waiting = list(self.waiting)
        self.waiting.clear()
        self.running = self.kv_used = self.kv_waiting = 0
        return waiting


class Wakeable:
    def __init__(self, env: simpy.Environment) -> None:
        self.env = env
        self._wake = env.event()
        self.up = True
        self.life = 0  # goes up with every failure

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
        max_tokens_per_iter: int | None = None,
        max_requests_per_instance: int = 1_000_000,
        warmup: float = 0.5,
        failures: Sequence[Failure] = (),
    ) -> None:
        self.model, self.pool, self.deployment, self.workload = model, pool, deployment, workload
        self.max_tokens_per_iter = max_tokens_per_iter
        self.max_requests = max_requests_per_instance
        # The steady-state window is the arrival span after this fraction of it.
        self.warmup = warmup
        self.last_arrival = 0.0
        self.env = simpy.Environment()
        self.metrics = Metrics()
        self.start_time = 0.0
        self.end_time = 0.0
        # bytes/s that each running iteration sends over the spine
        self.spine_traffic: dict[str, float] = {}
        net = pool.net
        self.spine_capacity = net.spine_capacity() * pool.efficiency.link if net else 0.0
        self.restarts = 0
        self.recomputed_tokens = 0
        self._recovered = self.env.event()
        self._build()
        for f in failures:
            self.env.process(self._fail(f, self._target(f)))

    def spine_busy(self, name: str) -> float:
        """Share of the spine taken by everyone but ``name`` right now."""
        if not self.spine_traffic:
            return 0.0
        others = sum(v for k, v in self.spine_traffic.items() if k != name)
        return min(others / self.spine_capacity, 0.9)

    def iterate(self, name: str, b: Breakdown):
        """Let an iteration take its time, with its spine traffic visible."""
        if b.spine_bytes:
            self.spine_traffic[name] = b.spine_bytes / b.total
        try:
            yield self.env.timeout(b.total)
        finally:
            self.spine_traffic.pop(name, None)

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
                CoInstance(self, f"colocated-{i}", d.shape, "mixed", Fleet(offset=i * d.shape.gpus))
                for i in range(d.instances)
            ]
            self.metrics.gpu_count["mixed"] = d.gpus
        elif isinstance(d, PrefillDecode):
            self.mixed = []
            self.prefillers = self._prefill_pool(d)
            self.decoders = [
                CoInstance(
                    self,
                    f"decode-{i}",
                    d.decode,
                    "decode",
                    Fleet(offset=d.prefill_instances * d.prefill.gpus + i * d.decode.gpus),
                )
                for i in range(d.decode_instances)
            ]
            self.metrics.gpu_count["prefill"] = d.prefill.gpus * d.prefill_instances
            self.metrics.gpu_count["decode"] = d.decode.gpus * d.decode_instances
        elif isinstance(d, AttentionFFN):
            self.mixed = []
            if not afd_memory_ok(self.model, self.pool, d):
                raise ValueError("expert or attention weights do not fit the AFD GPUs")
            self.prefillers = self._prefill_pool(d)
            self.afd = AFDGroup(self, d)
            self.metrics.gpu_count["prefill"] = d.prefill.gpus * d.prefill_instances
            self.metrics.gpu_count["attention"] = d.attention_instances * d.attention_gpus
            self.metrics.gpu_count["ffn"] = d.ffn_gpus
        else:
            raise TypeError(type(d))
        self.env.process(self._arrivals())

    def _prefill_pool(self, d: PrefillDecode | AttentionFFN) -> list[CoInstance]:
        shape = d.prefill
        return [
            CoInstance(self, f"prefill-{i}", shape, "prefill", Fleet(offset=i * shape.gpus))
            for i in range(d.prefill_instances)
        ]

    # ---- arrivals ----------------------------------------------------------------

    def _arrivals(self):
        first = True
        for req in self.workload.requests():
            yield self.env.timeout(req.arrival - self.env.now)
            if first:
                self.start_time = self.env.now
                first = False
            self.metrics.requests.append(req)
            self.dispatch(req)
        self.last_arrival = self.env.now

    def dispatch(self, req: Request) -> None:
        """Send a request to the least loaded instance that can prefill it."""
        up = [i for i in self.mixed or self.prefillers if i.up]
        if not up:
            self.env.process(self._dispatch_later(req))
            return
        target = min(up, key=lambda i: i.sched.load)
        target.sched.enqueue(req)
        target.wake()

    def _dispatch_later(self, req: Request):
        yield self._recovered
        self.dispatch(req)

    def _decode_target(self) -> CoInstance | AFDAttention | None:
        pool = self.afd.attention if self.afd is not None else self.decoders
        up = [i for i in pool if i.up]
        return min(up, key=lambda i: i.sched.load) if up else None

    # ---- failures ----------------------------------------------------------------

    def _target(self, f: Failure) -> CoInstance | AFDAttention | AFDGroup:
        pools: dict[str, Sequence[CoInstance | AFDAttention | AFDGroup]] = {
            "colocated": self.mixed,
            "prefill": self.prefillers,
            "decode": self.decoders,
            "attention": self.afd.attention if self.afd else [],
            "ffn": [self.afd] if self.afd else [],
        }
        pool = pools.get(f.role, [])
        if not 0 <= f.index < len(pool):
            raise ValueError(f"no {f.role} instance {f.index} in {self.deployment.describe()}")
        if f.at < 0 or f.down <= 0:
            raise ValueError("a failure needs a time of 0 or later and a positive duration")
        return pool[f.index]

    def _fail(self, f: Failure, target: CoInstance | AFDAttention | AFDGroup):
        yield self.env.timeout(f.at)
        if not target.up:
            return
        target.up = False
        for r in target.lose():
            self.restart(r)
        yield self.env.timeout(f.down)
        target.up = True
        target.wake()
        recovered, self._recovered = self._recovered, self.env.event()
        recovered.succeed()

    def restart(self, r: Request) -> None:
        """Start again elsewhere a request whose KV cache is lost."""
        if r.prefilled:
            self.restarts += 1
            self.recomputed_tokens += r.prefilled + r.generated
        r.restart()
        self.dispatch(r)

    # ---- KV transfer ------------------------------------------------------------

    def transfer_kv(self, req: Request, src: CoInstance):
        """Move a request's KV cache, holding one rank's NICs at each end."""
        sent_by = src.life
        while (dst := self._decode_target()) is None:
            yield self._recovered
        lives = sent_by, dst.life
        t = kv_transfer_time(
            self.model, self.pool, self.deployment, req.prompt, src.shape, dst.shape
        )
        nbytes = cost.kv_transfer_bytes(self.model, req.prompt)
        # Counted at once so that routing sees transfers already on their way.
        dst.sched.kv_waiting += req.kv_tokens_reserved
        stat = self.metrics.link("kv-transfer")
        stat.lanes = sum(p.shape.dp for p in self.prefillers)
        t0 = self.env.now
        with src.nic.request() as a, dst.nic.request() as b:
            yield a & b
            stat.wait += self.env.now - t0
            yield self.env.timeout(t)
        stat.busy += t
        stat.bytes += nbytes
        stat.transfers += 1
        if (src.life, dst.life) == lives:
            dst.sched.waiting.append(req)
            dst.wake()
            return
        # One end was lost on the way, and the cache with it.
        if dst.life == lives[1]:
            dst.sched.kv_waiting -= req.kv_tokens_reserved
        self.restart(req)

    # ---- run ---------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        self.env.run()
        self.end_time = self.env.now
        return self.report()

    def report(self) -> dict[str, Any]:
        reqs = self.metrics.requests
        done = [r for r in reqs if r.finished is not None]
        span = self.end_time - self.start_time if done else float("nan")
        out_tokens = sum(r.emitted + r.generated for r in done)
        ttft = [r.ttft * 1e3 for r in done]
        itl_ms, itl_n = np.array(self.metrics.itl or [(np.nan, 1)]).T
        itl_ms = itl_ms * 1e3
        tpot = [
            (r.finished - r.first_token) / (r.emitted + r.generated - 1) * 1e3
            for r in done
            if r.emitted + r.generated > 1 and r.first_token is not None and r.finished is not None
        ]
        gpus = self.deployment.gpus
        w0 = self.start_time + self.warmup * (self.last_arrival - self.start_time)
        w1 = self.last_arrival
        in_window = sum(n for t, n in self.metrics.token_log if w0 < t <= w1)
        steady = in_window / (w1 - w0) if w1 > w0 else float("nan")
        busy = {
            role: (self.metrics.gpu_busy.get(role, 0.0) / (self.metrics.gpu_count[role] * span))
            for role in self.metrics.gpu_count
        }
        links = {}
        for name, st in self.metrics.links.items():
            links[name] = {
                "utilisation": st.busy / (span * st.lanes) if span else float("nan"),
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
            "steady_tokens_per_s": steady,
            "requests_per_s": len(done) / span if span else float("nan"),
            "ttft_ms": {
                "mean": statistics.fmean(ttft) if ttft else float("nan"),
                "p50": _pct(ttft, 0.5),
                "p99": _pct(ttft, 0.99),
            },
            "itl_ms": {
                "mean": float(np.average(itl_ms, weights=itl_n)),
                "p50": _weighted_pct(itl_ms, itl_n, 0.5),
                "p99": _weighted_pct(itl_ms, itl_n, 0.99),
            },
            "tpot_ms_mean": statistics.fmean(tpot) if tpot else float("nan"),
            "gpu_busy": busy,
            "iteration_stage_ms": stages,
            "links": links,
            "restarts": self.restarts,
            "recomputed_tokens": self.recomputed_tokens,
        }


class CoInstance(Wakeable):
    """A co-located instance in one of three roles: mixed (prefill and decode
    together), prefill only, or decode only."""

    def __init__(
        self, sim: Simulation, name: str, shape: InstanceShape, role: str, fleet: Fleet
    ) -> None:
        super().__init__(sim.env)
        self.fleet = fleet
        self.sim, self.name, self.shape, self.role = sim, name, shape, role
        cap = instance_kv_capacity(sim.model, sim.pool, shape)
        if cap <= 0:
            raise ValueError(f"{name}: weights do not leave room for KV cache on {shape}")
        self.sched = Scheduler(cap, sim.max_requests)
        self.nic = simpy.Resource(sim.env, capacity=self.shape.dp)
        self.gpus = shape.gpus
        self.prefilling: deque[Request] = deque()
        self.decoding = DecodeSet(sim.metrics)
        self.process = sim.env.process(self.run())

    def lose(self) -> list[Request]:
        """Fail: drop the running iteration and every request."""
        self.life += 1
        lost = [*self.decoding.drain(), *self.prefilling, *self.sched.drain()]
        self.prefilling.clear()
        self.process.interrupt()
        return lost

    def _take_chunks(self) -> list[tuple[Request, int]]:
        """Prompt tokens to process this iteration, in arrival order, within
        what the token budget leaves after decode."""
        limit = self.sim.max_tokens_per_iter or self.shape.max_tokens_per_iter
        budget = limit - self.decoding.size
        chunks = []
        for r in self.prefilling:
            if budget <= 0:
                break
            chunk = min(r.prompt - r.prefilled, budget)
            chunks.append((r, chunk))
            budget -= chunk
        return chunks

    def run(self):
        while True:
            try:
                yield from self._serve()
            except simpy.Interrupt:
                while not self.up:
                    yield self.sleep()

    def _serve(self):
        env, sim, sched, decoding = self.env, self.sim, self.sched, self.decoding
        while True:
            for r in sched.admit():
                if r.prefilled < r.prompt:
                    self.prefilling.append(r)
                else:
                    decoding.add(r)
            chunks = self._take_chunks()
            if not chunks and not decoding.size:
                yield self.sleep()
                continue
            b = instance_iteration(
                sim.model,
                sim.pool,
                self.shape,
                decoding.size,
                decoding.context,
                [(c, r.prefilled) for r, c in chunks],
                self.fleet,
                spine_busy=sim.spine_busy(self.name),
            )
            yield from sim.iterate(self.name, b)
            sim.metrics.add_busy(self.role, b.total, self.gpus)
            sim.metrics.add_stage(self.role, b)
            now = env.now
            if decoding.size:
                for r in decoding.tick(now):
                    sched.release(r)
            for r, chunk in chunks:
                r.prefilled += chunk
                if r.prefilled < r.prompt:
                    continue
                # The prefill pass produces the first token. Prompts finish in
                # queue order, so this one is at the head.
                self.prefilling.popleft()
                if r.first_token is None:
                    r.first_token = now
                else:  # after a failure the user waited since the last token
                    assert r.last_token is not None
                    sim.metrics.itl.append((now - r.last_token, 1))
                r.last_token = now
                r.generated = 1
                sim.metrics.token_log.append((now, 1))
                if r.output == 1:
                    r.finished = now
                    sched.release(r)
                elif self.role == "prefill":
                    sched.release(r)
                    env.process(sim.transfer_kv(r, self))
                else:
                    decoding.add(r)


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
        self.nic = simpy.Resource(sim.env, capacity=self.shape.dp)
        self.decoding = DecodeSet(sim.metrics)
        self.group: AFDGroup | None = None

    def lose(self) -> list[Request]:
        """Fail: the rest of the group finishes its step and carries on."""
        self.life += 1
        return [*self.decoding.drain(), *self.sched.drain()]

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
        self.process = sim.env.process(self.run())

    def lose(self) -> list[Request]:
        """The expert pool fails. It holds no requests, so only the step is lost."""
        self.process.interrupt()
        return []

    def run(self):
        while True:
            try:
                yield from self._serve()
            except simpy.Interrupt:
                while not self.up:
                    yield self.sleep()

    def _serve(self):
        env, sim, cfg = self.env, self.sim, self.cfg
        while True:
            for a in self.attention:
                for r in a.sched.admit():
                    a.decoding.add(r)
            per_instance = [(a.decoding.size, a.decoding.context) for a in self.attention]
            if not any(n for n, _ in per_instance):
                yield self.sleep()
                continue
            busy = sim.spine_busy("afd")
            b = afd_step(sim.model, sim.pool, cfg, per_instance, spine_busy=busy)
            yield from sim.iterate("afd", b)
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
            for a in self.attention:
                if a.decoding.size:
                    for r in a.decoding.tick(now):
                        a.sched.release(r)


def simulate(
    model: ModelSpec,
    pool: Pool,
    deployment: Deployment,
    workload: Workload,
    **kwargs: Any,
) -> dict[str, Any]:
    return Simulation(model, pool, deployment, workload, **kwargs).run()

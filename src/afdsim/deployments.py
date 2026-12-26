"""Deployment shapes and their per-iteration time.

Three deployments share the building blocks in :mod:`afdsim.cost`:

- ``Colocated``: instances of ``gpus`` GPUs that run whole layers. Attention is
  tensor-parallel over ``attention_tp`` GPUs and data-parallel over the rest;
  experts are spread over all GPUs of the instance (the DP-attention +
  EP-MoE layout of DeepSeek-style serving). Prefill and decode share the
  instance.
- ``PrefillDecode``: prefill instances and decode instances, both of the
  co-located shape, with the KV cache shipped once per request.
- ``AttentionFFN``: prefill instances as above, and a decode group of
  ``attention_instances`` attention instances (each ``attention_gpus`` wide,
  tensor-parallel) that exchange activations every MoE layer with a pool of
  ``ffn_gpus`` expert GPUs, pipelined over ``micro_batches`` micro-batches.
  Dense layers run on the attention side.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from afdsim import cost
from afdsim.hardware import LinkSpec, Pool
from afdsim.model import ModelSpec
from afdsim.network import Exchange, exchange_cost


@dataclass(frozen=True)
class InstanceShape:
    gpus: int
    attention_tp: int = 1
    ffn_tp: int = 1  # GPUs that split each expert between them

    def __post_init__(self) -> None:
        if self.gpus % self.ffn_tp:
            raise ValueError(f"ffn_tp {self.ffn_tp} must divide gpus {self.gpus}")
        if self.gpus % self.attention_tp:
            raise ValueError(f"attention_tp {self.attention_tp} must divide gpus {self.gpus}")

    @property
    def dp(self) -> int:
        return self.gpus // self.attention_tp

    @property
    def ep(self) -> int:
        """Expert-parallel groups: each holds its own share of the experts."""
        return self.gpus // self.ffn_tp

    @property
    def max_tokens_per_iter(self) -> int:
        """Token budget of one iteration. It grows with the data-parallel ranks
        so that a wide instance has work for each of them."""
        return max(8192, 1024 * self.dp)


@dataclass(frozen=True)
class Colocated:
    shape: InstanceShape
    instances: int

    kind: str = field(default="colocated", init=False)

    @property
    def gpus(self) -> int:
        return self.shape.gpus * self.instances

    def describe(self) -> str:
        return (
            f"colocated: {self.instances} x {self.shape.gpus} GPUs "
            f"(attention TP {self.shape.attention_tp}, EP {self.shape.ep}, "
            f"FFN TP {self.shape.ffn_tp})"
        )


@dataclass(frozen=True)
class PrefillDecode:
    prefill: InstanceShape
    prefill_instances: int
    decode: InstanceShape
    decode_instances: int

    kind: str = field(default="prefill-decode", init=False)

    @property
    def gpus(self) -> int:
        return self.prefill.gpus * self.prefill_instances + self.decode.gpus * self.decode_instances

    def describe(self) -> str:
        return (
            f"prefill-decode: {self.prefill_instances} x {self.prefill.gpus} prefill GPUs "
            f"(FFN TP {self.prefill.ffn_tp}), "
            f"{self.decode_instances} x {self.decode.gpus} decode GPUs "
            f"(attention TP {self.decode.attention_tp}, FFN TP {self.decode.ffn_tp})"
        )


@dataclass(frozen=True)
class AttentionFFN:
    prefill: InstanceShape
    prefill_instances: int
    attention_instances: int
    attention_gpus: int
    ffn_gpus: int
    micro_batches: int = 3
    attention_tp: int = 1
    ffn_tp: int = 1  # GPUs that split each expert between them

    kind: str = field(default="attention-ffn", init=False)

    def __post_init__(self) -> None:
        if self.attention_gpus % self.attention_tp:
            raise ValueError("attention_tp must divide attention_gpus")
        if self.ffn_gpus % self.ffn_tp:
            raise ValueError("ffn_tp must divide ffn_gpus")

    @property
    def gpus(self) -> int:
        return (
            self.prefill.gpus * self.prefill_instances
            + self.attention_instances * self.attention_gpus
            + self.ffn_gpus
        )

    @property
    def ffn_groups(self) -> int:
        """Expert-parallel groups: each holds its own share of the experts."""
        return self.ffn_gpus // self.ffn_tp

    @property
    def attention_shape(self) -> InstanceShape:
        return InstanceShape(gpus=self.attention_gpus, attention_tp=self.attention_tp)

    def describe(self) -> str:
        return (
            f"attention-ffn: {self.prefill_instances} x {self.prefill.gpus} prefill GPUs "
            f"(FFN TP {self.prefill.ffn_tp}), "
            f"{self.attention_instances} x {self.attention_gpus} attention GPUs "
            f"(TP {self.attention_tp}), {self.ffn_gpus} FFN GPUs (TP {self.ffn_tp}), "
            f"{self.micro_batches} micro-batches"
        )


Deployment = Colocated | PrefillDecode | AttentionFFN


@dataclass
class Breakdown:
    """Time of one iteration, in seconds.

    ``attention``, ``ffn`` and ``comm`` are the busy times of each stage.
    ``total`` is the wall time of the iteration. On a co-located instance the
    stages run one after another so total is their sum; in the AFD pipeline
    they overlap and total is set from the pipeline round.
    """

    attention: float = 0.0
    ffn: float = 0.0
    comm: float = 0.0
    total: float = 0.0
    link_dispatch: float = 0.0  # AFD only: link busy time, dispatch direction
    link_combine: float = 0.0  # AFD only: link busy time, combine direction
    bytes_dispatch: float = 0.0  # AFD only: bytes crossing per step
    bytes_combine: float = 0.0
    spine_bytes: float = 0.0  # sent from leaf switches up to the spine

    @property
    def overlap(self) -> float:
        """Stage time hidden by the pipeline (zero when stages are serial)."""
        return self.attention + self.ffn + self.comm - self.total

    def mixed(self, other: Breakdown, share: float) -> Breakdown:
        """The mean iteration when ``share`` of them are like ``other``."""
        mine, theirs = vars(self), vars(other)
        return Breakdown(**{k: v + share * (theirs[k] - v) for k, v in mine.items()})

    def as_dict(self) -> dict[str, float]:
        return {
            "total_ms": self.total * 1e3,
            "attention_ms": self.attention * 1e3,
            "ffn_ms": self.ffn * 1e3,
            "comm_ms": self.comm * 1e3,
            "overlap_ms": self.overlap * 1e3,
        }


# ---- helpers ------------------------------------------------------------------


@dataclass(frozen=True)
class Fleet:
    """Where the copies of an instance sit: side by side from GPU ``offset`` on.
    Times are the mean over the copies."""

    instances: int = 1
    offset: int = 0


ALONE = Fleet()


def exchange_times(
    pool: Pool,
    exchanges: Sequence[Exchange],
    out_bytes: float,
    back_bytes: float,
    hot: float,
    nic_busy: float,
    spine_busy: float,
) -> tuple[float, float, float, float]:
    """(dispatch, combine, busiest link with both running, bytes over the spine)
    for the bytes one sender spreads and gets back, as the mean over exchanges.
    ``nic_busy`` is the share of NIC time that KV transfers take and
    ``spine_busy`` the share of the spine that other instances take."""
    assert pool.net is not None
    link, scale = pool.inter_node_link, 1 / (pool.efficiency.link * (1 - nic_busy))
    total = [0.0] * 4
    for x in exchanges:
        c = exchange_cost(pool.net, x)
        latency = link.spine_latency if c.spine_share else link.latency
        out, back, both = c.times(out_bytes, back_bytes, hot, spine_busy)
        parts = (
            latency + out * scale,
            latency + back * scale,
            both * scale,
            c.spine_share * (out_bytes + back_bytes),
        )
        total = [t + p for t, p in zip(total, parts, strict=True)]
    out, back, both, spine = (t / len(exchanges) for t in total)
    return out, back, both, spine


def group_link(pool: Pool, gpus: int) -> LinkSpec:
    """The link a group of ``gpus`` GPUs talks over: NVLink inside one node,
    the inter-node link otherwise."""
    return pool.intra_node_link if gpus <= pool.gpus_per_node else pool.inter_node_link


def group_lanes(pool: Pool, gpus: int) -> int:
    return 1 if gpus <= pool.gpus_per_node else pool.nics_per_gpu


def kv_transfer_time(
    model: ModelSpec,
    pool: Pool,
    dep: Deployment,
    prompt: float,
    src: InstanceShape,
    dst: InstanceShape,
) -> float:
    """Seconds to move one request's KV cache between two instances.

    A request lives on one tensor-parallel group, so it can use only that
    group's NICs, however many GPUs the instance has. A deployment that fits
    in one node (an NVL72 rack counts as one) stays on the intra-node link.
    """
    lanes = min(src.attention_tp, dst.attention_tp) * group_lanes(pool, dep.gpus)
    return group_link(pool, dep.gpus).transfer_time(
        cost.kv_transfer_bytes(model, prompt), pool.efficiency.link, lanes
    )


def instance_iteration(
    model: ModelSpec,
    pool: Pool,
    shape: InstanceShape,
    decode_tokens: float = 0,
    decode_context: float = 0,
    prefill_chunks: Sequence[tuple[float, float]] = (),
    fleet: Fleet = ALONE,
    nic_busy: float = 0.0,
    spine_busy: float = 0.0,
) -> Breakdown:
    """Time of one iteration on a co-located instance.

    ``decode_tokens`` requests decode one token each over ``decode_context``
    cached tokens in total. Decode requests and prefill chunks are spread evenly over the DP ranks;
    the FFN sees every token of the instance across its EP GPUs.
    """
    gpu, eff, dtype = pool.gpu, pool.efficiency, model.weight_dtype
    dp, tp, ep = shape.dp, shape.attention_tp, shape.ep
    prefill_tokens = sum(c for c, _ in prefill_chunks)
    total_tokens = decode_tokens + prefill_tokens
    if total_tokens == 0:
        return Breakdown()

    # One batched pass: weights are read once, each decode request reads its
    # context, each chunk reads the prefix before it once.
    attended = decode_context + sum(c * d + cost.causal_attended(c) for c, d in prefill_chunks)
    cached = decode_context + sum(d for _, d in prefill_chunks)
    attention_time = cost.AttentionTimer(model, gpu, dtype, eff, tp)
    t_attn = attention_time(total_tokens / dp, attended / dp, cached / dp)
    link = group_link(pool, shape.gpus)
    t_tp = cost.tp_allreduce_time(model, total_tokens / dp, tp, link, eff)

    t_dense = 0.0
    if model.dense_layers:
        t_dense = cost.dense_ffn_layer(model, total_tokens / dp, tp=tp).time(gpu, dtype, eff)
    t_moe = t_ep = spine = 0.0
    if model.moe is not None and model.moe_layers:
        load = cost.busiest_expert_load(model.moe.experts, ep, eff.expert_skew)
        split = shape.ffn_tp
        experts = cost.moe_ffn_layer(model, total_tokens, ep=ep, tp=split, load=load)
        t_moe = cost.expert_time(experts, gpu, dtype, eff)
        if split > 1:
            ffn_link = group_link(pool, split)
            busiest = load * total_tokens
            t_moe = max(t_moe, cost.expert_tp_time(model, busiest, ep, split, ffn_link, eff))
        per_gpu = total_tokens / shape.gpus
        if pool.fabric is None or shape.gpus <= pool.gpus_per_node:
            t_ep = cost.ep_alltoall_time(model, per_gpu, ep, link, eff)
        elif ep > 1:
            starts = [fleet.offset + i * shape.gpus for i in range(fleet.instances)]
            exchanges = [Exchange(shape.gpus, ep, split, at, at) for at in starts]
            sent = cost.afd_layer_bytes(model, per_gpu, ep)
            t_out, t_back, _, spine = exchange_times(
                pool, exchanges, *sent, load, nic_busy, spine_busy
            )
            t_ep = t_out + t_back + eff.exchange_fixed_us * 1e-6

    L, Ld, Lm = model.layers, model.dense_layers, model.moe_layers
    attention = L * t_attn
    ffn = Ld * t_dense + Lm * t_moe
    comm = L * t_tp + Lm * t_ep
    return Breakdown(
        attention=attention,
        ffn=ffn,
        comm=comm,
        total=attention + ffn + comm,
        spine_bytes=Lm * spine,
    )


def afd_round_time(
    t_a: float,
    t_f: float,
    t_d: float,
    t_c: float,
    m: int,
    streaming: bool = False,
    shared: float = 0.0,
) -> float:
    """Per-layer time of the ping-pong pipeline with ``m`` micro-batches.

    Four stages in a loop (attention, dispatch link, FFN, combine link); each
    micro-batch must finish layer l before starting layer l+1. The round is
    bounded below by the busiest stage serving all m micro-batches and by the
    latency of one micro-batch around the loop. A streaming expert kernel
    overlaps the last three stages, so the loop pays only for the longest.
    ``shared`` is the time of a link that both directions cross.
    """
    remote = max(t_f, t_d, t_c) if streaming else t_f + t_d + t_c
    return max(m * max(t_a, t_f, t_d, t_c, shared), t_a + remote)


def afd_step(
    model: ModelSpec,
    pool: Pool,
    cfg: AttentionFFN,
    per_instance: Sequence[tuple[int, float]],
    nic_busy: float = 0.0,
    spine_busy: float = 0.0,
) -> Breakdown:
    """Time of one decode step of the AFD group.

    ``per_instance`` holds (requests, sum of contexts) for each attention
    instance. Returns the step time and how much of it each stage covers.
    """
    gpu, eff, dtype = pool.gpu, pool.efficiency, model.weight_dtype
    m = cfg.micro_batches
    tp, dp = cfg.attention_tp, cfg.attention_shape.dp
    total_tokens = sum(n for n, _ in per_instance)
    if total_tokens == 0:
        return Breakdown()
    n_a_gpus = cfg.attention_instances * cfg.attention_gpus
    group_gpus = n_a_gpus + cfg.ffn_gpus
    link = group_link(pool, group_gpus)
    lanes = group_lanes(pool, group_gpus)
    attn_link = group_link(pool, cfg.attention_tp)

    attention_time = cost.AttentionTimer(model, gpu, dtype, eff, tp)

    # Attention stage: the slowest attention instance, one micro-batch. Dense
    # layers run on the attention side with the whole batch at once.
    t_a = t_dense_layer = 0.0
    for n, ctx in set(per_instance):
        if n == 0:
            continue
        n, ctx = n / dp, ctx / dp
        reduce_mb = cost.tp_allreduce_time(model, n / m, tp, attn_link, eff)
        t_a = max(t_a, attention_time(n / m, ctx / m) + reduce_mb)
        if model.dense_layers:
            dense = cost.dense_ffn_layer(model, n, tp=tp).time(gpu, dtype, eff)
            reduce = cost.tp_allreduce_time(model, n, tp, attn_link, eff)
            t_dense_layer = max(t_dense_layer, attention_time(n, ctx) + dense + reduce)

    # FFN stage: all tokens of one micro-batch over the expert GPUs. The
    # exchange kernels run on these GPUs, one pair per micro-batch. Transfers
    # between GPUs that split an expert run alongside its compute, as in Step-3
    # (arXiv:2507.19427, Sec. 7.1).
    assert model.moe is not None
    groups, ffn_tp = cfg.ffn_groups, cfg.ffn_tp
    load = cost.busiest_expert_load(model.moe.experts, groups, eff.expert_skew)
    experts = cost.moe_ffn_layer(model, total_tokens / m, ep=groups, tp=ffn_tp, load=load)
    t_f = cost.expert_time(experts, gpu, dtype, eff) + eff.exchange_fixed_us * 1e-6
    if ffn_tp > 1:
        ffn_link = group_link(pool, ffn_tp)
        busiest = load * total_tokens / m
        t_f = max(t_f, cost.expert_tp_time(model, busiest, groups, ffn_tp, ffn_link, eff))

    # Link stage, each direction.
    shared = spine = 0.0
    if pool.fabric is None or group_gpus <= pool.gpus_per_node:
        t_d, t_c = cost.afd_link_time(
            model,
            total_tokens / m,
            attention_gpus=n_a_gpus,
            ffn_gpus=cfg.ffn_gpus,
            ffn_groups=groups,
            link=link,
            eff=eff,
            lanes=lanes,
        )
    else:
        # Dispatch and combine of different micro-batches run at once. They use
        # opposite directions of a NIC but can meet on an uplink.
        first = cfg.prefill_instances * cfg.prefill.gpus
        exchange = Exchange(n_a_gpus, groups, ffn_tp, first, first + n_a_gpus)
        sent = cost.afd_layer_bytes(model, total_tokens / m / n_a_gpus, groups)
        t_d, t_c, shared, spine = exchange_times(
            pool, [exchange], *sent, load, nic_busy, spine_busy
        )

    Lm, Ld = model.moe_layers, model.dense_layers
    round_t = afd_round_time(t_a, t_f, t_d, t_c, m, eff.streaming, shared)
    out_b, back_b = cost.afd_layer_bytes(model, total_tokens, cfg.ffn_groups)
    return Breakdown(
        attention=Lm * m * t_a + Ld * t_dense_layer,
        ffn=Lm * m * t_f,
        comm=Lm * m * max(t_d, t_c),
        total=Lm * round_t + Ld * t_dense_layer,
        link_dispatch=Lm * m * t_d,
        link_combine=Lm * m * t_c,
        bytes_dispatch=Lm * out_b,
        bytes_combine=Lm * back_b,
        spine_bytes=Lm * m * spine,
    )


def afd_memory_ok(model: ModelSpec, pool: Pool, cfg: AttentionFFN) -> bool:
    """Expert weights must fit on the FFN GPUs; attention weights on attention GPUs."""
    ffn = cost.weight_bytes_per_gpu(model, ep=cfg.ffn_gpus, attention=False, ffn=True)
    # dense layers live on the attention side, so subtract them from the FFN side
    dense = model.dense_ffn_params_per_layer * model.dense_layers * model.weight_bytes
    ffn -= dense
    attn = cost.weight_bytes_per_gpu(model, tp=cfg.attention_tp, attention=True, ffn=False)
    attn += dense / cfg.attention_tp
    limit = pool.gpu.memory_bytes * 0.9
    return ffn < limit and attn < limit


def afd_attention_kv_capacity(model: ModelSpec, pool: Pool, cfg: AttentionFFN) -> int:
    """KV tokens one attention instance can hold (all its DP ranks together)."""
    tp = cfg.attention_tp
    dense = model.dense_ffn_params_per_layer * model.dense_layers * model.weight_bytes
    weights = cost.weight_bytes_per_gpu(model, tp=tp, attention=True, ffn=False) + dense / tp
    free = pool.gpu.memory_bytes * 0.9 - weights
    return max(0, int(free / (model.kv_bytes_per_token / tp))) * cfg.attention_shape.dp


def instance_kv_capacity(model: ModelSpec, pool: Pool, shape: InstanceShape) -> int:
    """KV tokens one co-located instance can hold (all DP ranks together)."""
    per_gpu = cost.kv_capacity_tokens(model, pool.gpu, tp=shape.attention_tp, ep=shape.gpus)
    return per_gpu * shape.dp


def instance_memory_ok(model: ModelSpec, pool: Pool, shape: InstanceShape) -> bool:
    return cost.kv_capacity_tokens(model, pool.gpu, tp=shape.attention_tp, ep=shape.gpus) > 0

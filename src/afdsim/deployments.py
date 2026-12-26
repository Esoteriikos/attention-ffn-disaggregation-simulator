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


@dataclass(frozen=True)
class InstanceShape:
    gpus: int
    attention_tp: int = 1

    def __post_init__(self) -> None:
        if self.gpus % self.attention_tp:
            raise ValueError(f"attention_tp {self.attention_tp} must divide gpus {self.gpus}")

    @property
    def dp(self) -> int:
        return self.gpus // self.attention_tp

    @property
    def ep(self) -> int:
        return self.gpus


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
            f"(attention TP {self.shape.attention_tp}, EP {self.shape.ep})"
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
            f"prefill-decode: {self.prefill_instances} x {self.prefill.gpus} prefill GPUs, "
            f"{self.decode_instances} x {self.decode.gpus} decode GPUs "
            f"(decode attention TP {self.decode.attention_tp})"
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

    kind: str = field(default="attention-ffn", init=False)

    def __post_init__(self) -> None:
        if self.attention_gpus % self.attention_tp:
            raise ValueError("attention_tp must divide attention_gpus")

    @property
    def gpus(self) -> int:
        return (
            self.prefill.gpus * self.prefill_instances
            + self.attention_instances * self.attention_gpus
            + self.ffn_gpus
        )

    @property
    def attention_shape(self) -> InstanceShape:
        return InstanceShape(gpus=self.attention_gpus, attention_tp=self.attention_tp)

    def describe(self) -> str:
        return (
            f"attention-ffn: {self.prefill_instances} x {self.prefill.gpus} prefill GPUs, "
            f"{self.attention_instances} x {self.attention_gpus} attention GPUs "
            f"(TP {self.attention_tp}), {self.ffn_gpus} FFN GPUs, "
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

    @property
    def overlap(self) -> float:
        """Stage time hidden by the pipeline (zero when stages are serial)."""
        return self.attention + self.ffn + self.comm - self.total

    def as_dict(self) -> dict[str, float]:
        return {
            "total_ms": self.total * 1e3,
            "attention_ms": self.attention * 1e3,
            "ffn_ms": self.ffn * 1e3,
            "comm_ms": self.comm * 1e3,
            "overlap_ms": self.overlap * 1e3,
        }


# ---- helpers ------------------------------------------------------------------


def group_link(pool: Pool, gpus: int) -> LinkSpec:
    """The link a group of ``gpus`` GPUs talks over: NVLink inside one node,
    the inter-node link otherwise."""
    return pool.intra_node_link if gpus <= pool.gpus_per_node else pool.inter_node_link


def group_lanes(pool: Pool, gpus: int) -> int:
    return 1 if gpus <= pool.gpus_per_node else pool.nics_per_gpu


def _attention_cost(
    model: ModelSpec,
    tp: int,
    decode_tokens: float,
    decode_attended: float,
    prefill_chunks: Sequence[tuple[int, int]],
) -> cost.PartCost:
    """Attention PartCost of one layer, one GPU, for a mixed iteration.

    ``prefill_chunks`` are (chunk_tokens, tokens_already_prefilled) pairs; a
    chunk attends to everything before it plus itself, causally.
    """
    c = cost.PartCost()
    if decode_tokens:
        c = c + cost.attention_layer(model, decode_tokens, decode_attended, tp=tp)
    for chunk, done in prefill_chunks:
        attended = chunk * done + cost.causal_attended(chunk)
        c = c + cost.attention_layer(model, chunk, attended, tp=tp)
    return c


def instance_iteration(
    model: ModelSpec,
    pool: Pool,
    shape: InstanceShape,
    decode_ctx: Sequence[int] = (),
    prefill_chunks: Sequence[tuple[int, int]] = (),
) -> Breakdown:
    """Time of one iteration on a co-located instance.

    Decode requests and prefill chunks are spread evenly over the DP ranks;
    the FFN sees every token of the instance across its EP GPUs.
    """
    gpu, eff, dtype = pool.gpu, pool.efficiency, model.weight_dtype
    dp, tp, ep = shape.dp, shape.attention_tp, shape.ep
    decode_tokens = len(decode_ctx)
    prefill_tokens = sum(c for c, _ in prefill_chunks)
    total_tokens = decode_tokens + prefill_tokens
    if total_tokens == 0:
        return Breakdown()

    attn = _attention_cost(
        model,
        tp,
        decode_tokens / dp,
        sum(decode_ctx) / dp,
        [(c / dp, d) for c, d in prefill_chunks],
    )
    t_attn = attn.time(gpu, dtype, eff)
    link = group_link(pool, shape.gpus)
    t_tp = cost.tp_allreduce_time(model, total_tokens / dp, tp, link, eff)

    t_dense = 0.0
    if model.dense_layers:
        t_dense = cost.dense_ffn_layer(model, total_tokens / dp, tp=tp).time(gpu, dtype, eff)
    t_moe = t_ep = 0.0
    if model.moe_layers:
        t_moe = cost.moe_ffn_layer(model, total_tokens, ep=ep).time(gpu, dtype, eff)
        t_ep = cost.ep_alltoall_time(model, total_tokens / ep, ep, link, eff)

    L, Ld, Lm = model.layers, model.dense_layers, model.moe_layers
    attention = L * t_attn
    ffn = Ld * t_dense + Lm * t_moe
    comm = L * t_tp + Lm * t_ep
    return Breakdown(attention=attention, ffn=ffn, comm=comm, total=attention + ffn + comm)


def afd_round_time(t_a: float, t_f: float, t_d: float, t_c: float, m: int) -> float:
    """Per-layer time of the ping-pong pipeline with ``m`` micro-batches.

    Four stages in a loop (attention, dispatch link, FFN, combine link); each
    micro-batch must finish layer l before starting layer l+1. The round is
    bounded below by the busiest stage serving all m micro-batches and by the
    latency of one micro-batch around the loop.
    """
    return max(m * max(t_a, t_f, t_d, t_c), t_a + t_f + t_d + t_c)


def afd_step(
    model: ModelSpec,
    pool: Pool,
    cfg: AttentionFFN,
    per_instance: Sequence[tuple[int, float]],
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

    # Attention stage: the slowest attention instance, one micro-batch.
    t_a = 0.0
    for n, ctx in per_instance:
        if n == 0:
            continue
        c = cost.attention_layer(model, n / m / dp, ctx / m / dp, tp=tp)
        t = c.time(gpu, dtype, eff) + cost.tp_allreduce_time(model, n / m / dp, tp, attn_link, eff)
        t_a = max(t_a, t)

    # Dense layers run on the attention side with the whole batch at once.
    t_dense_layer = 0.0
    if model.dense_layers:
        for n, ctx in per_instance:
            if n == 0:
                continue
            c = cost.attention_layer(model, n / dp, ctx / dp, tp=tp) + cost.dense_ffn_layer(
                model, n / dp, tp=tp
            )
            t = c.time(gpu, dtype, eff) + cost.tp_allreduce_time(model, n / dp, tp, attn_link, eff)
            t_dense_layer = max(t_dense_layer, t)

    # FFN stage: all tokens of one micro-batch over the expert GPUs.
    t_f = cost.moe_ffn_layer(model, total_tokens / m, ep=cfg.ffn_gpus).time(gpu, dtype, eff)

    # Link stage, each direction.
    t_d, t_c = cost.afd_link_time(
        model,
        total_tokens / m,
        attention_gpus=n_a_gpus,
        ffn_gpus=cfg.ffn_gpus,
        ffn_groups=cfg.ffn_gpus,
        link=link,
        eff=eff,
        lanes=lanes,
    )

    Lm, Ld = model.moe_layers, model.dense_layers
    round_t = afd_round_time(t_a, t_f, t_d, t_c, m)
    out_b, back_b = cost.afd_layer_bytes(model, total_tokens, cfg.ffn_gpus)
    return Breakdown(
        attention=Lm * m * t_a + Ld * t_dense_layer,
        ffn=Lm * m * t_f,
        comm=Lm * m * max(t_d, t_c),
        total=Lm * round_t + Ld * t_dense_layer,
        link_dispatch=Lm * m * t_d,
        link_combine=Lm * m * t_c,
        bytes_dispatch=Lm * out_b,
        bytes_combine=Lm * back_b,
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
    per_gpu = cost.kv_capacity_tokens(model, pool.gpu, tp=shape.attention_tp, ep=shape.ep)
    return per_gpu * shape.dp


def instance_memory_ok(model: ModelSpec, pool: Pool, shape: InstanceShape) -> bool:
    return cost.kv_capacity_tokens(model, pool.gpu, tp=shape.attention_tp, ep=shape.ep) > 0

"""Analytical per-layer cost model.

Everything here is a closed form over a model, a GPU, and a batch. Times are
roofline: ``max(flops / (peak * mfu), bytes / (bandwidth * eff))``. Transfers
are ``latency + bytes / (bandwidth * eff * lanes)``.

Conventions
- ``tokens``: query tokens processed in the pass (decode: one per request;
  prefill: the prompt tokens).
- ``attended``: sum over query tokens of the number of cached tokens they
  attend to. Decode: sum of context lengths. Causal prefill of a prompt of
  length p: p * (p + 1) / 2.
- Routing is uniform over experts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from afdsim.hardware import Efficiency, GpuSpec, LinkSpec
from afdsim.model import ModelSpec


def causal_attended(prompt_tokens: int) -> float:
    return prompt_tokens * (prompt_tokens + 1) / 2


def expected_experts_hit(experts: int, top_k: int, tokens: float) -> float:
    """Expected number of distinct experts touched by ``tokens`` tokens.

    Each token picks ``top_k`` distinct experts uniformly; an expert is in a
    token's set with probability top_k / experts.
    """
    if tokens <= 0 or experts == 0:
        return 0.0
    p_miss = (1 - top_k / experts) ** tokens
    return experts * (1 - p_miss)


def expected_fanout(top_k: int, groups: int, experts: int | None = None) -> float:
    """Expected number of distinct expert groups (GPUs or nodes) a token's
    top_k experts fall into when experts are spread evenly over ``groups``.

    Exact when ``experts`` is given and divisible by ``groups``: a group of
    g = experts / groups experts is missed with probability
    C(E - g, k) / C(E, k). Otherwise the draws are treated as independent.
    """
    if groups <= 1:
        return 1.0
    if experts is not None and experts % groups == 0:
        g = experts // groups
        p_miss = math.comb(experts - g, top_k) / math.comb(experts, top_k)
        return groups * (1 - p_miss)
    return min(float(top_k), groups * (1 - (1 - 1 / groups) ** top_k))


@dataclass(frozen=True)
class PartCost:
    """FLOPs and bytes for one part of one layer on one GPU."""

    proj_flops: float = 0.0  # weight GEMMs
    core_flops: float = 0.0  # QK^T and PV
    weight_bytes: float = 0.0
    kv_bytes: float = 0.0  # KV read + write

    @property
    def flops(self) -> float:
        return self.proj_flops + self.core_flops

    @property
    def bytes(self) -> float:
        return self.weight_bytes + self.kv_bytes

    def compute_time(self, gpu: GpuSpec, dtype: str, eff: Efficiency) -> float:
        return self.flops / (gpu.tflops(dtype) * 1e12 * eff.mfu)

    def memory_time(self, gpu: GpuSpec, eff: Efficiency) -> float:
        return self.bytes / (gpu.memory_bandwidth * eff.memory)

    def time(self, gpu: GpuSpec, dtype: str, eff: Efficiency) -> float:
        return max(self.compute_time(gpu, dtype, eff), self.memory_time(gpu, eff))

    def __add__(self, other: PartCost) -> PartCost:
        return PartCost(
            self.proj_flops + other.proj_flops,
            self.core_flops + other.core_flops,
            self.weight_bytes + other.weight_bytes,
            self.kv_bytes + other.kv_bytes,
        )

    def scaled(self, k: float) -> PartCost:
        return PartCost(
            self.proj_flops * k, self.core_flops * k, self.weight_bytes * k, self.kv_bytes * k
        )


# ---- per-layer parts ----------------------------------------------------------


def attention_layer(
    model: ModelSpec,
    tokens: float,
    attended: float,
    *,
    tp: int = 1,
    write_kv: bool = True,
    cached_read: float | None = None,
) -> PartCost:
    """One attention layer on one GPU of a tensor-parallel group of ``tp``.

    ``cached_read`` is how many cached tokens are read from HBM. In decode each
    request reads its own context once, so it equals ``attended``. In prefill
    all tokens of a chunk share one read of the prefix before it, while the
    attention arithmetic is still done per token pair.

    Projections and the attention core are split over heads, so both FLOPs
    and KV bytes divide by tp. Weights are also sharded.
    """
    a = model.attention
    read = attended if cached_read is None else cached_read
    proj = 2 * tokens * model.attention_params_per_layer / tp
    core = a.core_flops_per_token_per_ctx * attended / tp
    kv_per_tok = model.kv_bytes_per_token_per_layer
    kv = read * kv_per_tok / tp
    if write_kv:
        kv += tokens * kv_per_tok / tp
    weights = model.attention_params_per_layer * model.weight_bytes / tp
    return PartCost(proj_flops=proj, core_flops=core, weight_bytes=weights, kv_bytes=kv)


class AttentionTimer:
    """Attention time of one layer as a function of tokens and context.

    The costs are linear, so a few probes of :func:`attention_layer` give the
    coefficients once and each evaluation is a handful of operations.
    """

    def __init__(self, model: ModelSpec, gpu: GpuSpec, dtype: str, eff: Efficiency, tp: int = 1):
        flops_rate = gpu.tflops(dtype) * 1e12 * eff.mfu
        bytes_rate = gpu.memory_bandwidth * eff.memory
        token = attention_layer(model, 1, 0, tp=tp, cached_read=0)
        pair = attention_layer(model, 0, 1, tp=tp, cached_read=1)
        self.projection = token.proj_flops / flops_rate
        self.core = pair.core_flops / flops_rate
        self.cached = pair.kv_bytes / bytes_rate
        self.written = token.kv_bytes / bytes_rate
        self.weights = token.weight_bytes / bytes_rate
        self.fixed = eff.attention_fixed_us * 1e-6
        self.additive = eff.additive

    def auxiliary(self, tokens: float) -> float:
        """Projections and fixed work: everything but reading and using the cache."""
        return max(self.projection * tokens, self.weights) + self.fixed

    def __call__(self, tokens: float, attended: float, cached: float | None = None) -> float:
        if tokens <= 0:
            return 0.0
        core = self.core * attended
        kv = self.cached * (attended if cached is None else cached) + self.written * tokens
        if self.additive:
            return max(core, kv) + self.auxiliary(tokens)
        return max(core + self.projection * tokens, kv + self.weights) + self.fixed


def busiest_expert_load(experts: int, gpus: int, skew: float) -> float:
    """Load of the busiest expert GPU over the mean.

    Experts are dealt out g = experts / gpus to a GPU without replacement, so
    a GPU's mean popularity has spread skew / sqrt(g) * sqrt((E - g) / (E - 1)).
    The largest of n normal draws is about the (n - 3/8) / (n + 1/4) quantile
    (Blom's approximation). Fewer experts per GPU and more GPUs both raise it.
    """
    if gpus <= 1 or skew == 0:
        return 1.0
    g = experts / gpus
    spread = skew * math.sqrt((experts - g) / (experts - 1) / g)
    return 1.0 + spread * NormalDist().inv_cdf((gpus - 0.375) / (gpus + 0.25))


def expert_time(part: PartCost, gpu: GpuSpec, dtype: str, eff: Efficiency) -> float:
    """Time of a grouped expert GEMM: weight reads and compute."""
    compute = part.flops / (gpu.tflops(dtype) * 1e12 * (eff.expert_mfu or eff.mfu))
    memory = part.memory_time(gpu, eff)
    return compute + memory if eff.additive else max(compute, memory)


def dense_ffn_layer(model: ModelSpec, tokens: float, *, tp: int = 1) -> PartCost:
    params = model.dense_ffn_params_per_layer
    return PartCost(
        proj_flops=2 * tokens * params / tp, weight_bytes=params * model.weight_bytes / tp
    )


def moe_ffn_layer(
    model: ModelSpec, tokens: float, *, ep: int = 1, tp: int = 1, load: float = 1.0
) -> PartCost:
    """One MoE layer on one GPU of an expert-parallel group of ``ep`` GPUs.

    Routed experts are spread evenly over the ep GPUs (each holds E/ep, further
    sharded over tp). Every GPU reads only the experts that at least one token
    hit. The shared expert is replicated on every GPU and processes the tokens
    that land there (tokens / ep). ``load`` is the busiest GPU's share of routed
    tokens over the mean; the shared expert sees every token, so it stays even.
    """
    moe = model.moe
    assert moe is not None
    hidden = model.hidden
    local_experts = moe.experts / ep
    token_experts = load * tokens * moe.top_k / ep  # (token, expert) pairs on this GPU
    routed_flops = 2 * token_experts * moe.expert_params(hidden) / tp
    hit = expected_experts_hit(moe.experts, moe.top_k, tokens) * (local_experts / moe.experts)
    routed_bytes = hit * moe.expert_params(hidden) * model.weight_bytes / tp
    shared_flops = 2 * (tokens / ep) * moe.shared_params(hidden) / tp
    shared_bytes = moe.shared_params(hidden) * model.weight_bytes / tp
    return PartCost(
        proj_flops=routed_flops + shared_flops, weight_bytes=routed_bytes + shared_bytes
    )


def ffn_layer(model: ModelSpec, layer: int, tokens: float, *, ep: int = 1, tp: int = 1) -> PartCost:
    if model.is_moe_layer(layer):
        return moe_ffn_layer(model, tokens, ep=ep, tp=tp)
    return dense_ffn_layer(model, tokens, tp=tp)


# ---- transfer sizes ---------------------------------------------------------


def kv_transfer_bytes(model: ModelSpec, prompt_tokens: float) -> float:
    """KV cache of one request crossing a prefill-decode boundary."""
    return prompt_tokens * model.kv_bytes_per_token


def dispatch_bytes_per_element(model: ModelSpec) -> float:
    """Bytes per hidden element on the attention-to-FFN leg. FP8 models
    dispatch quantised activations (1 byte), as Step-3 and MegaScale do."""
    return 1.0 if model.weight_dtype in ("fp8", "int8") else model.act_bytes


def combine_bytes_per_element(model: ModelSpec) -> float:
    """Bytes per hidden element on the FFN-to-attention leg (BF16 partials)."""
    return model.act_bytes


def afd_layer_bytes(model: ModelSpec, tokens: float, ffn_groups: int) -> tuple[float, float]:
    """(dispatch, combine) bytes for one MoE layer, one micro-batch, all
    attention instances together, crossing to ``ffn_groups`` FFN groups.

    A token goes to every FFN group that holds one of its top_k experts and
    comes back from each with a partial sum.
    """
    moe = model.moe
    assert moe is not None
    fanout = expected_fanout(moe.top_k, ffn_groups, moe.experts)
    elems = tokens * fanout * model.hidden
    return elems * dispatch_bytes_per_element(model), elems * combine_bytes_per_element(model)


def ep_alltoall_time(
    model: ModelSpec, tokens_per_gpu: float, ep: int, link: LinkSpec, eff: Efficiency
) -> float:
    """Dispatch plus combine inside a co-located EP group of ``ep`` GPUs on
    one link type. Each GPU sends the share of its tokens whose experts live
    elsewhere; both directions are counted."""
    if ep <= 1 or model.moe is None:
        return 0.0
    fanout = expected_fanout(model.moe.top_k, ep, model.moe.experts)
    leaving = fanout * (ep - 1) / ep  # groups hit that are not this GPU
    load = busiest_expert_load(model.moe.experts, ep, eff.expert_skew)
    elems = tokens_per_gpu * load * leaving * model.hidden
    out = elems * dispatch_bytes_per_element(model)
    back = elems * combine_bytes_per_element(model)
    wire = link.transfer_time(out, eff.link) + link.transfer_time(back, eff.link)
    return wire + eff.exchange_fixed_us * 1e-6


def tp_allreduce_time(
    model: ModelSpec, tokens: float, tp: int, link: LinkSpec, eff: Efficiency, count: int = 2
) -> float:
    """``count`` ring all-reduces of a tokens x hidden activation over tp GPUs."""
    if tp <= 1:
        return 0.0
    nbytes = tokens * model.hidden * model.act_bytes
    per = 2 * (tp - 1) / tp * nbytes
    return count * link.transfer_time(per, eff.link)


def expert_tp_time(
    model: ModelSpec, tokens: float, groups: int, tp: int, link: LinkSpec, eff: Efficiency
) -> float:
    """All-gather of the inputs and reduce-scatter of the outputs inside a
    group of ``tp`` GPUs that split each expert. The first fills the receive
    side of each GPU's link and the second the send side, so they overlap."""
    out, back = afd_layer_bytes(model, tokens / groups, groups)
    share = (tp - 1) / tp
    return max(
        link.transfer_time(out * share, eff.link), link.transfer_time(back * share, eff.link)
    )


def afd_link_time(
    model: ModelSpec,
    tokens: float,
    *,
    attention_gpus: int,
    ffn_gpus: int,
    ffn_groups: int,
    link: LinkSpec,
    eff: Efficiency,
    lanes: int = 1,
) -> tuple[float, float]:
    """(dispatch, combine) time for one MoE layer, one micro-batch.

    Each side's time is bytes per GPU over that GPU's lanes; the slower side
    bounds the transfer (MegaScale-Infer, arXiv:2504.02263, Eq. 6).
    """
    out, back = afd_layer_bytes(model, tokens, ffn_groups)
    assert model.moe is not None
    load = busiest_expert_load(model.moe.experts, ffn_groups, eff.expert_skew)
    per_a_out = out / attention_gpus
    per_f_in = load * out / ffn_gpus
    dispatch = max(
        link.transfer_time(per_a_out, eff.link, lanes),
        link.transfer_time(per_f_in, eff.link, lanes),
    )
    per_f_out = load * back / ffn_gpus
    per_a_in = back / attention_gpus
    combine = max(
        link.transfer_time(per_f_out, eff.link, lanes),
        link.transfer_time(per_a_in, eff.link, lanes),
    )
    return dispatch, combine


# ---- memory --------------------------------------------------------------------


def weight_bytes_per_gpu(
    model: ModelSpec, *, tp: int = 1, ep: int = 1, attention: bool = True, ffn: bool = True
) -> float:
    total = 0.0
    if attention:
        total += model.attention_weight_bytes / tp
        total += model.embedding_params * model.weight_bytes / tp
    if ffn:
        dense = model.dense_ffn_params_per_layer * model.dense_layers * model.weight_bytes
        total += dense / tp
        if model.moe:
            routed = model.moe.experts * model.moe.expert_params(model.hidden)
            shared = model.moe.shared_params(model.hidden)
            total += (routed / ep + shared) * model.moe_layers * model.weight_bytes / tp
    return total


def kv_capacity_tokens(
    model: ModelSpec, gpu: GpuSpec, *, tp: int = 1, ep: int = 1, reserve_frac: float = 0.1
) -> int:
    """Tokens of KV cache that fit on one GPU after weights and a reserve
    (activations, CUDA graphs, fragmentation)."""
    free = gpu.memory_bytes * (1 - reserve_frac) - weight_bytes_per_gpu(model, tp=tp, ep=ep)
    per_token = model.kv_bytes_per_token / tp
    return max(0, int(free / per_token))

"""Default deployments for a model on a pool, sized from memory feasibility,
and parsing of deployment strings given on the command line."""

from __future__ import annotations

from afdsim import cost
from afdsim.deployments import (
    AttentionFFN,
    Colocated,
    Deployment,
    InstanceShape,
    PrefillDecode,
    afd_memory_ok,
    instance_memory_ok,
)
from afdsim.hardware import Pool
from afdsim.model import ModelSpec


def _powers_of_two(limit: int):
    g = 1
    while g <= limit:
        yield g
        g *= 2


def min_instance_gpus(model: ModelSpec, pool: Pool, min_kv_tokens: int = 32_768) -> int:
    """Smallest power-of-two instance that holds the weights plus
    ``min_kv_tokens`` of KV cache."""
    for g in _powers_of_two(pool.gpu_count):
        shape = InstanceShape(g, 1)
        if instance_memory_ok(model, pool, shape):
            per_gpu = cost.kv_capacity_tokens(model, pool.gpu, tp=1, ep=g)
            if per_gpu * g >= min_kv_tokens:
                return g
    raise ValueError(f"{model.name} does not fit on {pool.gpu_count} x {pool.gpu.name}")


def min_ffn_gpus(model: ModelSpec, pool: Pool) -> int:
    """Smallest power-of-two expert pool whose GPUs hold their experts."""
    for g in _powers_of_two(pool.gpu_count):
        cfg = AttentionFFN(InstanceShape(1), 0, 1, 1, g)
        if afd_memory_ok(model, pool, cfg):
            return g
    raise ValueError("experts do not fit")


def default_trio(
    model: ModelSpec, pool: Pool, budget: int | None = None, micro_batches: int = 3
) -> list[Deployment]:
    """Co-located, prefill-decode and attention-FFN deployments on the same
    GPU budget (default: the whole pool)."""
    budget = budget or pool.gpu_count
    g = min_instance_gpus(model, pool)
    if budget < 2 * g:
        raise ValueError(f"budget {budget} is below two minimal instances of {g} GPUs")
    colocated = Colocated(InstanceShape(g, 1), budget // g)
    pd = PrefillDecode(InstanceShape(g, 1), 1, InstanceShape(g, 1), (budget - g) // g)
    ffn = min_ffn_gpus(model, pool)
    attention = budget - g - ffn
    if attention < 1:
        raise ValueError("budget leaves no attention GPUs for the AFD deployment")
    afd = AttentionFFN(
        prefill=InstanceShape(g, 1),
        prefill_instances=1,
        attention_instances=attention,
        attention_gpus=1,
        ffn_gpus=ffn,
        micro_batches=micro_batches,
    )
    return [colocated, pd, afd]


def parse_deployment(text: str) -> Deployment:
    """Parse ``kind:key=value,...``.

    colocated:gpus=16,tp=1,instances=2
    pd:prefill_gpus=16,prefill_tp=1,prefill=1,decode_gpus=16,decode_tp=1,decode=2
    afd:prefill_gpus=16,prefill=1,attention=4,attention_gpus=4,attention_tp=1,ffn=16,m=3
    """
    kind, _, rest = text.partition(":")
    kv: dict[str, int] = {}
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        kv[k.strip()] = int(v)
    kind = kind.strip().lower()
    if kind in ("colocated", "co", "c"):
        return Colocated(InstanceShape(kv.get("gpus", 8), kv.get("tp", 1)), kv.get("instances", 1))
    if kind in ("pd", "prefill-decode"):
        return PrefillDecode(
            InstanceShape(kv.get("prefill_gpus", 8), kv.get("prefill_tp", 1)),
            kv.get("prefill", 1),
            InstanceShape(kv.get("decode_gpus", 8), kv.get("decode_tp", 1)),
            kv.get("decode", 1),
        )
    if kind in ("afd", "attention-ffn"):
        return AttentionFFN(
            prefill=InstanceShape(kv.get("prefill_gpus", 8), kv.get("prefill_tp", 1)),
            prefill_instances=kv.get("prefill", 1),
            attention_instances=kv.get("attention", 1),
            attention_gpus=kv.get("attention_gpus", 1),
            ffn_gpus=kv.get("ffn", 8),
            micro_batches=kv.get("m", 3),
            attention_tp=kv.get("attention_tp", 1),
            ffn_tp=kv.get("ffn_tp", 1),
        )
    raise ValueError(f"unknown deployment kind {kind!r}; use colocated, pd or afd")

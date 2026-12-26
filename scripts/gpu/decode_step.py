"""Time real decode layers, co-located and attention-FFN, on the same GPUs.

The layers have the shapes of a model preset and random weights: grouped-query
attention over a filled KV cache, then a mixture of experts whose tokens cross the
network with NCCL. Both layouts run the same kernels, so their ratio is the gain or
loss from splitting. Run one process per GPU:

    torchrun --nnodes 2 --nproc-per-node 8 --node-rank $RANK \
        --rdzv-backend c10d --rdzv-endpoint $HOST:29500 \
        scripts/gpu/decode_step.py --hardware h100-ib --model qwen3-30b-a3b \
        --out results/gpu-decode-step.json

A token goes once to each GPU that holds any of its experts and a partial sum comes
back. Which experts it needs is drawn before the clock starts, so buffer sizes are
known on both sides, as they are in engines that send into preallocated buffers.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from afdsim.deployments import AttentionFFN, InstanceShape, afd_step, instance_iteration
from afdsim.hardware import Pool, resolve_pool
from afdsim.model import ModelSpec, resolve_model

DTYPE = torch.bfloat16


class Attention:
    """Decode attention of one GPU: ``batch`` requests with ``context`` cached tokens."""

    def __init__(self, m: ModelSpec, batch: int, context: int, device: torch.device) -> None:
        a = m.attention
        self.heads, self.head_dim, self.repeat = a.heads, a.head_dim, a.heads // a.kv_heads
        inner = a.heads * a.head_dim
        kv = a.kv_heads * a.head_dim

        def normal(*shape: int) -> Tensor:
            return torch.randn(shape, dtype=DTYPE, device=device) * 0.02

        self.q, self.kv, self.o = (
            normal(m.hidden, inner),
            normal(m.hidden, 2 * kv),
            normal(inner, m.hidden),
        )
        self.keys = normal(batch, a.kv_heads, context, a.head_dim)
        self.values = normal(batch, a.kv_heads, context, a.head_dim)

    def __call__(self, x: Tensor, rows: slice) -> Tensor:
        """``x`` is [requests, hidden]; ``rows`` says which requests they are."""
        n = len(x)
        h = F.rms_norm(x, x.shape[-1:])
        q = (h @ self.q).view(n, self.heads, 1, self.head_dim)
        k, v = (h @ self.kv).view(n, -1, 2, self.head_dim).unbind(2)
        # The new key and value take the last slot of the cache.
        self.keys[rows, :, -1], self.values[rows, :, -1] = k, v
        keys = self.keys[rows].repeat_interleave(self.repeat, 1)
        values = self.values[rows].repeat_interleave(self.repeat, 1)
        out = F.scaled_dot_product_attention(q, keys, values)
        return x + out.reshape(n, -1) @ self.o


class Experts:
    """The experts of one GPU, each a gated two-layer network."""

    def __init__(self, m: ModelSpec, count: int, device: torch.device) -> None:
        assert m.moe is not None
        shape = (count, m.hidden, m.moe.expert_intermediate)
        self.up, self.gate = (
            torch.randn(shape, dtype=DTYPE, device=device) * 0.02 for _ in range(2)
        )
        self.down = self.up.transpose(1, 2).contiguous()

    def __call__(self, x: Tensor, token: Tensor, slot: Tensor, shape: tuple[int, int]) -> Tensor:
        """Partial sums for received tokens. Entry i of ``token`` is computed in
        place ``slot[i]`` of an [experts, most tokens on one expert] grid."""
        experts, width = shape
        grid = x.new_zeros(experts * width, x.shape[-1])
        grid[slot] = x[token]
        grid = grid.view(experts, width, -1)
        y = torch.bmm(F.silu(torch.bmm(grid, self.gate)) * torch.bmm(grid, self.up), self.down)
        return torch.zeros_like(x).index_add_(0, token, y.view(experts * width, -1)[slot])


@dataclasses.dataclass
class Plan:
    """Who sends which tokens where, for one micro-batch of one layer."""

    send_rows: Tensor  # tokens to send, grouped by destination
    send: list[int]  # tokens to each rank
    receive: list[int]  # tokens from each rank
    token: Tensor  # work of the experts here: index into the received tokens
    slot: Tensor
    grid: tuple[int, int]


def make_plan(
    m: ModelSpec, tokens: int, senders: int, first_expert: int, expert_gpus: int, seed: int,
    skew: float, device: torch.device,
) -> Plan:  # fmt: skip
    """Every rank draws the same routing. ``tokens`` is per sending GPU."""
    assert m.moe is not None
    rng = torch.Generator().manual_seed(seed)
    rank, world = dist.get_rank(), dist.get_world_size()
    popularity = torch.exp(skew * torch.randn(m.moe.experts, generator=rng))
    chosen = torch.multinomial(
        popularity.expand(tokens * senders, -1), m.moe.top_k, generator=rng
    ).view(senders, tokens, -1)
    per_gpu = m.moe.experts // expert_gpus
    holder = chosen // per_gpu  # [senders, tokens, top_k], expert GPU of each choice
    needs = torch.zeros(senders, tokens, expert_gpus, dtype=torch.bool)
    needs.scatter_(2, holder, True)
    send, receive = [0] * world, [0] * world
    rows = torch.empty(0, dtype=torch.long)
    if rank < senders:
        groups = [needs[rank, :, g].nonzero()[:, 0] for g in range(expert_gpus)]
        for g, group in enumerate(groups):
            send[first_expert + g] = len(group)
        rows = torch.cat(groups)
    token = slot = torch.empty(0, dtype=torch.long)
    grid = (per_gpu, 1)
    mine = rank - first_expert
    if 0 <= mine < expert_gpus:
        arrives = needs[:, :, mine]
        for s in range(senders):
            receive[s] = int(arrives[s].sum())
        position = arrives.flatten().cumsum(0).view(senders, tokens) - 1
        s, t, k = (holder == mine).nonzero(as_tuple=True)
        expert, order = (chosen[s, t, k] % per_gpu).sort(stable=True)
        token = position[s, t][order]
        counts = torch.bincount(expert, minlength=per_gpu)
        start = counts.cumsum(0) - counts
        grid = (per_gpu, max(1, int(counts.max())))
        slot = expert * grid[1] + torch.arange(len(expert)) - start[expert]
    return Plan(rows.to(device), send, receive, token.to(device), slot.to(device), grid)


def step_seconds(
    m: ModelSpec, layout: str, batch: int, context: int, attention_gpus: int, micro_batches: int,
    skew: float, repeats: int, device: torch.device,
) -> float:  # fmt: skip
    """Median time of one decode step over all layers of ``m``. ``batch`` is the
    requests on each GPU that runs attention."""
    rank, world = dist.get_rank(), dist.get_world_size()
    split = layout == "attention-ffn"
    senders = attention_gpus if split else world
    first = senders if split else 0
    expert_gpus = world - first
    assert m.moe is not None
    if m.moe.experts % expert_gpus:
        raise ValueError(f"{m.moe.experts} experts do not divide over {expert_gpus} GPUs")
    m_b = micro_batches if split else 1
    part = batch // m_b
    attention = Attention(m, part * m_b, context, device) if rank < senders else None
    experts = Experts(m, m.moe.experts // expert_gpus, device) if rank >= first else None
    plans = [
        [make_plan(m, part, senders, first, expert_gpus, 97 * n + b, skew, device)
         for b in range(m_b)]
        for n in range(m.layers)
    ]  # fmt: skip
    # Two communicators, so that a dispatch and a combine can be under way together.
    out_group, back_group = dist.new_group(), dist.new_group()
    start = torch.randn(part * m_b, m.hidden, dtype=DTYPE, device=device)
    none = torch.empty(0, m.hidden, dtype=DTYPE, device=device)

    def step() -> None:
        state = list(start.chunk(m_b))
        waiting: list[tuple[Any, Tensor, Plan] | None] = [None] * m_b

        def settle(b: int) -> None:
            if (w := waiting[b]) is not None:
                w[0].wait()
                state[b] = state[b].index_add(0, w[2].send_rows, w[1])
                waiting[b] = None

        for n in range(m.layers):
            for b in range(m_b):
                plan = plans[n][b]
                out = none
                if attention is not None:
                    settle(b)
                    rows = slice(b * part, (b + 1) * part)
                    state[b] = attention(state[b], rows)
                    normed = F.rms_norm(state[b], state[b].shape[-1:])
                    out = normed[plan.send_rows]
                arrived = out.new_empty(sum(plan.receive), m.hidden)
                sent = dist.all_to_all_single(
                    arrived, out, plan.receive, plan.send, group=out_group, async_op=True
                )
                result = none
                if experts is not None:
                    sent.wait()
                    result = experts(arrived, plan.token, plan.slot, plan.grid)
                back = out.new_empty(sum(plan.send), m.hidden)
                work = dist.all_to_all_single(
                    back, result, plan.send, plan.receive, group=back_group, async_op=True
                )
                if attention is not None:
                    waiting[b] = (work, back, plan)
                else:
                    work.wait()
        for b in range(m_b):
            settle(b)

    seconds = []
    with torch.inference_mode():
        for i in range(repeats + 3):
            dist.barrier()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t = torch.tensor([time.perf_counter() - begin], dtype=torch.float64, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            if i >= 3:
                seconds.append(float(t))
    return statistics.median(seconds)


def predicted_seconds(
    m: ModelSpec, pool: Pool, layout: str, batch: int, context: int, attention_gpus: int,
    micro_batches: int,
) -> float:  # fmt: skip
    n = pool.gpu_count
    if layout == "co-located":
        return instance_iteration(m, pool, InstanceShape(n), batch * n, batch * n * context).total
    a = attention_gpus
    cfg = AttentionFFN(InstanceShape(1), 0, a, 1, n - a, micro_batches)
    return afd_step(m, pool, cfg, [(batch, batch * context)] * a).total


def run(
    m: ModelSpec, pool: Pool, batches: list[int], context: int, attention_gpus: list[int],
    micro_batches: int, skew: float, repeats: int, device: torch.device,
) -> list[dict[str, Any]]:  # fmt: skip
    rows = []
    world = dist.get_world_size()
    for batch in batches:
        for layout, a in [("co-located", world), *(("attention-ffn", a) for a in attention_gpus)]:
            measured = step_seconds(
                m, layout, batch, context, a, micro_batches, skew, repeats, device
            )
            predicted = predicted_seconds(m, pool, layout, batch, context, a, micro_batches)
            rows.append(
                {
                    "layout": layout,
                    "attention_gpus": a,
                    "expert_gpus": world if layout == "co-located" else world - a,
                    "requests_per_attention_gpu": batch,
                    "context": context,
                    "measured_ms_per_layer": round(measured / m.layers * 1e3, 4),
                    "predicted_ms_per_layer": round(predicted / m.layers * 1e3, 4),
                    "error_pct": round((predicted / measured - 1) * 100, 1),
                    "tokens_per_ms_per_gpu": round(batch * a / world / (measured * 1e3), 3),
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen3-30b-a3b", help="preset with grouped-query heads")
    parser.add_argument("--hardware", default="h100-ib", help="afdsim pool the GPUs belong to")
    parser.add_argument("--layers", type=int, default=8, help="layers to build and time")
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--attention-gpus", type=int, nargs="+", help="default: 1/2 and 3/4")
    parser.add_argument("--micro-batches", type=int, default=2)
    parser.add_argument("--skew", type=float, default=0.5, help="spread of log expert popularity")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/gpu-decode-step.json"))
    args = parser.parse_args()
    dist.init_process_group("nccl")
    device = torch.device("cuda", dist.get_rank() % torch.cuda.device_count())
    torch.cuda.set_device(device)
    world = dist.get_world_size()
    model = resolve_model(args.model)
    if model.attention.kind != "gqa" or model.moe is None:
        raise SystemExit(f"{model.name} is not a mixture of experts with grouped-query attention")
    model = dataclasses.replace(
        model, layers=args.layers, first_k_dense=0, weight_dtype="bf16", kv_dtype="bf16"
    )
    pool = resolve_pool(args.hardware, world)
    rows = run(
        model,
        pool,
        args.batches,
        args.context,
        args.attention_gpus or [world // 2, world * 3 // 4],
        args.micro_batches,
        args.skew,
        args.repeats,
        device,
    )
    if dist.get_rank() == 0:
        result = {
            "gpu": torch.cuda.get_device_name(device),
            "gpus": world,
            "pool": pool.name,
            "model": model.name,
            "layers": args.layers,
            "torch": torch.__version__,
            "skew": args.skew,
            "rows": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

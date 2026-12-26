"""The cluster scripts on small shapes: four processes on one machine, and the
expert exchange checked against a mixture of experts written the plain way."""

import dataclasses
import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
mp = pytest.importorskip("torch.multiprocessing")

from afdsim.hardware import load_pool_preset  # noqa: E402
from afdsim.model import AttentionSpec, ModelSpec, MoESpec  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts" / "gpu"
WORLD = 4
TINY = ModelSpec(
    name="tiny",
    hidden=32,
    layers=2,
    attention=AttentionSpec(kind="gqa", heads=4, head_dim=8, kv_heads=2),
    dense_intermediate=64,
    moe=MoESpec(experts=8, top_k=2, expert_intermediate=16),
    weight_dtype="bf16",
    kv_dtype="bf16",
)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def pool():
    # two "nodes" of two GPUs, so that every route in the scripts is taken
    return dataclasses.replace(load_pool_preset("h100-ib", WORLD), gpus_per_node=2)


def start(rank: int, task, port: int) -> None:
    os.environ |= {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        task(rank)
    finally:
        dist.destroy_process_group()


def on_four(task, port: int) -> None:
    mp.spawn(start, args=(task, port), nprocs=WORLD, join=True)


def check_expert_sum(rank: int) -> None:
    """Two attention ranks and two expert ranks against one plain loop."""
    d = load("decode_step")
    d.DTYPE = torch.float32
    device, tokens, senders = torch.device("cpu"), 5, 2
    plan = d.make_plan(TINY, tokens, senders, 2, 2, seed=1, skew=0.5, device=device)
    torch.manual_seed(rank)
    x = torch.randn(tokens if rank < senders else 0, TINY.hidden)
    arrived = torch.empty(sum(plan.receive), TINY.hidden)
    dist.all_to_all_single(arrived, x[plan.send_rows], plan.receive, plan.send)
    experts = d.Experts(TINY, 4, device)
    result = arrived
    if rank >= senders:
        result = experts(arrived, plan.token, plan.slot, plan.grid)
    back = torch.empty(sum(plan.send), TINY.hidden)
    dist.all_to_all_single(back, result[: len(arrived)], plan.send, plan.receive)
    got = torch.zeros_like(x).index_add_(0, plan.send_rows, back)

    weights = [None] * WORLD
    dist.all_gather_object(weights, (experts.up, experts.gate, experts.down))
    rng = torch.Generator().manual_seed(1)
    popularity = torch.exp(0.5 * torch.randn(8, generator=rng))
    chosen = torch.multinomial(popularity.expand(tokens * senders, -1), 2, generator=rng)
    for i, row in enumerate(x):
        want = torch.zeros(TINY.hidden)
        for e in chosen[rank * tokens + i].tolist():
            up, gate, down = (w[e % 4] for w in weights[2 + e // 4])
            want += (torch.nn.functional.silu(row @ gate) * (row @ up)) @ down
        torch.testing.assert_close(got[i], want)


def check_step_runs(rank: int) -> None:
    d = load("decode_step")
    rows = d.run(TINY, pool(), [4], 16, [2], 2, 0.5, 1, torch.device("cpu"))
    assert [r["layout"] for r in rows] == ["co-located", "attention-ffn"]
    assert all(r["measured_ms_per_layer"] > 0 < r["predicted_ms_per_layer"] for r in rows)


def check_exchange_runs(rank: int) -> None:
    e = load("exchange")
    e.LARGE, e.SIZES = 1 << 16, (1 << 12,)
    out = e.run(pool(), torch.device("cpu"), repeats=2)
    assert set(out["links"]) == {"same node", "other node, same rail", "other node, other rail"}
    assert len(out["exchanges"]) == 4
    for x in e.patterns(WORLD, 2).values():
        send, receive = e.splits(x, 1200, rank, WORLD)
        total = torch.tensor([sum(send), sum(receive)])
        dist.all_reduce(total)
        assert total[0] == total[1] == 1200 * x.senders


@pytest.mark.parametrize(
    ("task", "port"),
    [(check_expert_sum, 29611), (check_step_runs, 29612), (check_exchange_runs, 29613)],
)
def test_on_four_processes(task, port: int) -> None:
    on_four(task, port)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_attention_and_experts_on_cuda() -> None:
    d = load("decode_step")
    device = torch.device("cuda")
    x = torch.randn(4, TINY.hidden, dtype=d.DTYPE, device=device)
    y = d.Attention(TINY, 4, 16, device)(x, slice(0, 4))
    index = torch.arange(4, device=device)
    z = d.Experts(TINY, 8, device)(y, index, index * 2, (8, 2))
    assert z.shape == x.shape and torch.isfinite(z).all()

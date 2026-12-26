"""Measure links and expert exchanges with NCCL and compare them with the fabric model.

Run one process per GPU, on one node or on several:

    torchrun --nnodes 2 --nproc-per-node 8 --node-rank $RANK \
        --rdzv-backend c10d --rdzv-endpoint $HOST:29500 \
        scripts/gpu/exchange.py --hardware h100-ib --out results/gpu-exchange.json

It reports the latency and bandwidth between pairs of GPUs, in the units of
``presets/hardware/links.yaml``, and the time of each exchange next to the time
that afdsim predicts for the same GPUs and bytes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from afdsim.deployments import exchange_times
from afdsim.hardware import Pool, resolve_pool
from afdsim.network import Exchange

SMALL, LARGE = 8, 64 << 20  # bytes: one for latency, one for bandwidth
SIZES = (1 << 20, 4 << 20, 16 << 20)  # bytes that each sender spreads


def finish(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def slowest(work: Callable[[], None], device: torch.device, repeats: int) -> float:
    """Median over repeats of the slowest rank's seconds."""
    seconds = []
    for i in range(repeats + 3):
        dist.barrier()
        finish(device)
        start = time.perf_counter()
        work()
        finish(device)
        t = torch.tensor([time.perf_counter() - start], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if i >= 3:  # the first ones open connections
            seconds.append(float(t))
    return statistics.median(seconds)


def pair(a: int, b: int, nbytes: int, device: torch.device, repeats: int) -> float:
    """One-way seconds between two GPUs, from a round trip."""
    rank = dist.get_rank()
    data = torch.zeros(nbytes, dtype=torch.uint8, device=device)

    def bounce() -> None:
        if rank == a:
            dist.send(data, b)
            dist.recv(data, b)
        elif rank == b:
            dist.recv(data, a)
            dist.send(data, a)

    return slowest(bounce, device, repeats) / 2


def splits(x: Exchange, nbytes: int, rank: int, world: int) -> tuple[list[int], list[int]]:
    """(bytes to each rank, bytes from each rank) for this rank."""
    send, receive = [0] * world, [0] * world
    for src, dst, share in zip(*x.flows(), strict=True):
        if src == rank:
            send[int(dst)] = round(share * nbytes)
        if dst == rank:
            receive[int(src)] = round(share * nbytes)
    return send, receive


def exchange(x: Exchange, nbytes: int, device: torch.device, repeats: int) -> float:
    send, receive = splits(x, nbytes, dist.get_rank(), dist.get_world_size())
    out = torch.zeros(sum(send), dtype=torch.uint8, device=device)
    into = torch.empty(sum(receive), dtype=torch.uint8, device=device)
    return slowest(lambda: dist.all_to_all_single(into, out, receive, send), device, repeats)


def patterns(world: int, per_node: int) -> dict[str, Exchange]:
    """Exchanges of the deployments that fit on ``world`` GPUs."""
    out = {f"co-located, {world} expert GPUs": Exchange(world, world, 1)}
    if world > per_node:
        nodes = world // per_node
        out[f"co-located, {nodes} groups of {per_node}"] = Exchange(world, nodes, per_node)
    half = world // 2
    if half:
        out[f"attention-FFN, {half}:{half}"] = Exchange(half, half, 1, 0, half)
    quarter = world // 4
    if quarter:
        rest = world - quarter
        out[f"attention-FFN, {rest}:{quarter}"] = Exchange(rest, quarter, 1, 0, rest)
    return out


def run(pool: Pool, device: torch.device, repeats: int = 30) -> dict[str, Any]:
    world, per_node = dist.get_world_size(), pool.gpus_per_node
    peers = {"same node": 1}
    if world > per_node:
        peers |= {"other node, same rail": per_node, "other node, other rail": per_node + 1}
    links = {}
    for name, peer in peers.items():
        if peer < world:
            small = pair(0, peer, SMALL, device, repeats)
            large = pair(0, peer, LARGE, device, repeats)
            links[name] = {
                "latency_us": round(small * 1e6, 2),
                "bandwidth_gbps": round(LARGE / (large - small) / 1e9, 2),
            }
    rows = []
    for name, x in patterns(world, per_node).items():
        for nbytes in SIZES:
            measured = exchange(x, nbytes, device, repeats)
            predicted = exchange_times(pool, [x], nbytes, nbytes, 1.0, 0.0, 0.0)[0]
            rows.append(
                {
                    "exchange": name,
                    "bytes_per_sender": nbytes,
                    "measured_us": round(measured * 1e6, 1),
                    "predicted_us": round(predicted * 1e6, 1),
                    "error_pct": round((predicted / measured - 1) * 100, 1),
                }
            )
    return {"links": links, "exchanges": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hardware", default="h100-ib", help="afdsim pool the GPUs belong to")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("results/gpu-exchange.json"))
    args = parser.parse_args()
    dist.init_process_group("nccl")
    device = torch.device("cuda", dist.get_rank() % torch.cuda.device_count())
    torch.cuda.set_device(device)
    pool = resolve_pool(args.hardware, dist.get_world_size())
    result = {
        "gpu": torch.cuda.get_device_name(device),
        "gpus": dist.get_world_size(),
        "pool": pool.name,
        "torch": torch.__version__,
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        **run(pool, device, args.repeats),
    }
    if dist.get_rank() == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

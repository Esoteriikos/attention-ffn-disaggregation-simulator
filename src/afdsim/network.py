"""Where traffic goes between nodes, and what it collides with.

An exchange is a set of flows between GPUs. Each flow is routed over the links
it would use: NVLink inside a node, one NIC per GPU, and the uplinks from a leaf
switch to the spine. All flows of an exchange start together, so it lasts as
long as its most loaded link needs. That load is a fixed number of seconds per
byte for a given placement, so it is worked out once and cached.

``fair_share_time`` plays the same flows out with max-min fair sharing and is
the check on that shortcut.

GPU ``i`` sits in node ``i // gpus_per_node`` at position ``i % gpus_per_node``.
Fabrics:

- ``rail``: NICs at the same position in every node share a leaf, as in
  NVIDIA's DGX SuperPOD (32 nodes per leaf). Traffic to another position either
  moves over NVLink to the GPU at that position first (``forward``, NCCL's PXN)
  or crosses the spine.
- ``tor``: all NICs of a node go to one leaf at the top of the rack.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

ECMP_SEEDS = 8


@dataclass(frozen=True)
class Fabric:
    kind: str = "rail"  # rail | tor
    nodes_per_leaf: int = 32
    oversubscription: float = 1.0  # NIC bandwidth into a leaf over its spine bandwidth
    routing: str = "spray"  # spray: even over uplinks | ecmp: each flow hashed to one
    forward: bool = True
    scattered: bool = False  # nodes handed out from random racks, not side by side

    def __post_init__(self) -> None:
        if self.kind not in ("rail", "tor"):
            raise ValueError(f"unknown fabric {self.kind!r}; use rail or tor")
        if self.routing not in ("spray", "ecmp"):
            raise ValueError(f"unknown routing {self.routing!r}; use spray or ecmp")
        if self.oversubscription < 1 or self.nodes_per_leaf < 1:
            raise ValueError("oversubscription and nodes_per_leaf must be at least 1")

    def describe(self) -> str:
        what = f"{self.kind}, {self.nodes_per_leaf} nodes per leaf"
        if self.kind == "rail" and not self.forward:
            what += ", no NVLink forwarding"
        if self.scattered:
            what += ", scattered nodes"
        return f"{what}, {self.oversubscription:g}:1, {self.routing}"


@dataclass(frozen=True)
class Net:
    """The parts of a pool that routing needs. Bandwidths in bytes/s."""

    fabric: Fabric
    gpus_per_node: int
    nic: float
    nvlink: float
    nodes: int

    def uplinks(self) -> int:
        per_node = 1 if self.fabric.kind == "rail" else self.gpus_per_node
        return max(1, round(self.fabric.nodes_per_leaf * per_node / self.fabric.oversubscription))

    def spine_capacity(self) -> float:
        """Bytes/s from all leaves of the pool up to the spine."""
        leaves = int(self.leaf(np.arange(self.nodes * self.gpus_per_node)).max()) + 1
        return leaves * self.uplinks() * self.nic

    def leaf(self, gpu: np.ndarray) -> np.ndarray:
        node = gpu // self.gpus_per_node
        if self.fabric.scattered:
            node = np.random.default_rng(0).permutation(self.nodes)[node]
        block = node // self.fabric.nodes_per_leaf
        if self.fabric.kind == "tor":
            return block
        return block * self.gpus_per_node + gpu % self.gpus_per_node


@dataclass(frozen=True)
class Routed:
    """Flows with the links each one uses; -1 marks no link."""

    links: np.ndarray  # flows x 6: NVLink out, NVLink in, NIC up, NIC down, spine up, spine down
    volume: np.ndarray
    capacity: np.ndarray
    spine: np.ndarray  # which flows cross the spine
    first_spine_link: int
    uplinks: int


def route(net: Net, src: np.ndarray, dst: np.ndarray, volume: np.ndarray, seed: int = 0) -> Routed:
    keep = src != dst
    src, dst, volume = src[keep], dst[keep], volume[keep].astype(float)
    per = net.gpus_per_node
    n = net.nodes * per
    same_node = src // per == dst // per
    exits = src.copy()  # the GPU whose NIC the flow leaves by
    if net.fabric.kind == "rail" and net.fabric.forward:
        exits = np.where(same_node, src, src // per * per + dst % per)
    over_nvlink = same_node | (exits != src)
    nv_in = np.where(same_node, dst, exits)
    up_leaf, down_leaf = net.leaf(exits), net.leaf(dst)
    spine = ~same_node & (up_leaf != down_leaf)

    leaves, k = int(net.leaf(np.arange(n)).max()) + 1, net.uplinks()
    base = 4 * n
    pick = np.random.default_rng(seed).integers(0, k, len(src))
    links = np.stack(
        [
            np.where(over_nvlink, src, -1),
            np.where(over_nvlink, n + nv_in, -1),
            np.where(same_node, -1, 2 * n + exits),
            np.where(same_node, -1, 3 * n + dst),
            np.where(spine, base + up_leaf * k + pick, -1),
            np.where(spine, base + (leaves + down_leaf) * k + pick, -1),
        ],
        axis=1,
    )
    capacity = np.concatenate(
        [np.full(2 * n, net.nvlink), np.full(2 * n, net.nic), np.full(2 * leaves * k, net.nic)]
    )
    return Routed(links, volume, capacity, spine, base, k)


def _loads(r: Routed) -> np.ndarray:
    """Seconds each link needs for its share of the flows."""
    flow, column = np.nonzero(r.links >= 0)
    n = len(r.capacity)
    return np.bincount(r.links[flow, column], r.volume[flow], minlength=n) / r.capacity


def link_seconds(net: Net, src: np.ndarray, dst: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Seconds of work per link. Uplinks of a leaf are first evened out, which
    is what spraying does. Hashing whole flows leaves some uplinks busier, so
    ECMP scales them by the mean over hashes of the worst uplink over the even one.
    """
    r = route(net, src, dst, volume)
    loads = _loads(r)
    first, k = r.first_spine_link, r.uplinks

    def even(x: np.ndarray) -> np.ndarray:
        return x[first:].reshape(-1, k).mean(axis=1)

    spine = even(loads)
    if net.fabric.routing == "ecmp" and spine.max(initial=0.0) > 0:
        worst = [
            _loads(route(net, src, dst, volume, seed))[first:].max() for seed in range(ECMP_SEEDS)
        ]
        spine = spine * (float(np.mean(worst)) / spine.max())
    return np.concatenate([loads[:first], spine])


def fair_share_time(
    net: Net, src: np.ndarray, dst: np.ndarray, volume: np.ndarray, seed: int = 0
) -> float:
    """Finish time of the last flow when flows share links max-min fairly."""
    r = route(net, src, dst, volume, seed)
    if net.fabric.routing == "spray" and r.spine.any():  # one part per uplink
        k, first = r.uplinks, r.first_spine_link
        links = np.repeat(r.links, k, axis=0)
        lane = np.tile(np.arange(k), len(r.links))
        for column in (4, 5):
            up = links[:, column]
            links[:, column] = np.where(up >= 0, first + (up - first) // k * k + lane, -1)
        r = replace(r, links=links, volume=np.repeat(r.volume / k, k))
    # flow-link pairs, so that one pass of bincount adds up every link
    flow, column = np.nonzero(r.links >= 0)
    link = r.links[flow, column]
    n_flows, n_links = r.links.shape[0], len(r.capacity)
    left, now = r.volume.copy(), 0.0
    active = left > 0
    while active.any():
        rate, room, open_ = np.zeros(n_flows), r.capacity.copy(), active.copy()
        while open_.any():
            live = open_[flow]
            count = np.bincount(link[live], minlength=n_links)
            share = np.where(count > 0, room / np.maximum(count, 1), np.inf)
            level = share.min()
            full = share <= level * (1 + 1e-6)
            fixed = np.zeros(n_flows, dtype=bool)
            fixed[flow[live & full[link]]] = True
            rate[fixed] = level
            room -= level * np.bincount(link[fixed[flow]], minlength=n_links)
            open_ &= ~fixed
        step = (left[active] / rate[active]).min() * (1 + 1e-6)
        now += step
        left = np.where(active, left - rate * step, 0.0)
        active = left > 0
    return now


# ---- the exchanges of a deployment ------------------------------------------


@dataclass(frozen=True)
class Exchange:
    """Who sends to which expert group."""

    senders: int
    groups: int
    group_gpus: int
    sender_start: int = 0
    group_start: int = 0

    def flows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(src, dst, share): each sender spreads one byte over the groups. In a
        group that splits its experts any GPU can take the token in, so the
        sender picks the one at its own position and stays on its rail."""
        senders = np.arange(self.senders)
        src = np.repeat(senders, self.groups)
        group = np.tile(np.arange(self.groups), self.senders)
        inside = (src + self.sender_start) % self.group_gpus
        dst = self.group_start + group * self.group_gpus + inside
        return src + self.sender_start, dst, np.full(len(src), 1.0 / self.groups)


@dataclass(frozen=True)
class ExchangeCost:
    """Seconds per link for each byte a sender spreads over the groups (``out``)
    or gets back from them (``back``)."""

    out: np.ndarray
    back: np.ndarray
    gpus: int
    spine_share: float  # bytes over the spine for each byte a sender spreads

    def times(
        self, out_bytes: float, back_bytes: float, hot: float = 1.0, spine_busy: float = 0.0
    ) -> tuple[float, float, float]:
        """(out, back, busiest link when both run at once). ``hot`` is the
        busiest group's share over the mean; it weighs on that group's NICs,
        while the senders' NICs and the spine carry the total. ``spine_busy`` is
        the part of the spine that other instances use."""
        n = self.gpus
        out, back = self.out * out_bytes, self.back * back_bytes
        out[3 * n : 4 * n] *= hot
        back[2 * n : 3 * n] *= hot
        out[4 * n :] /= 1 - spine_busy
        back[4 * n :] /= 1 - spine_busy
        return float(out.max()), float(back.max()), float((out + back).max())


@lru_cache(maxsize=65536)
def exchange_cost(net: Net, x: Exchange) -> ExchangeCost:
    src, dst, share = x.flows()
    r = route(net, src, dst, share)
    out, back = link_seconds(net, src, dst, share), link_seconds(net, dst, src, share)
    return ExchangeCost(out, back, r.first_spine_link // 4, float(r.volume[r.spine].sum()))

"""Routing by hand on small fabrics, and the busiest-link time against flows."""

import numpy as np
import pytest

from afdsim.network import Exchange, Fabric, Net, exchange_cost, fair_share_time, route

FABRICS = [
    Fabric("rail", 32),
    Fabric("rail", 2, forward=False),
    Fabric("tor", 2, 1, "spray"),
    Fabric("tor", 2, 2, "ecmp"),
    Fabric("tor", 4, 4, "ecmp", scattered=True),
]


def net(fabric: Fabric) -> Net:
    return Net(fabric, gpus_per_node=8, nic=1.0, nvlink=4.0, nodes=16)


def crosses(fabric: Fabric, src: int, dst: int) -> bool:
    return bool(route(net(fabric), np.array([src]), np.array([dst]), np.ones(1)).spine[0])


def test_routes() -> None:
    # GPU 0 is node 0 position 0; GPU 8 is node 1 position 0; GPU 9 is position 1
    assert not crosses(Fabric("rail", 32), 0, 8)
    assert not crosses(Fabric("rail", 32), 0, 9)  # over NVLink to position 1 first
    assert crosses(Fabric("rail", 32, forward=False), 0, 9)
    assert not crosses(Fabric("tor", 2), 0, 9)  # nodes 0 and 1 share a rack
    assert crosses(Fabric("tor", 2), 0, 16)  # node 2 does not


@pytest.mark.parametrize("fabric", FABRICS, ids=lambda f: f.describe())
@pytest.mark.parametrize(
    "x", [Exchange(16, 16, 1), Exchange(32, 2, 8, 0, 32), Exchange(32, 16, 1, 0, 32)]
)
def test_busiest_link_time_matches_fair_sharing(fabric: Fabric, x: Exchange) -> None:
    n, flows = net(fabric), x.flows()
    seeds = range(8) if fabric.routing == "ecmp" else range(1)
    played = np.mean([fair_share_time(n, *flows, seed) for seed in seeds])
    assert exchange_cost(n, x).times(1.0, 1.0)[0] == pytest.approx(played, rel=0.01)


def test_neighbours_slow_only_traffic_on_the_spine() -> None:
    inside = exchange_cost(net(Fabric("tor", 4)), Exchange(16, 2, 8))
    assert inside.spine_share == 0
    assert inside.times(1, 1, spine_busy=0.5) == inside.times(1, 1)
    across = exchange_cost(net(Fabric("tor", 1, 4)), Exchange(16, 2, 8))
    assert across.times(1, 1, spine_busy=0.5)[0] == pytest.approx(2 * across.times(1, 1)[0])

"""The study helpers on the toy model."""

import dataclasses

import pytest
from test_sim import POOL, TOY

from afdsim import deployments as d
from afdsim import studies
from afdsim.hardware import Efficiency, LinkSpec
from afdsim.search import Estimator, Targets


def test_changed_moves_one_assumption() -> None:
    link = LinkSpec(name="l", bandwidth_gbps=1, latency_us=3, spine_latency_us=5)
    pool = dataclasses.replace(
        POOL,
        intra_node_link=link,
        inter_node_link=link,
        efficiency=Efficiency(mfu=0.5, memory=0.9, expert_skew=2.0),
    )
    slow = studies.changed(pool, "link latency", 2.0)
    assert (slow.inter_node_link.latency_us, slow.inter_node_link.spine_latency_us) == (6, 10)
    assert slow.efficiency == pool.efficiency
    assert studies.changed(pool, "expert skew", 0.5).efficiency.expert_skew == 1.0
    assert studies.changed(pool, "expert compute efficiency", 0.5).efficiency.expert_mfu == 0.25
    assert studies.changed(pool, "memory efficiency", 1.5).efficiency.memory == 1.0


def test_every_kind_has_its_roles_taken_away() -> None:
    kinds = {c.kind for c in (d.Colocated, d.PrefillDecode, d.AttentionFFN)}
    assert set(studies.ROLES) == kinds


@pytest.mark.parametrize("role", ["", "colocated"])
def test_failure_row(role: str, monkeypatch) -> None:
    targets = Targets(prompt=16, output=8, tpot_ms=1e6, ttft_ms=1e9)
    e = Estimator(TOY, POOL, targets).estimate(d.Colocated(d.InstanceShape(2), 2))
    assert e is not None
    whole = 2000 * targets.output / e.tokens_per_s  # seconds that 2000 requests take
    for name, share in (("FAIL_AT", 0.4), ("DOWN", 0.2), ("END", 1.0)):
        monkeypatch.setattr(studies, name, share * whole)
    monkeypatch.setattr(studies, "BEFORE", 0.2 * whole)
    row = studies._failure((TOY, POOL, e, targets, role))
    assert row["completed"]
    assert row["lost"] == (role or "nothing")
    assert (row["restarted_requests"] > 0) == bool(role)

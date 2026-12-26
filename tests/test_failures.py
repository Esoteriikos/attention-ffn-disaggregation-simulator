"""Losing instances: nothing is dropped or counted twice, and only what lived on
the lost GPUs is recomputed."""

import pytest
from test_sim import POOL, TOY, WL

from afdsim import deployments as d
from afdsim.sim import Failure, Simulation, simulate
from afdsim.workload import LengthDist, Workload

CASES = [
    (d.Colocated(d.InstanceShape(2, 1), 2), "colocated"),
    (d.PrefillDecode(d.InstanceShape(2), 1, d.InstanceShape(2), 2), "prefill"),
    (d.PrefillDecode(d.InstanceShape(2), 1, d.InstanceShape(2), 2), "decode"),
    (d.AttentionFFN(d.InstanceShape(2), 1, 2, 1, 2), "prefill"),
    (d.AttentionFFN(d.InstanceShape(2), 1, 2, 1, 2), "attention"),
    (d.AttentionFFN(d.InstanceShape(2), 1, 2, 1, 2), "ffn"),
]


def sizes() -> tuple[int, int]:
    requests = list(WL.requests())
    return len(requests), sum(r.output for r in requests)


@pytest.mark.parametrize("at", [0.0, 0.05, 0.2, 0.41, 0.6])
@pytest.mark.parametrize(("dep", "role"), CASES)
def test_every_token_is_sent_once(dep, role: str, at: float) -> None:
    sim = Simulation(TOY, POOL, dep, WL, failures=[Failure(role, 0, at, 0.1)])
    r = sim.run()
    requests, tokens = sizes()
    assert r["completed"] == requests
    assert sum(q.emitted + q.generated for q in sim.metrics.requests) == tokens
    assert sum(n for _, n in sim.metrics.token_log) == tokens
    held = [*sim.mixed, *sim.prefillers, *sim.decoders, *(sim.afd.attention if sim.afd else [])]
    assert all(i.sched.load == 0 and i.decoding.size == 0 for i in held)


def one_request(dep, *failures: Failure):
    wl = Workload(1.0, LengthDist("fixed", 8), LengthDist("fixed", 40), n_requests=1)
    sim = Simulation(TOY, POOL, dep, wl, failures=failures)
    return sim, sim.run()


def test_lost_attention_gpu_recomputes_and_lost_experts_do_not() -> None:
    dep = d.AttentionFFN(d.InstanceShape(2), 1, 2, 1, 2)
    sim, clean = one_request(dep)
    request = sim.metrics.requests[0]
    middle = (request.first_token + request.finished) / 2
    down = 10 * clean["sim_seconds"]
    _, experts = one_request(dep, Failure("ffn", 0, middle, down))
    assert experts["restarts"] == 0
    assert experts["sim_seconds"] == pytest.approx(clean["sim_seconds"] + down, rel=0.02)
    hurt, attention = one_request(dep, Failure("attention", 0, middle, down))
    assert attention["restarts"] == 1
    emitted = hurt.metrics.requests[0].emitted
    assert 0 < emitted < 40
    assert attention["recomputed_tokens"] == 8 + emitted
    assert attention["sim_seconds"] < clean["sim_seconds"] + down  # another GPU took it


def test_waits_when_nothing_is_left_to_serve() -> None:
    dep = d.Colocated(d.InstanceShape(2), 1)
    _, clean = one_request(dep)
    sim, r = one_request(dep, Failure("colocated", 0, 0.0, 1e6))
    assert r["completed"] == 1
    assert sim.metrics.requests[0].finished > 1e6 > clean["sim_seconds"]


def test_no_failure_changes_nothing() -> None:
    dep = CASES[0][0]
    late = Failure("colocated", 1, 1e5, 1.0)
    a, b = simulate(TOY, POOL, dep, WL), simulate(TOY, POOL, dep, WL, failures=[late])
    assert a["ttft_ms"] == b["ttft_ms"] and a["itl_ms"] == b["itl_ms"]
    assert b["restarts"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        Failure("decode", 0, 1, 1),
        Failure("colocated", 9, 1, 1),
        Failure("colocated", 0, 1, 0),
        Failure("colocated", 0, -1, 1),
    ],
)
def test_impossible_failures_are_refused(bad: Failure) -> None:
    with pytest.raises(ValueError):
        simulate(TOY, POOL, CASES[0][0], WL, failures=[bad])


def test_failure_text() -> None:
    assert Failure.parse("decode:1@30+60.5") == Failure("decode", 1, 30.0, 60.5)
    with pytest.raises(ValueError, match="ROLE:INDEX"):
        Failure.parse("decode@30")

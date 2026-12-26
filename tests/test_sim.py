"""The event loop on a toy model: conservation, ordering, and a hand-checked
single-request run."""

import pytest

from afdsim import deployments as d
from afdsim.hardware import Efficiency, GpuSpec, LinkSpec, Pool
from afdsim.model import AttentionSpec, ModelSpec, MoESpec
from afdsim.sim import simulate
from afdsim.workload import LengthDist, Workload

TOY = ModelSpec(
    name="toy",
    hidden=32,
    layers=3,
    attention=AttentionSpec(kind="gqa", heads=4, head_dim=8, kv_heads=2),
    dense_intermediate=64,
    moe=MoESpec(experts=4, top_k=2, expert_intermediate=16),
    first_k_dense=1,
)
GPU = GpuSpec(name="g", memory_gb=0.001, memory_bandwidth_gbps=1, peak_tflops={"bf16": 1})
LINK = LinkSpec(name="l", bandwidth_gbps=1, latency_us=0)
POOL = Pool(
    name="toy",
    gpu=GPU,
    gpu_count=8,
    gpus_per_node=4,
    intra_node_link=LINK,
    inter_node_link=LINK,
    efficiency=Efficiency(mfu=1.0, memory=1.0, link=1.0),
)
WL = Workload(
    arrival_rate=50,
    prompt=LengthDist("uniform", low=4, high=16),
    output=LengthDist("uniform", low=2, high=8),
    n_requests=40,
    seed=3,
)

DEPLOYMENTS = [
    d.Colocated(d.InstanceShape(2, 1), 2),
    d.PrefillDecode(d.InstanceShape(2), 1, d.InstanceShape(2), 2),
    d.AttentionFFN(d.InstanceShape(2), 1, attention_instances=2, attention_gpus=1, ffn_gpus=2),
]


@pytest.mark.parametrize("dep", DEPLOYMENTS, ids=lambda x: x.kind)
def test_every_request_completes_with_right_token_count(dep) -> None:
    r = simulate(TOY, POOL, dep, WL)
    assert r["completed"] == WL.n_requests
    assert r["gpus"] == dep.gpus
    assert r["output_tokens_per_s"] > 0
    assert all(0 <= v <= 1.0001 for v in r["gpu_busy"].values())


def test_single_request_colocated_hand_timed() -> None:
    wl = Workload(1.0, LengthDist("fixed", 8), LengthDist("fixed", 3), n_requests=1, seed=0)
    dep = d.Colocated(d.InstanceShape(1), 1)
    sim_result = simulate(TOY, POOL, dep, wl)
    # prefill iteration: 8 tokens, no decode; then 2 decode iterations
    t_prefill = d.instance_iteration(TOY, POOL, dep.shape, prefill_chunks=[(8, 0)]).total
    t_dec1 = d.instance_iteration(TOY, POOL, dep.shape, 1, 9).total
    t_dec2 = d.instance_iteration(TOY, POOL, dep.shape, 1, 10).total
    assert sim_result["ttft_ms"]["mean"] == pytest.approx(t_prefill * 1e3)
    assert sim_result["itl_ms"]["mean"] == pytest.approx((t_dec1 + t_dec2) / 2 * 1e3)
    assert sim_result["sim_seconds"] == pytest.approx(t_prefill + t_dec1 + t_dec2)


def test_prefill_decode_kv_transfer_counted() -> None:
    dep = d.PrefillDecode(d.InstanceShape(1), 1, d.InstanceShape(1), 1)
    wl = Workload(1.0, LengthDist("fixed", 8), LengthDist("fixed", 2), n_requests=3, seed=0)
    r = simulate(TOY, POOL, dep, wl)
    link = r["links"]["kv-transfer"]
    assert link["transfers"] == 3
    # 8 tokens x 3 layers x 64 B x 3 requests
    assert link["GB"] * 1e9 == pytest.approx(8 * 3 * 64 * 3)
    assert r["completed"] == 3


def test_afd_links_report_bytes_and_utilisation() -> None:
    dep = DEPLOYMENTS[2]
    r = simulate(TOY, POOL, dep, WL)
    assert r["links"]["afd-dispatch"]["GB"] > 0
    assert 0 <= r["links"]["afd-dispatch"]["utilisation"] <= 1


def test_request_too_big_for_instance_raises() -> None:
    wl = Workload(1.0, LengthDist("fixed", 10_000_000), LengthDist("fixed", 2), 1, 0)
    with pytest.raises(RuntimeError):
        simulate(TOY, POOL, d.Colocated(d.InstanceShape(1), 1), wl)


def test_deployment_larger_than_pool_rejected() -> None:
    with pytest.raises(ValueError):
        simulate(TOY, POOL, d.Colocated(d.InstanceShape(4), 3), WL)


def test_length_distributions() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    for kind in ("fixed", "uniform", "lognormal", "exponential"):
        dist = LengthDist(kind, mean=100, low=10, high=20)
        xs = [dist.sample(rng) for _ in range(500)]
        assert all(x >= 1 for x in xs)
    assert LengthDist("fixed", 7).sample(rng) == 7
    with pytest.raises(ValueError):
        LengthDist("weird").sample(rng)


def test_single_token_output_is_not_sent_to_decode() -> None:
    wl = Workload(1.0, LengthDist("fixed", 8), LengthDist("fixed", 1), n_requests=3, seed=0)
    r = simulate(TOY, POOL, d.PrefillDecode(d.InstanceShape(1), 1, d.InstanceShape(1), 1), wl)
    assert r["completed"] == 3
    assert r["output_tokens_per_s"] * r["sim_seconds"] == pytest.approx(3)
    assert "kv-transfer" not in r["links"]

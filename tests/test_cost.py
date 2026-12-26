"""Hand-computed expectations on a toy model."""

import pytest

from afdsim import cost
from afdsim.hardware import Efficiency, GpuSpec, LinkSpec
from afdsim.model import AttentionSpec, ModelSpec, MoESpec, load_model_preset

TOY = ModelSpec(
    name="toy",
    hidden=32,
    layers=2,
    attention=AttentionSpec(kind="gqa", heads=4, head_dim=8, kv_heads=2),
    dense_intermediate=64,
    moe=MoESpec(experts=4, top_k=2, expert_intermediate=16),
    first_k_dense=1,
)
GPU = GpuSpec(name="g", memory_gb=1, memory_bandwidth_gbps=1, peak_tflops={"bf16": 1})
EXACT = Efficiency(mfu=1.0, memory=1.0, link=1.0)


def test_attention_layer_decode_hand_count() -> None:
    # 3 requests, contexts 10, 20, 30 -> attended 60, tokens 3
    c = cost.attention_layer(TOY, tokens=3, attended=60)
    assert c.proj_flops == 2 * 3 * 3072
    assert c.core_flops == 4 * 4 * 8 * 60
    kv_per_tok = 2 * 2 * 8 * 2  # 64 bytes
    assert c.kv_bytes == 60 * kv_per_tok + 3 * kv_per_tok
    assert c.weight_bytes == 3072 * 2


def test_attention_layer_tp_divides() -> None:
    full = cost.attention_layer(TOY, tokens=3, attended=60)
    half = cost.attention_layer(TOY, tokens=3, attended=60, tp=2)
    assert half.flops == pytest.approx(full.flops / 2)
    assert half.bytes == pytest.approx(full.bytes / 2)


def test_prefill_reads_the_prefix_once_but_computes_every_pair() -> None:
    # chunk of 4 tokens after a prefix of 6: pairs 4*6 + 10, prefix read once
    c = cost.attention_layer(TOY, 4, 4 * 6 + cost.causal_attended(4), cached_read=6)
    assert c.core_flops == 4 * 4 * 8 * 34
    assert c.kv_bytes == (6 + 4) * 64


def test_dense_ffn_layer() -> None:
    c = cost.dense_ffn_layer(TOY, tokens=5)
    assert c.proj_flops == 2 * 5 * 3 * 32 * 64
    assert c.weight_bytes == 3 * 32 * 64 * 2


def test_moe_layer_single_gpu_all_experts_hit() -> None:
    # Many tokens -> every expert read once; FLOPs = 2 * tokens * top_k * expert params
    c = cost.moe_ffn_layer(TOY, tokens=1000)
    expert = 3 * 32 * 16
    assert c.proj_flops == 2 * 1000 * 2 * expert
    assert c.weight_bytes == pytest.approx(4 * expert * 2, rel=1e-6)


def test_moe_layer_one_token_hits_top_k_experts() -> None:
    c = cost.moe_ffn_layer(TOY, tokens=1)
    expert = 3 * 32 * 16
    assert c.weight_bytes == pytest.approx(2 * expert * 2)  # top_k experts, bf16


def test_moe_layer_ep_splits_flops_and_weights() -> None:
    full = cost.moe_ffn_layer(TOY, tokens=1000)
    quarter = cost.moe_ffn_layer(TOY, tokens=1000, ep=4)
    assert quarter.proj_flops == pytest.approx(full.proj_flops / 4)
    assert quarter.weight_bytes == pytest.approx(full.weight_bytes / 4)


def test_expected_experts_hit_limits() -> None:
    assert cost.expected_experts_hit(4, 2, 1) == pytest.approx(2)
    assert cost.expected_experts_hit(4, 2, 10_000) == pytest.approx(4)
    assert cost.expected_experts_hit(4, 2, 0) == 0


def test_expected_fanout_limits() -> None:
    assert cost.expected_fanout(8, 1) == 1.0
    assert cost.expected_fanout(8, 8, experts=8) == 8.0
    assert cost.expected_fanout(8, 8) == pytest.approx(8 * (1 - (7 / 8) ** 8))
    assert cost.expected_fanout(8, 256, experts=256) == 8.0
    # independent approximation: 2 groups, top-2 -> 2 * (1 - 1/4) = 1.5
    assert cost.expected_fanout(2, 2) == pytest.approx(1.5)
    # exact: 4 experts in 2 groups of 2, top-2: P(same group) = 2/6 -> 2 - 2/6
    assert cost.expected_fanout(2, 2, experts=4) == pytest.approx(2 - 2 / 6)
    # exact with one expert per group equals top_k
    assert cost.expected_fanout(3, 48, experts=48) == 3.0


def test_roofline_time_takes_max() -> None:
    # 1 TFLOPS, 1 GB/s. 2e12 flops -> 2 s; 1e9 bytes -> 1 s
    c = cost.PartCost(proj_flops=2e12, weight_bytes=1e9)
    assert c.compute_time(GPU, "bf16", EXACT) == pytest.approx(2.0)
    assert c.memory_time(GPU, EXACT) == pytest.approx(1.0)
    assert c.time(GPU, "bf16", EXACT) == pytest.approx(2.0)
    half = Efficiency(mfu=0.5, memory=1.0, link=1.0)
    assert c.time(GPU, "bf16", half) == pytest.approx(4.0)


def test_kv_transfer_bytes() -> None:
    assert cost.kv_transfer_bytes(TOY, 100) == 100 * 64 * 2


def test_afd_layer_bytes_single_group() -> None:
    out, back = cost.afd_layer_bytes(TOY, tokens=10, ffn_groups=1)
    assert out == 10 * 32 * 2  # bf16 model dispatches bf16
    assert back == 10 * 32 * 2


def test_afd_link_time_slower_side_bounds() -> None:
    link = LinkSpec(name="l", bandwidth_gbps=1, latency_us=0)
    # 10 tokens, 1 group: 640 bytes each way. 4 attention GPUs, 1 FFN GPU:
    # FFN ingress 640 B is the bottleneck -> 640e-9 s
    d, c = cost.afd_link_time(
        TOY, 10, attention_gpus=4, ffn_gpus=1, ffn_groups=1, link=link, eff=EXACT
    )
    assert d == pytest.approx(640e-9)
    assert c == pytest.approx(640e-9)


def test_tp_allreduce_two_gpus() -> None:
    link = LinkSpec(name="l", bandwidth_gbps=1, latency_us=0)
    # 10 tokens x 32 x 2 B = 640 B; ring with tp=2 moves 2*(1/2)*640 = 640 B per all-reduce
    t = cost.tp_allreduce_time(TOY, 10, 2, link, EXACT, count=1)
    assert t == pytest.approx(640e-9)


def test_weight_bytes_and_kv_capacity() -> None:
    w = cost.weight_bytes_per_gpu(TOY)
    expected = (2 * 3072 + 3 * 32 * 64 + 4 * 3 * 32 * 16) * 2
    assert w == expected
    gpu = GpuSpec(name="g", memory_gb=1e-6, memory_bandwidth_gbps=1, peak_tflops={"bf16": 1})
    # 1000 bytes, 10% reserve -> 900 - weights (negative) -> 0 tokens
    assert cost.kv_capacity_tokens(TOY, gpu) == 0
    big = GpuSpec(name="g", memory_gb=1e-3, memory_bandwidth_gbps=1, peak_tflops={"bf16": 1})
    free = 1e6 * 0.9 - expected
    assert cost.kv_capacity_tokens(TOY, big) == int(free / (64 * 2))


def test_step3_table2_flops_reproduced() -> None:
    """arXiv:2507.19427 Table 2, per decoded token at 8K context."""
    ctx = 8192
    for preset, core, linear, ffn in [
        ("step-3", 3.27e10, 2.07e10, 5.33e10),
        ("deepseek-v3", 1.47e11, 2.28e10, 4.84e10),
        ("qwen3-235b-a22b", 2.52e10, 1.34e10, 2.84e10),
    ]:
        m = load_model_preset(preset)
        attn = cost.attention_layer(m, tokens=1, attended=ctx, write_kv=False)
        assert attn.core_flops * m.layers == pytest.approx(core, rel=0.01), preset
        assert attn.proj_flops * m.layers == pytest.approx(linear, rel=0.01), preset
        total_ffn = sum(cost.ffn_layer(m, i, 1).proj_flops for i in range(m.layers))
        assert total_ffn == pytest.approx(ffn, rel=0.01), preset

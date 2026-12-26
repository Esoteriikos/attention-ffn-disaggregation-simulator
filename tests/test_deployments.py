"""Pipeline round and iteration times on a toy model, checked by hand."""

import pytest

from afdsim import cost
from afdsim import deployments as d
from afdsim.hardware import Efficiency, GpuSpec, LinkSpec, Pool
from afdsim.model import AttentionSpec, ModelSpec, MoESpec

TOY = ModelSpec(
    name="toy",
    hidden=32,
    layers=3,
    attention=AttentionSpec(kind="gqa", heads=4, head_dim=8, kv_heads=2),
    dense_intermediate=64,
    moe=MoESpec(experts=4, top_k=2, expert_intermediate=16),
    first_k_dense=1,
)
GPU = GpuSpec(name="g", memory_gb=1, memory_bandwidth_gbps=1, peak_tflops={"bf16": 1})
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


def test_round_time_busiest_stage_or_loop_latency() -> None:
    # busiest stage x m dominates
    assert d.afd_round_time(1.0, 2.0, 0.5, 0.5, 3) == 6.0
    # loop latency dominates when m is small
    assert d.afd_round_time(1.0, 2.0, 0.5, 0.5, 1) == 4.0
    # link-bound
    assert d.afd_round_time(1.0, 1.0, 3.0, 0.5, 2) == 6.0


def test_round_time_matches_event_level_pipeline() -> None:
    """Simulate the four-stage loop with unit-capacity stages and compare the
    steady-state per-layer time with the closed form."""
    import simpy

    def event_pipeline(t_a: float, t_f: float, t_d: float, t_c: float, m: int, layers: int):
        env = simpy.Environment()
        stages = [simpy.Resource(env, 1) for _ in range(4)]
        times = [t_a, t_d, t_f, t_c]
        finished = {}

        def micro(i: int):
            for _layer in range(layers):
                for stage, t in zip(stages, times, strict=True):
                    with stage.request() as req:
                        yield req
                        yield env.timeout(t)
            finished[i] = env.now

        for i in range(m):
            env.process(micro(i))
        env.run()
        return max(finished.values())

    for args in [(1.0, 2.0, 0.5, 0.5, 3), (1.0, 1.0, 3.0, 0.5, 2), (2.0, 1.0, 0.3, 0.3, 4)]:
        layers = 50
        total = event_pipeline(*args, layers)
        per_layer = total / layers
        closed = d.afd_round_time(*args)
        # fill and drain add at most a few stage times to the total
        assert per_layer == pytest.approx(closed, rel=0.1), args


def test_instance_iteration_toy_decode() -> None:
    shape = d.InstanceShape(gpus=1)
    b = d.instance_iteration(TOY, POOL, shape, decode_tokens=2, decode_context=30)
    # attention per layer: proj 2*2*3072 + core 4*4*8*30 = 12288 + 3840 flops;
    # bytes: weights 6144 + kv (30+2)*64 = 2048 -> 8192 B -> 8.192 us at 1 GB/s
    attn_layer = max((12288 + 3840) / 1e12, 8192 / 1e9)
    dense = max(2 * 2 * 6144 / 1e12, 6144 * 2 / 1e9)
    moe_c = cost.moe_ffn_layer(TOY, 2)
    moe = max(moe_c.flops / 1e12, moe_c.bytes / 1e9)
    assert b.attention == pytest.approx(3 * attn_layer)
    assert b.ffn == pytest.approx(dense + 2 * moe)
    assert b.comm == 0.0
    assert b.total == pytest.approx(b.attention + b.ffn)


def test_instance_iteration_empty() -> None:
    assert d.instance_iteration(TOY, POOL, d.InstanceShape(1)).total == 0.0


def test_afd_step_overlap_and_links() -> None:
    cfg = d.AttentionFFN(
        prefill=d.InstanceShape(1),
        prefill_instances=1,
        attention_instances=2,
        attention_gpus=1,
        ffn_gpus=2,
        micro_batches=2,
    )
    b = d.afd_step(TOY, POOL, cfg, [(4, 40.0), (4, 40.0)])
    assert b.total > 0
    # stage busy times overlap, so total is below their sum
    assert b.overlap >= 0
    # 2 MoE layers of 8 tokens: dispatch bytes per layer = 8 * fanout * 32 * 2
    fanout = cost.expected_fanout(2, 2, experts=4)
    assert b.bytes_dispatch == pytest.approx(2 * 8 * fanout * 32 * 2)
    assert b.bytes_combine == pytest.approx(b.bytes_dispatch)


def test_afd_step_dense_layers_counted_once() -> None:
    cfg = d.AttentionFFN(
        prefill=d.InstanceShape(1),
        prefill_instances=1,
        attention_instances=1,
        attention_gpus=1,
        ffn_gpus=1,
        micro_batches=1,
    )
    b = d.afd_step(TOY, POOL, cfg, [(1, 10.0)])
    dense_c = cost.attention_layer(TOY, 1, 10) + cost.dense_ffn_layer(TOY, 1)
    t_dense = dense_c.time(GPU, "bf16", POOL.efficiency)
    t_a = cost.attention_layer(TOY, 1, 10).time(GPU, "bf16", POOL.efficiency)
    t_f = cost.moe_ffn_layer(TOY, 1, ep=1).time(GPU, "bf16", POOL.efficiency)
    out, back = cost.afd_layer_bytes(TOY, 1, 1)
    t_d = LINK.transfer_time(out)
    t_c = LINK.transfer_time(back)
    expected = t_dense + 2 * d.afd_round_time(t_a, t_f, t_d, t_c, 1)
    assert b.total == pytest.approx(expected)


def test_shapes_validate() -> None:
    with pytest.raises(ValueError):
        d.InstanceShape(gpus=4, attention_tp=3)
    with pytest.raises(ValueError):
        d.AttentionFFN(d.InstanceShape(1), 1, 1, 4, 2, attention_tp=3)
    assert d.InstanceShape(8, 2).dp == 4


def test_prefill_batch_reads_weights_once_and_splits_evenly_over_ranks() -> None:
    fast_memory = Pool(
        name="compute-bound",
        gpu=GpuSpec("g", 1, 1e9, {"bf16": 1}),
        gpu_count=8,
        gpus_per_node=8,
        intra_node_link=LINK,
        inter_node_link=LINK,
        efficiency=Efficiency(1.0, 1.0, 1.0),
    )
    chunks = [(8, 0)] * 4
    one = d.instance_iteration(TOY, fast_memory, d.InstanceShape(1), prefill_chunks=chunks)
    four = d.instance_iteration(TOY, fast_memory, d.InstanceShape(4), prefill_chunks=chunks)
    assert four.attention == pytest.approx(one.attention / 4)
    # memory-bound pool: 4 prompts share one read of the 6144 weight bytes
    b = d.instance_iteration(TOY, POOL, d.InstanceShape(1), prefill_chunks=chunks)
    assert b.attention == pytest.approx(3 * (6144 + 32 * 64) / 1e9)


def test_kv_transfer_uses_one_ranks_nics_and_the_right_link() -> None:
    slow = LinkSpec(name="slow", bandwidth_gbps=0.1, latency_us=0)
    pool = Pool("two-tier", GPU, 8, 4, LINK, slow, efficiency=Efficiency(1.0, 1.0, 1.0))
    one, wide = d.InstanceShape(2), d.InstanceShape(2, attention_tp=2)
    nbytes = 10 * 3 * 64  # 10 tokens, 3 layers, 64 B
    inside = d.PrefillDecode(one, 1, one, 1)  # 4 GPUs: one node
    across = d.PrefillDecode(one, 1, one, 2)  # 6 GPUs: spans nodes
    assert d.kv_transfer_time(TOY, pool, inside, 10, one, one) == pytest.approx(nbytes / 1e9)
    assert d.kv_transfer_time(TOY, pool, across, 10, one, one) == pytest.approx(nbytes / 1e8)
    # two GPUs of a tensor-parallel group send in parallel; the narrower end limits
    assert d.kv_transfer_time(TOY, pool, across, 10, wide, wide) == pytest.approx(nbytes / 2e8)
    assert d.kv_transfer_time(TOY, pool, across, 10, wide, one) == pytest.approx(nbytes / 1e8)

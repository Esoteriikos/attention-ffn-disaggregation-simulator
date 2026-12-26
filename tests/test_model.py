"""Parameter counts and KV sizes against published numbers."""

import pytest

from afdsim.model import AttentionSpec, ModelSpec, MoESpec, list_model_presets, load_model_preset


@pytest.mark.parametrize(
    ("preset", "total_b", "active_b"),
    [
        ("deepseek-v3", 671, 37),
        ("qwen3-235b-a22b", 235, 22),
        ("qwen3-30b-a3b", 30, 3),
        ("step-3", 316, 38),
        ("mixtral-8x22b", 141, 39),
        ("llama-3.1-8b", 8, 7.5),
        ("llama-3.1-70b", 70, 69),
        ("kimi-k2", 1000, 32),
        ("minimax-m2.5", 229, 10),
    ],
)
def test_param_counts_match_published(preset: str, total_b: float, active_b: float) -> None:
    m = load_model_preset(preset)
    assert m.total_params / 1e9 == pytest.approx(total_b, rel=0.05)
    assert m.active_params / 1e9 == pytest.approx(active_b, rel=0.06)


def test_kv_bytes_per_token_match_step3_tables() -> None:
    # arXiv:2507.19427 Table 2: KV bytes per decoded token at 8K context.
    ctx = 8192
    assert load_model_preset("step-3").kv_bytes_per_token * ctx == pytest.approx(2.56e8, rel=0.01)
    assert load_model_preset("deepseek-v3").kv_bytes_per_token * ctx == pytest.approx(
        2.88e8, rel=0.01
    )
    assert load_model_preset("qwen3-235b-a22b").kv_bytes_per_token * ctx == pytest.approx(
        7.89e8, rel=0.01
    )


def test_qwen3_kv_per_token_matches_afd_ledger() -> None:
    # arXiv:2608.04502 Sec. 2.1: BF16 KV is 188 KiB per token for Qwen3-235B.
    m = load_model_preset("qwen3-235b-a22b")
    bf16 = m.kv_bytes_per_token * 2  # preset is fp8
    assert bf16 / 1024 == pytest.approx(188, rel=0.01)


def test_toy_gqa_hand_count() -> None:
    attn = AttentionSpec(kind="gqa", heads=4, head_dim=8, kv_heads=2)
    m = ModelSpec(
        name="toy",
        hidden=32,
        layers=2,
        attention=attn,
        dense_intermediate=64,
        moe=MoESpec(experts=4, top_k=2, expert_intermediate=16),
        first_k_dense=1,
    )
    # q 32*32, k 32*16, v 32*16, o 32*32 = 3072 per layer
    assert m.attention_params_per_layer == 3072
    assert m.dense_layers == 1 and m.moe_layers == 1
    assert m.dense_ffn_params_per_layer == 3 * 32 * 64
    assert m.moe_ffn_params_per_layer == 4 * 3 * 32 * 16
    assert m.total_params == 2 * 3072 + 3 * 32 * 64 + 4 * 3 * 32 * 16
    assert m.kv_bytes_per_token_per_layer == 2 * 2 * 8 * 2  # bf16


def test_presets_all_load() -> None:
    for name in list_model_presets():
        load_model_preset(name)

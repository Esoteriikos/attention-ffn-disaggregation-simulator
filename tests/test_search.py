import dataclasses

import pytest

from afdsim import deployments as d
from afdsim.cli import main
from afdsim.hardware import ROOFLINE, Efficiency, GpuSpec, LinkSpec, Pool, load_pool_preset
from afdsim.model import AttentionSpec, ModelSpec, MoESpec, load_model_preset
from afdsim.network import Fabric
from afdsim.search import Estimator, Targets, candidates, confirm, optimal_attention_ratio, search

TOY = ModelSpec(
    name="toy",
    hidden=32,
    layers=3,
    attention=AttentionSpec(kind="gqa", heads=4, head_dim=8, kv_heads=2),
    dense_intermediate=64,
    moe=MoESpec(experts=4, top_k=2, expert_intermediate=16),
    first_k_dense=1,
)
GPU = GpuSpec(name="g", memory_gb=0.0005, memory_bandwidth_gbps=1, peak_tflops={"bf16": 1})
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


def test_search_returns_every_family_and_respects_targets() -> None:
    t = Targets(prompt=16, output=8, tpot_ms=1e6, ttft_ms=1e9)
    res = search(TOY, POOL, 8, t, top=5)
    assert res.evaluated > 10
    assert set(res.best_per_kind) == {"colocated", "prefill-decode", "attention-ffn"}
    for e in res.best:
        assert e.tpot_ms <= t.tpot_ms and e.ttft_ms <= t.ttft_ms
        assert e.deployment.gpus <= 8
    # ranking is by total tokens per second on the budget
    vals = [e.tokens_per_s for e in res.best]
    assert vals == sorted(vals, reverse=True)


def test_tight_tpot_target_drops_candidates() -> None:
    loose = search(TOY, POOL, 8, Targets(prompt=16, output=8, tpot_ms=1e6, ttft_ms=1e9))
    tight = search(TOY, POOL, 8, Targets(prompt=16, output=8, tpot_ms=1e-9, ttft_ms=1e9))
    assert loose.best and not tight.best


def test_estimate_colocated_batch_grows_with_capacity() -> None:
    dep = d.Colocated(d.InstanceShape(1), 1)
    t = Targets(prompt=16, output=8, tpot_ms=1e6, ttft_ms=1e9)
    e = Estimator(TOY, POOL, t).estimate(dep)
    assert e is not None and e.batch_per_instance >= 1
    assert e.tokens_per_s == pytest.approx(t.busy_max * e.batch_per_instance / (e.tpot_ms / 1e3))


def test_simulator_serves_what_the_search_predicts() -> None:
    """Below capacity every family must serve the offered load at steady state."""
    t = Targets(prompt=16, output=8, tpot_ms=1e6, ttft_ms=1e9)
    for kind, e in search(TOY, POOL, 8, t).best_per_kind.items():
        r = confirm(TOY, POOL, e, t, load=0.6)
        assert r["steady_tokens_per_s"] == pytest.approx(r["offered_tokens_per_s"], rel=0.15), kind


def test_disaggregated_families_get_the_same_prefill_range() -> None:

    counts: dict[str, set[tuple[int, int]]] = {"prefill-decode": set(), "attention-ffn": set()}
    for c in candidates(TOY, POOL, 8):
        if c.kind in counts:
            counts[c.kind].add((c.prefill.gpus, c.prefill_instances))
    # AFD needs at least one attention and one FFN GPU, so it loses only the last count
    assert {p for p in counts["prefill-decode"] if p[0] * p[1] <= 6} == counts["attention-ffn"]


def test_optimal_ratio_reproduces_paper_values() -> None:
    """arXiv:2601.21351 v1 Sec. 5.4: r* = 7.08, 9.34, 10.31 at B = 128, 256, 512
    with the paper's fitted coefficients, mu_P = 100, mu_D = 500, N = 10,000."""
    coeffs = dict(alpha_a=1.65e-3, beta_a=50, alpha_f=0.083, beta_f=100, alpha_c=0.022, beta_c=20)
    mu_p, mu_d, n = 100, 500, 10_000
    for b, expected in [(128, 7.08), (256, 9.34), (512, 10.31)]:
        t_bar = (mu_p + mu_d) * b - mu_d * b * b / n
        r = optimal_attention_ratio(batch=b, token_load=t_bar, **coeffs)
        assert r["r_star"] == pytest.approx(expected, rel=0.01), b


def test_search_cli_small(capsys, tmp_path) -> None:
    out = tmp_path / "s.json"
    rc = main(
        [
            "search",
            "--model",
            "qwen3-30b-a3b",
            "--hardware",
            "h100-ib",
            "--gpus",
            "8",
            "--prompt",
            "512",
            "--output",
            "64",
            "--tpot",
            "100",
            "--simulate",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert out.exists()
    assert "best of each family" in capsys.readouterr().out


def test_every_kind_may_split_experts_within_a_node() -> None:
    pool = load_pool_preset("h800-roce")
    model = load_model_preset("deepseek-v3")
    split = {k: False for k in ("colocated", "prefill-decode", "attention-ffn")}
    for dep in candidates(model, pool, 64):
        shapes = [getattr(dep, a) for a in ("shape", "prefill", "decode") if hasattr(dep, a)]
        split[dep.kind] |= any(s.ffn_tp == 8 for s in shapes)
    assert all(split.values())
    # one NVLink domain has no node to split over
    rack = load_pool_preset("gb200-nvl72")
    for dep in candidates(model, rack, 72):
        assert getattr(dep, "ffn_tp", 1) == 1


def test_overheads_change_the_winner_on_gb200() -> None:
    """The measured runs have attention-FFN ahead of co-located serving here;
    the plain roofline does not (results/validation.json)."""
    model, pool = load_model_preset("qwen3-235b-a22b"), load_pool_preset("gb200-nvl72")
    targets = Targets(prompt=8192, output=1024, tpot_ms=50, ttft_ms=5000)
    fitted = search(model, pool, 72, targets).best_per_kind
    plain = search(model, dataclasses.replace(pool, efficiency=ROOFLINE), 72, targets).best_per_kind
    assert fitted["attention-ffn"].tokens_per_s > fitted["colocated"].tokens_per_s
    assert plain["attention-ffn"].tokens_per_s < plain["colocated"].tokens_per_s


def test_every_kind_leaves_the_same_headroom() -> None:
    """A cap on some kinds only would decide the comparison by itself."""
    model, pool = load_model_preset("deepseek-v3"), load_pool_preset("h800-roce")
    best = [
        search(model, dataclasses.replace(pool, fabric=None), None, Targets(busy_max=b))
        for b in (0.9, 0.45)
    ]
    for kind, full in best[0].best_per_kind.items():
        half = best[1].best_per_kind[kind]
        assert half.tokens_per_s == pytest.approx(full.tokens_per_s / 2, rel=0.01)


def test_partial_prompts_cost_a_share_of_a_whole_one() -> None:
    """Two in five iterations with a prompt cost two fifths of a prompt extra,
    not a prompt of two fifths the length, whose attention is far cheaper."""
    dep, t = d.Colocated(d.InstanceShape(1), 1), Targets(16, 8, tpot_ms=1e6, ttft_ms=1e9)
    e = Estimator(TOY, POOL, t).estimate(dep)
    assert e is not None
    b = e.batch_per_instance
    whole, rest = divmod(b, t.output)
    without, with_one = (
        d.instance_iteration(TOY, POOL, dep.shape, b, b * t.mean_context, [(16, 0)] * n).total
        for n in (whole, whole + 1)
    )
    expected = without + rest / t.output * (with_one - without)
    assert e.tpot_ms == pytest.approx(expected * 1e3)


def test_fabric_changes_which_deployment_wins() -> None:
    """DeepSeek-V3 on 128 H800s. On a non-blocking fabric prefill-decode leads.
    With nodes scattered over 2:1 racks, attention-FFN does: its decode step hides
    the slower exchange behind other work and the co-located decode step cannot."""
    model, pool = load_model_preset("deepseek-v3"), load_pool_preset("h800-roce", 128)
    prefill = d.InstanceShape(16, 1, 8)
    split = d.PrefillDecode(prefill, 6, prefill, 2)
    afd = d.AttentionFFN(prefill, 6, 16, 1, 16, 2, 1, 8)
    speed = {}
    for name, fabric in (
        ("rail", Fabric("rail", 32)),
        ("racks", Fabric("tor", 4, 2, "ecmp", scattered=True)),
    ):
        estimator = Estimator(model, dataclasses.replace(pool, fabric=fabric), Targets())
        speed[name] = [estimator.estimate(x).tokens_per_s for x in (split, afd)]
    assert speed["rail"][0] > 1.05 * speed["rail"][1]
    assert speed["racks"][1] > 1.05 * speed["racks"][0]

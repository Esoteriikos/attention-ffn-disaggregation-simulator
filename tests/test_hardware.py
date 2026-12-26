import pytest

from afdsim.hardware import LinkSpec, list_pool_presets, load_gpus, load_links, load_pool_preset


def test_all_pools_load() -> None:
    for name in list_pool_presets():
        pool = load_pool_preset(name)
        assert pool.gpu_count > 0
        assert pool.nodes >= 1


def test_h100_ridge_point() -> None:
    gpu = load_gpus()["H100-SXM"]
    # 1979e12 / 3.35e12 = 590.7 FLOP per byte (Step-3 Table 4 gives 591)
    assert gpu.roofline_ridge("fp8") == pytest.approx(591, rel=0.01)


def test_links_have_sources() -> None:
    for link in load_links().values():
        assert link.sources, link.name


def test_transfer_time_latency_plus_bytes() -> None:
    link = LinkSpec(name="t", bandwidth_gbps=10, latency_us=100)
    # 100 us + 1 GB / 10 GB/s = 0.1 s
    assert link.transfer_time(1e9) == pytest.approx(0.1 + 100e-6)
    assert link.transfer_time(1e9, efficiency=0.5, lanes=2) == pytest.approx(0.1 + 100e-6)
    assert link.transfer_time(0) == 0.0


def test_pool_gpu_count_override() -> None:
    pool = load_pool_preset("h100-ib", gpu_count=16)
    assert pool.gpu_count == 16 and pool.nodes == 2

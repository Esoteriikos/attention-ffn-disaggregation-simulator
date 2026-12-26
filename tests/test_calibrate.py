"""The fit, its held-out split, and the terms it scales."""

import random
import statistics

import numpy as np
import pytest

from afdsim import calibrate, cost
from afdsim.deployments import afd_round_time
from afdsim.hardware import load_calibration
from afdsim.model import load_model_preset


def test_least_squares_recovers_known_parameters_and_respects_bounds() -> None:
    xs = np.linspace(0, 1, 9)
    lo, hi = np.array([-5.0, -5.0]), np.array([5.0, 5.0])

    def residuals(p: np.ndarray) -> np.ndarray:
        return np.exp(p[0] * xs) + p[1] - (np.exp(0.7 * xs) - 0.3)

    x = calibrate.least_squares(residuals, np.zeros(2), lo, hi)
    assert x == pytest.approx([0.7, -0.3], abs=1e-3)
    x = calibrate.least_squares(residuals, np.zeros(2), lo, np.array([0.5, 5.0]))
    assert x[0] <= 0.5


def test_a_fit_never_sees_the_model_it_is_judged_on(monkeypatch) -> None:
    seen: list[str] = []
    for name in ("colocated_log_errors", "afd_log_errors"):
        original = getattr(calibrate, name)

        def spy(preset, pool, original=original):
            seen.append(preset)
            return original(preset, pool)

        monkeypatch.setattr(calibrate, name, spy)
    calibrate.fit.cache_clear()
    calibrate.fit(("qwen3-235b-a22b",))
    assert set(seen) == {"qwen3-235b-a22b"}


def test_shipped_constants_are_the_fit_to_both_models() -> None:
    fitted = calibrate.as_fields(calibrate.fit(calibrate.MODELS))
    assert load_calibration() == pytest.approx(fitted, rel=0.02)


@pytest.mark.parametrize(("experts", "gpus"), [(128, 4), (128, 16), (256, 64)])
def test_busiest_expert_load_matches_sampling(experts: int, gpus: int) -> None:
    rnd = random.Random(0)
    g, worst = experts // gpus, []
    for _ in range(1500):  # a new set of popularities each time, scaled to mean 0, spread 1
        draw = [rnd.gauss(0, 1) for _ in range(experts)]
        mean, spread = statistics.fmean(draw), statistics.pstdev(draw)
        loads = [(sum(draw[i : i + g]) / g - mean) / spread for i in range(0, experts, g)]
        worst.append(max(loads))
    expected = 1 + statistics.mean(worst)
    assert cost.busiest_expert_load(experts, gpus, 1.0) == pytest.approx(expected, rel=0.03)


def test_one_expert_gpu_or_even_experts_have_no_hot_spot() -> None:
    assert cost.busiest_expert_load(128, 1, 3.0) == 1.0
    assert cost.busiest_expert_load(128, 64, 0.0) == 1.0


def test_streaming_overlaps_the_remote_stages() -> None:
    # in turn: loop 5+4+2+3 = 14 beats 2 x 5; streaming: loop 5+4 = 9 does not
    assert afd_round_time(5, 4, 2, 3, 2) == 14
    assert afd_round_time(5, 4, 2, 3, 2, streaming=True) == 10


def test_splitting_experts_over_a_server_evens_the_load() -> None:
    model = load_model_preset("step-3")
    skew = load_calibration()["expert_skew"]
    whole = cost.busiest_expert_load(model.moe.experts, 16, skew)
    split = cost.busiest_expert_load(model.moe.experts, 2, skew)
    assert split < 1.5 < whole
    # the shared expert sees every token, so uneven routing leaves it alone
    even = cost.moe_ffn_layer(model, 100, ep=16)
    hot = cost.moe_ffn_layer(model, 100, ep=16, load=2.0)
    shared = 2 * 100 / 16 * model.moe.shared_params(model.hidden)
    assert hot.flops - shared == pytest.approx(2 * (even.flops - shared))

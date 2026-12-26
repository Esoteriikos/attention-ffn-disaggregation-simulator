"""The load search and the commands of the vLLM serving script."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from afdsim.search import Targets

SCRIPT = Path(__file__).parents[1] / "scripts" / "gpu" / "serving.py"
spec = importlib.util.spec_from_file_location("serving", SCRIPT)
serving = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serving)


@pytest.mark.parametrize("guess", [3.0, 10.0, 40.0])
def test_load_search_closes_in_on_the_highest_rate(guess: float) -> None:
    def run(rate: float) -> dict:
        ok = rate <= 12.5
        return {
            "rate": rate,
            "failed": 0,
            "p99_ttft_ms": 200 if ok else 5000,
            "mean_tpot_ms": 30,
        }

    runs = serving.highest_load(run, Targets(), guess, 9)
    best = max(r["rate"] for r in runs if serving.holds(r, Targets()))
    assert best == pytest.approx(12.5, rel=0.05)


def test_failed_requests_do_not_count_as_served() -> None:
    run = {"failed": 1, "p99_ttft_ms": 1, "mean_tpot_ms": 1}
    assert not serving.holds(run, Targets())


def test_engine_commands() -> None:
    args = argparse.Namespace(hf_model="m", memory=0.9, prompt=1024, output=256)
    plain = serving.engine(args, range(8), 8100)
    assert plain[:3] == ["vllm", "serve", "m"]
    assert plain[plain.index("--data-parallel-size") + 1] == "8"
    assert "--kv-transfer-config" not in plain
    decode = serving.engine(args, range(4, 8), 8200, "kv_consumer")
    assert decode[decode.index("--data-parallel-size") + 1] == "4"
    config = json.loads(decode[decode.index("--kv-transfer-config") + 1])
    assert config["kv_role"] == "kv_consumer"

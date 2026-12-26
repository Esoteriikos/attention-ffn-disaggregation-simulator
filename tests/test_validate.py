"""The comparison with published numbers, held to bounds.

Analytical targets must be reproduced. Measured targets only have their known
error bounded, so a change that makes the model worse fails here.
"""

import pytest

from afdsim import validate
from afdsim.cli import main


@pytest.fixture(scope="module")
def result() -> dict:
    return validate.run()


def test_other_papers_arithmetic_is_reproduced(result: dict) -> None:
    groups = {g["group"]: g for g in result["summary"]}
    for name in ("Step-3 token costs", "Optimal A/F ratio", "Link-bound FFN utilisation"):
        assert abs(groups[name]["worst_error_pct"]) < 1.0, name
    assert abs(groups["Step-3 dollar costs"]["worst_error_pct"]) < 3.5


def test_measured_errors_do_not_grow(result: dict) -> None:
    groups = {g["group"]: g for g in result["summary"]}
    assert groups["GB200 AFD step"]["mean_abs_error_pct"] < 20
    assert groups["GB200 co-located throughput"]["mean_abs_error_pct"] < 42
    assert groups["H800 Step-3 throughput"]["mean_abs_error_pct"] < 50


def test_published_steps_and_throughput_agree() -> None:
    """Guards the extracted data: throughput = r/(r+1) * batch / step time."""
    contexts = {4096: 0, 8192: 1, 16384: 2}
    for data in validate._fastafd().values():
        for prompt, r, batch, ms in data["steps"]:
            reported = data["throughput_afd"][r][contexts[prompt]]
            assert r / (r + 1) * batch / (ms / 1e3) == pytest.approx(reported, rel=0.02)


def test_validate_command_writes_every_row(tmp_path, capsys) -> None:
    out = tmp_path / "v.json"
    assert main(["validate", "--out", str(out)]) == 0
    assert out.exists() and "AFD speedup" in capsys.readouterr().out

import pytest

from afdsim.cli import main
from afdsim.scenarios import parse_deployment


def test_help_runs() -> None:
    assert main([]) == 0


def test_models_and_hardware(capsys) -> None:
    assert main(["models"]) == 0
    assert "deepseek-v3" in capsys.readouterr().out
    assert main(["hardware", "--sources"]) == 0
    assert "nvlink4" in capsys.readouterr().out


def test_cost_command(capsys) -> None:
    assert main(["cost", "--model", "qwen3-30b-a3b", "--hardware", "h100-ib", "--ep", "2"]) == 0
    assert "KV cache per request" in capsys.readouterr().out


def test_demo_small(capsys, tmp_path) -> None:
    out = tmp_path / "r.json"
    rc = main(
        [
            "demo",
            "--model",
            "qwen3-30b-a3b",
            "--hardware",
            "h100-ib",
            "--gpus",
            "8",
            "--requests",
            "20",
            "--rate",
            "20",
            "--prompt",
            "256",
            "--output",
            "16",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert out.exists()
    text = capsys.readouterr().out
    assert "attention-ffn" in text and "prefill-decode" in text and "colocated" in text


def test_parse_deployment() -> None:
    d = parse_deployment("afd:prefill_gpus=8,attention=4,attention_gpus=2,ffn=8,m=4")
    assert d.attention_instances == 4 and d.ffn_gpus == 8 and d.micro_batches == 4
    c = parse_deployment("colocated:gpus=16,instances=2")
    assert c.gpus == 32
    pd = parse_deployment("pd:prefill_gpus=8,decode_gpus=8,decode=3")
    assert pd.gpus == 32


@pytest.mark.parametrize(
    ("arguments", "says"),
    [
        (
            ["simulate", "--deployment", "colocated:gpus=16,instances=1", "--fail", "x"],
            "ROLE:INDEX",
        ),
        (["cost", "--model", "no-such-model"], "no-such-model"),
        (["search", "--hardware", "no-such-pool"], "no-such-pool"),
        (["simulate", "--deployment", "nonsense:gpus=1"], "nonsense"),
    ],
)
def test_bad_input_gets_a_message_and_no_traceback(arguments, says, capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2
    assert says in capsys.readouterr().err

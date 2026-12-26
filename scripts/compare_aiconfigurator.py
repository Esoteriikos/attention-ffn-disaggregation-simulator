"""Score afdsim and NVIDIA's AIConfigurator on the same published GB200 runs.

AIConfigurator predicts from kernels profiled on GB200 and is published for Linux
x86-64 only, so this runs outside the package's own environment:

    uv run --python 3.12 --with aiconfigurator==0.12.0 \
        python scripts/compare_aiconfigurator.py --out results/aiconfigurator.json

Both tools get the batch, context and layout of each run. afdsim uses overheads
fitted on the other model's runs. AIConfigurator is tried with several kernel
tables. A run it has no data for is recorded with the reason, and each of its
settings is compared with afdsim on the runs that it does predict.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import platform
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

from aiconfigurator.cli.api import cli_estimate
from aiconfigurator_core.sdk.inference_summary import InferenceSummary

from afdsim.calibrate import MODELS, held_out_fits
from afdsim.hardware import ROOFLINE, load_pool_preset
from afdsim.published import (
    CONTEXTS,
    OUTPUT,
    afd_measured_step,
    colocated_step,
    fastafd,
    gb200_model,
)

HF_NAMES = {"qwen3-235b-a22b": "Qwen/Qwen3-235B-A22B-FP8", "minimax-m2.5": "MiniMaxAI/MiniMax-M2.5"}
# (kernel tables, precision of the attention projections). The default for these
# models is fp8_block. vLLM's table is very slow there at decode batch sizes, so
# bfloat16 is tried as well.
SETTINGS = {
    "vllm": ("vllm", "fp8_block"),
    "vllm, bf16 projections": ("vllm", "bfloat16"),
    "trtllm": ("trtllm", "fp8_block"),
}
NODE = 4  # GPUs per GB200 node


def predict(job: tuple[dict[str, Any], str]) -> tuple[float | None, str]:
    """(decode step in ms, reason if there is none) for one run and setting."""
    logging.disable(logging.WARNING)
    # These runs are known to have fitted. The check adds a safety margin and has
    # no effect on time.
    InferenceSummary.check_oom = lambda self: False
    InferenceSummary.check_kv_cache_oom = lambda self: False
    row, setting = job
    backend, projections = SETTINGS[setting]
    if row["kind"] == "colocated":
        layout = dict(mode="static_gen", batch_size=row["batch"], attention_dp_size=row["ep"])
        layout |= dict(moe_tp_size=1, moe_ep_size=row["ep"])
    else:
        layout = dict(mode="afd", n_a_nodes=row["ratio"], n_f_nodes=1, a_batch_size=row["batch"])
        layout |= dict(f_moe_ep_size=NODE, num_microbatches=2, pipeline_model="conservative")
        layout |= dict(afd_combined_with_pd=False)
    try:
        result = cli_estimate(
            HF_NAMES[row["model"]],
            "gb200",
            backend_name=backend,
            gemm_quant_mode=projections,
            kvcache_quant_mode="bfloat16",
            isl=row["prompt"],
            osl=OUTPUT,
            **layout,
        )
    except Exception as e:  # the reason goes into the results
        return None, f"{type(e).__name__}: {e}"[:200]
    return result.tpot, ""


def measured_rows() -> list[dict[str, Any]]:
    """Every measured run in tokens/s per GPU, with afdsim's predictions."""
    fits, out = held_out_fits(), []
    base = load_pool_preset("gb200-nvl72")
    for name in MODELS:
        model, data = gb200_model(name), fastafd()[name]
        pools = {
            "afdsim": dataclasses.replace(base, efficiency=fits[name]),
            "afdsim roofline": dataclasses.replace(base, efficiency=ROOFLINE),
        }
        for ep, measured in data["colocated"].items():
            for prompt, value in zip(CONTEXTS, measured, strict=True):
                batch = colocated_step(model, base, ep, prompt)[0]
                row = dict(kind="colocated", model=name, prompt=prompt, ep=ep, batch=batch)
                row |= dict(measured=value, tokens_per_step=batch)
                for key, pool in pools.items():
                    row[key] = batch / colocated_step(model, pool, ep, prompt)[1].total
                out.append(row)
        for prompt, ratio, batch, step_ms in data["steps"]:
            share = batch * ratio / (ratio + 1)
            row = dict(kind="attention-ffn", model=name, prompt=prompt, ratio=ratio, batch=batch)
            row |= dict(measured=share / step_ms * 1e3, tokens_per_step=share)
            for key, pool in pools.items():
                row[key] = share / afd_measured_step(model, pool, prompt, ratio, batch).total
            out.append(row)
    return out


def errors(rows: list[dict[str, Any]], tool: str) -> dict[str, float]:
    e = [(r[tool] / r["measured"] - 1) * 100 for r in rows]
    return {
        "mean_error_pct": round(statistics.fmean(e), 1),
        "mean_abs_error_pct": round(statistics.fmean(map(abs, e)), 1),
        "worst_error_pct": round(max(e, key=abs), 1),
    }


def summary(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for kind in ("colocated", "attention-ffn"):
        rows = [r for r in table if r["kind"] == kind]
        for setting in SETTINGS:
            have = [r for r in rows if r[setting]]
            line = {"kind": kind, "aiconfigurator": setting, "rows": len(have), "of": len(rows)}
            if have:
                for tool in (setting, "afdsim", "afdsim roofline"):
                    line["aiconfigurator_errors" if tool == setting else tool] = errors(have, tool)
            out.append(line)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/aiconfigurator.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.perf_counter()
    table = measured_rows()
    jobs = [(row, setting) for setting in SETTINGS for row in table]
    with ProcessPoolExecutor(args.workers) as pool:
        answers = list(pool.map(predict, jobs, chunksize=4))
    refused: dict[str, str] = {}
    for (row, setting), (step_ms, why) in zip(jobs, answers, strict=True):
        row[setting] = row["tokens_per_step"] / step_ms * 1e3 if step_ms else None
        if why:
            refused.setdefault(f"{setting}, {row['model']}, {row['kind']}", why)
    result = {
        "command": "python scripts/compare_aiconfigurator.py",
        "measurements": "arXiv:2611.07149v1, vLLM 0.31.0 and FastAFD on GB200 NVL72",
        "aiconfigurator": version("aiconfigurator"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seconds": round(time.perf_counter() - start, 1),
        "unit": "tokens/s per GPU",
        "summary": summary(table),
        "refused": refused,
        "rows": [
            {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()} for row in table
        ],
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for line in result["summary"]:
        print(line)
    print(json.dumps(refused, indent=1), result["seconds"], "s")


if __name__ == "__main__":
    main()

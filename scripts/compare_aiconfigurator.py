"""Score afdsim and NVIDIA's AIConfigurator on the same published GB200 runs.

AIConfigurator predicts from kernels profiled on GB200 and is published for Linux
x86-64 only, so this runs outside the package's own environment:

    uv run --python 3.12 --with aiconfigurator==0.12.0 \
        python scripts/compare_aiconfigurator.py --out results/aiconfigurator.json

Both tools get the batch, context and layout of each run. afdsim uses overheads
fitted on the other model's runs. A run that AIConfigurator refuses is recorded
with its reason and left out of both scores.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from aiconfigurator.cli.api import cli_estimate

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
NODE = 4  # GPUs per GB200 node


def estimate(model: str, prompt: int, **layout: Any) -> Any:
    return cli_estimate(
        HF_NAMES[model],
        "gb200",
        backend_name="vllm",
        isl=prompt,
        osl=OUTPUT,
        kvcache_quant_mode="bf16",
        **layout,
    )


def colocated(model: str, prompt: int, ep: int, batch: int) -> tuple[float, Any]:
    """(tokens/s per GPU, raw result) of data-parallel attention over ``ep`` GPUs."""
    r = estimate(
        model,
        prompt,
        mode="static_gen",
        batch_size=batch,
        tp_size=1,
        attention_dp_size=ep,
        moe_tp_size=1,
        moe_ep_size=ep,
    )
    return batch / (r.tpot / 1e3), r


def afd(model: str, prompt: int, ratio: int, batch: int) -> tuple[float, Any]:
    r = estimate(
        model,
        prompt,
        mode="afd",
        n_a_nodes=ratio,
        n_f_nodes=1,
        a_tp_size=1,
        a_batch_size=batch,
        f_moe_ep_size=NODE,
        num_microbatches=2,
        pipeline_model="conservative",
        afd_combined_with_pd=False,
    )
    return batch / (r.tpot / 1e3) * ratio / (ratio + 1), r


def attempt(call: Any, *args: Any) -> tuple[float | None, Any, str]:
    try:
        value, raw = call(*args)
        return value, raw, ""
    except Exception as e:  # the reason goes into the results
        return None, None, f"{type(e).__name__}: {e}"[:300]


def rows() -> list[dict[str, Any]]:
    """Every measured run, in tokens/s per GPU."""
    fits, out = held_out_fits(), []
    base = load_pool_preset("gb200-nvl72")
    for name in MODELS:
        model, data = gb200_model(name), fastafd()[name]
        pools = {
            "afdsim": dataclasses.replace(base, efficiency=fits[name]),
            "afdsim_roofline": dataclasses.replace(base, efficiency=ROOFLINE),
        }
        for ep, measured in data["colocated"].items():
            for prompt, value in zip(CONTEXTS, measured, strict=True):
                batch = colocated_step(model, base, ep, prompt)[0]
                theirs, raw, why = attempt(colocated, name, prompt, ep, batch)
                row = dict(kind="colocated", model=name, prompt=prompt, ep=ep, batch=batch)
                row |= dict(measured=value, aiconfigurator=theirs, refused=why)
                for key, pool in pools.items():
                    row[key] = batch / colocated_step(model, pool, ep, prompt)[1].total
                out.append(row | {"_raw": raw})
        for prompt, ratio, batch, step_ms in data["steps"]:
            share = batch * ratio / (ratio + 1)
            theirs, raw, why = attempt(afd, name, prompt, ratio, batch)
            row = dict(kind="attention-ffn", model=name, prompt=prompt, ratio=ratio, batch=batch)
            row |= dict(measured=share / step_ms * 1e3, aiconfigurator=theirs, refused=why)
            for key, pool in pools.items():
                row[key] = share / afd_measured_step(model, pool, prompt, ratio, batch).total
            out.append(row | {"_raw": raw})
    return out


TOOLS = ("aiconfigurator", "afdsim", "afdsim_roofline")


def summary(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for kind in ("colocated", "attention-ffn"):
        scored = [r for r in table if r["kind"] == kind and r["aiconfigurator"]]
        for tool in TOOLS:
            errors = [(r[tool] / r["measured"] - 1) * 100 for r in scored]
            if errors:
                out.append(
                    {
                        "kind": kind,
                        "tool": tool,
                        "rows": len(errors),
                        "mean_error_pct": round(statistics.fmean(errors), 1),
                        "mean_abs_error_pct": round(statistics.fmean(map(abs, errors)), 1),
                        "worst_error_pct": round(max(errors, key=abs), 1),
                    }
                )
    return out


def choices(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The best width, ratio and AFD speedup that each source implies."""
    out = []
    for name in MODELS:
        for prompt in CONTEXTS:
            mine = [r for r in table if (r["model"], r["prompt"]) == (name, prompt)]
            for source in ("measured", *TOOLS):
                have = [r for r in mine if r[source] and r["aiconfigurator"]]
                co = [r for r in have if r["kind"] == "colocated"]
                split = [r for r in have if r["kind"] == "attention-ffn"]
                if co and split:
                    a, b = (max(x, key=lambda r: r[source]) for x in (co, split))
                    speedup = round(b[source] / a[source], 3)
                    out.append(dict(model=name, prompt=prompt, source=source, ep=a["ep"]))
                    out[-1] |= dict(ratio=b["ratio"], speedup=speedup)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/aiconfigurator.json"))
    parser.add_argument("--inspect", action="store_true", help="print one raw result of each kind")
    args = parser.parse_args()
    start = time.perf_counter()
    table = rows()
    seen: set[str] = set()
    backends: set[str] = set()
    for r in table:
        raw = r.pop("_raw")
        if raw is not None:
            backends.add(f"{raw.backend_name} {raw.backend_version}")
        if args.inspect and raw is not None and r["kind"] not in seen:
            seen.add(r["kind"])
            print(r, raw.tpot, raw.raw, raw.per_ops_data, raw.per_ops_source, sep="\n")
    result = {
        "command": "python scripts/compare_aiconfigurator.py",
        "measurements": "arXiv:2611.07149v1, vLLM 0.31.0 and FastAFD on GB200 NVL72",
        "versions": {
            "aiconfigurator": version("aiconfigurator"),
            "kernel_tables": sorted(backends),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "seconds": round(time.perf_counter() - start, 1),
        "summary": summary(table),
        "choices": choices(table),
        "rows": table,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for line in result["summary"] + result["choices"]:
        print(line)
    print({r["refused"] for r in table if r["refused"]})


if __name__ == "__main__":
    main()

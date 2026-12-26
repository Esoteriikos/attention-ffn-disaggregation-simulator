"""Serve a model with vLLM, co-located and prefill-decode, and find the load each holds.

Runs on one node with eight or more GPUs and vLLM 0.36 with the NIXL connector:

    pip install "vllm==0.36.0" nixl
    python scripts/gpu/serving.py --hardware h100-ib --gpus 8 \
        --proxy vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
        --out results/gpu-serving.json

Each layout takes Poisson arrivals from ``vllm bench serve``. The highest request
rate at which the latency targets hold is found by bisection and set beside
afdsim's prediction for the same layout.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

from afdsim.deployments import Colocated, InstanceShape, PrefillDecode
from afdsim.hardware import resolve_pool
from afdsim.model import resolve_model
from afdsim.search import Estimator, Targets

FIRST_PORT, PROXY_PORT, SIDE_PORT = 8100, 8192, 5600


def engine(args: argparse.Namespace, gpus: range, port: int, role: str = "") -> list[str]:
    """One vLLM instance with data-parallel attention and expert parallelism."""
    command = [
        *("vllm", "serve", args.hf_model, "--port", str(port)),
        *("--tensor-parallel-size", "1", "--data-parallel-size", str(len(gpus))),
        *("--gpu-memory-utilization", str(args.memory), "--no-enable-prefix-caching"),
        *("--max-model-len", str(args.prompt + args.output + 8)),
        "--enable-expert-parallel",
    ]
    if role:
        config = {
            "kv_connector": "NixlConnector",
            "kv_role": role,
            "kv_load_failure_policy": "fail",
        }
        command += ["--kv-transfer-config", json.dumps(config)]
    return command


def wait_until_ready(ports: list[int], processes: list[subprocess.Popen], minutes: float) -> None:
    deadline = time.monotonic() + minutes * 60
    for port in ports:
        while True:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("a server stopped while loading, see its log")
            with contextlib.suppress(urllib.error.URLError, ConnectionError, TimeoutError):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                    break
            if time.monotonic() > deadline:
                raise TimeoutError(f"port {port} was not ready in {minutes:g} minutes")
            time.sleep(5)


@contextlib.contextmanager
def served(args: argparse.Namespace, layout: str, logs: Path) -> Iterator[int]:
    """Start the servers of ``layout`` and yield the port that takes requests."""
    n = args.gpus
    if layout == "colocated":
        parts = [(range(n), "")]
    else:
        p = args.prefill_gpus
        parts = [(range(p), "kv_producer"), (range(p, n), "kv_consumer")]
    processes: list[subprocess.Popen] = []
    files = []

    def launch(command: list[str], name: str, **env: str) -> None:
        files.append(open(logs / f"{layout}-{name}.log", "w"))  # noqa: SIM115
        processes.append(
            subprocess.Popen(
                command, stdout=files[-1], stderr=subprocess.STDOUT, env=os.environ | env
            )
        )

    try:
        ports = []
        for i, (gpus, role) in enumerate(parts):
            ports.append(FIRST_PORT + 100 * i)
            launch(
                engine(args, gpus, ports[-1], role),
                role or "server",
                CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
                UCX_NET_DEVICES="all",
                # each data-parallel rank takes the next port
                VLLM_NIXL_SIDE_CHANNEL_PORT=str(SIDE_PORT + 100 * i),
            )
        wait_until_ready(ports, processes, args.load_minutes)
        if len(parts) == 1:
            yield ports[0]
            return
        proxy = [sys.executable, str(args.proxy), "--port", str(PROXY_PORT)]
        proxy += ["--prefiller-hosts", "127.0.0.1", "--prefiller-ports", str(ports[0])]
        proxy += ["--decoder-hosts", "127.0.0.1", "--decoder-ports", str(ports[1])]
        launch(proxy, "proxy")
        time.sleep(10)
        yield PROXY_PORT
    finally:
        for p in processes:
            p.terminate()
        for p in processes:
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in files:
            f.close()


def bench(args: argparse.Namespace, port: int, rate: float) -> dict[str, Any]:
    """One run of ``vllm bench serve`` at ``rate`` requests per second."""
    with tempfile.TemporaryDirectory() as folder:
        command = [
            *("vllm", "bench", "serve", "--model", args.hf_model),
            *("--host", "127.0.0.1", "--port", str(port), "--endpoint", "/v1/completions"),
            *("--dataset-name", "random", "--ignore-eos"),
            *("--random-input-len", str(args.prompt), "--random-output-len", str(args.output)),
            *("--request-rate", f"{rate:.4f}", "--num-prompts", str(round(rate * args.seconds))),
            *("--percentile-metrics", "ttft,tpot,itl", "--metric-percentiles", "50,99"),
            *("--save-result", "--result-dir", folder, "--result-filename", "run.json"),
        ]
        subprocess.run(command, check=True)
        result = json.loads((Path(folder) / "run.json").read_text(encoding="utf-8"))
    keys = ("completed", "failed", "output_throughput", "p99_ttft_ms", "mean_tpot_ms")
    return {"rate": round(rate, 3)} | {k: result[k] for k in keys}


def holds(run: dict[str, Any], targets: Targets) -> bool:
    return (
        run["failed"] == 0
        and run["p99_ttft_ms"] <= targets.ttft_ms
        and run["mean_tpot_ms"] <= targets.tpot_ms
    )


def highest_load(run: Any, targets: Targets, guess: float, steps: int) -> list[dict[str, Any]]:
    """Every run made while bisecting the request rate, starting from a guess."""
    low, high, rate, runs = 0.0, None, guess, []
    for _ in range(steps):
        runs.append(run(rate))
        if holds(runs[-1], targets):
            low = rate
        else:
            high = rate
        rate = 2 * low if high is None else (low + high) / 2
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-model", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--model", default="qwen3-30b-a3b", help="the same model's afdsim preset")
    parser.add_argument("--hardware", default="h100-ib")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--prefill-gpus", type=int, default=4)
    parser.add_argument("--prompt", type=int, default=1024)
    parser.add_argument("--output", type=int, default=256)
    parser.add_argument("--tpot", type=float, default=50.0, help="mean, ms")
    parser.add_argument("--ttft", type=float, default=1000.0, help="99th percentile, ms")
    parser.add_argument("--seconds", type=float, default=120.0, help="arrivals in each run")
    parser.add_argument("--steps", type=int, default=6, help="runs for each layout")
    parser.add_argument("--memory", type=float, default=0.9)
    parser.add_argument("--load-minutes", type=float, default=30.0)
    parser.add_argument("--proxy", type=Path, required=True, help="vLLM's toy_proxy_server.py")
    parser.add_argument("--logs", type=Path, default=Path(".work/serving"))
    parser.add_argument("--out", type=Path, default=Path("results/gpu-serving.json"))
    args = parser.parse_args()
    args.logs.mkdir(parents=True, exist_ok=True)
    targets = Targets(args.prompt, args.output, args.tpot, args.ttft)
    estimator = Estimator(
        resolve_model(args.model), resolve_pool(args.hardware, args.gpus), targets
    )
    p = args.prefill_gpus
    layouts = {
        "colocated": Colocated(InstanceShape(args.gpus), 1),
        "prefill-decode": PrefillDecode(InstanceShape(p), 1, InstanceShape(args.gpus - p), 1),
    }
    rows = []
    for name, deployment in layouts.items():
        e = estimator.estimate(deployment)
        if e is None:
            raise SystemExit(f"{deployment.describe()} does not meet the targets in the model")
        with served(args, name, args.logs) as port:
            bench(args, port, max(1.0, e.tokens_per_s / args.output / 10))  # warm up
            runs = highest_load(
                lambda rate, port=port: bench(args, port, rate),
                targets,
                e.tokens_per_s / args.output,
                args.steps,
            )
        good = [r["output_throughput"] for r in runs if holds(r, targets)]
        rows.append(
            {
                "layout": name,
                "deployment": deployment.describe(),
                "measured_tokens_per_s_per_gpu": round(max(good) / args.gpus, 1) if good else None,
                "predicted_tokens_per_s_per_gpu": round(e.tokens_per_s_per_gpu, 1),
                "runs": runs,
            }
        )
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    result = {
        "gpu": gpu,
        "gpus": args.gpus,
        "vllm": version("vllm"),
        "model": args.hf_model,
        "targets": targets.__dict__,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

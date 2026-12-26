"""Command line entry point."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from afdsim import __version__, calibrate, cost, studies, validate
from afdsim.deployments import InstanceShape, instance_iteration
from afdsim.hardware import ROOFLINE, list_pool_presets, load_gpus, load_links, resolve_pool
from afdsim.model import list_model_presets, resolve_model
from afdsim.network import Fabric
from afdsim.scenarios import default_trio, parse_deployment
from afdsim.search import Targets, confirm, search
from afdsim.sim import Failure, simulate
from afdsim.workload import LengthDist, Workload


def _fmt(x: float, nd: int = 1) -> str:
    if x != x:  # nan
        return "-"
    return f"{x:.{nd}f}"


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    line = " | ".join(str(h).ljust(w) for h, w in zip(header, widths, strict=True))
    sep = "-+-".join("-" * w for w in widths)
    body = [" | ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join([line, sep, *body])


def _workload_from_args(args: argparse.Namespace) -> Workload:
    prompt = LengthDist(args.prompt_dist, mean=args.prompt, cv=args.prompt_cv)
    output = LengthDist(args.output_dist, mean=args.output, cv=args.output_cv)
    return Workload(args.rate, prompt, output, n_requests=args.requests, seed=args.seed)


def _add_workload_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rate", type=float, default=8.0, help="arrivals per second (Poisson)")
    p.add_argument("--requests", type=int, default=200, help="number of requests")
    p.add_argument("--prompt", type=float, default=1024, help="mean prompt tokens")
    p.add_argument("--prompt-dist", default="lognormal", help="fixed|uniform|lognormal|exponential")
    p.add_argument("--prompt-cv", type=float, default=1.0)
    p.add_argument("--output", type=float, default=256, help="mean output tokens")
    p.add_argument("--output-dist", default="lognormal")
    p.add_argument("--output-cv", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)


def _result_row(r: dict[str, Any]) -> list[str]:
    links = r["links"]
    link_util = ", ".join(
        f"{k.replace('afd-', '')} {v['utilisation'] * 100:.0f}%" for k, v in links.items()
    )
    return [
        r["deployment"].split(":")[0],
        str(r["gpus"]),
        _fmt(r["output_tokens_per_s"], 0),
        _fmt(r["output_tokens_per_s_per_gpu"]),
        _fmt(r["ttft_ms"]["p50"]),
        _fmt(r["ttft_ms"]["p99"]),
        _fmt(r["itl_ms"]["mean"], 2),
        _fmt(r["itl_ms"]["p99"], 2),
        link_util or "none",
    ]


RESULT_HEADER = [
    "deployment",
    "gpus",
    "out tok/s",
    "tok/s/gpu",
    "ttft p50 ms",
    "ttft p99 ms",
    "itl mean ms",
    "itl p99 ms",
    "link utilisation",
]


def cmd_models(args: argparse.Namespace) -> int:
    rows = []
    for name in list_model_presets():
        m = resolve_model(name)
        s = m.summary()
        rows.append(
            [
                name,
                str(s["layers"]),
                str(s["moe_layers"]),
                str(s["hidden"]),
                s["attention"],
                str(s["total_params_B"]),
                str(s["active_params_B"]),
                str(int(s["kv_bytes_per_token"])),
                f"{s['weight_dtype']}/{s['kv_dtype']}",
            ]
        )
    header = [
        "preset",
        "layers",
        "moe",
        "hidden",
        "attn",
        "total B",
        "active B",
        "kv B/tok",
        "w/kv",
    ]
    print(_table(rows, header))
    return 0


def cmd_hardware(args: argparse.Namespace) -> int:
    gpus = load_gpus()
    rows = [
        [
            n,
            str(g.memory_gb),
            str(g.memory_bandwidth_gbps),
            str(g.peak_tflops.get("bf16", "-")),
            str(g.peak_tflops.get("fp8", "-")),
            str(int(g.roofline_ridge("fp8"))) if "fp8" in g.peak_tflops else "-",
        ]
        for n, g in gpus.items()
    ]
    print(_table(rows, ["gpu", "GB", "GB/s", "bf16 TF", "fp8 TF", "fp8 ridge"]))
    print()
    rows = [
        [n, str(k.bandwidth_gbps), str(k.latency_us), "assumed" if k.latency_assumed else "spec"]
        for n, k in load_links().items()
    ]
    print(_table(rows, ["link", "GB/s per dir", "latency us", "latency source"]))
    print()
    rows = []
    for n in list_pool_presets():
        s = resolve_pool(n).summary()
        rows.append([n, s["gpu"], str(s["gpus"]), str(s["gpus_per_node"]), s["intra"], s["inter"]])
    print(_table(rows, ["pool", "gpu", "gpus", "per node", "intra-node", "inter-node"]))
    if args.sources:
        print()
        for n, g in gpus.items():
            for s in g.sources:
                print(f"{n}: {s}")
        for n, k in load_links().items():
            for s in k.sources:
                print(f"{n}: {s}")
    return 0


def cmd_cost(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    pool = resolve_pool(args.hardware)
    gpu, eff, dtype = pool.gpu, pool.efficiency, model.weight_dtype
    b, ctx = args.batch, args.context
    attn = cost.attention_layer(model, b, b * ctx)
    moe = cost.moe_ffn_layer(model, b, ep=args.ep) if model.moe else None
    dense = cost.dense_ffn_layer(model, b)
    print(f"{model.name} on {gpu.name}, decode step, batch {b}, context {ctx}, EP {args.ep}")
    rows = [
        [
            "attention (1 GPU, TP1)",
            f"{attn.flops / 1e9:.1f}",
            f"{attn.bytes / 1e6:.1f}",
            f"{attn.compute_time(gpu, dtype, eff) * 1e6:.0f}",
            f"{attn.memory_time(gpu, eff) * 1e6:.0f}",
        ]
    ]
    if moe:
        rows.append(
            [
                f"moe ffn (per GPU of EP{args.ep})",
                f"{moe.flops / 1e9:.1f}",
                f"{moe.bytes / 1e6:.1f}",
                f"{moe.compute_time(gpu, dtype, eff) * 1e6:.0f}",
                f"{moe.memory_time(gpu, eff) * 1e6:.0f}",
            ]
        )
    rows.append(
        [
            "dense ffn (1 GPU)",
            f"{dense.flops / 1e9:.1f}",
            f"{dense.bytes / 1e6:.1f}",
            f"{dense.compute_time(gpu, dtype, eff) * 1e6:.0f}",
            f"{dense.memory_time(gpu, eff) * 1e6:.0f}",
        ]
    )
    print(_table(rows, ["per layer", "GFLOP", "MB", "compute us", "memory us"]))
    kv = cost.kv_transfer_bytes(model, ctx)
    print(f"KV cache per request at {ctx} tokens: {kv / 1e6:.1f} MB")
    if model.moe:
        for groups in (1, 8, 16):
            out, back = cost.afd_layer_bytes(model, b, groups)
            print(
                f"AFD traffic per MoE layer, {groups} FFN group(s): "
                f"dispatch {out / 1e6:.2f} MB, combine {back / 1e6:.2f} MB"
            )
    shape = InstanceShape(args.ep, 1)
    step = instance_iteration(model, pool, shape, b, b * ctx)
    print(
        f"co-located decode step on {args.ep} GPUs: {step.total * 1e3:.2f} ms "
        f"(attention {step.attention * 1e3:.2f}, ffn {step.ffn * 1e3:.2f}, "
        f"comm {step.comm * 1e3:.2f})"
    )
    return 0


def _failure(text: str) -> Failure:
    try:
        return Failure.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _run_many(
    model,
    pool,
    deployments,
    workload,
    out: str | None,
    label: str,
    failures: Sequence[Failure] = (),
) -> list[dict]:
    results = []
    print(f"{model.name} on {pool.name}: {workload.describe()}")
    for dep in deployments:
        r = simulate(model, pool, dep, workload, failures=failures)
        r["model"] = model.name
        r["hardware"] = pool.summary()
        r["workload"] = workload.describe()
        results.append(r)
        print(f"  {dep.describe()}")
    print()
    print(_table([_result_row(r) for r in results], RESULT_HEADER))
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"label": label, "results": results}, indent=2), encoding="utf-8"
        )
        print(f"\nwrote {path}")
    return results


def cmd_simulate(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    pool = resolve_pool(args.hardware, args.gpus)
    deployments = [parse_deployment(d) for d in args.deployment]
    _run_many(model, pool, deployments, _workload_from_args(args), args.out, "simulate", args.fail)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    pool = resolve_pool(args.hardware, args.gpus)
    deployments = default_trio(model, pool, args.budget, args.micro_batches)
    _run_many(model, pool, deployments, _workload_from_args(args), args.out, "demo")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    pool = resolve_pool(args.hardware, args.gpus)
    if args.fabric:
        pool = dataclasses.replace(pool, fabric=FABRICS[args.fabric])
    if args.roofline:
        pool = dataclasses.replace(pool, efficiency=ROOFLINE)
    targets = Targets(
        prompt=args.prompt,
        output=args.output,
        tpot_ms=args.tpot,
        ttft_ms=args.ttft,
    )
    res = search(model, pool, args.budget, targets, top=args.top)
    print(
        f"{model.name} on {pool.name}, budget {res.budget} GPUs, prompt {targets.prompt}, "
        f"output {targets.output}, TPOT <= {targets.tpot_ms:g} ms, TTFT <= {targets.ttft_ms:g} ms"
    )
    print(f"{res.evaluated} placements evaluated\n")
    header = [
        "rank",
        "deployment",
        "batch/inst",
        "tpot ms",
        "ttft ms",
        "tok/s",
        "tok/s/gpu",
        "note",
    ]
    rows = [
        [
            str(i + 1),
            e.deployment.describe(),
            str(e.batch_per_instance),
            _fmt(e.tpot_ms),
            _fmt(e.ttft_ms, 0),
            _fmt(e.tokens_per_s, 0),
            _fmt(e.tokens_per_s_per_gpu),
            e.reason,
        ]
        for i, e in enumerate(res.best)
    ]
    print(_table(rows, header))
    print("\nbest of each family:")
    for kind, e in res.best_per_kind.items():
        links = ", ".join(f"{k} {v * 100:.0f}%" for k, v in e.link_utilisation.items())
        stage = ", ".join(f"{k.removesuffix('_ms')} {v:.1f}" for k, v in e.stage_ms.items())
        print(f"  {kind}: {e.deployment.describe()}")
        print(
            f"    {e.tokens_per_s_per_gpu:.1f} tok/s/gpu, step {stage} ms; links {links or 'none'}"
        )
    out: dict[str, Any] = res.as_dict()
    if args.simulate:
        print(
            f"\nevent simulator at {args.load * 100:.0f}% of each predicted capacity, "
            "steady-state window:"
        )
        sims = [
            confirm(model, pool, e, targets, args.load, args.seed)
            for e in res.best_per_kind.values()
        ]
        rows = [
            [
                r["kind"],
                str(r["requests"]),
                _fmt(r["offered_tokens_per_s"], 0),
                _fmt(r["steady_tokens_per_s"], 0),
                _fmt(r["predicted_tpot_ms"]),
                _fmt(r["itl_ms"]["mean"]),
                _fmt(r["itl_ms"]["p99"]),
                _fmt(r["ttft_ms"]["p99"], 0),
            ]
            for r in sims
        ]
        print(
            _table(
                rows,
                [
                    "deployment",
                    "requests",
                    "offered tok/s",
                    "served tok/s",
                    "tpot limit-batch ms",
                    "itl mean ms",
                    "itl p99 ms",
                    "ttft p99 ms",
                ],
            )
        )
        out["simulated"] = sims
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nwrote {path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    res = validate.run()
    rows = [
        [
            g["group"],
            g["kind"],
            str(g["rows"]),
            f"{g['mean_error_pct']:+.1f}",
            _fmt(g["mean_abs_error_pct"]),
            f"{g['worst_error_pct']:+.1f}",
            g["source"],
        ]
        for g in res["summary"]
    ]
    header = ["group", "kind", "rows", "mean err %", "mean |err| %", "worst %", "source"]
    print(_table(rows, header))
    print("\nbest configuration on GB200 NVL72, measured / predicted:")
    keys = ("ratio", "ep", "speedup")
    rows = [
        [c["model"], c["case"], *(f"{c[k + '_measured']} / {c[k + '_predicted']}" for k in keys)]
        for c in res["choices"]
    ]
    print(_table(rows, ["model", "workload", "A:F ratio", "co-located EP", "AFD speedup"]))
    if args.verbose:
        rows = [
            [r["case"], f"{r['published']:.4g}", f"{r['predicted']:.4g}", f"{r['error_pct']:+.1f}"]
            for r in res["rows"]
        ]
        print()
        print(_table(rows, ["case", "published", "predicted", "err %"]))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {path}")
    return 0


FABRICS: dict[str, Fabric | None] = {
    "NIC only": None,
    "rail, 1:1": Fabric("rail", 32),
    "racks, packed, 4:1": Fabric("tor", 4, 4, "ecmp"),
    "racks, scattered, 1:1 sprayed": Fabric("tor", 4, 1, "spray", scattered=True),
    "racks, scattered, 1:1 hashed": Fabric("tor", 4, 1, "ecmp", scattered=True),
    "racks, scattered, 2:1 hashed": Fabric("tor", 4, 2, "ecmp", scattered=True),
    "racks, scattered, 4:1 hashed": Fabric("tor", 4, 4, "ecmp", scattered=True),
}
KINDS = ("colocated", "prefill-decode", "attention-ffn")


def _write(path: str, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {p}")


def cmd_network(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    base = resolve_pool(args.hardware, args.gpus)
    targets = Targets(args.prompt, args.output, args.tpot, args.ttft)
    out: dict[str, Any] = {
        "model": model.name,
        "pool": base.name,
        "gpus": base.gpu_count,
        "targets": targets.__dict__,
        "fabrics": {},
    }
    rows = []
    for name, fabric in FABRICS.items():
        best = search(model, dataclasses.replace(base, fabric=fabric), None, targets).best_per_kind
        out["fabrics"][name] = {k: e.as_dict() for k, e in best.items()}
        speeds = [_fmt(best[k].tokens_per_s_per_gpu, 0) if k in best else "-" for k in KINDS]
        rows.append([name, *speeds])
    print(f"{model.name} on {base.gpu_count} GPUs of {base.name}, best tokens/s per GPU")
    print(_table(rows, ["fabric between nodes", *KINDS]))
    print("\nchosen layout:")
    for name, kinds in out["fabrics"].items():
        for e in kinds.values():
            print(f"  {name}: {e['deployment']}")
    if args.out:
        _write(args.out, out)
    return 0


def _study(args: argparse.Namespace) -> tuple[Any, Any, Targets, dict[str, Any]]:
    model = resolve_model(args.model)
    pool = resolve_pool(args.hardware, args.gpus)
    targets = Targets(args.prompt, args.output, args.tpot, args.ttft)
    head = {
        "model": model.name,
        "pool": pool.name,
        "gpus": pool.gpu_count,
        "targets": targets.__dict__,
    }
    return model, pool, targets, head


def cmd_sensitivity(args: argparse.Namespace) -> int:
    model, pool, targets, out = _study(args)
    out["rows"] = studies.sensitivity(model, pool, targets)
    rows = [
        [
            r["assumption"],
            f"x{r['factor']:g}",
            *(_fmt(r["tokens_per_s_per_gpu"].get(k, float("nan")), 0) for k in KINDS),
            r["winner"],
        ]
        for r in out["rows"]
    ]
    print(f"{model.name} on {pool.gpu_count} GPUs of {pool.name}, best tokens/s per GPU")
    print(_table(rows, ["assumption", "changed", *KINDS, "winner"]))
    if args.out:
        _write(args.out, out)
    return 0


def cmd_stress(args: argparse.Namespace) -> int:
    model, pool, targets, out = _study(args)
    out |= studies.stress(model, pool, targets)
    print(f"{model.name} on {pool.gpu_count} GPUs of {pool.name}")
    for name, note in (
        ("loads", "offered load as a share of predicted capacity"),
        ("failures", f"one instance lost for {studies.DOWN:g} s at {studies.FAIL_LOAD:.0%} load"),
    ):
        header = [k for k in out[name][0] if k != "deployment"]
        print(f"\n{note}:")
        print(_table([[str(r[k]) for k in header] for r in out[name]], header))
    if args.out:
        _write(args.out, out)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    res = calibrate.report(variants=args.variants)
    print("fitted constants:")
    for name, fields in res["fits"].items():
        print(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in fields.items()))
    if args.variants:
        rows = [
            [v["variant"], v["fitted_on"], str(v["parameters"]), *(_fmt(v[k]) for k in ERRORS)]
            for v in res["variants"]
        ]
        print("\nmean |error| % on the model left out of the fit:")
        print(
            _table(rows, ["variant", "fitted on", "params", "co-located", "attention-FFN", "mean"])
        )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {path}")
    return 0


ERRORS = ("held_out_colocated_pct", "held_out_afd_pct", "held_out_mean_pct")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="afdsim",
        description="Simulate co-located, prefill-decode and attention-FFN disaggregated serving.",
    )
    parser.add_argument("--version", action="version", version=f"afdsim {__version__}")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("models", help="list model presets")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("hardware", help="list GPU, link and pool presets")
    p.add_argument("--sources", action="store_true", help="print the spec-sheet citations")
    p.set_defaults(func=cmd_hardware)

    p = sub.add_parser("cost", help="per-layer cost breakdown for one decode step")
    p.add_argument("--model", default="deepseek-v3")
    p.add_argument("--hardware", default="h800-roce")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--ep", type=int, default=16, help="expert-parallel GPUs")
    p.set_defaults(func=cmd_cost)

    p = sub.add_parser("demo", help="run the three deployments on one budget")
    p.add_argument("--model", default="deepseek-v3")
    p.add_argument("--hardware", default="h800-roce")
    p.add_argument("--gpus", type=int, default=None, help="override the pool size")
    p.add_argument("--budget", type=int, default=None, help="GPUs to use (default: all)")
    p.add_argument("--micro-batches", type=int, default=3)
    p.add_argument("--out", default=None, help="write JSON results here")
    _add_workload_args(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("simulate", help="run given deployments")
    p.add_argument("--model", default="deepseek-v3")
    p.add_argument("--hardware", default="h800-roce")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument(
        "--deployment",
        action="append",
        required=True,
        help="colocated:gpus=16,tp=1,instances=2 | pd:... | afd:... (repeatable)",
    )
    p.add_argument(
        "--fail",
        action="append",
        type=_failure,
        default=[],
        metavar="ROLE:INDEX@SECONDS+DOWN",
        help="lose an instance, for example decode:0@30+60",
    )
    p.add_argument("--out", default=None)
    _add_workload_args(p)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("search", help="enumerate placements on a budget for a latency target")
    p.add_argument("--model", default="deepseek-v3")
    p.add_argument("--hardware", default="h800-roce")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--prompt", type=int, default=1024)
    p.add_argument("--output", type=int, default=256)
    p.add_argument("--tpot", type=float, default=50.0, help="time per output token target, ms")
    p.add_argument("--ttft", type=float, default=1000.0, help="time to first token target, ms")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--fabric", choices=sorted(FABRICS), help="replace the pool's network fabric")
    p.add_argument("--roofline", action="store_true", help="leave out the fitted overheads")
    p.add_argument("--simulate", action="store_true", help="confirm the best of each family")
    p.add_argument("--load", type=float, default=1.0, help="fraction of predicted capacity")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("network", help="compare the best placements across network fabrics")
    p.add_argument("--model", default="deepseek-v3")
    p.add_argument("--hardware", default="h800-roce")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--prompt", type=int, default=1024)
    p.add_argument("--output", type=int, default=256)
    p.add_argument("--tpot", type=float, default=50.0, help="time per output token target, ms")
    p.add_argument("--ttft", type=float, default=1000.0, help="time to first token target, ms")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_network)

    for name, text, run, gpus in (
        ("sensitivity", "change each assumption and search again", cmd_sensitivity, None),
        ("stress", "sweep the load and lose instances", cmd_stress, 128),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--model", default="deepseek-v3")
        p.add_argument("--hardware", default="h800-roce")
        p.add_argument("--gpus", type=int, default=gpus)
        p.add_argument("--prompt", type=int, default=1024)
        p.add_argument("--output", type=int, default=256)
        p.add_argument("--tpot", type=float, default=50.0, help="time per output token target, ms")
        p.add_argument("--ttft", type=float, default=1000.0, help="time to first token target, ms")
        p.add_argument("--out", default=None)
        p.set_defaults(func=run)

    p = sub.add_parser("validate", help="compare the model with published numbers")
    p.add_argument("--verbose", action="store_true", help="print every row")
    p.add_argument("--out", default="results/validation.json")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("calibrate", help="refit the overhead constants to published runs")
    p.add_argument("--variants", action="store_true", help="also score the rejected variants")
    p.add_argument("--out", default="results/calibration.json")
    p.set_defaults(func=cmd_calibrate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except (ValueError, KeyError, FileNotFoundError) as e:
        # A bad preset, deployment or failure. KeyError puts quotes round its text.
        parser.exit(2, f"afdsim: error: {e.args[0] if isinstance(e, KeyError) else e}\n")


if __name__ == "__main__":
    sys.exit(main())

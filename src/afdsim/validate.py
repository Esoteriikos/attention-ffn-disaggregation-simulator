"""Compare the model with numbers published in the cited papers.

Rows are of two kinds. ``analytical`` rows reproduce another paper's own
arithmetic from its stated inputs, so they check formulas and units.
``measured`` rows are runs on real GPUs, so they check the model against
hardware, first as a plain roofline and then with the overheads fitted by
``calibrate``. A calibrated row is always predicted by constants fitted to the
other model, so no row is judged by a fit that saw it.
"""

from __future__ import annotations

import dataclasses
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from afdsim import cost
from afdsim.calibrate import held_out_fits
from afdsim.deployments import AttentionFFN, InstanceShape, afd_step, instance_iteration
from afdsim.hardware import (
    ROOFLINE,
    Efficiency,
    Pool,
    load_calibration,
    load_gpus,
    load_pool_preset,
)
from afdsim.model import load_model_preset
from afdsim.published import CONTEXTS, afd_measured_step, colocated_step, fastafd, gb200_model
from afdsim.search import optimal_attention_ratio

PEAK = Efficiency(mfu=1.0, memory=1.0, link=1.0)


@dataclass(frozen=True)
class Row:
    group: str
    source: str
    kind: str  # analytical | measured
    case: str
    published: float
    predicted: float

    @property
    def error_pct(self) -> float:
        return (self.predicted / self.published - 1) * 100

    def as_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "error_pct": round(self.error_pct, 2)}


def step3_tables() -> Iterable[Row]:
    """Bytes, FLOPs and dollars per decoded token (Step-3, Tables 2, 3 and 6)."""
    src = "arXiv:2507.19427 Tables 2, 3, 6"
    # context: KV bytes, attention core FLOPs, projection FLOPs, FFN FLOPs
    counts = {
        ("step-3", 8192): (2.56e8, 3.27e10, 2.07e10, 5.33e10),
        ("step-3", 32768): (1.02e9, 1.31e11, 2.07e10, 5.33e10),
        ("deepseek-v3", 8192): (2.88e8, 1.47e11, 2.28e10, 4.84e10),
        ("deepseek-v3", 32768): (1.15e9, 5.89e11, 2.28e10, 4.84e10),
        ("qwen3-235b-a22b", 8192): (7.89e8, 2.52e10, 1.34e10, 2.84e10),
        ("qwen3-235b-a22b", 32768): (3.15e9, 1.01e11, 1.34e10, 2.84e10),
    }
    # attention USD per million tokens on (H800, H20), then FFN
    dollars = {
        ("step-3", 8192): (0.048, 0.040, 0.015, 0.040),
        ("step-3", 32768): (0.176, 0.114, 0.015, 0.040),
        ("deepseek-v3", 8192): (0.054, 0.128, 0.014, 0.036),
        ("deepseek-v3", 32768): (0.197, 0.460, 0.014, 0.036),
        ("qwen3-235b-a22b", 8192): (0.135, 0.054, 0.008, 0.021),
        ("qwen3-235b-a22b", 32768): (0.527, 0.185, 0.008, 0.021),
    }
    price = {"H800-SXM": 2.0, "H20": 0.8}  # USD per GPU-hour, Table 4
    gpus = load_gpus()
    for (preset, ctx), published in counts.items():
        m = load_model_preset(preset)
        attn = cost.attention_layer(m, 1, ctx, write_kv=False)
        ffn = sum(cost.ffn_layer(m, i, 1).flops for i in range(m.layers))
        core, proj, kv = (x * m.layers for x in (attn.core_flops, attn.proj_flops, attn.kv_bytes))
        for what, pub, got in zip(
            ("KV bytes", "attention FLOPs", "projection FLOPs", "FFN FLOPs"),
            published,
            (kv, core, proj, ffn),
            strict=True,
        ):
            case = f"{m.name} {ctx // 1024}K {what}"
            yield Row("Step-3 token costs", src, "analytical", case, pub, got)
        a800, a20, f800, f20 = dollars[(preset, ctx)]
        for name, pub_a, pub_f in (("H800-SXM", a800, f800), ("H20", a20, f20)):
            per_s = price[name] / 3600 * 1e6
            rate, bw = gpus[name].tflops("fp8") * 1e12, gpus[name].memory_bandwidth
            attention = (max(core / rate, kv / bw) + proj / rate) * per_s
            case = f"{m.name} {ctx // 1024}K {name}"
            yield Row(
                "Step-3 dollar costs", src, "analytical", case + " attention", pub_a, attention
            )
            yield Row(
                "Step-3 dollar costs", src, "analytical", case + " FFN", pub_f, ffn / rate * per_s
            )


def optimal_ratios() -> Iterable[Row]:
    """Closed-form attention-to-FFN ratio, from the paper's fitted coefficients
    (Table 2) with its finite-horizon token load for N = 10,000 requests."""
    mu_p, mu_d, n = 100, 500, 10_000
    for b, published in ((128, 7.08), (256, 9.34), (512, 10.31)):
        load = (mu_p + mu_d) * b - mu_d * b * b / n
        r = optimal_attention_ratio(
            alpha_a=1.65e-3,
            beta_a=50,
            alpha_f=0.083,
            beta_f=100,
            alpha_c=0.022,
            beta_c=20,
            batch=b,
            token_load=load,
        )
        src = "arXiv:2601.21351v1 Sec. 5.4"
        yield Row("Optimal A/F ratio", src, "analytical", f"batch {b}", published, r["r_star"])


def link_bound_utilisation() -> Iterable[Row]:
    """FFN compute utilisation when the link feeds one expert's worth of work
    per token: FLOPs per token over the bytes that token moves."""
    m = load_model_preset("deepseek-v3")
    assert m.moe is not None
    flops = 2 * m.moe.expert_params(m.hidden)
    nbytes = m.hidden * (cost.dispatch_bytes_per_element(m) + cost.combine_bytes_per_element(m))
    for name, link, peak, published in (
        ("H800", 160e9, 1979e12, 33.1),
        ("GB200", 720e9, 4500e12, 65.5),
    ):
        got = flops * link / nbytes / peak * 100
        src = "arXiv:2602.09721 Sec. 3.2 and Eq. 19"
        yield Row("Link-bound FFN utilisation", src, "analytical", f"{name} %", published, got)


def gb200_worked_example() -> Iterable[Row]:
    """AFD-Ledger's stage times for Qwen3-235B at 8K on GB200, at peak rates."""
    m = dataclasses.replace(load_model_preset("qwen3-235b-a22b"), kv_dtype="bf16")
    pool = dataclasses.replace(load_pool_preset("gb200-nvl72"), efficiency=PEAK)
    ctx, src, group = 8192, "arXiv:2608.04502 Sec. 2.1", "GB200 worked example"
    co = instance_iteration(m, pool, InstanceShape(4), 4 * 64, 4 * 64 * ctx)
    cfg = AttentionFFN(InstanceShape(1), 0, 28, 1, 4, micro_batches=2)
    afd = afd_step(m, pool, cfg, [(96, 96 * ctx)] * 28)
    ratio = (28 / 32) * (96 / 64) * co.total / afd.total
    for case, published, got in (
        ("co-located attention ms", 13.111, co.attention * 1e3),
        ("co-located FFN ms", 7.300, co.ffn * 1e3),
        ("co-located dispatch and combine ms", 0.876, co.comm * 1e3),
        ("co-located step ms", 21.287, co.total * 1e3),
        ("AFD attention, two micro-batches ms", 19.894, afd.attention * 1e3),
        ("AFD FFN, two micro-batches ms", 16.328, afd.ffn * 1e3),
        ("AFD step ms", 19.894, afd.total * 1e3),
        ("AFD over co-located throughput", 1.404, ratio),
    ):
        yield Row(group, src, "analytical", case, published, got)


def gb200_measured(label: str, pools: dict[str, Pool]) -> tuple[list[Row], list[dict[str, Any]]]:
    """FastAFD step times and vLLM throughput on a GB200 NVL72, and whether the
    model would have picked the same configuration as the measurements.
    ``pools`` holds the hardware description to use for each model."""
    src = "arXiv:2611.07149v1 Tables A3, A4, A8, A9"
    rows: list[Row] = []
    choices = []
    for preset, data in fastafd().items():
        m, pool = gb200_model(preset), pools[preset]
        predicted: dict[int, dict[int, float]] = {c: {} for c in CONTEXTS}
        for prompt, r, b, ms in data["steps"]:
            step = afd_measured_step(m, pool, prompt, r, b)
            predicted[prompt][r] = r / (r + 1) * b / step.total
            case = f"{m.name} {prompt // 1024}K {r}:1 step ms"
            group = f"GB200 AFD step, {label}"
            rows.append(Row(group, src, "measured", case, ms, step.total * 1e3))
        for i, prompt in enumerate(CONTEXTS):
            ours = {}
            for ep in data["colocated"]:
                batch, step = colocated_step(m, pool, ep, prompt)
                ours[ep] = batch / step.total
            theirs = {ep: v[i] for ep, v in data["colocated"].items()}
            for ep in ours:
                case = f"{m.name} {prompt // 1024}K EP{ep} tok/s/GPU"
                group = f"GB200 co-located throughput, {label}"
                rows.append(Row(group, src, "measured", case, theirs[ep], ours[ep]))
            afd = {r: v[i] for r, v in data["throughput_afd"].items() if v[i] is not None}
            best = predicted[prompt]
            choices.append(
                {
                    "model": label,
                    "case": f"{m.name} {prompt // 1024}K",
                    "ratio_measured": max(afd, key=lambda r: afd[r]),
                    "ratio_predicted": max(best, key=lambda r: best[r]),
                    "ep_measured": max(theirs, key=lambda e: theirs[e]),
                    "ep_predicted": max(ours, key=lambda e: ours[e]),
                    "speedup_measured": round(max(afd.values()) / max(theirs.values()), 3),
                    "speedup_predicted": round(max(best.values()) / max(ours.values()), 3),
                }
            )
    return rows, choices


def h800_measured(label: str, eff: Efficiency) -> Iterable[Row]:
    """Step-3's own serving throughput on H800 (Table 8): eight-GPU instances,
    three micro-batches, data-parallel attention, experts split over the eight
    GPUs of a server and expert parallelism across servers (Secs. 5.5, 7.1). No
    fit uses these rows."""
    src = "arXiv:2507.19427 Table 8"
    pool = dataclasses.replace(load_pool_preset("h800-roce"), efficiency=eff)
    for case, ctx, n_a, batch, kv, published in (
        ("4K 2A2F FP8 attention", 4096, 2, 6144, "fp8", 4039),
        ("4K 3A2F BF16 attention", 4096, 3, 6048, "bf16", 3321),
        ("8K 4A2F FP8 attention", 8192, 4, 6144, "fp8", 2643),
    ):
        m = dataclasses.replace(load_model_preset("step-3"), kv_dtype=kv)
        cfg = AttentionFFN(InstanceShape(1), 0, n_a, 8, 16, micro_batches=3, ffn_tp=8)
        step = afd_step(m, pool, cfg, [(batch / n_a, batch / n_a * ctx)] * n_a)
        got = batch / step.total / cfg.gpus
        yield Row(
            f"H800 Step-3 throughput, {label}", src, "measured", case + " tok/s/GPU", published, got
        )


def run() -> dict[str, Any]:
    gb200 = load_pool_preset("gb200-nvl72")
    plain = {p: dataclasses.replace(gb200, efficiency=ROOFLINE) for p in fastafd()}
    held_out = {p: dataclasses.replace(gb200, efficiency=e) for p, e in held_out_fits().items()}
    roofline_rows, roofline_choices = gb200_measured("roofline", plain)
    calibrated_rows, calibrated_choices = gb200_measured("calibrated on the other model", held_out)
    rows = [
        *step3_tables(),
        *optimal_ratios(),
        *link_bound_utilisation(),
        *gb200_worked_example(),
        *roofline_rows,
        *calibrated_rows,
        *h800_measured("roofline", ROOFLINE),
        *h800_measured("calibrated on GB200", Efficiency(**load_calibration())),
    ]
    choices = roofline_choices + calibrated_choices
    groups: dict[str, list[Row]] = {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)
    summary = [
        {
            "group": name,
            "source": rs[0].source,
            "kind": rs[0].kind,
            "rows": len(rs),
            "mean_error_pct": round(statistics.fmean(r.error_pct for r in rs), 1),
            "mean_abs_error_pct": round(statistics.fmean(abs(r.error_pct) for r in rs), 1),
            "worst_error_pct": round(max((r.error_pct for r in rs), key=abs), 1),
        }
        for name, rs in groups.items()
    ]
    return {"summary": summary, "choices": choices, "rows": [r.as_dict() for r in rows]}

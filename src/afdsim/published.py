"""Measurements published for GB200 NVL72, and the runs they describe."""

from __future__ import annotations

import dataclasses
from functools import cache
from importlib import resources
from typing import Any

import yaml

from afdsim import cost
from afdsim.deployments import AttentionFFN, Breakdown, InstanceShape, afd_step, instance_iteration
from afdsim.hardware import Pool
from afdsim.model import ModelSpec, load_model_preset

GIB = 2**30
CONTEXTS = (4096, 8192, 16384)
OUTPUT = 1024  # every request decodes this many tokens
MEAN = OUTPUT / 2  # so this many are cached on average


@cache
def fastafd() -> dict[str, Any]:
    """arXiv:2611.07149v1, Tables A3, A4, A8, A9 and A13."""
    path = resources.files("afdsim").joinpath("presets", "published", "fastafd.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@cache
def gb200_model(preset: str) -> ModelSpec:
    """A preset with the BF16 KV cache these runs used."""
    return dataclasses.replace(load_model_preset(preset), kv_dtype="bf16")


def colocated_step(model: ModelSpec, pool: Pool, ep: int, prompt: int) -> tuple[int, Breakdown]:
    """(requests per GPU, step) of a vLLM run: the batch fills the KV cache,
    which is 185 GiB less 2 GB and the weights (Appendix A.1)."""
    free = 185 * GIB - 2e9 - cost.weight_bytes_per_gpu(model, ep=ep)
    batch = int(free / (model.kv_bytes_per_token * (prompt + OUTPUT)))
    n = batch * ep
    return batch, instance_iteration(model, pool, InstanceShape(ep), n, n * (prompt + MEAN))


def afd_measured_step(
    model: ModelSpec, pool: Pool, prompt: int, ratio: int, batch: int
) -> Breakdown:
    """A FastAFD run: four-GPU nodes, ``ratio`` attention nodes to one FFN
    node, two micro-batches."""
    cfg = AttentionFFN(InstanceShape(1), 0, 4 * ratio, 1, 4, micro_batches=2)
    return afd_step(model, pool, cfg, [(batch, batch * (prompt + MEAN))] * (4 * ratio))

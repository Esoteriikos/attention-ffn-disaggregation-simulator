"""Hardware description: GPUs, links, and pools built from them.

Numbers come from public spec sheets. Each preset carries its source. Where
a vendor publishes only a sparse-tensor figure the dense figure (half) is
recorded, because that is what a GEMM achieves. Link bandwidth is per GPU,
per direction, in GB/s (1e9 bytes/s). Latency is the fixed per-message cost
in microseconds and is marked ``assumed`` where no spec sheet states it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GpuSpec:
    name: str
    memory_gb: float
    memory_bandwidth_gbps: float  # GB/s
    peak_tflops: dict[str, float]  # dense, per dtype name
    sources: list[str] = field(default_factory=list)
    notes: str = ""

    def tflops(self, dtype: str) -> float:
        if dtype in self.peak_tflops:
            return self.peak_tflops[dtype]
        fallback = {"fp8": "int8", "int8": "fp8", "fp16": "bf16", "bf16": "fp16"}
        alt = fallback.get(dtype)
        if alt and alt in self.peak_tflops:
            return self.peak_tflops[alt]
        raise ValueError(f"{self.name} has no peak for {dtype}; have {sorted(self.peak_tflops)}")

    @property
    def memory_bytes(self) -> float:
        return self.memory_gb * 1e9

    @property
    def memory_bandwidth(self) -> float:
        return self.memory_bandwidth_gbps * 1e9

    def roofline_ridge(self, dtype: str) -> float:
        """FLOPs per byte at which compute and memory time are equal."""
        return self.tflops(dtype) * 1e12 / self.memory_bandwidth


@dataclass(frozen=True)
class LinkSpec:
    name: str
    bandwidth_gbps: float  # per GPU, per direction, GB/s
    latency_us: float
    latency_assumed: bool = False
    sources: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def bandwidth(self) -> float:
        return self.bandwidth_gbps * 1e9

    @property
    def latency(self) -> float:
        return self.latency_us * 1e-6

    def transfer_time(self, nbytes: float, efficiency: float = 1.0, lanes: int = 1) -> float:
        """Seconds to move ``nbytes`` over ``lanes`` parallel links."""
        if nbytes <= 0:
            return 0.0
        return self.latency + nbytes / (self.bandwidth * efficiency * lanes)


@dataclass(frozen=True)
class Efficiency:
    """Fractions of peak that the cost model assumes.

    mfu: fraction of peak FLOPS a large GEMM reaches. The Baidu analysis
      (arXiv:2602.09721, Sec. 3.1) quotes about 60% for DeepSeek-V3 grouped
      GEMMs; FastAFD fitted 0.335 for grouped GEMMs on GB200 (arXiv:2611.07149,
      App. C.1). 0.6 is the default; the validation targets override it with
      what each paper assumed.
    memory: fraction of peak HBM bandwidth. FastAFD fitted 0.89.
    link: fraction of link bandwidth. Step-3 measured 40 of 50 GB/s with
      DeepEP on 400 Gb/s NICs (arXiv:2507.19427, Sec. 5.4), so 0.8.
    """

    mfu: float = 0.6
    memory: float = 0.85
    link: float = 0.8


@dataclass(frozen=True)
class Pool:
    """A homogeneous set of GPUs grouped in nodes.

    Every GPU has ``nics_per_gpu`` lanes of ``inter_node_link`` to other
    nodes, and ``intra_node_link`` to GPUs in its node.
    """

    name: str
    gpu: GpuSpec
    gpu_count: int
    gpus_per_node: int
    intra_node_link: LinkSpec
    inter_node_link: LinkSpec
    nics_per_gpu: int = 1
    efficiency: Efficiency = field(default_factory=Efficiency)
    sources: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def nodes(self) -> int:
        return -(-self.gpu_count // self.gpus_per_node)

    def link_between(self, gpu_a_node: int, gpu_b_node: int) -> LinkSpec:
        return self.intra_node_link if gpu_a_node == gpu_b_node else self.inter_node_link

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gpu": self.gpu.name,
            "gpus": self.gpu_count,
            "gpus_per_node": self.gpus_per_node,
            "intra": f"{self.intra_node_link.name} {self.intra_node_link.bandwidth_gbps:g} GB/s",
            "inter": f"{self.inter_node_link.name} {self.inter_node_link.bandwidth_gbps:g} GB/s"
            f" x{self.nics_per_gpu}",
        }


# ---- loading ----------------------------------------------------------------


def _preset_dir() -> Path:
    return Path(str(resources.files("afdsim").joinpath("presets", "hardware")))


def _load_yaml(name: str) -> dict[str, Any]:
    with open(_preset_dir() / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_gpus() -> dict[str, GpuSpec]:
    return {k: GpuSpec(name=k, **v) for k, v in _load_yaml("gpus.yaml").items()}


def load_links() -> dict[str, LinkSpec]:
    return {k: LinkSpec(name=k, **v) for k, v in _load_yaml("links.yaml").items()}


def list_pool_presets() -> list[str]:
    return sorted(_load_yaml("pools.yaml"))


def _pool_from_dict(
    name: str,
    data: dict[str, Any],
    gpus: dict[str, GpuSpec],
    links: dict[str, LinkSpec],
    gpu_count: int | None = None,
) -> Pool:
    eff = Efficiency(**data.get("efficiency", {}))
    return Pool(
        name=name,
        gpu=gpus[data["gpu"]],
        gpu_count=gpu_count or data["gpu_count"],
        gpus_per_node=data["gpus_per_node"],
        intra_node_link=links[data["intra_node_link"]],
        inter_node_link=links[data["inter_node_link"]],
        nics_per_gpu=data.get("nics_per_gpu", 1),
        efficiency=eff,
        sources=data.get("sources", []),
        notes=data.get("notes", ""),
    )


def load_pool_preset(name: str, gpu_count: int | None = None) -> Pool:
    pools = _load_yaml("pools.yaml")
    if name not in pools:
        raise FileNotFoundError(f"no hardware preset {name!r}; have {sorted(pools)}")
    return _pool_from_dict(name, pools[name], load_gpus(), load_links(), gpu_count)


def load_pool(path: str | Path, gpu_count: int | None = None) -> Pool:
    """Load a pool from a user YAML. It may define its own gpu and link inline."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    gpus = load_gpus()
    links = load_links()
    for k, v in data.pop("gpus", {}).items():
        gpus[k] = GpuSpec(name=k, **v)
    for k, v in data.pop("links", {}).items():
        links[k] = LinkSpec(name=k, **v)
    return _pool_from_dict(data.pop("name", Path(path).stem), data, gpus, links, gpu_count)


def resolve_pool(name_or_path: str, gpu_count: int | None = None) -> Pool:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return load_pool(p, gpu_count)
    return load_pool_preset(name_or_path, gpu_count)

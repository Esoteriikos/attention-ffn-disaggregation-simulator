"""Model description: layer counts, attention shape, MoE shape, dtypes.

Everything the cost model needs is derived here from a small YAML. Presets
live in ``presets/models`` and carry the URL of the published config they
were taken from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

DTYPE_BYTES: dict[str, float] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
    "fp4": 0.5,
}


def dtype_bytes(name: str) -> float:
    try:
        return DTYPE_BYTES[name]
    except KeyError as exc:
        raise ValueError(f"unknown dtype {name!r}; known: {sorted(DTYPE_BYTES)}") from exc


@dataclass(frozen=True)
class AttentionSpec:
    """Shape of one attention layer.

    kind:
      gqa  grouped-query attention (MHA when kv_heads == heads).
      mla  multi-head latent attention (DeepSeek). The KV cache holds the
           compressed latent of width kv_lora_rank + qk_rope_head_dim.
      mfa  multi-matrix factorised attention (Step-3): one shared K head and
           one shared V head of head_dim, low-rank query projection.
    """

    kind: str
    heads: int
    head_dim: int
    kv_heads: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("gqa", "mla", "mfa"):
            raise ValueError(f"attention kind must be gqa, mla or mfa, got {self.kind!r}")
        if self.kind == "gqa" and self.kv_heads <= 0:
            raise ValueError("gqa needs kv_heads > 0")
        if self.kind == "mla" and (self.kv_lora_rank <= 0 or self.v_head_dim <= 0):
            raise ValueError("mla needs kv_lora_rank and v_head_dim")

    def params(self, hidden: int) -> int:
        """Weights of the projections in one layer (no norms, no biases)."""
        if self.kind == "gqa":
            q = hidden * self.heads * self.head_dim
            k = hidden * self.kv_heads * self.head_dim
            v = hidden * self.kv_heads * self.head_dim
            o = self.heads * self.head_dim * hidden
            return q + k + v + o
        if self.kind == "mla":
            qk_head = self.head_dim + self.qk_rope_head_dim
            if self.q_lora_rank:
                q = hidden * self.q_lora_rank + self.q_lora_rank * self.heads * qk_head
            else:
                q = hidden * self.heads * qk_head
            kv_a = hidden * (self.kv_lora_rank + self.qk_rope_head_dim)
            kv_b = self.kv_lora_rank * self.heads * (self.head_dim + self.v_head_dim)
            o = self.heads * self.v_head_dim * hidden
            return q + kv_a + kv_b + o
        # mfa
        if self.q_lora_rank:
            q = hidden * self.q_lora_rank + self.q_lora_rank * self.heads * self.head_dim
        else:
            q = hidden * self.heads * self.head_dim
        k = hidden * self.head_dim
        v = hidden * self.head_dim
        o = self.heads * self.head_dim * hidden
        return q + k + v + o

    @property
    def kv_elems_per_token(self) -> int:
        """KV cache elements per token per layer."""
        if self.kind == "gqa":
            return 2 * self.kv_heads * self.head_dim
        if self.kind == "mla":
            return self.kv_lora_rank + self.qk_rope_head_dim
        return 2 * self.head_dim

    @property
    def core_flops_per_token_per_ctx(self) -> int:
        """FLOPs of QK^T and PV for one query token against one cached token.

        For MLA the absorbed form multiplies against the latent width for both
        products, which is how Step-3 (arXiv:2507.19427, Table 2) counts it.
        """
        if self.kind == "mla":
            width = self.kv_lora_rank + self.qk_rope_head_dim
            return 4 * self.heads * width
        return 4 * self.heads * self.head_dim


@dataclass(frozen=True)
class MoESpec:
    experts: int
    top_k: int
    expert_intermediate: int
    shared_experts: int = 0
    shared_intermediate: int = 0

    def __post_init__(self) -> None:
        if self.top_k > self.experts:
            raise ValueError("top_k cannot exceed experts")
        if self.shared_experts and not self.shared_intermediate:
            object.__setattr__(self, "shared_intermediate", self.expert_intermediate)

    @property
    def active_per_token(self) -> int:
        return self.top_k + self.shared_experts

    def expert_params(self, hidden: int) -> int:
        """Weights of one routed expert (gate, up, down)."""
        return 3 * hidden * self.expert_intermediate

    def shared_params(self, hidden: int) -> int:
        return 3 * hidden * self.shared_intermediate * self.shared_experts

    def layer_params(self, hidden: int) -> int:
        return self.experts * self.expert_params(hidden) + self.shared_params(hidden)

    def active_params(self, hidden: int) -> int:
        return self.top_k * self.expert_params(hidden) + self.shared_params(hidden)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden: int
    layers: int
    attention: AttentionSpec
    dense_intermediate: int
    moe: MoESpec | None = None
    first_k_dense: int = 0
    last_k_dense: int = 0
    vocab: int = 0
    weight_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    activation_dtype: str = "bf16"
    sources: list[str] = field(default_factory=list)
    notes: str = ""

    # ---- layer layout ------------------------------------------------------
    @property
    def dense_layers(self) -> int:
        if self.moe is None:
            return self.layers
        return self.first_k_dense + self.last_k_dense

    @property
    def moe_layers(self) -> int:
        return self.layers - self.dense_layers

    def is_moe_layer(self, index: int) -> bool:
        if self.moe is None:
            return False
        return self.first_k_dense <= index < self.layers - self.last_k_dense

    # ---- bytes -------------------------------------------------------------
    @property
    def weight_bytes(self) -> float:
        return dtype_bytes(self.weight_dtype)

    @property
    def kv_bytes(self) -> float:
        return dtype_bytes(self.kv_dtype)

    @property
    def act_bytes(self) -> float:
        return dtype_bytes(self.activation_dtype)

    @property
    def kv_bytes_per_token_per_layer(self) -> float:
        return self.attention.kv_elems_per_token * self.kv_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        return self.kv_bytes_per_token_per_layer * self.layers

    # ---- parameter counts ----------------------------------------------------
    @property
    def attention_params_per_layer(self) -> int:
        return self.attention.params(self.hidden)

    @property
    def dense_ffn_params_per_layer(self) -> int:
        return 3 * self.hidden * self.dense_intermediate

    @property
    def moe_ffn_params_per_layer(self) -> int:
        return self.moe.layer_params(self.hidden) if self.moe else 0

    @property
    def embedding_params(self) -> int:
        return 2 * self.vocab * self.hidden

    @property
    def total_params(self) -> int:
        attn = self.attention_params_per_layer * self.layers
        ffn = (
            self.dense_ffn_params_per_layer * self.dense_layers
            + self.moe_ffn_params_per_layer * self.moe_layers
        )
        return attn + ffn + self.embedding_params

    @property
    def active_params(self) -> int:
        attn = self.attention_params_per_layer * self.layers
        ffn = self.dense_ffn_params_per_layer * self.dense_layers
        if self.moe:
            ffn += self.moe.active_params(self.hidden) * self.moe_layers
        # The output head runs for every token; an input embedding is one row.
        return attn + ffn + self.vocab * self.hidden

    @property
    def attention_weight_bytes(self) -> float:
        return self.attention_params_per_layer * self.layers * self.weight_bytes

    @property
    def ffn_weight_bytes(self) -> float:
        dense = self.dense_ffn_params_per_layer * self.dense_layers
        moe = self.moe_ffn_params_per_layer * self.moe_layers
        return (dense + moe) * self.weight_bytes

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layers": self.layers,
            "moe_layers": self.moe_layers,
            "hidden": self.hidden,
            "attention": self.attention.kind,
            "total_params_B": round(self.total_params / 1e9, 1),
            "active_params_B": round(self.active_params / 1e9, 1),
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "weight_dtype": self.weight_dtype,
            "kv_dtype": self.kv_dtype,
        }


# ---- loading ----------------------------------------------------------------


def _from_dict(data: dict[str, Any]) -> ModelSpec:
    attn = AttentionSpec(**data["attention"])
    moe = MoESpec(**data["moe"]) if data.get("moe") else None
    known = {
        "name",
        "hidden",
        "layers",
        "dense_intermediate",
        "first_k_dense",
        "last_k_dense",
        "vocab",
        "weight_dtype",
        "kv_dtype",
        "activation_dtype",
        "sources",
        "notes",
    }
    rest = {k: v for k, v in data.items() if k in known}
    unknown = set(data) - known - {"attention", "moe"}
    if unknown:
        raise ValueError(f"unknown model keys: {sorted(unknown)}")
    return ModelSpec(attention=attn, moe=moe, **rest)


def load_model(path: str | Path) -> ModelSpec:
    with open(path, encoding="utf-8") as fh:
        return _from_dict(yaml.safe_load(fh))


def _preset_dir() -> Path:
    return Path(str(resources.files("afdsim").joinpath("presets", "models")))


def list_model_presets() -> list[str]:
    return sorted(p.stem for p in _preset_dir().glob("*.yaml"))


def load_model_preset(name: str) -> ModelSpec:
    path = _preset_dir() / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no model preset {name!r}; have {list_model_presets()}")
    return load_model(path)


def resolve_model(name_or_path: str) -> ModelSpec:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return load_model(p)
    return load_model_preset(name_or_path)

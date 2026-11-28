"""Tolerant parser for HuggingFace `config.json`."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _int(raw: dict, key, default=None):
    v = raw.get(key, default)
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


@dataclass
class ModelConfig:
    # geometry
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int | None
    num_attention_heads: int | None
    num_key_value_heads: int | None
    head_dim: int | None
    vocab_size: int | None
    # flags
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    hidden_act: str = "silu"
    arch: str | None = None
    # provenance
    source_path: str | None = None
    raw: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    # ----- derived ---------------------------------------------------------
    @property
    def kv_heads(self) -> int:
        return self.num_key_value_heads or self.num_attention_heads or 0

    @property
    def q_dim(self) -> int:
        if self.num_attention_heads and self.head_dim:
            return self.num_attention_heads * self.head_dim
        return self.hidden_size

    @property
    def kv_dim(self) -> int:
        if self.kv_heads and self.head_dim:
            return self.kv_heads * self.head_dim
        return self.hidden_size

    def has_intermediate(self) -> bool:
        return bool(self.intermediate_size)

    # ----- construction ----------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict, source_path: str | None = None) -> "ModelConfig":
        warnings: list = []
        # multimodal checkpoints keep the language model dims in a sub-dict
        # (qwen3_5: text_config, others: language_config / llm_config).  The
        # sub-dict wins for the dims it defines; top-level keys fill the rest.
        for key in ("text_config", "language_config", "llm_config",
                    "language_model_config"):
            sub = raw.get(key)
            if isinstance(sub, dict) and sub:
                merged = dict(sub)
                for k, v in raw.items():
                    merged.setdefault(k, v)
                raw = merged
                break
        H = (_int(raw, "hidden_size") or _int(raw, "n_embd")
             or _int(raw, "n_embed") or _int(raw, "d_model"))
        L = _int(raw, "num_hidden_layers")
        if L is None:
            L = _int(raw, "n_layer") or _int(raw, "num_layers")
        I = _int(raw, "intermediate_size") or _int(raw, "ffn_dim") or _int(raw, "n_inner")
        A = _int(raw, "num_attention_heads") or _int(raw, "n_head")
        KV = _int(raw, "num_key_value_heads") or _int(raw, "n_head_kv") or A
        V = _int(raw, "vocab_size")
        HD = _int(raw, "head_dim")

        if H is None:
            raise ValueError(
                "config.json has no usable hidden size (looked for hidden_size / "
                "n_embd / n_embed / d_model)"
            )
        if L is None:
            raise ValueError("config.json has no usable layer count (num_hidden_layers)")
        if A is None:
            warnings.append("num_attention_heads missing; assuming 1 head")
            A = 1
        if HD is None:
            if H % A == 0:
                HD = H // A
            else:
                warnings.append(
                    f"hidden_size {H} is not divisible by num_attention_heads {A}; "
                    "assuming head_dim = hidden_size // heads (floor)"
                )
                HD = H // A
        if I is None:
            warnings.append("intermediate_size missing; MLP params cannot be estimated")
        if V is None:
            warnings.append("vocab_size missing; embedding params cannot be estimated")

        tie = raw.get("tie_word_embeddings")
        if tie is None:
            # many configs omit it; GPT-2/BERT-family defaults differ, so be explicit
            arch = _arch(raw)
            tie = bool(arch and ("GPT2" in arch or "Bert" in arch or "Gemma" in arch))
            warnings.append(
                f"tie_word_embeddings missing; inferring {tie} from architecture {arch!r}"
            )

        return cls(
            hidden_size=H,
            num_hidden_layers=L,
            intermediate_size=I,
            num_attention_heads=A,
            num_key_value_heads=KV,
            head_dim=HD,
            vocab_size=V,
            tie_word_embeddings=bool(tie),
            attention_bias=bool(raw.get("attention_bias", raw.get("add_bias_linear", False))),
            mlp_bias=bool(raw.get("mlp_bias", False)),
            hidden_act=str(raw.get("hidden_act", raw.get("activation_function", "silu"))),
            arch=_arch(raw),
            source_path=source_path,
            raw=dict(raw),
            warnings=warnings,
        )

    @classmethod
    def from_file(cls, path) -> "ModelConfig":
        with open(path, "r", encoding="utf-8-sig") as f:  # tolerate BOM
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: config.json is not a JSON object")
        return cls.from_dict(raw, source_path=str(path))


def _arch(raw: dict):
    arch = raw.get("architectures")
    if isinstance(arch, list) and arch:
        return str(arch[0])
    if isinstance(arch, str):
        return arch
    return raw.get("model_type")


def load(src_dir) -> ModelConfig:
    """Load config.json from a model directory."""
    path = os.path.join(str(src_dir), "config.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no config.json in {src_dir}")
    return ModelConfig.from_file(path)

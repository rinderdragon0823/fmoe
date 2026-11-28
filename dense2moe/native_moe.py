"""Rewrite a converted dense2moe directory into a llama.cpp-native HF layout.

The llama.cpp converter (src/conversion/qwen.py, class ``Qwen3_5MoeTextModel``)
expects the *text-tower* configuration of a Qwen3.5-MoE checkpoint:

  * ``config.json`` with ``architectures == ["Qwen3_5MoeForCausalLM"]`` and
    ``model_type == "qwen3_5_moe_text"`` at the top level,
  * ``num_experts`` / ``num_experts_per_tok`` / ``moe_intermediate_size``,
  * a *shared expert* on every layer (``mlp.shared_expert_gate`` plus
    ``mlp.shared_expert.{gate,up,down}_proj``) — the QWEN35MOE loader in
    llama.cpp b12777 refuses to load without those tensors even when the
    shared width is 0,
  * tensors under ``model.layers.*`` (``model.language_model.`` is stripped by
    the converter itself, so no weight rewriting is required).

This module therefore does **not** touch the weights: it hard-links the
existing safetensors shards into a new directory (same volume, zero extra
bytes), copies the tokenizer, writes a text-only config, and appends one small
shard holding the zero-filled shared expert.  A zero shared expert is an exact
identity for our split model, which has no dense FFN branch to reuse.

The vision tower is dropped from the export (text-only).  Its tensors stay in
the linked shards but the converter's ``TextModel.filter_tensors`` discards them
before any data is read.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from . import st_io

TARGETS = ("qwen35moe",)
_SHEXP_SHARD = "model-00051-of-00051.safetensors"
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                    "merges.txt", "generation_config.json")

# keys that belong to the multimodal wrapper and must not leak into the text config
_VISION_KEYS = (
    "vision_config", "image_token_id", "video_token_id",
    "vision_start_token_id", "vision_end_token_id", "language_model_only",
    "dense2moe",
)


def _text_config(cfg: dict, shexp: int) -> dict:
    text = {k: v for k, v in cfg.items() if k not in _VISION_KEYS}
    text.update(cfg.get("text_config") or {})

    n_experts = text.get("num_experts") or text.get("num_local_experts")
    if n_experts is None:
        raise ValueError("source config records no num_experts / num_local_experts")

    out = dict(text)
    out["architectures"] = ["Qwen3_5MoeForCausalLM"]
    out["model_type"] = "qwen3_5_moe_text"
    out["num_experts"] = int(n_experts)
    out["num_local_experts"] = int(n_experts)   # older key, some readers use it
    out["shared_expert_intermediate_size"] = int(shexp)
    for k in list(out):
        if k.startswith("mtp_") or k in ("vision_config", "dense2moe"):
            out.pop(k, None)
    return out


def _link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def export_moe_native(src_dir, out_dir, target: str = "qwen35moe", shexp: int = 256,
                      copy: bool = False, force: bool = False) -> dict:
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; available: {', '.join(TARGETS)}")
    src, out = Path(src_dir), Path(out_dir)
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"{src} has no config.json")
    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"{out} exists and is not empty (use --force)")
        for p in out.iterdir():
            p.unlink() if p.is_file() or p.is_symlink() else shutil.rmtree(p)
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8-sig"))
    text_cfg = _text_config(cfg, shexp)

    n_layers = int(text_cfg["num_hidden_layers"])
    hidden = int(text_cfg["hidden_size"])

    shard_names = sorted(p.name for p in src.glob("model*.safetensors"))
    if not shard_names:
        raise FileNotFoundError(f"no model*.safetensors in {src}")
    if _SHEXP_SHARD in shard_names:
        raise ValueError(f"{src} already contains {_SHEXP_SHARD}")

    # does the checkpoint already carry a shared expert?  Then keep it and use its width.
    have_shexp = False
    for name in shard_names:
        header, _ = st_io.read_header(src / name)
        for tname, info in header.items():
            if tname.endswith(".mlp.shared_expert.gate_proj.weight"):
                have_shexp = True
                shexp = int(info["shape"][0])
    if have_shexp:
        tensors = {}
        text_cfg["shared_expert_intermediate_size"] = int(shexp)
    else:
        # new shard: the shared expert the loader demands.  Zeros keep it an exact no-op.
        tensors = {}
        for i in range(n_layers):
            b = f"model.layers.{i}.mlp."
            tensors[b + "shared_expert_gate.weight"] = (np.zeros((1, hidden), np.float32), "F32")
            if shexp > 0:
                tensors[b + "shared_expert.gate_proj.weight"] = (np.zeros((shexp, hidden), np.float32), "F32")
                tensors[b + "shared_expert.up_proj.weight"] = (np.zeros((shexp, hidden), np.float32), "F32")
                tensors[b + "shared_expert.down_proj.weight"] = (np.zeros((hidden, shexp), np.float32), "F32")

    links = {}
    for name in shard_names:
        if copy:
            if not (out / name).exists():
                shutil.copy2(src / name, out / name)
            links[name] = "copy"
        else:
            links[name] = _link_or_copy(src / name, out / name)

    if tensors:
        st_io.write_file(out / _SHEXP_SHARD, tensors,
                         metadata={"format": "pt", "dense2moe": "zero shared expert"})

    (out / "config.json").write_text(json.dumps(text_cfg, indent=2), encoding="utf-8")

    copied = []
    for name in _TOKENIZER_FILES:
        if (src / name).is_file():
            shutil.copy2(src / name, out / name)
            copied.append(name)

    # the converter globs model*.safetensors when no index is present; an index
    # would have to list the synthetic shard, so drop it.
    idx = out / "model.safetensors.index.json"
    if idx.exists():
        idx.unlink()

    return {
        "target": target,
        "src": str(src),
        "out": str(out),
        "shards": len(shard_names),
        "shard_mode": sorted(set(links.values())),
        "shexp_width": shexp,
        "shared_expert_source": "checkpoint" if have_shexp else "synthetic zeros",
        "shexp_tensors": len(tensors),
        "shexp_shard_bytes": (out / _SHEXP_SHARD).stat().st_size if tensors else 0,
        "tokenizer_files": copied,
        "n_layers": n_layers,
        "hidden_size": hidden,
        "num_experts": text_cfg["num_experts"],
        "moe_intermediate_size": text_cfg.get("moe_intermediate_size"),
        "vision": "dropped from config; tensors left in linked shards (converter filters them)",
        "next_cmd": (
            f'python convert_hf_to_gguf.py "{out}" --outfile model-f16.gguf '
            f"--outtype f16 --no-nextn"
        ),
    }

"""`export-native-moe`: rewrite a converted dir into the llama.cpp Qwen3.5-MoE layout.

numpy only: no llama.cpp, no torch, no network.  The real converter run is
covered by tests/test_export_modes.py; this file pins the contract that makes
that run possible (config shape, stripped prefix, synthetic shared expert).
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest

from dense2moe import native_moe, st_io

H, LAYERS, E, MOE_I, V = 64, 2, 4, 32, 128


def _converted_dir(tmp_path, *, prefix="model.language_model.", with_shared=False):
    """A minimal `dense2moe convert` output: per-expert 2D tensors, text_config."""
    d = tmp_path / "moe"
    d.mkdir()
    r = np.random.default_rng(0)

    def w(*shape):
        return r.normal(0, 0.02, size=shape).astype(np.float32)

    tensors = {
        f"{prefix}embed_tokens.weight": (w(V, H), "F32"),
        "lm_head.weight": (w(V, H), "F32"),
        f"{prefix}norm.weight": (w(H), "F32"),
    }
    for i in range(LAYERS):
        b = f"{prefix}layers.{i}."
        tensors[b + "input_layernorm.weight"] = (w(H), "F32")
        tensors[b + "post_attention_layernorm.weight"] = (w(H), "F32")
        tensors[b + "mlp.gate.weight"] = (w(E, H), "F32")
        for e in range(E):
            eb = b + f"mlp.experts.{e}."
            tensors[eb + "gate_proj.weight"] = (w(MOE_I, H), "F32")
            tensors[eb + "up_proj.weight"] = (w(MOE_I, H), "F32")
            tensors[eb + "down_proj.weight"] = (w(H, MOE_I), "F32")
        if with_shared:
            tensors[b + "mlp.shared_expert_gate.weight"] = (w(1, H), "F32")
            tensors[b + "mlp.shared_expert.gate_proj.weight"] = (w(48, H), "F32")
            tensors[b + "mlp.shared_expert.up_proj.weight"] = (w(48, H), "F32")
            tensors[b + "mlp.shared_expert.down_proj.weight"] = (w(H, 48), "F32")
    # a vision tower tensor that must not reach the text config
    tensors["model.visual.patch_embed.proj.weight"] = (w(H, 3, 2, 2), "F32")

    st_io.write_file(d / "model-00001-of-00001.safetensors", tensors, metadata={"format": "pt"})
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "hidden_size": H,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": V,
        "num_local_experts": E,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": MOE_I,
        "tie_word_embeddings": False,
        "model.embed_tokens.weight": "",
        "vision_config": {"hidden_size": 16},
        "image_token_id": 7,
        "text_config": {
            "model_type": "qwen3_5_text",
            "architectures": ["Qwen3_5ForCausalLM"],
            "hidden_size": H,
            "num_hidden_layers": LAYERS,
            "intermediate_size": 17408,
            "num_local_experts": E,
            "moe_intermediate_size": MOE_I,
            "mtp_num_hidden_layers": 1,
        },
    }
    cfg.pop("model.embed_tokens.weight")
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    return d


def test_config_is_text_only_and_selects_the_moe_arch(tmp_path):
    src = _converted_dir(tmp_path)
    res = native_moe.export_moe_native(src, tmp_path / "out", shexp=256)

    cfg = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "qwen3_5_moe_text"
    assert cfg["architectures"] == ["Qwen3_5MoeForCausalLM"]
    assert cfg["num_experts"] == E and cfg["num_local_experts"] == E
    assert cfg["moe_intermediate_size"] == MOE_I
    assert cfg["shared_expert_intermediate_size"] == 256
    assert "vision_config" not in cfg
    assert "image_token_id" not in cfg
    assert not any(k.startswith("mtp_") for k in cfg)
    assert res["num_experts"] == E


def test_shards_are_linked_and_the_index_is_dropped(tmp_path):
    src = _converted_dir(tmp_path)
    native_moe.export_moe_native(src, tmp_path / "out")

    linked = tmp_path / "out" / "model-00001-of-00001.safetensors"
    assert linked.is_file()
    if os.name == "nt" or hasattr(os, "link"):
        assert os.stat(linked).st_ino == os.stat(src / "model-00001-of-00001.safetensors").st_ino
    # the converter globs parts when there is no index; a stale one would omit
    # the synthetic shard
    assert not (tmp_path / "out" / "model.safetensors.index.json").exists()


def test_synthetic_shared_expert_matches_the_declared_width(tmp_path):
    src = _converted_dir(tmp_path)
    native_moe.export_moe_native(src, tmp_path / "out", shexp=256)

    shard = st_io.Shard(tmp_path / "out" / native_moe._SHEXP_SHARD)
    assert len(shard.keys()) == 4 * LAYERS
    for i in range(LAYERS):
        b = f"model.layers.{i}.mlp."
        assert shard.shape(b + "shared_expert_gate.weight") == (1, H)
        assert shard.shape(b + "shared_expert.gate_proj.weight") == (256, H)
        assert shard.shape(b + "shared_expert.up_proj.weight") == (256, H)
        assert shard.shape(b + "shared_expert.down_proj.weight") == (H, 256)
        assert float(np.abs(shard.get(b + "shared_expert.gate_proj.weight")).max()) == 0.0


def test_existing_shared_expert_is_kept(tmp_path):
    src = _converted_dir(tmp_path, with_shared=True)
    res = native_moe.export_moe_native(src, tmp_path / "out", shexp=256)

    assert res["shared_expert_source"] == "checkpoint"
    assert res["shexp_tensors"] == 0
    assert not (tmp_path / "out" / native_moe._SHEXP_SHARD).exists()
    cfg = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
    assert cfg["shared_expert_intermediate_size"] == 48   # from the checkpoint, not --shared-expert-size


def test_unknown_target_is_refused(tmp_path):
    src = _converted_dir(tmp_path)
    with pytest.raises(ValueError, match="unknown target"):
        native_moe.export_moe_native(src, tmp_path / "out", target="mixtral")

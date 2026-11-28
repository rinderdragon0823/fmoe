"""GGUF export tests: converted MoE -> HF-Mixtral -> llama.cpp GGUF.

The first block is pure-python (no network, no binaries).  The end-to-end test
needs three things that a CI box may not have: a llama.cpp release binary, a
llama.cpp source checkout with ``convert_hf_to_gguf.py``, and a venv with
``gguf`` + ``torch``.  They are detected at runtime and the test skips with the
exact reason instead of failing; set ``DENSE2MOE_TEST_DOWNLOAD=1`` to let
``gguf_export`` fetch the binary/source itself.
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from dense2moe import (convert, gguf_export, mixtral_hf, st_io, surgery,  # noqa: E402
                       verify_gguf)

HERE = os.path.dirname(os.path.abspath(__file__))
SP_MODEL = os.path.join(HERE, "fixtures", "tiny_sp.model")

V, H, I, HEADS, KV, LAYERS = 320, 64, 256, 4, 2, 2
HEAD_DIM = H // HEADS
EXPERTS, TOP_K = 4, 4


def build_dense(dst, *, gate=True, bias=False, seed=0):
    """A tiny Llama-shaped dense checkpoint (same layout as examples/make_tiny_dense)."""
    rng = np.random.default_rng(seed)
    t = {}

    def add(name, shape, scale=None):
        s = scale if scale is not None else 1.0 / np.sqrt(shape[-1])
        t[name] = rng.normal(0.0, s, size=shape).astype(np.float32)

    add("model.embed_tokens.weight", (V, H))
    for i in range(LAYERS):
        p = f"model.layers.{i}"
        add(f"{p}.self_attn.q_proj.weight", (H, H))
        add(f"{p}.self_attn.k_proj.weight", (KV * HEAD_DIM, H))
        add(f"{p}.self_attn.v_proj.weight", (KV * HEAD_DIM, H))
        add(f"{p}.self_attn.o_proj.weight", (H, H))
        t[f"{p}.input_layernorm.weight"] = np.ones(H, dtype=np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, dtype=np.float32)
        if gate:
            add(f"{p}.mlp.gate_proj.weight", (I, H))
        add(f"{p}.mlp.up_proj.weight", (I, H))
        add(f"{p}.mlp.down_proj.weight", (H, I))
        if bias:
            t[f"{p}.mlp.down_proj.bias"] = rng.normal(0.0, 0.01, size=H).astype(np.float32)
    t["model.norm.weight"] = np.ones(H, dtype=np.float32)
    os.makedirs(dst, exist_ok=True)
    st_io.write_file(os.path.join(dst, "model.safetensors"), t, metadata={"format": "pt"})
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": H, "intermediate_size": I, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HEAD_DIM,
        "vocab_size": V, "tie_word_embeddings": True, "hidden_act": "silu",
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 2048,
    }
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    if os.path.isfile(SP_MODEL):
        shutil.copyfile(SP_MODEL, os.path.join(dst, "tokenizer.model"))
    return dst


def quantize_moe(src):
    return convert(src, str(src) + "-moe", experts=EXPERTS, top_k=TOP_K,
                   router_mode="none", log=lambda *a: None)


def load_dir(d):
    tensors = {}
    files, ordered, shards = surgery.discover(str(d))
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            tensors[name] = (sh.get(name), sh.dtype(name))
    return tensors


# --------------------------------------------------------------------------- #
# HF-Mixtral layout (pure python)
# --------------------------------------------------------------------------- #

class TestMixtralLayout:
    def test_names_and_config(self, tmp_path):
        src = build_dense(tmp_path / "dense")
        moe = quantize_moe(src)
        res = mixtral_hf.export_dir(str(moe.out_dir), str(tmp_path / "mix"))

        names = set(load_dir(tmp_path / "mix"))
        for i in range(LAYERS):
            for e in range(EXPERTS):
                for w in ("w1", "w2", "w3"):
                    assert f"model.layers.{i}.block_sparse_moe.experts.{e}.{w}.weight" in names
            assert f"model.layers.{i}.block_sparse_moe.gate.weight" in names
            assert f"model.layers.{i}.self_attn.q_proj.weight" in names
            assert f"model.layers.{i}.input_layernorm.weight" in names
        assert "model.embed_tokens.weight" in names
        assert "model.norm.weight" in names
        assert not any("mlp." in n for n in names), "leftover dense MLP names"

        cfg = json.load(open(tmp_path / "mix" / "config.json", encoding="utf-8"))
        assert cfg["architectures"] == ["MixtralForCausalLM"]
        assert cfg["model_type"] == "mixtral"
        assert cfg["num_local_experts"] == EXPERTS
        assert cfg["num_experts_per_tok"] == TOP_K
        assert cfg["intermediate_size"] == I // EXPERTS
        assert "dense2moe" not in cfg
        assert res.layers == LAYERS and res.experts == EXPERTS

    def test_weights_are_bit_identical(self, tmp_path):
        src = build_dense(tmp_path / "dense")
        moe = quantize_moe(src)
        mixtral_hf.export_dir(str(moe.out_dir), str(tmp_path / "mix"))
        before = load_dir(moe.out_dir)
        after = load_dir(tmp_path / "mix")

        pairs = {
            ("model.layers.0.mlp.experts.0.gate_proj.weight",
             "model.layers.0.block_sparse_moe.experts.0.w1.weight"),
            ("model.layers.0.mlp.experts.0.up_proj.weight",
             "model.layers.0.block_sparse_moe.experts.0.w3.weight"),
            ("model.layers.1.mlp.experts.3.down_proj.weight",
             "model.layers.1.block_sparse_moe.experts.3.w2.weight"),
            ("model.layers.0.mlp.gate.weight",
             "model.layers.0.block_sparse_moe.gate.weight"),
            ("model.layers.0.self_attn.q_proj.weight",
             "model.layers.0.self_attn.q_proj.weight"),
            ("model.embed_tokens.weight", "model.embed_tokens.weight"),
        }
        for old, new in pairs:
            arr_old, dt_old = before[old]
            arr_new, dt_new = after[new]
            assert dt_old == dt_new, f"{new}: dtype changed {dt_old} -> {dt_new}"
            assert np.array_equal(arr_old, arr_new), f"{new}: bytes changed"

    def test_rejects_non_mixtral_attention(self, tmp_path):
        d = tmp_path / "gpt2ish"
        os.makedirs(d)
        tensors = {
            "transformer.h.0.mlp.up_proj.weight": np.zeros((I, H), np.float32),
            "transformer.h.0.mlp.down_proj.weight": np.zeros((H, I), np.float32),
            "transformer.h.0.mlp.gate.weight": np.zeros((EXPERTS, H), np.float32),
            "transformer.h.0.attn.c_attn.weight": np.zeros((H, 3 * H), np.float32),
        }
        for e in range(EXPERTS):
            for k, sh in (("gate_proj", (I // EXPERTS, H)),
                          ("up_proj", (I // EXPERTS, H)),
                          ("down_proj", (H, I // EXPERTS))):
                tensors[f"transformer.h.0.mlp.experts.{e}.{k}.weight"] = np.zeros(
                    sh, np.float32)
        st_io.write_file(d / "model.safetensors", tensors)
        with open(d / "config.json", "w", encoding="utf-8") as f:
            json.dump({"architectures": ["GPT2LMHeadModel"], "hidden_size": H}, f)
        with pytest.raises(mixtral_hf.MixtralExportError) as exc:
            mixtral_hf.export_dir(str(d), str(tmp_path / "mix"))
        assert "c_attn" in str(exc.value)
        assert "Mixtral" in str(exc.value)

    def test_shared_bias_needs_explicit_drop(self, tmp_path):
        src = build_dense(tmp_path / "dense", bias=True)
        moe = quantize_moe(src)
        with pytest.raises(mixtral_hf.MixtralExportError) as exc:
            mixtral_hf.export_dir(str(moe.out_dir), str(tmp_path / "mix"))
        assert "down_proj.bias" in str(exc.value)

        res = mixtral_hf.export_dir(str(moe.out_dir), str(tmp_path / "mix2"),
                                    drop_shared_bias=True, force=True)
        assert any("dropped" in w for w in res.warnings)

    def test_expert_scale_only_touches_w2(self, tmp_path):
        src = build_dense(tmp_path / "dense")
        moe = quantize_moe(src)
        mixtral_hf.export_dir(str(moe.out_dir), str(tmp_path / "mix"), expert_scale=4.0)
        before, after = load_dir(moe.out_dir), load_dir(tmp_path / "mix")
        base = "model.layers.0.block_sparse_moe.experts.0"
        w2_before = before["model.layers.0.mlp.experts.0.down_proj.weight"][0]
        w2_after = after[f"{base}.w2.weight"][0]
        assert np.allclose(w2_after, w2_before.astype(np.float32) * 4.0, rtol=1e-6, atol=0)
        w1_after = after[f"{base}.w1.weight"][0]
        assert np.array_equal(
            w1_after, before["model.layers.0.mlp.experts.0.gate_proj.weight"][0])

    def test_auto_scale_uses_exact_reconstruction_flag(self, tmp_path):
        src = build_dense(tmp_path / "dense")
        moe = quantize_moe(src)
        moe_cfg = json.load(open(os.path.join(moe.out_dir, "config.json"), encoding="utf-8"))
        assert mixtral_hf.auto_expert_scale(moe_cfg, EXPERTS) == EXPERTS
        assert mixtral_hf.auto_expert_scale({"dense2moe": {}}, EXPERTS) is None

    def test_multi_shard_input_and_output(self, tmp_path):
        src = build_dense(tmp_path / "dense")
        moe = convert(src, str(tmp_path / "moe"), experts=EXPERTS, top_k=TOP_K,
                      router_mode="none", shard_size_mb=0.2, log=lambda *a: None)
        assert len(moe.shards) > 1, "expected a multi-shard conversion"
        res = mixtral_hf.export_dir(str(moe.out_dir), str(tmp_path / "mix"),
                                    shard_size_mb=0.2)
        idx = json.load(open(tmp_path / "mix" / "model.safetensors.index.json",
                             encoding="utf-8"))
        assert len(res.shards) == len(set(idx["weight_map"].values()))
        assert len(idx["weight_map"]) == res.tensors
        names = set(load_dir(tmp_path / "mix"))
        for i in range(LAYERS):
            assert f"model.layers.{i}.block_sparse_moe.gate.weight" in names


# --------------------------------------------------------------------------- #
# End-to-end with llama.cpp (skipped when the toolchain is absent)
# --------------------------------------------------------------------------- #

def _toolchain_gap():
    download = os.environ.get("DENSE2MOE_TEST_DOWNLOAD") == "1"
    bins = gguf_export.find_bin_dir()
    if bins is None and not download:
        return ("no llama.cpp binaries: set DENSE2MOE_LLAMACPP to a bin dir, or run "
                "`python -m dense2moe export-gguf` once, or set "
                "DENSE2MOE_TEST_DOWNLOAD=1")
    src_ok = os.environ.get("DENSE2MOE_GGUF_SRC") or os.path.isfile(
        os.path.join(gguf_export._scratch_root(), "llama.cpp", "convert_hf_to_gguf.py"))
    if not src_ok and not download:
        return ("llama.cpp converter source not present: set DENSE2MOE_GGUF_SRC or "
                "set DENSE2MOE_TEST_DOWNLOAD=1")
    py = os.environ.get("DENSE2MOE_GGUF_PYTHON") or gguf_export._venv_python(
        gguf_export.DEFAULT_VENV)
    if not os.path.isfile(py):
        return (f"no export venv python at {py}: run `python -m dense2moe export-gguf` "
                "once, or set DENSE2MOE_GGUF_PYTHON")
    return None


def test_gguf_end_to_end(tmp_path):
    gap = _toolchain_gap()
    if gap:
        pytest.skip(gap)

    src = build_dense(tmp_path / "dense")
    moe = quantize_moe(src)
    gguf = str(tmp_path / "tiny.gguf")
    res = gguf_export.export_gguf(str(moe.out_dir), gguf, force=True,
                                  expert_scale="auto")
    assert os.path.getsize(gguf) > 0
    assert res["mixtral"]["experts"] == EXPERTS
    assert res["expert_scale"] == float(EXPERTS)

    rep = verify_gguf.check(gguf, prompt="hello", n_predict=4, ctx=128)
    assert rep["arch"] in ("llama", "mixtral"), rep
    assert rep["n_expert"] == EXPERTS, rep["expert_line"]
    assert rep["generation"]["exit_code"] == 0
    assert rep["generation"]["ok"], rep["stderr_tail"]
    assert rep["perplexity"]["exit_code"] == 0
    ppl = rep["perplexity"]["ppl"]
    assert ppl is not None and np.isfinite(ppl) and ppl > 0, rep["perplexity"]

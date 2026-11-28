"""Export modes: capability matrix, collapsed (native) export, collapse exactness.

The pure-python block needs nothing but numpy: it builds a tiny checkpoint per
naming convention, runs the real converter, collapses it back and compares the
result to the source byte for byte.  The end-to-end block needs llama.cpp
binaries, the converter checkout, the export venv and a real checkpoint; each
missing piece produces a skip whose message names what to install or set.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from dense2moe import (archmap, collapse, gguf_export, hf_native,  # noqa: E402
                       mixtral_hf, st_io, surgery, verify_gguf)

H, I, LAYERS = 32, 128, 2
E = 4
REQUIRED_FAMILIES = ("llama", "gpt2", "t5")
ALL_FAMILIES = ("llama", "updown", "phi3", "gpt2", "falcon", "mpt", "bert", "t5")


def rng(seed=0):
    return np.random.default_rng(seed)


def _w(r, shape, scale=None):
    s = scale if scale is not None else 1.0 / np.sqrt(shape[-1])
    return r.normal(0.0, s, size=shape).astype(np.float32)


# --------------------------------------------------------------------------- #
# tiny checkpoints, one per convention (shapes follow each family's layout)
# --------------------------------------------------------------------------- #

def build_checkpoint(family, dst, *, dtype="F32", seed=0, intermediate=I,
                     bias=False, kv_heads=4):
    I = int(intermediate)      # shadow the module default on purpose
    r = rng(seed)
    t = {}
    cfg = {"hidden_size": H, "num_hidden_layers": LAYERS, "intermediate_size": I,
           "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": 64}

    if family == "llama":
        head_dim = H // 4
        cfg.update({"model_type": "llama", "architectures": ["LlamaForCausalLM"],
                    "hidden_act": "silu", "vocab_size": 320,
                    "tie_word_embeddings": True, "head_dim": head_dim,
                    "num_key_value_heads": int(kv_heads)})
        t["model.embed_tokens.weight"] = _w(r, (320, H))
        for i in range(LAYERS):
            p = f"model.layers.{i}"
            t[f"{p}.mlp.gate_proj.weight"] = _w(r, (I, H))
            t[f"{p}.mlp.up_proj.weight"] = _w(r, (I, H))
            t[f"{p}.mlp.down_proj.weight"] = _w(r, (H, I))
            if bias:
                t[f"{p}.mlp.down_proj.bias"] = _w(r, (H,), 0.01)
            t[f"{p}.self_attn.q_proj.weight"] = _w(r, (H, H))
            t[f"{p}.self_attn.k_proj.weight"] = _w(r, (kv_heads * head_dim, H))
            t[f"{p}.self_attn.v_proj.weight"] = _w(r, (kv_heads * head_dim, H))
            t[f"{p}.self_attn.o_proj.weight"] = _w(r, (H, H))
            t[f"{p}.input_layernorm.weight"] = np.ones(H, np.float32)
            t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, np.float32)
        t["model.norm.weight"] = np.ones(H, np.float32)

    elif family == "updown":
        cfg.update({"model_type": "gpt_neox",
                    "architectures": ["GPTNeoXForCausalLM"], "hidden_act": "gelu"})
        t["gpt_neox.embed_in.weight"] = _w(r, (64, H))
        for i in range(LAYERS):
            p = f"gpt_neox.layers.{i}"
            t[f"{p}.mlp.up_proj.weight"] = _w(r, (I, H))
            t[f"{p}.mlp.down_proj.weight"] = _w(r, (H, I))
        t["gpt_neox.final_layer_norm.weight"] = np.ones(H, np.float32)

    elif family == "phi3":
        cfg.update({"model_type": "phi3", "architectures": ["Phi3ForCausalLM"],
                    "hidden_act": "silu"})
        t["model.embed_tokens.weight"] = _w(r, (64, H))
        for i in range(LAYERS):
            p = f"model.layers.{i}"
            t[f"{p}.mlp.gate_up_proj.weight"] = _w(r, (2 * I, H))
            t[f"{p}.mlp.gate_up_proj.bias"] = _w(r, (2 * I,), 0.01)
            t[f"{p}.mlp.down_proj.weight"] = _w(r, (H, I))
        t["model.norm.weight"] = np.ones(H, np.float32)

    elif family == "gpt2":
        cfg = {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"],
               "n_embd": H, "n_layer": LAYERS, "n_head": 4, "n_ctx": 128,
               "n_positions": 128, "n_inner": I, "vocab_size": 64,
               "layer_norm_epsilon": 1e-5, "activation_function": "gelu_new",
               "intermediate_size": I}
        t["wte.weight"] = _w(r, (64, H))
        t["wpe.weight"] = _w(r, (128, H))
        for i in range(LAYERS):
            p = f"h.{i}"
            t[f"{p}.mlp.c_fc.weight"] = _w(r, (H, I))        # Conv1D [in, out]
            t[f"{p}.mlp.c_fc.bias"] = _w(r, (I,), 0.01)
            t[f"{p}.mlp.c_proj.weight"] = _w(r, (I, H))      # Conv1D [in, out]
            t[f"{p}.mlp.c_proj.bias"] = _w(r, (H,), 0.01)
            t[f"{p}.attn.c_attn.weight"] = _w(r, (H, 3 * H))
            t[f"{p}.attn.bias"] = np.tril(np.ones((1, 1, 128, 128), np.float32))
        t["ln_f.weight"] = np.ones(H, np.float32)
        t["ln_f.bias"] = np.zeros(H, np.float32)

    elif family == "falcon":
        cfg = {"model_type": "falcon", "architectures": ["FalconForCausalLM"],
               "hidden_size": H, "num_hidden_layers": LAYERS,
               "intermediate_size": I, "num_attention_heads": 4,
               "num_kv_heads": 4, "vocab_size": 64,
               "layer_norm_epsilon": 1e-5, "hidden_act": "gelu"}
        t["transformer.word_embeddings.weight"] = _w(r, (64, H))
        for i in range(LAYERS):
            p = f"transformer.h.{i}"
            t[f"{p}.mlp.dense_h_to_4h.weight"] = _w(r, (H, I))
            t[f"{p}.mlp.dense_4h_to_h.weight"] = _w(r, (I, H))
            t[f"{p}.self_attention.query_key_value.weight"] = _w(r, (3 * H, H))
            t[f"{p}.ln_mlp.weight"] = np.ones(H, np.float32)
            t[f"{p}.ln_mlp.bias"] = np.zeros(H, np.float32)
        t["transformer.ln_f.weight"] = np.ones(H, np.float32)
        t["transformer.ln_f.bias"] = np.zeros(H, np.float32)

    elif family == "mpt":
        cfg = {"model_type": "mpt", "architectures": ["MPTForCausalLM"],
               "d_model": H, "n_heads": 4, "n_layers": LAYERS, "max_seq_len": 128,
               "vocab_size": 64, "expansion_ratio": 4, "intermediate_size": I}
        t["transformer.wte.weight"] = _w(r, (64, H))
        for i in range(LAYERS):
            p = f"transformer.blocks.{i}"
            t[f"{p}.ffn.up_proj.weight"] = _w(r, (I, H))
            t[f"{p}.ffn.down_proj.weight"] = _w(r, (H, I))
            t[f"{p}.norm_1.weight"] = np.ones(H, np.float32)
        t["transformer.norm_f.weight"] = np.ones(H, np.float32)

    elif family == "bert":
        cfg = {"model_type": "bert", "architectures": ["BertForMaskedLM"],
               "hidden_size": H, "num_hidden_layers": LAYERS,
               "intermediate_size": I, "num_attention_heads": 4, "vocab_size": 64,
               "layer_norm_eps": 1e-12, "type_vocab_size": 2,
               "max_position_embeddings": 128}
        t["bert.embeddings.word_embeddings.weight"] = _w(r, (64, H))
        for i in range(LAYERS):
            p = f"bert.encoder.layer.{i}"
            t[f"{p}.intermediate.dense.weight"] = _w(r, (H, I))
            t[f"{p}.intermediate.dense.bias"] = _w(r, (I,), 0.01)
            t[f"{p}.output.dense.weight"] = _w(r, (I, H))
            t[f"{p}.output.dense.bias"] = _w(r, (H,), 0.01)

    elif family == "t5":
        cfg = {"model_type": "t5",
               "architectures": ["T5ForConditionalGeneration"],
               "d_model": H, "d_ff": I, "d_kv": 8, "num_heads": 4,
               "num_layers": LAYERS, "num_decoder_layers": LAYERS,
               "vocab_size": 64, "layer_norm_epsilon": 1e-6,
               "relative_attention_num_buckets": 8, "decoder_start_token_id": 0,
               "feed_forward_proj": "gated-gelu"}
        t["shared.weight"] = _w(r, (64, H))
        for part in ("encoder", "decoder"):
            for i in range(LAYERS):
                p = f"{part}.block.{i}.layer.0"
                t[f"{p}.DenseReluDense.wi_0.weight"] = _w(r, (H, I))
                t[f"{p}.DenseReluDense.wi_1.weight"] = _w(r, (H, I))
                t[f"{p}.DenseReluDense.wo.weight"] = _w(r, (I, H))
                t[f"{p}.layer_norm.weight"] = np.ones(H, np.float32)
    else:  # pragma: no cover - guard against a typo in the parametrisation
        raise AssertionError(f"no builder for {family}")

    os.makedirs(dst, exist_ok=True)
    st_io.write_file(os.path.join(dst, "model.safetensors"), t, metadata={"format": "pt"})
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    if family == "llama":
        # the llama.cpp converter needs a real sentencepiece model; the fixture is
        # a 320-token spm that matches the embedding above
        sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                          "tiny_sp.model")
        if os.path.isfile(sp):
            shutil.copyfile(sp, os.path.join(dst, "tokenizer.model"))
    return dst


def convert_to_moe(src, out, *, grouping="contiguous", dtype="preserve", arch="auto"):
    return surgery.convert(src, out, experts=E, top_k=E, router_mode="none",
                           grouping=grouping, dtype=dtype, arch=arch,
                           log=lambda *a: None)


def load_all(path):
    out = {}
    files, ordered, shards = surgery.discover(str(path))
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            out[name] = (sh.get(name), sh.dtype(name))
    return out


# --------------------------------------------------------------------------- #
# capability matrix
# --------------------------------------------------------------------------- #

class TestCapabilityMatrix:
    def test_every_adapter_has_a_row(self):
        adapters = {a.name for a in archmap.ADAPTERS}
        assert adapters <= set(gguf_export.CAPABILITY)
        # the MoE-target families that share the llama adapter
        assert {"qwen2", "qwen3", "deepseek", "gemma"} <= set(gguf_export.CAPABILITY)

    def test_only_families_with_a_usable_moe_graph_claim_moe(self):
        moe = {f for f, c in gguf_export.CAPABILITY.items() if c["moe_gguf"]}
        assert moe == {"llama", "qwen3", "deepseek"}
        for family in ("gpt2", "falcon", "mpt", "bert", "t5", "phi3", "updown",
                       "qwen2", "gemma"):
            cap = gguf_export.capability(family)
            assert cap["moe_gguf"] is False
            assert cap["collapsed"] is True
        # qwen2/gemma have specific, evidence-based reasons, not "no graph"
        assert "shared expert" in gguf_export.capability("qwen2")["moe_reason"]
        assert "gemma3moe" in gguf_export.capability("gemma")["moe_reason"]

    def test_matrix_rows_and_table(self):
        rows = {r["family"]: r for r in gguf_export.matrix_rows()}
        assert rows["llama"]["mode"] == "moe"
        for family in ("gpt2", "falcon", "mpt", "bert", "t5"):
            assert rows[family]["mode"] == "collapsed"
        table = gguf_export.matrix_table()
        for family in ALL_FAMILIES:
            assert family in table
        assert "collapsed" in table and "no MoE graph" in table
        assert str(gguf_export.PINNED_BUILD) in table

    def test_unknown_family_is_refused_not_guessed(self):
        cap = gguf_export.capability("bloom9000")
        assert cap["moe_gguf"] is False and cap["collapsed"] is False
        assert "is not a family" in cap["moe_reason"]


class TestAutoMode:
    @pytest.mark.parametrize("family", ALL_FAMILIES)
    def test_auto_picks_moe_for_llama_and_collapsed_everywhere_else(self, tmp_path,
                                                                    family):
        src = build_checkpoint(family, tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, detected = gguf_export.choose_mode(moe.out_dir)
        assert detected == family
        if family == "llama":
            assert mode == "moe"
            assert reason.startswith("llama:")
            assert "Mixtral" in reason and "MoE graph" in reason
        else:
            assert mode == "collapsed"
            assert "no MoE graph" in reason
            label = gguf_export.CAPABILITY[family]["label"].split(" (")[0]
            assert (detected in reason or family in reason or label in reason)
        # the CLI-facing matrix entry agrees with the decision
        assert gguf_export.matrix_rows()[
            [r["family"] for r in gguf_export.matrix_rows()].index(family)]["mode"] == mode

    def test_explicit_moe_on_gpt2_is_refused_with_the_matrix(self, tmp_path):
        src = build_checkpoint("gpt2", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        with pytest.raises(gguf_export.GGUFExportError) as exc:
            gguf_export.export_gguf(str(moe.out_dir), str(tmp_path / "x.gguf"),
                                    mode="moe", force=True,
                                    log=lambda *a: None)
        msg = str(exc.value)
        assert "gpt2" in msg and "no MoE graph" in msg
        assert "capability matrix" in msg
        assert "--mode auto" in msg or "--mode collapsed" in msg

    def test_auto_falls_back_when_mixtral_cannot_represent_the_checkpoint(
            self, tmp_path):
        """A llama-family checkpoint with a shared MLP bias is not Mixtral-shaped."""
        src = build_checkpoint("llama", tmp_path / "dense", bias=True)
        moe = convert_to_moe(src, tmp_path / "moe")
        names = set(load_all(moe.out_dir))
        with pytest.raises(mixtral_hf.MixtralExportError):
            mixtral_hf.plan_names(names)

        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert family == "llama"
        assert mode == "collapsed"
        assert "MoE graph" in reason and "cannot represent" in reason

        # ... and the collapsed path really works for it
        res = hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                   log=lambda *a: None)
        assert res.family == "llama"
        before, after = load_all(src), load_all(tmp_path / "native")
        assert np.array_equal(before["model.layers.0.mlp.down_proj.bias"][0],
                              after["model.layers.0.mlp.down_proj.bias"][0])


class TestQwenMoELayout:
    """Qwen3 checkpoints carry per-head q_norm/k_norm; Mixtral has no slot."""

    @staticmethod
    def _qwen_names():
        names = ["model.embed_tokens.weight", "model.norm.weight"]
        for i in range(LAYERS):
            p = f"model.layers.{i}"
            names += [f"{p}.input_layernorm.weight",
                      f"{p}.post_attention_layernorm.weight",
                      f"{p}.self_attn.q_proj.weight",
                      f"{p}.self_attn.k_proj.weight",
                      f"{p}.self_attn.v_proj.weight",
                      f"{p}.self_attn.o_proj.weight",
                      f"{p}.mlp.gate.weight"]
            for e in range(E):
                names += [f"{p}.mlp.experts.{e}.{k}_proj.weight"
                          for k in ("gate", "up", "down")]
        names += [f"model.layers.{i}.self_attn.q_norm.weight" for i in range(LAYERS)]
        names += [f"model.layers.{i}.self_attn.k_norm.weight" for i in range(LAYERS)]
        return names

    def test_select_target_prefers_qwen3moe_only_with_qk_norm(self):
        assert mixtral_hf.select_target(self._qwen_names())[0] == "qwen3moe"
        plain = [n for n in self._qwen_names() if "_norm." not in n]
        assert mixtral_hf.select_target(plain)[0] == "mixtral"

    def test_qwen_layout_keeps_expert_names_and_router(self):
        renames, prefix_map, warnings, info = mixtral_hf.plan_names(
            self._qwen_names(), target="qwen3moe")
        assert renames["model.layers.0.mlp.experts.0.gate_proj.weight"] == \
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        assert renames["model.layers.0.mlp.gate.weight"] == \
            "model.layers.0.mlp.gate.weight"
        assert info["experts"] == E and info["layers"] == LAYERS
        assert not warnings

    def test_mixtral_refuses_qk_norm_and_qwen_refuses_missing_them(self):
        with pytest.raises(mixtral_hf.MixtralExportError):
            mixtral_hf.plan_names(self._qwen_names(), target="mixtral")
        plain = [n for n in self._qwen_names() if "_norm." not in n]
        with pytest.raises(mixtral_hf.MixtralExportError):
            mixtral_hf.plan_names(plain, target="qwen3moe")

    def test_qwen_config_names_the_moe_arch(self):
        cfg_raw = {"hidden_size": H, "num_attention_heads": 4, "head_dim": 8,
                   "num_hidden_layers": LAYERS, "model_type": "qwen3",
                   "architectures": ["Qwen3ForCausalLM"],
                   "tie_word_embeddings": True}
        info = {"layers": LAYERS, "experts": E, "top_k": 2}
        cfg = mixtral_hf._target_config(cfg_raw, info, H, I, target="qwen3moe")
        assert cfg["architectures"] == ["Qwen3MoeForCausalLM"]
        assert cfg["model_type"] == "qwen3_moe"
        assert cfg["num_experts"] == E and cfg["num_experts_per_tok"] == 2
        assert cfg["moe_intermediate_size"] == I
        assert cfg["tie_word_embeddings"] is True
        assert "dense2moe" not in cfg

    def test_auto_picks_qwen3moe_for_a_qk_norm_checkpoint(self, tmp_path):
        src = build_checkpoint("llama", tmp_path / "dense")
        cfg_path = os.path.join(src, "config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        cfg.update({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                    "head_dim": H // 4})
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"))

        # add the per-head norms the Qwen3 attention has
        tensors = {}
        for entry in os.listdir(src):
            if entry.endswith(".safetensors"):
                sh = st_io.Shard(os.path.join(src, entry))
                for name in sh.keys():
                    tensors[name] = sh.get(name)
        for i in range(LAYERS):
            p = f"model.layers.{i}.self_attn"
            tensors[f"{p}.q_norm.weight"] = np.ones(H // 4, np.float32)
            tensors[f"{p}.k_norm.weight"] = np.ones(H // 4, np.float32)
        for entry in [e for e in os.listdir(src) if e.endswith(".safetensors")]:
            os.remove(os.path.join(src, entry))
        st_io.write_file(os.path.join(src, "model.safetensors"), tensors,
                         metadata={"format": "pt"})

        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert (mode, family) == ("moe", "qwen3"), reason
        assert "QWEN3MOE" in reason and "q_norm" in reason
        res = mixtral_hf.export_dir(moe.out_dir, tmp_path / "qwen", force=True,
                                    target="qwen3moe", log=lambda *a: None)
        assert res.target == "qwen3moe"
        out = json.load(open(os.path.join(tmp_path, "qwen", "config.json"),
                             encoding="utf-8"))
        assert out["architectures"] == ["Qwen3MoeForCausalLM"]

    def test_gemma_and_deepseek_v2_cannot_be_written_as_moe(self, tmp_path):
        for cfg, needle in (
            ({"model_type": "gemma2", "attn_logit_softcapping": 50.0}, "softcapping"),
            ({"model_type": "gemma3n"}, "third-party"),
            ({"model_type": "deepseek_v3"}, "MLA"),
        ):
            assert needle in (gguf_export.layout_gap(cfg) or ""), cfg
        assert gguf_export.layout_gap({"model_type": "llama"}) is None

    def test_deepseek_llm_stays_on_the_mixtral_path(self, tmp_path):
        """DeepSeek-LLM is a llama graph (DeepseekForCausalLM), not MLA."""
        src = build_checkpoint("llama", tmp_path / "dense")
        cfg_path = os.path.join(src, "config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        cfg["architectures"] = ["DeepseekForCausalLM"]
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"))
        assert gguf_export.layout_gap(cfg) is None
        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert (mode, family) == ("moe", "llama"), reason
        names = gguf_export.converted_tensor_names(moe.out_dir)
        assert mixtral_hf.select_target(names)[0] == "mixtral"

    def test_layout_matrix_lists_the_asked_for_families(self):
        table = gguf_export.layout_table()
        for needle in ("qwen3moe", "qwen2moe", "gemma", "deepseek"):
            assert needle in table
        rows = {r["layout"]: r for r in gguf_export.layout_rows()}
        assert rows["qwen3moe"]["moe_gguf"] is True
        assert rows["qwen2moe"]["moe_gguf"] is False


def _rewrite_config(src, **fields):
    path = os.path.join(src, "config.json")
    cfg = json.load(open(path, encoding="utf-8"))
    cfg.update(fields)
    json.dump(cfg, open(path, "w", encoding="utf-8"), indent=2)
    return cfg


def _rewrite_tensors(src, extra=None, drop=()):
    """Merge `extra` into the checkpoint and drop names containing `drop`."""
    tensors = {}
    for entry in os.listdir(src):
        if entry.endswith(".safetensors"):
            sh = st_io.Shard(os.path.join(src, entry))
            for name in sh.keys():
                tensors[name] = (sh.get(name), sh.dtype(name))
            os.remove(os.path.join(src, entry))
    for key, (arr, dtype) in (extra or {}).items():
        tensors[key] = (arr, dtype)
    for name in [n for n in tensors if any(d in n for d in drop)]:
        del tensors[name]
    st_io.write_file(os.path.join(src, "model.safetensors"), tensors,
                     metadata={"format": "pt"})


class TestNewMoEFamilies:
    """Qwen2/Qwen3 keep a real MoE graph; DeepSeek-LLM is Llama-shaped; Gemma is not."""

    def test_matrix_has_the_three_new_families(self):
        rows = {r["family"]: r for r in gguf_export.matrix_rows()}
        for family in ("qwen2", "qwen3", "deepseek", "gemma"):
            assert family in rows
        assert rows["qwen2"]["mode"] == "collapsed"
        assert rows["qwen3"]["mode"] == "moe"
        assert rows["deepseek"]["mode"] == "moe"
        assert rows["gemma"]["mode"] == "collapsed"
        assert rows["gemma"]["moe_gguf"] is False
        # the reason has to be the precise one, not "no gemma MoE at all"
        gemma = gguf_export.capability("gemma")
        assert "gemma3moe" in gemma["moe_reason"]
        assert "third-party" in gemma["moe_reason"]
        assert "not a drop-in" in gemma["moe_reason"]
        assert "gemma4" in gemma["moe_reason"]
        assert "MLA" in gguf_export.capability("deepseek")["auto"]

    def test_select_target_is_family_aware(self):
        plain = ["model.layers.0.mlp.gate.weight"]
        # qwen2moe exists upstream but needs a shared expert a dense conversion
        # cannot supply, so auto must not pick it
        assert mixtral_hf.select_target(plain, "qwen2")[0] == "mixtral"
        assert "shared expert" in mixtral_hf.select_target(plain, "qwen2")[1]
        assert mixtral_hf.select_target(plain, "qwen3")[0] == "qwen3moe"
        assert mixtral_hf.select_target(plain, "deepseek")[0] == "mixtral"
        assert "arch=llama" in mixtral_hf.select_target(plain, "deepseek")[1]
        assert mixtral_hf.select_target(plain)[0] == "mixtral"

    def test_qwen2_dense_is_collapsed_and_qwen2moe_is_refused(self, tmp_path):
        """qwen2moe needs a shared expert; a synthesized zero one NaNs in b12777."""
        src = build_checkpoint("llama", tmp_path / "dense")
        _rewrite_config(src, model_type="qwen2",
                        architectures=["Qwen2ForCausalLM"])
        extra = {}
        for i in range(LAYERS):
            p = f"model.layers.{i}.self_attn"
            for proj in ("q", "k", "v"):
                extra[f"{p}.{proj}_proj.bias"] = (np.zeros(H, np.float32), "F32")
        _rewrite_tensors(src, extra)

        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert (mode, family) == ("collapsed", "qwen2"), reason
        assert "shared expert" in reason

        names = gguf_export.converted_tensor_names(moe.out_dir)
        with pytest.raises(mixtral_hf.MixtralExportError) as exc:
            mixtral_hf.plan_names(names, target="qwen2moe")
        assert "shared expert" in str(exc.value)
        assert "collapsed" in str(exc.value)

        # the collapsed export is the honest path, and it keeps the attention
        # biases that qwen2moe could not take
        native = hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                      log=lambda *a: None)
        assert native.model_type == "qwen2"
        out = load_all(tmp_path / "native")
        assert "model.layers.0.self_attn.q_proj.bias" in out

    def test_qwen3_dense_exports_as_qwen3moe(self, tmp_path):
        src = build_checkpoint("llama", tmp_path / "dense")
        _rewrite_config(src, model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                        head_dim=H // 4)
        extra = {}
        for i in range(LAYERS):
            p = f"model.layers.{i}.self_attn"
            extra[f"{p}.q_norm.weight"] = (np.ones(H // 4, np.float32), "F32")
            extra[f"{p}.k_norm.weight"] = (np.ones(H // 4, np.float32), "F32")
        _rewrite_tensors(src, extra)

        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert (mode, family) == ("moe", "qwen3"), reason
        res = mixtral_hf.export_dir(moe.out_dir, tmp_path / "q", target="qwen3moe",
                                    force=True, log=lambda *a: None)
        assert res.target == "qwen3moe"
        cfg = json.load(open(os.path.join(tmp_path, "q", "config.json"),
                             encoding="utf-8"))
        assert cfg["architectures"] == ["Qwen3MoeForCausalLM"]
        assert cfg["model_type"] == "qwen3_moe"

    def test_qwen_mismatch_is_refused_with_the_fix(self, tmp_path):
        """A qwen3-labelled checkpoint without qk-norm must not become qwen3moe."""
        src = build_checkpoint("llama", tmp_path / "dense")
        _rewrite_config(src, model_type="qwen3", architectures=["Qwen3ForCausalLM"])
        moe = convert_to_moe(src, tmp_path / "moe")
        with pytest.raises(mixtral_hf.MixtralExportError) as exc:
            mixtral_hf.export_dir(moe.out_dir, tmp_path / "q", target="qwen3moe",
                                  log=lambda *a: None)
        assert "q_norm" in str(exc.value) and "mixtral" in str(exc.value)

    def test_deepseek_dense_keeps_the_llama_moe_graph(self, tmp_path):
        src = build_checkpoint("llama", tmp_path / "dense")
        _rewrite_config(src, model_type="deepseek",
                        architectures=["DeepseekForCausalLM"])
        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert (mode, family) == ("moe", "deepseek"), reason
        assert "arch=llama" in reason and "MLA" in reason
        res = mixtral_hf.export_dir(moe.out_dir, tmp_path / "d", target="mixtral",
                                    force=True, log=lambda *a: None)
        assert res.target == "mixtral"
        cfg = json.load(open(os.path.join(tmp_path, "d", "config.json"),
                             encoding="utf-8"))
        assert cfg["architectures"] == ["MixtralForCausalLM"]
        assert cfg["num_local_experts"] == E

    def test_gemma_dense_is_never_labelled_moe(self, tmp_path):
        src = build_checkpoint("llama", tmp_path / "dense")
        _rewrite_config(src, model_type="gemma3",
                        architectures=["Gemma3ForCausalLM"])
        moe = convert_to_moe(src, tmp_path / "moe")
        mode, reason, family = gguf_export.choose_mode(moe.out_dir)
        assert (mode, family) == ("collapsed", "gemma"), reason
        assert "gemma3moe" in reason and "third-party" in reason
        with pytest.raises(gguf_export.GGUFExportError) as exc:
            gguf_export.export_gguf(str(moe.out_dir), str(tmp_path / "g.gguf"),
                                    mode="moe", force=True, log=lambda *a: None)
        assert "gemma" in str(exc.value) and "capability matrix" in str(exc.value)

        native = hf_native.export_dir(moe.out_dir, tmp_path / "g", force=True,
                                      log=lambda *a: None)
        assert native.model_type == "gemma3"
        cfg = json.load(open(os.path.join(tmp_path, "g", "config.json"),
                             encoding="utf-8"))
        assert cfg["model_type"] == "gemma3"
        assert "num_experts" not in cfg and "num_local_experts" not in cfg


# --------------------------------------------------------------------------- #
# collapse exactness: convert -> collapse must reproduce the source tensors
# --------------------------------------------------------------------------- #

def _source_files(family, dtype):
    return {"F32": "F32", "F16": "F16", "BF16": "BF16"}[dtype]


class TestCollapseExact:
    @pytest.mark.parametrize("family", REQUIRED_FAMILIES)
    @pytest.mark.parametrize("grouping", ["contiguous", "random", "norm"])
    @pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
    def test_required_families_bit_exact(self, tmp_path, family, grouping, dtype):
        src = build_checkpoint(family, tmp_path / "dense", dtype=dtype)
        moe = convert_to_moe(src, tmp_path / "moe", grouping=grouping)
        res = hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                   log=lambda *a: None)
        assert res.family == family
        assert res.grouping == grouping
        if grouping != "contiguous":
            assert res.permuted_layers == res.layers

        before = load_all(src)
        after = load_all(tmp_path / "native")
        dropped = [n for n in before if n.endswith((".attn.bias", ".attn.masked_bias"))]
        missing = [n for n in before if n not in after and n not in dropped]
        assert not missing, f"{family}: collapse lost {missing}"

        worst, worst_name = 0.0, None
        for name, (arr, dt) in before.items():
            if name in dropped:
                continue
            got, got_dt = after[name]
            assert got_dt == dt, f"{name}: dtype {dt} -> {got_dt}"
            assert got.shape == arr.shape, f"{name}: shape {arr.shape} -> {got.shape}"
            diff = float(np.max(np.abs(arr.astype(np.float64)
                                       - got.astype(np.float64)))) if arr.size else 0.0
            if diff > worst:
                worst, worst_name = diff, name
        assert worst == 0.0, f"{family}/{grouping}/{dtype}: max abs diff {worst} at {worst_name}"

    @pytest.mark.parametrize("family", ["updown", "phi3", "falcon", "mpt", "bert"])
    @pytest.mark.parametrize("grouping", ["contiguous", "random"])
    def test_other_families_bit_exact(self, tmp_path, family, grouping):
        src = build_checkpoint(family, tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe", grouping=grouping)
        hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                             log=lambda *a: None)
        before, after = load_all(src), load_all(tmp_path / "native")
        for name, (arr, dt) in before.items():
            assert name in after, f"{family}: missing {name}"
            got, got_dt = after[name]
            assert got_dt == dt and got.shape == arr.shape
            assert np.array_equal(arr, got), f"{family}: {name} changed"

    def test_norm_grouping_without_record_needs_the_source(self, tmp_path):
        src = build_checkpoint("llama", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe", grouping="norm")
        cfg_path = os.path.join(moe.out_dir, "config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        assert cfg["dense2moe"]["grouping_perm"]["encoding"] == "uint32le-b64"
        del cfg["dense2moe"]["grouping_perm"]          # simulate an old export
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"))

        with pytest.raises(hf_native.NativeExportError) as exc:
            hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                 log=lambda *a: None)
        msg = str(exc.value)
        assert "norm" in msg and "--source" in msg and "layer" in msg

        # with the source checkpoint the permutation is recomputed exactly
        res = hf_native.export_dir(moe.out_dir, tmp_path / "native2", force=True,
                                   source=src, log=lambda *a: None)
        assert res.permuted_layers == res.layers
        before, after = load_all(src), load_all(tmp_path / "native2")
        for name, (arr, _dt) in before.items():
            assert np.array_equal(arr, after[name][0]), name

    def test_norm_grouping_without_record_linear_orientation_family(self, tmp_path):
        """Same, for falcon's nn.Linear layout, where orientation is auto-resolved."""
        src = build_checkpoint("falcon", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe", grouping="norm")
        cfg_path = os.path.join(moe.out_dir, "config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        del cfg["dense2moe"]["grouping_perm"]
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"))

        res = hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                   source=src, log=lambda *a: None)
        assert res.permuted_layers == res.layers
        before, after = load_all(src), load_all(tmp_path / "native")
        for name, (arr, _dt) in before.items():
            assert np.array_equal(arr, after[name][0]), name

    def test_perm_record_roundtrip(self):
        perm = np.random.default_rng(3).permutation(64)
        rec = collapse.encode_perm(perm)
        assert rec["encoding"] == "uint32le-b64" and rec["count"] == 64
        back = collapse.decode_perm(rec, expected=64)
        assert np.array_equal(back, perm)
        with pytest.raises(collapse.CollapseError):
            collapse.decode_perm({"encoding": "uint32le-b64", "count": 3,
                                  "data": base64.b64encode(
                                      np.array([0, 0, 1], "<u4").tobytes()).decode()},
                                 expected=3)

    def test_mixed_expert_dtype_is_refused_or_widened(self, tmp_path):
        """Experts written in different dtypes collapse to F32 with a warning."""
        src = build_checkpoint("llama", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        # rewrite one expert file with a different dtype
        files, ordered, _shards = surgery.discover(moe.out_dir)
        assert len(files) == 1
        tensors = load_all(moe.out_dir)
        name = "model.layers.0.mlp.experts.1.up_proj.weight"
        arr, _dt = tensors[name]
        tensors[name] = (arr, "F16")
        st_io.write_file(os.path.join(moe.out_dir, files[0]),
                         {k: (v[0], v[1]) for k, v in tensors.items()})
        res = hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                   log=lambda *a: None)
        assert any("mixed dtypes" in w for w in res.warnings)
        before, after = load_all(src), load_all(tmp_path / "native")
        # F16 rounding of one chunk means this is no longer bit-exact, but it must
        # be close and the pipeline must not crash
        diff = np.max(np.abs(before["model.layers.0.mlp.up_proj.weight"][0]
                             - after["model.layers.0.mlp.up_proj.weight"][0]))
        assert diff < 1e-2


class TestNativeLayout:
    @pytest.mark.parametrize("family,model_type,architectures", [
        ("llama", "llama", ["LlamaForCausalLM"]),
        ("gpt2", "gpt2", ["GPT2LMHeadModel"]),
        ("falcon", "falcon", ["FalconForCausalLM"]),
        ("mpt", "mpt", ["MPTForCausalLM"]),
        ("bert", "bert", ["BertForMaskedLM"]),
        ("t5", "t5", ["T5ForConditionalGeneration"]),
        ("phi3", "phi3", ["Phi3ForCausalLM"]),
    ])
    def test_config_and_names(self, tmp_path, family, model_type, architectures):
        src = build_checkpoint(family, tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        res = hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                                   log=lambda *a: None)
        cfg = json.load(open(tmp_path / "native" / "config.json", encoding="utf-8"))
        assert cfg["model_type"] == model_type
        assert cfg["architectures"] == architectures
        assert cfg["intermediate_size"] == I
        for key in hf_native.MOE_KEYS:
            assert key not in cfg, f"{key} leaked into the dense config"
        assert res.model_type == model_type
        names = set(load_all(tmp_path / "native"))
        assert not any(".experts." in n for n in names), "expert tensors left behind"
        assert not any(n.endswith(".mlp.gate.weight") for n in names), "router left behind"
        # the source names came back exactly (same set, minus dropped buffers)
        expected = set(load_all(src))
        assert expected - set(names) == {n for n in expected
                                         if n.endswith((".attn.bias", ".attn.masked_bias"))}

    def test_gpt2_conv1d_orientation(self, tmp_path):
        src = build_checkpoint("gpt2", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                             log=lambda *a: None)
        before, after = load_all(src), load_all(tmp_path / "native")
        fc = after["h.0.mlp.c_fc.weight"][0]
        assert fc.shape == (H, I), "c_fc must stay Conv1D [in, out]"
        assert np.array_equal(fc, before["h.0.mlp.c_fc.weight"][0])

    def test_phi3_fused_gate_up(self, tmp_path):
        src = build_checkpoint("phi3", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                             log=lambda *a: None)
        after = load_all(tmp_path / "native")
        fused = after["model.layers.0.mlp.gate_up_proj.weight"][0]
        assert fused.shape == (2 * I, H)
        before = load_all(src)
        assert np.array_equal(fused, before["model.layers.0.mlp.gate_up_proj.weight"][0])

    def test_t5_encoder_decoder_counts(self, tmp_path):
        src = build_checkpoint("t5", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        hf_native.export_dir(moe.out_dir, tmp_path / "native", force=True,
                             log=lambda *a: None)
        cfg = json.load(open(tmp_path / "native" / "config.json", encoding="utf-8"))
        assert cfg["num_layers"] == LAYERS and cfg["num_decoder_layers"] == LAYERS
        names = set(load_all(tmp_path / "native"))
        for part in ("encoder", "decoder"):
            for i in range(LAYERS):
                for kind in ("wi_0", "wi_1", "wo"):
                    assert (f"{part}.block.{i}.layer.0.DenseReluDense.{kind}.weight"
                            in names)

    def test_missing_convention_is_named(self, tmp_path):
        src = build_checkpoint("llama", tmp_path / "dense")
        moe = convert_to_moe(src, tmp_path / "moe")
        cfg_path = os.path.join(moe.out_dir, "config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        del cfg["dense2moe"]["source_mlp_convention"]
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"))
        with pytest.raises(hf_native.NativeExportError) as exc:
            hf_native.export_dir(moe.out_dir, tmp_path / "native", log=lambda *a: None)
        assert "source_mlp_convention" in str(exc.value)
        # and --arch overrides it
        res = hf_native.export_dir(moe.out_dir, tmp_path / "native2", arch="llama",
                                   force=True, log=lambda *a: None)
        assert res.family == "llama"

    def test_fixed_4h_families_refuse_bad_intermediate(self, tmp_path):
        """gpt2/falcon/mpt converters hardcode n_ff = 4*H; a mismatch must not pass."""
        src = build_checkpoint("gpt2", tmp_path / "dense", intermediate=96)
        moe = convert_to_moe(src, tmp_path / "moe")
        assert moe.expert_params
        with pytest.raises(hf_native.NativeExportError) as exc:
            hf_native.export_dir(moe.out_dir, tmp_path / "native", log=lambda *a: None)
        assert "4 * hidden_size" in str(exc.value)


# --------------------------------------------------------------------------- #
# polish: pin, archive integrity, requirements file, ppl assertions
# --------------------------------------------------------------------------- #

class TestPolish:
    def test_build_pin_is_parsed_and_warns(self):
        line = "version: 1.1.0-dev (build 12777, commit caea914e9)"
        assert gguf_export.build_number(line) == 12777
        assert gguf_export.pin_warning(line) is None
        newer = "version: 1.2.0-dev (build 13001, commit abc)"
        warn = gguf_export.pin_warning(newer)
        assert warn and "13001" in warn and "newer" in warn
        assert "older" in gguf_export.pin_warning("(build 12000)")
        assert gguf_export.pin_warning("no build info") is not None
        assert gguf_export.PINNED_TAG == f"b{gguf_export.PINNED_BUILD}"

    def test_archive_integrity_is_checked(self, tmp_path):
        good = tmp_path / "good.zip"
        with zipfile.ZipFile(good, "w") as z:
            z.writestr("bin/llama-cli.exe", b"MZ fake")
            z.writestr("bin/llama-perplexity.exe", b"MZ fake")
        info = gguf_export.verify_archive(good)
        assert info["members"] == 2 and info["llama_cli"]

        wrong = tmp_path / "wrong.zip"
        with zipfile.ZipFile(wrong, "w") as z:
            z.writestr("readme.txt", b"nothing here")
        with pytest.raises(gguf_export.GGUFExportError) as exc:
            gguf_export.verify_archive(wrong)
        assert "no llama-cli" in str(exc.value)

        corrupt = tmp_path / "corrupt.zip"
        with zipfile.ZipFile(corrupt, "w") as z:
            z.writestr("bin/llama-cli.exe", b"MZ" * 64)
        raw = bytearray(corrupt.read_bytes())
        raw[-20] ^= 0xFF                      # flip a data byte -> CRC mismatch
        corrupt.write_bytes(bytes(raw))
        with pytest.raises(gguf_export.GGUFExportError) as exc:
            gguf_export.verify_archive(corrupt)
        assert "delete" in str(exc.value).lower()

    def test_requirements_file_is_pinned_and_written(self, tmp_path):
        text = gguf_export.requirements_text()
        for dep in gguf_export.PY_DEPS + [gguf_export.PY_TORCH]:
            assert dep in text
        assert "--extra-index-url" in text
        path = gguf_export.write_requirements(tmp_path / "req.txt")
        assert os.path.isfile(path)
        once = open(path, encoding="utf-8").read()
        gguf_export.write_requirements(path)          # idempotent
        assert open(path, encoding="utf-8").read() == once
        assert gguf_export.REQUIREMENTS_NAME == "requirements-gguf.txt"

    def test_ppl_assertion(self):
        ok = verify_gguf.ppl_check(19.15, 19.15, 0.02)
        assert ok["ok"] and ok["delta"] == 0.0
        drift = verify_gguf.ppl_check(277679.75, 19.15, 0.05)
        assert drift["ok"] is False and drift["delta"] > 1
        assert verify_gguf.ppl_check(19.5, 19.15, 0.05)["ok"] is True
        assert verify_gguf.ppl_check(None, 19.15)["ok"] is False
        with pytest.raises(verify_gguf.GGUFCheckError):
            verify_gguf.ppl_check(1.0, 0.0)

    def test_report_mentions_drift(self):
        rep = {
            "ok": True, "size": 1024, "gguf": "x.gguf", "version": "v",
            "arch": "gpt2", "n_expert": 0, "n_expert_used": 0, "moe": False,
            "generation": {"exit_code": 0, "text": "hi", "binary": "llama-completion"},
            "perplexity": {"ok": True, "exit_code": 0, "ppl": 30.0, "ctx": 128},
            "commands": [], "arch_line": None, "expert_line": None,
            "ppl_check": verify_gguf.ppl_check(30.0, 20.0, 0.05),
        }
        text = verify_gguf.format_report(rep)
        assert "DRIFT" in text and "expected PPL 20.0000" in text

    def test_gguf_check_cli_exits_nonzero_on_ppl_drift(self, monkeypatch, tmp_path,
                                                       capsys):
        from dense2moe import __main__ as cli

        measured = {"ppl": 30.0}

        def fake_check(gguf, bin_dir=None, **kwargs):
            return {
                "ok": True, "size": 1024, "gguf": str(gguf), "version": "v",
                "arch": "gpt2", "n_expert": 0, "n_expert_used": 0, "moe": False,
                "generation": {"exit_code": 0, "text": "hi", "binary": "llama-completion"},
                "perplexity": {"ok": True, "exit_code": 0, "ppl": measured["ppl"],
                               "ctx": 128},
                "commands": [], "arch_line": None, "expert_line": None,
                "ppl_check": verify_gguf.ppl_check(
                    measured["ppl"], kwargs.get("expect_ppl"),
                    kwargs.get("ppl_tol", 0.05)),
            }

        monkeypatch.setattr(verify_gguf, "check", fake_check)

        class Args:
            gguf = "x.gguf"
            bin_dir = None
            prompt = "hello"
            n_predict = 2
            corpus = None
            ctx = 128
            chunks = None
            timeout = 10
            expect_ppl = 20.0
            ppl_tol = 0.05
            json = False

        assert cli.cmd_gguf_check(Args()) == 1        # drift -> non-zero
        measured["ppl"] = 20.5
        assert cli.cmd_gguf_check(Args()) == 0        # within tolerance
        Args.expect_ppl = None
        measured["ppl"] = 30.0
        assert cli.cmd_gguf_check(Args()) == 0        # no expectation, no assertion
# --------------------------------------------------------------------------- #
# end-to-end: collapsed GGUF for real non-llama checkpoints
# --------------------------------------------------------------------------- #

HF_CACHE = os.path.join(os.environ.get("TEMP", "/tmp"), "d2m-checkpoints")

E2E_REPOS = {
    "gpt2": ("openai-community/gpt2", "DENSE2MOE_TEST_GPT2_DIR",
             ["config.json", "model.safetensors", "tokenizer.json",
              "tokenizer_config.json", "vocab.json", "merges.txt"],
             {"intermediate_size": 3072, "n_inner": 3072}),
    # Qwen: a real MoE export (arch=qwen2moe / qwen3moe), not collapsed
    "qwen2": ("Qwen/Qwen2.5-0.5B-Instruct", "DENSE2MOE_TEST_QWEN2_DIR",
              ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt"],
              {}),
    "qwen3": ("Qwen/Qwen3-0.6B", "DENSE2MOE_TEST_QWEN3_DIR",
              ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt"],
              {}),
    # bloom shares the `falcon` adapter (transformer.h.N.mlp.dense_h_to_4h) and
    # ships a real GPT-2-BPE tokenizer, which the runtime must recognize.  The
    # hf-internal-testing tiny falcon cannot be run: its synthetic tokenizer.json
    # has a BPE pre-tokenizer that llama.cpp refuses to map (see the falcon case
    # below, which skips for that exact reason).
    "bloom": ("bigscience/bloom-560m", "DENSE2MOE_TEST_BLOOM_DIR",
              ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json"],
              {}),
    "falcon": ("hf-internal-testing/tiny-random-FalconForCausalLM",
               "DENSE2MOE_TEST_FALCON_DIR",
               ["config.json", "model.safetensors", "tokenizer.json",
                "tokenizer_config.json", "generation_config.json"],
               # the HF fixture's config says 37 while its tensors are 4*H
               {"intermediate_size": 128}),
}


def _toolchain_gap():
    download = os.environ.get("DENSE2MOE_TEST_DOWNLOAD") == "1"
    if gguf_export.find_bin_dir() is None and not download:
        return ("no llama.cpp binaries: set DENSE2MOE_LLAMACPP to a bin dir, run "
                "`python -m dense2moe export-gguf --matrix` once, or set "
                "DENSE2MOE_TEST_DOWNLOAD=1")
    src_ok = os.environ.get("DENSE2MOE_GGUF_SRC") or os.path.isfile(
        os.path.join(gguf_export._scratch_root(), "llama.cpp", "convert_hf_to_gguf.py"))
    if not src_ok and not download:
        return ("llama.cpp converter source not present: set DENSE2MOE_GGUF_SRC or "
                "set DENSE2MOE_TEST_DOWNLOAD=1")
    py = os.environ.get("DENSE2MOE_GGUF_PYTHON") or gguf_export._venv_python(
        gguf_export.DEFAULT_VENV)
    if not os.path.isfile(py):
        return (f"no export venv python at {py}: run "
                "`python -m dense2moe export-gguf --dir ... --out ...` once, or set "
                "DENSE2MOE_GGUF_PYTHON")
    return None


def _fetch_checkpoint(family, dst):
    """Copy or download one real checkpoint; returns None when it is unavailable."""
    repo, env_var, files, fix_cfg = E2E_REPOS[family]
    src = os.environ.get(env_var)
    if src:
        if not os.path.isfile(os.path.join(src, "config.json")):
            pytest.fail(f"{env_var}={src!r} has no config.json")
        os.makedirs(dst, exist_ok=True)
        for name in files:
            p = os.path.join(src, name)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(dst, name))
        with open(os.path.join(dst, "config.json"), encoding="utf-8-sig") as f:
            cfg = json.load(f)
        cfg.update(fix_cfg)
        with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        return dst

    if os.environ.get("DENSE2MOE_TEST_DOWNLOAD") != "1":
        return None
    os.makedirs(dst, exist_ok=True)
    for name in files:
        dest = os.path.join(dst, name)
        if os.path.isfile(dest) and os.path.getsize(dest):
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                data = r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise
        with open(dest, "wb") as f:
            f.write(data)
    with open(os.path.join(dst, "config.json"), encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg.update(fix_cfg)
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return dst


@pytest.mark.parametrize("family", ["gpt2", "bloom", "falcon", "qwen2"])
def test_collapsed_gguf_end_to_end(tmp_path, family):
    gap = _toolchain_gap()
    if gap:
        pytest.skip(gap)
    src = _fetch_checkpoint(family, tmp_path / "ckpt")
    if src is None:
        repo, env_var, _files, _fix = E2E_REPOS[family]
        pytest.skip(
            f"no {family} checkpoint: set {env_var} to a local copy of {repo}, "
            "or DENSE2MOE_TEST_DOWNLOAD=1 to fetch it (gpt2 is ~550 MB)")

    moe = surgery.convert(src, str(tmp_path / "moe"), experts=E, top_k=E,
                          router_mode="none", grouping="norm",
                          log=lambda *a: None)
    expected_adapter = {"bloom": "falcon", "qwen2": "llama"}.get(family, family)
    assert moe.detected_arch == expected_adapter

    gguf = str(tmp_path / f"{family}.gguf")
    try:
        res = gguf_export.export_gguf(str(moe.out_dir), gguf, force=True,
                                      log=lambda *a: None)
    except gguf_export.GGUFExportError as exc:
        if "BPE pre-tokenizer" in str(exc):
            pytest.skip(
                f"{family}: the checkpoint's tokenizer.json is not recognised by "
                f"llama.cpp build {gguf_export.PINNED_BUILD} (BPE pre-tokenizer "
                "table), so no GGUF can be produced from it; this is a checkpoint "
                "limitation, not an export bug. Use a real tokenizer (e.g. "
                "DENSE2MOE_TEST_BLOOM_DIR) for the runtime check.")
        raise
    assert res["mode"] == "collapsed", res["reason"]
    assert res["family"] == {"bloom": "falcon"}.get(family, family)
    src_cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    expected_I = src_cfg.get("intermediate_size") or 4 * res["native"]["hidden"]
    assert res["native"]["intermediate"] == expected_I
    assert res["native"]["layers"] == len(moe.layers)
    assert os.path.getsize(gguf) > 0

    rep = verify_gguf.check(gguf, prompt="Hello", n_predict=4, ctx=128)
    assert rep["arch"] in (family, "bloom"), rep
    assert rep["generation"]["exit_code"] == 0, rep["stderr_tail"]
    assert rep["generation"]["ok"], rep["stderr_tail"]
    assert rep["generation"]["binary"] in ("llama-completion.exe", "llama-completion") \
        or rep["generation"].get("fallback_from")
    assert rep["n_expert"] in (0, None), rep["expert_line"]
    ppl = rep["perplexity"]["ppl"]
    assert ppl is not None and np.isfinite(ppl) and ppl > 0, rep["perplexity"]
    assert "arch" in (rep.get("arch_line") or "")

    # the PPL assertion is real: an impossible expectation must be flagged
    tight = verify_gguf.check(gguf, prompt="Hello", n_predict=2, ctx=128,
                              expect_ppl=ppl * 100, ppl_tol=0.01)
    assert tight["ppl_check"]["ok"] is False
    record = {"family": family, "arch": rep["arch"], "ppl": ppl,
              "gguf_bytes": rep["size"], "arch_line": rep["arch_line"]}
    (tmp_path / f"{family}-report.json").write_text(json.dumps(record, indent=2))


def test_llama_moe_gguf_end_to_end(tmp_path):
    """The existing MoE path must keep working (dense vs MoE PPL)."""
    gap = _toolchain_gap()
    if gap:
        pytest.skip(gap)

    src = build_checkpoint("llama", tmp_path / "dense")
    moe = convert_to_moe(src, tmp_path / "moe")
    gguf = str(tmp_path / "llama.gguf")
    res = gguf_export.export_gguf(str(moe.out_dir), gguf, force=True,
                                  expert_scale="auto", log=lambda *a: None)
    assert res["mode"] == "moe", res["reason"]
    rep = verify_gguf.check(gguf, prompt="hello", n_predict=4, ctx=128)
    assert rep["arch"] in ("llama", "mixtral"), rep
    assert rep["n_expert"] == E, rep["expert_line"]
    assert rep["generation"]["exit_code"] == 0 and rep["generation"]["ok"]
    assert np.isfinite(rep["perplexity"]["ppl"])


@pytest.mark.parametrize("family", ["qwen3"])
def test_qwen_moe_gguf_end_to_end(tmp_path, family):
    """Dense Qwen2/Qwen3 -> arch=qwen{2,3}moe, experts active, generation works."""
    gap = _toolchain_gap()
    if gap:
        pytest.skip(gap)
    src = _fetch_checkpoint(family, tmp_path / "ckpt")
    if src is None:
        repo, env_var, _files, _fix = E2E_REPOS[family]
        pytest.skip(
            f"no {family} checkpoint: set {env_var} to a local copy of {repo}, or "
            "DENSE2MOE_TEST_DOWNLOAD=1 to fetch it (Qwen2.5-0.5B ~1 GB, "
            "Qwen3-0.6B ~1.5 GB)")

    moe = surgery.convert(src, str(tmp_path / "moe"), experts=E, top_k=E,
                          router_mode="none", grouping="norm",
                          log=lambda *a: None)
    assert moe.detected_arch == "llama"
    gguf = str(tmp_path / f"{family}.gguf")
    res = gguf_export.export_gguf(str(moe.out_dir), gguf, force=True,
                                  expert_scale="auto", log=lambda *a: None)
    assert res["mode"] == "moe", res["reason"]
    assert res["family"] == family
    assert res["layout"]["target"] == f"{family}moe", res["layout"]

    rep = verify_gguf.check(gguf, prompt="The library was", n_predict=4, ctx=128)
    assert rep["arch"] == f"{family}moe", rep
    assert rep["n_expert"] == E, rep["expert_line"]
    assert rep["n_expert_used"] == E, rep["expert_line"]
    assert rep["generation"]["exit_code"] == 0, rep["stderr_tail"]
    assert rep["generation"]["ok"], rep["stderr_tail"]
    ppl = rep["perplexity"]["ppl"]
    assert ppl is not None and np.isfinite(ppl) and ppl > 0
    (tmp_path / f"{family}-report.json").write_text(json.dumps(
        {"family": family, "arch": rep["arch"], "ppl": ppl,
         "arch_line": rep.get("arch_line")}, indent=2))


def test_deepseek_synthetic_dense_is_exported_as_llama_moe(tmp_path):
    """SYNTHETIC DeepSeek-LLM-shaped checkpoint (MQA), not a real model.

    DeepSeek-LLM is Llama-graph compatible, so its MoE export is arch=llama with
    expert_count/n_expert_used - the same shape SmolLM2 proved.  Real DeepSeek
    dense checkpoints start at 7B, so this uses a synthetic MQA checkpoint and
    says so.
    """
    gap = _toolchain_gap()
    if gap:
        pytest.skip(gap)
    src = build_checkpoint("llama", tmp_path / "dense", kv_heads=1)
    _rewrite_config(src, model_type="deepseek",
                    architectures=["DeepseekForCausalLM"])
    moe = convert_to_moe(src, tmp_path / "moe")
    assert gguf_export.choose_mode(moe.out_dir)[:3:2] == ("moe", "deepseek")

    gguf = str(tmp_path / "deepseek.gguf")
    res = gguf_export.export_gguf(str(moe.out_dir), gguf, force=True,
                                  expert_scale="auto", log=lambda *a: None)
    assert res["mode"] == "moe" and res["layout"]["target"] == "mixtral"
    rep = verify_gguf.check(gguf, prompt="hello", n_predict=4, ctx=128)
    assert rep["arch"] == "llama", rep
    assert rep["n_expert"] == E and rep["n_expert_used"] == E, rep["expert_line"]
    assert rep["generation"]["exit_code"] == 0, rep["stderr_tail"]
    assert np.isfinite(rep["perplexity"]["ppl"])
    cfg = json.load(open(os.path.join(res["layout_dir"], "config.json"),
                         encoding="utf-8"))
    assert cfg["num_key_value_heads"] == 1        # MQA survives the export


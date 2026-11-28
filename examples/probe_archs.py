"""Probe which dense architectures `convert` accepts.

Builds a 1-layer synthetic checkpoint per naming convention, runs the real
converter, and prints PASS/FAIL with the error text. No downloads, no torch.

Run:  python examples/probe_archs.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_ROOT))

from dense2moe import st_io, surgery  # noqa: E402

H, I = 64, 256


def _rng(shape):
    return np.random.default_rng(0).normal(0, 0.02, size=shape).astype(np.float32)


def _base_cfg(model_type, **over):
    cfg = {
        "model_type": model_type,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "hidden_act": "silu",
    }
    cfg.update(over)
    return cfg


def case_llama():
    return _base_cfg("llama"), {
        "model.layers.0.mlp.gate_proj.weight": _rng((I, H)),
        "model.layers.0.mlp.up_proj.weight": _rng((I, H)),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I)),
        "model.embed_tokens.weight": _rng((128, H)),
    }


def case_updown():
    return _base_cfg("gpt_neox"), {
        "model.layers.0.mlp.up_proj.weight": _rng((I, H)),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I)),
        "model.embed_tokens.weight": _rng((128, H)),
    }


def case_gemma():
    return _base_cfg("gemma2", hidden_act="gelu_pytorch_tanh"), {
        "model.layers.0.mlp.gate_proj.weight": _rng((I, H)),
        "model.layers.0.mlp.up_proj.weight": _rng((I, H)),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I)),
    }


def case_phi3_fused():
    return _base_cfg("phi3"), {
        "model.layers.0.mlp.gate_up_proj.weight": _rng((2 * I, H)),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I)),
    }


def case_gpt2():
    return _base_cfg("gpt2"), {
        "transformer.h.0.mlp.c_fc.weight": _rng((H, I)),
        "transformer.h.0.mlp.c_proj.weight": _rng((I, H)),
    }


def case_falcon():
    return _base_cfg("falcon"), {
        "transformer.h.0.mlp.dense_h_to_4h.weight": _rng((H, I)),
        "transformer.h.0.mlp.dense_4h_to_h.weight": _rng((I, H)),
    }


def case_mpt():
    return _base_cfg("mpt"), {
        "transformer.blocks.0.ffn.up_proj.weight": _rng((I, H)),
        "transformer.blocks.0.ffn.down_proj.weight": _rng((H, I)),
    }


def case_bert():
    return _base_cfg("bert"), {
        "bert.encoder.layer.0.intermediate.dense.weight": _rng((H, I)),
        "bert.encoder.layer.0.output.dense.weight": _rng((I, H)),
    }


def case_t5():
    return _base_cfg("t5"), {
        "encoder.block.0.layer.0.DenseReluDense.wi_0.weight": _rng((H, I)),
        "encoder.block.0.layer.0.DenseReluDense.wi_1.weight": _rng((H, I)),
        "encoder.block.0.layer.0.DenseReluDense.wo.weight": _rng((I, H)),
    }


CASES = [
    ("llama / qwen3 / mistral / olmo", case_llama),
    ("up+down only (gpt-neox-ish)", case_updown),
    ("gemma2 (gelu_tanh, gate/up/down)", case_gemma),
    ("phi3 fused gate_up_proj", case_phi3_fused),
    ("gpt2 (c_fc / c_proj, Conv1D)", case_gpt2),
    ("falcon (dense_h_to_4h)", case_falcon),
    ("mpt (ffn.up_proj)", case_mpt),
    ("bert (intermediate.dense)", case_bert),
    ("t5 (DenseReluDense.wi_0/wi_1)", case_t5),
]


def run(name, factory):
    cfg, tensors = factory()
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        out = os.path.join(td, "out")
        os.makedirs(src)
        with open(os.path.join(src, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        st_io.write_file(os.path.join(src, "model.safetensors"), tensors)
        try:
            res = surgery.convert(src, out, experts=2, top_k=1, log=lambda *a: None)
            return "PASS", res.detected_arch, (f"{res.out_tensors} tensors out, "
                                               f"expert params {res.expert_params:,}")
        except Exception as exc:  # noqa: BLE001 - we want the message
            msg = str(exc).replace("\n", " ")
            return "FAIL", "-", msg[:120]


def main() -> int:
    print(f"{'architecture':<34}{'result':<7}{'convention':<11}detail")
    print("-" * 108)
    ok = 0
    for name, factory in CASES:
        status, conv, detail = run(name, factory)
        ok += status == "PASS"
        print(f"{name:<34}{status:<7}{conv:<11}{detail}")
    print("-" * 108)
    print(f"supported {ok}/{len(CASES)} naming conventions")
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())

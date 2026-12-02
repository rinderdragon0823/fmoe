"""Build a tiny synthetic qwen35moe checkpoint to validate the llama.cpp converter contract.

Usage: python make_tiny_qwen35moe.py OUTDIR [--layout fused|separate]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def build(out: Path, layout: str, layout_prefix: str, shexp: int) -> None:
    out.mkdir(parents=True, exist_ok=True)

    V = 248320  # keep the real tokenizer vocab size so tokenizer.json matches
    H = 64
    L = 2
    NH = 4
    NKV = 2
    HD = 16
    LKH = 2   # linear_num_key_heads
    LVH = 6   # linear_num_value_heads
    LKD = 16
    LVD = 16
    CONV = 4
    E = 4
    MOE_FF = 32
    TOPK = 2

    qkv_rows = 2 * LKH * LKD + LVH * LVD
    z_rows = LVH * LVD

    cfg = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe_text",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": 248044,
        "eos_token_id": 248044,
        "dtype": "bfloat16",
        "full_attention_interval": 4,
        "head_dim": HD,
        "hidden_act": "silu",
        "hidden_size": H,
        "initializer_range": 0.02,
        "intermediate_size": MOE_FF,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": CONV,
        "linear_key_head_dim": LKD,
        "linear_num_key_heads": LKH,
        "linear_num_value_heads": LVH,
        "linear_value_head_dim": LVD,
        "max_position_embeddings": 4096,
        "moe_intermediate_size": MOE_FF,
        "shared_expert_intermediate_size": shexp,
        "num_attention_heads": NH,
        "num_experts": E,
        "num_experts_per_tok": TOPK,
        "num_hidden_layers": L,
        "num_key_value_heads": NKV,
        "num_local_experts": E,
        "output_gate_type": "swish",
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": V,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(0)

    def r(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * 0.02).to(torch.bfloat16)

    def ones(*shape: int) -> torch.Tensor:
        return torch.ones(*shape, dtype=torch.bfloat16)

    t: dict[str, torch.Tensor] = {}
    p = layout_prefix
    t[f"{p}embed_tokens.weight"] = r(V, H)
    t["lm_head.weight"] = r(V, H)
    t[f"{p}norm.weight"] = ones(H)

    for i in range(L):
        b = f"{p}layers.{i}."
        t[b + "input_layernorm.weight"] = ones(H)
        t[b + "post_attention_layernorm.weight"] = ones(H)
        t[b + "mlp.gate.weight"] = r(E, H)
        if shexp > 0:
            t[b + "mlp.shared_expert_gate.weight"] = torch.zeros(1, H, dtype=torch.bfloat16)
            t[b + "mlp.shared_expert.gate_proj.weight"] = torch.zeros(shexp, H, dtype=torch.bfloat16)
            t[b + "mlp.shared_expert.up_proj.weight"] = torch.zeros(shexp, H, dtype=torch.bfloat16)
            t[b + "mlp.shared_expert.down_proj.weight"] = torch.zeros(H, shexp, dtype=torch.bfloat16)
        if layout == "fused":
            t[b + "mlp.experts.gate_up_proj"] = r(E, 2 * MOE_FF, H)
        else:
            t[b + "mlp.experts.gate_proj"] = r(E, MOE_FF, H)
            t[b + "mlp.experts.up_proj"] = r(E, MOE_FF, H)
        t[b + "mlp.experts.down_proj"] = r(E, H, MOE_FF)

        if cfg["layer_types"][i] == "linear_attention":
            la = b + "linear_attn."
            t[la + "A_log"] = r(LVH)
            t[la + "dt_bias"] = r(LVH)
            t[la + "conv1d.weight"] = r(qkv_rows, 1, CONV)
            t[la + "in_proj_qkv.weight"] = r(qkv_rows, H)
            t[la + "in_proj_z.weight"] = r(z_rows, H)
            t[la + "in_proj_a.weight"] = r(LVH, H)
            t[la + "in_proj_b.weight"] = r(LVH, H)
            t[la + "norm.weight"] = ones(LVD)
            t[la + "out_proj.weight"] = r(H, z_rows)
        else:
            sa = b + "self_attn."
            # attn_output_gate: q_proj carries [q | gate] rows
            t[sa + "q_proj.weight"] = r(2 * NH * HD, H)
            t[sa + "k_proj.weight"] = r(NKV * HD, H)
            t[sa + "v_proj.weight"] = r(NKV * HD, H)
            t[sa + "o_proj.weight"] = r(H, NH * HD)
            t[sa + "q_norm.weight"] = ones(HD)
            t[sa + "k_norm.weight"] = ones(HD)

    save_file(t, str(out / "model.safetensors"), metadata={"format": "pt"})
    stale = out / "model.safetensors.index.json"
    if stale.exists():
        stale.unlink()

    src = Path(os.environ.get(
        "QWEN27B_MOE_SRC", Path(tempfile.gettempdir()) / "qwen27b-moe"))
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (src / name).exists():
            shutil.copy2(src / name, out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layout", choices=["fused", "separate"], default="fused")
    ap.add_argument("--prefix", default="model.language_model.", help="tensor name prefix (empty string allowed)")
    ap.add_argument("--shexp", type=int, default=0, help="shared expert intermediate size (0 = gate only)")
    a = ap.parse_args()
    build(Path(a.out), a.layout, a.prefix, a.shexp)
    print("wrote", a.out, a.layout, repr(a.prefix))

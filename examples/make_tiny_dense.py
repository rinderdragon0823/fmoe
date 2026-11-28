"""Create a tiny synthetic DENSE transformer so you can try dense2moe locally.

    python examples/make_tiny_dense.py OUT_DIR [--no-gate] [--layers 2]

Not a download: everything is random numpy weights, shaped like a real Llama/GPT
checkpoint (model.layers.{i}.mlp.{gate_,up_,down_}proj.weight, ...).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # .../tools
from dense2moe import st_io  # noqa: E402

H, I, V, HEADS, KV = 64, 256, 128, 4, 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--no-gate", action="store_true", help="write up/down-only MLPs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    head_dim = H // HEADS
    t = {}

    def add(name, shape, scale=None):
        s = scale if scale is not None else 1.0 / np.sqrt(shape[-1])
        t[name] = rng.normal(0.0, s, size=shape).astype(np.float32)

    add("model.embed_tokens.weight", (V, H))
    for i in range(args.layers):
        p = f"model.layers.{i}"
        add(f"{p}.self_attn.q_proj.weight", (H, H))
        add(f"{p}.self_attn.k_proj.weight", (KV * head_dim, H))
        add(f"{p}.self_attn.v_proj.weight", (KV * head_dim, H))
        add(f"{p}.self_attn.o_proj.weight", (H, H))
        t[f"{p}.input_layernorm.weight"] = np.ones(H, dtype=np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, dtype=np.float32)
        if not args.no_gate:
            add(f"{p}.mlp.gate_proj.weight", (I, H))
        add(f"{p}.mlp.up_proj.weight", (I, H))
        add(f"{p}.mlp.down_proj.weight", (H, I))
    t["model.norm.weight"] = np.ones(H, dtype=np.float32)
    add("model.lm_head.weight", (V, H))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st_io.write_file(out / "model.safetensors", t, metadata={"format": "pt"})
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": args.layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "head_dim": head_dim,
        "vocab_size": V,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}  ({len(t)} tensors, {sum(a.size for a in t.values()):,} params)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

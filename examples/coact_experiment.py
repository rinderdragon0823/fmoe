"""Measure whether co-activation grouping beats contiguous grouping.

Real model, real weights, no training:

  * layer-0 input distribution = RMSNorm(embedding rows) for random tokens, which
    is exactly what layer 0 sees before its MLP
  * A = silu(gate h) * (up h)  (the actual intermediate activations)
  * split the intermediate axis into E chunks three ways: contiguous, norm order,
    and co-activation clusters from group_coact
  * for every token, pick the best top-k subset and measure the relative L2 error
    of the reconstructed FFN output against the full dense FFN

Run:
    python examples/coact_experiment.py --model <hf checkpoint dir> [--layer 0] [--experts 8]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import group_coact, st_io  # noqa: E402


def _read(model_dir, names):
    """Read selected tensors from an HF checkpoint (single or sharded)."""
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    files = []
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        files = [os.path.join(model_dir, f) for f in files]
    else:
        files = [os.path.join(model_dir, f) for f in os.listdir(model_dir)
                 if f.endswith(".safetensors")]
    out = {}
    for path in files:
        header, _ = st_io.read_header(path)
        meta = st_io.tensor_meta(header)
        sh = st_io.Shard(path)
        for n in names:
            if n in meta and n not in out:
                out[n] = np.asarray(sh.get(n), dtype=np.float64)
        if len(out) == len(names):
            break
    return out


def rmsnorm(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def best_topk_error(expert_out, full, k):
    """Mean relative L2 error of the best top-k subset per token."""
    E = expert_out.shape[0]          # [E, N, H]
    N = full.shape[0]
    combos = list(itertools.combinations(range(E), k))
    best = np.full(N, np.inf)
    for combo in combos:
        rec = expert_out[list(combo)].sum(axis=0)
        err = np.linalg.norm(full - rec, axis=1) / np.maximum(
            np.linalg.norm(full, axis=1), 1e-12)
        best = np.minimum(best, err)
    return float(best.mean())


def evaluate(order, gate, up, down, h, E, ks):
    chunks = group_coact.split_sizes(len(order), E)
    a = silu(h @ gate[order].T) * (h @ up[order].T)
    full = a @ down[:, order].T
    outs = []
    start = 0
    for c in chunks:
        sl = slice(start, start + c)
        outs.append(a[:, sl] @ down[:, order[sl]].T)
        start += c
    outs = np.stack(outs)
    return {k: best_topk_error(outs, full, k) for k in ks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default="1,2")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]

    base = f"model.layers.{a.layer}.mlp"
    t = _read(a.model, [f"{base}.gate_proj.weight", f"{base}.up_proj.weight",
                        f"{base}.down_proj.weight", "model.embed_tokens.weight",
                        f"model.layers.{a.layer}.input_layernorm.weight"])
    if len(t) < 5:
        print("missing tensors:", sorted(t))
        return 2
    gate, up, down = t[f"{base}.gate_proj.weight"], t[f"{base}.up_proj.weight"], t[f"{base}.down_proj.weight"]
    emb = t["model.embed_tokens.weight"]
    ln = t[f"model.layers.{a.layer}.input_layernorm.weight"]

    rng = np.random.default_rng(a.seed)
    ids = rng.integers(0, emb.shape[0], size=a.tokens)
    h = rmsnorm(emb[ids], ln)

    I = gate.shape[0]
    results = {}
    contig = np.arange(I, dtype=np.int64)
    results["contiguous"] = evaluate(contig, gate, up, down, h, a.experts, ks)

    scores = np.linalg.norm(gate, axis=1)
    results["norm"] = evaluate(np.argsort(-scores), gate, up, down, h, a.experts, ks)

    A = group_coact.neuron_activations(gate, up, h)
    coact = group_coact.coact_order(A, a.experts, seed=a.seed)
    results["coact"] = evaluate(coact, gate, up, down, h, a.experts, ks)

    print(f"model {os.path.basename(a.model)}  layer {a.layer}  I={I}  E={a.experts}  "
          f"tokens={a.tokens}")
    print(f"  {'order':<12}" + "".join(f"{'k=' + str(k):>12}" for k in ks))
    for name in ("contiguous", "norm", "coact"):
        print(f"  {name:<12}" + "".join(f"{results[name][k]:>12.5f}" for k in ks))
    base_v = results["contiguous"]
    for name in ("norm", "coact"):
        gain = [100 * (1 - results[name][k] / base_v[k]) for k in ks]
        print(f"  {name} vs contiguous: " +
              "  ".join(f"k={k} {g:+.1f}%" for k, g in zip(ks, gain)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

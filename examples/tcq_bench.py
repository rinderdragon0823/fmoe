"""Benchmark TCQ against affine int on real expert weights.

Run:
  python examples/tcq_bench.py --model <ckpt> --tensor model.layers.0.mlp.gate_proj.weight
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import st_io, tcq  # noqa: E402


def read_tensor(model_dir, name):
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        paths = [os.path.join(model_dir, f) for f in files]
    else:
        paths = [os.path.join(model_dir, f) for f in os.listdir(model_dir)
                 if f.endswith(".safetensors")]
    for p in paths:
        sh = st_io.Shard(p)
        if name in sh.meta:
            return np.asarray(sh.get(name), dtype=np.float32)
    raise SystemExit(f"{name} not found")


def int_quant(x, bits):
    q = 2 ** bits
    lo, hi = float(x.min()), float(x.max())
    s = (hi - lo) / (q - 1) if hi > lo else 1.0
    code = np.round((x - lo) / s)
    return lo + code * s


def int_quant_blocks(blocks, bits):
    """Per-block affine, i.e. what a GGUF K-quant actually stores."""
    q = 2 ** bits
    lo = blocks.min(axis=1, keepdims=True)
    hi = blocks.max(axis=1, keepdims=True)
    s = (hi - lo) / (q - 1)
    s[s <= 0] = 1.0
    return lo + np.round((blocks - lo) / s) * s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tensor", default="model.layers.0.mlp.gate_proj.weight")
    ap.add_argument("--blocks", type=int, default=160)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fit-points", type=int, default=2048)
    ap.add_argument("--fit-iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    w = read_tensor(a.model, a.tensor)
    flat = w.reshape(-1)[: a.blocks * tcq.BLOCK]
    n = flat.size // tcq.BLOCK
    blocks = flat[: n * tcq.BLOCK].reshape(n, tcq.BLOCK)
    base = float((blocks ** 2).sum())

    print(f"tensor {a.tensor}  shape {w.shape}  blocks={n}  "
          f"rms={np.sqrt((blocks**2).mean()):.5f}")

    t0 = time.perf_counter()
    cb_rand = tcq.random_codebook(seed=a.seed)
    vals_rand = tcq._precompute(cb_rand)
    err_rand = 0.0
    for b in range(n):
        d, qs = tcq.encode_block(blocks[b], vals_rand, a.k, scale_iters=2, cyclic_passes=3)
        rec = tcq.decode_block(d, qs, vals_rand, a.k)
        err_rand += float(((blocks[b] - rec) ** 2).sum())
    t_rand = time.perf_counter() - t0

    t0 = time.perf_counter()
    cb_fit = tcq.fit_codebook(flat, n_points=a.fit_points, iters=a.fit_iters, seed=a.seed)
    t_fit = time.perf_counter() - t0
    vals_fit = tcq._precompute(cb_fit)
    err_fit = 0.0
    for b in range(n):
        d, qs = tcq.encode_block(blocks[b], vals_fit, a.k, scale_iters=2, cyclic_passes=3)
        rec = tcq.decode_block(d, qs, vals_fit, a.k)
        err_fit += float(((blocks[b] - rec) ** 2).sum())
    t_tcq_fit = time.perf_counter() - t0 - t_fit

    # whole 4-weight-group codebooks: the family of vectors the trellis can emit
    states = np.arange(tcq.STATES)
    cb4_rand = tcq.random_codebook4d(n_vectors=256, seed=a.seed)
    vals4_rand = tcq.state_values4(cb4_rand, states)
    err4_rand = 0.0
    for b in range(n):
        d, qs = tcq.encode_block(blocks[b], vals4_rand, a.k, scale_iters=2, cyclic_passes=3)
        rec = tcq.decode_block(d, qs, vals4_rand, a.k)
        err4_rand += float(((blocks[b] - rec) ** 2).sum())

    cb4_fit = tcq.fit_codebook4d(flat, n_vectors=256, iters=8, seed=a.seed)
    vals4_fit = tcq.state_values4(cb4_fit, states)
    err4_fit = 0.0
    for b in range(n):
        d, qs = tcq.encode_block(blocks[b], vals4_fit, a.k, scale_iters=2, cyclic_passes=3)
        rec = tcq.decode_block(d, qs, vals4_fit, a.k)
        err4_fit += float(((blocks[b] - rec) ** 2).sum())

    rows = [
        ("tcq random cb", tcq.bits_per_weight(a.k), np.sqrt(err_rand / base)),
        ("tcq fitted cb", tcq.bits_per_weight(a.k), np.sqrt(err_fit / base)),
        ("tcq 4d random", tcq.bits_per_weight(a.k), np.sqrt(err4_rand / base)),
        ("tcq 4d fitted", tcq.bits_per_weight(a.k), np.sqrt(err4_fit / base)),
    ]
    for bits in (2, 3, 4):
        e = float(((blocks - int_quant_blocks(blocks, bits)) ** 2).sum())
        rows.append((f"int{bits}", float(bits), np.sqrt(e / base)))

    print(f"  {'codec':<16}{'bpw':>7}{'rel_l2':>10}{'KB/tensor':>12}")
    n_weights = w.size
    for name, bpw, rel in rows:
        print(f"  {name:<16}{bpw:>7.3f}{rel:>10.4f}{bpw * n_weights / 8 / 1024:>12.1f}")
    print(f"  {"duration rand":<16}{t_rand:>7.2f}s over {n} blocks "
          f"({1000 * t_rand / max(n, 1):.1f} ms/block)")
    print(f"  {"codebook fit":<16}{t_fit:>7.2f}s")
    print(f"  {'tcq fitted enc':<16}{t_tcq_fit:>7.2f}s over {n} blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Rate-distortion sweep: TCQ k=3/5/15 vs affine 1..4 bits, several tensors."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from dense2moe import tcq  # noqa: E402
from tcq_bench import int_quant_blocks, read_tensor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="0,15")
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--ks", default="3,5,15")
    a = ap.parse_args()

    ks = [int(x) for x in a.ks.split(",")]
    layers = [int(x) for x in a.layers.split(",")]
    states = np.arange(tcq.STATES)
    cb = tcq.random_codebook(seed=0)
    vals = tcq._precompute(cb)

    print(f"{'layer':>5} {'tensor':<10} {'codec':<12} {'bpw':>6} {'rel_l2':>9}")
    for layer in layers:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"model.layers.{layer}.mlp.{proj}.weight"
            try:
                w = read_tensor(a.model, name)
            except SystemExit:
                continue
            flat = w.reshape(-1)
            n = min(a.blocks, flat.size // tcq.BLOCK)
            blocks = flat[: n * tcq.BLOCK].reshape(n, tcq.BLOCK)
            base = float((blocks ** 2).sum())
            for k in ks:
                err = 0.0
                t0 = time.perf_counter()
                for b in range(n):
                    d, qs = tcq.encode_block(blocks[b], vals, k,
                                             scale_iters=2, cyclic_passes=3)
                    rec = tcq.decode_block(d, qs, vals, k)
                    err += float(((blocks[b] - rec) ** 2).sum())
                dt = time.perf_counter() - t0
                print(f"{layer:>5} {proj:<10} {'tcq k=%d' % k:<12} "
                      f"{tcq.bits_per_weight(k):>6.3f} "
                      f"{np.sqrt(err / base):>9.4f}   ({1000 * dt / n:.0f} ms/block)")
            for bits in (1, 2, 3, 4):
                rec = int_quant_blocks(blocks, bits)
                rel = float(np.sqrt(((blocks - rec) ** 2).sum() / base))
                print(f"{layer:>5} {proj:<10} {'int%d' % bits:<12} "
                      f"{bits:>6.3f} {rel:>9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

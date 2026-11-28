"""Smoke test for the TCQ core: encode -> decode must beat int2 at 2 bits."""
import sys, time
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import tcq

rng = np.random.default_rng(0)
cb = tcq.random_codebook(seed=0)
values = tcq._precompute(cb)

w = rng.normal(0, 0.02, size=128).astype(np.float32)
k = 5
t0 = time.perf_counter()
d, qs = tcq.encode_block(w, values, k)
t1 = time.perf_counter()
rec = tcq.decode_block(d, qs, values, k)
rel = np.linalg.norm(w - rec) / np.linalg.norm(w)
print(f"k={k} bpw={tcq.bits_per_weight(k):.3f} bytes={len(qs)} "
      f"rel_l2={rel:.4f} time={1000*(t1-t0):.1f}ms scale={float(d):.5f}")

# symbol roundtrip
syms = np.arange(32) % (1 << k)
qs2 = tcq._pack_symbols(syms, k)
back = tcq._unpack_symbols(qs2, k)
print("symbol roundtrip:", np.array_equal(syms, back))

# naive int2 comparison at the same bit budget
def int_quant(x, bits):
    q = 2 ** bits
    lo, hi = x.min(), x.max()
    s = (hi - lo) / (q - 1) if hi > lo else 1.0
    code = np.round((x - lo) / s)
    return lo + code * s

for bits in (2, 3):
    r = int_quant(w, bits)
    print(f"int{bits} rel_l2={np.linalg.norm(w-r)/np.linalg.norm(w):.4f} "
          f"bpw={bits}")

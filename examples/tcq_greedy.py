import sys
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import tcq

rng = np.random.default_rng(0)
cb = tcq.random_codebook(seed=0)
values = tcq._precompute(cb)
w = rng.normal(0, 0.02, size=128).astype(np.float32)

d = float(np.sqrt((w ** 2).mean()))  # codebook RMS is 1
print(f"scale guess {d:.5f}")

# greedy: each step independently picks its best state (valid only for k=15)
syms = np.zeros(32, dtype=np.int64)
for t in range(32):
    err = tcq._block_error(w[4 * t:4 * t + 4], values, d)
    # step t reads state(31 - t), so the symbol for step t lives at index 31 - t
    syms[31 - t] = int(err.argmin())
qs = tcq._pack_symbols(syms, 15)
rec = tcq.decode_block(np.float16(d), qs, values, 15)
rel = np.linalg.norm(w - rec) / np.linalg.norm(w)
print(f"greedy k=15 rel={rel:.4f}")

# does the decoder return the states we asked for?
st = tcq.states_from_stream(qs, 15)
print("states match symbols:", np.array_equal(st, syms))
print("first symbols:", syms[:4], "decoded states:", st[:4])

# and with the ideal per-step error at this scale
best = np.mean([float(tcq._block_error(w[4 * t:4 * t + 4], values, d).min())
                for t in range(32)])
print(f"mean best per-step err {best:.3e}   signal per step {float((w[:4]**2).sum()):.3e}")

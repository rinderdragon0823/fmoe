import sys
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import tcq

rng = np.random.default_rng(0)
cb = tcq.random_codebook(seed=0)
values = tcq._precompute(cb)
w = rng.normal(0, 0.02, size=128).astype(np.float32)

for k in (15, 5, 3):
    d, qs = tcq.encode_block(w, values, k, scale_iters=1, cyclic_passes=1)
    rec = tcq.decode_block(d, qs, values, k)
    rel = np.linalg.norm(w - rec) / np.linalg.norm(w)
    st = tcq.states_from_stream(qs, k)
    # per-step residual to see whether some steps are right and others are not
    per = []
    for t in range(tcq.STEPS):
        seg = slice(4 * t, 4 * t + 4)
        per.append(np.linalg.norm(w[seg] - rec[seg]) / max(np.linalg.norm(w[seg]), 1e-12))
    print(f"k={k:>2} bpw={tcq.bits_per_weight(k):.3f} rel={rel:.4f} "
          f"steps good(rel<0.6)={sum(1 for x in per if x < 0.6)}/32 "
          f"median={np.median(per):.3f}")
    # is the decoded state at step t the one whose values best match that step?
    errs = np.array([np.sum((w[4 * t:4 * t + 4] - float(d) * values[st[t]]) ** 2)
                     for t in range(tcq.STEPS)])
    print(f"      mean stored-state err {errs.mean():.3e}  "
          f"mean best-possible err "
          f"{np.mean([float(tcq._block_error(w[4*t:4*t+4], values, float(d)).min()) for t in range(tcq.STEPS)]):.3e}")

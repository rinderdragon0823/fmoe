"""Trellis-coded quantisation (TCQ) for expert weights.

This is the QTIP / Gyro family of formats: instead of rounding each weight
independently, a block of 128 weights is coded as a walk through a 2^15-state
de Bruijn trellis, so the rounding error is shaped across the whole block.
At 1.375 bits/weight it reconstructs far better than 2-bit round-to-nearest,
which is what makes it interesting for experts that only fire sometimes.

Format (identical shape to the Gyro TQK layouts, our own codebook):

    block  = 128 weights
           = { fp16 scale d; qs[4*K] }          # 32 steps of K bits
    state  = 15 bits; step t emits 4 weights
    values = d * codebook(state)                # 4 floats from 2 codebook points
    stream = 32 K-bit symbols, LSB first, circular

Encoder: Viterbi over the trellis (2^15 states, 2^K branches per state), with a
second pass to approximate the tail-biting cycle.  Decoder: rebuild the state
window from the bit stream and read the codebook, so it is O(n) and trivially
parallel.

Two codebooks are provided:
  * `random_codebook(seed)`: deterministic Gaussian pairs, ~the Gyro/QTIP idea
  * `fit_codebook(weights)`: k-means over the block's weight pairs, which is
    where this can beat a fixed global table (store the table per tensor:
    2048 * 2 fp16 = 8 KiB, negligible next to the weights)

Nothing here needs torch; numpy only.  See `docs/TCQ.md` for the measured
comparison against affine int quantisation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BLOCK = 128
STEPS = 32            # 32 steps of 4 weights
STATES = 1 << 15      # 15-bit state
MASK15 = STATES - 1
HASH = np.uint32(0x9E3779B1)


@dataclass
class QuantResult:
    blocks: int
    bits_per_weight: float
    rel_l2: float
    payload: np.ndarray      # uint8, block_bytes per block
    scales: np.ndarray       # float16 per block


def block_bytes(k: int) -> int:
    return 2 + 4 * k


def bits_per_weight(k: int) -> float:
    return 8.0 * block_bytes(k) / BLOCK


def random_codebook(n_points: int = 2048, seed: int = 0) -> np.ndarray:
    """[n_points, 2] fp16-valued codebook, deterministic."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, 1.0, size=(n_points, 2))
    pts /= math.sqrt((pts ** 2).mean())
    return pts.astype(np.float16)


def random_codebook4d(n_vectors: int = 256, seed: int = 0) -> np.ndarray:
    """[n, 4] codebook of whole 4-weight groups (one trellis step)."""
    if n_vectors & (n_vectors - 1):
        raise ValueError("n_vectors must be a power of two (hash mask)")
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=(n_vectors, 4))
    v /= math.sqrt((v ** 2).mean())
    return v.astype(np.float16)


def state_values4(cb4: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Map a state to one 4-value vector (no two-point hash).

    The hash still spreads the 32768 states over the table, but the entry is a
    whole 4-weight group, so the family of vectors the trellis can produce is
    the table itself rather than a product of two 2-D points.
    """
    c = np.asarray(cb4, dtype=np.float32)
    n = c.shape[0]
    if n & (n - 1):
        raise ValueError("codebook size must be a power of two")
    x = (states.astype(np.uint32) * HASH) & np.uint32(0xFFFFFFFF)
    idx = (x >> np.uint32(19)) & np.uint32(n - 1)
    return c[idx]


def fit_codebook4d(weights: np.ndarray, n_vectors: int = 256, *,
                   iters: int = 12, seed: int = 0,
                   batch: int = 20000) -> np.ndarray:
    """k-means over whole 4-weight groups, normalised per block.

    This is the fix for the two-point codebook: fitting the marginal pair
    distribution does not match the 4-D vectors the trellis can emit, so the
    fit never helped.  Fitting 4-D groups directly optimises the thing the
    decoder actually reconstructs.
    """
    if n_vectors & (n_vectors - 1):
        raise ValueError("n_vectors must be a power of two")
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n_blocks = w.size // BLOCK
    blocks = w[:n_blocks * BLOCK].reshape(n_blocks, BLOCK)
    rms = np.sqrt((blocks ** 2).mean(axis=1, keepdims=True))
    rms[rms < 1e-12] = 1.0
    groups = (blocks / rms).reshape(-1, 4)
    rng = np.random.default_rng(seed)
    C = groups[rng.choice(groups.shape[0], size=n_vectors, replace=False)].copy()
    n = groups.shape[0]
    for _ in range(iters):
        sel = rng.choice(n, size=min(batch, n), replace=False)
        P = groups[sel]
        d2 = ((P[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        lab = d2.argmin(axis=1)
        order = np.argsort(lab, kind="stable")
        lab_sorted, P_sorted = lab[order], P[order]
        uniq, starts = np.unique(lab_sorted, return_index=True)
        ends = np.concatenate([starts[1:], [len(lab_sorted)]])
        for j, s0, e0 in zip(uniq, starts, ends):
            C[j] = P_sorted[s0:e0].mean(axis=0)
    C /= max(float(np.sqrt((C ** 2).mean())), 1e-12)
    return C.astype(np.float16)


def state_points(states: np.ndarray) -> tuple:
    """Hash a state into two codebook indices (the Gyro rule)."""
    x = (states.astype(np.uint32) * HASH) & np.uint32(0xFFFFFFFF)
    p0 = (x >> np.uint32(21)) & np.uint32(2047)
    p1 = (x >> np.uint32(10)) & np.uint32(2047)
    return p0, p1


def state_values(cb: np.ndarray, states: np.ndarray) -> np.ndarray:
    """[len, 4] float32 values the decoder sees for each state."""
    p0, p1 = state_points(states)
    c = np.asarray(cb, dtype=np.float32)
    out = np.empty((len(states), 4), dtype=np.float32)
    out[:, 0:2] = c[p0]
    out[:, 2:4] = c[p1]
    return out


def _precompute(cb: np.ndarray) -> np.ndarray:
    return state_values(cb, np.arange(STATES))


def _pack_symbols(symbols: np.ndarray, k: int) -> bytes:
    """32 K-bit symbols -> 4K bytes, LSB first, no padding between symbols."""
    bits = np.zeros(STEPS * k, dtype=np.uint8)
    for u in range(STEPS):
        s = int(symbols[u])
        for b in range(k):
            bits[u * k + b] = (s >> b) & 1
    out = bytearray(4 * k)
    for i, bit in enumerate(bits):
        if bit:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _unpack_symbols(qs: bytes, k: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(qs, dtype=np.uint8),
                         bitorder="little")[:STEPS * k]
    symbols = np.zeros(STEPS, dtype=np.int64)
    for u in range(STEPS):
        chunk = bits[u * k:(u + 1) * k]
        val = 0
        for b in range(k):
            val |= int(chunk[b]) << b
        symbols[u] = val
    return symbols


def states_from_stream(qs: bytes, k: int) -> np.ndarray:
    """The decoder's rule: state(t) = 15-bit window of the circular stream."""
    total = STEPS * k
    bits = np.unpackbits(np.frombuffer(qs, dtype=np.uint8),
                         bitorder="little")[:total]
    ext = np.concatenate([bits, bits[:15]])
    states = np.zeros(STEPS, dtype=np.int64)
    for t in range(STEPS):
        start = (STEPS - 1 - t) * k
        win = ext[start:start + 15]
        val = 0
        for b in range(15):
            val |= int(win[b]) << b
        states[t] = val
    return states


def decode_block(d, qs: bytes, values: np.ndarray, k: int) -> np.ndarray:
    st = states_from_stream(qs, k)
    return (np.float32(d) * values[st]).reshape(-1)[:BLOCK]


def _block_error(w: np.ndarray, vals: np.ndarray, d: float) -> np.ndarray:
    """Squared error of every state for the 4 weights of one step."""
    return ((w[None, :] - np.float32(d) * vals) ** 2).sum(axis=1)


def encode_block(w: np.ndarray, values: np.ndarray, k: int, *,
                 scale_iters: int = 3, cyclic_passes: int = 4) -> tuple:
    """Encode 128 weights.  Returns (fp16 scale, 4K bytes).

    The trellis is the Gyro/QTIP one: `state(u)` is the 15-bit window at bit
    `u*k` of the circular stream, and step `t` of the block reads
    `state(31 - t)`.  A 15-bit window holds `15/k` symbols, so this encoder
    requires `15 % k == 0` (k = 1, 3, 5, 15); the interesting one is k = 5
    (1.375 bpw).
    """
    if 15 % k:
        raise ValueError(f"k must divide 15 (1, 3, 5, 15), got {k}")
    w = np.asarray(w, dtype=np.float32).reshape(BLOCK)
    if not np.all(np.isfinite(w)):
        return np.float16(0.0), bytes(4 * k)
    cb_norm = float((values ** 2).mean())
    d = float(np.sqrt(float((w ** 2).mean()) / max(cb_norm, 1e-12)))

    steps = w.reshape(STEPS, 4)
    limit = 1 << k
    nlow = 1 << (15 - k)
    mask_low = nlow - 1

    best = None
    for _ in range(max(1, scale_iters)):
        # err_u[u]: error of the 4 weights that step t = 31-u reads
        err_u = np.stack([_block_error(steps[STEPS - 1 - u], values, d)
                          for u in range(STEPS)])

        start_state = None
        qs_best = bytes(4 * k)
        for _pass in range(max(1, cyclic_passes)):
            cost = err_u[0].copy()
            if start_state is not None:
                fixed = np.full(STATES, np.inf)
                fixed[start_state] = cost[start_state]
                cost = fixed
            back = np.zeros((STEPS + 1, nlow), dtype=np.int32)
            for u in range(1, STEPS + 1):
                grouped = cost.reshape(nlow, limit)
                back[u] = grouped.argmin(axis=1)
                add = err_u[u] if u < STEPS else err_u[0]
                cost = np.tile(grouped.min(axis=1), limit) + add
            s_end = int(np.argmin(cost))

            states = np.zeros(STEPS + 1, dtype=np.int64)
            states[STEPS] = s_end
            for u in range(STEPS - 1, -1, -1):
                low = states[u + 1] & mask_low
                states[u] = (low << k) | int(back[u + 1][low])
            # symbol u is the low k bits of state(u)
            symbols = (states[:STEPS] & (limit - 1)).astype(np.int64)
            qs_best = _pack_symbols(symbols, k)
            closed = int(states[0]) == s_end
            start_state = s_end
            if closed:
                break

        qs = qs_best
        st = states_from_stream(qs, k)
        rec = values[st].reshape(-1)
        den = float(np.dot(rec, rec))
        d_new = float(np.dot(w, rec)) / den if den > 0 else d
        err = float(np.sum((w - np.float32(d_new) * rec) ** 2))
        # scale is stored as fp16, so score the value that will be stored
        d16 = np.float16(d_new)
        err16 = float(np.sum((w - np.float32(d16) * rec) ** 2))
        if best is None or err16 < best[0] - 1e-12:
            best = (err16, d16, qs)
        d = d_new
    err, d16, qs = best
    return d16, qs


def quantize_tensor(w: np.ndarray, cb: np.ndarray, k: int, *,
                    max_blocks: int | None = None, seed: int = 0) -> QuantResult:
    """Quantise a 2-D tensor (flattened row-major) block by block."""
    flat = np.asarray(w, dtype=np.float32).reshape(-1)
    n_blocks = flat.size // BLOCK
    if max_blocks is not None:
        n_blocks = min(n_blocks, int(max_blocks))
    values = _precompute(cb)
    payload = np.zeros((n_blocks, block_bytes(k)), dtype=np.uint8)
    scales = np.zeros(n_blocks, dtype=np.float16)
    err = 0.0
    base = 0.0
    for b in range(n_blocks):
        chunk = flat[b * BLOCK:(b + 1) * BLOCK]
        d, qs = encode_block(chunk, values, k, scale_iters=2, cyclic_passes=2)
        scales[b] = d
        payload[b, :len(qs)] = np.frombuffer(qs, dtype=np.uint8)
        rec = decode_block(d, qs, values, k)
        err += float(np.sum((chunk - rec) ** 2))
        base += float(np.sum(chunk ** 2))
    rel = math.sqrt(err / base) if base > 0 else 0.0
    return QuantResult(blocks=n_blocks, bits_per_weight=bits_per_weight(k),
                       rel_l2=rel, payload=payload, scales=scales)


def dequantize_tensor(res: QuantResult, cb: np.ndarray, k: int,
                      shape: tuple) -> np.ndarray:
    values = _precompute(cb)
    out = np.zeros((res.blocks, BLOCK), dtype=np.float32)
    for b in range(res.blocks):
        out[b] = decode_block(res.scales[b], res.payload[b].tobytes(), values, k)
    n = int(np.prod(shape))
    return out.reshape(-1)[:n].reshape(shape)


def fit_codebook(weights: np.ndarray, n_points: int = 2048, *,
                 iters: int = 12, seed: int = 0, batch: int = 20000) -> np.ndarray:
    """Mini-batch k-means over the weight pairs of a tensor: [2048, 2] fp16.

    The codebook size is fixed at 2048 because the state->point hash is an
    11-bit mask.  Fitting it per tensor is what distinguishes this from a global
    table: 8 KiB of side data buys a code that matches that tensor's pairs.
    """
    if n_points != 2048:
        raise ValueError("codebook size is fixed at 2048 by the 11-bit hash")
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n_blocks = w.size // BLOCK
    blocks = w[:n_blocks * BLOCK].reshape(n_blocks, BLOCK)
    # fit the *shape* of the weights, not their magnitude: the fp16 scale
    # absorbs magnitude, so pairs are normalised by each block's RMS first
    rms = np.sqrt((blocks ** 2).mean(axis=1, keepdims=True))
    rms[rms < 1e-12] = 1.0
    nb = blocks / rms
    pairs = nb.reshape(-1, 2)
    if pairs.shape[0] < n_points:
        rng = np.random.default_rng(seed)
        pairs = rng.normal(size=(n_points, 2))
    rng = np.random.default_rng(seed)
    idx = rng.choice(pairs.shape[0], size=n_points, replace=False)
    C = pairs[idx].copy()
    n = pairs.shape[0]
    for _ in range(iters):
        sel = rng.choice(n, size=min(batch, n), replace=False)
        P = pairs[sel]
        d2 = ((P[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        lab = d2.argmin(axis=1)
        order = np.argsort(lab, kind="stable")
        lab_sorted = lab[order]
        P_sorted = P[order]
        # segment boundaries for the batch mean update
        uniq, starts = np.unique(lab_sorted, return_index=True)
        ends = np.concatenate([starts[1:], [len(lab_sorted)]])
        for j, s0, e0 in zip(uniq, starts, ends):
            C[j] = P_sorted[s0:e0].mean(axis=0)
    C /= max(float(np.sqrt((C ** 2).mean())), 1e-12)
    return C.astype(np.float16)

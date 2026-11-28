"""Quantization for the squeeze stage: per-tensor / per-group affine, 2-8 bits.

Quantizer
---------
For each group of `G` contiguous values (G = numel for `mode="tensor"`):

    lo, hi = group min/max
    s      = (hi - lo) / (2**bits - 1)        (s = 1 for a constant group)
    zero   = -lo / s                          (affine zero point, stored f32)
    q      = clip(round(v / s + zero), 0, 2**bits - 1)
    v_hat  = (q - zero) * s

Constant groups are represented exactly (q = 0, v_hat = lo).  For non-constant
groups the round-to-nearest bound is `|v - v_hat| <= s/2`, which is what
`dequant-check` compares against.

Codes are bit-packed little-endian, LSB-first, `ceil(numel * bits / 8)` bytes
(no padding beyond the final byte), which is why 6/3/2-bit tensors really are
smaller than 8-bit ones.  Scale/zero overhead is 8 bytes per group and is
included in every byte count.

Distortion is measured on the expert *output* (through `refmlp`), not only on
the weight MSE: a bit budget is only meaningful if the FFN error is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import refmlp

BITS = (8, 6, 4, 3, 2)
MODES = ("group", "tensor")


@dataclass
class QuantTensor:
    shape: tuple
    bits: int
    mode: str
    group_size: int
    codes: np.ndarray          # uint8, flat, values 0..2**bits-1
    scale: np.ndarray          # float32 [G]
    zero: np.ndarray           # float32 [G]
    numel: int
    bound: float               # max |v - v_hat| guarantee for this tensor

    @property
    def groups(self) -> int:
        return int(self.scale.size)

    @property
    def packed_nbytes(self) -> int:
        return (int(self.numel) * int(self.bits) + 7) // 8

    @property
    def nbytes(self) -> int:
        """Packed codes + float32 scale/zero."""
        return self.packed_nbytes + 8 * self.groups


def _group_minmax(flat: np.ndarray, G: int):
    n = flat.size
    ng = (n + G - 1) // G
    pad = ng * G - n
    if pad:
        lo = np.concatenate([flat, np.full(pad, np.inf)]).reshape(ng, G).min(axis=1)
        hi = np.concatenate([flat, np.full(pad, -np.inf)]).reshape(ng, G).max(axis=1)
    else:
        lo = flat.reshape(ng, G).min(axis=1)
        hi = flat.reshape(ng, G).max(axis=1)
    return lo, hi


def quantize(w, bits: int = 4, mode: str = "group", group_size: int = 32) -> QuantTensor:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES} (got {mode!r})")
    bits = int(bits)
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be 1..8 (got {bits})")
    arr = np.asarray(w)
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"quantize needs a float tensor, got {arr.dtype}")
    shape = tuple(int(s) for s in arr.shape)
    flat = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        raise ValueError("cannot quantize an empty tensor")

    G = n if mode == "tensor" else max(1, int(group_size))
    lo, hi = _group_minmax(flat, G)
    levels = 1 << bits
    const = hi <= lo
    scale = np.where(const, 1.0, (hi - lo) / float(levels - 1))
    zero = -lo / scale
    gi = np.arange(n) // G
    s_i = scale[gi]
    z_i = zero[gi]
    q = np.rint(flat / s_i + z_i)
    q = np.clip(q, 0.0, float(levels - 1)).astype(np.uint8)

    bound_groups = np.where(const, 0.0, scale / 2.0)
    bound = float(bound_groups.max()) if bound_groups.size else 0.0
    # float32 storage of scale/zero adds a negligible, bounded slack
    bound += 6e-8 * (float(np.max(np.abs(flat))) + 1.0) + 1e-12

    return QuantTensor(
        shape=shape, bits=bits, mode=mode, group_size=G,
        codes=q, scale=scale.astype(np.float32), zero=zero.astype(np.float32),
        numel=n, bound=bound,
    )


def dequantize(qt: QuantTensor) -> np.ndarray:
    n = int(qt.numel)
    G = int(qt.group_size)
    gi = np.arange(n) // G
    vals = (qt.codes.astype(np.float64) - qt.zero[gi].astype(np.float64)) \
        * qt.scale[gi].astype(np.float64)
    return vals.reshape(qt.shape)


# --------------------------------------------------------------------------- #
# bit packing (little-endian, LSB-first)
# --------------------------------------------------------------------------- #

def pack_codes(codes, bits: int) -> bytes:
    flat = np.ascontiguousarray(codes, dtype=np.uint8).ravel()
    n = flat.size
    bits = int(bits)
    if bits == 8:
        return flat.tobytes()
    wide = np.zeros((n, bits), dtype=np.uint8)
    for i in range(bits):
        wide[:, i] = (flat >> i) & 1
    return np.packbits(wide.reshape(-1), bitorder="little").tobytes()


def unpack_codes(buf: bytes, n: int, bits: int) -> np.ndarray:
    n = int(n)
    bits = int(bits)
    if bits == 8:
        arr = np.frombuffer(buf, dtype=np.uint8)
        if arr.size < n:
            raise ValueError(f"packed buffer has {arr.size} bytes, need {n}")
        return arr[:n].copy()
    stream = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")
    need = n * bits
    if stream.size < need:
        raise ValueError(f"packed buffer too short: {stream.size} bits, need {need}")
    wide = stream[:need].reshape(n, bits).astype(np.uint16)
    shifts = np.arange(bits, dtype=np.uint16)
    return np.sum(wide << shifts, axis=1).astype(np.uint8)


# --------------------------------------------------------------------------- #
# error measurement
# --------------------------------------------------------------------------- #

def weight_error(w, bits: int, mode: str = "group", group_size: int = 32) -> dict:
    arr = np.asarray(w, dtype=np.float64)
    qt = quantize(arr, bits, mode, group_size)
    dq = dequantize(qt)
    diff = dq - arr
    den = float(np.linalg.norm(arr))
    return {
        "mse": float(np.mean(diff ** 2)),
        "max_abs": float(np.max(np.abs(diff))),
        "rel_l2": float(np.linalg.norm(diff) / den) if den else 0.0,
        "nbytes": qt.nbytes,
        "bound": qt.bound,
    }


def quantize_expert(expert_w: dict, bits: int, mode: str = "group",
                    group_size: int = 32) -> dict:
    """Quantize the weight tensors of one expert; biases are left untouched."""
    return {name: quantize(arr, bits, mode, group_size)
            for name, arr in expert_w.items() if name.endswith(".weight")}


def dequantize_expert(expert_w: dict, qmap: dict) -> dict:
    return {name: (dequantize(qmap[name]) if name in qmap else arr)
            for name, arr in expert_w.items()}


def expert_nbytes(qmap: dict) -> int:
    return int(sum(qt.nbytes for qt in qmap.values()))


def expert_bound(expert_w: dict, qmap: dict) -> float:
    """Conservative output-agnostic bound: max per-tensor round error bound."""
    return float(max((qt.bound for qt in qmap.values()), default=0.0))


def output_error(bundle, h, expert_index: int, bits: int, mode: str = "group",
                 group_size: int = 32) -> dict:
    """Relative L2 error of one expert's *output* after quantization."""
    w = bundle.experts[int(expert_index)]
    qmap = quantize_expert(w, bits, mode, group_size)
    wq = dequantize_expert(w, qmap)
    y = refmlp.mlp_forward(w, h, act=bundle.act, gate=bundle.gate)
    yq = refmlp.mlp_forward(wq, h, act=bundle.act, gate=bundle.gate)
    return {
        "rel_l2": refmlp.rel_l2(yq, y),
        "max_abs": refmlp.max_abs(yq, y),
        "nbytes": expert_nbytes(qmap),
        "bound": expert_bound(w, qmap),
        "bits": int(bits),
    }

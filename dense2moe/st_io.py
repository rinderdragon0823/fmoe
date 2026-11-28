"""Minimal, dependency-free safetensors reader/writer.

Format (https://github.com/huggingface/safetensors):
    8 bytes  : little-endian uint64 header length N
    N bytes  : UTF-8 JSON header {"tensor": {"dtype","shape","data_offsets"}, "__metadata__": {...}}
    rest     : raw tensor bytes, concatenated in header order

This module implements the format directly (numpy only) so that:
  * BF16 tensors can be handled without torch,
  * every tensor can be streamed with seek/read (no full-file mapping),
  * bytes written by us are spec-compliant (validated against the official
    `safetensors` package in the test-suite when it is installed).
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np

HEADER_LEN_BYTES = 8

# dtype string -> numpy dtype (BF16 has no numpy equivalent and is special-cased)
ST_TO_NP = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("bool"),
    "U64": np.dtype("<u8"),
    "U32": np.dtype("<u4"),
    "U16": np.dtype("<u2"),
}
NP_TO_ST = {v: k for k, v in ST_TO_NP.items() if k not in ("U64", "U32", "U16")}
NP_TO_ST[np.dtype("<f4")] = "F32"
NP_TO_ST[np.dtype(">f4")] = "F32"
NP_TO_ST[np.dtype("float32")] = "F32"

ITEMSIZE = {k: v.itemsize for k, v in ST_TO_NP.items()}
ITEMSIZE["BF16"] = 2

FLOAT_DTYPES = ("F64", "F32", "F16", "BF16")


def dtype_itemsize(dtype: str) -> int:
    try:
        return ITEMSIZE[dtype]
    except KeyError:
        raise ValueError(f"unsupported safetensors dtype {dtype!r}") from None


def np_dtype_to_st(dtype) -> str:
    d = np.dtype(dtype)
    if d.kind == "b":
        return "BOOL"
    key = d.newbyteorder("<")
    if key in NP_TO_ST:
        return NP_TO_ST[key]
    raise ValueError(f"no safetensors dtype for numpy dtype {d}")


# --------------------------------------------------------------------------- #
# BF16 helpers (numpy has no bfloat16, so bf16 is decoded to float32 on read)
# --------------------------------------------------------------------------- #

def bf16_bytes_to_f32(buf: bytes) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.dtype("<u2"))
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 (exact for bf16-representable values)."""
    f = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    # Chunked: the uint64 intermediate is 8 bytes/element, so converting a 1.3 B
    # element embedding in one go asks for ~10 GiB and fails on a loaded box.
    out = bytearray()
    step = 16_000_000
    for i in range(0, f.size, step):
        chunk = f[i:i + step]
        u = chunk.view(np.uint32).astype(np.uint64)
        lsb = (u >> 16) & 1
        rounded = u + 0x7FFF + lsb
        out += (rounded >> 16).astype("<u2").tobytes()
    return bytes(out)


def nbytes_of(shape, dtype: str) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n * dtype_itemsize(dtype)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

def read_header(path) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset). Tensor order is preserved."""
    with open(path, "rb") as f:
        raw = f.read(HEADER_LEN_BYTES)
        if len(raw) != HEADER_LEN_BYTES:
            raise ValueError(f"{path}: file too short to be safetensors")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 100 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {n}")
        blob = f.read(n)
        if len(blob) != n:
            raise ValueError(f"{path}: truncated header")
    try:
        header = json.loads(blob.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: header is not valid UTF-8 JSON ({exc})") from None
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header is not a JSON object")
    return header, HEADER_LEN_BYTES + n


def tensor_meta(header: dict) -> dict:
    """header -> {name: (dtype, shape, (start, end))} skipping __metadata__."""
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"bad tensor entry for {name!r}")
        shape = tuple(int(s) for s in info.get("shape", ()))
        dtype = str(info.get("dtype", ""))
        offs = info.get("data_offsets")
        if not isinstance(offs, (list, tuple)) or len(offs) != 2:
            raise ValueError(f"bad data_offsets for {name!r}")
        start, end = int(offs[0]), int(offs[1])
        expect = nbytes_of(shape, dtype) if dtype in ITEMSIZE else end - start
        if end - start != expect:
            raise ValueError(
                f"{name!r}: data_offsets span {end - start} bytes but shape {shape} "
                f"x {dtype} needs {expect}"
            )
        out[name] = (dtype, shape, (start, end))
    return out


class Shard:
    """A single safetensors file opened for streaming reads."""

    def __init__(self, path):
        self.path = str(path)
        self.header, self.data_start = read_header(self.path)
        self.meta = tensor_meta(self.header)
        self.metadata = self.header.get("__metadata__") or {}

    def keys(self) -> list:
        return list(self.meta.keys())

    def __contains__(self, name) -> bool:
        return name in self.meta

    def dtype(self, name) -> str:
        return self.meta[name][0]

    def shape(self, name) -> tuple:
        return self.meta[name][1]

    def nbytes(self, name) -> int:
        start, end = self.meta[name][2]
        return end - start

    def get(self, name) -> np.ndarray:
        """Read one tensor. bf16 is returned as float32; everything else keeps its dtype."""
        dtype, shape, (start, end) = self.meta[name]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + start)
            buf = f.read(end - start)
        if len(buf) != end - start:
            raise ValueError(f"{self.path}: truncated tensor {name!r}")
        if dtype == "BF16":
            return bf16_bytes_to_f32(buf).reshape(shape)
        return np.frombuffer(buf, dtype=ST_TO_NP[dtype]).reshape(shape).copy()

    def iter_tensors(self, names=None):
        for name in (self.keys() if names is None else names):
            yield name, self.get(name)

    def close(self) -> None:  # parity with the official API; nothing held open
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

def write_file(path, tensors: dict, metadata: dict | None = None) -> int:
    """Write {name: ndarray-or-(array, dtype-string)} to `path`. Returns file size."""
    if not tensors:
        raise ValueError("refusing to write a safetensors file with no tensors")
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    blobs = []
    offset = 0
    for name, value in tensors.items():
        if isinstance(value, tuple):
            arr, dtype = value
        else:
            arr, dtype = value, np_dtype_to_st(value.dtype)
        arr = np.asarray(arr)
        if dtype == "BF16":
            data = f32_to_bf16_bytes(arr)
        else:
            data = np.ascontiguousarray(
                arr.astype(ST_TO_NP[dtype], copy=False)
            ).tobytes()
        expect = nbytes_of(arr.shape, dtype)
        if len(data) != expect:
            raise ValueError(f"{name}: encoded {len(data)} bytes, expected {expect}")
        header[name] = {
            "dtype": dtype,
            "shape": [int(s) for s in arr.shape],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)

    hjson = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hjson += b" " * ((-len(hjson)) % 8)  # keep data 8-byte aligned

    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)
    return HEADER_LEN_BYTES + len(hjson) + offset


def read_with_official(path) -> dict:
    """Cross-check helper used by the tests (requires the `safetensors` package)."""
    from safetensors.numpy import load_file

    return load_file(str(path))

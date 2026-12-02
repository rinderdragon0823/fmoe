"""Memory-tier placement planner: which experts live where.

`allocate` / `auto` decide **how many bits** each expert gets.  This module
decides **where the bytes live**, which is the other half of the Strata trick:

  * **VRAM**  - resident on the GPU, read at --vram-bw,
  * **RAM**   - resident in host memory, streamed over the PCIe link
                (--pcie-bw; the effective rate is min(--ram-bw, --pcie-bw)),
  * **SSD**   - streamed from disk at --ssd-bw.

The cost model is deliberately simple and explicit:

    expected_ms_per_token = 1e3 * sum_e freq_e * bytes_e / bw(tier_e)

with `freq_e` = probability that expert `e` appears in the top-k of a token
(from the same oracle assignment `auto` uses), so `sum_e freq_e = k`.  Two
numbers are always reported and never conflated:

  * **k-hot**  - the expected bytes a token actually touches (sum freq_e = k),
  * **all-experts** - every expert read once per token (no routing sparsity),
    the pessimistic upper bound.

Assignment is the fractional-knapsack greedy: experts are ordered by
`freq_e / bytes_e`, each takes VRAM if it still fits, else RAM, else SSD.
That is *not* an exact optimum (the true LP orders by freq alone for equal
bandwidth ratios, and the integer version can pack better), and the table says
so.  Bytes-per-expert are computed with the same formula `pack` uses
(`ceil(numel*bits/8)` codes + 8 B per group), so `--plan-in` widths reproduce
the packed artifact exactly.

`--joint` chooses `(bits, tier)` together: it starts from every expert at the
highest allowed bit width (the best quality, slowest placement), then spends a
distortion budget (`--max-distortion`) on the bit downgrades that buy the most
milliseconds, re-deriving the tier split after every step and printing the
Pareto frontier it walked.  The quality table `D_e(b)` is `allocate`'s.
Each step is ranked by `(distortion added) / (ms saved)`, the reciprocal
ranking of "distortion saved per ms saved" read from the fast end of the
curve; ties break on expert index, so the walk is deterministic.

Everything is numpy + stdlib, deterministic, no network.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import numpy as np

from . import allocate as allocate_mod
from . import auto as auto_mod
from . import layers as layers_mod
from . import oracle as oracle_mod
from . import pack as pack_mod
from . import surgery

FORMAT = "fmoe-place-v1"
TIERS = ("vram", "ram", "ssd")

# Documented defaults: the target machine from the task (8 GB GPU, 64 GB RAM)
# plus illustrative bandwidths.  They are placeholders, not measurements.
DEFAULT_VRAM_BYTES = 8 * 10 ** 9
DEFAULT_RAM_BYTES = 64 * 10 ** 9
DEFAULT_SSD_BYTES = 1_200 * 10 ** 9
DEFAULT_VRAM_BW = 500.0 * 10 ** 9
DEFAULT_RAM_BW = 50.0 * 10 ** 9
DEFAULT_PCIE_BW = 25.0 * 10 ** 9
DEFAULT_SSD_BW = 3.5 * 10 ** 9

CAVEAT = ("model-based estimate from the bandwidths in `hardware`, NOT measured "
          "tok/s; the runtime must honour the emitted plan (bits + tier per "
          "tensor) for these numbers to mean anything")

# candidates re-checked against the actual tier re-packing before a downgrade
# is accepted (the local key is only a ranking heuristic)
_JOINT_LOOKAHEAD = 8

# --------------------------------------------------------------------------- #
# unit parsing
# --------------------------------------------------------------------------- #

_BW_RE = re.compile(
    r"(?i)^([0-9]+(?:\.[0-9]+)?)\s*([kmgt])?\s*(i?b)?\s*(?:/\s*s|ps|s)?$"
)


def parse_bandwidth(text) -> float:
    """Bytes/second from `600GB/s`, `50GBps`, `25G/s`, `1.2TB/s`, or a number.

    The letter is required for the SI/IEC forms; a bare number is taken as
    bytes/second (so `5e8` and `500GB/s` both mean 5e8 B/s).  Decimal GB is
    the default, `GiB` selects the binary form.
    """
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().replace("_", "").replace(",", "")
    if not s:
        raise ValueError("empty bandwidth")
    m = _BW_RE.match(s)
    if m and m.group(2):
        letter = m.group(2).lower()
        decimal = {"k": 10 ** 3, "m": 10 ** 6, "g": 10 ** 9, "t": 10 ** 12}[letter]
        binary = {"k": 2 ** 10, "m": 2 ** 20, "g": 2 ** 30, "t": 2 ** 40}[letter]
        mult = binary if (m.group(3) or "").lower().startswith("i") else decimal
        return float(m.group(1)) * float(mult)
    return float(auto_mod.parse_bytes(s))


def _human_bytes(n) -> str:
    n = float(n)
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n:.0f} B"


def _human_bw(bw) -> str:
    return f"{float(bw) / 1e9:.1f} GB/s"


# --------------------------------------------------------------------------- #
# hardware detection
# --------------------------------------------------------------------------- #

def _total_ram_bytes() -> int | None:
    """Physical RAM in bytes: ctypes on Windows, /proc/meminfo, sysconf."""
    if os.name == "nt":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(float(line.split()[1]) * 1024)
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def _run_cmd(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=15)


def _nvidia_vram_bytes(runner=None) -> int | None:
    """Max single-GPU VRAM via nvidia-smi (MiB -> bytes), or None."""
    runner = runner or _run_cmd
    try:
        out = runner(["nvidia-smi", "--query-gpu=memory.total",
                      "--format=csv,noheader,nounits"])
    except Exception:
        return None
    if out is None:
        return None
    text = getattr(out, "stdout", out)
    if getattr(out, "returncode", 0) not in (0, None):
        return None
    vals = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            vals.append(float(line.split(",")[0]))
        except ValueError:
            continue
    if not vals:
        return None
    return int(max(vals) * 1024 * 1024)


def detect_hardware(*, ram_reader=None, vram_reader=None) -> dict:
    """Detect RAM/VRAM; fall back to the documented defaults and say so.

    `ram_reader` / `vram_reader` are injectable for tests and must return
    bytes or None.  Only capacities are detected - bandwidths cannot be read
    reliably, so they stay at the CLI defaults.
    """
    ram_reader = ram_reader or _total_ram_bytes
    vram_reader = vram_reader or _nvidia_vram_bytes
    notes = []

    try:
        ram = ram_reader()
    except Exception:
        ram = None
    ram_ok = bool(ram)
    if ram:
        ram = int(ram)
        notes.append(f"detected {_human_bytes(ram)} system RAM")
    else:
        ram = int(DEFAULT_RAM_BYTES)
        notes.append(
            f"could not read system RAM; using the documented default "
            f"{_human_bytes(DEFAULT_RAM_BYTES)}")

    try:
        vram = vram_reader()
    except Exception:
        vram = None
    vram_ok = bool(vram)
    if vram:
        vram = int(vram)
        notes.append(f"detected {_human_bytes(vram)} NVIDIA VRAM (nvidia-smi)")
    else:
        vram = int(DEFAULT_VRAM_BYTES)
        notes.append(
            f"nvidia-smi/VRAM probe failed; using the documented default "
            f"{_human_bytes(DEFAULT_VRAM_BYTES)}")

    return {
        "ram_bytes": ram,
        "vram_bytes": vram,
        "detected": {"ram": ram_ok, "vram": vram_ok},
        "ram_detected": ram_ok,
        "vram_detected": vram_ok,
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# discovery / byte accounting
# --------------------------------------------------------------------------- #

def discover_expert_tensors(src_dir) -> dict:
    """{layer: {expert: [{name, kind, param, numel, shape}]}} (headers only)."""
    src = os.path.abspath(str(src_dir))
    files, ordered, shards = surgery.discover(src)
    where = {n: shards[f] for f in files for n in ordered[f]}
    scanned = layers_mod.scan(where)
    table = {}
    for layer, group in scanned.items():
        if not group.has_experts:
            continue
        for e, params in group.experts.items():
            for key, name in params.items():
                kind, param = key.split(".", 1)
                shape = tuple(int(s) for s in where[name].shape(name))
                numel = int(np.prod(shape)) if shape else 1
                table.setdefault(layer, {}).setdefault(e, []).append({
                    "name": name,
                    "kind": kind,
                    "param": param,
                    "numel": numel,
                    "shape": list(shape),
                })
    if not table:
        raise ValueError(
            f"{src}: no expert tensors found; run `convert` first (expected "
            "<base>.mlp.experts.<E>.<kind>.<param> under the checkpoint's own "
            "layer namespace)")
    for layer, experts in table.items():
        for e, ts in experts.items():
            ts.sort(key=lambda t: (t["kind"], t["param"]))
    return table


def tensor_bytes(numel: int, bits: int, mode: str = "group",
                 group_size: int = 32) -> int:
    """Packed codes + float32 scale/zero for one weight tensor (same as `pack`)."""
    numel = int(numel)
    G = numel if mode == "tensor" else max(1, int(group_size))
    groups = (numel + G - 1) // G
    return (numel * int(bits) + 7) // 8 + 8 * groups


def expert_bytes(tensors, bits: int, mode: str = "group",
                 group_size: int = 32) -> int:
    """Bytes of one expert at one bit width: weights quantized, biases raw f32."""
    total = 0
    for t in tensors:
        if t["param"] == "weight":
            total += tensor_bytes(t["numel"], bits, mode, group_size)
        else:
            total += 4 * int(t["numel"])
    return int(total)


# --------------------------------------------------------------------------- #
# the tier split
# --------------------------------------------------------------------------- #

def assign_tiers(freqs, sizes, caps, bws) -> tuple:
    """Greedy frequency-density fill: VRAM first, then RAM, remainder SSD.

    Items are visited in descending `freq / bytes` order (the instruction's
    key), each goes to the fastest tier with room.  Returns `(tiers, used)`
    where `used` is the byte total per tier.  Raises if the SSD cannot hold
    the remainder, because then the plan is not placeable at all.
    """
    freqs = [float(v) for v in freqs]
    sizes = [int(v) for v in sizes]
    if len(freqs) != len(sizes):
        raise ValueError("freqs and sizes must have the same length")
    room = {"vram": int(caps["vram"]), "ram": int(caps["ram"])}
    if room["vram"] < 0 or room["ram"] < 0:
        raise ValueError("tier capacities must be non-negative")
    order = sorted(range(len(freqs)),
                   key=lambda i: (-(freqs[i] / max(1, sizes[i])), i))
    tiers = [None] * len(freqs)
    for i in order:
        s = sizes[i]
        if s <= room["vram"]:
            tiers[i] = "vram"
            room["vram"] -= s
        elif s <= room["ram"]:
            tiers[i] = "ram"
            room["ram"] -= s
        else:
            tiers[i] = "ssd"
    used = {t: 0 for t in TIERS}
    for i, t in enumerate(tiers):
        used[t] += sizes[i]
    if used["ssd"] > int(caps["ssd"]):
        raise ValueError(
            f"{used['ssd']:,} B would have to stream from SSD but --ssd is "
            f"{int(caps['ssd']):,} B; raise --ssd/--ram/--vram "
            f"(VRAM used {used['vram']:,} / {int(caps['vram']):,}, "
            f"RAM used {used['ram']:,} / {int(caps['ram']):,})")
    return tiers, used


def ms_estimates(freqs, sizes, tiers, bws, k: int | None = None) -> dict:
    """(k-hot, all-experts) decode time in ms/token from the tier split."""
    khot = 0.0
    allx = 0.0
    per_tier = {t: 0.0 for t in TIERS}
    bytes_tok = 0.0
    for f, s, t in zip(freqs, sizes, tiers):
        bw = float(bws[t])
        if bw <= 0:
            raise ValueError(f"bandwidth for tier {t!r} must be positive")
        ms = 1e3 * float(s) / bw
        allx += ms
        ms_k = ms * float(f)
        khot += ms_k
        per_tier[t] += ms_k
        bytes_tok += float(f) * float(s)
    total_k = sum(float(v) for v in freqs) if k is None else float(k)
    return {
        "ms_per_token_khot": float(khot),
        "ms_per_token_all_experts": float(allx),
        "bytes_per_token_khot": float(bytes_tok),
        "k": float(total_k),
        "per_tier_ms": per_tier,
        "work_share": {t: (per_tier[t] / khot if khot else 0.0) for t in TIERS},
    }


# --------------------------------------------------------------------------- #
# per-layer preparation (frequencies, optional D_e(b))
# --------------------------------------------------------------------------- #

def prepare_layers(src_dir, layers, *, hidden_dir=None, top_k=None,
                   allow_synthetic: bool = False, tokens: int = 128,
                   seed: int = 0, max_subsets: int = oracle_mod.DEFAULT_MAX_SUBSETS,
                   need_distortion: bool = False, bits_options=(2, 3, 4, 6, 8),
                   group_size: int = 32, mode: str = "group",
                   warn=None) -> list:
    src = os.path.abspath(str(src_dir))
    out = []
    for layer in layers:
        bundle = oracle_mod.load_layer(src, layer)
        h, synthetic = auto_mod.load_hidden_for_layer(
            hidden_dir, layer, bundle.H, allow_synthetic=allow_synthetic,
            tokens=tokens, seed=seed, warn=warn)
        k = int(bundle.k if top_k is None else top_k)
        k = max(1, min(int(bundle.E), k))
        ref = oracle_mod.oracle_assign(bundle, h, k, max_subsets=max_subsets)
        prep = {
            "h": h,
            "synthetic": bool(synthetic),
            "k": k,
            "freq": np.asarray(ref.frequency(), dtype=np.float64),
            "oracle_rel_error": float(ref.rel_error),
        }
        if need_distortion:
            D, S, opts = allocate_mod.distortion_table(
                bundle, h, bits_options=bits_options, group_size=group_size,
                mode=mode)
            prep.update({"D": D, "S": S, "D_opts": tuple(int(b) for b in opts)})
        # Keep only the identity of the layer: holding every layer's expert
        # weights would need the whole model resident (and float64 copies on
        # top), which exhausts memory on 20B+ checkpoints.
        prep["bundle"] = _LayerRef(int(bundle.layer), int(bundle.E))
        del bundle
        out.append(prep)
    return out


class _LayerRef:
    """Lightweight stand-in for a loaded layer bundle (layer index + E)."""

    __slots__ = ("layer", "E")

    def __init__(self, layer: int, E: int):
        self.layer = layer
        self.E = E


def _uniform_bits_map(preps, plan_table, default_bits) -> dict:
    """(layer_index, expert) -> bits from --plan-in, else the uniform --bits."""
    out = {}
    for li, prep in enumerate(preps):
        layer = prep["bundle"].layer
        per = plan_table.get(int(layer), {})
        for e in range(prep["bundle"].E):
            out[(li, e)] = int(per.get(int(e), int(default_bits)))
    return out


def _plan_meta(plan_in) -> dict:
    """group_size/mode recorded by `auto --plan-out` (empty when absent)."""
    if not plan_in:
        return {}
    try:
        if isinstance(plan_in, dict):
            raw = plan_in
        else:
            with open(str(plan_in), "r", encoding="utf-8-sig") as f:
                raw = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {"group_size": raw.get("group_size"), "mode": raw.get("mode")}


def _build_units(preps, tensor_table, bits_map, mode, group_size) -> list:
    units = []
    for li, prep in enumerate(preps):
        layer = prep["bundle"].layer
        for e in range(prep["bundle"].E):
            ts = tensor_table[layer][e]
            bits = int(bits_map[(li, e)])
            units.append({
                "li": li, "e": e, "layer": layer,
                "freq": float(prep["freq"][e]),
                "bits": bits,
                "bytes": expert_bytes(ts, bits, mode, group_size),
                "tensors": ts,
            })
    return units


# --------------------------------------------------------------------------- #
# joint (bits, tier) greedy
# --------------------------------------------------------------------------- #

def joint_plan(preps, tensor_table, caps, bws, bits_options, cap,
               mode: str = "group", group_size: int = 32) -> dict:
    """Choose (bits, tier) jointly under capacity + distortion constraints.

    Start from the best quality (highest bits) and the slowest tiers; spend the
    distortion slack `cap - D` on bit downgrades, always taking the downgrade
    with the **least distortion added per ms saved**, and re-deriving the tier
    split after each step.  The walk is a Pareto frontier from slow/best-quality
    to fast/worst-quality; the last point is the chosen plan.
    """
    opts = sorted({int(b) for b in bits_options})
    if len(opts) < 1:
        raise ValueError("--bits-options must not be empty")
    if cap is None:
        raise ValueError("joint mode needs a distortion cap")
    cap = float(cap)
    if cap < 0:
        raise ValueError(f"--max-distortion must be >= 0, got {cap}")
    for li, prep in enumerate(preps):
        miss = [b for b in opts if b not in prep["D_opts"]]
        if miss:
            raise ValueError(
                f"layer {prep['bundle'].layer}: bits {miss} missing from the "
                f"distortion table {list(prep['D_opts'])}")

    units = []
    for li, prep in enumerate(preps):
        layer = prep["bundle"].layer
        for e in range(prep["bundle"].E):
            units.append({
                "li": li, "e": e, "layer": layer,
                "freq": float(prep["freq"][e]),
                "tensors": tensor_table[layer][e],
            })

    def size(u, b):
        return expert_bytes(u["tensors"], b, mode, group_size)

    def dist(u, j):
        D = preps[u["li"]]["D"]
        col = preps[u["li"]]["D_opts"].index(opts[j])
        return float(D[u["e"], col])

    n = len(units)
    start = len(opts) - 1                     # highest bits = best quality
    idx = [start] * n
    sizes = [size(u, opts[start]) for u in units]
    freqs = [u["freq"] for u in units]
    tiers, _used = assign_tiers(freqs, sizes, caps, bws)

    d_cur = sum(u["freq"] * dist(u, start) for u in units)
    if d_cur > cap + 1e-12 * max(1.0, abs(cap)):
        raise ValueError(
            f"distortion cap {cap:.6e} is below the best achievable "
            f"{d_cur:.6e} (all experts at {opts[-1]} bits); raise "
            f"--max-distortion or add a wider --bits-options entry")
    budget = cap - d_cur

    def snapshot():
        ms = ms_estimates(freqs, sizes, tiers, bws)
        hist = {}
        for i in range(n):
            b = opts[idx[i]]
            hist[b] = hist.get(b, 0) + 1
        counts = {t: tiers.count(t) for t in TIERS}
        return {
            "distortion": float(d_cur),
            "ms_per_token_khot": float(ms["ms_per_token_khot"]),
            "bits_histogram": {str(b): int(hist[b]) for b in sorted(hist)},
            "tier_counts": counts,
            "bytes": {
                "vram": int(sum(sizes[i] for i in range(n) if tiers[i] == "vram")),
                "ram": int(sum(sizes[i] for i in range(n) if tiers[i] == "ram")),
                "ssd": int(sum(sizes[i] for i in range(n) if tiers[i] == "ssd")),
            },
        }

    frontier = [snapshot()]
    steps = 0
    limit = n * max(1, len(opts) - 1) + 1
    ms_cur = ms_estimates(freqs, sizes, tiers, bws)["ms_per_token_khot"]
    while steps < limit:
        cands = []
        for i, u in enumerate(units):
            j = idx[i]
            if j == 0:
                continue
            b_lo = opts[j - 1]
            ddist = float(u["freq"]) * (dist(u, j - 1) - dist(u, j))
            dsize = sizes[i] - size(u, b_lo)
            if dsize <= 0:
                continue
            dms = float(u["freq"]) * float(dsize) / float(bws[tiers[i]]) * 1e3
            if ddist > 0 and dms <= 0:
                continue
            if ddist > budget + 1e-15:
                continue
            key = -1.0 if ddist <= 0 else (ddist / dms)
            cands.append((key, i, b_lo, max(0.0, ddist)))
        if not cands:
            break
        cands.sort(key=lambda c: (c[0], c[1]))
        # the local key ignores how re-packing the tiers reshuffles other
        # experts, so confirm the actual (re-derived) ms before accepting
        chosen = None
        for _key, i, b_lo, ddist in cands[:_JOINT_LOOKAHEAD]:
            trial = list(sizes)
            trial[i] = size(units[i], b_lo)
            try:
                tiers_try, _used = assign_tiers(freqs, trial, caps, bws)
            except ValueError:
                continue
            ms_try = ms_estimates(freqs, trial, tiers_try,
                                  bws)["ms_per_token_khot"]
            if ms_try <= ms_cur + 1e-15:
                chosen = (i, b_lo, ddist, trial, tiers_try, ms_try)
                break
        if chosen is None:
            break
        i, b_lo, ddist, sizes, tiers, ms_cur = chosen
        idx[i] -= 1
        budget -= ddist
        d_cur += ddist
        frontier.append(snapshot())
        steps += 1

    bits_map = {(u["li"], u["e"]): int(opts[idx[i]]) for i, u in enumerate(units)}
    return {
        "bits_map": bits_map,
        "tiers": tiers,
        "distortion": float(d_cur),
        "cap": cap,
        "frontier": _subsample(frontier, 8),
        "steps": int(steps),
    }


def _subsample(points, n):
    if len(points) <= n:
        return points
    idx = sorted({int(round(i * (len(points) - 1) / (n - 1))) for i in range(n)})
    return [points[i] for i in idx]


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def _cap(text, default, what):
    if text is None:
        return int(default)
    try:
        return int(auto_mod.parse_bytes(text))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{what}: {exc}") from None


def _bw(text, default, what):
    if text is None:
        return float(default)
    try:
        return float(parse_bandwidth(text))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{what}: {exc}") from None


def place_plan(src_dir, *, hidden_dir=None, top_k=None, bits: int = 4,
               plan_in=None, bits_options=(2, 3, 4, 6, 8),
               vram=None, ram=None, ssd=None,
               vram_bw=None, ram_bw=None, pcie_bw=None, ssd_bw=None,
               reserve_vram=None, hardware: str = "manual",
               joint: bool = False, max_distortion=None,
               group_size=None, mode=None,
               allow_synthetic: bool = False, tokens: int = 128,
               seed: int = 0, max_subsets: int = oracle_mod.DEFAULT_MAX_SUBSETS,
               log=None, warn=None) -> dict:
    """Build the placement plan and return a JSON-ready summary."""
    log = log or (lambda *a: print(*a))
    warn = warn or (lambda msg: print(f"[warn] {msg}", file=sys.stderr))
    src = os.path.abspath(str(src_dir))
    # a plan records how it was packed; honour it unless the caller overrides
    meta = _plan_meta(plan_in)
    if group_size is None:
        group_size = int(meta.get("group_size") or 32)
    if mode is None:
        mode = str(meta.get("mode") or "group")
    if plan_in and meta:
        if meta.get("group_size") and int(meta["group_size"]) != int(group_size):
            warn(f"--plan-in was packed with group_size {meta['group_size']}; "
                 f"using {group_size}, so byte counts will differ from the "
                 "artifact")
        if meta.get("mode") and str(meta["mode"]) != str(mode):
            warn(f"--plan-in was packed with mode {meta['mode']}; using {mode}")
    if mode not in ("group", "tensor"):
        raise ValueError(f"--mode must be group|tensor, got {mode!r}")
    opts = tuple(sorted({int(b) for b in bits_options}))
    if not opts or any(not 1 <= b <= 8 for b in opts):
        raise ValueError(f"--bits-options must be 1..8, got {list(bits_options)}")
    bits = int(bits)
    if not 1 <= bits <= 8:
        raise ValueError(f"--bits must be 1..8, got {bits}")
    if hardware not in ("manual", "auto"):
        raise ValueError(f"--hardware must be manual|auto, got {hardware!r}")

    # ---- hardware block ---------------------------------------------------
    detected = None
    notes = []
    if hardware == "auto":
        detected = detect_hardware()
        notes.extend(detected["notes"])
        if vram is None:
            vram = detected["vram_bytes"]
        else:
            vram_given = _cap(vram, 0, "--vram")
            notes.append(f"--vram given explicitly ({_human_bytes(vram_given)}); "
                         f"detected {_human_bytes(detected['vram_bytes'])}")
        if ram is None:
            ram = detected["ram_bytes"]
        else:
            notes.append(f"--ram given explicitly; using it instead of the "
                         f"detected {_human_bytes(detected['ram_bytes'])}")
        log("place: hardware auto -> " + "; ".join(notes))
    else:
        notes.append("manual capacities from --vram/--ram/--ssd "
                     "(no detection; use --hardware auto to probe)")

    vram_total = _cap(vram, DEFAULT_VRAM_BYTES, "--vram")
    ram_bytes = _cap(ram, DEFAULT_RAM_BYTES, "--ram")
    ssd_bytes = _cap(ssd, DEFAULT_SSD_BYTES, "--ssd")
    reserve = _cap(reserve_vram, 0, "--reserve-vram")
    if reserve < 0:
        raise ValueError("--reserve-vram must be >= 0")
    if vram_total < 0:
        raise ValueError("--vram must be >= 0")
    vram_cap = vram_total - reserve
    if vram_cap < 0:
        raise ValueError(
            f"--reserve-vram {reserve:,} B is larger than --vram {vram_total:,} B")
    if ram_bytes < 0 or ssd_bytes < 0:
        raise ValueError("capacities must be non-negative")

    bws = {
        "vram": _bw(vram_bw, DEFAULT_VRAM_BW, "--vram-bw"),
        "ram": min(_bw(ram_bw, DEFAULT_RAM_BW, "--ram-bw"),
                   _bw(pcie_bw, DEFAULT_PCIE_BW, "--pcie-bw")),
        "ssd": _bw(ssd_bw, DEFAULT_SSD_BW, "--ssd-bw"),
    }
    # the RAM pool is reached over the PCIe link; record both numbers
    ram_bw_raw = _bw(ram_bw, DEFAULT_RAM_BW, "--ram-bw")
    pcie_bw_raw = _bw(pcie_bw, DEFAULT_PCIE_BW, "--pcie-bw")
    caps = {"vram": vram_cap, "ram": ram_bytes, "ssd": ssd_bytes}

    # ---- discovery + frequencies -----------------------------------------
    layers = auto_mod.discover_layers(src)
    log(f"place: found {len(layers)} layer(s) with expert tensors: {layers}")
    if hidden_dir and not os.path.isdir(str(hidden_dir)):
        raise FileNotFoundError(f"--hidden-dir not found: {hidden_dir}")
    tensor_table = discover_expert_tensors(src)

    plan_table = pack_mod.load_plan(plan_in) if plan_in else {}

    joint_opts_d = set(int(b) for b in opts)
    if plan_in:
        for per in plan_table.values():
            joint_opts_d.update(int(b) for b in per.values())
    if joint:
        joint_opts_d.add(int(bits))
    need_d = bool(joint)

    preps = prepare_layers(
        src, layers, hidden_dir=hidden_dir, top_k=top_k,
        allow_synthetic=allow_synthetic, tokens=tokens, seed=seed,
        max_subsets=max_subsets, need_distortion=need_d,
        bits_options=sorted(joint_opts_d), group_size=group_size, mode=mode,
        warn=warn)
    synthetic_layers = [p["bundle"].layer for p in preps if p["synthetic"]]
    if synthetic_layers:
        warn(f"layers {synthetic_layers} used synthetic hidden states; "
             "frequencies are a property of the weights, NOT corpus statistics")

    uniform_map = _uniform_bits_map(preps, plan_table, bits)
    missing_plan = [(preps[li]["bundle"].layer, e) for (li, e) in uniform_map
                    if plan_table and
                    e not in plan_table.get(preps[li]["bundle"].layer, {})]
    if missing_plan:
        warn(f"{len(missing_plan)} expert(s) missing from --plan-in; "
             f"falling back to --bits {bits} for them")

    # ---- choose bits, then tiers -----------------------------------------
    frontier = None
    weighted_distortion = None
    cap_used = None
    if joint:
        cap = max_distortion
        if cap is None:
            cap = sum(float(preps[li]["freq"][e])
                      * float(preps[li]["D"][e, preps[li]["D_opts"].index(
                          uniform_map[(li, e)])])
                      for (li, e) in uniform_map)
            log(f"place: joint distortion cap = baseline "
                f"(uniform {'--plan-in' if plan_in else f'--bits {bits}'}) "
                f"{float(cap):.6e}")
        else:
            cap = float(cap)
            log(f"place: joint distortion cap = {cap:.6e} (from --max-distortion)")
        jp = joint_plan(preps, tensor_table, caps, bws, opts, cap,
                        mode=mode, group_size=group_size)
        bits_map = jp["bits_map"]
        frontier = jp["frontier"]
        weighted_distortion = jp["distortion"]
        cap_used = float(jp["cap"])
    else:
        bits_map = uniform_map

    units = _build_units(preps, tensor_table, bits_map, mode, group_size)
    freqs = [u["freq"] for u in units]
    sizes = [u["bytes"] for u in units]
    tiers, used = assign_tiers(freqs, sizes, caps, bws)
    for u, t in zip(units, tiers):
        u["tier"] = t

    ms = ms_estimates(freqs, sizes, tiers, bws)
    total_bytes = int(sum(sizes))

    # ---- per-layer report -------------------------------------------------
    by_key = {(u["li"], u["e"]): u for u in units}
    layer_reports = []
    for li, prep in enumerate(preps):
        bundle = prep["bundle"]
        rows = []
        tensors_out = []
        for e in range(bundle.E):
            u = by_key[(li, e)]
            rows.append({
                "expert": int(e),
                "freq": float(u["freq"]),
                "bits": int(u["bits"]),
                "tier": u["tier"],
                "bytes": int(u["bytes"]),
                "ms_per_token": float(1e3 * u["freq"] * u["bytes"]
                                      / bws[u["tier"]]),
            })
            for t in u["tensors"]:
                if t["param"] == "weight":
                    G = t["numel"] if mode == "tensor" else max(1, int(group_size))
                    groups = (t["numel"] + G - 1) // G
                    packed = (t["numel"] * u["bits"] + 7) // 8
                    aux = 8 * groups
                    nb = packed + aux
                else:
                    packed = None
                    aux = 4 * int(t["numel"])
                    nb = aux
                tensors_out.append({
                    "name": t["name"], "expert": int(e), "kind": t["kind"],
                    "param": t["param"],
                    "quantized": t["param"] == "weight",
                    "bits": int(u["bits"]) if t["param"] == "weight" else None,
                    "tier": u["tier"],
                    "bytes": int(nb),
                    "packed_bytes": None if packed is None else int(packed),
                    "aux_bytes": int(aux),
                })
        layer_reports.append({
            "layer": int(bundle.layer),
            "E": int(bundle.E),
            "k": int(prep["k"]),
            "synthetic": bool(prep["synthetic"]),
            "oracle_rel_error": float(prep["oracle_rel_error"]),
            "experts": rows,
            "tensors": tensors_out,
            "bytes": int(sum(r["bytes"] for r in rows)),
        })

    tier_totals = {}
    for t in TIERS:
        tier_totals[t] = {
            "experts": int(sum(1 for x in tiers if x == t)),
            "bytes": int(sum(s for s, x in zip(sizes, tiers) if x == t)),
            "capacity_bytes": int(caps[t]),
            "share_of_decode_work": float(ms["work_share"][t]),
            "ms_per_token": float(ms["per_tier_ms"][t]),
        }

    res = {
        "format": FORMAT,
        "source": src,
        "hidden_dir": None if not hidden_dir else os.path.abspath(str(hidden_dir)),
        "joint": bool(joint),
        "k_requested": None if top_k is None else int(top_k),
        "bits": int(bits),
        "bits_options": [int(b) for b in opts],
        "plan_in": None if not plan_in else os.path.abspath(str(plan_in)),
        "group_size": int(group_size),
        "mode": mode,
        "hardware": {
            "hardware_mode": hardware,
            "vram_total_bytes": int(vram_total),
            "vram_reserved_bytes": int(reserve),
            "vram_bytes": int(vram_cap),
            "ram_bytes": int(ram_bytes),
            "ssd_bytes": int(ssd_bytes),
            "vram_bw_bytes_per_s": float(bws["vram"]),
            "ram_bw_bytes_per_s": float(ram_bw_raw),
            "pcie_bw_bytes_per_s": float(pcie_bw_raw),
            "ram_effective_bw_bytes_per_s": float(bws["ram"]),
            "ssd_bw_bytes_per_s": float(bws["ssd"]),
            "detected": None if detected is None
            else dict(detected["detected"]),
            "notes": list(notes),
            "assumed": hardware != "auto",
        },
        "distortion_cap": cap_used,
        "weighted_distortion": None if weighted_distortion is None
        else float(weighted_distortion),
        "n_layers": len(layers),
        "layers": layer_reports,
        "totals": {
            "n_experts": int(len(units)),
            "file_bytes": int(total_bytes),
            "bytes_per_token_khot": float(ms["bytes_per_token_khot"]),
            "ms_per_token_khot": float(ms["ms_per_token_khot"]),
            "ms_per_token_all_experts": float(ms["ms_per_token_all_experts"]),
            "k_total": float(ms["k"]),
            "tiers": tier_totals,
            "capacity": {t: int(caps[t]) for t in TIERS},
            "used": {t: int(used[t]) for t in TIERS},
        },
        "frontier": frontier,
        "caveat": CAVEAT,
    }
    return res


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #

def format_place_table(res: dict, show_layers=None) -> str:
    hw = res["hardware"]
    lines = [
        f"Placement plan ({res['format']}): {res['n_layers']} layer(s), "
        f"{res['totals']['n_experts']} experts, group={res['group_size']}, "
        f"mode={res['mode']}"
    ]
    lines.append(
        f"  hardware [{hw['hardware_mode']}]: "
        f"VRAM {_human_bytes(hw['vram_bytes'])} @ {_human_bw(hw['vram_bw_bytes_per_s'])}"
        + (f" (reserved {_human_bytes(hw['vram_reserved_bytes'])})"
           if hw["vram_reserved_bytes"] else "")
        + f" | RAM {_human_bytes(hw['ram_bytes'])} @ "
          f"{_human_bw(hw['ram_effective_bw_bytes_per_s'])} via PCIe "
          f"(ram {_human_bw(hw['ram_bw_bytes_per_s'])}, pcie "
          f"{_human_bw(hw['pcie_bw_bytes_per_s'])})"
        + f" | SSD {_human_bytes(hw['ssd_bytes'])} @ "
          f"{_human_bw(hw['ssd_bw_bytes_per_s'])}"
    )
    for note in hw["notes"]:
        lines.append(f"  [hardware] {note}")

    layers = res["layers"]
    if show_layers is not None:
        keep = {int(x) for x in show_layers}
        layers = [lr for lr in layers if lr["layer"] in keep]
        if len(layers) != res["n_layers"]:
            lines.append(f"  table filtered to layers {sorted(keep)}; the JSON "
                         "still contains every layer")

    for lr in layers:
        lines.append(f"  layer {lr['layer']}  E={lr['E']} k={lr['k']}"
                     + ("  [synthetic]" if lr["synthetic"] else ""))
        lines.append(f"    {'expert':<8}{'freq':>8}{'bits':>6}{'tier':>7}"
                     f"{'bytes':>13}{'ms/tok':>12}")
        for r in lr["experts"]:
            lines.append(
                f"    {r['expert']:<8}{r['freq']:>8.4f}{r['bits']:>6}"
                f"{r['tier']:>7}{r['bytes']:>13,}{r['ms_per_token']:>12.6f}")
        lines.append(f"    {'layer':<8}{'':>8}{'':>6}{'':>7}"
                     f"{lr['bytes']:>13,}")

    lines.append("  tier summary:")
    lines.append(f"    {'tier':<6}{'experts':>9}{'bytes':>11}{'cap':>11}"
                 f"{'work':>8}{'ms/tok':>12}")
    for t in TIERS:
        tt = res["totals"]["tiers"][t]
        lines.append(
            f"    {t:<6}{tt['experts']:>9}{_human_bytes(tt['bytes']):>11}"
            f"{_human_bytes(tt['capacity_bytes']):>11}"
            f"{100.0 * tt['share_of_decode_work']:>7.1f}%{tt['ms_per_token']:>12.6f}")

    tot = res["totals"]
    lines.append(
        f"  file bytes {tot['file_bytes']:,}  |  "
        f"vram {tot['used']['vram']:,}/{tot['capacity']['vram']:,}  "
        f"ram {tot['used']['ram']:,}/{tot['capacity']['ram']:,}  "
        f"ssd {tot['used']['ssd']:,}/{tot['capacity']['ssd']:,}")
    lines.append(
        f"  decode estimate: k-hot {tot['ms_per_token_khot']:.4f} ms/token "
        f"({tot['bytes_per_token_khot']:,.0f} B/token, "
        f"sum_k={tot['k_total']:.2f} over layers)  |  "
        f"all-experts-hit {tot['ms_per_token_all_experts']:.4f} ms/token "
        f"(every expert read once; upper bound)")
    if res["joint"]:
        cap = res["distortion_cap"]
        lines.append(
            f"  joint: weighted distortion {res['weighted_distortion']:.6e} "
            f"<= cap {cap:.6e}"
            + ("  (cap from --plan-in/uniform baseline)"
               if cap is not None else ""))
        fr = res["frontier"] or []
        if fr:
            lines.append("  Pareto frontier (distortion vs ms/token):")
            lines.append(f"    {'distortion':>14}{'ms/tok':>10}  "
                         f"{'bits mix':<24}{'tiers (v/r/s)':<16}bytes (v/r/s)")
            for p in fr:
                mix = " ".join(f"{b}:{n}" for b, n in p["bits_histogram"].items())
                tc = p["tier_counts"]
                bb = p["bytes"]
                lines.append(
                    f"    {p['distortion']:>14.6e}{p['ms_per_token_khot']:>10.4f}  "
                    f"{mix:<24}{tc['vram']}/{tc['ram']}/{tc['ssd']:<11}"
                    f"{_human_bytes(bb['vram'])}/{_human_bytes(bb['ram'])}/"
                    f"{_human_bytes(bb['ssd'])}")
        lines.append(
            "  joint method: start at the highest bits, spend the distortion "
            "budget on the best ms-per-distortion downgrade, re-packing tiers "
            "each step")
    lines.append(
        "  method: greedy fractional knapsack ordered by freq/bytes (VRAM, then "
        "RAM, then SSD) - not an exact optimum")
    lines.append(f"  caveat: {res['caveat']}")
    return "\n".join(lines)

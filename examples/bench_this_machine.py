"""Measure this machine's tiers and run the place planner on real numbers.

Measures RAM copy bandwidth and M.2 sequential write/read, then feeds the
planner's own sizing/assignment functions for 27B-class geometries.
VRAM bandwidth is the card's datasheet value (no CUDA here to measure it);
PCIe is the effective PCIe 4.0 x8 figure for a 4060 Ti.

Run:  python examples/bench_this_machine.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import place  # noqa: E402

GB = 1_000_000_000


def ram_copy_bw(nbytes: int = 2 * GB, runs: int = 3) -> float:
    n = nbytes // 4
    a = np.ones(n, dtype=np.float32)
    b = np.empty_like(a)
    best = 0.0
    for _ in range(runs):
        t0 = time.perf_counter()
        np.copyto(b, a)
        t1 = time.perf_counter()
        # copy moves nbytes in and nbytes out
        best = max(best, (2 * nbytes) / (t1 - t0))
    return best


def ssd_seq(chunk_mb: int = 64, total_mb: int = 3072) -> tuple:
    chunk = np.random.default_rng(0).integers(0, 255, chunk_mb * 1024 * 1024, dtype=np.uint8).tobytes()
    fd, path = tempfile.mkstemp(prefix="fmoe_bench_", suffix=".bin")
    os.close(fd)
    loops = total_mb // chunk_mb
    try:
        t0 = time.perf_counter()
        with open(path, "wb", buffering=0) as f:
            for _ in range(loops):
                f.write(chunk)
            os.fsync(f.fileno())
        t1 = time.perf_counter()
        wbw = (loops * chunk_mb * 1024 * 1024) / (t1 - t0)

        t2 = time.perf_counter()
        with open(path, "rb", buffering=0) as f:
            while f.read(chunk_mb * 1024 * 1024):
                pass
        t3 = time.perf_counter()
        rbw = (loops * chunk_mb * 1024 * 1024) / (t3 - t2)
        return wbw, rbw, loops * chunk_mb * 1024 * 1024
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def zipf_freqs(E: int, layers: int, k: int, s: float = 1.05) -> list:
    w = np.array([1.0 / (e + 1) ** s for e in range(E)], dtype=np.float64)
    w *= k / w.sum()
    return [float(w[e]) for _ in range(layers) for e in range(E)]


def scenario(name, H, I, layers, E, k, bits, caps, bws, dense_gb):
    per = I // E
    tensors = [{"numel": per * H, "param": "weight"},
               {"numel": per * H, "param": "weight"},
               {"numel": H * per, "param": "weight"}]
    eb = place.expert_bytes(tensors, bits, "group", 32)
    n = layers * E
    freqs = zipf_freqs(E, layers, k)
    sizes = [eb] * n
    c = dict(caps)
    c["vram"] = int(caps["vram"] - dense_gb * GB)
    tiers, used = place.assign_tiers(freqs, sizes, c, bws)
    ms = place.ms_estimates(freqs, sizes, tiers, bws, k=k)
    counts = {t: sum(1 for x in tiers if x == t) for t in place.TIERS}
    return {
        "name": name, "E": E, "k": k, "bits": bits, "n": n,
        "total_gb": n * eb / GB, "per": eb,
        "counts": counts, "used": used,
        "ms_khot": ms.get("ms_per_token_khot"),
        "ms_all": ms.get("ms_per_token_all_experts"),
        "work": ms.get("work_share"),
        "vram_cap_gb": c["vram"] / GB, "dense_gb": dense_gb,
    }


def main() -> int:
    print("measuring RAM copy ...")
    ram_bw = ram_copy_bw()
    print("measuring SSD ...")
    wbw, rbw, nbytes = ssd_seq()

    print()
    print("HW")
    print(f"  RAM       127.9 GB  (4x32 DDR4-3200)   measured copy {ram_bw / GB:6.1f} GB/s")
    print(f"  SSD       MSI M450 1TB NVMe (PCIe4 x4) write {wbw / GB:5.2f} GB/s  "
          f"read {rbw / GB:5.2f} GB/s  ({nbytes / GB:.1f} GB)")
    print("  VRAM      RTX 4060 Ti 8 GB   datasheet 288 GB/s (not measurable without CUDA)")
    print("  PCIe      PCIe 4.0 x8        assumed effective 12.5 GB/s")

    bws = {"vram": 288 * GB, "ram": ram_bw, "ssd": rbw}
    caps_full = {"vram": 7_600_000_000, "ram": 120_000_000_000, "ssd": 900_000_000_000}
    caps_lean = {"vram": 7_600_000_000, "ram": 60_000_000_000, "ssd": 900_000_000_000}

    # 27B geometry from examples/27b/config.json; attention+embeddings ~6.65B params
    H, I, L = 5120, 13824, 64
    print()
    print("27B  H=5120 I=13824 L=64   dense remainder $dense@4bit$ resident in VRAM")
    print(f"  {'case':<22}{'E':>3}{'k':>3}{'bits':>5}{'expert GB':>11}"
          f"{'vram':>7}{'ram':>7}{'ssd':>6}{'ms/tok':>9}{'tok/s':>8}")
    dense_variants = [("dense in VRAM (4b)", 3.32), ("dense in RAM", 0.0)]
    for label, dense_gb in dense_variants:
        for E in (8, 16, 32):
            for bits in (2, 3, 4):
                r = scenario(label, H, I, L, E, 2, bits, caps_full, bws, dense_gb)
                tps = 1000.0 / r["ms_khot"] if r["ms_khot"] else float("nan")
                print(f"  {label:<22}{E:>3}{2:>3}{bits:>5}{r['total_gb']:>11.2f}"
                      f"{r['counts']['vram']:>7}{r['counts']['ram']:>7}{r['counts']['ssd']:>6}"
                      f"{r['ms_khot']:>9.2f}{tps:>8.1f}")

    print()
    print("same, RAM capped at 60 GB (leave room for the OS)")
    print(f"  {'case':<22}{'E':>3}{'k':>3}{'bits':>5}{'expert GB':>11}"
          f"{'vram':>7}{'ram':>7}{'ssd':>6}{'ms/tok':>9}{'tok/s':>8}")
    for E in (16, 32):
        for bits in (2, 4):
            r = scenario("cap60", H, I, L, E, 2, bits, caps_lean, bws, 3.32)
            tps = 1000.0 / r["ms_khot"] if r["ms_khot"] else float("nan")
            print(f"  {'dense in VRAM (4b)':<22}{E:>3}{2:>3}{bits:>5}{r['total_gb']:>11.2f}"
                  f"{r['counts']['vram']:>7}{r['counts']['ram']:>7}{r['counts']['ssd']:>6}"
                  f"{r['ms_khot']:>9.2f}{tps:>8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

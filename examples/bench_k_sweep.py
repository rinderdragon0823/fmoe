"""k sweep for the 27B geometry on this machine's measured bandwidths."""
from __future__ import annotations

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import bench_this_machine as b  # noqa: E402

GB = b.GB
BWS = {"vram": 288 * GB, "ram": 34.2 * GB, "ssd": 3.02 * GB}
CAPS = {"vram": 7_600_000_000, "ram": 120_000_000_000, "ssd": 900_000_000_000}
H, I, L = 5120, 13824, 64


def run(E: int, dense_gb: float) -> None:
    label = "dense in VRAM" if dense_gb else "dense in RAM"
    print(f"\nE={E} {label}  (27B, H=5120, I=13824, L=64)")
    print(f"  {'k':>2}{'bits':>5}{'vram':>7}{'ram':>6}{'ssd':>5}"
          f"{'MB/tok':>9}{'ms/tok':>8}{'mem-tok/s':>11}{'total GB':>10}")
    for k in (1, 2, 3, 4):
        for bits in (2, 3, 4):
            r = b.scenario("x", H, I, L, E, k, bits, CAPS, BWS, dense_gb)
            mb = r["per"] * k * L / 1e6
            print(f"  {k:>2}{bits:>5}{r['counts']['vram']:>7}{r['counts']['ram']:>6}"
                  f"{r['counts']['ssd']:>5}{mb:>9.1f}{r['ms_khot']:>8.2f}"
                  f"{1000 / r['ms_khot']:>11.1f}{r['total_gb']:>10.2f}")


if __name__ == "__main__":
    run(32, 3.32)
    run(32, 0.0)

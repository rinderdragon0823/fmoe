"""27B-like *geometry* example for the place planner.

No 27B checkpoint exists here, so this builds the expert byte table from the
published geometry in `examples/27b/config.json` (H=5120, I=13824, 64 layers,
untied vocab) and feeds it through the planner's own sizing and assignment
functions.  Numbers are illustrative, not a measurement.
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dense2moe import place  # noqa: E402

H, I, LAYERS, E, K = 5120, 13824, 64, 8, 2
PER = I // E                                     # 1728 intermediate units/expert
BITS = 4
# one expert: gate [PER,H], up [PER,H], down [H,PER]
tensors = [
    {"numel": PER * H, "param": "weight"},
    {"numel": PER * H, "param": "weight"},
    {"numel": H * PER, "param": "weight"},
]
eb = place.expert_bytes(tensors, BITS, "group", 32)
print(f"per-expert params {3 * PER * H:,}  ->  {eb:,} B at {BITS} bits")
print(f"experts total      {eb * LAYERS * E:,} B  ({eb * LAYERS * E / 1e9:.2f} GB)")

# illustrative top-2 frequencies for E=8 (sum = 2, one hot pair per token)
FR = [0.60, 0.45, 0.30, 0.25, 0.18, 0.12, 0.06, 0.04]
freqs = [FR[e] for _l in range(LAYERS) for e in range(E)]
sizes = [eb] * (LAYERS * E)

DENSE_REST_4BIT = 6_648_632_320 * 4 / 8 / 1e9    # attention+embeddings at 4 bit
BWS = {"vram": 500e9, "ram": 25e9, "ssd": 3.5e9}  # 25 GB/s = PCIe 4.0 x16 effective
CAPS = {
    "vram": 8_000_000_000 - int(DENSE_REST_4BIT * 1e9),   # 8 GB card, dense rest resident
    "ram": 60_000_000_000,                                 # leave 4 GB for the OS
    "ssd": 1_200_000_000_000,
}
print(f"dense remainder at 4 bit ~{DENSE_REST_4BIT:.2f} GB -> "
      f"VRAM for experts {CAPS['vram'] / 1e9:.2f} GB")

tiers, used = place.assign_tiers(freqs, sizes, CAPS, BWS)
ms = place.ms_estimates(freqs, sizes, tiers, BWS)
print(f"used  vram {used['vram'] / 1e9:.2f} GB  ram {used['ram'] / 1e9:.2f} GB  "
      f"ssd {used['ssd'] / 1e9:.2f} GB")
for t in place.TIERS:
    n = sum(1 for x in tiers if x == t)
    print(f"  {t:<4} experts {n:>4}/{LAYERS * E}  bytes {used[t] / 1e9:>6.2f} GB  "
          f"work {100 * ms['work_share'][t]:>5.1f}%  "
          f"ms/tok {ms['per_tier_ms'][t]:>7.3f}")
print(f"k-hot {ms['ms_per_token_khot']:.3f} ms/token "
      f"({ms['bytes_per_token_khot'] / 1e6:.1f} MB/token)")
print(f"all-experts {ms['ms_per_token_all_experts']:.3f} ms/token")

print("\nlayer 0 (the other layers follow the same pattern):")
print(f"  {'expert':<7}{'freq':>7}{'bits':>6}{'tier':>7}{'bytes':>13}{'ms/tok':>9}")
for e in range(E):
    i = e
    print(f"  {e:<7}{freqs[i]:>7.2f}{BITS:>6}{tiers[i]:>7}{sizes[i]:>13,}"
          f"{1e3 * freqs[i] * sizes[i] / BWS[tiers[i]]:>9.3f}")

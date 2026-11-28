"""Sensitivity x frequency bit allocation (water-filling).

Two different byte counts matter, and they are *not* the same objective:

  * **file bytes**  - sum of all packed expert tensors (what the checkpoint costs
    on disk / in RAM).
  * **active bytes per token** - sum_e freq_e * bytes_e, where `freq_e` is the
    probability that expert e appears in the top-k of a token (so sum_e freq_e =
    k). This is the bandwidth actually touched on the active path.

`k` does not change file bytes at all; it only changes active bytes. Allocation
therefore minimises `sum_e freq_e * D_e(b_e)` under a byte budget, and the table
prints both totals.

D_e(b) is measured on the expert *output* (via `refmlp`) over cached hidden
states, not on the weight MSE. Greedy step selection = classic water-filling:
start at the cheapest bit width and repeatedly buy the upgrade with the largest
distortion reduction per added byte.

`--allow-drop` removes the lowest-frequency experts only when even the minimum
bit width does not fit the budget; dropping changes E and therefore k/E, and this
is reported explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import quant, refmlp

OPTION_BITS = tuple(sorted(quant.BITS))          # (2, 3, 4, 6, 8)


@dataclass
class ExpertRow:
    expert: int
    freq: float
    bits: int
    dist: float
    bytes: int
    params: int
    dropped: bool = False

    @property
    def contribution(self) -> float:
        return 0.0 if self.dropped else self.freq * self.dist


@dataclass
class Allocation:
    layer: int
    E: int
    k: int
    E_eff: int
    k_eff: int
    rows: list
    budget_bytes: int
    total_bytes: int
    active_bytes: float
    active_params: float
    group_size: int
    notes: list = field(default_factory=list)

    @property
    def dropped(self) -> list:
        return [r.expert for r in self.rows if r.dropped]

    def total_distortion(self) -> float:
        return float(sum(r.contribution for r in self.rows if not r.dropped))

    def as_dict(self) -> dict:
        return {
            "layer": self.layer, "E": self.E, "k": self.k,
            "E_eff": self.E_eff, "k_eff": self.k_eff,
            "group_size": self.group_size,
            "budget_bytes": int(self.budget_bytes),
            "total_bytes": int(self.total_bytes),
            "active_bytes_per_token": float(self.active_bytes),
            "active_params": float(self.active_params),
            "total_distortion": self.total_distortion(),
            "dropped_experts": self.dropped,
            "rows": [
                {"expert": r.expert, "freq": r.freq, "bits": r.bits,
                 "dist": r.dist, "contribution": r.contribution,
                 "bytes": r.bytes, "params": r.params, "dropped": r.dropped}
                for r in self.rows
            ],
            "notes": self.notes,
        }


def distortion_table(bundle, h, bits_options=OPTION_BITS, group_size: int = 32,
                     mode: str = "group"):
    """Return (D [E,B], sizes [E,B]) where D is expert-output relative L2 error."""
    opts = tuple(sorted(set(int(b) for b in bits_options)))
    E = bundle.E
    D = np.zeros((E, len(opts)), dtype=np.float64)
    S = np.zeros((E, len(opts)), dtype=np.int64)
    h = np.asarray(h, dtype=np.float64)
    for e, w in enumerate(bundle.experts):
        y = refmlp.mlp_forward(w, h, act=bundle.act, gate=bundle.gate)
        extra = int(sum(int(np.asarray(a).size) * 4 for name, a in w.items()
                        if not name.endswith(".weight")))
        for j, b in enumerate(opts):
            qmap = quant.quantize_expert(w, b, mode, group_size)
            wq = quant.dequantize_expert(w, qmap)
            yq = refmlp.mlp_forward(wq, h, act=bundle.act, gate=bundle.gate)
            D[e, j] = refmlp.rel_l2(yq, y)
            S[e, j] = quant.expert_nbytes(qmap) + extra
    return D, S, opts


def allocate_bits(bundle, D, S, freq, budget_bytes: int, opts=OPTION_BITS,
                  allow_drop: bool = False, group_size: int = 32,
                  k: int | None = None) -> Allocation:
    """Greedy water-filling over {8,6,4,3,2} bits per expert."""
    E = bundle.E
    k = int(bundle.k if k is None else k)
    opts = tuple(sorted(set(int(b) for b in opts)))
    n_opt = len(opts)
    freq = np.asarray(freq, dtype=np.float64).copy()
    if freq.size != E:
        raise ValueError(f"frequency vector has {freq.size} entries, expected {E}")
    budget = int(budget_bytes)
    if budget <= 0:
        raise ValueError("--budget-bytes must be positive")

    alive = list(range(E))
    dropped = []
    idx = {e: 0 for e in alive}          # start at the lowest bit width
    total = int(sum(int(S[e, 0]) for e in alive))
    notes = []

    if total > budget:
        if not allow_drop:
            raise ValueError(
                f"minimum allocation is {total:,} B ({opts[0]}-bit every expert) but the "
                f"budget is {budget:,} B; raise --budget-bytes or pass --allow-drop"
            )
        # drop the least frequently selected experts, cheapest saving per loss first
        order = sorted(alive, key=lambda e: (float(freq[e]), int(S[e, 0])))
        for e in order:
            if total <= budget:
                break
            if len(alive) <= 1:
                break
            alive.remove(e)
            dropped.append(e)
            idx.pop(e)
            total -= int(S[e, 0])
        notes.append(
            f"dropped {len(dropped)} expert(s) to fit the budget: {dropped}; "
            f"E {E}->{len(alive)}, k {k}->{min(k, len(alive))}; router must be refit"
        )
        if total > budget:
            raise ValueError(
                f"even one expert at {opts[0]} bits ({total:,} B for the survivors) "
                f"exceeds --budget-bytes {budget:,}"
            )

    # greedy upgrades
    while True:
        best = None
        for e in alive:
            j = idx[e]
            if j + 1 >= n_opt:
                continue
            db = int(S[e, j + 1]) - int(S[e, j])
            if db <= 0:
                continue
            if total + db > budget:
                continue
            gain = float(freq[e]) * (float(D[e, j]) - float(D[e, j + 1]))
            if gain <= 0:
                continue
            ratio = gain / db
            if best is None or ratio > best[0]:
                best = (ratio, e, db)
        if best is None:
            break
        _, e, db = best
        idx[e] += 1
        total += db

    # frequencies after a drop must still sum to k_eff (each token selects k_eff)
    k_eff = min(k, len(alive))
    s_alive = float(sum(freq[e] for e in alive))
    renorm = (k_eff / s_alive) if s_alive > 0 else (k_eff / max(1, len(alive)))
    rows = []
    for e in range(E):
        if e in dropped:
            rows.append(ExpertRow(e, 0.0, 0, 1.0, 0, bundle.expert_params(e), True))
        else:
            j = idx[e]
            rows.append(ExpertRow(
                expert=e, freq=float(freq[e]) * renorm, bits=int(opts[j]),
                dist=float(D[e, j]), bytes=int(S[e, j]),
                params=bundle.expert_params(e),
            ))

    active_bytes = float(sum(r.freq * r.bytes for r in rows if not r.dropped))
    active_params = float(sum(r.freq * r.params for r in rows if not r.dropped))
    return Allocation(
        layer=bundle.layer, E=E, k=k, E_eff=len(alive), k_eff=k_eff, rows=rows,
        budget_bytes=budget, total_bytes=int(total), active_bytes=active_bytes,
        active_params=active_params, group_size=int(group_size), notes=notes,
    )


def format_table(alloc: Allocation) -> str:
    lines = [
        f"Bit allocation (layer {alloc.layer}): E={alloc.E} k={alloc.k} "
        f"group={alloc.group_size} budget={alloc.budget_bytes:,} B"
    ]
    lines.append(f"  {'expert':<7}{'freq':>7}{'bits':>6}{'out_dist':>12}"
                 f"{'contribution':>15}{'bytes':>12}")
    for r in alloc.rows:
        if r.dropped:
            lines.append(f"  {r.expert:<7}{'-':>7}{'drop':>6}{'-':>12}"
                         f"{'-':>15}{0:>12,}")
            continue
        lines.append(
            f"  {r.expert:<7}{r.freq:>7.3f}{r.bits:>6}{r.dist:>12.3e}"
            f"{r.contribution:>15.3e}{r.bytes:>12,}"
        )
    used = 100.0 * alloc.total_bytes / max(1, alloc.budget_bytes)
    lines.append(
        f"  {'total':<7}{alloc.k_eff:>7.2f}{'':>6}{alloc.total_distortion():>12.3e}"
        f"{'':>15}{alloc.total_bytes:>12,}   "
        f"({used:.1f}% of {alloc.budget_bytes:,} B budget)"
    )
    lines.append(
        f"  file bytes {alloc.total_bytes:,}  |  "
        f"active bytes/token {alloc.active_bytes:,.0f}  |  "
        f"active params {alloc.active_params:,.0f}"
    )
    if alloc.E_eff != alloc.E:
        lines.append(f"  effective geometry: E={alloc.E_eff} k={alloc.k_eff}")
    for note in alloc.notes:
        lines.append(f"  [note] {note}")
    return "\n".join(lines)

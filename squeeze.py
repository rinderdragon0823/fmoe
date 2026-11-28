"""Continuous squeeze dial: sweep k = E ... 1 and show the real trade-off.

For every k we report, on the same cached hidden states:

  * oracle relative output error  - exhaustive best C(E,k) subset per token
  * router relative output error  - the fitted (or supplied) [E,H] router's top-k
  * active bytes per token        - sum_e freq_e * bytes_e at the current bit
    allocation; freq_e is the top-k selection probability (sums to k)
  * estimated active parameters   - sum_e freq_e * params_e

`k` never changes the checkpoint's file size; it only changes what is read per
token. That is why the dial is parameterised by active bytes / active params, not
by file bytes.

`--budget-bytes` (active bytes per token) or `--target-active` (active params)
picks the largest feasible k, i.e. the most accurate point that still fits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import oracle as oracle_mod
from . import quant, router_fit


@dataclass
class SqueezePoint:
    k: int
    oracle_rel_error: float
    oracle_reconstruction: float
    oracle_counts: list
    router_rel_error: float | None
    router_topk_match: float | None
    router_counts: list | None
    active_bytes_oracle: float
    active_bytes_router: float | None
    active_params: float

    def as_dict(self) -> dict:
        d = {
            "k": self.k,
            "oracle_rel_error": self.oracle_rel_error,
            "oracle_reconstruction": self.oracle_reconstruction,
            "oracle_counts": [int(c) for c in self.oracle_counts],
            "active_bytes_oracle": self.active_bytes_oracle,
            "active_params": self.active_params,
        }
        if self.router_rel_error is not None:
            d["router_rel_error"] = self.router_rel_error
            d["router_topk_match"] = self.router_topk_match
            d["router_counts"] = [int(c) for c in self.router_counts]
            d["active_bytes_router"] = self.active_bytes_router
        return d


def expert_byte_map(bundle, bits=4, group_size: int = 32, mode: str = "group"):
    """Per-expert packed byte counts (weights + scale/zero + f32 biases)."""
    if np.isscalar(bits):
        bits_map = [int(bits)] * bundle.E
    else:
        bits_map = [int(b) for b in bits]
        if len(bits_map) != bundle.E:
            raise ValueError(f"bits map has {len(bits_map)} entries, expected {bundle.E}")
    out = []
    for e, w in enumerate(bundle.experts):
        qmap = quant.quantize_expert(w, bits_map[e], mode, group_size)
        extra = int(sum(int(np.asarray(a).size) * 4 for name, a in w.items()
                        if not name.endswith(".weight")))
        out.append(quant.expert_nbytes(qmap) + extra)
    return out


def _rel(Y, y_dense, subsets, bias) -> float:
    resid, _ = oracle_mod.subset_error(Y, y_dense, subsets, bias)
    norm = float(np.linalg.norm(y_dense))
    return float(np.sqrt(np.sum(resid ** 2)) / norm) if norm else 0.0


def squeeze_curve(bundle, h, ks=None, *, bits=4, group_size: int = 32,
                  mode: str = "group", router=None, fit_k: int | None = None,
                  ridge: float = 1.0) -> list:
    h = np.asarray(h, dtype=np.float64)
    E = bundle.E
    ks = list(range(E, 0, -1)) if ks is None else [int(k) for k in ks]
    for k in ks:
        if not 1 <= k <= E:
            raise ValueError(f"k must satisfy 1 <= k <= E (E={E}, got k={k})")

    Y = oracle_mod.expert_outputs(bundle, h)
    y_dense = oracle_mod.dense_output(bundle, h)
    bias = bundle.dense.get("down_proj.bias")
    bytes_e = np.asarray(expert_byte_map(bundle, bits, group_size, mode), dtype=np.float64)
    params_e = np.asarray([bundle.expert_params(e) for e in range(E)], dtype=np.float64)

    if router is None:
        fit_k = int(E // 2 if fit_k is None else fit_k)
        fit_k = max(1, min(E, fit_k))
        ref = oracle_mod.oracle_assign(bundle, h, fit_k, Y=Y, y_dense=y_dense)
        targets = router_fit.targets_from_subsets(ref.best_subsets, E)
        router = router_fit.fit_router(h, targets, fit_k, ridge=ridge)

    points = []
    for k in ks:
        orc = oracle_mod.oracle_assign(bundle, h, k, Y=Y, y_dense=y_dense)
        freq_o = orc.selection_counts.astype(np.float64) / max(1, orc.n_tokens)
        pred = router.select(h, k)
        resid_r, _ = oracle_mod.subset_error(Y, y_dense, pred, bias)
        norm = float(np.linalg.norm(y_dense))
        err_r = float(np.sqrt(np.sum(resid_r ** 2)) / norm) if norm else 0.0
        freq_r = np.bincount(pred.ravel(), minlength=E).astype(np.float64) / pred.shape[0]
        match = float(np.mean([
            len(set(pred[i].tolist()) & set(orc.best_subsets[i].tolist())) / k
            for i in range(pred.shape[0])
        ]))
        points.append(SqueezePoint(
            k=k,
            oracle_rel_error=float(orc.rel_error),
            oracle_reconstruction=float(orc.reconstruction),
            oracle_counts=[int(c) for c in orc.selection_counts],
            router_rel_error=err_r,
            router_topk_match=match,
            router_counts=[int(c) for c in np.bincount(pred.ravel(), minlength=E)],
            active_bytes_oracle=float(np.dot(freq_o, bytes_e)),
            active_bytes_router=float(np.dot(freq_r, bytes_e)),
            active_params=float(np.dot(freq_o, params_e)),
        ))
    return points


def auto_pick(points, budget_bytes: float | None = None,
              target_active: float | None = None) -> SqueezePoint | None:
    feasible = []
    for p in points:
        if budget_bytes is not None and p.active_bytes_oracle > float(budget_bytes):
            continue
        if target_active is not None and p.active_params > float(target_active):
            continue
        feasible.append(p)
    if not feasible:
        return None
    # more experts = lower error, so the largest feasible k is the best point
    return max(feasible, key=lambda p: p.k)


def format_table(points, bits=4, file_bytes: int | None = None,
                 picked: SqueezePoint | None = None,
                 budget_bytes=None, target_active=None) -> str:
    has_router = any(p.router_rel_error is not None for p in points)
    head = f"Squeeze curve (experts at {bits}-bit"
    if isinstance(bits, (list, tuple)):
        head = "Squeeze curve (per-expert bits"
    lines = [head + (f", file bytes {file_bytes:,})" if file_bytes is not None else ")")]
    cols = f"  {'k':>2}{'oracle_err':>13}{'recon':>9}"
    if has_router:
        cols += f"{'router_err':>13}{'match':>8}"
    cols += f"{'act_B/tok':>12}{'act_params':>13}"
    lines.append(cols)
    for p in points:
        row = f"  {p.k:>2}{p.oracle_rel_error:>13.3e}{p.oracle_reconstruction:>9.5f}"
        if has_router:
            row += f"{p.router_rel_error:>13.3e}{p.router_topk_match:>8.3f}"
            row += f"{p.active_bytes_oracle:>12,.0f}{p.active_params:>13,.0f}"
        else:
            row += f"{p.active_bytes_oracle:>12,.0f}{p.active_params:>13,.0f}"
        lines.append(row)
    if picked is not None:
        lines.append(
            f"  picked k={picked.k}: oracle err {picked.oracle_rel_error:.3e}, "
            f"active {picked.active_bytes_oracle:,.0f} B/token, "
            f"{picked.active_params:,.0f} params"
        )
    elif budget_bytes is not None or target_active is not None:
        lines.append("  no k satisfies the requested budget")
    return "\n".join(lines)


def write_curve(path, bundle, points, *, bits, group_size, mode, picked=None,
                budget_bytes=None, target_active=None, file_bytes=None) -> str:
    payload = {
        "format": "fmoe-squeeze-v1",
        "source": bundle.src_dir,
        "layer": bundle.layer,
        "E": bundle.E,
        "hidden_act": bundle.act,
        "bits": bits if isinstance(bits, (list, tuple)) else int(bits),
        "group_size": int(group_size),
        "mode": mode,
        "file_bytes": None if file_bytes is None else int(file_bytes),
        "budget_bytes": None if budget_bytes is None else int(budget_bytes),
        "target_active": None if target_active is None else int(target_active),
        "picked": None if picked is None else picked.as_dict(),
        "points": [p.as_dict() for p in points],
    }
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return str(path)

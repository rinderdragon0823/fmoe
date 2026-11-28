"""Whole-model automatic pipeline: discover -> per-layer oracle -> global bits.

Strata allocates bits per expert, layer by layer, by hand.  This module does the
same job for the *entire* checkpoint in one pass:

  1. discover every layer that owns expert tensors (headers only),
  2. load per-layer cached hidden states (`<hidden_dir>/layerN.npy|.npz`),
  3. per layer: oracle assignment (frequency) + `allocate.distortion_table`,
  4. one **global** water-filling across all layers under a single byte budget,
  5. optional `--auto-k`: pick k per layer on the error/active-byte knee,
  6. emit one plan JSON that `pack --plan` consumes unchanged,
  7. optionally pack + dequant-check and report PASS/FAIL.

Everything is numpy only and deterministic.  The heavy lifting stays in
`oracle.py` / `allocate.py`; this file only orchestrates them.

Two byte counts are reported separately and are never mixed:

  * **file bytes**  = sum over all experts of packed bytes (checkpoint size),
  * **active bytes/token** = sum over layers of sum_e freq_e * bytes_e, where
    `freq_e` is the oracle top-k selection probability (sum_e freq_e = k).

Global allocation is greedy, not exact: it starts every expert at the lowest
allowed bit width and repeatedly buys the upgrade with the best
`freq_e * (D_e(b_old) - D_e(b_new))` per added byte.  Because the upgrade order
does not depend on the budget, a larger budget always yields the same prefix
extended, so weighted distortion is monotone non-increasing in the budget.
"""

from __future__ import annotations

import heapq
import json
import os
import re
import sys

import numpy as np

from . import allocate as allocate_mod
from . import estimate
from . import layers as layers_mod
from . import oracle as oracle_mod
from . import pack as pack_mod
from . import surgery

FORMAT = "fmoe-auto-v1"
PLAN_FORMAT = "fmoe-auto-plan-v1"
DEFAULT_BITS = (2, 3, 4, 6, 8)

# --------------------------------------------------------------------------- #
# budget strings ("12GB", "12GiB", "32K", "1.5e9")
# --------------------------------------------------------------------------- #

def parse_bytes(text) -> int:
    """Byte count: decimal KB/MB/GB/TB, binary KiB/MiB/GiB/TiB, or estimate.parse_size.

    `estimate.parse_size` understands `3B` (billion) and `512M`, but not the
    `12GB` spelling, so the two-letter SI/IEC forms are normalised here first.
    """
    if isinstance(text, (int, float)):
        return int(text)
    s = str(text).strip().replace("_", "").replace(",", "")
    m = re.fullmatch(r"(?i)(\d+(?:\.\d+)?)\s*([kmgt])(i?b)?", s)
    if m:
        letter = m.group(2).lower()
        decimal = {"k": 10 ** 3, "m": 10 ** 6, "g": 10 ** 9, "t": 10 ** 12}[letter]
        binary = {"k": 2 ** 10, "m": 2 ** 20, "g": 2 ** 30, "t": 2 ** 40}[letter]
        mult = binary if (m.group(3) or "").lower().startswith("i") else decimal
        return int(round(float(m.group(1)) * mult))
    return int(estimate.parse_size(s))


# --------------------------------------------------------------------------- #
# discovery / hidden states
# --------------------------------------------------------------------------- #

def discover_layers(src_dir) -> list:
    """Sorted layer indices that contain `mlp.experts.{e}.*` tensors."""
    src = os.path.abspath(str(src_dir))
    files, ordered, shards = surgery.discover(src)
    table = layers_mod.scan([n for f in files for n in ordered[f]])
    found = sorted(li for li, group in table.items() if group.has_experts)
    if not found:
        raise ValueError(
            f"{src}: no expert tensors found; run `convert` first (expected "
            "<base>.mlp.experts.<E>.<kind>.<param> where <base> is the "
            "checkpoint's own layer namespace, e.g. model.layers.N or transformer.h.N)"
        )
    return found


def hidden_path(hidden_dir, layer: int):
    """Path of `layer{N}.npz` or `layer{N}.npy` (npz wins), or None."""
    if not hidden_dir:
        return None
    for ext in (".npz", ".npy"):
        p = os.path.join(str(hidden_dir), f"layer{int(layer)}{ext}")
        if os.path.isfile(p):
            return p
    return None


def _read_hidden_file(path) -> np.ndarray:
    if str(path).endswith(".npz"):
        with np.load(str(path)) as z:
            if not z.files:
                raise ValueError(f"{path}: empty npz archive")
            key = "h" if "h" in z.files else z.files[0]
            return np.asarray(z[key])
    return np.asarray(np.load(str(path)))


def load_hidden_for_layer(hidden_dir, layer: int, hidden_size: int, *,
                          allow_synthetic: bool, tokens: int, seed: int,
                          warn=None) -> tuple:
    """Return (h [N,H], synthetic?). Raises unless --allow-synthetic is set."""
    H = int(hidden_size)
    path = hidden_path(hidden_dir, layer)
    if path is None:
        if not allow_synthetic:
            where = (f"{os.path.abspath(str(hidden_dir))}" if hidden_dir
                     else "no --hidden-dir given")
            raise ValueError(
                f"layer {layer}: no cached hidden states ({where}); expected "
                f"layer{layer}.npy or layer{layer}.npz with array [N, {H}]. "
                "Pass --allow-synthetic to fall back to seeded normal samples"
                " (those numbers are NOT corpus statistics)."
            )
        n = int(tokens)
        if n <= 0:
            raise ValueError("--tokens must be positive for synthetic hidden states")
        # per-layer stream: deterministic and independent between layers
        rng = np.random.default_rng([int(seed), int(layer)])
        h = rng.normal(0.0, 1.0, size=(n, H))
        if warn is not None:
            warn(
                f"layer {layer}: no layer{layer}.npy/.npz in "
                f"{os.path.abspath(str(hidden_dir)) if hidden_dir else '<none>'}; "
                f"using {n} seeded synthetic N(0,1) samples - these are NOT "
                "corpus statistics, the numbers describe the weights only"
            )
        return h, True

    arr = np.asarray(_read_hidden_file(path), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != H or arr.shape[0] == 0:
        raise ValueError(
            f"{path}: hidden states must be [N, {H}] with N > 0, got {arr.shape}"
        )
    return arr, False


# --------------------------------------------------------------------------- #
# per-layer preparation
# --------------------------------------------------------------------------- #

def _reference_bits_index(opts) -> int:
    """Bit option used only to price one active expert for the knee rule."""
    opts = list(opts)
    if 4 in opts:
        return opts.index(4)
    return len(opts) // 2


def prepare_layer(bundle, h, *, opts, group_size: int, mode: str,
                  k: int | None, auto_k: bool,
                  max_subsets: int) -> dict:
    """Measure D/S and the oracle curve for one already-loaded layer."""
    layer = bundle.layer
    h = np.asarray(h, dtype=np.float64)
    Y = oracle_mod.expert_outputs(bundle, h)
    y_dense = oracle_mod.dense_output(bundle, h)
    D, S, opts = allocate_mod.distortion_table(
        bundle, h, bits_options=opts, group_size=group_size, mode=mode)

    curve = []
    if auto_k:
        ks = list(range(bundle.E, 0, -1))
    else:
        kk = int(bundle.k if k is None else k)
        ks = [max(1, min(bundle.E, kk))]

    for kk in ks:
        row = {"k": int(kk), "feasible": False}
        try:
            ref = oracle_mod.oracle_assign(
                bundle, h, kk, Y=Y, y_dense=y_dense, max_subsets=max_subsets)
        except ValueError as exc:
            row["error"] = str(exc)
            curve.append(row)
            continue
        freq = ref.frequency()
        jref = _reference_bits_index(opts)
        row.update({
            "feasible": True,
            "rel_error": float(ref.rel_error),
            "frequency": [float(v) for v in freq],
            "active_bytes_at_ref_bits": float(
                sum(float(freq[e]) * float(S[e, jref]) for e in range(bundle.E))),
            "subsets_considered": int(ref.subsets_considered),
        })
        curve.append(row)

    if not any(r["feasible"] for r in curve):
        raise ValueError(
            f"layer {layer}: no k is feasible with --max-subsets {max_subsets:,} "
            f"(tried k={ks}, E={bundle.E}); raise the guard or pass a fixed "
            "--top-k closer to E"
        )

    return {
        "bundle": bundle, "h": h, "D": D, "S": S, "opts": opts, "curve": curve,
    }


def _gains(preps) -> list:
    """[(layer_index, k, gain_per_byte)] over all layers, feasible k only."""
    out = []
    for li, prep in enumerate(preps):
        by_k = {r["k"]: r for r in prep["curve"] if r["feasible"]}
        for k in sorted(by_k):
            lo = by_k.get(k - 1)
            cur = by_k[k]
            if lo is None:
                continue
            dbytes = cur["active_bytes_at_ref_bits"] - lo["active_bytes_at_ref_bits"]
            derr = lo["rel_error"] - cur["rel_error"]
            if dbytes <= 0:
                continue
            out.append((li, int(k), float(derr) / float(dbytes)))
    return out


def pick_auto_k(preps) -> dict:
    """Knee rule (documented exactly):

    For layer L and k = 2..E let g_k = (err(k-1) - err(k)) /
    (active_bytes(k) - active_bytes(k-1)), where active bytes are priced at the
    4-bit option (the middle option when 4 is not allowed).  Take the median of
    all g_k over the whole model, then choose for each layer the **largest** k
    whose g_k is at least that model-wide median.  k=1 is used only when the
    layer has no usable marginals (E=1).

    A large g_k means "this extra active expert buys more error reduction per
    active byte than the typical step"; the last such k is the knee.  The rule
    is deliberately conservative: when the last step to k=E is the most
    efficient one, k=E is chosen and nothing is dropped.  If a layer has no
    marginal at or above the median (or no usable marginal at all), its largest
    feasible k is used instead.
    """
    gains = _gains(preps)
    if not gains:
        return {li: 1 for li in range(len(preps))}
    median = float(np.median([g[2] for g in gains]))
    chosen = {}
    for li, prep in enumerate(preps):
        best = None
        for g_li, k, g in gains:
            if g_li == li and g >= median:
                best = k if best is None else max(best, k)
        if best is None:
            feasible = [r["k"] for r in prep["curve"] if r["feasible"]]
            best = max(feasible) if feasible else 1
        chosen[li] = int(best)
    return chosen


# --------------------------------------------------------------------------- #
# global water-filling
# --------------------------------------------------------------------------- #

def global_allocate(preps, budget_bytes: int) -> dict:
    """One cross-layer greedy allocation under a single file-byte budget.

    Every expert starts at the lowest allowed bit width.  Each step applies the
    single pending upgrade with the best gain per byte
        gain = freq_e * (D_e(b_old) - D_e(b_new)),  cost = bytes(b_new)-bytes(b_old)
    and the walk stops as soon as that best upgrade no longer fits the budget.
    """
    budget = int(budget_bytes)
    if budget <= 0:
        raise ValueError("--budget-bytes must be positive")

    cur = {}
    total = 0
    heap = []
    for li, prep in enumerate(preps):
        E = prep["bundle"].E
        S = prep["S"]
        D = prep["D"]
        freq = prep["freq"]
        for e in range(E):
            cur[(li, e)] = 0
            total += int(S[e, 0])
            if S.shape[1] > 1:
                db = int(S[e, 1]) - int(S[e, 0])
                gain = float(freq[e]) * (float(D[e, 0]) - float(D[e, 1]))
                if db > 0 and gain > 0:
                    heapq.heappush(heap, (-(gain / db), li, e, 0))

    if total > budget:
        raise ValueError(
            f"minimum allocation is {total:,} B (every expert at the lowest bit "
            f"width) but --budget-bytes is {budget:,} B; raise the budget "
            "(per-expert dropping is not implemented in `auto`)"
        )

    n_up = 0
    while heap:
        neg_ratio, li, e, j = heapq.heappop(heap)
        if cur[(li, e)] != j:
            continue                                   # stale entry
        if neg_ratio >= 0.0:
            break                                      # no beneficial upgrade left
        S = preps[li]["S"]
        D = preps[li]["D"]
        freq = preps[li]["freq"]
        db = int(S[e, j + 1]) - int(S[e, j])
        if db > budget - total:
            break                                      # next upgrade does not fit
        cur[(li, e)] = j + 1
        total += db
        n_up += 1
        nj = j + 1
        if nj + 1 < S.shape[1]:
            ndb = int(S[e, nj + 1]) - int(S[e, nj])
            ngain = float(freq[e]) * (float(D[e, nj]) - float(D[e, nj + 1]))
            if ndb > 0 and ngain > 0:
                heapq.heappush(heap, (-(ngain / ndb), li, e, nj))

    return {"bits_index": cur, "total_bytes": int(total), "upgrades": int(n_up)}


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def auto_pipeline(src_dir, *, hidden_dir=None, budget_bytes=None, top_k=None,
                  auto_k: bool = False, bits_options=DEFAULT_BITS,
                  group_size: int = 32, mode: str = "group",
                  allow_synthetic: bool = False, tokens: int = 128,
                  seed: int = 0, max_subsets: int = oracle_mod.DEFAULT_MAX_SUBSETS,
                  plan_out=None, pack_out=None, force: bool = False,
                  log=None, warn=None) -> dict:
    """Run the whole-model pipeline and return a JSON-ready summary."""
    log = log or (lambda *a: print(*a))
    warn = warn or (lambda msg: print(f"[warn] {msg}", file=sys.stderr))

    src = os.path.abspath(str(src_dir))
    opts = tuple(sorted({int(b) for b in bits_options}))
    if not opts or any(not 1 <= b <= 8 for b in opts):
        raise ValueError(f"--bits-options must be 1..8, got {list(bits_options)}")
    if mode not in ("group", "tensor"):
        raise ValueError(f"--mode must be group|tensor, got {mode!r}")
    budget = parse_bytes(budget_bytes) if budget_bytes is not None else None
    if budget is None:
        raise ValueError("--budget-bytes is required for the global allocation")

    layers = discover_layers(src)
    log(f"auto: found {len(layers)} layer(s) with expert tensors: {layers}")
    if auto_k and top_k is not None:
        log("auto: --auto-k given; --top-k is ignored")
    if hidden_dir and not os.path.isdir(str(hidden_dir)):
        raise FileNotFoundError(f"--hidden-dir not found: {hidden_dir}")

    preps = []
    synthetic_layers = []
    for layer in layers:
        bundle = oracle_mod.load_layer(src, layer)
        if not auto_k and top_k is not None and int(top_k) > bundle.E:
            warn(f"layer {layer}: --top-k {top_k} > E={bundle.E}; clamped to E")
        h, synthetic = load_hidden_for_layer(
            hidden_dir, layer, bundle.H, allow_synthetic=allow_synthetic,
            tokens=tokens, seed=seed, warn=warn)
        if synthetic:
            synthetic_layers.append(layer)
        prep = prepare_layer(
            bundle, h, opts=opts, group_size=group_size, mode=mode,
            k=top_k, auto_k=auto_k, max_subsets=max_subsets)
        prep["synthetic"] = synthetic
        preps.append(prep)
        log(f"auto: layer {layer} E={bundle.E} tokens={h.shape[0]} "
            f"{'synthetic' if synthetic else 'cached'}")

    if auto_k:
        ks = pick_auto_k(preps)
        log("auto: knee rule (largest k with marginal error reduction per active "
            "byte >= model-wide median)")
    else:
        ks = {}
        for li, prep in enumerate(preps):
            r = next(r for r in prep["curve"] if r["feasible"])
            ks[li] = int(r["k"])

    for li, prep in enumerate(preps):
        row = next(r for r in prep["curve"] if r["feasible"] and r["k"] == ks[li])
        prep["freq"] = np.asarray(row["frequency"], dtype=np.float64)
        prep["rel_error"] = float(row["rel_error"])
        prep["chosen"] = row

    alloc = global_allocate(preps, budget)

    layer_reports = []
    total_bytes = 0
    active_bytes = 0.0
    active_params = 0.0
    weighted_dist = 0.0
    for li, prep in enumerate(preps):
        bundle = prep["bundle"]
        S, D, opts_l = prep["S"], prep["D"], prep["opts"]
        freq = prep["freq"]
        rows = []
        hist = {int(b): 0 for b in opts_l}
        l_bytes = 0
        l_act_b = 0.0
        l_act_p = 0.0
        l_dist = 0.0
        for e in range(bundle.E):
            j = alloc["bits_index"][(li, e)]
            bits = int(opts_l[j])
            nbytes = int(S[e, j])
            dist = float(D[e, j])
            params = int(bundle.expert_params(e))
            contribution = float(freq[e]) * dist
            rows.append({
                "expert": int(e), "freq": float(freq[e]), "bits": bits,
                "dist": dist, "bytes": nbytes, "params": params,
                "contribution": contribution,
            })
            hist[bits] = hist.get(bits, 0) + 1
            l_bytes += nbytes
            l_act_b += float(freq[e]) * nbytes
            l_act_p += float(freq[e]) * params
            l_dist += contribution
        total_bytes += l_bytes
        active_bytes += l_act_b
        active_params += l_act_p
        weighted_dist += l_dist
        layer_reports.append({
            "layer": int(bundle.layer),
            "E": int(bundle.E),
            "k": int(ks[li]),
            "auto_k": bool(auto_k),
            "synthetic": bool(prep["synthetic"]),
            "oracle_rel_error": float(prep["rel_error"]),
            "rows": rows,
            "bits_histogram": {str(b): int(hist.get(b, 0)) for b in opts_l},
            "file_bytes": int(l_bytes),
            "active_bytes_per_token": float(l_act_b),
            "active_params": float(l_act_p),
            "weighted_distortion": float(l_dist),
            "curve": prep["curve"],
        })

    plan = {
        "format": PLAN_FORMAT,
        "source": src,
        "budget_bytes": int(budget),
        "group_size": int(group_size),
        "mode": mode,
        "bits_options": [int(b) for b in opts],
        "layers": [
            {"layer": lr["layer"], "E": lr["E"], "k": lr["k"], "rows": lr["rows"]}
            for lr in layer_reports
        ],
    }

    res = {
        "format": FORMAT,
        "source": src,
        "hidden_dir": None if not hidden_dir else os.path.abspath(str(hidden_dir)),
        "n_layers": len(layers),
        "layers_found": [int(l) for l in layers],
        "synthetic_layers": [int(l) for l in synthetic_layers],
        "synthetic": bool(synthetic_layers),
        "budget_bytes": int(budget),
        "total_bytes": int(total_bytes),
        "budget_utilisation_pct": float(100.0 * total_bytes / max(1, budget)),
        "n_upgrades": int(alloc["upgrades"]),
        "active_bytes_per_token": float(active_bytes),
        "active_params": float(active_params),
        "weighted_distortion": float(weighted_dist),
        "bits_options": [int(b) for b in opts],
        "group_size": int(group_size),
        "mode": mode,
        "layers": layer_reports,
        "plan_path": None,
        "pack": None,
    }

    if plan_out:
        path = os.path.abspath(str(plan_out))
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
        res["plan_path"] = path
        log(f"auto: plan -> {path}  (python -m dense2moe pack --plan {path})")

    if pack_out:
        fallback = 4 if 4 in opts else int(opts[len(opts) // 2])
        packed = pack_mod.pack_dir(
            src, pack_out, bits=fallback, group_size=group_size, mode=mode,
            force=force, plan=plan)
        check = pack_mod.dequant_check(str(pack_out), src)
        res["pack"] = {
            "out_dir": packed["out_dir"],
            "total_bytes": int(packed["total_bytes"]),
            "manifest": packed["manifest"],
            "check": check,
        }
        log(pack_mod.format_check(check))
        log(f"auto: pack -> {packed['out_dir']}  "
            f"{'PASS' if check['ok'] else 'FAIL'} vs {src}")

    return res


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #

def format_auto_table(res: dict) -> str:
    lines = [
        f"Auto allocation ({res['n_layers']} layer(s), group={res['group_size']}, "
        f"mode={res['mode']}, budget={res['budget_bytes']:,} B)"
    ]
    hist_head = "bits " + "/".join(str(b) for b in res["bits_options"])
    lines.append(f"  {'layer':<6}{'E':>3}{'k':>3}  {hist_head:<22}"
                 f"{'file_B':>10}{'act_B/tok':>12}{'w_dist':>12}")
    for lr in res["layers"]:
        hist = " ".join(f"{b}:{lr['bits_histogram'].get(str(b), 0)}"
                        for b in res["bits_options"])
        lines.append(
            f"  {lr['layer']:<6}{lr['E']:>3}{lr['k']:>3}  {hist:<22}"
            f"{lr['file_bytes']:>10,}{lr['active_bytes_per_token']:>12,.0f}"
            f"{lr['weighted_distortion']:>12.3e}"
        )
    used = res["budget_utilisation_pct"]
    lines.append(
        f"  {'total':<12}{'':<22}{res['total_bytes']:>10,}"
        f"{res['active_bytes_per_token']:>12,.0f}{res['weighted_distortion']:>12.3e}"
    )
    lines.append(
        f"  file bytes {res['total_bytes']:,} / {res['budget_bytes']:,} B budget "
        f"({used:.1f}% utilisation, {res['n_upgrades']} greedy upgrades)")
    lines.append(
        f"  active bytes/token {res['active_bytes_per_token']:,.0f}  |  "
        f"active params {res['active_params']:,.0f}  |  "
        f"weighted distortion {res['weighted_distortion']:.6e}"
    )
    if res["synthetic"]:
        lines.append(
            "  WARNING: layers "
            f"{res['synthetic_layers']} used synthetic hidden states; those "
            "numbers are NOT corpus statistics"
        )
    return "\n".join(lines)

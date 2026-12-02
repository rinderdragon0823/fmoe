"""Activation-aware expert folding: turn E experts into K without retraining.

Why this exists
---------------
``dense2moe convert`` splits one dense FFN into E shards whose *sum* is the
dense output.  Keeping only K < E shards therefore drops (E-K)/E of the
function: that is why a hard top-K router produces garbage on a model that is
lossless at K == E.

Folding repairs the damage instead of dodging it.  Every dropped expert j is
predicted from the kept expert i it is merged into, and the prediction is
absorbed by i's down projection:

    a_e = act(h Wg_e^T) * (h Wu_e^T)      intermediate activation, I dims
    y_e = a_e Wd_e^T + b_e                expert output, H dims

    linear (default):  y_j ~= M_j a_i,  M_j = argmin ||y_j - a_i M^T||^2
                       => Wd_i' = Wd_i + M_j
    diag (cheap):      a_j ~= d_j * a_i  (per-unit scale)
                       => Wd_i' = Wd_i + Wd_j diag(d_j)

The linear fit is evaluated on held-out tokens: fitting and measuring on the
same activations would let a rank-N map interpolate and report a fake error.

After folding, the K groups sum to (approximately) the dense FFN, so a uniform
router with the down projections scaled by K reproduces the dense layer.

The report prints, per layer, the held-out relative L2 error of

  * the folded K experts (sum)   -- what this command achieves
  * the K anchor experts alone   -- what plain top-K selection achieves

so the improvement is measured, not asserted.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil

import numpy as np

from . import auto as auto_mod
from . import oracle as oracle_mod
from . import refmlp
from . import surgery

GROUPINGS = ("similarity", "contiguous", "importance")
MODES = ("linear", "diag")
METHODS = ("anchor", "distributed")


def _log(msg: str) -> None:
    print(msg, flush=True)


def expert_activations(weights: dict, h: np.ndarray, act: str, gate: bool) -> np.ndarray:
    """Intermediate activation of one expert for every row of h ([N, I] float32)."""
    h = np.asarray(h, dtype=np.float32)
    up = h @ np.asarray(weights["up_proj.weight"], dtype=np.float32).T
    if "up_proj.bias" in weights:
        up = up + np.asarray(weights["up_proj.bias"], dtype=np.float32)
    if gate:
        g = h @ np.asarray(weights["gate_proj.weight"], dtype=np.float32).T
        if "gate_proj.bias" in weights:
            g = g + np.asarray(weights["gate_proj.bias"], dtype=np.float32)
        x = refmlp.activate(g, act) * up
    else:
        x = refmlp.activate(up, act)
    return np.asarray(x, dtype=np.float32)


def expert_output(weights: dict, a: np.ndarray) -> np.ndarray:
    """Down projection of a precomputed activation ([N, H] float32)."""
    y = np.asarray(a, dtype=np.float32) @ np.asarray(
        weights["down_proj.weight"], dtype=np.float32).T
    if "down_proj.bias" in weights:
        y = y + np.asarray(weights["down_proj.bias"], dtype=np.float32)
    return y


def choose_groups(sigs: np.ndarray, keep: int, mode: str) -> list[list[int]]:
    """Partition E experts into `keep` groups; group[0] is the kept anchor."""
    E = int(sigs.shape[0])
    keep = max(1, min(int(keep), E))
    if keep == E:
        return [[e] for e in range(E)]
    if mode == "contiguous":
        bounds = np.linspace(0, E, keep + 1).astype(int)
        return [list(range(int(bounds[i]), int(bounds[i + 1]))) for i in range(keep)]

    norm = np.linalg.norm(sigs, axis=1, keepdims=True)
    unit = sigs / np.maximum(norm, 1e-12)
    energy = norm.ravel()

    if mode == "importance":
        anchors = list(np.argsort(-energy)[:keep])
    else:  # similarity: farthest-point anchors, seeded by the strongest expert
        anchors = [int(np.argmax(energy))]
        while len(anchors) < keep:
            sim = unit @ unit[anchors].T
            best = sim.max(axis=1)
            best[anchors] = np.inf
            anchors.append(int(np.argmin(best)))
    groups = [[a] for a in anchors]
    aset = set(anchors)
    for e in range(E):
        if e in aset:
            continue
        sims = unit[e] @ unit[anchors].T
        groups[int(np.argmax(sims))].append(e)
    return groups


def _fit_map(a_i: np.ndarray, y_j: np.ndarray, ridge: float) -> np.ndarray:
    """M with y_j ~= a_i M^T, ridge-regularised, via economy SVD (float32)."""
    U, S, Vt = np.linalg.svd(np.asarray(a_i, dtype=np.float64), full_matrices=False)
    # ridge relative to the data scale: an absolute 1e-3 is far too small when
    # the activations are tiny, and the solve then explodes
    scale = float(np.mean(S * S)) if S.size else 0.0
    lam = float(ridge) * max(scale, 1e-12) + 1e-12
    gain = S / (S * S + lam)                     # [r]
    return ((np.asarray(y_j, dtype=np.float64).T @ U) * gain) @ Vt


def _choose_split(n: int, fit_frac: float, guard_frac: float,
                  max_fit: int | None, max_guard: int | None,
                  max_eval: int | None, seed: int):
    """Pick fit/guard/eval row indices; caps keep the least squares tractable.

    The rows are shuffled first: cached activations are often stored window-major
    (one corpus or one sequence after another), so a contiguous 40/30/30 split
    can silently fit on one domain and validate on another.
    """
    rng = np.random.default_rng(int(seed))
    n_fit = max(1, int(round(n * float(fit_frac))))
    n_guard = max(1, int(round(n * float(guard_frac))))
    if n_fit + n_guard >= n:
        n_fit = max(1, n // 3)
        n_guard = max(1, n // 3)
    order = rng.permutation(n)
    fit_rows = np.sort(order[:n_fit])
    if max_fit and len(fit_rows) > int(max_fit):
        fit_rows = np.sort(rng.choice(fit_rows, size=int(max_fit), replace=False))
    guard_rows = np.sort(order[n_fit:min(n, n_fit + n_guard)])
    if max_guard and len(guard_rows) > int(max_guard):
        guard_rows = np.sort(rng.choice(guard_rows, size=int(max_guard), replace=False))
    eval_rows = np.sort(order[min(n, n_fit + n_guard):])
    if len(eval_rows) == 0:
        eval_rows = guard_rows
    if max_eval and len(eval_rows) > int(max_eval):
        eval_rows = np.sort(rng.choice(eval_rows, size=int(max_eval), replace=False))
    return fit_rows, guard_rows, eval_rows


def _fold_layer_distributed(bundle, h, keep: int, ridge: float = 1e-4,
                            max_fit: int | None = 4096,
                            max_guard: int | None = 2048,
                            max_eval: int | None = 2048,
                            seed: int = 0,
                            force_subset=None) -> tuple[list, dict]:
    """Fold with a *distributed* least-squares merge.

    Every dropped expert is predicted from the activations of **all** kept
    experts at once (instead of from a single anchor), and the kept subset is
    chosen by exhaustive C(E, K) search on the held-out guard split.

        target = y_dense - sum_{i in S} y_i
        min_M || A M - target ||^2 + lam ||M||^2,   A = concat_{i in S} a_i
        W_down_i' = W_down_i + M_block_i^T
    """
    h = np.asarray(h, dtype=np.float32)
    n = int(h.shape[0])
    n_fit = max(1, int(round(n * 0.4)))
    n_guard = max(1, int(round(n * 0.3)))
    if n_fit + n_guard >= n:
        n_fit = max(1, n // 3)
        n_guard = max(1, n // 3)
    fit_rows, guard_rows, eval_rows = _choose_split(
        n, 0.4, 0.3, max_fit, max_guard, max_eval, seed)
    h_fit = h[fit_rows]
    h_guard = h[guard_rows]
    h_eval = h[eval_rows]

    E = len(bundle.experts)
    acts_fit = [expert_activations(w, h_fit, bundle.act, bundle.gate)
                for w in bundle.experts]
    y_fit = [expert_output(w, a) for w, a in zip(bundle.experts, acts_fit)]
    y_dense_fit = np.asarray(oracle_mod.dense_output(bundle, h_fit), dtype=np.float32)
    acts_guard = [expert_activations(w, h_guard, bundle.act, bundle.gate)
                  for w in bundle.experts]
    y_guard = [expert_output(w, a) for w, a in zip(bundle.experts, acts_guard)]
    y_dense_guard = np.asarray(oracle_mod.dense_output(bundle, h_guard), dtype=np.float32)
    acts_eval = [expert_activations(w, h_eval, bundle.act, bundle.gate)
                 for w in bundle.experts]
    y_eval = [expert_output(w, a) for w, a in zip(bundle.experts, acts_eval)]
    y_dense_eval = np.asarray(oracle_mod.dense_output(bundle, h_eval), dtype=np.float32)

    subsets = ([tuple(force_subset)] if force_subset is not None
               else list(itertools.combinations(range(E), keep)))
    any_bias = any("down_proj.bias" in w for w in bundle.experts)
    best = None
    for S in subsets:
        A = np.concatenate([acts_fit[i] for i in S], axis=1).astype(np.float32)
        if any_bias:
            A = np.concatenate([A, np.ones((A.shape[0], 1), dtype=np.float32)], axis=1)
        base_fit = np.zeros_like(y_dense_fit)
        for i in S:
            base_fit = base_fit + y_fit[i]
        target = y_dense_fit - base_fit
        m = A.shape[1]
        G = (A.T @ A).astype(np.float32)
        lam = float(ridge) * (float(np.trace(G)) / max(1, m)) + 1e-12
        G = G + np.float32(lam) * np.eye(m, dtype=np.float32)
        M = np.linalg.solve(G, (A.T @ target).astype(np.float32))

        Ag = np.concatenate([acts_guard[i] for i in S], axis=1).astype(np.float32)
        if any_bias:
            Ag = np.concatenate([Ag, np.ones((Ag.shape[0], 1), dtype=np.float32)], axis=1)
        base_g = np.zeros_like(y_dense_guard)
        for i in S:
            base_g = base_g + y_guard[i]
        pred_g = Ag @ M + base_g
        err = float(refmlp.rel_l2(pred_g, y_dense_guard))
        if best is None or err < best[0]:
            best = (err, S, M)

    err, S, M = best
    Ie = int(bundle.experts[0]["down_proj.weight"].shape[1])
    folded = []
    for pos, i in enumerate(S):
        w = {k: np.asarray(v, dtype=np.float32).copy()
             for k, v in bundle.experts[i].items()}
        block = M[pos * Ie:(pos + 1) * Ie, :]
        w["down_proj.weight"] = (np.asarray(w["down_proj.weight"], dtype=np.float32)
                                 + block.T.astype(np.float32))
        folded.append(w)
    if any_bias:
        c = M[-1, :].astype(np.float32)
        if "down_proj.bias" in folded[0]:
            folded[0]["down_proj.bias"] = (np.asarray(folded[0]["down_proj.bias"],
                                                      dtype=np.float32) + c)
        else:
            folded[0]["down_proj.bias"] = c

    A_e = np.concatenate([acts_eval[i] for i in S], axis=1).astype(np.float32)
    if any_bias:
        A_e = np.concatenate([A_e, np.ones((A_e.shape[0], 1), dtype=np.float32)], axis=1)
    base_e = np.zeros_like(y_dense_eval)
    for i in S:
        base_e = base_e + y_eval[i]
    pred_e = A_e @ M + base_e
    eval_err = float(refmlp.rel_l2(pred_e, y_dense_eval))
    naive_err = float(refmlp.rel_l2(base_e, y_dense_eval))

    stats = {
        "layer": int(bundle.layer), "E": int(E), "K": int(len(folded)),
        "folded_rel_error": eval_err, "naive_rel_error": naive_err,
        "guard_rel_error": float(err),
        "groups": [list(map(int, S))], "subset": list(map(int, S)),
        "fit_tokens": int(len(fit_rows)), "guard_tokens": int(len(guard_rows)),
        "eval_tokens": int(len(eval_rows)),
        "method": "distributed",
    }
    return folded, stats


def fold_layer(bundle, h, keep: int, grouping: str = "similarity",
               mode: str = "linear", ridge: float = 1e-3,
               scale: bool = True, fit_frac: float = 0.4,
               guard_frac: float = 0.3, fit_scales: bool = True,
               method: str = "anchor", max_fit: int | None = 4096,
               max_guard: int | None = 2048, max_eval: int | None = 2048,
               seed: int = 0) -> tuple[list, dict]:
    """Fold one layer, fitting on part of `h` and measuring on the rest."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "distributed":
        folded, stats = _fold_layer_distributed(
            bundle, h, keep, ridge=ridge, max_fit=max_fit,
            max_guard=max_guard, max_eval=max_eval, seed=seed)
        if scale:
            K = len(folded)
            for w in folded:
                w["down_proj.weight"] = (np.asarray(w["down_proj.weight"],
                                                    dtype=np.float32) * np.float32(K))
                if "down_proj.bias" in w:
                    w["down_proj.bias"] = (np.asarray(w["down_proj.bias"],
                                                      dtype=np.float32) * np.float32(K))
        return folded, stats
    h = np.asarray(h, dtype=np.float32)
    n = int(h.shape[0])
    n_fit = max(1, int(round(n * float(fit_frac))))
    n_guard = max(1, int(round(n * float(guard_frac))))
    if n_fit + n_guard >= n:            # tiny inputs: fall back to two slices
        n_fit = max(1, n // 3)
        n_guard = max(1, n // 3)
    n_fit = min(n_fit, max(1, n - 1))
    n_guard = min(n_guard, max(1, n - n_fit))
    h_fit = h[:n_fit]
    h_guard = h[n_fit:n_fit + n_guard]
    h_eval = h[n_fit + n_guard:] if n > n_fit + n_guard else h[n_fit:n_fit + n_guard]

    acts_fit = [expert_activations(w, h_fit, bundle.act, bundle.gate)
                for w in bundle.experts]
    acts_guard = [expert_activations(w, h_guard, bundle.act, bundle.gate)
                  for w in bundle.experts]
    acts_eval = [expert_activations(w, h_eval, bundle.act, bundle.gate)
                 for w in bundle.experts]
    sigs = np.stack([a.mean(axis=0) for a in acts_fit])
    groups = choose_groups(sigs, keep, grouping)

    folded: list[dict] = []
    for g in groups:
        anchor, members = g[0], g[1:]
        base = {k: np.asarray(v, dtype=np.float32).copy()
                for k, v in bundle.experts[anchor].items()}
        if members:
            wd0 = np.asarray(base["down_proj.weight"], dtype=np.float32).copy()
            wd = wd0.copy()
            bias = (np.asarray(base["down_proj.bias"], dtype=np.float32).copy()
                    if "down_proj.bias" in base else None)
            bias0 = bias.copy() if bias is not None else None
            a_i = acts_fit[anchor]
            for j in members:
                y_j = expert_output(bundle.experts[j], acts_fit[j])
                if mode == "linear":
                    delta = _fit_map(a_i, y_j, ridge).astype(np.float32)
                else:
                    denom = (np.sum(a_i * a_i, axis=0)
                             + float(ridge) * max(float(np.mean(a_i * a_i)), 1e-12))
                    d = (np.sum(acts_fit[j] * a_i, axis=0) / denom).astype(np.float32)
                    delta = np.asarray(bundle.experts[j]["down_proj.weight"],
                                       dtype=np.float32) * d[None, :]
                if not np.all(np.isfinite(delta)):
                    continue
                wd += delta
                if "down_proj.bias" in bundle.experts[j]:
                    bj = np.asarray(bundle.experts[j]["down_proj.bias"], dtype=np.float32)
                    bias = bj.copy() if bias is None else bias + bj

            # group-level guard on held-out tokens: keep the fold only when it
            # beats plain top-k (the anchor alone) at reproducing the group sum
            a_g = acts_guard[anchor]
            y_true = np.zeros_like(a_g @ wd0.T)
            for j in g:
                y_true = y_true + expert_output(bundle.experts[j], acts_guard[j])
            base_out = expert_output(bundle.experts[anchor], a_g)
            cand_out = a_g @ wd.T
            if bias is not None:
                cand_out = cand_out + bias
            if (float(np.linalg.norm(cand_out - y_true))
                    < float(np.linalg.norm(base_out - y_true))):
                base["down_proj.weight"] = wd
                if bias is not None:
                    base["down_proj.bias"] = bias
            else:
                base["down_proj.weight"] = wd0
                if bias0 is not None:
                    base["down_proj.bias"] = bias0
        folded.append(base)

    K = len(folded)
    # Per-expert output scales: after folding (and after any guard rejection)
    # the K experts can still be collectively too small or too large, which
    # compounds across depth.  Solve min_s || sum_k s_k y_k - y_dense || on the
    # fit tokens so the layer's total output matches the dense FFN.
    scale_report = None
    if fit_scales and K > 1:
        cols = [expert_output(folded[i], acts_fit[g[0]]).reshape(-1)
                for i, g in enumerate(groups)]
        G = np.stack(cols, axis=1).astype(np.float64)
        target = np.asarray(oracle_mod.dense_output(bundle, h_fit),
                            dtype=np.float64).reshape(-1)
        lam = 1e-6 * float(np.mean(G * G)) + 1e-12
        A = G.T @ G + lam * np.eye(K)
        try:
            s = np.linalg.solve(A, G.T @ target).astype(np.float32)
        except np.linalg.LinAlgError:
            s = np.ones(K, dtype=np.float32)
        if np.all(np.isfinite(s)):
            for i, w in enumerate(folded):
                w["down_proj.weight"] = (np.asarray(w["down_proj.weight"],
                                                    dtype=np.float32) * s[i])
                if "down_proj.bias" in w:
                    w["down_proj.bias"] = (np.asarray(w["down_proj.bias"],
                                                      dtype=np.float32) * s[i])
            scale_report = [float(x) for x in s]
    # held-out reconstruction: sum of the K experts (before the runtime K scale)
    y_dense = oracle_mod.dense_output(bundle, h_eval)
    y_fold = np.zeros_like(y_dense)
    y_naive = np.zeros_like(y_dense)
    for i, g in enumerate(groups):
        sa = acts_eval[g[0]]
        y_fold += expert_output(folded[i], sa)
        y_naive += expert_output(bundle.experts[g[0]], sa)

    stats = {
        "layer": int(bundle.layer),
        "E": int(bundle.E), "K": K,
        "folded_rel_error": float(refmlp.rel_l2(y_fold, y_dense)),
        "naive_rel_error": float(refmlp.rel_l2(y_naive, y_dense)),
        "groups": groups,
        "fit_tokens": int(n_fit),
        "guard_tokens": int(h_guard.shape[0]),
        "eval_tokens": int(h_eval.shape[0]),
    }

    if scale:  # uniform router averages 1/K, so scale the experts by K
        for w in folded:
            w["down_proj.weight"] = (np.asarray(w["down_proj.weight"], dtype=np.float32)
                                     * np.float32(K))
            if "down_proj.bias" in w:
                w["down_proj.bias"] = (np.asarray(w["down_proj.bias"], dtype=np.float32)
                                       * np.float32(K))
    return folded, stats


def _expert_name(layer: int, e: int, kind: str, param: str) -> str:
    return f"model.layers.{layer}.mlp.experts.{e}.{kind}.{param}"


def fold_dir(src_dir: str, out_dir: str, *, keep: int,
             hidden_dir: str | None = None, grouping: str = "similarity",
             mode: str = "linear", tokens: int = 256, seed: int = 0,
             allow_synthetic: bool = False, ridge: float = 1e-3,
             shard_size_mb: float = 1024.0, force: bool = False,
             scale: bool = False, method: str = "anchor",
             max_fit: int | None = 4096, max_guard: int | None = 2048,
             max_eval: int | None = 2048) -> dict:
    """Rewrite a converted MoE dir with K folded experts per layer."""
    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {GROUPINGS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    src = os.path.abspath(str(src_dir))
    out = os.path.abspath(str(out_dir))
    if os.path.isdir(out) and os.listdir(out) and not force:
        raise FileExistsError(f"{out} exists and is not empty (use --force)")
    os.makedirs(out, exist_ok=True)

    files, ordered, shards = surgery.discover(src)
    table = auto_mod.discover_layers(src)
    layers = sorted(int(x) for x in table)
    _log(f"fold: {len(layers)} layer(s), keep={keep}, grouping={grouping}, mode={mode}")

    with open(os.path.join(src, "config.json"), "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    total = sum(shards[f].nbytes(n) for f in files for n in ordered[f])
    target = int(shard_size_mb * 1024 * 1024)
    n_shards = max(1, int(np.ceil(total / target)))
    writer = surgery.ShardWriter(out, n_shards, target, {"format": "pt"})

    def is_expert(name: str) -> bool:
        return ".mlp.experts." in name

    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            if is_expert(name):
                continue
            writer.add(name, np.asarray(sh.get(name)), sh.dtype(name))

    reports = []
    for layer in layers:
        bundle = oracle_mod.load_layer(src, layer)
        h, synthetic = auto_mod.load_hidden_for_layer(
            hidden_dir, layer, bundle.H, allow_synthetic=allow_synthetic,
            tokens=tokens, seed=seed)
        folded, stats = fold_layer(bundle, h, keep, grouping, mode, ridge,
                                   scale=scale, method=method, max_fit=max_fit,
                                   max_guard=max_guard, max_eval=max_eval,
                                   seed=seed)
        stats["synthetic"] = bool(synthetic)
        reports.append(stats)
        for e, w in enumerate(folded):
            for kind, arr in w.items():
                if arr is None:
                    continue
                base, param = kind.split(".")
                writer.add(_expert_name(layer, e, base, param),
                           np.asarray(arr, dtype=np.float32), "BF16")
        writer.add(f"model.layers.{layer}.mlp.gate.weight",
                   np.zeros((len(folded), int(bundle.H)), dtype=np.float32), "BF16")
        _log(f"  layer {layer}: E={bundle.E} -> K={len(folded)} "
             f"folded={stats['folded_rel_error']:.4f} "
             f"naive={stats.get('naive_rel_error', float('nan')):.4f} "
             f"(fit {stats['fit_tokens']} / eval {stats['eval_tokens']})")
        del bundle
        del folded

    writer.close()

    cfg["num_local_experts"] = int(keep)
    cfg["num_experts_per_tok"] = int(keep)
    meta = cfg.get("dense2moe")
    if isinstance(meta, dict):
        width = int(cfg.get("intermediate_size") or 0)
        if width:
            # the K folded experts absorb the dropped ones, so the dense width
            # this checkpoint represents is K * per-expert width
            meta["source_intermediate_size"] = int(keep) * width
            meta["folded_from_experts"] = int(meta.get("num_local_experts") or 0) or None
            meta["grouping_used"] = grouping
            meta["fold_mode"] = mode
            exact = meta.get("exact_reconstruction")
            if isinstance(exact, dict):
                exact["holds"] = False
                exact["condition"] = (
                    "k == E for the folded experts; the sum reproduces the dense "
                    "FFN only up to the measured fold/distillation error")
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    for extra in os.listdir(src):
        path = os.path.join(src, extra)
        if not os.path.isfile(path):
            continue
        if extra in ("config.json", "model.safetensors.index.json"):
            continue
        if extra.endswith(".json") or extra.startswith("tokenizer") or \
                extra in ("vocab.json", "merges.txt", "special_tokens_map.json"):
            shutil.copy2(path, os.path.join(out, extra))

    # fresh index: the source one still advertises the pre-fold shards/experts
    index = {
        "metadata": {"total_size": int(sum(
            shards[f].nbytes(n) for f in files for n in ordered[f]))},
        "weight_map": {k: v for k, v in writer.weight_map.items() if v},
    }
    with open(os.path.join(out, "model.safetensors.index.json"), "w",
              encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    mean_fold = float(np.mean([r["folded_rel_error"] for r in reports])) if reports else 0.0
    mean_naive = float(np.mean([r["naive_rel_error"] for r in reports])) if reports else 0.0
    return {
        "out_dir": out,
        "layers": reports,
        "mean_folded_rel_error": mean_fold,
        "mean_naive_rel_error": mean_naive,
        "keep": int(keep),
        "grouping": grouping,
        "mode": mode,
        "method": method,
        "files": list(writer.files),
    }


def format_report(res: dict) -> str:
    top = (res["layers"][0] if res["layers"] else {})
    lines = [
        f"folded {len(res['layers'])} layer(s) -> {res['keep']} experts "
        f"({res.get('method', 'anchor')}/{res['grouping']}, {res['mode']}): "
        f"{res['out_dir']}",
        f"  held-out rel error   folded {res['mean_folded_rel_error']:.4f}"
        f"   plain top-k {res['mean_naive_rel_error']:.4f}"
        f"   (gain {res['mean_naive_rel_error'] - res['mean_folded_rel_error']:+.4f})",
    ]
    if top:
        lines.append(f"  tokens per layer: fit {top.get('fit_tokens')} / "
                     f"eval {top.get('eval_tokens')}")
    lines.append(f"  shards: {len(res['files'])}")
    return "\n".join(lines)


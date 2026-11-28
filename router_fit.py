"""Training-free router fitting.

The router is the only *new* parameter block in a dense2moe conversion: `[E, H]`
(plus an optional bias). We fit it directly on cached hidden states and the
oracle's per-token preferred subsets, with a closed-form ridge solve:

    scores = ((h - mu) / sd) @ W.T + b
    W, b   = argmin || (2*T - 1) - X [W; b] ||^2 + ridge * ||W||^2

No backprop through the model, no torch, no iterative epochs: one normal-equation
solve on a [N, H+1] design matrix. That is what "training-free" means here — the
network stays frozen and only a tiny layer-local linear map is estimated.

Subset targets are multi-label, so the fit is a least-squares proxy for "which
experts should be selected". Selection is top-k over the scores, matching the
Mixtral inference contract used everywhere else in this tool.
"""

from __future__ import annotations

import numpy as np

from .oracle import _n_choose_k


def targets_from_subsets(subsets, E: int) -> np.ndarray:
    """[N, k] expert indices -> [N, E] 0/1 matrix."""
    sub = np.asarray(subsets, dtype=np.intp)
    t = np.zeros((sub.shape[0], int(E)), dtype=np.float64)
    np.put_along_axis(t, sub, 1.0, axis=1)
    return t


def select_topk(scores, k: int) -> np.ndarray:
    """[N, E] scores -> [N, k] indices (stable, deterministic tie-break)."""
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, axis=1, kind="stable")
    return order[:, : int(k)]


def _overlap(pred, target) -> np.ndarray:
    """Per-row |pred ∩ target| / k."""
    hit = np.zeros(pred.shape[0], dtype=np.float64)
    for i in range(pred.shape[0]):
        hit[i] = len(set(pred[i].tolist()) & set(target[i].tolist()))
    return hit / max(1, pred.shape[1])


class FitResult:
    def __init__(self, W, b, mu, sd, k, E, ridge=1.0, **metrics):
        self.W = np.asarray(W, dtype=np.float64)          # [E, H]
        self.b = np.asarray(b, dtype=np.float64)          # [E]
        self.mu = np.asarray(mu, dtype=np.float64)        # [H]
        self.sd = np.asarray(sd, dtype=np.float64)        # [H]
        self.k = int(k)
        self.E = int(E)
        self.ridge = float(ridge)
        self.metrics = metrics

    def scores(self, h) -> np.ndarray:
        h = np.asarray(h, dtype=np.float64)
        return ((h - self.mu) / self.sd) @ self.W.T + self.b

    def select(self, h, k: int | None = None) -> np.ndarray:
        return select_topk(self.scores(h), self.k if k is None else k)

    def model_router(self) -> np.ndarray:
        """[E, H] float32 router tensor (bias cannot be stored in Mixtral's router)."""
        return self.W.astype(np.float32)

    def as_dict(self) -> dict:
        out = {"E": self.E, "k": self.k, "ridge": self.ridge}
        out.update({k: (float(v) if np.isscalar(v) else v) for k, v in self.metrics.items()})
        return out


def fit_router(h, targets, k: int, ridge: float = 1.0, val_frac: float = 0.2,
               seed: int = 0, standardize: bool = True,
               use_bias: bool = True) -> FitResult:
    """Closed-form ridge fit of a top-k router.

    h        : [N, H] cached hidden states
    targets  : [N, E] 0/1 (oracle membership)
    k        : number of experts selected per token (used for evaluation)
    """
    h = np.asarray(h, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if h.ndim != 2 or t.ndim != 2 or h.shape[0] != t.shape[0]:
        raise ValueError(f"h {h.shape} and targets {t.shape} must share N")
    N, H = h.shape
    E = t.shape[1]
    if not 1 <= int(k) <= E:
        raise ValueError(f"k must satisfy 1 <= k <= E (E={E}, got {k})")
    if N < 3:
        raise ValueError("need at least 3 tokens to fit and validate a router")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(N)
    n_val = max(1, int(round(N * float(val_frac)))) if val_frac > 0 else 0
    n_val = min(n_val, N - 2)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    h_tr, t_tr = h[train_idx], t[train_idx]
    mu = h_tr.mean(axis=0)
    sd = h_tr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X = ((h_tr - mu) / sd) if standardize else h_tr
    if use_bias:
        Xa = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    else:
        Xa = X

    A = Xa.T @ Xa
    reg = float(ridge)
    A[np.arange(H), np.arange(H)] += reg          # do not regularise the bias
    B = Xa.T @ (2.0 * t_tr - 1.0)
    try:
        sol = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, B, rcond=None)[0]

    W = sol[:H].T.copy()
    b = sol[H].copy() if use_bias else np.zeros(E, dtype=np.float64)
    fit = FitResult(W, b, mu, sd, k, E, ridge=ridge)

    def metrics_on(idx):
        if len(idx) == 0:
            return 0.0, 0.0, np.full(E, np.nan)
        ti = t[idx]
        tgt = np.argsort(-ti, axis=1, kind="stable")[:, : int(k)]
        pred = fit.select(h[idx], int(k))
        topk = float(np.mean(_overlap(pred, tgt)))
        exact = float(np.mean(np.all(np.sort(pred, axis=1) == np.sort(tgt, axis=1), axis=1)))
        pm = np.zeros((pred.shape[0], E), dtype=bool)
        np.put_along_axis(pm, pred, True, axis=1)
        tm = ti > 0.5
        pos = tm.sum(axis=0)
        hit = (pm & tm).sum(axis=0)
        recall = np.where(pos > 0, hit / np.maximum(pos, 1), np.nan)
        return topk, exact, recall

    tr_topk, tr_exact, tr_recall = metrics_on(train_idx)
    va_topk, va_exact, va_recall = metrics_on(val_idx)
    finite = va_recall[np.isfinite(va_recall)]

    fit.metrics = {
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "train_topk": tr_topk, "val_topk": va_topk,
        "train_exact": tr_exact, "val_exact": va_exact,
        "chance_topk": float(k) / E,
        "chance_exact": 1.0 / _n_choose_k(E, int(k)),
        "per_expert_counts": t.sum(axis=0).astype(int).tolist(),
        "train_per_expert_recall": [None if np.isnan(v) else float(v) for v in tr_recall],
        "val_per_expert_recall": [None if np.isnan(v) else float(v) for v in va_recall],
        "val_recall_min": float(finite.min()) if finite.size else 0.0,
        "val_recall_max": float(finite.max()) if finite.size else 0.0,
    }
    return fit


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #

def save_fit(path, fit: FitResult) -> str:
    np.savez(
        str(path), W=fit.W, b=fit.b, mu=fit.mu, sd=fit.sd,
        k=np.int64(fit.k), E=np.int64(fit.E), ridge=np.float64(fit.ridge),
    )
    return str(path)


def load_fit(path) -> FitResult:
    with np.load(str(path)) as z:
        return FitResult(z["W"], z["b"], z["mu"], z["sd"],
                         int(z["k"]), int(z["E"]), float(z["ridge"]))

"""Co-activation neuron grouping: split an FFN into coherent experts.

The default splits are structural (contiguous slices, weight-norm order, or a
seeded shuffle).  All three ignore what the neurons actually *do*.  Strata-style
serving wins on memory layout; the quality side is won here: neurons that fire
together should live in the same expert, so a top-k selection reconstructs a
coherent slice of the FFN instead of a random one.

Method
------
1. Run a corpus of hidden states through the layer's gate/up projections and
   take the elementwise activation `silu(gate h) * (up h)` -> `A[N, I]`.
2. Normalise per neuron (cosine geometry), then k-means the `I` neuron vectors
   into `E` clusters.
3. Emit a permutation that groups neurons by cluster, so the existing
   contiguous split becomes a co-activation split.

This module produces the permutation only; `convert --group-order` consumes it.
Everything is deterministic given `--seed`.

Run:
    python -m dense2moe.group_coact --dir my_moe --hidden layer0.npy \\
        --experts 32 --out order.json
"""

from __future__ import annotations

import json

import numpy as np


def neuron_activations(gate_w, up_w, h, act: str = "silu") -> np.ndarray:
    """[N, I] activation of every intermediate neuron for every token."""
    a = np.asarray(h, dtype=np.float64) @ np.asarray(gate_w, dtype=np.float64).T
    b = np.asarray(h, dtype=np.float64) @ np.asarray(up_w, dtype=np.float64).T
    if act == "silu":
        a = a / (1.0 + np.exp(-a))
    elif act == "gelu":
        # tanh approximation of the exact GELU (same one refmlp.py uses)
        a = 0.5 * a * (1.0 + np.tanh(0.7978845608 * (a + 0.044715 * a ** 3)))
    elif act in ("relu", "none"):
        a = np.maximum(a, 0.0) if act == "relu" else a
    else:
        raise ValueError(f"unsupported activation {act!r}")
    return a * b


def normalise(A: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Cosine geometry: unit-norm columns, so magnitude does not dominate."""
    X = np.asarray(A, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("activations must be [N, I]")
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    norms[norms < eps] = 1.0
    return X / norms


def kmeans(X: np.ndarray, k: int, *, iters: int = 30, seed: int = 0,
           restarts: int = 2) -> np.ndarray:
    """Deterministic k-means over columns of X ([d, n] -> labels [n]).

    X is expected as [features, items] (features = tokens, items = neurons).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be [features, items]")
    d, n = X.shape
    if k < 1 or k > n:
        raise ValueError(f"k must be in 1..{n}, got {k}")
    best = None
    best_inertia = np.inf
    for r in range(max(1, restarts)):
        rng = np.random.default_rng(seed + r)
        # k-means++ style seeding: spread the first centres out
        idx = [int(rng.integers(n))]
        dist = ((X - X[:, idx[0]][:, None]) ** 2).sum(axis=0)
        for _ in range(1, k):
            total = dist.sum()
            if total <= 0:
                idx.append(int(rng.integers(n)))
            else:
                idx.append(int(rng.choice(n, p=dist / total)))
            dist = np.minimum(dist, ((X - X[:, idx[-1]][:, None]) ** 2).sum(axis=0))
        C = X[:, idx].copy()
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(iters):
            # memory-lean assignment: loop over clusters
            best_d = np.full(n, np.inf)
            new_labels = np.zeros(n, dtype=np.int64)
            for j in range(k):
                dd = ((X - C[:, j][:, None]) ** 2).sum(axis=0)
                m = dd < best_d
                best_d[m] = dd[m]
                new_labels[m] = j
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            for j in range(k):
                members = labels == j
                if members.any():
                    C[:, j] = X[:, members].mean(axis=1)
        inertia = float(sum(((X[:, labels == j] - C[:, j][:, None]) ** 2).sum()
                            for j in range(k)))
        if inertia < best_inertia:
            best_inertia = inertia
            best = labels.copy()
    return best


def order_from_labels(labels: np.ndarray) -> np.ndarray:
    """Permutation that groups neurons by cluster, stable inside a cluster."""
    labels = np.asarray(labels)
    return np.lexsort((np.arange(len(labels)), labels))


def split_sizes(n_items: int, experts: int) -> list:
    if experts < 1:
        raise ValueError("experts must be >= 1")
    base, rem = divmod(n_items, experts)
    return [base + (1 if i < rem else 0) for i in range(experts)]


def coact_order(A: np.ndarray, experts: int, *, seed: int = 0,
                iters: int = 30) -> np.ndarray:
    """Full pipeline: activations -> permutation."""
    X = normalise(A)
    labels = kmeans(X, experts, iters=iters, seed=seed)
    return order_from_labels(labels)


def cluster_balance(labels: np.ndarray) -> dict:
    labels = np.asarray(labels)
    counts = np.bincount(labels)
    return {
        "clusters": int(len(counts)),
        "min": int(counts.min()),
        "max": int(counts.max()),
        "share_max": float(counts.max() / counts.sum()),
    }


def main(argv=None) -> int:  # pragma: no cover - thin CLI
    import argparse
    import os

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="converted MoE directory")
    ap.add_argument("--hidden", required=True, help="[N, H] .npy/.npz activations")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--act", default="silu", choices=["silu", "gelu", "relu", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="group_order.json")
    a = ap.parse_args(argv)

    from . import oracle

    bundle = oracle.load_layer(a.dir, a.layer)
    path = a.hidden
    if path.endswith(".npz"):
        with np.load(path) as z:
            h = np.asarray(z["h"] if "h" in z.files else z[z.files[0]])
    else:
        h = np.asarray(np.load(path))
    if h.ndim != 2 or h.shape[1] != bundle.H:
        raise SystemExit(f"--hidden must be [N, {bundle.H}], got {h.shape}")

    gate, up = bundle.tensors["gate_proj.weight"], bundle.tensors["up_proj.weight"]
    A = neuron_activations(gate, up, h, a.act)
    order = coact_order(A, a.experts, seed=a.seed)
    labels = np.empty(len(order), dtype=np.int64)
    labels[order] = np.repeat(np.arange(a.experts), split_sizes(len(order), a.experts))
    bal = cluster_balance(labels)
    payload = {"layer": a.layer, "experts": a.experts, "method": "coact",
               "seed": a.seed, "n_items": int(len(order)),
               "order": [int(x) for x in order], "balance": bal}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"layer {a.layer}: {len(order)} neurons -> {a.experts} clusters "
          f"(max share {bal['share_max']:.3f}) -> {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

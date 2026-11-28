"""Router (`model.layers.{i}.mlp.gate.weight`, shape [E, H]) construction.

Semantics implemented here (documented again in README):
  none        -> all ones. With k == E this makes sum_e gate_e * expert_e(h) exactly
                 equal to the dense FFN, because no softmax renormalisation happens.
  uniform     -> constant 1/E (flat logits; softmax over experts is uniform)
  random      -> N(0, 1/sqrt(H)) seeded, i.e. near-zero logits at init
  importance  -> per-expert importance from the intermediate-unit scores, broadcast
                 across the hidden dim and normalised to mean 1
`scale` multiplies uniform/random/importance. `none` is always exactly ones (a
scaled router cannot preserve the reconstruction invariant, so the flag is ignored
there and reported).
"""

from __future__ import annotations

import numpy as np


def make_router(experts: int, hidden: int, mode: str = "uniform", scale: float = 1.0,
                seed: int = 0, scores=None) -> np.ndarray:
    E, H = int(experts), int(hidden)
    if E < 1 or H < 1:
        raise ValueError("router needs experts >= 1 and hidden >= 1")
    scale = float(scale)

    if mode == "none":
        return np.ones((E, H), dtype=np.float32)

    if mode == "uniform":
        return np.full((E, H), scale / E, dtype=np.float32)

    if mode == "random":
        rng = np.random.default_rng(int(seed))
        return (rng.normal(0.0, 1.0 / np.sqrt(H), size=(E, H)) * scale).astype(np.float32)

    if mode == "importance":
        if scores is None:
            raise ValueError("importance router mode needs per-unit scores")
        s = np.abs(np.asarray(scores, dtype=np.float64).ravel())
        if s.size % E:
            raise ValueError(f"scores length {s.size} not divisible by E={E}")
        imp = s.reshape(E, -1).mean(axis=1)
        if not np.any(imp > 0):
            imp = np.ones(E)
        imp = imp / imp.mean()
        return (np.repeat(imp[:, None], H, axis=1) * scale).astype(np.float32)

    raise ValueError(f"unknown router mode {mode!r}")


def normalize_scores(scores, experts: int) -> np.ndarray:
    """Utility: chunk-mean of per-unit scores, normalised to mean 1 (for reporting)."""
    s = np.abs(np.asarray(scores, dtype=np.float64).ravel())
    imp = s.reshape(experts, -1).mean(axis=1)
    return imp / (imp.mean() if imp.mean() else 1.0)


def describe(mode: str, scale: float, experts: int) -> str:
    if mode == "none":
        return f"router_mode=none -> all-ones [{experts},H] (scale ignored; exact at k=E)"
    return f"router_mode={mode} scale={scale:g} -> [{experts},H] float32"

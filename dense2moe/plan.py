"""Conversion plan: E, k, and how the intermediate dimension is partitioned."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GROUPINGS = ("contiguous", "norm", "random")
ROUTER_MODES = ("uniform", "random", "importance", "none")


@dataclass
class Plan:
    experts: int
    top_k: int
    grouping: str = "contiguous"
    seed: int = 42
    router_mode: str = "uniform"
    router_scale: float = 1.0

    def __post_init__(self):
        self.experts = int(self.experts)
        self.top_k = int(self.top_k)
        if self.experts < 2:
            raise ValueError(f"experts must be >= 2 (got {self.experts})")
        if not 1 <= self.top_k <= self.experts:
            raise ValueError(
                f"top_k must satisfy 1 <= k <= E (got E={self.experts}, k={self.top_k})"
            )
        if self.grouping not in GROUPINGS:
            raise ValueError(f"grouping must be one of {GROUPINGS} (got {self.grouping!r})")
        if self.router_mode not in ROUTER_MODES:
            raise ValueError(f"router_mode must be one of {ROUTER_MODES} "
                             f"(got {self.router_mode!r})")
        self.seed = int(self.seed)
        self.router_scale = float(self.router_scale)

    # ------------------------------------------------------------------ #
    def validate(self, intermediate: int, layer: int | None = None) -> int:
        if intermediate <= 0:
            raise ValueError("intermediate_size must be positive")
        if intermediate % self.experts:
            divs = [e for e in range(2, min(intermediate, 64) + 1) if intermediate % e == 0]
            raise ValueError(
                f"intermediate_size {intermediate} is not divisible by E={self.experts}; "
                f"equal contiguous chunks of {intermediate}//{self.experts} are impossible. "
                f"Use one of E in {divs} (divisors of {intermediate}, 2..64)"
            )
        return intermediate // self.experts

    def assignment(self, intermediate: int, layer: int = 0, scores=None) -> np.ndarray:
        """Return a permutation `perm` of range(I).

        Expert e owns the positions perm[e*C:(e+1)*C]. Splitting a weight matrix by
        *any* permutation of the intermediate axis is still an exact partition, so the
        sum of experts reproduces the dense FFN for every strategy.
        """
        I = int(intermediate)
        self.validate(I)
        idx = np.arange(I, dtype=np.int64)
        if self.grouping == "contiguous":
            return idx
        if self.grouping == "random":
            rng = np.random.default_rng(self.seed + int(layer))
            return rng.permutation(I).astype(np.int64)
        if self.grouping == "norm":
            if scores is None:
                return idx
            s = np.asarray(scores, dtype=np.float64)
            if s.shape != (I,):
                raise ValueError(f"scores must have shape ({I},), got {s.shape}")
            if not np.all(np.isfinite(s)):
                s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
            # descending magnitude, stable so ties keep original order
            return np.argsort(-s, kind="stable").astype(np.int64)
        raise ValueError(self.grouping)

    def describe(self, intermediate: int) -> str:
        c = self.validate(intermediate)
        return (
            f"E={self.experts} k={self.top_k} grouping={self.grouping} seed={self.seed} "
            f"router={self.router_mode}(scale={self.router_scale}) "
            f"-> {self.experts} experts x {c} units (I={intermediate})"
        )

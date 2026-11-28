"""Oracle expert assignment: what the *best possible* k-of-E router could do.

Given cached hidden states `h` [N, H] and one converted layer, we compute every
expert's output `y_e = expert_e(h)` and, for each token, search all C(E, k) subsets
for the one minimising

    || y_dense - sum_{e in S} y_e ||_2

`y_dense` is the dense FFN evaluated from the *reassembled* expert weights (a
permutation of the original intermediate units, which leaves the function
unchanged).  With k = E the partition identity makes the residual ~0; smaller k
is the forced-MoE error floor.

No torch, no gradients: this is a pure numpy forward + combinatorial search.
Sub-minute on the tiny examples; the C(E, k) guard refuses absurd searches.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, field

import numpy as np

from . import archmap, layers as layers_mod, refmlp, surgery

# Kept as module-level names for callers (pack.py, tests); the patterns live in
# `layers` so converted-name parsing has one definition.
EXPERT_RE = layers_mod.EXPERT_RE
ROUTER_RE = layers_mod.ROUTER_RE
KINDS = ("gate_proj", "up_proj", "down_proj")

DEFAULT_MAX_SUBSETS = 200_000


# --------------------------------------------------------------------------- #
# layer loading
# --------------------------------------------------------------------------- #

@dataclass
class LayerBundle:
    src_dir: str
    layer: int
    E: int
    k: int
    H: int
    I: int
    C: int
    act: str
    gate: bool
    experts: list                     # [dict] per expert, float32 arrays
    dense: dict                       # reassembled dense MLP weights (+ down bias)
    router: np.ndarray | None         # [E, H] float32, if present
    config: dict = field(default_factory=dict)
    n_layers: int = 0

    @property
    def per_expert_params(self) -> int:
        return int(sum(int(np.asarray(a).size) for w in self.experts for a in w.values()))

    @property
    def per_expert_bytes(self) -> int:
        """Bytes of one expert at float32 (the uncompressed reference)."""
        return self.per_expert_params * 4

    def expert_params(self, e: int) -> int:
        return int(sum(int(np.asarray(a).size) for a in self.experts[e].values()))


def _read_config(src: str) -> dict:
    path = os.path.join(src, "config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    return raw if isinstance(raw, dict) else {}


def load_layer(src_dir, layer: int = 0) -> LayerBundle:
    """Load one converted layer and reassemble its dense MLP weights."""
    src = os.path.abspath(str(src_dir))
    cfg = _read_config(src)
    files, ordered, shards = surgery.discover(src)
    where = {n: shards[f] for f in files for n in ordered[f]}
    table = layers_mod.scan(where)
    group = table.get(int(layer))
    if group is None or not group.has_experts:
        available = sorted(k for k, v in table.items() if v.has_experts)
        raise ValueError(
            f"{src}: no expert tensors for layer {layer}; "
            + (f"available layers: {available}" if available
               else "is this a dense2moe output?")
        )

    found = {
        e: {key: where[name].get(name) for key, name in params.items()}
        for e, params in group.experts.items()
    }
    router = None if group.router is None else where[group.router].get(group.router)
    down_bias = None
    if "down_proj.bias" in group.extra:
        name = group.extra["down_proj.bias"]
        down_bias = where[name].get(name)

    E = int(cfg.get("num_local_experts") or (max(found) + 1))
    missing = [e for e in range(E) if e not in found]
    if missing:
        raise ValueError(f"layer {layer}: missing expert(s) {missing}")
    has_gate = ["gate_proj.weight" in found[e] for e in range(E)]
    if any(has_gate) and not all(has_gate):
        raise ValueError(
            f"layer {layer}: gate_proj is present for only some experts "
            f"{[e for e, h in enumerate(has_gate) if h]}; refusing to guess"
        )
    gate = all(has_gate)

    def stack(kind: str, axis: int):
        return np.concatenate(
            [np.asarray(found[e][f"{kind}.weight"]) for e in range(E)], axis=axis
        )

    dense = {"up_proj.weight": stack("up_proj", 0), "down_proj.weight": stack("down_proj", 1)}
    if gate:
        dense["gate_proj.weight"] = stack("gate_proj", 0)
    for kind in ("gate_proj", "up_proj"):
        if gate or kind == "up_proj":
            key = f"{kind}.bias"
            if all(key in found[e] for e in range(E)):
                dense[key] = np.concatenate(
                    [np.asarray(found[e][key]) for e in range(E)], axis=0
                )
    if down_bias is not None:
        dense["down_proj.bias"] = down_bias

    down0 = np.asarray(found[0]["down_proj.weight"])
    H, C = int(down0.shape[0]), int(down0.shape[1])
    I = C * E

    return LayerBundle(
        src_dir=src, layer=int(layer), E=E,
        k=int(cfg.get("num_experts_per_tok") or E),
        H=H, I=I, C=C,
        act=str(cfg.get("hidden_act") or "silu"),
        gate=gate,
        experts=[found[e] for e in range(E)],
        dense=dense,
        router=None if router is None else np.asarray(router),
        config=cfg,
        n_layers=int(cfg.get("num_hidden_layers") or len(table)),
    )


# --------------------------------------------------------------------------- #
# forwards / subset math
# --------------------------------------------------------------------------- #

def dense_output(bundle: LayerBundle, h) -> np.ndarray:
    return refmlp.mlp_forward(bundle.dense, h, act=bundle.act, gate=bundle.gate)


def expert_outputs(bundle: LayerBundle, h) -> np.ndarray:
    """[N, E, H_out] expert outputs (down_proj.bias is added once, outside)."""
    h = np.asarray(h)
    outs = [refmlp.mlp_forward(w, h, act=bundle.act, gate=bundle.gate)
            for w in bundle.experts]
    return np.stack(outs, axis=1)


def subset_sum(Y: np.ndarray, subsets: np.ndarray, bias=None) -> np.ndarray:
    """Y [N,E,H], subsets [N,k] -> [N,H] sum of selected experts (+ bias)."""
    idx = np.asarray(subsets, dtype=np.intp)
    rec = np.take_along_axis(Y, idx[:, :, None], axis=1).sum(axis=1)
    if bias is not None:
        rec = rec + np.asarray(bias, dtype=np.float64)
    return rec


def subset_error(Y: np.ndarray, y_dense: np.ndarray, subsets: np.ndarray, bias=None):
    rec = subset_sum(Y, subsets, bias)
    resid = np.linalg.norm(rec - y_dense, axis=1)
    return resid, rec


def _combinations(E: int, k: int) -> np.ndarray:
    return np.array(list(itertools.combinations(range(E), k)), dtype=np.intp)


def _complements(exc: np.ndarray, E: int) -> np.ndarray:
    m = exc.shape[0]
    mask = np.ones((m, E), dtype=bool)
    mask[np.arange(m)[:, None], exc] = False
    return np.nonzero(mask)[1].reshape(m, E - exc.shape[1])


@dataclass
class OracleResult:
    layer: int
    k: int
    E: int
    n_tokens: int
    best_subsets: np.ndarray        # [N, k] expert indices
    token_residual: np.ndarray      # [N]
    token_rel: np.ndarray           # [N]
    rel_error: float                # aggregate ||residual|| / ||y_dense||
    selection_counts: np.ndarray    # [E], sums to N*k
    exact: bool
    all_experts: bool
    reconstruction: float           # 1 - rel_error
    subsets_considered: int
    y_norm: float

    def frequency(self) -> np.ndarray:
        """Selection probability per expert; sums to k."""
        return self.selection_counts.astype(np.float64) / max(1, self.n_tokens)

    def as_dict(self, include_subsets: bool = False) -> dict:
        d = {
            "layer": self.layer, "k": self.k, "E": self.E,
            "n_tokens": self.n_tokens, "rel_error": self.rel_error,
            "reconstruction": self.reconstruction, "exact": self.exact,
            "all_experts": self.all_experts,
            "subsets_considered": self.subsets_considered,
            "selection_counts": [int(c) for c in self.selection_counts],
            "frequency": [float(f) for f in self.frequency()],
            "mean_token_rel": float(np.mean(self.token_rel)),
            "max_token_rel": float(np.max(self.token_rel)),
            "y_norm": self.y_norm,
        }
        if include_subsets:
            d["best_subsets"] = self.best_subsets.tolist()
            d["token_residual"] = [float(v) for v in self.token_residual]
            d["token_rel"] = [float(v) for v in self.token_rel]
        return d


def oracle_assign(bundle: LayerBundle, h, k: int | None = None, *,
                  Y: np.ndarray | None = None, y_dense: np.ndarray | None = None,
                  max_subsets: int = DEFAULT_MAX_SUBSETS) -> OracleResult:
    """Exhaustive best-k-subset assignment for every token."""
    E = bundle.E
    k = int(E if k is None else k)
    if not 1 <= k <= E:
        raise ValueError(f"k must satisfy 1 <= k <= E (E={E}, got k={k})")
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 2 or h.shape[1] != bundle.H:
        raise ValueError(f"hidden states must be [N, {bundle.H}], got {h.shape}")

    if Y is None:
        Y = expert_outputs(bundle, h)
    if y_dense is None:
        y_dense = dense_output(bundle, h)
    bias = bundle.dense.get("down_proj.bias")

    N, _, Hout = Y.shape
    if k == E:
        subsets = np.tile(np.arange(E, dtype=np.intp), (N, 1))
        resid, _ = subset_error(Y, y_dense, subsets, bias)
        M = 1
    else:
        M = _n_choose_k(E, k)
        if M > max_subsets:
            raise ValueError(
                f"C({E},{k}) = {M:,} subsets exceeds --max-subsets {max_subsets:,}; "
                "use a larger k (closer to E) or raise the guard"
            )
        max_mem = 512 * 1024 * 1024
        if M * Hout * 8 > max_mem:
            raise ValueError(
                f"one token's subset tensor would be {M * Hout * 8 / 1048576:.0f} MiB "
                f"({M:,} subsets x {Hout} outputs); reduce k or raise the guard"
            )
        total = Y.sum(axis=1)
        if k <= E - k:
            idx = _combinations(E, k)
            subs_all = idx
        else:
            exc = _combinations(E, E - k)
            subs_all = _complements(exc, E)
        bvec = None if bias is None else np.asarray(bias, dtype=np.float64)
        # chunk tokens so peak memory stays ~max_mem instead of N*M*Hout
        chunk = max(1, int(max_mem // max(1, M * Hout * 8)))
        subsets = np.empty((N, k), dtype=np.intp)
        resid = np.empty(N, dtype=np.float64)
        for start in range(0, N, chunk):
            sl = slice(start, min(N, start + chunk))
            if k <= E - k:
                S = Y[sl][:, idx, :].sum(axis=2)
            else:
                S = total[sl][:, None, :] - Y[sl][:, exc, :].sum(axis=2)
            if bvec is not None:
                S = S + bvec[None, None, :]
            r = np.linalg.norm(S - y_dense[sl][:, None, :], axis=2)   # [n, M]
            best = r.argmin(axis=1)
            subsets[sl] = subs_all[best]
            resid[sl] = r[np.arange(r.shape[0]), best]

    norm = float(np.linalg.norm(y_dense))
    rel = float(np.sqrt(np.sum(resid ** 2)) / norm) if norm else 0.0
    counts = np.bincount(subsets.ravel(), minlength=E).astype(np.int64)
    token_rel = resid / (np.linalg.norm(y_dense, axis=1) + 1e-30)

    return OracleResult(
        layer=bundle.layer, k=k, E=E, n_tokens=N,
        best_subsets=np.asarray(subsets, dtype=np.intp),
        token_residual=resid, token_rel=token_rel,
        rel_error=rel, selection_counts=counts,
        exact=bool(k == E and rel <= 1e-6),
        all_experts=bool(k == E),
        reconstruction=1.0 - rel,
        subsets_considered=int(M),
        y_norm=norm,
    )


def _n_choose_k(n: int, k: int) -> int:
    k = min(k, n - k)
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


# --------------------------------------------------------------------------- #
# exact-reconstruction proof
# --------------------------------------------------------------------------- #

def load_dense_layer(src_dir, layer: int) -> dict:
    """Load one dense layer's canonical MLP tensors from a source checkpoint.

    Detection is `archmap`-based, so the source may use any supported naming
    convention (``model.layers``, ``transformer.h``, ``encoder.block``, ...).
    """
    src = os.path.abspath(str(src_dir))
    files, ordered, shards = surgery.discover(src)
    names = [n for f in files for n in ordered[f]]
    try:
        adapter = archmap.detect(names).adapter
        info = archmap.scan(files, ordered, shards, adapter)
    except archmap.DetectionError as exc:
        raise ValueError(str(exc)) from None
    if int(layer) not in info:
        raise ValueError(f"{src}: no dense MLP tensors for layer {layer}")
    return archmap.load_canonical(info[int(layer)], shards, adapter)


def prove_dir(src_dir, source_dir=None, tokens: int = 64, seed: int = 0,
              layers=None) -> list:
    """Sum-of-experts vs dense FFN, per layer.

    With `source_dir`, also compares against the *original* dense weights (the
    conversion is a permutation of intermediate units, so the function must match).
    """
    src = os.path.abspath(str(src_dir))
    cfg = _read_config(src)
    if layers is not None:
        layer_ids = [int(x) for x in layers]
    else:
        table, _, _, _ = layers_mod.scan_dir(src)
        layer_ids = sorted(k for k, v in table.items() if v.has_experts)
        if not layer_ids:
            n_layers = int(cfg.get("num_hidden_layers") or 0)
            layer_ids = list(range(n_layers or 1))
    rng = np.random.default_rng(int(seed))
    rows = []
    for layer in layer_ids:
        bundle = load_layer(src, layer)
        h = rng.normal(0.0, 1.0, size=(int(tokens), bundle.H))
        y_sum = refmlp.sum_experts(bundle.experts, h, act=bundle.act, gate=bundle.gate)
        bias = bundle.dense.get("down_proj.bias")
        if bias is not None:
            y_sum = y_sum + np.asarray(bias, dtype=np.float64)
        y_rebuilt = dense_output(bundle, h)
        row = {
            "layer": layer,
            "k": bundle.k, "E": bundle.E,
            "max_abs_vs_reassembled": refmlp.max_abs(y_sum, y_rebuilt),
            "rel_vs_reassembled": refmlp.rel_l2(y_sum, y_rebuilt),
        }
        if source_dir:
            dense_w = load_dense_layer(source_dir, layer)
            act_src = _read_config(os.path.abspath(str(source_dir))).get("hidden_act") \
                or bundle.act
            y_src = refmlp.mlp_forward(dense_w, h, act=str(act_src))
            row["max_abs_vs_source"] = refmlp.max_abs(y_sum, y_src)
            row["rel_vs_source"] = refmlp.rel_l2(y_sum, y_src)
        rows.append(row)
    return rows


def format_prove(rows: list) -> str:
    lines = ["Exact-reconstruction proof (sum of all E experts vs dense FFN):"]
    worst = 0.0
    for r in rows:
        worst = max(worst, r["max_abs_vs_reassembled"])
        extra = ""
        if "max_abs_vs_source" in r:
            worst = max(worst, r["max_abs_vs_source"])
            extra = (f"  vs source: max|diff| {r['max_abs_vs_source']:.3e}"
                     f"  rel {r['rel_vs_source']:.3e}")
        lines.append(
            f"  layer {r['layer']:<3} E={r['E']} k={r['k']}  "
            f"max|diff| {r['max_abs_vs_reassembled']:.3e}  "
            f"rel {r['rel_vs_reassembled']:.3e}{extra}"
        )
    lines.append(f"  worst max|diff|: {worst:.3e}  "
                 f"({'PASS' if worst <= 1e-5 else 'FAIL'} at 1e-5)")
    return "\n".join(lines)

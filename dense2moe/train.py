"""Real (torch) training for a converted MoE layer: router, scales, experts.

`oracle.py` shows the *floor* of a k-of-E split and `router_fit.py` fits a
router in closed form.  Neither can recover quality after `squeeze` cuts `k`:
that needs gradients through the actual expert outputs.  This module is that
missing step, and it is layer-local on purpose - training layer N reads one
layer's experts plus cached hidden states, never the whole model.

Entry point
-----------
    python -m dense2moe.train --dir <moe_dir> --mode router --hidden-dir acts -k 2

Modes
-----
``router`` (default, cheap)
    Only ``mlp.gate.weight`` (and, with ``--expert-scales``, one scalar per
    expert) is trained.  Experts stay frozen.  Per batch the dense teacher's FFN
    output is the target; the loss is

        L = ce * CE(q || softmax(logits))
          + l2 * ||y_hat - y||^2 / ||y||^2
          + lb * E * sum_e f_e * P_e        (Switch-style load balance)
          + z  * mean(logsumexp(logits)^2)   (z-loss / logit drift)

    ``q`` is a per-token expert-selection distribution from **greedy matching
    pursuit** on the real expert outputs: pick the expert that most reduces the
    residual, subtract it, repeat k times, then q = membership / k.  That is the
    cheap cousin of `oracle.py`'s exhaustive C(E,k) search and it reproduces the
    oracle subsets in the common case.  Works with frozen experts and any
    ``k < E``.

``router+scale``
    Closed-form least-squares warm start for the per-expert output scales
    (``min ||sum_e s_e y_e - y||^2``), then the same router training with the
    scales still trainable.

``experts``
    Unfreezes the expert weights as well.  Gradient accumulation, cosine LR,
    gradient clipping, periodic held-out eval, checkpoint/resume.  AMP is off by
    default (``--amp`` only on CUDA).  Micro-batch 1 + ``--layers`` keeps an 8 GB
    card usable; ``--full`` trains every layer jointly and refuses with a clear
    message when the estimated footprint does not fit.

Routing convention (why k=E is exact)
-------------------------------------
The tool's exact-reconstruction proof is "sum of all E experts, weight 1.0 per
expert, no softmax renormalisation".  To keep that state *at initialisation*
while still training a real router, the default ``--route-norm sum-k`` uses

    w_e = softmax(top-k logits)_e * k        (sum_e w_e = k)

At ``k = E`` with the converted model's all-ones router (``router_mode=none``)
the softmax is uniform, so every weight is exactly 1.0 and the MoE reproduces
the dense FFN bit for bit.  ``--route-norm softmax`` gives the HF Mixtral
convention (weights sum to 1) and breaks that invariant by construction.

Data
----
``--hidden-dir DIR``  per-layer cached activations ``layerN.npy|.npz`` - the
                     same convention as `auto.py`; the recommended path.
``--hidden FILE``     one .npy/.npz for the single layer being trained.
``--tokens FILE.npy`` pre-tokenized token ids; converted to hidden states with
                     the checkpoint's embedding matrix (see the proxy note).
``--text-corpus FILE`` text -> ids via a small pure-Python ``tokenizer.json``
                     reader (`tokenizer_lite.py`), then the same embedding proxy.

Embedding proxy: with ``--tokens``/``--text-corpus`` the hidden state for a token
is its input-embedding row.  That is the *model* input, not the layer-N MLP
input, so it is a warm start / smoke test, not a substitute for cached
activations.  A warning is printed whenever the proxy is used.

Checkpoints
-----------
``--out PATH`` (default ``fmoe_train.pt``) holds model state, optimizer state,
step, history and per-layer geometry, so ``--resume`` continues exactly and
``load_model_from_checkpoint`` rebuilds a model without the source directory.
``--export-dir DIR`` additionally writes ``fmoe_trained.layerN.safetensors``:
only the trained tensors, under their original HF names, plus a manifest.
Per-expert scales are folded into ``down_proj`` (exact for the last linear
layer) so the runtime needs no extra convention.  Router bias, if trained, cannot
be stored in ``mlp.gate.weight``; export drops it and says so.

Known gaps
----------
No distributed/expert-parallel training, no flash-attention, no cross-layer
backprop (attention is not run - each layer trains on its own cached inputs),
CPU throughput is small (tens of steps/second on toy models, far less on real
ones), and the router loss is a proxy for end-task quality, not a guarantee.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from . import auto, layers as layers_mod, oracle, st_io, surgery
from . import tokenizer_lite

try:  # torch is optional for the rest of dense2moe; import must never break it
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised by the no-torch test path
    torch = None
    nn = None
    F = None

MODES = ("router", "router+scale", "experts")
ROUTE_NORMS = ("sum-k", "softmax")
ROUTER_INITS = ("checkpoint", "random", "uniform")
DEFAULT_OUT = "fmoe_train.pt"


class TrainingError(RuntimeError):
    """Raised for unsupported configurations and broken invariants."""


def _require_torch():
    if torch is None:  # pragma: no cover - depends on the environment
        raise TrainingError(
            "PyTorch is required for training but is not installed. "
            "Install the CPU wheel with:\n"
            "  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "(or `pip install torch` for a CUDA build). numpy-only commands "
            "(oracle, fit, squeeze, allocate, pack, place) keep working without it."
        )
    return torch


def _device(name: str):
    t = _require_torch()
    name = str(name or "cpu").lower()
    if name == "auto":
        name = "cuda" if t.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not t.cuda.is_available():
        raise TrainingError(
            f"--device {name}: CUDA is not available in this torch build "
            f"({t.__version__}); use --device cpu or install a CUDA wheel"
        )
    return t.device(name)


def _act(name: str):
    a = str(name or "silu").lower()
    if a in ("silu", "swish"):
        return lambda x: F.silu(x)
    if a == "gelu":
        return lambda x: F.gelu(x)
    if a in ("gelu_pytorch_tanh", "gelu_new"):
        return lambda x: F.gelu(x, approximate="tanh")
    if a == "relu":
        return lambda x: F.relu(x)
    if a == "tanh":
        return lambda x: torch.tanh(x)
    raise TrainingError(
        f"unsupported activation {name!r}; train.py supports silu, gelu, "
        "gelu_pytorch_tanh, relu, tanh"
    )


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

if torch is not None:

    class ExpertMLP(nn.Module):
        """One expert's MLP, weights copied from the converted checkpoint."""

        def __init__(self, weights: dict, act: str, gate: bool, dtype=None):
            super().__init__()
            dtype = dtype or torch.float32
            self.act_name = act
            self.has_gate = bool(gate)
            self.act = _act(act)

            def param(name):
                arr = np.ascontiguousarray(np.asarray(weights[name], dtype=np.float32))
                # torch.tensor() copies; torch.from_numpy() would alias the
                # checkpoint arrays and let an optimizer step mutate the bundle
                return nn.Parameter(torch.tensor(arr, dtype=dtype))

            def opt_param(name):
                if name not in weights:
                    return None
                return param(name)

            self.up = param("up_proj.weight")
            self.gate_w = param("gate_proj.weight") if self.has_gate else None
            self.down = param("down_proj.weight")
            self.up_b = opt_param("up_proj.bias")
            self.gate_b = opt_param("gate_proj.bias") if self.has_gate else None
            self.down_b = opt_param("down_proj.bias")

        def forward(self, h):
            u = F.linear(h, self.up, self.up_b)
            if self.has_gate:
                g = F.linear(h, self.gate_w, self.gate_b)
                x = self.act(g) * u
            else:
                x = self.act(u)
            return F.linear(x, self.down, self.down_b)

    class MoeLayer(nn.Module):
        """A Mixtral-style MoE FFN block with a trainable router and scales."""

        def __init__(self, *, E, k, H, C, has_gate, act, route_norm="sum-k",
                     expert_scales=False, router_bias=False, down_bias=None,
                     dtype=None):
            super().__init__()
            dtype = dtype or torch.float32
            self.E = int(E)
            self.k = int(k)
            self.H = int(H)
            self.C = int(C)
            self.Hout = int(H)
            self.has_gate = bool(has_gate)
            self.act_name = str(act)
            self.route_norm = str(route_norm)
            self.use_scales = bool(expert_scales)
            self.router_bias = bool(router_bias)

            self.router = nn.Linear(self.H, self.E, bias=self.router_bias, dtype=dtype)
            self.experts = nn.ModuleList()
            if self.use_scales:
                self.scales = nn.Parameter(torch.ones(self.E, dtype=dtype))
            else:
                self.register_parameter("scales", None)
            if down_bias is not None:
                self.register_buffer(
                    "down_bias",
                    torch.tensor(np.asarray(down_bias, np.float32), dtype=dtype),
                )
            else:
                self.register_buffer("down_bias", None)

        # ---- construction ------------------------------------------- #

        @classmethod
        def load(cls, bundle, *, k=None, route_norm="sum-k", expert_scales=False,
                 router_bias=False, router_init="checkpoint", seed=0,
                 dtype=None):
            t = _require_torch()
            if k is not None and not 1 <= int(k) <= int(bundle.E):
                raise TrainingError(
                    f"k must satisfy 1 <= k <= E (E={bundle.E}, got k={k})"
                )
            model = cls(E=bundle.E, k=bundle.k if k is None else k, H=bundle.H,
                        C=bundle.C, has_gate=bundle.gate, act=bundle.act,
                        route_norm=route_norm, expert_scales=expert_scales,
                        router_bias=router_bias,
                        down_bias=bundle.dense.get("down_proj.bias"), dtype=dtype)
            with t.no_grad():
                for w in bundle.experts:
                    model.experts.append(ExpertMLP(w, bundle.act, bundle.gate, dtype=dtype))
                if router_init == "checkpoint" and bundle.router is not None:
                    r = np.asarray(bundle.router, dtype=np.float32)
                    if r.shape != (bundle.E, bundle.H):
                        raise TrainingError(
                            f"router tensor has shape {r.shape}, expected "
                            f"({bundle.E}, {bundle.H})"
                        )
                    model.router.weight.copy_(t.from_numpy(r).to(dtype=model.router.weight.dtype))
                elif router_init == "uniform":
                    model.router.weight.fill_(1.0)
                elif router_init == "random":
                    g = np.random.default_rng(int(seed)).normal(
                        0.0, 1.0 / math.sqrt(max(1, bundle.H)), (bundle.E, bundle.H)
                    ).astype(np.float32)
                    model.router.weight.copy_(
                        t.from_numpy(g).to(dtype=model.router.weight.dtype)
                    )
                elif router_init == "checkpoint":
                    # no router tensor in the checkpoint: uniform is the only
                    # initialisation that keeps the exact-reconstruction state
                    model.router.weight.fill_(1.0)
                else:
                    raise TrainingError(
                        f"unknown --router-init {router_init!r}; "
                        f"choose from {ROUTER_INITS}"
                    )
                if model.router.bias is not None:
                    model.router.bias.zero_()
            return model

        @classmethod
        def from_state(cls, state: dict, meta: dict, dtype=None):
            """Rebuild a model from a checkpoint state dict (no source dir)."""
            t = _require_torch()
            E, k, H, C = int(meta["E"]), int(meta["k"]), int(meta["H"]), int(meta["C"])
            model = cls(E=E, k=k, H=H, C=C, has_gate=bool(meta["has_gate"]),
                        act=str(meta["act"]), route_norm=str(meta.get("route_norm", "sum-k")),
                        expert_scales=bool(meta.get("expert_scales", False)),
                        router_bias=bool(meta.get("router_bias", False)),
                        down_bias=None, dtype=dtype)
            # experts must exist before load_state_dict
            for e in range(E):
                w = {
                    "up_proj.weight": np.zeros((C, H), np.float32),
                    "down_proj.weight": np.zeros((H, C), np.float32),
                }
                if model.has_gate:
                    w["gate_proj.weight"] = np.zeros((C, H), np.float32)
                model.experts.append(ExpertMLP(w, model.act_name, model.has_gate, dtype=dtype))
            missing, unexpected = model.load_state_dict(state, strict=False)
            allowed = {"down_bias"}
            hard_missing = [m for m in missing if not m.startswith("down_bias")]
            if hard_missing or [u for u in unexpected if u not in allowed]:
                raise TrainingError(
                    f"checkpoint does not match the rebuilt model: missing "
                    f"{hard_missing}, unexpected {unexpected}"
                )
            if meta.get("down_bias") is not None:
                model.down_bias = t.from_numpy(
                    np.asarray(meta["down_bias"], np.float32)
                )
            return model

        # ---- routing ------------------------------------------------ #

        def route(self, logits, k=None):
            t = _require_torch()
            k = self.k if k is None else int(k)
            if not 1 <= k <= self.E:
                raise TrainingError(f"k must satisfy 1 <= k <= E (E={self.E}, got k={k})")
            p = F.softmax(logits, dim=-1)                    # [n, E]
            n = logits.shape[0]
            if k >= self.E:
                idx = t.arange(self.E, device=logits.device).expand(n, self.E)
                w = p * (float(self.E) if self.route_norm == "sum-k" else 1.0)
                return w, idx
            top_v, top_i = p.topk(k, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if self.route_norm == "sum-k":
                top_v = top_v * float(k)
            w = t.zeros_like(p).scatter(1, top_i, top_v)
            return w, top_i

        def scale_vec(self):
            if self.scales is None:
                return None
            return self.scales

        def all_expert_outputs(self, h):
            """[n, E, Hout] raw expert outputs (no routing weights)."""
            t = _require_torch()
            outs = [exp(h) for exp in self.experts]
            return t.stack(outs, dim=1)

        def combine(self, Y, w):
            """[n,E,Hout] x [n,E] -> [n,Hout], applying scales and shared bias."""
            s = self.scale_vec()
            if s is not None:
                Y = Y * s.view(1, -1, 1)
            out = (Y * w.unsqueeze(-1)).sum(dim=1)
            if self.down_bias is not None:
                out = out + self.down_bias
            return out

        def forward(self, h, k=None, *, expert_grad=True):
            t = _require_torch()
            k = self.k if k is None else int(k)
            logits = self.router(h)
            w, idx = self.route(logits, k)
            if expert_grad:
                out = h.new_zeros((h.shape[0], self.Hout))
                w_sel = w.gather(1, idx)                # [n, k]
                for e, exp in enumerate(self.experts):
                    hit = (idx == e)                       # [n, k]
                    sel = hit.any(dim=1)
                    if not bool(sel.any()):
                        continue
                    wsel = (w_sel * hit.to(w_sel.dtype)).sum(dim=1)
                    if self.scales is not None:
                        wsel = wsel * self.scales[e]
                    y = exp(h[sel])
                    out = out.index_add(0, sel.nonzero(as_tuple=True)[0],
                                        wsel[sel].unsqueeze(1) * y)
                if self.down_bias is not None:
                    out = out + self.down_bias
            else:
                with t.no_grad():
                    Y = self.all_expert_outputs(h)
                out = self.combine(Y, w)
            return out

        # ---- parameter groups --------------------------------------- #

        def trainable(self, mode: str):
            if mode not in MODES:
                raise TrainingError(f"unknown mode {mode!r}; choose from {MODES}")
            router = list(self.router.parameters())
            if self.scales is not None:
                router.append(self.scales)
            if mode == "experts":
                experts = [p for exp in self.experts for p in exp.parameters()]
                return [{"params": router, "name": "router"},
                        {"params": experts, "name": "experts"}]
            return [{"params": router, "name": "router"}]

        def meta(self):
            m = {
                "E": self.E, "k": self.k, "H": self.H, "C": self.C,
                "has_gate": self.has_gate, "act": self.act_name,
                "route_norm": self.route_norm, "expert_scales": self.use_scales,
                "router_bias": self.router_bias,
            }
            if self.down_bias is not None:
                m["down_bias"] = self.down_bias.detach().cpu().numpy()
            return m

else:  # pragma: no cover - torch missing

    class ExpertMLP:  # type: ignore[no-redef]
        pass

    class MoeLayer:  # type: ignore[no-redef]
        pass


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #

def greedy_targets(Y, y, k: int) -> "torch.Tensor":
    """Per-token expert-selection distribution from greedy matching pursuit.

    Y [n, E, Hout], y [n, Hout] -> q [n, E], non-negative, rows sum to 1.
    At k = E every expert is selected once, so q is uniform.
    """
    t = _require_torch()
    n, E, _ = Y.shape
    if k >= E:
        return t.full((n, E), 1.0 / E, dtype=Y.dtype, device=Y.device)
    resid = y.clone()
    q = t.zeros((n, E), dtype=Y.dtype, device=Y.device)
    chosen = t.zeros((n, E), dtype=t.bool, device=Y.device)
    rows = t.arange(n, device=Y.device)
    big = t.finfo(Y.dtype).max
    for _ in range(int(k)):
        d = ((resid.unsqueeze(1) - Y) ** 2).sum(dim=-1)      # [n, E]
        d = d.masked_fill(chosen, big)
        e = d.argmin(dim=-1)
        q[rows, e] = 1.0
        chosen[rows, e] = True
        resid = resid - Y[rows, e]
    return q / float(k)


def aux_losses(logits, idx, k: int, E: int):
    """Switch-style load balance + z-loss.

    ``lb = E * sum_e f_e * P_e`` with f the routing frequency (rows sum to 1) and
    P the mean router probability.  lb = 1 for a perfectly uniform router and
    approaches E for a fully collapsed one, so it is a *relative* penalty, not a
    quantity that goes to zero.
    """
    t = _require_torch()
    n = logits.shape[0]
    p = F.softmax(logits, dim=-1)
    counts = t.bincount(idx.reshape(-1), minlength=E).to(logits.dtype)
    f = counts / max(1, n * int(k))
    lb = float(E) * (f.detach() * p.mean(dim=0)).sum()
    z = t.logsumexp(logits, dim=-1).pow(2).mean()
    return lb, z


def _rel_l2(y_hat, y) -> float:
    num = float((y_hat.detach() - y.detach()).pow(2).sum())
    den = float(y.detach().pow(2).sum())
    return math.sqrt(num / den) if den > 0 else 0.0


@dataclass
class TrainConfig:
    mode: str = "router"
    k: int | None = None
    steps: int = 200
    batch_size: int = 8
    accum: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0
    ce_weight: float = 1.0
    l2_weight: float = 1.0
    lb_weight: float = 0.01
    z_weight: float = 1e-3
    clip: float = 1.0
    warmup_frac: float = 0.03
    min_lr_ratio: float = 0.1
    val_frac: float = 0.1
    eval_every: int = 50
    seed: int = 0
    device: str = "cpu"
    amp: bool = False
    expert_scales: bool = False
    router_bias: bool = False
    route_norm: str = "sum-k"
    router_init: str = "checkpoint"
    allow_nonidentity: bool = False
    identity_check: bool = True
    max_tokens: int = 100_000
    fp64_check: bool = True

    def validate(self):
        if self.mode not in MODES:
            raise TrainingError(f"--mode must be one of {MODES} (got {self.mode!r})")
        if self.route_norm not in ROUTE_NORMS:
            raise TrainingError(
                f"--route-norm must be one of {ROUTE_NORMS} (got {self.route_norm!r})"
            )
        if self.router_init not in ROUTER_INITS:
            raise TrainingError(
                f"--router-init must be one of {ROUTER_INITS} (got {self.router_init!r})"
            )
        if self.mode == "router+scale":
            self.expert_scales = True
        if self.amp and str(self.device).lower().startswith("cpu"):
            raise TrainingError(
                "--amp requires a CUDA device; AMP is off by default and the CPU "
                "path is fp32. Drop --amp or pass --device cuda."
            )
        if self.steps < 0:
            raise TrainingError("--steps must be >= 0")
        if self.batch_size < 1:
            raise TrainingError("--batch-size must be >= 1")
        if self.accum < 1:
            raise TrainingError("--accum must be >= 1")
        if not 0.0 <= self.val_frac < 1.0:
            raise TrainingError("--val-frac must be in [0, 1)")
        return self


@dataclass
class TrainResult:
    layer: int
    mode: str
    k: int
    E: int
    H: int
    C: int
    steps: int
    history: list = field(default_factory=list)
    identity_max_abs: float | None = None
    identity_after_warmstart: float | None = None
    n_train: int = 0
    n_val: int = 0
    seconds: float = 0.0
    checkpoint: str | None = None
    export_dir: str | None = None
    final: dict = field(default_factory=dict)
    data_source: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["sample_curve"] = [
            {"step": h["step"], "loss": h["loss"]}
            for h in self.history if "loss" in h
        ]
        return d


# --------------------------------------------------------------------------- #
# model helpers
# --------------------------------------------------------------------------- #

def build_layer(bundle, cfg: TrainConfig, *, k=None):
    _require_torch()
    k = bundle.k if k is None and cfg.k is None else (cfg.k if k is None else k)
    return MoeLayer.load(
        bundle, k=int(k), route_norm=cfg.route_norm,
        expert_scales=bool(cfg.expert_scales), router_bias=bool(cfg.router_bias),
        router_init=cfg.router_init, seed=cfg.seed,
    )


def identity_max_abs(model, h_np, y_ref_np, *, k=None) -> float:
    """Max |MoE(h) - dense(h)| in float64 for the exactness invariant.

    Runs on a float64 copy of the layer so the number is about the algebra, not
    about fp32 accumulation.  The layer is restored to its original dtype.
    """
    t = _require_torch()
    k = (model.k if k is None else int(k))
    dev = next(model.parameters()).device
    h = t.as_tensor(np.asarray(h_np, dtype=np.float64), device=dev)
    ref = np.asarray(y_ref_np, dtype=np.float64)
    was = next(model.parameters()).dtype
    model.double()
    try:
        with t.no_grad():
            out = model(h, k=k, expert_grad=False)
        diff = float(np.max(np.abs(out.detach().cpu().numpy() - ref))) if ref.size else 0.0
    finally:
        model.to(was)
    return diff


def _check_identity(model, h_np, y_ref_np, cfg: TrainConfig, *, layer: int,
                    when: str = "step 0") -> float | None:
    if not cfg.identity_check or model.k != model.E:
        return None
    diff = identity_max_abs(model, h_np, y_ref_np, k=model.k)
    if diff >= 1e-5:
        msg = (
            f"layer {layer}: {when} is not the exact-reconstruction state "
            f"(max |MoE - dense| = {diff:.3e} >= 1e-5). k=E requires a uniform "
            "(all-ones) router and unit scales; --router-init=random breaks it. "
            "Use --route-norm sum-k, --router-init checkpoint, or pass "
            "--allow-nonidentity if you really want to train from here."
        )
        if not cfg.allow_nonidentity:
            raise TrainingError(msg)
        print(f"[warn] {msg}", file=sys.stderr)
    return diff


def warm_start_scales(model, h, y, *, k: int | None = None, ridge: float = 1e-8) -> dict:
    """Closed-form least squares for per-expert output scales.

    Solves ``min_s || sum_e s_e y_e - y ||^2`` over the training tokens (all E
    experts, no routing), which is the low-cost sanity start for
    ``--mode router+scale``.  Returns diagnostics.
    """
    t = _require_torch()
    if model.scales is None:
        raise TrainingError("warm_start_scales needs --expert-scales")
    outs = []
    with t.no_grad():
        for start in range(0, h.shape[0], 4096):
            outs.append(model.all_expert_outputs(h[start:start + 4096]).double())
        Y = t.cat(outs, dim=0).double()            # [N, E, Hout]
        y64 = y.double()
        bias = None if model.down_bias is None else model.down_bias.double()
        # the shared down bias is added once after the sum, so it is not a
        # scale target; subtract it before the least-squares solve
        target = y64 if bias is None else y64 - bias.view(1, -1)

        def rel_sum(scales):
            rec = (Y * scales.view(1, -1, 1)).sum(dim=1)
            if bias is not None:
                rec = rec + bias
            return _rel_l2(rec, y64)

        # normal equations per output channel: A [E,E], b [E] (bias-free is
        # fine: the shared down bias is a constant, not a scale target)
        A = t.einsum("neh,ngh->eg", Y, Y)          # [E, E]
        b = t.einsum("neh,nh->e", Y, target)       # [E]
        A = A + ridge * t.eye(A.shape[0], dtype=A.dtype)
        try:
            s = t.linalg.solve(A, b)
        except Exception:  # noqa: BLE001 - singular normal equations
            s = t.linalg.lstsq(A, b).solution
        before = rel_sum(t.ones_like(s))
        model.scales.data.copy_(s.to(model.scales.dtype))
        after = rel_sum(s)
    neg = int((s < 0).sum())
    return {
        "scales": [float(v) for v in s.cpu()],
        "rel_before": float(before),
        "rel_after": float(after),
        "negative": neg,
    }


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def _read_hidden_file(path) -> np.ndarray:
    if str(path).endswith(".npz"):
        with np.load(str(path)) as z:
            key = "h" if "h" in z.files else z.files[0]
            return np.asarray(z[key])
    return np.asarray(np.load(str(path)))


def _warn(msg: str):
    print(f"[warn] {msg}", file=sys.stderr)


def _embedding_tensor(src_dir):
    """Find the token embedding matrix name + shard in a checkpoint."""
    files, ordered, shards = surgery.discover(src_dir)
    candidates = ("embed_tokens.weight", "wte.weight", "word_embeddings.weight")
    for f in files:
        for name in ordered[f]:
            for cand in candidates:
                if name == cand or name.endswith("." + cand):
                    return name, shards[f], shards[f].shape(name), f
    raise TrainingError(
        f"{src_dir}: no token embedding tensor (looked for "
        f"{', '.join(candidates)}); use --hidden-dir instead"
    )


def _read_rows(shard, name: str, ids) -> np.ndarray:
    dtype, shape, (start, _end) = shard.meta[name]
    row_items = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    itemsize = st_io.dtype_itemsize(dtype)
    row_bytes = row_items * itemsize
    out = np.empty((len(ids), row_items), dtype=np.float32)
    with open(shard.path, "rb") as f:
        for i, row in enumerate(np.asarray(ids, dtype=np.int64)):
            f.seek(shard.data_start + start + int(row) * row_bytes)
            buf = f.read(row_bytes)
            if dtype == "BF16":
                arr = st_io.bf16_bytes_to_f32(buf)
            else:
                arr = np.frombuffer(buf, dtype=st_io.ST_TO_NP[dtype])
            out[i] = np.asarray(arr, dtype=np.float32).reshape(-1)
    return out


def tokens_to_hidden(src_dir, ids, hidden_size: int, *, max_tokens=None) -> np.ndarray:
    """Embedding proxy: one hidden state per token id, read row-by-row."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    if max_tokens is not None and ids.size > int(max_tokens):
        ids = ids[: int(max_tokens)]
    if ids.size == 0:
        raise TrainingError("no tokens produced; is the corpus/token array empty?")
    name, shard, shape, _f = _embedding_tensor(src_dir)
    if len(shape) != 2:
        raise TrainingError(f"{name}: expected a 2-D embedding matrix, got {shape}")
    vocab, H = int(shape[0]), int(shape[1])
    if H != int(hidden_size):
        raise TrainingError(
            f"embedding width {H} does not match the layer hidden size "
            f"{hidden_size}; this checkpoint's token embeddings cannot proxy "
            "layer inputs"
        )
    bad = ids[(ids < 0) | (ids >= vocab)]
    if bad.size:
        raise TrainingError(
            f"{bad.size} token id(s) outside embedding vocab [0, {vocab}); "
            f"first: {bad[:5].tolist()}"
        )
    _warn(
        "using an EMBEDDING PROXY for hidden states: each token's input "
        "embedding stands in for the layer's MLP input. Use --hidden-dir with "
        "real cached activations for fidelity."
    )
    return _read_rows(shard, name, ids)


def resolve_hidden(args, layer: int, hidden_size: int) -> tuple:
    """Return (h [N,H], source description) for one layer."""
    if args.hidden:
        path = str(args.hidden)
        h = np.asarray(_read_hidden_file(path))
        src = os.path.abspath(path)
    elif args.hidden_dir:
        path = auto.hidden_path(args.hidden_dir, layer)
        if path is None:
            raise TrainingError(
                f"layer {layer}: no layer{layer}.npy/.npz in "
                f"{os.path.abspath(args.hidden_dir)}"
            )
        h = np.asarray(_read_hidden_file(path))
        src = os.path.abspath(path)
    elif args.tokens:
        ids = np.load(str(args.tokens))
        h = tokens_to_hidden(args.dir, ids, hidden_size,
                             max_tokens=args.max_tokens)
        src = f"{os.path.abspath(args.tokens)} (embedding proxy)"
    elif args.text_corpus:
        tok = tokenizer_lite.load_tokenizer(
            args.tokenizer or args.dir
        )
        with open(str(args.text_corpus), "r", encoding="utf-8") as f:
            text = f.read()
        ids = tok.encode(text)
        if not ids:
            raise TrainingError(f"{args.text_corpus}: no tokens produced")
        h = tokens_to_hidden(args.dir, ids, hidden_size,
                             max_tokens=args.max_tokens)
        src = f"{os.path.abspath(args.text_corpus)} ({tok!r}, embedding proxy)"
    else:
        raise TrainingError(
            "no training data: pass --hidden-dir (recommended), --hidden, "
            "--tokens (npy of token ids) or --text-corpus"
        )
    h = np.asarray(h, dtype=np.float32)
    if h.ndim != 2 or h.shape[1] != int(hidden_size):
        raise TrainingError(
            f"hidden states for layer {layer} must be [N, {hidden_size}], got {h.shape}"
        )
    if h.shape[0] < 2:
        raise TrainingError(f"need at least 2 tokens to train, got {h.shape[0]}")
    return h, src


# --------------------------------------------------------------------------- #
# checkpoint I/O
# --------------------------------------------------------------------------- #

def save_checkpoint(path, models: dict, cfg: TrainConfig, step: int, history: list,
                    extra: dict | None = None) -> str:
    t = _require_torch()
    payload = {
        "format": "fmoe-train-v1",
        "torch_version": t.__version__,
        "config": asdict(cfg),
        "step": int(step),
        "history": history,
        "layers": {str(k): {n: v.detach().cpu() for n, v in m.state_dict().items()}
                   for k, m in models.items()},
        "layer_meta": {str(k): m.meta() for k, m in models.items()},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        payload.update(extra)
    path = str(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    t.save(payload, path)
    return path


def load_checkpoint(path) -> dict:
    t = _require_torch()
    ckpt = t.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "fmoe-train-v1":
        raise TrainingError(f"{path}: not an fmoe-train-v1 checkpoint")
    return ckpt


def load_model_from_checkpoint(ckpt: dict, layer: int, *, dtype=None):
    t = _require_torch()
    key = str(int(layer))
    if key not in ckpt.get("layers", {}):
        raise TrainingError(
            f"checkpoint has no layer {layer}; layers: {sorted(ckpt.get('layers', {}))}"
        )
    state = ckpt["layers"][key]
    meta = ckpt["layer_meta"][key]
    model = MoeLayer.from_state(state, meta, dtype=dtype)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# the training loop
# --------------------------------------------------------------------------- #

def _load_bundle(src, layer: int, teacher_dir=None):
    """Load one layer; optionally take the regression target from a teacher dir.

    After ``fmoe fold`` the layer's own experts only approximate the dense FFN,
    so ``bundle.dense`` (the sum of those experts) is the wrong target.  Passing
    the pre-fold directory as ``--teacher-dir`` keeps the true dense FFN as the
    distillation target while the student keeps its K folded experts.
    """
    bundle = oracle.load_layer(src, layer)
    if teacher_dir:
        teacher = oracle.load_layer(teacher_dir, layer)
        bundle.dense = teacher.dense
        del teacher
    return bundle


def _prepare_targets(bundle, h_np, *, chunk=4096) -> "torch.Tensor":
    t = _require_torch()
    out = t.empty((h_np.shape[0], bundle.H), dtype=t.float32)
    for start in range(0, h_np.shape[0], chunk):
        sl = slice(start, min(h_np.shape[0], start + chunk))
        y = oracle.dense_output(bundle, h_np[sl].astype(np.float64))
        out[sl] = t.from_numpy(np.asarray(y, dtype=np.float32))
    return out


def _batch_losses(model, hb, yb, cfg: TrainConfig):
    """Loss and its components for one micro-batch (both modes)."""
    t = _require_torch()
    k = model.k
    logits = model.router(hb)
    w, idx = model.route(logits, k)
    Y = None
    if cfg.mode == "experts":
        out = model(hb, k=k, expert_grad=True)
        if cfg.ce_weight != 0.0:
            with t.no_grad():
                Y = model.all_expert_outputs(hb.detach())
    else:
        # experts frozen: one no-grad dense-equivalent pass, reused for the
        # greedy selection targets and for the reconstruction
        with t.no_grad():
            Y = model.all_expert_outputs(hb)
        out = model.combine(Y, w)
    l2 = (out - yb).pow(2).sum() / yb.pow(2).sum().clamp_min(1e-12)
    lb, z = aux_losses(logits, idx, k, model.E)
    if cfg.ce_weight != 0.0 and Y is not None:
        q = greedy_targets(Y, yb, k)
        p = t.log(F.softmax(logits, dim=-1).clamp_min(1e-12))
        ce = -(q * p).sum(dim=1).mean()
    else:
        ce = t.zeros((), device=hb.device)
    loss = (cfg.ce_weight * ce + cfg.l2_weight * l2
            + cfg.lb_weight * lb + cfg.z_weight * z)
    return loss, {"l2": l2, "ce": ce, "lb": lb, "z": z}


def train_layer(bundle, h_np, cfg: TrainConfig, *, layer: int | None = None,
                out=None, resume=None, save_every: int = 0,
                export_dir=None, log=print) -> TrainResult:
    """Train one layer. Returns a TrainResult with the full loss history."""
    t = _require_torch()
    cfg.validate()
    layer = int(bundle.layer if layer is None else layer)
    started = time.time()
    torch.manual_seed(int(cfg.seed))
    rng = np.random.default_rng(int(cfg.seed))
    device = _device(cfg.device)

    h_np = np.ascontiguousarray(np.asarray(h_np, dtype=np.float32))
    if h_np.shape[0] > cfg.max_tokens:
        pick = rng.choice(h_np.shape[0], size=int(cfg.max_tokens), replace=False)
        h_np = np.ascontiguousarray(h_np[np.sort(pick)])
        log(f"[dense2moe] layer {layer}: capped data to {cfg.max_tokens} tokens")
    N = int(h_np.shape[0])

    y_t = _prepare_targets(bundle, h_np)
    h_t = torch.from_numpy(h_np)

    # train/val split (validation is a contiguous-ish random subset)
    perm = rng.permutation(N)
    n_val = int(round(N * cfg.val_frac))
    if cfg.val_frac > 0 and n_val == 0 and N >= 4:
        n_val = max(1, N // 10)
    n_val = min(n_val, N - 2) if N > 2 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    if train_idx.size < 1:
        raise TrainingError("empty training split; lower --val-frac or add tokens")

    # ---- model ---------------------------------------------------- #
    if resume:
        ckpt = load_checkpoint(resume)
        key = str(layer)
        if key not in ckpt.get("layers", {}):
            raise TrainingError(
                f"{resume}: checkpoint has no layer {layer} "
                f"(layers: {sorted(ckpt.get('layers', {}))})"
            )
        model = load_model_from_checkpoint(ckpt, layer)
        start_step = int(ckpt.get("step", 0))
        history = list(ckpt.get("history", []))
        if start_step >= cfg.steps:
            raise TrainingError(
                f"{resume}: checkpoint is already at step {start_step} "
                f"(requested --steps {cfg.steps})"
            )
        log(f"[dense2moe] layer {layer}: resumed at step {start_step}")
    else:
        model = build_layer(bundle, cfg)
        start_step = 0
        history = []

    model.to(device)
    h_dev = h_t.to(device)
    y_dev = y_t.to(device)

    # ---- invariant at step 0 -------------------------------------- #
    identity = None
    identity_after = None
    if not resume:
        h_check = h_np[: min(64, N)].astype(np.float64)
        y_check = oracle.dense_output(bundle, h_check)
        identity = _check_identity(model, h_check, y_check, cfg, layer=layer,
                                   when="step 0")
        if identity is not None:
            log(f"[dense2moe] layer {layer}: identity max|MoE-dense| = {identity:.3e}")

    # ---- warm start scales ---------------------------------------- #
    warm = None
    if cfg.mode == "router+scale" and not resume:
        tr = torch.from_numpy(h_np[train_idx]).to(device)
        ty = y_t[torch.from_numpy(train_idx)].to(device)
        warm = warm_start_scales(model, tr, ty, k=model.k)
        log(f"[dense2moe] layer {layer}: scale warm start "
            f"rel {warm['rel_before']:.3e} -> {warm['rel_after']:.3e} "
            f"({warm['negative']} negative)")
        if model.k == model.E:
            h_check = h_np[: min(64, N)].astype(np.float64)
            y_check = oracle.dense_output(bundle, h_check)
            identity_after = identity_max_abs(model, h_check, y_check, k=model.k)
            if identity_after >= 1e-5:
                _warn(f"layer {layer}: identity after scale warm start is "
                      f"{identity_after:.3e} (least squares moved the scales)")

    # ---- optimizer ------------------------------------------------- #
    groups = model.trainable(cfg.mode)
    opt = torch.optim.AdamW(groups, lr=float(cfg.lr),
                            weight_decay=float(cfg.weight_decay))
    if resume:
        opt_state = ckpt.get("optimizer")
        if opt_state is not None:
            try:
                opt.load_state_dict(opt_state)
            except (ValueError, KeyError) as exc:
                _warn(f"could not restore optimizer state: {exc}")

    total_steps = int(cfg.steps)
    warmup = max(0, int(round(total_steps * float(cfg.warmup_frac))))

    def lr_at(step: int) -> float:
        base = float(cfg.lr)
        low = base * float(cfg.min_lr_ratio)
        if warmup > 0 and step < warmup:
            return base * float(step + 1) / float(warmup)
        span = max(1, total_steps - warmup)
        prog = min(1.0, max(0.0, (step - warmup) / span))
        return low + 0.5 * (base - low) * (1.0 + math.cos(math.pi * prog))

    amp_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16))
        if cfg.amp and device.type == "cuda"
        else (lambda: _NullCtx())
    )

    def sample_batch(source_idx):
        idx = torch.from_numpy(np.asarray(source_idx, dtype=np.int64)).to(device)
        return h_dev[idx], y_dev[idx]

    if cfg.mode != "experts":
        # keep the experts genuinely frozen (no grads, no state to checkpoint)
        for exp in model.experts:
            for p in exp.parameters():
                p.requires_grad_(False)

    train_pool = list(train_idx)
    rng.shuffle(train_pool)
    cursor = 0

    def next_batch():
        nonlocal cursor, train_pool
        need = int(cfg.batch_size)
        picks = []
        while len(picks) < need:
            if cursor >= len(train_pool):
                rng.shuffle(train_pool)
                cursor = 0
            take = min(need - len(picks), len(train_pool) - cursor)
            picks.extend(train_pool[cursor:cursor + take])
            cursor += take
        return sample_batch(picks)

    def eval_metrics(source_idx):
        if len(source_idx) == 0:
            return {}
        model.eval()
        tot = {"l2": 0.0, "ce": 0.0, "lb": 0.0, "n": 0}
        with torch.no_grad():
            for start in range(0, len(source_idx), max(1, cfg.batch_size * 4)):
                sl = np.asarray(source_idx[start:start + max(1, cfg.batch_size * 4)])
                hb, yb = sample_batch(sl)
                hb = hb.to(device)
                logits = model.router(hb)
                k = model.k
                out = model(hb, k=k, expert_grad=True)
                tot["l2"] += _rel_l2(out, yb) * sl.size
                if cfg.ce_weight > 0:
                    with torch.no_grad():
                        Y = model.all_expert_outputs(hb)
                        q = greedy_targets(Y, yb, k)
                    p = F.softmax(logits, dim=-1)
                    ce = -(q * torch.log(p.clamp_min(1e-12))).sum(dim=1).mean()
                    tot["ce"] += float(ce) * sl.size
                w, idx = model.route(logits, k)
                lb, _z = aux_losses(logits, idx, k, model.E)
                tot["lb"] += float(lb) * sl.size
                tot["n"] += sl.size
        model.train()
        n = max(1, tot["n"])
        return {"val_l2": tot["l2"] / n, "val_ce": tot["ce"] / n, "val_lb": tot["lb"] / n}

    step = start_step
    model.train()
    while step < total_steps:
        lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        accum_stats = {"loss": 0.0, "l2": 0.0, "ce": 0.0, "lb": 0.0, "z": 0.0}
        for _a in range(int(cfg.accum)):
            hb, yb = next_batch()
            with amp_ctx():
                loss, parts = _batch_losses(model, hb, yb, cfg)
            (loss / float(cfg.accum)).backward()
            accum_stats["loss"] += float(loss.detach()) / float(cfg.accum)
            for name in ("l2", "ce", "lb", "z"):
                accum_stats[name] += float(parts[name].detach()) / float(cfg.accum)

        if cfg.clip and cfg.clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], float(cfg.clip)
            )
        opt.step()
        step += 1

        entry = {"step": step, "lr": lr, **accum_stats}
        if cfg.eval_every and step % int(cfg.eval_every) == 0:
            ev = eval_metrics(val_idx)
            entry.update(ev)
            log(f"[dense2moe] layer {layer} step {step}/{total_steps} "
                f"loss {accum_stats['loss']:.4f} l2 {accum_stats['l2']:.3e} "
                f"val_l2 {ev.get('val_l2', float('nan')):.3e}")
        history.append(entry)

        if save_every and out and step % int(save_every) == 0:
            save_checkpoint(out, {layer: model}, cfg, step, history,
                            extra={"identity_max_abs": identity})
            log(f"[dense2moe] layer {layer}: checkpoint at step {step} -> {out}")

    final_eval = eval_metrics(val_idx) if len(val_idx) else {}
    if history and final_eval:
        history[-1].update(final_eval)

    seconds = time.time() - started
    ckpt_path = None
    if out:
        ckpt_path = save_checkpoint(
            out, {layer: model}, cfg, step, history,
            extra={"identity_max_abs": identity,
                   "identity_after_warmstart": identity_after},
        )
    if export_dir:
        export_patch(model, bundle, export_dir, cfg=cfg, layer=layer,
                     history=history, log=log)

    first = next((h["loss"] for h in history if "loss" in h), None) if history else None
    last = history[-1]["loss"] if history else None
    result = TrainResult(
        layer=layer, mode=cfg.mode, k=int(model.k), E=int(model.E),
        H=int(model.H), C=int(model.C), steps=int(step),
        history=history, identity_max_abs=identity,
        identity_after_warmstart=identity_after,
        n_train=int(train_idx.size), n_val=int(n_val), seconds=seconds,
        checkpoint=ckpt_path,
        export_dir=os.path.abspath(str(export_dir)) if export_dir else None,
        data_source=getattr(bundle, "_data_source", ""),
        final={"first_loss": first, "last_loss": last, **final_eval},
    )
    if warm is not None:
        result.final["scale_warm_start"] = warm
    return result


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #

def _layer_tensor_names(src_dir, layer: int) -> dict:
    table, _files, _ordered, _shards = layers_mod.scan_dir(src_dir)
    group = table.get(int(layer))
    if group is None:
        raise TrainingError(f"{src_dir}: no converted MLP tensors for layer {layer}")
    return {
        "base": group.base,
        "router": group.router,
        "experts": {e: dict(params) for e, params in group.experts.items()},
        "extra": dict(group.extra),
    }


def export_patch(model, bundle, export_dir, *, cfg: TrainConfig, layer: int,
                 history=None, log=print) -> str:
    """Write only the trained tensors, under their original HF names."""
    names = _layer_tensor_names(bundle.src_dir, layer)
    tensors = {}
    scales = None
    if model.scales is not None:
        scales = model.scales.detach().cpu().numpy().astype(np.float32)
    for e in range(model.E):
        exp = model.experts[e]
        s = 1.0 if scales is None else float(scales[e])
        mapping = {
            "up_proj.weight": exp.up,
            "gate_proj.weight": getattr(exp, "gate_w", None),
            "down_proj.weight": exp.down,
            "up_proj.bias": exp.up_b,
            "gate_proj.bias": exp.gate_b,
            "down_proj.bias": exp.down_b,
        }
        for kind, param in mapping.items():
            if param is None:
                continue
            name = names["experts"][e].get(kind)
            if name is None:
                continue
            value = param.detach().cpu().numpy().astype(np.float32)
            if scales is not None and kind in ("down_proj.weight", "down_proj.bias"):
                # y_e is linear in the last layer, so scaling it is exact
                value = value * s
            tensors[name] = value.astype(np.float32)

    if names["router"] and model.router.weight is not None:
        tensors[names["router"]] = model.router.weight.detach().cpu().numpy().astype(np.float32)
        if model.router.bias is not None:
            _warn("router bias is trained but mlp.gate.weight cannot store a bias; "
                  "the exported router uses the weight only")

    os.makedirs(str(export_dir), exist_ok=True)
    path = os.path.join(str(export_dir), f"fmoe_trained.layer{int(layer)}.safetensors")
    st_io.write_file(path, tensors, metadata={
        "format": "fmoe-train-patch-v1",
        "layer": str(int(layer)),
        "route_norm": model.route_norm,
        "note": ("replace these tensors in the checkpoint; per-expert scales are "
                 "folded into down_proj weights/biases"),
    })
    manifest = {
        "format": "fmoe-train-patch-v1",
        "layer": int(layer), "file": os.path.basename(path),
        "mode": cfg.mode, "k": int(model.k), "E": int(model.E),
        "route_norm": model.route_norm,
        "expert_scales": None if scales is None else [float(v) for v in scales],
        "router_bias_dropped": bool(model.router.bias is not None),
        "scales_folded_into": "down_proj.weight" if scales is not None else None,
        "weights_per_expert": ("softmax(top-k) * k" if model.route_norm == "sum-k"
                               else "softmax(top-k)"),
        "steps": len(history or []),
    }
    mpath = os.path.join(str(export_dir), f"fmoe_train.layer{int(layer)}.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    log(f"[dense2moe] layer {layer}: exported {len(tensors)} tensors -> {path}")
    return path


# --------------------------------------------------------------------------- #
# full-model mode
# --------------------------------------------------------------------------- #

def estimate_bytes(models: dict, mode: str, *, batch_size: int) -> dict:
    """Rough training footprint: params + grads + AdamW moments + activations."""
    params = 0
    trainable = 0
    for m in models.values():
        for p in m.parameters():
            params += p.numel()
            if p.requires_grad:
                trainable += p.numel()
    # frozen params live in fp32; trainable ones need param+grad+m+v
    per_param = 16 if mode == "experts" else 4
    param_bytes = (params - trainable) * 4 + trainable * per_param
    act = 0
    for m in models.values():
        act += batch_size * m.k * m.C * 4 * 16
        act += batch_size * m.E * m.Hout * 4 * 2
    return {"params": int(params), "trainable": int(trainable),
            "bytes": int(param_bytes + act),
            "param_bytes": int(param_bytes), "activation_bytes": int(act)}


def train_full(bundles: dict, hidden: dict, cfg: TrainConfig, *, out=None,
               max_bytes=None, log=print) -> list:
    """Train every layer jointly on its own cached activations.

    This is *not* end-to-end transformer training: attention is not run, so no
    gradient crosses a layer boundary.  It exists so the optimizer/schedule can
    be shared; `--layers` with one layer at a time is the recommended path.
    """
    t = _require_torch()
    cfg.validate()
    torch.manual_seed(int(cfg.seed))
    device = _device(cfg.device)
    if cfg.mode == "router+scale":
        raise TrainingError(
            "--mode router+scale with --full is not supported; train one layer "
            "at a time (--layers ...) so the closed-form warm start stays local"
        )

    models, h_t, y_t, splits, sources = {}, {}, {}, {}, {}
    for layer, bundle in bundles.items():
        h_np = np.ascontiguousarray(np.asarray(hidden[layer], dtype=np.float32))
        y_t[layer] = _prepare_targets(bundle, h_np)
        h_t[layer] = torch.from_numpy(h_np)
        rng = np.random.default_rng([int(cfg.seed), int(layer)])
        perm = rng.permutation(h_np.shape[0])
        n_val = int(round(h_np.shape[0] * cfg.val_frac))
        n_val = min(n_val, max(0, h_np.shape[0] - 2))
        splits[layer] = (perm[n_val:], perm[:n_val])
        model = build_layer(bundle, cfg)
        models[layer] = model
        sources[layer] = getattr(bundle, "_data_source", "")

    identity = {}
    for layer, bundle in bundles.items():
        h_np = hidden[layer]
        h_check = np.asarray(h_np[: min(64, h_np.shape[0])], dtype=np.float64)
        y_check = oracle.dense_output(bundle, h_check)
        identity[layer] = _check_identity(models[layer], h_check, y_check, cfg,
                                          layer=layer, when="step 0")
        if identity[layer] is not None:
            log(f"[dense2moe] layer {layer}: identity max|MoE-dense| = "
                f"{identity[layer]:.3e}")

    est = estimate_bytes(models, cfg.mode, batch_size=cfg.batch_size)
    limit = int(max_bytes) if max_bytes else 8 * 1024 ** 3
    if est["bytes"] > limit:
        layers_hint = ",".join(str(k) for k in sorted(models)[:2]) or "0"
        raise TrainingError(
            f"--full needs ~{est['bytes'] / 1024 ** 3:.2f} GiB for "
            f"{len(models)} layer(s) ({est['params']:,} params, "
            f"{est['trainable']:,} trainable) but the limit is "
            f"{limit / 1024 ** 3:.2f} GiB. Train layers separately instead:\n"
            f"  --layers {layers_hint} (or 'all' to loop over every layer)\n"
            "That keeps only one layer resident at a time and is the "
            "recommended 8 GB path."
        )

    for m in models.values():
        m.to(device)
    if cfg.mode != "experts":
        for m in models.values():
            for exp in m.experts:
                for p in exp.parameters():
                    p.requires_grad_(False)
    groups = []
    for layer in sorted(models):
        groups.extend(models[layer].trainable(cfg.mode))
    opt = torch.optim.AdamW(groups, lr=float(cfg.lr),
                            weight_decay=float(cfg.weight_decay))

    total_steps = int(cfg.steps)
    warmup = max(0, int(round(total_steps * cfg.warmup_frac)))

    def lr_at(step):
        base, low = float(cfg.lr), float(cfg.lr) * float(cfg.min_lr_ratio)
        if warmup and step < warmup:
            return base * (step + 1) / warmup
        span = max(1, total_steps - warmup)
        prog = min(1.0, max(0.0, (step - warmup) / span))
        return low + 0.5 * (base - low) * (1 + math.cos(math.pi * prog))

    pools = {layer: list(splits[layer][0]) for layer in models}
    rgbs = {layer: np.random.default_rng([int(cfg.seed), int(layer)]) for layer in models}
    cursors = {layer: 0 for layer in models}
    for layer, pool in pools.items():
        rgbs[layer].shuffle(pool)

    def batch_for(layer):
        pool = pools[layer]
        need = int(cfg.batch_size)
        picks = []
        while len(picks) < need:
            if cursors[layer] >= len(pool):
                rgbs[layer].shuffle(pool)
                cursors[layer] = 0
            take = min(need - len(picks), len(pool) - cursors[layer])
            picks.extend(pool[cursors[layer]:cursors[layer] + take])
            cursors[layer] += take
        idx = torch.from_numpy(np.asarray(picks, dtype=np.int64)).to(device)
        return h_t[layer].to(device)[idx], y_t[layer].to(device)[idx]

    history = []
    models_list = sorted(models)
    for m in models.values():
        m.train()
    for step in range(total_steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "l2": 0.0, "ce": 0.0, "lb": 0.0, "z": 0.0}
        for _a in range(int(cfg.accum)):
            for layer in models_list:
                model = models[layer]
                hb, yb = batch_for(layer)
                loss, parts = _batch_losses(model, hb, yb, cfg)
                weight = 1.0 / (len(models_list) * float(cfg.accum))
                (loss * weight).backward()
                acc["loss"] += float(loss.detach()) * weight
                acc["l2"] += float(parts["l2"].detach()) * weight
                acc["ce"] += float(parts["ce"].detach()) * weight
                acc["lb"] += float(parts["lb"].detach()) * weight
                acc["z"] += float(parts["z"].detach()) * weight
        if cfg.clip and cfg.clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], float(cfg.clip)
            )
        opt.step()
        entry = {"step": step + 1, "lr": lr, **acc}
        if cfg.eval_every and (step + 1) % int(cfg.eval_every) == 0:
            evs = []
            for layer in models_list:
                model = models[layer].eval()
                vidx = torch.from_numpy(np.asarray(splits[layer][1], dtype=np.int64))
                if vidx.numel():
                    with torch.no_grad():
                        hb = h_t[layer].to(device)[vidx]
                        yb = y_t[layer].to(device)[vidx]
                        y_hat = model(hb, k=model.k, expert_grad=True)
                        evs.append(_rel_l2(y_hat, yb))
                model.train()
            if evs:
                entry["val_l2"] = float(np.mean(evs))
                log(f"[dense2moe] full step {step + 1}/{total_steps} "
                    f"loss {acc['loss']:.4f} val_l2 {entry['val_l2']:.3e}")
        history.append(entry)

    if out:
        save_checkpoint(out, models, cfg, total_steps, history,
                        extra={"identity_max_abs": identity})
    results = []
    for layer, model in models.items():
        results.append(TrainResult(
            layer=layer, mode=cfg.mode, k=model.k, E=model.E, H=model.H,
            C=model.C, steps=total_steps, history=history,
            identity_max_abs=identity.get(layer),
            n_train=int(len(splits[layer][0])), n_val=int(len(splits[layer][1])),
            checkpoint=str(out) if out else None,
            final={"first_loss": history[0]["loss"] if history else None,
                   "last_loss": history[-1]["loss"] if history else None},
            data_source=sources.get(layer, ""),
        ))
    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_layers(text) -> list:
    if text is None:
        return [0]
    s = str(text).strip().lower()
    if s in ("all", "*"):
        return "all"
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out:
        raise TrainingError("--layers produced an empty list")
    return sorted(set(out))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dense2moe.train",
        description="Train the router / scales / experts of a converted MoE layer "
                    "against the dense teacher's FFN output.",
    )
    p.add_argument("--dir", required=True, help="converted MoE checkpoint directory")
    p.add_argument("--mode", default="router", choices=list(MODES),
                   help="router (default) | router+scale | experts")
    p.add_argument("-k", "--top-k", type=int, default=None,
                   help="experts per token (default: config num_experts_per_tok)")
    p.add_argument("--layers", default="0",
                   help="layer id(s): '0', '0,3,5-7' or 'all' (default 0)")
    p.add_argument("--full", action="store_true",
                   help="train every layer jointly (refuses when it does not fit)")

    d = p.add_argument_group("data")
    d.add_argument("--hidden-dir", help="dir with layerN.npy|.npz (recommended)")
    d.add_argument("--teacher-dir", default=None,
                   help="pre-fold converted dir whose dense FFN is the target; "
                        "use this after `fmoe fold` so the student distils the "
                        "original dense layer, not the folded approximation")
    d.add_argument("--hidden", help="single .npy/.npz of [N,H] activations")
    d.add_argument("--tokens", help=".npy of token ids (pre-tokenized)")
    d.add_argument("--text-corpus", help=".txt to tokenize with tokenizer.json")
    d.add_argument("--tokenizer", help="tokenizer.json or dir (default: --dir)")
    d.add_argument("--max-tokens", type=int, default=100_000)

    o = p.add_argument_group("optimisation")
    o.add_argument("--steps", type=int, default=200)
    o.add_argument("--batch-size", type=int, default=8)
    o.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    o.add_argument("--lr", type=float, default=1e-3)
    o.add_argument("--weight-decay", type=float, default=0.0)
    o.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (0 = off)")
    o.add_argument("--warmup-frac", type=float, default=0.03)
    o.add_argument("--min-lr-ratio", type=float, default=0.1)
    o.add_argument("--val-frac", type=float, default=0.1)
    o.add_argument("--eval-every", type=int, default=50)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    o.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA only)")

    l = p.add_argument_group("loss")
    l.add_argument("--ce-weight", type=float, default=1.0)
    l.add_argument("--l2-weight", type=float, default=1.0)
    l.add_argument("--lb-weight", type=float, default=0.01)
    l.add_argument("--z-weight", type=float, default=1e-3)

    m = p.add_argument_group("model")
    m.add_argument("--expert-scales", action="store_true",
                   help="train one output scale per expert")
    m.add_argument("--router-bias", action="store_true",
                   help="train a router bias (cannot be exported to mlp.gate.weight)")
    m.add_argument("--route-norm", default="sum-k", choices=list(ROUTE_NORMS))
    m.add_argument("--router-init", default="checkpoint",
                   choices=list(ROUTER_INITS))
    m.add_argument("--allow-nonidentity", action="store_true",
                   help="permit k=E training from a non-uniform router")
    m.add_argument("--no-identity-check", action="store_true")

    s = p.add_argument_group("output")
    s.add_argument("--out", default=DEFAULT_OUT, help="checkpoint path (torch.save)")
    s.add_argument("--resume", help="resume from a checkpoint")
    s.add_argument("--save-every", type=int, default=0)
    s.add_argument("--export-dir", help="write an HF-shaped tensor patch + manifest")
    s.add_argument("--json", help="write the run report here")
    s.add_argument("--max-bytes", type=int, default=None,
                   help="override the --full footprint limit (default 8 GiB)")
    s.add_argument("--quiet", action="store_true")
    return p


def _config_from_args(a) -> TrainConfig:
    cfg = TrainConfig(
        mode=a.mode, k=a.top_k, steps=a.steps, batch_size=a.batch_size,
        accum=a.accum, lr=a.lr, weight_decay=a.weight_decay,
        ce_weight=a.ce_weight, l2_weight=a.l2_weight, lb_weight=a.lb_weight,
        z_weight=a.z_weight, clip=a.clip, warmup_frac=a.warmup_frac,
        min_lr_ratio=a.min_lr_ratio, val_frac=a.val_frac, eval_every=a.eval_every,
        seed=a.seed, device=a.device, amp=a.amp, expert_scales=a.expert_scales,
        router_bias=a.router_bias, route_norm=a.route_norm,
        router_init=a.router_init, allow_nonidentity=a.allow_nonidentity,
        identity_check=not a.no_identity_check, max_tokens=a.max_tokens,
    )
    return cfg.validate()


def _format_result(res: TrainResult) -> str:
    lines = [
        f"layer {res.layer}: mode {res.mode} k={res.k}/{res.E} "
        f"({res.n_train} train / {res.n_val} val tokens, {res.seconds:.1f}s)"
    ]
    if res.identity_max_abs is not None:
        lines.append(f"  identity max|MoE-dense| at step 0: {res.identity_max_abs:.3e}")
    if res.history:
        head = res.history[:3]
        tail = res.history[-3:]
        lines.append("  step        loss         l2         ce         lb")
        for h in head + ([] if len(res.history) <= 6 else [None]) + tail:
            if h is None:
                lines.append("  ...")
                continue
            lines.append(
                f"  {h['step']:>4}  {h['loss']:>10.5f}  {h['l2']:>9.3e}  "
                f"{h['ce']:>9.4f}  {h['lb']:>9.4f}"
            )
    if res.checkpoint:
        lines.append(f"  checkpoint: {res.checkpoint}")
    if res.export_dir:
        lines.append(f"  export: {res.export_dir}")
    if res.final:
        f = res.final
        if f.get("first_loss") is not None:
            lines.append(f"  first -> last loss: {f['first_loss']:.5f} -> "
                         f"{f['last_loss']:.5f}")
        if "val_l2" in f:
            lines.append(f"  final val rel-L2: {f['val_l2']:.3e}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if torch is None:
        print(_require_torch_message(), file=sys.stderr)
        return 2
    log = (lambda *args, **kw: None) if a.quiet else (
        lambda msg, **kw: print(msg, file=sys.stderr)
    )
    try:
        cfg = _config_from_args(a)
        _device(cfg.device)          # fail fast on a bad --device
        src = os.path.abspath(a.dir)
        table, _files, _ordered, _shards = layers_mod.scan_dir(src)
        available = sorted(k for k, v in table.items() if v.has_experts)
        if not available:
            raise TrainingError(f"{src}: no converted expert tensors found")

        want = parse_layers(a.layers)
        layer_ids = available if want == "all" else [int(x) for x in want]
        if a.full and len(layer_ids) == 1:
            raise TrainingError(
                "--full needs more than one layer; drop --full or use --layers 0,1,..."
            )
        if a.full and a.resume:
            raise TrainingError(
                "--resume is per-layer; use --layers with one layer at a time "
                "(full-model checkpoints are saved but not resumed)"
            )
        missing = [l for l in layer_ids if l not in available]
        if missing:
            raise TrainingError(
                f"layer(s) {missing} not in the checkpoint; available: {available}"
            )

        if a.full:
            bundles, hidden = {}, {}
            for layer in layer_ids:
                bundle = _load_bundle(src, layer, a.teacher_dir)
                h, src_desc = resolve_hidden(a, layer, bundle.H)
                setattr(bundle, "_data_source", src_desc)
                bundles[layer] = bundle
                hidden[layer] = h
            results = train_full(bundles, hidden, cfg, out=a.out,
                                 max_bytes=a.max_bytes, log=log)
            report = [r.as_dict() for r in results]
            if a.export_dir:
                if not a.out:
                    raise TrainingError("--export-dir with --full needs --out")
                ckpt = load_checkpoint(a.out)
                for layer in layer_ids:
                    model = load_model_from_checkpoint(ckpt, layer)
                    export_patch(model, bundles[layer], a.export_dir, cfg=cfg,
                                 layer=layer, history=results[0].history, log=log)
            text = "\n".join(_format_result(r) for r in results)
            if a.json:
                with open(a.json, "w", encoding="utf-8") as f:
                    json.dump({"format": "fmoe-train-report-v1",
                               "config": asdict(cfg), "layers": report}, f, indent=2)
                    f.write("\n")
            print(text)
            return 0

        results = []
        for layer in layer_ids:
            bundle = _load_bundle(src, layer, a.teacher_dir)
            h, src_desc = resolve_hidden(a, layer, bundle.H)
            setattr(bundle, "_data_source", src_desc)
            k = cfg.k if cfg.k is not None else bundle.k
            out_path = a.out
            export_dir = a.export_dir
            if len(layer_ids) > 1:
                root, ext = os.path.splitext(str(a.out))
                out_path = f"{root}.layer{layer}{ext or '.pt'}"
            res = train_layer(bundle, h, cfg, layer=layer, out=out_path,
                              resume=a.resume, save_every=a.save_every,
                              export_dir=export_dir, log=log)
            results.append(res)
            log(f"[dense2moe] layer {layer}: k={k} done in {res.seconds:.1f}s")
            print(_format_result(res))

        if a.json:
            payload = {
                "format": "fmoe-train-report-v1",
                "config": asdict(cfg),
                "layers": [r.as_dict() for r in results],
            }
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
        return 0

    except TrainingError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2


def _require_torch_message() -> str:
    return (
        "PyTorch is required for `python -m dense2moe.train` but is not installed.\n"
        "Install the CPU wheel:\n"
        "  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Parameter-budget math for dense -> MoE conversion.

The honest part: MoE conversion does NOT change total parameters. It only changes
how many parameters are *touched per token*. Everything that is not the MLP stays
dense (attention, embeddings, norms, lm_head), so the dense remainder is a hard
floor on active parameters.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from .config import ModelConfig


# --------------------------------------------------------------------------- #
# formatting helpers
# --------------------------------------------------------------------------- #

def human(n: float) -> str:
    if n is None:
        return "n/a"
    n = float(n)
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n:.0f}"


def comma(n) -> str:
    if n is None:
        return "n/a"
    return f"{int(n):,}"


def parse_size(text) -> int:
    """'3B' / '1.5e9' / '27_000_000_000' / '512M' -> int."""
    if isinstance(text, (int, float)):
        return int(text)
    s = str(text).strip().replace("_", "").replace(",", "")
    if not s:
        raise ValueError("empty size")
    mult = 1
    if s[-1] in "kKmMbBtT":
        mult = {"k": 10**3, "m": 10**6, "b": 10**9, "t": 10**12}[s[-1].lower()]
        s = s[:-1]
    return int(round(float(s) * mult))


# --------------------------------------------------------------------------- #
# budget
# --------------------------------------------------------------------------- #

@dataclass
class Budget:
    attn: int
    mlp: int
    embed: int
    norms: int
    layers: int
    mlp_type: str
    per_layer_attn: int
    per_layer_mlp: int
    cfg: ModelConfig

    @property
    def total(self) -> int:
        return self.attn + self.mlp + self.embed + self.norms

    @property
    def dense(self) -> int:
        """Everything that stays dense after MoE conversion."""
        return self.attn + self.embed + self.norms

    def router(self, experts: int) -> int:
        return experts * self.cfg.hidden_size * self.layers

    def moe_total(self, experts: int) -> int:
        return self.total + self.router(experts)

    def active(self, experts: int, top_k: int) -> int:
        if experts < 1:
            raise ValueError("experts must be >= 1")
        if not 1 <= top_k <= experts:
            raise ValueError(f"top_k must satisfy 1 <= k <= E (got E={experts}, k={top_k})")
        return self.dense + int(round(self.mlp * top_k / experts)) + self.router(experts)

    def active_fraction(self, experts: int, top_k: int) -> float:
        return self.active(experts, top_k) / max(1, self.moe_total(experts))

    def rows(self):
        return [
            ("attention", self.attn),
            ("mlp", self.mlp),
            ("embeddings", self.embed),
            ("norms", self.norms),
        ]


def attention_params(cfg: ModelConfig) -> int:
    H = cfg.hidden_size
    d = cfg.q_dim
    kv = cfg.kv_dim
    per = H * d + 2 * H * kv + d * H
    if cfg.attention_bias:
        per += d + 2 * kv + d
    return per * cfg.num_hidden_layers


def mlp_params(cfg: ModelConfig, mlp_type: str = "swiglu") -> int:
    if not cfg.intermediate_size:
        raise ValueError("intermediate_size unknown; pass --intermediate-size")
    H, I = cfg.hidden_size, cfg.intermediate_size
    if mlp_type == "swiglu":
        per = 3 * H * I
        if cfg.mlp_bias:
            per += 2 * I + H
    elif mlp_type == "mlp":
        per = 2 * H * I
        if cfg.mlp_bias:
            per += I + H
    else:
        raise ValueError(f"unknown mlp_type {mlp_type!r} (use swiglu or mlp)")
    return per * cfg.num_hidden_layers


def embed_params(cfg: ModelConfig) -> int:
    if not cfg.vocab_size:
        raise ValueError("vocab_size unknown; pass --vocab-size")
    n = cfg.vocab_size * cfg.hidden_size
    if not cfg.tie_word_embeddings:
        n *= 2  # lm_head is a separate matrix
    return n


def norm_params(cfg: ModelConfig) -> int:
    # 2 per layer (pre-attn, pre-mlp) + final norm
    return (2 * cfg.num_hidden_layers + 1) * cfg.hidden_size


def build_budget(cfg: ModelConfig, mlp_type: str = "swiglu") -> Budget:
    if not cfg.intermediate_size:
        cfg.warnings.append(
            "intermediate_size missing; MLP params are counted as 0 "
            "(pass --intermediate-size to fix)"
        )
        mlp_total = 0
        per_mlp = 0
    else:
        mlp_total = mlp_params(cfg, mlp_type)
        per_mlp = mlp_total // max(1, cfg.num_hidden_layers)
    if not cfg.vocab_size:
        cfg.warnings.append(
            "vocab_size missing; embedding/lm_head params are counted as 0 "
            "(pass --vocab-size to fix)"
        )
        embed_total = 0
    else:
        embed_total = embed_params(cfg)
    return Budget(
        attn=attention_params(cfg),
        mlp=mlp_total,
        embed=embed_total,
        norms=norm_params(cfg),
        layers=cfg.num_hidden_layers,
        mlp_type=mlp_type,
        per_layer_attn=attention_params(cfg) // max(1, cfg.num_hidden_layers),
        per_layer_mlp=per_mlp,
        cfg=cfg,
    )


# --------------------------------------------------------------------------- #
# target solving
# --------------------------------------------------------------------------- #

@dataclass
class TargetAnalysis:
    kind: str                     # "active" | "total"
    target: int
    reachable: bool
    reason: str
    dense_floor: int              # attn + embed + norms (k -> 0)
    attention_only: int
    floor_active: int             # best active with k=1 under max_experts
    floor_experts: int
    floor_top_k: int
    best: dict | None = None      # suggested {"experts","top_k","active"}
    candidates: list = field(default_factory=list)
    note: str = ""

    def as_dict(self):
        return {
            "kind": self.kind,
            "target": self.target,
            "reachable": self.reachable,
            "reason": self.reason,
            "dense_floor": self.dense_floor,
            "attention_only": self.attention_only,
            "floor_active": self.floor_active,
            "floor_experts": self.floor_experts,
            "floor_top_k": self.floor_top_k,
            "best": self.best,
            "candidates": self.candidates,
            "note": self.note,
        }


def feasible_experts(intermediate: int | None, max_experts: int) -> list:
    """E values we can actually build: E >= 2, I % E == 0 (equal contiguous chunks)."""
    if not intermediate:
        return list(range(2, max_experts + 1))
    return [e for e in range(2, max_experts + 1) if intermediate % e == 0]


def analyze_active(budget: Budget, target: int, max_experts: int = 64) -> TargetAnalysis:
    dense = budget.dense
    n_router = lambda e: budget.router(e)
    es = feasible_experts(budget.cfg.intermediate_size, max_experts)
    if not es:
        es = [2]

    floor_e = min(es, key=lambda e: budget.active(e, 1))
    floor = budget.active(floor_e, 1)

    cands = []
    for e in es:
        for k in range(1, e + 1):
            a = budget.active(e, k)
            if a <= target:
                cands.append({"experts": e, "top_k": k, "active": a,
                              "ratio": round(k / e, 4), "total": budget.moe_total(e)})
        if len(cands) >= 200:
            break

    best = None
    if cands:
        cands.sort(key=lambda c: (c["experts"], c["top_k"]))
        best = cands[0]
        reason = (
            f"reachable: E={best['experts']}, k={best['top_k']} gives "
            f"{human(best['active'])} active ({best['active']:,})"
        )
        if budget.total <= target:
            reason = (
                f"already reachable without MoE: the dense model uses only "
                f"{human(budget.total)} total params"
            )
    else:
        reason = "unreachable"

    if dense > target:
        parts = [f"attention={human(budget.attn)}", f"embeddings={human(budget.embed)}",
                 f"norms={human(budget.norms)}"]
        reason = (
            f"unreachable: everything except the MLP stays dense and already costs "
            f"{dense:,} = {human(dense)} ({', '.join(parts)}), more than the "
            f"{human(target)} target"
        )
        if budget.attn > target:
            note = (
                "attention parameters alone "
                f"({budget.attn:,} = {human(budget.attn)}) exceed the target. "
                "Attention stays dense in this conversion, so the target is impossible "
                "without also sparsifying/factorizing attention (GQA/MQA, low-rank or "
                "block-sparse attention)."
            )
        else:
            note = ("the dense remainder (attn + embeddings + norms = "
                    f"{dense:,} = {human(dense)}, from {', '.join(parts)}) exceeds the target")
    elif not cands:
        note = (f"ceil: even with k=1 and E={floor_e} the active count is "
                f"{floor:,} = {human(floor)} > {human(target)}")
        reason = f"unreachable: {note}"
    else:
        note = (f"floor (k=1, E={floor_e}) = {floor:,} = {human(floor)}; "
                "granularity is limited to I % E == 0")
    return TargetAnalysis(
        kind="active", target=target, reachable=bool(cands) and dense <= target,
        reason=reason, dense_floor=dense, attention_only=budget.attn,
        floor_active=floor, floor_experts=floor_e, floor_top_k=1,
        best=best, candidates=cands[:40], note=note,
    )


def analyze_total(budget: Budget, target: int, max_experts: int = 64) -> TargetAnalysis:
    """Total params are invariant under MoE conversion (only + E*H*L router)."""
    best = None
    for e in feasible_experts(budget.cfg.intermediate_size, max_experts):
        t = budget.moe_total(e)
        if abs(t - target) <= 0.05 * target:
            best = {"experts": e, "top_k": 1, "total": t}
            break
    ok = abs(budget.moe_total(2) - target) <= 0.05 * target or best is not None
    if budget.total <= target:
        reason = (
            f"the source model is {human(budget.total)} total ({budget.total:,}), which is "
            f"below the {human(target)} target; total params are invariant under MoE "
            f"conversion (it only adds routers, {budget.router(64):,} at E=64), so no E/k "
            "can grow the model to the target"
        )
    elif not ok:
        scale = target / max(1, budget.total)
        reason = (
            f"the source model is {human(budget.total)} total ({budget.total:,}); total "
            f"parameters are invariant under MoE conversion, so no E/k hits {human(target)}. "
            f"You would need {scale:.2f}x params (e.g. intermediate_size ~"
            f"{int((budget.cfg.intermediate_size or 0) * scale):,}, or "
            f"~{int(round(budget.layers * scale))} layers)"
        )
    else:
        reason = f"reachable within 5% at E={best['experts'] if best else 2}"
    return TargetAnalysis(
        kind="total", target=target, reachable=ok, reason=reason,
        dense_floor=budget.dense, attention_only=budget.attn,
        floor_active=budget.active(feasible_experts(budget.cfg.intermediate_size, max_experts)[0], 1),
        floor_experts=2, floor_top_k=1, best=best,
        note="total params are preserved by dense->MoE surgery; routers add E*H per layer",
    )


# --------------------------------------------------------------------------- #
# mlp-type detection (header-only, no tensor data)
# --------------------------------------------------------------------------- #

def detect_mlp_type_from_names(names) -> str:
    names = set(names)
    has_gate = any(n.endswith("mlp.gate_proj.weight") for n in names)
    has_up = any(n.endswith("mlp.up_proj.weight") for n in names)
    if has_gate and has_up:
        return "swiglu"
    if has_up:
        return "mlp"
    return "swiglu"


def detect_mlp_type(src_dir) -> str | None:
    """Detect swiglu vs mlp by reading only safetensors headers of a model dir."""
    from . import st_io

    d = str(src_dir)
    index = os.path.join(d, "model.safetensors.index.json")
    names = []
    files = []
    if os.path.isfile(index):
        with open(index, "r", encoding="utf-8-sig") as f:
            wm = json.load(f).get("weight_map") or {}
        names = list(wm.keys())
        if names:
            return detect_mlp_type_from_names(names)
        files = [os.path.join(d, v) for v in sorted(set(wm.values()))]
    if not files and os.path.isdir(d):
        files = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.endswith(".safetensors")
        )
    for path in files:
        try:
            header, _ = st_io.read_header(path)
        except (OSError, ValueError):
            continue
        names = [n for n in header if n != "__metadata__"]
        if any(n.endswith("mlp.up_proj.weight") or n.endswith("mlp.down_proj.weight")
               for n in names):
            return detect_mlp_type_from_names(names)
    return None


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def format_budget(budget: Budget, experts=None, top_k=None) -> str:
    cfg = budget.cfg
    lines = []
    lines.append(
        f"Model: {cfg.arch or 'unknown'}   hidden={cfg.hidden_size}  layers={cfg.num_hidden_layers}  "
        f"heads={cfg.num_attention_heads}  kv_heads={cfg.kv_heads}  head_dim={cfg.head_dim}"
    )
    lines.append(
        f"Vocabulary: {cfg.vocab_size if cfg.vocab_size else 'unknown'}  "
        f"tie_word_embeddings={cfg.tie_word_embeddings}  hidden_act={cfg.hidden_act}"
    )
    lines.append(
        f"MLP: {budget.mlp_type} " + ("(gate+up+down, SwiGLU)" if budget.mlp_type == "swiglu"
                                      else "(up+down)")
        + f"  intermediate_size={cfg.intermediate_size}"
    )
    lines.append("")
    lines.append("Parameter breakdown (dense source):")
    total = budget.total
    for label, n in budget.rows():
        lines.append(f"  {label:<12} {comma(n):>20}   {100.0 * n / max(1, total):5.2f}%")
    lines.append("  " + "-" * 46)
    lines.append(f"  {'total':<12} {comma(total):>20}   ({human(total)})")
    lines.append(
        f"  per layer: attn={comma(budget.per_layer_attn)}  mlp={comma(budget.per_layer_mlp)}"
    )
    if experts:
        k = top_k or 1
        r = k / experts
        lines.append("")
        lines.append(f"MoE conversion  E={experts}  k={k}  (ratio k/E = {r:.4f})")
        lines.append(f"  {'dense (attn+embed+norms)':<26} {comma(budget.dense):>18}")
        lines.append(f"  {'mlp active':<26} {comma(int(round(budget.mlp * r))):>18}")
        lines.append(f"  {'router':<26} {comma(budget.router(experts)):>18}")
        lines.append("  " + "-" * 46)
        act = budget.active(experts, k)
        lines.append(f"  {'ACTIVE':<26} {comma(act):>18}   ({human(act)})")
        lines.append(f"  {'TOTAL':<26} {comma(budget.moe_total(experts)):>18}   "
                     f"({human(budget.moe_total(experts))})")
        lines.append(f"  active / total = {100.0 * act / max(1, budget.moe_total(experts)):.1f}%")
    if cfg.warnings:
        lines.append("")
        for w in cfg.warnings:
            lines.append(f"  ! {w}")
    return "\n".join(lines)


def format_target(an: TargetAnalysis, budget: Budget) -> str:
    lines = [""]
    lines.append(f"Target ({an.kind}) = {an.target:,} = {human(an.target)}")
    lines.append(f"  reachable: {'YES' if an.reachable else 'NO'}")
    lines.append(f"  {an.reason}")
    if an.kind == "active":
        lines.append("  reference points:")
        lines.append(f"    attention only (hard floor)  {comma(an.attention_only):>18}  "
                     f"({human(an.attention_only)})")
        lines.append(f"    dense remainder (k->0)      {comma(an.dense_floor):>18}  "
                     f"({human(an.dense_floor)})")
        lines.append(f"    best with k=1 (E={an.floor_experts})       {comma(an.floor_active):>18}  "
                     f"({human(an.floor_active)})")
    if an.best:
        lines.append(f"  suggestion: E={an.best['experts']}, k={an.best['top_k']} -> active "
                     f"{comma(an.best['active'])} ({human(an.best['active'])}), "
                     f"total {comma(an.best['total'])} ({human(an.best['total'])})")
        lines.append(f"  convert with: python -m dense2moe convert --src SRC --out OUT "
                     f"--experts {an.best['experts']} --top-k {an.best['top_k']}")
    if an.note:
        lines.append(f"  note: {an.note}")
    return "\n".join(lines)

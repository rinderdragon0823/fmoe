"""Architecture adapters: normalise 9 MLP naming conventions.

`convert` only cares about one canonical shape:

    gate_proj.weight / up_proj.weight   [I, H]   (out_features x in_features)
    down_proj.weight                    [H, I]
    *.bias                              [I] or [H] (1-D)

Every supported checkpoint family stores the same three matrices under a
different name and/or layout.  This module detects the convention **from tensor
names** (config is only a cross-check that may warn, never decide), then exposes
pure, streaming transforms that map each stored tensor to the canonical form.

Conventions
-----------
name     example tensor(s)                                   transform
-------- --------------------------------------------------- ------------------
llama    model.layers.0.mlp.gate_proj.weight                  identity (swiglu)
updown   model.layers.0.mlp.up_proj.weight                    identity (plain MLP)
phi3     model.layers.0.mlp.gate_up_proj.weight [2I,H]        split rows: gate/up
gpt2     transformer.h.0.mlp.c_fc.weight [H,I]                transpose -> up
         transformer.h.0.mlp.c_proj.weight [I,H]              transpose -> down
falcon   transformer.h.0.mlp.dense_h_to_4h.weight [H,I]       transpose -> up
         transformer.h.0.mlp.dense_4h_to_h.weight [I,H]       transpose -> down
mpt      transformer.blocks.0.ffn.up_proj.weight              alias, no transpose
bert     bert.encoder.layer.0.intermediate.dense.weight [H,I] transpose -> up
         bert.encoder.layer.0.output.dense.weight [I,H]       transpose -> down
t5       encoder.block.0.layer.0.DenseReluDense.wi_0 [H,I]    transpose -> gate
         .wi_1 [H,I]                                          transpose -> up
         .wo [I,H]                                            transpose -> down

The transforms never rescale or reorder values: transpose/split only.  A
numeric proof per family lives in ``tests/test_archmap.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

CANONICAL_KINDS = ("gate_proj", "up_proj", "down_proj")
AUTO = "auto"


class DetectionError(RuntimeError):
    """Raised when tensor names are unsupported, ambiguous, or inconsistent."""


# --------------------------------------------------------------------------- #
# matching
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Match:
    adapter: str
    base: str
    layer: int
    kind: str        # canonical kind, or "gate_up" before splitting
    param: str       # "weight" | "bias"
    op: str          # "id" | "transpose" | "split"
    raw_kind: str = ""


@dataclass
class Adapter:
    name: str
    display: str
    gated: bool
    act: str | None
    pattern: re.Pattern
    kinds: dict                      # raw kind -> (canonical kind, op)
    model_types: frozenset = frozenset()
    notes: tuple = ()
    split_into: tuple = ()
    # how to rebuild the *stored* name from a canonical kind (inverse of `kinds`):
    #   "{base}.<middle>.<raw kind>.<param>" unless a raw kind overrides it below
    middle: str = "mlp"
    templates: dict = field(default_factory=dict)   # raw kind -> template
    # "fixed"  -> every stored matrix is in the orientation the op names
    # "auto"   -> the op is resolved per layer from the up/down shape pair.
    #             Needed because HF stores falcon/bert/t5 projections as
    #             nn.Linear ([I,H]) while older Conv1D-style checkpoints with
    #             the same names use [H,I]; both are real and both must convert.
    orientation: str = "fixed"

    def write_name(self, kind: str, base: str, param: str = "weight") -> str:
        """Original (source-layout) tensor name for one canonical kind."""
        for raw, (canon, _op) in self.kinds.items():
            if canon != kind:
                continue
            tmpl = self.templates.get(raw)
            if tmpl is None:
                return f"{base}.{self.middle}.{raw}.{param}"
            return tmpl.format(base=base, param=param)
        raise DetectionError(
            f"the {self.name} convention has no stored tensor for canonical "
            f"{kind!r}; it cannot be written back"
        )

    def match(self, name: str) -> Match | None:
        m = self.pattern.match(name)
        if not m:
            return None
        canon, op = self.kinds[m.group("kind")]
        return Match(
            adapter=self.name,
            base=m.group("base"),
            layer=self.layer_of(m),
            kind=canon,
            param=m.group("param"),
            op=op,
            raw_kind=m.group("kind"),
        )

    def layer_of(self, m: re.Match) -> int:
        return int(m.group("idx"))

    @property
    def required(self) -> tuple:
        """Canonical tensor keys a complete layer must provide."""
        keys = ["down_proj.weight"]
        if self.gated:
            keys += ["gate_proj.weight", "up_proj.weight"]
        else:
            keys += ["up_proj.weight"]
        return tuple(keys)

    @property
    def required_raw(self) -> frozenset:
        """Stored (raw) tensor kinds a complete layer must provide."""
        return frozenset(self.kinds)


def _rx(body: str, middle: str, kinds) -> re.Pattern:
    alt = "|".join(re.escape(k) for k in kinds)
    return re.compile(r"^(?P<base>" + body + r")\." + middle + r"\.(?P<kind>" + alt + r")\."
                      r"(?P<param>weight|bias)$")


# llama / qwen / mistral / olmo / gemma (already canonical)
_LLAMA = Adapter(
    name="llama",
    display="llama/qwen/mistral/olmo/gemma gate+up+down (swiglu)",
    gated=True,
    act="silu",
    pattern=_rx(r".+?\.layers\.(?P<idx>\d+)", "mlp",
                ("gate_proj", "up_proj", "down_proj")),
    kinds={
        "gate_proj": ("gate_proj", "id"),
        "up_proj": ("up_proj", "id"),
        "down_proj": ("down_proj", "id"),
    },
    model_types=frozenset({
        "llama", "qwen", "qwen2", "qwen2_moe", "qwen3", "mistral", "mixtral",
        "olmo", "olmo2", "gemma", "gemma2", "gemma3", "cohere", "command_r",
        "granite", "smollm", "yi", "deepseek", "deepseek_v2", "deepseek_v3",
    }),
)

# up_proj + down_proj only (plain MLP; activation from config)
_UPDOWN = Adapter(
    name="updown",
    display="up+down only (plain MLP, activation from config)",
    gated=False,
    act=None,
    pattern=_rx(r".+?\.layers\.(?P<idx>\d+)", "mlp", ("up_proj", "down_proj")),
    kinds={
        "up_proj": ("up_proj", "id"),
        "down_proj": ("down_proj", "id"),
    },
    model_types=frozenset({"gpt_neox", "gptneox", "gpt_neox_alpha"}),
)

# phi3 fused gate_up_proj [2I, H]
_PHI3 = Adapter(
    name="phi3",
    display="phi3 fused gate_up_proj (split rows into gate/up)",
    gated=True,
    act="silu",
    pattern=_rx(r".+?\.layers\.(?P<idx>\d+)", "mlp", ("gate_up_proj", "down_proj")),
    kinds={
        "gate_up_proj": ("gate_up", "split"),
        "down_proj": ("down_proj", "id"),
    },
    model_types=frozenset({"phi3", "phi", "phimoe"}),
    split_into=("gate_proj", "up_proj"),
)

# gpt2 Conv1D (weights are stored [in, out])
#
# Real checkpoints come in two spellings: `transformer.h.N.mlp.c_fc.weight`
# (HF module prefix) and `h.N.mlp.c_fc.weight` (openai-community/gpt2's
# safetensors conversion, which strips the outer `transformer.`).  Both are the
# same Conv1D layer, so the pattern accepts the prefix optionally.
_GPT2 = Adapter(
    name="gpt2",
    display="gpt2 Conv1D c_fc/c_proj (transpose both)",
    gated=False,
    act="gelu_new",
    pattern=_rx(r"(?:transformer\.)?h\.(?P<idx>\d+)", "mlp", ("c_fc", "c_proj")),
    kinds={
        "c_fc": ("up_proj", "transpose"),
        "c_proj": ("down_proj", "transpose"),
    },
    model_types=frozenset({"gpt2", "gpt_bigcode", "gpt_neo"}),
)

# falcon / bloom
_FALCON = Adapter(
    name="falcon",
    display="falcon/bloom dense_h_to_4h / dense_4h_to_h (orientation resolved from shapes)",
    gated=False,
    act="gelu",
    pattern=_rx(r"(?:transformer\.)?h\.(?P<idx>\d+)", "mlp",
                ("dense_h_to_4h", "dense_4h_to_h")),
    kinds={
        "dense_h_to_4h": ("up_proj", "transpose"),
        "dense_4h_to_h": ("down_proj", "transpose"),
    },
    model_types=frozenset({"falcon", "bloom"}),
    orientation="auto",
)

# mpt: same layout as canonical under ffn.*
_MPT = Adapter(
    name="mpt",
    display="mpt ffn.up_proj/ffn.down_proj (alias, no transpose)",
    gated=False,
    act="gelu",
    pattern=_rx(r".+?\.blocks\.(?P<idx>\d+)", "ffn", ("up_proj", "down_proj")),
    kinds={
        "up_proj": ("up_proj", "id"),
        "down_proj": ("down_proj", "id"),
    },
    model_types=frozenset({"mpt"}),
    middle="ffn",
)


# bert encoder
_BERT = Adapter(
    name="bert",
    display="bert intermediate.dense / output.dense (orientation resolved from shapes)",
    gated=False,
    act="gelu",
    pattern=re.compile(
        r"^(?P<base>.+?\.encoder\.layer\.(?P<idx>\d+))\."
        r"(?P<kind>intermediate|output)\.dense\.(?P<param>weight|bias)$"
    ),
    kinds={
        "intermediate": ("up_proj", "transpose"),
        "output": ("down_proj", "transpose"),
    },
    model_types=frozenset({"bert", "roberta", "camembert", "xlm_roberta"}),
    notes=("encoder-only checkpoint: there is no causal-LM head; only the FFN "
           "weights (and whatever else the checkpoint contains) are converted",),
    templates={
        "intermediate": "{base}.intermediate.dense.{param}",
        "output": "{base}.output.dense.{param}",
    },
    orientation="auto",
)


class _T5Adapter(Adapter):
    def layer_of(self, m: re.Match) -> int:
        # encoder and decoder blocks both start at 0; keep them disjoint
        idx = int(m.group("idx"))
        part = (m.group("part") or "").lower()
        return 2 * idx + (1 if part == "decoder" else 0)


# t5 / mt5 / umt5 (encoder-decoder; gated GELU via wi_0)
_T5_PATTERN = re.compile(
    r"^(?P<base>(?:(?P<part>encoder|decoder)\.)?block\.(?P<idx>\d+)\.layer\.\d+)"
    r"\.DenseReluDense\.(?P<kind>wi_0|wi_1|wo)\.(?P<param>weight|bias)$"
)
_T5 = _T5Adapter(
    name="t5",
    display="t5 DenseReluDense.wi_0/wi_1/wo (orientation resolved from shapes)",
    gated=True,
    act="gelu_new",
    pattern=_T5_PATTERN,
    kinds={
        "wi_0": ("gate_proj", "transpose"),
        "wi_1": ("up_proj", "transpose"),
        "wo": ("down_proj", "transpose"),
    },
    model_types=frozenset({"t5", "mt5", "umt5", "longt5"}),
    notes=("wi_0 carries the activation: y = wo(act(wi_0 x) * wi_1 x); the "
           "canonical gate/up form reproduces it exactly",),
    templates={
        "wi_0": "{base}.DenseReluDense.wi_0.{param}",
        "wi_1": "{base}.DenseReluDense.wi_1.{param}",
        "wo": "{base}.DenseReluDense.wo.{param}",
    },
    orientation="auto",
)

ADAPTERS = (_LLAMA, _UPDOWN, _PHI3, _GPT2, _FALCON, _MPT, _BERT, _T5)
_BY_NAME = {a.name: a for a in ADAPTERS}

ALIASES = {
    "llama": "llama", "qwen": "llama", "qwen2": "llama", "qwen3": "llama",
    "mistral": "llama", "olmo": "llama", "gemma": "llama", "gemma2": "llama",
    "gemma3": "llama",
    "updown": "updown", "up+down": "updown", "gpt_neox": "updown",
    "phi3": "phi3", "phi": "phi3",
    "gpt2": "gpt2", "conv1d": "gpt2",
    "falcon": "falcon", "bloom": "falcon",
    "mpt": "mpt",
    "bert": "bert", "roberta": "bert",
    "t5": "t5", "mt5": "t5", "umt5": "t5",
}


def convention(name: str) -> Adapter:
    """Resolve an adapter name/alias. Raises DetectionError with the valid list."""
    key = str(name).strip().lower()
    if key in _BY_NAME:
        return _BY_NAME[key]
    if key in ALIASES:
        return _BY_NAME[ALIASES[key]]
    raise DetectionError(
        f"unknown --arch {name!r}; choices: auto, {', '.join(a.name for a in ADAPTERS)}"
    )


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #

@dataclass
class Detection:
    adapter: Adapter
    warnings: list = field(default_factory=list)
    layers: dict = field(default_factory=dict)      # layer -> set(bases)


def _raw_config(cfg) -> dict:
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg
    return dict(getattr(cfg, "raw", {}) or {})


def _family_from_config(cfg_raw: dict) -> tuple:
    """Return (model_type, adapter-or-None) using config metadata only."""
    mt = str(cfg_raw.get("model_type") or "").strip().lower()
    if mt:
        for a in ADAPTERS:
            if mt in a.model_types:
                return mt, a
    arch = cfg_raw.get("architectures")
    if isinstance(arch, list) and arch:
        arch = arch[0]
    arch_l = str(arch or "").lower()
    if arch_l:
        for a in ADAPTERS:
            for hint in a.model_types:
                if hint in arch_l:
                    return mt or arch_l, a
    return mt, None


def config_warnings(adapter: Adapter, cfg_raw) -> list:
    """Warn when config.model_type/architectures point at another convention."""
    raw = _raw_config(cfg_raw)
    if not raw:
        return []
    label, other = _family_from_config(raw)
    if other is None or other.name == adapter.name:
        return []
    return [
        f"config says model_type={label!r} ({other.name} convention) but the tensor "
        f"names use the {adapter.name!r} convention; tensor names win"
    ]


def detect(names, cfg=None) -> Detection:
    """Detect the MLP convention from tensor names.

    Raises DetectionError when no convention matches, when one layer matches
    several conventions, or when different layers use different conventions.
    """
    names = list(names)
    # adapter -> {layer: {base: {raw kinds}}}
    hits: dict = {}
    for name in names:
        for a in ADAPTERS:
            m = a.match(name)
            if m is None:
                continue
            per_base = hits.setdefault(a.name, {}).setdefault(m.layer, {})
            per_base.setdefault(m.base, set()).add(m.raw_kind)

    if not hits:
        examples = [n for n in names if ".mlp." in n or ".ffn." in n
                    or "DenseReluDense" in n][:5]
        raise DetectionError(
            "no supported MLP naming convention found; supported: "
            + ", ".join(a.name for a in ADAPTERS)
            + f". Examples seen: {examples!r}"
        )

    # A layer only counts for an adapter when *all* of that adapter's stored
    # kinds are present.  This is what separates phi3 (gate_up_proj) from llama
    # (gate_proj) even though both know the name "down_proj".
    complete: dict = {}
    partial = []
    for aname, per_layer in hits.items():
        req = _BY_NAME[aname].required_raw
        for layer, bases in per_layer.items():
            for base, kinds in bases.items():
                missing = sorted(req - kinds)
                if missing:
                    partial.append((aname, layer, base, missing))
                else:
                    complete.setdefault(aname, {}).setdefault(layer, set()).add(base)
    complete = {k: v for k, v in complete.items() if v}

    if not complete:
        partial.sort(key=lambda x: (len(x[3]), x[1]))
        best = partial[0]
        raise DetectionError(
            f"no complete MLP layer found; nearest match {best[0]!r} at layer "
            f"{best[1]} ({best[2]}) is missing stored tensor(s) {best[3]}. "
            "Expected gate/up/down (or the family's equivalent) for every layer."
        )

    # llama and updown share the same `*.layers.N.mlp.*` names.  When a base
    # carries gate_proj, llama (swiglu) is the right answer; updown only owns
    # bases that have up/down but no gate.
    if "llama" in hits and "updown" in hits:
        llama_layers = complete.get("llama", {})
        updown = complete.get("updown", {})
        for layer, bases in list(updown.items()):
            shared = bases & llama_layers.get(layer, set())
            if shared:
                updown[layer] -= shared
            if not updown[layer]:
                updown.pop(layer, None)
        if not updown:
            complete.pop("updown", None)

    if len(complete) > 1:
        parts = []
        for aname in sorted(complete):
            per_layer = complete[aname]
            bases = sorted({b for s in per_layer.values() for b in s})
            parts.append(f"{aname} on layer(s) {sorted(per_layer)} (bases {bases})")
        raise DetectionError(
            "inconsistent MLP naming conventions across layers: "
            + "; ".join(parts)
            + ". One checkpoint must use a single convention; layer indices above "
              "show where the disagreement is."
        )

    aname = next(iter(complete))
    adapter = _BY_NAME[aname]
    warnings = config_warnings(adapter, cfg)
    layer_bases = {layer: set(bases) for layer, bases in complete[aname].items()}
    return Detection(adapter=adapter, warnings=warnings, layers=layer_bases)


def detect_name(names, cfg=None) -> str:
    return detect(names, cfg).adapter.name


# --------------------------------------------------------------------------- #
# scanning + geometry
# --------------------------------------------------------------------------- #

def canonical_shape(m: Match, shape, transpose: bool | None = None) -> tuple:
    shape = tuple(int(s) for s in shape)
    if m.op == "split":
        if not shape or shape[0] % 2:
            raise DetectionError(
                f"{m.base}: fused {m.raw_kind} has leading dim {shape[0]}; "
                "expected an even 2*I"
            )
        if len(shape) == 1:
            return (shape[0] // 2,)
        return (shape[0] // 2,) + shape[1:]
    if m.op == "transpose" and len(shape) == 2:
        if transpose is False:
            return shape
        return (shape[1], shape[0])
    return shape


def resolve_transpose(adapter: Adapter, items, hidden: int | None = None) -> bool | None:
    """Decide whether this layer's stored matrices need transposing.

    ``items`` is a sequence of ``(Match, shape)``.  For an adapter with
    ``orientation="auto"`` the up/down shapes *and the config hidden size*
    decide: nn.Linear stores ``[I,H]``/``[H,I]`` (no transpose), Conv1D stores
    ``[H,I]``/``[I,H]`` (transpose).  Shapes alone cannot tell the two apart
    (both pairs are symmetric under a swap), so ``hidden`` is required; without
    it, or when the shapes are square, each match's own declared op applies.
    """
    if adapter.orientation != "auto":
        return None
    if not hidden:
        return None
    sizes: dict = {}
    for m, shape in items:
        if m.param != "weight" or len(shape) != 2:
            continue
        sizes.setdefault(m.kind, tuple(int(s) for s in shape))
    up, down = sizes.get("up_proj"), sizes.get("down_proj")
    if up is None or down is None:
        return None
    h = int(hidden)
    if up[1] == h and down[0] == h:      # [I,H] / [H,I]  -> nn.Linear
        return False
    if up[0] == h and down[1] == h:      # [H,I] / [I,H]  -> Conv1D
        return True
    return None


def scan(files, ordered, shards, adapter: Adapter, hidden: int | None = None) -> dict:
    """Build {layer: info} from headers only, with canonical shapes/sources."""
    entries = []
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            m = adapter.match(name)
            if m is None:
                continue
            entries.append((m, f, name, tuple(int(s) for s in sh.shape(name))))
    if not entries:
        return {}

    by_layer: dict = {}
    for m, _f, _name, shape in entries:
        by_layer.setdefault(m.layer, []).append((m, shape))
    transpose_of = {layer: resolve_transpose(adapter, items, hidden)
                    for layer, items in by_layer.items()}

    layers: dict = {}
    for m, f, name, shape in entries:
        transpose = transpose_of[m.layer]
        cshape = canonical_shape(m, shape, transpose=transpose)
        info = layers.setdefault(m.layer, {
            "base": m.base, "tensors": {}, "sources": {},
            "adapter": adapter.name, "gated": adapter.gated,
            "act": adapter.act, "transpose": transpose,
        })
        if info["base"] != m.base:
            raise DetectionError(
                f"layer {m.layer} has inconsistent MLP bases: "
                f"{info['base']!r} vs {m.base!r}; refusing to guess"
            )
        keys = adapter.split_into if m.op == "split" else (m.kind,)
        for kind in keys:
            key = f"{kind}.{m.param}"
            if key in info["tensors"]:
                prev = info["sources"][key]
                raise DetectionError(
                    f"{m.base}: duplicate canonical tensor {key!r} from "
                    f"{prev[0]}::{prev[1]} and {f}::{name}"
                )
            info["tensors"][key] = cshape
            info["sources"][key] = (f, name)
    return layers


def layer_geometry(info: dict, layer=None) -> tuple:
    """Return canonical (I, H) from shapes, with explicit inconsistency errors."""
    label = f"layer {layer}" if layer is not None else f"base {info['base']!r}"
    t = info["tensors"]
    down = t.get("down_proj.weight")
    up = t.get("up_proj.weight")
    gate = t.get("gate_proj.weight")
    if down is None:
        raise DetectionError(f"{label}: missing down projection (canonical down_proj)")
    if up is None and gate is None:
        raise DetectionError(f"{label}: needs an up or gate projection")
    I = up[0] if up is not None else gate[0]
    H = down[0]
    if len(down) != 2 or down[1] != I:
        raise DetectionError(
            f"{label}: down shape {down} inconsistent with intermediate I={I} "
            f"(expected [H, I])"
        )
    for name, shape in (("up_proj", up), ("gate_proj", gate)):
        if shape is None:
            continue
        if len(shape) != 2 or shape[0] != I or shape[1] != H:
            raise DetectionError(
                f"{label}: {name} shape {shape} inconsistent with "
                f"[I, H]=({I}, {H}); the {info.get('adapter')} adapter would not "
                "transpose this"
            )
    return I, H


# --------------------------------------------------------------------------- #
# transforms (pure; numpy views / copies, never scaling or reordering)
# --------------------------------------------------------------------------- #

def transform(arr, m: Match, transpose: bool | None = None) -> dict:
    """Map one stored tensor to canonical {kind: array} (views when possible).

    ``transpose`` overrides a ``transpose`` op for this layer: ``False`` means
    the stored matrix is already ``[I,H]`` (nn.Linear), ``True``/``None`` means
    follow the match's own op.
    """
    a = np.asarray(arr)
    if m.op == "id":
        return {m.kind: a}
    if m.op == "transpose":
        if a.ndim == 1:          # bias: no orientation to swap
            return {m.kind: a}
        if transpose is False:   # stored as [I, H] / [H, I]: nothing to swap
            return {m.kind: a}
        if a.ndim != 2:
            raise DetectionError(
                f"{m.base}: {m.raw_kind}.{m.param} should be a matrix to transpose, "
                f"got shape {a.shape}"
            )
        return {m.kind: a.T}
    if m.op == "split":
        if not a.size or a.shape[0] % 2:
            raise DetectionError(
                f"{m.base}: fused {m.raw_kind}.{m.param} leading dim {a.shape[0]} "
                "is not 2*I"
            )
        half = a.shape[0] // 2
        return {"gate_proj": a[:half], "up_proj": a[half:]}
    raise DetectionError(f"{m.base}: unknown transform {m.op!r}")


def load_canonical(info: dict, shards, adapter: Adapter) -> dict:
    """Read one layer's tensors through the adapter (one tensor in memory at a time)."""
    out = {}
    cache = {}
    transpose = info.get("transpose")
    for key, (fname, orig) in info["sources"].items():
        kind, param = key.split(".", 1)
        if orig not in cache:
            cache[orig] = shards[fname].get(orig)
        pieces = transform(cache[orig], adapter.match(orig), transpose=transpose)
        out[key] = pieces[kind]
    return out


# --------------------------------------------------------------------------- #
# activations
# --------------------------------------------------------------------------- #

_T5_ACT = {
    "gated-gelu": "gelu_new",
    "gated-gelu-tanh": "gelu_pytorch_tanh",
    "gated-silu": "silu",
    "gated-relu": "relu",
    "gelu": "gelu",
    "gelu_new": "gelu_new",
    "relu": "relu",
}


def resolve_activation(cfg_raw, adapter: Adapter) -> tuple:
    """Return (activation, warning-or-None) without trusting a defaulted config."""
    raw = _raw_config(cfg_raw)
    explicit = raw.get("hidden_act") or raw.get("activation_function") or raw.get("activation")
    if explicit:
        return str(explicit), None
    ff = raw.get("feed_forward_proj")
    if ff:  # T5 uses feed_forward_proj instead of hidden_act
        act = _T5_ACT.get(str(ff).lower())
        if act:
            return act, None
        return str(ff), f"unrecognised feed_forward_proj={ff!r}; using it verbatim"
    if adapter.act:
        return adapter.act, (
            f"config has no hidden_act; the {adapter.name} adapter implies "
            f"{adapter.act!r} (set hidden_act if the checkpoint differs)"
        )
    return "silu", None


def describe(adapter: Adapter) -> str:
    kind = "gated (gate*up)" if adapter.gated else "plain (up only)"
    return f"{adapter.name}: {adapter.display}; {kind}"


# --------------------------------------------------------------------------- #
# public convenience aliases
# --------------------------------------------------------------------------- #

def detect_mlp_convention(names, cfg=None) -> str:
    """Return just the detected convention name (``llama``, ``gpt2``, ...)."""
    return detect_name(names, cfg)


def canonical_layer(info: dict, shards, adapter) -> dict:
    """Return one layer's canonical {gate/up/down + bias} tensors.

    ``info`` is one value from :func:`scan`; ``adapter`` may be an Adapter or a
    convention name.  Only one stored tensor is materialised at a time.
    """
    if isinstance(adapter, str):
        adapter = convention(adapter)
    return load_canonical(info, shards, adapter)

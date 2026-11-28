"""Inverse of `surgery.convert`: rebuild each dense FFN from its experts.

`surgery` splits a dense MLP into E experts by *permuting* the intermediate
axis and cutting it into E contiguous chunks:

    canonical gate/up [I, H]  ->  w[perm]        -> E chunks along dim 0
    canonical down    [H, I]  ->  w[:, perm]     -> E chunks along dim 1
    gate/up bias [I]          ->  b[perm]        -> E chunks
    down bias [H]             ->  written once (shared, added after the sum)

This module runs that backwards, exactly:

    concat(E chunks)  ->  scatter back through `perm`  ->  canonical tensors
    canonical         ->  inverse archmap transform (transpose / fuse)
                      ->  the SOURCE tensor names and layouts

Exactness: concatenation and a permutation move values, they never touch the
bits.  Writing the result back in the dtype it was read with (F32/F16 and BF16
via round-to-nearest-even, which is the identity on bf16-representable values)
reproduces the source checkpoint bit for bit.  `tests/test_export_modes.py`
asserts a max abs diff of exactly 0 for llama, gpt2 and t5 conventions.

Grouping (`plan.Plan.assignment`)
---------------------------------
* ``contiguous`` -> identity, nothing to undo.
* ``random``     -> reproducible from ``seed + layer``, and `convert` records
  the permutation anyway.
* ``norm``       -> depends on the *source* gate/up norms, which the expert
  split destroyed.  `convert` therefore records the permutation in
  ``config.dense2moe.grouping_perm``; without that record the only honest
  option is to recompute the scores from the original checkpoint
  (``sources=`` argument).  Otherwise this module refuses with the fix.

Everything here is streaming per tensor and numpy-only.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field

import numpy as np

from . import archmap
from .plan import Plan

PERM_KEY = "grouping_perm"
SOURCES_KEY = "mlp_sources"
ENCODING = "uint32le-b64"


class CollapseError(RuntimeError):
    """Raised when a converted directory cannot be collapsed without guessing."""


# --------------------------------------------------------------------------- #
# permutation record (written by `surgery.convert`)
# --------------------------------------------------------------------------- #

def encode_perm(perm) -> dict:
    """Permutation -> JSON-safe, compact record (uint32 little-endian, base64)."""
    p = np.ascontiguousarray(np.asarray(perm, dtype=np.uint32))
    return {
        "encoding": ENCODING,
        "count": int(p.size),
        "data": base64.b64encode(p.tobytes()).decode("ascii"),
    }


def decode_perm(record, *, expected: int | None = None, layer=None) -> np.ndarray:
    """Inverse of :func:`encode_perm`, with a permutation sanity check."""
    if isinstance(record, list):          # tolerate a plain list from hand-edited configs
        perm = np.asarray(record, dtype=np.int64)
    else:
        enc = (record or {}).get("encoding")
        if enc != ENCODING:
            raise CollapseError(
                f"grouping_perm for layer {layer} uses encoding {enc!r}; expected "
                f"{ENCODING!r}. Re-run `dense2moe convert` with this version of "
                "dense2moe, or pass --source so the permutation can be recomputed."
            )
        raw = base64.b64decode(str(record.get("data") or ""))
        perm = np.frombuffer(raw, dtype="<u4").astype(np.int64)
        if int(record.get("count") or -1) != perm.size:
            raise CollapseError(
                f"grouping_perm for layer {layer}: record claims "
                f"{record.get('count')} entries but decodes to {perm.size}"
            )
    if expected is not None and perm.size != expected:
        raise CollapseError(
            f"grouping_perm for layer {layer} has {perm.size} entries but the "
            f"experts add up to I={expected}"
        )
    if perm.size and not np.array_equal(np.sort(perm), np.arange(perm.size)):
        raise CollapseError(
            f"grouping_perm for layer {layer} is not a permutation of "
            f"0..{perm.size - 1}; refusing to scatter with it"
        )
    return perm


@dataclass
class Grouping:
    """How the intermediate axis was split, plus the recorded permutations."""

    grouping: str = "contiguous"
    seed: int = 42
    perms: dict = field(default_factory=dict)      # layer -> np.ndarray
    recorded: bool = False
    warnings: list = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg_raw, *, label="converted model") -> "Grouping":
        block = dict((cfg_raw or {}).get("dense2moe") or {})
        grouping = str(block.get("grouping") or "contiguous").strip().lower()
        seed = int(block.get("seed") or 42)
        if grouping not in ("contiguous", "norm", "random"):
            raise CollapseError(
                f"{label}: config.dense2moe.grouping={grouping!r} is not one of "
                "contiguous, norm, random; cannot invert the expert split"
            )
        perms: dict = {}
        warnings: list = []
        record = block.get(PERM_KEY)
        if record:
            if not isinstance(record, dict):
                raise CollapseError(
                    f"{label}: config.dense2moe.{PERM_KEY} must be an object, got "
                    f"{type(record).__name__}"
                )
            if record.get("encoding") != ENCODING:
                raise CollapseError(
                    f"{label}: config.dense2moe.{PERM_KEY}.encoding is "
                    f"{record.get('encoding')!r}, expected {ENCODING!r}"
                )
            for key, value in (record.get("layers") or {}).items():
                perms[int(key)] = decode_perm(value, layer=key)
        elif grouping != "contiguous":
            warnings.append(
                f"{label}: config.dense2moe has no recorded {PERM_KEY} for "
                f"grouping={grouping!r} (produced by an older dense2moe); the "
                "permutation is rebuilt from seed"
                + (" and may need --source" if grouping == "norm" else "")
            )
        return cls(grouping=grouping, seed=seed, perms=perms,
                   recorded=bool(record) or grouping == "contiguous",
                   warnings=warnings)

    # ------------------------------------------------------------------ #
    def perm(self, layer: int, *, experts: int, intermediate: int,
             scores=None) -> np.ndarray | None:
        """Permutation for one layer (``None`` means identity / contiguous)."""
        if self.grouping == "contiguous":
            return None
        recorded = self.perms.get(int(layer))
        if recorded is not None:
            if recorded.size != int(intermediate):
                raise CollapseError(
                    f"layer {layer}: recorded grouping permutation has "
                    f"{recorded.size} entries but the experts add up to "
                    f"I={intermediate}; the config and the tensors disagree"
                )
            derived = self._derive(layer, experts, intermediate, scores,
                                   strict=False)
            if derived is not None and not np.array_equal(derived, recorded):
                self.warnings.append(
                    f"layer {layer}: recorded permutation differs from "
                    f"grouping={self.grouping!r} seed={self.seed}; using the "
                    "recorded one (it is what `convert` actually applied)"
                )
            return recorded
        return self._derive(layer, experts, intermediate, scores, strict=True)

    def _derive(self, layer, experts, intermediate, scores, *, strict):
        if self.grouping == "random":
            return Plan(experts=experts, top_k=experts, grouping="random",
                        seed=self.seed).assignment(int(intermediate), int(layer))
        # norm: needs the source gate/up norms
        if scores is None:
            if not strict:
                return None
            raise CollapseError(
                f"layer {layer}: grouping='norm' needs the source gate/up unit "
                "norms, which the expert split destroyed, and this converted "
                "directory has no recorded permutation. Fix: re-run "
                "`dense2moe convert` with the current version (it records "
                f"dense2moe.{PERM_KEY}), or pass --source <original dense dir> "
                "so the permutation can be recomputed from the checkpoint."
            )
        return Plan(experts=experts, top_k=experts, grouping="norm",
                    seed=self.seed).assignment(int(intermediate), int(layer), scores)


# --------------------------------------------------------------------------- #
# source-side scores (only needed for grouping="norm" without a record)
# --------------------------------------------------------------------------- #

def source_scores(src_dir, adapter, layer: int,
                  hidden: int | None = None) -> np.ndarray | None:
    """Recompute the per-unit norms `convert` used for norm grouping.

    ``hidden`` is the source hidden size; it is required to resolve an
    ``orientation="auto"`` family (falcon/bert/t5), because the same tensor
    names mean ``[I,H]`` (nn.Linear) or ``[H,I]`` (Conv1D) depending on it.
    """
    from . import surgery  # local import: surgery imports this module

    files, ordered, shards = surgery.discover(src_dir)
    info = archmap.scan(files, ordered, shards, adapter,
                        hidden=hidden).get(int(layer))
    if info is None:
        raise CollapseError(
            f"{adapter.name} layer {layer}: not present in source {src_dir}; "
            "cannot recompute the norm-grouping permutation"
        )
    return surgery.unit_scores(info, shards, adapter)


# --------------------------------------------------------------------------- #
# layer collapse
# --------------------------------------------------------------------------- #

@dataclass
class CollapsedLayer:
    layer: int
    base: str
    family: str
    intermediate: int
    hidden: int
    experts: int
    canonical: dict          # canonical kind -> ndarray
    source: dict             # original tensor name -> (ndarray, dtype)
    permuted: bool
    warnings: list = field(default_factory=list)

    @property
    def tensors(self) -> int:
        return len(self.source)


def _inverse_kinds(adapter: archmap.Adapter) -> dict:
    """canonical kind -> (raw kind, op).

    A fused stored tensor (phi3 ``gate_up_proj``, op ``split``) covers several
    canonical kinds, so it is registered under each of them and merged back into
    one array when writing.
    """
    out: dict = {}
    for raw, (canon, op) in adapter.kinds.items():
        targets = tuple(adapter.split_into) if op == "split" else (canon,)
        for kind in targets:
            if kind in out:
                raise CollapseError(
                    f"the {adapter.name} convention maps two stored tensors "
                    f"({out[kind][0]!r} and {raw!r}) to canonical {kind!r}; "
                    "cannot decide which one to write"
                )
            out[kind] = (raw, op)
    return out


def to_source_layout(canonical: dict, adapter: archmap.Adapter, base: str, *,
                     param: str = "weight", names: dict | None = None,
                     transpose: bool | None = None) -> dict:
    """Canonical dense tensors -> ``{source name: (canonical kind, array)}``.

    The array is in the *stored* orientation (e.g. Conv1D ``[in, out]`` for
    gpt2/falcon, ``[H, I]`` for bert ``intermediate.dense``), so writing it
    with the dtype it was read in reproduces the source tensor exactly.
    """
    names = names or {}
    kinds = _inverse_kinds(adapter)
    out: dict = {}
    for kind, (raw, op) in kinds.items():
        if kind not in canonical:
            continue
        arr = np.asarray(canonical[kind])
        name = names.get(f"{kind}.{param}") or adapter.write_name(kind, base, param)
        if op == "split":
            if name in out:      # the fused tensor was already emitted for gate
                continue
            partner = "up_proj" if kind == "gate_proj" else "gate_proj"
            if partner not in canonical:
                raise CollapseError(
                    f"{adapter.name} {base}: the fused {raw} tensor needs both "
                    f"gate and up, but {partner!r} is missing from the collapsed "
                    "layer"
                )
            out[name] = (kind, np.concatenate(
                [np.asarray(canonical["gate_proj"]), np.asarray(canonical["up_proj"])],
                axis=0))
        elif op == "transpose":
            if arr.ndim == 2 and transpose is not False:
                out[name] = (kind, arr.T)
            else:
                out[name] = (kind, arr)
        else:
            out[name] = (kind, arr)
    return out


def _gather(group, read, kind: str, param: str, axis: int):
    """Concatenate one tensor across experts, in expert-id order."""
    parts, dtypes = [], []
    for e in sorted(group.experts):
        key = f"{kind}.{param}"
        name = group.experts[e].get(key)
        if name is None:
            present = sorted(group.experts[e])
            raise CollapseError(
                f"{group.key.family} layer {group.layer} ({group.base}): expert "
                f"{e} has no {key} (it has {present}); the converted directory is "
                "incomplete. Re-run `dense2moe convert` on the original checkpoint"
            )
        arr, dtype = read(name)
        parts.append(np.asarray(arr))
        dtypes.append(dtype)
    uniq = sorted(set(dtypes))
    warnings: list = []
    if len(uniq) > 1:
        warnings.append(
            f"{group.base}: experts of {kind}.{param} use mixed dtypes {uniq}; "
            "collapsing to F32 (this is exact, but the source used one dtype)"
        )
        parts = [np.asarray(p, dtype=np.float32) for p in parts]
        dtype = "F32"
    else:
        dtype = uniq[0]
        if dtype == "BF16":
            parts = [np.asarray(p, dtype=np.float32) for p in parts]
    arr = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=axis)
    return arr, dtype, warnings


def _unpermute(arr: np.ndarray, perm: np.ndarray | None, axis: int) -> np.ndarray:
    if perm is None:
        return arr
    out = np.empty_like(arr)
    if axis == 0:
        out[perm] = arr
    else:
        out[:, perm] = arr
    return out


def collapse_layer(group, read, adapter: archmap.Adapter,
                   grouping: Grouping | None = None, *, scores=None,
                   names: dict | None = None,
                   expected_intermediate: int | None = None,
                   transpose: bool | None = None) -> CollapsedLayer:
    """Reassemble one layer's dense FFN from its experts.

    ``group`` is one ``layers.LayerTensors``; ``read(name) -> (array, dtype)``
    reads from the converted shards; ``names`` is the recorded
    ``dense2moe.mlp_sources[layer]`` map when available.
    """
    grouping = grouping or Grouping()
    if not group.experts:
        raise CollapseError(
            f"{group.base}: no experts; nothing to collapse (was this directory "
            "produced by `dense2moe convert`?)"
        )
    experts = len(group.experts)
    keyset = [set(t) for t in group.experts.values()]
    if any(k != keyset[0] for k in keyset[1:]):
        detail = {e: sorted(group.experts[e]) for e in sorted(group.experts)}
        raise CollapseError(
            f"{group.base}: experts disagree on their tensors {detail}; every "
            "expert of a layer must carry the same keys before collapsing"
        )
    keys = keyset[0]

    warnings: list = []
    weights: dict = {}
    dtypes: dict = {}
    for kind, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
        if f"{kind}.weight" not in keys:
            continue
        arr, dtype, warn = _gather(group, read, kind, "weight", axis)
        weights[kind] = arr
        dtypes[f"{kind}.weight"] = dtype
        warnings += warn

    if "down_proj" not in weights:
        raise CollapseError(
            f"{adapter.name} layer {group.layer} ({group.base}): no down_proj "
            "expert tensors; refusing to invent one"
        )
    if adapter.gated and not {"gate_proj", "up_proj"} <= set(weights):
        raise CollapseError(
            f"{adapter.name} layer {group.layer} ({group.base}) is gated but the "
            "collapsed tensors lack gate_proj/up_proj; the converted directory is "
            "incomplete"
        )

    lead = weights.get("up_proj") if "up_proj" in weights else weights["gate_proj"]
    I = int(lead.shape[0])
    H = int(weights["down_proj"].shape[0])
    if tuple(weights["down_proj"].shape) != (H, I):
        raise CollapseError(
            f"{adapter.name} layer {group.layer} ({group.base}): gate/up imply "
            f"I={I} but down_proj is {tuple(weights['down_proj'].shape)} "
            f"(expected [H, I] = [{H}, {I}]); the experts do not form one dense "
            "matrix"
        )
    if expected_intermediate is not None and I != int(expected_intermediate):
        raise CollapseError(
            f"{adapter.name} layer {group.layer} ({group.base}): experts add up "
            f"to I={I} but config.dense2moe.source_intermediate_size="
            f"{expected_intermediate}. The config and tensors disagree; re-run "
            "`dense2moe convert` for this checkpoint"
        )

    perm = grouping.perm(group.layer, experts=experts, intermediate=I,
                         scores=scores)
    for kind, arr in list(weights.items()):
        weights[kind] = _unpermute(arr, perm, 0 if kind != "down_proj" else 1)

    # biases: gate/up are per-expert, down is shared (written once by convert)
    biases: dict = {}
    for kind in ("gate_proj", "up_proj"):
        key = f"{kind}.bias"
        if key not in keys:
            continue
        b, dtype, warn = _gather(group, read, kind, "bias", 0)
        warnings += warn
        biases[kind] = _unpermute(b, perm, 0)
        dtypes[key] = dtype
    shared = group.extra.get("down_proj.bias")
    if shared is not None:
        arr, dtype = read(shared)
        biases["down_proj"] = np.asarray(arr)
        dtypes["down_proj.bias"] = dtype

    source: dict = {}
    for param, tensors in (("weight", weights), ("bias", biases)):
        if not tensors:
            continue
        for name, (kind, arr) in to_source_layout(
                tensors, adapter, group.base, param=param, names=names,
                transpose=transpose).items():
            source[name] = (arr, dtypes.get(f"{kind}.{param}", "F32"))

    return CollapsedLayer(
        layer=group.layer, base=group.base, family=group.key.family,
        intermediate=I, hidden=H, experts=experts,
        canonical={**weights, **{f"{k}_bias": v for k, v in biases.items()}},
        source=source, permuted=perm is not None, warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# helpers used by hf_native / tests
# --------------------------------------------------------------------------- #

def load_config(src_dir) -> dict:
    path = os.path.join(str(src_dir), "config.json")
    if not os.path.isfile(path):
        raise CollapseError(
            f"{src_dir}: no config.json; a converted directory always has one "
            "(it carries the dense2moe block this module needs)"
        )
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def recorded_sources(cfg_raw) -> dict:
    """``dense2moe.mlp_sources`` -> {layer: {key: original name}}."""
    block = dict((cfg_raw or {}).get("dense2moe") or {})
    raw = block.get(SOURCES_KEY) or {}
    return {int(k): dict(v) for k, v in raw.items()}


def describe(grouping: Grouping, layers) -> str:
    perms = len(grouping.perms)
    bits = [f"grouping={grouping.grouping}", f"seed={grouping.seed}"]
    if grouping.grouping == "contiguous":
        bits.append("identity permutation")
    elif perms:
        bits.append(f"recorded permutations for {perms}/{len(layers)} layers")
    else:
        bits.append("permutation rebuilt from seed")
    return " ".join(bits)

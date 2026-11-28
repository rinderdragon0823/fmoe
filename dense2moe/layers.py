"""Base-agnostic discovery of MLP layers in (converted) checkpoints.

`convert` preserves the source tensor namespace: a GPT-2 checkpoint keeps
``transformer.h.N``, an MPT one ``transformer.blocks.N``, BERT
``bert.encoder.layer.N`` and T5 ``{encoder,decoder}.block.N.layer.M``.  The
analysis commands (`verify`, `oracle`, `auto`, `place`, `pack`) only care about
expert/router tensors, so they need a single way to answer:

    which layer does this tensor belong to, and what is its real base prefix?

`scan(names)` is that single entry point.  It recognises every converted
family the converter can emit, without a hard-coded list of full prefixes:

* it matches the converted tensors themselves (``<base>.mlp.experts.E.K.P``,
  ``<base>.mlp.gate.weight`` and the shared ``<base>.mlp.down_proj.bias``),
* then parses ``<base>`` by finding the **layer marker** segment
  (``.layers.N`` / ``.h.N`` / ``.blocks.N`` / ``.block.N`` / ``.layer.N``).

Layer indices
-------------
For most families the index is the marker number.  T5 stores encoder and
decoder blocks with independent numbering, so a bare index would collide.  To
keep them distinct we reuse the convention `archmap` uses during conversion::

    layer_id = 2 * block_index + (1 if decoder else 0)

So ``encoder.block.0.layer.0`` -> 0 and ``decoder.block.0.layer.0`` -> 1.
Encoder-only T5 checkpoints therefore use even ids (0, 2, 4, ...), which is
what the converter already recorded in its own layer map.

Mixed namespaces
----------------
A converted directory must use one namespace; mixing e.g. ``model.layers.N``
with ``transformer.h.N`` would make layer 0 ambiguous, so :func:`scan` raises
:class:`LayerError` with both families and example bases instead of silently
parsing half the checkpoint.  The only allowed pairing is T5's
``encoder.block.N.layer.M`` + ``decoder.block.N.layer.M``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# marker -> priority (higher wins when a base contains several markers, e.g.
# T5's "encoder.block.0.layer.0" where `.layer.0` is a fixed sub-layer index)
_MARKERS = {"layers": 5, "blocks": 4, "block": 3, "h": 2, "layer": 1}
# `(?:^|\.)` so a base that starts with the marker itself parses too:
# openai-community/gpt2's safetensors store `h.0.mlp.c_fc.weight`, not
# `transformer.h.0....`, and the converted dir keeps that spelling.
_MARKER_RE = re.compile(
    r"(?:^|\.)(?P<marker>layers|blocks|block|h|layer)\.(?P<idx>\d+)(?=\.|$)"
)

EXPERT_RE = re.compile(
    r"^(?P<base>.+)\.mlp\.experts\.(?P<e>\d+)\."
    r"(?P<kind>gate_proj|up_proj|down_proj)\.(?P<param>weight|bias)$"
)
ROUTER_RE = re.compile(r"^(?P<base>.+)\.mlp\.gate\.weight$")
SHARED_BIAS_RE = re.compile(r"^(?P<base>.+)\.mlp\.down_proj\.bias$")

_TENSOR_RES = (EXPERT_RE, ROUTER_RE, SHARED_BIAS_RE)


class LayerError(ValueError):
    """Raised for unparsable, mixed, or colliding layer namespaces."""


@dataclass(frozen=True)
class LayerKey:
    """Parsed identity of one layer base such as ``transformer.h.0``."""

    base: str          # exact base string, e.g. "transformer.h.0"
    family: str        # base template, e.g. "transformer.h.N"
    prefix: str        # text before the marker, e.g. "transformer"
    marker: str        # "layers" | "blocks" | "block" | "h" | "layer"
    index: int         # marker number as stored in the checkpoint
    layer: int         # unique analysis id (T5 encoder/decoder disjoint)
    part: str | None   # "encoder"/"decoder" when the base carries one

    def name(self, kind: str = "gate", expert: int | None = None) -> str:
        """Rebuild a converted tensor name from this base."""
        if kind == "gate":
            return f"{self.base}.mlp.gate.weight"
        if expert is None:
            return f"{self.base}.mlp.{kind}.weight"
        return f"{self.base}.mlp.experts.{int(expert)}.{kind}.weight"


@dataclass
class LayerTensors:
    """All converted MLP tensors that belong to one layer base."""

    key: LayerKey
    experts: dict = field(default_factory=dict)   # e -> {"up_proj.weight": name, ...}
    router: str | None = None
    extra: dict = field(default_factory=dict)     # {"down_proj.bias": name}

    @property
    def layer(self) -> int:
        return self.key.layer

    @property
    def base(self) -> str:
        return self.key.base

    @property
    def family(self) -> str:
        return self.key.family

    @property
    def has_experts(self) -> bool:
        return bool(self.experts)


def parse_base(base: str) -> LayerKey:
    """Parse one layer base into ``(family, marker, index, unique layer)``.

    Raises :class:`LayerError` when no layer marker is present.
    """
    base = str(base)
    matches = list(_MARKER_RE.finditer(base))
    if not matches:
        raise LayerError(
            f"cannot parse a layer index from {base!r}; expected a segment like "
            ".layers.N, .h.N, .blocks.N, .block.N or .layer.N"
        )
    m = max(matches, key=lambda mm: _MARKERS[mm.group("marker")])
    marker, index = m.group("marker"), int(m.group("idx"))

    # T5 keeps encoder and decoder numbering independent.  Only a *block*
    # marker uses the part bit; bert.encoder.layer.N must stay index 0.
    part = None
    if marker == "block":
        tokens = base[:m.start()].split(".")
        for tok in reversed(tokens):
            if tok in ("encoder", "decoder"):
                part = tok
                break
    hard = 2 * index + (1 if part == "decoder" else 0) if part else index

    family = base[:m.start("idx")] + "N" + base[m.end("idx"):]
    prefix = base[:m.start()] if m.start() > 0 else ""
    return LayerKey(
        base=base, family=family, prefix=prefix, marker=marker,
        index=index, layer=hard, part=part,
    )


def _normalise_family(family: str) -> tuple:
    for part in ("encoder.", "decoder."):
        if family.startswith(part):
            return family[len(part):], part[:-1]
    return family, None


def _check_namespaces(keys) -> None:
    """Reject mixed namespaces; allow only a T5 encoder/decoder pair."""
    by_family: dict = {}
    for key in keys:
        by_family.setdefault(key.family, []).append(key)

    groups: dict = {}
    for family in sorted(by_family):
        norm, part = _normalise_family(family)
        groups.setdefault(norm, []).append((part, family))

    bad = []
    for norm, entries in groups.items():
        parts = [p for p, _ in entries]
        ok_pair = (len(entries) == 2 and sorted(parts) == ["decoder", "encoder"])
        ok_single = len(entries) == 1
        if not (ok_pair or ok_single):
            bad.extend(fam for _, fam in entries)

    if len(groups) > 1 or bad:
        descr = ", ".join(
            f"{fam} (e.g. {by_family[fam][0].base!r})"
            for fam in sorted(by_family)
        )
        raise LayerError(
            "mixed layer namespaces: " + descr + "; a converted checkpoint must "
            "use a single MLP tensor namespace (a T5 encoder/decoder block pair "
            "is the only allowed pairing). Refusing to parse only part of the model."
        )


def scan(names) -> dict:
    """Group converted MLP tensor names into ``{layer_id: LayerTensors}``.

    Pure function over names; no tensors are read.  Returns an empty dict when
    the input has no converted MLP tensors.  Raises :class:`LayerError` for
    mixed or colliding namespaces.
    """
    groups: dict = {}
    for name in names:
        m = EXPERT_RE.match(name)
        if m is not None:
            base = m.group("base")
            group = groups.get(base)
            if group is None:
                group = groups[base] = LayerTensors(key=parse_base(base))
            e = int(m.group("e"))
            key = f"{m.group('kind')}.{m.group('param')}"
            prev = group.experts.setdefault(e, {}).get(key)
            if prev is not None and prev != name:
                raise LayerError(
                    f"{base}: duplicate expert tensor {key!r} for expert {e} "
                    f"({prev!r} vs {name!r}); refusing to guess"
                )
            group.experts[e][key] = name
            continue

        m = ROUTER_RE.match(name)
        if m is not None:
            base = m.group("base")
            group = groups.get(base)
            if group is None:
                group = groups[base] = LayerTensors(key=parse_base(base))
            if group.router is not None and group.router != name:
                raise LayerError(
                    f"{base}: duplicate router tensor ({group.router!r} vs {name!r})"
                )
            group.router = name
            continue

        m = SHARED_BIAS_RE.match(name)
        if m is not None:
            base = m.group("base")
            group = groups.get(base)
            if group is None:
                group = groups[base] = LayerTensors(key=parse_base(base))
            group.extra["down_proj.bias"] = name

    if not groups:
        return {}

    _check_namespaces([g.key for g in groups.values()])

    seen: dict = {}
    for base, group in groups.items():
        lid = group.key.layer
        if lid in seen and seen[lid].key.base != base:
            raise LayerError(
                f"layer index collision: {seen[lid].key.base!r} and {base!r} "
                f"both map to layer {lid}; cannot disambiguate"
            )
        seen.setdefault(lid, group)

    for group in groups.values():
        for e in group.experts:
            group.experts[e] = dict(sorted(group.experts[e].items()))
    return dict(sorted(seen.items()))


def layer_of_tensor(name: str) -> int | None:
    """Layer id for one converted MLP tensor name, or None if it is not one."""
    for rx in _TENSOR_RES:
        m = rx.match(name)
        if m is not None:
            return parse_base(m.group("base")).layer
    return None


def scan_dir(src_dir) -> tuple:
    """Convenience wrapper: ``(table, files, ordered, shards)`` for a directory."""
    from . import surgery  # local import keeps this module dependency-free

    src = os.path.abspath(str(src_dir))
    files, ordered, shards = surgery.discover(src)
    names = [n for f in files for n in ordered[f]]
    return scan(names), files, ordered, shards

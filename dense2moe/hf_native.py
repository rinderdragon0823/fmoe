"""Write a collapsed MoE back as its ORIGINAL dense architecture.

This is the honest second export path.  llama.cpp only implements an MoE graph
for Llama-family / DeepSeek / Qwen-MoE style models, so a Mixtral-layout GGUF
built from a GPT-2, Falcon, MPT, BERT or T5 source cannot load: there is no MoE
implementation for those architectures in the runtime.  Rather than emit a file
labelled MoE that crashes, we invert the surgery (`collapse`) and write the
model back in the layout its own `convert_hf_to_gguf.py` handler expects, e.g.

    gpt2   transformer.h.N.mlp.c_fc / c_proj          (Conv1D: [in, out])
    falcon transformer.h.N.mlp.dense_h_to_4h / dense_4h_to_h
    mpt    transformer.blocks.N.ffn.up_proj / down_proj
    bert   bert.encoder.layer.N.intermediate.dense / output.dense
    t5     encoder.block.N.layer.M.DenseReluDense.wi_0 / wi_1 / wo
    phi3   model.layers.N.mlp.gate_up_proj (fused) / down_proj
    llama  model.layers.N.mlp.gate_proj / up_proj / down_proj (native)

Every non-MLP tensor is copied verbatim: `convert` preserves the source
namespace, so attention/embeddings/norms already carry the names the original
architecture (and llama.cpp's converter) uses.

The written `config.json` is the source config with the MoE keys removed and
`intermediate_size` restored to the dense width; `model_type` stays consistent
with the tensor layout, because a converter dispatches on `architectures` /
`model_type` and would otherwise map the tensors onto the wrong graph.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass, field

from . import archmap, collapse, layers as layers_mod, st_io, surgery

# family -> (model_type, architectures).  Only used when the converted config
# does not carry the source values (`dense2moe.source_model_type` /
# `source_architectures`); everything else is copied from the source config.
FAMILIES = {
    "llama": ("llama", ["LlamaForCausalLM"]),
    "updown": ("gpt_neox", ["GPTNeoXForCausalLM"]),
    "phi3": ("phi3", ["Phi3ForCausalLM"]),
    "gpt2": ("gpt2", ["GPT2LMHeadModel"]),
    "falcon": ("falcon", ["FalconForCausalLM"]),
    "mpt": ("mpt", ["MPTForCausalLM"]),
    "bert": ("bert", ["BertForMaskedLM"]),
    "t5": ("t5", ["T5ForConditionalGeneration"]),
}

# keys `convert` added that must not survive into a dense config
MOE_KEYS = ("num_local_experts", "num_experts_per_tok", "moe_intermediate_size",
            "dense2moe")

# tensors that are recomputed by the model, not weights: the causal mask buffers
# GPT-2/Falcon store.  llama.cpp's converter rejects them (`Can not map tensor
# 'h.0.attn.bias'`), and transformers rebuilds them on load.
NON_WEIGHT_SUFFIXES = (".attn.bias", ".attn.masked_bias")

# families whose converter hardcodes feed_forward_length = 4 * hidden_size
FFN_FIXED_4H = ("gpt2", "falcon", "mpt")


class NativeExportError(RuntimeError):
    pass


@dataclass
class NativeExportResult:
    out_dir: str
    shards: list
    family: str
    model_type: str
    architectures: list
    layers: int
    experts: int
    intermediate: int
    hidden: int
    tensors: int
    total_bytes: int
    seconds: float
    grouping: str
    permuted_layers: int
    prefix_map: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "out_dir": self.out_dir, "shards": list(self.shards),
            "family": self.family, "model_type": self.model_type,
            "architectures": list(self.architectures), "layers": self.layers,
            "experts": self.experts, "intermediate": self.intermediate,
            "hidden": self.hidden, "tensors": self.tensors,
            "total_bytes": self.total_bytes, "seconds": round(self.seconds, 3),
            "grouping": self.grouping, "permuted_layers": self.permuted_layers,
            "prefix_map": dict(self.prefix_map),
            "warnings": list(self.warnings),
        }


def _log_default():
    import sys
    return lambda *a: print(*a, file=sys.stderr)


def family_of(cfg_raw) -> str:
    """The source MLP convention recorded by `convert` (or a clear error)."""
    block = dict((cfg_raw or {}).get("dense2moe") or {})
    name = block.get("source_mlp_convention")
    if not name:
        raise NativeExportError(
            "config.dense2moe.source_mlp_convention is missing; this directory "
            "was not produced by a version of `dense2moe convert` that records "
            "the source architecture. Re-run convert, or point --arch at the "
            f"family explicitly (one of {', '.join(sorted(FAMILIES))})"
        )
    if name not in FAMILIES:
        raise NativeExportError(
            f"config.dense2moe.source_mlp_convention={name!r} has no dense "
            f"writer in hf_native; supported: {', '.join(sorted(FAMILIES))}"
        )
    return name


def resolve_adapter(cfg_raw, names, arch: str | None = None) -> archmap.Adapter:
    """Adapter for writing the source layout back (config wins, names cross-check)."""
    if arch and str(arch).strip().lower() not in ("", "auto"):
        return archmap.convention(arch)
    family = family_of(cfg_raw)
    adapter = archmap._BY_NAME[family] if family in archmap._BY_NAME \
        else archmap.convention(family)
    others = [n for n in names if not (".mlp." in n or ".ffn." in n
                                       or "DenseReluDense" in n)]
    if others:
        try:
            detected = archmap.detect(others)
        except archmap.DetectionError:
            detected = None
        if detected is not None and detected.adapter.name != adapter.name:
            raise NativeExportError(
                f"config records the {adapter.name!r} convention but the remaining "
                f"tensors look like {detected.adapter.name!r} "
                f"(e.g. {detected.adapter.display}); the checkpoint was renamed "
                "after conversion. Pass --arch with the real family"
            )
    return adapter


def dense_config(cfg_raw, adapter: archmap.Adapter, *, intermediate: int,
                 hidden: int, layers: int, source_names=None,
                 encoder_blocks: int | None = None,
                 decoder_blocks: int | None = None) -> dict:
    """Source config with the MoE additions removed and the FFN width restored."""
    block = dict((cfg_raw or {}).get("dense2moe") or {})
    cfg = {k: v for k, v in (cfg_raw or {}).items() if k not in MOE_KEYS}

    model_type, architectures = FAMILIES[adapter.name]
    recorded_type = str(block.get("source_model_type") or "").strip()
    recorded_arch = block.get("source_architectures")
    if recorded_type and _type_matches_family(recorded_type, adapter):
        model_type = recorded_type
    if isinstance(recorded_arch, list) and recorded_arch:
        architectures = [str(a) for a in recorded_arch]

    cfg["model_type"] = model_type
    cfg["architectures"] = architectures
    cfg["intermediate_size"] = int(intermediate)
    cfg.setdefault("hidden_size", int(hidden))
    if adapter.name == "t5":
        # T5 counts encoder and decoder blocks separately; layer ids are
        # 2*block + (1 if decoder) so both can be recovered exactly.
        if encoder_blocks:
            cfg["num_layers"] = int(encoder_blocks)
        if decoder_blocks is not None and "num_decoder_layers" in cfg:
            cfg["num_decoder_layers"] = int(decoder_blocks)
        if "num_hidden_layers" in cfg:
            cfg["num_hidden_layers"] = int(layers)
    else:
        cfg["num_hidden_layers"] = int(layers)
    if "n_inner" in cfg:
        cfg["n_inner"] = int(intermediate)
    if "d_ff" in cfg:
        cfg["d_ff"] = int(intermediate)
    if adapter.name in FFN_FIXED_4H and int(intermediate) != 4 * int(hidden):
        raise NativeExportError(
            f"{adapter.name}: llama.cpp's {model_type} converter hardcodes "
            f"n_ff = 4 * hidden_size = {4 * hidden} but this checkpoint's "
            f"experts collapse to intermediate_size={intermediate} "
            f"(hidden_size={hidden}). Exporting it would produce a GGUF whose "
            "metadata and tensors disagree; dense2moe cannot fix that for this "
            "family"
        )
    for key in ("tie_word_embeddings",):
        if key in cfg_raw:
            cfg[key] = cfg_raw[key]
    provenance = {
        "format": "hf-native",
        "collapsed_from": "dense2moe convert",
        "source_mlp_convention": adapter.name,
        "grouping": block.get("grouping"),
        "seed": block.get("seed"),
        "source_intermediate_size": block.get("source_intermediate_size"),
        "note": ("dense FFN reassembled from the converted experts; this file is "
                 "the original architecture's layout, not a MoE"),
    }
    if source_names:
        provenance["source_tensors"] = source_names
    cfg["dense2moe_native"] = provenance
    return cfg


def _type_matches_family(model_type: str, adapter: archmap.Adapter) -> bool:
    mt = model_type.strip().lower()
    if mt in adapter.model_types:
        return True
    # llama covers qwen2/mistral/gemma/... : accept anything the adapter claims
    return mt == FAMILIES[adapter.name][0]


def _reader(files, ordered, shards):
    where = {name: f for f in files for name in ordered[f]}

    def read(name):
        sh = shards[where[name]]
        return sh.get(name), sh.dtype(name)

    return read, where


def export_dir(src, out, *, force: bool = False, shard_size_mb: float = 1024.0,
               copy_aux: bool = True, arch: str | None = None,
               drop_non_weight: bool = True, source=None,
               log=None) -> NativeExportResult:
    """Collapse `src` (a converted MoE dir) into its original dense layout at `out`."""
    started = time.time()
    log = log or _log_default()
    src = os.path.abspath(str(src))
    dst = os.path.abspath(str(out))
    if os.path.normcase(src) == os.path.normcase(dst):
        raise NativeExportError("source and native output are the same directory")

    files, ordered, shards = surgery.discover(src)
    names = [n for f in files for n in ordered[f]]
    cfg_raw = collapse.load_config(src)
    block = dict(cfg_raw.get("dense2moe") or {})
    if not block:
        raise NativeExportError(
            f"{src}: config.json has no dense2moe block; this is not a converted "
            "directory (run `dense2moe convert` first)"
        )
    adapter = resolve_adapter(cfg_raw, names, arch)

    table = layers_mod.scan(names)
    if not table:
        raise NativeExportError(
            "no converted expert tensors found; run `dense2moe convert` first "
            "(expected e.g. <base>.mlp.experts.0.gate_proj.weight)"
        )
    counts = {lid: len(g.experts) for lid, g in table.items()}
    if len(set(counts.values())) != 1:
        raise NativeExportError(
            f"layers disagree on expert count: {counts}; one dense model cannot be "
            "reassembled from layers with different E"
        )
    experts = next(iter(counts.values()))
    warnings: list = []

    grouping = collapse.Grouping.from_config(cfg_raw, label=src)
    warnings += grouping.warnings
    recorded = collapse.recorded_sources(cfg_raw)
    # per-layer orientation resolved by archmap at convert time: False = the
    # source stored nn.Linear [I,H] weights, True = Conv1D [H,I], None = per-op
    orientation = dict(block.get("mlp_orientation") or {})
    expected_I = block.get("source_intermediate_size")

    read, where = _reader(files, ordered, shards)
    moe_names = set()
    for group in table.values():
        for tensors in group.experts.values():
            moe_names.update(tensors.values())
        if group.router:
            moe_names.add(group.router)
        moe_names.update(group.extra.values())

    # ---- output sizing ---------------------------------------------------
    skip = [n for n in names if n in moe_names
            or (drop_non_weight and n.endswith(NON_WEIGHT_SUFFIXES))]
    dropped = [n for n in names if drop_non_weight
               and n.endswith(NON_WEIGHT_SUFFIXES)]
    if dropped:
        warnings.append(
            f"{len(dropped)} non-weight buffer(s) not written (regenerated by the "
            f"model and rejected by llama.cpp's converter): "
            + ", ".join(dropped[:4]) + (" ..." if len(dropped) > 4 else "")
        )
    if any(g.router for g in table.values()):
        warnings.append(
            "router tensors dropped: a collapsed dense FFN has no gate; the "
            "router is only meaningful for the MoE form"
        )

    total_bytes = sum(shards[where[n]].nbytes(n) for n in names
                      if n not in moe_names and n not in set(dropped))

    # geometry + per-layer collapse (also sizes the output)
    collapsed: dict = {}
    for lid in sorted(table):
        group = table[lid]
        scores = None
        if grouping.grouping == "norm" and lid not in grouping.perms:
            if not source:
                raise NativeExportError(
                    f"{adapter.name} layer {lid} ({group.base}): grouping='norm' "
                    "needs the source gate/up norms and this converted directory "
                    f"has no recorded config.dense2moe.{collapse.PERM_KEY}. Fix: "
                    "pass --source <original dense checkpoint> (the permutation is "
                    "recomputed from it) or re-run `dense2moe convert` with the "
                    "current version, which records the permutation"
                )
            hidden = block.get("hidden_size") or cfg_raw.get("hidden_size")
            scores = collapse.source_scores(source, adapter, lid, hidden=hidden)
        try:
            layer = collapse.collapse_layer(
                group, read, adapter, grouping, scores=scores,
                names=recorded.get(lid), expected_intermediate=expected_I,
                transpose=orientation.get(str(lid)))
        except collapse.CollapseError as exc:
            raise NativeExportError(str(exc)) from None
        warnings += layer.warnings
        collapsed[lid] = layer
        for name, (arr, dtype) in layer.source.items():
            total_bytes += st_io.nbytes_of(arr.shape, dtype)

    I = next(iter(collapsed.values())).intermediate
    H = next(iter(collapsed.values())).hidden
    for lid, layer in collapsed.items():
        if (layer.intermediate, layer.hidden) != (I, H):
            raise NativeExportError(
                f"{adapter.name} layer {lid}: collapsed geometry "
                f"{(layer.intermediate, layer.hidden)} differs from layer "
                f"{min(collapsed)} {(I, H)}; uneven layers cannot share one "
                "config.json"
            )

    shard_bytes = max(1, int(float(shard_size_mb) * 1024 * 1024))
    n_shards = max(1, min(99999, math.ceil(total_bytes / shard_bytes)))
    target = math.ceil(total_bytes / n_shards)

    # ---- write -----------------------------------------------------------
    if os.path.isdir(dst) and os.listdir(dst):
        if not force:
            raise NativeExportError(
                f"output directory {dst} is not empty; pass force=True to "
                "overwrite (only *.safetensors and *.json are removed)")
        for entry in os.listdir(dst):
            if (entry.endswith(".safetensors") or entry.endswith(".json")
                    or entry == "tokenizer.model" or entry.endswith(".jinja")):
                os.remove(os.path.join(dst, entry))
                log(f"[native] removed stale {entry}")
    os.makedirs(dst, exist_ok=True)

    writer = surgery.ShardWriter(dst, n_shards, target, metadata={"format": "pt"})
    n_out = 0
    for lid in sorted(collapsed):
        for name, (arr, dtype) in collapsed[lid].source.items():
            writer.add(name, arr, dtype)
            n_out += 1
    for name in names:
        if name in moe_names or name in set(dropped):
            continue
        writer.add(name, shards[where[name]].get(name), shards[where[name]].dtype(name))
        n_out += 1
    writer.close()

    enc = sum(1 for lid in collapsed if lid % 2 == 0) if adapter.name == "t5" else None
    dec = sum(1 for lid in collapsed if lid % 2 == 1) if adapter.name == "t5" else None
    cfg = dense_config(cfg_raw, adapter, intermediate=I, hidden=H,
                       layers=len(collapsed), encoder_blocks=enc,
                       decoder_blocks=dec,
                       source_names={str(k): v for k, v in recorded.items()})
    index = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": dict(sorted(writer.weight_map.items())),
    }
    with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
        f.write("\n")
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    if copy_aux:
        for entry in surgery.AUX_FILES:
            p = os.path.join(src, entry)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(dst, entry))

    elapsed = time.time() - started
    permuted = sum(1 for layer in collapsed.values() if layer.permuted)
    log(f"[native] {n_out} tensors ({adapter.name} layout) -> "
        f"{len(writer.files)} shard(s), {total_bytes / 1048576:.1f} MiB, "
        f"{elapsed:.1f}s")
    return NativeExportResult(
        out_dir=dst, shards=list(writer.files), family=adapter.name,
        model_type=cfg["model_type"], architectures=list(cfg["architectures"]),
        layers=len(collapsed), experts=experts, intermediate=I, hidden=H,
        tensors=n_out, total_bytes=int(total_bytes), seconds=elapsed,
        grouping=grouping.grouping, permuted_layers=permuted,
        prefix_map={g.base: g.base for g in table.values()},
        warnings=warnings,
    )


def format_result(res: NativeExportResult) -> str:
    lines = [
        f"native dense layout ({res.family}): {res.out_dir}",
        f"  {res.tensors} tensors in {len(res.shards)} shard(s), "
        f"{res.total_bytes / 1048576:.2f} MiB",
        f"  config: model_type={res.model_type!r} "
        f"architectures={res.architectures}",
        f"  layers {res.layers}  experts collapsed {res.experts}  "
        f"I={res.intermediate}  H={res.hidden}",
        f"  grouping={res.grouping}  permuted layers {res.permuted_layers}",
    ]
    for w in res.warnings:
        lines.append(f"  [warn] {w}")
    return "\n".join(lines)

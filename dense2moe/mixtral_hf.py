"""Rewrite a converted dense2moe directory into an HF-Mixtral-compatible layout.

`convert` keeps the *source* tensor namespace (``model.layers.N.mlp.experts.E
.gate_proj.weight`` for a Llama-family source), which is great for analysis
but not loadable by anything that expects Mixtral.  This module renames the
converted checkpoint into the canonical Mixtral layout, so that upstream
llama.cpp's ``convert_hf_to_gguf.py`` can turn it into a GGUF without any
custom writer:

    <base>.mlp.experts.E.gate_proj.weight -> model.layers.N.block_sparse_moe.experts.E.w1.weight
    <base>.mlp.experts.E.up_proj.weight   -> model.layers.N.block_sparse_moe.experts.E.w3.weight
    <base>.mlp.experts.E.down_proj.weight -> model.layers.N.block_sparse_moe.experts.E.w2.weight
    <base>.mlp.gate.weight                -> model.layers.N.block_sparse_moe.gate.weight

Everything else keeps its Mixtral name (attention / norms / embed / lm_head),
and the layer prefix is normalised to ``model.layers.N`` so that sources with
another family prefix (``transformer.blocks.N`` ...) get a chance to land on the
Mixtral names too.  Tensors whose *role* is not representable in Mixtral
(Qwen3's ``q_norm``, GPT-2's fused ``c_attn``, MoE-external biases ...) are
refused with a message naming them instead of being silently dropped, because
dropping them would change the model.

Memory contract: identical to `surgery.convert` - one input tensor plus one
output shard are held at a time.  dtypes are preserved bit-for-bit.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field

import numpy as np

from . import layers as layers_mod
from . import st_io, surgery

# converted expert projection -> Mixtral (and llama.cpp) expert tensor
EXPERT_RENAME = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}

MIXTRAL_ARCH = "MixtralForCausalLM"
MIXTRAL_MODEL_TYPE = "mixtral"

# Qwen MoE targets.  A converted dense2moe dir already stores the exact Qwen
# expert names (``mlp.experts.E.gate_proj`` + ``mlp.gate``), so the layout step
# is mostly metadata: pick the Qwen config, keep the names, and validate that
# nothing in the checkpoint is alien to the target arch.
#   qwen2_moe : no qk-norm, shared expert required by HF + llama.cpp
#   qwen3_moe : q_norm/k_norm per head (this is the one a Qwen3 dense source fits)
QWEN_TARGETS = {
    "qwen2moe": {
        "arch": "Qwen2MoeForCausalLM", "model_type": "qwen2_moe",
        "qk_norm": False,
    },
    "qwen3moe": {
        "arch": "Qwen3MoeForCausalLM", "model_type": "qwen3_moe",
        "qk_norm": True,
    },
}

# names that Mixtral/HF + llama.cpp's LlamaModel MoE path understand, after the
# layer prefix has been normalised to model.layers.N
_ALLOWED = (
    re.compile(r"^model\.embed_tokens\.weight$"),
    re.compile(r"^model\.norm\.weight$"),
    re.compile(r"^lm_head\.weight$"),
    re.compile(r"^model\.layers\.\d+\.input_layernorm\.weight$"),
    re.compile(r"^model\.layers\.\d+\.post_attention_layernorm\.weight$"),
    re.compile(r"^model\.layers\.\d+\.self_attn\.(?:q|k|v|o)_proj\.weight$"),
    re.compile(r"^model\.layers\.\d+\.block_sparse_moe\.gate\.weight$"),
    re.compile(r"^model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.w[123]\.weight$"),
)

# names HF Qwen2Moe/Qwen3Moe + llama.cpp's QWEN{2,3}MOE graph understand,
# after the layer prefix has been normalised to model.layers.N.  Experts keep the
# converted spelling; only the router and attention differ from Mixtral.
_ALLOWED_QWEN = (
    re.compile(r"^model\.embed_tokens\.weight$"),
    re.compile(r"^model\.norm\.weight$"),
    re.compile(r"^lm_head\.weight$"),
    re.compile(r"^model\.layers\.\d+\.input_layernorm\.weight$"),
    re.compile(r"^model\.layers\.\d+\.post_attention_layernorm\.weight$"),
    re.compile(r"^model\.layers\.\d+\.self_attn\.(?:q|k|v|o)_proj\.weight$"),
    re.compile(r"^model\.layers\.\d+\.self_attn\.(?:q_norm|k_norm)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.mlp\.gate\.weight$"),
    re.compile(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate|up|down)_proj\.weight$"),
)

# Qwen2 checkpoints carry q/k/v attention biases; QWEN2MOE loads them, QWEN3MOE
# has no bias slots at all.
_ALLOWED_QWEN2_BIAS = (
    re.compile(r"^model\.layers\.\d+\.self_attn\.(?:q|k|v)_proj\.bias$"),
)

QWEN_TARGETS["qwen2moe"]["shared_expert"] = True
QWEN_TARGETS["qwen3moe"]["shared_expert"] = False

# some checkpoints (and examples/make_tiny_dense.py) nest the head under `model.`
_ROOT_ALIASES = {"model.lm_head.weight": "lm_head.weight"}


class MixtralExportError(RuntimeError):
    pass


@dataclass
class MixtralExportResult:
    out_dir: str
    shards: list
    layers: int
    experts: int
    top_k: int
    tensors: int
    total_bytes: int
    seconds: float
    prefix_map: dict
    expert_scale: float | None = None
    target: str = "mixtral"
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "out_dir": self.out_dir, "shards": list(self.shards),
            "layers": self.layers, "experts": self.experts, "top_k": self.top_k,
            "tensors": self.tensors, "total_bytes": self.total_bytes,
            "seconds": round(self.seconds, 3), "prefix_map": dict(self.prefix_map),
            "expert_scale": self.expert_scale,
            "target": self.target,
            "warnings": list(self.warnings),
        }


def _allowed(name: str, target: str = "mixtral") -> bool:
    if target == "mixtral":
        return any(rx.match(name) for rx in _ALLOWED)
    if target == "qwen2moe":
        if any(rx.match(name) for rx in _ALLOWED_QWEN2_BIAS):
            return True
        return any(rx.match(name) for rx in _ALLOWED_QWEN)
    return any(rx.match(name) for rx in _ALLOWED_QWEN)


def qk_norm_layers(names) -> set:
    """Layer ids (as prefixes) that carry both q_norm and k_norm."""
    q = set()
    k = set()
    for n in names:
        m = re.match(r"^(.+?\.layers\.\d+)\.self_attn\.q_norm\.weight$", n)
        if m:
            q.add(m.group(1))
        m = re.match(r"^(.+?\.layers\.\d+)\.self_attn\.k_norm\.weight$", n)
        if m:
            k.add(m.group(1))
    return q & k


def select_target(names, family: str | None = None) -> tuple:
    """``(target, reason)`` for a converted tensor list, without touching disk.

    The source family decides first (a dense Qwen2 has no qk-norm but still has
    a QWEN2MOE graph), then the tensors: Qwen3-style attention (per-head
    q_norm/k_norm) forces the Qwen3 target because Mixtral has no GGUF slot for
    those tensors.  Everything else keeps the Mixtral path (= arch llama).
    """
    fam = str(family or "").strip().lower()
    if fam == "qwen2":
        # qwen2moe exists upstream but needs a shared expert a dense conversion
        # does not have (see plan_names); the Mixtral layout also cannot take
        # Qwen2's attention biases, so `auto` ends up collapsed.
        return "mixtral", (
            "dense Qwen2 source: QWEN2MOE needs a shared expert that a dense "
            "checkpoint does not have (a synthesized zero one produced NaN logits "
            "in b12777), and the Mixtral layout has no slot for the q/k/v "
            "attention biases; the collapsed dense Qwen2 layout is the honest "
            "export")
    if fam == "qwen3":
        return "qwen3moe", (
            "dense Qwen3 source: LLM_ARCH_QWEN3MOE has real attn_q_norm/"
            "attn_k_norm slots, which this checkpoint already fills")
    if fam == "deepseek":
        return "mixtral", (
            "dense DeepSeek (DeepseekForCausalLM) uses the Llama tensor layout and "
            "graph with MQA carried as head_count_kv, so the Mixtral layout exports "
            "it as arch=llama with expert_count/n_expert_used")
    if qk_norm_layers(names):
        return "qwen3moe", (
            "checkpoint has per-head q_norm/k_norm (Qwen3 attention); Mixtral has "
            "no GGUF slot for those tensors, so the Qwen3Moe layout is used "
            "(llama.cpp LLM_ARCH_QWEN3MOE)")
    return "mixtral", (
        "llama-family attention without qk-norm: the Mixtral layout "
        "(llama.cpp LLM_ARCH_MIXTRAL / n_expert) represents it 1:1")


def _log_default():
    import sys
    return lambda *a: print(*a, file=sys.stderr)


def plan_names(names, *, drop_shared_bias: bool = False,
               target: str = "mixtral") -> tuple:
    """Return ``(renames, prefix_map, warnings, info)`` for a converted dir.

    Pure function over tensor names; nothing is read from disk.  Raises
    :class:`MixtralExportError` when the directory is not a converted MoE
    checkpoint or contains tensors the target layout cannot represent.
    ``target`` is ``mixtral`` (default), ``qwen2moe`` or ``qwen3moe``.
    """
    if target not in ("mixtral",) + tuple(QWEN_TARGETS):
        raise MixtralExportError(
            f"unknown target layout {target!r}; choices: mixtral, "
            + ", ".join(QWEN_TARGETS))
    if target == "qwen2moe":
        raise MixtralExportError(
            "qwen2moe cannot be produced from a dense2moe conversion: the "
            "QWEN2MOE graph requires a shared expert (ffn_gate_inp_shexp plus "
            "gate/up/down SHeXP matrices) and a dense checkpoint has none. A "
            "synthesized all-zero shared expert loads but yields NaN logits in "
            "llama.cpp b12777 (checked at width 1 and chunk width, with and "
            "without the q/k/v attention biases, expert_scale 1 and 4), so this "
            "exporter refuses instead of writing a file that cannot run. Use "
            "--mode collapsed for dense Qwen2; dense Qwen3 has no shared expert "
            "and exports as qwen3moe")
    if target in QWEN_TARGETS:
        have_qk = bool(qk_norm_layers(names))
        if QWEN_TARGETS[target]["qk_norm"] and not have_qk:
            raise MixtralExportError(
                f"target {target} needs per-head q_norm/k_norm tensors, but the "
                "checkpoint has none; use target='mixtral' for Llama/Mistral-style "
                "attention")
        if not QWEN_TARGETS[target]["qk_norm"] and have_qk:
            raise MixtralExportError(
                f"target {target} has no q_norm/k_norm slots, but the checkpoint "
                "carries them (Qwen3 attention); use target='qwen3moe'")
    table = layers_mod.scan(names)
    if not table:
        raise MixtralExportError(
            "no converted MLP expert tensors found; run `dense2moe convert` first "
            "(expected e.g. <base>.mlp.experts.0.gate_proj.weight)"
        )

    warnings: list = []
    # experts per layer must be uniform and densely numbered
    counts = {}
    for lid, group in table.items():
        if not group.has_experts:
            raise MixtralExportError(
                f"layer {group.base!r} has a router but no experts; not a converted MoE dir"
            )
        e = sorted(group.experts)
        if e != list(range(len(e))):
            raise MixtralExportError(
                f"{group.base}: expert ids {e} are not dense 0..E-1; Mixtral requires "
                "contiguous experts"
            )
        counts[lid] = len(e)
    uniq = set(counts.values())
    if len(uniq) != 1:
        raise MixtralExportError(
            f"layers disagree on expert count: {counts}; Mixtral has one "
            "num_local_experts for the whole model"
        )
    experts = uniq.pop()

    for lid, group in table.items():
        if group.router is None:
            raise MixtralExportError(
                f"{group.base}: no router tensor (<base>.mlp.gate.weight); "
                "Mixtral needs block_sparse_moe.gate"
            )

    # contiguous Mixtral layer ids, ordered by analysis id
    ordered = sorted(table)
    new_id = {lid: i for i, lid in enumerate(ordered)}
    prefix_map = {table[lid].base: f"model.layers.{new_id[lid]}" for lid in ordered}

    renames: dict = {}
    offenders = []
    for lid in ordered:
        group = table[lid]
        tbase = prefix_map[group.base]
        for e, tensors in group.experts.items():
            for key, name in tensors.items():
                kind, _, param = key.partition(".")
                if param != "weight":
                    raise MixtralExportError(
                        f"{name}: per-expert {param} is not representable in "
                        f"{target} (no expert bias); re-convert without biases "
                        "or patch the source checkpoint"
                    )
                if target == "mixtral":
                    renames[name] = (f"{tbase}.block_sparse_moe.experts.{e}."
                                     f"{EXPERT_RENAME[kind]}.weight")
                else:
                    renames[name] = (f"{tbase}.mlp.experts.{e}."
                                     f"{kind}.weight")
        if target == "mixtral":
            renames[group.router] = f"{tbase}.block_sparse_moe.gate.weight"
        else:
            renames[group.router] = f"{tbase}.mlp.gate.weight"
        if "down_proj.bias" in group.extra:
            name = group.extra["down_proj.bias"]
            if not drop_shared_bias:
                raise MixtralExportError(
                    f"{name}: Mixtral has no shared down_proj bias and it cannot be "
                    "folded into the expert weights (it is added after the expert "
                    "sum). Re-export with drop_shared_bias=True to drop it "
                    "explicitly, accepting that the model changes."
                )
            warnings.append(
                f"{name}: dropped (Mixtral cannot represent a shared down_proj bias); "
                "output logits will differ from the converted model whenever the bias "
                "is non-zero"
            )
            renames[name] = None

    # every other tensor: remap its layer prefix, then validate the Mixtral role
    for name in names:
        if name in renames:
            continue
        remapped = name
        for base, newbase in sorted(prefix_map.items(), key=lambda kv: -len(kv[0])):
            if name.startswith(base + "."):
                remapped = newbase + name[len(base):]
                break
        remapped = _ROOT_ALIASES.get(remapped, remapped)
        if _allowed(remapped, target):
            if remapped != name:
                renames[name] = remapped
            continue
        offenders.append(name)

    if offenders:
        shown = ", ".join(offenders[:8])
        more = "" if len(offenders) <= 8 else f" (+{len(offenders) - 8} more)"
        label = {"mixtral": "Mixtral", "qwen2moe": "Qwen2Moe",
                 "qwen3moe": "Qwen3Moe"}.get(target, target)
        raise MixtralExportError(
            f"{len(offenders)} tensor(s) have no {label} equivalent: {shown}{more}. "
            "The target layouts only understand their own attention/RMSNorm "
            "tensors (q/k/v/o_proj, input/post_attention layernorm, embed_tokens, "
            "norm, lm_head"
            + (", q_norm/k_norm" if target == "qwen3moe" else "")
            + "), so this source architecture cannot be exported to a runnable "
            f"{label} GGUF."
        )

    info = {
        "layers": len(ordered),
        "experts": experts,
        "prefix_map": prefix_map,
        "layer_id": new_id,
    }
    return renames, prefix_map, warnings, info


def _target_config(cfg_raw: dict, info: dict, hidden: int, chunk: int,
                   expert_scale: float | None = None,
                   target: str = "mixtral") -> dict:
    cfg = dict(cfg_raw)
    cfg.pop("dense2moe", None)
    if target != "mixtral":
        meta = QWEN_TARGETS[target]
        cfg["architectures"] = [meta["arch"]]
        cfg["model_type"] = meta["model_type"]
        cfg["num_hidden_layers"] = int(info["layers"])
        cfg["hidden_size"] = int(hidden)
        # Qwen3Moe uses intermediate_size only for the (possibly empty) dense
        # mlp_only_layers; moe_intermediate_size is the per-expert width.
        cfg["intermediate_size"] = int(chunk)
        cfg["moe_intermediate_size"] = int(chunk)
        cfg["num_experts"] = int(info["experts"])
        cfg["num_experts_per_tok"] = int(info["top_k"])
        cfg["decoder_sparse_step"] = 1
        cfg["mlp_only_layers"] = []
        cfg.pop("layer_types", None)
        cfg.setdefault("hidden_act", "silu")
        cfg.setdefault("rms_norm_eps", 1e-6)
        cfg.setdefault("rope_theta", 1000000.0)
        cfg.setdefault("max_position_embeddings", 40960)
        cfg.setdefault("tie_word_embeddings", False)
        cfg.setdefault("attention_bias",
                       target == "qwen2moe")
        heads = cfg.get("num_attention_heads")
        if heads:
            cfg.setdefault("head_dim", int(hidden) // int(heads))
        if target == "qwen3moe":
            cfg.setdefault("norm_topk_prob", True)
        else:
            # qwen2moe is refused in plan_names (it needs a real shared expert);
            # keep the key at 0 so a hand-built config is never inconsistent.
            cfg["shared_expert_intermediate_size"] = 0
            cfg.setdefault("norm_topk_prob", False)
        cfg["dense2moe_export"] = {
            "format": f"hf-{target}",
            "expert_width": int(chunk),
            "expert_scale": expert_scale,
            "source_architectures": cfg_raw.get("architectures"),
            "note": "produced by dense2moe.mixtral_hf; safe to feed to llama.cpp "
                    "convert_hf_to_gguf.py",
        }
        return cfg
    cfg["architectures"] = [MIXTRAL_ARCH]
    cfg["model_type"] = MIXTRAL_MODEL_TYPE
    cfg["num_hidden_layers"] = int(info["layers"])
    cfg["hidden_size"] = int(hidden)
    cfg["intermediate_size"] = int(chunk)
    cfg["num_local_experts"] = int(info["experts"])
    cfg["num_experts_per_tok"] = int(info["top_k"])
    cfg.setdefault("hidden_act", "silu")
    cfg.setdefault("rms_norm_eps", 1e-5)
    cfg.setdefault("rope_theta", 10000.0)
    cfg.setdefault("max_position_embeddings", 32768)
    cfg.setdefault("tie_word_embeddings", False)
    heads = cfg.get("num_attention_heads")
    if heads:
        cfg.setdefault("head_dim", int(hidden) // int(heads))
    cfg["dense2moe_export"] = {
        "format": "hf-mixtral",
        "expert_width": int(chunk),
        "expert_scale": expert_scale,
        "source_architectures": cfg_raw.get("architectures"),
        "note": "produced by dense2moe.mixtral_hf; safe to feed to llama.cpp "
                "convert_hf_to_gguf.py",
    }
    return cfg


def export_dir(src, out, *, force: bool = False, shard_size_mb: float = 1024.0,
               copy_aux: bool = True, drop_shared_bias: bool = False,
               expert_scale: float | None = None, target: str = "mixtral",
               log=None) -> MixtralExportResult:
    """Write `src` (a converted MoE dir) as an HF-Mixtral directory at `out`.

    `expert_scale` multiplies every expert's ``w2`` (down_proj) in float32 before
    writing.  It exists because Mixtral-style runtimes (llama.cpp included)
    renormalise the router weights so that they sum to 1 over the selected
    experts; an all-ones router is therefore 1/E per expert, and multiplying the
    expert output by E restores the documented "sum of experts == dense FFN"
    behaviour.  See `auto_expert_scale`.
    """
    started = time.time()
    log = log or _log_default()
    src = os.path.abspath(str(src))
    dst = os.path.abspath(str(out))
    if os.path.normcase(src) == os.path.normcase(dst):
        raise MixtralExportError("source and Mixtral output are the same directory")

    files, ordered, shards = surgery.discover(src)
    names = [n for f in files for n in ordered[f]]

    cfg_raw = {}
    cfg_path = os.path.join(src, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            cfg_raw = json.load(f)
    if not cfg_raw:
        raise MixtralExportError(f"{src}: no config.json; cannot build Mixtral metadata")

    renames, prefix_map, warnings, info = plan_names(
        names, drop_shared_bias=drop_shared_bias, target=target)

    scale = None if expert_scale is None else float(expert_scale)
    if scale is not None:
        if not (scale == scale) or scale == 0.0:
            raise MixtralExportError(f"expert_scale must be a non-zero float, got {expert_scale!r}")
        if scale != 1.0:
            warnings.append(
                f"expert_scale {scale:g}: every expert w2 (down_proj) was multiplied "
                f"by {scale:g} in float32; use this to compensate a runtime that "
                "renormalises router weights (llama.cpp does), or omit it to keep "
                "the converted weights bit-identical"
            )

    src_meta = cfg_raw.get("dense2moe") or {}
    top_k = int(cfg_raw.get("num_experts_per_tok") or src_meta.get("num_experts_per_tok")
                or max(1, info["experts"] // 2))
    info["top_k"] = top_k

    # geometry straight from the tensors (config is only cross-checked)
    where = {n: shards[f] for f in files for n in ordered[f]}

    # Qwen MoE graphs load an explicit output matrix (`output.weight` in GGUF).
    # A checkpoint with tied embeddings carries no lm_head at all, so the tied
    # matrix has to be written out explicitly - it is bit-identical to
    # embed_tokens, not an approximation.
    synth_output = None
    if target in QWEN_TARGETS:
        def _final(n):
            return renames.get(n, n)

        if not any(_final(n) == "lm_head.weight" for n in names):
            embed = next((n for n in names
                          if _final(n) == "model.embed_tokens.weight"), None)
            if embed is None:
                raise MixtralExportError(
                    f"{target} needs lm_head.weight (output.weight in the GGUF) "
                    "and this checkpoint has neither an lm_head nor an "
                    "embed_tokens tensor to tie it to")
            synth_output = embed
            warnings.append(
                "tied embeddings: wrote lm_head.weight from "
                "model.embed_tokens.weight because the "
                f"{target} graph requires an output tensor and this checkpoint "
                "has no lm_head (the values are the same matrix)")

    expert_shapes = {}
    for group in layers_mod.scan(names).values():
        for tensors in group.experts.values():
            for key, name in tensors.items():
                if key == "gate_proj.weight":
                    expert_shapes.setdefault("w1", where[name].shape(name))
                elif key == "down_proj.weight":
                    expert_shapes.setdefault("w2", where[name].shape(name))
        if "w1" in expert_shapes and "w2" in expert_shapes:
            break
    if "w1" not in expert_shapes or "w2" not in expert_shapes:
        raise MixtralExportError("cannot infer per-expert geometry from expert tensors")
    w1, w2 = expert_shapes["w1"], expert_shapes["w2"]
    chunk, hidden = int(w1[0]), int(w1[1])
    if tuple(w2) != (hidden, chunk):
        raise MixtralExportError(
            f"expert down_proj shape {tuple(w2)} does not match "
            f"(hidden, intermediate) = {(hidden, chunk)}"
        )
    src_I = int(src_meta.get("source_intermediate_size") or 0)
    if src_I and src_I != chunk * info["experts"]:
        raise MixtralExportError(
            f"experts ({info['experts']} x {chunk}) do not add up to the recorded "
            f"source intermediate_size {src_I}"
        )
    if target != "mixtral":
        meta = QWEN_TARGETS[target]
        have_qk = bool(qk_norm_layers(names))
        if meta["qk_norm"] and not have_qk:
            raise MixtralExportError(
                f"target {target} needs per-head q_norm/k_norm tensors, but the "
                "checkpoint has none; use target='mixtral' for Llama/Mistral-style "
                "attention")
        if not meta["qk_norm"] and have_qk:
            raise MixtralExportError(
                f"target {target} has no q_norm/k_norm slots, but the checkpoint "
                "carries them (Qwen3 attention); use target='qwen3moe'")
        # head_dim must match the q_norm/k_norm vectors
        dim = int(cfg_raw.get("head_dim") or 0)
        if have_qk:
            for n in names:
                if n.endswith(".self_attn.q_norm.weight"):
                    dim = int(where[n].shape(n)[0])
                    break
            cfg_dim = int(cfg_raw.get("head_dim") or 0)
            if cfg_dim and dim and cfg_dim != dim:
                raise MixtralExportError(
                    f"config head_dim {cfg_dim} != q_norm width {dim}; the "
                    "checkpoint's attention geometry is inconsistent")
    cfg = _target_config(cfg_raw, info, hidden, chunk, expert_scale=scale,
                        target=target)
    if int(cfg.get("hidden_size", hidden)) != hidden:
        warnings.append(
            f"config hidden_size={cfg['hidden_size']} != tensor hidden={hidden}; "
            f"using {hidden}"
        )
        cfg["hidden_size"] = hidden

    # ---- output sizing + dir policy ---------------------------------------
    total_bytes = 0
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            target_name = renames.get(name, name)
            if target_name is None:
                continue
            if scale is not None and scale != 1.0 and _is_down(target_name, target):
                total_bytes += st_io.nbytes_of(sh.shape(name), "F32")
            else:
                total_bytes += sh.nbytes(name)
    if synth_output is not None:
        total_bytes += where[synth_output].nbytes(synth_output)
    shard_bytes = max(1, int(float(shard_size_mb) * 1024 * 1024))
    n_shards = max(1, min(99999, math.ceil(total_bytes / shard_bytes)))
    target_bytes = math.ceil(total_bytes / n_shards)

    if os.path.isdir(dst) and os.listdir(dst):
        if not force:
            raise MixtralExportError(
                f"output directory {dst} is not empty; pass --force to overwrite "
                "(only *.safetensors and *.json are removed)"
            )
        for entry in os.listdir(dst):
            if (entry.endswith(".safetensors") or entry.endswith(".json")
                    or entry == "tokenizer.model" or entry.endswith(".jinja")):
                os.remove(os.path.join(dst, entry))
                log(f"[mixtral] removed stale {entry}")
    os.makedirs(dst, exist_ok=True)

    writer = surgery.ShardWriter(dst, n_shards, target_bytes,
                                 metadata={"format": "pt"})
    n_out = 0
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            target_name = renames.get(name, name)
            if target_name is None:
                continue
            arr = sh.get(name)
            if scale is not None and scale != 1.0 \
                    and _is_down(target_name, target):
                writer.add(target_name, np.asarray(arr, dtype=np.float32) * scale, "F32")
            else:
                writer.add(target_name, arr, sh.dtype(name))
            n_out += 1
    if synth_output is not None:
        sh = where[synth_output]
        writer.add("lm_head.weight", sh.get(synth_output), sh.dtype(synth_output))
        n_out += 1
    writer.close()

    index = {
        "metadata": {"total_size": total_bytes},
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
        if os.path.isfile(os.path.join(src, "tokenizer.model")):
            shutil.copy2(os.path.join(src, "tokenizer.model"),
                         os.path.join(dst, "tokenizer.model"))

    elapsed = time.time() - started
    renamed = sum(1 for k, v in renames.items() if v is not None and v != k)
    log(f"[mixtral] {n_out} tensors -> {len(writer.files)} shard(s) "
        f"({total_bytes / 1048576:.1f} MiB), {renamed} renamed, {elapsed:.1f}s")
    return MixtralExportResult(
        out_dir=dst, shards=list(writer.files), layers=info["layers"],
        experts=info["experts"], top_k=top_k, tensors=n_out,
        total_bytes=int(total_bytes), seconds=elapsed, prefix_map=prefix_map,
        expert_scale=scale, target=target, warnings=warnings,
    )


def _is_down(name: str, target: str) -> bool:
    """True for an expert down-projection tensor of `target`."""
    if target == "mixtral":
        return bool(re.match(
            r"^model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.w2\.weight$", name))
    return bool(re.match(
        r"^model\.layers\.\d+\.mlp\.experts\.\d+\.down_proj\.weight$", name))


def auto_expert_scale(cfg_raw: dict, experts: int) -> float | None:
    """E when the converted config claims exact reconstruction (k == E, ones router)."""
    exact = ((cfg_raw.get("dense2moe") or {}).get("exact_reconstruction") or {})
    if exact.get("holds"):
        return float(experts)
    return None


def format_result(res: MixtralExportResult) -> str:
    label = {"mixtral": "Mixtral HF layout",
             "qwen2moe": "Qwen2Moe HF layout",
             "qwen3moe": "Qwen3Moe HF layout"}.get(res.target, res.target)
    lines = [
        f"{label}: {res.out_dir}",
        f"  layers {res.layers}  experts {res.experts}  top_k {res.top_k}  "
        f"tensors {res.tensors}  {res.total_bytes / 1048576:.2f} MiB",
        f"  shards {len(res.shards)}",
    ]
    if res.expert_scale not in (None, 1.0):
        lines.append(f"  expert w2 scaled by {res.expert_scale:g}")
    moved = {b: n for b, n in res.prefix_map.items() if b != n}
    if moved:
        for base, newbase in sorted(moved.items()):
            lines.append(f"  {base} -> {newbase}")
    else:
        lines.append("  layer prefixes already canonical (model.layers.N)")
    for w in res.warnings:
        lines.append(f"  [warn] {w}")
    return "\n".join(lines)

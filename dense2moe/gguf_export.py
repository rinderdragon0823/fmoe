"""GGUF export for a converted dense2moe model, driven by upstream llama.cpp.

Two honest modes (all steps are the *upstream* toolchain - no hand-rolled GGUF
writer):

    moe         converted -> HF-Mixtral layout -> convert_hf_to_gguf.py
                (only where llama.cpp actually has an MoE graph: the
                Llama/Mistral/Qwen-2 family)

    collapsed   converted -> collapse -> original dense HF layout
                -> convert_hf_to_gguf.py
                (GPT-2/Falcon/MPT/BERT/T5/Phi-3/GPT-NeoX: llama.cpp has no MoE
                graph for these, so a Mixtral-labelled file would be a lie and
                would not load)

`mode="auto"` picks `moe` when the source family has an MoE graph and the
checkpoint fits the Mixtral tensor layout, and `collapsed` otherwise, printing
why.  `capability()` / `matrix_table()` are the same decision as data, exposed
as ``export-gguf --matrix``.

Nothing here writes into the user's model directories except the requested
`--out` file; binary/source/venv land under a scratch root
(default ``%TEMP%/dense2moe-gguf``) so the repo stays clean.  The export venv
is reproducible from ``requirements-gguf.txt``, which this module writes into
the project.  Environment overrides:

    DENSE2MOE_LLAMACPP     existing llama.cpp bin dir (or llama-cli.exe path)
    DENSE2MOE_GGUF_SCRATCH scratch root
    DENSE2MOE_GGUF_PYTHON  python.exe of a venv with gguf+torch (skips uv)
    DENSE2MOE_GGUF_SRC     existing llama.cpp checkout (dir with convert_hf_to_gguf.py)
    DENSE2MOE_GGUF_NO_NET  "1" -> never touch the network (offline test mode)
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

from . import archmap, collapse, hf_native, mixtral_hf

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VENV = os.path.join(PROJECT_DIR, ".venv-gguf")
RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"

# The build this exporter was validated against.  Newer builds are allowed but
# never silently: `ensure_llamacpp` compares the reported build number and adds
# a warning, and `export_gguf` carries it into the result and the printed report.
PINNED_BUILD = 12777
PINNED_TAG = f"b{PINNED_BUILD}"

REQUIREMENTS_NAME = "requirements-gguf.txt"
# Pinned to the versions the export was validated against (CPython 3.12 venv,
# llama.cpp build 12777).  Unpinned deps are the one way this pipeline can
# break silently after a publish, so keep the critical ones exact and only
# bound the rest.  `requirements_text()` is the single source of truth.
PY_DEPS = [
    "numpy>=2,<3",
    "gguf==0.19.0",
    "sentencepiece==0.2.3",
    "safetensors>=0.4,<1",
    "transformers==5.24.1",
]
PY_TORCH = "torch==2.15.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"

NO_MOE_REASON = (
    "llama.cpp has no MoE graph for this architecture: LLM_ARCH_{arch} is a dense "
    "graph with no expert tensors, so a file labelled MoE cannot be loaded. The "
    "collapsed (dense) export writes the original layout instead"
)

# family -> what is genuinely possible.  `moe_gguf` is about the *runtime*: a
# converter that can emit a Mixtral-shaped file is not enough, the loader and
# graph have to understand block_sparse_moe.
CAPABILITY = {
    "llama": {
        "label": "llama / mistral / qwen2-3 / smollm / gemma / olmo",
        "moe_gguf": True,
        "auto": ("llama: llama.cpp has the Mixtral MoE graph "
                 "(n_expert/n_expert_used), so the converted experts map 1:1"),
        "moe_reason": (
            "llama.cpp implements this family's MoE graph (Mixtral block_sparse_moe, "
            "n_expert/n_expert_used); dense2moe's expert tensor layout maps 1:1"
        ),
        "collapsed": True,
        "runtime": "text generation (llama-cli/llama-completion) + perplexity",
    },
    "qwen2": {
        "label": "qwen2 / qwen2.5 dense (no qk-norm)",
        "moe_gguf": False,
        "auto": ("qwen2: QWEN2MOE needs a shared expert (ffn_gate_inp_shexp + the "
                 "three SHeXP matrices) that a dense checkpoint does not have; a "
                 "synthesized all-zero shared expert loads but produces NaN "
                 "logits in b12777 (verified with and without attention biases), "
                 "so dense Qwen2 is exported collapsed"),
        "moe_reason": (
            "QWEN2MOE requires a shared expert that a dense2moe conversion cannot "
            "create; a zero shared expert is mathematically neutral but the "
            "b12777 graph produced NaN logits with one (width 1 and chunk-width, "
            "with and without q/k/v biases, expert_scale 1 and 4). Dense Qwen2 is "
            "exported collapsed instead; dense Qwen3 has no shared expert and does "
            "export as qwen3moe"
        ),
        "collapsed": True,
        "runtime": "text generation + perplexity (dense arch=qwen2)",
    },
    "qwen3": {
        "label": "qwen3 dense (q_norm/k_norm)",
        "moe_gguf": True,
        "auto": ("qwen3: llama.cpp has the QWEN3MOE graph (Qwen3MoeForCausalLM) and "
                 "QWEN3MOE requires self_attn.q_norm/k_norm, which dense Qwen3 "
                 "already carries"),
        "moe_reason": (
            "llama.cpp implements QWEN3MOE, including the q/k RMSNorm tensors a "
            "dense Qwen3 checkpoint already has; the experts replace the dense FFN"
        ),
        "collapsed": True,
        "runtime": "text generation + perplexity (arch=qwen3moe)",
    },
    "deepseek": {
        "label": "deepseek dense (deepseek-llm / coder, MQA)",
        "moe_gguf": True,
        "auto": ("deepseek: dense DeepSeek is Llama-graph compatible (MQA carried as "
                 "head_count_kv), so it is exported as arch=llama with "
                 "expert_count/n_expert_used; deepseek2/deepseek3 are NOT targeted "
                 "because they need MLA tensors a dense checkpoint does not have"),
        "moe_reason": (
            "dense DeepSeek uses the Llama tensor layout and the Llama graph, which "
            "carries the Mixtral-style expert tensors; MLA (deepseek2/3) is a "
            "different architecture and is not a valid target"
        ),
        "collapsed": True,
        "runtime": "text generation + perplexity (arch=llama, n_expert=E)",
    },
    "gemma": {
        "label": "gemma / gemma2 / gemma3 dense",
        "moe_gguf": False,
        "auto": ("gemma: no Gemma MoE arch for a gemma3 dense base - gemma3moe does "
                 "not exist upstream (it is the third-party tardellirs patch); "
                 "collapsing to the original dense layout"),
        "moe_reason": (
            "no Gemma MoE arch upstream (gemma3moe is the third-party tardellirs "
            "patch); gemma3n/gemma4 are different architectures, not a drop-in for "
            "a gemma3 dense base. gemma4 does carry expert tensor slots upstream "
            "(experts.down_proj + router.proj) but needs its own layer_types, KV "
            "sharing, gemma4 tokenizer and per-layer input embeddings, so a gemma3 "
            "dense checkpoint cannot be written into it"
        ),
        "collapsed": True,
        "runtime": "text generation via Gemma/Gemma2/Gemma3 (dense)",
    },
    "updown": {
        "label": "gpt_neox (up+down only MLP)",
        "moe_gguf": False,
        "auto": (
                 "gpt_neox: llama.cpp has no MoE graph for GPT-NeoX (dense arch, no "
                 "expert tensors); collapsing to the original dense layout"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="GPTNEOX"),
        "collapsed": True,
        "runtime": "text generation via GPTNeoXForCausalLM",
    },
    "phi3": {
        "label": "phi3 (fused gate_up_proj)",
        "moe_gguf": False,
        "auto": (
                 "phi3: llama.cpp has no MoE graph for Phi-3 (dense arch, no expert "
                 "tensors); collapsing to the original dense layout"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="PHI3"),
        "collapsed": True,
        "runtime": "text generation via Phi3ForCausalLM",
    },
    "gpt2": {
        "label": "gpt2 (Conv1D c_fc/c_proj)",
        "moe_gguf": False,
        "auto": (
                 "gpt2: llama.cpp has no MoE graph for GPT-2 (dense GPT2 arch, no "
                 "expert tensors); collapsing to the original dense layout"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="GPT2"),
        "collapsed": True,
        "runtime": "text generation via GPT2LMHeadModel (Conv1D orientation)",
    },
    "falcon": {
        "label": "falcon / bloom (dense_h_to_4h)",
        "moe_gguf": False,
        "auto": (
                 "falcon/bloom: llama.cpp has no MoE graph for Falcon/Bloom (dense "
                 "arch, no expert tensors); collapsing to the original dense layout"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="FALCON"),
        "collapsed": True,
        "runtime": "text generation via FalconForCausalLM",
    },
    "mpt": {
        "label": "mpt (ffn.up_proj/down_proj)",
        "moe_gguf": False,
        "auto": (
                 "mpt: llama.cpp has no MoE graph for MPT (dense arch, no expert "
                 "tensors); collapsing to the original dense layout"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="MPT"),
        "collapsed": True,
        "runtime": "text generation via MPTForCausalLM",
    },
    "bert": {
        "label": "bert (encoder, intermediate/output.dense)",
        "moe_gguf": False,
        "auto": (
                 "bert: llama.cpp has no MoE graph for BERT (dense encoder, no "
                 "expert tensors); collapsing to the original dense layout (loadable "
                 "as embeddings, no generation)"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="BERT"),
        "collapsed": True,
        "collapsed_note": (
            "llama.cpp's BERT graph is an embedding encoder: no causal-LM head, so "
            "llama-cli/llama-perplexity cannot generate from it (use llama-embedding)"
        ),
        "runtime": "embeddings only (no text generation)",
    },
    "t5": {
        "label": "t5 / mt5 / umt5 (encoder-decoder)",
        "moe_gguf": False,
        "auto": (
                 "t5: llama.cpp has no MoE graph for T5 (dense encoder-decoder, no "
                 "expert tensors); collapsing to the original dense layout (encoder "
                 "only, no generation)"
        ),
        "moe_reason": NO_MOE_REASON.format(arch="T5"),
        "collapsed": True,
        "collapsed_note": (
            "llama.cpp only ships a T5 *encoder* path (t5encoder); there is no "
            "decoder generation or perplexity binary for T5, so the GGUF builds "
            "and loads but cannot be sampled"
        ),
        "runtime": "encoder only (no generation)",
    },
}

MOE_FAMILIES = frozenset(f for f, c in CAPABILITY.items() if c["moe_gguf"])

# source `model_type` -> matrix family.  These families have a runtime MoE graph
# but a layout that differs from Mixtral, so the archmap adapter name ("llama")
# is not enough to decide the export.
SPECIFIC_FAMILIES = {
    "qwen2": "qwen2", "qwen2_5": "qwen2",
    "qwen3": "qwen3",
    "deepseek": "deepseek",
    "gemma": "gemma", "gemma2": "gemma", "gemma3": "gemma",
}

# MoE *target layouts* (what a converted dir can be written as).  A family can
# have a MoE graph in llama.cpp and still not fit any layout: Gemma's embedding
# normaliser / attention softcapping / query_pre_attn_scalar and DeepSeek-V2/V3's
# MLA have no slot in MIXTRAL or QWEN{2,3}MOE.
LAYOUTS = (
    {
        "layout": "mixtral", "arch": "MIXTRAL",
        "sources": "llama / mistral / smollm / olmo / deepseek-llm (the Llama "
                   "tensor layout + MQA via head_count_kv)",
        "qk_norm": False, "moe_gguf": True,
        "note": "n_expert/n_expert_used; router renormalisation compensated by "
                "expert_scale=auto",
    },
    {
        "layout": "qwen3moe", "arch": "QWEN3MOE",
        "sources": "qwen3 dense (per-head q_norm/k_norm), qwen3-next",
        "qk_norm": True, "moe_gguf": True,
        "note": "attn_q_norm/attn_k_norm have real GGUF slots, so qk-norm "
                "checkpoints are exportable instead of being collapsed",
    },
    {
        "layout": "qwen2moe", "arch": "QWEN2MOE",
        "sources": "qwen2 / qwen2.5 dense checkpoints (no qk-norm)",
        "qk_norm": False, "moe_gguf": False,
        "note": "QWEN2MOE needs a shared expert (ffn_gate_inp_shexp + gate/up/down "
                "SHeXP matrices) that a dense2moe conversion does not have. A "
                "synthesized all-zero shared expert loads but produced NaN logits "
                "in b12777 (width 1 and chunk width, with and without q/k/v "
                "biases, expert_scale 1 and 4), so dense Qwen2 is exported "
                "collapsed; dense Qwen3 (no shared expert) does export as qwen3moe",
    },
    {
        "layout": "(none) gemma", "arch": "-",
        "sources": "gemma / gemma2 / gemma3 / gemma3n / gemma4",
        "qk_norm": False, "moe_gguf": False,
        "note": "no Gemma MoE arch for a gemma3 dense base: gemma3moe is a "
                "third-party patch, not upstream. gemma4 does carry expert "
                "tensor slots upstream (experts.down_proj + router.proj) but "
                "needs layer_types, KV sharing, the gemma4 tokenizer and "
                "per-layer input embeddings, so it is not a drop-in; gemma3n is "
                "likewise its own arch -> collapsed (native GEMMA arch)",
    },
    {
        "layout": "(none) deepseek v2/v3", "arch": "-",
        "sources": "deepseek_v2 / deepseek_v3",
        "qk_norm": False, "moe_gguf": False,
        "note": "MLA (q_a_proj/q_a_layernorm/kv_a_proj_with_mqa) and fine-grained "
                "shared experts have no MIXTRAL/QWEN slot -> collapsed",
    },
)

BUILD_RE = re.compile(r"\bbuild\s+(\d+)")


class GGUFExportError(RuntimeError):
    pass


def _log_default():
    return lambda *a: print(*a, file=sys.stderr)


def _run(cmd, *, cwd=None, timeout=3600, log=None, env=None):
    log = log or _log_default()
    log("[cmd] " + subprocess.list2cmdline([str(c) for c in cmd]))
    try:
        proc = subprocess.run(
            [str(c) for c in cmd], cwd=cwd, timeout=timeout, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as exc:
        raise GGUFExportError(f"executable not found: {cmd[0]} ({exc})") from None
    return proc


def _tail(text: str, n: int = 40) -> str:
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _which(name: str):
    return shutil.which(name)


# --------------------------------------------------------------------------- #
# capability matrix
# --------------------------------------------------------------------------- #

def capability(family: str) -> dict:
    """What is genuinely possible for one source family (copy, safe to mutate)."""
    key = str(family or "").strip().lower()
    if key in CAPABILITY:
        entry = dict(CAPABILITY[key])
    else:
        entry = {
            "label": f"unknown family {family!r}", "moe_gguf": False,
            "moe_reason": (
                f"{family!r} is not a family dense2moe can export; supported: "
                + ", ".join(sorted(CAPABILITY))
            ),
            "collapsed": False, "runtime": "unknown",
        }
    entry["family"] = key
    return entry


def matrix_rows() -> list:
    rows = []
    for family in ("llama", "qwen2", "qwen3", "deepseek", "gemma",
                   "updown", "phi3", "gpt2", "falcon", "mpt", "bert", "t5"):
        cap = CAPABILITY[family]
        if cap["moe_gguf"]:
            mode, why = "moe", cap["moe_reason"]
        elif cap.get("collapsed"):
            mode, why = "collapsed", cap["moe_reason"]
        else:
            mode, why = "none", cap["moe_reason"]
        rows.append({
            "family": family, "label": cap["label"], "mode": mode,
            "moe_gguf": bool(cap["moe_gguf"]),
            "collapsed": bool(cap.get("collapsed")), "reason": why,
            "runtime": cap.get("runtime"),
            "note": cap.get("collapsed_note"),
        })
    return rows


def matrix_table() -> str:
    """Human-readable capability matrix (also the body of `--matrix`)."""
    rows = matrix_rows()
    width = max(len(r["family"]) for r in rows)
    lines = [
        "dense2moe GGUF capability matrix (llama.cpp b{:d})".format(PINNED_BUILD),
        "",
        f"{'family':<{width}}  {'auto mode':<10} {'moe gguf':<8} runtime",
        "-" * (width + 10 + 9 + 60),
    ]
    for r in rows:
        lines.append(
            f"{r['family']:<{width}}  {r['mode']:<10} "
            f"{('yes' if r['moe_gguf'] else 'no'):<8} {r['runtime']}")
    lines.append("")
    lines.append("why:")
    for r in rows:
        lines.append(f"  {r['family']}: {r['reason']}")
        if r.get("note"):
            lines.append(f"    -> {r['note']}")
    return "\n".join(lines)


def layout_rows() -> list:
    """Target-layout matrix: which MoE layout each source family can be written as."""
    return [dict(r) for r in LAYOUTS]


def layout_table() -> str:
    width = max(len(r["layout"]) for r in LAYOUTS)
    lines = [
        "dense2moe MoE target layouts (converted dir -> HF layout -> GGUF)",
        "",
        f"{'layout':<{width}}  {'gguf arch':<12} {'moe gguf':<8} sources",
        "-" * (width + 12 + 9 + 60),
    ]
    for r in LAYOUTS:
        lines.append(f"{r['layout']:<{width}}  {r['arch']:<12} "
                     f"{('yes' if r['moe_gguf'] else 'no'):<8} {r['sources']}")
    lines.append("")
    lines.append("why:")
    for r in LAYOUTS:
        lines.append(f"  {r['layout']}: {r['note']}")
    return "\n".join(lines)


def source_config(converted_dir) -> dict:
    """config.json of a converted dir ({} when absent/unreadable)."""
    path = os.path.join(os.path.abspath(str(converted_dir)), "config.json")
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def layout_gap(cfg_raw: dict) -> str | None:
    """Why a llama-family checkpoint still cannot be written as any MoE layout."""
    cfg = dict(cfg_raw)
    block = cfg.get("dense2moe") or {}
    mt = str(block.get("source_model_type") or cfg.get("model_type") or "").lower()
    archs = " ".join(map(str, cfg.get("architectures") or [])).lower()
    if mt in ("deepseek_v2", "deepseek_v3") or "deepseekv" in archs:
        return ("DeepSeek-V2/V3 uses MLA attention (q_a_proj/q_a_layernorm/"
                "kv_a_proj_with_mqa); MIXTRAL and QWEN*MOE have no MLA slots")
    gemma = mt.startswith("gemma") or "gemma" in archs
    if gemma:
        if mt in ("gemma3n", "gemma4") or "gemma3n" in archs or "gemma4" in archs:
            return ("no Gemma MoE arch for a gemma3 dense base: gemma3moe is a "
                    "third-party patch, and gemma3n/gemma4 are separate "
                    "architectures (gemma4 has expert slots upstream but needs "
                    "layer_types, KV sharing and its own tokenizer), not a "
                    "drop-in for this checkpoint")
        if mt in ("gemma2", "gemma3") or cfg.get("attn_logit_softcapping") \
                or cfg.get("query_pre_attn_scalar"):
            return (f"{mt or 'gemma'}: attention logit softcapping / "
                    "query_pre_attn_scalar are not in the Mixtral graph")
        if mt == "gemma" or "gemmaforcausallm" in archs:
            return ("gemma: the embedding normaliser (sqrt(hidden_size)) is not "
                    "in the Mixtral graph")
    return None


def detect_family(converted_dir, log=None) -> str:
    """Source MLP convention of a converted dir (config first, names as fallback)."""
    src = os.path.abspath(str(converted_dir))
    cfg_raw = {}
    path = os.path.join(src, "config.json")
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                cfg_raw = json.load(f)
        except (OSError, ValueError):
            cfg_raw = {}
    block = dict((cfg_raw.get("dense2moe") or {}))
    # a recorded Qwen/DeepSeek/Gemma model_type is more specific than the MLP
    # convention ("llama"), and it is what decides the MoE layout
    specific = str(block.get("source_model_type") or "").strip().lower()
    if specific in SPECIFIC_FAMILIES:
        return SPECIFIC_FAMILIES[specific]
    name = str(block.get("source_mlp_convention") or "").strip().lower()
    if name in CAPABILITY:
        return name
    mt = str(block.get("source_model_type") or cfg_raw.get("model_type") or "").lower()
    if mt:
        try:
            return archmap.convention(mt).name
        except archmap.DetectionError:
            pass
    if not os.path.isdir(src):
        raise GGUFExportError(
            f"--dir {src} does not exist; pass the output directory of "
            "`dense2moe convert`"
        )
    names = []
    for entry in sorted(os.listdir(src)):
        if entry.endswith(".safetensors"):
            from . import st_io
            try:
                names += st_io.Shard(os.path.join(src, entry)).keys()
            except (OSError, ValueError):
                continue
    joined = "\n".join(names)
    guesses = (
        ("gpt2", re.compile(r"(?:^|\.)attn\.c_attn\.weight$", re.M)),
        ("falcon", re.compile(r"self_attention\.query_key_value\.weight$", re.M)),
        ("mpt", re.compile(r"^transformer\.blocks\.\d+\.", re.M)),
        ("bert", re.compile(r"^bert\.encoder\.layer\.\d+\.", re.M)),
        ("t5", re.compile(r"^(?:encoder|decoder)\.block\.\d+\.", re.M)),
        ("updown", re.compile(r"layers\.\d+\.mlp\.up_proj\.weight$", re.M)),
    )
    for family, rx in guesses:
        if rx.search(joined):
            if log:
                log(f"[gguf] family inferred from tensor names: {family}")
            return family
    if log:
        log("[gguf] family not recorded in config; assuming llama")
    return "llama"


def converted_tensor_names(converted_dir) -> list:
    """Tensor names of a converted dir (index first, headers otherwise)."""
    src = os.path.abspath(str(converted_dir))
    index = os.path.join(src, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index, "r", encoding="utf-8-sig") as f:
                return list((json.load(f).get("weight_map") or {}).keys())
        except (OSError, ValueError):
            pass
    names: list = []
    if os.path.isdir(src):
        from . import st_io
        for entry in sorted(os.listdir(src)):
            if entry.endswith(".safetensors"):
                try:
                    names += st_io.Shard(os.path.join(src, entry)).keys()
                except (OSError, ValueError):
                    continue
    return names


def choose_mode(converted_dir, mode: str = "auto", *, log=None) -> tuple:
    """Return ``(mode, reason, family)`` for `auto|moe|collapsed`."""
    mode = str(mode or "auto").strip().lower()
    if mode not in ("auto", "moe", "collapsed"):
        raise GGUFExportError(
            f"--mode must be auto, moe or collapsed (got {mode!r})"
        )
    family = detect_family(converted_dir, log=log)
    cap = capability(family)
    if mode == "auto":
        if cap["moe_gguf"]:
            gap = layout_gap(source_config(converted_dir))
            if gap:
                return "collapsed", (
                    f"{family}: llama.cpp has the MoE graph, but cannot represent "
                    f"this checkpoint in any MoE layout ({gap}); collapsing to "
                    "the original dense layout instead"), family
            # the graph exists, but the *checkpoint* still has to fit the Mixtral
            # tensor set (qwen3 q_norm, a shared mlp bias, a non-llama
            # attention layout ...). Check that here, so `auto` never picks a
            # path it already knows will be refused.
            names = converted_tensor_names(converted_dir)
            if names:
                target, target_why = mixtral_hf.select_target(names, family)
                errors = []
                for cand in _dedup(target, "mixtral"):
                    try:
                        mixtral_hf.plan_names(names, drop_shared_bias=False,
                                              target=cand)
                    except mixtral_hf.MixtralExportError as exc:
                        errors.append(f"{cand}: {str(exc).splitlines()[0]}")
                        continue
                    if cand == "mixtral":
                        return "moe", cap.get("auto") or (
                            f"{family}: {cap['moe_reason']}"), family
                    return "moe", (
                        f"{family}: {target_why}; target layout {cand} "
                        f"(llama.cpp has the MoE graph)"), family
                return "collapsed", (
                    f"{family}: llama.cpp has the MoE graph, but cannot represent "
                    f"this checkpoint in any MoE layout ({errors[-1]}); "
                    "collapsing to the original dense layout instead"), family
            return "moe", cap.get("auto") or f"{family}: {cap['moe_reason']}", family
        return "collapsed", cap.get("auto") or (
            f"{family}: llama.cpp has no MoE graph for {family}; exporting the "
            "original dense layout instead"), family
    if mode == "moe":
        return "moe", cap["moe_reason"], family
    return "collapsed", (
        f"{family}: collapsed export requested; the original dense layout is "
        "written back instead of a MoE file"), family


def _dedup(*items):
    seen = set()
    out = []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


# --------------------------------------------------------------------------- #
# llama.cpp binaries
# --------------------------------------------------------------------------- #

def _scratch_root(root=None) -> str:
    root = root or os.environ.get("DENSE2MOE_GGUF_SCRATCH") \
        or os.path.join(tempfile.gettempdir(), "dense2moe-gguf")
    os.makedirs(root, exist_ok=True)
    return os.path.abspath(root)


def _exe(name: str) -> str:
    return name + (".exe" if os.name == "nt" else "")


def find_bin_dir(hint=None, root=None) -> str | None:
    """Locate a directory containing llama-cli; None when nothing is installed."""
    cands = []
    if hint:
        cands.append(hint)
    if os.environ.get("DENSE2MOE_LLAMACPP"):
        cands.append(os.environ["DENSE2MOE_LLAMACPP"])
    if root:
        cands.append(root)
    cands.append(_scratch_root(root))
    for cand in cands:
        if not cand:
            continue
        p = os.path.abspath(str(cand))
        if os.path.isfile(p) and os.path.basename(p).startswith("llama-cli"):
            return os.path.dirname(p)
        if os.path.isdir(p):
            if os.path.isfile(os.path.join(p, _exe("llama-cli"))):
                return p
            for dirpath, _dirs, files in os.walk(p):
                if _exe("llama-cli") in files:
                    return dirpath
    return None


def llama_version(bin_dir, *, log=None) -> str:
    exe = os.path.join(str(bin_dir), _exe("llama-cli"))
    proc = _run([exe, "--version"], timeout=120, log=log)
    for line in (proc.stdout or "").splitlines():
        if "version:" in line or "build" in line.lower():
            return line.strip()
    return (proc.stdout or "").strip()


def build_number(version_text) -> int | None:
    """``version: 1.1.0-dev (build 12777, commit ...)`` -> 12777."""
    m = BUILD_RE.search(str(version_text or ""))
    return int(m.group(1)) if m else None


def pin_warning(version_text) -> str | None:
    build = build_number(version_text)
    if build is None:
        return (f"could not read the llama.cpp build number from {version_text!r}; "
                f"the export was validated against build {PINNED_BUILD} and newer "
                "builds may change GGUF metadata or CLI flags")
    if build != PINNED_BUILD:
        newer = "newer" if build > PINNED_BUILD else "older"
        return (f"llama.cpp build {build} is {newer} than the pinned build "
                f"{PINNED_BUILD}; this exporter was validated against "
                f"{PINNED_BUILD} and refuses to pretend the behaviour is identical "
                "- if the GGUF layout or the CLI flags changed, re-pin "
                "PINNED_BUILD after re-running the test suite")
    return None


def _platform_asset_suffix() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if system == "windows":
        return f"bin-win-cpu-{arch}.zip"
    if system == "darwin":
        return f"bin-macos-{arch}.tar.gz"
    return f"bin-ubuntu-{arch}.tar.gz"


def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={
        "User-Agent": "dense2moe-gguf-export",
        "Accept": "application/vnd.github+json",
    })
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dest: str, *, log=None) -> str:
    log = log or _log_default()
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    log(f"[gguf] downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        step = 10 * 1024 * 1024
        mark = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done - mark >= step:
                mark = done
                pct = f" ({100 * done // total}%)" if total else ""
                log(f"[gguf]   {done / 1048576:.1f} MiB{pct}")
    if total and done != total:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise GGUFExportError(
            f"{url}: downloaded {done} of {total} bytes; the connection dropped. "
            f"Re-run the export (the partial file was removed)"
        )
    os.replace(tmp, dest)
    return dest


def verify_archive(path, *, log=None) -> dict:
    """Check archive integrity (every CRC) before extracting.

    A truncated or corrupted release zip used to surface as a confusing
    "llama-cli not found" after extraction; this raises with the file name and
    the fix instead, and confirms the archive really contains the binaries.
    """
    path = str(path)
    if not os.path.isfile(path):
        raise GGUFExportError(f"{path}: archive missing")
    names = []
    try:
        if path.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                if bad is not None:
                    raise GGUFExportError(
                        f"{path}: corrupt member {bad!r} (CRC mismatch) - delete "
                        "the file and re-run the export to download it again"
                    )
                names = z.namelist()
        else:
            with tarfile.open(path, "r:gz") as t:
                for member in t.getmembers():
                    if member.isfile():
                        fh = t.extractfile(member)
                        if fh is not None:
                            while fh.read(1 << 20):
                                pass
                        names.append(member.name)
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
        raise GGUFExportError(
            f"{path}: archive is not readable ({exc}); delete it and re-run the "
            "export so it is downloaded again"
        ) from None
    if not names:
        raise GGUFExportError(
            f"{path}: archive is empty (no members); delete it and re-run"
        )
    if not any(os.path.basename(n).startswith("llama-cli") for n in names):
        raise GGUFExportError(
            f"{path}: archive has {len(names)} members but no llama-cli binary; "
            "the platform asset is not a llama.cpp CPU build - delete the file "
            "and pass --llamacpp-rev with a known good release tag"
        )
    if log:
        log(f"[gguf] archive ok: {path} ({len(names)} members)")
    return {"path": path, "members": len(names),
            "llama_cli": [n for n in names if os.path.basename(n).startswith("llama-cli")]}


def _extract(archive: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive, "r:gz") as t:
            t.extractall(dest)


def latest_release(version=None, *, log=None) -> dict:
    """Resolve a llama.cpp release that ships a CPU binary for this platform.

    Defaults to the pinned build: the exporter's tensor mapping and CLI flags
    were validated against it, and silently picking "whatever is newest" is
    exactly how a working pipeline becomes a bug report.
    """
    log = log or _log_default()
    suffix = _platform_asset_suffix()
    version = version or PINNED_TAG
    if version:
        try:
            data = _http_json(f"{RELEASES_API}/tags/{version}")
            releases = [data]
        except Exception as exc:
            raise GGUFExportError(
                f"cannot resolve llama.cpp release {version!r} ({exc}). The pinned "
                f"build is {PINNED_TAG}; if upstream dropped that tag, pass "
                "--llamacpp-rev <tag> and re-run the test suite before trusting "
                "the export"
            ) from None
        if not any(a["name"].endswith(suffix) for a in data.get("assets", [])):
            raise GGUFExportError(
                f"llama.cpp release {version!r} has no {suffix} asset for this "
                f"platform ({platform.system()} {platform.machine()}); pass "
                "--llamacpp-rev with another tag, or build llama.cpp yourself and "
                "set DENSE2MOE_LLAMACPP"
            )
    else:
        releases = []
        page = 1
        while page <= 3 and not releases:
            batch = _http_json(f"{RELEASES_API}?per_page=30&page={page}")
            if not batch:
                break
            for rel in batch:
                names = [a["name"] for a in rel.get("assets", [])]
                if any(n.endswith(suffix) for n in names):
                    releases = [rel]
                    break
            page += 1
    if not releases:
        raise GGUFExportError(
            f"no llama.cpp release with a {suffix} asset found "
            "(network blocked, or upstream changed asset names)"
        )
    rel = releases[0]
    asset = next(a for a in rel["assets"] if a["name"].endswith(suffix))
    log(f"[gguf] release {rel['tag_name']} -> {asset['name']}")
    return {
        "tag": rel["tag_name"], "asset": asset["name"],
        "url": asset["browser_download_url"], "size": int(asset.get("size") or 0),
        "suffix": suffix,
    }


def ensure_llamacpp(*, root=None, version=None, bin_dir=None, download=True,
                    log=None) -> dict:
    """Return {bin_dir, llama_cli, llama_perplexity, llama_completion, ...}."""
    log = log or _log_default()
    root = _scratch_root(root)
    warnings: list = []

    found = find_bin_dir(bin_dir, root)
    if found:
        version_line = llama_version(found, log=log)
        warn = pin_warning(version_line)
        if warn:
            warnings.append(warn)
        return {
            "bin_dir": found,
            "llama_cli": os.path.join(found, _exe("llama-cli")),
            "llama_completion": os.path.join(found, _exe("llama-completion")),
            "llama_perplexity": os.path.join(found, _exe("llama-perplexity")),
            "llama_quantize": os.path.join(found, _exe("llama-quantize")),
            "version": version_line,
            "build": build_number(version_line),
            "pinned": not warn, "warnings": warnings,
            "tag": None, "downloaded": False,
        }

    if not download or os.environ.get("DENSE2MOE_GGUF_NO_NET") == "1":
        raise GGUFExportError(
            "no llama.cpp binaries found and downloads are disabled; set "
            "DENSE2MOE_LLAMACPP to a llama.cpp bin directory (it must contain "
            "llama-cli and llama-perplexity)"
        )

    rel = latest_release(version, log=log)
    dest = os.path.join(root, f"llama-{rel['tag']}")
    archive = os.path.join(root, rel["asset"])
    if not os.path.isfile(archive):
        _download(rel["url"], archive, log=log)
    try:
        verify_archive(archive, log=log)
    except GGUFExportError:
        # a cached archive from an interrupted download is the usual cause
        try:
            os.remove(archive)
        except OSError:
            pass
        raise
    if not find_bin_dir(dest, root):
        log(f"[gguf] extracting {rel['asset']} -> {dest}")
        _extract(archive, dest)
    found = find_bin_dir(dest, root)
    if not found:
        raise GGUFExportError(
            f"extracted {rel['asset']} but found no llama-cli{_exe('')} inside "
            f"{dest}; delete {archive} and re-run, or set DENSE2MOE_LLAMACPP"
        )
    version_line = llama_version(found, log=log)
    warn = pin_warning(version_line)
    if warn and rel["tag"] != PINNED_TAG:
        warnings.append(warn)
    return {
        "bin_dir": found,
        "llama_cli": os.path.join(found, _exe("llama-cli")),
        "llama_completion": os.path.join(found, _exe("llama-completion")),
        "llama_perplexity": os.path.join(found, _exe("llama-perplexity")),
        "llama_quantize": os.path.join(found, _exe("llama-quantize")),
        "version": version_line,
        "build": build_number(version_line),
        "pinned": rel["tag"] == PINNED_TAG,
        "warnings": warnings,
        "tag": rel["tag"], "downloaded": True,
    }


# --------------------------------------------------------------------------- #
# reproducible export venv
# --------------------------------------------------------------------------- #

def requirements_text(*, python: str = "3.12") -> str:
    """The pinned dependency set of the export venv (written into the project)."""
    lines = [
        f"# dense2moe GGUF export venv - reproducible set for llama.cpp {PINNED_TAG}",
        "# generated by dense2moe.gguf_export.ensure_venv(); edit PY_DEPS/PY_TORCH",
        "# there, not here - this file is rewritten on every export.",
        f"# python {python} (CPython), CPU only",
        f"--extra-index-url {TORCH_INDEX}",
        *PY_DEPS,
        PY_TORCH,
        "",
    ]
    return "\n".join(lines)


def write_requirements(path=None, *, python: str = "3.12") -> str:
    """Emit the requirements file into the project (idempotent) and return its path."""
    path = os.path.abspath(path or os.path.join(PROJECT_DIR, REQUIREMENTS_NAME))
    text = requirements_text(python=python)
    old = None
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            old = f.read()
    if old != text:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return path


def _venv_python(venv_dir: str) -> str:
    if os.name == "nt":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def ensure_venv(*, venv_dir=None, python="3.12", install_missing=True,
                log=None) -> dict:
    """Create/probe an isolated venv with numpy+gguf+transformers+torch."""
    log = log or _log_default()
    req = write_requirements(python=python)
    if os.environ.get("DENSE2MOE_GGUF_PYTHON"):
        py = os.environ["DENSE2MOE_GGUF_PYTHON"]
        if not os.path.isfile(py):
            raise GGUFExportError(f"DENSE2MOE_GGUF_PYTHON={py!r} does not exist")
        return {"python": py, "venv_dir": os.path.dirname(os.path.dirname(py)),
                "created": False, "requirements": req}

    venv_dir = os.path.abspath(venv_dir or DEFAULT_VENV)
    py = _venv_python(venv_dir)
    created = False
    if not os.path.isfile(py):
        uv = _which("uv")
        if not uv:
            raise GGUFExportError(
                f"no venv at {venv_dir} and `uv` is not on PATH; install uv "
                "(https://docs.astral.sh/uv/) or pre-make a venv from "
                f"{req} and point DENSE2MOE_GGUF_PYTHON at its python.exe"
            )
        proc = _run([uv, "venv", "--python", python, venv_dir], timeout=900, log=log)
        if proc.returncode != 0 or not os.path.isfile(py):
            raise GGUFExportError(f"uv venv failed:\n{_tail(proc.stdout)}")
        created = True

    probe = ("import importlib.util\n"
             "missing=[m for m in ['numpy','gguf','sentencepiece','safetensors',"
             "'transformers','torch'] if importlib.util.find_spec(m) is None]\n"
             "print(','.join(missing))\n")
    proc = _run([py, "-c", probe], timeout=300, log=lambda *a: None)
    if proc.returncode != 0:
        raise GGUFExportError(
            f"cannot run {py} to probe the export venv:\n{_tail(proc.stdout)}"
        )
    missing = [m for m in (proc.stdout or "").strip().split(",") if m]
    if missing and not install_missing:
        raise GGUFExportError(
            f"venv {venv_dir} is missing {missing} and installs are disabled; "
            f"install them with `uv pip install --python {py} -r {req}`"
        )
    if missing:
        uv = _which("uv")
        if not uv:
            raise GGUFExportError(
                f"venv {venv_dir} is missing {missing} and `uv` is not on PATH; "
                f"install with `python -m pip install -r {req}` into that venv"
            )
        log(f"[gguf] installing {missing} from {req} (CPU wheels only)")
        proc = _run([uv, "pip", "install", "--python", py, "-r", req],
                    timeout=3600, log=log)
        if proc.returncode != 0:
            raise GGUFExportError(
                f"installing the export venv from {req} failed:\n"
                f"{_tail(proc.stdout)}"
            )
    return {"python": py, "venv_dir": venv_dir, "created": created,
            "requirements": req}


def ensure_source(*, root=None, rev=None, log=None) -> dict:
    """Return a llama.cpp checkout that contains convert_hf_to_gguf.py."""
    log = log or _log_default()
    env_src = os.environ.get("DENSE2MOE_GGUF_SRC")
    if env_src:
        script = os.path.join(env_src, "convert_hf_to_gguf.py")
        if not os.path.isfile(script):
            raise GGUFExportError(
                f"DENSE2MOE_GGUF_SRC={env_src!r} has no convert_hf_to_gguf.py"
            )
        return {"src_dir": os.path.abspath(env_src), "convert_script": script,
                "git_rev": None, "cloned": False}

    root = _scratch_root(root)
    src = os.path.join(root, "llama.cpp")
    script = os.path.join(src, "convert_hf_to_gguf.py")
    if os.path.isfile(script):
        return {"src_dir": src, "convert_script": script,
                "git_rev": _git_rev(src, log), "cloned": False}

    if os.environ.get("DENSE2MOE_GGUF_NO_NET") == "1":
        raise GGUFExportError(
            "llama.cpp source is not cloned and downloads are disabled; set "
            "DENSE2MOE_GGUF_SRC to a llama.cpp checkout"
        )
    git = _which("git")
    if not git:
        raise GGUFExportError(
            "git is not on PATH; clone llama.cpp manually and set DENSE2MOE_GGUF_SRC"
        )
    log("[gguf] sparse-cloning llama.cpp (converter only) into the scratch dir")
    steps = [
        [git, "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
         "https://github.com/ggml-org/llama.cpp.git", src],
        [git, "-C", src, "sparse-checkout", "init", "--cone"],
        [git, "-C", src, "sparse-checkout", "set", "gguf-py", "conversion"],
        [git, "-C", src, "checkout"],
    ]
    if rev:
        steps = [[git, "clone", "--depth", "1", "--branch", rev,
                  "--filter=blob:none", "--no-checkout",
                  "https://github.com/ggml-org/llama.cpp.git", src]] + steps[1:]
    for cmd in steps:
        proc = _run(cmd, timeout=1800, log=log)
        if proc.returncode != 0:
            raise GGUFExportError(f"git step failed: {cmd}\n{_tail(proc.stdout)}")
    if not os.path.isfile(script):
        raise GGUFExportError(f"clone finished but {script} is missing")
    return {"src_dir": src, "convert_script": script,
            "git_rev": _git_rev(src, log), "cloned": True}


def _git_rev(src: str, log=None):
    git = _which("git")
    if not git:
        return None
    proc = _run([git, "-C", src, "log", "-1", "--format=%H %cd", "--date=short"],
                timeout=120, log=lambda *a: None)
    return (proc.stdout or "").strip() or None


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #

def _converter_error(family: str, proc, log_path: str, out_gguf: str) -> GGUFExportError:
    """A converter failure that names the family, the tensor and the fix."""
    text = proc.stdout or ""
    unmapped = re.search(r"Can not map tensor '([^']+)'", text)
    if unmapped:
        tensor = unmapped.group(1)
        return GGUFExportError(
            f"convert_hf_to_gguf.py has no {family} mapping for tensor {tensor!r} "
            f"(exit {proc.returncode}); that tensor has no GGUF slot in the "
            f"{family} graph. Fix: drop it from the export or extend "
            "hf_native's NON_WEIGHT_SUFFIXES if it is a buffer, not a weight. "
            f"Full log {log_path}\n{_tail(text)}"
        )
    if "BPE pre-tokenizer was not recognized" in text \
            or "BPE pre-tokenizer was not recognized" in (proc.stdout or ""):
        return GGUFExportError(
            f"{family}: llama.cpp's converter does not recognise this "
            "checkpoint's BPE pre-tokenizer (tokenizer.json), so it cannot build "
            "the GGUF vocabulary. Fix: export a checkpoint whose tokenizer "
            "llama.cpp knows (a real published model rather than an "
            "hf-internal-testing synthetic one), or replace tokenizer.json with a "
            "compatible one of the same vocab size. Note that this fails before "
            f"any tensor is written, so the weights themselves are not at fault. "
            f"Log {log_path}"
        )
    missing = re.search(r"FileNotFoundError: \[Errno \d+\][^\n]*'([^']+)'", text)
    if missing:
        return GGUFExportError(
            f"convert_hf_to_gguf.py could not read {missing.group(1)!r} for the "
            f"{family} model (exit {proc.returncode}); a tokenizer/aux file is "
            "missing from the converted dir. Fix: re-run `dense2moe convert` with "
            f"the original checkpoint (it copies tokenizer files). Log {log_path}"
            "\n" + _tail(text)
        )
    return GGUFExportError(
        f"convert_hf_to_gguf.py failed for the {family} model "
        f"(exit {proc.returncode}); full log {log_path}\n{_tail(text)}"
    )


def export_gguf(converted_dir, out_gguf, *, mode="auto", mixtral_dir=None,
                native_dir=None, outtype="f16", scratch=None, bin_dir=None,
                venv_dir=None, rev=None, quantize=None, expert_scale=None,
                force=False, source=None, log=None) -> dict:
    """Convert -> (Mixtral | collapsed dense) HF -> GGUF. Returns paths/commands."""
    started = time.time()
    log = log or _log_default()
    root = _scratch_root(scratch)
    out_gguf = os.path.abspath(str(out_gguf))
    if os.path.exists(out_gguf) and not force:
        raise GGUFExportError(f"{out_gguf} exists; pass force=True to overwrite")
    parent = os.path.dirname(out_gguf)
    if parent:
        os.makedirs(parent, exist_ok=True)

    chosen, reason, family = choose_mode(converted_dir, mode, log=log)
    cap = capability(family)
    # family-level refusal first: it names the family, the reason and the matrix
    if chosen == "moe" and not cap["moe_gguf"]:
        raise GGUFExportError(
            f"--mode moe is not possible for the {family} source: "
            f"{cap['moe_reason']}\n\n{matrix_table()}\n\n"
            "Fix: use --mode auto (or --mode collapsed) to export the original "
            "dense layout, which llama.cpp can convert"
        )
    # then checkpoint-level: the graph exists, this checkpoint does not fit it
    if chosen == "moe":
        gap = layout_gap(source_config(converted_dir))
        if gap:
            raise GGUFExportError(
                f"--mode moe cannot represent this {family} checkpoint: {gap}.\n\n"
                + layout_table() +
                "\n\nFix: use --mode collapsed (native dense layout) for it")
    log(f"[gguf] mode {chosen} ({reason})")

    warnings: list = []
    source_meta = {"mode": chosen, "family": family, "reason": reason,
                   "capability": {"moe_gguf": cap["moe_gguf"],
                                  "collapsed": cap["collapsed"]}}

    if chosen == "moe":
        names = converted_tensor_names(converted_dir)
        target, target_why = mixtral_hf.select_target(names, family) if names \
            else ("mixtral", "")
        log(f"[gguf] MoE target layout: {target}")
        # Per-run scratch dir: two exports sharing <scratch>/<target>-hf would
        # interleave shard writes, and force=True would delete the other run's
        # files.  An explicit --mixtral-dir still wins.
        mixtral_dir = os.path.abspath(
            mixtral_dir or os.path.join(
                tempfile.mkdtemp(prefix=f"{target}-hf-", dir=root), "model"))
        scale = expert_scale
        if isinstance(scale, str):
            key = scale.strip().lower()
            if key in ("auto", "exact"):
                cfg_path = os.path.join(os.path.abspath(str(converted_dir)), "config.json")
                cfg = {}
                if os.path.isfile(cfg_path):
                    with open(cfg_path, "r", encoding="utf-8-sig") as f:
                        cfg = json.load(f)
                experts = int(cfg.get("num_local_experts") or 0)
                scale = mixtral_hf.auto_expert_scale(cfg, experts)
                if scale is None:
                    log("[gguf] --expert-scale auto: config claims no exact reconstruction "
                        "(k != E or router not uniform ones); keeping weights unchanged")
            elif key in ("none", "off", ""):
                scale = None
            else:
                try:
                    scale = float(key)
                except ValueError:
                    raise GGUFExportError(
                        f"expert_scale must be 'auto', 'none' or a number, got "
                        f"{expert_scale!r}"
                    ) from None
        log(f"[gguf] step 1/3: {target} HF layout -> {mixtral_dir}")
        try:
            mix = mixtral_hf.export_dir(converted_dir, mixtral_dir, force=True,
                                        expert_scale=scale, target=target, log=log)
        except mixtral_hf.MixtralExportError as exc:
            raise GGUFExportError(
                f"the {family} checkpoint cannot be written in the {target} layout: "
                f"{exc}\n\nFix: `--mode collapsed` writes the original dense layout "
                "instead"
            ) from None
        layout_dir = mixtral_dir
        layout = mix.as_dict()
        export_scale = mix.expert_scale
        warnings += mix.warnings
    else:
        native_dir = os.path.abspath(
            native_dir or os.path.join(
                tempfile.mkdtemp(prefix=f"{family}-native-hf-", dir=root), "model"))
        log(f"[gguf] step 1/3: collapsing to the native {family} layout -> {native_dir}")
        try:
            native = hf_native.export_dir(
                converted_dir, native_dir, force=True,
                source=source, log=log)
        except (hf_native.NativeExportError, collapse.CollapseError) as exc:
            raise GGUFExportError(str(exc)) from None
        layout_dir = native_dir
        layout = native.as_dict()
        export_scale = None
        warnings += native.warnings

    log("[gguf] step 2/3: resolving llama.cpp converter + venv")
    src = ensure_source(root=root, rev=rev, log=log)
    env = ensure_venv(venv_dir=venv_dir, log=log)
    bins = ensure_llamacpp(root=root, bin_dir=bin_dir, log=log)
    warnings += bins.get("warnings") or []
    for w in bins.get("warnings") or []:
        log(f"[gguf] [warn] {w}")

    log(f"[gguf] step 3/3: convert_hf_to_gguf.py --outtype {outtype}")
    conv = [env["python"], src["convert_script"], layout_dir,
            "--outfile", out_gguf, "--outtype", str(outtype)]
    proc = _run(conv, timeout=6 * 3600, log=log)
    log_path = os.path.join(root, "logs", f"convert-{int(time.time())}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout or "")
    if proc.returncode != 0 or not os.path.isfile(out_gguf):
        raise _converter_error(family, proc, log_path, out_gguf)

    result = {
        "gguf": out_gguf,
        "size": os.path.getsize(out_gguf),
        "mode": chosen,
        "family": family,
        "reason": reason,
        "capability": source_meta["capability"],
        "layout_dir": layout_dir,
        "layout": layout,
        "warnings": warnings,
        "expert_scale": export_scale,
        "llamacpp": {k: bins.get(k) for k in
                     ("bin_dir", "version", "tag", "build", "pinned")},
        "converter": {"src_dir": src["src_dir"], "git_rev": src["git_rev"]},
        "venv": {"python": env["python"], "venv_dir": env["venv_dir"],
                 "requirements": env.get("requirements")},
        "outtype": str(outtype),
        "commands": [[env["python"], src["convert_script"], layout_dir,
                      "--outfile", out_gguf, "--outtype", str(outtype)]],
        "log": log_path,
        "seconds": round(time.time() - started, 2),
    }
    if chosen == "moe":
        result["mixtral_dir"] = layout_dir
        result["layout_target"] = target
        result["layout_target_reason"] = target_why
        result["mixtral"] = layout
    else:
        result["native_dir"] = layout_dir
        result["native"] = layout

    if quantize:
        q_out = out_gguf[:-5] + f"-{quantize}.gguf" if out_gguf.endswith(".gguf") \
            else out_gguf + f"-{quantize}.gguf"
        qcmd = [bins["llama_quantize"], out_gguf, q_out, str(quantize)]
        qproc = _run(qcmd, timeout=3 * 3600, log=log)
        if qproc.returncode != 0 or not os.path.isfile(q_out):
            raise GGUFExportError(
                f"llama-quantize failed (exit {qproc.returncode}) for "
                f"{os.path.basename(out_gguf)}:\n{_tail(qproc.stdout)}"
            )
        result["quantized"] = {"gguf": q_out, "size": os.path.getsize(q_out),
                               "type": str(quantize)}
        result["commands"].append(qcmd)

    log(f"[gguf] wrote {out_gguf} ({result['size'] / 1048576:.1f} MiB) "
        f"in {result['seconds']:.1f}s")
    return result


def format_export(res: dict) -> str:
    lines = [
        f"GGUF: {res['gguf']}  ({res['size'] / 1048576:.2f} MiB, {res['outtype']})",
        f"  mode: {res.get('mode', 'moe')}  family: {res.get('family', 'llama')}",
        f"  why: {res.get('reason', 'n/a')}",
        f"  llama.cpp: {res['llamacpp']['version']}"
        + (f"  (release {res['llamacpp']['tag']})" if res["llamacpp"].get("tag") else "")
        + ("" if res["llamacpp"].get("pinned", True) else "  [unpinned build]"),
        f"  converter: {res['converter']['src_dir']} @ {res['converter']['git_rev']}",
    ]
    layout = res.get("layout") or res.get("mixtral") or {}
    if "native" in res or res.get("mode") == "collapsed":
        lines.append(
            f"  native dense dir: {res['layout_dir']}  "
            f"({layout.get('layers')} layers x {layout.get('experts')} experts "
            f"collapsed, I={layout.get('intermediate')}, H={layout.get('hidden')})")
    else:
        lines.append(
            f"  mixtral HF dir: {res['layout_dir']}  "
            f"({layout.get('layers')} layers x {layout.get('experts')} experts, "
            f"top_k {layout.get('top_k')})")
    if res.get("expert_scale") not in (None, 1.0):
        lines.append(f"  expert w2 scaled by {res['expert_scale']:g} "
                     "(compensates llama.cpp router renormalisation)")
    lines += ["", "command lines:"]
    for cmd in res["commands"]:
        lines.append("  " + subprocess.list2cmdline([str(c) for c in cmd]))
    for w in res.get("warnings") or []:
        lines.append(f"  [warn] {w}")
    return "\n".join(lines)

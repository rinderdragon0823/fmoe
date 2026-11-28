"""Dense -> MoE weight surgery on sharded safetensors, one tensor at a time.

Streaming contract: at most one input tensor and one output shard are held in
memory. Non-MLP tensors are copied verbatim; only `mlp.gate_proj/up_proj/down_proj`
are partitioned along the intermediate axis.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from . import archmap, collapse, estimate, router, st_io
from .config import ModelConfig
from .plan import Plan

MLP_RE = re.compile(
    r"^(?P<base>.+?)\.mlp\.(?P<kind>gate_proj|up_proj|down_proj)\.(?P<param>weight|bias)$"
)
LAYER_RE = re.compile(r"\.layers\.(\d+)$")
ROUTER_NAME = "{base}.mlp.gate.weight"

AUX_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
)

DTYPE_CHOICES = {
    "preserve": None,
    "float32": "F32", "f32": "F32",
    "bfloat16": "BF16", "bf16": "BF16",
    "float16": "F16", "fp16": "F16",
}


class ConversionError(RuntimeError):
    pass


@dataclass
class ConvertResult:
    out_dir: str
    shards: list
    layers: list
    experts: int
    top_k: int
    grouping: str
    seed: int
    router_mode: str
    router_scale: float
    src_tensors: int
    out_tensors: int
    src_params: int
    expert_params: int
    router_params: int
    total_bytes: int
    seconds: float
    warnings: list = field(default_factory=list)
    detected_arch: str = "llama"
    arch_display: str = ""

    @property
    def out_params_excluding_router(self) -> int:
        return self.expert_params


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #

def discover(src_dir) -> tuple[list, dict, dict]:
    """Return (ordered shard file names, {tensor: file}, {file: Shard})."""
    src = str(src_dir)
    if not os.path.isdir(src):
        raise ConversionError(f"source directory not found: {src}")
    index_path = os.path.join(src, "model.safetensors.index.json")
    files: list = []
    weight_map: dict = {}
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8-sig") as f:
            idx = json.load(f)
        weight_map = dict(idx.get("weight_map") or {})
        if not weight_map:
            raise ConversionError(f"{index_path}: weight_map is empty")
        files = sorted(set(weight_map.values()))
    else:
        files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
        if not files:
            raise ConversionError(
                f"no *.safetensors files (and no model.safetensors.index.json) in {src}"
            )
    missing = [f for f in files if not os.path.isfile(os.path.join(src, f))]
    if missing:
        raise ConversionError(f"index references missing shard(s): {missing}")

    shards = {}
    for f in files:
        shards[f] = st_io.Shard(os.path.join(src, f))
        if not weight_map:
            for name in shards[f].keys():
                weight_map[name] = f
    # resolve duplicate tensor names across shards
    seen = set()
    for f in files:
        for name in shards[f].keys():
            if weight_map.get(name) != f:
                if name in seen:
                    raise ConversionError(
                        f"tensor {name!r} appears in both {weight_map[name]} and {f}"
                    )
                weight_map[name] = f
        seen.update(shards[f].keys())
    order = list(weight_map.keys())
    ordered = {f: [n for n in order if weight_map[n] == f] for f in files}
    return files, ordered, shards


def _layer_of(base: str) -> int:
    m = LAYER_RE.search(base)
    if not m:
        raise ConversionError(f"cannot parse layer index from {base!r}")
    return int(m.group(1))


def scan_model(files, ordered, shards, adapter=None) -> dict:
    """Collect canonical MLP geometry from headers only (no tensor data is read).

    `adapter` may be an archmap.Adapter, a convention name, or None (auto-detect).
    """
    if adapter is None or isinstance(adapter, str):
        names = [n for f in files for n in ordered[f]]
        adapter = (archmap.detect(names).adapter if adapter is None
                   else archmap.convention(adapter))
    return archmap.scan(files, ordered, shards, adapter)


def _layer_geometry(info: dict, layer: int) -> tuple:
    try:
        return archmap.layer_geometry(info, layer)
    except archmap.DetectionError as exc:
        raise ConversionError(str(exc)) from None


def unit_scores(info: dict, shards, adapter) -> np.ndarray | None:
    """Per-unit importance used by ``grouping='norm'`` (gate, else up, row norms).

    Public because `collapse` must recompute exactly this when a converted
    directory predates the recorded permutation.
    """
    for kind in ("gate_proj", "up_proj"):
        src = info["sources"].get(f"{kind}.weight")
        if src is not None:
            fname, orig = src
            mt = adapter.match(orig)
            canon = archmap.transform(shards[fname].get(orig), mt,
                                      transpose=info.get("transpose"))[kind]
            return np.linalg.norm(np.asarray(canon, dtype=np.float32), axis=1)
    return None


# --------------------------------------------------------------------------- #
# writer
# --------------------------------------------------------------------------- #

class ShardWriter:
    def __init__(self, out_dir: str, num_shards: int, target_bytes: int, metadata: dict):
        self.out_dir = out_dir
        self.num_shards = max(1, int(num_shards))
        self.target = max(1, int(target_bytes))
        self.metadata = metadata
        self.buf: dict = {}
        self.buf_bytes = 0
        self.shard_idx = 0
        self.weight_map: dict = {}
        self.files: list = []

    def _name(self, idx: int) -> str:
        return f"model-{idx + 1:05d}-of-{self.num_shards:05d}.safetensors"

    @staticmethod
    def _name_for(idx: int, total: int) -> str:
        return f"model-{idx + 1:05d}-of-{total:05d}.safetensors"

    def add(self, name: str, arr: np.ndarray, dtype: str) -> None:
        nb = st_io.nbytes_of(arr.shape, dtype)
        remaining = self.num_shards - self.shard_idx
        if self.buf and self.buf_bytes + nb > self.target and remaining > 1:
            self.flush()
        self.buf[name] = (arr, dtype)
        self.buf_bytes += nb
        self.weight_map[name] = None  # filled on flush

    def flush(self) -> None:
        if not self.buf:
            return
        fname = self._name(self.shard_idx)
        path = os.path.join(self.out_dir, fname)
        st_io.write_file(path, self.buf, metadata=self.metadata)
        for name in self.buf:
            self.weight_map[name] = fname
        self.files.append(fname)
        self.buf = {}
        self.buf_bytes = 0
        self.shard_idx += 1

    def close(self) -> None:
        self.flush()
        n = len(self.files)
        if n == 0:
            raise ConversionError("nothing was written")
        if n != self.num_shards:
            # greedy packing can produce fewer shards than planned; rename so that
            # "model-0000X-of-0000N" always reports the true count
            remap = {}
            new_files = []
            for i, old in enumerate(self.files):
                new = self._name_for(i, n)
                if new != old:
                    os.replace(os.path.join(self.out_dir, old),
                               os.path.join(self.out_dir, new))
                remap[old] = new
                new_files.append(new)
            self.files = new_files
            self.weight_map = {k: remap.get(v, v) for k, v in self.weight_map.items()}
            self.num_shards = n


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #

def convert(src_dir, out_dir, *, experts: int, top_k: int, grouping: str = "contiguous",
            seed: int = 42, router_mode: str = "uniform", router_scale: float = 1.0,
            shard_size_mb: float = 1024, force: bool = False, arch: str = "auto",
            out_arch: str | None = None,
            dtype: str = "preserve", copy_aux: bool = True, dry_run: bool = False,
            group_order: dict | None = None, verify_inline: bool = False,
            consume_source: bool = False, skip_prefixes: tuple = (),
            log=None) -> ConvertResult:
    started = time.time()
    if log is None:
        # DENSE2MOE_QUIET=1 silences progress lines (useful for tests/scripts)
        log = (lambda *a: None) if os.environ.get("DENSE2MOE_QUIET") else (
            lambda *a: print(*a, file=sys.stderr))

    plan = Plan(experts=experts, top_k=top_k, grouping=grouping, seed=seed,
                router_mode=router_mode, router_scale=router_scale)
    if dtype not in DTYPE_CHOICES:
        raise ConversionError(f"--dtype must be one of {list(DTYPE_CHOICES)}")

    src = os.path.abspath(str(src_dir))
    out = os.path.abspath(str(out_dir))
    if os.path.normcase(src) == os.path.normcase(out):
        raise ConversionError("source and output directory are the same")

    files, ordered, shards = discover(src)
    if skip_prefixes:
        # auxiliary heads (e.g. an MTP drafter) live under their own namespace and
        # would otherwise look like a second MLP convention for the same layer
        prefixes = tuple(skip_prefixes)
        dropped = sum(1 for f in files for n in ordered[f] if n.startswith(prefixes))
        ordered = {f: [n for n in ordered[f] if not n.startswith(prefixes)]
                   for f in ordered}
        if dropped:
            # `warnings` is created further down, so report through the log here
            log(f"[dense2moe] skipped {dropped} tensor(s) under {prefixes}")

    # reject already-MoE sources early
    all_names = [n for f in files for n in ordered[f]]
    moe_like = [n for n in all_names if ".mlp.experts." in n or re.search(r"\.mlp\.gate\.weight$", n)]
    if moe_like:
        raise ConversionError(
            f"source already looks MoE ({len(moe_like)} tensors, e.g. {moe_like[0]!r}); "
            "dense2moe only converts dense FFNs"
        )

    cfg = None
    cfg_path = os.path.join(src, "config.json")
    if os.path.isfile(cfg_path):
        try:
            cfg = ModelConfig.from_file(cfg_path)
        except Exception as exc:  # tolerate broken configs
            log(f"[warn] could not parse config.json ({exc}); inferring geometry from tensors")
    cfg_raw = dict(cfg.raw) if cfg else {}

    # ---- architecture adapter: tensor names decide, config may only warn ----
    arch_label = str(arch or "auto").strip()
    if arch_label.lower() == archmap.AUTO:
        try:
            det = archmap.detect(all_names, cfg_raw)
        except archmap.DetectionError as exc:
            raise ConversionError(str(exc)) from None
        adapter = det.adapter
        arch_warnings = det.warnings
        how = "detected from tensor names"
    else:
        try:
            adapter = archmap.convention(arch_label)
        except archmap.DetectionError as exc:
            raise ConversionError(str(exc)) from None
        if not any(adapter.match(n) for n in all_names):
            raise ConversionError(
                f"--arch {arch_label!r} selected but no tensors match the "
                f"{adapter.name!r} convention"
            )
        arch_warnings = archmap.config_warnings(adapter, cfg_raw)
        how = "forced by --arch"

    try:
        layers = archmap.scan(files, ordered, shards, adapter,
                              hidden=(cfg.hidden_size if cfg else None))
    except archmap.DetectionError as exc:
        raise ConversionError(str(exc)) from None
    if not layers:
        hint = [n for n in all_names if ".mlp." in n or ".ffn." in n][:5]
        raise ConversionError(
            f"no {adapter.name} MLP tensors found; expected e.g. "
            f"{adapter.display}. Examples seen: {hint!r}"
        )
    act, act_warn = archmap.resolve_activation(cfg_raw, adapter)
    log(f"[dense2moe] arch: {adapter.name} ({adapter.display}) {how}; "
        f"gated={adapter.gated} act={act}")

    # geometry + plan validation
    geoms = {}
    for layer in sorted(layers):
        I, H = _layer_geometry(layers[layer], layer)
        plan.validate(I, layer)
        geoms[layer] = (I, H)
    I0, H0 = geoms[sorted(geoms)[0]]
    for layer, (I, H) in geoms.items():
        if (I, H) != (I0, H0):
            raise ConversionError(
                f"layer {layer} geometry {(I, H)} differs from layer {sorted(geoms)[0]} "
                f"{(I0, H0)}; uneven layer shapes are not supported"
            )
    if cfg:
        if cfg.hidden_size != H0:
            raise ConversionError(
                f"config hidden_size={cfg.hidden_size} but MLP tensors imply {H0}"
            )
        if cfg.intermediate_size and cfg.intermediate_size != I0:
            raise ConversionError(
                f"config intermediate_size={cfg.intermediate_size} but MLP tensors imply {I0}"
            )

    chunk = I0 // experts
    router_params = experts * H0 * len(geoms)

    # output sizing
    total_bytes = 0
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            dt = DTYPE_CHOICES[dtype] or sh.dtype(name)
            total_bytes += st_io.nbytes_of(sh.shape(name), dt)
    total_bytes += router_params * 4  # routers always F32

    shard_bytes = max(1, int(float(shard_size_mb) * 1024 * 1024))
    num_shards = max(1, min(99999, math.ceil(total_bytes / shard_bytes)))
    target_bytes = math.ceil(total_bytes / num_shards)

    log(f"[dense2moe] source: {src}")
    log(f"[dense2moe] layers={len(geoms)} hidden={H0} intermediate={I0} "
        f"mlp={'swiglu' if adapter.gated else 'plain'}")
    log(f"[dense2moe] plan: {plan.describe(I0)}")
    log(f"[dense2moe] output: {num_shards} shard(s) ~{target_bytes / 1048576:.1f} MiB each")
    if dry_run:
        return ConvertResult(
            out_dir=out, shards=[], layers=sorted(geoms), experts=experts, top_k=top_k,
            grouping=grouping, seed=seed, router_mode=router_mode, router_scale=router_scale,
            src_tensors=sum(len(ordered[f]) for f in files), out_tensors=0,
            src_params=sum(int(np.prod(shards[f].shape(n))) for f in files for n in ordered[f]),
            expert_params=0, router_params=router_params, total_bytes=total_bytes,
            seconds=time.time() - started, detected_arch=adapter.name,
            arch_display=adapter.display,
        )

    # output dir policy
    if os.path.isdir(out) and os.listdir(out):
        if not force:
            raise ConversionError(
                f"output directory {out} exists and is not empty; pass --force to overwrite "
                "(existing *.safetensors and *.json will be deleted)"
            )
        for entry in os.listdir(out):
            p = os.path.join(out, entry)
            if (entry.endswith(".safetensors") or entry.endswith(".json")
                    or entry == "tokenizer.model" or entry.endswith(".jinja")):
                os.remove(p)
                log(f"[dense2moe] removed stale {entry}")
    os.makedirs(out, exist_ok=True)

    metadata = {"format": "pt", "dense2moe": json.dumps({
        "version": 1, "experts": experts, "top_k": top_k,
    }, separators=(",", ":"))}
    writer = ShardWriter(out, num_shards, target_bytes, metadata)

    warnings: list = list(arch_warnings)
    if act_warn:
        warnings.append(act_warn)
    if plan.router_mode == "none" and plan.router_scale != 1.0:
        warnings.append(
            f"--router-scale {plan.router_scale:g} is ignored with --router-mode none: "
            "the router is written as exact ones so that k=E reproduces the dense FFN"
        )
    perm_cache: dict = {}
    score_cache: dict = {}

    def get_perm(layer: int) -> np.ndarray:
        if layer in perm_cache:
            return perm_cache[layer]
        if group_order is not None and layer in group_order:
            perm = np.asarray(group_order[layer], dtype=np.int64).reshape(-1)
            if perm.shape != (I0,) or not np.array_equal(
                    np.sort(perm), np.arange(I0, dtype=np.int64)):
                raise ConversionError(
                    f"layer {layer}: --group-order must be a permutation of "
                    f"0..{I0 - 1}; got {perm.shape[0]} entries"
                )
            perm_cache[layer] = perm
            return perm
        scores = None
        if plan.grouping == "norm":
            if layer not in score_cache:
                score_cache[layer] = layer_scores(layer)
                if score_cache[layer] is None:
                    warnings.append(f"layer {layer}: norm grouping needs gate/up; "
                                    "falling back to contiguous")
            scores = score_cache[layer]
        perm = plan.assignment(I0, layer, scores)
        perm_cache[layer] = perm
        return perm

    def layer_scores(layer: int) -> np.ndarray | None:
        """Per-unit importance used by the importance router and norm grouping."""
        if layer in score_cache:
            return score_cache[layer]
        score_cache[layer] = unit_scores(layers[layer], shards, adapter)
        return score_cache[layer]

    pending = {layer: set(layers[layer]["tensors"].keys()) for layer in layers}
    out_tensors = 0
    expert_params = 0
    src_params = 0
    verified: dict = {}

    def emit(name, arr, dtype_str):
        nonlocal out_tensors
        writer.add(name, arr, dtype_str)
        out_tensors += 1

    def emit_router(layer: int):
        base = layers[layer]["base"]
        scores = layer_scores(layer) if plan.router_mode == "importance" else None
        if plan.router_mode == "importance" and scores is None:
            warnings.append(f"layer {layer}: importance router has no gate/up; using uniform")
        w = router.make_router(
            experts, H0,
            mode="uniform" if (plan.router_mode == "importance" and scores is None)
            else plan.router_mode,
            scale=plan.router_scale, seed=plan.seed + layer, scores=scores,
        )
        emit(ROUTER_NAME.format(base=base), w, "F32")

    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            arr = sh.get(name)
            src_dtype = sh.dtype(name)
            out_dtype = DTYPE_CHOICES[dtype] or src_dtype
            src_params += int(arr.size)
            mt = adapter.match(name)
            if mt is None:
                emit(name, arr, out_dtype)
                continue

            param = mt.param
            layer = mt.layer
            base = layers[layer]["base"]
            perm = get_perm(layer) if plan.grouping != "contiguous" else np.arange(I0)

            for kind, carr in archmap.transform(
                    arr, mt, transpose=layers[layer].get("transpose")).items():
                key = f"{kind}.{param}"
                if key not in layers[layer]["tensors"]:
                    raise ConversionError(
                        f"{name}: adapter produced unexpected canonical tensor {key!r}"
                    )
                if param == "weight":
                    if kind in ("gate_proj", "up_proj"):
                        w = carr[perm]
                        parts = [] if verify_inline else None
                        for e in range(experts):
                            part = np.ascontiguousarray(w[e * chunk:(e + 1) * chunk])
                            emit(f"{base}.mlp.experts.{e}.{kind}.weight", part, out_dtype)
                            expert_params += part.size
                            if parts is not None:
                                parts.append(part)
                        if parts is not None:
                            rec = np.concatenate(parts, axis=0)
                            verified[layer] = max(
                                verified.get(layer, 0.0),
                                float(np.max(np.abs(rec.astype(np.float64)
                                                    - w.astype(np.float64))))
                                if rec.size else 0.0,
                            )
                    else:  # down_proj
                        w = carr[:, perm]
                        parts = [] if verify_inline else None
                        for e in range(experts):
                            part = np.ascontiguousarray(w[:, e * chunk:(e + 1) * chunk])
                            emit(f"{base}.mlp.experts.{e}.{kind}.weight", part, out_dtype)
                            expert_params += part.size
                            if parts is not None:
                                parts.append(part)
                        if parts is not None:
                            rec = np.concatenate(parts, axis=1)
                            verified[layer] = max(
                                verified.get(layer, 0.0),
                                float(np.max(np.abs(rec.astype(np.float64)
                                                    - w.astype(np.float64))))
                                if rec.size else 0.0,
                            )
                else:  # bias
                    if kind == "down_proj":
                        warnings.append(
                            f"{name}: down_proj.bias is shared across experts (it must be "
                            "added once, after the expert sum); written once as "
                            f"{base}.mlp.down_proj.bias"
                        )
                        out_name = f"{base}.mlp.down_proj.bias"
                        canon = np.ascontiguousarray(carr)
                        emit(out_name, canon, out_dtype)
                        expert_params += canon.size
                    else:
                        b = carr[perm]
                        for e in range(experts):
                            part = np.ascontiguousarray(b[e * chunk:(e + 1) * chunk])
                            emit(f"{base}.mlp.experts.{e}.{kind}.bias", part, out_dtype)
                            expert_params += part.size
                pending[layer].discard(key)

            if not pending[layer]:
                emit_router(layer)

        if consume_source:
            try:
                # `f` is the shard's basename; the Shard knows its full path
                os.remove(getattr(sh, "path", os.path.join(src, f)))
                log(f"[dense2moe] consumed source shard {f}")
            except OSError as exc:
                warnings.append(f"could not remove {f}: {exc}")

    # any layer whose MLP tensors were split across shards still needs its router
    for layer in sorted(pending):
        if pending[layer]:
            warnings.append(
                f"layer {layer}: MLP tensors never seen ({sorted(pending[layer])}); "
                "no router written for it"
            )
            emit_router(layer)

    if verify_inline:
        worst = max(verified.values()) if verified else 0.0
        warnings.append(
            f"inline verification: max |concat(experts) - source| = {worst:.3e} "
            f"over {len(verified)} layer(s)"
        )

    writer.close()
    shards_out = list(writer.files)

    # index
    index = {
        "metadata": {"total_size": total_bytes, "dense2moe": json.dumps(
            {"experts": experts, "top_k": top_k, "grouping": grouping, "seed": seed})},
        "weight_map": dict(sorted(writer.weight_map.items())),
    }
    with open(os.path.join(out, "model.safetensors.index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
        fh.write("\n")

    # config
    new_cfg = dict(cfg_raw)
    out_arch = out_arch or "MixtralForCausalLM"
    new_cfg["architectures"] = [out_arch]
    new_cfg["model_type"] = out_arch.replace("ForCausalLM", "").lower() or "mixtral"
    new_cfg["num_local_experts"] = experts
    new_cfg["num_experts_per_tok"] = top_k
    new_cfg["intermediate_size"] = chunk
    new_cfg["moe_intermediate_size"] = chunk
    new_cfg.setdefault("hidden_size", H0)
    new_cfg.setdefault("num_hidden_layers", len(geoms))
    new_cfg.setdefault("hidden_act", act)
    new_cfg["dense2moe"] = {
        "version": 1,
        "source_model": (cfg_raw.get("_name_or_path") or os.path.basename(src.rstrip(os.sep))),
        "source_architectures": cfg_raw.get("architectures"),
        "source_model_type": cfg_raw.get("model_type"),
        "source_mlp_convention": adapter.name,
        "source_gated": bool(adapter.gated),
        "source_activation": act,
        "source_intermediate_size": I0,
        # exact inverse material: the stored name of every canonical MLP tensor
        # (collapse/hf_native write the source layout back from these names)
        "mlp_sources": {
            str(layer): {k: v[1] for k, v in layers[layer]["sources"].items()}
            for layer in sorted(layers)
        },
        # resolved matrix orientation (None = each tensor's declared op):
        # False -> the source stored nn.Linear [I, H] / [H, I]
        # True  -> the source stored Conv1D [H, I] / [I, H]
        "mlp_orientation": {str(layer): layers[layer].get("transpose")
                            for layer in sorted(layers)},
        "intermediate_size_per_expert": chunk,
        "num_local_experts": experts,
        "num_experts_per_tok": top_k,
        "grouping": grouping,
        "seed": seed,
        "router_mode": router_mode,
        "router_scale": router_scale,
        "router_shape": [experts, H0],
        "router_dtype": "F32",
        "exact_reconstruction": {
            "condition": "k == E and router weights are all 1.0 (router_mode=none)",
            "holds": bool(top_k == experts and router_mode == "none"),
        },
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "note": ("intermediate_size is the per-expert width; the source dense width is "
                 "source_intermediate_size. Sum of gate/up/down across the E experts equals "
                 "the dense FFN for any k=E, ones-router configuration."),
    }
    if grouping != "contiguous" or group_order:
        # the permutation is the only thing `collapse` cannot re-derive for
        # grouping='norm' (it depends on the source weights), so record it
        new_cfg["dense2moe"]["grouping_perm"] = {
            "encoding": "uint32le-b64",
            "count": int(I0),
            "layers": {str(layer): collapse.encode_perm(get_perm(layer))
                       for layer in sorted(geoms)},
        }
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(new_cfg, fh, indent=2)
        fh.write("\n")

    if copy_aux:
        for entry in AUX_FILES:
            p = os.path.join(src, entry)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(out, entry))

    elapsed = time.time() - started
    log(f"[dense2moe] wrote {out_tensors} tensors in {len(shards_out)} shard(s) "
        f"({total_bytes / 1048576:.1f} MiB) in {elapsed:.1f}s")
    return ConvertResult(
        out_dir=out, shards=shards_out, layers=sorted(geoms), experts=experts, top_k=top_k,
        grouping=grouping, seed=seed, router_mode=router_mode, router_scale=router_scale,
        src_tensors=sum(len(ordered[f]) for f in files), out_tensors=out_tensors,
        src_params=src_params, expert_params=expert_params, router_params=router_params,
        total_bytes=total_bytes, seconds=elapsed, warnings=warnings,
        detected_arch=adapter.name, arch_display=adapter.display,
    )

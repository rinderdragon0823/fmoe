"""Pack a converted model into a quantized artifact + sidecar manifest.

Layout stays Mixtral-shaped: tensor *names* are unchanged, but every expert
`*.weight` becomes a flat `U8` tensor of bit-packed quantization codes, with two
small float32 companions `<name>.scale` and `<name>.zero`.  Everything else
(routers, norms, attention, embeddings, `down_proj.bias`) is copied verbatim.

`quant_manifest.json` is the sidecar that makes the artifact self-describing:

    {"format": "fmoe-quant-v1", "bits": 4, "mode": "group", "group_size": 32,
     "tensors": {"<name>": {"bits", "group_size", "mode", "shape", "numel",
                            "packed_bytes", "scale_tensor", "zero_tensor", "bound"}},
     "untouched": [...]}

`dequantize_dir` reads the manifest, unpacks the codes and reconstructs float
weights. `dequant_check` compares that round-trip against the packed source and
against each tensor's `bound` (round-to-nearest <= scale/2, plus f32 slack).

GGUF/llama.cpp export is intentionally out of scope for this stage; see DESIGN.md.
"""

from __future__ import annotations

import json
import math
import os
import shutil

import numpy as np

from . import layers as layers_mod
from . import oracle as oracle_mod
from . import quant, surgery

MANIFEST_NAME = "quant_manifest.json"
FORMAT = "fmoe-quant-v1"


def _is_expert_weight(name: str) -> bool:
    m = oracle_mod.EXPERT_RE.match(name)
    return bool(m and m.group("param") == "weight")


def _packed_plan(numel: int, bits: int, mode: str, group_size: int):
    G = int(numel) if mode == "tensor" else max(1, int(group_size))
    ng = (int(numel) + G - 1) // G
    return (int(numel) * int(bits) + 7) // 8, ng, G


def _layer_of(name: str):
    """Layer id for a converted MLP tensor, whatever the source namespace."""
    try:
        return layers_mod.layer_of_tensor(name)
    except layers_mod.LayerError:
        return None


def load_plan(plan) -> dict:
    """Read a bit-allocation plan into {layer: {expert: bits}}.

    Accepts the JSON that `allocate --plan-out` writes: either one allocation
    dict ({"layer", "rows": [...]}), a list of them, or {"layers": [...]}.
    A dropped expert has no packed form yet, so it is rejected rather than
    silently packed at the fallback width.
    """
    if plan is None:
        return {}
    if isinstance(plan, str):
        with open(plan, "r", encoding="utf-8-sig") as f:
            plan = json.load(f)
    if isinstance(plan, dict) and "layers" in plan:
        entries = list(plan["layers"])
    elif isinstance(plan, dict) and "rows" in plan:
        entries = [plan]
    elif isinstance(plan, list):
        entries = plan
    else:
        raise ValueError(
            "plan must be an allocation JSON with 'rows', a list of them, "
            "or {'layers': [...]}"
        )
    table = {}
    for ent in entries:
        layer = int(ent.get("layer", 0))
        for r in (ent.get("rows") or []):
            if r.get("dropped"):
                raise ValueError(
                    f"plan drops expert {r.get('expert')} in layer {layer}; "
                    "pack cannot materialize a dropped expert yet"
                )
            bits_ = int(r["bits"])
            if bits_ not in quant.BITS and not 1 <= bits_ <= 8:
                raise ValueError(f"plan has unsupported bits {bits_}")
            table.setdefault(layer, {})[int(r["expert"])] = bits_
    if not table:
        raise ValueError("plan contains no expert rows")
    return table


def pack_dir(src, out, *, bits: int = 4, group_size: int = 32, mode: str = "group",
             force: bool = False, shard_size_mb: float = 512.0,
             copy_aux: bool = True, plan=None, log=None) -> dict:
    """Write a bit-packed copy of a converted model plus `quant_manifest.json`."""
    log = log or (lambda *a: None)
    bits = int(bits)
    if bits not in quant.BITS and not 1 <= bits <= 8:
        raise ValueError(f"bits must be one of {quant.BITS} (or 1..8), got {bits}")
    if mode not in quant.MODES:
        raise ValueError(f"mode must be one of {quant.MODES}")

    plan_table = load_plan(plan)

    def bits_for(name: str) -> int:
        if not plan_table:
            return bits
        m = oracle_mod.EXPERT_RE.match(name)
        layer = _layer_of(name)
        if m is None or layer is None:
            return bits
        return int(plan_table.get(layer, {}).get(int(m.group("e")), bits))

    src = os.path.abspath(str(src))
    dst = os.path.abspath(str(out))
    if os.path.normcase(src) == os.path.normcase(dst):
        raise ValueError("source and quantized output are the same directory")

    files, ordered, shards = surgery.discover(src)

    # ---- sizing pass (headers + analytic packed size) ---------------------
    total_bytes = 0
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            if _is_expert_weight(name):
                shape = sh.shape(name)
                numel = int(np.prod(shape))
                nb, ng, _ = _packed_plan(numel, bits_for(name), mode, group_size)
                total_bytes += nb + 8 * ng
            else:
                total_bytes += sh.nbytes(name)

    shard_bytes = max(1, int(float(shard_size_mb) * 1024 * 1024))
    n_shards = max(1, min(99999, math.ceil(total_bytes / shard_bytes)))
    target = math.ceil(total_bytes / n_shards)

    if os.path.isdir(dst) and os.listdir(dst):
        if not force:
            raise ValueError(
                f"output directory {dst} is not empty; pass --force to overwrite "
                "(only *.safetensors and *.json are removed)"
            )
        for entry in os.listdir(dst):
            if entry.endswith(".safetensors") or entry.endswith(".json"):
                os.remove(os.path.join(dst, entry))
                log(f"[fmoe] removed stale {entry}")
    os.makedirs(dst, exist_ok=True)

    writer = surgery.ShardWriter(dst, n_shards, target, metadata={
        "format": "pt",
        "fmoe_quant": json.dumps({"format": FORMAT, "bits": bits,
                                  "group_size": int(group_size)}, separators=(",", ":")),
    })
    manifest_tensors = {}
    untouched = []
    n_quant = 0

    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            if _is_expert_weight(name):
                w = sh.get(name)
                tb = bits_for(name)
                qt = quant.quantize(w, tb, mode, group_size)
                packed = quant.pack_codes(qt.codes, tb)
                writer.add(name, np.frombuffer(packed, dtype=np.uint8).copy(), "U8")
                writer.add(name + ".scale", qt.scale, "F32")
                writer.add(name + ".zero", qt.zero, "F32")
                manifest_tensors[name] = {
                    "bits": tb, "mode": mode, "group_size": int(qt.group_size),
                    "shape": [int(s) for s in qt.shape], "numel": int(qt.numel),
                    "packed_bytes": int(len(packed)),
                    "scale_tensor": name + ".scale",
                    "zero_tensor": name + ".zero",
                    "scale_shape": [int(qt.groups)],
                    "zero_shape": [int(qt.groups)],
                    "bound": float(qt.bound),
                    "dtype": "U8",
                }
                n_quant += 1
            else:
                writer.add(name, sh.get(name), sh.dtype(name))
                untouched.append(name)
    writer.close()

    index = {
        "metadata": {"total_size": total_bytes,
                     "fmoe_quant": json.dumps({"format": FORMAT, "bits": bits})},
        "weight_map": dict(sorted(writer.weight_map.items())),
    }
    with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
        f.write("\n")

    manifest = {
        "format": FORMAT,
        "source": src,
        "bits": "mixed" if plan_table else bits,
        "mode": mode,
        "group_size": None if mode == "tensor" else int(group_size),
        "quantizer": "asym-affine-uint",
        "bit_order": "little-endian, LSB-first, no inter-byte padding",
        "plan_layers": {str(k): dict(sorted(v.items())) for k, v in sorted(plan_table.items())},
        "tensors": manifest_tensors,
        "untouched": sorted(untouched),
        "note": "expert weight names are unchanged; dtype U8 holds packed codes; "
                "scale/zero side tensors are F32",
    }
    with open(os.path.join(dst, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    cfg_path = os.path.join(src, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
        cfg["fmoe_quant"] = {
            "format": FORMAT,
            "bits": "mixed" if plan_table else bits,
            "group_size": int(group_size),
            "mode": mode, "manifest": MANIFEST_NAME,
        }
        with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")

    if copy_aux:
        for entry in surgery.AUX_FILES:
            p = os.path.join(src, entry)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(dst, entry))

    return {
        "out_dir": dst,
        "shards": list(writer.files),
        "quantized_tensors": n_quant,
        "untouched_tensors": len(untouched),
        "total_bytes": int(total_bytes),
        "manifest": os.path.join(dst, MANIFEST_NAME),
        "bits": bits,
        "group_size": None if mode == "tensor" else int(group_size),
    }


# --------------------------------------------------------------------------- #
# reader
# --------------------------------------------------------------------------- #

def load_manifest(quant_dir) -> dict:
    path = os.path.join(str(quant_dir), MANIFEST_NAME)
    if not os.path.isfile(path):
        raise ValueError(f"{quant_dir}: no {MANIFEST_NAME}; is this a `pack` output?")
    with open(path, "r", encoding="utf-8") as f:
        man = json.load(f)
    if man.get("format") != FORMAT:
        raise ValueError(f"{path}: unexpected format {man.get('format')!r}")
    return man


def dequantize_dir(quant_dir) -> tuple:
    """Return ({name: float array}, manifest). Expert weights are dequantized."""
    qdir = os.path.abspath(str(quant_dir))
    man = load_manifest(qdir)
    files, ordered, shards = surgery.discover(qdir)
    where = {name: shards[f] for f in files for name in ordered[f]}
    out = {}
    for name, info in man["tensors"].items():
        sh = where.get(name)
        if sh is None:
            raise ValueError(f"{qdir}: manifest tensor {name!r} missing from shards")
        packed = np.asarray(sh.get(name)).tobytes()
        numel = int(info["numel"])
        codes = quant.unpack_codes(packed, numel, int(info["bits"]))
        scale = np.asarray(sh.get(info["scale_tensor"]), dtype=np.float32)
        zero = np.asarray(sh.get(info["zero_tensor"]), dtype=np.float32)
        qt = quant.QuantTensor(
            shape=tuple(int(s) for s in info["shape"]), bits=int(info["bits"]),
            mode=str(info.get("mode", man.get("mode", "group"))),
            group_size=int(info.get("group_size", man.get("group_size", 32))),
            codes=codes, scale=scale, zero=zero, numel=numel,
            bound=float(info.get("bound", 0.0)),
        )
        out[name] = quant.dequantize(qt)
    skip = set()
    for info in man["tensors"].values():
        skip.add(info["scale_tensor"])
        skip.add(info["zero_tensor"])
    skip.update(man["tensors"])
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            if name in skip:
                continue
            out[name] = sh.get(name)
    return out, man


def dequant_check(quant_dir, ref_dir) -> dict:
    """Compare the dequantized artifact with the converted reference directory."""
    got, man = dequantize_dir(quant_dir)
    ref_files, ref_ordered, ref_shards = surgery.discover(ref_dir)
    ref = {name: ref_shards[f].get(name) for f in ref_files for name in ref_ordered[f]}

    rows = []
    ok = True
    for name, info in man["tensors"].items():
        if name not in ref:
            ok = False
            rows.append({"tensor": name, "error": "missing in reference"})
            continue
        a = np.asarray(got[name], dtype=np.float64)
        b = np.asarray(ref[name], dtype=np.float64)
        if a.shape != b.shape:
            ok = False
            rows.append({"tensor": name,
                         "error": f"shape {a.shape} != reference {b.shape}"})
            continue
        diff = a.reshape(-1) - b.reshape(-1)
        max_abs = float(np.max(np.abs(diff)))
        den = float(np.linalg.norm(b))
        rel = float(np.linalg.norm(diff) / den) if den else 0.0
        bound = float(info.get("bound", 0.0))
        good = max_abs <= bound + 1e-6 * max(1.0, float(np.max(np.abs(b))))
        ok = ok and good
        rows.append({"tensor": name, "max_abs": max_abs, "rel_l2": rel,
                     "bound": bound, "ok": bool(good), "bits": int(info["bits"])})

    exact = True
    for name in man.get("untouched", []):
        if name not in ref:
            exact = False
            continue
        if not np.array_equal(np.asarray(got[name]), np.asarray(ref[name])):
            exact = False
            rows.append({"tensor": name, "error": "untouched tensor changed"})
    ok = ok and exact

    worst = max(rows, key=lambda r: r.get("max_abs", 0.0)) if rows else {}
    return {
        "ok": bool(ok),
        "quantized": len(man["tensors"]),
        "untouched": len(man.get("untouched", [])),
        "untouched_exact": bool(exact),
        "max_abs": float(worst.get("max_abs", 0.0)),
        "worst_tensor": worst.get("tensor"),
        "bound": float(worst.get("bound", 0.0)),
        "bits": man.get("bits"),
        "group_size": man.get("group_size"),
        "rows": rows,
    }


def format_check(rep: dict) -> str:
    lines = [f"Dequant round-trip: {'PASS' if rep['ok'] else 'FAIL'}"]
    group = "per-tensor" if rep["group_size"] is None else rep["group_size"]
    lines.append(
        f"  quantized tensors {rep['quantized']}  untouched {rep['untouched']} "
        f"(bit-exact: {rep['untouched_exact']})  bits={rep['bits']} "
        f"group={group}"
    )
    lines.append(
        f"  worst tensor {rep['worst_tensor']}: max|diff| {rep['max_abs']:.3e} "
        f"<= bound {rep['bound']:.3e}"
    )
    return "\n".join(lines)

"""Sequential (layer-chained) compression: fold + distil one layer at a time.

Why sequential
--------------
``fmoe fold`` fits each layer's merge on hidden states taken from the *original*
model.  Every folded layer then drifts a little, and the drift multiplies across
depth: measured on SmolLM2 that gave PPL 411k at k=2 and 11.5k at k=4 against a
dense baseline of 39.7, even though each layer was locally within 10-15%.

Sequential compression fixes that by walking the stack once and keeping the
model consistent after every replacement:

    for layer i:
        h  = hidden states produced by layers 0..i-1 *as already compressed*
        folded, stats = fold_layer(bundle_i, h, keep)   # fit on the student's own inputs
        optional: gradient distillation against the dense teacher layer
        register the folded MLP as the override used by later layers
        write the folded tensors

Each layer is therefore fitted on the distribution it will actually see, which is
the standard layer-wise reconstruction recipe (GPTQ/AWQ family) applied to a
whole-expert merge instead of quantisation.

The forward pass lives in ``dense2moe.forward``.
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import auto as auto_mod
from . import fold as fold_mod
from . import forward as forward_mod
from . import oracle as oracle_mod
from . import st_io
from . import surgery
from . import train as train_mod


def _torch_mlp(weights: dict, act: str, gate: bool):
    """Build a torch callable reproducing one folded expert."""
    import torch

    t = torch
    gw = t.as_tensor(np.asarray(weights["gate_proj.weight"], np.float32))
    uw = t.as_tensor(np.asarray(weights["up_proj.weight"], np.float32))
    dw = t.as_tensor(np.asarray(weights["down_proj.weight"], np.float32))
    gb = weights.get("gate_proj.bias")
    ub = weights.get("up_proj.bias")
    db = weights.get("down_proj.bias")
    gb = None if gb is None else t.as_tensor(np.asarray(gb, np.float32))
    ub = None if ub is None else t.as_tensor(np.asarray(ub, np.float32))
    db = None if db is None else t.as_tensor(np.asarray(db, np.float32))

    def fn(h):
        g = h @ gw.T
        if gb is not None:
            g = g + gb
        u = h @ uw.T
        if ub is not None:
            u = u + ub
        if gate:
            x = t.nn.functional.silu(g) * u
        else:
            x = t.nn.functional.silu(u)
        out = x @ dw.T
        if db is not None:
            out = out + db
        return out

    return fn


def _sum_override(fns: list):
    """Sum of per-expert callables == one Mixtral layer with k == E."""
    import torch

    def fn(h):
        out = None
        for f in fns:
            y = f(h)
            out = y if out is None else out + y
        return out

    return fn


def _distill(bundle, h, folded, *, steps, lr, device, log):
    """Gradient distillation of the folded experts against the dense teacher."""
    if steps <= 0:
        return folded, None
    cfg = train_mod.TrainConfig(
        mode="experts", k=len(folded), steps=int(steps), lr=float(lr),
        device=device, allow_nonidentity=True, identity_check=False,
        router_init="uniform", route_norm="sum-k", val_frac=0.1,
    )
    student = oracle_mod.LayerBundle(
        src_dir=bundle.src_dir, layer=bundle.layer, E=len(folded),
        k=len(folded), H=bundle.H, I=bundle.I, C=bundle.C,
        act=bundle.act, gate=bundle.gate, experts=[dict(w) for w in folded],
        dense=bundle.dense, router=None, config=bundle.config,
        n_layers=bundle.n_layers,
    )
    import tempfile

    ckpt = os.path.join(tempfile.gettempdir(), f"fmoe_seq_layer{int(bundle.layer)}.pt")
    res = train_mod.train_layer(student, h, cfg, layer=bundle.layer, out=ckpt, log=log)
    state = train_mod.load_checkpoint(ckpt)
    model = train_mod.load_model_from_checkpoint(state, int(bundle.layer))
    trained = []
    for e in range(len(folded)):
        exp = model.experts[e]
        w = {}
        for key, attr in (("gate_proj.weight", "gate_w"),
                          ("up_proj.weight", "up"),
                          ("down_proj.weight", "down"),
                          ("gate_proj.bias", "gate_b"),
                          ("up_proj.bias", "up_b"),
                          ("down_proj.bias", "down_b")):
            val = getattr(exp, attr, None)
            if val is not None:
                w[key] = val.detach().cpu().numpy().astype(np.float32)
        trained.append(w)
    return trained, res


def compress(src_dir: str, out_dir: str, *, keep: int, token_ids,
             steps: int = 0, lr: float = 5e-4, device: str = "cpu",
             grouping: str = "similarity", mode: str = "linear",
             ridge: float = 1e-3, shard_size_mb: float = 1024.0,
             force: bool = False, log=print) -> dict:
    """Fold every layer to K experts, in order, with the student's own inputs."""
    src = os.path.abspath(str(src_dir))
    out = os.path.abspath(str(out_dir))
    if os.path.isdir(out) and os.listdir(out) and not force:
        raise FileExistsError(f"{out} exists and is not empty (use --force)")
    os.makedirs(out, exist_ok=True)

    teacher = forward_mod.load_model(src, dtype="float32", device="cpu")
    files, ordered, shards = surgery.discover(src)
    layers = sorted(int(x) for x in auto_mod.discover_layers(src))

    total = sum(shards[f].nbytes(n) for f in files for n in ordered[f])
    target = int(shard_size_mb * 1024 * 1024)
    writer = surgery.ShardWriter(out, max(1, int(np.ceil(total / target))), target,
                                 {"format": "pt"})

    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            if ".mlp.experts." in name or name.endswith(".mlp.gate.weight"):
                continue
            writer.add(name, np.asarray(sh.get(name)), sh.dtype(name))

    overrides = {}
    reports = []

    def override(layer, h):
        fn = overrides.get(layer)
        return None if fn is None else fn(h)

    with open(os.path.join(src, "config.json"), "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    for layer in layers:
        h, _ = forward_mod.hidden_states(
            teacher, token_ids, upto_layer=layer, mlp_override=override)
        bundle = oracle_mod.load_layer(src, layer)
        folded, stats = fold_mod.fold_layer(bundle, h, keep, grouping, mode, ridge)
        if steps:
            folded, res = _distill(bundle, h, folded, steps=steps, lr=lr,
                                   device=device, log=log)
            if res is not None:
                stats["distilled"] = True
        fns = [_torch_mlp(w, bundle.act, bundle.gate) for w in folded]
        overrides[layer] = _sum_override(fns)
        reports.append(stats)

        for e, w in enumerate(folded):
            for kind, arr in w.items():
                if arr is None:
                    continue
                base, param = kind.split(".")
                writer.add(f"model.layers.{layer}.mlp.experts.{e}.{base}.{param}",
                           np.asarray(arr, dtype=np.float32), "BF16")
        writer.add(f"model.layers.{layer}.mlp.gate.weight",
                   np.zeros((len(folded), int(bundle.H)), dtype=np.float32), "BF16")
        log(f"  layer {layer}: E={bundle.E} -> K={len(folded)} "
            f"folded={stats['folded_rel_error']:.4f} "
            f"naive={stats['naive_rel_error']:.4f}")
        del bundle

    writer.close()

    cfg["num_local_experts"] = int(keep)
    cfg["num_experts_per_tok"] = int(keep)
    meta = cfg.get("dense2moe")
    if isinstance(meta, dict):
        width = int(cfg.get("intermediate_size") or 0)
        if width:
            meta["source_intermediate_size"] = int(keep) * width
            meta["folded_from_experts"] = int(meta.get("num_local_experts") or 0) or None
            meta["sequence"] = "sequential-fold"
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    index = {"metadata": {"total_size": int(total)},
             "weight_map": {k: v for k, v in writer.weight_map.items() if v}}
    with open(os.path.join(out, "model.safetensors.index.json"), "w",
              encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    for extra in os.listdir(src):
        path = os.path.join(src, extra)
        if not os.path.isfile(path) or extra in ("config.json",
                                                 "model.safetensors.index.json"):
            continue
        if extra.endswith(".json") or extra.startswith("tokenizer") or \
                extra in ("vocab.json", "merges.txt"):
            import shutil
            shutil.copy2(path, os.path.join(out, extra))

    mean_fold = float(np.mean([r["folded_rel_error"] for r in reports])) if reports else 0.0
    mean_naive = float(np.mean([r["naive_rel_error"] for r in reports])) if reports else 0.0
    return {
        "out_dir": out, "layers": reports, "keep": int(keep),
        "mean_folded_rel_error": mean_fold, "mean_naive_rel_error": mean_naive,
        "files": list(writer.files), "steps": int(steps),
    }

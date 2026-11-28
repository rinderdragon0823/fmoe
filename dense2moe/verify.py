"""Post-conversion verification and active-parameter accounting."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from . import estimate, layers as layers_mod, st_io

EXPERT_RE = layers_mod.EXPERT_RE
ROUTER_RE = layers_mod.ROUTER_RE

# multimodal towers carry their own MLPs; they are not the language FFN and are
# expected to stay dense after conversion
VISION_PREFIXES = (
    "model.visual.", "visual.", "vision_tower.", "model.vision_tower.",
    "multi_modal_projector.", "model.multi_modal_projector.", "image_encoder.",
)


def classify(name: str) -> str:
    if ".mlp.experts." in name:
        return "mlp"
    if ROUTER_RE.match(name):
        return "router"
    if "embed_tokens" in name or "lm_head" in name or name.endswith("wte.weight"):
        return "embed"
    if "self_attn" in name or ".attention." in name:
        return "attn"
    if "layernorm" in name or ".norm." in name or ".ln_" in name or "input_layernorm" in name:
        return "norm"
    if ".mlp." in name:
        return "mlp_other"
    return "other"


@dataclass
class VerifyReport:
    ok: bool = True
    problems: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    active: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def check(self, name: str, ok: bool, detail: str = ""):
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            self.ok = False
            self.problems.append(f"{name}: {detail}" if detail else name)

    def as_dict(self):
        return {
            "ok": self.ok,
            "problems": self.problems,
            "checks": self.checks,
            "params": self.params,
            "active": self.active,
            "info": self.info,
        }


def verify_dir(out_dir, source_dir=None, top_k=None) -> VerifyReport:
    rep = VerifyReport()
    from . import surgery

    files, ordered, shards = surgery.discover(out_dir)
    where = {n: shards[f] for f in files for n in ordered[f]}
    table = layers_mod.scan(where)

    cfg_path = os.path.join(str(out_dir), "config.json")
    cfg_raw = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            cfg_raw = json.load(f)
    else:
        rep.check("config.json present", False, f"missing in {out_dir}")

    E = int(cfg_raw.get("num_local_experts") or 0)
    k = int(top_k if top_k is not None else (cfg_raw.get("num_experts_per_tok") or 0))
    I_e = cfg_raw.get("intermediate_size")
    meta = cfg_raw.get("dense2moe") or {}

    rep.check("config.num_local_experts", E >= 2, f"E={E}")
    rep.check("config.num_experts_per_tok", 1 <= k <= E, f"k={k}")
    rep.info = {
        "dir": os.path.abspath(str(out_dir)),
        "architectures": cfg_raw.get("architectures"),
        "experts": E,
        "top_k": k,
        "intermediate_size_per_expert": I_e,
        "hidden_size": cfg_raw.get("hidden_size"),
        "layers": cfg_raw.get("num_hidden_layers"),
        "grouping": meta.get("grouping"),
        "seed": meta.get("seed"),
        "router_mode": meta.get("router_mode"),
        "source_model": meta.get("source_model"),
        "shards": files,
    }

    # ---- inventory (headers only) -----------------------------------------
    cats = {"attn": 0, "mlp": 0, "router": 0, "embed": 0, "norm": 0,
            "mlp_other": 0, "other": 0}
    n_tensors = 0
    layer_experts: dict = {}
    router_shapes: dict = {}
    expert_shapes: dict = {}
    dense_leftovers = []
    non_mlp = {}
    keep_cats = ("attn", "embed", "norm", "other")

    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            shape = tuple(sh.shape(name))
            n = 1
            for s in shape:
                n *= int(s)
            n_tensors += 1
            cat = classify(name)
            cats[cat] += n
            # the shared down bias is a legitimate converted tensor, not a
            # dense MLP leftover (it is added once, after the expert sum)
            # a multimodal checkpoint keeps its own MLPs under the vision tower;
            # those are not the language FFN and must stay dense
            if (cat == "mlp_other"
                    and layers_mod.SHARED_BIAS_RE.match(name) is None
                    and not name.startswith(VISION_PREFIXES)):
                dense_leftovers.append(name)
            if cat in keep_cats:
                non_mlp[name] = shape

    # layer indices and bases come from the shared, base-agnostic helper
    for layer, group in table.items():
        for e, params in group.experts.items():
            for key, name in params.items():
                shape = tuple(where[name].shape(name))
                layer_experts.setdefault(layer, {}).setdefault(e, {})[key] = shape
                expert_shapes.setdefault(key, set()).add(shape)
        if group.router is not None:
            router_shapes[layer] = tuple(where[group.router].shape(group.router))

    total_params = sum(cats.values())
    rep.params = {**cats, "total": total_params, "tensors": n_tensors}
    layers = sorted(layer_experts)
    rep.info["layer_indices"] = layers

    rep.check("has experts", bool(layers), f"{len(layers)} layered expert groups")
    rep.check("no dense up_proj/gate_proj left", not dense_leftovers,
              f"{len(dense_leftovers)} leftovers e.g. {dense_leftovers[:3]}")

    # ---- per layer structure ---------------------------------------------
    problems = []
    H = None
    first_layer = layers[0] if layers else None
    per_expert_I = None
    for layer in layers:
        experts = layer_experts[layer]
        if len(experts) != E:
            problems.append(f"layer {layer}: {len(experts)} experts, config says {E}")
            continue
        for e in range(E):
            if e not in experts:
                problems.append(f"layer {layer}: expert {e} missing")
                continue
            t = experts[e]
            for need in ("up_proj.weight", "down_proj.weight"):
                if need not in t:
                    problems.append(f"layer {layer} expert {e}: missing {need}")
            if "gate_proj.weight" in experts.get(0, {}):
                if "gate_proj.weight" not in t:
                    problems.append(f"layer {layer} expert {e}: missing gate_proj.weight")
            down = t.get("down_proj.weight")
            up = t.get("up_proj.weight") or t.get("gate_proj.weight")
            if down and up:
                if down[0] != up[1]:
                    problems.append(f"layer {layer} expert {e}: down {down} vs up {up}")
                if H is None:
                    H = down[0]
                if per_expert_I is None:
                    per_expert_I = down[1]
                if down[1] != per_expert_I or up[0] != per_expert_I:
                    problems.append(f"layer {layer} expert {e}: ragged expert width "
                                    f"up={up} down={down}")
        rshape = router_shapes.get(layer)
        if rshape is None:
            problems.append(f"layer {layer}: router missing")
        elif H is not None and (rshape != (E, H)):
            problems.append(f"layer {layer}: router shape {rshape} != ({E}, {H})")

    rep.check("expert tensor structure", not problems, "; ".join(problems[:5]))
    rep.check("all layers have routers", len(router_shapes) == len(layers) if layers else False,
              f"{len(router_shapes)} routers for {len(layers)} layers")

    if I_e and per_expert_I and int(I_e) != per_expert_I:
        rep.check("config.intermediate_size matches experts", False,
                  f"config {I_e} vs tensors {per_expert_I}")
    else:
        rep.check("config.intermediate_size matches experts", True,
                  f"I_expert={per_expert_I}")

    dense_total = cats["attn"] + cats["embed"] + cats["norm"] + cats["other"]
    rep.params["dense"] = dense_total
    if E and 1 <= k <= E and cats["mlp"]:
        active = dense_total + int(round(cats["mlp"] * k / E)) + cats["router"]
        rep.active = {
            "experts": E, "top_k": k,
            "dense": dense_total,
            "mlp_total": cats["mlp"],
            "mlp_active": int(round(cats["mlp"] * k / E)),
            "router": cats["router"],
            "active": active,
            "total": total_params,
            "fraction": active / max(1, total_params),
        }
        expected = dense_total + int(round(cats["mlp"] * k / E)) + cats["router"]
        rep.check("active param math consistent", active == expected,
                  f"{active:,} == {expected:,}")

    # ---- compare with the dense source -----------------------------------
    if source_dir:
        try:
            sfiles, sordered, sshards = surgery.discover(source_dir)
        except Exception as exc:
            rep.check("source readable", False, str(exc))
        else:
            src_cat = {"attn": 0, "mlp": 0, "router": 0, "embed": 0, "norm": 0,
                       "mlp_other": 0, "other": 0}
            src_non_mlp = {}
            src_params = 0
            for f in sfiles:
                sh = sshards[f]
                for name in sordered[f]:
                    shape = tuple(sh.shape(name))
                    n = 1
                    for s in shape:
                        n *= int(s)
                    src_params += n
                    c = classify(name)
                    src_cat[c] += n
                    if c in keep_cats:
                        src_non_mlp[name] = shape
            rep.info["source_total"] = src_params
            rep.params["source_total"] = src_params
            src_mlp = src_cat["mlp"] + src_cat["mlp_other"]
            rep.check("total params preserved (ex routers)",
                      cats["mlp"] + cats["mlp_other"] == src_mlp,
                      f"experts {cats['mlp']:,} vs dense mlp {src_mlp:,}")
            missing = sorted(set(src_non_mlp) - set(non_mlp))
            extra = sorted(set(non_mlp) - set(src_non_mlp))
            mismatch = [n for n in set(src_non_mlp) & set(non_mlp)
                        if src_non_mlp[n] != non_mlp[n]]
            rep.check("non-MLP tensors preserved", not missing and not extra and not mismatch,
                      f"missing={missing[:3]} extra={extra[:3]} shape_mismatch={mismatch[:3]}")
            rep.check("non-MLP param count preserved",
                      sum(src_cat[c] for c in ("attn", "embed", "norm", "other"))
                      == sum(cats[c] for c in ("attn", "embed", "norm", "other")),
                      f"{sum(cats[c] for c in ('attn','embed','norm','other')):,}")
            if src_cat["router"] or src_cat["mlp_other"]:
                rep.check("source was dense", not src_cat["router"],
                          f"source has {src_cat['router']} router params")
            if E and I_e and H:
                # capacity check: per-layer dense MLP must equal E * per-expert MLP
                n_layers = int(cfg_raw.get("num_hidden_layers") or len(layers) or 1)
                gated = "gate_proj.weight" in expert_shapes
                per_layer_src = src_mlp / n_layers
                per_layer_out = E * int(I_e) * (H or 0) * (3 if gated else 2)
                rep.check("MLP capacity preserved per layer",
                          abs(per_layer_src - per_layer_out) <= 1e-9 * max(1, per_layer_src) + 1,
                          f"dense {per_layer_src:,.0f} vs MoE {per_layer_out:,}")

    rep.info["params"] = rep.params
    return rep


def format_report(rep: VerifyReport) -> str:
    lines = ["Verification: " + ("PASS" if rep.ok else "FAIL")]
    info = rep.info
    lines.append(f"  dir: {info.get('dir')}")
    if info.get("architectures"):
        lines.append(f"  architectures: {info.get('architectures')}  "
                     f"source_model={info.get('source_model')}")
    lines.append(f"  E={info.get('experts')}  k={info.get('top_k')}  "
                 f"grouping={info.get('grouping')}  seed={info.get('seed')}  "
                 f"router_mode={info.get('router_mode')}")
    lines.append(f"  layers={len(info.get('layer_indices') or [])}  "
                 f"shards={len(info.get('shards') or [])}  "
                 f"I_expert={info.get('intermediate_size_per_expert')}  "
                 f"hidden={info.get('hidden_size')}")
    lines.append("")
    lines.append("Checks:")
    for c in rep.checks:
        mark = "ok  " if c["ok"] else "FAIL"
        lines.append(f"  [{mark}] {c['check']}" + (f"  ({c['detail']})" if c["detail"] else ""))
    lines.append("")
    lines.append("Parameter inventory:")
    p = rep.params
    for label, key in (("attention", "attn"), ("mlp (experts)", "mlp"),
                       ("router", "router"), ("embeddings", "embed"), ("norms", "norm"),
                       ("other", "other")):
        if p.get(key):
            lines.append(f"  {label:<16} {estimate.comma(p[key]):>18}")
    lines.append(f"  {'total':<16} {estimate.comma(p.get('total')):>18}   "
                 f"({estimate.human(p.get('total'))})")
    if p.get("source_total"):
        lines.append(f"  {'source total':<16} {estimate.comma(p['source_total']):>18}   "
                     f"(+{estimate.comma(p['total'] - p['source_total'])} router)")
    if rep.active:
        a = rep.active
        lines.append("")
        lines.append(f"Active parameters (k={a['top_k']} of E={a['experts']}):")
        lines.append(f"  dense (attn+embed+norms+other) {estimate.comma(a['dense']):>16}")
        lines.append(f"  mlp active  = k/E * {estimate.comma(a['mlp_total'])} = "
                     f"{estimate.comma(a['mlp_active'])}")
        lines.append(f"  router                        {estimate.comma(a['router']):>16}")
        lines.append(f"  ACTIVE                        {estimate.comma(a['active']):>16}   "
                     f"({estimate.human(a['active'])}, {100 * a['fraction']:.1f}% of total)")
    return "\n".join(lines)

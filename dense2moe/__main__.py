"""CLI: python -m dense2moe {estimate,plan,convert,verify,inspect}

Stage 2 (蠑ｷ蛻ｶMoE螟画鋤蝎ｨ / fmoe):
    python -m dense2moe {oracle,fit,squeeze,allocate,pack,dequant-check,prove}

GGUF export (llama.cpp):
    python -m dense2moe {export-mixtral,collapse,export-native,export-gguf,gguf-check}
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import __version__, estimate, router, st_io, surgery, verify
from . import allocate as allocate_mod
from . import auto as auto_mod
from . import collapse as collapse_mod
from . import native_moe as native_moe_mod
from . import gguf_export, hf_native, mixtral_hf, verify_gguf
from . import oracle as oracle_mod
from . import pack as pack_mod
from . import place as place_mod
from . import fold as fold_mod
from . import patch_apply as patch_apply_mod
from . import router_fit, squeeze as squeeze_mod
from .config import ModelConfig
from .plan import Plan


def _load_cfg(args) -> tuple:
    if args.config:
        cfg = ModelConfig.from_file(args.config)
        src = args.src or os.path.dirname(os.path.abspath(args.config))
    elif args.src:
        cfg = ModelConfig.from_file(os.path.join(args.src, "config.json"))
        src = args.src
    else:
        raise SystemExit("error: pass --config PATH or --src MODEL_DIR")
    if args.vocab_size:
        cfg.vocab_size = estimate.parse_size(args.vocab_size)
    if args.intermediate_size:
        cfg.intermediate_size = estimate.parse_size(args.intermediate_size)
    if getattr(args, "hidden_size", None):
        cfg.hidden_size = estimate.parse_size(args.hidden_size)
    return cfg, src


def cmd_estimate(args) -> int:
    cfg, src = _load_cfg(args)
    mlp_type = args.mlp_type
    if mlp_type == "auto":
        mlp_type = None
        if src and os.path.isdir(src):
            mlp_type = estimate.detect_mlp_type(src)
        if not mlp_type:
            mlp_type = "swiglu"
            cfg.warnings.append("MLP type not detected from tensors; assuming swiglu (3*H*I)")
    budget = estimate.build_budget(cfg, mlp_type)

    out = [estimate.format_budget(budget, args.experts, args.top_k)]
    analyses = []
    if args.target_active:
        target = estimate.parse_size(args.target_active)
        an = estimate.analyze_active(budget, target, max_experts=args.max_experts)
        analyses.append(an)
        out.append(estimate.format_target(an, budget))
    if args.target_total:
        target = estimate.parse_size(args.target_total)
        an = estimate.analyze_total(budget, target, max_experts=args.max_experts)
        analyses.append(an)
        out.append(estimate.format_target(an, budget))
    text = "\n".join(out)
    print(text)
    if args.json:
        payload = {
            "config": {
                "arch": cfg.arch,
                "hidden_size": cfg.hidden_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "intermediate_size": cfg.intermediate_size,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.kv_heads,
                "head_dim": cfg.head_dim,
                "vocab_size": cfg.vocab_size,
                "tie_word_embeddings": cfg.tie_word_embeddings,
                "mlp_type": mlp_type,
            },
            "budget": {k: v for k, v in [
                ("attn", budget.attn), ("mlp", budget.mlp), ("embed", budget.embed),
                ("norms", budget.norms), ("total", budget.total), ("dense", budget.dense),
            ]},
            "analyses": [a.as_dict() for a in analyses],
        }
        print(json.dumps(payload, indent=2))
    return 0


def cmd_plan(args) -> int:
    cfg, src = _load_cfg(args)
    mlp_type = args.mlp_type
    if mlp_type == "auto":
        mlp_type = (estimate.detect_mlp_type(src) if src and os.path.isdir(src) else None) or "swiglu"
    budget = estimate.build_budget(cfg, mlp_type)
    E, k = args.experts, args.top_k
    if E is None:
        if not args.target_active:
            raise SystemExit("error: pass --experts (or --target-active to auto-pick)")
        an = estimate.analyze_active(budget, estimate.parse_size(args.target_active),
                                     max_experts=args.max_experts)
        print(estimate.format_target(an, budget))
        if not an.best:
            return 2
        E, k = an.best["experts"], an.best["top_k"]
    plan = Plan(experts=E, top_k=k or 1, grouping=args.grouping, seed=args.seed,
                router_mode=args.router_mode, router_scale=args.router_scale)
    print(f"plan: {plan.describe(int(cfg.intermediate_size or 0))}")
    print(f"  {router.describe(plan.router_mode, plan.router_scale, plan.experts)}")
    print(f"  active params: {estimate.comma(budget.active(plan.experts, plan.top_k))} "
          f"({estimate.human(budget.active(plan.experts, plan.top_k))}) of "
          f"{estimate.comma(budget.moe_total(plan.experts))} total")
    print(f"  output shards: expert width {int(cfg.intermediate_size or 0) // plan.experts} "
          f"units each")
    return 0


def cmd_convert(args) -> int:
    if args.exact:
        args.router_mode = "none"
        if args.top_k is None and args.experts:
            args.top_k = args.experts
    if args.experts is None:
        raise SystemExit("error: --experts is required")
    if args.top_k is None:
        raise SystemExit("error: --top-k is required (use --exact for k=E)")
    try:
        result = surgery.convert(
            args.src, args.out,
            experts=args.experts, top_k=args.top_k, grouping=args.grouping,
            seed=args.seed, router_mode=args.router_mode, router_scale=args.router_scale,
            shard_size_mb=args.shard_size_mb, force=args.force, arch=args.arch,
            out_arch=args.out_arch,
            dtype=args.dtype, copy_aux=not args.no_copy_aux, dry_run=args.dry_run,
            verify_inline=getattr(args, "verify_inline", False),
            consume_source=getattr(args, "consume_source", False),
            skip_prefixes=tuple(getattr(args, "skip_prefix", None) or ()),
        )
    except surgery.ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for w in result.warnings:
        print(f"[warn] {w}", file=sys.stderr)
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    print(f"converted: {result.src_tensors} -> {result.out_tensors} tensors, "
          f"{len(result.shards)} shard(s) in {result.out_dir}")
    print(f"  source params      {estimate.comma(result.src_params)}")
    print(f"  expert params      {estimate.comma(result.expert_params)}")
    print(f"  router params      {estimate.comma(result.router_params)}")
    print(f"  output params      {estimate.comma(result.src_params + result.router_params)}"
          "  (identical total + routers)")
    print(f"  plan               E={result.experts} k={result.top_k} "
          f"grouping={result.grouping} seed={result.seed} "
          f"router={result.router_mode}(scale={result.router_scale:g})")
    print(f"  source MLP arch    {result.detected_arch} ({result.arch_display})")
    print("next: python -m dense2moe verify --dir " + result.out_dir)
    return 0


def cmd_verify(args) -> int:
    rep = verify.verify_dir(args.dir, source_dir=args.source, top_k=args.top_k)
    print(verify.format_report(rep))
    if args.json:
        print(json.dumps(rep.as_dict(), indent=2))
    return 0 if rep.ok else 1


def cmd_inspect(args) -> int:
    files, ordered, shards = surgery.discover(args.src)
    total = 0
    n = 0
    print(f"dir: {os.path.abspath(args.src)}   shards: {len(files)}")
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            shape = tuple(sh.shape(name))
            size = 1
            for s in shape:
                size *= int(s)
            total += size
            n += 1
    print(f"  tensors: {n}   params: {estimate.comma(total)} ({estimate.human(total)})")
    print(f"  mlp type: {estimate.detect_mlp_type(args.src)}")
    print(f"  first shard: {files[0]}  ({len(ordered[files[0]])} tensors)")
    sample = ordered[files[0]][:6]
    for name in sample:
        print(f"    {name}  {tuple(shards[files[0]].shape(name))} "
              f"{shards[files[0]].dtype(name)}")
    return 0


# --------------------------------------------------------------------------- #
# stage 2: 蠑ｷ蛻ｶMoE螟画鋤蝎ｨ / fmoe
# --------------------------------------------------------------------------- #

def _add_data_args(sp) -> None:
    sp.add_argument("--hidden", default=None,
                    help="cached hidden states .npy/.npz [N, hidden] (default: synthetic)")
    sp.add_argument("--tokens", type=int, default=128,
                    help="number of synthetic tokens when --hidden is absent")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--layer", type=int, default=0)


def _load_hidden(args, hidden_size: int) -> np.ndarray:
    if getattr(args, "hidden", None):
        path = str(args.hidden)
        if path.endswith(".npz"):
            with np.load(path) as z:
                key = "h" if "h" in z.files else z.files[0]
                arr = np.asarray(z[key])
        else:
            arr = np.asarray(np.load(path))
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != int(hidden_size):
            raise ValueError(
                f"--hidden must be [N, {hidden_size}], got {tuple(arr.shape)}"
            )
        return arr
    n = int(getattr(args, "tokens", 128) or 128)
    return np.random.default_rng(int(getattr(args, "seed", 0) or 0)).normal(
        0.0, 1.0, size=(n, int(hidden_size)))


def cmd_oracle(args) -> int:
    b = oracle_mod.load_layer(args.dir, args.layer)
    h = _load_hidden(args, b.H)
    k = int(args.top_k or b.k)
    res = oracle_mod.oracle_assign(b, h, k, max_subsets=args.max_subsets)
    print(f"oracle: layer {b.layer} E={b.E} k={res.k} tokens={res.n_tokens} "
          f"subsets/token={res.subsets_considered}")
    print(f"  relative output error {res.rel_error:.6e}   "
          f"reconstruction {res.reconstruction:.8f}   exact={res.exact}")
    print(f"  {'expert':<8}{'count':>10}{'freq':>10}")
    freq = res.frequency()
    for e in range(b.E):
        print(f"  {e:<8}{int(res.selection_counts[e]):>10}{freq[e]:>10.4f}")
    if args.json:
        print(json.dumps(res.as_dict(include_subsets=args.subsets), indent=2))
    return 0


def cmd_fit(args) -> int:
    b = oracle_mod.load_layer(args.dir, args.layer)
    h = _load_hidden(args, b.H)
    k = int(args.top_k or max(1, b.E // 2))
    ref = oracle_mod.oracle_assign(b, h, k)
    targets = router_fit.targets_from_subsets(ref.best_subsets, b.E)
    fit = router_fit.fit_router(h, targets, k, ridge=args.ridge,
                                val_frac=args.val_frac, seed=args.seed)
    m = fit.metrics
    print(f"router fit: layer {b.layer} E={b.E} k={k} "
          f"train={m['n_train']} val={m['n_val']} ridge={args.ridge:g} "
          f"(closed-form ridge, no backprop)")
    print(f"  top-{k} accuracy   train {m['train_topk']:.3f}   "
          f"val {m['val_topk']:.3f}   chance {m['chance_topk']:.3f}")
    print(f"  exact subset      train {m['train_exact']:.3f}   "
          f"val {m['val_exact']:.3f}   chance {m['chance_exact']:.4f}")
    rec = [None if v is None else round(v, 3) for v in m["val_per_expert_recall"]]
    print(f"  val recall/expert {rec}  min {m['val_recall_min']:.3f} "
          f"max {m['val_recall_max']:.3f}")
    print(f"  oracle expert counts {m['per_expert_counts']}")
    print("  note: the Mixtral router tensor cannot store a bias; fmoe keeps (W, b) "
          "for analysis")
    if args.out:
        router_fit.save_fit(args.out, fit)
        print(f"router -> {args.out}")
    if args.json:
        print(json.dumps(fit.as_dict(), indent=2))
    return 0


def cmd_squeeze(args) -> int:
    b = oracle_mod.load_layer(args.dir, args.layer)
    h = _load_hidden(args, b.H)
    router = router_fit.load_fit(args.router) if args.router else None
    points = squeeze_mod.squeeze_curve(
        b, h, bits=args.bits, group_size=args.group_size, mode=args.mode,
        router=router, fit_k=args.fit_k, ridge=args.ridge,
    )
    bytes_e = squeeze_mod.expert_byte_map(b, args.bits, args.group_size, args.mode)
    budget = estimate.parse_size(args.budget_bytes) if args.budget_bytes else None
    target = estimate.parse_size(args.target_active) if args.target_active else None
    picked = squeeze_mod.auto_pick(points, budget, target)
    print(squeeze_mod.format_table(points, args.bits, sum(bytes_e), picked,
                                   budget, target))
    path = squeeze_mod.write_curve(
        args.out, b, points, bits=args.bits, group_size=args.group_size,
        mode=args.mode, picked=picked, budget_bytes=budget,
        target_active=target, file_bytes=sum(bytes_e),
    )
    print(f"curve -> {path}")
    return 0


def cmd_allocate(args) -> int:
    b = oracle_mod.load_layer(args.dir, args.layer)
    h = _load_hidden(args, b.H)
    k = int(args.top_k or b.k)
    ref = oracle_mod.oracle_assign(b, h, k)
    D, S, opts = allocate_mod.distortion_table(
        b, h, group_size=args.group_size, mode=args.mode)
    alloc = allocate_mod.allocate_bits(
        b, D, S, ref.frequency(), estimate.parse_size(args.budget_bytes),
        opts=opts, allow_drop=args.allow_drop, group_size=args.group_size, k=k,
    )
    print(allocate_mod.format_table(alloc))
    if getattr(args, "plan_out", None):
        with open(args.plan_out, "w", encoding="utf-8") as f:
            json.dump(alloc.as_dict(), f, indent=2)
            f.write("\n")
        print(f"plan -> {args.plan_out}  (use: pack --plan {args.plan_out})")
    if args.json:
        print(json.dumps(alloc.as_dict(), indent=2))
    return 0


def cmd_pack(args) -> int:
    res = pack_mod.pack_dir(
        args.dir, args.out, bits=args.bits, group_size=args.group_size,
        mode=args.mode, force=args.force, shard_size_mb=args.shard_size_mb,
        plan=getattr(args, "plan", None),
    )
    group = "per-tensor" if res["group_size"] is None else f"group {res['group_size']}"
    bshow = res["bits"] if not getattr(args, "plan", None) else "mixed from plan"
    print(f"packed: {res['quantized_tensors']} expert tensors at {bshow} "
          f"({group}), {res['untouched_tensors']} untouched")
    print(f"  shards {len(res['shards'])}   ~{res['total_bytes'] / 1048576:.2f} MiB   "
          f"-> {res['out_dir']}")
    print(f"  manifest {res['manifest']}")
    print(f"next: python -m dense2moe dequant-check --dir {res['out_dir']} "
          f"--ref {args.dir}")
    return 0


def cmd_dequant_check(args) -> int:
    ref = args.ref
    if not ref:
        man = pack_mod.load_manifest(args.dir)
        ref = man.get("source")
        if not ref:
            raise ValueError("--ref is required (manifest has no source path)")
        print(f"reference (from manifest): {ref}")
    rep = pack_mod.dequant_check(args.dir, ref)
    print(pack_mod.format_check(rep))
    if args.json:
        print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


def cmd_prove(args) -> int:
    rows = oracle_mod.prove_dir(args.dir, args.source, tokens=args.tokens,
                                seed=args.seed)
    print(oracle_mod.format_prove(rows))
    worst = max(
        max(r["max_abs_vs_reassembled"], r.get("max_abs_vs_source", 0.0))
        for r in rows
    )
    if args.json:
        print(json.dumps({"ok": worst <= 1e-5, "worst_max_abs": worst, "layers": rows},
                         indent=2))
    return 0 if worst <= 1e-5 else 1


def cmd_auto(args) -> int:
    try:
        opts = tuple(sorted({int(b) for b in str(args.bits_options).split(",")
                             if b.strip()}))
    except ValueError:
        raise SystemExit("error: --bits-options must be a comma list of ints "
                         "(e.g. 2,3,4,6,8)")
    messages = []
    res = auto_mod.auto_pipeline(
        args.dir, hidden_dir=args.hidden_dir, budget_bytes=args.budget_bytes,
        top_k=args.top_k, auto_k=args.auto_k, bits_options=opts,
        group_size=args.group_size, mode=args.mode,
        allow_synthetic=args.allow_synthetic, tokens=args.tokens, seed=args.seed,
        max_subsets=args.max_subsets, plan_out=args.plan_out,
        pack_out=args.pack_out, force=args.force, log=messages.append,
    )
    print(auto_mod.format_auto_table(res))
    for msg in messages:
        print(msg)
    if args.json:
        print(json.dumps(res, indent=2))
    if res.get("pack") is not None:
        return 0 if res["pack"]["check"]["ok"] else 1
    return 0


def cmd_apply_patch(args) -> int:
    try:
        res = patch_apply_mod.apply_patches(args.dir, args.patch_dir)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(patch_apply_mod.format_report(res))
    return 0


def cmd_fold(args) -> int:
    try:
        res = fold_mod.fold_dir(
            args.dir, args.out, keep=args.keep, hidden_dir=args.hidden_dir,
            grouping=args.grouping, mode=args.mode, tokens=args.tokens, seed=args.seed,
            allow_synthetic=args.allow_synthetic, ridge=args.ridge,
            shard_size_mb=args.shard_size_mb, force=args.force, scale=args.scale,
            method=args.method, max_fit=args.max_fit, max_guard=args.max_guard,
            max_eval=args.max_eval)
    except FileExistsError as e:
        raise SystemExit(f"error: {e}")
    except (ValueError, KeyError) as e:
        raise SystemExit(f"error: {e}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(fold_mod.format_report(res))
    return 0


def cmd_distill(args) -> int:
    try:
        from . import distill as distill_mod

        res = distill_mod.distill(
            args.teacher, args.student, args.out, corpora=args.tokens,
            eval_corpus=args.eval_corpus, resume=args.resume,
            steps=args.steps, ctx=args.ctx, batch=args.batch, accum=args.accum,
            lr=args.lr, warmup=args.warmup, kd_weight=args.kd_weight,
            temp=args.temp, eval_every=args.eval_every, save_every=args.save_every,
            val_windows=args.val_windows, device=args.device)
    except (ValueError, FileNotFoundError, ImportError) as e:
        raise SystemExit(f"error: {e}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"distilled {res['steps']} steps in {res['seconds']/60:.1f} min "
              f"-> {res['out_dir']}")
    return 0


def cmd_distill_sparse(args) -> int:
    try:
        from . import distill_moe as dm

        res = dm.distill_sparse(
            args.teacher, args.student, args.out, k=args.k, corpora=args.tokens,
            eval_corpus=args.eval_corpus, resume=args.resume, steps=args.steps,
            ctx=args.ctx, batch=args.batch, accum=args.accum, lr=args.lr,
            warmup=args.warmup, kd_weight=args.kd_weight, temp=args.temp,
            lb_weight=args.lb_weight, z_weight=args.z_weight,
            ce_weight=args.ce_weight,
            soft_balance_weight=args.soft_balance_weight,
            explore_prob=args.explore_prob, loss_chunk=args.loss_chunk,
            router_std=args.router_std, train_attention=args.train_attention,
            k_start=args.k_start,
            k_switch_frac=args.k_switch_frac, eval_every=args.eval_every,
            save_every=args.save_every, val_windows=args.val_windows,
            device=args.device, teacher_device=args.teacher_device,
            teacher_dtype=args.teacher_dtype)
    except (ValueError, FileNotFoundError, ImportError) as e:
        raise SystemExit(f"error: {e}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"sparse-distilled {res['steps']} steps in {res['seconds']/60:.1f} min "
              f"-> {res['out_dir']}")
    return 0


def cmd_materialize_sparse(args) -> int:
    try:
        from . import distill_moe as dm

        res = dm.write_sparse_dir(args.base, args.npz, args.out, k=args.k,
                                  force=args.force)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"error: {e}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"wrote {res['applied']} tensor(s) ({res['n_layers']} layers, k={res['k']})"
              f" -> {res['out_dir']}")
    return 0


def cmd_place(args) -> int:
    try:
        opts = tuple(sorted({int(b) for b in str(args.bits_options).split(",")
                             if b.strip()}))
    except ValueError:
        raise SystemExit("error: --bits-options must be a comma list of ints "
                         "(e.g. 2,3,4,6,8)")
    show = None
    if args.show_layers:
        try:
            show = [int(x) for x in str(args.show_layers).split(",") if x.strip()]
        except ValueError:
            raise SystemExit("error: --show-layers must be a comma list of "
                             "layer indices")
    cap = None
    if args.max_distortion not in (None, ""):
        try:
            cap = float(args.max_distortion)
        except ValueError:
            raise SystemExit("error: --max-distortion must be a float (e.g. 1e-4)")
    messages = []
    res = place_mod.place_plan(
        args.dir, hidden_dir=args.hidden_dir, top_k=args.top_k, bits=args.bits,
        plan_in=args.plan_in, bits_options=opts,
        vram=args.vram, ram=args.ram, ssd=args.ssd,
        vram_bw=args.vram_bw, ram_bw=args.ram_bw, pcie_bw=args.pcie_bw,
        ssd_bw=args.ssd_bw, reserve_vram=args.reserve_vram,
        hardware=args.hardware, joint=args.joint, max_distortion=cap,
        group_size=args.group_size, mode=args.mode,
        allow_synthetic=args.allow_synthetic, tokens=args.tokens,
        seed=args.seed, max_subsets=args.max_subsets, log=messages.append,
    )
    for m in messages:
        print(m)
    print(place_mod.format_place_table(res, show_layers=show))
    if args.out:
        path = os.path.abspath(str(args.out))
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
            f.write("\n")
        print(f"place: plan -> {path}")
    if args.json:
        print(json.dumps(res, indent=2))
    return 0


def cmd_export_mixtral(args) -> int:
    scale = _parse_scale(args.expert_scale)
    if scale == "auto":
        with open(os.path.join(args.dir, "config.json"), "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
        experts = int(cfg.get("num_local_experts") or 0)
        scale = mixtral_hf.auto_expert_scale(cfg, experts)
        if scale is None:
            print("[mixtral] --expert-scale auto: config claims no exact "
                  "reconstruction; keeping weights unchanged")
    res = mixtral_hf.export_dir(
        args.dir, args.out, force=args.force,
        shard_size_mb=args.shard_size_mb,
        drop_shared_bias=args.drop_shared_bias,
        expert_scale=scale,
    )
    print(mixtral_hf.format_result(res))
    if args.json:
        print(json.dumps(res.as_dict(), indent=2))
    return 0


def cmd_export_moe_native(args) -> int:
    res = native_moe_mod.export_moe_native(
        args.dir, args.out, target=args.target,
        shexp=args.shared_expert_size, copy=args.copy, force=args.force,
    )
    print(f"export-native-moe: {res['shards']} shards ({'/'.join(res['shard_mode'])}), "
          f"{res['shexp_tensors']} synthetic shared-expert tensors "
          f"({res['shexp_shard_bytes'] / 1e6:.1f} MB), vision: text-only")
    print(f"  -> {res['out']}")
    print(f"  next: {res['next_cmd']}")
    if args.json:
        print(json.dumps(res, indent=2))
    return 0


def _parse_scale(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("auto", "none", "off", ""):
        return None if text in ("none", "off", "") else "auto"
    try:
        return float(text)
    except ValueError:
        raise SystemExit("error: --expert-scale must be 'auto', 'none' or a number")


def cmd_export_gguf(args) -> int:
    if args.matrix:
        if args.json:
            print(json.dumps({"families": gguf_export.matrix_rows(),
                              "layouts": gguf_export.layout_rows()}, indent=2))
        else:
            print(gguf_export.matrix_table())
            print()
            print(gguf_export.layout_table())
        return 0
    if not args.out:
        raise SystemExit("error: --out is required unless --matrix is used")
    if not args.dir:
        raise SystemExit("error: --dir is required")
    res = gguf_export.export_gguf(
        args.dir, args.out, mixtral_dir=args.mixtral_dir,
        native_dir=args.native_dir, mode=args.mode, source=args.source,
        outtype=args.outtype, scratch=args.scratch, bin_dir=args.bin_dir,
        venv_dir=args.venv_dir, rev=args.llamacpp_rev,
        quantize=args.quantize, expert_scale=args.expert_scale,
        force=args.force,
    )
    print(gguf_export.format_export(res))
    if args.json:
        print(json.dumps(res, indent=2))
    return 0


def cmd_collapse(args) -> int:
    res = hf_native.export_dir(
        args.dir, args.out, force=args.force, arch=args.arch,
        shard_size_mb=args.shard_size_mb, source=args.source,
    )
    print(hf_native.format_result(res))
    if args.json:
        print(json.dumps(res.as_dict(), indent=2))
    return 0


def cmd_gguf_check(args) -> int:
    corpus = args.corpus
    if corpus and not os.path.isfile(corpus):
        raise SystemExit(f"error: --corpus {corpus!r} does not exist")
    rep = verify_gguf.check(
        args.gguf, args.bin_dir, prompt=args.prompt, n_predict=args.n_predict,
        corpus=corpus, ctx=args.ctx, chunks=args.chunks, timeout=args.timeout,
        expect_ppl=args.expect_ppl, ppl_tol=args.ppl_tol,
    )
    print(verify_gguf.format_report(rep))
    if args.json:
        print(json.dumps(rep, indent=2))
    if not rep["ok"]:
        return 1
    if not (rep.get("ppl_check") or {}).get("ok", True):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dense2moe",
        description="Convert a dense HuggingFace transformer into a Mixtral-style MoE "
                    "checkpoint (same total params, k-of-E active experts per token).",
    )
    p.add_argument("--version", action="version", version=f"dense2moe {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", help="path to config.json")
        sp.add_argument("--src", help="model directory (uses its config.json)")
        sp.add_argument("--vocab-size", type=str, default=None,
                        help="override vocab_size (e.g. 128000)")
        sp.add_argument("--intermediate-size", type=str, default=None,
                        help="override intermediate_size")
        sp.add_argument("--hidden-size", type=str, default=None, help=argparse.SUPPRESS)
        sp.add_argument("--mlp-type", choices=["auto", "swiglu", "mlp"], default="auto",
                        help="swiglu = gate+up+down (3*H*I), mlp = up+down (2*H*I)")

    e = sub.add_parser("estimate", help="parameter budget and target feasibility")
    common(e)
    e.add_argument("-E", "--experts", type=int, default=None, help="show MoE numbers for E")
    e.add_argument("-k", "--top-k", type=int, default=None)
    e.add_argument("--target-active", default=None, help="e.g. 3B, 1500000000")
    e.add_argument("--target-total", default=None, help="e.g. 27B")
    e.add_argument("--max-experts", type=int, default=64)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_estimate)

    plc = sub.add_parser("plan", help="pick E/k and print the split plan")
    common(plc)
    plc.add_argument("-E", "--experts", type=int, default=None)
    plc.add_argument("-k", "--top-k", type=int, default=None)
    plc.add_argument("--grouping", choices=["contiguous", "norm", "random"], default="contiguous")
    plc.add_argument("--seed", type=int, default=42)
    plc.add_argument("--router-mode", choices=["uniform", "random", "importance", "none"],
                    default="uniform")
    plc.add_argument("--router-scale", type=float, default=1.0)
    plc.add_argument("--target-active", default=None)
    plc.add_argument("--max-experts", type=int, default=64)
    plc.set_defaults(func=cmd_plan)

    c = sub.add_parser("convert", help="perform the surgery on a safetensors model")
    c.add_argument("--src", required=True, help="dense model directory")
    c.add_argument("--out", required=True, help="output directory (must be empty/new)")
    c.add_argument("-E", "--experts", type=int, required=True)
    c.add_argument("-k", "--top-k", type=int, default=None)
    c.add_argument("--grouping", choices=["contiguous", "norm", "random"], default="contiguous")
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--router-mode", choices=["uniform", "random", "importance", "none"],
                   default="uniform")
    c.add_argument("--router-scale", type=float, default=1.0)
    c.add_argument("--router-dtype", default="float32", choices=["float32"],
                   help="routers are always float32 (tiny, and safest to load)")
    c.add_argument("--shard-size-mb", type=float, default=1024.0)
    c.add_argument("--dtype", default="preserve",
                   choices=["preserve", "float32", "bfloat16", "float16"])
    c.add_argument("--verify-inline", action="store_true",
                   help="check concat(experts) == source FFN per layer while converting; "
                        "needed when the source will be deleted (large models)")
    c.add_argument("--consume-source", action="store_true",
                   help="delete each source shard after it has been converted; keeps the "
                        "peak disk usage at about one copy instead of two")
    c.add_argument("--skip-prefix", action="append", default=None,
                   help="drop tensors under this name prefix (repeatable), e.g. an MTP "
                        "drafter that would look like a second MLP convention")
    c.add_argument("--arch", default="auto",
                   help="input MLP naming convention: auto (default) or one of "
                        "llama, updown, phi3, gpt2, falcon, mpt, bert, t5")
    c.add_argument("--out-arch", default="MixtralForCausalLM",
                   help="architectures[0] written into the output config.json")
    c.add_argument("--exact", action="store_true",
                   help="shorthand for --router-mode none and k=E (proves exact reconstruction)")
    c.add_argument("--force", action="store_true",
                   help="overwrite existing *.safetensors / *.json in --out")
    c.add_argument("--no-copy-aux", action="store_true",
                   help="do not copy tokenizer files from the source dir")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(func=cmd_convert)

    v = sub.add_parser("verify", help="check a converted model and print active params")
    v.add_argument("--dir", required=True)
    v.add_argument("--source", default=None, help="original dense dir, enables diff checks")
    v.add_argument("-k", "--top-k", type=int, default=None)
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_verify)

    i = sub.add_parser("inspect", help="list tensors/params of a safetensors model dir")
    i.add_argument("--src", required=True)
    i.set_defaults(func=cmd_inspect)

    # ---- stage 2: 蠑ｷ蛻ｶMoE螟画鋤蝎ｨ / fmoe ----------------------------------
    o = sub.add_parser("oracle", help="exhaustive best-k expert subset per token")
    o.add_argument("--dir", required=True, help="converted MoE directory")
    _add_data_args(o)
    o.add_argument("-k", "--top-k", type=int, default=None)
    o.add_argument("--max-subsets", type=int, default=oracle_mod.DEFAULT_MAX_SUBSETS)
    o.add_argument("--subsets", action="store_true",
                   help="include per-token best subsets and residuals in --json")
    o.add_argument("--json", action="store_true")
    o.set_defaults(func=cmd_oracle)

    f = sub.add_parser("fit", help="closed-form (training-free) router fit")
    f.add_argument("--dir", required=True)
    _add_data_args(f)
    f.add_argument("-k", "--top-k", type=int, default=None,
                   help="selection k used for targets/evaluation (default E//2)")
    f.add_argument("--ridge", type=float, default=1.0)
    f.add_argument("--val-frac", type=float, default=0.2)
    f.add_argument("--out", default=None, help="save the fitted router as .npz")
    f.add_argument("--json", action="store_true")
    f.set_defaults(func=cmd_fit)

    q = sub.add_parser("squeeze", help="k = E..1 curve: error vs active bytes/params")
    q.add_argument("--dir", required=True)
    _add_data_args(q)
    q.add_argument("--bits", type=int, default=4,
                   help="per-expert bit width for the byte estimate (default 4)")
    q.add_argument("--group-size", type=int, default=32)
    q.add_argument("--mode", choices=["group", "tensor"], default="group")
    q.add_argument("--router", default=None, help="fitted router .npz (else fit inline)")
    q.add_argument("--fit-k", type=int, default=None)
    q.add_argument("--ridge", type=float, default=1.0)
    q.add_argument("--budget-bytes", default=None,
                   help="active bytes/token budget; auto-picks the largest feasible k")
    q.add_argument("--target-active", default=None,
                   help="active parameter budget; auto-picks the largest feasible k")
    q.add_argument("--out", default="fmoe_squeeze.json", help="JSON curve output path")
    q.set_defaults(func=cmd_squeeze)

    a = sub.add_parser("allocate", help="sensitivity x frequency bit allocation")
    a.add_argument("--dir", required=True)
    _add_data_args(a)
    a.add_argument("-k", "--top-k", type=int, default=None)
    a.add_argument("--budget-bytes", required=True,
                   help="expert-weight byte budget (e.g. 32768 or 32K)")
    a.add_argument("--group-size", type=int, default=32)
    a.add_argument("--mode", choices=["group", "tensor"], default="group")
    a.add_argument("--allow-drop", action="store_true",
                   help="allow dropping low-frequency experts to fit the budget")
    a.add_argument("--plan-out", default=None,
                   help="write this allocation as JSON for `pack --plan`")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_allocate)

    pk = sub.add_parser("pack", help="write a bit-packed int8/uint8 artifact + manifest")
    pk.add_argument("--dir", required=True, help="converted MoE directory")
    pk.add_argument("--out", required=True)
    pk.add_argument("--bits", type=int, default=4)
    pk.add_argument("--group-size", type=int, default=32)
    pk.add_argument("--mode", choices=["group", "tensor"], default="group")
    pk.add_argument("--plan", default=None,
                    help="per-expert bit allocation JSON from `allocate --plan-out`; "
                         "experts missing from the plan use --bits")
    pk.add_argument("--shard-size-mb", type=float, default=512.0)
    pk.add_argument("--force", action="store_true")
    pk.set_defaults(func=cmd_pack)

    dc = sub.add_parser("dequant-check",
                        help="dequantize a packed artifact and compare to the reference")
    dc.add_argument("--dir", required=True, help="packed (quantized) directory")
    dc.add_argument("--ref", default=None,
                    help="converted (unquantized) directory (default: manifest source)")
    dc.add_argument("--json", action="store_true")
    dc.set_defaults(func=cmd_dequant_check)

    pr = sub.add_parser("prove",
                        help="exact-reconstruction check (sum of experts vs dense FFN)")
    pr.add_argument("--dir", required=True, help="converted MoE directory")
    pr.add_argument("--source", default=None, help="original dense directory")
    pr.add_argument("--tokens", type=int, default=64)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_prove)

    au = sub.add_parser(
        "auto", help="whole-model pipeline: discovery -> oracle -> global bits -> plan")
    au.add_argument("--dir", required=True, help="converted MoE directory")
    au.add_argument("--hidden-dir", default=None,
                    help="directory with per-layer layerN.npy / layerN.npz [N, H]")
    au.add_argument("--budget-bytes", required=True,
                    help="single file-byte budget for all layers (e.g. 12GB, 512M)")
    au.add_argument("-k", "--top-k", type=int, default=None,
                    help="fixed k for every layer (default: config num_experts_per_tok)")
    au.add_argument("--auto-k", action="store_true",
                    help="pick k per layer on the error/active-byte knee "
                         "(ignores --top-k)")
    au.add_argument("--bits-options", default="2,3,4,6,8",
                    help="candidate bit widths (default 2,3,4,6,8)")
    au.add_argument("--group-size", type=int, default=32)
    au.add_argument("--mode", choices=["group", "tensor"], default="group")
    au.add_argument("--tokens", type=int, default=128,
                    help="synthetic tokens per layer when hidden states are missing")
    au.add_argument("--seed", type=int, default=0)
    au.add_argument("--max-subsets", type=int, default=oracle_mod.DEFAULT_MAX_SUBSETS)
    au.add_argument("--allow-synthetic", action="store_true",
                    help="fall back to seeded normal samples when layerN.* is missing")
    au.add_argument("--plan-out", default="fmoe_auto_plan.json",
                    help="plan JSON for `pack --plan` (default fmoe_auto_plan.json)")
    au.add_argument("--pack-out", default=None,
                    help="also pack the plan and run dequant-check (PASS/FAIL)")
    au.add_argument("--force", action="store_true",
                    help="overwrite *.safetensors/*.json in --pack-out")
    au.add_argument("--json", action="store_true")
    au.set_defaults(func=cmd_auto)

    plc = sub.add_parser(
        "place",
        help="memory-tier planner: which experts live in VRAM/RAM/SSD")
    plc.add_argument("--dir", required=True, help="converted MoE directory")
    plc.add_argument("--hidden-dir", default=None,
                    help="directory with per-layer layerN.npy / layerN.npz [N, H]")
    plc.add_argument("-k", "--top-k", type=int, default=None,
                    help="selection k for the frequency vector "
                         "(default: config num_experts_per_tok)")
    plc.add_argument("--tokens", type=int, default=128,
                    help="synthetic tokens per layer when hidden states are missing")
    plc.add_argument("--seed", type=int, default=0)
    plc.add_argument("--max-subsets", type=int, default=oracle_mod.DEFAULT_MAX_SUBSETS)
    plc.add_argument("--allow-synthetic", action="store_true",
                    help="fall back to seeded normal samples when layerN.* is missing")
    plc.add_argument("--bits", type=int, default=4,
                    help="uniform bit width when --plan-in is absent (default 4)")
    plc.add_argument("--plan-in", default=None,
                    help="bit-allocation plan from `allocate`/`auto`; its widths "
                         "drive the byte sizes")
    plc.add_argument("--bits-options", default="2,3,4,6,8",
                    help="candidate bit widths for --joint (default 2,3,4,6,8)")
    plc.add_argument("--vram", default=None,
                    help=f"VRAM capacity for experts (default "
                         f"{place_mod.DEFAULT_VRAM_BYTES // 10 ** 9}GB)")
    plc.add_argument("--ram", default=None,
                    help=f"RAM capacity for experts (default "
                         f"{place_mod.DEFAULT_RAM_BYTES // 10 ** 9}GB)")
    plc.add_argument("--ssd", default=None,
                    help="SSD capacity for experts (default 1.2TB)")
    plc.add_argument("--reserve-vram", default=None,
                    help="bytes of VRAM to leave for the dense remainder "
                         "(attention/embeddings); subtracted from --vram")
    plc.add_argument("--vram-bw", default=None,
                    help="VRAM bandwidth, e.g. 500GB/s (default 500GB/s)")
    plc.add_argument("--ram-bw", default=None,
                    help="RAM bandwidth, e.g. 50GB/s (default 50GB/s)")
    plc.add_argument("--pcie-bw", default=None,
                    help="PCIe link bandwidth for RAM-resident experts, "
                         "e.g. 25GB/s (default 25GB/s)")
    plc.add_argument("--ssd-bw", default=None,
                    help="SSD read bandwidth, e.g. 3.5GB/s (default 3.5GB/s)")
    plc.add_argument("--hardware", choices=["manual", "auto"], default="manual",
                    help="auto = detect total RAM + NVIDIA VRAM (falls back to "
                         "documented defaults and says so)")
    plc.add_argument("--joint", action="store_true",
                    help="choose (bits, tier) together under --max-distortion")
    plc.add_argument("--max-distortion", default=None,
                    help="joint quality cap (default: the --plan-in/uniform "
                         "--bits baseline distortion)")
    plc.add_argument("--group-size", type=int, default=None,
                     help="quantization group size for byte counts "
                          "(default: from --plan-in, else 32)")
    plc.add_argument("--mode", choices=["group", "tensor"], default=None,
                     help="quantization mode for byte counts "
                          "(default: from --plan-in, else group)")
    plc.add_argument("--show-layers", default=None,
                    help="comma list of layer indices to print (JSON still has all)")
    plc.add_argument("--out", default="fmoe_place.json",
                    help="placement plan JSON (default fmoe_place.json)")
    plc.add_argument("--json", action="store_true")
    plc.set_defaults(func=cmd_place)

    fld = sub.add_parser(
        "fold",
        help="fold E experts into K (activation-aware, no retraining)")
    fld.add_argument("--dir", required=True, help="converted MoE directory")
    fld.add_argument("--out", required=True,
                    help="output directory with K folded experts per layer")
    fld.add_argument("--keep", type=int, required=True,
                    help="experts to keep per layer (K)")
    fld.add_argument("--hidden-dir", default=None,
                    help="directory with per-layer layerN.npy / layerN.npz [N, H]")
    fld.add_argument("--grouping", choices=list(fold_mod.GROUPINGS),
                    default="similarity",
                    help="how to group experts before folding (default similarity)")
    fld.add_argument("--mode", choices=list(fold_mod.MODES), default="linear",
                    help="linear = fit y_j from the kept activation (default); "
                         "diag = per-unit scale on a_j")
    fld.add_argument("--method", choices=list(fold_mod.METHODS), default="anchor",
                    help="anchor = one anchor per group (default); distributed = "
                         "all kept experts jointly absorb the dropped ones, kept "
                         "subset picked by exhaustive C(E,K) guard search")
    fld.add_argument("--max-fit", type=int, default=4096,
                    help="cap the fit rows used by --method distributed (default 4096)")
    fld.add_argument("--max-guard", type=int, default=2048,
                    help="cap the guard rows used by --method distributed")
    fld.add_argument("--max-eval", type=int, default=2048,
                    help="cap the held-out eval rows used by --method distributed")
    fld.add_argument("--tokens", type=int, default=256,
                    help="synthetic tokens per layer when hidden states are missing")
    fld.add_argument("--seed", type=int, default=0)
    fld.add_argument("--allow-synthetic", action="store_true",
                    help="fall back to seeded normal samples when layerN.* is missing")
    fld.add_argument("--ridge", type=float, default=1e-3,
                    help="ridge term for the per-unit fold (default 1e-3)")
    fld.add_argument("--scale", action="store_true",
                    help="bake w2*K into the output (needed only when the dir "
                         "feeds llama.cpp directly; leave off for training and "
                         "use `export-mixtral --expert-scale K` instead)")
    fld.add_argument("--shard-size-mb", type=float, default=1024.0)
    fld.add_argument("--force", action="store_true",
                    help="allow writing into a non-empty --out")
    fld.add_argument("--json", action="store_true")
    fld.set_defaults(func=cmd_fold)

    dst = sub.add_parser(
        "distill",
        help="distil a dense teacher into a folded k<K student (batched, KD)")
    dst.add_argument("--teacher", required=True,
                     help="dense/k=E teacher dir (hidden states and logits source)")
    dst.add_argument("--student", required=True,
                     help="folded k<K student dir (initialisation; experts are trained)")
    dst.add_argument("--out", required=True,
                     help="output dir for experts_stepN.npz checkpoints and logs")
    dst.add_argument("--tokens", required=True,
                     help="training token ids: 'a.npy|0.6,b.npy|0.4' (.npy of token ids)")
    dst.add_argument("--eval-corpus", default=None,
                     help="text file for a reference PPL in the llama-perplexity layout")
    dst.add_argument("--resume", default=None, help="npz checkpoint to resume from")
    dst.add_argument("--steps", type=int, default=1000)
    dst.add_argument("--ctx", type=int, default=256)
    dst.add_argument("--batch", type=int, default=4)
    dst.add_argument("--accum", type=int, default=1)
    dst.add_argument("--lr", type=float, default=5e-4)
    dst.add_argument("--warmup", type=int, default=500)
    dst.add_argument("--kd-weight", type=float, default=0.5)
    dst.add_argument("--temp", type=float, default=2.0)
    dst.add_argument("--eval-every", type=int, default=1000)
    dst.add_argument("--save-every", type=int, default=2000)
    dst.add_argument("--val-windows", type=int, default=64)
    dst.add_argument("--device", default="cuda")
    dst.add_argument("--json", action="store_true")
    dst.set_defaults(func=cmd_distill)

    sp = sub.add_parser(
        "distill-sparse",
        help="train a genuine sparse k<E router + experts against the dense teacher")
    sp.add_argument("--teacher", required=True,
                    help="teacher dir: the ORIGINAL dense HF checkpoint (any "
                         "supported size sharing the student tokenizer), or a "
                         "converted E-expert dir (summed over all experts)")
    sp.add_argument("--student", required=True,
                    help="converted E-expert dir (experts initialise the student)")
    sp.add_argument("--teacher-device", default=None,
                    help="device for the teacher, e.g. cpu when a larger teacher "
                         "does not fit next to the student (default: --device)")
    sp.add_argument("--teacher-dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"],
                    help="teacher weight dtype (default: bfloat16)")
    sp.add_argument("--out", required=True, help="output dir for npz checkpoints")
    sp.add_argument("--k", type=int, required=True, help="experts used per token (k<E)")
    sp.add_argument("--tokens", required=True,
                    help="training token ids: 'a.npy|0.5,b.npy|0.5'")
    sp.add_argument("--eval-corpus", default=None)
    sp.add_argument("--resume", default=None)
    sp.add_argument("--steps", type=int, default=2000)
    sp.add_argument("--ctx", type=int, default=256)
    sp.add_argument("--batch", type=int, default=4)
    sp.add_argument("--accum", type=int, default=1)
    sp.add_argument("--lr", type=float, default=7e-4)
    sp.add_argument("--warmup", type=int, default=300)
    sp.add_argument("--kd-weight", type=float, default=0.5)
    sp.add_argument("--temp", type=float, default=2.0)
    sp.add_argument("--lb-weight", type=float, default=0.01)
    sp.add_argument("--z-weight", type=float, default=1e-4)
    sp.add_argument("--ce-weight", type=float, default=1.0,
                    help="weight of the next-token CE term (default 1.0)")
    sp.add_argument("--soft-balance-weight", type=float, default=0.0,
                    help="weight of the router soft-balance penalty")
    sp.add_argument("--explore-prob", type=float, default=0.0,
                    help="randomly swap the last routed expert during training "
                         "on this fraction of tokens (exploration)")
    sp.add_argument("--loss-chunk", type=int, default=32,
                    help="vocab chunk size for CE/KD loss (lower = less VRAM)")
    sp.add_argument("--router-std", type=float, default=0.02)
    sp.add_argument("--train-attention", action="store_true",
                    help="unfreeze attention + norms as well (more capacity, slower)")
    sp.add_argument("--k-start", type=int, default=None,
                    help="k used during the warmup phase (curriculum), e.g. 7")
    sp.add_argument("--k-switch-frac", type=float, default=0.35)
    sp.add_argument("--eval-every", type=int, default=500)
    sp.add_argument("--save-every", type=int, default=1000)
    sp.add_argument("--val-windows", type=int, default=48)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_distill_sparse)

    ms = sub.add_parser(
        "materialize-sparse",
        help="write a trained sparse checkpoint back into an HF Mixtral dir")
    ms.add_argument("--base", required=True, help="base converted E-expert dir")
    ms.add_argument("--npz", required=True, help="experts_stepN.npz from distill-sparse")
    ms.add_argument("--out", required=True, help="output HF dir with trained weights")
    ms.add_argument("--k", type=int, required=True)
    ms.add_argument("--force", action="store_true",
                    help="overwrite an existing --out directory (refused by default)")
    ms.add_argument("--json", action="store_true")
    ms.set_defaults(func=cmd_materialize_sparse)

    ap = sub.add_parser(
        "apply-train-patch",
        help="merge fmoe_trained.layer*.safetensors back into a checkpoint dir")
    ap.add_argument("--dir", required=True, help="checkpoint dir to rewrite in place")
    ap.add_argument("--patch-dir", required=True,
                    help="directory written by `dense2moe.train --export-dir`")
    ap.add_argument("--json", action="store_true")
    ap.set_defaults(func=cmd_apply_patch)

    mx = sub.add_parser(
        "export-mixtral",
        help="rewrite a converted dir into the HF-Mixtral layout (llama.cpp-ready)")
    mx.add_argument("--dir", required=True, help="converted MoE directory")
    mx.add_argument("--out", required=True, help="output HF-Mixtral directory")
    mx.add_argument("--shard-size-mb", type=float, default=1024.0)
    mx.add_argument("--expert-scale", default=None,
                    help="multiply expert w2 by N; 'auto' = E when the config "
                         "records exact reconstruction (compensates runtimes that "
                         "renormalise router weights, llama.cpp included)")
    mx.add_argument("--drop-shared-bias", action="store_true",
                    help="drop a shared mlp.down_proj.bias (Mixtral cannot store it)")
    mx.add_argument("--force", action="store_true")
    mx.add_argument("--json", action="store_true")
    mx.set_defaults(func=cmd_export_mixtral)

    xn = sub.add_parser(
        "export-native-moe",
        help="rewrite a converted dir into the llama.cpp-native Qwen3.5-MoE layout")
    xn.add_argument("--dir", required=True, help="converted MoE directory")
    xn.add_argument("--out", required=True, help="output directory (llama.cpp-ready)")
    xn.add_argument("--target", default="qwen35moe",
                    choices=list(native_moe_mod.TARGETS),
                    help="llama.cpp architecture to target (default: qwen35moe)")
    xn.add_argument("--shared-expert-size", type=int, default=256,
                    help="synthetic zero shared-expert width; the QWEN35MOE loader "
                         "requires the tensors, 256 keeps them Q2_K-quantizable "
                         "(default: 256)")
    xn.add_argument("--copy", action="store_true",
                    help="copy shards instead of hard-linking them")
    xn.add_argument("--force", action="store_true")
    xn.add_argument("--json", action="store_true")
    xn.set_defaults(func=cmd_export_moe_native)

    cl = sub.add_parser(
        "collapse",
        help="invert the surgery: converted MoE dir -> original dense HF layout")
    cl.add_argument("--dir", required=True, help="converted MoE directory")
    cl.add_argument("--out", required=True, help="output directory (dense layout)")
    cl.add_argument("--arch", default=None,
                    help="force the source convention (default: the one recorded "
                         "in config.dense2moe.source_mlp_convention)")
    cl.add_argument("--source", default=None,
                    help="original dense checkpoint, used only to recompute a "
                         "norm-grouping permutation that was not recorded")
    cl.add_argument("--shard-size-mb", type=float, default=1024.0)
    cl.add_argument("--force", action="store_true")
    cl.add_argument("--json", action="store_true")
    cl.set_defaults(func=cmd_collapse)

    gx = sub.add_parser(
        "export-gguf",
        help="converted dir -> (MoE | collapsed dense) -> GGUF via llama.cpp")
    gx.add_argument("--dir", default=None, help="converted MoE directory")
    gx.add_argument("--out", default=None, help="output .gguf path")
    gx.add_argument("--mode", default="auto", choices=["auto", "moe", "collapsed"],
                    help="auto = moe only where llama.cpp has an MoE graph "
                         "(llama/mistral/qwen2), collapsed = rebuild the original "
                         "dense layout (gpt2/falcon/mpt/bert/t5/phi3/gpt_neox)")
    gx.add_argument("--matrix", action="store_true",
                    help="print the per-family capability matrix and exit")
    gx.add_argument("--mixtral-dir", default=None,
                    help="where the intermediate HF-Mixtral dir goes "
                         "(default: <scratch>/mixtral-hf/model)")
    gx.add_argument("--native-dir", default=None,
                    help="where the collapsed dense HF dir goes "
                         "(default: <scratch>/native-hf/model)")
    gx.add_argument("--source", default=None,
                    help="original dense checkpoint; only needed to recompute a "
                         "norm-grouping permutation that predates the config record")
    gx.add_argument("--outtype", default="f16",
                    choices=["f32", "f16", "bf16", "q8_0", "auto"])
    gx.add_argument("--expert-scale", default=None,
                    help="see export-mixtral --expert-scale ('auto' recommended "
                         "when top_k == experts)")
    gx.add_argument("--quantize", default=None,
                    help="also run llama-quantize with this type (e.g. Q4_K_M)")
    gx.add_argument("--scratch", default=None,
                    help="scratch root for llama.cpp binary/source/venv "
                         "(default: %%TEMP%%/dense2moe-gguf)")
    gx.add_argument("--bin-dir", default=None,
                    help="existing llama.cpp bin dir (skips the download)")
    gx.add_argument("--venv-dir", default=None,
                    help="python venv for the converter (default: .venv-gguf)")
    gx.add_argument("--llamacpp-rev", default=None,
                    help="clone this llama.cpp tag for convert_hf_to_gguf.py")
    gx.add_argument("--force", action="store_true")
    gx.add_argument("--json", action="store_true")
    gx.set_defaults(func=cmd_export_gguf)

    gc = sub.add_parser(
        "gguf-check",
        help="run llama-cli + llama-perplexity on a GGUF and report arch/PPL")
    gc.add_argument("--gguf", required=True)
    gc.add_argument("--bin-dir", default=None,
                    help="llama.cpp bin dir (default: DENSE2MOE_LLAMACPP / scratch)")
    gc.add_argument("--prompt", default="hello")
    gc.add_argument("--n-predict", type=int, default=4)
    gc.add_argument("--corpus", default=None,
                    help="text file for perplexity (default: built-in paragraph x3)")
    gc.add_argument("--ctx", type=int, default=128)
    gc.add_argument("--chunks", type=int, default=None)
    gc.add_argument("--expect-ppl", type=float, default=None,
                    help="fail (exit 1) unless the measured PPL is within "
                         "--ppl-tol of this value")
    gc.add_argument("--ppl-tol", type=float, default=0.05,
                    help="relative tolerance for --expect-ppl (default 5%%)")
    gc.add_argument("--timeout", type=int, default=1800)
    gc.add_argument("--json", action="store_true")
    gc.set_defaults(func=cmd_gguf_check)
    return p


def main(argv=None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except (gguf_export.GGUFExportError, mixtral_hf.MixtralExportError,
            hf_native.NativeExportError, collapse_mod.CollapseError,
            verify_gguf.GGUFCheckError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())






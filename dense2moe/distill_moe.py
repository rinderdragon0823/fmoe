"""Sparse (k < E) MoE distillation from the dense teacher.

The converted dense2moe checkpoint keeps the exact sum-of-E-experts identity at
k = E, which is not a real MoE: every expert is active.  This module trains a
genuinely sparse k-of-E router together with the experts, so that the selected
subset alone reproduces the dense FFN:

    out = sum_{e in topk} softmax(topk logits)_e * k * F_e(h)

The ``k`` factor compensates the softmax normalisation and matches what
``export-mixtral --expert-scale k`` bakes into the GGUF, i.e. llama.cpp's own
Mixtral routing (softmax over the selected experts, weights summing to one).

Loss = CE + kd_weight * KL(teacher || student) + lb_weight * load-balance
       (+ router z-loss).

Checkpoints are ``experts_stepN.npz`` and include the routers, so a run can be
materialised into a normal HF Mixtral dir and exported/quantised with the
existing pipeline (``write_sparse_dir``).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time

import numpy as np

from . import forward

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _require_torch():
    if torch is None:  # pragma: no cover
        raise ImportError(f"dense2moe.distill_moe needs torch ({_TORCH_IMPORT_ERROR})")


def _rmsnorm(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def _attend(model, attn, x, cos, sin):
    B, n, _ = x.shape
    q = (x @ attn.q_proj.T).view(B, n, model.n_heads, model.head_dim).transpose(1, 2)
    k = (x @ attn.k_proj.T).view(B, n, model.n_kv_heads, model.head_dim).transpose(1, 2)
    v = (x @ attn.v_proj.T).view(B, n, model.n_kv_heads, model.head_dim).transpose(1, 2)
    q = forward._apply_rope(q, cos, sin)
    k = forward._apply_rope(k, cos, sin)
    if model.n_kv_heads != model.n_heads:
        try:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        except TypeError:
            rep = model.n_heads // model.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).reshape(B, n, model.hidden_size)
    return out @ attn.o_proj.T


def _expert_out(h, g, u, d):
    return (F.silu(h @ g.T) * (h @ u.T)) @ d.T


def forward_sparse_logits(model, ids, experts, routers, k, *, return_aux=False,
                          explore_prob: float = 0.0):
    """Differentiable sparse forward (llama.cpp Mixtral routing semantics).

    ``explore_prob`` randomly swaps the last routed expert for a uniform random
    one on that fraction of tokens (training only).  Without it an expert that
    is never selected gets no gradient and stays dead forever.
    """
    _require_torch()
    B, n = ids.shape
    x = model.embed[ids]
    cos, sin = forward._rope_cos_sin(model, 0, n, x.device)
    aux = {"lb": None, "z": None, "soft_bal": None, "f_all": []}
    for li, layer in enumerate(model.layers):
        a = _attend(model, layer.attn, _rmsnorm(x, layer.input_norm, model.eps), cos, sin)
        x = x + a
        h = _rmsnorm(x, layer.post_norm, model.eps)
        logits = h @ routers[li].T                     # [B, n, E]
        topv, topi = logits.topk(int(k), dim=-1)       # [B, n, k]
        if explore_prob > 0.0 and torch.is_grad_enabled():
            E = logits.shape[-1]
            mask = torch.rand(B, n, device=logits.device) < float(explore_prob)
            rand_e = torch.randint(0, E, (B, n), device=logits.device)
            rand_v = torch.gather(logits, -1, rand_e.unsqueeze(-1)).squeeze(-1)
            topi = topi.clone()
            topv = topv.clone()
            topi[..., -1] = torch.where(mask, rand_e, topi[..., -1])
            topv[..., -1] = torch.where(mask, rand_v, topv[..., -1])
        w = F.softmax(topv, dim=-1) * float(k)         # compensate softmax normalisation
        ys = [_expert_out(h, g, u, d) for (g, u, d) in experts[li]]  # E x [B,n,H]
        Y = torch.stack(ys, dim=2)                     # [B,n,E,H]
        idx = topi.unsqueeze(-1).expand(B, n, int(k), model.hidden_size)
        sel = torch.gather(Y, 2, idx)                  # [B,n,k,H]
        out = (sel * w.unsqueeze(-1)).sum(dim=2)
        x = x + out
        if return_aux:
            P = F.softmax(logits.float(), dim=-1)      # [B,n,E]
            onehot = F.one_hot(topi, num_classes=len(ys)).float()  # [B,n,k,E]
            f = onehot.mean(dim=(0, 1))                # [E]
            Pbar = P.mean(dim=(0, 1))                  # [E]
            lb = float(len(ys)) * (f * Pbar).sum()
            z = torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
            soft_bal = float(len(ys)) * Pbar.pow(2).sum()
            aux["lb"] = lb
            aux["z"] = z
            aux["soft_bal"] = soft_bal
            aux["f"] = f.detach()
            aux["f_all"].append(f.detach().sum(dim=0))
    x = _rmsnorm(x, model.norm, model.eps)
    logits = x @ model.lm_head.T
    if return_aux:
        return logits, aux
    return logits


def _dense_logits_torch(model, ids):
    """Differentiable logits of a plain dense llama-family teacher: [B, n, V]."""
    _, n = ids.shape
    x = model.embed[ids]
    cos, sin = forward._rope_cos_sin(model, 0, n, x.device)
    for layer in model.layers:
        a = _attend(model, layer.attn, _rmsnorm(x, layer.input_norm, model.eps),
                    cos, sin)
        x = x + a
        h = _rmsnorm(x, layer.post_norm, model.eps)
        x = x + forward._mlp_forward(model, layer.mlp, h)
    x = _rmsnorm(x, model.norm, model.eps)
    return x @ model.lm_head.T


def teacher_logits(teacher, ids):
    """Logits of the teacher model.

    The teacher can be the **original dense HuggingFace checkpoint** (any size
    that ``forward.load_model`` supports, e.g. a 1.8B/3.7B llm-jp-3 model with the
    same tokenizer) or a dense2moe-converted dir.  A converted dir is summed over
    all E experts (sum-k), which equals the original dense FFN after an exact
    conversion -- so both spellings give the same teacher signal.
    """
    layers = getattr(teacher, "layers", None)
    if layers and getattr(layers[0].mlp, "is_moe", False):
        from .distill import forward_logits as _moe_sum_logits
        return _moe_sum_logits(teacher, ids)
    return _dense_logits_torch(teacher, ids)


def trainable_experts_routers(student, *, router_std: float = 0.02, seed: int = 0):
    _require_torch()
    torch.manual_seed(int(seed))
    device = student.embed.device
    experts, routers = [], []
    params = []
    E = len(student.layers[0].mlp.experts)
    H = int(student.hidden_size)
    for li in range(student.n_layers):
        layer_experts = []
        for (g, u, d) in student.layers[li].mlp.experts:
            g = torch.nn.Parameter(g.detach().clone().float())
            u = torch.nn.Parameter(u.detach().clone().float())
            d = torch.nn.Parameter(d.detach().clone().float())
            params.extend([g, u, d])
            layer_experts.append((g, u, d))
        experts.append(layer_experts)
        r = torch.nn.Parameter(
            torch.randn(E, H, dtype=torch.float32, device=device) * float(router_std))
        params.append(r)
        routers.append(r)
    return experts, routers, params


def make_attention_trainable(student):
    """Turn the frozen attention/norm tensors into nn.Parameters (in place).

    Returns [(hf_name, Parameter), ...] so checkpoints can be written back into a
    normal HF Mixtral dir by name.
    """
    _require_torch()
    extras = []

    def wrap(owner, attr, hf_name):
        t = getattr(owner, attr)
        p = torch.nn.Parameter(t.detach().clone().float())
        setattr(owner, attr, p)
        extras.append((hf_name, p))

    wrap(student, "norm", "model.norm.weight")
    for li, layer in enumerate(student.layers):
        wrap(layer, "input_norm", f"model.layers.{li}.input_layernorm.weight")
        wrap(layer, "post_norm", f"model.layers.{li}.post_attention_layernorm.weight")
        for attr, base in (("q_proj", "q_proj"), ("k_proj", "k_proj"),
                           ("v_proj", "v_proj"), ("o_proj", "o_proj")):
            wrap(layer.attn, attr, f"model.layers.{li}.self_attn.{base}.weight")
    return extras


def save_sparse_checkpoint(path, experts, routers, meta=None, extras=None):
    _require_torch()
    arrays = {}
    with torch.no_grad():
        for li, layer in enumerate(experts):
            for ei, (g, u, d) in enumerate(layer):
                arrays[f"L{li}E{ei}G"] = g.detach().cpu().float().numpy()
                arrays[f"L{li}E{ei}U"] = u.detach().cpu().float().numpy()
                arrays[f"L{li}E{ei}D"] = d.detach().cpu().float().numpy()
            arrays[f"R{li}"] = routers[li].detach().cpu().float().numpy()
        for name, p in extras or []:
            arrays[f"T{name}"] = p.detach().cpu().float().numpy()
    np.savez_compressed(path, meta=np.array(json.dumps(meta or {})), **arrays)


def load_sparse_checkpoint(path, experts, routers, extras=None):
    _require_torch()
    z = np.load(path)
    with torch.no_grad():
        for li, layer in enumerate(experts):
            for ei, (g, u, d) in enumerate(layer):
                g.copy_(torch.from_numpy(np.asarray(z[f"L{li}E{ei}G"])))
                u.copy_(torch.from_numpy(np.asarray(z[f"L{li}E{ei}U"])))
                d.copy_(torch.from_numpy(np.asarray(z[f"L{li}E{ei}D"])))
            routers[li].copy_(torch.from_numpy(np.asarray(z[f"R{li}"])))
        for name, p in extras or []:
            key = f"T{name}"
            if key in z:
                p.copy_(torch.from_numpy(np.asarray(z[key])))
    return json.loads(str(z["meta"]))


def _parse_corpora(spec):
    from .distill import parse_token_spec
    return parse_token_spec(spec)


def _load_corpora(spec, val_windows, ctx, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for path, weight in _parse_corpora(spec):
        arr = np.load(path)
        if arr.dtype not in (np.uint16, np.int32, np.int64):
            arr = arr.astype(np.int32)
        n = len(arr)
        n_val = max(4096, min(200000, n // 50))
        train, val = arr[: n - n_val], arr[n - n_val:]
        mx = len(val) - ctx - 2
        wins = [int(rng.integers(0, mx)) for _ in range(val_windows)] if mx > 0 else []
        out.append({"path": path, "weight": weight, "train": train,
                    "val": val, "val_windows": wins})
    return out


@torch.no_grad() if torch is not None else (lambda f: f)
def eval_windows_sparse(student, experts, routers, k, arr, windows, ctx, batch, device,
                        chunk=32):
    _require_torch()
    total, count = 0.0, 0
    amp = device == "cuda"
    for i in range(0, len(windows), batch):
        idx = windows[i:i + batch]
        ids = torch.from_numpy(
            np.stack([arr[s:s + ctx + 1] for s in idx]).astype(np.int64)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lo = forward_sparse_logits(student, ids[:, :-1], experts, routers, k)
        flat = lo.reshape(-1, lo.shape[-1]).float()
        y = ids[:, 1:].reshape(-1)
        for s in range(0, flat.shape[0], chunk):
            e = min(flat.shape[0], s + chunk)
            ce = F.cross_entropy(flat[s:e], y[s:e], reduction="sum")
            total += float(ce)
            count += int(e - s)
    return total / max(1, count)


def _lr_mult(step, steps, warmup, min_ratio):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, steps - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def distill_sparse(teacher_dir, student_dir, out_dir, *, k, corpora,
                   eval_corpus=None, resume=None, steps=2000, ctx=256, batch=4,
                   accum=1, lr=5e-4, warmup=200, kd_weight=0.5, temp=2.0,
                   lb_weight=0.01, z_weight=1e-4, router_std=0.02,
                   k_start=None, k_switch_frac=0.35, train_attention=False,
                   soft_balance_weight=0.0, explore_prob=0.0, reset_router=False,
                   loss_chunk=32,
                   ce_weight=1.0,
                   resurrect_every=0, resurrect_std=0.1, resurrect_frac=0.05,
                   eval_every=200, save_every=1000, val_windows=32,
                   device="cuda", teacher_device=None, teacher_dtype="bfloat16",
                   log=print):
    """Train a sparse k-of-E MoE against the dense teacher."""
    _require_torch()
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "train_log.txt"), "a", encoding="utf-8")

    def log(msg):  # noqa: F811 - replace the default printer with a tee
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    # The teacher may be the original dense model (full-size, any supported
    # size sharing the student's tokenizer) or a converted MoE dir (sum-k).
    tdev = teacher_device or device
    teacher = forward.load_model(teacher_dir, dtype=teacher_dtype, device=tdev)
    student = forward.load_model(student_dir, dtype="float32", device=device)
    if int(teacher.embed.shape[0]) != int(student.embed.shape[0]):
        raise ValueError(
            f"teacher vocab {int(teacher.embed.shape[0])} != student vocab "
            f"{int(student.embed.shape[0])}: distillation needs the same "
            f"tokenizer/vocabulary (pass --teacher of the same model family)")
    is_moe_teacher = bool(getattr(teacher.layers[0].mlp, "is_moe", False))
    log(f"teacher: {teacher_dir} "
        f"({'converted MoE (sum-k)' if is_moe_teacher else 'dense'}, "
        f"{teacher.n_layers} layers, device={tdev}, dtype={teacher_dtype})")
    experts, routers, params = trainable_experts_routers(
        student, router_std=router_std)
    extras = []
    if train_attention:
        extras = make_attention_trainable(student)
        params = list(params) + [p for _, p in extras]
    log(f"sparse distill: k={k} of E={len(experts[0])}, "
        f"{sum(p.numel() for p in params)} trainable params"
        f"{' (attention unfrozen)' if train_attention else ''}")
    if resume:
        meta = load_sparse_checkpoint(resume, experts, routers, extras)
        if reset_router:
            with torch.no_grad():
                for r in routers:
                    r.copy_(torch.randn_like(r) * float(router_std))
        log(f"resumed {resume}: {meta}"
            f"{' (router re-initialised)' if reset_router else ''}")

    data = _load_corpora(corpora, val_windows, ctx)
    for c in data:
        log(f"corpus {os.path.basename(c['path'])} weight={c['weight']:.3f} "
            f"train={len(c['train'])} val={len(c['val'])}")
    weights = np.array([c["weight"] for c in data], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(1234)

    ref_tokens = None
    if eval_corpus and os.path.exists(eval_corpus):
        from tokenizers import Tokenizer
        # evaluation always uses the *student* tokenizer when available (the
        # teacher may be a larger model with an identical tokenizer)
        tok_path = os.path.join(student_dir, "tokenizer.json")
        if not os.path.isfile(tok_path):
            tok_path = os.path.join(teacher_dir, "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        with open(eval_corpus, "r", encoding="utf-8", errors="ignore") as f:
            ref_tokens = torch.tensor(tok.encode(f.read()).ids, dtype=torch.long,
                                      device=device)

    def ref_ppl():
        if ref_tokens is None:
            return None
        total, count = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=(device == "cuda")):
            for s in range(0, int(ref_tokens.numel()) - 1, ctx):
                win = ref_tokens[s:s + ctx]
                if int(win.numel()) < 2:
                    break
                lo = forward_sparse_logits(
                    student, win[None, :-1], experts, routers, k)[0].float()
                total += float(F.cross_entropy(lo, win[1:], reduction="sum"))
                count += int(win.numel()) - 1
        return math.exp(total / max(1, count))

    def evaluate_all():
        return {os.path.basename(c["path"]): eval_windows_sparse(
            student, experts, routers, k, c["val"], c["val_windows"], ctx, batch,
            device) for c in data}

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: _lr_mult(s, steps, warmup, 0.1))

    history = []
    started = time.time()
    max_starts = [len(c["train"]) - ctx - 2 for c in data]
    init = evaluate_all()
    log(f"init val CE {init} ref_ppl={ref_ppl()}")
    history.append({"event": "init", "val_ce": init})

    switch_step = int(steps * float(k_switch_frac)) if k_start else 0

    def current_k(step):
        return int(k_start) if (k_start and step <= switch_step) else int(k)

    log(f"k schedule: start k={k_start or k} for {switch_step} steps, then k={k}")
    E_total = len(experts[0])
    usage_sum = [np.zeros(E_total) for _ in range(len(experts))]
    usage_n = 0
    tokens_per_step = ctx * batch
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ce_acc = kd_acc = lb_acc = 0.0
        for _ in range(accum):
            picks = rng.choice(len(data), size=batch, p=weights)
            rows = []
            for ci in picks:
                s = int(rng.integers(0, max_starts[ci]))
                rows.append(data[ci]["train"][s:s + ctx + 1])
            ids = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            x_in, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
            t_in = x_in if tdev == device else x_in.to(tdev)
            t_amp = str(tdev).startswith("cuda") and teacher.dtype_torch in (
                torch.bfloat16, torch.float16)
            if t_amp:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                     enabled=True):
                    t_logits = teacher_logits(teacher, t_in)
            else:
                with torch.no_grad():
                    t_logits = teacher_logits(teacher, t_in)
            if tdev != device:
                t_logits = t_logits.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                s_logits, aux = forward_sparse_logits(
                    student, x_in, experts, routers, current_k(step), return_aux=True,
                    explore_prob=explore_prob)
            # Chunk the vocabulary-wide CE/KD: the 99k-vocab logits are the memory
            # and bandwidth hot spot, and per-chunk backward keeps the graph small.
            V = int(s_logits.shape[-1])
            s_flat = s_logits.reshape(-1, V)
            t_flat = t_logits.reshape(-1, V)
            y_flat = y.reshape(-1)
            count = int(s_flat.shape[0])
            ce_sum = kd_sum = 0.0
            loss_total = None
            for c0 in range(0, count, int(loss_chunk)):
                c1 = min(count, c0 + int(loss_chunk))
                s = s_flat[c0:c1].float()
                t = t_flat[c0:c1].float()
                yy = y_flat[c0:c1]
                ce_i = F.cross_entropy(s, yy, reduction="mean")
                log_s = F.log_softmax(s / temp, dim=-1)
                log_t = F.log_softmax(t / temp, dim=-1)
                kd_i = (log_t.exp() * (log_t - log_s)).sum(dim=-1).mean() * (temp * temp)
                w = (c1 - c0) / count
                loss_i = (ce_weight * ce_i + kd_weight * kd_i) * w / accum
                loss_total = loss_i if loss_total is None else loss_total + loss_i
                ce_sum += float(ce_i.detach()) * w
                kd_sum += float(kd_i.detach()) * w
            lb = aux["lb"]
            z = aux["z"]
            for li, fv in enumerate(aux["f_all"]):
                usage_sum[li] += fv.cpu().numpy()
            usage_n += 1
            sb = aux["soft_bal"]
            aux_loss = (lb_weight * lb + soft_balance_weight * sb + z_weight * z) / accum
            if loss_total is None:
                loss_total = aux_loss
            else:
                loss_total = loss_total + aux_loss
            loss_total.backward()
            ce_acc += ce_sum
            kd_acc += kd_sum
            lb_acc += float(lb.detach()) if torch.is_tensor(lb) else float(lb)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 20 == 0:
            log(f"  step {step}/{steps} k{current_k(step)} ce {ce_acc/accum:.4f} kd {kd_acc/accum:.4f} "
                f"lb {lb_acc/accum:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                f"tok/s {tokens_per_step*step/(time.time()-started):.0f}")
        if resurrect_every and step % int(resurrect_every) == 0 and usage_n > 0:
            uni = float(current_k(step)) / float(E_total)
            revived = 0
            with torch.no_grad():
                for li in range(len(experts)):
                    usage = usage_sum[li] / float(usage_n)
                    for e in range(E_total):
                        if usage[e] < float(resurrect_frac) * uni:
                            routers[li][e].copy_(
                                torch.randn_like(routers[li][e]) * float(resurrect_std))
                            revived += 1
            log(f"  resurrect step {step}: re-initialised {revived} dead expert router row(s)")
            usage_sum = [np.zeros(E_total) for _ in experts]
            usage_n = 0
        if step % eval_every == 0 or step == steps:
            vals = evaluate_all()
            rp = ref_ppl()
            log(f"  eval step {step}: val_ce {vals} ref_ppl={rp}")
            history.append({"event": "eval", "step": step, "val_ce": vals,
                            "ref_ppl": rp})
            if step % save_every == 0 or step == steps:
                save_sparse_checkpoint(
                    os.path.join(out_dir, f"experts_step{step}.npz"),
                    experts, routers,
                    {"step": step, "k": int(k), "val_ce": vals, "ref_ppl": rp},
                    extras=extras)

    save_sparse_checkpoint(os.path.join(out_dir, "experts_final.npz"),
                           experts, routers, {"step": steps, "k": int(k)},
                           extras=extras)
    return {"seconds": time.time() - started, "steps": steps, "history": history,
            "out_dir": out_dir}


# --------------------------------------------------------------------------- #
# materialise a sparse checkpoint into a normal HF Mixtral dir
# --------------------------------------------------------------------------- #

def write_sparse_dir(base_dir: str, npz_path: str, out_dir: str, *, k: int,
                     force: bool = False):
    """Copy ``base_dir`` and write the trained experts/routers, config top_k=k.

    An existing ``out_dir`` is refused unless ``force`` is set, so a typo in
    ``--out`` cannot silently delete an unrelated directory.
    """
    from . import st_io

    if os.path.exists(out_dir):
        if not force:
            raise FileExistsError(
                f"{out_dir} already exists; pass force=True (CLI: --force) to overwrite")
        shutil.rmtree(out_dir)

    z = np.load(npz_path)
    meta = json.loads(str(z["meta"])) if "meta" in z else {}

    shutil.copytree(base_dir, out_dir)

    n_layers = 1 + max(int(re.match(r"L(\d+)E", k2).group(1))
                       for k2 in z.files if re.fullmatch(r"L\d+E\d+[GUD]", k2))
    extra = {kk[1:]: z[kk] for kk in z.files if kk.startswith("T")}
    applied = 0
    for sf in sorted(f for f in os.listdir(out_dir) if f.endswith(".safetensors")):
        path = os.path.join(out_dir, sf)
        sh = st_io.Shard(path)
        out = {}
        changed = False
        for name in sh.meta:
            if name in extra:
                out[name] = (np.asarray(extra[name]), sh.dtype(name))
                applied += 1
                changed = True
                continue
            m = re.search(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)_proj\.weight$", name)
            if m:
                li, ei, kind = int(m.group(1)), int(m.group(2)), m.group(3)
                key = {"gate": "G", "up": "U", "down": "D"}[kind]
                arr = z[f"L{li}E{ei}{key}"]
                out[name] = (np.asarray(arr), sh.dtype(name))
                applied += 1
                changed = True
                continue
            m = re.search(r"model\.layers\.(\d+)\.mlp\.gate\.weight$", name)
            if m:
                li = int(m.group(1))
                out[name] = (np.asarray(z[f"R{li}"]), sh.dtype(name))
                applied += 1
                changed = True
                continue
            out[name] = (np.asarray(sh.get(name)), sh.dtype(name))
        if changed:
            tmp = path + ".new"
            st_io.write_file(tmp, out, metadata=sh.metadata)
            os.replace(tmp, path)

    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg["num_experts_per_tok"] = int(k)
    meta_cfg = cfg.get("dense2moe")
    if isinstance(meta_cfg, dict):
        meta_cfg["router_mode"] = "trained"
        meta_cfg["sparse_k"] = int(k)
        exact = meta_cfg.get("exact_reconstruction")
        if isinstance(exact, dict):
            exact["holds"] = False
            exact["condition"] = ("sparse k<E: the routed subset approximates the "
                                  "dense FFN up to the measured distillation error")
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return {"applied": applied, "n_layers": n_layers, "k": int(k),
            "checkpoint": npz_path, "out_dir": out_dir,
            "checkpoint_meta": meta}




















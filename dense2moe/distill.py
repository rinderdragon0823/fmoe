"""End-to-end distillation for folded k<K MoE checkpoints (batched).

``train_e2e.distill_e2e`` walks one layer at a time with a single window per
step.  This module is the measure-then-train variant used for the k<8 study:

  * true mini-batches of ``ctx``-token windows (and optional grad accumulation)
  * bf16 autocast on CUDA, fp32 elsewhere
  * multi-corpus sampling (e.g. local docs + wikitext) with weights
  * warmup + cosine LR, gradient clipping
  * per-corpus held-out CE + a reference PPL in the llama-perplexity layout
  * resumable ``experts_stepN.npz`` checkpoints (one npz = all trained experts)

The student is a converted/folded Mixtral dir; attention stays frozen and every
expert of every layer is trainable.  At k == K the sum of the experts must match
the dense teacher, which is what the sum-k forward below expresses.

Typical:
    from dense2moe import distill
    res = distill.distill(
        teacher_dir=..., student_dir=..., out_dir=...,
        corpora=[(tokens_local_npy, 0.5), (tokens_wiki_npy, 0.5)],
        steps=12000, ctx=256, batch=4, lr=5e-4,
        eval_corpus="ppl_corpus2.txt", device="cuda")
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from . import forward

try:  # torch is optional in this repo
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - the numpy path stays usable
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _require_torch():
    if torch is None:  # pragma: no cover
        raise ImportError(f"dense2moe.distill needs torch ({_TORCH_IMPORT_ERROR})")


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
        except TypeError:  # older torch: expand GQA heads manually
            rep = model.n_heads // model.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).reshape(B, n, model.hidden_size)
    return out @ attn.o_proj.T


def _mlp_sum(h, experts):
    acc = None
    for g, u, d in experts:
        y = (F.silu(h @ g.T) * (h @ u.T)) @ d.T
        acc = y if acc is None else acc + y
    return acc


def forward_logits(model, ids, experts=None):
    """Differentiable sum-k MoE forward. ``experts=None`` uses the model's own."""
    _require_torch()
    B, n = ids.shape
    x = model.embed[ids]
    cos, sin = forward._rope_cos_sin(model, 0, n, x.device)
    for li, layer in enumerate(model.layers):
        a = _attend(model, layer.attn, _rmsnorm(x, layer.input_norm, model.eps), cos, sin)
        x = x + a
        h = _rmsnorm(x, layer.post_norm, model.eps)
        exps = layer.mlp.experts if experts is None else experts[li]
        x = x + _mlp_sum(h, exps)
    x = _rmsnorm(x, model.norm, model.eps)
    return x @ model.lm_head.T


def trainable_experts(student):
    """Clone the student experts as nn.Parameters; returns (experts, params)."""
    _require_torch()
    experts, params = [], []
    for li in range(student.n_layers):
        layer_experts = []
        for (g, u, d) in student.layers[li].mlp.experts:
            g = torch.nn.Parameter(g.detach().clone().float())
            u = torch.nn.Parameter(u.detach().clone().float())
            d = torch.nn.Parameter(d.detach().clone().float())
            params.extend([g, u, d])
            layer_experts.append((g, u, d))
        experts.append(layer_experts)
    return experts, params


def save_checkpoint(path, experts, meta=None):
    _require_torch()
    arrays = {}
    with torch.no_grad():
        for li, layer in enumerate(experts):
            for ei, (g, u, d) in enumerate(layer):
                arrays[f"L{li}E{ei}G"] = g.detach().cpu().float().numpy()
                arrays[f"L{li}E{ei}U"] = u.detach().cpu().float().numpy()
                arrays[f"L{li}E{ei}D"] = d.detach().cpu().float().numpy()
    np.savez_compressed(path, meta=np.array(json.dumps(meta or {})), **arrays)


def load_checkpoint(path, experts):
    _require_torch()
    z = np.load(path)
    with torch.no_grad():
        for li, layer in enumerate(experts):
            for ei, (g, u, d) in enumerate(layer):
                g.copy_(torch.from_numpy(np.asarray(z[f"L{li}E{ei}G"])))
                u.copy_(torch.from_numpy(np.asarray(z[f"L{li}E{ei}U"])))
                d.copy_(torch.from_numpy(np.asarray(z[f"L{li}E{ei}D"])))
    return json.loads(str(z["meta"]))


def parse_token_spec(spec: str | list) -> list[tuple[str, float]]:
    """Accept ``"a.npy|0.5,b.npy|0.5"`` or ``[(path, weight), ...]``."""
    if isinstance(spec, (list, tuple)):
        raw = [(str(p), float(w)) for p, w in spec]
    else:
        raw = []
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "|" in part:
                p, w = part.rsplit("|", 1)
                raw.append((p.strip(), float(w)))
            else:
                raw.append((part, 1.0))
    total = sum(w for _, w in raw)
    if total <= 0:
        raise ValueError("corpus weights must sum to a positive number")
    return [(p, w / total) for p, w in raw]


def _load_corpus(spec, val_windows: int, ctx: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    corpus = []
    for path, weight in parse_token_spec(spec):
        arr = np.load(path)
        if arr.dtype not in (np.uint16, np.int32, np.int64):
            arr = arr.astype(np.int32)
        n = len(arr)
        n_val = max(4096, min(200000, n // 50))
        train, val = arr[: n - n_val], arr[n - n_val:]
        mx = len(val) - ctx - 2
        wins = [int(rng.integers(0, mx)) for _ in range(val_windows)] if mx > 0 else []
        corpus.append({"path": path, "weight": weight, "train": train,
                       "val": val, "val_windows": wins})
    return corpus


@torch.no_grad() if torch is not None else (lambda f: f)
def evaluate_windows(student, experts, arr, windows, ctx, batch, device):
    _require_torch()
    tot, count = 0.0, 0
    amp = device == "cuda"
    for i in range(0, len(windows), batch):
        idx = windows[i:i + batch]
        ids = torch.from_numpy(
            np.stack([arr[s:s + ctx + 1] for s in idx]).astype(np.int64)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lo = forward_logits(student, ids[:, :-1], experts)
        ce = F.cross_entropy(lo.float().reshape(-1, lo.shape[-1]),
                             ids[:, 1:].reshape(-1), reduction="sum")
        tot += float(ce)
        count += int(ids[:, 1:].numel())
    return tot / max(1, count)


def lr_multiplier(step: int, steps: int, warmup: int, min_ratio: float = 0.1) -> float:
    """Warmup + cosine multiplier (LambdaLR wants a multiplier, not a rate)."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, steps - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def distill(teacher_dir: str, student_dir: str, out_dir: str, *, corpora,
            eval_corpus: str | None = None, resume: str | None = None,
            steps: int = 1000, ctx: int = 256, batch: int = 4, accum: int = 1,
            lr: float = 5e-4, min_lr_ratio: float = 0.1, warmup: int = 500,
            kd_weight: float = 0.5, temp: float = 2.0, eval_every: int = 1000,
            save_every: int = 2000, val_windows: int = 64,
            device: str = "cuda", log=print) -> dict:
    """Distil the dense teacher into the folded student's experts (sum-k forward)."""
    _require_torch()
    os.makedirs(out_dir, exist_ok=True)

    teacher = forward.load_model(teacher_dir, dtype="float32", device=device)
    student = forward.load_model(student_dir, dtype="float32", device=device)
    experts, params = trainable_experts(student)
    log(f"distill: {len(params)} tensors, {sum(p.numel() for p in params)} params, "
        f"layers={student.n_layers}, experts={len(experts[0])}")
    if resume:
        meta = load_checkpoint(resume, experts)
        log(f"resumed from {resume}: {meta}")

    data = _load_corpus(corpora, val_windows, ctx)
    for c in data:
        log(f"corpus {os.path.basename(c['path'])} weight={c['weight']:.3f} "
            f"train={len(c['train'])} val={len(c['val'])}")
    weights = np.array([c["weight"] for c in data], dtype=np.float64)
    weights = weights / weights.sum()
    rng = np.random.default_rng(1234)

    ref_tokens = None
    if eval_corpus and os.path.exists(eval_corpus):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(teacher_dir, "tokenizer.json"))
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
                lo = forward_logits(student, win[None, :-1], experts)[0].float()
                total += float(F.cross_entropy(lo, win[1:], reduction="sum"))
                count += int(win.numel()) - 1
        return math.exp(total / max(1, count))

    def evaluate_all():
        return {os.path.basename(c["path"]): evaluate_windows(
            student, experts, c["val"], c["val_windows"], ctx, batch, device)
            for c in data}

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_multiplier(s, steps, warmup, min_lr_ratio))

    history = []
    started = time.time()
    max_starts = [len(c["train"]) - ctx - 2 for c in data]
    init_ce = evaluate_all()
    log(f"init val CE {init_ce} ref_ppl={ref_ppl()}")
    history.append({"event": "init", "val_ce": init_ce, "ref_ppl": ref_ppl()})

    tokens_per_step = ctx * batch
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ce_acc = kd_acc = 0.0
        for _ in range(accum):
            picks = rng.choice(len(data), size=batch, p=weights)
            rows = []
            for ci in picks:
                s = int(rng.integers(0, max_starts[ci]))
                rows.append(data[ci]["train"][s:s + ctx + 1])
            ids = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            x_in, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                 enabled=(device == "cuda")):
                t_logits = forward_logits(teacher, x_in).float()
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                s_logits = forward_logits(student, x_in, experts)
            s_logits = s_logits.float()
            ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y.reshape(-1))
            log_s = F.log_softmax(s_logits / temp, dim=-1)
            log_t = F.log_softmax(t_logits / temp, dim=-1)
            kd = (log_t.exp() * (log_t - log_s)).sum(dim=-1).mean() * (temp * temp)
            loss = (ce + kd_weight * kd) / accum
            loss.backward()
            ce_acc += float(ce.detach())
            kd_acc += float(kd.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 20 == 0:
            log(f"  step {step}/{steps} ce {ce_acc/accum:.4f} kd {kd_acc/accum:.4f} "
                f"lr {opt.param_groups[0]['lr']:.2e} "
                f"tok/s {tokens_per_step*step/(time.time()-started):.0f}")
        if step % eval_every == 0 or step == steps:
            vals = evaluate_all()
            rp = ref_ppl()
            log(f"  eval step {step}: val_ce {vals} ref_ppl={rp}")
            history.append({"event": "eval", "step": step, "val_ce": vals,
                            "ref_ppl": rp})
            if step % save_every == 0 or step == steps:
                save_checkpoint(os.path.join(out_dir, f"experts_step{step}.npz"),
                                experts, {"step": step, "val_ce": vals, "ref_ppl": rp})

    save_checkpoint(os.path.join(out_dir, "experts_final.npz"), experts,
                    {"step": steps})
    res = {"seconds": time.time() - started, "steps": steps, "history": history,
           "out_dir": out_dir}
    with open(os.path.join(out_dir, "distill_result.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in res.items() if k != "history"}, f, indent=2)
    return res


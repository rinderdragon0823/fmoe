"""End-to-end distillation for k<E compression.

Layer-local folding cannot recover a pruned Mixtral shard split: measured drift
between teacher and student hidden states was already 43% after layer 1 and 68%
by layer 20, so every later layer is fitted on inputs that no longer match.
The remaining option is to train through the whole stack.

This module keeps the attention stack frozen and trains only the K folded expert
MLPs of every layer, with

    L = CE(student logits, next token) + kd * KL(teacher || student)

so the student learns the task *and* the teacher's distribution.  It deliberately
does not reuse ``forward._run`` (which records detached numpy states under
``torch.no_grad``); the loop here is a plain differentiable forward.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from . import forward as forward_mod
from . import tokenizer_lite


def _torch():
    import torch
    return torch


def _rmsnorm(x, w, eps):
    t = _torch()
    return x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _attend(model, attn, x, cos, sin):
    t = _torch()
    n = x.shape[1]
    q = (x @ attn.q_proj.T).view(1, n, model.n_heads, model.head_dim).transpose(1, 2)
    k = (x @ attn.k_proj.T).view(1, n, model.n_kv_heads, model.head_dim).transpose(1, 2)
    v = (x @ attn.v_proj.T).view(1, n, model.n_kv_heads, model.head_dim).transpose(1, 2)
    q = forward_mod._apply_rope(q, cos, sin)
    k = forward_mod._apply_rope(k, cos, sin)
    if model.n_kv_heads != model.n_heads:
        rep = model.n_heads // model.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    out = t.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).reshape(1, n, model.hidden_size)
    return out @ attn.o_proj.T


def _mlp_out(model, layer, h, experts):
    """SwiGLU MoE with k == K (all folded experts, uniform router)."""
    t = _torch()
    acc = None
    for gate, up, down in experts:
        g = h @ gate.T
        u = h @ up.T
        y = (t.nn.functional.silu(g) * u) @ down.T
        acc = y if acc is None else acc + y
    return acc


def _forward_logits(model, ids, experts_per_layer):
    t = _torch()
    device = ids.device
    dtype = model.embed.dtype
    x = model.embed[ids]                       # [N, H] or [1, N, H]
    if x.dim() == 2:
        x = x.unsqueeze(0)                     # [1, N, H]
    n = x.shape[1]
    cos, sin = forward_mod._rope_cos_sin(model, 0, n, device)
    for li, layer in enumerate(model.layers):
        a = _attend(model, layer.attn, _rmsnorm(x, layer.input_norm, model.eps), cos, sin)
        x = x + a
        h = _rmsnorm(x, layer.post_norm, model.eps)
        x = x + _mlp_out(model, layer, h, experts_per_layer[li])
    x = _rmsnorm(x, model.norm, model.eps)
    return x @ model.lm_head.T


def _windows(ids, ctx, count):
    step = max(1, ctx)
    starts = list(range(0, max(0, len(ids) - ctx - 1), step))[:count]
    return [(s, s + ctx + 1) for s in starts]


def distill_e2e(src_dir: str, folded_dir: str, *, steps: int = 200,
                ctx: int = 128, batch: int = 1, lr: float = 3e-4,
                kd_weight: float = 0.5, device: str = "cpu",
                text: str | None = None, corpus: str | None = None,
                log=print) -> dict:
    """Train the folded experts of every layer through the full stack."""
    t = _torch()
    teacher = forward_mod.load_model(src_dir, dtype="float32", device=device)
    student = forward_mod.load_model(folded_dir, dtype="float32", device=device)
    if student.n_layers != teacher.n_layers:
        raise ValueError("teacher and student disagree on the layer count")

    tok = tokenizer_lite.load_tokenizer(src_dir)
    if corpus:
        with open(corpus, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    else:
        raw = text or "The quick brown fox jumps over the lazy dog. " * 64
    ids_all = [int(i) for i in tok.encode(raw)]
    if len(ids_all) < ctx + 2:
        raise ValueError("corpus is too short for one window")

    # trainable copies of the folded experts
    experts = []
    params = []
    for li in range(student.n_layers):
        layer_experts = []
        for (g, u, d) in student.layers[li].mlp.experts:
            g = t.nn.Parameter(g.clone().to(device).float())
            u = t.nn.Parameter(u.clone().to(device).float())
            d = t.nn.Parameter(d.clone().to(device).float())
            params.extend([g, u, d])
            layer_experts.append((g, u, d))
        experts.append(layer_experts)

    # teacher tensors stay in the student's dtype on the same device
    for li in range(teacher.n_layers):
        teacher.layers[li].mlp.experts = [
            tuple(x.to(device) for x in tup) for tup in teacher.layers[li].mlp.experts]

    opt = t.optim.AdamW(params, lr=float(lr), weight_decay=0.0)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05)
    wins = _windows(ids_all, ctx, max(1, len(ids_all) // max(1, ctx)))
    n_val = max(1, len(wins) // 5)
    val_wins = wins[:n_val]
    train_wins = wins[n_val:] or wins
    cycles = max(1, math.ceil(int(steps) / max(1, len(train_wins))))
    order = (train_wins * cycles)[:int(steps)]

    def evaluate(windows) -> float:
        tot, count = 0.0, 0
        with t.no_grad():
            for a, b in windows:
                ids_b = t.tensor(ids_all[a:b], dtype=t.long, device=device)[None, :]
                xb, yb = ids_b[:, :-1], ids_b[:, 1:]
                lo = _forward_logits(student, xb, experts)
                tot += float(t.nn.functional.cross_entropy(
                    lo.reshape(-1, lo.shape[-1]), yb.reshape(-1), reduction="sum"))
                count += yb.numel()
        return tot / max(1, count)

    before = evaluate(val_wins)
    log(f"e2e: {len(params)} tensors, {len(train_wins)} train / {len(val_wins)} val "
        f"windows of {ctx} tokens, device={device}, val CE before {before:.4f}")

    started = time.time()
    history = []
    for step, (a, b) in enumerate(order, 1):
        ids = t.tensor(ids_all[a:b], dtype=t.long, device=device)[None, :]
        x_in, y_tgt = ids[:, :-1], ids[:, 1:]
        with t.no_grad():
            t_logits = _forward_logits(
                teacher, x_in,
                [teacher.layers[i].mlp.experts for i in range(teacher.n_layers)])
        s_logits = _forward_logits(student, x_in, experts)
        ce = t.nn.functional.cross_entropy(
            s_logits.reshape(-1, s_logits.shape[-1]), y_tgt.reshape(-1))
        # temperature-scaled KD: mean over tokens of KL(teacher || student).
        # A plain kl_div(..., reduction="batchmean") sums over the vocabulary and
        # dwarfs the CE term.
        temp = 2.0
        log_s = t.nn.functional.log_softmax(s_logits / temp, dim=-1)
        log_t = t.nn.functional.log_softmax(t_logits / temp, dim=-1)
        kd = (log_t.exp() * (log_t - log_s)).sum(dim=-1).mean() * (temp * temp)
        loss = ce + float(kd_weight) * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % max(1, int(steps) // 10) == 0:
            log(f"  step {step}/{int(steps)} ce {float(ce):.4f} "
                f"kd {float(kd):.4f} loss {float(loss):.4f}")
            history.append({"step": step, "ce": float(ce), "kd": float(kd),
                            "loss": float(loss)})

    after = evaluate(val_wins)
    log(f"e2e: val CE {before:.4f} -> {after:.4f}")
    with t.no_grad():
        out = [[tuple(x.detach().cpu().float().numpy() for x in tup) for tup in layer]
               for layer in experts]
    return {"history": history, "experts": out, "seconds": time.time() - started,
            "steps": steps, "ctx": ctx, "val_ce_before": before,
            "val_ce_after": after}

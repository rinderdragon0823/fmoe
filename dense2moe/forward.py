"""A torch forward pass over a *converted* Llama/Mixtral checkpoint.

Everything else in dense2moe is layer-local: `fmoe fold` merges experts and
`dense2moe.train --teacher-dir` distils one layer's MLP against the dense
teacher.  Both assume the layer's inputs are already known, so the inputs come
from activations cached once from the *original* model.  That is fine for one
layer and wrong for sequential distillation: after layer N has been replaced,
layer N+1's true inputs are the outputs of the *modified* model, not of the
original one.  Errors compound otherwise (measured on SmolLM2-135M: k=2 PPL
4.1e5, k=4 PPL 1.15e4, dense 39.7).

This module supplies the missing piece - running the decoder - so a caller can
do

    h0, _ = hidden_states(model, ids, upto_layer=0)
    train_layer_0(h0)                      # fold + distil layer 0
    h1, _ = hidden_states(model, ids, upto_layer=1, mlp_override=layer0_moe)
    train_layer_1(h1)                      # inputs now come from layer 0's replacement
    ...

What is implemented
-------------------
* Llama / Mistral family (`config.model_type` in {"llama", "mixtral"}): RMSNorm,
  RoPE (`rope_theta` from config, `rope_scaling` must be null), GQA attention
  (`num_key_value_heads`), SwiGLU MLPs and, for Mixtral, MoE MLPs stored as
  ``model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight`` plus
  ``model.layers.N.mlp.gate.weight``.
* Mixtral routing as HF/llama.cpp do it: softmax over the router logits, keep the
  top-k, renormalise those k weights.  Which total they are renormalised to is a
  dial, because the two runtimes disagree:

    ``route_norm="sum-k"``   (default) weights sum to k - dense2moe's
                             ``--route-norm sum-k`` and the reason its
                             exact-reconstruction proof holds: at k = E with a
                             flat router every expert gets weight 1.0 and the
                             MoE *is* the dense FFN.  This is what `fmoe fold`
                             and `dense2moe.train` assume of their inputs.
    ``route_norm="softmax"`` weights sum to 1 - the HF Mixtral / llama.cpp
                             convention.  It only reproduces the dense model if
                             the expert ``down_proj`` was pre-scaled by E, which
                             `gguf_export` does on the fly (``expert_scale``)
                             and a converted *safetensors* dir does not do: on
                             smol-dense2 the sum of all 8 experts equals the
                             dense output to 1e-7, so sum-1 routing alone would
                             shrink every layer by 8x.

  `load_model(..., expert_scale=E)` scales each expert `down_proj` at load time
  (the same trick the GGUF exporter uses), so ``route_norm="softmax"`` plus
  ``expert_scale=E`` also matches the dense model.

What is *not* implemented
-------------------------
* `rope_scaling` (llama3 / linear / dynamic NTK), `attention_bias`,
  `partial_rotary_factor`, QK-norm, sliding-window masks, dropout, tokenizer
  special-token logic.  Conversion only needs the plain case, so `load_model`
  refuses loudly instead of silently producing wrong numbers.
* A KV cache across calls: each call recomputes what it needs.  Within a call
  attention is streamed in `batch_tokens` chunks with a per-layer cache, so peak
  memory is O(chunk * depth) instead of O(sequence^2).

`hidden_states` and `logits` return float32 numpy, which is what the rest of
dense2moe consumes; torch tensors stay internal.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from . import surgery

try:  # torch is an optional extra in this repo; keep the failure playful
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - the no-torch path is trivial
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


SUPPORTED_TYPES = ("llama", "mixtral")
_TORCH_DTYPES = {
    "float32": "float32", "fp32": "float32",
    "float16": "float16", "fp16": "float16",
    "bfloat16": "bfloat16", "bf16": "bfloat16",
}


# --------------------------------------------------------------------------- #
# model container
# --------------------------------------------------------------------------- #

@dataclass
class Attention:
    q_proj: "torch.Tensor"      # [n_heads * head_dim, H]
    k_proj: "torch.Tensor"      # [n_kv * head_dim, H]
    v_proj: "torch.Tensor"
    o_proj: "torch.Tensor"      # [H, n_heads * head_dim]


@dataclass
class MLP:
    """A dense SwiGLU MLP or a Mixtral MoE block (expert weights kept separate)."""
    is_moe: bool
    gate_proj: "torch.Tensor | None" = None    # dense only
    up_proj: "torch.Tensor | None" = None
    down_proj: "torch.Tensor | None" = None
    gate_bias: "torch.Tensor | None" = None
    up_bias: "torch.Tensor | None" = None
    down_bias: "torch.Tensor | None" = None
    router: "torch.Tensor | None" = None       # [E, H], MoE only
    experts: list = field(default_factory=list)   # [(gate, up, down)]
    flat_router: bool = False                  # every router row identical


@dataclass
class Layer:
    input_norm: "torch.Tensor"     # [H]
    post_norm: "torch.Tensor"      # [H]
    attn: Attention
    mlp: MLP


@dataclass
class Model:
    src_dir: str
    config: dict
    dtype: str
    device: str
    route_norm: str
    expert_scale: float
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    eps: float
    rope_theta: float
    act: str
    E: int
    k: int
    embed: "torch.Tensor"          # [V, H]
    norm: "torch.Tensor"           # [H]
    lm_head: "torch.Tensor"        # [V, H]
    layers: list
    tied_embeddings: bool = True

    @property
    def vocab_size(self) -> int:
        return int(self.embed.shape[0])

    @property
    def dtype_torch(self):
        return self.embed.dtype


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def _read_config(src: str) -> dict:
    path = os.path.join(src, "config.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{src}: no config.json (is this a HF/converted dir?)")
    with open(path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config.json is not an object")
    return cfg


def _tensor(shard, name, dtype, device):
    arr = np.ascontiguousarray(np.asarray(shard.get(name)), dtype=np.float32)
    return torch.from_numpy(arr).to(dtype=dtype, device=device)


def load_model(src_dir, *, dtype="float32", device="cpu", route_norm="sum-k",
               expert_scale=1.0):
    """Load embeddings, final norm, lm_head and per-layer attention/MoE.

    `dtype` is the weight dtype (float32 / float16 / bfloat16); activations
    follow it, while RoPE and softmax always run in float32.

    `route_norm` is "sum-k" (dense2moe default; weights sum to k, exact at
    k == E with a flat router) or "softmax" (HF Mixtral / llama.cpp; sum to 1).
    `expert_scale` multiplies every expert `down_proj` at load, mirroring
    `gguf_export --expert-scale`; use `expert_scale=E` with route_norm="softmax"
    to get the dense model back out of a converted, unscaled checkpoint.
    """
    if torch is None:  # pragma: no cover
        raise ImportError(f"dense2moe.forward needs torch: {_TORCH_IMPORT_ERROR}")
    src = os.path.abspath(str(src_dir))
    cfg = _read_config(src)

    model_type = str(cfg.get("model_type") or "").lower()
    if model_type not in SUPPORTED_TYPES:
        raise ValueError(
            f"{src}: model_type {model_type!r} is not supported by forward.py "
            f"(supported: {', '.join(SUPPORTED_TYPES)})"
        )
    if cfg.get("rope_scaling"):
        raise ValueError(f"{src}: rope_scaling={cfg['rope_scaling']!r} is not supported")
    if cfg.get("attention_bias"):
        raise ValueError(f"{src}: attention_bias=true is not supported")
    act = str(cfg.get("hidden_act") or "silu").lower()
    if act != "silu":
        raise ValueError(f"{src}: hidden_act={act!r} is not supported (silu only)")

    if dtype not in _TORCH_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_TORCH_DTYPES)}, got {dtype!r}")
    tdtype = getattr(torch, _TORCH_DTYPES[dtype])
    if route_norm not in ("sum-k", "softmax"):
        raise ValueError(f"route_norm must be 'sum-k' or 'softmax', got {route_norm!r}")
    expert_scale = float(expert_scale)
    if expert_scale <= 0:
        raise ValueError(f"expert_scale must be positive, got {expert_scale}")

    files, ordered, shards = surgery.discover(src)
    # converted dirs may wrap the tower in `model.language_model.`; accept both
    where = {}
    for f in files:
        for name in ordered[f]:
            where[name.replace("model.language_model.", "model.")] = (shards[f], name)

    def get(name: str, what: str):
        try:
            shard, orig = where[name]
        except KeyError:
            raise KeyError(f"{src}: no tensor for {what} (looked for {name!r})") from None
        return _tensor(shard, orig, tdtype, device)

    def opt(name: str):
        hit = where.get(name)
        return None if hit is None else _tensor(hit[0], hit[1], tdtype, device)

    H = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(cfg.get("head_dim") or (H // n_heads))
    eps = float(cfg.get("rms_norm_eps") or 1e-5)
    theta = float(cfg.get("rope_theta") or 10000.0)
    E = int(cfg.get("num_local_experts") or cfg.get("num_experts") or 0)
    k = int(cfg.get("num_experts_per_tok") or E)

    embed = get("model.embed_tokens.weight", "embeddings")
    norm = get("model.norm.weight", "final norm")
    if "lm_head.weight" in where:
        lm_head, tied = get("lm_head.weight", "lm_head"), False
    else:
        lm_head, tied = embed, True

    layers = []
    for i in range(n_layers):
        b = f"model.layers.{i}."
        for kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if b + f"self_attn.{kind}.bias" in where:
                raise ValueError(f"layer {i}: attention bias on {kind} is not supported")
        attn = Attention(
            q_proj=get(b + "self_attn.q_proj.weight", "q_proj"),
            k_proj=get(b + "self_attn.k_proj.weight", "k_proj"),
            v_proj=get(b + "self_attn.v_proj.weight", "v_proj"),
            o_proj=get(b + "self_attn.o_proj.weight", "o_proj"),
        )

        has_router = b + "mlp.gate.weight" in where
        has_dense = b + "mlp.up_proj.weight" in where
        if has_router and has_dense:
            raise ValueError(f"layer {i}: both a router and a dense up_proj are present")
        if has_router:
            if E <= 0:
                raise ValueError(f"layer {i}: MoE layer but config has no num_local_experts")
            experts = []
            for e in range(E):
                eb = b + f"mlp.experts.{e}."
                down = get(eb + "down_proj.weight", f"expert {e} down_proj")
                if expert_scale != 1.0:
                    down = down * expert_scale
                experts.append((
                    get(eb + "gate_proj.weight", f"expert {e} gate_proj"),
                    get(eb + "up_proj.weight", f"expert {e} up_proj"),
                    down,
                ))
            router = get(b + "mlp.gate.weight", "router")
            mlp = MLP(
                is_moe=True, router=router, experts=experts,
                flat_router=bool(torch.equal(router, router[:1].expand_as(router))),
            )
        elif has_dense:
            mlp = MLP(
                is_moe=False,
                gate_proj=get(b + "mlp.gate_proj.weight", "gate_proj"),
                up_proj=get(b + "mlp.up_proj.weight", "up_proj"),
                down_proj=get(b + "mlp.down_proj.weight", "down_proj"),
                gate_bias=opt(b + "mlp.gate_proj.bias"),
                up_bias=opt(b + "mlp.up_proj.bias"),
                down_bias=opt(b + "mlp.down_proj.bias"),
            )
        else:
            raise KeyError(f"layer {i}: no MLP tensors (neither experts nor up_proj)")

        layers.append(Layer(
            input_norm=get(b + "input_layernorm.weight", "input_layernorm"),
            post_norm=get(b + "post_attention_layernorm.weight", "post_attention_layernorm"),
            attn=attn, mlp=mlp,
        ))

    return Model(
        src_dir=src, config=cfg, dtype=dtype, device=device,
        route_norm=route_norm, expert_scale=expert_scale,
        hidden_size=H, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv,
        head_dim=head_dim, eps=eps, rope_theta=theta, act=act, E=E, k=k,
        embed=embed, norm=norm, lm_head=lm_head, layers=layers,
        tied_embeddings=tied,
    )


# --------------------------------------------------------------------------- #
# building blocks (2-D h for the MLP, [B, s, H] x for attention)
# --------------------------------------------------------------------------- #

def _rmsnorm(x, weight, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def _rope_cos_sin(model: Model, pos0: int, n: int, device):
    """[n, head_dim/2] cos/sin for absolute positions pos0 .. pos0+n-1."""
    D = model.head_dim
    inv = 1.0 / (model.rope_theta ** (
        torch.arange(0, D, 2, dtype=torch.float32, device=device) / D))
    pos = torch.arange(pos0, pos0 + n, dtype=torch.float32, device=device)
    freqs = pos[:, None] * inv[None, :]
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    """rotate-half RoPE (rope_interleaved=false); x [B, heads, s, D]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[None, None], sin[None, None]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _sdpa(q, k, v, mask, causal, gqa):
    kwargs = {}
    if gqa:
        kwargs["enable_gqa"] = True
    try:
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, **kwargs)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **kwargs)
    except TypeError:  # torch < 2.5: no enable_gqa; expand the KV heads ourselves
        if gqa:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _attention(model: Model, attn: Attention, x, cache, pos0):
    """x [B, s, H] -> (attn output [B, s, H], new (k, v) cache)."""
    B, s, _ = x.shape
    nh, nkv, D = model.n_heads, model.n_kv_heads, model.head_dim
    q = (x @ attn.q_proj.t()).view(B, s, nh, D).transpose(1, 2)
    k = (x @ attn.k_proj.t()).view(B, s, nkv, D).transpose(1, 2)
    v = (x @ attn.v_proj.t()).view(B, s, nkv, D).transpose(1, 2)

    cos, sin = _rope_cos_sin(model, pos0, s, x.device)
    q = _apply_rope(q.float(), cos, sin)
    k = _apply_rope(k.float(), cos, sin)
    v = v.float()

    if cache is not None and cache[0] is not None:
        k = torch.cat([cache[0], k], dim=2)
        v = torch.cat([cache[1], v], dim=2)
    total = k.shape[2]

    if total == s:  # fresh context: no mask tensor needed
        out = _sdpa(q, k, v, None, True, nh != nkv)
    else:
        qi = torch.arange(pos0, pos0 + s, device=x.device)[:, None]
        kj = torch.arange(total, device=x.device)[None, :]
        mask = torch.where(kj <= qi, 0.0, float("-inf")).to(q.dtype)
        out = _sdpa(q, k, v, mask, False, nh != nkv)

    out = out.transpose(1, 2).reshape(B, s, nh * D).to(x.dtype)
    return out @ attn.o_proj.t(), (k, v)


def _expert_mlp(h, gate, up, down):
    return (F.silu(h @ gate.t()) * (h @ up.t())) @ down.t()


def _mlp_forward(model: Model, mlp: MLP, h):
    """2-D [n, H] -> [n, H].  Dense SwiGLU or Mixtral MoE with top-k renorm."""
    if not mlp.is_moe:
        g = h @ mlp.gate_proj.t()
        u = h @ mlp.up_proj.t()
        if mlp.gate_bias is not None:
            g = g + mlp.gate_bias
        if mlp.up_bias is not None:
            u = u + mlp.up_bias
        y = (F.silu(g) * u) @ mlp.down_proj.t()
        if mlp.down_bias is not None:
            y = y + mlp.down_bias
        return y

    router_logits = h.float() @ mlp.router.float().t()
    probs = torch.softmax(router_logits, dim=-1).to(h.dtype)

    total = float(model.k) if model.route_norm == "sum-k" else 1.0
    if model.k >= model.E and mlp.flat_router:
        # uniform router: every expert carries the same weight, total / E
        acc = None
        for gate, up, down in mlp.experts:
            y = _expert_mlp(h, gate, up, down)
            acc = y if acc is None else acc + y
        return acc * (total / model.E)

    vals, idx = torch.topk(probs, model.k, dim=-1)
    vals = vals / vals.sum(dim=-1, keepdim=True) * total
    out = torch.zeros_like(h)
    for e, (gate, up, down) in enumerate(mlp.experts):
        rows, slot = torch.nonzero(idx == e, as_tuple=True)
        if rows.numel() == 0:
            continue
        y = _expert_mlp(h[rows], gate, up, down)
        out.index_add_(0, rows, y * vals[rows, slot].unsqueeze(-1))
    return out


# --------------------------------------------------------------------------- #
# the streaming decoder
# --------------------------------------------------------------------------- #

def _as_ids(model: Model, token_ids):
    if torch.is_tensor(token_ids):
        t = token_ids.detach().to(dtype=torch.long).cpu()
    else:
        t = torch.as_tensor(np.asarray(token_ids, dtype=np.int64))
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2:
        raise ValueError(f"token_ids must be 1-D or 2-D, got shape {tuple(t.shape)}")
    if t.numel() == 0:
        raise ValueError("token_ids is empty")
    if int(t.min()) < 0 or int(t.max()) >= model.vocab_size:
        raise ValueError(
            f"token id out of range for vocab {model.vocab_size}: "
            f"[{int(t.min())}, {int(t.max())}]")
    return t


def _run(model: Model, ids, *, upto_layer, mlp_override, batch_tokens,
         want_states, want_hidden):
    """Stream the decoder.  Returns dict with h_input / states / hidden."""
    B, S = ids.shape
    stop = model.n_layers if upto_layer is None else int(upto_layer)
    if not 0 <= stop <= model.n_layers:
        raise ValueError(f"upto_layer must be in [0, {model.n_layers}], got {upto_layer}")
    chunk = max(1, min(S, int(batch_tokens)))

    states = {} if want_states else None
    hidden_rows = [] if want_hidden else None
    h_input_rows = []

    def record(layer_idx, h2):
        if states is not None:
            states.setdefault(layer_idx, []).append(h2.detach().float().cpu().numpy())

    with torch.no_grad():
        for r in range(B):
            seq = ids[r].to(model.device)
            caches = [None] * (stop + 1)
            for pos0 in range(0, S, chunk):
                s = min(chunk, S - pos0)
                x = model.embed[seq[pos0:pos0 + s]].unsqueeze(0)   # [1, s, H]
                layer_tail = model.layers[stop] if (
                    upto_layer is not None and stop < model.n_layers) else None

                for li in range(stop):
                    layer = model.layers[li]
                    a, caches[li] = _attention(
                        model, layer.attn, _rmsnorm(x, layer.input_norm, model.eps),
                        caches[li], pos0)
                    x = x + a
                    h2 = _rmsnorm(x, layer.post_norm, model.eps)[0]
                    record(li, h2)
                    if mlp_override is not None:
                        y = mlp_override(li, h2)
                        y = _mlp_forward(model, layer.mlp, h2) if y is None else y
                    else:
                        y = _mlp_forward(model, layer.mlp, h2)
                    x = x + y.unsqueeze(0)

                if layer_tail is not None:
                    a, caches[stop] = _attention(
                        model, layer_tail.attn,
                        _rmsnorm(x, layer_tail.input_norm, model.eps),
                        caches[stop], pos0)
                    x = x + a
                    h2 = _rmsnorm(x, layer_tail.post_norm, model.eps)[0]
                    record(stop, h2)
                    h_input_rows.append(h2.detach().float().cpu().numpy())

                if hidden_rows is not None:
                    hidden_rows.append(x[0].detach().float().cpu().numpy())

    def cat(rows):
        return None if not rows else np.concatenate(rows, axis=0).astype(np.float32, copy=False)

    h_input = cat(h_input_rows)
    out_states = None
    if states is not None:
        out_states = [cat(states[i]) for i in range(stop + (1 if upto_layer is not None
                                                            and stop < model.n_layers else 0))]
    return {"h_input": h_input, "states": out_states, "hidden": cat(hidden_rows),
            "stop": stop, "seq_len": S, "batch": B}


def hidden_states(model, token_ids, *, upto_layer=None, mlp_override=None,
                  batch_tokens=2048):
    """Run the decoder up to (not including) `upto_layer`'s MLP.

    Returns `(h_input, states)`:

    * `h_input` - float32 numpy `[N, H]`, the input to MLP `upto_layer` (i.e. the
      post_attention_layernorm output of that layer).  `None` when `upto_layer`
      is `None` (the whole decoder ran) or equals `model.n_layers`.
    * `states` - list of per-layer MLP inputs `[N, H]`, one per executed layer;
      `states[l]` is the same array as `h_input` for the stopped layer.

    `mlp_override(layer, h)` is called for every layer with the 2-D MLP input
    (torch, `[n, H]`, model dtype/device) and may return that layer's MLP output
    (`[n, H]`) to replace it; returning `None` keeps the checkpoint's own MLP.
    `batch_tokens` is the maximum number of positions per forward chunk; the
    attention cache keeps chunk boundaries exact.

    Rows are returned in input order; a 2-D `token_ids [B, S]` is processed one
    sequence at a time and its rows concatenated (`B * S` rows).
    """
    ids = _as_ids(model, token_ids)
    res = _run(model, ids, upto_layer=upto_layer, mlp_override=mlp_override,
               batch_tokens=batch_tokens, want_states=True, want_hidden=False)
    return res["h_input"], res["states"]


def _final_normed(model: Model, ids, *, mlp_override, batch_tokens):
    """Full decoder run, final RMSNorm applied: float32 numpy [N, H]."""
    res = _run(model, ids, upto_layer=None, mlp_override=mlp_override,
               batch_tokens=batch_tokens, want_states=False, want_hidden=True)
    h = res["hidden"]
    w = model.norm
    out = np.empty_like(h, dtype=np.float32)
    step = max(1, int(batch_tokens))
    for i in range(0, h.shape[0], step):
        blk = torch.from_numpy(h[i:i + step]).to(model.device, w.dtype)
        out[i:i + step] = _rmsnorm(blk, w, model.eps).float().cpu().numpy()
    return out


def logits(model, token_ids, *, mlp_override=None, batch_tokens=2048):
    """Next-token logits `[N, vocab]` float32 for every input position."""
    ids = _as_ids(model, token_ids)
    h = _final_normed(model, ids, mlp_override=mlp_override, batch_tokens=batch_tokens)
    Wt = model.lm_head.t()
    out = np.empty((h.shape[0], model.vocab_size), dtype=np.float32)
    step = max(1, int(batch_tokens))
    with torch.no_grad():
        for i in range(0, h.shape[0], step):
            blk = torch.from_numpy(h[i:i + step]).to(model.device, Wt.dtype)
            out[i:i + step] = (blk @ Wt).float().cpu().numpy()
    return out


# --------------------------------------------------------------------------- #
# perplexity (llama.cpp llama-perplexity layout)
# --------------------------------------------------------------------------- #

def perplexity(model, token_ids, *, ctx=256, stride=None, warmup=None,
               mlp_override=None, batch_tokens=None, add_bos=False):
    """Perplexity the way `llama-perplexity` reports it (warmup windows).

    Windows of `ctx` tokens advance by `stride` (default ``ctx // 2``) and only
    the positions after `warmup` (default `stride`) are scored, so every scored
    token has at least `warmup` tokens of left context instead of starting cold.
    `stride=ctx, warmup=0` gives independent windows (each window's first token
    unscored) - a much harsher number on this small model.

    Returns ``(ppl, n_scored, total_nll)``.
    """
    ids = _as_ids(model, token_ids).reshape(-1)
    ctx = int(ctx)
    stride = max(1, ctx // 2 if stride is None else int(stride))
    warmup = stride if warmup is None else int(warmup)
    if ctx <= warmup + 1:
        raise ValueError(f"ctx={ctx} leaves nothing to score after warmup={warmup}")
    if add_bos:
        bos = int(model.config.get("bos_token_id") or 0)
        ids = torch.cat([torch.tensor([bos], dtype=torch.long), ids])
    n = int(ids.numel())
    if n <= ctx:
        raise ValueError(f"need more than ctx={ctx} tokens, got {n}")

    chunk = int(batch_tokens) if batch_tokens else int(ctx)
    total_nll = 0.0
    scored = 0
    with torch.no_grad():
        for start in range(0, n - 1, stride):
            win = ids[start:start + ctx]
            if int(win.numel()) <= warmup + 1:
                break
            lg = logits(model, win, mlp_override=mlp_override, batch_tokens=chunk)
            rows = np.arange(warmup, int(win.numel()) - 1)
            lg = lg[rows]                                  # predictors
            targets = win[rows + 1].numpy().astype(np.int64)   # next tokens
            mx = lg.max(axis=1)
            lse = mx + np.log(np.exp(lg - mx[:, None]).sum(axis=1))
            total_nll += float(np.sum(lse - lg[np.arange(lg.shape[0]), targets]))
            scored += int(lg.shape[0])
    return math.exp(total_nll / scored), scored, total_nll


# --------------------------------------------------------------------------- #
# greedy generation (a smoke test that the checkpoint makes sense)
# --------------------------------------------------------------------------- #

def _decode_ids(tokenizer, ids, *, skip_special=True):
    """Byte-level BPE / Metaspace detokenisation (tokenizer_lite has no decode)."""
    pieces = [tokenizer.id_to_piece.get(int(i), "") for i in ids]
    if getattr(tokenizer, "byte_level", False):
        from . import tokenizer_lite
        table = tokenizer_lite._BYTE_DECODER
        raw = bytes(table[ch] for ch in "".join(pieces) if ch in table)
        return raw.decode("utf-8", errors="replace")
    text = "".join(pieces)
    if getattr(tokenizer, "metaspace", None):
        text = text.replace("\u2581", " ").lstrip()
    return text


def greedy_generate(model, tokenizer, text, *, max_new_tokens=32):
    """Greedy decode from `text` with tokenizer_lite; returns the continuation."""
    ids = [int(i) for i in tokenizer.encode(text)]
    if not ids:
        ids = [int(model.config.get("bos_token_id") or 0)]
    window = int(model.config.get("max_position_embeddings") or 2048)
    cur = list(ids)
    out = []
    for _ in range(int(max_new_tokens)):
        lg = logits(model, cur[-window:])
        nxt = int(np.argmax(lg[-1]))
        cur.append(nxt)
        out.append(nxt)
    return _decode_ids(tokenizer, out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _cli(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m dense2moe.forward",
        description="Run a converted Llama/Mixtral checkpoint (torch).",
    )
    ap.add_argument("--dir", required=True, help="converted HF directory")
    ap.add_argument("--text", help="prompt text (needs tokenizer.json)")
    ap.add_argument("--ppl", metavar="FILE", help="text file to score with perplexity")
    ap.add_argument("--ctx", type=int, default=256, help="PPL window / generation cap")
    ap.add_argument("--upto-layer", type=int, default=None,
                    help="stop before this layer's MLP and print its input stats")
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-tokens", type=int, default=2048)
    ap.add_argument("--json", action="store_true", help="machine-readable summary")
    a = ap.parse_args(argv)

    model = load_model(a.dir, dtype=a.dtype, device=a.device)
    summary = {
        "dir": model.src_dir, "model_type": model.config.get("model_type"),
        "layers": model.n_layers, "hidden": model.hidden_size,
        "experts": model.E or None, "top_k": model.k or None,
        "dtype": model.dtype, "device": model.device,
        "tied_embeddings": model.tied_embeddings,
    }

    if a.ppl:
        from . import tokenizer_lite
        tok = tokenizer_lite.load_tokenizer(a.dir)
        text = open(a.ppl, "r", encoding="utf-8-sig").read()
        ids = tok.encode(text)
        ppl, scored, nll = perplexity(model, ids, ctx=a.ctx,
                                      batch_tokens=a.batch_tokens)
        summary["ppl"] = ppl
        summary["ppl_tokens"] = scored
        summary["ppl_nll"] = nll

    if a.text:
        from . import tokenizer_lite
        tok = tokenizer_lite.load_tokenizer(a.dir)
        ids = tok.encode(a.text)
        h_in, states = hidden_states(model, ids, upto_layer=a.upto_layer,
                                     batch_tokens=a.batch_tokens)
        if h_in is not None:
            summary["h_input"] = {
                "shape": list(h_in.shape), "layer": a.upto_layer,
                "abs_mean": float(np.abs(h_in).mean()),
                "norm_mean": float(np.linalg.norm(h_in, axis=1).mean()),
                "finite": bool(np.isfinite(h_in).all()),
            }
        summary["states"] = len(states)
        if a.gen:
            summary["continuation"] = greedy_generate(
                model, tok, a.text, max_new_tokens=a.gen)

    if a.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())

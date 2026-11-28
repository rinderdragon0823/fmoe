"""Numpy-only reference forward for a *single* MLP layer.

This is the ground truth every stage-2 component (`oracle`, `quant`, `allocate`,
`squeeze`) compares against. It deliberately mirrors the algebra that makes the
dense2moe split exact:

    swiglu:   y = ( act(gate @ h) * (up @ h) ) @ down      (+ biases)
    up/down:  y = act(up @ h) @ down                       (+ biases)

`act` is element-wise, so partitioning the intermediate axis cannot change the sum.
Weights may be float32 / float16 / bf16-decoded; accumulation is float64 so that
"max abs diff" numbers are not polluted by the reference itself.

`gate` can be inferred from the weight dict (`gate_proj.weight` present), or forced.
Biases are optional and named `up_proj.bias`, `gate_proj.bias`, `down_proj.bias`.
"""

from __future__ import annotations

import numpy as np

ACTIVATIONS = ("silu", "gelu", "gelu_pytorch_tanh", "relu", "tanh")
SUPPORTED_KINDS = ("gate_proj", "up_proj", "down_proj")


def _erf(x: np.ndarray) -> np.ndarray:
    """erf via Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), numpy only."""
    x = np.asarray(x, dtype=np.float64)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def activate(x, act: str = "silu") -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    a = (act or "silu").lower()
    if a == "silu" or a == "swish":
        # numerically stable logistic: avoid exp overflow for large negative x
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if a == "gelu":
        return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))
    if a in ("gelu_pytorch_tanh", "gelu_new"):
        c = np.sqrt(2.0 / np.pi)
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))
    if a == "relu":
        return np.maximum(x, 0.0)
    if a == "tanh":
        return np.tanh(x)
    raise ValueError(f"unsupported activation {act!r}; support: {ACTIVATIONS}")


def has_gate(weights: dict, gate: bool | None = None) -> bool:
    if gate is not None:
        return bool(gate)
    return "gate_proj.weight" in weights


def mlp_forward(weights: dict, h, act: str = "silu", gate: bool | None = None) -> np.ndarray:
    """Forward one dense MLP layer.

    `weights` keys: up_proj.weight (required), gate_proj.weight (swiglu only),
    down_proj.weight (required), plus optional `*.bias`.
    `h` is [N, H]. Returns float64 [N, H_out].
    """
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"hidden states must be 2-D [N, H], got shape {h.shape}")
    gated = has_gate(weights, gate)

    up = h @ _w(weights, "up_proj.weight").T
    up = up + _b(weights, "up_proj.bias")

    if gated:
        g = h @ _w(weights, "gate_proj.weight").T
        g = g + _b(weights, "gate_proj.bias")
        x = activate(g, act) * up
    else:
        x = activate(up, act)

    out = x @ _w(weights, "down_proj.weight").T
    out = out + _b(weights, "down_proj.bias")
    return out


def _w(weights: dict, name: str) -> np.ndarray:
    try:
        return np.asarray(weights[name], dtype=np.float64)
    except KeyError:
        raise ValueError(f"missing MLP tensor {name!r}") from None


def _b(weights: dict, name: str) -> np.ndarray | float:
    v = weights.get(name)
    if v is None:
        return 0.0
    return np.asarray(v, dtype=np.float64)


def sum_experts(experts, h, act: str = "silu", gate: bool | None = None) -> np.ndarray:
    """Sum of expert outputs, in expert order (float64 accumulator)."""
    y = None
    for w in experts:
        out = mlp_forward(w, h, act, gate)
        y = out if y is None else y + out
    if y is None:
        raise ValueError("no experts supplied")
    return y


def rel_l2(a, b) -> float:
    """||a - b|| / ||b|| over the whole array (float64)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(b))
    num = float(np.linalg.norm(a - b))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64)
                               - np.asarray(b, dtype=np.float64))))

"""Bridge a per-expert bit allocation plan to llama.cpp's tensor-level quantiser.

Why this exists
---------------
GGUF stores a layer's routed experts as ONE tensor (`blk.N.ffn_gate_exps.weight`,
`ffn_up_exps`, `ffn_down_exps`).  llama-quantize picks a quant type per tensor
(`--tensor-type NAME=TYPE`), so a *per-expert* bit width cannot survive the
conversion to GGUF.  What can survive is a split between tensor families:
attention/norms/embeddings at a high type, expert tensors at a low one.

This module turns our allocation JSON (`allocate --plan-out`, `auto --plan-out`)
into the exact `llama-quantize` arguments that get as close as GGUF allows, and
reports how much granularity is lost by collapsing each layer's experts to a
single width.  It does not pretend per-expert widths are preserved.

Policy for the collapse:
    max   (default) every expert in the layer gets at least the width it asked
          for, by promoting the shared tensor to the largest requested width.
          No expert is starved; the file is bigger than the plan predicted.
    mean  weighted by bytes, rounded up to the next available type.
    min   smallest requested width.  Smallest file, silently starves the
          experts that asked for more, so it warns loudly.

Run as a module:
    python -m dense2moe.quant_plan --dir my_moe --plan plan.json --print-cmd
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

# bits/weight that our allocator can request -> (ggml type, effective bpw)
BIT_TO_TYPE = {
    2: ("Q2_K", 2.63),
    3: ("Q3_K_M", 3.44),
    4: ("Q4_K_M", 4.85),
    5: ("Q5_K_M", 5.69),
    6: ("Q6_K", 6.56),
    8: ("Q8_0", 8.50),
}

EXPERT_KINDS = ("gate", "up", "down")


@dataclass
class LayerChoice:
    layer: int
    requested: dict = field(default_factory=dict)   # expert -> bits
    chosen_bits: int = 0
    ggml_type: str = ""
    bpw: float = 0.0
    starved: list = field(default_factory=list)      # experts below their ask
    wasted: list = field(default_factory=list)       # experts above their ask

    def as_dict(self) -> dict:
        return {
            "layer": self.layer,
            "chosen_bits": self.chosen_bits,
            "ggml_type": self.ggml_type,
            "bpw": self.bpw,
            "requested": dict(sorted(self.requested.items())),
            "starved_experts": self.starved,
            "over_provisioned_experts": self.wasted,
        }


def load_plan(path) -> dict:
    """Read an allocation JSON into {layer: {expert: bits}}."""
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "layers" in raw:
        entries = list(raw["layers"])
    elif isinstance(raw, dict) and "rows" in raw:
        entries = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError("plan must contain 'rows' or 'layers'")
    table: dict = {}
    for ent in entries:
        layer = int(ent.get("layer", 0))
        for row in ent.get("rows") or []:
            if row.get("dropped"):
                raise ValueError(
                    f"layer {layer} drops expert {row.get('expert')}; a GGUF tensor "
                    "cannot shrink its expert count, so this plan is not expressible"
                )
            table.setdefault(layer, {})[int(row["expert"])] = int(row["bits"])
    if not table:
        raise ValueError("plan has no expert rows")
    return table


def _ceil_bits(bits: float) -> int:
    """Round up to the next width the quantiser actually offers."""
    for b in sorted(BIT_TO_TYPE):
        if b >= bits:
            return b
    return max(BIT_TO_TYPE)


def choose(table: dict, policy: str = "max") -> list:
    if policy not in ("max", "mean", "min"):
        raise ValueError(f"policy must be max|mean|min, got {policy!r}")
    out = []
    for layer in sorted(table):
        req = table[layer]
        vals = list(req.values())
        if policy == "max":
            bits = max(vals)
        elif policy == "min":
            bits = min(vals)
        else:
            # byte-weighted mean; every expert of a layer has the same shape
            bits = sum(vals) / len(vals)
        chosen = _ceil_bits(bits)
        ggml, bpw = BIT_TO_TYPE[chosen]
        out.append(
            LayerChoice(
                layer=layer,
                requested=req,
                chosen_bits=chosen,
                ggml_type=ggml,
                bpw=bpw,
                starved=[e for e, b in req.items() if b > chosen],
                wasted=[e for e, b in req.items() if b < chosen],
            )
        )
    return out


def expert_tensor_names(layer: int, base: str = "blk") -> list:
    """llama.cpp names for the three routed-expert tensors of one layer."""
    return [f"{base}.{layer}.ffn_{kind}_exps.weight" for kind in EXPERT_KINDS]


def build_args(choices: list, *, dense_type: str | None = None,
               base: str = "blk") -> list:
    """llama-quantize arguments (one pair per expert tensor family per layer)."""
    args: list = []
    for c in choices:
        for name in expert_tensor_names(c.layer, base=base):
            args += ["--tensor-type", f"{name}={c.ggml_type}"]
    if dense_type:
        for pat in ("attn_q", "attn_k", "attn_v", "attn_output",
                    "ffn_gate", "ffn_up", "ffn_down",
                    "attn_norm", "ffn_norm", "token_embd", "output_norm", "output"):
            args += ["--tensor-type", f"{pat}={dense_type}"]
    return args


def warn_lines(choices: list) -> list:
    """Human-readable consequences of collapsing per-expert widths."""
    lines = []
    for c in choices:
        if c.starved:
            lines.append(
                f"layer {c.layer}: {len(c.starved)} expert(s) asked for more than "
                f"{c.chosen_bits} bits ({sorted(c.starved)}) and will be "
                f"under-provisioned -> use --policy max to avoid this"
            )
        if c.wasted and len(set(c.requested.values())) > 1:
            lines.append(
                f"layer {c.layer}: {len(c.wasted)} expert(s) asked for less than "
                f"{c.chosen_bits} bits ({sorted(c.wasted)}); the shared GGUF tensor "
                "cannot go lower without starving the others"
            )
    return lines


def format_table(choices: list) -> str:
    lines = [
        f"{'layer':>5} {'ask (min..max)':>16} {'ggml type':>10} {'bpw':>6} "
        f"{'starved':>8} {'over':>5}"
    ]
    for c in choices:
        vals = list(c.requested.values())
        lines.append(
            f"{c.layer:>5} {f'{min(vals)}..{max(vals)}':>16} {c.ggml_type:>10} "
            f"{c.bpw:>6.2f} {len(c.starved):>8} {len(c.wasted):>5}"
        )
    return "\n".join(lines)


def estimate_bytes(choices: list, expert_params_per_layer: int,
                   dense_params: int = 0, dense_type_bpw: float = 8.5) -> dict:
    """Rough artifact size for the chosen mix, in bytes."""
    experts = sum(c.bpw * expert_params_per_layer / 8.0 for c in choices)
    dense = dense_type_bpw * dense_params / 8.0
    return {"experts": int(experts), "dense": int(dense),
            "total": int(experts + dense)}


def main(argv=None) -> int:  # pragma: no cover - thin CLI wrapper
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True, help="allocation JSON")
    ap.add_argument("--policy", choices=["max", "mean", "min"], default="max")
    ap.add_argument("--dense-type", default=None,
                    help="ggml type for non-expert tensors (e.g. Q8_0)")
    ap.add_argument("--print-cmd", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    table = load_plan(a.plan)
    choices = choose(table, a.policy)
    print(format_table(choices))
    for line in warn_lines(choices):
        print("warning:", line)
    if a.print_cmd:
        print("\nllama-quantize " + " ".join(build_args(choices, dense_type=a.dense_type))
              + " model.gguf model-quant.gguf Q4_K_M")
    if a.json:
        print(json.dumps([c.as_dict() for c in choices], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Turn a `place` plan into llama.cpp flags that actually run.

The planner assigns a tier (vram / ram / ssd) to every (layer, expert).  A GGUF
cannot express that: llama.cpp stores all experts of a layer in one tensor, so
the finest granularity a runtime can honour is **per layer**.  This module
collapses the per-expert plan to per-layer and emits the launch flags:

    -ngl 99                                  # attention, norms, embeddings on GPU
    -ot "blk.3.ffn_.*_exps=CPU"              # this layer's experts stay in RAM
    --n-cpu-moe N                            # shortcut when the CPU layers are a prefix

It also reports how much of the planner's intent survives the collapse, so the
gap between "planned" and "runnable" is visible instead of implied.

Run:
    python -m dense2moe.runplan --place place.json --gguf model.gguf
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# tiers that mean "not on the GPU"
HOST_TIERS = ("ram", "ssd")


@dataclass
class LayerMove:
    layer: int
    experts: int
    host_experts: int
    host_bytes: int
    total_bytes: int
    tier_counts: dict = field(default_factory=dict)

    @property
    def host_share(self) -> float:
        return (self.host_bytes / self.total_bytes) if self.total_bytes else 0.0

    @property
    def to_host(self) -> bool:
        return self.host_share > 0.5


def load_place(path) -> dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or "layers" not in raw:
        raise ValueError("place JSON must contain a 'layers' array "
                         "(produce it with: place --out place.json)")
    return raw


def collapse(raw: dict) -> list:
    """Per-layer aggregation of the per-expert tier assignment."""
    out = []
    for lr in raw["layers"]:
        layer = int(lr["layer"])
        counts = {"vram": 0, "ram": 0, "ssd": 0}
        host_bytes = 0
        total = 0
        n = 0
        for e in lr.get("experts") or []:
            n += 1
            tier = e.get("tier", "vram")
            counts[tier] = counts.get(tier, 0) + 1
            b = int(e.get("bytes") or 0)
            total += b
            if tier in HOST_TIERS:
                host_bytes += b
        out.append(LayerMove(layer=layer, experts=n,
                             host_experts=sum(counts.get(t, 0) for t in HOST_TIERS),
                             host_bytes=host_bytes, total_bytes=total,
                             tier_counts=counts))
    out.sort(key=lambda m: m.layer)
    return out


def loss_report(moves: list) -> dict:
    """How much of the per-expert intent the per-layer collapse preserves."""
    total = sum(m.experts for m in moves)
    host = sum(m.host_experts for m in moves)
    mixed = [m.layer for m in moves if 0 < m.host_experts < m.experts]
    return {
        "experts": total,
        "planned_host_experts": host,
        "mixed_layers": mixed,
        "n_mixed": len(mixed),
        "granularity": "per layer (GGUF stores one tensor per layer)",
    }


def cpu_layers(moves: list) -> list:
    return [m.layer for m in moves if m.to_host]


def n_cpu_moe_prefix(moves: list):
    """N if the CPU layers are exactly layers [0, N), else None.

    llama.cpp's --n-cpu-moe N keeps the MoE of the first N layers on the CPU, so
    it is only equivalent to the planner when the host layers form that prefix.
    """
    want = set(cpu_layers(moves))
    if not want:
        return 0
    n = max(want) + 1
    return n if want == set(range(n)) else None


def build_flags(moves: list, *, ngl: int = 99, ctx: int | None = None,
                threads: int | None = None) -> list:
    flags = ["-ngl", str(ngl)]
    prefix = n_cpu_moe_prefix(moves)
    if prefix:
        flags += ["--n-cpu-moe", str(prefix)]
    else:
        # non-prefix split: name the layers explicitly
        for layer in cpu_layers(moves):
            flags += ["-ot", f"blk.{layer}.ffn_.*_exps=CPU"]
    if ctx:
        flags += ["-c", str(ctx)]
    if threads:
        flags += ["-t", str(threads)]
    return flags


def build_command(gguf: str, moves: list, *, binary: str = "llama-cli",
                  prompt: str = "Hello", n_predict: int = 64, **kw) -> str:
    quoted = f'"{gguf}"' if " " in gguf else gguf
    flags = build_flags(moves, **kw)
    # pull the -ot pairs out so every layer's pattern can be merged into a
    # single comma-separated argument, and no stray "-ot" is left behind
    ot_vals: list = []
    rest: list = []
    i = 0
    while i < len(flags):
        if flags[i] == "-ot" and i + 1 < len(flags):
            ot_vals.append(flags[i + 1])
            i += 2
            continue
        rest.append(flags[i])
        i += 1
    tail = ["-m", quoted, "-p", f'"{prompt}"', "-n", str(n_predict)]
    out = [binary] + tail + rest
    if ot_vals:
        out += ["-ot", ",".join(ot_vals)]
    return " ".join(out)


def format_report(moves: list, loss: dict) -> str:
    lines = [
        f"{'layer':>5} {'experts':>8} {'host':>6} {'host %':>7} {'tier':>6}",
    ]
    for m in moves:
        lines.append(
            f"{m.layer:>5} {m.experts:>8} {m.host_experts:>6} "
            f"{100 * m.host_share:>6.1f}% {'CPU' if m.to_host else 'GPU':>6}"
        )
    lines.append("")
    lines.append(f"planned host experts {loss['planned_host_experts']}/{loss['experts']} "
                 f"({100 * loss['planned_host_experts'] / max(1, loss['experts']):.1f}%)")
    if loss["n_mixed"]:
        lines.append(
            f"warning: {loss['n_mixed']} layer(s) had experts in both VRAM and host; "
            f"GGUF cannot split a layer, so the majority wins: {loss['mixed_layers'][:12]}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:  # pragma: no cover - thin CLI
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--place", required=True, help="place JSON (place --out ...)")
    ap.add_argument("--gguf", default="model.gguf")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    raw = load_place(a.place)
    moves = collapse(raw)
    loss = loss_report(moves)
    print(format_report(moves, loss))
    print()
    print(build_command(a.gguf, moves, ngl=a.ngl, ctx=a.ctx, threads=a.threads))
    if a.json:
        print(json.dumps({"moves": [m.__dict__ for m in moves], "loss": loss}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

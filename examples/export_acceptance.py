"""Acceptance run: export every family dense2moe can export, and prove it.

For each checkpoint given on the command line:

  1. convert it to a MoE (E=4, k=4, ones router),
  2. collapse it back and compare *every* tensor with the source
     (max abs diff must be 0.0),
  3. export a GGUF in the mode `--mode auto` picks,
  4. run llama-completion generation + llama-perplexity and print the arch line.

It also builds the dense GGUF of the llama-family source so the MoE PPL can be
compared with the dense one (the `--expert-scale auto` invariant).

No downloads: point it at local HF directories.

    python examples/export_acceptance.py ^
        --gpt2   %TEMP%/d2m-checkpoints/openai-community__gpt2 ^
        --bloom  %TEMP%/d2m-checkpoints/bigscience__bloom-560m ^
        --llama  %TEMP%/d2m-checkpoints/HuggingFaceTB__SmolLM2-135M-Instruct ^
        --falcon %TEMP%/d2m-checkpoints/hf-internal-testing__tiny-random-FalconForCausalLM
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_ROOT))

from dense2moe import gguf_export, hf_native, mixtral_hf, st_io, surgery, verify_gguf  # noqa: E402

E = 4


def compare_dirs(src, native):
    """Max abs diff over every source tensor that collapse should reproduce."""
    def load(path):
        out = {}
        files, ordered, shards = surgery.discover(str(path))
        for f in files:
            sh = shards[f]
            for name in ordered[f]:
                out[name] = (sh.get(name), sh.dtype(name))
        return out

    before, after = load(src), load(native)
    worst, worst_name, missing, dtype_bad = 0.0, None, [], []
    for name, (arr, dtype) in before.items():
        if name.endswith((".attn.bias", ".attn.masked_bias")):
            continue          # buffers, deliberately not written
        if name not in after:
            missing.append(name)
            continue
        got, got_dtype = after[name]
        if got_dtype != dtype:
            dtype_bad.append((name, dtype, got_dtype))
            continue
        if got.shape != arr.shape:
            dtype_bad.append((name, arr.shape, got.shape))
            continue
        diff = float(np.max(np.abs(arr.astype(np.float64) - got.astype(np.float64)))) \
            if arr.size else 0.0
        if diff > worst:
            worst, worst_name = diff, name
    return {"tensors": len(before) - len(missing), "max_abs_diff": worst,
            "worst": worst_name, "missing": missing, "dtype_mismatch": dtype_bad}


def run_family(label, src, work, *, dense_ref=False):
    rep = {"family": label, "src": src}
    moe_dir = os.path.join(work, f"{label}-moe")
    try:
        moe = surgery.convert(src, moe_dir, experts=E, top_k=E, router_mode="none",
                              grouping="norm", force=True, log=lambda *a: None)
    except (surgery.ConversionError, ValueError) as exc:
        # e.g. hf-internal-testing/tiny-random-FalconForCausalLM declares
        # intermediate_size=37 while its tensors are 4*hidden = 128; `convert`
        # refuses that, correctly.  Record it rather than aborting the run.
        rep["convert_error"] = str(exc)
        return rep
    rep["adapter"] = moe.detected_arch
    rep["grouping"] = moe.grouping

    native = os.path.join(work, f"{label}-native")
    res = hf_native.export_dir(moe_dir, native, force=True, log=lambda *a: None)
    rep["native"] = {"family": res.family, "model_type": res.model_type,
                     "architectures": res.architectures,
                     "intermediate": res.intermediate, "hidden": res.hidden,
                     "layers": res.layers, "tensors": res.tensors}
    rep["collapse"] = compare_dirs(src, native)

    gguf = os.path.join(work, f"{label}.gguf")
    try:
        exported = gguf_export.export_gguf(moe_dir, gguf, force=True, mode="auto",
                                           expert_scale="auto", log=lambda *a: None)
    except gguf_export.GGUFExportError as exc:
        rep["gguf"] = {"error": str(exc).splitlines()[0]}
        return rep
    rep["gguf"] = {"mode": exported["mode"], "family": exported["family"],
                   "reason": exported["reason"], "bytes": exported["size"],
                   "arch": exported["layout"].get("architectures")}

    check = verify_gguf.check(gguf, prompt="The library was", n_predict=8, ctx=128)
    rep["check"] = {
        "arch": check["arch"], "arch_line": check.get("arch_line"),
        "n_expert": check["n_expert"], "n_expert_used": check["n_expert_used"],
        "generation_exit": check["generation"]["exit_code"],
        "generation": check["generation"]["text"][:80],
        "ppl": check["perplexity"]["ppl"],
        "ppl_exit": check["perplexity"]["exit_code"],
        "binary": check["generation"].get("binary"),
    }

    if dense_ref:
        dense = os.path.join(work, f"{label}-dense.gguf")
        env = gguf_export.ensure_venv(log=lambda *a: None)
        ll = gguf_export.ensure_source(log=lambda *a: None)
        cmd = [env["python"], ll["convert_script"], src, "--outfile", dense,
               "--outtype", "f16"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and os.path.isfile(dense):
            ref = verify_gguf.check(dense, prompt="The library was", n_predict=8,
                                    ctx=128)
            rep["dense"] = {"arch": ref["arch"], "ppl": ref["perplexity"]["ppl"],
                            "arch_line": ref.get("arch_line")}
        else:
            rep["dense"] = {"error": (proc.stdout or proc.stderr or "")[-400:]}
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llama")
    ap.add_argument("--qwen2")
    ap.add_argument("--qwen3")
    ap.add_argument("--deepseek")
    ap.add_argument("--gpt2")
    ap.add_argument("--bloom")
    ap.add_argument("--falcon")
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(),
                                                   "dense2moe-acceptance"))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)

    reports = []
    for label, src, dense in (("llama", args.llama, True),
                              ("qwen2", args.qwen2, True),
                              ("qwen3", args.qwen3, True),
                              ("deepseek", args.deepseek, True),
                              ("gpt2", args.gpt2, False),
                              ("bloom", args.bloom, False),
                              ("falcon", args.falcon, False)):
        if not src:
            continue
        print(f"\n=== {label}: {src}", flush=True)
        rep = run_family(label, src, args.work, dense_ref=dense)
        reports.append(rep)
        print(json.dumps(rep, indent=2), flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

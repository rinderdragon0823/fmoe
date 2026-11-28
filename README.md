# fmoe

The Python package is dense2moe; the project is fmoe.

Turn a **dense** HuggingFace transformer checkpoint into a **Mixtral-style Mixture-of-Experts**
checkpoint: same total parameter count, but only `k` of `E` experts are active per token.

Pure Python + numpy. No torch, no transformers, no network access. Sharded safetensors are
streamed tensor-by-tensor, so a 100 GB checkpoint converts in bounded memory.
(Only the optional training loop, `train.py`, needs torch; every other command runs
without it.)

```
tools/dense2moe/
├── __init__.py            # public API: convert(), verify_dir(), build_budget()
├── __main__.py            # CLI: python -m dense2moe <cmd>
├── config.py              # tolerant HF config.json parser
├── estimate.py            # parameter budget + target feasibility (the honest part)
├── plan.py                # E, k, grouping strategy (contiguous | norm | random)
├── router.py              # router tensor creation (uniform | random | importance | none)
├── surgery.py             # streaming tensor split + shard/index/config writing
├── verify.py              # structural checks, param counts, active-param math
├── st_io.py               # self-contained safetensors reader/writer (incl. BF16)
├── refmlp.py              # numpy forward for one MLP layer (stage 2 ground truth)
├── oracle.py              # exhaustive best-k expert subset + exact-reconstruction proof
├── router_fit.py          # closed-form (training-free) router fit
├── quant.py               # affine per-group/per-tensor quantization, bit packing
├── allocate.py            # sensitivity x frequency water-filling bit allocation
├── squeeze.py             # k = E..1 curve: error vs active bytes/params
├── pack.py                # bit-packed artifact + quant_manifest.json + dequant check
├── auto.py                # whole-model driver: discovery -> global bits -> plan
├── place.py               # memory-tier planner: VRAM / RAM-over-PCIe / SSD
├── train.py               # torch training loop: router / scales / experts
├── tokenizer_lite.py      # pure-python tokenizer.json reader (BPE + Unigram)
├── DESIGN.md              # 強制MoE変換器 / fmoe design notes (Japanese)
├── examples/
│   ├── make_tiny_dense.py # build a random tiny dense model to play with
│   ├── place_27b_estimate.py  # 27B-geometry placement estimate (no checkpoint)
│   ├── 27b/config.json    # the 27B feasibility example
│   └── tiny/, tiny_moe/   # generated demo model + its MoE conversion
└── tests/
    ├── test_e2e.py        # synthetic model -> convert -> reload -> exact-sum proof
    ├── test_estimate.py   # budget math, 27B/3B verdicts, CLI behaviour
    ├── test_stage2.py     # oracle -> fit -> squeeze -> allocate -> pack E2E
    ├── test_auto.py       # whole-model auto pipeline E2E (budget, auto-k, plan)
    ├── test_place.py      # tier planner: capacities, skew, plan-in, joint, auto HW
    └── test_train.py      # torch training: identity, router/expert runs, reload
```

## Install / run

```powershell
# from the directory that contains the `dense2moe` package (i.e. tools/)
cd C:\Users\rinde\.openclaw\workspace\tools
python -m dense2moe --help
```

Requirements: Python 3.10+ and numpy. `safetensors` is **optional** — it is only used by the
interop tests to cross-check that files written here are spec-compliant. Everything else uses
the built-in reader/writer in `st_io.py`.

## Quickstart

```powershell
# 1. see what the conversion would cost
python -m dense2moe estimate --src .\my-dense-model --target-active 8B

# 2. sanity-check the split plan
python -m dense2moe plan --src .\my-dense-model -E 8 -k 2 --grouping norm

# 3. convert (streams shard by shard)
python -m dense2moe convert --src .\my-dense-model --out .\my-moe-model `
    --experts 8 --top-k 2 --grouping norm --router-mode uniform --seed 42

# 4. verify structure + parameter math
python -m dense2moe verify --dir .\my-moe-model --source .\my-dense-model
```

Demo on a random toy model:

```powershell
python dense2moe\examples\make_tiny_dense.py dense2moe\examples\tiny
python -m dense2moe convert --src dense2moe\examples\tiny --out dense2moe\examples\tiny_moe `
    --experts 4 --top-k 2 --grouping norm
python -m dense2moe verify --dir dense2moe\examples\tiny_moe --source dense2moe\examples\tiny
```

## Stage 2: 強制MoE変換器 / fmoe

Stage 1 proves that the split is exact. Stage 2 (`fmoe`) treats that exact split as the
reference point and then **squeezes** it: fit a router without training, sweep `k`, spend a
bit budget where it hurts least, and pack the result with a manifest. See `DESIGN.md`
(Japanese) for the full rationale.

```powershell
# exact-reconstruction check (sum of all E experts vs dense FFN; optional --source)
python -m dense2moe prove --dir dense2moe\examples\tiny_moe --source dense2moe\examples\tiny

# best possible k-subset per token (exhaustive C(E,k)); k=E is exact
python -m dense2moe oracle --dir dense2moe\examples\tiny_moe --tokens 128 -k 2

# training-free router: closed-form ridge on cached hidden states
python -m dense2moe fit --dir dense2moe\examples\tiny_moe --tokens 256 -k 1 --out router.npz

# continuous k dial: oracle error, router error, active bytes/token, active params
python -m dense2moe squeeze --dir dense2moe\examples\tiny_moe --tokens 64 --bits 4 `
    --target-active 24576 --out curve.json

# sensitivity x frequency bit allocation under a byte budget
python -m dense2moe allocate --dir dense2moe\examples\tiny_moe --tokens 128 -k 2 `
    --budget-bytes 30000

# pack 4-bit expert tensors + manifest, then verify the round-trip
python -m dense2moe pack --dir dense2moe\examples\tiny_moe --out .\tiny_q4 --bits 4
python -m dense2moe dequant-check --dir .\tiny_q4 --ref dense2moe\examples\tiny_moe

# whole model in one shot: discover layers, one global byte budget, one plan
python -m dense2moe auto --dir .\my_moe --hidden-dir .\acts --budget-bytes 12GB `
    --auto-k --plan-out plan.json

# reproduce exactly those bits, then prove the round-trip
python -m dense2moe pack --dir .\my_moe --out .\my_moe_q --plan plan.json
python -m dense2moe dequant-check --dir .\my_moe_q --ref .\my_moe
```

`--hidden h.npy` (or `.npz` with an `h` array) feeds real cached activations `[N, H]`.
Without it, `--tokens` synthetic normal vectors are used; treat those numbers as a property
of the layer's weights, not of a corpus.

What the commands answer:

| command | question |
| --- | --- |
| `prove` | does the sum of all experts still equal the dense FFN? (max abs diff) |
| `oracle` | what is the *best possible* k-of-E error floor, and which experts? |
| `fit` | how well can a single `[E,H]` linear router reproduce those subsets? |
| `squeeze` | at each k: oracle/router error vs active bytes/token and active params |
| `allocate` | which expert gets which of {8,6,4,3,2} bits under a byte budget? |
| `auto` | the same, for every layer at once, under one global budget |
| `place` | which experts live in VRAM, which stream from RAM over PCIe, which from SSD? |
| `pack` | write a uint8 bit-packed artifact that dequantizes back within bound |

**File bytes vs active bytes.** `k` does not change checkpoint size. It changes the bytes
touched per token, `sum_e freq_e * bytes_e` (with `sum_e freq_e = k`). `allocate` prints
both, and `squeeze --budget-bytes` budgets the active path, not the file.

`pack` keeps Mixtral tensor names: expert `*.weight` becomes a flat `U8` blob of packed
codes, with `<name>.scale` / `<name>.zero` (`F32`) companions. `quant_manifest.json`
records bits, group size, original shape, packed byte count and the round-trip error bound.
For a file llama.cpp can actually load, see [GGUF export](#gguf-export-llamacpp); the packed
`U8` artifact is not GGUF and is not loadable by llama.cpp.

### Whole-model `auto`

`allocate`/`squeeze` analyse one layer. `auto` removes the per-layer hand work:

1. **discover** every layer that has `mlp.experts.{e}.*` tensors (headers only), and say
   how many it found;
2. **hidden states** come from `--hidden-dir`, one file per layer
   (`layer{N}.npy`, or `layer{N}.npz` with key `h` or the first key). A missing file is
   a hard error unless `--allow-synthetic` is given, in which case a seeded normal
   sample is used **and a warning states that these are not corpus statistics**;
3. **per layer**: oracle assignment (`oracle.py`) for the frequency vector and
   `allocate.distortion_table` for `D_e(b)` / `bytes_e(b)`;
4. **one global water-filling** over all `(layer, expert, bits)` candidates under a
   single `--budget-bytes` (accepts `12GB`, `12GiB`, `512M`, `1.5e9`). Every expert
   starts at the lowest allowed width; each step buys the upgrade with the best
   `freq_e·(D_e(b_old)−D_e(b_new))` per added byte; the walk stops when the next best
   upgrade no longer fits. This is cross-layer, not a per-layer proportional split;
5. **`--auto-k`** picks `k` per layer instead of a fixed one. The exact rule:
   `g_k = (err(k−1) − err(k)) / (active_bytes(k) − active_bytes(k−1))`, with active
   bytes priced at the 4-bit option; the model-wide median of all `g_k` is the
   threshold, and each layer takes the **largest** `k` with `g_k >= median`. `--top-k`
   is ignored when `--auto-k` is set;
6. **`--plan-out`** (default `fmoe_auto_plan.json`) writes
   `{"layers": [{"layer", "E", "k", "rows": [{"expert", "freq", "bits", ...}]}]}`,
   which `pack.load_plan` already accepts, so `pack --plan` reproduces the bits;
7. **`--pack-out DIR`** optionally packs that plan and runs `dequant_check` against
   `--dir`, printing `PASS`/`FAIL` with the worst tensor (exit code 1 on FAIL).

The table prints **file bytes** (checkpoint size) and **active bytes/token**
(`Σ freq_e·bytes_e`, the bandwidth actually touched, with `Σ freq_e = k`) separately,
plus the resulting per-layer bit histogram. `--json` dumps the whole summary.
Because the greedy upgrade order does not depend on the budget, a larger budget always
extends the same prefix, so weighted distortion is monotone non-increasing in the
budget.

### Memory-tier placement (`place`)

`auto` decides **how many bits** each expert gets. `place` decides **where the bytes
live**, which is the other half of a Strata-style plan: with `k << E` only a few
experts are touched per token, so a 27B-class MoE can keep its hot experts resident
on the GPU, stream the rest from RAM over PCIe, and leave the tail on SSD.

```powershell
python -m dense2moe place --dir .\my_moe --hidden-dir .\acts -k 2 `
    --vram 8GB --ram 64GB --ssd 1.2TB `
    --vram-bw 500GB/s --ram-bw 50GB/s --pcie-bw 25GB/s --ssd-bw 3.5GB/s `
    --out place.json

# same, but take the bits from an `auto --plan-out` allocation
python -m dense2moe place --dir .\my_moe --hidden-dir .\acts `
    --plan-in fmoe_auto_plan.json --vram 6GB --ram 64GB

# choose (bits, tier) together, no worse than the uniform 4-bit baseline
python -m dense2moe place --dir .\my_moe --hidden-dir .\acts --joint `
    --bits-options 2,3,4,6,8 --max-distortion 0.02
```

Cost model, stated explicitly:

```
expected_ms_per_token = 1e3 * sum_e freq_e * bytes_e / bw(tier_e)
```

with `freq_e` from the same oracle top-k assignment `auto` uses (`sum_e freq_e = k`)
and `bytes_e` computed with `pack`'s formula (`ceil(numel*bits/8)` code bytes + 8 B
per group, biases raw f32). Tiers: VRAM (`--vram-bw`), RAM reached over the PCIe link
(effective bandwidth `min(--ram-bw, --pcie-bw)`), SSD (`--ssd-bw`). Capacities accept
`8GB` / `64GB` / `1.2TB` (decimal) or `GiB` (binary) via `auto.parse_bytes`.

**Two estimates are always printed**, never one standing in for the other: *k-hot*
(the bytes a token actually touches, `sum freq_e = k`) and *all-experts-hit* (every
expert read once; the pessimistic upper bound). Each tier also gets its expert count,
bytes, share of decode work and ms/token.

`--hardware auto` probes total RAM (Win32 `GlobalMemoryStatusEx`, `/proc/meminfo`,
or `sysconf`) and NVIDIA VRAM
(`nvidia-smi`) and prints what it detected; when a probe fails it falls back to the
documented defaults (8 GB VRAM, 64 GB RAM) and says so. `--reserve-vram` subtracts
space for the dense remainder (attention/embeddings, which this planner does not
model) from the VRAM budget.

Assignment is the **fractional-knapsack greedy**, not an exact optimum: experts are
ordered by `freq_e / bytes_e`, each takes VRAM if it still fits, else RAM, else SSD,
and the table prints that caveat with the result. `--joint` starts from every expert
at the highest allowed bit width and spends `--max-distortion` (default: the
`--plan-in`/uniform `--bits` baseline distortion, same `D_e(b)` table as `allocate`)
on the bit downgrades that buy the most milliseconds, re-deriving the tier split
after every step; it prints the Pareto frontier it walked, and refuses with an
explanation when even the highest bit width misses the cap.

`--out` (default `fmoe_place.json`) writes `fmoe-place-v1`:

```json
{"format": "fmoe-place-v1",
 "hardware": {"vram_bytes": 4680000000, "ram_bytes": 60000000000,
              "vram_bw_bytes_per_s": 5e11, "pcie_bw_bytes_per_s": 2.5e10, ...},
 "layers": [{"layer": 0, "E": 8, "k": 2,
             "experts": [{"expert": 0, "freq": 0.6, "bits": 4, "tier": "vram",
                          "bytes": 19906560}],
             "tensors": [{"name": "model.layers.0.mlp.experts.0.up_proj.weight",
                          "bits": 4, "tier": "vram", "bytes": 6635520, ...}]}],
 "totals": {"ms_per_token_khot": 28.6, "ms_per_token_all_experts": 230.7, ...},
 "caveat": "model-based estimate ... NOT measured tok/s"}
```

The per-tensor `bits`/`tier`/`bytes` entries are what a runtime needs; the `hardware`
block records every capacity and bandwidth used so a plan can be reproduced.

`examples/place_27b_estimate.py` runs the same sizing/assignment functions on the
published 27B geometry (no checkpoint needed) — it is an illustration, not a
measurement:

```powershell
python dense2moe\examples\place_27b_estimate.py
```

## GGUF export (llama.cpp)

`convert` writes a Mixtral-shaped MoE, but with *its* tensor names
(`mlp.experts.E.gate_proj.weight`) and the source layer prefix. llama.cpp cannot read that,
so there are three commands that hand the problem to upstream instead of reimplementing the
format:

```powershell
# 1. converted dir -> canonical HF-Mixtral layout (renames only, streamed)
python -m dense2moe export-mixtral --dir .\my_moe --out .\my_moe_hf --expert-scale auto

# 2. that directory -> GGUF via llama.cpp's own convert_hf_to_gguf.py
python -m dense2moe export-gguf --dir .\my_moe --out .\my_moe.gguf --expert-scale auto

# 3. prove it runs: llama-completion generation + llama-perplexity
python -m dense2moe gguf-check --gguf .\my_moe.gguf --prompt "hello" --n-predict 4
```

### Two export modes, and what is actually possible

llama.cpp has an MoE graph for the Llama/Mistral family (`block_sparse_moe`), for
Qwen3 (`LLM_ARCH_QWEN3MOE`) and for the Llama-shaped DeepSeek-LLM. GPT-2,
Falcon/Bloom, MPT, BERT, T5, Phi-3, GPT-NeoX, Gemma and *dense Qwen2* are either
dense-only graphs or need tensors a dense checkpoint does not have, so a file
labelled "MoE" would not run. `export-gguf --mode` therefore has two honest
answers:

| mode | what is written | when it applies |
| --- | --- | --- |
| `moe` | Mixtral layout (`arch=llama`) or Qwen3MoE - both with `n_expert=E` | llama / mistral / smollm / olmo / qwen3 (`qwen3moe`) / deepseek-llm (`arch=llama`) |
| `collapsed` | the dense model back in its **original** HF layout, then that family's llama.cpp handler | gpt2, falcon, mpt, bert, t5, phi3, gpt_neox, gemma, **qwen2 / qwen2.5** |

The MoE target is chosen from the recorded source `model_type`: dense Qwen3
carries `q_norm`/`k_norm` and maps onto `qwen3moe` (proven: PPL 17.4643 vs dense
17.4652). Dense Qwen2 does **not** map onto `qwen2moe`: that graph requires a
shared expert (`ffn_gate_inp_shexp` + the three SHeXP matrices), a dense
checkpoint has none, and a synthesized all-zero shared expert loaded but produced
NaN logits in b12777 - checked at width 1 and chunk width, with and without the
q/k/v attention biases, at `expert_scale` 1 and 4. `qwen2moe` is therefore
refused with that evidence, and dense Qwen2/Qwen2.5 exports collapsed. Where a
Qwen MoE *is* written, tied embeddings (no `lm_head`) are materialized as
`lm_head.weight` from `embed_tokens` - the same matrix - because the graph loads
an explicit output tensor. DeepSeek-V2/V3 are *not* targeted: MLA has no
Mixtral/Qwen slot, and a dense checkpoint has no MLA tensors to begin with.

```powershell
python -m dense2moe export-gguf --matrix                           # the whole capability matrix
python -m dense2moe export-gguf --dir .\gpt2_moe --out .\gpt2.gguf  # auto -> collapsed, reason printed
python -m dense2moe export-gguf --dir .\my_moe --out .\my_moe.gguf --mode moe
python -m dense2moe collapse --dir .\gpt2_moe --out .\gpt2_dense   # inverse surgery, no GGUF
```

`--mode auto` (default) picks `moe` only where the runtime has the graph,
otherwise `collapsed`, and prints why. Asking for `--mode moe` on a GPT-2 source
fails with the family, the reason and the matrix rather than writing a file that
cannot load.

Collapsed mode is not a downgrade: it is the same model, and it is the only way
to get a *runnable* GGUF for those families. The round trip is bit-exact -
`collapse` undoes the expert split, the matrix orientation and the tensor naming
(see `tests/test_export_modes.py`) - so the exported dense model is the source
checkpoint, not an approximation.

What still cannot be exported at all, and why:

* **BERT** - the GGUF builds and loads, but llama.cpp's BERT graph is an
  embedding encoder with no causal-LM head; `llama-cli`/`llama-perplexity`
  cannot sample from it (use `llama-embedding`).
* **T5** - llama.cpp only ships a T5 *encoder* path (`t5encoder`); there is no
  decoder generation or perplexity binary, so the file is convertible but not
  samplable.
* **Any MoE form outside the Llama family** - no graph exists, so the honest
  output is the collapsed dense model.
* **Sources whose tokenizer llama.cpp does not recognise** - a synthetic
  BPE pre-tokenizer (some `hf-internal-testing` fixtures) makes
  `convert_hf_to_gguf.py` refuse the tokenizer before any tensor is written;
  that is a checkpoint limitation, and the error names it.

`export-gguf` orchestrates everything outside the repo:

| step | what it uses | where it lands |
| --- | --- | --- |
| Mixtral layout | `mixtral_hf` (this package) | `--mixtral-dir`, default `<scratch>/mixtral-hf/model` |
| dense layout | `collapse` + `hf_native` (this package) | `--native-dir`, default `<scratch>/native-hf/model` |
| converter | `convert_hf_to_gguf.py`, sparse-cloned llama.cpp | `<scratch>/llama.cpp` |
| python deps | `uv venv` + `requirements-gguf.txt` (pinned, rewritten every run) | `tools/dense2moe/.venv-gguf` |
| binaries | llama.cpp GitHub release, **pinned to build 12777**, CPU build for this OS/arch | `<scratch>/llama-<tag>` |
| GGUF | llama.cpp converter (`--outtype f16`), optional `llama-quantize` | `--out` |

`<scratch>` is `%TEMP%/dense2moe-gguf` unless `--scratch` or `DENSE2MOE_GGUF_SCRATCH` says
otherwise. Nothing is installed into the system Python.

The release archive is CRC-checked before it is extracted (`verify_archive`: a corrupt or
truncated zip names the file and the fix instead of surfacing as "llama-cli not found"),
and a build number other than 12777 is reported as unpinned rather than silently accepted:
newer llama.cpp builds may change GGUF metadata or CLI flags, so the pin is compared and
the warning is carried into the result, the printed report and `--json`.

### Tensor mapping

| converted (`convert`) | HF-Mixtral / llama.cpp |
| --- | --- |
| `<base>.mlp.experts.{e}.gate_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight` |
| `<base>.mlp.experts.{e}.up_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight` |
| `<base>.mlp.experts.{e}.down_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight` |
| `<base>.mlp.gate.weight` (router) | `model.layers.{i}.block_sparse_moe.gate.weight` |
| `<base>.self_attn.*`, `…layernorm`, `embed_tokens`, `norm`, `lm_head` | unchanged, prefix rewritten to `model.layers.{i}` |

`config.json` becomes a real Mixtral config (`architectures: ["MixtralForCausalLM"]`,
`num_local_experts`, `num_experts_per_tok`, `intermediate_size` = per-expert width). Tensors
with no Mixtral equivalent (fused `c_attn`, Qwen3 `q_norm`, per-expert biases, a shared
`down_proj.bias`) are **refused by name**, not silently dropped; `--drop-shared-bias` makes
the drop explicit.

### Collapsed mode: the source layout comes back

`collapse` runs the surgery backwards, per layer, streaming:

1. concatenate the E experts along the intermediate axis, in expert-id order;
2. scatter the concatenation back through the recorded permutation
   (`dense2moe.grouping_perm`, base64 uint32 - `contiguous` needs none,
   `random` is reproducible from `seed + layer`, `norm` depends on the source
   weights and is recorded at convert time);
3. restore the biases (`gate`/`up` per expert, `down` shared once);
4. undo the archmap transform (transpose / fuse) and the original names
   (`dense2moe.mlp_sources`).

The result is the source checkpoint, byte for byte. `tests/test_export_modes.py`
asserts a max abs diff of exactly `0.0` for every family, grouping and dtype
(F32/F16/BF16), i.e. the round trip is exact, not "close".

| family | written back as | llama.cpp handler |
| --- | --- | --- |
| llama / qwen / mistral / gemma | `model.layers.N.mlp.gate_proj/up_proj/down_proj` | `LlamaModel` (`arch=llama`) |
| phi3 | `model.layers.N.mlp.gate_up_proj` (fused `[2I,H]`) + `down_proj` | `Phi3ForCausalLM` |
| gpt2 | `h.N.mlp.c_fc/c_proj` (Conv1D `[in,out]`, both spellings accepted) | `GPT2LMHeadModel` |
| falcon / bloom | `transformer.h.N.mlp.dense_h_to_4h/dense_4h_to_h` | `FalconForCausalLM` / `BloomForCausalLM` |
| mpt | `transformer.blocks.N.ffn.up_proj/down_proj` | `MPTForCausalLM` |
| bert | `bert.encoder.layer.N.intermediate.dense/output.dense` | `BertModel` (embeddings) |
| t5 | `{encoder,decoder}.block.N.layer.M.DenseReluDense.wi_0/wi_1/wo` | `T5ForConditionalGeneration` (encoder) |
| gpt_neox | `.layers.N.mlp.up_proj/down_proj` | `GPTNeoXForCausalLM` |

`config.json` is the source config with the MoE keys removed and
`intermediate_size` restored to the dense width; `model_type`/`architectures`
stay consistent with the tensors, because the converter dispatches on them.
Non-weight buffers (GPT-2/Falcon `.attn.bias` causal masks) are dropped with a
warning: transformers regenerates them and llama.cpp's converter rejects them.

Orientation is resolved per layer from the up/down shapes plus the config hidden
size, because HF stores Falcon/BERT/T5 projections as `nn.Linear` (`[I,H]`)
while older Conv1D-style checkpoints with the same names store `[H,I]`. The
resolved value is recorded in `dense2moe.mlp_orientation`, so the inverse write
cannot guess differently from the forward read.

### Asserting perplexity

`gguf-check` uses `llama-completion -no-cnv` for raw text (`llama-cli` enters a
chat REPL in b12777 and interleaves template markers with the output), keeps
`llama-perplexity`, and can now fail on drift:

```powershell
python -m dense2moe gguf-check --gguf .\gpt2.gguf --expect-ppl 29.4 --ppl-tol 0.02
```

Exit code is `1` when generation fails, PPL is not finite, or the measured PPL
is outside `--expect-ppl +/- --ppl-tol`. That is what makes a collapsed export a
real test of the surgery: a wrong inverse shows up as a PPL jump, not as a
"loaded fine".

### Why `--expert-scale`

Mixtral runtimes renormalise the router so the selected weights sum to 1. With an all-ones
router and `k == E` that is `1/E` per expert, so llama.cpp computes the *average* of the
experts while the conversion invariant is their *sum*. `--expert-scale auto` multiplies each
expert `w2` by `E` in float32 when `config.dense2moe.exact_reconstruction.holds` is true, and
does nothing otherwise:

```text
SmolLM2-135M-Instruct, E=4, k=4, ones router, f16 GGUF, ctx 128
  dense source GGUF                 PPL 19.1524
  converted, no --expert-scale      PPL 277679.75   (llama.cpp averages instead of summing)
  converted, --expert-scale auto    PPL 19.1520     (matches dense to f16 rounding)
```

Both converted files report `arch = llama`, `n_expert = 4`, `n_expert_used = 4`. Omitting the
flag keeps weights bit-identical to `convert`; pass it when the target engine normalises
router weights, which llama.cpp, HF `MixtralSparseMoeBlock` and vLLM all do.

### Environment

| variable | meaning |
| --- | --- |
| `DENSE2MOE_LLAMACPP` | existing llama.cpp bin dir (or `llama-cli` path), skips the download |
| `DENSE2MOE_GGUF_SCRATCH` | scratch root (default `%TEMP%/dense2moe-gguf`) |
| `DENSE2MOE_GGUF_SRC` | existing llama.cpp checkout with `convert_hf_to_gguf.py` |
| `DENSE2MOE_GGUF_PYTHON` | python.exe of a prepared venv, skips `uv` |
| `DENSE2MOE_GGUF_NO_NET` | `1` = never download; fail with the missing piece instead |

The export venv is described by `tools/dense2moe/requirements-gguf.txt` (written by `ensure_venv`, pinned to `gguf==0.19.0`, `transformers==5.24.1`, `torch==2.15.0` and the rest); `uv pip install -r` on that file recreates it without the exporter.

## Training (`train`) — recovering quality after `squeeze`

`oracle` measures the error floor and `fit` solves the router in closed form. Neither can
recover quality once `squeeze` cuts `k`: that needs gradients through the real expert
outputs. `train.py` is that step. It is **torch-only** (the rest of the package stays
numpy-only) and layer-local: training layer N reads one layer's experts plus cached hidden
states, never the whole model.

```powershell
# CPU torch (the only extra dependency)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 1. cheap: train only each layer's router against the dense teacher
python -m dense2moe.train --dir .\my_moe -k 2 --hidden-dir .\acts --layers all `
    --mode router --steps 300 --out router.pt --export-dir .\trained

# 2. unfreeze the experts, one layer at a time (8 GB friendly)
python -m dense2moe.train --dir .\my_moe -k 2 --hidden-dir .\acts --layers 0 `
    --mode experts --steps 500 --batch-size 1 --accum 8 --lr 5e-5 --export-dir .\trained

# 3. closed-form output scales first, then the router
python -m dense2moe.train --dir .\my_moe -k 2 --hidden-dir .\acts --mode router+scale
```

| mode | what trains | when |
| --- | --- | --- |
| `router` (default) | `mlp.gate.weight` (+ optional per-expert scales) | cheap pass after `squeeze`; experts frozen, any `k < E` |
| `router+scale` | output scales (LS warm start) then router | when the expert *mix* is slightly off, not the experts |
| `experts` | router + expert weights | real quality recovery; gradient accumulation, clipping, cosine LR |

Loss (all modes):

```
L = ce_weight * CE(q || softmax(logits))
  + l2_weight * ||y_hat - y_dense||^2 / ||y_dense||^2
  + lb_weight * E * sum_e f_e * P_e          # Switch-style load balance (1.0 uniform, ~E collapsed)
  + z_weight  * mean(logsumexp(logits)^2)     # z-loss, keeps logits from drifting
```

`q` is the expert-selection distribution from **greedy matching pursuit** over the real
expert outputs (pick the expert that removes most residual, repeat `k` times) — the cheap
cousin of `oracle`'s exhaustive `C(E,k)` search. `y_dense` is the dense teacher's FFN output,
reassembled from the experts exactly like `prove` does.

**The exact-reconstruction invariant is enforced.** At step 0 with `k = E` the model must
reproduce the dense FFN within `1e-5`; otherwise training refuses to start (pass
`--allow-nonidentity` to override). This is checked in float64 on a small slice, before the
first optimizer step, and covered by a test. It is what guarantees a `router` run cannot
silently start from a broken model.

Routing uses `--route-norm sum-k` by default: `w_e = softmax(top-k logits)_e * k`, so
`sum_e w_e = k`. At `k = E` with the converted all-ones router this is exactly 1.0 per
expert, which is the documented exact state. `--route-norm softmax` gives the HF Mixtral
convention (weights sum to 1) and is *not* exact at `k = E`.

### Data

* `--hidden-dir DIR` — per-layer `layerN.npy` / `layerN.npz` (key `h`), the same convention
  as `auto`. **Recommended**: these are real layer inputs.
* `--hidden FILE` — one array for the single layer being trained.
* `--tokens FILE.npy` — pre-tokenized ids, turned into hidden states with the checkpoint's
  embedding matrix. **Embedding proxy**: a token's input embedding stands in for the layer's
  MLP input, so it is a warm start / smoke test, not a substitute for cached activations
  (a warning is printed).
* `--text-corpus FILE.txt` — text -> ids with `tokenizer_lite.py`, a pure-Python
  `tokenizer.json` reader (BPE + Unigram, Metaspace/ByteLevel, added tokens). It ignores the
  normalizer and approximates the ByteLevel pre-tokenizer regex, so counts are close but not
  identical to the reference tokenizer; then the same embedding proxy applies. For exact
  work use `--tokens` produced by the real tokenizer.

### Outputs

`--out` (default `fmoe_train.pt`) is a `torch.save` checkpoint with model + optimizer state,
step, history and per-layer geometry, so `--resume` continues exactly and
`load_model_from_checkpoint()` rebuilds a model without the source directory.
`--export-dir DIR` writes `fmoe_trained.layerN.safetensors` — only the trained tensors,
under their original HF names — plus `fmoe_train.layerN.json` (mode, k, scales, route
convention). Per-expert scales are folded into `down_proj` (exact: it is the last linear
layer) so the runtime needs no extra convention. A trained router bias cannot be stored in
`mlp.gate.weight`; export drops it and says so. `--full` trains every layer jointly and
refuses when the estimated footprint exceeds `--max-bytes` (default 8 GiB), telling you to
use `--layers` instead.

## What the surgery does

For every layer `i` with intermediate width `I` and hidden width `H`:

| dense tensor | shape | becomes |
| --- | --- | --- |
| `model.layers.{i}.mlp.gate_proj.weight` (optional) | `[I, H]` | `mlp.experts.{e}.gate_proj.weight` `[I/E, H]` × E |
| `model.layers.{i}.mlp.up_proj.weight` | `[I, H]` | `mlp.experts.{e}.up_proj.weight` `[I/E, H]` × E |
| `model.layers.{i}.mlp.down_proj.weight` | `[H, I]` | `mlp.experts.{e}.down_proj.weight` `[H, I/E]` × E |
| *(none)* | | `mlp.gate.weight` (router) `[E, H]` |
| `.bias` on gate/up | `[I]` | per-expert `[I/E]` |
| `.bias` on down | `[H]` | **kept once**, unchanged name (see limitations) |

Everything else — attention, norms, embeddings, `lm_head` — is copied byte-for-byte.
`I` must be divisible by `E`; otherwise the tool refuses with the list of valid `E` values.

Output layout is the standard HF Mixtral layout (`model.layers.{i}.mlp.experts.{e}.*` +
`model.layers.{i}.mlp.gate.weight`), one or more `model-XXXXX-of-YYYYY.safetensors` shards,
`model.safetensors.index.json`, a rewritten `config.json`, and copied tokenizer sidecars.

`config.json` gets `num_local_experts=E`, `num_experts_per_tok=k`,
`architectures=["MixtralForCausalLM"]` (override with `--out-arch`), `intermediate_size = I/E`
(per-expert width — HF's Mixtral convention), plus a `dense2moe` block recording the source
model, `E`, `k`, grouping, seed, router mode/scale, the original dense `intermediate_size`,
whether exact reconstruction holds, and a UTC timestamp.

## Architecture adapters

`convert` recognises the MLP naming convention from the **tensor names** (config `model_type`
is only a cross-check: a contradiction prints a warning, tensor names win). `--arch auto`
(the default) detects it and prints the result; `--arch <name>` forces a convention.
`archmap.py` is a pure view/transform layer: it only transposes or splits rows, never rescales
or reorders values.

| `--arch` | tensor names | canonical mapping |
| --- | --- | --- |
| `llama` | `*.layers.N.mlp.{gate,up,down}_proj` | identity (swiglu) |
| `updown` | `*.layers.N.mlp.{up,down}_proj` | identity, activation from config |
| `phi3` | `*.layers.N.mlp.gate_up_proj` `[2I,H]` | split rows: `[:I]` gate, `[I:]` up |
| `gpt2` | `transformer.h.N.mlp.{c_fc,c_proj}` | Conv1D transpose: `[H,I]→up`, `[I,H]→down` |
| `falcon` | `*.mlp.{dense_h_to_4h,dense_4h_to_h}` | transpose both (also bloom) |
| `mpt` | `transformer.blocks.N.ffn.{up,down}_proj` | alias, no transpose |
| `bert` | `*.encoder.layer.N.{intermediate,output}.dense` | transpose both; encoder-only |
| `t5` | `*.block.N.layer.M.DenseReluDense.{wi_0,wi_1,wo}` | transpose all; gated GELU |

Dropped/renamed bias rules: gate/up biases are split with their weights; a down bias is written
once as `{base}.mlp.down_proj.bias` and must be added **after** the expert sum.
If two layers use different conventions, or one layer matches several, the conversion fails
with the offending layer indices instead of guessing. `python examples/probe_archs.py` builds a
synthetic checkpoint for each of the nine real-world conventions above and expects 9/9 PASS.

Limits: encoder-only checkpoints (BERT) have no causal-LM head; the tool converts their FFN
weights but does not add a head. The runtime artifact is still the Mixtral expert/router layout
(with the source base prefix, e.g. `transformer.h.0.mlp.experts.*`). Every stage-2 command
that reads a converted model (`verify`, `oracle`, `auto`, `place`, `pack`, `prove`) discovers
the layer base from the tensor names via `layers.py`, so it works regardless of which adapter
produced the checkpoint; `model.layers.N` is only the default llama-family shape. No GGUF
support.

## Why the sum of experts equals the dense FFN

SwiGLU FFN, with `act` applied element-wise to the intermediate vector:

```
FFN(h) = W_down · ( act(W_gate · h) ⊙ (W_up · h) )
```

`W_down` has `I` columns and `W_gate`/`W_up` have `I` rows. Pick **any** partition
`{S_1 … S_E}` of the `I` intermediate indices and let `W_down^e = W_down[:, S_e]`,
`W_gate^e = W_gate[S_e, :]`, `W_up^e = W_up[S_e, :]`. Because `act` and `⊙` are
element-wise, the sum over experts keeps every term exactly once:

```
Σ_e W_down^e · ( act(W_gate^e · h) ⊙ (W_up^e · h) )  =  FFN(h)
```

This holds for contiguous chunks, for a seeded random permutation, and for a
norm-sorted ordering — a permutation is still a partition. The tests prove it numerically
(`max abs diff < 1e-5` on float32, and also for BF16-preserved weights).

**Caveat that makes it exact:** the router must contribute weight `1.0` for every expert and
no softmax renormalisation may happen, and `k = E`. That is what
`--router-mode none` writes (an all-ones `[E, H]` router), and `--exact` is shorthand for
`--router-mode none` with `k = E`.

If you pass `--router-scale` together with `--router-mode none`, the value is ignored (with a
warning) because scaled weights would break the invariant. Real inference uses
`softmax` + top-k, so the converted model is *functionally similar*, not identical, unless
you use the ones-router configuration above — that configuration exists precisely so the
partition can be validated end-to-end.

### Grouping strategies

| `--grouping` | meaning | needs tensor data |
| --- | --- | --- |
| `contiguous` | expert `e` takes rows `[e·I/E, (e+1)·I/E)` | no |
| `norm` | sort intermediate units by the L2 norm of the matching `gate_proj` (else `up_proj`) row, then chunk; keeps "important" units spread across experts | yes (one extra read of one tensor per layer) |
| `random` | seeded permutation per layer (`--seed + layer`) | no |

All three are exact partitions. `--seed` makes `random` grouping and `random` router init
reproducible.

### Router modes

| `--router-mode` | tensor content |
| --- | --- |
| `uniform` (default) | constant `scale/E` (softmax over experts is uniform) |
| `random` | `scale · N(0, 1/√H)`, seeded |
| `importance` | per-expert mean of unit norms, normalised to mean 1, broadcast over `H`, times `scale` |
| `none` | exact ones (scale ignored) — the reconstruction-checking path |

Routers are always written as `float32` (`[E, H]`, `E·H` params per layer); they are tiny and
the safest thing to load.

## Parameter math (`estimate`)

```
attention   = L · ( H·d_q + 2·H·d_kv + d_q·H )      d_q = heads·head_dim, d_kv = kv_heads·head_dim
mlp         = L · 3·H·I        (swiglu; 2·H·I for up/down-only MLPs)
embeddings  = V·H              (+ V·H for lm_head when tie_word_embeddings is false)
norms       = (2·L + 1)·H
router      = L·E·H
```

MoE conversion does not change any of the first four. Therefore:

```
total   = attention + mlp + embeddings + norms            (invariant, + router)
active  = attention + embeddings + norms + router + (k/E)·mlp
```

**The floor is the dense remainder.** As `k/E → 0`, `active → attention + embeddings + norms`.
If the target active count is below that, no `E`/`k` can reach it; `estimate` says so and
prints the floor (best case `k=1` at the largest usable `E`). If *attention alone* exceeds the
target, no MoE surgery can help at all: attention must be sparsified or factorized
(GQA/MQA, low-rank, block-sparse) before the target becomes reachable.

### Worked example: the 27B-ish Llama config

`examples/27b/config.json`: hidden 5120, 64 layers, intermediate 13824, 40 heads, 8 KV heads,
vocab 256000, untied.

| bucket | params |
| --- | --- |
| attention | 62,914,560 × 64 = **4,026,531,840** (19.90%) |
| mlp | 212,336,640 × 64 = **13,589,544,960** (67.15%) |
| embeddings | 256000·5120·2 = **2,621,440,000** (12.95%) |
| norms | 129·5120 = **660,480** |
| **total** | **20,238,177,280** (20.24 B) |
| dense remainder | **6,648,632,320** (6.65 B) |

`--target-active 3B` → **unreachable**: attention alone is 4.03 B, and the dense remainder is
6.65 B. Best `k=1` floor at `E=64` is 6,881,940,480 (6.88 B). To hit 3 B you would need to
sparsify attention *and* embeddings — out of scope for this tool, and `estimate` says so
instead of pretending.

`--target-total 27B` is also unreachable, for a different reason: total parameters are
invariant under MoE conversion. `estimate` reports the multiplier you would need
(≈1.33×, e.g. intermediate_size ≈18,432 or ≈85 layers) rather than inventing a number.

## Streaming and output safety

* One input tensor and one output shard buffer are live at a time; input tensors are read
  with `seek`/`read` from their own shard (no mmap of the whole model).
* Output shards are packed greedily to `--shard-size-mb` (default 1024) and renamed at the
  end so `model-XXXXX-of-YYYYY` always states the true shard count.
* `--out` must be new or empty. With `--force`, existing `*.safetensors`/`*.json` in the
  output directory are deleted (and reported) before writing; nothing else is touched.
* `--dtype preserve` (default) keeps each tensor's source dtype (`F32`, `F16`, `BF16`).
  BF16 is decoded to float32 for slicing and re-encoded with round-to-nearest-even, so
  splitting is bit-exact for bf16-representable values and never silently widens the file.
* `--dry-run` computes the plan, geometry, and output size without writing.
* Progress lines (`[dense2moe] ...` and `[warn] ...`) go to **stderr**, so stdout stays
  machine-parseable; `DENSE2MOE_QUIET=1` silences them.

## `verify`

Reads only safetensors headers (fast on huge models) and checks:

* every layer has `E` experts with consistent `[I/E, H]` / `[H, I/E]` shapes, gates optional;
* a router per layer with shape `[E, H]`;
* no leftover dense `mlp.up_proj` / `gate_proj` / `down_proj` weights;
* non-MLP tensors (names + shapes + param count) identical to `--source`;
* total params preserved excluding routers, and MLP capacity preserved per layer;
* `config.intermediate_size` matches the tensors;
* active-param math: `dense + (k/E)·mlp + router`, printed with a percentage of total.

Exit code is `0` on pass, `1` on failure, `2` on usage/config errors.

## Tests

```powershell
cd C:\Users\rinde\.openclaw\workspace
python -m unittest discover -s tools\dense2moe\tests -v
```

279 tests (27 stage 1 + 24 stage 2 + 16 auto + 27 place + 18 train + 8 gguf
+ 10 archmap + 10 bases + 95 export modes + 13 co-activation + 2 group order
+ 15 quant plan + 14 run plan), about 35 s without checkpoints and ~4 min with
the real-checkpoint end-to-end runs. Covered: tensor
names/shapes/param
conservation; exact expert-sum reconstruction for gate and up/down-only MLPs;
contiguous/norm/random grouping; BF16 preservation; MLP biases; multi-shard input and
multi-shard output with a valid index; refusal to overwrite, to divide `I` unevenly, and to
re-convert an already-MoE model; safetensors interop in both directions (with the official
package, when installed); all four router modes and seed reproducibility; budget math and the
27B/3B verdicts; CLI `estimate`/`plan` behaviour.

Stage 2: `refmlp` vs hand-computed swiglu / up-down-GELU and the partition invariant;
`oracle` exact at k=E, monotone degradation, counts sum to N·k; router val accuracy above
chance; squeeze curve monotonicity, JSON and auto-pick; allocation within budget, tail cut
first, drop only with the flag; 2/3/4/6/8-bit pack round-trip within bound; `prove` on
`examples/tiny_moe`; smoke tests for the seven stage-2 CLI commands.

`auto`: layer discovery; a global budget respected exactly with non-zero utilisation;
smaller budget never beating a larger one; the plan loading through `pack.load_plan`
and `pack --plan` reproducing the bits in `quant_manifest.json`; the `--auto-k` knee
never exceeding `E` and cutting active bytes on a skewed model; missing hidden files
failing unless `--allow-synthetic` (which warns); `dequant-check` returning PASS on
the packed plan.

`place`: capacities never exceeded (including a zero-VRAM run and `--reserve-vram`);
the hottest expert landing in VRAM and the coldest in SSD on the skewed fixture;
more VRAM never raising the ms/token estimate; the k-hot estimate strictly below the
all-experts one; `--plan-in` widths reproduced byte-for-byte against `quant`'s own
packed sizes; `--joint` respecting `--max-distortion`, being deterministic and
refusing an infeasible cap with a clear message; `8GB`/`64GB`/`1.2TB` parsing, the
`--hardware auto` fallback path, and the `place` CLI writing a `fmoe-place-v1` plan.

Conversion progress goes to stderr; set `DENSE2MOE_QUIET=1` to silence it (the tests do).

`gguf`: Mixtral renames and config; expert/attention tensors bit-identical after the
rewrite; non-Mixtral attention refused by name; `--drop-shared-bias` required explicitly;
`--expert-scale` touching only `w2`; `auto` scale following the config flag. The last test
converts a synthetic tiny model all the way to GGUF and runs llama-completion +
llama-perplexity; it skips with the exact missing piece (binary / converter source / venv)
or can fetch them with `DENSE2MOE_TEST_DOWNLOAD=1`.

`export modes` (`tests/test_export_modes.py`, 95 tests): the capability matrix covers
every adapter and only llama claims `moe_gguf`; `--mode auto` returns `moe` + a reason for
llama and `collapsed` + a reason for all eight families; `--mode moe` on gpt2 fails with
the family, the reason and the matrix; convert -> collapse is **bit-exact** (max abs diff
exactly 0.0) for llama/gpt2/t5 under contiguous, random and norm grouping and F32/F16/BF16,
and for updown/phi3/falcon/mpt/bert under contiguous/random; the collapsed config has the
source `model_type`/`architectures` and no MoE keys; Conv1D orientation, fused
`gate_up_proj` and T5 encoder/decoder counts survive the round trip; `norm` grouping
without a recorded permutation refuses with the fix and succeeds with `--source`; the
gpt2/falcon `n_ff = 4*H` guard fires; build-pin parsing, archive CRC checks, the pinned
requirements file and `--expect-ppl` drift all have direct tests. End-to-end tests (real GPT-2, bloom-560m on the falcon adapter, tiny falcon,
Qwen2.5-0.5B collapsed, Qwen3-0.6B as `qwen3moe`, and a synthetic
DeepSeek-LLM-shaped MQA checkpoint exported as `arch=llama` with `n_expert=E`) convert
-> export -> generate -> measure PPL, and skip with the exact missing piece: binary, converter source, venv,
checkpoint (`DENSE2MOE_TEST_GPT2_DIR` / `_BLOOM_DIR` / `_FALCON_DIR`), or a checkpoint
tokenizer llama.cpp refuses (`BPE pre-tokenizer`), which is named as a checkpoint
limitation rather than an export bug.

## Limitations / known gaps

* **MLP naming** — nine conventions are recognised (`archmap`): llama/qwen/mistral/gemma,
  up+down, phi3 fused, gpt2 Conv1D, falcon/bloom, mpt, bert, t5. Everything else (OPT
  `fc1/fc2`, custom fusions, MoE sources) is rejected with the names it saw, never guessed.
  Falcon/BERT/T5 accept either matrix orientation (`nn.Linear` `[I,H]` or Conv1D `[H,I]`);
  the resolved one is recorded per layer so the inverse export cannot disagree.
* **`down_proj.bias`** cannot be split additively: `Σ_e (… + b_down) = E·b_down`. It is kept
  once at its original name (and warned about), so a MoE forward pass must add it **once**
  after the expert sum, not per expert. Mixtral itself has no MLP biases, so this is rare.
* **Uneven layers** — all layers must share one `(I, H)` geometry; per-layer expert counts are
  not supported.
* **`train` is layer-local, not end-to-end.** It trains MLP layers on cached inputs; it does
  not run attention, so no gradient crosses a layer boundary and there is no distributed or
expert-parallel training, no flash-attention, and no AMP on CPU. `--full` shares one
optimizer across layers but still trains each layer on its own activations. Router mode costs
one dense-equivalent forward per batch (all E experts, no grad); CPU throughput on real
layers is small. The tokenizer is best-effort (see the training section) and the embedding
proxy is not a substitute for cached activations.
* **Stage 1 is not a training tool.** Stage 1 has no auxiliary load-balancing loss and no
  expert-parallel sharding. `importance`/`norm` only reorder existing units — they do not
  make the randomly initialised router good, which is why `fit`, `squeeze` and `train` exist.
* **`auto` is greedy, not an exact global optimum.** Water-filling stops at the first
  upgrade that does not fit the remaining budget (so a cheaper lower-ratio upgrade is
  not substituted), and distortion is measured per expert while ignoring interactions.
  The per-layer commands still analyse one layer at a time; real hidden states must be
  supplied as `.npy`/`.npz`, the synthetic fallback is a property of the weights.
* **`auto` needs a real oracle sweep.** Exhaustive `C(E,k)` is infeasible for large `E`
  and mid-range `k`; `--max-subsets` applies, infeasible `k` are skipped under
  `--auto-k`, and a fixed `--top-k` outside the guard fails with the count.
* **`place` is a model, not a measurement.** It assumes one read of `bytes_e` per
  token at a constant per-tier bandwidth: no latency, no overlap, no cache, no
  attention/embedding traffic, no PCIe contention, and no co-occurrence modelling of
  *which* k experts fire together (a token that fires two hot experts costs more than
  the expectation suggests). The greedy is not an exact optimum, and the runtime must
  honour the emitted per-tensor `bits`/`tier` for the numbers to mean anything. The
  dense remainder (attention/embeddings) is not planned - use `--reserve-vram`.
  The requested `freq/bytes` ordering is a heuristic: the fractional LP for this
  exact objective orders by `freq` alone, so with unequal expert sizes (`--plan-in`)
  the fill can be slightly suboptimal.
* **Fitted router bias is not model-storable.** Mixtral's `mlp.gate.weight` is `[E,H]`; fmoe
  keeps `(W, b)` for analysis, but writing the bias back is not implemented.
* **`pack` without `--plan` uses one bit width for all experts.** With `--plan`
  (`allocate --plan-out` or `auto --plan-out`) the per-expert widths are used, but the
  quantizer is still affine int only: trellis / TCQ / block formats are not implemented.
* **Total params never change.** If you need fewer parameters, this tool is the wrong one.
* Numeric exactness is proven for float32 and BF16 with `--router-mode none`, `k=E`; with
  softmax routing the MoE is only approximately equivalent by design.

* **MoE GGUFs exist for llama-family, Qwen2/Qwen3 and DeepSeek-LLM.** Those are the
  graphs llama.cpp implements in this build. GPT-2, Falcon/Bloom, MPT, BERT, T5, Phi-3,
  GPT-NeoX and Gemma have dense-only graphs, so `--mode moe` is refused for them (with the
  family, the reason and the matrix) and `--mode auto` exports the collapsed dense model
  instead. That file *is* the source model, but it is a dense model: the MoE structure
  exists only on disk in the converted directory, not in a runtime that lacks the graph.
* **Gemma cannot be relabelled as a Gemma MoE.** `gemma3moe` does not exist upstream (it is
  the third-party tardellirs patch). llama.cpp does have expert tensor slots in its
  `gemma4` converter (`experts.down_proj` + `router.proj`), but gemma4 needs its own
  `layer_types`, KV sharing, tokenizer and per-layer input embeddings, so a gemma3 dense
  checkpoint is not a drop-in and is exported collapsed instead.
* **DeepSeek-V2/V3 cannot be exported as MoE at all.** MLA attention
  (`q_a_proj`/`kv_a_proj_with_mqa` + fine-grained shared experts) has no Mixtral/Qwen slot,
  and a dense DeepSeek-LLM checkpoint has none of those tensors, so only the dense
  DeepSeek-LLM layout (arch=llama) is meaningful.
* **Collapsed GGUF is convertible but not always runnable.** BERT has no causal-LM head in
  llama.cpp (embeddings only) and T5 only has an encoder path (no decoder/perplexity), so
  for those two families the export stops at "builds and loads", which the capability
  matrix states. A checkpoint whose tokenizer is a synthetic BPE (some `hf-internal-testing`
  fixtures) is refused by the converter before export; the error names the tokenizer.
  The packed `U8` artifact from `pack` is not GGUF either - use `export-gguf`.
* **`norm` grouping cannot be collapsed without the record.** The permutation depends on the
  source gate/up norms, which the split destroys. `convert` now records it in
  `config.dense2moe.grouping_perm`; for a directory written by an older version pass
  `--source <dense checkpoint>` so it can be recomputed exactly, or re-convert.
* **Router normalisation is runtime-dependent.** `convert`'s invariant is "sum of experts ==
  dense FFN" with an all-ones router. HF Mixtral, vLLM and llama.cpp renormalise router
  weights, which turns that sum into an average; `export-gguf --expert-scale auto` compensates
  by scaling `w2` by `E`. A k < E model cannot be made exact this way - it is a genuinely
  different network, so check perplexity before shipping one.

## License

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 SenkanDaisuki.

Third-party: the GGUF export path drives llama.cpp's own `convert_hf_to_gguf.py`
(MIT) rather than vendoring it, so no upstream code is copied into this tree.
The trellis (TCQ) and affine quantisers in `tcq.py` / `quant.py` are implemented
here; their design follows QTIP (Tseng et al., 2024) and the Gyro/QTIP family of
formats. Format names are used descriptively, not as claims of compatibility.

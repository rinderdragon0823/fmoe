# Launch kit — fmoe / 強制MoE変換器

Draft material for the public post. Every number here was measured on this
machine and is reproducible with the commands listed at the bottom. Anything
not measured is marked as such and must not be quoted as a result.

---

## 1. One-line pitch

**JP**
> denseモデルをMoEに変換して、llama.cppで**perplexityが一致**することを示しました。モデル系統を選びません。サイズは変えずに、エキスパートごとのビット幅と置き場所（VRAM/RAM/SSD）まで最適化します。

**EN**
> Convert a dense model to MoE and prove it in llama.cpp: same perplexity, same total size. Then allocate bits per expert and plan where each expert lives (VRAM/RAM/SSD) for an 8 GB GPU.

Keep the two halves separate. The GGUF path does not carry per-expert bit
widths (llama.cpp stores experts as one 3D tensor), so do **not** merge these
into a single claim.

What *does* survive into GGUF is a tensor-level split. `python -m dense2moe.quant_plan`
turns an allocation plan into `llama-quantize --tensor-type` arguments, so
attention/embeddings can stay at Q8_0 while the expert tensors drop to Q2_K/Q4_K_M.
It prints exactly which experts were over- or under-provisioned by the collapse,
because one shared tensor cannot honour per-expert widths. Use `--policy max` to
avoid starving any expert, `min` for the smallest file (and read the warnings).

---

## 2. Verified numbers

Source model: `HuggingFaceTB/SmolLM2-135M-Instruct` (30 layers, H=576, I=1536).
llama.cpp build 12777, commit caea914e9.

### Perplexity (ctx 128, identical corpus)

| model | PPL |
|---|---|
| dense GGUF (source) | 19.1524 ± 2.818 |
| converted, k=E, `--expert-scale auto` | **19.1520 ± 2.818** |
| converted, k=E, no scaling | 277679.7526 |
| converted, k=2, no scaling | 202575.8911 |
| converted, Q4_K_M | 20.0082 |
| gpt2 family, collapsed round-trip | 27.5163 (dense 27.5163) |
| bloom family, collapsed round-trip | 25.9544 (dense 25.9544) |

The dense-vs-converted match is the whole point: it shows the surgery is
numerically lossless, not merely "it ran".

### Throughput (RTX 4060 Ti 8 GB, Vulkan build, `-ngl 99`, `-p 128 -n 64`)

| model | pp128 t/s | tg64 t/s |
|---|---|---|
| dense f16 | 8774.5 ± 164.5 | 297.4 ± 93.0 |
| MoE k=E f16 | 22050.4 ± 714.9 | 416.6 ± 4.1 |
| MoE Q4_K_M | 1955.5 ± 485.6 | 306.1 ± 220.9 |

135M-scale numbers. They prove the pipeline, not 27B performance. The large
pp spread means these are not a controlled comparison; quote tg only, with the
error bars.

### Why `--expert-scale` exists

Mixtral-style runtimes renormalise router weights so the selected weights sum
to 1. With an all-ones router at k=E that becomes 1/E per expert, so llama.cpp
computes the *average* of the experts, while the conversion invariant is their
*sum*. `--expert-scale auto` multiplies each expert's `w2` by E in float32 only
when the config records that exact reconstruction holds. Without it the model
is destroyed (PPL 277679). k<E cannot be made exact this way — it is a
different network, which is what `gguf-check --expect-ppl` is for.

---

## 3. Capability matrix (as exported)

| family | true MoE GGUF | collapsed GGUF | reason |
|---|---|---|---|
| llama / mistral / smollm | yes | yes | llama.cpp has the MoE graph |
| qwen2 / qwen3 | yes | yes | qwen2moe / qwen3moe |
| deepseek (dense) | yes | yes | llama graph + expert metadata (no MLA) |
| gemma | no | yes | no Gemma MoE arch upstream |
| gpt2 / falcon / mpt / bert / t5 | no | yes | llama.cpp has no MoE graph for these |

Verify with `python -m dense2moe export-gguf --matrix` rather than trusting this
table; it is generated from the code.

---

## 4. Competitor comparison

| tool | approach | total params | training | lossless proof | families | runs in llama.cpp |
|---|---|---|---|---|---|---|
| **fmoe** | split one FFN | unchanged | not required | k=E exact, PPL-verified | 9 adapters | yes (moe or collapsed) |
| llm2moe | copy FFN ×N | ×N | required | identity at init + verify | HF Llama-likes | not bundled |
| gemma3moe-builder | copy FFN ×N | ×N | optional | copy-init | Gemma-3-270m | yes (custom arch) |
| mergekit-moe | merge N models | summed | none | none (different models) | Mistral/Llama | yes |

Positioning: the others **add capacity**. This one **keeps the size and removes
activation**, then plans memory placement. Different product, not a worse one.

---

## 5. X thread draft

1/ denseをMoEに変換するツールを書きました。売りは「動いた」ではなく「元と一致した」こと。SmolLM2-135Mで perplexity 19.1524 → 19.1520。llama.cppで実測です。

2/ 仕組みは単純で、FFNの中間次元をE分割するだけ。分割は中間ニューロンの集合の分割なので、全エキスパートの和は元のFFNと厳密に一致します。だからk=Eなら無損失。ここを保証として出せるのが違いです。

3/ ただし罠がありました。llama.cppはルーターの重みを合計1に正規化する。k=Eで全部1.0を渡すと「平均」を計算してしまい、PPLが277679まで壊れる。`--expert-scale auto` でw2をE倍して解決。

4/ 変換できる系統は9つ。Llama/Qwen/Mistral/Gemma系に加えて、GPT-2のConv1D転置、Phi-3の融合gate_up、Falcon、MPT、BERT、T5まで吸収します。名前が通るだけでは信用できないので、転置・分割は配列の完全一致で検証しています。

5/ GGUFは全部出せます。ただし正直に言うと、MoEとして動くのはllama.cppにMoEグラフがある系統だけ。それ以外はエキスパートを結合して元のdenseに戻して書き出します。これも「変換が壊れてない」検証になります。

6/ その先が本来の目的で、8GBのGPUに27B級を載せるために「エキスパートごとのビット幅」と「VRAM/RAM/SSDの置き場所」を実測ベースで決めます。ただしこれは独自形式の話で、GGUFの量子化とは別物です。混ぜて語ると後で突っ込まれます。

7/ まだ足りないものも書いておきます。実モデルは135Mまでしか通してない。学習は層ローカル。GGUFにper-expertビットは載らない。数字は全部再現可能なコマンド付きで置いてあります。

Post the limitations **in the thread**, not in a reply after being challenged.

---

## 6. Before posting checklist

- [ ] `python -m unittest discover -s tools\dense2moe\tests` green
- [ ] `export-gguf --matrix` matches the table above
- [ ] README's numbers match this file (single source of truth)
- [ ] Repo name and one-line description set
- [ ] LICENSE present, third-party notices (llama.cpp MIT, upstream converters)
- [ ] `--expert-scale auto` documented where a first-time user will see it
- [ ] No claim about per-expert bits inside GGUF

---

## 7. Reproduction commands

```powershell
# tests
python -m unittest discover -s tools\dense2moe\tests

# convert + export + verify a small model
python -m dense2moe convert --src .\smollm2-135m --out .\smollm-moe -E 4 -k 4
python -m dense2moe export-gguf --dir .\smollm-moe --out .\smollm-moe.gguf --mode moe --expert-scale auto
python -m dense2moe gguf-check --gguf .\smollm-moe.gguf --ref .\smollm-base.gguf --corpus .\corpus.txt --expect-ppl 19.15
```

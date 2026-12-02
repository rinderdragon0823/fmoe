# fmoe

Python パッケージ名は dense2moe で、プロジェクト名は fmoe です。

**dense** な HuggingFace transformer チェックポイントを **Mixtral 形式の Mixture-of-Experts**
チェックポイントに変換します。総パラメータ数は同じまま、トークンごとに `E` 個中 `k` 個の expert だけが有効になります。

変換系のコマンドは純粋な Python + numpy で動きます（torch も transformers も不要）。
ネットワークアクセスは **GGUF エクスポート**（llama.cpp の変換器／バイナリを GitHub から取得する場合）だけです。
シャーディングされた safetensors はテンソル単位でストリーミングするため、100 GB のチェックポイントも限られたメモリで変換できます。
(sparse 蒸留 `distill-sparse`・`fold`・`forward` などの学習/評価系のコマンドと、任意の学習ループ `train.py` は torch が必要です。)

```
fmoe/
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
├── forward.py             # dense/MoE forward (torch); teacher logits for distillation
├── fold.py                # fold E experts into K (activation-aware, training-free)
├── distill.py             # batched dense-teacher distillation helpers
├── distill_moe.py         # sparse k<E router + expert distillation (KD/CE/load-balance)
├── distill_seq.py         # sequential layer-wise distillation
├── train_e2e.py           # end-to-end torch training driver
├── patch_apply.py         # merge fmoe_trained.* tensors back into a checkpoint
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
    ├── test_train.py      # torch training: identity, router/expert runs, reload
    ├── test_forward.py    # dense/MoE forward vs numpy reference
    ├── test_fold.py       # fold + distributed fold behaviour
    └── test_distill.py    # distill helpers + teacher logits dispatch
```

## インストール / 実行

```powershell
# from the repo root (the directory that contains the `dense2moe/` package)
cd fmoe
python -m dense2moe --help
```

必要なものは Python 3.10+ と numpy です。`safetensors` は**任意**で、ここで書き出したファイルが
仕様に準拠しているかを相互運用テストで照合するときにだけ使います。それ以外はすべて
`st_io.py` 内蔵のリーダー/ライターを使います。

## クイックスタート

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

ランダムな toy モデルでのデモ:

```powershell
python examples\make_tiny_dense.py examples\tiny
python -m dense2moe convert --src examples\tiny --out examples\tiny_moe `
    --experts 4 --top-k 2 --grouping norm
python -m dense2moe verify --dir examples\tiny_moe --source examples\tiny
```

## Stage 2: 強制MoE変換器 / fmoe

Stage 1 は分割が厳密であることを証明します。Stage 2（`fmoe`）はその厳密な分割を
基準点として扱い、そこから**絞り込み**ます。学習なしで router を適合させ、`k` を掃引し、
ビット予算を最も痛みの少ない場所に配分し、結果を manifest 付きでパックします。詳細な根拠は
`DESIGN.md`（日本語）を参照してください。

```powershell
# exact-reconstruction check (sum of all E experts vs dense FFN; optional --source)
python -m dense2moe prove --dir examples\tiny_moe --source examples\tiny

# best possible k-subset per token (exhaustive C(E,k)); k=E is exact
python -m dense2moe oracle --dir examples\tiny_moe --tokens 128 -k 2

# training-free router: closed-form ridge on cached hidden states
python -m dense2moe fit --dir examples\tiny_moe --tokens 256 -k 1 --out router.npz

# continuous k dial: oracle error, router error, active bytes/token, active params
python -m dense2moe squeeze --dir examples\tiny_moe --tokens 64 --bits 4 `
    --target-active 24576 --out curve.json

# sensitivity x frequency bit allocation under a byte budget
python -m dense2moe allocate --dir examples\tiny_moe --tokens 128 -k 2 `
    --budget-bytes 30000

# pack 4-bit expert tensors + manifest, then verify the round-trip
python -m dense2moe pack --dir examples\tiny_moe --out .\tiny_q4 --bits 4
python -m dense2moe dequant-check --dir .\tiny_q4 --ref examples\tiny_moe

# whole model in one shot: discover layers, one global byte budget, one plan
python -m dense2moe auto --dir .\my_moe --hidden-dir .\acts --budget-bytes 12GB `
    --auto-k --plan-out plan.json

# reproduce exactly those bits, then prove the round-trip
python -m dense2moe pack --dir .\my_moe --out .\my_moe_q --plan plan.json
python -m dense2moe dequant-check --dir .\my_moe_q --ref .\my_moe
```

`--hidden h.npy`（または `h` 配列を持つ `.npz`）は、実際にキャッシュした活性値 `[N, H]` を入力します。
指定しない場合は `--tokens` 個の合成正規乱数ベクトルが使われるため、その数値はコーパスの性質ではなく
そのレイヤの重みの性質として扱ってください。

各コマンドが答えること:

| command | question |
| --- | --- |
| `prove` | すべての expert の和は依然として dense FFN と等しいか（最大絶対差） |
| `oracle` | *達成可能な最良*の k-of-E 誤差下限はいくらか、それはどの expert か |
| `fit` | 単一の `[E,H]` 線形 router がその部分集合をどれだけ再現できるか |
| `squeeze` | 各 k で、oracle/router 誤差とトークンあたり有効バイト数・有効パラメータ数の関係 |
| `allocate` | バイト予算のもとで、どの expert に {8,6,4,3,2} の何ビットを割り当てるか |
| `auto` | 同じことを全レイヤについて一度に、単一のグローバル予算で |
| `place` | どの expert が VRAM に常駐し、どれが PCIe 経由で RAM から、どれが SSD から流れるか |
| `pack` | 誤差上限内で逆量子化できる uint8 ビットパック成果物を書き出す |

**ファイルのバイト数と有効バイト数。** `k` はチェックポイントのサイズを変えません。変わるのは
トークンあたりに触れるバイト数 `sum_e freq_e * bytes_e`（`sum_e freq_e = k`）です。`allocate` は
両方を表示し、`squeeze --budget-bytes` はファイルではなく有効パスを予算対象にします。

`pack` は Mixtral のテンソル名を維持します。expert の `*.weight` はパック済みコードの
フラットな `U8` ブロブになり、`<name>.scale` / `<name>.zero`（`F32`）が付随します。`quant_manifest.json`
にはビット数、グループサイズ、元の形状、パック後のバイト数、往復の誤差上限が記録されます。
llama.cpp が実際にロードできるファイルについては [GGUF export](#gguf-export-llamacpp) を参照してください。パックされた
`U8` 成果物は GGUF ではなく、llama.cpp ではロードできません。

### モデル全体の `auto`

`allocate`/`squeeze` は 1 レイヤを解析します。`auto` はレイヤごとの手作業をなくします:

1. **discover**: `mlp.experts.{e}.*` テンソルを持つレイヤをすべて（ヘッダーのみで）検出し、
   何個見つけたかを報告します。
2. **hidden states** は `--hidden-dir` から取得し、レイヤごとに 1 ファイルとします
   （`layer{N}.npy`、またはキー `h` か最初のキーを持つ `layer{N}.npz`）。ファイルがない場合は
   ハードエラーです。`--allow-synthetic` を指定した場合だけ、シード付きの正規乱数サンプルが使われ、
   **これらはコーパスの統計量ではない旨の警告**が出ます。
3. **レイヤごと**: 頻度ベクトルは oracle 割り当て（`oracle.py`）、
   `D_e(b)` / `bytes_e(b)` は `allocate.distortion_table` で求めます。
4. **単一のグローバルな water-filling** を、すべての `(layer, expert, bits)` 候補に対して
   1 つの `--budget-bytes`（`12GB`、`12GiB`、`512M`、`1.5e9` を受け付け）のもとで行います。各 expert は
   許される最小のビット幅から始まり、各ステップでは追加バイトあたりの
   `freq_e·(D_e(b_old)−D_e(b_new))` が最良のアップグレードを購入します。次に良い
   アップグレードが収まらなくなった時点で停止します。これはレイヤごとの比例配分ではなく、レイヤ横断です。
5. **`--auto-k`** は固定値の代わりにレイヤごとに `k` を選びます。正確な規則は次のとおりです。
   `g_k = (err(k−1) − err(k)) / (active_bytes(k) − active_bytes(k−1))` で、有効バイトは
   4 ビット選択時の値で評価します。全 `g_k` のモデル全体の中央値がしきい値となり、
   各レイヤは `g_k >= median` を満たす**最大**の `k` を採用します。`--auto-k` 指定時は `--top-k`
   は無視されます。
6. **`--plan-out`**（既定は `fmoe_auto_plan.json`）は
   `{"layers": [{"layer", "E", "k", "rows": [{"expert", "freq", "bits", ...}]}]}` を書き出します。
   これは `pack.load_plan` がそのまま受け付ける形式なので、`pack --plan` で同じビットを再現できます。
7. **`--pack-out DIR`** を指定すると、その plan をパックし、`--dir` に対して `dequant_check` を実行して
   最悪のテンソルとともに `PASS`/`FAIL` を表示します（FAIL 時は終了コード 1）。

表には**ファイルのバイト数**（チェックポイントサイズ）と**トークンあたりの有効バイト数**
（`Σ freq_e·bytes_e`、実際に触れる帯域幅で、`Σ freq_e = k`）が別々に表示され、
さらにレイヤごとのビットヒストグラムも出ます。`--json` はサマリ全体をダンプします。
貪欲なアップグレード順序は予算に依存しないため、予算を増やすと常に
同じプレフィックスが延長され、重み付き歪みは予算に対して単調非増加になります。

### メモリ階層への配置（`place`）

`auto` は各 expert が**何ビット**になるかを決めます。`place` は**バイトがどこに住むか**を決めます。
これは Strata 風プランのもう半分です。`k << E` ではトークンごとに触れる expert はわずかなので、
27B 級の MoE はホットな expert を GPU に常駐させ、残りを PCIe 経由で RAM からストリーミングし、
末尾は SSD に置けます。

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

コストモデルは明示すると次のとおりです:

```
expected_ms_per_token = 1e3 * sum_e freq_e * bytes_e / bw(tier_e)
```

ここで `freq_e` は `auto` が使うのと同じ oracle の top-k 割り当て（`sum_e freq_e = k`）から、
`bytes_e` は `pack` の式（`ceil(numel*bits/8)` のコードバイト + グループあたり 8 B、
bias は生の f32）で計算します。階層は VRAM（`--vram-bw`）、PCIe リンク経由で到達する RAM
（実効帯域 `min(--ram-bw, --pcie-bw)`）、SSD（`--ssd-bw`）です。容量は
`8GB` / `64GB` / `1.2TB`（10 進）または `GiB`（2 進）を `auto.parse_bytes` 経由で受け付けます。

**2 つの見積もりが常に表示され**、片方がもう片方の代わりになることはありません。*k-hot*
（トークンが実際に触れるバイト数、`sum freq_e = k`）と *all-experts-hit*（全 expert を
1 回ずつ読む悲観的な上限）です。各階層についても expert 数、バイト数、デコード作業の
割合、ms/token が出ます。

`--hardware auto` は総 RAM（Win32 `GlobalMemoryStatusEx`、`/proc/meminfo`、
または `sysconf`）と NVIDIA VRAM（`nvidia-smi`）を調べ、検出結果を表示します。
検出に失敗した場合はドキュメント記載の既定値（VRAM 8 GB、RAM 64 GB）にフォールバックし、
その旨を表示します。`--reserve-vram` は dense の残り（attention/embeddings。このプランナは
モデル化していません）の分を VRAM 予算から差し引きます。

割り当ては**fractional-knapsack の貪欲法**であり、厳密な最適解ではありません。expert は
`freq_e / bytes_e` で並べられ、まだ収まるなら VRAM、次に RAM、次に SSD へと配置され、
表にはその注意書きが結果とともに表示されます。`--joint` は全 expert を許される最大ビット幅から
始め、`--max-distortion`（既定は `--plan-in`/uniform `--bits` のベースライン歪み。`allocate` と同じ
`D_e(b)` 表）を、ミリ秒を最も稼ぐビットダウングレードに費やし、各ステップ後に階層分割を
再計算します。歩いた Pareto フロンティアを表示し、最大ビット幅でも上限を満たせない場合は
理由を付けて拒否します。

`--out`（既定は `fmoe_place.json`）は `fmoe-place-v1` を書き出します:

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

テンソルごとの `bits`/`tier`/`bytes` エントリがランタイムに必要な情報で、`hardware`
ブロックには使用した全容量と帯域が記録されるため、プランを再現できます。

`examples/place_27b_estimate.py` は同じサイズ計算/割り当て関数を公開されている 27B の
形状に対して実行します（チェックポイント不要）。これは実測ではなく
例示です:

```powershell
python examples\place_27b_estimate.py
```

## GGUF エクスポート（llama.cpp）

`convert` は Mixtral 形式の MoE を書き出しますが、テンソル名は*独自*のもの
（`mlp.experts.E.gate_proj.weight`）で、元レイヤのプレフィックスが付きます。llama.cpp はそれを読めないため、
フォーマットを再実装する代わりに問題を上流に渡す 3 つのコマンドがあります:

```powershell
# 1. converted dir -> canonical HF-Mixtral layout (renames only, streamed)
python -m dense2moe export-mixtral --dir .\my_moe --out .\my_moe_hf --expert-scale auto

# 2. that directory -> GGUF via llama.cpp's own convert_hf_to_gguf.py
python -m dense2moe export-gguf --dir .\my_moe --out .\my_moe.gguf --expert-scale auto

# 3. prove it runs: llama-completion generation + llama-perplexity
python -m dense2moe gguf-check --gguf .\my_moe.gguf --prompt "hello" --n-predict 4
```

### 2 つのエクスポートモードと、実際に可能なこと

llama.cpp には Llama/Mistral ファミリ（`block_sparse_moe`）、Qwen3 / Qwen3-Next（`LLM_ARCH_QWEN3MOE`）、
そして Llama 形状の DeepSeek-LLM 向けの MoE グラフがあります。GPT-2、Falcon/Bloom、MPT、BERT、T5、
Phi-3、GPT-NeoX、Gemma、そして *dense な Qwen2* は、dense 専用グラフか、
dense チェックポイントには存在しないテンソルを必要とするため、「MoE」とラベル付けした
ファイルは動作しません。したがって `export-gguf --mode` には 2 つの正直な答えがあります:

| 元の family（`model_type`） | `--mode auto` | MoE として書き出せるレイアウト | 前提 / 備考 |
| --- | --- | --- | --- |
| llama / mistral / smollm / olmo | `moe` | Mixtral（`arch=llama`, `n_expert=E`） | expert tensor は 1:1 で対応 |
| deepseek（dense DeepSeek-LLM） | `moe` | Mixtral（`arch=llama`, `n_expert=E`） | MLA の `deepseek_v2` / `deepseek_v3` は対象外 |
| qwen3 / qwen3-next | `moe` | Qwen3MoE（`LLM_ARCH_QWEN3MOE`） | dense Qwen3 は `q_norm`/`k_norm` を持つのでそのまま対応 |
| qwen2 / qwen2.5 | `collapsed` | —（`qwen2moe` は**不可**） | 共有 expert が必須。合成ゼロ expert は b12777 で NaN（後述） |
| gemma（gemma / 2 / 3 / 3n / 4） | `collapsed` | — | 上流に Gemma の MoE グラフがない |
| updown（GPTNeoX）/ phi3 / gpt2 / falcon / mpt | `collapsed` | — | llama.cpp は dense 専用グラフのみ |
| bert / t5 | `collapsed` | — | 生成不可（embedding / T5 encoder のみ） |
| deepseek_v2 / deepseek_v3 | `collapsed` | — | MLA に Mixtral/Qwen のスロットがない |

MoE のターゲットは記録された元の `model_type` から選びます。dense な Qwen3 は
`q_norm`/`k_norm` を持ち `qwen3moe` に対応します（実証済み: PPL 17.4643 対 dense
17.4652）。dense な Qwen2 は `qwen2moe` に**対応しません**。そのグラフは共有 expert
（`ffn_gate_inp_shexp` + 3 つの SHeXP 行列）を必要とし、dense チェックポイントには
それがありません。合成した全ゼロの共有 expert はロードできましたが、b12777 で
NaN ロジットを出しました。幅 1 とチャンク幅で、q/k/v の attention bias あり・なしの両方、
`expert_scale` 1 と 4 で確認済みです。そのため `qwen2moe` はその証拠とともに
拒否し、dense な Qwen2/Qwen2.5 は collapsed としてエクスポートします。Qwen MoE を
*実際に*書き出す場合、tied embeddings（`lm_head` なし）は `embed_tokens` から
`lm_head.weight` として実体化します（同じ行列です）。グラフが明示的な出力テンソルを
ロードするためです。DeepSeek-V2/V3 は対象外です。MLA には Mixtral/Qwen のスロットがなく、
そもそも dense チェックポイントに MLA テンソルがありません。

```powershell
python -m dense2moe export-gguf --matrix                           # the whole capability matrix
python -m dense2moe export-gguf --dir .\gpt2_moe --out .\gpt2.gguf  # auto -> collapsed, reason printed
python -m dense2moe export-gguf --dir .\my_moe --out .\my_moe.gguf --mode moe
python -m dense2moe collapse --dir .\gpt2_moe --out .\gpt2_dense   # inverse surgery, no GGUF
```

`--mode auto`（既定）はランタイムにグラフがある場合だけ `moe` を選び、それ以外は
`collapsed` として理由を表示します。GPT-2 のソースに対して `--mode moe` を要求すると、
ロードできないファイルを書く代わりに、ファミリ、理由、マトリクスを示して失敗します。

collapsed モードはダウングレードではありません。同じモデルであり、それらのファミリで
*実行可能な* GGUF を得る唯一の方法です。往復はビット厳密です。`collapse` は expert 分割、
行列の向き、テンソル名を元に戻すため（`tests/test_export_modes.py` 参照）、
エクスポートされた dense モデルは近似ではなく元のチェックポイントそのものです。

それでも全くエクスポートできないものと、その理由:

* **BERT** - GGUF はビルド・ロードできますが、llama.cpp の BERT グラフは
  causal-LM ヘッドを持たない埋め込みエンコーダです。`llama-cli`/`llama-perplexity`
  からサンプリングできません（`llama-embedding` を使ってください）。
* **T5** - llama.cpp が提供するのは T5 の*エンコーダ*パス（`t5encoder`）だけで、
  デコーダ生成や perplexity のバイナリがありません。変換はできてもサンプリングはできません。
* **Llama ファミリ以外のあらゆる MoE 形式** - グラフが存在しないため、正直な
  出力は collapsed な dense モデルです。
* **llama.cpp がトークナイザを認識できないソース** - 合成 BPE の
  pre-tokenizer（一部の `hf-internal-testing` フィクスチャ）では、テンソルが書かれる前に
  `convert_hf_to_gguf.py` がトークナイザを拒否します。これはチェックポイント側の制約であり、
  エラーにその旨が示されます。

`export-gguf` はリポジトリ外のすべてをオーケストレーションします:

| step | 使うもの | 置き場所 |
| --- | --- | --- |
| Mixtral レイアウト | `mixtral_hf`（本パッケージ） | `--mixtral-dir`、既定 `<scratch>/mixtral-hf/model` |
| dense レイアウト | `collapse` + `hf_native`（本パッケージ） | `--native-dir`、既定 `<scratch>/native-hf/model` |
| 変換器 | `convert_hf_to_gguf.py`、sparse clone した llama.cpp | `<scratch>/llama.cpp` |
| Python 依存 | `uv venv` + `requirements-gguf.txt`（固定版、実行ごとに書き直し） | `tools/dense2moe/.venv-gguf` |
| バイナリ | llama.cpp の GitHub リリース、**ビルド 12777 に固定**、この OS/arch 向け CPU ビルド | `<scratch>/llama-<tag>` |
| GGUF | llama.cpp の変換器（`--outtype f16`）、任意で `llama-quantize` | `--out` |

`<scratch>` は `--scratch` または `DENSE2MOE_GGUF_SCRATCH` で指定しない限り
`%TEMP%/dense2moe-gguf` です。システムの Python には何もインストールしません。

リリースアーカイブは展開前に CRC チェックされます（`verify_archive`: 壊れた、または
切り詰められた zip は「llama-cli が見つからない」として現れるのではなく、ファイル名と
対処法を示します）。また 12777 以外のビルド番号は黙って受け入れず、ピン外として報告します。
新しい llama.cpp ビルドは GGUF メタデータや CLI フラグを変える可能性があるため、ピンを比較し、
警告を結果、表示レポート、`--json` に引き継ぎます。

### テンソルのマッピング

| 変換後（`convert`） | HF-Mixtral / llama.cpp |
| --- | --- |
| `<base>.mlp.experts.{e}.gate_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight` |
| `<base>.mlp.experts.{e}.up_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight` |
| `<base>.mlp.experts.{e}.down_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight` |
| `<base>.mlp.gate.weight`（router） | `model.layers.{i}.block_sparse_moe.gate.weight` |
| `<base>.self_attn.*`、`…layernorm`、`embed_tokens`、`norm`、`lm_head` | 変更なし、プレフィックスを `model.layers.{i}` に書き換え |

`config.json` は本物の Mixtral 設定になります（`architectures: ["MixtralForCausalLM"]`、
`num_local_experts`、`num_experts_per_tok`、`intermediate_size` = expert あたりの幅）。Mixtral に
対応物がないテンソル（融合された `c_attn`、Qwen3 の `q_norm`、expert ごとの bias、共有される
`down_proj.bias`）は黙って捨てず、**名前を挙げて拒否**します。`--drop-shared-bias` を指定すると
その破棄が明示的になります。

### collapsed モード: 元のレイアウトに戻す

`collapse` は surgery をレイヤごとに、ストリーミングで逆実行します:

1. E 個の expert を expert id 順に中間軸で連結します。
2. 連結結果を記録された置換（`dense2moe.grouping_perm`、base64 uint32。`contiguous` は不要、
   `random` は `seed + layer` から再現可能、`norm` は元の重みに依存し変換時に記録）に
   従って戻します。
3. bias を復元します（`gate`/`up` は expert ごと、`down` は 1 回だけ共有）。
4. archmap 変換（転置 / 融合）と元の名前（`dense2moe.mlp_sources`）を元に戻します。

結果は元のチェックポイントそのもので、バイト単位で一致します。`tests/test_export_modes.py`
は全ファミリ、全グループ化、全 dtype（F32/F16/BF16）で最大絶対差がちょうど `0.0` であることを
検証します。つまり往復は「近い」のではなく厳密です。

| ファミリ | 書き戻し先 | llama.cpp ハンドラ |
| --- | --- | --- |
| llama / qwen / mistral / gemma | `model.layers.N.mlp.gate_proj/up_proj/down_proj` | `LlamaModel` (`arch=llama`) |
| phi3 | `model.layers.N.mlp.gate_up_proj`（融合 `[2I,H]`）+ `down_proj` | `Phi3ForCausalLM` |
| gpt2 | `h.N.mlp.c_fc/c_proj`（Conv1D `[in,out]`、両方の表記を受け付け） | `GPT2LMHeadModel` |
| falcon / bloom | `transformer.h.N.mlp.dense_h_to_4h/dense_4h_to_h` | `FalconForCausalLM` / `BloomForCausalLM` |
| mpt | `transformer.blocks.N.ffn.up_proj/down_proj` | `MPTForCausalLM` |
| bert | `bert.encoder.layer.N.intermediate.dense/output.dense` | `BertModel`（埋め込み） |
| t5 | `{encoder,decoder}.block.N.layer.M.DenseReluDense.wi_0/wi_1/wo` | `T5ForConditionalGeneration`（エンコーダ） |
| gpt_neox | `.layers.N.mlp.up_proj/down_proj` | `GPTNeoXForCausalLM` |

`config.json` は元の設定から MoE キーを除き、`intermediate_size` を dense の幅に戻したものです。
`model_type`/`architectures` はテンソルと整合したままです。変換器はそれらでディスパッチするためです。
非重みバッファ（GPT-2/Falcon の `.attn.bias` 因果マスク）は警告付きで破棄します。
transformers が再生成し、llama.cpp の変換器はそれらを拒否するためです。

向きは up/down の形状と設定の hidden size からレイヤごとに解決します。HF は Falcon/BERT/T5 の
射影を `nn.Linear`（`[I,H]`）として保存しますが、同じ名前の古い Conv1D 形式の
チェックポイントは `[H,I]` で保存するためです。解決された値は `dense2moe.mlp_orientation` に
記録されるので、逆変換が順変換と違う推測をすることはありません。

### perplexity の検証

`gguf-check` は生テキストに `llama-completion -no-cnv` を使い（`llama-cli` は b12777 で
チャット REPL に入り、テンプレートマーカーを出力に混ぜてしまうため）、`llama-perplexity` を
維持し、さらにドリフトで失敗させることができます:

```powershell
python -m dense2moe gguf-check --gguf .\gpt2.gguf --expect-ppl 29.4 --ppl-tol 0.02
```

生成に失敗した場合、PPL が有限でない場合、または実測 PPL が
`--expect-ppl +/- --ppl-tol` の外にある場合、終了コードは `1` です。これにより collapsed
エクスポートは surgery の本物のテストになります。逆変換が誤っていれば PPL の跳ねとして現れ、
「ロードはできた」では済みません。

### `--expert-scale` が必要な理由

Mixtral のランタイムは router を再正規化し、選択された重みの和が 1 になるようにします。
全 1 の router で `k == E` の場合、これは expert あたり `1/E` になるため、llama.cpp は
expert の*平均*を計算しますが、変換の不変条件は expert の*和*です。`--expert-scale auto` は
`config.dense2moe.exact_reconstruction.holds` が真のとき、各 expert の `w2` を float32 で `E` 倍し、
それ以外では何もしません:

```text
SmolLM2-135M-Instruct, E=4, k=4, ones router, f16 GGUF, ctx 128
  dense source GGUF                 PPL 19.1524
  converted, no --expert-scale      PPL 277679.75   (llama.cpp averages instead of summing)
  converted, --expert-scale auto    PPL 19.1520     (matches dense to f16 rounding)
```

両方の変換済みファイルは `arch = llama`、`n_expert = 4`、`n_expert_used = 4` を報告します。
フラグを省略すると重みは `convert` とビット一致のままです。router 重みを正規化する
ターゲットエンジン（llama.cpp、HF の `MixtralSparseMoeBlock`、vLLM はいずれも正規化します）に
対してはこのフラグを渡してください。

### 環境変数

| 変数 | 意味 |
| --- | --- |
| `DENSE2MOE_LLAMACPP` | 既存の llama.cpp bin ディレクトリ（または `llama-cli` のパス）。ダウンロードを省略 |
| `DENSE2MOE_GGUF_SCRATCH` | scratch ルート（既定 `%TEMP%/dense2moe-gguf`） |
| `DENSE2MOE_GGUF_SRC` | `convert_hf_to_gguf.py` を含む既存の llama.cpp チェックアウト |
| `DENSE2MOE_GGUF_PYTHON` | 準備済み venv の python.exe。`uv` を省略 |
| `DENSE2MOE_GGUF_NO_NET` | `1` = ダウンロードしない。不足している要素を示して失敗 |

エクスポート用 venv は `tools/dense2moe/requirements-gguf.txt` で記述されます（`ensure_venv` が書き出し、
`gguf==0.19.0`、`transformers==5.24.1`、`torch==2.15.0` などに固定）。そのファイルに対する
`uv pip install -r` で、エクスポーターなしで venv を再作成できます。
## 学習（`train`）— `squeeze` 後の品質回復

`oracle` は誤差下限を測り、`fit` は router を閉形式で解きます。しかし `squeeze` が `k` を削った後で
品質を回復することは、どちらにもできません。それには実際の expert 出力を通した勾配が必要です。
`train.py` がそのステップです。**torch 専用**（パッケージの残りは numpy のみのまま）で、
レイヤローカルです。レイヤ N の学習はそのレイヤの expert とキャッシュ済み hidden
states だけを読み、モデル全体は読みません。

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

| mode | 学習するもの | 使う場面 |
| --- | --- | --- |
| `router`（既定） | `mlp.gate.weight`（+ 任意で expert ごとのスケール） | `squeeze` 後の安価なパス。expert は凍結、任意の `k < E` |
| `router+scale` | まず出力スケール（LS ウォームスタート）、次に router | expert 自体ではなく expert の*混合*がわずかにずれている場合 |
| `experts` | router + expert 重み | 実際の品質回復。勾配蓄積、クリッピング、コサイン LR |

損失（全モード）:

```
L = ce_weight * CE(q || softmax(logits))
  + l2_weight * ||y_hat - y_dense||^2 / ||y_dense||^2
  + lb_weight * E * sum_e f_e * P_e          # Switch-style load balance (1.0 uniform, ~E collapsed)
  + z_weight  * mean(logsumexp(logits)^2)     # z-loss, keeps logits from drifting
```

`q` は実際の expert 出力に対する**貪欲マッチング追跡**（残余を最も減らす expert を選び、
`k` 回繰り返す）から得られる expert 選択分布で、`oracle` の網羅的 `C(E,k)` 探索の
安価な従兄弟です。`y_dense` は dense 教師の FFN 出力で、`prove` とまったく同じ方法で
expert から再構成します。

**厳密再構成の不変条件は強制されます。** ステップ 0 で `k = E` のとき、モデルは dense FFN を
`1e-5` 以内で再現しなければならず、そうでなければ学習は開始を拒否します（`--allow-nonidentity` で
上書き可能）。これは最初のオプティマイザステップ前に小さなスライスで float64 により検査され、
テストでもカバーされています。これにより `router` 実行が壊れたモデルから黙って始まることは
ありません。

ルーティングは既定で `--route-norm sum-k` を使います。`w_e = softmax(top-k logits)_e * k` なので
`sum_e w_e = k` です。`k = E` で変換済みの全 1 router を使う場合、これは expert あたり
ちょうど 1.0 となり、ドキュメント記載の厳密な状態になります。`--route-norm softmax` は
HF Mixtral の慣習（重みの和が 1）を与え、`k = E` では*厳密ではありません*。

### データ

* `--hidden-dir DIR` — レイヤごとの `layerN.npy` / `layerN.npz`（キー `h`）。`auto` と同じ規約です。
  **推奨**: これらは実際のレイヤ入力です。
* `--hidden FILE` — 学習対象の単一レイヤ用の 1 つの配列。
* `--tokens FILE.npy` — 事前トークン化済みの id。チェックポイントの埋め込み行列で hidden states に
  変換します。**埋め込みプロキシ**: トークンの入力埋め込みをそのレイヤの MLP 入力の代わりに
  するため、ウォームスタート / スモークテストであり、キャッシュ済み活性値の代替ではありません
  （警告が表示されます）。
* `--text-corpus FILE.txt` — `tokenizer_lite.py`（純 Python の `tokenizer.json` リーダー。
  BPE + Unigram、Metaspace/ByteLevel、追加トークン対応）でテキストを id に変換します。normalizer は
  無視し、ByteLevel pre-tokenizer の正規表現を近似するため、カウントは参照トークナイザに近いものの
  同一ではありません。その後は同じ埋め込みプロキシが適用されます。厳密な作業には実際の
  トークナイザで生成した `--tokens` を使ってください。

### 出力

`--out`（既定 `fmoe_train.pt`）はモデル + オプティマイザ状態、ステップ、履歴、レイヤごとの形状を
含む `torch.save` チェックポイントなので、`--resume` で正確に継続でき、
`load_model_from_checkpoint()` はソースディレクトリなしでモデルを再構築します。
`--export-dir DIR` は `fmoe_trained.layerN.safetensors`（学習したテンソルのみ、元の HF 名で）と
`fmoe_train.layerN.json`（mode、k、scales、route 規約）を書き出します。expert ごとのスケールは
`down_proj` に畳み込まれ（最後の線形層なので厳密）、ランタイムに余分な規約は不要です。
学習された router bias は `mlp.gate.weight` に格納できないため、エクスポートはそれを破棄し、
その旨を表示します。`--full` は全レイヤを同時に学習し、推定フットプリントが `--max-bytes`
（既定 8 GiB）を超える場合は `--layers` を使うよう促して拒否します。

## 変換（surgery）が行うこと

中間幅 `I`、hidden 幅 `H` を持つ各レイヤ `i` について:

| dense テンソル | 形状 | 変換後 |
| --- | --- | --- |
| `model.layers.{i}.mlp.gate_proj.weight`（任意） | `[I, H]` | `mlp.experts.{e}.gate_proj.weight` `[I/E, H]` × E |
| `model.layers.{i}.mlp.up_proj.weight` | `[I, H]` | `mlp.experts.{e}.up_proj.weight` `[I/E, H]` × E |
| `model.layers.{i}.mlp.down_proj.weight` | `[H, I]` | `mlp.experts.{e}.down_proj.weight` `[H, I/E]` × E |
| *(なし)* | | `mlp.gate.weight`（router）`[E, H]` |
| gate/up の `.bias` | `[I]` | expert ごとの `[I/E]` |
| down の `.bias` | `[H]` | **1 回だけ保持**、名前は変更なし（制限事項参照） |

それ以外（attention、norm、埋め込み、`lm_head`）はバイト単位でコピーされます。
`I` は `E` で割り切れる必要があり、そうでなければ有効な `E` の一覧を示してツールが拒否します。

出力レイアウトは標準の HF Mixtral レイアウト（`model.layers.{i}.mlp.experts.{e}.*` +
`model.layers.{i}.mlp.gate.weight`）、1 つ以上の `model-XXXXX-of-YYYYY.safetensors` シャード、
`model.safetensors.index.json`、書き換えられた `config.json`、コピーされたトークナイザの
サイドカーです。

`config.json` には `num_local_experts=E`、`num_experts_per_tok=k`、
`architectures=["MixtralForCausalLM"]`（`--out-arch` で上書き可能）、`intermediate_size = I/E`
（expert あたりの幅。HF Mixtral の慣習）が入り、さらに `dense2moe` ブロックとして元の
モデル、`E`、`k`、grouping、seed、router モード/スケール、元の dense `intermediate_size`、
厳密再構成が成立するかどうか、UTC タイムスタンプが記録されます。

## アーキテクチャアダプタ

`convert` は MLP の命名規約を**テンソル名**から認識します（設定の `model_type` は
クロスチェックのみで、矛盾があれば警告を表示し、テンソル名が優先されます）。`--arch auto`
（既定）はそれを検出して結果を表示し、`--arch <name>` は規約を強制します。
`archmap.py` は純粋なビュー/変換レイヤで、行の転置や分割だけを行い、値の再スケールや
並べ替えは決して行いません。

| `--arch` | テンソル名 | 正規マッピング |
| --- | --- | --- |
| `llama` | `*.layers.N.mlp.{gate,up,down}_proj` | 恒等（swiglu） |
| `updown` | `*.layers.N.mlp.{up,down}_proj` | 恒等、活性化は設定から |
| `phi3` | `*.layers.N.mlp.gate_up_proj` `[2I,H]` | 行分割: `[:I]` が gate、`[I:]` が up |
| `gpt2` | `transformer.h.N.mlp.{c_fc,c_proj}` | Conv1D 転置: `[H,I]→up`、`[I,H]→down` |
| `falcon` | `*.mlp.{dense_h_to_4h,dense_4h_to_h}` | 両方転置（bloom も同様） |
| `mpt` | `transformer.blocks.N.ffn.{up,down}_proj` | エイリアス、転置なし |
| `bert` | `*.encoder.layer.N.{intermediate,output}.dense` | 両方転置。エンコーダのみ |
| `t5` | `*.block.N.layer.M.DenseReluDense.{wi_0,wi_1,wo}` | すべて転置。ゲート付き GELU |

破棄/改名の bias ルール: gate/up の bias は重みとともに分割します。down の bias は
`{base}.mlp.down_proj.bias` として 1 回だけ書き出し、expert の和の**後**に加える必要があります。
2 つのレイヤが異なる規約を使う場合、または 1 つのレイヤが複数に一致する場合、変換は推測せずに
該当レイヤのインデックスを示して失敗します。`python examples/probe_archs.py` は上記 9 つの
実世界の規約それぞれについて合成チェックポイントを構築し、9/9 PASS を期待します。

制限: エンコーダ専用のチェックポイント（BERT）には causal-LM ヘッドがありません。ツールは
FFN 重みを変換しますが、ヘッドは追加しません。ランタイム成果物は依然として Mixtral の
expert/router レイアウトです（ソースのベースプレフィックス付き、例: `transformer.h.0.mlp.experts.*`）。
変換済みモデルを読むすべての stage-2 コマンド（`verify`、`oracle`、`auto`、`place`、`pack`、`prove`）は
`layers.py` 経由でテンソル名からレイヤのベースを検出するため、どのアダプタがチェックポイントを
生成したかに関係なく動作します。`model.layers.N` は llama ファミリの既定形状にすぎません。
GGUF サポートはありません。

## expert の和が dense FFN と等しくなる理由

SwiGLU FFN で、`act` が中間ベクトルに要素ごとに適用されるとします:

```
FFN(h) = W_down · ( act(W_gate · h) ⊙ (W_up · h) )
```

`W_down` は `I` 列、`W_gate`/`W_up` は `I` 行を持ちます。`I` 個の中間インデックスの**任意の**分割
`{S_1 … S_E}` を取り、`W_down^e = W_down[:, S_e]`、`W_gate^e = W_gate[S_e, :]`、
`W_up^e = W_up[S_e, :]` とします。`act` と `⊙` は要素ごとなので、expert にわたる和は
すべての項をちょうど 1 回ずつ保ちます:

```
Σ_e W_down^e · ( act(W_gate^e · h) ⊙ (W_up^e · h) )  =  FFN(h)
```

これは連続チャンクでも、シード付きランダム置換でも、norm で並べた順序でも成立します。
置換もまた分割だからです。テストはこれを数値的に証明します（float32 で `max abs diff < 1e-5`、
BF16 保存の重みでも同様）。
**これを厳密にする注意点:** router は全 expert に対して重み `1.0` を寄与しなければならず、
softmax の再正規化が起きてはならず、かつ `k = E` である必要があります。`--router-mode none` が
書き出すのはその状態（全 1 の `[E, H]` router）で、`--exact` は `k = E` 付きの
`--router-mode none` の省略形です。

`--router-mode none` と一緒に `--router-scale` を渡した場合、スケールされた重みは不変条件を
壊すため、その値は（警告付きで）無視されます。実際の推論は `softmax` + top-k を使うので、
上記の ones-router 構成を使わない限り、変換後のモデルは*機能的に類似*しているだけで同一では
ありません。その構成はまさに、分割をエンドツーエンドで検証できるようにするために存在します。

### グループ化戦略

| `--grouping` | 意味 | テンソルデータが必要か |
| --- | --- | --- |
| `contiguous` | expert `e` が行 `[e·I/E, (e+1)·I/E)` を取る | いいえ |
| `norm` | 中間ユニットを対応する `gate_proj`（なければ `up_proj`）行の L2 ノルムで並べ替えてからチャンク化。「重要」なユニットを expert 間に分散させる | はい（レイヤごとに 1 テンソルを余分に 1 回読む） |
| `random` | レイヤごとのシード付き置換（`--seed + layer`） | いいえ |

3 つとも厳密な分割です。`--seed` は `random` グループ化と `random` router 初期化を
再現可能にします。

### router モード

| `--router-mode` | テンソルの中身 |
| --- | --- |
| `uniform`（既定） | 定数 `scale/E`（expert 上の softmax が一様になる） |
| `random` | `scale · N(0, 1/√H)`、シード付き |
| `importance` | expert ごとの単位ノルム平均を平均 1 に正規化し、`H` にブロードキャストして `scale` を掛けたもの |
| `none` | 厳密な全 1（scale は無視）— 再構成検証用のパス |

router は常に `float32`（`[E, H]`、レイヤあたり `E·H` パラメータ）で書き出されます。小さく、
ロードするのに最も安全だからです。

## パラメータ計算（`estimate`）

```
attention   = L · ( H·d_q + 2·H·d_kv + d_q·H )      d_q = heads·head_dim, d_kv = kv_heads·head_dim
mlp         = L · 3·H·I        (swiglu; 2·H·I for up/down-only MLPs)
embeddings  = V·H              (+ V·H for lm_head when tie_word_embeddings is false)
norms       = (2·L + 1)·H
router      = L·E·H
```

MoE 変換は最初の 4 つを変えません。したがって:

```
total   = attention + mlp + embeddings + norms            (invariant, + router)
active  = attention + embeddings + norms + router + (k/E)·mlp
```

**下限は dense の残りです。** `k/E → 0` とすると `active → attention + embeddings + norms` に
なります。目標の有効パラメータ数がこれを下回る場合、どんな `E`/`k` でも到達できません。`estimate` は
その旨を表示し、下限を示します（最良ケースは使用可能な最大 `E` での `k=1`）。*attention だけ*が
目標を超える場合、MoE の surgery ではまったく助けになりません。目標に到達する前に attention を
スパース化または分解（GQA/MQA、低ランク、ブロック疎）する必要があります。

### 計算例: 27B 相当の Llama 構成

`examples/27b/config.json`: hidden 5120、64 レイヤ、intermediate 13824、40 ヘッド、8 KV ヘッド、
語彙 256000、untied。

| 区分 | パラメータ数 |
| --- | --- |
| attention | 62,914,560 × 64 = **4,026,531,840**（19.90%） |
| mlp | 212,336,640 × 64 = **13,589,544,960**（67.15%） |
| embeddings | 256000·5120·2 = **2,621,440,000**（12.95%） |
| norms | 129·5120 = **660,480** |
| **合計** | **20,238,177,280**（20.24 B） |
| dense の残り | **6,648,632,320**（6.65 B） |

`--target-active 3B` → **到達不能**: attention だけで 4.03 B あり、dense の残りは 6.65 B です。
`E=64` での最良の `k=1` 下限は 6,881,940,480（6.88 B）です。3 B を達成するには attention *と*
embeddings の両方をスパース化する必要があり、このツールの範囲外です。`estimate` はごまかさずに
その旨を表示します。

`--target-total 27B` も別の理由で到達不能です。総パラメータ数は MoE 変換で不変だからです。
`estimate` は数値をでっち上げる代わりに、必要となる倍率（≈1.33×、たとえば intermediate_size
≈18,432 または ≈85 レイヤ）を報告します。

## ストリーミングと出力の安全性

* 同時に生きているのは入力テンソル 1 つと出力シャードバッファ 1 つだけです。入力テンソルは
  それぞれのシャードから `seek`/`read` で読まれます（モデル全体の mmap はしません）。
* 出力シャードは `--shard-size-mb`（既定 1024）まで貪欲に詰められ、最後にリネームされるので、
  `model-XXXXX-of-YYYYY` は常に真のシャード数を示します。
* `--out` は新規または空である必要があります。`--force` を付けると、出力ディレクトリ内の既存の
  `*.safetensors`/`*.json` が書き込み前に削除され（その旨が報告されます）、それ以外には
  触れません。
* `--dtype preserve`（既定）は各テンソルの元の dtype（`F32`、`F16`、`BF16`）を保ちます。
  BF16 はスライスのために float32 へデコードされ、round-to-nearest-even で再エンコードされるため、
  分割は bf16 で表現可能な値に対してビット厳密で、ファイルを黙って広げることはありません。
* `--dry-run` は書き込まずにプラン、形状、出力サイズを計算します。
* 進捗行（`[dense2moe] ...` と `[warn] ...`）は **stderr** に出るため、stdout は
  機械可読のままです。`DENSE2MOE_QUIET=1` で抑制できます。

## `verify`

safetensors のヘッダーだけを読み（巨大モデルでも高速）、次を検査します:

* 各レイヤに一貫した `[I/E, H]` / `[H, I/E]` 形状の `E` 個の expert があり、gate は任意であること。
* 各レイヤに形状 `[E, H]` の router があること。
* dense の `mlp.up_proj` / `gate_proj` / `down_proj` 重みが残っていないこと。
* 非 MLP テンソル（名前 + 形状 + パラメータ数）が `--source` と同一であること。
* router を除く総パラメータ数が保存され、レイヤごとの MLP 容量が保存されていること。
* `config.intermediate_size` がテンソルと一致すること。
* 有効パラメータの計算: `dense + (k/E)·mlp + router`。合計に対する割合付きで表示されます。

終了コードは成功時 `0`、失敗時 `1`、使用方法/設定エラー時 `2` です。

## テスト

```powershell
cd fmoe
python -m unittest discover -s tests -v
```

テストは stage 1 / stage 2 / auto / place / train / gguf / archmap / bases / export modes /
量子化 plan / run plan に加え、sparse-MoE 系（forward / fold / distill）をカバーします。
この環境（CPU・モデル固定なし）では `pytest -q` が **303 passed / 20 skipped・約 20 秒**です（2026-12-03 実測）。
実チェックポイントのエンドツーエンドはモデル fixture がある環境でのみ実行され、無い場合は skip されます。カバー範囲: テンソルの
名前/形状/パラメータ保存、gate ありと up/down のみの MLP に対する厳密な expert 和の再構成、
contiguous/norm/random グループ化、BF16 の保存、MLP bias、有効な index を持つ
マルチシャード入力とマルチシャード出力、上書きの拒否、`I` の不均等分割の拒否、
既に MoE なモデルの再変換の拒否、両方向の safetensors 相互運用（公式パッケージがある場合）、
4 つの router モードすべてと seed の再現性、予算計算と 27B/3B の判定、
CLI の `estimate`/`plan` の挙動。

Stage 2: `refmlp` 対 手計算の swiglu / up-down-GELU と分割不変条件、
k=E での `oracle` の厳密性、単調な劣化、カウントの合計が N·k になること、router の val 精度が
チャンス以上であること、squeeze 曲線の単調性、JSON と自動選択、予算内の割り当て、末尾優先の
削減、フラグがある場合のみのドロップ、誤差上限内の 2/3/4/6/8 ビットパック往復、
`examples/tiny_moe` に対する `prove`、stage-2 CLI 7 コマンドのスモークテスト。

`auto`: レイヤ検出、非ゼロ利用率でグローバル予算が正確に守られること、
小さい予算が大きい予算に勝たないこと、`pack.load_plan` 経由のプラン読み込みと
`pack --plan` による `quant_manifest.json` 内ビットの再現、`--auto-k` の膝が
`E` を超えず、偏ったモデルで有効バイトを削ること、hidden ファイルがない場合の失敗
（`--allow-synthetic` 指定時は警告して続行）、パック済みプランに対する `dequant-check` の PASS。

`place`: 容量が決して超過されないこと（VRAM ゼロの実行と `--reserve-vram` を含む）、
偏ったフィクスチャで最もホットな expert が VRAM に、最もコールドな expert が SSD に
配置されること、VRAM を増やしても ms/token 見積もりが上がらないこと、k-hot 見積もりが
all-experts 見積もりを厳密に下回ること、`--plan-in` の幅が `quant` 自身の
パックサイズとバイト単位で一致して再現されること、`--joint` が `--max-distortion` を守り、
決定的で、実行不能な上限を明確なメッセージで拒否すること、`8GB`/`64GB`/`1.2TB` のパース、
`--hardware auto` のフォールバック経路、`place` CLI が `fmoe-place-v1` プランを書き出すこと。

変換の進捗は stderr に出ます。抑制するには `DENSE2MOE_QUIET=1` を設定してください（テストも
そうしています）。

`gguf`: Mixtral のリネームと設定、書き換え後に expert/attention テンソルがビット一致すること、
Mixtral 以外の attention が名前を挙げて拒否されること、`--drop-shared-bias` の明示的要求、
`--expert-scale` が `w2` だけに触れること、`auto` スケールが設定フラグに従うこと。最後のテストは
合成 tiny モデルを GGUF まで変換し、llama-completion + llama-perplexity を実行します。
不足している要素（バイナリ / 変換器ソース / venv）を示してスキップするか、
`DENSE2MOE_TEST_DOWNLOAD=1` で取得できます。

`export modes`（`tests/test_export_modes.py`、95 テスト）: ケイパビリティマトリクスが
全アダプタをカバーし、`moe_gguf` を主張するのは llama だけであること、`--mode auto` が
llama では `moe` + 理由を、8 ファミリすべてでは `collapsed` + 理由を返すこと、gpt2 に対する
`--mode moe` がファミリ、理由、マトリクスとともに失敗すること、convert -> collapse が
contiguous/random/norm グループ化と F32/F16/BF16 で llama/gpt2/t5 について**ビット厳密**
（最大絶対差がちょうど 0.0）であり、updown/phi3/falcon/mpt/bert では contiguous/random で
そうであること、collapsed 設定が元の `model_type`/`architectures` を持ち MoE キーがないこと、
Conv1D の向き、融合 `gate_up_proj`、T5 エンコーダ/デコーダのカウントが往復後も保たれること、
記録された置換なしの `norm` グループ化が対処法を示して拒否し、`--source` 付きで成功すること、
gpt2/falcon の `n_ff = 4*H` ガードが発火すること、ビルドピンのパース、アーカイブ CRC チェック、
固定版 requirements ファイル、`--expect-ppl` ドリフトのいずれにも直接テストがあること。
エンドツーエンドテスト（実 GPT-2、falcon アダプタ上の bloom-560m、tiny falcon、
Qwen2.5-0.5B の collapsed、`qwen3moe` としての Qwen3-0.6B、`arch=llama` と `n_expert=E` で
エクスポートした合成 DeepSeek-LLM 形状の MQA チェックポイント）は
convert -> export -> generate -> PPL 測定を行い、不足している要素（バイナリ、変換器ソース、venv、
チェックポイント（`DENSE2MOE_TEST_GPT2_DIR` / `_BLOOM_DIR` / `_FALCON_DIR`）、または
llama.cpp が拒否するチェックポイントトークナイザ（`BPE pre-tokenizer`））を示してスキップします。
後者はエクスポートのバグではなく、チェックポイント側の制約として名指しされます。

## 制限事項 / 既知のギャップ

* **MLP の命名** — 9 つの規約を認識します（`archmap`）: llama/qwen/mistral/gemma、
  up+down、phi3 融合、gpt2 Conv1D、falcon/bloom、mpt、bert、t5。それ以外（OPT の
  `fc1/fc2`、独自融合、MoE ソース）は推測せず、見た名前を示して拒否します。
  Falcon/BERT/T5 はどちらの行列の向きも受け付け（`nn.Linear` の `[I,H]` または Conv1D の `[H,I]`）、
  解決された向きはレイヤごとに記録されるため、逆エクスポートが食い違うことはありません。
* **`down_proj.bias`** は加算的に分割できません: `Σ_e (… + b_down) = E·b_down` だからです。元の名前で
  1 回だけ保持され（警告が出ます）、MoE のフォワードパスは expert の和の後に**1 回**加える必要があり、
  expert ごとに加えてはいけません。Mixtral 自体に MLP bias はないため、これはまれです。
* **不均一なレイヤ** — すべてのレイヤが同じ `(I, H)` 形状を共有する必要があり、レイヤごとの
  expert 数はサポートされません。
* **`train` はレイヤローカルで、エンドツーエンドではありません。** キャッシュ済み入力上で MLP レイヤを
  学習し、attention は実行しないため、勾配がレイヤ境界を越えることはなく、分散学習や
  expert 並列学習、flash-attention、CPU 上の AMP もありません。`--full` はレイヤ間で 1 つの
  オプティマイザを共有しますが、各レイヤは依然として自身の活性値で学習します。router モードは
  バッチあたり 1 回の dense 相当フォワード（全 E expert、grad なし）を要し、実レイヤでの CPU
  スループットは小さいです。トークナイザはベストエフォートで（学習セクション参照）、埋め込み
  プロキシはキャッシュ済み活性値の代替ではありません。
* **Stage 1 は学習ツールではありません。** Stage 1 には補助的なロードバランシング損失も
  expert 並列シャーディングもありません。`importance`/`norm` は既存ユニットを並べ替えるだけで、
  ランダム初期化された router を良くはしません。だからこそ `fit`、`squeeze`、`train` が存在します。
* **`auto` は貪欲であり、厳密なグローバル最適解ではありません。** water-filling は残り予算に
  収まらない最初のアップグレードで止まり（より安価で比率の低いアップグレードへの置き換えは
  行いません）、歪みは相互作用を無視して expert ごとに測られます。レイヤ単位のコマンドは
  依然として 1 レイヤずつ解析し、実際の hidden states を `.npy`/`.npz` として供給する必要があり、
  合成フォールバックは重みの性質です。
* **`auto` には本物の oracle 掃引が必要です。** 網羅的 `C(E,k)` は大きな `E` と中間的な `k` では
  実行不能です。`--max-subsets` が適用され、実行不能な `k` は `--auto-k` のもとでスキップされ、
  ガード外の固定 `--top-k` はカウントを示して失敗します。
* **`place` はモデルであり、実測ではありません。** 一定の階層別帯域でトークンあたり `bytes_e` を
  1 回読むと仮定し、レイテンシ、オーバーラップ、キャッシュ、attention/埋め込みのトラフィック、
  PCIe の競合、*どの* k expert が同時に発火するかの同時生起モデリングを含みません（2 つのホットな
  expert が同時に発火するトークンは期待値より高コストです）。貪欲法は厳密な最適解ではなく、
  数値が意味を持つにはランタイムが出力されたテンソルごとの `bits`/`tier` を守る必要があります。
  dense の残り（attention/embeddings）は計画対象外です。`--reserve-vram` を使ってください。
  要求された `freq/bytes` 順序はヒューリスティックです。この目的関数に対する分数 LP は
  `freq` だけで順序付けるため、expert サイズが不均一な場合（`--plan-in`）、充填はわずかに
  準最適になり得ます。
* **適合された router bias はモデルに格納できません。** Mixtral の `mlp.gate.weight` は `[E,H]` で、
  fmoe は解析用に `(W, b)` を保持しますが、bias を書き戻す機能は未実装です。
* **`--plan` なしの `pack` は全 expert に 1 つのビット幅を使います。** `--plan`
  （`allocate --plan-out` または `auto --plan-out`）を指定すると expert ごとの幅が使われますが、
  量子化器は依然としてアフィン int のみです。trellis / TCQ / ブロック形式は未実装です。
* **総パラメータ数は決して変わりません。** パラメータ数を減らす必要があるなら、このツールは
  適切ではありません。
* 数値の厳密性は float32 と BF16 について、`--router-mode none`、`k=E` で証明されています。
  softmax ルーティングでは、MoE は設計上近似的にしか等価になりません。

* **MoE GGUF は llama ファミリ、Qwen3/Qwen3-Next、DeepSeek-LLM 向けに存在します。** これらは
  このビルドの llama.cpp が実装するグラフです。GPT-2、Falcon/Bloom、MPT、BERT、T5、Phi-3、
  GPT-NeoX、Gemma、dense な Qwen2/Qwen2.5、DeepSeek-V2/V3 は dense 専用グラフか対象外の
  MLA なので、それらに対して `--mode moe` は（ファミリ、理由、
  マトリクスとともに）拒否され、`--mode auto` は代わりに collapsed な dense モデルを
  エクスポートします。そのファイルは*元のモデルそのもの*ですが、dense モデルです。MoE 構造は
  変換済みディレクトリのディスク上にのみ存在し、グラフを持たないランタイムには存在しません。
* **Gemma を Gemma MoE として再ラベル付けすることはできません。** `gemma3moe` は上流に存在しません
  （サードパーティの tardellirs パッチです）。llama.cpp の `gemma4` 変換器には expert テンソルの
  スロット（`experts.down_proj` + `router.proj`）がありますが、gemma4 は独自の `layer_types`、
  KV 共有、トークナイザ、レイヤごとの入力埋め込みを必要とするため、gemma3 の dense
  チェックポイントはそのままでは使えず、代わりに collapsed としてエクスポートされます。
* **DeepSeek-V2/V3 は MoE としてまったくエクスポートできません。** MLA attention
  （`q_a_proj`/`kv_a_proj_with_mqa` + きめ細かい共有 expert）には Mixtral/Qwen のスロットがなく、
  dense な DeepSeek-LLM チェックポイントにはそれらのテンソルが 1 つもないため、dense な
  DeepSeek-LLM レイアウト（arch=llama）だけが意味を持ちます。
* **collapsed GGUF は変換できますが、常に実行できるわけではありません。** BERT は llama.cpp に
  causal-LM ヘッドがなく（埋め込みのみ）、T5 はエンコーダパスしかない（デコーダ/perplexity なし）
  ため、これら 2 ファミリのエクスポートは「ビルドとロードまで」で止まり、そのことは
  ケイパビリティマトリクスに記載されています。トークナイザが合成 BPE のチェックポイント
  （一部の `hf-internal-testing` フィクスチャ）はエクスポート前に変換器が拒否し、エラーに
  トークナイザ名が示されます。`pack` のパック済み `U8` 成果物も GGUF ではありません。
  `export-gguf` を使ってください。
* **`norm` グループ化は記録なしには collapse できません。** 置換は元の gate/up ノルムに依存し、
  分割がそれを破壊します。`convert` は現在それを `config.dense2moe.grouping_perm` に記録します。
  古いバージョンが書いたディレクトリでは `--source <dense checkpoint>` を渡して正確に再計算させるか、
  再変換してください。
* **router の正規化はランタイムに依存します。** `convert` の不変条件は、全 1 router での
  「expert の和 == dense FFN」です。HF Mixtral、vLLM、llama.cpp は router 重みを再正規化するため、
  その和は平均になります。`export-gguf --expert-scale auto` は `w2` を `E` 倍して補償します。
  k < E のモデルをこの方法で厳密にすることはできません。本当に別のネットワークなので、
  出荷前に perplexity を確認してください。

## 実行時の注意（llama.cpp）

- **生成が空になる場合**: チャットテンプレートが自動で使われ会話モードに入り、空の応答を返すことがあります。
  `-no-cnv` を付けると素の続き生成になります。
- **厳密一致には k=E と `--expert-scale auto` が必要**: llama.cpp は router を合計 1 に再正規化するため、
  そのままでは「和」が「平均」になります。`convert --exact` で holds=true にし、export 時に w2 を E 倍してください。
- **K-quant（Q2_K 等）は expert 幅が 256 の倍数であること**: `intermediate_size / E` が 256 で割り切れない場合、
  q4_0 までしか使えません。

実測（Mistral-Small-24B, 40層, E=8）: dense PPL 12.4461 → MoE(q8) 12.4530（+0.06%）→ Q2_K 12.6831（+1.9%）、
8.73GB・`-ngl 32` で 5.5 tok/s。

## sparse k<E 蒸留とルーティング監査（2026-12 追加）

`convert` の厳密性は k=E が前提です。**k<E の「本物の sparse MoE」**を作るため、router と expert を
学習するコマンド群を追加しました。

| モード | コマンド | 変わるもの |
| --- | --- | --- |
| 厳密分割 | `convert -E E -k E --exact` | 何も変わらない（k=E、全 expert 使用） |
| fold | `fold` | ファイルサイズ・メモリ（E→K、学習なし） |
| **sparse 蒸留** | `distill-sparse` | **トークンあたりの active 計算**（k<E） |

いずれも E=8（8 個の expert）のモデルで、トークンごとに k 個だけを使います（例: k=7/8 は 8 個中 7 個）。

```powershell
# 1) E=8 に厳密分割
python -m dense2moe convert --src <dense_hf> --out moe8 -E 8 -k 8 --exact --verify-inline

# 2) E=8 のうち k=7 個だけを使う sparse 蒸留（--k 6 なら 6/8）
#    teacher は元の dense モデル、変換済み MoE、より大きい同系モデルでも可
python -m dense2moe distill-sparse --teacher <dense_hf> --student moe8 --k 7 `
  --tokens tokens.npy --steps 10000 --lr 2.5e-4 --kd-weight 1.0 --ce-weight 0.5 `
  --out run-k7

# 3) HF Mixtral 形式に書き戻して GGUF へ
python -m dense2moe materialize-sparse --base moe8 --npz run-k7/experts_final.npz --out hf --k 7
python -m dense2moe export-mixtral --dir hf --out mixtral --expert-scale 7
```

- teacher の選び方（元の dense / 大きい同系モデル / 変換済み MoE、`--teacher-device cpu` など）は
  [SPARSE_MOE.md](SPARSE_MOE.md) を参照してください。
- `materialize-sparse` は既存の `--out` ディレクトリを拒否します（上書きは `--force`）。
  誤ったパス指定で既存ディレクトリを消さないためのガードです。
- 実測例・限界・再現コマンドも [SPARSE_MOE.md](SPARSE_MOE.md) にまとめています
  （llm-jp-3-440m 日本語: k=7/8 で wiki PPL +23%、q4_0 284MB で +1.9%、q4_0 の生成速度は f16 の 2.1 倍）。
- **注意**: 蒸留された router は「層ごとに固定の expert 集合」に収束することがあります（実質 fold）。
  本物の sparse routing かどうかは、選択集合の変化率・router 重みの一様性・expert 使用率で監査してください
  （SPARSE_MOE.md の「ルーティング監査」節）。今回の 440m k=7/8 では 16 層中 9 層が固定集合でした。
- E は `intermediate_size` の約数のみ指定できます（例: 3584 → 2, 4, 7, 8, 14, 16, 28, 32, 56, 64）。
  expert 幅が 256 の倍数なら K-quant、32 の倍数なら q4_0/q8_0 が使えます（3584 では E=14 が K-quant 可）。

## セキュリティ・ライセンス・データの扱い

**外部送信・テレメトリ**: ありません。利用状況・ファイル内容・パスなどを外部に送信しません。

**ネットワークアクセス**: `export-gguf` のみ、llama.cpp の取得に GitHub を使います
（`api.github.com` のリリース情報、Release の CPU バイナリ、または `github.com/ggml-org/llama.cpp` の
sparse clone）。オフライン時は `DENSE2MOE_GGUF_NO_NET=1`、既存の llama.cpp を使う場合は
`DENSE2MOE_GGUF_SRC` / `DENSE2MOE_LLAMACPP` を指定してください。
ダウンロード物のハッシュ検証は行いません（ビルド番号 12777 を固定し、相違は警告します）。
信頼できるネットワーク／公式リリースを使うか、自前の llama.cpp チェックアウトを指定してください。

**実行する外部コマンド**: llama.cpp のバイナリ／`convert_hf_to_gguf.py`、`place` のハードウェア検出
（`nvidia-smi`）など。いずれも引数リストで起動し、シェル経由ではありません。
学習・評価系（`distill*`, `train*`）は torch を使います。

**破壊的な操作**:
- `materialize-sparse` は既存の `--out` を拒否します（`--force` で上書き）。
- `convert --consume-source` は変換後に**元の shard を削除**します（明示オプトイン。事前にバックアップ）。
- `export-native-moe` も既存の非空 `--out` は `--force` なしでは拒否します。

**依存関係とライセンス**: numpy (BSD-3)、torch (BSD-3, CPU wheel)、gguf / llama.cpp (MIT)、
sentencepiece (Apache-2.0)、safetensors (Apache-2.0)、transformers / tokenizers (Apache-2.0)、
pytest (MIT)。GPL/AGPL の依存はありません。llama.cpp は同梱せず外部プロセスとして駆動します。
`gguf_export.py` は llama.cpp の converter を実行するだけで、上流コードをこのツリーにコピーしていません。
`tcq.py` / `quant.py` は QTIP/Gyro 系フォーマットの**設計を参考にした自前実装**です（コードのコピーではありません）。

**数値の出典**:
- このセッションで実測: sparse MoE（llm-jp-3-440m）の PPL・速度・量子化・ルーティング監査
  （[SPARSE_MOE.md](SPARSE_MOE.md)）、E=8/14/16 の厳密変換。
- 過去のセッションで記録された実測（本 README 更新時点で再実行していない）: Mistral-Small-24B の
  PPL／サイズ、SmolLM2-135M の exact-reconstruction PPL、Qwen3 dense→qwen3moe の PPL。
- 再現に必要なモデル・データ・GPU は同梱していません。

**モデル・データのライセンス**: 本リポジトリはモデルや学習データを配布しません。
変換・蒸留するモデル／データのライセンスは利用者の責任です（例: llm-jp-3 は Apache-2.0、llama.cpp は MIT）。

**個人情報・秘密情報**: 公開ツリーにローカルパス・API キー・メールアドレス等は含まれていません
（`docs/` と `media/` は .gitignore 対象）。git のコミットメタデータ（author email）は公開されます。

## ライセンス

MIT - [LICENSE](LICENSE) を参照してください。Copyright (c) 2026 SenkanDaisuki.

サードパーティ: GGUF エクスポート経路は llama.cpp 自身の `convert_hf_to_gguf.py`
（MIT）をベンダリングせずに駆動するため、上流コードはこのツリーにコピーされていません。
`tcq.py` / `quant.py` の trellis（TCQ）量子化器とアフィン量子化器はここで実装されています。
その設計は QTIP（Tseng et al., 2024）と Gyro/QTIP 系フォーマットに従っています。
フォーマット名は説明的に使われており、互換性の主張ではありません。

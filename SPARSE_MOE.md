# sparse k<E 蒸留とルーティング監査（llm-jp-3-440m での実測）

`fmoe`（Python パッケージ名 `dense2moe`）の **sparse k<E 蒸留**機能の使い方・実測結果・限界をまとめたドキュメントです。
`convert` の「E 個に厳密分割して k=E で和を取る」だけでは MoE は *見かけだけ* になります。この機能は、
トークンごとに E 個中 k 個の expert だけを使う **本物の sparse MoE** を、dense モデルからの蒸留で作ります。

## 3つの変換モード

| モード | コマンド | 変わるもの | 品質 |
|---|---|---|---|
| 厳密分割 | `convert -E E -k E --exact` | 何も変わらない（全 expert 使用、損失なし） | dense と同一 |
| fold | `fold` | **ファイルサイズ・メモリ**（E→K、学習なし） | 低下する |
| **sparse 蒸留** | `distill-sparse` | **トークンあたりの active 計算**（k<E） | 学習で回復 |

- `convert` の厳密性は k=E が前提です。k<E では和が dense と一致しないため、`distill-sparse` で router と expert を学習します。
- GGUF 書き出し時は `export-mixtral --expert-scale k`（または `export-gguf --expert-scale auto`）が必須です。
  llama.cpp は router を合計 1 に再正規化するため、w2 を k 倍して「和」の意味を保ちます。

## クイックスタート

```powershell
# 1) dense -> E=8 に厳密分割（再構成誤差 0 を確認）
python -m dense2moe convert --src <dense_hf> --out moe8 -E 8 -k 8 --exact --verify-inline

# 2) sparse 蒸留（teacher は元の dense モデルでも、変換済み MoE でも、より大きい同系モデルでも可）
python -m dense2moe distill-sparse `
  --teacher <dense_hf> --student moe8 --k 7 `
  --tokens tokens.npy --steps 10000 --lr 2.5e-4 --kd-weight 1.0 --ce-weight 0.5 `
  --out run-k7

# 3) HF Mixtral 形式に書き戻し -> GGUF 化（llama.cpp）
python -m dense2moe materialize-sparse --base moe8 --npz run-k7/experts_final.npz --out hf --k 7
python -m dense2moe export-mixtral --dir hf --out mixtral --expert-scale 7
python <llama.cpp>/convert_hf_to_gguf.py mixtral --outfile model-f16.gguf --outtype f16
```

`materialize-sparse` は既存の `--out` ディレクトリを拒否します（上書きは `--force`）。

- 学習対象は expert 重み（E 個）と router `[E, H]` のみです（attention は既定で凍結）。
- forward は llama.cpp の Mixtral routing と同一です: `out = Σ_{e∈top-k} softmax(top-k logits)_e · k · F_e(h)`。
- 損失は `kd_weight·KL(teacher‖student, T=2) + ce_weight·CE + lb_weight·load-balance` です。

## teacher（蒸留元）の選択肢

`--teacher` には次の 3 種類を渡せます。dense か MoE かは自動判定されます。

| teacher | 例 | 用途 |
|---|---|---|
| **元の dense モデル（推奨）** | 変換前の HF ディレクトリ | 元のフルサイズモデルをそのまま蒸留元にする |
| 変換済み E=8 MoE | `--teacher moe8` | 従来どおり（全 expert の和として読む。dense と数学的に等価） |
| **より大きい同系モデル** | `--teacher llm-jp-3-1.8b-instruct3` | 同じ tokenizer/vocab ならサイズ違いで可（大きい teacher → 品質向上が期待できる） |

- teacher は student と同じ **tokenizer/vocab** が必要です（vocab サイズ不一致は明示エラー）。
- 大きい teacher が GPU に載らない場合は `--teacher-device cpu --teacher-dtype float32` を使います。
- teacher は `forward.py` が対応するアーキテクチャのみ（llama 系、silu、attention_bias / rope_scaling なし）。

### 8GB VRAM でのメモリ目安

| student | teacher | teacher を GPU に置く場合 | 8GB での可否 |
|---|---|---|---|
| 440m sparse | 440m dense (bf16, 約0.9GB) | 学生＋勾配＋Adam と合計 ~5GB | 可 |
| 440m sparse | 1.8B dense (bf16, 約3.6GB) | 合計 ~8GB 超 | CPU 推奨（約30秒/step） |
| 440m sparse | 7B dense (bf16, 約14GB) | 不可 | CPU / 大容量 GPU |

## E（expert 数）の選び方

- 変換できる E は `intermediate_size` の約数のみです（例: 3584 → 2, 4, 7, 8, 14, 16, 28, 32, 56, 64）。
- 量子化の都合:
  - `q4_0` / `q8_0` は expert 幅が 32 の倍数であること（E=8 の 448、E=14 の 256、E=16 の 224 は可。E=32 の 112 は不可）。
  - K-quant は expert 幅が 256 の倍数であること（3584 では **E=14** が該当）。
- 実測（440m・k=E の dense 等価モデル、RTX 4060 Ti / llama-bench tg128）:

| E | expert 幅 | f16 tg128 | 量子化 | 備考 |
|---|---|---|---|---|
| 8 | 448 | 295.5 tok/s | q4_0 282MB | 標準 |
| 14 | 256 | 277.3 tok/s | **q4_K_M 275MB** | K-quant 可 |
| 16 | 224 | **92.9 tok/s** | q4_0 267MB | f16 は大幅に遅い |

- E を増やして k/E を下げると「本物の sparsity」は上がりますが、dense 変換スタートでは
  「k=E の完全一致」からの乖離が大きくなり、蒸留に必要なデータ・時間が増えます。
  本レシピのスイートスポットは **E=8, k=6〜7** です。

## 実測結果（llm-jp-3-440m-instruct3, 日本語）

E=8（8 個の expert）のモデルで、トークンごとに k 個だけを使います（k=7/8 は 8 個中 7 個）。

- モデル: 447M params, 16層, hidden 1024, intermediate 3584, vocab 99584（Apache-2.0）
- 環境: RTX 4060 Ti 8GB / Ryzen 9 5900X / RAM 128GB / llama.cpp build `e70e4b95b`
- 評価: wiki held-out（日本語Wikipedia、ctx256、40chunks=10,240トークン）、
  指示文 held-out（dolly-ja + oasst2-ja の held-out 400例、40chunks）

### 品質（llama.cpp PPL, ctx256）

| model | wiki PPL | dense比 | 指示文 PPL | dense比 |
|---|---|---|---|---|
| dense (k=8/8) | **31.87** | — | **13.17** | — |
| sparse k=7/8（wiki 蒸留） | 39.27 | +23.2% | 24.90 | +89.1% |
| sparse k=6/8（wiki 蒸留） | 39.11 | +22.7% | 25.31 | +92.2% |
| sparse k=7/8（指示データ蒸留） | 44.49 | +39.6% | **15.18** | **+15.3%** |
| **sparse k=7/8（wiki+指示 混合）** | **41.06** | **+28.8%** | **15.64** | **+18.7%** |
| **sparse k=6/8（指示70/30）** | **39.43** | **+23.7%** | 17.91 | +36.0% |

- 蒸留データのドメインが支配的です。生 Wikipedia だけで蒸留すると wiki PPL は良い一方で
  **instruction-following が壊れます**（指示文 PPL +89%）。指示データで蒸留すると回復します（+15%）。
- PPL だけでは品質を測れません。k=6 は wiki PPL で k=7 と同等ですが、wiki 蒸留のみでは自由生成が崩壊しました
  （→ 生成サンプルでの確認が必須）。

### 速度（llama-bench, -ngl 99, 3回平均）

| model | pp512 (tok/s) | tg128 (tok/s) |
|---|---|---|
| dense k=8/8 f16 | 22,036 | 305.7 |
| sparse k=7/8 f16 | 21,799 | 322.8 (+5.6%) |
| sparse k=6/8 f16 | 28,599 | 341.4 (+11.7%) |
| **sparse k=7/8 混合 q4_0** | **34,287** | **640.2（dense f16 の 2.1倍）** |

- f16 の速度向上は控えめ（+6〜13%）です。ファイルサイズ・メモリは E=8 のまま変わらないため、
  **量子化と組み合わせたときに実用的な速度**になります。
- 量子化（k=7/8 混合モデル、wiki PPL 40ch）: f16 41.06 / q8_0 456MB 41.11（+0.1%）/
  **q4_0 284MB 41.84（+1.9%）**。

### 生成サンプル（チャットテンプレート）

- k=7/8 混合モデル「こんにちは。元気ですか？」→「私はAIであり、個人的な感情や感情を持つことはありません。しかし、どのようなお手伝いも可能です。何かお手伝いできることはありますか？」
- k=6/8 指示モデル「日本の首都はどこですか？」→「日本は「東京」と呼ばれる都市です。首都は東京です。…」
- 440m モデルの知識限界による事実誤認は残りますが、繰り返し崩壊・フォーマット崩壊は解消しました。

## ルーティング監査（重要）

「sparse と名乗っていても、実際は層ごとに固定の expert を落としているだけ」という状態（実質 fold）に
なることがあります。次の指標で監査できます（今回の実測）:

| model | 隣接トークンで選択集合が変化 | 層あたりユニーク選択集合 | 固定集合の層 | 重みの一様性 |
|---|---|---|---|---|
| k=7/8 混合 | 平均 **9.6%** | 平均 3.4 | **9/16 層が固定** | ほぼ一様 |
| k=6/8 指示 | 平均 **49.6%** | 平均 9.2 | 1/16 層のみ | ほぼ一様 |
| k=7/8 wiki | 平均 10.5% | 平均 3.6 | 9/16 層 | ほぼ一様 |

- **計算・メタデータは本物の sparse**: llama.cpp は毎トークン k 個だけを評価し、
  GGUF の `expert_used_count` も k になります。GGUF とチェックポイントの router 重みは 16/16 層で完全一致。
- ただし k=7/8 モデルは router が「層ごとに固定の expert 集合＋ほぼ一様な重み」に収束しやすく、
  実質 fold に近い挙動でした（動的なのは早期層と最終層のみ）。
- 原因: 教師が「全 expert の和」なので、k=E−1 の最適解が「1 expert を残りに畳み込む固定解」になりやすい。
  load-balance 重み 0.02 では静的解でも損失が小さい。
- 改善策: load-balance 重みの強化（0.3〜1.0）、router の入力依存性を促す正則化、探索
  （`--explore-prob`）を入れた再学習。`fmoe` の `distill-sparse` にはこれらのフラグがあります。

## 限界

- ファイルサイズ・メモリは E=8 のまま変わりません（active 計算だけが減ります）。削減したい場合は `fold` を使ってください。
- 品質は蒸留データと学習量に強く依存します。440m の日本語実験では 10〜11M トークンの蒸留で上記の結果でした。
- 440m モデル自体の知識・推論力に限界があります（dense でも同様）。
- 24B 級の検証はローカル 8GB では困難です（クラウド GPU が必要）。
- router が固定集合に収束する問題は未解決で、上記の監査と改善フラグで対処する段階です。

## 再現

`%TEMP%` や絶対パスは環境依存のため、上記のクイックスタートのプレースホルダを自分のパスに置き換えてください。
日本語 440m の実験で使ったデータ・評価手順は `docs/` とは別に、本リポジトリには含まれません
（モデル・データのライセンスに従ってください）。

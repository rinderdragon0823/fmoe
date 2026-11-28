# 強制MoE変換器 / fmoe — 設計メモ

`dense2moe` の stage 1 は「密な FFN を、関数を変えずに Mixtral 形式へ分割する」。
stage 2 の **強制MoE変換器 / fmoe** は、その分割結果を前提に
**「厳密な基準点から出発して、予算に合わせて削る」** ツールである。

```
dense checkpoint
   │  stage 1: dense2moe convert     （lossless / 証明可能）
   ▼
Mixtral-style MoE  （k = E, router = 1 で dense と厳密一致）
   │  stage 2: fmoe
   │    oracle  … 到達可能な誤差の下限を測る
   │    fit     … 学習なしで router を当てる
   │    squeeze … k を連続的に下げて曲線を出す
   │    allocate… 感度×頻度で bit を配る
   │    pack    … 量子化して保存し、戻して検証する
   ▼
量子化済み MoE artifact + 監査用 manifest
```

## 1. lossless-then-squeeze

順序が重要である。先に厳密な分割を作り、その上で圧縮する。

* stage 1 の分割は**関数を変えない**。したがって「圧縮誤差」「k を下げた誤差」を、
  モデル全体の再学習なしに**基準点からの差分**として測れる。
* いきなり量子化・間引きをすると、「どこまでが分割の誤差で、どこからが圧縮の誤差か」
  が分からなくなる。fmoe は常に `oracle`（厳密な最良選択）と比較する。
* `prove` はこの基準点が本当に厳密かを、変換済みディレクトリに対して再確認する。

## 2. 厳密再構成不変量

SwiGLU の FFN を

```
FFN(h) = W_down · ( act(W_gate · h) ⊙ (W_up · h) )
```

とする。中間次元 `I` を任意の分割 `{S_1 … S_E}` に分け、

```
W_down^e = W_down[:, S_e],  W_gate^e = W_gate[S_e, :],  W_up^e = W_up[S_e, :]
```

とすれば、`act` と `⊙` が要素ごとであることから、各中間ユニットはちょうど一度だけ
和に現れる：

```
Σ_e W_down^e · ( act(W_gate^e · h) ⊙ (W_up^e · h) ) = FFN(h)
```

**なぜ成り立つか**：分割しているのは「中間次元」であり、FFN はその次元に沿った
要素ごとの非線形と、それに続く線形和だから。隠れ次元を分割するのではないので、
非線形の前後で項が混ざらない。並び替え（contiguous / norm / random）も分割の一種で
あるため、どの grouping でも成立する。

**成立条件**：`k = E` かつ router の重みがすべて `1.0`（`--router-mode none`）。
softmax による再正規化をしない。`down_proj.bias` は分割できないので 1 回だけ加える
（stage 1 と同じ規約）。

**数値**：float64 で計算した `prove` の最大絶対誤差は tiny モデルで `~1e-15`。
これは浮動小数点の和の順序によるもので、代数的には 0 である。`oracle` の `k=E` は
`rel_error < 1e-6` を `exact=True` として報告する（表示上は `1.00000000`）。

## 3. なぜ training-free か

fmoe が推定するのは **router `[E, H]`（+ 任意の bias）だけ** である。

* ネットワークは凍結。backprop なし、optimizer なし、epoch なし。
* 入力は「キャッシュ済みの層ローカルな hidden states」と「oracle が選んだ subset」だけ。
* 推定は閉形式リッジ回帰：

```
scores = ((h - mu) / sd) @ W.T + b
W, b   = argmin || (2T - 1) - [h, 1] [W; b] ||² + λ||W||²
```

  1 回の正規方程式ソルブで終わる。多ラベル（どの expert を選ぶか）の最小二乗代理であり、
  推論時の選択は scores の top-k（Mixtral と同じ契約）。
* 誤差評価も**層ローカルな active path** で行う。モデル全体を回さないので、
  「変換ツール」であって「再学習ツール」ではない。
* `router_fit` は train/val に分割し、chance level（top-k 一致率 `k/E`、
  完全一致 `1/C(E,k)`）と並べて表示する。val が chance を超えないなら、
  その router は使うべきではない、と分かる。

**帰結**：router の品質は「その層の活性と expert の寄与がどれだけ線形に分離できるか」
に依存する。分離できない層では oracle と router の差が大きい、という事実を
`squeeze` がそのまま表示する（隠さない）。

## 4. パイプライン各段

### 4.1 `oracle` — 到達可能な誤差の下限

各トークンについて全 `C(E,k)` 部分集合を列挙し、

```
argmin_S || y_dense - Σ_{e∈S} y_e ||₂
```

を求める。`k` が `E` に近いときは「除外する側」を列挙して `C(E, E-k)` で計算する。
`k=E` は全 expert の和（分割の恒等式）で、誤差は数値誤差のみ。
返すもの：トークンごとの最良 subset、残差、集約相対誤差、expert ごとの選択回数。
`C(E,k)` が大きすぎる場合は列挙せずエラーにする（`--max-subsets`）。

### 4.2 `fit` — 学習なし router

上記の閉形式リッジ。`--out` で `.npz` に保存し、`squeeze --router` で再利用できる。
Mixtral の router テンソルは `[E,H]` で bias を持てないため、fmoe は `(W, b)` を
解析用に保持する（モデルへ書き戻す際の制約は §6）。

### 4.3 `quant` — per-group / per-tensor、2〜8 bit

各グループ（`group_size`、`mode=tensor` なら全体）で min/max を取り、affine 量子化：

```
s    = (hi - lo) / (2^bits - 1)
zero = -lo / s
q    = clip(round(v/s + zero), 0, 2^bits - 1)
v̂    = (q - zero) · s
```

定数グループは厳密（`q=0, v̂=lo`）。非定数グループの丸め誤差上界は `s/2`。
コードは **little-endian / LSB-first のビットパック**で、`ceil(numel·bits/8)` バイト。
6/3/2 bit は本当に 8 bit より小さい。scale/zero はグループごとに float32 で 8 バイト。
誤差は重み MSE だけでなく、`refmlp` を通した **expert 出力の相対 L2 誤差**でも測る。

### 4.4 `allocate` — 感度×頻度の water-filling

`D_e(b)` = expert `e` を `b` bit にしたときの**出力**相対誤差。
`freq_e` = top-k に expert `e` が入る確率（`Σ freq_e = k`）。
予算 `B` の下で

```
minimize  Σ_e freq_e · D_e(b_e)
subject to Σ_e bytes_e(b_e) ≤ B,   b_e ∈ {8,6,4,3,2}
```

を貪欲法（最小 bit から開始し、「追加 1 バイトあたりの誤差改善」が最大の昇格を買う）で解く。

**file bytes と active bytes は別物**：

* file bytes = `Σ_e bytes_e`（ディスク/RAM のコスト）
* active bytes/token = `Σ_e freq_e · bytes_e`（推論時に実際に読む量）

`k` を変えても file bytes は変わらない。変わるのは active bytes だけ。
だから表には両方を出す。`--allow-drop` を付けたときだけ、予算に収まらない場合に
低頻度 expert を落とす。落とすと `E` が減り `k/E` も変わるので、`E_eff` / `k_eff` と
「router の再 fit が必要」を明示する。

### 4.5 `squeeze` — 連続ダイヤル

`k = E … 1` について、同じ隠れ状態・同じ bit 配分で

* oracle の相対誤差（最良選択）
* fitted router の相対誤差（実際に使う選択）
* active bytes/token（oracle 頻度 / router 頻度）
* 推定 active パラメータ数

を並べ、JSON 曲線も書き出す。`--budget-bytes`（active bytes/token）または
`--target-active`（active params）を渡すと、**予算内で最大の k**（= 最も高精度な点）を
自動選択する。file bytes は k に依存しないので、この自動選択には使わない。

### 4.6 `pack` / `dequant-check`

Mixtral 風のテンソル名はそのままに、expert の `*.weight` を `U8` のビットパックへ、
`<name>.scale` / `<name>.zero` を `F32` で併置する。`quant_manifest.json` に
テンソルごとの bits / group_size / 元 shape / packed_bytes / scale・zero 名 / 誤差上界を記録。
`dequant-check` は manifest を読んで復元し、参照ディレクトリと比較して
「上界以内か」「未量子化テンソルがビット一致か」を検査する。

**GGUF はこの段階では対象外**。理由：GGUF はファイル全体のレイアウト・
メタデータ・量子化ブロック形式（Q4_K 等）が別物で、Mixtral の expert 名を保った
safetensors artifact とは検証手順が共有できない。将来課題として、
(a) ブロック量子化形式の追加、(b) GGUF writer、(c) llama.cpp でのロード検証、
を別 stage に分けるのが妥当。

### 4.7 `auto` — モデル全体を 1 回で配分する

`allocate` は 1 層ずつ、人間が層を選んで実行する前提だった。`auto` はその手作業を
なくし、**全層を 1 つのバイト予算で同時に配分する**。

1. `mlp.experts.{e}.*` を持つ層をヘッダだけで列挙し、見つかった層数を表示する。
2. 隠れ状態は `--hidden-dir/layer{N}.npy`（または `.npz`、キー `h` か先頭キー）。
   無い場合はエラー。`--allow-synthetic` を付けたときだけ seed 付き正規乱数で代替し、
   **「コーパス統計ではない」ことを警告に明記する**。
3. 層ごとに `oracle`（頻度）と `allocate.distortion_table`（`D_e(b)`, `bytes_e(b)`）。
4. 全 `(layer, expert, bits)` 候補に対する**グローバルな water-filling**。
   全 expert を最小 bit から開始し、

   ```
   gain = freq_e · (D_e(b_old) − D_e(b_new)),  cost = bytes_e(b_new) − bytes_e(b_old)
   ```

   の `gain/cost` が最大の昇格を 1 つずつ適用する。次に最良の昇格が残り予算を
   超えた時点で停止する。層ごとの比例配分ではなく、層をまたいで競合させる。
   昇格順は予算に依存しないため、予算を増やすと必ず同じ列の続きになる
   （＝重み付き歪みは予算に対して単調非増加）。
5. `--auto-k`：層ごとに `k` を選ぶ。`k = 2..E` について
   `g_k = (err(k−1) − err(k)) / (active_bytes(k) − active_bytes(k−1))`
   （active bytes は 4-bit で価格付け、4 が無ければ中央の bit）を計算し、
   **モデル全体の `g_k` の中央値**をしきい値として、各層で `g_k ≥ 中央値` を満たす
   **最大の k** を採用する。最後の 1 段（k=E）が最も効率的なら k=E が選ばれ、
   何も削らない。`E=1` の層は k=1。
6. `--plan-out`：`{"layers": [{"layer", "E", "k", "rows": [...]}]}`。
   `pack.load_plan` がそのまま読める形なので、`pack --plan` で同じ bit が再現される。
7. `--pack-out DIR`：plan で pack し、`dequant_check` を `--dir` に対して実行して
   `PASS`/`FAIL` と最悪テンソルを表示する（FAIL なら終了コード 1）。

表には **file bytes**（チェックポイントの大きさ）と **active bytes/token**
（`Σ freq_e·bytes_e`、`Σ freq_e = k`）を別列で出し、混同しない。

## 5. ファイル構成

| ファイル | 役割 |
| --- | --- |
| `refmlp.py` | 1 層 MLP の numpy forward（swiglu / up-down、silu/gelu/relu/tanh、bias） |
| `archmap.py` | MLP 命名規約の検出と正規化（9 ファミリ、転置/分割のみの純変換） |
| `oracle.py` | 層の読み込み・dense 再構成・全 subset 探索・`prove` |
| `router_fit.py` | 閉形式リッジ router、train/val、保存/読込 |
| `quant.py` | affine 量子化、bit packing、出力誤差 |
| `allocate.py` | `D_e(b)` 表、water-filling、file/active bytes |
| `squeeze.py` | k 曲線、auto-pick、JSON |
| `pack.py` | 量子化 artifact の書き出し・復元・検証 |
| `auto.py` | 全層の自動パイプライン（発見→oracle→グローバル配分→plan→pack） |
| `place.py` | VRAM/RAM/SSD のメモリ階層プランナー（freq·bytes/bw の貪欲、`--joint`） |
| `train.py` | torch による router / scale / expert の学習（層ローカル、k=E 恒等式チェック、checkpoint/resume） |
| `tokenizer_lite.py` | 依存なしの `tokenizer.json` 読み取り（BPE / Unigram、近似である旨を明記） |
| `mixtral_hf.py` | 変換済みディレクトリ → HF-Mixtral レイアウト（リネームのみ、ストリーム、`--expert-scale`） |
| `collapse.py` | surgery の厳密な逆実行（expert 連結・permutation・bias・archmap 逆変換） |
| `hf_native.py` | collapse 結果を元アーキテクチャの HF レイアウト + config で書き戻す |
| `gguf_export.py` | capability matrix / mode 選択、llama.cpp の取得・隔離 venv・`convert_hf_to_gguf.py` の実行（GGUF を自前で書かない） |
| `verify_gguf.py` | `llama-completion` / `llama-perplexity` を走らせ、arch・expert 数・PPL を解析（`--expect-ppl`） |
| `tests/test_stage2.py` | oracle→fit→squeeze→allocate→pack の E2E |
| `tests/test_auto.py` | `auto` の E2E（予算・auto-k・plan 再現・合成警告） |
| `tests/test_place.py` | `place` の E2E（容量・偏り・plan-in・joint・HW 自動検出） |
| `tests/test_gguf.py` | Mixtral リネーム（bit 一致・拒否系）+ 合成モデルの GGUF E2E |
| `tests/test_export_modes.py` | capability matrix / auto mode / collapse ビット一致 / 実チェックポイント E2E |
| `tests/test_archmap.py` | 9 規約の検出 + 元アーキテクチャ意味論での数値一致（k=E） |

CLI は既存の `estimate / plan / convert / verify / inspect` を保ったまま、
`oracle / fit / squeeze / allocate / pack / dequant-check / prove / auto / place /
export-mixtral / export-gguf / gguf-check` を追加する。

### 5.1 アーキテクチャアダプタ `archmap`

`convert` は以前 `*.mlp.{gate,up,down}_proj` しか読めなかった。`archmap.py` は
テンソル名から規約を検出し、各層を canonical `[I,H]` / `[H,I]` に写す。
config の `model_type` は警告用の照合だけで、判定は常にテンソル名が優先される。

| 規約 | 保存形式（原文） | 変換 |
| --- | --- | --- |
| llama / updown | `mlp.{gate,up,down}_proj` | 恒等 |
| phi3 | `mlp.gate_up_proj` `[2I,H]` | 行を gate / up に分割 |
| gpt2 | `mlp.c_fc` `[H,I]` / `c_proj` `[I,H]` | 両方転置 |
| falcon / bloom | `mlp.dense_h_to_4h` / `dense_4h_to_h` | 両方転置 |
| mpt | `ffn.{up,down}_proj` | 別名のみ、転置なし |
| bert | `{intermediate,output}.dense` | 両方転置（encoder のみ） |
| t5 | `DenseReluDense.{wi_0,wi_1,wo}` | 全て転置、gated GELU |

変換は view/transpose/split のみで数値を変えない。各ファミリについて、
元の意味論（Conv1D の `x·W`、fused の行順、T5 の `act(wi_0)·wi_1`）で dense FFN を
再計算し、k=E・ones-router の expert 和と `max abs diff < 1e-5` で一致することを
`tests/test_archmap.py` が検証する。層ごとに規約が食い違う場合は変換を拒否する。

## 6. 正直な限界

* **層単位のコマンド**：`oracle` / `fit` / `squeeze` / `allocate` は今も 1 層ずつ。
  多層の集約と層ごとの bit 配分は `auto` が行うが、`auto` 自身も層ごとの
  `D_e(b)` を独立に測っており、層間の誤差伝播（前段の量子化誤差が次段の入力に
  なること）はモデル化しない。
* **隠れ状態**：実モデルの hidden states は torch/transformers なしでは生成できない。
  `--hidden h.npy` で校正データを渡すか、`--tokens` の合成データを使う。
  合成データの数値は「その層の重みに対する性質」であり、実コーパスの分布ではない。
* **MoE GGUF は Llama 系のみ**：gpt2/falcon/mpt/bert/t5/phi3/gpt_neox には llama.cpp 側に
  MoE グラフが無い。それらは collapsed（元の dense レイアウト）でしか出せず、それは
  MoE ではなく元モデルそのもの。BERT は埋め込み専用、T5 は encoder のみで、変換はできても
  生成・PPL は測れない（capability matrix に明記）。
* **router の bias**：Mixtral の `mlp.gate.weight` は `[E,H]` のみ。fmoe の fit は
  bias を持つが、モデルへ書き戻す経路は未実装（解析・比較用）。
* **`pack` の bit 配分**：`--plan` を渡せば expert ごとの bit が使われる
  （`allocate --plan-out` / `auto --plan-out`）。ただし量子化器は affine int のみで、
  trellis / TCQ / ブロック形式（Q4_K 等）は未実装。
* **`auto` の最適性**：貪欲法であり厳密な大域最適ではない。「次に最良の昇格が
  予算を超えたら停止」するので、より安い低効率の昇格で穴を埋めない。
  歪みは expert ごとに独立に測り、同時量子化の相互作用は無視する。
* **`auto` の計算量**：`oracle` は `C(E,k)` を列挙するため、大きい `E` と中間の `k`
  では実行できない（`--max-subsets`）。`--auto-k` は実行不能な `k` を飛ばすが、
  固定 `--top-k` が上限を超える場合は件数を添えてエラーにする。
* **drop**：落とした expert の誤差は「その expert の出力エネルギー全体」として
  保守的に扱う。落とした後の router 再 fit は自動では行わない。
* **数値**：`refmlp` の GELU は A&S 7.1.26 近似（`|err| < 1.5e-7`）。SiLU は厳密。
  `prove` の厳密性は float64 の和の順序に依存し、`~1e-15`。
* **単調性**：`k` を下げると誤差が増える、という性質は直感的には成り立つが、
  任意の重みに対する定理ではない（最良 k-subset は最良 (k+1)-subset の部分集合とは
  限らない）。テスト用の構造化モデルでは厳密に単調だが、実モデルでは集約値が
  単調でない区間があり得る。`squeeze` は実測値をそのまま出す。
* **量子化の上界**：`bound` はグループごとの `s/2` の最大値 + float32 の slack。
  実際の最大誤差はこれ以下であることを `dequant-check` が確認する。
* **モデル全体の再学習はしない**。品質は router の線形分離性と oracle の誤差下限で
  決まる。改善したい場合は router の表現力（bias、非線形、層ごとの fit）を上げる
  必要があり、それはこのツールの範囲外。

## 7. テスト

`tests/test_stage2.py` は、stage 1 と同じ流儀で作った tiny モデル（expert が hidden の
ブロックを所有する構造）に対して、

1. `refmlp` の手計算一致と分割不変量
2. `k=E` の厳密性、`k` を下げたときの単調な劣化、`k=1` が活性ブロックを選ぶこと
3. router fit の val 精度が chance を上回ること
4. squeeze 曲線の単調性・JSON・auto-pick
5. allocate が予算内に収まり、低頻度 expert から bit を削ること
6. 2/3/4/6/8 bit のパック往復と誤差上界
7. `examples/tiny_moe` に対する `prove`
8. 7 つの CLI サブコマンドのスモーク

を検証する。`tests/test_auto.py` は 2 層の構造化モデルに対して、層の発見、
グローバル予算の厳守と utilisation、より小さい予算がより良い歪みを出さないこと、
`--auto-k` が `k ≤ E` かつ `k=E` より active bytes が少ないこと、plan が
`pack.load_plan` を通り `pack --plan` が manifest の bit を一致させること、
隠れ状態ファイル欠落が `--allow-synthetic` なしで失敗し、合成時は警告が出ること、
pack 後の `dequant-check` が PASS することを検証する。
`tests/test_place.py` は同じ構造化モデルに対して、容量が決して超えないこと
（VRAM 0 と `--reserve-vram` を含む）、最も熱い expert が VRAM・最も冷たい expert が SSD に
入ること、VRAM を増やしても ms/token が悪化しないこと、k-hot が all-experts より厳密に
小さいこと、`--plan-in` の bit 幅が `quant` の実パック長と一致すること、`--joint` が
`--max-distortion` を守り決定的で、実行不能な上限を明快に拒否すること、
`8GB`/`64GB`/`1.2TB` の解釈と `--hardware auto` のフォールバックを検証する。
既存 67 テストと合わせて 94 テスト、実行時間は約 6 秒。

## 8. メモリ配置プランナー `place`

`auto` は「何 bit か」を決める。`place` は「そのバイトがどこに住むか」を決める。
Strata の実体はこの 2 つで、`k << E` のとき 1 トークンが触る expert は数個だけなので、
27B 級 MoE を 8GB GPU + 64GB RAM で回す、というのが狙い。

### 8.1 コストモデル

```
expected_ms_per_token = 1e3 · Σ_e freq_e · bytes_e / bw(tier_e)
```

* `freq_e` は `auto` と同じ oracle の top-k 選択確率（Σ freq_e = k）
* `bytes_e` は `pack` と同じ式：`ceil(numel·bits/8)` のコード + グループあたり 8 B、
  bias は f32 のまま（`quant.expert_nbytes` と一致することをテストで確認）
* tier は VRAM（`--vram-bw`）、RAM（PCIe 越しなので `min(--ram-bw, --pcie-bw)`）、
  SSD（`--ssd-bw`）。容量は `8GB`/`64GB`/`1.2TB` を受け付ける（`auto.parse_bytes`）

**k-hot**（1 トークンが実際に触るバイト、Σ freq_e = k）と **all-experts-hit**
（全 expert を毎トークン読む上界）を必ず両方出す。片方で代用しない。
tier ごとに expert 数・バイト・デコード仕事のシェア・ms/token も出す。

### 8.2 割り当て（貪欲）

容量制約付き小数ナップサックの貪欲：`freq_e / bytes_e` の降順に、VRAM に入れば VRAM、
だめなら RAM、残りは SSD。**厳密最適ではない**（expert のサイズが等しいときは freq 順と
一致するが、`--plan-in` でサイズが違うと近似になる）。表と JSON にその旨を明記する。
`--plan-in`（`auto --plan-out` の出力）を渡すと bit 幅がそのままパック長になる。
`--hardware auto` は RAM と NVIDIA VRAM（`nvidia-smi`）を検出して表示し、失敗時は
既定値（8GB / 64GB）に落ちてその旨を出す。`--reserve-vram` は attention/embedding など
dense 残差用の余白で、VRAM 予算から差し引く（この planner は dense 側を計画しない）。

### 8.3 `--joint`：bits と tier を同時に

全 expert を最大 bit・最遅 tier から開始し、`--max-distortion`
（既定：`--plan-in`/uniform `--bits` のベースライン歪み、`D_e(b)` は `allocate` と同じ表）
を予算として、「歪み増加あたりの ms 短縮」が最大の降格を 1 段ずつ適用する。
各段で tier の再パックを行い、実際の ms が悪化する候補は採用しない（前線の単調性）。
歩いた Pareto 前線を数点表示し、最大 bit でも上限を満たせないときは
「達成可能な最良値」を添えて拒否する。

### 8.4 出力 `fmoe-place-v1`

`hardware`（使用した容量・帯域・検出結果）、層ごとの `experts`（freq/bits/tier/bytes）、
`tensors`（テンソル名ごとの bits/tier/bytes：runtime がそのまま使える）、`totals`
（k-hot と all-experts の両方）、`frontier`、`caveat`。帯域は実測ではなく入力値なので、
「モデルベースの推定であり実測 tok/s ではない」ことを必ず表示する。

## 9. GGUF エクスポート（llama.cpp）

GGUF は自前で書かない。**上流の `convert_hf_to_gguf.py` に渡せる形に整える**のが
`mixtral_hf` の仕事で、トークナイザ・メタデータ・アーキ判断は upstream のまま使う。

### 9.1 なぜ HF-Mixtral 経由か

`convert` の出力は Mixtral の *形* だが名前が違う（`mlp.experts.E.gate_proj.weight`、
層 prefix も元モデルのまま）。llama.cpp の Mixtral 対応は
`model.layers.N.block_sparse_moe.*` しか読まないので、名前と `config.json` だけを
書き換える（テンソルは読んで書き直すだけで数値は触らない）。

| 変換後 | Mixtral |
| --- | --- |
| `mlp.experts.{e}.gate_proj.weight` | `block_sparse_moe.experts.{e}.w1.weight` |
| `mlp.experts.{e}.up_proj.weight` | `block_sparse_moe.experts.{e}.w3.weight` |
| `mlp.experts.{e}.down_proj.weight` | `block_sparse_moe.experts.{e}.w2.weight` |
| `mlp.gate.weight` | `block_sparse_moe.gate.weight` |

Mixtral に対応物が無いテンソル（fused `c_attn`、Qwen3 の `q_norm`、expert bias、
共有 `down_proj.bias`）は**名前を挙げて拒否**する。黙って落とすと別モデルになるため。
`down_proj.bias` だけは `--drop-shared-bias` で明示的に落とせる（警告付き）。

### 9.2 正規化の問題と `--expert-scale`

HF Mixtral / vLLM / llama.cpp は router の選択重みを **和が 1 になるよう再正規化**する。
ones-router・k=E では 1/E ずつになるので、実行時は「expert の和」ではなく「平均」になる。
`convert` の不変量は和なので、`--expert-scale auto`
（`config.dense2moe.exact_reconstruction.holds` が真のときだけ E 倍）で
expert の `w2` を float32 で E 倍し、実行時の 1/E を打ち消す。実測（SmolLM2-135M, E=4, k=4, f16, ctx 128）:

```
dense 元 GGUF                       PPL 19.1524
変換後（scale なし）                PPL 277679.75
変換後（--expert-scale auto）       PPL 19.1520
```

いずれも `arch = llama`, `n_expert = 4`, `n_expert_used = 4` としてロードされる
（llama.cpp は MoE を `llama` アーキのまま expert 数で扱う）。
k < E はこの倍率では救えない（別ネットワークなので PPL で確認する）。

### 9.3 取得と隔離

`gguf_export` は (1) llama.cpp の GitHub リリース（CPU ビルド）をスクラッチに落とし、
(2) `convert_hf_to_gguf.py` だけを sparse clone し、(3) `uv venv` で
`tools/dense2moe/.venv-gguf` を作って `gguf`/`transformers`/`sentencepiece`/CPU `torch`
を入れる。システム Python には触らない。`DENSE2MOE_GGUF_NO_NET=1` で
ネットワークを禁止でき、その場合は不足物を名指しして失敗する。

### 9.4 検証は上流バイナリで

`gguf-check` は `llama-completion -m f.gguf -p ... -n N -no-cnv` と
`llama-perplexity -m f.gguf -f corpus -c 128` を実行し、`general.architecture`、
`n_expert`/`n_expert_used`、`Final estimate: PPL = ...` を解析して返す。
b12777 の `llama-cli` はチャット REPL に入り `>` やテンプレート記号を生成テキストに混ぜるため、
生テキストには `llama-completion` を使う（無いビルドのみ `llama-cli --no-jinja` に
フォールバックし、どちらを使ったかを報告に残す）。
`--expect-ppl` と `--ppl-tol` を渡すと PPL を回帰テストとして扱い、外れたら exit 1。
collapse 経路の正しさはここで初めて数値になる（壊れた逆変換は PPL の跳ねで出る）。

### 9.5 第2の経路: collapsed export（元アーキテクチャに戻す）

llama.cpp が MoE グラフを持つのは Llama/Mistral/Qwen-MoE 系だけ。gpt2/falcon/mpt/bert/t5/
phi3/gpt_neox には expert tensor の受け皿が無いので、Mixtral ラベルの GGUF はロードできない。
そこで `collapse` が surgery を厳密に逆実行し（expert 連結 → 記録済み permutation で scatter →
bias 復元 → archmap 変換の逆 → 元テンソル名）、`hf_native` が元 config を復元して
その家族の converter に渡す。丸めは発生しない（移動と scatter のみ）ので、変換→collapse は
ビット一致する（テストで max abs diff 0.0 を強制）。

* permutation は contiguous（恒等）/ random（seed+layer から再現）/ norm（元の gate/up
  ノルム依存）の3種。norm だけは分割で情報が消えるので `convert` が
  `dense2moe.grouping_perm`（base64 uint32）に記録する。記録が無い旧ディレクトリは
  `--source` で元チェックポイントから厳密に再計算できる。無ければ推測せずエラー。
* 元テンソル名は `dense2moe.mlp_sources` に記録する（`transformer.h.N.mlp.c_fc` のような
  家族ごとの綴りを再構成するため）。
* 行列の向きは層ごとに up/down 形状＋config hidden_size から解決し
  `dense2moe.mlp_orientation` に記録する。HF の falcon/bert/t5 は `nn.Linear`（`[I,H]`）だが、
  同じ名前の古い Conv1D 形式（`[H,I]`）も実在するため、片方を決め打ちすると必ず壊れる。
  （従来 `archmap` は falcon/bert/t5 を常に転置としていた＝実チェックポイントでは
  geometry 不一致で落ちるバグ。auto 解決にして両対応にした。）
* モデルにならないバッファ（gpt2/falcon の `.attn.bias` 因果マスク）は警告付きで落とす。
  transformers が再生成し、llama.cpp の converter は map できない。

### 9.6 capability matrix と mode 選択

`CAPABILITY`（family → moe_gguf / collapsed / runtime / reason）が唯一の判断材料。
`--mode auto` は「ランタイムに MoE グラフがあるか」だけを見て moe か collapsed を選び、理由を
出力する。`--mode moe` を非対応 family に要求すると、family・理由・行列を添えて失敗する
（ロードできないファイルは書かない）。`export-gguf --matrix` が同じ表を出す。
BERT（埋め込み専用）と T5（encoder のみ）は「変換はできるが生成できない」ことを表に明記する。

### 9.7 再現性とピン

llama.cpp はビルド番号 `PINNED_BUILD = 12777` に固定。見つけたバイナリの build が違えば
「unpinned」として警告を結果・表示・`--json` に載せる（黙って新しい挙動に乗らない）。
ダウンロードしたアーカイブは展開前に CRC 検証（`verify_archive`）し、壊れていればファイル名と
直し方を出す。venv は `requirements-gguf.txt`（プロジェクト内に毎回書き出す）から
`uv pip install -r` で再現できる。

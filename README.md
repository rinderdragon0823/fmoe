# fmoe

Python 繝代ャ繧ｱ繝ｼ繧ｸ蜷阪・ dense2moe 縺ｧ縲√・繝ｭ繧ｸ繧ｧ繧ｯ繝亥錐縺ｯ fmoe 縺ｧ縺吶・

**dense** 縺ｪ HuggingFace transformer 繝√ぉ繝・け繝昴う繝ｳ繝医ｒ **Mixtral 蠖｢蠑上・ Mixture-of-Experts**
繝√ぉ繝・け繝昴う繝ｳ繝医↓螟画鋤縺励∪縺吶らｷ上ヱ繝ｩ繝｡繝ｼ繧ｿ謨ｰ縺ｯ蜷後§縺ｾ縺ｾ縲√ヨ繝ｼ繧ｯ繝ｳ縺斐→縺ｫ `E` 蛟倶ｸｭ `k` 蛟九・ expert 縺縺代′譛牙柑縺ｫ縺ｪ繧翫∪縺吶・

邏皮ｲ九↑ Python + numpy 縺ｧ縺吶Ｕorch 繧・transformers 繧ゆｽｿ繧上★縲√ロ繝・ヨ繝ｯ繝ｼ繧ｯ繧｢繧ｯ繧ｻ繧ｹ繧ゅ≠繧翫∪縺帙ｓ縲ゅす繝｣繝ｼ繝・ぅ繝ｳ繧ｰ縺輔ｌ縺・safetensors 縺ｯ
繝・Φ繧ｽ繝ｫ蜊倅ｽ阪〒繧ｹ繝医Μ繝ｼ繝溘Φ繧ｰ縺吶ｋ縺溘ａ縲・00 GB 縺ｮ繝√ぉ繝・け繝昴う繝ｳ繝医ｂ髯舌ｉ繧後◆繝｡繝｢繝ｪ縺ｧ螟画鋤縺ｧ縺阪∪縺吶・
(莉ｻ諢上・蟄ｦ鄙偵Ν繝ｼ繝・`train.py` 縺縺代′ torch 繧貞ｿ・ｦ√→縺励√◎繧御ｻ･螟悶・繧ｳ繝槭Φ繝峨・
torch 縺ｪ縺励〒蜍穂ｽ懊＠縺ｾ縺吶・

```
tools/dense2moe/
笏懌楳笏 __init__.py            # public API: convert(), verify_dir(), build_budget()
笏懌楳笏 __main__.py            # CLI: python -m dense2moe <cmd>
笏懌楳笏 config.py              # tolerant HF config.json parser
笏懌楳笏 estimate.py            # parameter budget + target feasibility (the honest part)
笏懌楳笏 plan.py                # E, k, grouping strategy (contiguous | norm | random)
笏懌楳笏 router.py              # router tensor creation (uniform | random | importance | none)
笏懌楳笏 surgery.py             # streaming tensor split + shard/index/config writing
笏懌楳笏 verify.py              # structural checks, param counts, active-param math
笏懌楳笏 st_io.py               # self-contained safetensors reader/writer (incl. BF16)
笏懌楳笏 refmlp.py              # numpy forward for one MLP layer (stage 2 ground truth)
笏懌楳笏 oracle.py              # exhaustive best-k expert subset + exact-reconstruction proof
笏懌楳笏 router_fit.py          # closed-form (training-free) router fit
笏懌楳笏 quant.py               # affine per-group/per-tensor quantization, bit packing
笏懌楳笏 allocate.py            # sensitivity x frequency water-filling bit allocation
笏懌楳笏 squeeze.py             # k = E..1 curve: error vs active bytes/params
笏懌楳笏 pack.py                # bit-packed artifact + quant_manifest.json + dequant check
笏懌楳笏 auto.py                # whole-model driver: discovery -> global bits -> plan
笏懌楳笏 place.py               # memory-tier planner: VRAM / RAM-over-PCIe / SSD
笏懌楳笏 train.py               # torch training loop: router / scales / experts
笏懌楳笏 tokenizer_lite.py      # pure-python tokenizer.json reader (BPE + Unigram)
笏懌楳笏 DESIGN.md              # 蠑ｷ蛻ｶMoE螟画鋤蝎ｨ / fmoe design notes (Japanese)
笏懌楳笏 examples/
笏・  笏懌楳笏 make_tiny_dense.py # build a random tiny dense model to play with
笏・  笏懌楳笏 place_27b_estimate.py  # 27B-geometry placement estimate (no checkpoint)
笏・  笏懌楳笏 27b/config.json    # the 27B feasibility example
笏・  笏披楳笏 tiny/, tiny_moe/   # generated demo model + its MoE conversion
笏披楳笏 tests/
    笏懌楳笏 test_e2e.py        # synthetic model -> convert -> reload -> exact-sum proof
    笏懌楳笏 test_estimate.py   # budget math, 27B/3B verdicts, CLI behaviour
    笏懌楳笏 test_stage2.py     # oracle -> fit -> squeeze -> allocate -> pack E2E
    笏懌楳笏 test_auto.py       # whole-model auto pipeline E2E (budget, auto-k, plan)
    笏懌楳笏 test_place.py      # tier planner: capacities, skew, plan-in, joint, auto HW
    笏披楳笏 test_train.py      # torch training: identity, router/expert runs, reload
```

## 繧､繝ｳ繧ｹ繝医・繝ｫ / 螳溯｡・

```powershell
# from the directory that contains the `dense2moe` package (i.e. tools/)
cd fmoe
python -m dense2moe --help
```

蠢・ｦ√↑繧ゅ・縺ｯ Python 3.10+ 縺ｨ numpy 縺ｧ縺吶Ａsafetensors` 縺ｯ**莉ｻ諢・*縺ｧ縲√％縺薙〒譖ｸ縺榊・縺励◆繝輔ぃ繧､繝ｫ縺・
莉墓ｧ倥↓貅匁侠縺励※縺・ｋ縺九ｒ逶ｸ莠帝°逕ｨ繝・せ繝医〒辣ｧ蜷医☆繧九→縺阪↓縺縺台ｽｿ縺・∪縺吶ゅ◎繧御ｻ･螟悶・縺吶∋縺ｦ
`st_io.py` 蜀・鳩縺ｮ繝ｪ繝ｼ繝繝ｼ/繝ｩ繧､繧ｿ繝ｼ繧剃ｽｿ縺・∪縺吶・

## 繧ｯ繧､繝・け繧ｹ繧ｿ繝ｼ繝・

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

繝ｩ繝ｳ繝繝縺ｪ toy 繝｢繝・Ν縺ｧ縺ｮ繝・Δ:

```powershell
python examples\make_tiny_dense.py examples\tiny
python -m dense2moe convert --src examples\tiny --out examples\tiny_moe `
    --experts 4 --top-k 2 --grouping norm
python -m dense2moe verify --dir examples\tiny_moe --source examples\tiny
```

## Stage 2: 蠑ｷ蛻ｶMoE螟画鋤蝎ｨ / fmoe

Stage 1 縺ｯ蛻・牡縺悟宍蟇・〒縺ゅｋ縺薙→繧定ｨｼ譏弱＠縺ｾ縺吶４tage 2・・fmoe`・峨・縺昴・蜴ｳ蟇・↑蛻・牡繧・
蝓ｺ貅也せ縺ｨ縺励※謇ｱ縺・√◎縺薙°繧・*邨槭ｊ霎ｼ縺ｿ**縺ｾ縺吶ょｭｦ鄙偵↑縺励〒 router 繧帝←蜷医＆縺帙～k` 繧呈祉蠑輔＠縲・
繝薙ャ繝井ｺ育ｮ励ｒ譛繧ら李縺ｿ縺ｮ蟆代↑縺・ｴ謇縺ｫ驟榊・縺励∫ｵ先棡繧・manifest 莉倥″縺ｧ繝代ャ繧ｯ縺励∪縺吶りｩｳ邏ｰ縺ｪ譬ｹ諡縺ｯ
`DESIGN.md`・域律譛ｬ隱橸ｼ峨ｒ蜿ら・縺励※縺上□縺輔＞縲・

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

`--hidden h.npy`・医∪縺溘・ `h` 驟榊・繧呈戟縺､ `.npz`・峨・縲∝ｮ滄圀縺ｫ繧ｭ繝｣繝・す繝･縺励◆豢ｻ諤ｧ蛟､ `[N, H]` 繧貞・蜉帙＠縺ｾ縺吶・
謖・ｮ壹＠縺ｪ縺・ｴ蜷医・ `--tokens` 蛟九・蜷域・豁｣隕丈ｹｱ謨ｰ繝吶け繝医Ν縺御ｽｿ繧上ｌ繧九◆繧√√◎縺ｮ謨ｰ蛟､縺ｯ繧ｳ繝ｼ繝代せ縺ｮ諤ｧ雉ｪ縺ｧ縺ｯ縺ｪ縺・
縺昴・繝ｬ繧､繝､縺ｮ驥阪∩縺ｮ諤ｧ雉ｪ縺ｨ縺励※謇ｱ縺｣縺ｦ縺上□縺輔＞縲・

蜷・さ繝槭Φ繝峨′遲斐∴繧九％縺ｨ:

| command | question |
| --- | --- |
| `prove` | 縺吶∋縺ｦ縺ｮ expert 縺ｮ蜥後・萓晉┯縺ｨ縺励※ dense FFN 縺ｨ遲峨＠縺・°・域怙螟ｧ邨ｶ蟇ｾ蟾ｮ・・|
| `oracle` | *驕疲・蜿ｯ閭ｽ縺ｪ譛濶ｯ*縺ｮ k-of-E 隱､蟾ｮ荳矩剞縺ｯ縺・￥繧峨°縲√◎繧後・縺ｩ縺ｮ expert 縺・|
| `fit` | 蜊倅ｸ縺ｮ `[E,H]` 邱壼ｽ｢ router 縺後◎縺ｮ驛ｨ蛻・寔蜷医ｒ縺ｩ繧後□縺大・迴ｾ縺ｧ縺阪ｋ縺・|
| `squeeze` | 蜷・k 縺ｧ縲｛racle/router 隱､蟾ｮ縺ｨ繝医・繧ｯ繝ｳ縺ゅ◆繧頑怏蜉ｹ繝舌う繝域焚繝ｻ譛牙柑繝代Λ繝｡繝ｼ繧ｿ謨ｰ縺ｮ髢｢菫・|
| `allocate` | 繝舌う繝井ｺ育ｮ励・繧ゅ→縺ｧ縲√←縺ｮ expert 縺ｫ {8,6,4,3,2} 縺ｮ菴輔ン繝・ヨ繧貞牡繧雁ｽ薙※繧九° |
| `auto` | 蜷後§縺薙→繧貞・繝ｬ繧､繝､縺ｫ縺､縺・※荳蠎ｦ縺ｫ縲∝腰荳縺ｮ繧ｰ繝ｭ繝ｼ繝舌Ν莠育ｮ励〒 |
| `place` | 縺ｩ縺ｮ expert 縺・VRAM 縺ｫ蟶ｸ鬧舌＠縲√←繧後′ PCIe 邨檎罰縺ｧ RAM 縺九ｉ縲√←繧後′ SSD 縺九ｉ豬√ｌ繧九° |
| `pack` | 隱､蟾ｮ荳企剞蜀・〒騾・㍼蟄仙喧縺ｧ縺阪ｋ uint8 繝薙ャ繝医ヱ繝・け謌先棡迚ｩ繧呈嶌縺榊・縺・|

**繝輔ぃ繧､繝ｫ縺ｮ繝舌う繝域焚縺ｨ譛牙柑繝舌う繝域焚縲・* `k` 縺ｯ繝√ぉ繝・け繝昴う繝ｳ繝医・繧ｵ繧､繧ｺ繧貞､峨∴縺ｾ縺帙ｓ縲ょ､峨ｏ繧九・縺ｯ
繝医・繧ｯ繝ｳ縺ゅ◆繧翫↓隗ｦ繧後ｋ繝舌う繝域焚 `sum_e freq_e * bytes_e`・・sum_e freq_e = k`・峨〒縺吶Ａallocate` 縺ｯ
荳｡譁ｹ繧定｡ｨ遉ｺ縺励～squeeze --budget-bytes` 縺ｯ繝輔ぃ繧､繝ｫ縺ｧ縺ｯ縺ｪ縺乗怏蜉ｹ繝代せ繧剃ｺ育ｮ怜ｯｾ雎｡縺ｫ縺励∪縺吶・

`pack` 縺ｯ Mixtral 縺ｮ繝・Φ繧ｽ繝ｫ蜷阪ｒ邯ｭ謖√＠縺ｾ縺吶Ｆxpert 縺ｮ `*.weight` 縺ｯ繝代ャ繧ｯ貂医∩繧ｳ繝ｼ繝峨・
繝輔Λ繝・ヨ縺ｪ `U8` 繝悶Ο繝悶↓縺ｪ繧翫～<name>.scale` / `<name>.zero`・・F32`・峨′莉倬囂縺励∪縺吶Ａquant_manifest.json`
縺ｫ縺ｯ繝薙ャ繝域焚縲√げ繝ｫ繝ｼ繝励し繧､繧ｺ縲∝・縺ｮ蠖｢迥ｶ縲√ヱ繝・け蠕後・繝舌う繝域焚縲∝ｾ蠕ｩ縺ｮ隱､蟾ｮ荳企剞縺瑚ｨ倬鹸縺輔ｌ縺ｾ縺吶・
llama.cpp 縺悟ｮ滄圀縺ｫ繝ｭ繝ｼ繝峨〒縺阪ｋ繝輔ぃ繧､繝ｫ縺ｫ縺､縺・※縺ｯ [GGUF export](#gguf-export-llamacpp) 繧貞盾辣ｧ縺励※縺上□縺輔＞縲ゅヱ繝・け縺輔ｌ縺・
`U8` 謌先棡迚ｩ縺ｯ GGUF 縺ｧ縺ｯ縺ｪ縺上〕lama.cpp 縺ｧ縺ｯ繝ｭ繝ｼ繝峨〒縺阪∪縺帙ｓ縲・

### 繝｢繝・Ν蜈ｨ菴薙・ `auto`

`allocate`/`squeeze` 縺ｯ 1 繝ｬ繧､繝､繧定ｧ｣譫舌＠縺ｾ縺吶Ａauto` 縺ｯ繝ｬ繧､繝､縺斐→縺ｮ謇倶ｽ懈･ｭ繧偵↑縺上＠縺ｾ縺・

1. **discover**: `mlp.experts.{e}.*` 繝・Φ繧ｽ繝ｫ繧呈戟縺､繝ｬ繧､繝､繧偵☆縺ｹ縺ｦ・医・繝・ム繝ｼ縺ｮ縺ｿ縺ｧ・画､懷・縺励・
   菴募玖ｦ九▽縺代◆縺九ｒ蝣ｱ蜻翫＠縺ｾ縺吶・
2. **hidden states** 縺ｯ `--hidden-dir` 縺九ｉ蜿門ｾ励＠縲√Ξ繧､繝､縺斐→縺ｫ 1 繝輔ぃ繧､繝ｫ縺ｨ縺励∪縺・
   ・・layer{N}.npy`縲√∪縺溘・繧ｭ繝ｼ `h` 縺区怙蛻昴・繧ｭ繝ｼ繧呈戟縺､ `layer{N}.npz`・峨ゅヵ繧｡繧､繝ｫ縺後↑縺・ｴ蜷医・
   繝上・繝峨お繝ｩ繝ｼ縺ｧ縺吶Ａ--allow-synthetic` 繧呈欠螳壹＠縺溷ｴ蜷医□縺代√す繝ｼ繝我ｻ倥″縺ｮ豁｣隕丈ｹｱ謨ｰ繧ｵ繝ｳ繝励Ν縺御ｽｿ繧上ｌ縲・
   **縺薙ｌ繧峨・繧ｳ繝ｼ繝代せ縺ｮ邨ｱ險磯㍼縺ｧ縺ｯ縺ｪ縺・葎縺ｮ隴ｦ蜻・*縺悟・縺ｾ縺吶・
3. **繝ｬ繧､繝､縺斐→**: 鬆ｻ蠎ｦ繝吶け繝医Ν縺ｯ oracle 蜑ｲ繧雁ｽ薙※・・oracle.py`・峨・
   `D_e(b)` / `bytes_e(b)` 縺ｯ `allocate.distortion_table` 縺ｧ豎ゅａ縺ｾ縺吶・
4. **蜊倅ｸ縺ｮ繧ｰ繝ｭ繝ｼ繝舌Ν縺ｪ water-filling** 繧偵√☆縺ｹ縺ｦ縺ｮ `(layer, expert, bits)` 蛟呵｣懊↓蟇ｾ縺励※
   1 縺､縺ｮ `--budget-bytes`・・12GB`縲～12GiB`縲～512M`縲～1.5e9` 繧貞女縺台ｻ倥￠・峨・繧ゅ→縺ｧ陦後＞縺ｾ縺吶ょ推 expert 縺ｯ
   險ｱ縺輔ｌ繧区怙蟆上・繝薙ャ繝亥ｹ・°繧牙ｧ九∪繧翫∝推繧ｹ繝・ャ繝励〒縺ｯ霑ｽ蜉繝舌う繝医≠縺溘ｊ縺ｮ
   `freq_eﾂｷ(D_e(b_old)竏奪_e(b_new))` 縺梧怙濶ｯ縺ｮ繧｢繝・・繧ｰ繝ｬ繝ｼ繝峨ｒ雉ｼ蜈･縺励∪縺吶よｬ｡縺ｫ濶ｯ縺・
   繧｢繝・・繧ｰ繝ｬ繝ｼ繝峨′蜿弱∪繧峨↑縺上↑縺｣縺滓凾轤ｹ縺ｧ蛛懈ｭ｢縺励∪縺吶ゅ％繧後・繝ｬ繧､繝､縺斐→縺ｮ豈比ｾ矩・蛻・〒縺ｯ縺ｪ縺上√Ξ繧､繝､讓ｪ譁ｭ縺ｧ縺吶・
5. **`--auto-k`** 縺ｯ蝗ｺ螳壼､縺ｮ莉｣繧上ｊ縺ｫ繝ｬ繧､繝､縺斐→縺ｫ `k` 繧帝∈縺ｳ縺ｾ縺吶よｭ｣遒ｺ縺ｪ隕丞援縺ｯ谺｡縺ｮ縺ｨ縺翫ｊ縺ｧ縺吶・
   `g_k = (err(k竏・) 竏・err(k)) / (active_bytes(k) 竏・active_bytes(k竏・))` 縺ｧ縲∵怏蜉ｹ繝舌う繝医・
   4 繝薙ャ繝磯∈謚樊凾縺ｮ蛟､縺ｧ隧穂ｾ｡縺励∪縺吶ょ・ `g_k` 縺ｮ繝｢繝・Ν蜈ｨ菴薙・荳ｭ螟ｮ蛟､縺後＠縺阪＞蛟､縺ｨ縺ｪ繧翫・
   蜷・Ξ繧､繝､縺ｯ `g_k >= median` 繧呈ｺ縺溘☆**譛螟ｧ**縺ｮ `k` 繧呈治逕ｨ縺励∪縺吶Ａ--auto-k` 謖・ｮ壽凾縺ｯ `--top-k`
   縺ｯ辟｡隕悶＆繧後∪縺吶・
6. **`--plan-out`**・域里螳壹・ `fmoe_auto_plan.json`・峨・
   `{"layers": [{"layer", "E", "k", "rows": [{"expert", "freq", "bits", ...}]}]}` 繧呈嶌縺榊・縺励∪縺吶・
   縺薙ｌ縺ｯ `pack.load_plan` 縺後◎縺ｮ縺ｾ縺ｾ蜿励￠莉倥￠繧句ｽ｢蠑上↑縺ｮ縺ｧ縲～pack --plan` 縺ｧ蜷後§繝薙ャ繝医ｒ蜀咲樟縺ｧ縺阪∪縺吶・
7. **`--pack-out DIR`** 繧呈欠螳壹☆繧九→縲√◎縺ｮ plan 繧偵ヱ繝・け縺励～--dir` 縺ｫ蟇ｾ縺励※ `dequant_check` 繧貞ｮ溯｡後＠縺ｦ
   譛謔ｪ縺ｮ繝・Φ繧ｽ繝ｫ縺ｨ縺ｨ繧ゅ↓ `PASS`/`FAIL` 繧定｡ｨ遉ｺ縺励∪縺呻ｼ・AIL 譎ゅ・邨ゆｺ・さ繝ｼ繝・1・峨・

陦ｨ縺ｫ縺ｯ**繝輔ぃ繧､繝ｫ縺ｮ繝舌う繝域焚**・医メ繧ｧ繝・け繝昴う繝ｳ繝医し繧､繧ｺ・峨→**繝医・繧ｯ繝ｳ縺ゅ◆繧翫・譛牙柑繝舌う繝域焚**
・・ﾎ｣ freq_eﾂｷbytes_e`縲∝ｮ滄圀縺ｫ隗ｦ繧後ｋ蟶ｯ蝓溷ｹ・〒縲～ﾎ｣ freq_e = k`・峨′蛻･縲・↓陦ｨ遉ｺ縺輔ｌ縲・
縺輔ｉ縺ｫ繝ｬ繧､繝､縺斐→縺ｮ繝薙ャ繝医ヲ繧ｹ繝医げ繝ｩ繝繧ょ・縺ｾ縺吶Ａ--json` 縺ｯ繧ｵ繝槭Μ蜈ｨ菴薙ｒ繝繝ｳ繝励＠縺ｾ縺吶・
雋ｪ谺ｲ縺ｪ繧｢繝・・繧ｰ繝ｬ繝ｼ繝蛾・ｺ上・莠育ｮ励↓萓晏ｭ倥＠縺ｪ縺・◆繧√∽ｺ育ｮ励ｒ蠅励ｄ縺吶→蟶ｸ縺ｫ
蜷後§繝励Ξ繝輔ぅ繝・け繧ｹ縺悟ｻｶ髟ｷ縺輔ｌ縲・㍾縺ｿ莉倥″豁ｪ縺ｿ縺ｯ莠育ｮ励↓蟇ｾ縺励※蜊倩ｪｿ髱槫｢怜刈縺ｫ縺ｪ繧翫∪縺吶・

### 繝｡繝｢繝ｪ髫主ｱ､縺ｸ縺ｮ驟咲ｽｮ・・place`・・

`auto` 縺ｯ蜷・expert 縺・*菴輔ン繝・ヨ**縺ｫ縺ｪ繧九°繧呈ｱｺ繧√∪縺吶Ａplace` 縺ｯ**繝舌う繝医′縺ｩ縺薙↓菴上・縺・*繧呈ｱｺ繧√∪縺吶・
縺薙ｌ縺ｯ Strata 鬚ｨ繝励Λ繝ｳ縺ｮ繧ゅ≧蜊雁・縺ｧ縺吶Ａk << E` 縺ｧ縺ｯ繝医・繧ｯ繝ｳ縺斐→縺ｫ隗ｦ繧後ｋ expert 縺ｯ繧上★縺九↑縺ｮ縺ｧ縲・
27B 邏壹・ MoE 縺ｯ繝帙ャ繝医↑ expert 繧・GPU 縺ｫ蟶ｸ鬧舌＆縺帙∵ｮ九ｊ繧・PCIe 邨檎罰縺ｧ RAM 縺九ｉ繧ｹ繝医Μ繝ｼ繝溘Φ繧ｰ縺励・
譛ｫ蟆ｾ縺ｯ SSD 縺ｫ鄂ｮ縺代∪縺吶・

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

繧ｳ繧ｹ繝医Δ繝・Ν縺ｯ譏守､ｺ縺吶ｋ縺ｨ谺｡縺ｮ縺ｨ縺翫ｊ縺ｧ縺・

```
expected_ms_per_token = 1e3 * sum_e freq_e * bytes_e / bw(tier_e)
```

縺薙％縺ｧ `freq_e` 縺ｯ `auto` 縺御ｽｿ縺・・縺ｨ蜷後§ oracle 縺ｮ top-k 蜑ｲ繧雁ｽ薙※・・sum_e freq_e = k`・峨°繧峨・
`bytes_e` 縺ｯ `pack` 縺ｮ蠑擾ｼ・ceil(numel*bits/8)` 縺ｮ繧ｳ繝ｼ繝峨ヰ繧､繝・+ 繧ｰ繝ｫ繝ｼ繝励≠縺溘ｊ 8 B縲・
bias 縺ｯ逕溘・ f32・峨〒險育ｮ励＠縺ｾ縺吶る嚴螻､縺ｯ VRAM・・--vram-bw`・峨￣CIe 繝ｪ繝ｳ繧ｯ邨檎罰縺ｧ蛻ｰ驕斐☆繧・RAM
・亥ｮ溷柑蟶ｯ蝓・`min(--ram-bw, --pcie-bw)`・峨ヾSD・・--ssd-bw`・峨〒縺吶ょｮｹ驥上・
`8GB` / `64GB` / `1.2TB`・・0 騾ｲ・峨∪縺溘・ `GiB`・・ 騾ｲ・峨ｒ `auto.parse_bytes` 邨檎罰縺ｧ蜿励￠莉倥￠縺ｾ縺吶・

**2 縺､縺ｮ隕狗ｩ阪ｂ繧翫′蟶ｸ縺ｫ陦ｨ遉ｺ縺輔ｌ**縲∫援譁ｹ縺後ｂ縺・援譁ｹ縺ｮ莉｣繧上ｊ縺ｫ縺ｪ繧九％縺ｨ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・k-hot*
・医ヨ繝ｼ繧ｯ繝ｳ縺悟ｮ滄圀縺ｫ隗ｦ繧後ｋ繝舌う繝域焚縲～sum freq_e = k`・峨→ *all-experts-hit*・亥・ expert 繧・
1 蝗槭★縺､隱ｭ繧謔ｲ隕ｳ逧・↑荳企剞・峨〒縺吶ょ推髫主ｱ､縺ｫ縺､縺・※繧・expert 謨ｰ縲√ヰ繧､繝域焚縲√ョ繧ｳ繝ｼ繝我ｽ懈･ｭ縺ｮ
蜑ｲ蜷医［s/token 縺悟・縺ｾ縺吶・

`--hardware auto` 縺ｯ邱・RAM・・in32 `GlobalMemoryStatusEx`縲～/proc/meminfo`縲・
縺ｾ縺溘・ `sysconf`・峨→ NVIDIA VRAM・・nvidia-smi`・峨ｒ隱ｿ縺ｹ縲∵､懷・邨先棡繧定｡ｨ遉ｺ縺励∪縺吶・
讀懷・縺ｫ螟ｱ謨励＠縺溷ｴ蜷医・繝峨く繝･繝｡繝ｳ繝郁ｨ倩ｼ峨・譌｢螳壼､・・RAM 8 GB縲ヽAM 64 GB・峨↓繝輔か繝ｼ繝ｫ繝舌ャ繧ｯ縺励・
縺昴・譌ｨ繧定｡ｨ遉ｺ縺励∪縺吶Ａ--reserve-vram` 縺ｯ dense 縺ｮ谿九ｊ・・ttention/embeddings縲ゅ％縺ｮ繝励Λ繝ｳ繝翫・
繝｢繝・Ν蛹悶＠縺ｦ縺・∪縺帙ｓ・峨・蛻・ｒ VRAM 莠育ｮ励°繧牙ｷｮ縺怜ｼ輔″縺ｾ縺吶・

蜑ｲ繧雁ｽ薙※縺ｯ**fractional-knapsack 縺ｮ雋ｪ谺ｲ豕・*縺ｧ縺ゅｊ縲∝宍蟇・↑譛驕ｩ隗｣縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲Ｆxpert 縺ｯ
`freq_e / bytes_e` 縺ｧ荳ｦ縺ｹ繧峨ｌ縲√∪縺蜿弱∪繧九↑繧・VRAM縲∵ｬ｡縺ｫ RAM縲∵ｬ｡縺ｫ SSD 縺ｸ縺ｨ驟咲ｽｮ縺輔ｌ縲・
陦ｨ縺ｫ縺ｯ縺昴・豕ｨ諢乗嶌縺阪′邨先棡縺ｨ縺ｨ繧ゅ↓陦ｨ遉ｺ縺輔ｌ縺ｾ縺吶Ａ--joint` 縺ｯ蜈ｨ expert 繧定ｨｱ縺輔ｌ繧区怙螟ｧ繝薙ャ繝亥ｹ・°繧・
蟋九ａ縲～--max-distortion`・域里螳壹・ `--plan-in`/uniform `--bits` 縺ｮ繝吶・繧ｹ繝ｩ繧､繝ｳ豁ｪ縺ｿ縲Ａallocate` 縺ｨ蜷後§
`D_e(b)` 陦ｨ・峨ｒ縲√Α繝ｪ遘偵ｒ譛繧らｨｼ縺舌ン繝・ヨ繝繧ｦ繝ｳ繧ｰ繝ｬ繝ｼ繝峨↓雋ｻ繧・＠縲∝推繧ｹ繝・ャ繝怜ｾ後↓髫主ｱ､蛻・牡繧・
蜀崎ｨ育ｮ励＠縺ｾ縺吶よｭｩ縺・◆ Pareto 繝輔Ο繝ｳ繝・ぅ繧｢繧定｡ｨ遉ｺ縺励∵怙螟ｧ繝薙ャ繝亥ｹ・〒繧ゆｸ企剞繧呈ｺ縺溘○縺ｪ縺・ｴ蜷医・
逅・罰繧剃ｻ倥￠縺ｦ諡貞凄縺励∪縺吶・

`--out`・域里螳壹・ `fmoe_place.json`・峨・ `fmoe-place-v1` 繧呈嶌縺榊・縺励∪縺・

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

繝・Φ繧ｽ繝ｫ縺斐→縺ｮ `bits`/`tier`/`bytes` 繧ｨ繝ｳ繝医Μ縺後Λ繝ｳ繧ｿ繧､繝縺ｫ蠢・ｦ√↑諠・ｱ縺ｧ縲～hardware`
繝悶Ο繝・け縺ｫ縺ｯ菴ｿ逕ｨ縺励◆蜈ｨ螳ｹ驥上→蟶ｯ蝓溘′險倬鹸縺輔ｌ繧九◆繧√√・繝ｩ繝ｳ繧貞・迴ｾ縺ｧ縺阪∪縺吶・

`examples/place_27b_estimate.py` 縺ｯ蜷後§繧ｵ繧､繧ｺ險育ｮ・蜑ｲ繧雁ｽ薙※髢｢謨ｰ繧貞・髢九＆繧後※縺・ｋ 27B 縺ｮ
蠖｢迥ｶ縺ｫ蟇ｾ縺励※螳溯｡後＠縺ｾ縺呻ｼ医メ繧ｧ繝・け繝昴う繝ｳ繝井ｸ崎ｦ・ｼ峨ゅ％繧後・螳滓ｸｬ縺ｧ縺ｯ縺ｪ縺・
萓狗､ｺ縺ｧ縺・

```powershell
python examples\place_27b_estimate.py
```

## GGUF 繧ｨ繧ｯ繧ｹ繝昴・繝茨ｼ・lama.cpp・・

`convert` 縺ｯ Mixtral 蠖｢蠑上・ MoE 繧呈嶌縺榊・縺励∪縺吶′縲√ユ繝ｳ繧ｽ繝ｫ蜷阪・*迢ｬ閾ｪ*縺ｮ繧ゅ・
・・mlp.experts.E.gate_proj.weight`・峨〒縲∝・繝ｬ繧､繝､縺ｮ繝励Ξ繝輔ぅ繝・け繧ｹ縺御ｻ倥″縺ｾ縺吶Ｍlama.cpp 縺ｯ縺昴ｌ繧定ｪｭ繧√↑縺・◆繧√・
繝輔か繝ｼ繝槭ャ繝医ｒ蜀榊ｮ溯｣・☆繧倶ｻ｣繧上ｊ縺ｫ蝠城｡後ｒ荳頑ｵ√↓貂｡縺・3 縺､縺ｮ繧ｳ繝槭Φ繝峨′縺ゅｊ縺ｾ縺・

```powershell
# 1. converted dir -> canonical HF-Mixtral layout (renames only, streamed)
python -m dense2moe export-mixtral --dir .\my_moe --out .\my_moe_hf --expert-scale auto

# 2. that directory -> GGUF via llama.cpp's own convert_hf_to_gguf.py
python -m dense2moe export-gguf --dir .\my_moe --out .\my_moe.gguf --expert-scale auto

# 3. prove it runs: llama-completion generation + llama-perplexity
python -m dense2moe gguf-check --gguf .\my_moe.gguf --prompt "hello" --n-predict 4
```

### 2 縺､縺ｮ繧ｨ繧ｯ繧ｹ繝昴・繝医Δ繝ｼ繝峨→縲∝ｮ滄圀縺ｫ蜿ｯ閭ｽ縺ｪ縺薙→

llama.cpp 縺ｫ縺ｯ Llama/Mistral 繝輔ぃ繝溘Μ・・block_sparse_moe`・峨＿wen3・・LLM_ARCH_QWEN3MOE`・峨・
縺昴＠縺ｦ Llama 蠖｢迥ｶ縺ｮ DeepSeek-LLM 蜷代￠縺ｮ MoE 繧ｰ繝ｩ繝輔′縺ゅｊ縺ｾ縺吶・PT-2縲：alcon/Bloom縲｀PT縲。ERT縲ゝ5縲・
Phi-3縲；PT-NeoX縲；emma縲√◎縺励※ *dense 縺ｪ Qwen2* 縺ｯ縲‥ense 蟆ら畑繧ｰ繝ｩ繝輔°縲・
dense 繝√ぉ繝・け繝昴う繝ｳ繝医↓縺ｯ蟄伜惠縺励↑縺・ユ繝ｳ繧ｽ繝ｫ繧貞ｿ・ｦ√→縺吶ｋ縺溘ａ縲√勲oE縲阪→繝ｩ繝吶Ν莉倥￠縺励◆
繝輔ぃ繧､繝ｫ縺ｯ蜍穂ｽ懊＠縺ｾ縺帙ｓ縲ゅ＠縺溘′縺｣縺ｦ `export-gguf --mode` 縺ｫ縺ｯ 2 縺､縺ｮ豁｣逶ｴ縺ｪ遲斐∴縺後≠繧翫∪縺・

| mode | 譖ｸ縺榊・縺輔ｌ繧九ｂ縺ｮ | 驕ｩ逕ｨ蟇ｾ雎｡ |
| --- | --- | --- |
| `moe` | Mixtral 繝ｬ繧､繧｢繧ｦ繝茨ｼ・arch=llama`・峨∪縺溘・ Qwen3MoE縲ゅ←縺｡繧峨ｂ `n_expert=E` | llama / mistral / smollm / olmo / qwen3 (`qwen3moe`) / deepseek-llm (`arch=llama`) |
| `collapsed` | dense 繝｢繝・Ν繧・*蜈・・** HF 繝ｬ繧､繧｢繧ｦ繝医↓謌ｻ縺励√◎縺ｮ繝輔ぃ繝溘Μ縺ｮ llama.cpp 繝上Φ繝峨Λ縺ｧ謇ｱ縺・| gpt2, falcon, mpt, bert, t5, phi3, gpt_neox, gemma, **qwen2 / qwen2.5** |
MoE 縺ｮ繧ｿ繝ｼ繧ｲ繝・ヨ縺ｯ險倬鹸縺輔ｌ縺溷・縺ｮ `model_type` 縺九ｉ驕ｸ縺ｳ縺ｾ縺吶Ｅense 縺ｪ Qwen3 縺ｯ
`q_norm`/`k_norm` 繧呈戟縺｡ `qwen3moe` 縺ｫ蟇ｾ蠢懊＠縺ｾ縺呻ｼ亥ｮ溯ｨｼ貂医∩: PPL 17.4643 蟇ｾ dense
17.4652・峨Ｅense 縺ｪ Qwen2 縺ｯ `qwen2moe` 縺ｫ**蟇ｾ蠢懊＠縺ｾ縺帙ｓ**縲ゅ◎縺ｮ繧ｰ繝ｩ繝輔・蜈ｱ譛・expert
・・ffn_gate_inp_shexp` + 3 縺､縺ｮ SHeXP 陦悟・・峨ｒ蠢・ｦ√→縺励‥ense 繝√ぉ繝・け繝昴う繝ｳ繝医↓縺ｯ
縺昴ｌ縺後≠繧翫∪縺帙ｓ縲ょ粋謌舌＠縺溷・繧ｼ繝ｭ縺ｮ蜈ｱ譛・expert 縺ｯ繝ｭ繝ｼ繝峨〒縺阪∪縺励◆縺後｜12777 縺ｧ
NaN 繝ｭ繧ｸ繝・ヨ繧貞・縺励∪縺励◆縲ょｹ・1 縺ｨ繝√Ε繝ｳ繧ｯ蟷・〒縲〈/k/v 縺ｮ attention bias 縺ゅｊ繝ｻ縺ｪ縺励・荳｡譁ｹ縲・
`expert_scale` 1 縺ｨ 4 縺ｧ遒ｺ隱肴ｸ医∩縺ｧ縺吶ゅ◎縺ｮ縺溘ａ `qwen2moe` 縺ｯ縺昴・險ｼ諡縺ｨ縺ｨ繧ゅ↓
諡貞凄縺励‥ense 縺ｪ Qwen2/Qwen2.5 縺ｯ collapsed 縺ｨ縺励※繧ｨ繧ｯ繧ｹ繝昴・繝医＠縺ｾ縺吶２wen MoE 繧・
*螳滄圀縺ｫ*譖ｸ縺榊・縺吝ｴ蜷医》ied embeddings・・lm_head` 縺ｪ縺暦ｼ峨・ `embed_tokens` 縺九ｉ
`lm_head.weight` 縺ｨ縺励※螳滉ｽ灘喧縺励∪縺呻ｼ亥酔縺倩｡悟・縺ｧ縺呻ｼ峨ゅげ繝ｩ繝輔′譏守､ｺ逧・↑蜃ｺ蜉帙ユ繝ｳ繧ｽ繝ｫ繧・
繝ｭ繝ｼ繝峨☆繧九◆繧√〒縺吶・eepSeek-V2/V3 縺ｯ蟇ｾ雎｡螟悶〒縺吶・LA 縺ｫ縺ｯ Mixtral/Qwen 縺ｮ繧ｹ繝ｭ繝・ヨ縺後↑縺上・
縺昴ｂ縺昴ｂ dense 繝√ぉ繝・け繝昴う繝ｳ繝医↓ MLA 繝・Φ繧ｽ繝ｫ縺後≠繧翫∪縺帙ｓ縲・

```powershell
python -m dense2moe export-gguf --matrix                           # the whole capability matrix
python -m dense2moe export-gguf --dir .\gpt2_moe --out .\gpt2.gguf  # auto -> collapsed, reason printed
python -m dense2moe export-gguf --dir .\my_moe --out .\my_moe.gguf --mode moe
python -m dense2moe collapse --dir .\gpt2_moe --out .\gpt2_dense   # inverse surgery, no GGUF
```

`--mode auto`・域里螳夲ｼ峨・繝ｩ繝ｳ繧ｿ繧､繝縺ｫ繧ｰ繝ｩ繝輔′縺ゅｋ蝣ｴ蜷医□縺・`moe` 繧帝∈縺ｳ縲√◎繧御ｻ･螟悶・
`collapsed` 縺ｨ縺励※逅・罰繧定｡ｨ遉ｺ縺励∪縺吶・PT-2 縺ｮ繧ｽ繝ｼ繧ｹ縺ｫ蟇ｾ縺励※ `--mode moe` 繧定ｦ∵ｱゅ☆繧九→縲・
繝ｭ繝ｼ繝峨〒縺阪↑縺・ヵ繧｡繧､繝ｫ繧呈嶌縺丈ｻ｣繧上ｊ縺ｫ縲√ヵ繧｡繝溘Μ縲∫炊逕ｱ縲√・繝医Μ繧ｯ繧ｹ繧堤､ｺ縺励※螟ｱ謨励＠縺ｾ縺吶・

collapsed 繝｢繝ｼ繝峨・繝繧ｦ繝ｳ繧ｰ繝ｬ繝ｼ繝峨〒縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲ょ酔縺倥Δ繝・Ν縺ｧ縺ゅｊ縲√◎繧後ｉ縺ｮ繝輔ぃ繝溘Μ縺ｧ
*螳溯｡悟庄閭ｽ縺ｪ* GGUF 繧貞ｾ励ｋ蜚ｯ荳縺ｮ譁ｹ豕輔〒縺吶ょｾ蠕ｩ縺ｯ繝薙ャ繝亥宍蟇・〒縺吶Ａcollapse` 縺ｯ expert 蛻・牡縲・
陦悟・縺ｮ蜷代″縲√ユ繝ｳ繧ｽ繝ｫ蜷阪ｒ蜈・↓謌ｻ縺吶◆繧・ｼ・tests/test_export_modes.py` 蜿ら・・峨・
繧ｨ繧ｯ繧ｹ繝昴・繝医＆繧後◆ dense 繝｢繝・Ν縺ｯ霑台ｼｼ縺ｧ縺ｯ縺ｪ縺丞・縺ｮ繝√ぉ繝・け繝昴う繝ｳ繝医◎縺ｮ繧ゅ・縺ｧ縺吶・

縺昴ｌ縺ｧ繧ょ・縺上お繧ｯ繧ｹ繝昴・繝医〒縺阪↑縺・ｂ縺ｮ縺ｨ縲√◎縺ｮ逅・罰:

* **BERT** - GGUF 縺ｯ繝薙Ν繝峨・繝ｭ繝ｼ繝峨〒縺阪∪縺吶′縲〕lama.cpp 縺ｮ BERT 繧ｰ繝ｩ繝輔・
  causal-LM 繝倥ャ繝峨ｒ謖√◆縺ｪ縺・沂繧∬ｾｼ縺ｿ繧ｨ繝ｳ繧ｳ繝ｼ繝縺ｧ縺吶Ａllama-cli`/`llama-perplexity`
  縺九ｉ繧ｵ繝ｳ繝励Μ繝ｳ繧ｰ縺ｧ縺阪∪縺帙ｓ・・llama-embedding` 繧剃ｽｿ縺｣縺ｦ縺上□縺輔＞・峨・
* **T5** - llama.cpp 縺梧署萓帙☆繧九・縺ｯ T5 縺ｮ*繧ｨ繝ｳ繧ｳ繝ｼ繝*繝代せ・・t5encoder`・峨□縺代〒縲・
  繝・さ繝ｼ繝逕滓・繧・perplexity 縺ｮ繝舌う繝翫Μ縺後≠繧翫∪縺帙ｓ縲ょ､画鋤縺ｯ縺ｧ縺阪※繧ゅし繝ｳ繝励Μ繝ｳ繧ｰ縺ｯ縺ｧ縺阪∪縺帙ｓ縲・
* **Llama 繝輔ぃ繝溘Μ莉･螟悶・縺ゅｉ繧・ｋ MoE 蠖｢蠑・* - 繧ｰ繝ｩ繝輔′蟄伜惠縺励↑縺・◆繧√∵ｭ｣逶ｴ縺ｪ
  蜃ｺ蜉帙・ collapsed 縺ｪ dense 繝｢繝・Ν縺ｧ縺吶・
* **llama.cpp 縺後ヨ繝ｼ繧ｯ繝翫う繧ｶ繧定ｪ崎ｭ倥〒縺阪↑縺・た繝ｼ繧ｹ** - 蜷域・ BPE 縺ｮ
  pre-tokenizer・井ｸ驛ｨ縺ｮ `hf-internal-testing` 繝輔ぅ繧ｯ繧ｹ繝√Ε・峨〒縺ｯ縲√ユ繝ｳ繧ｽ繝ｫ縺梧嶌縺九ｌ繧句燕縺ｫ
  `convert_hf_to_gguf.py` 縺後ヨ繝ｼ繧ｯ繝翫う繧ｶ繧呈拠蜷ｦ縺励∪縺吶ゅ％繧後・繝√ぉ繝・け繝昴う繝ｳ繝亥・縺ｮ蛻ｶ邏・〒縺ゅｊ縲・
  繧ｨ繝ｩ繝ｼ縺ｫ縺昴・譌ｨ縺檎､ｺ縺輔ｌ縺ｾ縺吶・

`export-gguf` 縺ｯ繝ｪ繝昴ず繝医Μ螟悶・縺吶∋縺ｦ繧偵が繝ｼ繧ｱ繧ｹ繝医Ξ繝ｼ繧ｷ繝ｧ繝ｳ縺励∪縺・

| step | 菴ｿ縺・ｂ縺ｮ | 鄂ｮ縺榊ｴ謇 |
| --- | --- | --- |
| Mixtral 繝ｬ繧､繧｢繧ｦ繝・| `mixtral_hf`・域悽繝代ャ繧ｱ繝ｼ繧ｸ・・| `--mixtral-dir`縲∵里螳・`<scratch>/mixtral-hf/model` |
| dense 繝ｬ繧､繧｢繧ｦ繝・| `collapse` + `hf_native`・域悽繝代ャ繧ｱ繝ｼ繧ｸ・・| `--native-dir`縲∵里螳・`<scratch>/native-hf/model` |
| 螟画鋤蝎ｨ | `convert_hf_to_gguf.py`縲《parse clone 縺励◆ llama.cpp | `<scratch>/llama.cpp` |
| Python 萓晏ｭ・| `uv venv` + `requirements-gguf.txt`・亥崋螳夂沿縲∝ｮ溯｡後＃縺ｨ縺ｫ譖ｸ縺咲峩縺暦ｼ・| `tools/dense2moe/.venv-gguf` |
| 繝舌う繝翫Μ | llama.cpp 縺ｮ GitHub 繝ｪ繝ｪ繝ｼ繧ｹ縲・*繝薙Ν繝・12777 縺ｫ蝗ｺ螳・*縲√％縺ｮ OS/arch 蜷代￠ CPU 繝薙Ν繝・| `<scratch>/llama-<tag>` |
| GGUF | llama.cpp 縺ｮ螟画鋤蝎ｨ・・--outtype f16`・峨∽ｻｻ諢上〒 `llama-quantize` | `--out` |

`<scratch>` 縺ｯ `--scratch` 縺ｾ縺溘・ `DENSE2MOE_GGUF_SCRATCH` 縺ｧ謖・ｮ壹＠縺ｪ縺・剞繧・
`%TEMP%/dense2moe-gguf` 縺ｧ縺吶ゅす繧ｹ繝・Β縺ｮ Python 縺ｫ縺ｯ菴輔ｂ繧､繝ｳ繧ｹ繝医・繝ｫ縺励∪縺帙ｓ縲・

繝ｪ繝ｪ繝ｼ繧ｹ繧｢繝ｼ繧ｫ繧､繝悶・螻暮幕蜑阪↓ CRC 繝√ぉ繝・け縺輔ｌ縺ｾ縺呻ｼ・verify_archive`: 螢翫ｌ縺溘√∪縺溘・
蛻・ｊ隧ｰ繧√ｉ繧後◆ zip 縺ｯ縲畦lama-cli 縺瑚ｦ九▽縺九ｉ縺ｪ縺・阪→縺励※迴ｾ繧後ｋ縺ｮ縺ｧ縺ｯ縺ｪ縺上√ヵ繧｡繧､繝ｫ蜷阪→
蟇ｾ蜃ｦ豕輔ｒ遉ｺ縺励∪縺呻ｼ峨ゅ∪縺・12777 莉･螟悶・繝薙Ν繝臥分蜿ｷ縺ｯ鮟吶▲縺ｦ蜿励￠蜈･繧後★縲√ヴ繝ｳ螟悶→縺励※蝣ｱ蜻翫＠縺ｾ縺吶・
譁ｰ縺励＞ llama.cpp 繝薙Ν繝峨・ GGUF 繝｡繧ｿ繝・・繧ｿ繧・CLI 繝輔Λ繧ｰ繧貞､峨∴繧句庄閭ｽ諤ｧ縺後≠繧九◆繧√√ヴ繝ｳ繧呈ｯ碑ｼ・＠縲・
隴ｦ蜻翫ｒ邨先棡縲∬｡ｨ遉ｺ繝ｬ繝昴・繝医～--json` 縺ｫ蠑輔″邯吶℃縺ｾ縺吶・

### 繝・Φ繧ｽ繝ｫ縺ｮ繝槭ャ繝斐Φ繧ｰ

| 螟画鋤蠕鯉ｼ・convert`・・| HF-Mixtral / llama.cpp |
| --- | --- |
| `<base>.mlp.experts.{e}.gate_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight` |
| `<base>.mlp.experts.{e}.up_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight` |
| `<base>.mlp.experts.{e}.down_proj.weight` | `model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight` |
| `<base>.mlp.gate.weight`・・outer・・| `model.layers.{i}.block_sparse_moe.gate.weight` |
| `<base>.self_attn.*`縲～窶ｦlayernorm`縲～embed_tokens`縲～norm`縲～lm_head` | 螟画峩縺ｪ縺励√・繝ｬ繝輔ぅ繝・け繧ｹ繧・`model.layers.{i}` 縺ｫ譖ｸ縺肴鋤縺・|

`config.json` 縺ｯ譛ｬ迚ｩ縺ｮ Mixtral 險ｭ螳壹↓縺ｪ繧翫∪縺呻ｼ・architectures: ["MixtralForCausalLM"]`縲・
`num_local_experts`縲～num_experts_per_tok`縲～intermediate_size` = expert 縺ゅ◆繧翫・蟷・ｼ峨・ixtral 縺ｫ
蟇ｾ蠢懃黄縺後↑縺・ユ繝ｳ繧ｽ繝ｫ・郁檮蜷医＆繧後◆ `c_attn`縲＿wen3 縺ｮ `q_norm`縲‘xpert 縺斐→縺ｮ bias縲∝・譛峨＆繧後ｋ
`down_proj.bias`・峨・鮟吶▲縺ｦ謐ｨ縺ｦ縺壹・*蜷榊燕繧呈嫌縺偵※諡貞凄**縺励∪縺吶Ａ--drop-shared-bias` 繧呈欠螳壹☆繧九→
縺昴・遐ｴ譽・′譏守､ｺ逧・↓縺ｪ繧翫∪縺吶・

### collapsed 繝｢繝ｼ繝・ 蜈・・繝ｬ繧､繧｢繧ｦ繝医↓謌ｻ縺・

`collapse` 縺ｯ surgery 繧偵Ξ繧､繝､縺斐→縺ｫ縲√せ繝医Μ繝ｼ繝溘Φ繧ｰ縺ｧ騾・ｮ溯｡後＠縺ｾ縺・

1. E 蛟九・ expert 繧・expert id 鬆・↓荳ｭ髢楢ｻｸ縺ｧ騾｣邨舌＠縺ｾ縺吶・
2. 騾｣邨千ｵ先棡繧定ｨ倬鹸縺輔ｌ縺溽ｽｮ謠幢ｼ・dense2moe.grouping_perm`縲｜ase64 uint32縲Ａcontiguous` 縺ｯ荳崎ｦ√・
   `random` 縺ｯ `seed + layer` 縺九ｉ蜀咲樟蜿ｯ閭ｽ縲～norm` 縺ｯ蜈・・驥阪∩縺ｫ萓晏ｭ倥＠螟画鋤譎ゅ↓險倬鹸・峨↓
   蠕薙▲縺ｦ謌ｻ縺励∪縺吶・
3. bias 繧貞ｾｩ蜈・＠縺ｾ縺呻ｼ・gate`/`up` 縺ｯ expert 縺斐→縲～down` 縺ｯ 1 蝗槭□縺大・譛会ｼ峨・
4. archmap 螟画鋤・郁ｻ｢鄂ｮ / 陞榊粋・峨→蜈・・蜷榊燕・・dense2moe.mlp_sources`・峨ｒ蜈・↓謌ｻ縺励∪縺吶・

邨先棡縺ｯ蜈・・繝√ぉ繝・け繝昴う繝ｳ繝医◎縺ｮ繧ゅ・縺ｧ縲√ヰ繧､繝亥腰菴阪〒荳閾ｴ縺励∪縺吶Ａtests/test_export_modes.py`
縺ｯ蜈ｨ繝輔ぃ繝溘Μ縲∝・繧ｰ繝ｫ繝ｼ繝怜喧縲∝・ dtype・・32/F16/BF16・峨〒譛螟ｧ邨ｶ蟇ｾ蟾ｮ縺後■繧・≧縺ｩ `0.0` 縺ｧ縺ゅｋ縺薙→繧・
讀懆ｨｼ縺励∪縺吶ゅ▽縺ｾ繧雁ｾ蠕ｩ縺ｯ縲瑚ｿ代＞縲阪・縺ｧ縺ｯ縺ｪ縺丞宍蟇・〒縺吶・

| 繝輔ぃ繝溘Μ | 譖ｸ縺肴綾縺怜・ | llama.cpp 繝上Φ繝峨Λ |
| --- | --- | --- |
| llama / qwen / mistral / gemma | `model.layers.N.mlp.gate_proj/up_proj/down_proj` | `LlamaModel` (`arch=llama`) |
| phi3 | `model.layers.N.mlp.gate_up_proj`・郁檮蜷・`[2I,H]`・・ `down_proj` | `Phi3ForCausalLM` |
| gpt2 | `h.N.mlp.c_fc/c_proj`・・onv1D `[in,out]`縲∽ｸ｡譁ｹ縺ｮ陦ｨ險倥ｒ蜿励￠莉倥￠・・| `GPT2LMHeadModel` |
| falcon / bloom | `transformer.h.N.mlp.dense_h_to_4h/dense_4h_to_h` | `FalconForCausalLM` / `BloomForCausalLM` |
| mpt | `transformer.blocks.N.ffn.up_proj/down_proj` | `MPTForCausalLM` |
| bert | `bert.encoder.layer.N.intermediate.dense/output.dense` | `BertModel`・亥沂繧∬ｾｼ縺ｿ・・|
| t5 | `{encoder,decoder}.block.N.layer.M.DenseReluDense.wi_0/wi_1/wo` | `T5ForConditionalGeneration`・医お繝ｳ繧ｳ繝ｼ繝・・|
| gpt_neox | `.layers.N.mlp.up_proj/down_proj` | `GPTNeoXForCausalLM` |

`config.json` 縺ｯ蜈・・險ｭ螳壹°繧・MoE 繧ｭ繝ｼ繧帝勁縺阪～intermediate_size` 繧・dense 縺ｮ蟷・↓謌ｻ縺励◆繧ゅ・縺ｧ縺吶・
`model_type`/`architectures` 縺ｯ繝・Φ繧ｽ繝ｫ縺ｨ謨ｴ蜷医＠縺溘∪縺ｾ縺ｧ縺吶ょ､画鋤蝎ｨ縺ｯ縺昴ｌ繧峨〒繝・ぅ繧ｹ繝代ャ繝√☆繧九◆繧√〒縺吶・
髱樣㍾縺ｿ繝舌ャ繝輔ぃ・・PT-2/Falcon 縺ｮ `.attn.bias` 蝗譫懊・繧ｹ繧ｯ・峨・隴ｦ蜻贋ｻ倥″縺ｧ遐ｴ譽・＠縺ｾ縺吶・
transformers 縺悟・逕滓・縺励〕lama.cpp 縺ｮ螟画鋤蝎ｨ縺ｯ縺昴ｌ繧峨ｒ諡貞凄縺吶ｋ縺溘ａ縺ｧ縺吶・

蜷代″縺ｯ up/down 縺ｮ蠖｢迥ｶ縺ｨ險ｭ螳壹・ hidden size 縺九ｉ繝ｬ繧､繝､縺斐→縺ｫ隗｣豎ｺ縺励∪縺吶・F 縺ｯ Falcon/BERT/T5 縺ｮ
蟆・ｽｱ繧・`nn.Linear`・・[I,H]`・峨→縺励※菫晏ｭ倥＠縺ｾ縺吶′縲∝酔縺伜錐蜑阪・蜿､縺・Conv1D 蠖｢蠑上・
繝√ぉ繝・け繝昴う繝ｳ繝医・ `[H,I]` 縺ｧ菫晏ｭ倥☆繧九◆繧√〒縺吶りｧ｣豎ｺ縺輔ｌ縺溷､縺ｯ `dense2moe.mlp_orientation` 縺ｫ
險倬鹸縺輔ｌ繧九・縺ｧ縲・・､画鋤縺碁・､画鋤縺ｨ驕輔≧謗ｨ貂ｬ繧偵☆繧九％縺ｨ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・

### perplexity 縺ｮ讀懆ｨｼ

`gguf-check` 縺ｯ逕溘ユ繧ｭ繧ｹ繝医↓ `llama-completion -no-cnv` 繧剃ｽｿ縺・ｼ・llama-cli` 縺ｯ b12777 縺ｧ
繝√Ε繝・ヨ REPL 縺ｫ蜈･繧翫√ユ繝ｳ繝励Ξ繝ｼ繝医・繝ｼ繧ｫ繝ｼ繧貞・蜉帙↓豺ｷ縺懊※縺励∪縺・◆繧・ｼ峨～llama-perplexity` 繧・
邯ｭ謖√＠縲√＆繧峨↓繝峨Μ繝輔ヨ縺ｧ螟ｱ謨励＆縺帙ｋ縺薙→縺後〒縺阪∪縺・

```powershell
python -m dense2moe gguf-check --gguf .\gpt2.gguf --expect-ppl 29.4 --ppl-tol 0.02
```

逕滓・縺ｫ螟ｱ謨励＠縺溷ｴ蜷医￣PL 縺梧怏髯舌〒縺ｪ縺・ｴ蜷医√∪縺溘・螳滓ｸｬ PPL 縺・
`--expect-ppl +/- --ppl-tol` 縺ｮ螟悶↓縺ゅｋ蝣ｴ蜷医∫ｵゆｺ・さ繝ｼ繝峨・ `1` 縺ｧ縺吶ゅ％繧後↓繧医ｊ collapsed
繧ｨ繧ｯ繧ｹ繝昴・繝医・ surgery 縺ｮ譛ｬ迚ｩ縺ｮ繝・せ繝医↓縺ｪ繧翫∪縺吶る・､画鋤縺瑚ｪ､縺｣縺ｦ縺・ｌ縺ｰ PPL 縺ｮ霍ｳ縺ｭ縺ｨ縺励※迴ｾ繧後・
縲後Ο繝ｼ繝峨・縺ｧ縺阪◆縲阪〒縺ｯ貂医∩縺ｾ縺帙ｓ縲・

### `--expert-scale` 縺悟ｿ・ｦ√↑逅・罰

Mixtral 縺ｮ繝ｩ繝ｳ繧ｿ繧､繝縺ｯ router 繧貞・豁｣隕丞喧縺励・∈謚槭＆繧後◆驥阪∩縺ｮ蜥後′ 1 縺ｫ縺ｪ繧九ｈ縺・↓縺励∪縺吶・
蜈ｨ 1 縺ｮ router 縺ｧ `k == E` 縺ｮ蝣ｴ蜷医√％繧後・ expert 縺ゅ◆繧・`1/E` 縺ｫ縺ｪ繧九◆繧√〕lama.cpp 縺ｯ
expert 縺ｮ*蟷ｳ蝮・繧定ｨ育ｮ励＠縺ｾ縺吶′縲∝､画鋤縺ｮ荳榊､画擅莉ｶ縺ｯ expert 縺ｮ*蜥・縺ｧ縺吶Ａ--expert-scale auto` 縺ｯ
`config.dense2moe.exact_reconstruction.holds` 縺檎悄縺ｮ縺ｨ縺阪∝推 expert 縺ｮ `w2` 繧・float32 縺ｧ `E` 蛟阪＠縲・
縺昴ｌ莉･螟悶〒縺ｯ菴輔ｂ縺励∪縺帙ｓ:

```text
SmolLM2-135M-Instruct, E=4, k=4, ones router, f16 GGUF, ctx 128
  dense source GGUF                 PPL 19.1524
  converted, no --expert-scale      PPL 277679.75   (llama.cpp averages instead of summing)
  converted, --expert-scale auto    PPL 19.1520     (matches dense to f16 rounding)
```

荳｡譁ｹ縺ｮ螟画鋤貂医∩繝輔ぃ繧､繝ｫ縺ｯ `arch = llama`縲～n_expert = 4`縲～n_expert_used = 4` 繧貞ｱ蜻翫＠縺ｾ縺吶・
繝輔Λ繧ｰ繧堤怐逡･縺吶ｋ縺ｨ驥阪∩縺ｯ `convert` 縺ｨ繝薙ャ繝井ｸ閾ｴ縺ｮ縺ｾ縺ｾ縺ｧ縺吶Ｓouter 驥阪∩繧呈ｭ｣隕丞喧縺吶ｋ
繧ｿ繝ｼ繧ｲ繝・ヨ繧ｨ繝ｳ繧ｸ繝ｳ・・lama.cpp縲？F 縺ｮ `MixtralSparseMoeBlock`縲」LLM 縺ｯ縺・★繧後ｂ豁｣隕丞喧縺励∪縺呻ｼ峨↓
蟇ｾ縺励※縺ｯ縺薙・繝輔Λ繧ｰ繧呈ｸ｡縺励※縺上□縺輔＞縲・

### 迺ｰ蠅・､画焚

| 螟画焚 | 諢丞袖 |
| --- | --- |
| `DENSE2MOE_LLAMACPP` | 譌｢蟄倥・ llama.cpp bin 繝・ぅ繝ｬ繧ｯ繝医Μ・医∪縺溘・ `llama-cli` 縺ｮ繝代せ・峨ゅム繧ｦ繝ｳ繝ｭ繝ｼ繝峨ｒ逵∫払 |
| `DENSE2MOE_GGUF_SCRATCH` | scratch 繝ｫ繝ｼ繝茨ｼ域里螳・`%TEMP%/dense2moe-gguf`・・|
| `DENSE2MOE_GGUF_SRC` | `convert_hf_to_gguf.py` 繧貞性繧譌｢蟄倥・ llama.cpp 繝√ぉ繝・け繧｢繧ｦ繝・|
| `DENSE2MOE_GGUF_PYTHON` | 貅門ｙ貂医∩ venv 縺ｮ python.exe縲Ａuv` 繧堤怐逡･ |
| `DENSE2MOE_GGUF_NO_NET` | `1` = 繝繧ｦ繝ｳ繝ｭ繝ｼ繝峨＠縺ｪ縺・ゆｸ崎ｶｳ縺励※縺・ｋ隕∫ｴ繧堤､ｺ縺励※螟ｱ謨・|

繧ｨ繧ｯ繧ｹ繝昴・繝育畑 venv 縺ｯ `tools/dense2moe/requirements-gguf.txt` 縺ｧ險倩ｿｰ縺輔ｌ縺ｾ縺呻ｼ・ensure_venv` 縺梧嶌縺榊・縺励・
`gguf==0.19.0`縲～transformers==5.24.1`縲～torch==2.15.0` 縺ｪ縺ｩ縺ｫ蝗ｺ螳夲ｼ峨ゅ◎縺ｮ繝輔ぃ繧､繝ｫ縺ｫ蟇ｾ縺吶ｋ
`uv pip install -r` 縺ｧ縲√お繧ｯ繧ｹ繝昴・繧ｿ繝ｼ縺ｪ縺励〒 venv 繧貞・菴懈・縺ｧ縺阪∪縺吶・
## 蟄ｦ鄙抵ｼ・train`・俄・`squeeze` 蠕後・蜩∬ｳｪ蝗槫ｾｩ

`oracle` 縺ｯ隱､蟾ｮ荳矩剞繧呈ｸｬ繧翫～fit` 縺ｯ router 繧帝哩蠖｢蠑上〒隗｣縺阪∪縺吶ゅ＠縺九＠ `squeeze` 縺・`k` 繧貞炎縺｣縺溷ｾ後〒
蜩∬ｳｪ繧貞屓蠕ｩ縺吶ｋ縺薙→縺ｯ縲√←縺｡繧峨↓繧ゅ〒縺阪∪縺帙ｓ縲ゅ◎繧後↓縺ｯ螳滄圀縺ｮ expert 蜃ｺ蜉帙ｒ騾壹＠縺溷鏡驟阪′蠢・ｦ√〒縺吶・
`train.py` 縺後◎縺ｮ繧ｹ繝・ャ繝励〒縺吶・*torch 蟆ら畑**・医ヱ繝・こ繝ｼ繧ｸ縺ｮ谿九ｊ縺ｯ numpy 縺ｮ縺ｿ縺ｮ縺ｾ縺ｾ・峨〒縲・
繝ｬ繧､繝､繝ｭ繝ｼ繧ｫ繝ｫ縺ｧ縺吶ゅΞ繧､繝､ N 縺ｮ蟄ｦ鄙偵・縺昴・繝ｬ繧､繝､縺ｮ expert 縺ｨ繧ｭ繝｣繝・す繝･貂医∩ hidden
states 縺縺代ｒ隱ｭ縺ｿ縲√Δ繝・Ν蜈ｨ菴薙・隱ｭ縺ｿ縺ｾ縺帙ｓ縲・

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

| mode | 蟄ｦ鄙偵☆繧九ｂ縺ｮ | 菴ｿ縺・ｴ髱｢ |
| --- | --- | --- |
| `router`・域里螳夲ｼ・| `mlp.gate.weight`・・ 莉ｻ諢上〒 expert 縺斐→縺ｮ繧ｹ繧ｱ繝ｼ繝ｫ・・| `squeeze` 蠕後・螳我ｾ｡縺ｪ繝代せ縲Ｆxpert 縺ｯ蜃咲ｵ舌∽ｻｻ諢上・ `k < E` |
| `router+scale` | 縺ｾ縺壼・蜉帙せ繧ｱ繝ｼ繝ｫ・・S 繧ｦ繧ｩ繝ｼ繝繧ｹ繧ｿ繝ｼ繝茨ｼ峨∵ｬ｡縺ｫ router | expert 閾ｪ菴薙〒縺ｯ縺ｪ縺・expert 縺ｮ*豺ｷ蜷・縺後ｏ縺壹°縺ｫ縺壹ｌ縺ｦ縺・ｋ蝣ｴ蜷・|
| `experts` | router + expert 驥阪∩ | 螳滄圀縺ｮ蜩∬ｳｪ蝗槫ｾｩ縲ょ鏡驟崎塘遨阪√け繝ｪ繝・ヴ繝ｳ繧ｰ縲√さ繧ｵ繧､繝ｳ LR |

謳榊､ｱ・亥・繝｢繝ｼ繝会ｼ・

```
L = ce_weight * CE(q || softmax(logits))
  + l2_weight * ||y_hat - y_dense||^2 / ||y_dense||^2
  + lb_weight * E * sum_e f_e * P_e          # Switch-style load balance (1.0 uniform, ~E collapsed)
  + z_weight  * mean(logsumexp(logits)^2)     # z-loss, keeps logits from drifting
```

`q` 縺ｯ螳滄圀縺ｮ expert 蜃ｺ蜉帙↓蟇ｾ縺吶ｋ**雋ｪ谺ｲ繝槭ャ繝√Φ繧ｰ霑ｽ霍｡**・域ｮ倶ｽ吶ｒ譛繧よｸ帙ｉ縺・expert 繧帝∈縺ｳ縲・
`k` 蝗樒ｹｰ繧願ｿ斐☆・峨°繧牙ｾ励ｉ繧後ｋ expert 驕ｸ謚槫・蟶・〒縲～oracle` 縺ｮ邯ｲ鄒・噪 `C(E,k)` 謗｢邏｢縺ｮ
螳我ｾ｡縺ｪ蠕灘・蠑溘〒縺吶Ａy_dense` 縺ｯ dense 謨吝ｸｫ縺ｮ FFN 蜃ｺ蜉帙〒縲～prove` 縺ｨ縺ｾ縺｣縺溘￥蜷後§譁ｹ豕輔〒
expert 縺九ｉ蜀肴ｧ区・縺励∪縺吶・

**蜴ｳ蟇・・讒区・縺ｮ荳榊､画擅莉ｶ縺ｯ蠑ｷ蛻ｶ縺輔ｌ縺ｾ縺吶・* 繧ｹ繝・ャ繝・0 縺ｧ `k = E` 縺ｮ縺ｨ縺阪√Δ繝・Ν縺ｯ dense FFN 繧・
`1e-5` 莉･蜀・〒蜀咲樟縺励↑縺代ｌ縺ｰ縺ｪ繧峨★縲√◎縺・〒縺ｪ縺代ｌ縺ｰ蟄ｦ鄙偵・髢句ｧ九ｒ諡貞凄縺励∪縺呻ｼ・--allow-nonidentity` 縺ｧ
荳頑嶌縺榊庄閭ｽ・峨ゅ％繧後・譛蛻昴・繧ｪ繝励ユ繧｣繝槭う繧ｶ繧ｹ繝・ャ繝怜燕縺ｫ蟆上＆縺ｪ繧ｹ繝ｩ繧､繧ｹ縺ｧ float64 縺ｫ繧医ｊ讀懈渊縺輔ｌ縲・
繝・せ繝医〒繧ゅき繝舌・縺輔ｌ縺ｦ縺・∪縺吶ゅ％繧後↓繧医ｊ `router` 螳溯｡後′螢翫ｌ縺溘Δ繝・Ν縺九ｉ鮟吶▲縺ｦ蟋九∪繧九％縺ｨ縺ｯ
縺ゅｊ縺ｾ縺帙ｓ縲・

繝ｫ繝ｼ繝・ぅ繝ｳ繧ｰ縺ｯ譌｢螳壹〒 `--route-norm sum-k` 繧剃ｽｿ縺・∪縺吶Ａw_e = softmax(top-k logits)_e * k` 縺ｪ縺ｮ縺ｧ
`sum_e w_e = k` 縺ｧ縺吶Ａk = E` 縺ｧ螟画鋤貂医∩縺ｮ蜈ｨ 1 router 繧剃ｽｿ縺・ｴ蜷医√％繧後・ expert 縺ゅ◆繧・
縺｡繧・≧縺ｩ 1.0 縺ｨ縺ｪ繧翫√ラ繧ｭ繝･繝｡繝ｳ繝郁ｨ倩ｼ峨・蜴ｳ蟇・↑迥ｶ諷九↓縺ｪ繧翫∪縺吶Ａ--route-norm softmax` 縺ｯ
HF Mixtral 縺ｮ諷｣鄙抵ｼ磯㍾縺ｿ縺ｮ蜥後′ 1・峨ｒ荳弱∴縲～k = E` 縺ｧ縺ｯ*蜴ｳ蟇・〒縺ｯ縺ゅｊ縺ｾ縺帙ｓ*縲・

### 繝・・繧ｿ

* `--hidden-dir DIR` 窶・繝ｬ繧､繝､縺斐→縺ｮ `layerN.npy` / `layerN.npz`・医く繝ｼ `h`・峨Ａauto` 縺ｨ蜷後§隕冗ｴ・〒縺吶・
  **謗ｨ螂ｨ**: 縺薙ｌ繧峨・螳滄圀縺ｮ繝ｬ繧､繝､蜈･蜉帙〒縺吶・
* `--hidden FILE` 窶・蟄ｦ鄙貞ｯｾ雎｡縺ｮ蜊倅ｸ繝ｬ繧､繝､逕ｨ縺ｮ 1 縺､縺ｮ驟榊・縲・
* `--tokens FILE.npy` 窶・莠句燕繝医・繧ｯ繝ｳ蛹匁ｸ医∩縺ｮ id縲ゅメ繧ｧ繝・け繝昴う繝ｳ繝医・蝓九ａ霎ｼ縺ｿ陦悟・縺ｧ hidden states 縺ｫ
  螟画鋤縺励∪縺吶・*蝓九ａ霎ｼ縺ｿ繝励Ο繧ｭ繧ｷ**: 繝医・繧ｯ繝ｳ縺ｮ蜈･蜉帛沂繧∬ｾｼ縺ｿ繧偵◎縺ｮ繝ｬ繧､繝､縺ｮ MLP 蜈･蜉帙・莉｣繧上ｊ縺ｫ
  縺吶ｋ縺溘ａ縲√え繧ｩ繝ｼ繝繧ｹ繧ｿ繝ｼ繝・/ 繧ｹ繝｢繝ｼ繧ｯ繝・せ繝医〒縺ゅｊ縲√く繝｣繝・す繝･貂医∩豢ｻ諤ｧ蛟､縺ｮ莉｣譖ｿ縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ
  ・郁ｭｦ蜻翫′陦ｨ遉ｺ縺輔ｌ縺ｾ縺呻ｼ峨・
* `--text-corpus FILE.txt` 窶・`tokenizer_lite.py`・育ｴ・Python 縺ｮ `tokenizer.json` 繝ｪ繝ｼ繝繝ｼ縲・
  BPE + Unigram縲｀etaspace/ByteLevel縲∬ｿｽ蜉繝医・繧ｯ繝ｳ蟇ｾ蠢懶ｼ峨〒繝・く繧ｹ繝医ｒ id 縺ｫ螟画鋤縺励∪縺吶Ｏormalizer 縺ｯ
  辟｡隕悶＠縲。yteLevel pre-tokenizer 縺ｮ豁｣隕剰｡ｨ迴ｾ繧定ｿ台ｼｼ縺吶ｋ縺溘ａ縲√き繧ｦ繝ｳ繝医・蜿ら・繝医・繧ｯ繝翫う繧ｶ縺ｫ霑代＞繧ゅ・縺ｮ
  蜷御ｸ縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲ゅ◎縺ｮ蠕後・蜷後§蝓九ａ霎ｼ縺ｿ繝励Ο繧ｭ繧ｷ縺碁←逕ｨ縺輔ｌ縺ｾ縺吶ょ宍蟇・↑菴懈･ｭ縺ｫ縺ｯ螳滄圀縺ｮ
  繝医・繧ｯ繝翫う繧ｶ縺ｧ逕滓・縺励◆ `--tokens` 繧剃ｽｿ縺｣縺ｦ縺上□縺輔＞縲・

### 蜃ｺ蜉・

`--out`・域里螳・`fmoe_train.pt`・峨・繝｢繝・Ν + 繧ｪ繝励ユ繧｣繝槭う繧ｶ迥ｶ諷九√せ繝・ャ繝励∝ｱ･豁ｴ縲√Ξ繧､繝､縺斐→縺ｮ蠖｢迥ｶ繧・
蜷ｫ繧 `torch.save` 繝√ぉ繝・け繝昴う繝ｳ繝医↑縺ｮ縺ｧ縲～--resume` 縺ｧ豁｣遒ｺ縺ｫ邯咏ｶ壹〒縺阪・
`load_model_from_checkpoint()` 縺ｯ繧ｽ繝ｼ繧ｹ繝・ぅ繝ｬ繧ｯ繝医Μ縺ｪ縺励〒繝｢繝・Ν繧貞・讒狗ｯ峨＠縺ｾ縺吶・
`--export-dir DIR` 縺ｯ `fmoe_trained.layerN.safetensors`・亥ｭｦ鄙偵＠縺溘ユ繝ｳ繧ｽ繝ｫ縺ｮ縺ｿ縲∝・縺ｮ HF 蜷阪〒・峨→
`fmoe_train.layerN.json`・・ode縲〔縲《cales縲〉oute 隕冗ｴ・ｼ峨ｒ譖ｸ縺榊・縺励∪縺吶Ｆxpert 縺斐→縺ｮ繧ｹ繧ｱ繝ｼ繝ｫ縺ｯ
`down_proj` 縺ｫ逡ｳ縺ｿ霎ｼ縺ｾ繧鯉ｼ域怙蠕後・邱壼ｽ｢螻､縺ｪ縺ｮ縺ｧ蜴ｳ蟇・ｼ峨√Λ繝ｳ繧ｿ繧､繝縺ｫ菴吝・縺ｪ隕冗ｴ・・荳崎ｦ√〒縺吶・
蟄ｦ鄙偵＆繧後◆ router bias 縺ｯ `mlp.gate.weight` 縺ｫ譬ｼ邏阪〒縺阪↑縺・◆繧√√お繧ｯ繧ｹ繝昴・繝医・縺昴ｌ繧堤ｴ譽・＠縲・
縺昴・譌ｨ繧定｡ｨ遉ｺ縺励∪縺吶Ａ--full` 縺ｯ蜈ｨ繝ｬ繧､繝､繧貞酔譎ゅ↓蟄ｦ鄙偵＠縲∵耳螳壹ヵ繝・ヨ繝励Μ繝ｳ繝医′ `--max-bytes`
・域里螳・8 GiB・峨ｒ雜・∴繧句ｴ蜷医・ `--layers` 繧剃ｽｿ縺・ｈ縺・ｿ・＠縺ｦ諡貞凄縺励∪縺吶・

## 螟画鋤・・urgery・峨′陦後≧縺薙→

荳ｭ髢灘ｹ・`I`縲”idden 蟷・`H` 繧呈戟縺､蜷・Ξ繧､繝､ `i` 縺ｫ縺､縺・※:

| dense 繝・Φ繧ｽ繝ｫ | 蠖｢迥ｶ | 螟画鋤蠕・|
| --- | --- | --- |
| `model.layers.{i}.mlp.gate_proj.weight`・井ｻｻ諢擾ｼ・| `[I, H]` | `mlp.experts.{e}.gate_proj.weight` `[I/E, H]` ﾃ・E |
| `model.layers.{i}.mlp.up_proj.weight` | `[I, H]` | `mlp.experts.{e}.up_proj.weight` `[I/E, H]` ﾃ・E |
| `model.layers.{i}.mlp.down_proj.weight` | `[H, I]` | `mlp.experts.{e}.down_proj.weight` `[H, I/E]` ﾃ・E |
| *(縺ｪ縺・* | | `mlp.gate.weight`・・outer・荏[E, H]` |
| gate/up 縺ｮ `.bias` | `[I]` | expert 縺斐→縺ｮ `[I/E]` |
| down 縺ｮ `.bias` | `[H]` | **1 蝗槭□縺台ｿ晄戟**縲∝錐蜑阪・螟画峩縺ｪ縺暦ｼ亥宛髯蝉ｺ矩・盾辣ｧ・・|

縺昴ｌ莉･螟厄ｼ・ttention縲］orm縲∝沂繧∬ｾｼ縺ｿ縲～lm_head`・峨・繝舌う繝亥腰菴阪〒繧ｳ繝斐・縺輔ｌ縺ｾ縺吶・
`I` 縺ｯ `E` 縺ｧ蜑ｲ繧雁・繧後ｋ蠢・ｦ√′縺ゅｊ縲√◎縺・〒縺ｪ縺代ｌ縺ｰ譛牙柑縺ｪ `E` 縺ｮ荳隕ｧ繧堤､ｺ縺励※繝・・繝ｫ縺梧拠蜷ｦ縺励∪縺吶・

蜃ｺ蜉帙Ξ繧､繧｢繧ｦ繝医・讓呎ｺ悶・ HF Mixtral 繝ｬ繧､繧｢繧ｦ繝茨ｼ・model.layers.{i}.mlp.experts.{e}.*` +
`model.layers.{i}.mlp.gate.weight`・峨・ 縺､莉･荳翫・ `model-XXXXX-of-YYYYY.safetensors` 繧ｷ繝｣繝ｼ繝峨・
`model.safetensors.index.json`縲∵嶌縺肴鋤縺医ｉ繧後◆ `config.json`縲√さ繝斐・縺輔ｌ縺溘ヨ繝ｼ繧ｯ繝翫う繧ｶ縺ｮ
繧ｵ繧､繝峨き繝ｼ縺ｧ縺吶・

`config.json` 縺ｫ縺ｯ `num_local_experts=E`縲～num_experts_per_tok=k`縲・
`architectures=["MixtralForCausalLM"]`・・--out-arch` 縺ｧ荳頑嶌縺榊庄閭ｽ・峨～intermediate_size = I/E`
・・xpert 縺ゅ◆繧翫・蟷・・F Mixtral 縺ｮ諷｣鄙抵ｼ峨′蜈･繧翫√＆繧峨↓ `dense2moe` 繝悶Ο繝・け縺ｨ縺励※蜈・・
繝｢繝・Ν縲～E`縲～k`縲“rouping縲《eed縲〉outer 繝｢繝ｼ繝・繧ｹ繧ｱ繝ｼ繝ｫ縲∝・縺ｮ dense `intermediate_size`縲・
蜴ｳ蟇・・讒区・縺梧・遶九☆繧九°縺ｩ縺・°縲ゞTC 繧ｿ繧､繝繧ｹ繧ｿ繝ｳ繝励′險倬鹸縺輔ｌ縺ｾ縺吶・

## 繧｢繝ｼ繧ｭ繝・け繝√Ε繧｢繝繝励ち

`convert` 縺ｯ MLP 縺ｮ蜻ｽ蜷崎ｦ冗ｴ・ｒ**繝・Φ繧ｽ繝ｫ蜷・*縺九ｉ隱崎ｭ倥＠縺ｾ縺呻ｼ郁ｨｭ螳壹・ `model_type` 縺ｯ
繧ｯ繝ｭ繧ｹ繝√ぉ繝・け縺ｮ縺ｿ縺ｧ縲∫泝逶ｾ縺後≠繧後・隴ｦ蜻翫ｒ陦ｨ遉ｺ縺励√ユ繝ｳ繧ｽ繝ｫ蜷阪′蜆ｪ蜈医＆繧後∪縺呻ｼ峨Ａ--arch auto`
・域里螳夲ｼ峨・縺昴ｌ繧呈､懷・縺励※邨先棡繧定｡ｨ遉ｺ縺励～--arch <name>` 縺ｯ隕冗ｴ・ｒ蠑ｷ蛻ｶ縺励∪縺吶・
`archmap.py` 縺ｯ邏皮ｲ九↑繝薙Η繝ｼ/螟画鋤繝ｬ繧､繝､縺ｧ縲∬｡後・霆｢鄂ｮ繧・・蜑ｲ縺縺代ｒ陦後＞縲∝､縺ｮ蜀阪せ繧ｱ繝ｼ繝ｫ繧・
荳ｦ縺ｹ譖ｿ縺医・豎ｺ縺励※陦後＞縺ｾ縺帙ｓ縲・

| `--arch` | 繝・Φ繧ｽ繝ｫ蜷・| 豁｣隕上・繝・ヴ繝ｳ繧ｰ |
| --- | --- | --- |
| `llama` | `*.layers.N.mlp.{gate,up,down}_proj` | 諱堤ｭ会ｼ・wiglu・・|
| `updown` | `*.layers.N.mlp.{up,down}_proj` | 諱堤ｭ峨∵ｴｻ諤ｧ蛹悶・險ｭ螳壹°繧・|
| `phi3` | `*.layers.N.mlp.gate_up_proj` `[2I,H]` | 陦悟・蜑ｲ: `[:I]` 縺・gate縲～[I:]` 縺・up |
| `gpt2` | `transformer.h.N.mlp.{c_fc,c_proj}` | Conv1D 霆｢鄂ｮ: `[H,I]竊置p`縲～[I,H]竊壇own` |
| `falcon` | `*.mlp.{dense_h_to_4h,dense_4h_to_h}` | 荳｡譁ｹ霆｢鄂ｮ・・loom 繧ょ酔讒假ｼ・|
| `mpt` | `transformer.blocks.N.ffn.{up,down}_proj` | 繧ｨ繧､繝ｪ繧｢繧ｹ縲∬ｻ｢鄂ｮ縺ｪ縺・|
| `bert` | `*.encoder.layer.N.{intermediate,output}.dense` | 荳｡譁ｹ霆｢鄂ｮ縲ゅお繝ｳ繧ｳ繝ｼ繝縺ｮ縺ｿ |
| `t5` | `*.block.N.layer.M.DenseReluDense.{wi_0,wi_1,wo}` | 縺吶∋縺ｦ霆｢鄂ｮ縲ゅご繝ｼ繝井ｻ倥″ GELU |

遐ｴ譽・謾ｹ蜷阪・ bias 繝ｫ繝ｼ繝ｫ: gate/up 縺ｮ bias 縺ｯ驥阪∩縺ｨ縺ｨ繧ゅ↓蛻・牡縺励∪縺吶Ｅown 縺ｮ bias 縺ｯ
`{base}.mlp.down_proj.bias` 縺ｨ縺励※ 1 蝗槭□縺第嶌縺榊・縺励‘xpert 縺ｮ蜥後・**蠕・*縺ｫ蜉縺医ｋ蠢・ｦ√′縺ゅｊ縺ｾ縺吶・
2 縺､縺ｮ繝ｬ繧､繝､縺檎焚縺ｪ繧玖ｦ冗ｴ・ｒ菴ｿ縺・ｴ蜷医√∪縺溘・ 1 縺､縺ｮ繝ｬ繧､繝､縺瑚､・焚縺ｫ荳閾ｴ縺吶ｋ蝣ｴ蜷医∝､画鋤縺ｯ謗ｨ貂ｬ縺帙★縺ｫ
隧ｲ蠖薙Ξ繧､繝､縺ｮ繧､繝ｳ繝・ャ繧ｯ繧ｹ繧堤､ｺ縺励※螟ｱ謨励＠縺ｾ縺吶Ａpython examples/probe_archs.py` 縺ｯ荳願ｨ・9 縺､縺ｮ
螳滉ｸ也阜縺ｮ隕冗ｴ・◎繧後◇繧後↓縺､縺・※蜷域・繝√ぉ繝・け繝昴う繝ｳ繝医ｒ讒狗ｯ峨＠縲・/9 PASS 繧呈悄蠕・＠縺ｾ縺吶・

蛻ｶ髯・ 繧ｨ繝ｳ繧ｳ繝ｼ繝蟆ら畑縺ｮ繝√ぉ繝・け繝昴う繝ｳ繝茨ｼ・ERT・峨↓縺ｯ causal-LM 繝倥ャ繝峨′縺ゅｊ縺ｾ縺帙ｓ縲ゅヤ繝ｼ繝ｫ縺ｯ
FFN 驥阪∩繧貞､画鋤縺励∪縺吶′縲√・繝・ラ縺ｯ霑ｽ蜉縺励∪縺帙ｓ縲ゅΛ繝ｳ繧ｿ繧､繝謌先棡迚ｩ縺ｯ萓晉┯縺ｨ縺励※ Mixtral 縺ｮ
expert/router 繝ｬ繧､繧｢繧ｦ繝医〒縺呻ｼ医た繝ｼ繧ｹ縺ｮ繝吶・繧ｹ繝励Ξ繝輔ぅ繝・け繧ｹ莉倥″縲∽ｾ・ `transformer.h.0.mlp.experts.*`・峨・
螟画鋤貂医∩繝｢繝・Ν繧定ｪｭ繧縺吶∋縺ｦ縺ｮ stage-2 繧ｳ繝槭Φ繝会ｼ・verify`縲～oracle`縲～auto`縲～place`縲～pack`縲～prove`・峨・
`layers.py` 邨檎罰縺ｧ繝・Φ繧ｽ繝ｫ蜷阪°繧峨Ξ繧､繝､縺ｮ繝吶・繧ｹ繧呈､懷・縺吶ｋ縺溘ａ縲√←縺ｮ繧｢繝繝励ち縺後メ繧ｧ繝・け繝昴う繝ｳ繝医ｒ
逕滓・縺励◆縺九↓髢｢菫ゅ↑縺丞虚菴懊＠縺ｾ縺吶Ａmodel.layers.N` 縺ｯ llama 繝輔ぃ繝溘Μ縺ｮ譌｢螳壼ｽ｢迥ｶ縺ｫ縺吶℃縺ｾ縺帙ｓ縲・
GGUF 繧ｵ繝昴・繝医・縺ゅｊ縺ｾ縺帙ｓ縲・

## expert 縺ｮ蜥後′ dense FFN 縺ｨ遲峨＠縺上↑繧狗炊逕ｱ

SwiGLU FFN 縺ｧ縲～act` 縺御ｸｭ髢薙・繧ｯ繝医Ν縺ｫ隕∫ｴ縺斐→縺ｫ驕ｩ逕ｨ縺輔ｌ繧九→縺励∪縺・

```
FFN(h) = W_down ﾂｷ ( act(W_gate ﾂｷ h) 竓・(W_up ﾂｷ h) )
```

`W_down` 縺ｯ `I` 蛻励～W_gate`/`W_up` 縺ｯ `I` 陦後ｒ謖√■縺ｾ縺吶ＡI` 蛟九・荳ｭ髢薙う繝ｳ繝・ャ繧ｯ繧ｹ縺ｮ**莉ｻ諢上・**蛻・牡
`{S_1 窶ｦ S_E}` 繧貞叙繧翫～W_down^e = W_down[:, S_e]`縲～W_gate^e = W_gate[S_e, :]`縲・
`W_up^e = W_up[S_e, :]` 縺ｨ縺励∪縺吶Ａact` 縺ｨ `竓兪 縺ｯ隕∫ｴ縺斐→縺ｪ縺ｮ縺ｧ縲‘xpert 縺ｫ繧上◆繧句柱縺ｯ
縺吶∋縺ｦ縺ｮ鬆・ｒ縺｡繧・≧縺ｩ 1 蝗槭★縺､菫昴■縺ｾ縺・

```
ﾎ｣_e W_down^e ﾂｷ ( act(W_gate^e ﾂｷ h) 竓・(W_up^e ﾂｷ h) )  =  FFN(h)
```

縺薙ｌ縺ｯ騾｣邯壹メ繝｣繝ｳ繧ｯ縺ｧ繧ゅ√す繝ｼ繝我ｻ倥″繝ｩ繝ｳ繝繝鄂ｮ謠帙〒繧ゅ］orm 縺ｧ荳ｦ縺ｹ縺滄・ｺ上〒繧よ・遶九＠縺ｾ縺吶・
鄂ｮ謠帙ｂ縺ｾ縺溷・蜑ｲ縺縺九ｉ縺ｧ縺吶ゅユ繧ｹ繝医・縺薙ｌ繧呈焚蛟､逧・↓險ｼ譏弱＠縺ｾ縺呻ｼ・loat32 縺ｧ `max abs diff < 1e-5`縲・
BF16 菫晏ｭ倥・驥阪∩縺ｧ繧ょ酔讒假ｼ峨・
**縺薙ｌ繧貞宍蟇・↓縺吶ｋ豕ｨ諢冗せ:** router 縺ｯ蜈ｨ expert 縺ｫ蟇ｾ縺励※驥阪∩ `1.0` 繧貞ｯ・ｸ弱＠縺ｪ縺代ｌ縺ｰ縺ｪ繧峨★縲・
softmax 縺ｮ蜀肴ｭ｣隕丞喧縺瑚ｵｷ縺阪※縺ｯ縺ｪ繧峨★縲√°縺､ `k = E` 縺ｧ縺ゅｋ蠢・ｦ√′縺ゅｊ縺ｾ縺吶Ａ--router-mode none` 縺・
譖ｸ縺榊・縺吶・縺ｯ縺昴・迥ｶ諷具ｼ亥・ 1 縺ｮ `[E, H]` router・峨〒縲～--exact` 縺ｯ `k = E` 莉倥″縺ｮ
`--router-mode none` 縺ｮ逵∫払蠖｢縺ｧ縺吶・

`--router-mode none` 縺ｨ荳邱偵↓ `--router-scale` 繧呈ｸ｡縺励◆蝣ｴ蜷医√せ繧ｱ繝ｼ繝ｫ縺輔ｌ縺滄㍾縺ｿ縺ｯ荳榊､画擅莉ｶ繧・
螢翫☆縺溘ａ縲√◎縺ｮ蛟､縺ｯ・郁ｭｦ蜻贋ｻ倥″縺ｧ・臥┌隕悶＆繧後∪縺吶ょｮ滄圀縺ｮ謗ｨ隲悶・ `softmax` + top-k 繧剃ｽｿ縺・・縺ｧ縲・
荳願ｨ倥・ ones-router 讒区・繧剃ｽｿ繧上↑縺・剞繧翫∝､画鋤蠕後・繝｢繝・Ν縺ｯ*讖溯・逧・↓鬘樔ｼｼ*縺励※縺・ｋ縺縺代〒蜷御ｸ縺ｧ縺ｯ
縺ゅｊ縺ｾ縺帙ｓ縲ゅ◎縺ｮ讒区・縺ｯ縺ｾ縺輔↓縲∝・蜑ｲ繧偵お繝ｳ繝峨ヤ繝ｼ繧ｨ繝ｳ繝峨〒讀懆ｨｼ縺ｧ縺阪ｋ繧医≧縺ｫ縺吶ｋ縺溘ａ縺ｫ蟄伜惠縺励∪縺吶・

### 繧ｰ繝ｫ繝ｼ繝怜喧謌ｦ逡･

| `--grouping` | 諢丞袖 | 繝・Φ繧ｽ繝ｫ繝・・繧ｿ縺悟ｿ・ｦ√° |
| --- | --- | --- |
| `contiguous` | expert `e` 縺瑚｡・`[eﾂｷI/E, (e+1)ﾂｷI/E)` 繧貞叙繧・| 縺・＞縺・|
| `norm` | 荳ｭ髢薙Θ繝九ャ繝医ｒ蟇ｾ蠢懊☆繧・`gate_proj`・医↑縺代ｌ縺ｰ `up_proj`・芽｡後・ L2 繝弱Ν繝縺ｧ荳ｦ縺ｹ譖ｿ縺医※縺九ｉ繝√Ε繝ｳ繧ｯ蛹悶ゅ碁㍾隕√阪↑繝ｦ繝九ャ繝医ｒ expert 髢薙↓蛻・淵縺輔○繧・| 縺ｯ縺・ｼ医Ξ繧､繝､縺斐→縺ｫ 1 繝・Φ繧ｽ繝ｫ繧剃ｽ吝・縺ｫ 1 蝗櫁ｪｭ繧・・|
| `random` | 繝ｬ繧､繝､縺斐→縺ｮ繧ｷ繝ｼ繝我ｻ倥″鄂ｮ謠幢ｼ・--seed + layer`・・| 縺・＞縺・|

3 縺､縺ｨ繧ょ宍蟇・↑蛻・牡縺ｧ縺吶Ａ--seed` 縺ｯ `random` 繧ｰ繝ｫ繝ｼ繝怜喧縺ｨ `random` router 蛻晄悄蛹悶ｒ
蜀咲樟蜿ｯ閭ｽ縺ｫ縺励∪縺吶・

### router 繝｢繝ｼ繝・

| `--router-mode` | 繝・Φ繧ｽ繝ｫ縺ｮ荳ｭ霄ｫ |
| --- | --- |
| `uniform`・域里螳夲ｼ・| 螳壽焚 `scale/E`・・xpert 荳翫・ softmax 縺御ｸ讒倥↓縺ｪ繧具ｼ・|
| `random` | `scale ﾂｷ N(0, 1/竏唏)`縲√す繝ｼ繝我ｻ倥″ |
| `importance` | expert 縺斐→縺ｮ蜊倅ｽ阪ヮ繝ｫ繝蟷ｳ蝮・ｒ蟷ｳ蝮・1 縺ｫ豁｣隕丞喧縺励～H` 縺ｫ繝悶Ο繝ｼ繝峨く繝｣繧ｹ繝医＠縺ｦ `scale` 繧呈寺縺代◆繧ゅ・ |
| `none` | 蜴ｳ蟇・↑蜈ｨ 1・・cale 縺ｯ辟｡隕厄ｼ俄・蜀肴ｧ区・讀懆ｨｼ逕ｨ縺ｮ繝代せ |

router 縺ｯ蟶ｸ縺ｫ `float32`・・[E, H]`縲√Ξ繧､繝､縺ゅ◆繧・`EﾂｷH` 繝代Λ繝｡繝ｼ繧ｿ・峨〒譖ｸ縺榊・縺輔ｌ縺ｾ縺吶ょｰ上＆縺上・
繝ｭ繝ｼ繝峨☆繧九・縺ｫ譛繧ょｮ牙・縺縺九ｉ縺ｧ縺吶・

## 繝代Λ繝｡繝ｼ繧ｿ險育ｮ暦ｼ・estimate`・・

```
attention   = L ﾂｷ ( Hﾂｷd_q + 2ﾂｷHﾂｷd_kv + d_qﾂｷH )      d_q = headsﾂｷhead_dim, d_kv = kv_headsﾂｷhead_dim
mlp         = L ﾂｷ 3ﾂｷHﾂｷI        (swiglu; 2ﾂｷHﾂｷI for up/down-only MLPs)
embeddings  = VﾂｷH              (+ VﾂｷH for lm_head when tie_word_embeddings is false)
norms       = (2ﾂｷL + 1)ﾂｷH
router      = LﾂｷEﾂｷH
```

MoE 螟画鋤縺ｯ譛蛻昴・ 4 縺､繧貞､峨∴縺ｾ縺帙ｓ縲ゅ＠縺溘′縺｣縺ｦ:

```
total   = attention + mlp + embeddings + norms            (invariant, + router)
active  = attention + embeddings + norms + router + (k/E)ﾂｷmlp
```

**荳矩剞縺ｯ dense 縺ｮ谿九ｊ縺ｧ縺吶・* `k/E 竊・0` 縺ｨ縺吶ｋ縺ｨ `active 竊・attention + embeddings + norms` 縺ｫ
縺ｪ繧翫∪縺吶ら岼讓吶・譛牙柑繝代Λ繝｡繝ｼ繧ｿ謨ｰ縺後％繧後ｒ荳句屓繧句ｴ蜷医√←繧薙↑ `E`/`k` 縺ｧ繧ょ芦驕斐〒縺阪∪縺帙ｓ縲Ａestimate` 縺ｯ
縺昴・譌ｨ繧定｡ｨ遉ｺ縺励∽ｸ矩剞繧堤､ｺ縺励∪縺呻ｼ域怙濶ｯ繧ｱ繝ｼ繧ｹ縺ｯ菴ｿ逕ｨ蜿ｯ閭ｽ縺ｪ譛螟ｧ `E` 縺ｧ縺ｮ `k=1`・峨・attention 縺縺・縺・
逶ｮ讓吶ｒ雜・∴繧句ｴ蜷医｀oE 縺ｮ surgery 縺ｧ縺ｯ縺ｾ縺｣縺溘￥蜉ｩ縺代↓縺ｪ繧翫∪縺帙ｓ縲ら岼讓吶↓蛻ｰ驕斐☆繧句燕縺ｫ attention 繧・
繧ｹ繝代・繧ｹ蛹悶∪縺溘・蛻・ｧ｣・・QA/MQA縲∽ｽ弱Λ繝ｳ繧ｯ縲√ヶ繝ｭ繝・け逍趣ｼ峨☆繧句ｿ・ｦ√′縺ゅｊ縺ｾ縺吶・

### 險育ｮ嶺ｾ・ 27B 逶ｸ蠖薙・ Llama 讒区・

`examples/27b/config.json`: hidden 5120縲・4 繝ｬ繧､繝､縲（ntermediate 13824縲・0 繝倥ャ繝峨・ KV 繝倥ャ繝峨・
隱槫ｽ・256000縲「ntied縲・

| 蛹ｺ蛻・| 繝代Λ繝｡繝ｼ繧ｿ謨ｰ |
| --- | --- |
| attention | 62,914,560 ﾃ・64 = **4,026,531,840**・・9.90%・・|
| mlp | 212,336,640 ﾃ・64 = **13,589,544,960**・・7.15%・・|
| embeddings | 256000ﾂｷ5120ﾂｷ2 = **2,621,440,000**・・2.95%・・|
| norms | 129ﾂｷ5120 = **660,480** |
| **蜷郁ｨ・* | **20,238,177,280**・・0.24 B・・|
| dense 縺ｮ谿九ｊ | **6,648,632,320**・・.65 B・・|

`--target-active 3B` 竊・**蛻ｰ驕比ｸ崎・**: attention 縺縺代〒 4.03 B 縺ゅｊ縲‥ense 縺ｮ谿九ｊ縺ｯ 6.65 B 縺ｧ縺吶・
`E=64` 縺ｧ縺ｮ譛濶ｯ縺ｮ `k=1` 荳矩剞縺ｯ 6,881,940,480・・.88 B・峨〒縺吶・ B 繧帝＃謌舌☆繧九↓縺ｯ attention *縺ｨ*
embeddings 縺ｮ荳｡譁ｹ繧偵せ繝代・繧ｹ蛹悶☆繧句ｿ・ｦ√′縺ゅｊ縲√％縺ｮ繝・・繝ｫ縺ｮ遽・峇螟悶〒縺吶Ａestimate` 縺ｯ縺斐∪縺九＆縺壹↓
縺昴・譌ｨ繧定｡ｨ遉ｺ縺励∪縺吶・

`--target-total 27B` 繧ょ挨縺ｮ逅・罰縺ｧ蛻ｰ驕比ｸ崎・縺ｧ縺吶らｷ上ヱ繝ｩ繝｡繝ｼ繧ｿ謨ｰ縺ｯ MoE 螟画鋤縺ｧ荳榊､峨□縺九ｉ縺ｧ縺吶・
`estimate` 縺ｯ謨ｰ蛟､繧偵〒縺｣縺｡荳翫￡繧倶ｻ｣繧上ｊ縺ｫ縲∝ｿ・ｦ√→縺ｪ繧句咲紫・遺沿1.33ﾃ励√◆縺ｨ縺医・ intermediate_size
竕・8,432 縺ｾ縺溘・ 竕・5 繝ｬ繧､繝､・峨ｒ蝣ｱ蜻翫＠縺ｾ縺吶・

## 繧ｹ繝医Μ繝ｼ繝溘Φ繧ｰ縺ｨ蜃ｺ蜉帙・螳牙・諤ｧ

* 蜷梧凾縺ｫ逕溘″縺ｦ縺・ｋ縺ｮ縺ｯ蜈･蜉帙ユ繝ｳ繧ｽ繝ｫ 1 縺､縺ｨ蜃ｺ蜉帙す繝｣繝ｼ繝峨ヰ繝・ヵ繧｡ 1 縺､縺縺代〒縺吶ょ・蜉帙ユ繝ｳ繧ｽ繝ｫ縺ｯ
  縺昴ｌ縺槭ｌ縺ｮ繧ｷ繝｣繝ｼ繝峨°繧・`seek`/`read` 縺ｧ隱ｭ縺ｾ繧後∪縺呻ｼ医Δ繝・Ν蜈ｨ菴薙・ mmap 縺ｯ縺励∪縺帙ｓ・峨・
* 蜃ｺ蜉帙す繝｣繝ｼ繝峨・ `--shard-size-mb`・域里螳・1024・峨∪縺ｧ雋ｪ谺ｲ縺ｫ隧ｰ繧√ｉ繧後∵怙蠕後↓繝ｪ繝阪・繝縺輔ｌ繧九・縺ｧ縲・
  `model-XXXXX-of-YYYYY` 縺ｯ蟶ｸ縺ｫ逵溘・繧ｷ繝｣繝ｼ繝画焚繧堤､ｺ縺励∪縺吶・
* `--out` 縺ｯ譁ｰ隕上∪縺溘・遨ｺ縺ｧ縺ゅｋ蠢・ｦ√′縺ゅｊ縺ｾ縺吶Ａ--force` 繧剃ｻ倥￠繧九→縲∝・蜉帙ョ繧｣繝ｬ繧ｯ繝医Μ蜀・・譌｢蟄倥・
  `*.safetensors`/`*.json` 縺梧嶌縺崎ｾｼ縺ｿ蜑阪↓蜑企勁縺輔ｌ・医◎縺ｮ譌ｨ縺悟ｱ蜻翫＆繧後∪縺呻ｼ峨√◎繧御ｻ･螟悶↓縺ｯ
  隗ｦ繧後∪縺帙ｓ縲・
* `--dtype preserve`・域里螳夲ｼ峨・蜷・ユ繝ｳ繧ｽ繝ｫ縺ｮ蜈・・ dtype・・F32`縲～F16`縲～BF16`・峨ｒ菫昴■縺ｾ縺吶・
  BF16 縺ｯ繧ｹ繝ｩ繧､繧ｹ縺ｮ縺溘ａ縺ｫ float32 縺ｸ繝・さ繝ｼ繝峨＆繧後〉ound-to-nearest-even 縺ｧ蜀阪お繝ｳ繧ｳ繝ｼ繝峨＆繧後ｋ縺溘ａ縲・
  蛻・牡縺ｯ bf16 縺ｧ陦ｨ迴ｾ蜿ｯ閭ｽ縺ｪ蛟､縺ｫ蟇ｾ縺励※繝薙ャ繝亥宍蟇・〒縲√ヵ繧｡繧､繝ｫ繧帝ｻ吶▲縺ｦ蠎・￡繧九％縺ｨ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・
* `--dry-run` 縺ｯ譖ｸ縺崎ｾｼ縺ｾ縺壹↓繝励Λ繝ｳ縲∝ｽ｢迥ｶ縲∝・蜉帙し繧､繧ｺ繧定ｨ育ｮ励＠縺ｾ縺吶・
* 騾ｲ謐苓｡鯉ｼ・[dense2moe] ...` 縺ｨ `[warn] ...`・峨・ **stderr** 縺ｫ蜃ｺ繧九◆繧√《tdout 縺ｯ
  讖滓｢ｰ蜿ｯ隱ｭ縺ｮ縺ｾ縺ｾ縺ｧ縺吶ＡDENSE2MOE_QUIET=1` 縺ｧ謚大宛縺ｧ縺阪∪縺吶・

## `verify`

safetensors 縺ｮ繝倥ャ繝繝ｼ縺縺代ｒ隱ｭ縺ｿ・亥ｷｨ螟ｧ繝｢繝・Ν縺ｧ繧るｫ倬滂ｼ峨∵ｬ｡繧呈､懈渊縺励∪縺・

* 蜷・Ξ繧､繝､縺ｫ荳雋ｫ縺励◆ `[I/E, H]` / `[H, I/E]` 蠖｢迥ｶ縺ｮ `E` 蛟九・ expert 縺後≠繧翫“ate 縺ｯ莉ｻ諢上〒縺ゅｋ縺薙→縲・
* 蜷・Ξ繧､繝､縺ｫ蠖｢迥ｶ `[E, H]` 縺ｮ router 縺後≠繧九％縺ｨ縲・
* dense 縺ｮ `mlp.up_proj` / `gate_proj` / `down_proj` 驥阪∩縺梧ｮ九▲縺ｦ縺・↑縺・％縺ｨ縲・
* 髱・MLP 繝・Φ繧ｽ繝ｫ・亥錐蜑・+ 蠖｢迥ｶ + 繝代Λ繝｡繝ｼ繧ｿ謨ｰ・峨′ `--source` 縺ｨ蜷御ｸ縺ｧ縺ゅｋ縺薙→縲・
* router 繧帝勁縺冗ｷ上ヱ繝ｩ繝｡繝ｼ繧ｿ謨ｰ縺御ｿ晏ｭ倥＆繧後√Ξ繧､繝､縺斐→縺ｮ MLP 螳ｹ驥上′菫晏ｭ倥＆繧後※縺・ｋ縺薙→縲・
* `config.intermediate_size` 縺後ユ繝ｳ繧ｽ繝ｫ縺ｨ荳閾ｴ縺吶ｋ縺薙→縲・
* 譛牙柑繝代Λ繝｡繝ｼ繧ｿ縺ｮ險育ｮ・ `dense + (k/E)ﾂｷmlp + router`縲ょ粋險医↓蟇ｾ縺吶ｋ蜑ｲ蜷井ｻ倥″縺ｧ陦ｨ遉ｺ縺輔ｌ縺ｾ縺吶・

邨ゆｺ・さ繝ｼ繝峨・謌仙粥譎・`0`縲∝､ｱ謨玲凾 `1`縲∽ｽｿ逕ｨ譁ｹ豕・險ｭ螳壹お繝ｩ繝ｼ譎・`2` 縺ｧ縺吶・

## 繝・せ繝・

```powershell
cd C:\Users\rinde\.openclaw\workspace
python -m unittest discover -s tools\dense2moe\tests -v
```

279 蛟九・繝・せ繝茨ｼ・tage 1 縺・27縲《tage 2 縺・24縲∥uto 縺・16縲｝lace 縺・27縲》rain 縺・18縲“guf 縺・8縲・
archmap 縺・10縲｜ases 縺・10縲‘xport modes 縺・95縲…o-activation 縺・13縲“roup order 縺・2縲・
quant plan 縺・15縲〉un plan 縺・14・峨〒縲√メ繧ｧ繝・け繝昴う繝ｳ繝医↑縺励〒邏・35 遘偵∝ｮ溘メ繧ｧ繝・け繝昴う繝ｳ繝医・
繧ｨ繝ｳ繝峨ヤ繝ｼ繧ｨ繝ｳ繝牙ｮ溯｡後ｒ蜷ｫ繧√ｋ縺ｨ邏・4 蛻・〒縺吶ゅき繝舌・遽・峇: 繝・Φ繧ｽ繝ｫ縺ｮ
蜷榊燕/蠖｢迥ｶ/繝代Λ繝｡繝ｼ繧ｿ菫晏ｭ倥“ate 縺ゅｊ縺ｨ up/down 縺ｮ縺ｿ縺ｮ MLP 縺ｫ蟇ｾ縺吶ｋ蜴ｳ蟇・↑ expert 蜥後・蜀肴ｧ区・縲・
contiguous/norm/random 繧ｰ繝ｫ繝ｼ繝怜喧縲。F16 縺ｮ菫晏ｭ倥｀LP bias縲∵怏蜉ｹ縺ｪ index 繧呈戟縺､
繝槭Ν繝√す繝｣繝ｼ繝牙・蜉帙→繝槭Ν繝√す繝｣繝ｼ繝牙・蜉帙∽ｸ頑嶌縺阪・諡貞凄縲～I` 縺ｮ荳榊插遲牙・蜑ｲ縺ｮ諡貞凄縲・
譌｢縺ｫ MoE 縺ｪ繝｢繝・Ν縺ｮ蜀榊､画鋤縺ｮ諡貞凄縲∽ｸ｡譁ｹ蜷代・ safetensors 逶ｸ莠帝°逕ｨ・亥・蠑上ヱ繝・こ繝ｼ繧ｸ縺後≠繧句ｴ蜷茨ｼ峨・
4 縺､縺ｮ router 繝｢繝ｼ繝峨☆縺ｹ縺ｦ縺ｨ seed 縺ｮ蜀咲樟諤ｧ縲∽ｺ育ｮ苓ｨ育ｮ励→ 27B/3B 縺ｮ蛻､螳壹・
CLI 縺ｮ `estimate`/`plan` 縺ｮ謖吝虚縲・

Stage 2: `refmlp` 蟇ｾ 謇玖ｨ育ｮ励・ swiglu / up-down-GELU 縺ｨ蛻・牡荳榊､画擅莉ｶ縲・
k=E 縺ｧ縺ｮ `oracle` 縺ｮ蜴ｳ蟇・ｧ縲∝腰隱ｿ縺ｪ蜉｣蛹悶√き繧ｦ繝ｳ繝医・蜷郁ｨ医′ Nﾂｷk 縺ｫ縺ｪ繧九％縺ｨ縲〉outer 縺ｮ val 邊ｾ蠎ｦ縺・
繝√Ε繝ｳ繧ｹ莉･荳翫〒縺ゅｋ縺薙→縲《queeze 譖ｲ邱壹・蜊倩ｪｿ諤ｧ縲゛SON 縺ｨ閾ｪ蜍暮∈謚槭∽ｺ育ｮ怜・縺ｮ蜑ｲ繧雁ｽ薙※縲∵忰蟆ｾ蜆ｪ蜈医・
蜑頑ｸ帙√ヵ繝ｩ繧ｰ縺後≠繧句ｴ蜷医・縺ｿ縺ｮ繝峨Ο繝・・縲∬ｪ､蟾ｮ荳企剞蜀・・ 2/3/4/6/8 繝薙ャ繝医ヱ繝・け蠕蠕ｩ縲・
`examples/tiny_moe` 縺ｫ蟇ｾ縺吶ｋ `prove`縲《tage-2 CLI 7 繧ｳ繝槭Φ繝峨・繧ｹ繝｢繝ｼ繧ｯ繝・せ繝医・

`auto`: 繝ｬ繧､繝､讀懷・縲・撼繧ｼ繝ｭ蛻ｩ逕ｨ邇・〒繧ｰ繝ｭ繝ｼ繝舌Ν莠育ｮ励′豁｣遒ｺ縺ｫ螳医ｉ繧後ｋ縺薙→縲・
蟆上＆縺・ｺ育ｮ励′螟ｧ縺阪＞莠育ｮ励↓蜍昴◆縺ｪ縺・％縺ｨ縲～pack.load_plan` 邨檎罰縺ｮ繝励Λ繝ｳ隱ｭ縺ｿ霎ｼ縺ｿ縺ｨ
`pack --plan` 縺ｫ繧医ｋ `quant_manifest.json` 蜀・ン繝・ヨ縺ｮ蜀咲樟縲～--auto-k` 縺ｮ閹昴′
`E` 繧定ｶ・∴縺壹∝￥縺｣縺溘Δ繝・Ν縺ｧ譛牙柑繝舌う繝医ｒ蜑翫ｋ縺薙→縲”idden 繝輔ぃ繧､繝ｫ縺後↑縺・ｴ蜷医・螟ｱ謨・
・・--allow-synthetic` 謖・ｮ壽凾縺ｯ隴ｦ蜻翫＠縺ｦ邯夊｡鯉ｼ峨√ヱ繝・け貂医∩繝励Λ繝ｳ縺ｫ蟇ｾ縺吶ｋ `dequant-check` 縺ｮ PASS縲・

`place`: 螳ｹ驥上′豎ｺ縺励※雜・℃縺輔ｌ縺ｪ縺・％縺ｨ・・RAM 繧ｼ繝ｭ縺ｮ螳溯｡後→ `--reserve-vram` 繧貞性繧・峨・
蛛上▲縺溘ヵ繧｣繧ｯ繧ｹ繝√Ε縺ｧ譛繧ゅ・繝・ヨ縺ｪ expert 縺・VRAM 縺ｫ縲∵怙繧ゅさ繝ｼ繝ｫ繝峨↑ expert 縺・SSD 縺ｫ
驟咲ｽｮ縺輔ｌ繧九％縺ｨ縲〃RAM 繧貞｢励ｄ縺励※繧・ms/token 隕狗ｩ阪ｂ繧翫′荳翫′繧峨↑縺・％縺ｨ縲〔-hot 隕狗ｩ阪ｂ繧翫′
all-experts 隕狗ｩ阪ｂ繧翫ｒ蜴ｳ蟇・↓荳句屓繧九％縺ｨ縲～--plan-in` 縺ｮ蟷・′ `quant` 閾ｪ霄ｫ縺ｮ
繝代ャ繧ｯ繧ｵ繧､繧ｺ縺ｨ繝舌う繝亥腰菴阪〒荳閾ｴ縺励※蜀咲樟縺輔ｌ繧九％縺ｨ縲～--joint` 縺・`--max-distortion` 繧貞ｮ医ｊ縲・
豎ｺ螳夂噪縺ｧ縲∝ｮ溯｡御ｸ崎・縺ｪ荳企剞繧呈・遒ｺ縺ｪ繝｡繝・そ繝ｼ繧ｸ縺ｧ諡貞凄縺吶ｋ縺薙→縲～8GB`/`64GB`/`1.2TB` 縺ｮ繝代・繧ｹ縲・
`--hardware auto` 縺ｮ繝輔か繝ｼ繝ｫ繝舌ャ繧ｯ邨瑚ｷｯ縲～place` CLI 縺・`fmoe-place-v1` 繝励Λ繝ｳ繧呈嶌縺榊・縺吶％縺ｨ縲・

螟画鋤縺ｮ騾ｲ謐励・ stderr 縺ｫ蜃ｺ縺ｾ縺吶よ椛蛻ｶ縺吶ｋ縺ｫ縺ｯ `DENSE2MOE_QUIET=1` 繧定ｨｭ螳壹＠縺ｦ縺上□縺輔＞・医ユ繧ｹ繝医ｂ
縺昴≧縺励※縺・∪縺呻ｼ峨・

`gguf`: Mixtral 縺ｮ繝ｪ繝阪・繝縺ｨ險ｭ螳壹∵嶌縺肴鋤縺亥ｾ後↓ expert/attention 繝・Φ繧ｽ繝ｫ縺後ン繝・ヨ荳閾ｴ縺吶ｋ縺薙→縲・
Mixtral 莉･螟悶・ attention 縺悟錐蜑阪ｒ謖吶￡縺ｦ諡貞凄縺輔ｌ繧九％縺ｨ縲～--drop-shared-bias` 縺ｮ譏守､ｺ逧・ｦ∵ｱゅ・
`--expert-scale` 縺・`w2` 縺縺代↓隗ｦ繧後ｋ縺薙→縲～auto` 繧ｹ繧ｱ繝ｼ繝ｫ縺瑚ｨｭ螳壹ヵ繝ｩ繧ｰ縺ｫ蠕薙≧縺薙→縲よ怙蠕後・繝・せ繝医・
蜷域・ tiny 繝｢繝・Ν繧・GGUF 縺ｾ縺ｧ螟画鋤縺励〕lama-completion + llama-perplexity 繧貞ｮ溯｡後＠縺ｾ縺吶・
荳崎ｶｳ縺励※縺・ｋ隕∫ｴ・医ヰ繧､繝翫Μ / 螟画鋤蝎ｨ繧ｽ繝ｼ繧ｹ / venv・峨ｒ遉ｺ縺励※繧ｹ繧ｭ繝・・縺吶ｋ縺九・
`DENSE2MOE_TEST_DOWNLOAD=1` 縺ｧ蜿門ｾ励〒縺阪∪縺吶・

`export modes`・・tests/test_export_modes.py`縲・5 繝・せ繝茨ｼ・ 繧ｱ繧､繝代ン繝ｪ繝・ぅ繝槭ヨ繝ｪ繧ｯ繧ｹ縺・
蜈ｨ繧｢繝繝励ち繧偵き繝舌・縺励～moe_gguf` 繧剃ｸｻ蠑ｵ縺吶ｋ縺ｮ縺ｯ llama 縺縺代〒縺ゅｋ縺薙→縲～--mode auto` 縺・
llama 縺ｧ縺ｯ `moe` + 逅・罰繧偵・ 繝輔ぃ繝溘Μ縺吶∋縺ｦ縺ｧ縺ｯ `collapsed` + 逅・罰繧定ｿ斐☆縺薙→縲“pt2 縺ｫ蟇ｾ縺吶ｋ
`--mode moe` 縺後ヵ繧｡繝溘Μ縲∫炊逕ｱ縲√・繝医Μ繧ｯ繧ｹ縺ｨ縺ｨ繧ゅ↓螟ｱ謨励☆繧九％縺ｨ縲…onvert -> collapse 縺・
contiguous/random/norm 繧ｰ繝ｫ繝ｼ繝怜喧縺ｨ F32/F16/BF16 縺ｧ llama/gpt2/t5 縺ｫ縺､縺・※**繝薙ャ繝亥宍蟇・*
・域怙螟ｧ邨ｶ蟇ｾ蟾ｮ縺後■繧・≧縺ｩ 0.0・峨〒縺ゅｊ縲「pdown/phi3/falcon/mpt/bert 縺ｧ縺ｯ contiguous/random 縺ｧ
縺昴≧縺ｧ縺ゅｋ縺薙→縲…ollapsed 險ｭ螳壹′蜈・・ `model_type`/`architectures` 繧呈戟縺｡ MoE 繧ｭ繝ｼ縺後↑縺・％縺ｨ縲・
Conv1D 縺ｮ蜷代″縲∬檮蜷・`gate_up_proj`縲ゝ5 繧ｨ繝ｳ繧ｳ繝ｼ繝/繝・さ繝ｼ繝縺ｮ繧ｫ繧ｦ繝ｳ繝医′蠕蠕ｩ蠕後ｂ菫昴◆繧後ｋ縺薙→縲・
險倬鹸縺輔ｌ縺溽ｽｮ謠帙↑縺励・ `norm` 繧ｰ繝ｫ繝ｼ繝怜喧縺悟ｯｾ蜃ｦ豕輔ｒ遉ｺ縺励※諡貞凄縺励～--source` 莉倥″縺ｧ謌仙粥縺吶ｋ縺薙→縲・
gpt2/falcon 縺ｮ `n_ff = 4*H` 繧ｬ繝ｼ繝峨′逋ｺ轣ｫ縺吶ｋ縺薙→縲√ン繝ｫ繝峨ヴ繝ｳ縺ｮ繝代・繧ｹ縲√い繝ｼ繧ｫ繧､繝・CRC 繝√ぉ繝・け縲・
蝗ｺ螳夂沿 requirements 繝輔ぃ繧､繝ｫ縲～--expect-ppl` 繝峨Μ繝輔ヨ縺ｮ縺・★繧後↓繧ら峩謗･繝・せ繝医′縺ゅｋ縺薙→縲・
繧ｨ繝ｳ繝峨ヤ繝ｼ繧ｨ繝ｳ繝峨ユ繧ｹ繝茨ｼ亥ｮ・GPT-2縲’alcon 繧｢繝繝励ち荳翫・ bloom-560m縲》iny falcon縲・
Qwen2.5-0.5B 縺ｮ collapsed縲～qwen3moe` 縺ｨ縺励※縺ｮ Qwen3-0.6B縲～arch=llama` 縺ｨ `n_expert=E` 縺ｧ
繧ｨ繧ｯ繧ｹ繝昴・繝医＠縺溷粋謌・DeepSeek-LLM 蠖｢迥ｶ縺ｮ MQA 繝√ぉ繝・け繝昴う繝ｳ繝茨ｼ峨・
convert -> export -> generate -> PPL 貂ｬ螳壹ｒ陦後＞縲∽ｸ崎ｶｳ縺励※縺・ｋ隕∫ｴ・医ヰ繧､繝翫Μ縲∝､画鋤蝎ｨ繧ｽ繝ｼ繧ｹ縲」env縲・
繝√ぉ繝・け繝昴う繝ｳ繝茨ｼ・DENSE2MOE_TEST_GPT2_DIR` / `_BLOOM_DIR` / `_FALCON_DIR`・峨√∪縺溘・
llama.cpp 縺梧拠蜷ｦ縺吶ｋ繝√ぉ繝・け繝昴う繝ｳ繝医ヨ繝ｼ繧ｯ繝翫う繧ｶ・・BPE pre-tokenizer`・会ｼ峨ｒ遉ｺ縺励※繧ｹ繧ｭ繝・・縺励∪縺吶・
蠕瑚・・繧ｨ繧ｯ繧ｹ繝昴・繝医・繝舌げ縺ｧ縺ｯ縺ｪ縺上√メ繧ｧ繝・け繝昴う繝ｳ繝亥・縺ｮ蛻ｶ邏・→縺励※蜷肴欠縺励＆繧後∪縺吶・

## 蛻ｶ髯蝉ｺ矩・/ 譌｢遏･縺ｮ繧ｮ繝｣繝・・

* **MLP 縺ｮ蜻ｽ蜷・* 窶・9 縺､縺ｮ隕冗ｴ・ｒ隱崎ｭ倥＠縺ｾ縺呻ｼ・archmap`・・ llama/qwen/mistral/gemma縲・
  up+down縲｝hi3 陞榊粋縲“pt2 Conv1D縲’alcon/bloom縲［pt縲｜ert縲》5縲ゅ◎繧御ｻ･螟厄ｼ・PT 縺ｮ
  `fc1/fc2`縲∫峡閾ｪ陞榊粋縲｀oE 繧ｽ繝ｼ繧ｹ・峨・謗ｨ貂ｬ縺帙★縲∬ｦ九◆蜷榊燕繧堤､ｺ縺励※諡貞凄縺励∪縺吶・
  Falcon/BERT/T5 縺ｯ縺ｩ縺｡繧峨・陦悟・縺ｮ蜷代″繧ょ女縺台ｻ倥￠・・nn.Linear` 縺ｮ `[I,H]` 縺ｾ縺溘・ Conv1D 縺ｮ `[H,I]`・峨・
  隗｣豎ｺ縺輔ｌ縺溷髄縺阪・繝ｬ繧､繝､縺斐→縺ｫ險倬鹸縺輔ｌ繧九◆繧√・・お繧ｯ繧ｹ繝昴・繝医′鬟溘＞驕輔≧縺薙→縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・
* **`down_proj.bias`** 縺ｯ蜉邂礼噪縺ｫ蛻・牡縺ｧ縺阪∪縺帙ｓ: `ﾎ｣_e (窶ｦ + b_down) = Eﾂｷb_down` 縺縺九ｉ縺ｧ縺吶ょ・縺ｮ蜷榊燕縺ｧ
  1 蝗槭□縺台ｿ晄戟縺輔ｌ・郁ｭｦ蜻翫′蜃ｺ縺ｾ縺呻ｼ峨｀oE 縺ｮ繝輔か繝ｯ繝ｼ繝峨ヱ繧ｹ縺ｯ expert 縺ｮ蜥後・蠕後↓**1 蝗・*蜉縺医ｋ蠢・ｦ√′縺ゅｊ縲・
  expert 縺斐→縺ｫ蜉縺医※縺ｯ縺・￠縺ｾ縺帙ｓ縲・ixtral 閾ｪ菴薙↓ MLP bias 縺ｯ縺ｪ縺・◆繧√√％繧後・縺ｾ繧後〒縺吶・
* **荳榊插荳縺ｪ繝ｬ繧､繝､** 窶・縺吶∋縺ｦ縺ｮ繝ｬ繧､繝､縺悟酔縺・`(I, H)` 蠖｢迥ｶ繧貞・譛峨☆繧句ｿ・ｦ√′縺ゅｊ縲√Ξ繧､繝､縺斐→縺ｮ
  expert 謨ｰ縺ｯ繧ｵ繝昴・繝医＆繧後∪縺帙ｓ縲・
* **`train` 縺ｯ繝ｬ繧､繝､繝ｭ繝ｼ繧ｫ繝ｫ縺ｧ縲√お繝ｳ繝峨ヤ繝ｼ繧ｨ繝ｳ繝峨〒縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・* 繧ｭ繝｣繝・す繝･貂医∩蜈･蜉帑ｸ翫〒 MLP 繝ｬ繧､繝､繧・
  蟄ｦ鄙偵＠縲∥ttention 縺ｯ螳溯｡後＠縺ｪ縺・◆繧√∝鏡驟阪′繝ｬ繧､繝､蠅・阜繧定ｶ翫∴繧九％縺ｨ縺ｯ縺ｪ縺上∝・謨｣蟄ｦ鄙偵ｄ
  expert 荳ｦ蛻怜ｭｦ鄙偵’lash-attention縲，PU 荳翫・ AMP 繧ゅ≠繧翫∪縺帙ｓ縲Ａ--full` 縺ｯ繝ｬ繧､繝､髢薙〒 1 縺､縺ｮ
  繧ｪ繝励ユ繧｣繝槭う繧ｶ繧貞・譛峨＠縺ｾ縺吶′縲∝推繝ｬ繧､繝､縺ｯ萓晉┯縺ｨ縺励※閾ｪ霄ｫ縺ｮ豢ｻ諤ｧ蛟､縺ｧ蟄ｦ鄙偵＠縺ｾ縺吶Ｓouter 繝｢繝ｼ繝峨・
  繝舌ャ繝√≠縺溘ｊ 1 蝗槭・ dense 逶ｸ蠖薙ヵ繧ｩ繝ｯ繝ｼ繝会ｼ亥・ E expert縲“rad 縺ｪ縺暦ｼ峨ｒ隕√＠縲∝ｮ溘Ξ繧､繝､縺ｧ縺ｮ CPU
  繧ｹ繝ｫ繝ｼ繝励ャ繝医・蟆上＆縺・〒縺吶ゅヨ繝ｼ繧ｯ繝翫う繧ｶ縺ｯ繝吶せ繝医お繝輔か繝ｼ繝医〒・亥ｭｦ鄙偵そ繧ｯ繧ｷ繝ｧ繝ｳ蜿ら・・峨∝沂繧∬ｾｼ縺ｿ
  繝励Ο繧ｭ繧ｷ縺ｯ繧ｭ繝｣繝・す繝･貂医∩豢ｻ諤ｧ蛟､縺ｮ莉｣譖ｿ縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・
* **Stage 1 縺ｯ蟄ｦ鄙偵ヤ繝ｼ繝ｫ縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・* Stage 1 縺ｫ縺ｯ陬懷勧逧・↑繝ｭ繝ｼ繝峨ヰ繝ｩ繝ｳ繧ｷ繝ｳ繧ｰ謳榊､ｱ繧・
  expert 荳ｦ蛻励す繝｣繝ｼ繝・ぅ繝ｳ繧ｰ繧ゅ≠繧翫∪縺帙ｓ縲Ａimportance`/`norm` 縺ｯ譌｢蟄倥Θ繝九ャ繝医ｒ荳ｦ縺ｹ譖ｿ縺医ｋ縺縺代〒縲・
  繝ｩ繝ｳ繝繝蛻晄悄蛹悶＆繧後◆ router 繧定憶縺上・縺励∪縺帙ｓ縲ゅ□縺九ｉ縺薙◎ `fit`縲～squeeze`縲～train` 縺悟ｭ伜惠縺励∪縺吶・
* **`auto` 縺ｯ雋ｪ谺ｲ縺ｧ縺ゅｊ縲∝宍蟇・↑繧ｰ繝ｭ繝ｼ繝舌Ν譛驕ｩ隗｣縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・* water-filling 縺ｯ谿九ｊ莠育ｮ励↓
  蜿弱∪繧峨↑縺・怙蛻昴・繧｢繝・・繧ｰ繝ｬ繝ｼ繝峨〒豁｢縺ｾ繧奇ｼ医ｈ繧雁ｮ我ｾ｡縺ｧ豈皮紫縺ｮ菴弱＞繧｢繝・・繧ｰ繝ｬ繝ｼ繝峨∈縺ｮ鄂ｮ縺肴鋤縺医・
  陦後＞縺ｾ縺帙ｓ・峨∵ｭｪ縺ｿ縺ｯ逶ｸ莠剃ｽ懃畑繧堤┌隕悶＠縺ｦ expert 縺斐→縺ｫ貂ｬ繧峨ｌ縺ｾ縺吶ゅΞ繧､繝､蜊倅ｽ阪・繧ｳ繝槭Φ繝峨・
  萓晉┯縺ｨ縺励※ 1 繝ｬ繧､繝､縺壹▽隗｣譫舌＠縲∝ｮ滄圀縺ｮ hidden states 繧・`.npy`/`.npz` 縺ｨ縺励※萓帷ｵｦ縺吶ｋ蠢・ｦ√′縺ゅｊ縲・
  蜷域・繝輔か繝ｼ繝ｫ繝舌ャ繧ｯ縺ｯ驥阪∩縺ｮ諤ｧ雉ｪ縺ｧ縺吶・
* **`auto` 縺ｫ縺ｯ譛ｬ迚ｩ縺ｮ oracle 謗・ｼ輔′蠢・ｦ√〒縺吶・* 邯ｲ鄒・噪 `C(E,k)` 縺ｯ螟ｧ縺阪↑ `E` 縺ｨ荳ｭ髢鍋噪縺ｪ `k` 縺ｧ縺ｯ
  螳溯｡御ｸ崎・縺ｧ縺吶Ａ--max-subsets` 縺碁←逕ｨ縺輔ｌ縲∝ｮ溯｡御ｸ崎・縺ｪ `k` 縺ｯ `--auto-k` 縺ｮ繧ゅ→縺ｧ繧ｹ繧ｭ繝・・縺輔ｌ縲・
  繧ｬ繝ｼ繝牙､悶・蝗ｺ螳・`--top-k` 縺ｯ繧ｫ繧ｦ繝ｳ繝医ｒ遉ｺ縺励※螟ｱ謨励＠縺ｾ縺吶・
* **`place` 縺ｯ繝｢繝・Ν縺ｧ縺ゅｊ縲∝ｮ滓ｸｬ縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・* 荳螳壹・髫主ｱ､蛻･蟶ｯ蝓溘〒繝医・繧ｯ繝ｳ縺ゅ◆繧・`bytes_e` 繧・
  1 蝗櫁ｪｭ繧縺ｨ莉ｮ螳壹＠縲√Ξ繧､繝・Φ繧ｷ縲√が繝ｼ繝舌・繝ｩ繝・・縲√く繝｣繝・す繝･縲∥ttention/蝓九ａ霎ｼ縺ｿ縺ｮ繝医Λ繝輔ぅ繝・け縲・
  PCIe 縺ｮ遶ｶ蜷医・縺ｩ縺ｮ* k expert 縺悟酔譎ゅ↓逋ｺ轣ｫ縺吶ｋ縺九・蜷梧凾逕溯ｵｷ繝｢繝・Μ繝ｳ繧ｰ繧貞性縺ｿ縺ｾ縺帙ｓ・・ 縺､縺ｮ繝帙ャ繝医↑
  expert 縺悟酔譎ゅ↓逋ｺ轣ｫ縺吶ｋ繝医・繧ｯ繝ｳ縺ｯ譛溷ｾ・､繧医ｊ鬮倥さ繧ｹ繝医〒縺呻ｼ峨りｲｪ谺ｲ豕輔・蜴ｳ蟇・↑譛驕ｩ隗｣縺ｧ縺ｯ縺ｪ縺上・
  謨ｰ蛟､縺梧э蜻ｳ繧呈戟縺､縺ｫ縺ｯ繝ｩ繝ｳ繧ｿ繧､繝縺悟・蜉帙＆繧後◆繝・Φ繧ｽ繝ｫ縺斐→縺ｮ `bits`/`tier` 繧貞ｮ医ｋ蠢・ｦ√′縺ゅｊ縺ｾ縺吶・
  dense 縺ｮ谿九ｊ・・ttention/embeddings・峨・險育判蟇ｾ雎｡螟悶〒縺吶Ａ--reserve-vram` 繧剃ｽｿ縺｣縺ｦ縺上□縺輔＞縲・
  隕∵ｱゅ＆繧後◆ `freq/bytes` 鬆・ｺ上・繝偵Η繝ｼ繝ｪ繧ｹ繝・ぅ繝・け縺ｧ縺吶ゅ％縺ｮ逶ｮ逧・未謨ｰ縺ｫ蟇ｾ縺吶ｋ蛻・焚 LP 縺ｯ
  `freq` 縺縺代〒鬆・ｺ丈ｻ倥￠繧九◆繧√‘xpert 繧ｵ繧､繧ｺ縺御ｸ榊插荳縺ｪ蝣ｴ蜷茨ｼ・--plan-in`・峨∝・蝪ｫ縺ｯ繧上★縺九↓
  貅匁怙驕ｩ縺ｫ縺ｪ繧雁ｾ励∪縺吶・
* **驕ｩ蜷医＆繧後◆ router bias 縺ｯ繝｢繝・Ν縺ｫ譬ｼ邏阪〒縺阪∪縺帙ｓ縲・* Mixtral 縺ｮ `mlp.gate.weight` 縺ｯ `[E,H]` 縺ｧ縲・
  fmoe 縺ｯ隗｣譫千畑縺ｫ `(W, b)` 繧剃ｿ晄戟縺励∪縺吶′縲｜ias 繧呈嶌縺肴綾縺呎ｩ溯・縺ｯ譛ｪ螳溯｣・〒縺吶・
* **`--plan` 縺ｪ縺励・ `pack` 縺ｯ蜈ｨ expert 縺ｫ 1 縺､縺ｮ繝薙ャ繝亥ｹ・ｒ菴ｿ縺・∪縺吶・* `--plan`
  ・・allocate --plan-out` 縺ｾ縺溘・ `auto --plan-out`・峨ｒ謖・ｮ壹☆繧九→ expert 縺斐→縺ｮ蟷・′菴ｿ繧上ｌ縺ｾ縺吶′縲・
  驥丞ｭ仙喧蝎ｨ縺ｯ萓晉┯縺ｨ縺励※繧｢繝輔ぅ繝ｳ int 縺ｮ縺ｿ縺ｧ縺吶Ｕrellis / TCQ / 繝悶Ο繝・け蠖｢蠑上・譛ｪ螳溯｣・〒縺吶・
* **邱上ヱ繝ｩ繝｡繝ｼ繧ｿ謨ｰ縺ｯ豎ｺ縺励※螟峨ｏ繧翫∪縺帙ｓ縲・* 繝代Λ繝｡繝ｼ繧ｿ謨ｰ繧呈ｸ帙ｉ縺吝ｿ・ｦ√′縺ゅｋ縺ｪ繧峨√％縺ｮ繝・・繝ｫ縺ｯ
  驕ｩ蛻・〒縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・
* 謨ｰ蛟､縺ｮ蜴ｳ蟇・ｧ縺ｯ float32 縺ｨ BF16 縺ｫ縺､縺・※縲～--router-mode none`縲～k=E` 縺ｧ險ｼ譏弱＆繧後※縺・∪縺吶・
  softmax 繝ｫ繝ｼ繝・ぅ繝ｳ繧ｰ縺ｧ縺ｯ縲｀oE 縺ｯ險ｭ險井ｸ願ｿ台ｼｼ逧・↓縺励°遲我ｾ｡縺ｫ縺ｪ繧翫∪縺帙ｓ縲・

* **MoE GGUF 縺ｯ llama 繝輔ぃ繝溘Μ縲＿wen2/Qwen3縲．eepSeek-LLM 蜷代￠縺ｫ蟄伜惠縺励∪縺吶・* 縺薙ｌ繧峨・
  縺薙・繝薙Ν繝峨・ llama.cpp 縺悟ｮ溯｣・☆繧九げ繝ｩ繝輔〒縺吶・PT-2縲：alcon/Bloom縲｀PT縲。ERT縲ゝ5縲￣hi-3縲・
  GPT-NeoX縲；emma 縺ｯ dense 蟆ら畑繧ｰ繝ｩ繝輔↑縺ｮ縺ｧ縲√◎繧後ｉ縺ｫ蟇ｾ縺励※ `--mode moe` 縺ｯ・医ヵ繧｡繝溘Μ縲∫炊逕ｱ縲・
  繝槭ヨ繝ｪ繧ｯ繧ｹ縺ｨ縺ｨ繧ゅ↓・画拠蜷ｦ縺輔ｌ縲～--mode auto` 縺ｯ莉｣繧上ｊ縺ｫ collapsed 縺ｪ dense 繝｢繝・Ν繧・
  繧ｨ繧ｯ繧ｹ繝昴・繝医＠縺ｾ縺吶ゅ◎縺ｮ繝輔ぃ繧､繝ｫ縺ｯ*蜈・・繝｢繝・Ν縺昴・繧ゅ・*縺ｧ縺吶′縲‥ense 繝｢繝・Ν縺ｧ縺吶・oE 讒矩縺ｯ
  螟画鋤貂医∩繝・ぅ繝ｬ繧ｯ繝医Μ縺ｮ繝・ぅ繧ｹ繧ｯ荳翫↓縺ｮ縺ｿ蟄伜惠縺励√げ繝ｩ繝輔ｒ謖√◆縺ｪ縺・Λ繝ｳ繧ｿ繧､繝縺ｫ縺ｯ蟄伜惠縺励∪縺帙ｓ縲・
* **Gemma 繧・Gemma MoE 縺ｨ縺励※蜀阪Λ繝吶Ν莉倥￠縺吶ｋ縺薙→縺ｯ縺ｧ縺阪∪縺帙ｓ縲・* `gemma3moe` 縺ｯ荳頑ｵ√↓蟄伜惠縺励∪縺帙ｓ
  ・医し繝ｼ繝峨ヱ繝ｼ繝・ぅ縺ｮ tardellirs 繝代ャ繝√〒縺呻ｼ峨Ｍlama.cpp 縺ｮ `gemma4` 螟画鋤蝎ｨ縺ｫ縺ｯ expert 繝・Φ繧ｽ繝ｫ縺ｮ
  繧ｹ繝ｭ繝・ヨ・・experts.down_proj` + `router.proj`・峨′縺ゅｊ縺ｾ縺吶′縲“emma4 縺ｯ迢ｬ閾ｪ縺ｮ `layer_types`縲・
  KV 蜈ｱ譛峨√ヨ繝ｼ繧ｯ繝翫う繧ｶ縲√Ξ繧､繝､縺斐→縺ｮ蜈･蜉帛沂繧∬ｾｼ縺ｿ繧貞ｿ・ｦ√→縺吶ｋ縺溘ａ縲“emma3 縺ｮ dense
  繝√ぉ繝・け繝昴う繝ｳ繝医・縺昴・縺ｾ縺ｾ縺ｧ縺ｯ菴ｿ縺医★縲∽ｻ｣繧上ｊ縺ｫ collapsed 縺ｨ縺励※繧ｨ繧ｯ繧ｹ繝昴・繝医＆繧後∪縺吶・
* **DeepSeek-V2/V3 縺ｯ MoE 縺ｨ縺励※縺ｾ縺｣縺溘￥繧ｨ繧ｯ繧ｹ繝昴・繝医〒縺阪∪縺帙ｓ縲・* MLA attention
  ・・q_a_proj`/`kv_a_proj_with_mqa` + 縺阪ａ邏ｰ縺九＞蜈ｱ譛・expert・峨↓縺ｯ Mixtral/Qwen 縺ｮ繧ｹ繝ｭ繝・ヨ縺後↑縺上・
  dense 縺ｪ DeepSeek-LLM 繝√ぉ繝・け繝昴う繝ｳ繝医↓縺ｯ縺昴ｌ繧峨・繝・Φ繧ｽ繝ｫ縺・1 縺､繧ゅ↑縺・◆繧√‥ense 縺ｪ
  DeepSeek-LLM 繝ｬ繧､繧｢繧ｦ繝茨ｼ・rch=llama・峨□縺代′諢丞袖繧呈戟縺｡縺ｾ縺吶・
* **collapsed GGUF 縺ｯ螟画鋤縺ｧ縺阪∪縺吶′縲∝ｸｸ縺ｫ螳溯｡後〒縺阪ｋ繧上￠縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・* BERT 縺ｯ llama.cpp 縺ｫ
  causal-LM 繝倥ャ繝峨′縺ｪ縺擾ｼ亥沂繧∬ｾｼ縺ｿ縺ｮ縺ｿ・峨ゝ5 縺ｯ繧ｨ繝ｳ繧ｳ繝ｼ繝繝代せ縺励°縺ｪ縺・ｼ医ョ繧ｳ繝ｼ繝/perplexity 縺ｪ縺暦ｼ・
  縺溘ａ縲√％繧後ｉ 2 繝輔ぃ繝溘Μ縺ｮ繧ｨ繧ｯ繧ｹ繝昴・繝医・縲後ン繝ｫ繝峨→繝ｭ繝ｼ繝峨∪縺ｧ縲阪〒豁｢縺ｾ繧翫√◎縺ｮ縺薙→縺ｯ
  繧ｱ繧､繝代ン繝ｪ繝・ぅ繝槭ヨ繝ｪ繧ｯ繧ｹ縺ｫ險倩ｼ峨＆繧後※縺・∪縺吶ゅヨ繝ｼ繧ｯ繝翫う繧ｶ縺悟粋謌・BPE 縺ｮ繝√ぉ繝・け繝昴う繝ｳ繝・
  ・井ｸ驛ｨ縺ｮ `hf-internal-testing` 繝輔ぅ繧ｯ繧ｹ繝√Ε・峨・繧ｨ繧ｯ繧ｹ繝昴・繝亥燕縺ｫ螟画鋤蝎ｨ縺梧拠蜷ｦ縺励√お繝ｩ繝ｼ縺ｫ
  繝医・繧ｯ繝翫う繧ｶ蜷阪′遉ｺ縺輔ｌ縺ｾ縺吶Ａpack` 縺ｮ繝代ャ繧ｯ貂医∩ `U8` 謌先棡迚ｩ繧・GGUF 縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・
  `export-gguf` 繧剃ｽｿ縺｣縺ｦ縺上□縺輔＞縲・
* **`norm` 繧ｰ繝ｫ繝ｼ繝怜喧縺ｯ險倬鹸縺ｪ縺励↓縺ｯ collapse 縺ｧ縺阪∪縺帙ｓ縲・* 鄂ｮ謠帙・蜈・・ gate/up 繝弱Ν繝縺ｫ萓晏ｭ倥＠縲・
  蛻・牡縺後◎繧後ｒ遐ｴ螢翫＠縺ｾ縺吶Ａconvert` 縺ｯ迴ｾ蝨ｨ縺昴ｌ繧・`config.dense2moe.grouping_perm` 縺ｫ險倬鹸縺励∪縺吶・
  蜿､縺・ヰ繝ｼ繧ｸ繝ｧ繝ｳ縺梧嶌縺・◆繝・ぅ繝ｬ繧ｯ繝医Μ縺ｧ縺ｯ `--source <dense checkpoint>` 繧呈ｸ｡縺励※豁｣遒ｺ縺ｫ蜀崎ｨ育ｮ励＆縺帙ｋ縺九・
  蜀榊､画鋤縺励※縺上□縺輔＞縲・
* **router 縺ｮ豁｣隕丞喧縺ｯ繝ｩ繝ｳ繧ｿ繧､繝縺ｫ萓晏ｭ倥＠縺ｾ縺吶・* `convert` 縺ｮ荳榊､画擅莉ｶ縺ｯ縲∝・ 1 router 縺ｧ縺ｮ
  縲憩xpert 縺ｮ蜥・== dense FFN縲阪〒縺吶・F Mixtral縲」LLM縲〕lama.cpp 縺ｯ router 驥阪∩繧貞・豁｣隕丞喧縺吶ｋ縺溘ａ縲・
  縺昴・蜥後・蟷ｳ蝮・↓縺ｪ繧翫∪縺吶Ａexport-gguf --expert-scale auto` 縺ｯ `w2` 繧・`E` 蛟阪＠縺ｦ陬懷─縺励∪縺吶・
  k < E 縺ｮ繝｢繝・Ν繧偵％縺ｮ譁ｹ豕輔〒蜴ｳ蟇・↓縺吶ｋ縺薙→縺ｯ縺ｧ縺阪∪縺帙ｓ縲よ悽蠖薙↓蛻･縺ｮ繝阪ャ繝医Ρ繝ｼ繧ｯ縺ｪ縺ｮ縺ｧ縲・
  蜃ｺ闕ｷ蜑阪↓ perplexity 繧堤｢ｺ隱阪＠縺ｦ縺上□縺輔＞縲・

## 繝ｩ繧､繧ｻ繝ｳ繧ｹ

MIT - [LICENSE](LICENSE) 繧貞盾辣ｧ縺励※縺上□縺輔＞縲・opyright (c) 2026 SenkanDaisuki.

繧ｵ繝ｼ繝峨ヱ繝ｼ繝・ぅ: GGUF 繧ｨ繧ｯ繧ｹ繝昴・繝育ｵ瑚ｷｯ縺ｯ llama.cpp 閾ｪ霄ｫ縺ｮ `convert_hf_to_gguf.py`
・・IT・峨ｒ繝吶Φ繝繝ｪ繝ｳ繧ｰ縺帙★縺ｫ鬧・虚縺吶ｋ縺溘ａ縲∽ｸ頑ｵ√さ繝ｼ繝峨・縺薙・繝・Μ繝ｼ縺ｫ繧ｳ繝斐・縺輔ｌ縺ｦ縺・∪縺帙ｓ縲・
`tcq.py` / `quant.py` 縺ｮ trellis・・CQ・蛾㍼蟄仙喧蝎ｨ縺ｨ繧｢繝輔ぅ繝ｳ驥丞ｭ仙喧蝎ｨ縺ｯ縺薙％縺ｧ螳溯｣・＆繧後※縺・∪縺吶・
縺昴・險ｭ險医・ QTIP・・seng et al., 2024・峨→ Gyro/QTIP 邉ｻ繝輔か繝ｼ繝槭ャ繝医↓蠕薙▲縺ｦ縺・∪縺吶・
繝輔か繝ｼ繝槭ャ繝亥錐縺ｯ隱ｬ譏守噪縺ｫ菴ｿ繧上ｌ縺ｦ縺翫ｊ縲∽ｺ呈鋤諤ｧ縺ｮ荳ｻ蠑ｵ縺ｧ縺ｯ縺ゅｊ縺ｾ縺帙ｓ縲・

## 実行時の注意（llama.cpp）

- **生成が空になる場合**: チャットテンプレートがあると自動で会話モードに入り、空の応答を返すことがある。-no-cnv を付けると素の続き生成になる。
- **厳密一致には k=E と --expert-scale auto が要る**: llama.cpp はルーターを合計1に正規化するため、そのままでは「和」が「平均」になる。convert --exact で holds=true にし、export 時に w2 を E 倍する。
- **K-quant（Q2_K 等）はエキスパート幅が256の倍数であること**: intermediate_size / E が 256 で割り切れないと q4_0 までしか使えない。

実測（Mistral-Small-24B, 40層, E=8）: dense PPL 12.4461 → MoE(q8) 12.4530（+0.06%）→ Q2_K 12.6831（+1.9%）、8.73GB・-ngl 32 で 5.5 tok/s。

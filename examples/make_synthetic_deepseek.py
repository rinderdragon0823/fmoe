"""Build the synthetic DeepSeek-LLM-shaped (MQA) checkpoint used for acceptance."""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))

from test_export_modes import build_checkpoint  # noqa: E402

DST = os.path.join(os.environ["TEMP"], "d2m-checkpoints", "synthetic-deepseek-mqa")
if os.path.isdir(DST):
    shutil.rmtree(DST)
build_checkpoint("llama", DST, kv_heads=1)
cfg = json.load(open(os.path.join(DST, "config.json"), encoding="utf-8"))
cfg.update({"model_type": "deepseek", "architectures": ["DeepseekForCausalLM"]})
json.dump(cfg, open(os.path.join(DST, "config.json"), "w", encoding="utf-8"), indent=2)
print("wrote", DST, {k: cfg[k] for k in ("model_type", "num_key_value_heads", "head_dim")})

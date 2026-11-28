"""Parameter-budget tests, including the 27B / 3B-active feasibility case.

Run:  python -m unittest discover -s tools/dense2moe/tests -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dense2moe import estimate                      # noqa: E402
from dense2moe.config import ModelConfig            # noqa: E402

CONFIG_27B = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 5120,
    "intermediate_size": 13824,
    "num_hidden_layers": 64,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 256000,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
}


class TestBudget27B(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig.from_dict(CONFIG_27B)
        self.budget = estimate.build_budget(self.cfg, "swiglu")

    def test_attention_gqa_math(self):
        # q: 5120x5120, k/v: 5120x1024, o: 5120x5120 -> 62,914,560 per layer
        self.assertEqual(self.budget.per_layer_attn, 62_914_560)
        self.assertEqual(self.budget.attn, 4_026_531_840)
        self.assertEqual(self.budget.per_layer_mlp, 3 * 5120 * 13824)
        self.assertEqual(self.budget.mlp, 13_589_544_960)
        self.assertEqual(self.budget.embed, 2 * 256000 * 5120)
        self.assertEqual(self.budget.norms, (2 * 64 + 1) * 5120)
        self.assertEqual(self.budget.total, 20_238_177_280)
        self.assertEqual(self.budget.dense, 6_648_632_320)

    def test_target_active_3b_unreachable(self):
        an = estimate.analyze_active(self.budget, 3_000_000_000, max_experts=64)
        self.assertFalse(an.reachable)
        self.assertLess(3_000_000_000, an.dense_floor)
        self.assertGreater(an.attention_only, 3_000_000_000)  # attention alone busts it
        self.assertIn("attention", an.reason)
        self.assertIn("unreachable", an.reason)
        # floor is k=1 at the largest usable E (64); 13824 % 64 == 0
        self.assertEqual(an.floor_experts, 64)
        self.assertEqual(an.floor_active, 6_881_940_480)
        self.assertEqual(an.floor_top_k, 1)
        self.assertIsNone(an.best)
        self.assertEqual(an.candidates, [])

    def test_target_active_10b_is_reachable(self):
        an = estimate.analyze_active(self.budget, 10_000_000_000, max_experts=64)
        self.assertTrue(an.reachable)
        # E=2,k=1 -> 13.41B (too big); E=4,k=1 -> 10.05B (just over); E=6,k=1 -> 8.92B
        self.assertEqual(an.best["experts"], 6)
        self.assertEqual(an.best["top_k"], 1)
        self.assertLessEqual(an.best["active"], 10_000_000_000)
        self.assertGreater(an.best["active"], self.budget.dense)

    def test_target_total_is_invariant(self):
        an = estimate.analyze_total(self.budget, 27_000_000_000, max_experts=64)
        self.assertFalse(an.reachable)
        self.assertIn("invariant", an.reason)
        an2 = estimate.analyze_total(self.budget, int(1.01 * self.budget.total))
        self.assertTrue(an2.reachable)

    def test_active_formula(self):
        E, k = 8, 2
        expected = (self.budget.dense + round(self.budget.mlp * k / E)
                    + E * self.cfg.hidden_size * self.cfg.num_hidden_layers)
        self.assertEqual(self.budget.active(E, k), expected)
        self.assertAlmostEqual(self.budget.active_fraction(E, k),
                               expected / self.budget.moe_total(E),
                               places=5)


class TestMisc(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(estimate.parse_size("3B"), 3_000_000_000)
        self.assertEqual(estimate.parse_size("1.5e9"), 1_500_000_000)
        self.assertEqual(estimate.parse_size("512M"), 512_000_000)
        self.assertEqual(estimate.parse_size("27_000_000_000"), 27_000_000_000)
        self.assertEqual(estimate.parse_size(1234), 1234)

    def test_feasible_experts_only_divisors(self):
        es = estimate.feasible_experts(13824, 64)
        self.assertIn(64, es)
        self.assertTrue(all(13824 % e == 0 for e in es))
        self.assertNotIn(5, es)

    def test_tolerant_config(self):
        cfg = ModelConfig.from_dict({"hidden_size": 128, "num_hidden_layers": 2})
        self.assertEqual(cfg.head_dim, 128)  # 1 head assumed
        self.assertTrue(cfg.warnings)
        b = estimate.build_budget(cfg)
        self.assertGreater(b.attn, 0)

    def test_missing_vocab_raises_in_embed(self):
        cfg = ModelConfig.from_dict({"hidden_size": 64, "num_hidden_layers": 1})
        with self.assertRaises(ValueError):
            estimate.embed_params(cfg)


class TestCLI(unittest.TestCase):
    """The CLI path (python -m dense2moe) must produce the same verdicts."""

    def run_cli(self, *args, cwd=None):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run(
            [sys.executable, "-m", "dense2moe", *args],
            capture_output=True, text=True, timeout=180, env=env, cwd=cwd or str(_ROOT),
        )

    def test_estimate_cli_27b(self):
        tmp = tempfile.mkdtemp(prefix="d2m_cli_")
        try:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(CONFIG_27B, f)
            p = self.run_cli("estimate", "--config", cfg_path, "--target-active", "3B")
            self.assertEqual(p.returncode, 0, p.stderr)
            out = p.stdout
            self.assertIn("20.24 B", out)          # total params
            self.assertIn("4,026,531,840", out)    # attention
            self.assertIn("reachable: NO", out)
            self.assertIn("6,881,940,480", out)    # k=1 floor at E=64
            self.assertIn("attention parameters alone", out)
            p2 = self.run_cli("estimate", "--config", cfg_path, "--target-active", "10B")
            self.assertIn("reachable: YES", p2.stdout)
            self.assertIn("--experts 6 --top-k 1", p2.stdout)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_plan_cli(self):
        tmp = tempfile.mkdtemp(prefix="d2m_plan_")
        try:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(CONFIG_27B, f)
            p = self.run_cli("plan", "--config", cfg_path, "-E", "8", "-k", "2")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("8 experts x 1728 units", p.stdout)
            bad = self.run_cli("plan", "--config", cfg_path, "-E", "5", "-k", "1")
            self.assertEqual(bad.returncode, 2)
            self.assertIn("not divisible", bad.stderr)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

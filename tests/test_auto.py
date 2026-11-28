"""End-to-end tests for the whole-model `auto` pipeline.

The fixture is built the same way as `tests/test_stage2.py`: a tiny Llama-shaped
dense checkpoint with expert-aligned hidden blocks, converted with
`--router-mode none, k=E` so the partition is exact.  Two layers are used so the
cross-layer allocation is actually exercised, and one layer's hidden states are
stored as `.npz` and the other as `.npy` to cover both readers.

Run:  python -m unittest discover -s tools/dense2moe/tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

os.environ.setdefault("DENSE2MOE_QUIET", "1")

from dense2moe import auto, pack, surgery, st_io  # noqa: E402
from dense2moe.__main__ import main as cli_main  # noqa: E402

H, I, C, E, V = 32, 64, 16, 4, 32
BLK = H // E
PROBS = (0.55, 0.25, 0.15, 0.05)
N_LAYERS = 2
MIN_BYTES = N_LAYERS * E * 768          # every expert at 2 bits (768 B each)


def build_structured(dst, n_layers=N_LAYERS, seed=7):
    """Tiny multi-layer Llama checkpoint with expert-aligned blocks."""
    rng = np.random.default_rng(seed)
    t = {}

    def add(name, shape, scale):
        t[name] = rng.normal(0.0, scale, size=shape).astype(np.float32)

    add("model.embed_tokens.weight", (V, H), 1 / np.sqrt(H))
    for layer in range(n_layers):
        p = f"model.layers.{layer}"
        add(f"{p}.self_attn.q_proj.weight", (H, H), 1 / np.sqrt(H))
        add(f"{p}.self_attn.k_proj.weight", (H, H), 1 / np.sqrt(H))
        add(f"{p}.self_attn.v_proj.weight", (H, H), 1 / np.sqrt(H))
        add(f"{p}.self_attn.o_proj.weight", (H, H), 1 / np.sqrt(H))
        t[f"{p}.input_layernorm.weight"] = np.ones(H, np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(H, np.float32)

        g = np.zeros((I, H), np.float32)
        u = np.zeros((I, H), np.float32)
        d = np.zeros((H, I), np.float32)
        for e in range(E):
            rows = slice(e * C, (e + 1) * C)
            cols = slice(e * BLK, (e + 1) * BLK)
            g[rows, cols] = 0.6 + 0.1 * rng.normal(size=(C, BLK))
            u[rows, cols] = rng.normal(0.0, 1 / np.sqrt(BLK), size=(C, BLK))
            d[cols, rows] = rng.normal(0.0, 1 / np.sqrt(C), size=(BLK, C))
        t[f"{p}.mlp.gate_proj.weight"] = g
        t[f"{p}.mlp.up_proj.weight"] = u
        t[f"{p}.mlp.down_proj.weight"] = d
    t["model.norm.weight"] = np.ones(H, np.float32)
    add("model.lm_head.weight", (V, H), 1 / np.sqrt(H))

    os.makedirs(dst, exist_ok=True)
    st_io.write_file(os.path.join(dst, "model.safetensors"), t, metadata={"format": "pt"})
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": H, "intermediate_size": I, "num_hidden_layers": n_layers,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "vocab_size": V, "tie_word_embeddings": False, "hidden_act": "silu",
    }
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def structured_tokens(n=120, seed=3):
    """Skewed block activations: expert e owns hidden block e."""
    rng = np.random.default_rng(seed)
    s = rng.choice(E, size=n, p=PROBS)
    h = 0.15 * rng.normal(size=(n, H))
    for i, e in enumerate(s):
        h[i, e * BLK:(e + 1) * BLK] += 1.0
    return h


class AutoBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="fmoe_auto_")
        cls.src = os.path.join(cls.tmp, "src")
        cls.moe = os.path.join(cls.tmp, "moe")
        build_structured(cls.src)
        surgery.convert(cls.src, cls.moe, experts=E, top_k=E, router_mode="none")
        cls.h = structured_tokens()

        cls.hidden = os.path.join(cls.tmp, "hidden")
        os.makedirs(cls.hidden, exist_ok=True)
        np.save(os.path.join(cls.hidden, "layer0.npy"), cls.h)
        np.savez(os.path.join(cls.hidden, "layer1.npz"), h=cls.h)
        cls.empty = os.path.join(cls.tmp, "empty")
        os.makedirs(cls.empty, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli_main(argv)
        return rc, out.getvalue(), err.getvalue()

    def run_auto(self, budget=12000, **kw):
        kw.setdefault("hidden_dir", self.hidden)
        return auto.auto_pipeline(self.moe, budget_bytes=budget, log=lambda *a: None,
                                  warn=kw.pop("warn", lambda m: None), **kw)


class TestDiscoveryAndBytes(AutoBase):
    def test_discovers_every_layer(self):
        self.assertEqual(auto.discover_layers(self.moe), list(range(N_LAYERS)))

    def test_parse_bytes_accepts_gb_and_estimate_forms(self):
        self.assertEqual(auto.parse_bytes("12GB"), 12 * 10 ** 9)
        self.assertEqual(auto.parse_bytes("12GiB"), 12 * 2 ** 30)
        self.assertEqual(auto.parse_bytes("12G"), 12 * 10 ** 9)
        self.assertEqual(auto.parse_bytes("32K"), 32_000)
        self.assertEqual(auto.parse_bytes("512M"), 512_000_000)
        self.assertEqual(auto.parse_bytes(1234), 1234)
        self.assertEqual(auto.parse_bytes("1.5e6"), 1_500_000)


class TestGlobalBudget(AutoBase):
    def test_budget_respected_and_utilisation_positive(self):
        res = self.run_auto(budget=12000)
        self.assertEqual(res["n_layers"], N_LAYERS)
        self.assertLessEqual(res["total_bytes"], 12000)
        self.assertGreater(res["budget_utilisation_pct"], 0.0)
        self.assertGreaterEqual(res["total_bytes"], MIN_BYTES)
        self.assertEqual(
            res["total_bytes"], sum(lr["file_bytes"] for lr in res["layers"]))
        for lr in res["layers"]:
            self.assertEqual(lr["file_bytes"], sum(r["bytes"] for r in lr["rows"]))
            self.assertEqual(sum(lr["bits_histogram"].values()), E)
            # active bytes are a weighted sum, never the file size, when k < E
            self.assertLessEqual(lr["active_bytes_per_token"], lr["file_bytes"] + 1e-9)
        self.assertAlmostEqual(
            res["active_bytes_per_token"],
            sum(lr["active_bytes_per_token"] for lr in res["layers"]), places=6)

        # the CLI prints a utilisation figure, not just the byte totals
        rc, out, _ = self.run_cli([
            "auto", "--dir", self.moe, "--hidden-dir", self.hidden,
            "--budget-bytes", "12000", "--plan-out", self.p("cli_plan.json")])
        self.assertEqual(rc, 0)
        self.assertIn("utilisation", out)
        self.assertIn("active bytes/token", out)

    def test_smaller_budget_never_wins(self):
        small = self.run_auto(budget=8000)
        mid = self.run_auto(budget=12000)
        big = self.run_auto(budget=16000)
        self.assertLessEqual(small["total_bytes"], 8000)
        self.assertLessEqual(mid["total_bytes"], 12000)
        self.assertLessEqual(big["total_bytes"], 16000)
        self.assertGreaterEqual(small["total_bytes"], MIN_BYTES)
        self.assertGreaterEqual(small["weighted_distortion"],
                                mid["weighted_distortion"] - 1e-12)
        self.assertGreaterEqual(mid["weighted_distortion"],
                                big["weighted_distortion"] - 1e-12)
        self.assertGreater(small["weighted_distortion"], big["weighted_distortion"])

    def test_minimum_budget_is_all_lowest_bits(self):
        res = self.run_auto(budget=MIN_BYTES)
        self.assertEqual(res["total_bytes"], MIN_BYTES)
        for lr in res["layers"]:
            self.assertEqual(set(lr["bits_histogram"]), {"2", "3", "4", "6", "8"})
            self.assertEqual(lr["bits_histogram"]["2"], E)

    def test_deterministic(self):
        a = self.run_auto(budget=12000)
        b = self.run_auto(budget=12000)
        self.assertEqual(
            [(lr["layer"], [(r["expert"], r["bits"]) for r in lr["rows"]])
             for lr in a["layers"]],
            [(lr["layer"], [(r["expert"], r["bits"]) for r in lr["rows"]])
             for lr in b["layers"]])


class TestAutoK(AutoBase):
    def test_knee_never_exceeds_E_and_cuts_active_bytes(self):
        ak = self.run_auto(budget=12000, auto_k=True)
        full = self.run_auto(budget=12000, top_k=E)
        for lr in ak["layers"]:
            self.assertGreaterEqual(lr["k"], 1)
            self.assertLessEqual(lr["k"], lr["E"])
        self.assertLess(ak["active_bytes_per_token"],
                        full["active_bytes_per_token"])
        for lr in ak["layers"]:
            self.assertLessEqual(lr["active_bytes_per_token"],
                                 lr["file_bytes"] + 1e-9)
        # the fixed-k run is exactly k=E here
        self.assertTrue(all(lr["k"] == E for lr in full["layers"]))

    def test_auto_k_ignores_top_k(self):
        a = self.run_auto(budget=12000, auto_k=True, top_k=1)
        b = self.run_auto(budget=12000, auto_k=True, top_k=E)
        self.assertEqual([lr["k"] for lr in a["layers"]],
                         [lr["k"] for lr in b["layers"]])

    def test_curve_is_recorded(self):
        res = self.run_auto(budget=12000, auto_k=True)
        for lr in res["layers"]:
            ks = sorted(p["k"] for p in lr["curve"])
            self.assertEqual(ks, list(range(1, E + 1)))
            self.assertTrue(any(p["feasible"] for p in lr["curve"]))


class TestPlanAndPack(AutoBase):
    def test_plan_loads_and_reproduces_bits(self):
        plan_path = self.p("plan.json")
        res = self.run_auto(budget=12000, plan_out=plan_path)
        self.assertTrue(os.path.isfile(plan_path))

        # load_plan understands the file as-is
        table = pack.load_plan(plan_path)
        self.assertEqual(sorted(table), list(range(N_LAYERS)))
        want = {(lr["layer"], r["expert"]): r["bits"]
                for lr in res["layers"] for r in lr["rows"]}
        self.assertEqual({(l, e): b for l, d in table.items() for e, b in d.items()},
                         want)

        # pack --plan (CLI) must materialise exactly those bits
        qdir = self.p("q_plan")
        rc, out, _ = self.run_cli(["pack", "--dir", self.moe, "--out", qdir,
                                   "--plan", plan_path])
        self.assertEqual(rc, 0)
        man = pack.load_manifest(qdir)
        self.assertEqual(man["bits"], "mixed")
        got = {}
        for name, info in man["tensors"].items():
            parts = name.split(".")
            got[(int(parts[2]), int(parts[5]))] = int(info["bits"])
        self.assertEqual(got, want)
        self.assertEqual(len(man["tensors"]), N_LAYERS * E * 3)

    def test_pack_out_reports_pass(self):
        qdir = self.p("q_auto")
        rc, out, _ = self.run_cli([
            "auto", "--dir", self.moe, "--hidden-dir", self.hidden,
            "--budget-bytes", "12000", "--plan-out", self.p("plan_pack.json"),
            "--pack-out", qdir])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", out)
        self.assertIn("worst tensor", out)
        rep = pack.dequant_check(qdir, self.moe)
        self.assertTrue(rep["ok"])
        self.assertLessEqual(rep["max_abs"], rep["bound"] + 1e-9)

    def test_uniform_control_passes_and_plan_is_mixed(self):
        res = self.run_auto(budget=12000)
        qdir = self.p("q_bad")
        pack.pack_dir(self.moe, qdir, bits=4, force=True)
        rep = pack.dequant_check(qdir, self.moe)
        self.assertTrue(rep["ok"])                     # control: uniform 4-bit is fine
        # and the plan really is mixed, i.e. not accidentally all 4-bit
        self.assertTrue(any(r["bits"] != 4 for lr in res["layers"]
                            for r in lr["rows"]))


class TestHiddenStates(AutoBase):
    def test_missing_hidden_errors_without_flag(self):
        rc, out, err = self.run_cli([
            "auto", "--dir", self.moe, "--hidden-dir", self.empty,
            "--budget-bytes", "12000", "--plan-out", self.p("never.json")])
        self.assertEqual(rc, 2)
        self.assertIn("no cached hidden states", err)
        self.assertIn("--allow-synthetic", err)
        self.assertFalse(os.path.isfile(self.p("never.json")))

    def test_missing_hidden_dir_argument_errors(self):
        with self.assertRaises(ValueError):
            auto.auto_pipeline(self.moe, hidden_dir=None, budget_bytes=12000,
                               log=lambda *a: None, warn=lambda m: None)

    def test_synthetic_fallback_warns(self):
        rc, out, err = self.run_cli([
            "auto", "--dir", self.moe, "--hidden-dir", self.empty,
            "--budget-bytes", "12000", "--allow-synthetic",
            "--plan-out", self.p("synth.json")])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(self.p("synth.json")))
        self.assertIn("synthetic", err)
        self.assertIn("NOT corpus statistics", err)
        self.assertIn("WARNING", out)                    # table also flags it

    def test_synthetic_is_deterministic_per_layer(self):
        a = self.run_auto(budget=12000, hidden_dir=self.empty, allow_synthetic=True)
        b = self.run_auto(budget=12000, hidden_dir=self.empty, allow_synthetic=True)
        self.assertEqual(
            [r["bits"] for lr in a["layers"] for r in lr["rows"]],
            [r["bits"] for lr in b["layers"] for r in lr["rows"]])
        self.assertEqual(a["synthetic_layers"], list(range(N_LAYERS)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

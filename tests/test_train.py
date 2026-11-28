"""Tests for `dense2moe.train` (torch-based router / expert training).

Skipped with a clear reason when torch is not installed - the rest of the
package stays numpy-only and must keep importing without torch.

Run:  python -m unittest discover -s tools/dense2moe/tests -v
"""

from __future__ import annotations

import json
import math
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

from dense2moe import oracle, st_io, surgery  # noqa: E402
from dense2moe import tokenizer_lite, train  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - environment dependent
    torch = None

HAS_TORCH = torch is not None
TORCH_WHY = (
    "torch is not installed (train.py needs it). Install the CPU wheel with: "
    "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu"
)

H, I, C, E, V = 32, 64, 16, 4, 32
BLK = H // E
PROBS = (0.55, 0.25, 0.15, 0.05)


def build_structured(dst, *, down_bias=False):
    """One tiny Llama-shaped layer with expert-aligned blocks (same idea as
    test_stage2, so the router has real signal to learn)."""
    rng = np.random.default_rng(7)
    t = {}

    def add(name, shape, scale):
        t[name] = rng.normal(0.0, scale, size=shape).astype(np.float32)

    add("model.embed_tokens.weight", (V, H), 1 / np.sqrt(H))
    p = "model.layers.0"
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
    if down_bias:
        # dense2moe keeps a down bias once, outside the expert sum
        t[f"{p}.mlp.down_proj.bias"] = rng.normal(0.0, 0.01, H).astype(np.float32)
    t["model.norm.weight"] = np.ones(H, np.float32)
    add("model.lm_head.weight", (V, H), 1 / np.sqrt(H))

    os.makedirs(dst, exist_ok=True)
    st_io.write_file(os.path.join(dst, "model.safetensors"), t, metadata={"format": "pt"})
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": H, "intermediate_size": I, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "vocab_size": V, "tie_word_embeddings": False, "hidden_act": "silu",
    }
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def structured_tokens(n=120, seed=3):
    rng = np.random.default_rng(seed)
    s = rng.choice(E, size=n, p=PROBS)
    h = 0.15 * rng.normal(size=(n, H))
    for i, e in enumerate(s):
        h[i, e * BLK:(e + 1) * BLK] += 1.0
    return h.astype(np.float32), s


def _cfg(**kw):
    base = dict(mode="router", k=2, steps=20, batch_size=16, lr=2e-2,
                router_init="random", eval_every=10, device="cpu", seed=0,
                val_frac=0.1, ce_weight=1.0, l2_weight=1.0, lb_weight=0.01,
                z_weight=1e-3, max_tokens=100_000)
    base.update(kw)
    return train.TrainConfig(**base)


@unittest.skipUnless(HAS_TORCH, TORCH_WHY)
class TrainBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="fmoe_train_")
        cls.src = os.path.join(cls.tmp, "src")
        cls.moe = os.path.join(cls.tmp, "moe")
        build_structured(cls.src)
        surgery.convert(cls.src, cls.moe, experts=E, top_k=E, router_mode="none")
        cls.h, cls.blocks = structured_tokens()
        cls.bundle = oracle.load_layer(cls.moe, 0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)


class TestIdentityInvariant(TrainBase):
    """The trained model must start from the exact-reconstruction state."""

    def test_identity_at_step_zero_kE(self):
        cfg = _cfg(steps=0, k=E, router_init="checkpoint", identity_check=True)
        res = train.train_layer(self.bundle, self.h, cfg, layer=0, out=None,
                                log=lambda *a, **k: None)
        self.assertIsNotNone(res.identity_max_abs)
        self.assertLess(res.identity_max_abs, 1e-5)
        self.assertEqual(res.steps, 0)

    def test_nonuniform_router_at_kE_is_refused(self):
        cfg = _cfg(steps=1, k=E, router_init="random")
        with self.assertRaises(train.TrainingError):
            train.train_layer(self.bundle, self.h, cfg, layer=0, out=None,
                              log=lambda *a, **k: None)

    def test_identity_holds_after_one_step(self):
        # the invariant is checked before step 1; the z-loss only moves logits
        # uniformly, so k=E stays exact after a step as well
        cfg = _cfg(steps=1, k=E, router_init="checkpoint", lr=1e-3)
        res = train.train_layer(self.bundle, self.h, cfg, layer=0, out=None,
                                log=lambda *a, **k: None)
        self.assertLess(res.identity_max_abs, 1e-5)
        self.assertEqual(len(res.history), 1)


class TestRouterTraining(TrainBase):
    def test_20_steps_loss_decreases_weights_change_and_reload(self):
        cfg = _cfg(steps=20, k=2)
        initial = train.build_layer(self.bundle, cfg)
        out = self.p("router20.pt")
        res = train.train_layer(self.bundle, self.h, cfg, layer=0, out=out,
                                log=lambda *a, **k: None)

        losses = [e["loss"] for e in res.history if "loss" in e]
        self.assertEqual(len(losses), 20)
        self.assertTrue(all(math.isfinite(v) for v in losses))
        head = float(np.mean(losses[:5]))
        tail = float(np.mean(losses[-5:]))
        self.assertLess(tail, head, f"router loss did not decrease: {head} -> {tail}")

        ckpt = train.load_checkpoint(out)
        model = train.load_model_from_checkpoint(ckpt, 0)
        self.assertFalse(
            torch.equal(model.router.weight.detach(),
                        initial.router.weight.detach()),
            "router weights did not change",
        )
        # reload is exact: a second load produces the same weights and output
        model2 = train.load_model_from_checkpoint(train.load_checkpoint(out), 0)
        self.assertTrue(torch.equal(model.router.weight.detach(),
                                    model2.router.weight.detach()))
        with torch.no_grad():
            y1 = model(torch.from_numpy(self.h[:8]))
            y2 = model2(torch.from_numpy(self.h[:8]))
        self.assertLess(float((y1 - y2).abs().max()), 1e-7)
        self.assertTrue(np.all(np.isfinite(y1.numpy())))

    def test_frozen_experts_do_not_move(self):
        cfg = _cfg(steps=5, k=2)
        out = self.p("router_frozen.pt")
        before = {i: np.array(self.bundle.experts[i]["up_proj.weight"], copy=True)
                  for i in range(E)}
        res = train.train_layer(self.bundle, self.h, cfg, layer=0, out=out,
                                log=lambda *a, **k: None)
        model = train.load_model_from_checkpoint(train.load_checkpoint(out), 0)
        for i in range(E):
            got = model.experts[i].up.detach().numpy()
            np.testing.assert_array_equal(got, before[i])
        self.assertGreater(len(res.history), 0)

    def test_resume_continues_to_requested_step(self):
        cfg = _cfg(steps=3, k=2, eval_every=0)
        out = self.p("resume.pt")
        train.train_layer(self.bundle, self.h, cfg, layer=0, out=out,
                          log=lambda *a, **k: None)
        cfg2 = _cfg(steps=6, k=2, eval_every=0)
        res = train.train_layer(self.bundle, self.h, cfg2, layer=0, out=out,
                                resume=out, log=lambda *a, **k: None)
        self.assertEqual(res.steps, 6)
        self.assertEqual([e["step"] for e in res.history], [1, 2, 3, 4, 5, 6])


class TestExpertMode(TrainBase):
    def test_five_steps_one_layer_and_checkpoint_reload(self):
        cfg = _cfg(mode="experts", steps=5, batch_size=4, lr=1e-3, eval_every=5)
        out = self.p("experts.pt")
        before = np.array(self.bundle.experts[0]["down_proj.weight"], copy=True)
        res = train.train_layer(self.bundle, self.h, cfg, layer=0, out=out,
                                log=lambda *a, **k: None)
        losses = [e["loss"] for e in res.history]
        self.assertEqual(len(losses), 5)
        self.assertTrue(all(math.isfinite(v) for v in losses))
        self.assertTrue(os.path.isfile(out))

        ckpt = train.load_checkpoint(out)
        self.assertEqual(ckpt["format"], "fmoe-train-v1")
        model = train.load_model_from_checkpoint(ckpt, 0)
        after = model.experts[0].down.detach().numpy()
        self.assertFalse(np.array_equal(before, after),
                         "expert weights did not move in --mode experts")
        # forward runs and is finite
        with torch.no_grad():
            y = model(torch.from_numpy(self.h[:4]))
        self.assertTrue(np.all(np.isfinite(y.numpy())))

    def test_training_does_not_mutate_the_bundle(self):
        # nn.Parameter must own its storage: an optimizer step must never write
        # through to the numpy arrays oracle.load_layer() returned
        cfg = _cfg(mode="experts", steps=3, batch_size=4, lr=1e-2, eval_every=0)
        snapshot = {i: {name: np.array(v, copy=True)
                        for name, v in self.bundle.experts[i].items()}
                    for i in range(E)}
        train.train_layer(self.bundle, self.h, cfg, layer=0, out=None,
                          log=lambda *a, **k: None)
        for i in range(E):
            for name, before in snapshot[i].items():
                np.testing.assert_array_equal(self.bundle.experts[i][name], before)

    def test_router_scale_mode_runs(self):
        cfg = _cfg(mode="router+scale", steps=4, batch_size=8, lr=1e-3)
        res = train.train_layer(self.bundle, self.h, cfg, layer=0, out=None,
                                log=lambda *a, **k: None)
        warm = res.final.get("scale_warm_start")
        self.assertIsNotNone(warm)
        self.assertEqual(len(warm["scales"]), E)
        self.assertEqual(len(res.history), 4)
        # exact model: the least-squares scales must stay at 1.0
        np.testing.assert_allclose(warm["scales"], np.ones(E), atol=1e-6)


class TestLoadBalance(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, TORCH_WHY)
    def test_collapsed_router_is_penalised(self):
        n, k = 64, 1
        idx_balanced = torch.arange(n) % E            # round robin
        idx_balanced = idx_balanced.reshape(n, k)
        logits_balanced = torch.zeros((n, E))
        lb_bal, z_bal = train.aux_losses(logits_balanced, idx_balanced, k, E)
        self.assertAlmostEqual(float(lb_bal), 1.0, places=5)
        self.assertAlmostEqual(float(z_bal), math.log(E) ** 2, places=5)

        idx_collapsed = torch.zeros((n, k), dtype=torch.long)
        logits_collapsed = torch.zeros((n, E))
        logits_collapsed[:, 0] = 12.0
        lb_col, _ = train.aux_losses(logits_collapsed, idx_collapsed, k, E)
        self.assertGreater(float(lb_col), 2.5 * float(lb_bal))

        # the total training loss must reflect it too (l2 kept equal by fixing
        # both models' output to the same tensor is overkill; the aux term is
        # the component under test)
        self.assertGreater(float(lb_col), 0.9 * E)

    @unittest.skipUnless(HAS_TORCH, TORCH_WHY)
    def test_greedy_targets_are_a_distribution(self):
        rng = np.random.default_rng(0)
        Y = torch.from_numpy(rng.normal(size=(7, E, 4)).astype(np.float32))
        y = Y.sum(dim=1)
        q = train.greedy_targets(Y, y, k=2)
        self.assertEqual(tuple(q.shape), (7, E))
        np.testing.assert_allclose(q.sum(dim=1).numpy(), np.ones(7), rtol=1e-6)
        self.assertEqual(int((q > 0).sum(dim=1).max()), 2)
        q_all = train.greedy_targets(Y, y, k=E)
        np.testing.assert_allclose(q_all.numpy(), np.full((7, E), 1.0 / E), rtol=1e-6)


@unittest.skipUnless(HAS_TORCH, TORCH_WHY)
class TestTokenizer(TrainBase):
    def _write_bpe(self, path):
        vocab = {"\u2581": 0, "h": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6,
                 "d": 7, "he": 8, "hel": 9, "hell": 10, "hello": 11,
                 "\u2581hello": 12, "wo": 13, "wor": 14, "worl": 15,
                 "world": 16, "\u2581world": 17}
        merges = ["h e", "he l", "hel l", "hell o", "\u2581 hello",
                  "w o", "wo r", "wor l", "worl d", "\u2581 world"]
        raw = {
            "added_tokens": [],
            "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581",
                              "add_prefix_space": True},
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f)

    def test_bpe_metaspace_encode(self):
        path = self.p("tokenizer.json")
        self._write_bpe(path)
        tok = tokenizer_lite.load_tokenizer(path)
        self.assertEqual(tok.encode("hello world"), [12, 17])

    def test_unigram_encode(self):
        vocab = [["\u2581", 0.0], ["hello", -1.0], ["\u2581hello", -0.1],
                 ["world", -1.0], ["\u2581world", -0.1], ["he", -2.0],
                 ["llo", -2.0], ["\u2581w", -2.0], ["orld", -2.0]]
        raw = {"added_tokens": [],
               "model": {"type": "Unigram", "vocab": vocab, "byte_fallback": False},
               "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581"}}
        path = self.p("uni.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        tok = tokenizer_lite.load_tokenizer(path)
        self.assertEqual(tok.encode("hello world"), [2, 4])

    def test_unsupported_model_type_is_clear(self):
        path = self.p("wordpiece.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"model": {"type": "WordPiece", "vocab": {}}}, f)
        with self.assertRaises(tokenizer_lite.TokenizerError) as ctx:
            tokenizer_lite.load_tokenizer(path)
        self.assertIn("WordPiece", str(ctx.exception))


@unittest.skipUnless(HAS_TORCH, TORCH_WHY)
class TestCLI(TrainBase):
    def _hidden_dir(self):
        d = self.p("acts")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "layer0.npy"), self.h)
        return d

    def test_router_cli_writes_checkpoint_and_report(self):
        out = self.p("cli.pt")
        rep = self.p("cli.json")
        rc = train.main([
            "--dir", self.moe, "--mode", "router", "-k", "2", "--layers", "0",
            "--hidden-dir", self._hidden_dir(), "--steps", "4",
            "--batch-size", "16", "--router-init", "random", "--eval-every", "0",
            "--out", out, "--json", rep, "--quiet",
        ])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(out))
        with open(rep, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual(payload["format"], "fmoe-train-report-v1")
        self.assertEqual(len(payload["layers"]), 1)
        self.assertEqual(len(payload["layers"][0]["sample_curve"]), 4)

    def test_tokens_and_text_corpus_paths(self):
        # embedding proxy: token ids -> embedding rows
        ids = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        tok_path = self.p("tok.npy")
        np.save(tok_path, ids)
        cfg = _cfg(steps=2, batch_size=4, eval_every=0)
        h = train.tokens_to_hidden(self.moe, ids, H)
        self.assertEqual(h.shape, (8, H))

        class Args:
            hidden = None
            hidden_dir = None
            tokens = tok_path
            text_corpus = None
            tokenizer = None
            dir = self.moe
            max_tokens = 1000

        h2, src = train.resolve_hidden(Args, 0, H)
        np.testing.assert_allclose(h2, h, rtol=1e-6)
        self.assertIn("embedding proxy", src)

        # text corpus through a BPE tokenizer
        tokj = self.p("tokdir")
        os.makedirs(tokj, exist_ok=True)
        TestTokenizer._write_bpe(self, os.path.join(tokj, "tokenizer.json"))
        corpus = self.p("corpus.txt")
        with open(corpus, "w", encoding="utf-8") as f:
            f.write("hello world hello world hello world")
        class Args2(Args):
            tokens = None
            text_corpus = corpus
            tokenizer = os.path.join(tokj, "tokenizer.json")
        h3, src3 = train.resolve_hidden(Args2, 0, H)
        self.assertEqual(h3.shape[0], 6)
        self.assertIn("corpus.txt", src3)

        res = train.train_layer(self.bundle, h3, cfg, layer=0, out=None,
                                log=lambda *a, **k: None)
        self.assertEqual(len(res.history), 2)


class TestDownBias(TrainBase):
    """A shared down_proj.bias is added once, not per expert, and survives reload."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.src_b = os.path.join(cls.tmp, "src_b")
        cls.moe_b = os.path.join(cls.tmp, "moe_b")
        build_structured(cls.src_b, down_bias=True)
        surgery.convert(cls.src_b, cls.moe_b, experts=E, top_k=E, router_mode="none")
        cls.bundle_b = oracle.load_layer(cls.moe_b, 0)

    def test_identity_and_reload_with_down_bias(self):
        self.assertIn("down_proj.bias", self.bundle_b.dense)
        cfg = _cfg(steps=1, k=E, router_init="checkpoint", eval_every=0, lr=1e-6)
        out = self.p("bias.pt")
        res = train.train_layer(self.bundle_b, self.h, cfg, layer=0, out=out,
                                log=lambda *a, **k: None)
        self.assertLess(res.identity_max_abs, 1e-5)
        ckpt = train.load_checkpoint(out)
        model = train.load_model_from_checkpoint(ckpt, 0)
        self.assertIsNotNone(model.down_bias)
        np.testing.assert_allclose(
            model.down_bias.detach().numpy(),
            np.asarray(self.bundle_b.dense["down_proj.bias"], np.float32),
            rtol=0, atol=0,
        )
        with torch.no_grad():
            y = model(torch.from_numpy(self.h[:4]))
        self.assertTrue(np.all(np.isfinite(y.numpy())))


@unittest.skipUnless(HAS_TORCH, TORCH_WHY)
class TestExport(TrainBase):
    def test_export_patch_tensors_and_manifest(self):
        out = self.p("exp.pt")
        exp = self.p("patch")
        cfg = _cfg(steps=2, k=2, eval_every=0, expert_scales=True)
        train.train_layer(self.bundle, self.h, cfg, layer=0, out=out,
                          export_dir=exp, log=lambda *a, **k: None)
        files = sorted(os.listdir(exp))
        self.assertIn("fmoe_trained.layer0.safetensors", files)
        self.assertIn("fmoe_train.layer0.json", files)
        shard = st_io.Shard(os.path.join(exp, "fmoe_trained.layer0.safetensors"))
        names = shard.keys()
        self.assertIn("model.layers.0.mlp.gate.weight", names)
        self.assertIn("model.layers.0.mlp.experts.0.down_proj.weight", names)
        self.assertEqual(shard.shape("model.layers.0.mlp.gate.weight"), (E, H))
        with open(os.path.join(exp, "fmoe_train.layer0.json"), encoding="utf-8") as f:
            man = json.load(f)
        self.assertEqual(man["k"], 2)
        self.assertEqual(man["route_norm"], "sum-k")
        self.assertEqual(len(man["expert_scales"]), E)

        # scales are folded into down_proj: exported == trained down * s_e
        model = train.load_model_from_checkpoint(train.load_checkpoint(out), 0)
        s = model.scales.detach().numpy()
        for e in range(E):
            want = model.experts[e].down.detach().numpy() * float(s[e])
            got = shard.get(f"model.layers.0.mlp.experts.{e}.down_proj.weight")
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()

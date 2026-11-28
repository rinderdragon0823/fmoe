"""Stage-2 end-to-end tests: oracle -> fit -> squeeze -> allocate -> pack.

The synthetic model is built the same way as `examples/make_tiny_dense.py`
(same tensor names / config.json shape) but with expert-aligned blocks so the
oracle behaves like a real specialised MoE: expert e owns hidden block e, and
token frequencies are skewed. That makes the expected ordering strict instead of
statistical, without weakening what is being tested (the code paths are the real
ones, not mocks).

Run:  python -m unittest discover -s tools/dense2moe/tests -v
"""

from __future__ import annotations

import contextlib
import io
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

from dense2moe import allocate, oracle, pack, quant, refmlp, router_fit  # noqa: E402
from dense2moe import squeeze, st_io, surgery  # noqa: E402
from dense2moe.__main__ import main as cli_main  # noqa: E402

H, I, C, E, V = 32, 64, 16, 4, 32
BLK = H // E
PROBS = (0.55, 0.25, 0.15, 0.05)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _gelu(x):
    return np.array([0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in np.ravel(x)],
                    dtype=np.float64).reshape(np.shape(x))


def build_structured(dst):
    """A tiny 1-layer Llama-shaped checkpoint with expert-aligned blocks."""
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
    return h, s


class Stage2Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="fmoe_stage2_")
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


class TestRefMLP(Stage2Base):
    def test_swiglu_matches_manual_formula(self):
        rng = np.random.default_rng(1)
        w = {
            "gate_proj.weight": rng.normal(0, 0.2, (I, H)),
            "up_proj.weight": rng.normal(0, 0.2, (I, H)),
            "down_proj.weight": rng.normal(0, 0.2, (H, I)),
            "up_proj.bias": rng.normal(0, 0.01, I),
            "gate_proj.bias": rng.normal(0, 0.01, I),
            "down_proj.bias": rng.normal(0, 0.01, H),
        }
        h = rng.normal(0, 1, (5, H))
        got = refmlp.mlp_forward(w, h, act="silu")
        want = (_silu(h @ w["gate_proj.weight"].T + w["gate_proj.bias"])
                * (h @ w["up_proj.weight"].T + w["up_proj.bias"])) @ w["down_proj.weight"].T
        want = want + w["down_proj.bias"]
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)

    def test_updown_gelu_matches_manual_formula(self):
        rng = np.random.default_rng(2)
        w = {
            "up_proj.weight": rng.normal(0, 0.2, (I, H)),
            "down_proj.weight": rng.normal(0, 0.2, (H, I)),
            "up_proj.bias": rng.normal(0, 0.01, I),
        }
        h = rng.normal(0, 1, (4, H))
        got = refmlp.mlp_forward(w, h, act="gelu", gate=False)
        want = _gelu(h @ w["up_proj.weight"].T + w["up_proj.bias"]) @ w["down_proj.weight"].T
        # refmlp uses the A&S 7.1.26 erf approximation (|err| < 1.5e-7)
        np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-6)

    def test_partition_invariant_sum(self):
        rng = np.random.default_rng(3)
        dense = {
            "gate_proj.weight": rng.normal(0, 0.2, (I, H)),
            "up_proj.weight": rng.normal(0, 0.2, (I, H)),
            "down_proj.weight": rng.normal(0, 0.2, (H, I)),
        }
        experts = []
        for e in range(E):
            rows = slice(e * C, (e + 1) * C)
            experts.append({
                "gate_proj.weight": dense["gate_proj.weight"][rows],
                "up_proj.weight": dense["up_proj.weight"][rows],
                "down_proj.weight": dense["down_proj.weight"][:, rows],
            })
        h = rng.normal(0, 1, (3, H))
        got = refmlp.sum_experts(experts, h, act="silu")
        want = refmlp.mlp_forward(dense, h, act="silu")
        self.assertLess(refmlp.max_abs(got, want), 1e-10)


class TestOracle(Stage2Base):
    def test_kE_is_exact(self):
        res = oracle.oracle_assign(self.bundle, self.h, E)
        self.assertTrue(res.exact)
        self.assertLess(res.rel_error, 1e-9)
        self.assertAlmostEqual(res.reconstruction, 1.0, places=9)
        np.testing.assert_array_equal(res.selection_counts, [120, 120, 120, 120])

    def test_error_is_monotone_as_k_shrinks(self):
        prev = None
        for k in range(E, 0, -1):
            res = oracle.oracle_assign(self.bundle, self.h, k)
            self.assertEqual(int(res.selection_counts.sum()), self.h.shape[0] * k)
            self.assertEqual(res.best_subsets.shape, (self.h.shape[0], k))
            if prev is not None:
                self.assertGreaterEqual(res.rel_error, prev - 1e-12)
            prev = res.rel_error
        self.assertGreater(prev, 1e-3)

    def test_k1_picks_the_active_block(self):
        res = oracle.oracle_assign(self.bundle, self.h, 1)
        match = float(np.mean(res.best_subsets[:, 0] == self.blocks))
        self.assertGreater(match, 0.95)


class TestRouterFit(Stage2Base):
    def test_val_accuracy_beats_chance(self):
        ref = oracle.oracle_assign(self.bundle, self.h, 1)
        targets = router_fit.targets_from_subsets(ref.best_subsets, E)
        fit = router_fit.fit_router(self.h, targets, 1, ridge=1.0, seed=0)
        self.assertGreater(fit.metrics["val_topk"], 2.0 * fit.metrics["chance_topk"])
        self.assertGreater(fit.metrics["val_exact"], 1.5 * fit.metrics["chance_exact"])
        self.assertEqual(fit.model_router().shape, (E, H))

    def test_save_and_load(self):
        ref = oracle.oracle_assign(self.bundle, self.h, 1)
        targets = router_fit.targets_from_subsets(ref.best_subsets, E)
        fit = router_fit.fit_router(self.h, targets, 1, seed=2)
        path = self.p("r.npz")
        router_fit.save_fit(path, fit)
        back = router_fit.load_fit(path)
        np.testing.assert_allclose(back.scores(self.h), fit.scores(self.h), rtol=1e-12)


class TestSqueeze(Stage2Base):
    def test_curve_monotone_and_json(self):
        pts = squeeze.squeeze_curve(self.bundle, self.h, bits=4)
        self.assertEqual([p.k for p in pts], [4, 3, 2, 1])
        for a, b in zip(pts, pts[1:]):
            self.assertGreaterEqual(b.oracle_rel_error, a.oracle_rel_error - 1e-12)
        self.assertLess(pts[-1].active_bytes_oracle, pts[0].active_bytes_oracle)
        path = self.p("curve.json")
        squeeze.write_curve(path, self.bundle, pts, bits=4, group_size=32,
                            mode="group", file_bytes=123)
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual(payload["format"], "fmoe-squeeze-v1")
        self.assertEqual([p["k"] for p in payload["points"]], [4, 3, 2, 1])

    def test_auto_pick_respects_targets(self):
        pts = squeeze.squeeze_curve(self.bundle, self.h, bits=4)
        params_per_expert = self.bundle.expert_params(0)
        picked = squeeze.auto_pick(pts, None, 2 * params_per_expert)
        self.assertEqual(picked.k, 2)
        p2 = next(p for p in pts if p.k == 2)
        picked_b = squeeze.auto_pick(pts, p2.active_bytes_oracle + 1, None)
        self.assertEqual(picked_b.k, 2)
        self.assertIsNone(squeeze.auto_pick(pts, 1.0, None))


class TestAllocate(Stage2Base):
    def _freq(self, k=1):
        return oracle.oracle_assign(self.bundle, self.h, k).frequency()

    def test_budget_and_tail_first(self):
        D, S, opts = allocate.distortion_table(self.bundle, self.h, group_size=32)
        freq = self._freq(1)
        alloc = allocate.allocate_bits(self.bundle, D, S, freq, 4000,
                                       opts=opts, k=1)
        self.assertLessEqual(alloc.total_bytes, 4000)
        self.assertEqual(alloc.k_eff, 1)
        self.assertLess(alloc.active_bytes, alloc.total_bytes)
        self.assertAlmostEqual(alloc.active_params, self.bundle.expert_params(0), places=6)
        rows = [r for r in alloc.rows if not r.dropped]
        self.assertTrue(all(r.bits in opts for r in rows))
        hi = max(rows, key=lambda r: r.freq)
        lo = min(rows, key=lambda r: r.freq)
        self.assertGreaterEqual(hi.bytes, lo.bytes)

    def test_minimum_budget_takes_lowest_bits(self):
        D, S, opts = allocate.distortion_table(self.bundle, self.h, group_size=32)
        alloc = allocate.allocate_bits(self.bundle, D, S, self._freq(1),
                                       int(S[:, 0].sum()), opts=opts, k=1)
        self.assertTrue(all(r.bits == 2 for r in alloc.rows))
        self.assertEqual(alloc.total_bytes, int(S[:, 0].sum()))

    def test_drop_only_with_flag(self):
        D, S, opts = allocate.distortion_table(self.bundle, self.h, group_size=32)
        freq = self._freq(1)
        with self.assertRaises(ValueError):
            allocate.allocate_bits(self.bundle, D, S, freq, 1000, opts=opts, k=1)
        alloc = allocate.allocate_bits(self.bundle, D, S, freq, 1000, opts=opts,
                                       allow_drop=True, k=1)
        self.assertEqual(alloc.E_eff, 1)
        self.assertEqual(len(alloc.dropped), E - 1)
        self.assertLessEqual(alloc.total_bytes, 1000)
        self.assertTrue(alloc.notes)

    def test_json_shape(self):
        D, S, opts = allocate.distortion_table(self.bundle, self.h, group_size=32)
        alloc = allocate.allocate_bits(self.bundle, D, S, self._freq(2), 5000,
                                       opts=opts, k=2)
        d = alloc.as_dict()
        self.assertEqual(d["total_bytes"], alloc.total_bytes)
        self.assertIn("active_bytes_per_token", d)
        self.assertEqual(len(d["rows"]), E)


class TestQuant(Stage2Base):
    def test_bitpack_roundtrip(self):
        rng = np.random.default_rng(4)
        for bits in (2, 3, 4, 6, 8):
            codes = rng.integers(0, 1 << bits, size=257).astype(np.uint8)
            buf = quant.pack_codes(codes, bits)
            self.assertEqual(len(buf), (257 * bits + 7) // 8)
            np.testing.assert_array_equal(quant.unpack_codes(buf, 257, bits), codes)

    def test_weight_error_within_bound(self):
        rng = np.random.default_rng(5)
        w = rng.normal(0, 1, size=(24, 40))
        prev = None
        for bits in sorted(quant.BITS):            # 2 -> 8: error must fall
            err = quant.weight_error(w, bits, group_size=8)
            self.assertLessEqual(err["max_abs"], err["bound"] + 1e-9)
            if prev is not None:
                self.assertLess(err["max_abs"], prev)      # more bits -> less error
            prev = err["max_abs"]

    def test_expert_output_error_full_roundtrip(self):
        e2 = quant.output_error(self.bundle, self.h, 0, 2)
        e8 = quant.output_error(self.bundle, self.h, 0, 8)
        self.assertLess(e8["rel_l2"], e2["rel_l2"])
        self.assertLess(e2["nbytes"], e8["nbytes"])


class TestPack(Stage2Base):
    def test_roundtrip_and_sizes(self):
        res4 = pack.pack_dir(self.moe, self.p("q4"), bits=4, group_size=32)
        rep = pack.dequant_check(self.p("q4"), self.moe)
        self.assertTrue(rep["ok"], pack.format_check(rep))
        self.assertEqual(rep["quantized"], E * 3)
        self.assertTrue(rep["untouched_exact"])
        self.assertLessEqual(rep["max_abs"], rep["bound"] + 1e-9)

        res3 = pack.pack_dir(self.moe, self.p("q3"), bits=3, group_size=32)
        res8 = pack.pack_dir(self.moe, self.p("q8"), bits=8, group_size=32)
        self.assertLess(res3["total_bytes"], res4["total_bytes"])
        self.assertLess(res4["total_bytes"], res8["total_bytes"])

        # expert tensors really are U8 packed blobs + F32 companions
        man = pack.load_manifest(self.p("q4"))
        name = "model.layers.0.mlp.experts.0.up_proj.weight"
        info = man["tensors"][name]
        files, ordered, shards = surgery.discover(self.p("q4"))
        where = {n: shards[f] for f in files for n in ordered[f]}
        self.assertEqual(where[name].dtype(name), "U8")
        self.assertEqual(where[name].shape(name), (info["packed_bytes"],))
        self.assertEqual(where[name].dtype(info["scale_tensor"]), "F32")
        self.assertEqual(where[name].dtype(info["zero_tensor"]), "F32")

    def test_untouched_tensors_are_bit_exact(self):
        res = pack.pack_dir(self.moe, self.p("q6"), bits=6, group_size=32)
        rep = pack.dequant_check(self.p("q6"), self.moe)
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["untouched_exact"])


class TestProve(Stage2Base):
    def test_examples_tiny_moe(self):
        ex = _ROOT / "examples"
        moe, src = ex / "tiny_moe", ex / "tiny"
        if not moe.is_dir() or not src.is_dir():
            self.skipTest("examples/tiny_moe not present")
        rows = oracle.prove_dir(moe, src, tokens=16)
        worst = max(max(r["max_abs_vs_reassembled"], r.get("max_abs_vs_source", 0.0))
                    for r in rows)
        self.assertLess(worst, 1e-5)

    def test_prove_on_structured(self):
        rows = oracle.prove_dir(self.moe, self.src, tokens=8)
        self.assertLess(max(r["max_abs_vs_source"] for r in rows), 1e-5)


class TestCLI(Stage2Base):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(argv)
        return rc, buf.getvalue()

    def test_all_stage2_commands(self):
        fit_path = self.p("fit.npz")
        curve = self.p("curve_cli.json")
        qdir = self.p("qcli")

        rc, out = self._run(["oracle", "--dir", self.moe, "--tokens", "16", "-k", "2"])
        self.assertEqual(rc, 0)
        self.assertIn("oracle:", out)

        rc, out = self._run(["fit", "--dir", self.moe, "--tokens", "80", "-k", "1",
                             "--out", fit_path])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(fit_path))
        self.assertIn("chance", out)

        rc, out = self._run(["squeeze", "--dir", self.moe, "--tokens", "40",
                             "--target-active", "3072", "--out", curve])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(curve))
        self.assertIn("picked k=2", out)

        rc, out = self._run(["allocate", "--dir", self.moe, "--tokens", "60",
                             "-k", "1", "--budget-bytes", "4000"])
        self.assertEqual(rc, 0)
        self.assertIn("active bytes/token", out)

        rc, out = self._run(["pack", "--dir", self.moe, "--out", qdir, "--bits", "3"])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(os.path.join(qdir, "quant_manifest.json")))

        rc, out = self._run(["dequant-check", "--dir", qdir, "--ref", self.moe])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", out)

        rc, out = self._run(["prove", "--dir", self.moe, "--source", self.src,
                             "--tokens", "8"])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TestPackPlan(unittest.TestCase):
    """A per-expert bit plan from `allocate` must reach the packed artifact."""

    def test_plan_sets_per_expert_bits(self):
        from dense2moe import pack

        src = _ROOT / "examples" / "tiny_moe"
        plan = {"layer": 0, "E": 4, "k": 2, "rows": [
            {"expert": 0, "bits": 3}, {"expert": 1, "bits": 2},
            {"expert": 2, "bits": 3}, {"expert": 3, "bits": 2}]}
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "q")
            pack.pack_dir(str(src), out, bits=4, plan=plan, force=True)
            man = pack.load_manifest(out)
            self.assertEqual(man["bits"], "mixed")
            got = {n.split("experts.")[1].split(".")[0]: v["bits"]
                   for n, v in man["tensors"].items()
                   if ".layers.0." in n and n.endswith("gate_proj.weight")}
            self.assertEqual(got, {"0": 3, "1": 2, "2": 3, "3": 2})
            # layer 1 is not in the plan -> every expert falls back to --bits
            got1 = {v["bits"] for n, v in man["tensors"].items() if ".layers.1." in n}
            self.assertEqual(got1, {4})

    def test_dropped_expert_is_rejected(self):
        from dense2moe import pack

        with self.assertRaises(ValueError):
            pack.load_plan({"layer": 0, "rows": [{"expert": 0, "bits": 4, "dropped": True}]})

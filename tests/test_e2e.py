"""End-to-end tests: build a tiny dense model, convert it, prove the FFN invariant.

Run:  python -m unittest discover -s tools/dense2moe/tests -v
  or: python tools/dense2moe/tests/test_e2e.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]          # .../tools/dense2moe
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))            # .../tools

from dense2moe import st_io, surgery, verify      # noqa: E402
from dense2moe.surgery import ConversionError     # noqa: E402

H, I, V, L, HEADS, KV = 64, 256, 128, 2, 4, 2
HEAD_DIM = H // HEADS


def silu(x):
    return x / (1.0 + np.exp(-x))


def build_dense(dst, *, gate=True, bias=False, shards=1, dtype="F32", seed=0, layers=L):
    """Write a tiny complete transformer (config.json + safetensors) to `dst`."""
    rng = np.random.default_rng(seed)
    tensors = {}

    def add(name, shape, scale=None):
        fan_in = shape[-1] if len(shape) > 1 else 1
        s = scale if scale is not None else 1.0 / np.sqrt(fan_in)
        tensors[name] = rng.normal(0.0, s, size=shape).astype(np.float32)

    add("model.embed_tokens.weight", (V, H))
    for i in range(layers):
        p = f"model.layers.{i}"
        add(f"{p}.self_attn.q_proj.weight", (H, H))
        add(f"{p}.self_attn.k_proj.weight", (KV * HEAD_DIM, H))
        add(f"{p}.self_attn.v_proj.weight", (KV * HEAD_DIM, H))
        add(f"{p}.self_attn.o_proj.weight", (H, H))
        tensors[f"{p}.input_layernorm.weight"] = np.ones(H, dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones(H, dtype=np.float32)
        if gate:
            add(f"{p}.mlp.gate_proj.weight", (I, H))
        add(f"{p}.mlp.up_proj.weight", (I, H))
        add(f"{p}.mlp.down_proj.weight", (H, I))
        if bias:
            add(f"{p}.mlp.up_proj.bias", (I,), scale=0.01)
            if gate:
                add(f"{p}.mlp.gate_proj.bias", (I,), scale=0.01)
            add(f"{p}.mlp.down_proj.bias", (H,), scale=0.01)
    tensors["model.norm.weight"] = np.ones(H, dtype=np.float32)
    add("model.lm_head.weight", (V, H))

    os.makedirs(dst, exist_ok=True)
    names = list(tensors)
    per = max(1, (len(names) + shards - 1) // shards)
    chunks = [names[i:i + per] for i in range(0, len(names), per)]
    weight_map = {}
    for si, chunk in enumerate(chunks):
        fname = f"model-{si + 1:05d}-of-{len(chunks):05d}.safetensors"
        payload = {n: (tensors[n], dtype) for n in chunk}
        st_io.write_file(os.path.join(dst, fname), payload, metadata={"format": "pt"})
        for n in chunk:
            weight_map[n] = fname
    if len(chunks) > 1:
        with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "head_dim": HEAD_DIM,
        "vocab_size": V,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "mlp_bias": bias,
        "attention_bias": False,
        "max_position_embeddings": 512,
    }
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return tensors


def load_dir(d):
    files, ordered, shards = surgery.discover(d)
    out = {}
    for f in files:
        for n in ordered[f]:
            out[n] = shards[f].get(n)
    return out


def ffn_dense(t, h, gate=True):
    """Reference dense FFN: down @ act(up h) [ + gate branch ]."""
    x = h @ t["up_proj.weight"].T
    if gate:
        x = x * silu(h @ t["gate_proj.weight"].T)
    return x @ t["down_proj.weight"].T


def ffn_moe(expert_w, h, router_w, top_k=None, gate=True, scale=1.0):
    """Sum of experts weighted by router (router weights broadcast per token)."""
    E = len(expert_w)
    k = E if top_k is None else top_k
    y = np.zeros((h.shape[0], h.shape[1]), dtype=np.float64)
    scores = router_w @ h.T                      # [E, B]
    if top_k is not None and top_k < E:
        keep = np.argsort(-scores, axis=0)[:top_k]  # [k, B]
        mask = np.zeros_like(scores)
        np.put_along_axis(mask, keep, 1.0, axis=0)
    else:
        mask = np.ones_like(scores)
    for e in range(E):
        we = mask[e][:, None] * scale
        x = h @ expert_w[e]["up_proj.weight"].T
        if gate:
            x = x * silu(h @ expert_w[e]["gate_proj.weight"].T)
        y += we * (x @ expert_w[e]["down_proj.weight"].T)
    return y


class E2EBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="d2m_e2e_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)


class TestConvertWithGate(E2EBase):
    def test_names_shapes_params_and_exact_sum(self):
        src, out = self.p("src"), self.p("out")
        src_tensors = build_dense(src, gate=True)
        E, k = 4, 4
        res = surgery.convert(src, out, experts=E, top_k=k, grouping="random", seed=7,
                              router_mode="none")

        got = load_dir(out)

        # --- tensor names / shapes -------------------------------------
        src_params = sum(int(a.size) for a in src_tensors.values())
        router_params = sum(int(a.size) for n, a in got.items() if n.endswith("mlp.gate.weight"))
        got_params = sum(int(a.size) for a in got.values())
        self.assertEqual(got_params - router_params, src_params,
                         "total parameter count must be unchanged (routers excluded)")
        self.assertEqual(res.src_params, src_params)
        mlp_src = sum(int(a.size) for n, a in src_tensors.items() if ".mlp." in n)
        self.assertEqual(res.expert_params, mlp_src)

        C = I // E
        for layer in range(L):
            base = f"model.layers.{layer}.mlp"
            for e in range(E):
                self.assertEqual(got[f"{base}.experts.{e}.gate_proj.weight"].shape, (C, H))
                self.assertEqual(got[f"{base}.experts.{e}.up_proj.weight"].shape, (C, H))
                self.assertEqual(got[f"{base}.experts.{e}.down_proj.weight"].shape, (H, C))
            self.assertEqual(got[f"{base}.gate.weight"].shape, (E, H))
            self.assertNotIn(f"{base}.up_proj.weight", got)
            self.assertNotIn(f"{base}.down_proj.weight", got)
            self.assertNotIn(f"{base}.gate_proj.weight", got)

        # untouched tensors
        for name, arr in src_tensors.items():
            if ".mlp." in name:
                continue
            np.testing.assert_array_equal(got[name], arr, err_msg=name)

        # --- exact reconstruction --------------------------------------
        rng = np.random.default_rng(123)
        h = rng.normal(0, 1, size=(5, H)).astype(np.float32)
        for layer in range(L):
            ref = ffn_dense({
                "up_proj.weight": src_tensors[f"model.layers.{layer}.mlp.up_proj.weight"],
                "gate_proj.weight": src_tensors[f"model.layers.{layer}.mlp.gate_proj.weight"],
                "down_proj.weight": src_tensors[f"model.layers.{layer}.mlp.down_proj.weight"],
            }, h)
            experts = [{
                "up_proj.weight": got[f"model.layers.{layer}.mlp.experts.{e}.up_proj.weight"],
                "gate_proj.weight": got[f"model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"],
                "down_proj.weight": got[f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight"],
            } for e in range(E)]
            router_w = got[f"model.layers.{layer}.mlp.gate.weight"]
            self.assertTrue(np.all(router_w == 1.0), "router_mode=none must be all ones")
            moe = ffn_moe(experts, h, router_w, top_k=k)
            diff = np.max(np.abs(moe - ref.astype(np.float64)))
            self.assertLess(diff, 1e-5, f"layer {layer}: max abs diff {diff}")

        # --- verify subcommand agrees ----------------------------------
        rep = verify.verify_dir(out, source_dir=src)
        self.assertTrue(rep.ok, rep.problems)
        self.assertEqual(rep.active["experts"], E)
        self.assertEqual(rep.active["top_k"], k)
        self.assertAlmostEqual(rep.active["fraction"], 1.0, places=6)

    def test_config_block(self):
        src, out = self.p("src"), self.p("out")
        build_dense(src)
        surgery.convert(src, out, experts=4, top_k=2, grouping="norm", seed=3,
                        router_mode="uniform", router_scale=2.0)
        with open(os.path.join(out, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg["num_local_experts"], 4)
        self.assertEqual(cfg["num_experts_per_tok"], 2)
        self.assertEqual(cfg["architectures"], ["MixtralForCausalLM"])
        self.assertEqual(cfg["intermediate_size"], I // 4)
        self.assertEqual(cfg["hidden_size"], H)
        block = cfg["dense2moe"]
        self.assertEqual(block["num_local_experts"], 4)
        self.assertEqual(block["num_experts_per_tok"], 2)
        self.assertEqual(block["grouping"], "norm")
        self.assertEqual(block["seed"], 3)
        self.assertEqual(block["router_mode"], "uniform")
        self.assertEqual(block["router_scale"], 2.0)
        self.assertEqual(block["source_intermediate_size"], I)
        self.assertIn("source_model", block)
        self.assertFalse(block["exact_reconstruction"]["holds"])
        # router values = scale/E
        got = load_dir(out)
        np.testing.assert_allclose(got["model.layers.0.mlp.gate.weight"], 2.0 / 4, rtol=1e-6)

    def test_norm_grouping_is_a_partition_and_still_exact(self):
        src, out = self.p("src"), self.p("out")
        src_tensors = build_dense(src)
        E = 4
        surgery.convert(src, out, experts=E, top_k=E, grouping="norm", router_mode="none")
        got = load_dir(out)
        layer = 0
        up_src = src_tensors[f"model.layers.{layer}.mlp.up_proj.weight"]
        cols = np.concatenate([got[f"model.layers.{layer}.mlp.experts.{e}.up_proj.weight"]
                               for e in range(E)], axis=0)
        # same multiset of rows, so column norms match after re-assembly
        np.testing.assert_allclose(np.sort(np.linalg.norm(cols, axis=1)),
                                   np.sort(np.linalg.norm(up_src, axis=1)), rtol=1e-6)
        # norm grouping must actually reorder rows, not silently fall back
        self.assertFalse(np.array_equal(cols, up_src),
                         "norm grouping produced the contiguous order")
        h = np.random.default_rng(9).normal(0, 1, size=(3, H)).astype(np.float32)
        ref = ffn_dense({k: src_tensors[f"model.layers.{layer}.mlp.{k}"] for k in
                         ("up_proj.weight", "gate_proj.weight", "down_proj.weight")}, h)
        experts = [{k: got[f"model.layers.{layer}.mlp.experts.{e}.{k}"] for k in
                    ("up_proj.weight", "gate_proj.weight", "down_proj.weight")}
                   for e in range(E)]
        moe = ffn_moe(experts, h, got[f"model.layers.{layer}.mlp.gate.weight"], top_k=E)
        self.assertLess(np.max(np.abs(moe - ref.astype(np.float64))), 1e-5)


class TestConvertWithoutGate(E2EBase):
    def test_up_down_only(self):
        src, out = self.p("src"), self.p("out")
        src_tensors = build_dense(src, gate=False)
        E, k = 2, 2
        surgery.convert(src, out, experts=E, top_k=k, router_mode="none")
        got = load_dir(out)
        C = I // E
        self.assertFalse(any(".mlp.gate_proj" in n for n in got))
        for e in range(E):
            self.assertEqual(got[f"model.layers.0.mlp.experts.{e}.up_proj.weight"].shape, (C, H))
            self.assertEqual(got[f"model.layers.0.mlp.experts.{e}.down_proj.weight"].shape, (H, C))
        h = np.random.default_rng(5).normal(0, 1, size=(4, H)).astype(np.float32)
        ref = ffn_dense({k2: src_tensors[f"model.layers.0.mlp.{k2}"] for k2 in
                         ("up_proj.weight", "down_proj.weight")}, h, gate=False)
        experts = [{k2: got[f"model.layers.0.mlp.experts.{e}.{k2}"] for k2 in
                    ("up_proj.weight", "down_proj.weight")} for e in range(E)]
        moe = ffn_moe(experts, h, got["model.layers.0.mlp.gate.weight"], top_k=k, gate=False)
        self.assertLess(np.max(np.abs(moe - ref.astype(np.float64))), 1e-5)
        rep = verify.verify_dir(out, source_dir=src)
        self.assertTrue(rep.ok, rep.problems)


class TestBiasAndDtype(E2EBase):
    def test_biases(self):
        src, out = self.p("src"), self.p("out")
        src_tensors = build_dense(src, bias=True)
        E, k = 2, 2
        res = surgery.convert(src, out, experts=E, top_k=k, router_mode="none")
        got = load_dir(out)
        C = I // E
        for e in range(E):
            self.assertEqual(got[f"model.layers.0.mlp.experts.{e}.up_proj.bias"].shape, (C,))
            self.assertEqual(got[f"model.layers.0.mlp.experts.{e}.gate_proj.bias"].shape, (C,))
        # down bias stays shared (must be added once, after the expert sum)
        np.testing.assert_array_equal(got["model.layers.0.mlp.down_proj.bias"],
                                      src_tensors["model.layers.0.mlp.down_proj.bias"])
        self.assertTrue(any("down_proj.bias is shared" in w for w in res.warnings))

        h = np.random.default_rng(11).normal(0, 1, size=(3, H)).astype(np.float32)
        L0 = f"model.layers.0.mlp"
        x = h @ src_tensors[f"{L0}.up_proj.weight"].T + src_tensors[f"{L0}.up_proj.bias"]
        g = h @ src_tensors[f"{L0}.gate_proj.weight"].T + src_tensors[f"{L0}.gate_proj.bias"]
        ref = (x * silu(g)) @ src_tensors[f"{L0}.down_proj.weight"].T + src_tensors[f"{L0}.down_proj.bias"]
        y = np.zeros_like(ref, dtype=np.float64)
        for e in range(E):
            xe = h @ got[f"{L0}.experts.{e}.up_proj.weight"].T + got[f"{L0}.experts.{e}.up_proj.bias"]
            ge = h @ got[f"{L0}.experts.{e}.gate_proj.weight"].T + got[f"{L0}.experts.{e}.gate_proj.bias"]
            y += (xe * silu(ge)) @ got[f"{L0}.experts.{e}.down_proj.weight"].T
        y += got[f"{L0}.down_proj.bias"]
        self.assertLess(np.max(np.abs(y - ref.astype(np.float64))), 1e-5)

    def test_bf16_preserved(self):
        src, out = self.p("src"), self.p("out")
        build_dense(src, dtype="BF16")
        src_tensors = load_dir(src)  # what actually landed on disk (bf16-rounded)
        E = 2
        surgery.convert(src, out, experts=E, top_k=E, router_mode="none")
        files, ordered, shards = surgery.discover(out)
        dtypes = {shards[f].dtype(n) for f in files for n in ordered[f]
                  if not n.endswith("mlp.gate.weight")}
        self.assertEqual(dtypes, {"BF16"}, "dtype must be preserved")
        got = load_dir(out)
        h = np.random.default_rng(2).normal(0, 1, size=(2, H)).astype(np.float32)
        ref = ffn_dense({kk: src_tensors[f"model.layers.1.mlp.{kk}"] for kk in
                         ("up_proj.weight", "gate_proj.weight", "down_proj.weight")}, h)
        experts = [{kk: got[f"model.layers.1.mlp.experts.{e}.{kk}"] for kk in
                    ("up_proj.weight", "gate_proj.weight", "down_proj.weight")}
                   for e in range(E)]
        moe = ffn_moe(experts, h, got["model.layers.1.mlp.gate.weight"], top_k=E)
        self.assertLess(np.max(np.abs(moe - ref.astype(np.float64))), 1e-5)


class TestSharding(E2EBase):
    def test_sharded_source_and_output(self):
        src, out = self.p("src"), self.p("out")
        src_tensors = build_dense(src, shards=3)
        E, k = 4, 2
        res = surgery.convert(src, out, experts=E, top_k=k, router_mode="random",
                              seed=1, shard_size_mb=0.03)
        self.assertGreaterEqual(len(res.shards), 2, "expected multiple output shards")
        # filenames report the true shard count
        n = len(res.shards)
        for i, f in enumerate(res.shards):
            self.assertEqual(f, f"model-{i + 1:05d}-of-{n:05d}.safetensors")
        with open(os.path.join(out, "model.safetensors.index.json"), encoding="utf-8") as f:
            idx = json.load(f)
        self.assertEqual(set(idx["weight_map"]), set(load_dir(out)))
        got = load_dir(out)
        non_mlp = sum(int(a.size) for nm, a in src_tensors.items() if ".mlp." not in nm)
        self.assertEqual(sum(int(a.size) for a in got.values()),
                         non_mlp + res.expert_params + res.router_params)
        h = np.random.default_rng(4).normal(0, 1, size=(2, H)).astype(np.float32)
        ref = ffn_dense({kk: src_tensors[f"model.layers.0.mlp.{kk}"] for kk in
                         ("up_proj.weight", "gate_proj.weight", "down_proj.weight")}, h)
        experts = [{kk: got[f"model.layers.0.mlp.experts.{e}.{kk}"] for kk in
                    ("up_proj.weight", "gate_proj.weight", "down_proj.weight")}
                   for e in range(E)]
        # k=2 with a random router is NOT exact; verify with k=E instead
        moe = ffn_moe(experts, h, np.ones((E, H), dtype=np.float32), top_k=E)
        self.assertLess(np.max(np.abs(moe - ref.astype(np.float64))), 1e-5)


class TestRouterModes(E2EBase):
    def test_importance_router(self):
        src = self.p("src")
        build_dense(src)
        out = self.p("o_imp")
        surgery.convert(src, out, experts=4, top_k=2, router_mode="importance")
        got = load_dir(out)
        w = got["model.layers.0.mlp.gate.weight"]
        self.assertEqual(w.shape, (4, H))
        self.assertTrue(np.all(w > 0), "importance router rows must be positive")
        # one importance value per expert, broadcast across H, mean normalised to 1
        np.testing.assert_allclose(w, np.repeat(w[:, :1], H, axis=1), rtol=1e-6)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=4)

    def test_random_router_is_seeded(self):
        src = self.p("src")
        build_dense(src)
        a, b, c = self.p("a"), self.p("b"), self.p("c")
        surgery.convert(src, a, experts=4, top_k=2, router_mode="random", seed=5)
        surgery.convert(src, b, experts=4, top_k=2, router_mode="random", seed=5)
        surgery.convert(src, c, experts=4, top_k=2, router_mode="random", seed=6)
        wa = load_dir(a)["model.layers.1.mlp.gate.weight"]
        wb = load_dir(b)["model.layers.1.mlp.gate.weight"]
        wc = load_dir(c)["model.layers.1.mlp.gate.weight"]
        np.testing.assert_array_equal(wa, wb, "same seed must be reproducible")
        self.assertFalse(np.array_equal(wa, wc), "different seed must differ")

    def test_random_grouping_is_seeded(self):
        src = self.p("src")
        build_dense(src)
        a, b, c = self.p("a"), self.p("b"), self.p("c")
        surgery.convert(src, a, experts=4, top_k=4, grouping="random", seed=5)
        surgery.convert(src, b, experts=4, top_k=4, grouping="random", seed=5)
        surgery.convert(src, c, experts=4, top_k=4, grouping="random", seed=9)
        name = "model.layers.0.mlp.experts.2.up_proj.weight"
        np.testing.assert_array_equal(load_dir(a)[name], load_dir(b)[name])
        self.assertFalse(np.array_equal(load_dir(a)[name], load_dir(c)[name]))


class TestGuards(E2EBase):
    def test_refuses_nonempty_out(self):
        src, out = self.p("src"), self.p("out")
        build_dense(src)
        surgery.convert(src, out, experts=2, top_k=2)
        with self.assertRaises(ConversionError):
            surgery.convert(src, out, experts=2, top_k=2)
        surgery.convert(src, out, experts=2, top_k=2, force=True)  # ok with --force

    def test_indivisible_experts(self):
        src, out = self.p("src"), self.p("out")
        build_dense(src)
        with self.assertRaises(ValueError) as ctx:
            surgery.convert(src, out, experts=5, top_k=1)
        self.assertIn("not divisible", str(ctx.exception))

    def test_rejects_already_moe(self):
        src, out = self.p("src"), self.p("out")
        build_dense(src)
        surgery.convert(src, out, experts=2, top_k=2)
        with self.assertRaises(ConversionError) as ctx:
            surgery.convert(out, self.p("out2"), experts=2, top_k=2)
        self.assertIn("already looks MoE", str(ctx.exception))

    def test_bad_top_k(self):
        src = self.p("src")
        build_dense(src)
        with self.assertRaises(ValueError):
            surgery.convert(src, self.p("o"), experts=2, top_k=3)


class TestSafetensorsInterop(E2EBase):
    """Our writer/reader must agree with the official safetensors package."""

    def test_official_lib_reads_our_files(self):
        try:
            from safetensors.numpy import load_file
        except ImportError:
            self.skipTest("safetensors not installed")
        d = self.p("m")
        build_dense(d)
        path = os.path.join(d, "model-00001-of-00001.safetensors")
        ref = load_dir(d)
        lib = load_file(path)
        self.assertEqual(set(lib), set(ref))
        for n in lib:
            np.testing.assert_array_equal(lib[n], ref[n], err_msg=n)

    def test_we_read_official_files(self):
        try:
            from safetensors.numpy import save_file
        except ImportError:
            self.skipTest("safetensors not installed")
        d = self.p("lib")
        os.makedirs(d)
        rng = np.random.default_rng(0)
        tensors = {
            "a": rng.normal(size=(7, 3)).astype(np.float32),
            "b": rng.normal(size=(5,)).astype(np.float16),
            "c": np.arange(12, dtype=np.int32).reshape(3, 4),
        }
        save_file(tensors, os.path.join(d, "x.safetensors"), metadata={"format": "pt"})
        sh = st_io.Shard(os.path.join(d, "x.safetensors"))
        self.assertEqual(set(sh.keys()), set(tensors))  # official writer may reorder
        for n, arr in tensors.items():
            np.testing.assert_array_equal(sh.get(n), arr, err_msg=n)


if __name__ == "__main__":
    unittest.main(verbosity=2)

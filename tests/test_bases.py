"""Base-agnostic analysis: the same commands must work for every converted base.

`convert` keeps the source tensor namespace (``transformer.h.N`` for GPT-2,
``bert.encoder.layer.N`` for BERT, ``encoder.block.N.layer.M`` for T5, ...).
The analysis commands used to assume ``model.layers.N`` and failed on converted
non-llama checkpoints.  These tests pin the shared `layers` helper and exercise
`verify`, `oracle`, `auto` and `place` discovery on each base.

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

from dense2moe import archmap, layers, oracle, place, st_io, surgery, verify  # noqa: E402
from dense2moe import auto as auto_mod  # noqa: E402
from dense2moe.__main__ import main as cli_main  # noqa: E402

H, I, V, E, K = 32, 64, 32, 2, 1
C = I // E


def _rng(seed):
    return np.random.default_rng(seed)


def _mat(seed, shape, scale=0.05):
    return _rng(seed).normal(0.0, scale, size=shape).astype(np.float32)


def _cfg(model_type, **over):
    cfg = {
        "model_type": model_type,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "hidden_act": "gelu",
    }
    cfg.update(over)
    return cfg


def _write_src(dst, cfg, tensors):
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    st_io.write_file(os.path.join(dst, "model.safetensors"), tensors,
                     metadata={"format": "pt"})


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(argv)
    return rc, out.getvalue(), err.getvalue()


# --------------------------------------------------------------------------- #
# source checkpoints, one per naming convention
# --------------------------------------------------------------------------- #

def _gpt2():
    return _cfg("gpt2", hidden_act="gelu_new"), {
        "transformer.h.0.mlp.c_fc.weight": _mat(1, (H, I)),
        "transformer.h.0.mlp.c_proj.weight": _mat(2, (I, H)),
    }


def _falcon():
    return _cfg("falcon"), {
        "transformer.h.0.mlp.dense_h_to_4h.weight": _mat(3, (H, I)),
        "transformer.h.0.mlp.dense_4h_to_h.weight": _mat(4, (I, H)),
    }


def _mpt():
    return _cfg("mpt"), {
        "transformer.blocks.0.ffn.up_proj.weight": _mat(5, (I, H)),
        "transformer.blocks.0.ffn.down_proj.weight": _mat(6, (H, I)),
    }


def _bert():
    return _cfg("bert"), {
        "bert.encoder.layer.0.intermediate.dense.weight": _mat(7, (H, I)),
        "bert.encoder.layer.0.output.dense.weight": _mat(8, (I, H)),
    }


def _t5():
    return _cfg("t5", hidden_act="gelu_new", feed_forward_proj="gated-gelu"), {
        "encoder.block.0.layer.0.DenseReluDense.wi_0.weight": _mat(9, (H, I)),
        "encoder.block.0.layer.0.DenseReluDense.wi_1.weight": _mat(10, (H, I)),
        "encoder.block.0.layer.0.DenseReluDense.wo.weight": _mat(11, (I, H)),
    }


def _llama_plain():
    """Same canonical tensors as the plain families, on the llama base."""
    return _cfg("llama"), {
        "model.layers.0.mlp.up_proj.weight": _mat(5, (I, H)),
        "model.layers.0.mlp.down_proj.weight": _mat(6, (H, I)),
    }


def _llama_gated():
    """Same canonical tensors as T5, on the llama base."""
    return _cfg("llama"), {
        "model.layers.0.mlp.gate_proj.weight": _mat(9, (I, H)),
        "model.layers.0.mlp.up_proj.weight": _mat(10, (I, H)),
        "model.layers.0.mlp.down_proj.weight": _mat(11, (H, I)),
    }


# family -> (builder, reference builder, gated?)
CASES = (
    ("gpt2", _gpt2, _llama_plain, False),
    ("falcon", _falcon, _llama_plain, False),
    ("mpt", _mpt, _llama_plain, False),
    ("bert", _bert, _llama_plain, False),
    ("t5", _t5, _llama_gated, True),
)


class BaseCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="d2m_bases_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)

    def convert(self, builder, name):
        cfg, tensors = builder()
        src = self.p(name + "_src")
        out = self.p(name + "_moe")
        _write_src(src, cfg, tensors)
        res = surgery.convert(src, out, experts=E, top_k=K, log=lambda *a: None)
        return src, out, res


class TestBaseParsing(unittest.TestCase):
    def test_markers_are_parsed_generically(self):
        cases = {
            "model.layers.12": ("layers", 12, 12),
            "transformer.h.3": ("h", 3, 3),
            "transformer.blocks.7": ("blocks", 7, 7),
            "bert.encoder.layer.4": ("layer", 4, 4),
            "encoder.block.2.layer.0": ("block", 2, 4),
            "decoder.block.2.layer.0": ("block", 2, 5),
        }
        for base, (marker, index, lid) in cases.items():
            key = layers.parse_base(base)
            self.assertEqual((key.marker, key.index, key.layer),
                             (marker, index, lid), base)
            self.assertEqual(key.base, base)

    def test_scan_maps_experts_and_router(self):
        names = [f"transformer.h.0.mlp.experts.{e}.{k}.weight"
                 for e in range(E) for k in ("up_proj", "down_proj")]
        names.append("transformer.h.0.mlp.gate.weight")
        table = layers.scan(names)
        self.assertEqual(sorted(table), [0])
        group = table[0]
        self.assertEqual(group.base, "transformer.h.0")
        self.assertEqual(group.key.family, "transformer.h.N")
        self.assertEqual(sorted(group.experts), list(range(E)))
        self.assertEqual(group.experts[0]["up_proj.weight"],
                         "transformer.h.0.mlp.experts.0.up_proj.weight")
        self.assertEqual(group.router, "transformer.h.0.mlp.gate.weight")
        self.assertEqual(layers.layer_of_tensor(names[0]), 0)
        self.assertIsNone(layers.layer_of_tensor("transformer.wte.weight"))

    def test_unparsable_base_mentions_markers(self):
        with self.assertRaises(layers.LayerError) as cm:
            layers.parse_base("transformer.mlp")
        msg = str(cm.exception)
        self.assertIn("cannot parse a layer index", msg)
        self.assertIn(".layers.N", msg)


class TestFamilyParity(BaseCase):
    """verify reports the same experts/params as the llama-base equivalent."""

    def test_verify_oracle_auto(self):
        for name, builder, ref_builder, gated in CASES:
            with self.subTest(family=name):
                src, out, res = self.convert(builder, name)
                self.assertEqual(res.detected_arch, name)

                rep = verify.verify_dir(out)
                self.assertTrue(rep.ok, f"{name}: {rep.problems}")
                self.assertEqual(rep.info["experts"], E)
                self.assertEqual(rep.info["top_k"], K)
                self.assertEqual(rep.info["layer_indices"], [0])
                self.assertEqual(rep.info["intermediate_size_per_expert"], C)
                expected_mlp = (3 if gated else 2) * I * H
                self.assertEqual(rep.params["mlp"], expected_mlp)

                # the same canonical shapes under the llama base must agree
                _, ref_out, _ = self.convert(ref_builder, name + "_ref")
                ref = verify.verify_dir(ref_out)
                self.assertTrue(ref.ok, f"{name} reference: {ref.problems}")
                for key in ("mlp", "router", "total"):
                    self.assertEqual(rep.params[key], ref.params[key],
                                     f"{name}: params[{key}]")
                for key in ("mlp_active", "active", "total"):
                    self.assertEqual(rep.active[key], ref.active[key],
                                     f"{name}: active[{key}]")

                self.assertEqual(auto_mod.discover_layers(out), [0])
                self.assertEqual(sorted(place.discover_expert_tensors(out)), [0])

                bundle = oracle.load_layer(out, 0)
                self.assertEqual((bundle.E, bundle.I, bundle.H), (E, I, H))

                rc, text, err = _run(["oracle", "--dir", out, "--layer", "0",
                                      "-k", "1", "--tokens", "8", "--seed", "0"])
                self.assertEqual(rc, 0, f"{name} oracle failed: {err}")
                self.assertIn("oracle:", text)

                plan = self.p(name + "_plan.json")
                rc, text, err = _run([
                    "auto", "--dir", out, "--budget-bytes", "20000",
                    "--top-k", "1", "--allow-synthetic", "--tokens", "8",
                    "--seed", "0", "--plan-out", plan,
                ])
                self.assertEqual(rc, 0, f"{name} auto failed: {err}")
                self.assertTrue(os.path.isfile(plan))
                with open(plan, encoding="utf-8") as f:
                    payload = json.load(f)
                self.assertEqual([l["layer"] for l in payload["layers"]], [0])


class TestMixedNamespace(BaseCase):
    def _mixed_dir(self):
        cfg = {"num_local_experts": E, "num_experts_per_tok": K,
               "intermediate_size": C, "hidden_size": H,
               "num_hidden_layers": 1}
        tensors = {}
        for base in ("model.layers.0", "transformer.h.0"):
            for e in range(E):
                tensors[f"{base}.mlp.experts.{e}.up_proj.weight"] = _mat(20 + e, (C, H))
                tensors[f"{base}.mlp.experts.{e}.down_proj.weight"] = _mat(30 + e, (H, C))
            tensors[f"{base}.mlp.gate.weight"] = _mat(40, (E, H))
        dst = self.p("mixed")
        os.makedirs(dst)
        with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        st_io.write_file(os.path.join(dst, "model.safetensors"), tensors)
        return dst

    def test_scan_rejects_mixed_namespaces(self):
        dst = self._mixed_dir()
        with self.assertRaises(layers.LayerError) as cm:
            verify.verify_dir(dst)
        msg = str(cm.exception)
        self.assertIn("mixed layer namespaces", msg)
        self.assertIn("model.layers.N", msg)
        self.assertIn("transformer.h.N", msg)
        self.assertIn("Refusing to parse only part of the model", msg)

    def test_cli_reports_the_namespaces(self):
        dst = self._mixed_dir()
        rc, _out, err = _run(["verify", "--dir", dst])
        self.assertEqual(rc, 2)
        self.assertIn("mixed layer namespaces", err)
        self.assertIn("transformer.h.N", err)


class TestEncoderDecoderT5(BaseCase):
    def _t5_pair(self):
        cfg = _cfg("t5", hidden_act="gelu_new", num_hidden_layers=2)
        tensors = {
            "encoder.block.0.layer.0.DenseReluDense.wi_0.weight": _mat(51, (H, I)),
            "encoder.block.0.layer.0.DenseReluDense.wi_1.weight": _mat(52, (H, I)),
            "encoder.block.0.layer.0.DenseReluDense.wo.weight": _mat(53, (I, H)),
            "decoder.block.0.layer.0.DenseReluDense.wi_0.weight": _mat(61, (H, I)),
            "decoder.block.0.layer.0.DenseReluDense.wi_1.weight": _mat(62, (H, I)),
            "decoder.block.0.layer.0.DenseReluDense.wo.weight": _mat(63, (I, H)),
        }
        src, out = self.p("t5pair_src"), self.p("t5pair_moe")
        _write_src(src, cfg, tensors)
        surgery.convert(src, out, experts=E, top_k=K, log=lambda *a: None)
        return src, out

    def test_layer_indices_do_not_collide(self):
        src, out = self._t5_pair()

        # archmap (conversion) and layers (analysis) agree on the ids
        files, ordered, shards = surgery.discover(src)
        adapter = archmap.detect([n for f in files for n in ordered[f]]).adapter
        src_layers = archmap.scan(files, ordered, shards, adapter)
        self.assertEqual(sorted(src_layers), [0, 1])

        table = layers.scan_dir(out)[0]
        self.assertEqual(sorted(table), [0, 1])
        self.assertEqual(table[0].base, "encoder.block.0.layer.0")
        self.assertEqual(table[1].base, "decoder.block.0.layer.0")
        # both blocks are index 0 in their own namespace; the layer id differs
        self.assertEqual(table[0].key.index, 0)
        self.assertEqual(table[1].key.index, 0)
        self.assertEqual([g.key.part for g in (table[0], table[1])],
                         ["encoder", "decoder"])

        self.assertEqual(auto_mod.discover_layers(out), [0, 1])
        self.assertEqual(sorted(place.discover_expert_tensors(out)), [0, 1])

        b0 = oracle.load_layer(out, 0)
        b1 = oracle.load_layer(out, 1)
        self.assertEqual((b0.E, b0.I, b0.H), (E, I, H))
        self.assertFalse(np.array_equal(b0.experts[0]["up_proj.weight"],
                                        b1.experts[0]["up_proj.weight"]),
                         "encoder and decoder must not read the same tensors")

        rep = verify.verify_dir(out)
        self.assertTrue(rep.ok, rep.problems)
        self.assertEqual(rep.info["layer_indices"], [0, 1])

        rc, text, err = _run(["oracle", "--dir", out, "--layer", "1",
                              "-k", "1", "--tokens", "8", "--seed", "0"])
        self.assertEqual(rc, 0, err)
        self.assertIn("layer 1", text)

    def test_auto_covers_both_namespaces(self):
        _src, out = self._t5_pair()
        plan = self.p("t5_pair_plan.json")
        rc, _text, err = _run([
            "auto", "--dir", out, "--budget-bytes", "40000", "--top-k", "1",
            "--allow-synthetic", "--tokens", "8", "--plan-out", plan,
        ])
        self.assertEqual(rc, 0, err)
        with open(plan, encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual([l["layer"] for l in payload["layers"]], [0, 1])


class TestSharedDownBias(BaseCase):
    """Real GPT-2 has c_fc/c_proj biases; the shared down bias is not a leftover."""

    def test_gpt2_biases(self):
        cfg = _cfg("gpt2", hidden_act="gelu_new")
        tensors = {
            "transformer.h.0.mlp.c_fc.weight": _mat(71, (H, I)),
            "transformer.h.0.mlp.c_fc.bias": _mat(72, (I,), scale=0.01),
            "transformer.h.0.mlp.c_proj.weight": _mat(73, (I, H)),
            "transformer.h.0.mlp.c_proj.bias": _mat(74, (H,), scale=0.01),
        }
        src, out = self.p("gpt2_bias_src"), self.p("gpt2_bias_moe")
        _write_src(src, cfg, tensors)
        surgery.convert(src, out, experts=E, top_k=K, log=lambda *a: None)

        rep = verify.verify_dir(out)
        self.assertTrue(rep.ok, rep.problems)

        bundle = oracle.load_layer(out, 0)
        np.testing.assert_array_equal(bundle.dense["down_proj.bias"],
                                      tensors["transformer.h.0.mlp.c_proj.bias"])
        up_bias = np.concatenate(
            [bundle.experts[e]["up_proj.bias"] for e in range(E)])
        np.testing.assert_array_equal(up_bias, tensors["transformer.h.0.mlp.c_fc.bias"])

        rc, text, err = _run(["oracle", "--dir", out, "--layer", "0",
                              "-k", "1", "--tokens", "8"])
        self.assertEqual(rc, 0, err)


class TestLlamaPlanRegression(unittest.TestCase):
    """The llama example plan JSON must stay byte-identical to the old output."""

    def test_allocate_plan_bytes_unchanged(self):
        ex = _ROOT / "examples" / "tiny_moe"
        fixture = _ROOT / "tests" / "fixtures" / "llama_tiny_allocate_plan.json"
        if not ex.is_dir() or not fixture.is_file():
            self.skipTest("examples/tiny_moe or the plan fixture is missing")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "plan.json")
            rc, text, err = _run([
                "allocate", "--dir", str(ex), "-k", "2", "--budget-bytes", "40000",
                "--tokens", "32", "--seed", "0", "--plan-out", out,
            ])
            self.assertEqual(rc, 0, err)
            with open(out, "rb") as f:
                got = f.read()
        self.assertEqual(got, fixture.read_bytes(),
                         "llama example plan JSON changed; the base-agnostic "
                         "rewiring must not alter output for model.layers.N")


if __name__ == "__main__":
    unittest.main(verbosity=2)

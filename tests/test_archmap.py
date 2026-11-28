"""Architecture-adapter tests: detection + numeric preservation of the dense FFN.

The important assertion is not "convert did not raise" but that the converted
MoE with k = E and a ones-router reproduces the *original* dense FFN computed
under the original architecture's semantics (Conv1D layout, fused gate_up,
transposed T5/BERT projections, ...).  Every adapted family is checked at
max abs diff < 1e-5.

Run:  python -m unittest discover -s tools/dense2moe/tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

os.environ.setdefault("DENSE2MOE_QUIET", "1")

from dense2moe import archmap, refmlp, st_io, surgery  # noqa: E402
from dense2moe.__main__ import main as cli_main  # noqa: E402

H, I, E, V = 48, 192, 4, 64


def _rng(shape, scale=0.05, seed=0):
    return np.random.default_rng(seed).normal(0, scale, size=shape).astype(np.float32)


def _cfg(model_type, act, **over):
    cfg = {
        "model_type": model_type,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": V,
        "hidden_act": act,
    }
    cfg.update(over)
    return cfg


# --------------------------------------------------------------------------- #
# synthetic checkpoints in each original layout
# --------------------------------------------------------------------------- #

class Case:
    def __init__(self, name, expect, cfg, tensors, base, gate, act, ref):
        self.name = name
        self.expect = expect
        self.cfg = cfg
        self.tensors = tensors
        self.base = base
        self.gate = gate
        self.act = act
        self.ref = ref       # (tensors, h) -> dense FFN under original semantics


def case_llama():
    t = {
        "model.layers.0.mlp.gate_proj.weight": _rng((I, H), seed=1),
        "model.layers.0.mlp.up_proj.weight": _rng((I, H), seed=2),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I), seed=3),
        "model.embed_tokens.weight": _rng((V, H), seed=4),
    }

    def ref(t, h):
        return refmlp.mlp_forward({
            "gate_proj.weight": t["model.layers.0.mlp.gate_proj.weight"],
            "up_proj.weight": t["model.layers.0.mlp.up_proj.weight"],
            "down_proj.weight": t["model.layers.0.mlp.down_proj.weight"],
        }, h, "silu")

    return Case("llama swiglu", "llama", _cfg("llama", "silu"), t,
                "model.layers.0", True, "silu", ref)


def case_updown():
    t = {
        "model.layers.0.mlp.up_proj.weight": _rng((I, H), seed=11),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I), seed=12),
        "model.layers.0.mlp.down_proj.bias": _rng((H,), 0.01, seed=13),
        "model.embed_tokens.weight": _rng((V, H), seed=14),
    }

    def ref(t, h):
        return refmlp.mlp_forward({
            "up_proj.weight": t["model.layers.0.mlp.up_proj.weight"],
            "down_proj.weight": t["model.layers.0.mlp.down_proj.weight"],
            "down_proj.bias": t["model.layers.0.mlp.down_proj.bias"],
        }, h, "gelu", gate=False)

    return Case("up+down plain gelu", "updown", _cfg("gpt_neox", "gelu"), t,
                "model.layers.0", False, "gelu", ref)


def case_gemma():
    t = {
        "model.layers.0.mlp.gate_proj.weight": _rng((I, H), seed=21),
        "model.layers.0.mlp.up_proj.weight": _rng((I, H), seed=22),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I), seed=23),
    }

    def ref(t, h):
        return refmlp.mlp_forward({
            "gate_proj.weight": t["model.layers.0.mlp.gate_proj.weight"],
            "up_proj.weight": t["model.layers.0.mlp.up_proj.weight"],
            "down_proj.weight": t["model.layers.0.mlp.down_proj.weight"],
        }, h, "gelu_pytorch_tanh")

    return Case("gemma2 gelu_tanh", "llama", _cfg("gemma2", "gelu_pytorch_tanh"), t,
                "model.layers.0", True, "gelu_pytorch_tanh", ref)


def case_phi3():
    gate = _rng((I, H), seed=31)
    up = _rng((I, H), seed=32)
    gb = _rng((I,), 0.01, seed=33)
    ub = _rng((I,), 0.01, seed=34)
    db = _rng((H,), 0.01, seed=35)
    t = {
        "model.layers.0.mlp.gate_up_proj.weight": np.vstack([gate, up]),
        "model.layers.0.mlp.gate_up_proj.bias": np.concatenate([gb, ub]),
        "model.layers.0.mlp.down_proj.weight": _rng((H, I), seed=36),
        "model.layers.0.mlp.down_proj.bias": db,
    }

    def ref(t, h):
        gu = t["model.layers.0.mlp.gate_up_proj.weight"]
        gub = t["model.layers.0.mlp.gate_up_proj.bias"]
        return refmlp.mlp_forward({
            "gate_proj.weight": gu[:I],
            "gate_proj.bias": gub[:I],
            "up_proj.weight": gu[I:],
            "up_proj.bias": gub[I:],
            "down_proj.weight": t["model.layers.0.mlp.down_proj.weight"],
            "down_proj.bias": t["model.layers.0.mlp.down_proj.bias"],
        }, h, "silu")

    return Case("phi3 fused gate_up", "phi3", _cfg("phi3", "silu"), t,
                "model.layers.0", True, "silu", ref)


def case_gpt2():
    t = {
        "transformer.h.0.mlp.c_fc.weight": _rng((H, I), seed=41),    # Conv1D [in,out]
        "transformer.h.0.mlp.c_fc.bias": _rng((I,), 0.01, seed=42),
        "transformer.h.0.mlp.c_proj.weight": _rng((I, H), seed=43),
        "transformer.h.0.mlp.c_proj.bias": _rng((H,), 0.01, seed=44),
        "transformer.wte.weight": _rng((V, H), seed=45),
    }

    def ref(t, h):
        x = h @ t["transformer.h.0.mlp.c_fc.weight"] + t["transformer.h.0.mlp.c_fc.bias"]
        x = refmlp.activate(x, "gelu_new")
        return x @ t["transformer.h.0.mlp.c_proj.weight"] + \
            t["transformer.h.0.mlp.c_proj.bias"]

    return Case("gpt2 Conv1D", "gpt2", _cfg("gpt2", "gelu_new"), t,
                "transformer.h.0", False, "gelu_new", ref)


def case_falcon():
    t = {
        "transformer.h.0.mlp.dense_h_to_4h.weight": _rng((H, I), seed=51),
        "transformer.h.0.mlp.dense_h_to_4h.bias": _rng((I,), 0.01, seed=52),
        "transformer.h.0.mlp.dense_4h_to_h.weight": _rng((I, H), seed=53),
        "transformer.h.0.mlp.dense_4h_to_h.bias": _rng((H,), 0.01, seed=54),
    }

    def ref(t, h):
        x = h @ t["transformer.h.0.mlp.dense_h_to_4h.weight"] + \
            t["transformer.h.0.mlp.dense_h_to_4h.bias"]
        x = refmlp.activate(x, "gelu")
        return x @ t["transformer.h.0.mlp.dense_4h_to_h.weight"] + \
            t["transformer.h.0.mlp.dense_4h_to_h.bias"]

    return Case("falcon/bloom", "falcon", _cfg("falcon", "gelu"), t,
                "transformer.h.0", False, "gelu", ref)


def case_mpt():
    t = {
        "transformer.blocks.0.ffn.up_proj.weight": _rng((I, H), seed=61),
        "transformer.blocks.0.ffn.down_proj.weight": _rng((H, I), seed=62),
    }

    def ref(t, h):
        return refmlp.mlp_forward({
            "up_proj.weight": t["transformer.blocks.0.ffn.up_proj.weight"],
            "down_proj.weight": t["transformer.blocks.0.ffn.down_proj.weight"],
        }, h, "gelu", gate=False)

    return Case("mpt ffn alias", "mpt", _cfg("mpt", "gelu"), t,
                "transformer.blocks.0", False, "gelu", ref)


def case_bert():
    t = {
        "bert.encoder.layer.0.intermediate.dense.weight": _rng((H, I), seed=71),
        "bert.encoder.layer.0.intermediate.dense.bias": _rng((I,), 0.01, seed=72),
        "bert.encoder.layer.0.output.dense.weight": _rng((I, H), seed=73),
        "bert.encoder.layer.0.output.dense.bias": _rng((H,), 0.01, seed=74),
    }

    def ref(t, h):
        x = h @ t["bert.encoder.layer.0.intermediate.dense.weight"] + \
            t["bert.encoder.layer.0.intermediate.dense.bias"]
        x = refmlp.activate(x, "gelu")
        return x @ t["bert.encoder.layer.0.output.dense.weight"] + \
            t["bert.encoder.layer.0.output.dense.bias"]

    return Case("bert encoder", "bert", _cfg("bert", "gelu"), t,
                "bert.encoder.layer.0", False, "gelu", ref)


def case_t5():
    p = "encoder.block.0.layer.0.DenseReluDense"
    t = {
        f"{p}.wi_0.weight": _rng((H, I), seed=81),
        f"{p}.wi_0.bias": _rng((I,), 0.01, seed=82),
        f"{p}.wi_1.weight": _rng((H, I), seed=83),
        f"{p}.wi_1.bias": _rng((I,), 0.01, seed=84),
        f"{p}.wo.weight": _rng((I, H), seed=85),
        f"{p}.wo.bias": _rng((H,), 0.01, seed=86),
    }

    def ref(t, h):
        a = h @ t[f"{p}.wi_0.weight"] + t[f"{p}.wi_0.bias"]
        b = h @ t[f"{p}.wi_1.weight"] + t[f"{p}.wi_1.bias"]
        return (refmlp.activate(a, "gelu_new") * b) @ t[f"{p}.wo.weight"] + \
            t[f"{p}.wo.bias"]

    return Case("t5 gated gelu", "t5", _cfg("t5", "gelu_new"), t,
                "encoder.block.0.layer.0", True, "gelu_new", ref)


CASES = (case_llama, case_updown, case_gemma, case_phi3, case_gpt2, case_falcon,
         case_mpt, case_bert, case_t5)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def write_model(td, cfg, tensors):
    src = os.path.join(td, "src")
    os.makedirs(src, exist_ok=True)
    with open(os.path.join(src, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    st_io.write_file(os.path.join(src, "model.safetensors"), tensors)
    return src


def all_names(tensors):
    return list(tensors)


def load_experts(out_dir, base):
    files, ordered, shards = surgery.discover(out_dir)
    prefix = base + ".mlp.experts."
    found = {}
    for f in files:
        sh = shards[f]
        for name in ordered[f]:
            if not name.startswith(prefix):
                continue
            e, kind, param = name[len(prefix):].split(".")
            found.setdefault(int(e), {})[f"{kind}.{param}"] = sh.get(name)
    return [found[e] for e in sorted(found)]


def read_tensor(out_dir, name):
    files, ordered, shards = surgery.discover(out_dir)
    for f in files:
        if name in shards[f]:
            return shards[f].get(name)
    raise KeyError(name)


def sum_expert_outputs(experts, h, act, gate):
    y = None
    for w in experts:
        out = refmlp.mlp_forward(w, h, act=act, gate=gate)
        y = out if y is None else y + out
    return y


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #

class TestDetection(unittest.TestCase):
    def test_all_nine_conventions_detected_from_names(self):
        for factory in CASES:
            case = factory()
            with self.subTest(case.name):
                det = archmap.detect(all_names(case.tensors), case.cfg)
                self.assertEqual(det.adapter.name, case.expect)

    def test_incomplete_layer_fails_precisely(self):
        names = ["model.layers.0.mlp.down_proj.weight"]
        with self.assertRaises(archmap.DetectionError) as cm:
            archmap.detect(names)
        msg = str(cm.exception)
        self.assertIn("no complete MLP layer", msg)
        self.assertIn("missing stored tensor", msg)

    def test_two_incompatible_conventions_fail(self):
        names = [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "transformer.h.1.mlp.c_fc.weight",
            "transformer.h.1.mlp.c_proj.weight",
        ]
        with self.assertRaises(archmap.DetectionError) as cm:
            archmap.detect(names)
        msg = str(cm.exception)
        self.assertIn("inconsistent", msg)
        self.assertIn("llama", msg)
        self.assertIn("gpt2", msg)
        self.assertIn("layer(s)", msg)

    def test_unknown_arch_rejected(self):
        with self.assertRaises(archmap.DetectionError):
            archmap.convention("nope")

    def test_config_contradiction_tensor_names_win(self):
        case = case_llama()
        case.cfg["model_type"] = "gpt2"       # deliberately wrong
        with tempfile.TemporaryDirectory() as td:
            src = write_model(td, case.cfg, case.tensors)
            out = os.path.join(td, "out")
            res = surgery.convert(src, out, experts=E, top_k=E, router_mode="none")
            self.assertEqual(res.detected_arch, "llama")
            joined = " | ".join(res.warnings)
            self.assertIn("tensor names win", joined)
            self.assertIn("gpt2", joined)
            # and the numbers are still the llama FFN
            h = _rng((3, H), 0.3, seed=99)
            y = sum_expert_outputs(load_experts(out, case.base), h, "silu", True)
            self.assertLess(refmlp.max_abs(y, case.ref(case.tensors, h)), 1e-5)


class TestNumericPreservation(unittest.TestCase):
    """k=E, ones-router: sum of experts must equal the original dense FFN."""

    def test_every_family_roundtrips_within_1e_5(self):
        for factory in CASES:
            case = factory()
            with self.subTest(case.name):
                with tempfile.TemporaryDirectory() as td:
                    src = write_model(td, case.cfg, case.tensors)
                    out = os.path.join(td, "out")
                    logs = []
                    res = surgery.convert(src, out, experts=E, top_k=E,
                                          router_mode="none", log=logs.append)
                    self.assertEqual(res.detected_arch, case.expect)
                    self.assertTrue(any(f"arch: {case.expect}" in line for line in logs),
                                    f"detected convention not logged: {logs}")

                    experts = load_experts(out, case.base)
                    self.assertEqual(len(experts), E)

                    h = _rng((5, H), 0.4, seed=100)
                    y = sum_expert_outputs(experts, h, case.act, case.gate)
                    # shared down bias is written once
                    db = "{}.mlp.down_proj.bias".format(case.base)
                    try:
                        y = y + np.asarray(read_tensor(out, db), dtype=np.float64)
                    except KeyError:
                        pass

                    want = case.ref(case.tensors, h)
                    diff = refmlp.max_abs(y, want)
                    self.assertLess(diff, 1e-5,
                                    f"{case.name}: max abs diff {diff:.3e}")

                    with open(os.path.join(out, "config.json"), encoding="utf-8") as fh:
                        cfg_out = json.load(fh)
                    self.assertEqual(cfg_out["dense2moe"]["source_mlp_convention"],
                                     case.expect)
                    self.assertEqual(cfg_out["intermediate_size"], I // E)
                    self.assertEqual(cfg_out["architectures"], ["MixtralForCausalLM"])

    def test_transforms_are_exact_transpose_or_split(self):
        # gpt2: canonical up/down must be exact transposes, nothing else
        case = case_gpt2()
        with tempfile.TemporaryDirectory() as td:
            src = write_model(td, case.cfg, case.tensors)
            files, ordered, shards = surgery.discover(src)
            adapter = archmap.convention("gpt2")
            layers = archmap.scan(files, ordered, shards, adapter)
            info = layers[0]
            can = archmap.canonical_layer(info, shards, adapter)
            np.testing.assert_array_equal(
                can["up_proj.weight"],
                case.tensors["transformer.h.0.mlp.c_fc.weight"].T)
            np.testing.assert_array_equal(
                can["down_proj.weight"],
                case.tensors["transformer.h.0.mlp.c_proj.weight"].T)
            np.testing.assert_array_equal(
                can["up_proj.bias"], case.tensors["transformer.h.0.mlp.c_fc.bias"])

        # phi3: the split halves concatenate back to the fused tensor
        case = case_phi3()
        with tempfile.TemporaryDirectory() as td:
            src = write_model(td, case.cfg, case.tensors)
            files, ordered, shards = surgery.discover(src)
            adapter = archmap.convention("phi3")
            info = archmap.scan(files, ordered, shards, adapter)[0]
            can = archmap.canonical_layer(info, shards, adapter)
            fused = case.tensors["model.layers.0.mlp.gate_up_proj.weight"]
            np.testing.assert_array_equal(
                np.vstack([can["gate_proj.weight"], can["up_proj.weight"]]), fused)
            fused_b = case.tensors["model.layers.0.mlp.gate_up_proj.bias"]
            np.testing.assert_array_equal(
                np.concatenate([can["gate_proj.bias"], can["up_proj.bias"]]), fused_b)


class TestArchFlag(unittest.TestCase):
    def test_forced_arch_and_auto_default(self):
        case = case_gpt2()
        with tempfile.TemporaryDirectory() as td:
            src = write_model(td, case.cfg, case.tensors)
            out = os.path.join(td, "forced")
            res = surgery.convert(src, out, experts=E, top_k=E, router_mode="none",
                                  arch="gpt2")
            self.assertEqual(res.detected_arch, "gpt2")
            with self.assertRaises(surgery.ConversionError):
                surgery.convert(src, os.path.join(td, "wrong"), experts=E, top_k=E,
                                arch="llama")
            with self.assertRaises(surgery.ConversionError):
                surgery.convert(src, os.path.join(td, "bogus"), experts=E, top_k=E,
                                arch="bogus")

    def test_cli_auto_and_out_arch(self):
        case = case_gpt2()
        with tempfile.TemporaryDirectory() as td:
            src = write_model(td, case.cfg, case.tensors)
            out = os.path.join(td, "cli")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc = cli_main(["convert", "--src", src, "--out", out,
                               "-E", str(E), "-k", str(E), "--router-mode", "none",
                               "--out-arch", "MixtralForCausalLM"])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("source MLP arch    gpt2", buf.getvalue())
            with open(os.path.join(out, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            self.assertEqual(cfg["architectures"], ["MixtralForCausalLM"])
            self.assertEqual(cfg["dense2moe"]["source_mlp_convention"], "gpt2")


class TestMixedCheckpointConversion(unittest.TestCase):
    def test_convert_reports_both_conventions(self):
        case = case_llama()
        t = dict(case.tensors)
        t["transformer.h.1.mlp.c_fc.weight"] = _rng((H, I), seed=201)
        t["transformer.h.1.mlp.c_proj.weight"] = _rng((I, H), seed=202)
        with tempfile.TemporaryDirectory() as td:
            src = write_model(td, case.cfg, t)
            with self.assertRaises(surgery.ConversionError) as cm:
                surgery.convert(src, os.path.join(td, "out"), experts=E, top_k=E)
            msg = str(cm.exception)
            self.assertIn("llama", msg)
            self.assertIn("gpt2", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)

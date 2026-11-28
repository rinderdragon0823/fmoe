"""Tests for the per-expert -> tensor-level quantisation bridge."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

from dense2moe import quant_plan  # noqa: E402


def _plan_one_layer(rows):
    return {"layer": 0, "E": len(rows), "k": 2,
            "rows": [{"expert": e, "bits": b} for e, b in rows]}


class TestLoadPlan(unittest.TestCase):
    def _write(self, obj):
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        self.addCleanup(os.remove, path)
        return path

    def test_single_layer(self):
        path = self._write(_plan_one_layer([(0, 3), (1, 2)]))
        self.assertEqual(quant_plan.load_plan(path), {0: {0: 3, 1: 2}})

    def test_layers_wrapper(self):
        obj = {"layers": [_plan_one_layer([(0, 4)]),
                          {"layer": 1, "rows": [{"expert": 0, "bits": 6}]}]}
        path = self._write(obj)
        self.assertEqual(quant_plan.load_plan(path), {0: {0: 4}, 1: {0: 6}})

    def test_dropped_expert_is_rejected(self):
        obj = _plan_one_layer([(0, 4)])
        obj["rows"][0]["dropped"] = True
        with self.assertRaises(ValueError):
            quant_plan.load_plan(self._write(obj))

    def test_empty_plan_is_rejected(self):
        with self.assertRaises(ValueError):
            quant_plan.load_plan(self._write({"layer": 0, "rows": []}))


class TestPolicy(unittest.TestCase):
    table = {0: {0: 2, 1: 6, 2: 4}, 1: {0: 4, 1: 4}}

    def test_max_never_starves(self):
        choices = quant_plan.choose(self.table, "max")
        self.assertEqual([c.chosen_bits for c in choices], [6, 4])
        self.assertTrue(all(not c.starved for c in choices))

    def test_min_starves_and_warns(self):
        choices = quant_plan.choose(self.table, "min")
        self.assertEqual(choices[0].chosen_bits, 2)
        self.assertEqual(sorted(choices[0].starved), [1, 2])
        self.assertTrue(quant_plan.warn_lines(choices))

    def test_mean_rounds_up(self):
        choices = quant_plan.choose(self.table, "mean")
        # (2+6+4)/3 = 4.0 -> 4 bits
        self.assertEqual(choices[0].chosen_bits, 4)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            quant_plan.choose(self.table, "median")

    def test_all_widths_map_to_a_real_ggml_type(self):
        for bits in (2, 3, 4, 5, 6, 8):
            self.assertIn(bits, quant_plan.BIT_TO_TYPE)


class TestArgs(unittest.TestCase):
    def test_three_tensors_per_layer(self):
        choices = quant_plan.choose({3: {0: 4}}, "max")
        args = quant_plan.build_args(choices)
        names = [args[i + 1] for i in range(0, len(args), 2)]
        self.assertEqual(len(names), 3)
        self.assertTrue(all(n.startswith("blk.3.ffn_") for n in names))
        self.assertTrue(all(n.endswith("_exps.weight=Q4_K_M") for n in names))

    def test_dense_type_adds_attention_and_embedding(self):
        choices = quant_plan.choose({0: {0: 2}}, "max")
        args = quant_plan.build_args(choices, dense_type="Q8_0")
        joined = " ".join(args)
        self.assertIn("attn_q=Q8_0", joined)
        self.assertIn("token_embd=Q8_0", joined)
        self.assertIn("ffn_gate_exps.weight=Q2_K", joined)

    def test_args_are_pairs(self):
        args = quant_plan.build_args(quant_plan.choose({0: {0: 4}}, "max"))
        self.assertEqual(len(args) % 2, 0)
        self.assertTrue(all(args[i] == "--tensor-type" for i in range(0, len(args), 2)))


class TestEstimate(unittest.TestCase):
    def test_more_bits_means_more_bytes(self):
        low = quant_plan.estimate_bytes(quant_plan.choose({0: {0: 2}}, "max"), 1_000_000)
        high = quant_plan.estimate_bytes(quant_plan.choose({0: {0: 8}}, "max"), 1_000_000)
        self.assertLess(low["experts"], high["experts"])

    def test_dense_part_is_added(self):
        c = quant_plan.choose({0: {0: 4}}, "max")
        r = quant_plan.estimate_bytes(c, 1_000_000, dense_params=1_000_000)
        self.assertGreater(r["total"], r["experts"])


class TestCli(unittest.TestCase):
    def test_print_cmd(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "plan.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_plan_one_layer([(0, 4)]), f)
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = quant_plan.main(["--plan", path, "--print-cmd"])
            out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("llama-quantize", out)
        self.assertIn("ffn_gate_exps.weight=Q4_K_M", out)


if __name__ == "__main__":
    unittest.main()

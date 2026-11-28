"""Tests for the place-plan -> llama.cpp flags bridge."""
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

from dense2moe import runplan  # noqa: E402


def _place(layers):
    """layers: list of (layer_index, [(tier, bytes), ...])"""
    return {"layers": [
        {"layer": li, "experts": [
            {"expert": e, "tier": t, "bytes": b, "freq": 0.1, "bits": 4}
            for e, (t, b) in enumerate(exps)]}
        for li, exps in layers]}


class TestCollapse(unittest.TestCase):
    def test_all_vram_stays_on_gpu(self):
        moves = runplan.collapse(_place([(0, [("vram", 100), ("vram", 100)])]))
        self.assertFalse(moves[0].to_host)
        self.assertEqual(moves[0].host_experts, 0)

    def test_majority_host_moves_layer(self):
        moves = runplan.collapse(_place([(1, [("ram", 100), ("ram", 100), ("vram", 50)])]))
        self.assertTrue(moves[0].to_host)
        self.assertEqual(moves[0].host_experts, 2)

    def test_byte_weighted_not_count_weighted(self):
        moves = runplan.collapse(_place([(0, [("ram", 900), ("vram", 100)])]))
        self.assertTrue(moves[0].to_host)  # 90% of bytes are host

    def test_empty_experts_is_safe(self):
        moves = runplan.collapse(_place([(0, [])]))
        self.assertEqual(moves[0].experts, 0)
        self.assertFalse(moves[0].to_host)

    def test_sorted_by_layer(self):
        moves = runplan.collapse(_place([(5, [("vram", 10)]), (1, [("vram", 10)])]))
        self.assertEqual([m.layer for m in moves], [1, 5])


class TestLoss(unittest.TestCase):
    def test_reports_mixed_layers(self):
        raw = _place([(0, [("vram", 100), ("ram", 100)]),
                      (1, [("ram", 100), ("ram", 100)])])
        loss = runplan.loss_report(runplan.collapse(raw))
        self.assertEqual(loss["n_mixed"], 1)
        self.assertEqual(loss["mixed_layers"], [0])
        self.assertEqual(loss["planned_host_experts"], 3)


class TestFlags(unittest.TestCase):
    def test_prefix_uses_n_cpu_moe(self):
        raw = _place([(0, [("ram", 10), ("ram", 10)]),
                      (1, [("ram", 10), ("ram", 10)]),
                      (2, [("vram", 10), ("vram", 10)])])
        flags = runplan.build_flags(runplan.collapse(raw))
        self.assertIn("--n-cpu-moe", flags)
        self.assertEqual(flags[flags.index("--n-cpu-moe") + 1], "2")
        self.assertNotIn("-ot", flags)

    def test_non_prefix_uses_ot(self):
        raw = _place([(0, [("vram", 10)]), (1, [("ram", 10)]), (2, [("vram", 10)])])
        flags = runplan.build_flags(runplan.collapse(raw))
        self.assertNotIn("--n-cpu-moe", flags)
        vals = [flags[i + 1] for i, f in enumerate(flags) if f == "-ot"]
        self.assertEqual(vals, ["blk.1.ffn_.*_exps=CPU"])

    def test_all_gpu_emits_no_cpu_flags(self):
        flags = runplan.build_flags(runplan.collapse(_place([(0, [("vram", 10)])])))
        self.assertNotIn("-ot", flags)
        self.assertNotIn("--n-cpu-moe", flags)
        self.assertEqual(flags[:2], ["-ngl", "99"])

    def test_ctx_and_threads(self):
        flags = runplan.build_flags(runplan.collapse(_place([(0, [("vram", 1)])])),
                                    ctx=4096, threads=12)
        self.assertEqual(flags[flags.index("-c") + 1], "4096")
        self.assertEqual(flags[flags.index("-t") + 1], "12")


class TestCommand(unittest.TestCase):
    def test_command_merges_ot(self):
        raw = _place([(0, [("vram", 10)]), (1, [("ram", 10)]), (2, [("vram", 10)])])
        cmd = runplan.build_command("model.gguf", runplan.collapse(raw))
        self.assertTrue(cmd.startswith("llama-cli"))
        self.assertIn("-m model.gguf", cmd)
        self.assertIn("blk.1.ffn_.*_exps=CPU", cmd)
        self.assertEqual(cmd.count("-ot"), 1)

    def test_command_quotes_paths_with_spaces(self):
        cmd = runplan.build_command("C:/my models/m.gguf",
                                    runplan.collapse(_place([(0, [("vram", 1)])])))
        self.assertIn('"C:/my models/m.gguf"', cmd)


class TestLoad(unittest.TestCase):
    def test_rejects_wrong_shape(self):
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        self.addCleanup(os.remove, path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"totals": {}}, f)
        with self.assertRaises(ValueError):
            runplan.load_place(path)

    def test_roundtrip(self):
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        self.addCleanup(os.remove, path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_place([(0, [("ram", 5)])]), f)
        raw = runplan.load_place(path)
        self.assertEqual(raw["layers"][0]["layer"], 0)


if __name__ == "__main__":
    unittest.main()

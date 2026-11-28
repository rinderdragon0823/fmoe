"""A custom co-activation order must survive convert -> collapse exactly."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

from dense2moe import hf_native, st_io, surgery  # noqa: E402

SRC = _ROOT / "examples" / "tiny"


def _read_all(path):
    from dense2moe import surgery as S
    files, ordered, shards = S.discover(str(path))
    out = {}
    for f in files:
        sh = shards[f]
        for n in ordered[f]:
            out[n] = np.asarray(sh.get(n))
    return out


class TestCustomGroupOrder(unittest.TestCase):
    def test_custom_permutation_roundtrips(self):
        if not SRC.is_dir():
            self.skipTest("examples/tiny missing")
        with tempfile.TemporaryDirectory() as td:
            moe = os.path.join(td, "moe")
            dense = os.path.join(td, "dense")

            # a deliberately scrambled order per layer
            orders = {}
            for layer in range(2):
                perm = np.arange(256, dtype=np.int64)
                orders[layer] = perm[::-1].copy()

            surgery.convert(str(SRC), moe, experts=2, top_k=2,
                            group_order=orders, log=lambda *a: None)
            hf_native.export_dir(moe, dense, force=True)

            before = _read_all(SRC)
            after = _read_all(dense)
            mlp = [n for n in before if ".mlp." in n and n.endswith(".weight")]
            self.assertTrue(mlp, "no MLP tensors found")
            worst = 0.0
            for n in mlp:
                self.assertIn(n, after, f"{n} missing after collapse")
                a, b = before[n], after[n]
                self.assertEqual(a.shape, b.shape, n)
                worst = max(worst, float(np.max(np.abs(a - b))))
            self.assertLess(worst, 1e-6, f"worst diff {worst}")

    def test_bad_permutation_is_rejected(self):
        if not SRC.is_dir():
            self.skipTest("examples/tiny missing")
        with tempfile.TemporaryDirectory() as td:
            moe = os.path.join(td, "moe")
            bad = {0: np.arange(10, dtype=np.int64), 1: np.arange(256, dtype=np.int64)}
            with self.assertRaises(Exception):
                surgery.convert(str(SRC), moe, experts=2, top_k=2,
                                group_order=bad, log=lambda *a: None)


if __name__ == "__main__":
    unittest.main()

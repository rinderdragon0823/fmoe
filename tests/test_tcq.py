"""Tests for the TCQ codec."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

from dense2moe import tcq  # noqa: E402


def _int_blocks(blocks, bits):
    q = 2 ** bits
    lo = blocks.min(axis=1, keepdims=True)
    hi = blocks.max(axis=1, keepdims=True)
    s = (hi - lo) / (q - 1)
    s[s <= 0] = 1.0
    return lo + np.round((blocks - lo) / s) * s


class TestFormat(unittest.TestCase):
    def test_block_bytes(self):
        self.assertEqual(tcq.block_bytes(5), 22)
        self.assertEqual(tcq.block_bytes(4), 18)
        self.assertAlmostEqual(tcq.bits_per_weight(5), 22 * 8 / 128)

    def test_k_must_divide_15(self):
        values = tcq._precompute(tcq.random_codebook(seed=1))
        w = np.zeros(128, dtype=np.float32)
        for k in (2, 4, 6, 7):
            with self.assertRaises(ValueError):
                tcq.encode_block(w, values, k)
        for k in (1, 3, 5, 15):
            d, qs = tcq.encode_block(w, values, k)
            self.assertEqual(len(qs), 4 * k)

    def test_codebook_is_deterministic(self):
        a = tcq.random_codebook(seed=3)
        b = tcq.random_codebook(seed=3)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.shape, (2048, 2))

    def test_state_values_shape(self):
        cb = tcq.random_codebook(seed=0)
        vals = tcq.state_values(cb, np.array([0, 1, 12345]))
        self.assertEqual(vals.shape, (3, 4))
        self.assertTrue(np.all(np.isfinite(vals)))


class TestStream(unittest.TestCase):
    def test_symbol_roundtrip(self):
        for k in (3, 5):
            syms = np.arange(32) % (1 << k)
            qs = tcq._pack_symbols(syms, k)
            self.assertEqual(len(qs), 4 * k)
            self.assertTrue(np.array_equal(tcq._unpack_symbols(qs, k), syms))

    def test_states_are_windows_of_the_stream(self):
        k = 15
        syms = np.arange(32, dtype=np.int64)
        qs = tcq._pack_symbols(syms, k)
        st = tcq.states_from_stream(qs, k)
        # state(t) is the window at bit (31-t)*k, i.e. symbol 31-t for k=15
        self.assertTrue(np.array_equal(st, syms[::-1]))


class TestCodec(unittest.TestCase):
    def setUp(self):
        self.cb = tcq.random_codebook(seed=0)
        self.values = tcq._precompute(self.cb)

    def test_roundtrip_error_is_finite_and_small(self):
        rng = np.random.default_rng(0)
        w = rng.normal(0, 0.02, size=128).astype(np.float32)
        d, qs = tcq.encode_block(w, self.values, 5)
        rec = tcq.decode_block(d, qs, self.values, 5)
        rel = float(np.linalg.norm(w - rec) / np.linalg.norm(w))
        self.assertLess(rel, 0.75)
        self.assertTrue(np.all(np.isfinite(rec)))

    def test_deterministic(self):
        rng = np.random.default_rng(1)
        w = rng.normal(0, 0.02, size=128).astype(np.float32)
        d1, q1 = tcq.encode_block(w, self.values, 5)
        d2, q2 = tcq.encode_block(w, self.values, 5)
        self.assertEqual(q1, q2)
        self.assertEqual(float(d1), float(d2))

    def test_beats_int2_per_byte(self):
        """The whole point: fewer bytes and lower error than 2-bit affine."""
        rng = np.random.default_rng(2)
        blocks = rng.normal(0, 0.02, size=(24, 128)).astype(np.float32)
        err_tcq = 0.0
        for b in blocks:
            d, qs = tcq.encode_block(b, self.values, 5, scale_iters=2)
            rec = tcq.decode_block(d, qs, self.values, 5)
            err_tcq += float(((b - rec) ** 2).sum())
        err_int2 = float(((blocks - _int_blocks(blocks, 2)) ** 2).sum())
        rel_tcq = np.sqrt(err_tcq / (blocks ** 2).sum())
        rel_int2 = np.sqrt(err_int2 / (blocks ** 2).sum())
        self.assertLess(rel_tcq, rel_int2)
        self.assertLess(tcq.bits_per_weight(5), 2.0)

    def test_zeros_are_safe(self):
        d, qs = tcq.encode_block(np.zeros(128, dtype=np.float32), self.values, 5)
        rec = tcq.decode_block(d, qs, self.values, 5)
        self.assertTrue(np.all(np.isfinite(rec)))

    def test_tensor_level_api(self):
        rng = np.random.default_rng(3)
        w = rng.normal(0, 0.02, size=(8, 128)).astype(np.float32)
        res = tcq.quantize_tensor(w, self.cb, 5, max_blocks=4)
        self.assertEqual(res.blocks, 4)
        self.assertAlmostEqual(res.bits_per_weight, 1.375)
        back = tcq.dequantize_tensor(res, self.cb, 5, (4, 128))
        self.assertEqual(back.shape, (4, 128))


class TestFit(unittest.TestCase):
    def test_codebook_size_is_fixed(self):
        with self.assertRaises(ValueError):
            tcq.fit_codebook(np.zeros(256), n_points=1024)

    def test_fit_returns_2048_points(self):
        rng = np.random.default_rng(4)
        w = rng.normal(0, 0.05, size=128 * 64).astype(np.float32)
        cb = tcq.fit_codebook(w, iters=2, batch=2000)
        self.assertEqual(cb.shape, (2048, 2))
        self.assertEqual(cb.dtype, np.float16)


if __name__ == "__main__":
    unittest.main()

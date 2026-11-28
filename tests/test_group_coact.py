"""Tests for co-activation neuron grouping."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

from dense2moe import group_coact as gc  # noqa: E402


def _silu(x):
    return x / (1.0 + np.exp(-x))


class TestActivations(unittest.TestCase):
    def test_shape_and_formula(self):
        rng = np.random.default_rng(0)
        H, I, N = 4, 6, 5
        gate = rng.normal(size=(I, H))
        up = rng.normal(size=(I, H))
        h = rng.normal(size=(N, H))
        A = gc.neuron_activations(gate, up, h)
        manual = _silu(h @ gate.T) * (h @ up.T)
        self.assertEqual(A.shape, (N, I))
        self.assertTrue(np.allclose(A, manual))

    def test_relu_activation_clamps(self):
        gate = np.array([[1.0, -1.0]])
        up = np.ones((1, 2))
        h = np.array([[1.0, 1.0]])
        A = gc.neuron_activations(gate, up, h, act="relu")
        self.assertEqual(A.shape, (1, 1))
        self.assertGreaterEqual(A[0, 0], 0.0)

    def test_unknown_activation(self):
        with self.assertRaises(ValueError):
            gc.neuron_activations(np.zeros((1, 1)), np.zeros((1, 1)),
                                  np.zeros((1, 1)), act="swish")


class TestNormalise(unittest.TestCase):
    def test_unit_columns(self):
        X = np.random.default_rng(1).normal(size=(10, 7)) * 1000
        Y = gc.normalise(X)
        self.assertTrue(np.allclose(np.linalg.norm(Y, axis=0), 1.0))

    def test_dead_neuron_survives(self):
        X = np.zeros((4, 3))
        Y = gc.normalise(X)
        self.assertTrue(np.all(np.isfinite(Y)))
        self.assertTrue(np.allclose(np.linalg.norm(Y, axis=0), 0.0))


class TestKmeans(unittest.TestCase):
    def test_recovers_separated_clusters(self):
        rng = np.random.default_rng(3)
        centres = np.array([[0, 0], [0, 20], [20, 0]], dtype=float)
        X = np.concatenate([c[:, None] + 0.3 * rng.normal(size=(2, 40))
                            for c in centres], axis=1)
        labels = gc.kmeans(X, 3, seed=0)
        self.assertEqual(len(labels), X.shape[1])
        # purity: each predicted cluster should be dominated by one true block
        true = np.repeat([0, 1, 2], 40)
        for j in range(3):
            members = true[labels == j]
            if len(members):
                self.assertGreater(np.bincount(members).max() / len(members), 0.9)

    def test_k_out_of_range(self):
        with self.assertRaises(ValueError):
            gc.kmeans(np.zeros((2, 3)), 0)
        with self.assertRaises(ValueError):
            gc.kmeans(np.zeros((2, 3)), 4)

    def test_deterministic(self):
        X = np.random.default_rng(5).normal(size=(6, 30))
        self.assertTrue(np.array_equal(gc.kmeans(X, 3, seed=7),
                                       gc.kmeans(X, 3, seed=7)))


class TestOrder(unittest.TestCase):
    def test_groups_by_label(self):
        labels = np.array([2, 0, 1, 0, 2])
        order = gc.order_from_labels(labels)
        self.assertEqual(list(labels[order]), [0, 0, 1, 2, 2])

    def test_split_sizes_sum(self):
        for n, e in [(256, 32), (13824, 32), (10, 3), (5, 8)]:
            sizes = gc.split_sizes(n, e)
            self.assertEqual(sum(sizes), n)
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_permutation_is_valid(self):
        A = np.random.default_rng(9).normal(size=(20, 64))
        order = gc.coact_order(A, 4, seed=0)
        self.assertEqual(sorted(order.tolist()), list(range(64)))

    def test_coact_is_deterministic(self):
        A = np.random.default_rng(11).normal(size=(15, 32))
        self.assertTrue(np.array_equal(gc.coact_order(A, 4, seed=1),
                                       gc.coact_order(A, 4, seed=1)))


class TestBalance(unittest.TestCase):
    def test_shares(self):
        bal = gc.cluster_balance(np.array([0, 0, 1, 2]))
        self.assertEqual(bal["clusters"], 3)
        self.assertAlmostEqual(bal["share_max"], 0.5)


if __name__ == "__main__":
    unittest.main()

"""Regression checks for supplied ranks, stopping rules and the fixed-rank RF benchmark."""

import unittest

import numpy as np

import table1
from src.competitors import FMS, GGD, RANSAC, RF


class CompetitorsTest(unittest.TestCase):
    def test_ransac_requires_strict_majority(self):
        # Every rank-one hypothesis contains exactly half the observations.
        X = np.repeat(np.eye(2), 5, axis=1)
        for consensus, expected in [(None, 7), (5, 7), (4, 1)]:
            with self.subTest(consensus=consensus):
                stats = {}
                basis, count, _ = RANSAC(
                    X, 1, T_max=7, threshold=table1.NOISELESS_ANGLE, consensus=consensus, seed=13, stats=stats
                )
                self.assertEqual(basis.shape, (2, 1))
                self.assertEqual(count, 5)
                self.assertEqual(stats["iterations"], expected)
                self.assertEqual(stats["cap_reached"], expected == 7)
                self.assertEqual(stats["sample_size_counts"], {1: expected})

    def test_dependent_columns_do_not_change_the_supplied_rank(self):
        X = np.eye(4)[:, [0] * 7 + [1]]
        stats = {}
        basis, count, _ = RANSAC(X, 2, T_max=10, seed=1, stats=stats)
        self.assertEqual(count, 8)
        self.assertEqual(stats["iterations"], 1)
        self.assertGreater(min(stats["sample_size_counts"]), 2)
        np.testing.assert_allclose(basis @ basis.T, np.diag([1, 1, 0, 0]), atol=1e-14)
        with self.assertRaisesRegex(ValueError, "do not span"):
            RANSAC(X, 3, seed=1)

    def test_rf_fixed_rank_requires_qualifying_support(self):
        X = np.ones((4, 10))
        basis, members, _ = RF(X, seed=11)
        self.assertEqual(basis.shape, (4, 1))
        np.testing.assert_array_equal(members, np.arange(10))
        stats = {}
        with self.assertRaises(RuntimeError):
            RF(X, 2, seed=11, num_iters=3, stats=stats)
        self.assertEqual(stats, dict(iterations=3, iteration_cap=3, cap_reached=True))

    def test_fms_and_ggd_preserve_an_exact_plane(self):
        X = np.eye(5)[:, :2] @ np.random.default_rng(9).normal(size=(2, 40))
        for method in (FMS, GGD):
            with self.subTest(method=method.__name__):
                stats = {}
                basis, _ = method(X, 2, seed=17, stats=stats, **table1.ITERATIVE[method.__name__])
                np.testing.assert_allclose(basis @ basis.T, np.diag([1, 1, 0, 0, 0]), atol=1e-12)
                self.assertEqual(stats["iterations"], 1)
                self.assertFalse(stats["cap_reached"])


if __name__ == "__main__":
    unittest.main()

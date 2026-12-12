"""Regression checks for the coarse median, spectral selection and sampling rules."""

from math import comb
import unittest

import numpy as np

from experiment_utils import clean_draw_chance, practical_trials
from src.ransac_plus import (
    InsufficientSamplesError,
    RANSAC_PLUS,
    _fine_basis,
    _noiseless_median_vote,
    coarse_stage,
    fine_threshold,
    sampling_budget,
)


class Draws:
    def __init__(self, indices):
        self.indices = iter(indices)

    def choice(self, n, size, replace):
        return np.asarray(next(self.indices))


class CoarseMedianTest(unittest.TestCase):
    def test_batch_size_is_distinct_from_rank_and_fallback(self):
        stats = {}
        basis = coarse_stage(np.ones((8, 30)), 0.0, seed=33, stats=stats)
        self.assertEqual(basis.shape[1], 1)
        self.assertEqual(stats, {"coarse_batches": [2], "ambient_fallback": False})
        basis = coarse_stage(np.eye(4), 0.0, seed=33, stats=stats)
        self.assertEqual(basis.shape[1], 4)
        self.assertEqual(stats, {"coarse_batches": [2], "ambient_fallback": True})

    def test_positive_residuals_in_last_coordinates_and_even_median(self):
        X = np.zeros((8, 7))
        X[0] = 1
        V = np.eye(8, 1)
        for n_held, nonzero, expected in [(4, 1, True), (4, 2, False), (5, 2, True), (5, 3, False)]:
            with self.subTest(n_held=n_held, nonzero=nonzero):
                held = np.arange(X.shape[1]) < n_held
                X[-1] = 0
                X[-1, :nonzero] = 1
                X[-1, ~held] = 100
                self.assertIs(
                    _noiseless_median_vote(X, V, held, np.linalg.norm(X, axis=0), 1e-12, 2), expected
                )
        X[-1] = 1e-12
        self.assertIsNone(_noiseless_median_vote(X, V, held, np.linalg.norm(X, axis=0), 1e-12, 2))

    def test_blocking_preserves_the_fit_and_random_draws(self):
        rng = np.random.default_rng(7188)
        directions = np.linalg.qr(rng.normal(size=(80, 4)))[0]
        X = directions[:, :3] @ rng.normal(size=(3, 90))
        X[:, :10] = directions[:, 3:] @ rng.normal(size=(1, 10))
        for dtype in (np.float32, np.float64):
            for trace in (0.0, 1e-4):
                with self.subTest(dtype=dtype, trace=trace):
                    seeds = [np.random.default_rng(924) for _ in range(2)]
                    opts = dict(C=0.96, batch_size=16, n_trials=40)
                    direct, rank, _ = RANSAC_PLUS(
                        X.astype(dtype), 0.1, trace, trace / 80, seed=seeds[0], **opts
                    )
                    blocked, other, _ = RANSAC_PLUS(
                        X.astype(dtype), 0.1, trace, trace / 80, seed=seeds[1], coarse_row_block=8, **opts
                    )
                    self.assertEqual(rank, other)
                    np.testing.assert_allclose(blocked @ blocked.T, direct @ direct.T, atol=1e-12)
                    self.assertEqual(seeds[0].bit_generator.state, seeds[1].bit_generator.state)


class SpectralSelectionTest(unittest.TestCase):
    @staticmethod
    def projector(data, candidates, threshold):
        basis = _fine_basis(
            np.asarray(data, dtype=float),
            len(candidates[0]),
            len(candidates),
            threshold,
            Draws(candidates),
            np.finfo(float).eps,
        )
        return basis @ basis.T

    def test_smallest_rank_uses_normalized_singular_values(self):
        data = [[2, 0], [0, 0.3]]
        # The second singular value is .3 / sqrt(2) after normalization.
        np.testing.assert_allclose(self.projector(data, [[0, 1]], 0.22), np.diag([1.0, 0.0]))
        np.testing.assert_allclose(self.projector(data, [[0, 1]], 0.20), np.eye(2))

    def test_lowest_next_singular_value_wins_at_fixed_rank(self):
        data = [[2, 0, 0.1, 0], [0, 0.2, 0, 2]]
        estimate = self.projector(data, [[0, 1], [2, 3]], 0.2)
        np.testing.assert_allclose(estimate, np.diag([0.0, 1.0]), atol=1e-12)

    def test_first_minimizer_wins_a_tie(self):
        data = [[1, 2, 0, 0], [0, 0, 1, 2]]
        for first, other, expected in [([0, 1], [2, 3], [1.0, 0.0]), ([2, 3], [0, 1], [0.0, 1.0])]:
            estimate = self.projector(data, [first, other], 0.0)
            np.testing.assert_allclose(estimate, np.diag(expected), atol=1e-12)

    def test_fine_threshold_uses_both_noise_summaries(self):
        self.assertEqual(fine_threshold(0.0, 0.0, 20), 0.0)
        self.assertAlmostEqual(fine_threshold(1.0, 0.01, 25), 0.1 * (1 + np.sqrt(0.3)) + 0.2)
        self.assertAlmostEqual(fine_threshold(1.0, 1.0, 25), np.sqrt(2))

    def test_fine_threshold_rejects_invalid_covariance_or_batch_size(self):
        for inputs in [(0.1, 1, 4), (np.nan, 0, 3), (1, -1, 2), (1, 1, 0), (1, 1, 2.5), (1, 1, True)]:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                fine_threshold(*inputs)


class SamplingTest(unittest.TestCase):
    def test_reported_budget_comes_from_the_actual_fit(self):
        X = np.ones((8, 2000))
        stats = {}
        for kwargs, expected in [
            ({}, (140, 68)),
            (dict(n_trials=11), (2, 11)),
            (dict(sampling_plan=lambda q: (q + 3, 7)), (4, 7)),
        ]:
            with self.subTest(budget=expected):
                RANSAC_PLUS(X, 0.01, 0, 0, seed=5, stats=stats, **kwargs)
                self.assertEqual(stats["coarse_batches"], [2])
                self.assertEqual(stats["coarse_rank"], 1)
                self.assertEqual((stats["batch_size"], stats["draws"]), expected)
        with self.assertRaises(InsufficientSamplesError):
            RANSAC_PLUS(X[:, :500], 0.2, 0, 0, seed=5, stats=stats)
        self.assertEqual(stats["coarse_rank"], 1)
        self.assertIsNone(stats["batch_size"])
        self.assertIsNone(stats["draws"])
        with self.assertRaises(InsufficientSamplesError):
            RANSAC_PLUS(np.eye(8)[:, :4], 0.0, 0, 0, seed=5, stats=stats)
        self.assertIsNone(stats["coarse_rank"])

    def test_formal_budget_in_the_supplement(self):
        for delta, expected in [(0.1, (120, 46)), (0.01, (140, 68)), (0.001, (159, 97))]:
            self.assertEqual(sampling_budget(2000, 32, 0.01, delta=delta), expected)
        with self.assertRaises(InsufficientSamplesError):
            sampling_budget(500, 1, 0.2)

    def test_practical_budget_is_minimal_unless_capped(self):
        draws = practical_trials(500, 50, 64, 10_000, delta=0.05)
        self.assertEqual(draws, 4157)
        self.assertLess(clean_draw_chance(500, 50, 64, draws - 1), 0.95)
        self.assertGreaterEqual(clean_draw_chance(500, 50, 64, draws), 0.95)
        self.assertEqual(practical_trials(500, 50, 64, 2000, delta=0.05), 2000)
        self.assertEqual(practical_trials(10, 0, 8, 20), 1)
        self.assertEqual(practical_trials(10, 4, 8, 20), 20)
        self.assertEqual(clean_draw_chance(10, 4, 8, 20), 0.0)

    def test_clean_probability_matches_sampling_without_replacement(self):
        for n, replaced, batch in [(9, 1, 2), (9, 3, 5), (500, 200, 31), (100, 40, 50)]:
            with self.subTest(n=n, replaced=replaced, batch=batch):
                p = comb(n - replaced, batch) / comb(n, batch)
                self.assertAlmostEqual(clean_draw_chance(n, replaced, batch, 1) / p, 1.0)
        self.assertEqual(clean_draw_chance(5, 0, 3, 0), 0.0)
        self.assertEqual(practical_trials(2, 1, 1, 20, delta=0.125), 3)
        self.assertEqual(practical_trials(500, 200, 31, 200_000), 200_000)
        for bad in [(0, 0, 1, 1), (4, 5, 1, 1), (4, -1, 1, 1), (4, 1, 0, 1), (4, 1, 5, 1), (4, 1, 2, 0)]:
            with self.subTest(inputs=bad), self.assertRaises(ValueError):
                practical_trials(*bad)


if __name__ == "__main__":
    unittest.main()

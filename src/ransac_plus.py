"""Two-stage RANSAC+ from Algorithms 2.1, 4.1, and 4.2 of the revised manuscript.

X has shape (ambient dimension, number of observations). Supply the trace and
spectral norm of the noise covariance, either known or estimated externally.
RANSAC_PLUS returns (orthonormal basis, estimated rank, elapsed seconds).
The second stage uses the spectral rule and threshold (4.6).
"""

from math import ceil, exp, floor, log, log1p, sqrt
from time import perf_counter

import numpy as np
from scipy import linalg

__all__ = ["RANSAC_PLUS", "coarse_stage", "sampling_budget", "fine_threshold", "InsufficientSamplesError"]


class InsufficientSamplesError(ValueError):
    """The available observations do not support the requested sampling rule."""


def _blocks(X):
    # Bound temporary ambient-space arrays when observations are video frames.
    width = max(1, 4_000_000 // X.shape[0])
    for start in range(0, X.shape[1], width):
        yield slice(start, min(start + width, X.shape[1]))


def _data(X):
    X = np.asarray(X)
    if X.ndim != 2 or min(X.shape) == 0 or X.dtype.kind not in "fiu":
        raise ValueError("X must be a nonempty real matrix with observations in columns")
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(np.float64)
    if any(not np.isfinite(X[:, block]).all() for block in _blocks(X)):
        raise ValueError("X must contain only finite values")
    return X


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_noise(noise_trace, noise_op_norm=0.0):
    if not np.isfinite(noise_trace) or noise_trace < 0:
        raise ValueError("noise_trace must be finite and nonnegative")
    if not np.isfinite(noise_op_norm) or not 0 <= noise_op_norm <= noise_trace:
        raise ValueError("noise_op_norm must be finite and between zero and noise_trace")


def _check_sampling(eps, delta, K):
    if not 0 <= eps < 0.5:
        raise ValueError("eps must be in [0, 0.5)")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if not np.isfinite(K) or K < 1:
        raise ValueError("K must be finite and at least one")


def sampling_budget(n, coarse_rank, eps, *, delta=0.01, K=1.0):
    """Return the smallest feasible B and its T_B from (4.4)–(4.5).

    Lemma 3.5 establishes the existence of a universal small-ball constant K.
    Here 1 is a configurable numerical default. The theorem assumes eps <= 0.1.
    """
    n = _positive_integer(n, "n")
    coarse_rank = _positive_integer(coarse_rank, "coarse_rank")
    _check_sampling(eps, delta, K)
    replacements = floor(eps * n)
    for B in range(ceil(K * coarse_rank), n // 9 + 1):
        log_delta_b = log(K) + log(delta) - log(3) - log(B) - log(B + 1)
        log_inv_clean = -0.5 * B * (log1p(-replacements / n) + log1p(-replacements / (n - B + 1)))
        log_trials = log_inv_clean + log(-log_delta_b)
        log_limit = log_delta_b + 3 * B / 20 - log(3)
        if log_trials > log_limit:
            continue
        if log_trials >= log(np.finfo(float).max):
            raise OverflowError("The prescribed trial count exceeds floating-point range")
        trials = ceil(exp(log_trials))
        if log(trials) <= log_limit:
            return B, trials
    raise InsufficientSamplesError(
        f"No batch satisfies (4.5) for n={n}, coarse rank={coarse_rank}, eps={eps}, delta={delta}, K={K}"
    )


def _noiseless_median_vote(X, V, held_out, point_norms, rtol, row_block):
    """Decide the original zero-median test by accumulating Euclidean residuals by row."""
    n_held = int(np.count_nonzero(held_out))
    threshold = rtol * point_norms
    coordinates = V.T @ X
    squared = np.zeros(X.shape[1])
    for start in range(0, X.shape[0], row_block):
        rows = slice(start, start + row_block)
        residual = X[rows] - V[rows] @ coordinates
        squared += np.einsum("ij,ij->j", residual, residual, dtype=np.float64)
        norms = np.sqrt(squared)
        # Every partial norm lower-bounds the full norm. A positive median
        # needs ceil(n_held/2) positive entries, including for even n_held.
        # The guard band around the roundoff cutoff defers close decisions.
        if np.count_nonzero(held_out & (norms > 2 * threshold)) >= (n_held + 1) // 2:
            return False
    if np.count_nonzero(held_out & (norms <= threshold / 2)) > n_held // 2:
        return True
    # Re-evaluate borderline decisions with the original floating-point reduction.
    return None


def _coarse_basis(X, noise_trace, C, rng, row_block=None, stats=None):
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be finite and positive")
    d, n = X.shape
    eta1 = C * sqrt(noise_trace)
    point_norms = None
    if row_block is not None:
        row_block = _positive_integer(row_block, "coarse_row_block")
        if eta1 == 0:
            point_norms = np.empty(n)
            for block in _blocks(X):
                points = X[:, block]
                point_norms[block] = np.sqrt(np.einsum("ij,ij->j", points, points, dtype=points.dtype))
            if not np.isfinite(point_norms).all():
                point_norms = None
    B = 2
    if stats is not None:
        stats.update(coarse_batches=[], ambient_fallback=False)
    while B < min(d, n):
        if stats is not None:
            stats["coarse_batches"].append(B)
        sampled = rng.choice(n, B, replace=False)
        batch = np.asarray(X[:, sampled], dtype=np.float64)
        U, singular, _ = linalg.svd(batch, full_matrices=False, check_finite=False)
        # Numerical rank and zero residuals are relative to the data scale.
        rtol = max(np.finfo(X.dtype).eps, max(d, B) * np.finfo(float).eps)
        V = U[:, singular > rtol * singular[0]]
        held_out = np.ones(n, dtype=bool)
        held_out[sampled] = False
        passes = (
            _noiseless_median_vote(X, V, held_out, point_norms, rtol, row_block)
            if point_norms is not None
            else None
        )
        if passes is None:
            distances = []
            for block in _blocks(X):
                points = X[:, block][:, held_out[block]]
                residual = points - V @ (V.T @ points)
                norms = linalg.norm(residual, axis=0)
                norms[norms <= rtol * linalg.norm(points, axis=0)] = 0.0
                distances.append(norms)
            passes = np.median(np.concatenate(distances)) <= eta1
        if passes:
            return V
        B *= 2

    if d > n:
        raise InsufficientSamplesError("Stage 1 exhausted the available observations")
    if stats is not None:
        stats["ambient_fallback"] = True
    return np.eye(d)


def coarse_stage(X, noise_trace, *, C=1.0, seed=None, coarse_row_block=None, stats=None):
    """Run Algorithm 4.1 alone. The coarse rank is the returned basis's column count."""
    _check_noise(noise_trace)
    return _coarse_basis(_data(X), noise_trace, C, np.random.default_rng(seed), coarse_row_block, stats)


def fine_threshold(noise_trace, noise_op_norm, batch_size):
    """Return the threshold in (4.6) for singular values scaled by 1/sqrt(B)."""
    _check_noise(noise_trace, noise_op_norm)
    batch_size = _positive_integer(batch_size, "batch_size")
    return min(
        (1 + sqrt(3 / 10)) * sqrt(noise_op_norm) + sqrt(noise_trace / batch_size), sqrt(2) * sqrt(noise_trace)
    )


def _fine_basis(projected, B, trials, eta2, rng, input_eps):
    """Select the smallest admissible rank and the first batch minimizing its next singular value."""
    coarse_rank, n = projected.shape
    minima = np.full(coarse_rank + 1, np.inf)
    best_indices = np.empty((coarse_rank + 1, B), dtype=np.intp)
    rtol = max(input_eps, max(coarse_rank, B) * np.finfo(float).eps)
    normalizer = sqrt(B)
    spectrum = np.zeros(coarse_rank + 1)  # The last entry is the paper's sentinel.
    for _ in range(trials):
        sampled = rng.choice(n, B, replace=False)
        # The squared values are the eigenvalues of the batch covariance X_j X_j.T / B.
        spectrum[:-1] = linalg.svdvals(projected[:, sampled], check_finite=False) / normalizer
        spectrum[spectrum <= rtol * spectrum[0]] = 0.0
        improved = spectrum < minima
        minima[improved] = spectrum[improved]
        best_indices[improved] = sampled

    # Zero-based index r stores the (r+1)-st singular value in the manuscript.
    rank = int(np.flatnonzero(minima[1:] <= eta2)[0] + 1)
    winner = projected[:, best_indices[rank]]
    U, _, _ = linalg.svd(winner, full_matrices=False, check_finite=False)
    return U[:, :rank]


def RANSAC_PLUS(
    X,
    eps,
    noise_trace,
    noise_op_norm,
    *,
    delta=0.01,
    C=1.0,
    K=1.0,
    n_trials=None,
    batch_size=None,
    seed=None,
    sampling_plan=None,
    coarse_row_block=None,
    stats=None,
):
    """Estimate a linear subspace of unknown rank using the revised RANSAC+.

    By default, use (4.4)–(4.6) and raise InsufficientSamplesError if no B
    satisfies (4.5). C=1 and K=1 are numerical defaults. Theorem 4.1 assumes
    C >= 4/t0 + 3. A feasible batch alone does not establish the noise,
    sample size, and other hypotheses of Theorems 4.1 and 4.6.

    For a fixed-budget experiment, pass n_trials. Its default batch size is
    ceil(coarse_rank / (1 - 2*eps)). Table 1 supplies its own bounded rule.
    An explicit batch_size overrides this choice. Alternatively, sampling_plan
    takes the observed coarse rank and returns (batch_size, n_trials). This
    lets a benchmark budget and time both stages in a single fit.
    coarse_row_block optionally evaluates the existing zero-noise Stage 1
    median test in blocks of ambient coordinates, stopping once enough
    residuals are provably positive. It has no effect with positive noise.
    Pass a dictionary as stats to record coarse_batches, ambient_fallback,
    coarse_rank, batch_size and draws. The rank of the accepted matrix can
    be smaller than its batch size. The stage 2 budget is recorded only
    when a feasible batch size and draw count have been chosen.
    A seed may be an integer or a NumPy Generator.
    """
    start = perf_counter()
    X = _data(X)
    _check_sampling(eps, delta, K)
    _check_noise(noise_trace, noise_op_norm)
    if sampling_plan is not None and (n_trials is not None or batch_size is not None):
        raise ValueError("Provide sampling_plan or an explicit budget")
    if batch_size is not None and n_trials is None:
        raise ValueError("An explicit batch_size requires n_trials")
    rng = np.random.default_rng(seed)
    if stats is not None:
        # A failed fit must not inherit an earlier fit's rank or sampling budget.
        stats.update(coarse_rank=None, batch_size=None, draws=None)
    V = _coarse_basis(X, noise_trace, C, rng, coarse_row_block, stats)
    coarse_rank = V.shape[1]
    if stats is not None:
        stats["coarse_rank"] = coarse_rank
    if coarse_rank == 0:
        raise ValueError("Stage 2 requires a nonzero coarse rank (Algorithm 4.2, line 1)")

    n = X.shape[1]
    if sampling_plan is not None:
        batch_size, n_trials = sampling_plan(coarse_rank)
        if batch_size is None or n_trials is None:
            raise ValueError("sampling_plan must return a batch size and trial count")
    if n_trials is None:
        B, trials = sampling_budget(n, coarse_rank, eps, delta=delta, K=K)
    else:
        trials = _positive_integer(n_trials, "n_trials")
        B = (
            ceil(coarse_rank / (1 - 2 * eps))
            if batch_size is None
            else _positive_integer(batch_size, "batch_size")
        )
        if B < coarse_rank:
            raise ValueError(f"batch_size must be at least the coarse rank {coarse_rank}")
        if B > n:
            raise InsufficientSamplesError(f"Stage 2 needs {B} samples per batch but only {n} exist")

    if stats is not None:
        stats.update(batch_size=B, draws=trials)
    projected = np.empty((coarse_rank, n))
    for block in _blocks(X):
        projected[:, block] = V.T @ X[:, block]
    eta2 = fine_threshold(noise_trace, noise_op_norm, B)
    U = _fine_basis(projected, B, trials, eta2, rng, np.finfo(X.dtype).eps)
    return V @ U, U.shape[1], perf_counter() - start

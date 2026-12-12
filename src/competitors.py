"""The six comparison methods in Table 1 of RANSAC Revisited.

Pass a real matrix X of shape (ambient dimension, number of observations).
All methods fit a linear subspace through the origin. STE, FMS, GGD, and RPCA
return (basis, seconds). RANSAC also returns its consensus count, and RF its
inlier indices, as the middle item of a three-item tuple. Each seed can be an
integer or a NumPy Generator. Pass a dictionary as stats to collect the
number of outer iterations, the configured limit and whether it was
reached. For AltProj the limit applies separately at each rank.
"""

from math import pi, sin, sqrt
from operator import index
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import ArpackError, aslinearoperator, eigsh, svds

__all__ = ["STE", "FMS", "GGD", "RPCA", "RF", "RANSAC"]


def _record_iterations(stats, count, cap):
    if stats is None:
        return
    if isinstance(count, list):
        stats.update(
            iterations_by_rank=count, iterations=sum(count), cap_per_rank=cap, cap_reached=cap in count
        )
    else:
        stats.update(iterations=count, iteration_cap=cap, cap_reached=count == cap)


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _blocks(X, chunk_size=None):
    width = max(1, 4_000_000 // X.shape[0])
    if chunk_size is not None:
        width = min(width, chunk_size)
    for start in range(0, X.shape[1], width):
        yield slice(start, min(start + width, X.shape[1]))


def _data(X, d=None, *, allow_uint8=False):
    X = np.asarray(X)
    if X.ndim != 2 or min(X.shape) == 0 or X.dtype.kind not in "fiu":
        raise ValueError("X must be a nonempty real matrix with observations in columns")
    if X.dtype not in (np.float32, np.float64) and not (allow_uint8 and X.dtype == np.uint8):
        X = X.astype(np.float64)
    if d is not None and _positive_int(d, "d") > min(X.shape):
        raise ValueError("The requested rank exceeds the matrix dimensions")
    if any(not np.isfinite(X[:, block]).all() for block in _blocks(X)):
        raise ValueError("X must contain only finite values")
    return X


def _iterations(T_max, tau):
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    return _positive_int(T_max, "T_max")


def _leading_svd(X, rank, rng, *, weights=None, subtract=None):
    """Leading singular triplets of (X - subtract) diag(weights), in descending order."""
    if X.size <= 250_000 or rank == min(X.shape):
        A = X if subtract is None else X - subtract
        if weights is not None:
            A = A * weights
        U, s, Vt = linalg.svd(A, full_matrices=False, check_finite=False)
        return U[:, :rank], s[:rank], Vt[:rank]

    # Weighted PCA and RPCA on a video only need products with the matrix.
    A = aslinearoperator(X)
    if subtract is not None:
        A = A - aslinearoperator(subtract)
    if weights is not None:
        # Keep matrix-vector products in the storage dtype for large video matrices.
        weights = weights.astype(X.dtype, copy=False)
        A = A @ aslinearoperator(diags(weights, format="csr"))
    v0 = rng.standard_normal(min(X.shape)).astype(A.dtype, copy=False)
    try:
        U, s, Vt = svds(A, k=rank, v0=v0)
    except ArpackError:
        # ARPACK cannot start on a zero operator, e.g. if AltProj places
        # all entries in its sparse component. Any orthonormal factors are valid.
        for block in _blocks(X):
            part = X[:, block] if subtract is None else X[:, block] - subtract[:, block]
            if weights is not None:
                part = part * weights[block]
            if np.any(part):
                raise
        return np.eye(X.shape[0], rank), np.zeros(rank), np.eye(rank, X.shape[1])
    order = np.argsort(s)[::-1]
    return U[:, order], s[order], Vt[order]


def _column_norms(X, basis=None):
    norms = np.empty(X.shape[1])
    for block in _blocks(X):
        points = X[:, block]
        if basis is not None:
            points = points - basis @ (basis.T @ points)
        norms[block] = linalg.norm(points, axis=0)
    return norms


def _subspace_sine(old, new):
    # Spectral projector distance for equal ranks, stable even near convergence.
    return linalg.norm(new - old @ (old.T @ new), ord=2)


def STE(X, d, T_max=100, tau=1e-4, gamma=1e-3, *, seed=None, ambient_dimension=None, stats=None):
    """Subspace-constrained Tyler's estimator, Yu, Zhang & Lerman (2024), Alg. 1.

    For isometric coordinates of the observations, pass the original ambient
    dimension to retain the isotropic tail and the original stopping criterion.
    """
    start = perf_counter()
    X = _data(X, d)
    T_max = _iterations(T_max, tau)
    if not 0 < gamma <= 1:
        raise ValueError("gamma must be in (0, 1]")
    coordinates, n = X.shape
    ambient = (
        coordinates if ambient_dimension is None else _positive_int(ambient_dimension, "ambient_dimension")
    )
    if ambient < coordinates:
        raise ValueError("ambient_dimension must be at least the number of coordinate rows")
    if d == coordinates:
        _record_iterations(stats, 0, T_max)
        return np.eye(d), perf_counter() - start
    rng = np.random.default_rng(seed)
    norms = _column_norms(X)
    basis = np.empty((coordinates, 0))
    leading = np.empty(0)
    tail = 1.0 / ambient  # Initial shape is I / ambient.
    for iteration in range(1, T_max + 1):
        # Multiplying every denominator by tail leaves the normalized update unchanged.
        denom = np.empty(n)
        for block in _blocks(X):
            points = X[:, block]
            coords = basis.T @ points
            residual = points - basis @ coords
            denom[block] = np.einsum("ij,ij->j", residual, residual) + (tail / leading) @ (coords**2)
        weights = np.divide(1, np.sqrt(denom), out=np.zeros(n), where=denom > 0)
        trace = np.sum((weights * norms) ** 2)
        if trace == 0:
            raise ValueError("Tyler's estimator requires nonzero observations")
        new, singular, _ = _leading_svd(X, d, rng, weights=weights)
        values = singular**2
        remaining = max(0.0, trace - values.sum())
        if remaining <= np.finfo(values.dtype).eps * d * trace:
            _record_iterations(stats, iteration, T_max)
            return new, perf_counter() - start
        scale = values.sum() + gamma * remaining
        new_tail = gamma * remaining / ((ambient - d) * scale)
        new_leading = values / scale

        # Frobenius change of two trace-one shapes represented by a low-rank
        # correction to tail * I. This avoids an ambient-by-ambient matrix.
        a, b = new_leading - new_tail, leading - tail
        overlap = (new.T @ basis) ** 2
        change_sq = a @ a + b @ b - 2 * (a @ overlap @ b) - ambient * (new_tail - tail) ** 2
        basis, leading, tail = new, new_leading, new_tail
        if sqrt(max(0.0, change_sq)) <= tau:
            break
    _record_iterations(stats, iteration, T_max)
    return basis, perf_counter() - start


def FMS(X, d, p=1.0, T_max=100, tau=1e-4, epsilon=1e-10, *, seed=None, stats=None):
    """Fast Median Subspace, Lerman & Maunu (2018), Alg. 1. epsilon floors the IRLS divisor."""
    start = perf_counter()
    X = _data(X, d)
    T_max = _iterations(T_max, tau)
    if not 0 < p < 2 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("FMS requires 0 < p < 2 and a finite positive epsilon")
    rng = np.random.default_rng(seed)
    basis, _, _ = _leading_svd(X, d, rng)
    for iteration in range(1, T_max + 1):
        distances = _column_norms(X, basis)
        weights = 1.0 / np.maximum(distances ** ((2 - p) / 2), epsilon)
        new, _, _ = _leading_svd(X, d, rng, weights=weights)
        change = _subspace_sine(basis, new)
        basis = new
        if change <= tau:
            break
    _record_iterations(stats, iteration, T_max)
    return basis, perf_counter() - start


def GGD(X, d, s=None, tau=1e-4, K=20, T_max=1000, *, seed=None, stats=None):
    """Geodesic Gradient Descent, Maunu, Zhang & Lerman (2019), Alg. 1.

    The default initial step is 1 / ambient dimension. K controls step halving
    and tau is the largest principal-angle stopping tolerance, in radians.
    """
    start = perf_counter()
    X = _data(X, d)
    T_max = _iterations(T_max, tau)
    K = _positive_int(K, "K")
    step = 1 / X.shape[0] if s is None else s
    if not np.isfinite(step) or step <= 0:
        raise ValueError("The initial GGD step must be finite and positive")
    basis, _, _ = _leading_svd(X, d, np.random.default_rng(seed))
    # A float32 PCA basis can have enough orthogonality error to create a
    # spurious unit gradient for points lying on the current subspace.
    basis, _ = linalg.qr(basis.astype(np.float64, copy=False), mode="economic", check_finite=False)
    norms = _column_norms(X)
    rtol = max(4 * np.finfo(X.dtype).eps, X.shape[0] * np.finfo(float).eps)
    for iteration in range(1, T_max + 1):
        descent = np.zeros_like(basis, dtype=np.float64)
        for block in _blocks(X):
            points = X[:, block]
            coords = basis.T @ points
            residual = points - basis @ coords
            distances = linalg.norm(residual, axis=0)
            active = distances > rtol * norms[block]
            weights = np.divide(1, distances, out=np.zeros_like(distances), where=active)
            descent += residual @ (coords * weights).T
        descent -= basis @ (basis.T @ descent)
        U, singular, Vt = linalg.svd(descent, full_matrices=False, check_finite=False)
        angles = singular * (step * 0.5 ** (iteration // K))
        new = ((basis @ Vt.T) * np.cos(angles) + U * np.sin(angles)) @ Vt
        new, _ = linalg.qr(new, mode="economic", check_finite=False)
        angle = np.arcsin(min(1.0, _subspace_sine(basis, new)))
        basis = new
        if angle <= tau:
            break
    _record_iterations(stats, iteration, T_max)
    return basis, perf_counter() - start


def _corrected_gram(original, X, sparse):
    """(X-S).T @ (X-S), accumulating corrections only for affected pixel rows."""
    if not sparse.nnz:
        return original
    gram = original.copy()
    active = np.flatnonzero(np.diff(sparse.indptr))
    for start in range(0, len(active), 1024):
        rows = active[start : start + 1024]
        block = sparse[rows]
        cols = np.unique(block.indices)
        nonzero = block[:, cols]
        cross = nonzero.T @ X[rows].astype(np.float64)
        gram[cols, :] -= cross
        gram[:, cols] -= cross.T
        square = (nonzero.T @ nonzero).tocoo()
        gram[cols[square.row], cols[square.col]] += square.data
    return gram


def _leading_eigen(gram, k, rng):
    n = len(gram)
    if n <= 64 or k == n:
        values, vectors = linalg.eigh(gram, subset_by_index=(n - k, n - 1), check_finite=False)
    else:
        try:
            values, vectors = eigsh(gram, k=k, which="LA", tol=1e-12, v0=rng.standard_normal(n))
        except ArpackError:
            values, vectors = linalg.eigh(gram, subset_by_index=(n - k, n - 1), check_finite=False)
    return np.sqrt(np.maximum(values[::-1], 0)), np.ascontiguousarray(vectors[:, ::-1])


def _altproj_candidates(X, sparse, right, floor):
    """Compute (X-S)V and the native residuals that can cross this stage's threshold."""
    projected = np.empty((len(X), right.shape[1]))
    rows, cols, values = [], [], []
    height = max(1, 3_000_000 // X.shape[1])
    for start in range(0, len(X), height):
        sl = slice(start, start + height)
        tile = np.array(X[sl], dtype=np.float64, order="C", copy=True)
        projected[sl] = tile @ right
        if sparse.nnz:
            projected[sl] -= sparse[sl] @ right
        tile -= projected[sl] @ right.T
        row, col = np.nonzero(np.abs(tile) >= floor) if floor > 0 else np.nonzero(tile)
        rows.append((row + start).astype(np.int32))
        cols.append(col.astype(np.int32))
        values.append(tile[row, col])
    candidates = csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=X.shape
    )
    candidates.eliminate_zeros()
    return projected, candidates


def _altproj_gram(X, d, gram, beta, T_max, tau, rng, counts):
    """AltProj in original pixel coordinates, using a temporal Gram matrix for its SVDs."""
    gram = np.asarray(gram, dtype=np.float64)
    n = X.shape[1]
    if gram.shape != (n, n) or not np.isfinite(gram).all() or not np.allclose(gram, gram.T):
        raise ValueError("sample_gram must be the finite symmetric Gram matrix X.T @ X")
    data_norm = sqrt(np.trace(gram))
    if data_norm == 0:
        return np.eye(len(X), d)
    # Rank zero gives an initial residual equal to X itself.
    first, _ = _leading_eigen(gram, 1, rng)
    initial = beta * first[0]
    sparse = csr_matrix(X.shape, dtype=np.float64)
    if X.dtype != np.uint8 or initial <= 255:
        _, sparse = _altproj_candidates(X, sparse, np.empty((n, 0)), initial)
    for rank in range(1, d + 1):
        changed = True
        for iteration in range(T_max):
            if changed:
                singular, vectors = _leading_eigen(_corrected_gram(gram, X, sparse), min(rank + 1, n), rng)
                # Squaring the condition number can erase weak directions.
                # Let the caller rerun native AltProj with a direct SVD then.
                if singular[-1] <= np.finfo(float).eps ** 0.25 * singular[0]:
                    return None
                next_value = singular[rank] if rank < n else 0.0
                projected, candidates = _altproj_candidates(X, sparse, vectors[:, :rank], beta * next_value)
            decaying = 0.5**iteration * singular[rank - 1]
            threshold = beta * (next_value + decaying)
            updated = candidates.copy()
            updated.data[np.abs(updated.data) < threshold] = 0.0
            updated.eliminate_zeros()
            difference = (updated - sparse).data
            change = linalg.norm(difference)
            changed = change != 0.0
            sparse = updated
            if decaying <= tau * singular[0] and change <= tau * data_norm:
                break
        counts.append(iteration + 1)
    return linalg.qr(projected, mode="economic", check_finite=False)[0]


def RPCA(X, d, beta=None, T_max=20, tau=1e-4, chunk_size=None, *, seed=None, sample_gram=None, stats=None):
    """Stagewise AltProj robust PCA, Netrapalli et al. (2014), Alg. 1.

    beta scales the entrywise hard threshold (default 1/sqrt(max(X.shape))).
    Fit through rank d with at most T_max inner iterations per rank. tau is a
    relative tolerance on the sparse update and the decaying threshold term.
    The returned basis contains the left singular vectors of the low-rank fit.
    For tall video with sparse foreground, pass the precomputed X.T @ X in
    the same intensity units as X. This computes the same AltProj updates
    in pixel coordinates using sparse corrections to the temporal Gram and
    accepts uint8 input without allocating a second dense video matrix. If
    the Gram loses resolution in a requested direction, use the direct SVD.
    """
    start = perf_counter()
    X = _data(X, d, allow_uint8=sample_gram is not None)
    T_max = _iterations(T_max, tau)
    if chunk_size is not None:
        chunk_size = _positive_int(chunk_size, "chunk_size")
    beta = 1 / sqrt(max(X.shape)) if beta is None else beta
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    rng = np.random.default_rng(seed)
    counts = []
    if sample_gram is not None:
        if X.shape[0] < X.shape[1]:
            raise ValueError("The temporal Gram path requires at least as many pixels as observations")
        state = rng.bit_generator.state
        basis = _altproj_gram(X, d, sample_gram, beta, T_max, tau, rng, counts)
        if basis is not None:
            _record_iterations(stats, counts, T_max)
            return basis, perf_counter() - start
        counts.clear()
        X = _data(X, d)
        rng.bit_generator.state = state
    _, first, _ = _leading_svd(X, 1, rng)
    sparse = np.empty_like(X)
    for block in _blocks(X, chunk_size):
        part = X[:, block]
        sparse[:, block] = np.where(np.abs(part) >= beta * first[0], part, 0)
    data_norm = linalg.norm(_column_norms(X))

    for rank in range(1, d + 1):
        for iteration in range(T_max):
            U, singular, Vt = _leading_svd(X, min(rank + 1, min(X.shape)), rng, subtract=sparse)
            next_value = singular[rank] if rank < len(singular) else 0.0
            decaying = 0.5**iteration * singular[rank - 1]
            threshold = beta * (next_value + decaying)
            basis = U[:, :rank]
            scaled_basis = basis * singular[:rank]
            change_sq = 0.0
            for block in _blocks(X, chunk_size):
                residual = X[:, block] - scaled_basis @ Vt[:rank, block]
                updated = np.where(np.abs(residual) >= threshold, residual, 0)
                diff = updated - sparse[:, block]
                change_sq += np.sum(diff * diff, dtype=np.float64)
                sparse[:, block] = updated
            if decaying <= tau * singular[0] and sqrt(change_sq) <= tau * data_norm:
                break
        counts.append(iteration + 1)
    _record_iterations(stats, counts, T_max)
    return basis, perf_counter() - start


def RANSAC(X, d, T_max=1000, threshold=0.1, max_attempts=None, *, consensus=None, seed=None, stats=None):
    """Classical angular-consensus RANSAC, Maunu & Lerman (2019), Alg. 1.

    threshold is in radians. Draw without replacement until the candidate spans
    d dimensions. Return the best candidate, or stop when its count exceeds the
    optional consensus number. max_attempts is an optional tighter trial cap.
    """
    start = perf_counter()
    X = _data(X, d)
    trials = _positive_int(T_max, "T_max")
    if max_attempts is not None:
        trials = min(trials, _positive_int(max_attempts, "max_attempts"))
    if not 0 <= threshold <= pi / 2:
        raise ValueError("The angular threshold must be in [0, pi/2]")
    n = X.shape[1]
    if consensus is not None and not 0 <= consensus <= n:
        raise ValueError("consensus must be between zero and the number of observations")
    rng = np.random.default_rng(seed)
    norms = _column_norms(X)
    rtol = max(np.finfo(X.dtype).eps, max(X.shape[0], d) * np.finfo(float).eps)
    cutoff = (sin(threshold) + rtol) * norms
    best_count = -1
    sample_sizes = {}
    for iteration in range(1, trials + 1):
        order = rng.permutation(n)
        basis = np.empty((X.shape[0], 0))
        end = 0
        while basis.shape[1] < d and end < n:
            count = min(d - basis.shape[1], n - end)
            indices = order[end : end + count]
            end += count
            indices = indices[norms[indices] > 0]
            if indices.size:
                unit = X[:, indices] / norms[indices]
                basis = linalg.orth(np.column_stack((basis, unit)), rcond=rtol)
        if basis.shape[1] < d:
            raise ValueError("The observations do not span the requested RANSAC rank")
        # More than d columns can be needed to span a rank-d hypothesis.
        if stats is not None:
            sample_sizes[end] = sample_sizes.get(end, 0) + 1
        count = np.count_nonzero(_column_norms(X, basis) <= cutoff)
        if count > best_count:
            best, best_count = basis, int(count)
        if best_count == n or (consensus is not None and best_count > consensus):
            break
    _record_iterations(stats, iteration, trials)
    if stats is not None:
        stats["sample_size_counts"] = sample_sizes
    return best, best_count, perf_counter() - start


def RF(X, d=None, num_iters=1000, tol=1e-8, *, seed=None, stats=None):
    """Hardt & Moitra's RandomizedFind (2013), Alg. 1, for noiseless data.

    With d omitted, return the span of the support of the first null vector.
    Passing d selects the public benchmark's fixed-rank variant, which pools
    supports until they span at least d dimensions and takes their top d PCs.
    tol is relative for numerical rank, null-vector support, and membership.
    """
    start = perf_counter()
    X = _data(X, d)
    ambient, n = X.shape
    if n < ambient:
        raise ValueError("RandomizedFind needs at least ambient-dimension many observations")
    trials = _positive_int(num_iters, "num_iters")
    if not 0 < tol < 1:
        raise ValueError("tol must be in (0, 1)")
    rng = np.random.default_rng(seed)
    norms = _column_norms(X)
    pooled = np.zeros(n, dtype=bool)
    for iteration in range(1, trials + 1):
        sampled = rng.choice(n, ambient, replace=False)
        _, values, Vt = linalg.svd(X[:, sampled], full_matrices=False, check_finite=False)
        if values[-1] > tol * values[0]:
            continue
        null_vector = np.abs(Vt[-1])
        pooled[sampled[null_vector > tol * null_vector.max()]] = True
        U, values, _ = linalg.svd(X[:, pooled], full_matrices=False, check_finite=False)
        rank = np.count_nonzero(values > tol * values[0])
        if d is not None and rank < d:
            continue
        basis = U[:, : rank if d is None else d]
        inliers = np.flatnonzero(_column_norms(X, basis) <= tol * norms)
        _record_iterations(stats, iteration, trials)
        return basis, inliers, perf_counter() - start
    _record_iterations(stats, trials, trials)
    raise RuntimeError("RandomizedFind exhausted its trials without finding a qualifying dependence")

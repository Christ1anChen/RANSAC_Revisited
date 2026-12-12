"""Gaussian models and projector errors shared by the synthetic experiments."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy import linalg

EXACT = 1e-7
NOISELESS_ANGLE = 1e-7  # radians


@dataclass(frozen=True)
class Setting:
    d: int = 100
    n: int = 500
    rank: int = 10
    outlier_rank: int = 2
    weakest_variance: float = 1.0
    outlier_variance: float = 10.0


# Table 1 and Figures 1–2 share this spectrum. SM1–SM2 use the unit-variance defaults.
RANK10_MODEL = Setting(weakest_variance=0.25, outlier_variance=5)


def gaussian_trial(setting, streams):
    """Draw clean columns, independent replacement columns, and a uniform replacement order."""
    basis_rng, clean_rng, outlier_rng, order_rng = map(np.random.default_rng, streams)
    r, q, n = setting.rank, setting.outlier_rank, setting.n
    joint = linalg.qr(basis_rng.standard_normal((r + q, setting.d)).T, mode="economic")[0]
    truth = joint[:, :r]
    coords = clean_rng.standard_normal((r, n))
    coords[-1] *= sqrt(setting.weakest_variance)
    clean = truth @ coords
    outliers = joint[:, r:] @ (sqrt(setting.outlier_variance) * outlier_rng.standard_normal((q, n)))
    return truth, clean, outliers, order_rng.permutation(n)


def projector_error(estimate, truth):
    """Spectral norm of the difference of orthogonal projectors, including unequal ranks."""
    if estimate.shape[0] != truth.shape[0] or not np.allclose(
        estimate.T @ estimate, np.eye(estimate.shape[1]), atol=1e-8, rtol=0
    ):
        raise ValueError("An estimator returned an invalid basis")
    if estimate.shape[1] != truth.shape[1]:
        return 1.0
    return min(1.0, float(linalg.norm(estimate - truth @ (truth.T @ estimate), 2)))

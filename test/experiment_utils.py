"""Shared settings, sampling budgets and output helpers for the experiments."""

from concurrent.futures import ProcessPoolExecutor
import json
from math import ceil, exp, expm1, log, log1p
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "test/results"
REPRODUCED = ROOT / "reproduced"
# Allow direct execution from the repository or another working directory.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DELTA = 0.01
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)
BLAS_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
)


def configure_threads(count=1):
    """Set BLAS thread counts before importing NumPy. Worker processes inherit them."""
    for name in BLAS_THREAD_VARIABLES:
        os.environ[name] = str(count)


def numerical_environment():
    import numpy as np
    import scipy

    config = getattr(scipy.__config__, "CONFIG", {}).get("Build Dependencies", {})
    lapack = config.get("lapack", {})
    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "architecture": platform.machine(),
        "scipy_lapack": {k: lapack[k] for k in ("name", "version") if k in lapack},
        "thread_settings": {k: os.environ[k] for k in BLAS_THREAD_VARIABLES if k in os.environ},
    }


def run_tasks(function, tasks, workers):
    """Yield results in input order, with an in-process option for small runs."""
    if workers == 1:
        yield from map(function, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(function, tasks)


def write_json(path, report, *, indent=2):
    """Replace the previous report only after the new one is completely serialized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary:
            json.dump(report, temporary, indent=indent, allow_nan=False)
            temporary.write("\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _log_clean_probability(n, replaced, batch_size):
    # log[binom(n - replaced, B) / binom(n, B)] for sampling without replacement.
    if batch_size > n - replaced:
        return -float("inf")
    return sum(log1p(-replaced / (n - i)) for i in range(batch_size))


def clean_draw_chance(n, replaced, batch_size, draws):
    """Probability of observing at least one uncontaminated batch."""
    if replaced == 0:
        return 1.0
    probability = exp(_log_clean_probability(n, replaced, batch_size))
    return -expm1(draws * log1p(-probability))


def practical_trials(n, replaced, batch_size, cap, *, delta=DELTA):
    """Budget for a 1-delta chance of at least one clean batch, up to the common cap."""
    if not 0 < delta < 1:
        raise ValueError("delta must be between zero and one")
    if replaced == 0:
        return 1
    log_clean = _log_clean_probability(n, replaced, batch_size)
    if log_clean < log(-expm1(log(delta) / cap)):
        return cap
    log_miss = log(-expm1(log_clean))
    return min(cap, max(1, ceil(log(delta) / log_miss)))

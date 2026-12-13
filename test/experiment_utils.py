"""Shared settings, sampling budgets and output helpers for the experiments."""

from concurrent.futures import ProcessPoolExecutor
import json
from math import ceil, exp, expm1, log, log1p
from operator import index, itemgetter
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
DEFAULT_DRAW_CAP = 20_000  # Figure 1, SM1–SM2 and their paired noise checks.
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


def index_records(rows, *fields, expected=None):
    """Match trials by their identifiers, even when stored in a different order."""
    key = itemgetter(*fields)
    records = {}
    for row in rows:
        identifier = key(row)
        if identifier in records:
            raise ValueError(f"Duplicate record for {fields} = {identifier}")
        records[identifier] = row
    if expected is not None and records.keys() != set(expected):
        raise ValueError(f"Missing or unexpected records for {fields}")
    return records


def heatmap_text_color(image, value):
    """Choose black or white from the relative luminance of a heatmap cell."""
    import numpy as np

    rgb = np.array(image.cmap(image.norm(value))[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return "black" if linear @ [0.2126, 0.7152, 0.0722] > 0.179 else "white"


def _log_clean_probability(n, replaced, batch_size):
    # log[binom(n - replaced, B) / binom(n, B)] for sampling without replacement.
    n, replaced, batch_size = map(index, (n, replaced, batch_size))
    if not 0 <= replaced <= n or not 1 <= batch_size <= n:
        raise ValueError("Expected 0 <= replaced <= n and 1 <= batch_size <= n")
    if batch_size > n - replaced:
        return -float("inf")
    if replaced == 0:
        return 0.0
    return sum(log1p(-replaced / (n - i)) for i in range(batch_size))


def _log_miss(log_clean):
    # Compute log(1 - p) without losing precision near either endpoint.
    return log1p(-exp(log_clean)) if log_clean < log(0.5) else log(-expm1(log_clean))


def clean_draw_chance(n, replaced, batch_size, draws):
    """Probability of observing at least one uncontaminated batch."""
    draws = index(draws)
    if draws < 0:
        raise ValueError("draws must be nonnegative")
    log_clean = _log_clean_probability(n, replaced, batch_size)
    if draws == 0:
        return 0.0
    if log_clean == 0:
        return 1.0
    return -expm1(draws * _log_miss(log_clean))


def practical_trials(n, replaced, batch_size, cap, *, delta=DELTA):
    """Budget for a 1-delta chance of at least one clean batch, up to the common cap."""
    cap = index(cap)
    if cap < 1:
        raise ValueError("cap must be positive")
    if not 0 < delta < 1:
        raise ValueError("delta must be between zero and one")
    log_clean = _log_clean_probability(n, replaced, batch_size)
    if log_clean == 0:
        return 1
    log_miss = _log_miss(log_clean)
    if cap * log_miss >= log(delta):
        return cap
    return min(cap, max(1, ceil(log(delta) / log_miss)))

"""Reproduce Table 1 on the noiseless rank-ten Gaussian model.

Each of 20 independent trials supplies the same observations to all methods.
Rates share a random ordering of the replaced columns within each trial.
Use --resume to finish an interrupted run.
"""

import argparse
from dataclasses import asdict
import json
from math import ceil, floor
from pathlib import Path

from experiment_utils import (
    DEFAULT_WORKERS,
    DELTA,
    REPRODUCED,
    configure_threads,
    index_records,
    numerical_environment,
    practical_trials,
    run_tasks,
    write_json,
)

if __name__ == "__main__":
    configure_threads()

import numpy as np

from src.competitors import FMS, GGD, RANSAC, RF, RPCA, STE
from src.ransac_plus import InsufficientSamplesError, RANSAC_PLUS
from synthetic import EXACT, NOISELESS_ANGLE, RANK10_MODEL, gaussian_trial, projector_error

METHODS = ("STE", "FMS", "GGD", "RPCA", "RF", "RANSAC", "RANSAC+")
EPSILONS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
SEED, STREAM = 731147, 4
REPEATS = 20
CAP = 200_000
COARSE_CONSTANT = 1
MIN_BATCH, MAX_MULTIPLIER = 26, 2.55
BOLD_THRESHOLD = 1e-10
ITERATIVE = {
    "STE": dict(T_max=200, tau=1e-8, gamma=1e-3),
    "FMS": dict(T_max=200, tau=1e-8, p=1.0, epsilon=1e-10),
    "GGD": dict(T_max=1000, tau=1e-8, K=20),
    "RPCA": dict(T_max=45, tau=1e-8),
    "RF": dict(num_iters=1000, tol=1e-8),
}
ESTIMATORS = {"STE": STE, "FMS": FMS, "GGD": GGD, "RPCA": RPCA, "RF": RF}


def observations(trial, epsilons):
    """Yield each data set and its replacement indices for the cap check."""
    setting = RANK10_MODEL
    seed, split = SEED, STREAM
    streams = np.random.SeedSequence([seed, split, trial, 0]).spawn(4)
    truth, clean, outliers, order = gaussian_trial(setting, streams)
    for eps in epsilons:
        count = floor(eps * setting.n)
        indices = order[:count]
        X = clean.copy()
        X[:, indices] = outliers[:, indices]
        X.setflags(write=False)
        seeds = np.random.SeedSequence([seed, split, trial, 1, count]).generate_state(
            len(METHODS), dtype=np.uint64
        )
        yield eps, indices, X, truth, seeds


def batch_size(coarse_rank, eps):
    """Choose the second-stage batch from the observed rank and corruption rate."""
    target = ceil(coarse_rank / (1 - 2 * eps))
    return max(MIN_BATCH, min(target, ceil(MAX_MULTIPLIER * coarse_rank)))


def fit_plus(X, eps, seed, row, stats):
    """Run the two stages once and preserve the Table 1 trial-file format."""

    def plan(coarse_rank):
        batch = batch_size(coarse_rank, eps)
        return batch, practical_trials(X.shape[1], row["replaced"], batch, CAP, delta=DELTA)

    basis, _, _ = RANSAC_PLUS(
        X, eps, 0.0, 0.0, C=COARSE_CONSTANT, delta=DELTA, sampling_plan=plan, seed=seed, stats=stats
    )
    row.update(
        coarse_rank=stats.pop("coarse_rank"),
        batch_size=stats.pop("batch_size"),
        plus_trials=stats.pop("draws"),
    )
    stats["cap_reached"] = row["plus_trials"] == CAP
    return basis


def run_trial(task):
    trial, epsilons = task
    setting = RANK10_MODEL
    rows = []
    for eps, indices, X, truth, seeds in observations(trial, epsilons):
        count = len(indices)
        row = dict(trial=trial, epsilon=eps, replaced=count, errors=[], ranks=[], work={})
        for method, method_seed in zip(METHODS, seeds, strict=True):
            method_seed = int(method_seed)
            stats = row["work"][method] = {}
            try:
                if method == "RANSAC+":
                    basis = fit_plus(X, eps, method_seed, row, stats)
                elif method == "RANSAC":
                    basis = RANSAC(
                        X,
                        setting.rank,
                        T_max=CAP,
                        threshold=NOISELESS_ANGLE,
                        consensus=setting.n // 2,
                        seed=method_seed,
                        stats=stats,
                    )[0]
                else:
                    basis = ESTIMATORS[method](
                        X, setting.rank, seed=method_seed, stats=stats, **ITERATIVE[method]
                    )[0]
            except (InsufficientSamplesError, RuntimeError) as exc:
                row.setdefault("failures", {})[method] = str(exc)
                row["errors"].append(None)
                row["ranks"].append(None)
                continue
            row["errors"].append(projector_error(basis, truth))
            row["ranks"].append(basis.shape[1])
        rows.append(row)
    return rows


def cell_stats(values):
    errors = [x for x in values if x is not None]
    return dict(
        median=float(np.median(errors)) if errors else None,
        exact=sum(x < EXACT for x in errors),
        returned=len(errors),
        total=len(values),
    )


def summarize(rows):
    summary = {m: [] for m in METHODS}
    for eps in EPSILONS:
        sample = [row["errors"] for row in rows if row["epsilon"] == eps]
        for i, method in enumerate(METHODS):
            summary[method].append(cell_stats([x[i] for x in sample]))
    return summary


def format_error(cell):
    x = cell["median"]
    if x is None:
        return "NA"
    return f"{x:.1e}" if x < 0.001 else f"{x:.3f}"


def print_table(summary):
    print("Table 1 — median projector error", flush=True)
    print("Method    " + "".join(f"{e:>9.0%}" for e in EPSILONS))
    for method, cells in summary.items():
        print(f"{method:<10}" + "".join(f"{format_error(c):>9}" for c in cells))
    print("RANSAC+ exact counts:", [c["exact"] for c in summary["RANSAC+"]], flush=True)
    missing = sum(c["total"] - c["returned"] for cells in summary.values() for c in cells)
    if missing:
        print(
            f"{missing} fits returned no estimate. Medians use returned fits. Exact counts include all trials."
        )


def latex_table(summary):
    cfg = RANK10_MODEL
    levels = EPSILONS
    caption = (
        rf"Median projector error over {REPEATS} independent trials with $d={cfg.d}$, "
        rf"$n={cfg.n}$, $r^\star={cfg.rank}$, and $\mathrm{{rank}}(\widehat{{\Sigma}})={cfg.outlier_rank}$. "
        r"Columns give the fraction $\epsilon$ of observations replaced. "
        rf"The smallest clean eigenvalue is {cfg.weakest_variance:g}, the other nonzero clean "
        rf"eigenvalues equal one, and nonzero outlier eigenvalues equal {cfg.outlier_variance:g}. "
        r"The clean and outlier Gaussians have orthogonal supports and the additive noise is zero. "
        r"RF uses the fixed-rank variant from the public code. "
    )
    caption += rf"The data span at most {cfg.rank + cfg.outlier_rank} dimensions, below the full ambient rank assumed by RF. "
    caption += (
        r"Bold entries have median error below $10^{-10}$. The setting was selected on separate pilot trials."
    )
    rows = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{tab:toy_example}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * len(levels) + "@{}}",
        r"\hline",
        "Method & " + " & ".join(rf"{100*e:.0f}\%" for e in levels) + r" \\",
        r"\hline",
    ]
    for method, cells in summary.items():
        entries = []
        for c in cells:
            entry = format_error(c)
            if c["median"] is not None and c["median"] < BOLD_THRESHOLD:
                entry = r"\textbf{" + entry + "}"
            if c["returned"] != c["total"]:
                entry += f" ({c['returned']}/{c['total']})"
            entries.append(entry)
        rows.append(method + " & " + " & ".join(entries) + r" \\")
    rows.extend([r"\hline", r"\end{tabular*}", r"\end{table}"])
    return "\n".join(rows) + "\n"


def protocol():
    return dict(
        setting=asdict(RANK10_MODEL),
        seed=SEED,
        split=STREAM,
        epsilon=list(EPSILONS),
        methods=list(METHODS),
        repeats=REPEATS,
        threshold=EXACT,
        bold_threshold=BOLD_THRESHOLD,
        C=COARSE_CONSTANT,
        delta=DELTA,
        cap=CAP,
        minimum_batch=MIN_BATCH,
        max_multiplier=MAX_MULTIPLIER,
        batch_rule="B=max(minimum_batch,min(ceil(coarse_rank/(1-2*epsilon)),ceil(max_multiplier*coarse_rank)))",
        draws="Capped finite-population clean-batch target.",
        angle=NOISELESS_ANGLE,
        baselines=ITERATIVE,
        aggregation="Median projector error over returned fits. Failed fits count as unsuccessful.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--resume", action="store_true", help="continue saved trials in the output directory")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    path = args.output_dir / "table1.json"
    report = dict(protocol=protocol(), environment=numerical_environment(), trials=[])
    if args.resume and path.is_file():
        report = json.loads(path.read_text())
        if report["protocol"] != protocol():
            parser.error("The saved Table 1 settings differ. Use a new output directory.")
    rows = report["trials"]
    done = index_records(rows, "trial", "epsilon").keys()
    expected = {(trial, eps) for trial in range(REPEATS) for eps in EPSILONS}
    if not done <= expected:
        parser.error("The saved trials include measurements outside the manuscript grid.")
    if done != expected and report["environment"] != numerical_environment():
        parser.error(
            "The saved numerical environment differs. Use the same environment or a new --output-dir."
        )
    tasks = []
    for trial in range(REPEATS):
        pending = [eps for eps in EPSILONS if (trial, eps) not in done]
        if pending:
            tasks.append((trial, pending))
    for result in run_tasks(run_trial, tasks, args.workers):
        rows.extend(result)
        write_json(path, report, indent=1)
        print(f"Table 1: {len(rows)}/{len(expected)} trial-rate pairs complete.", flush=True)
    rows.sort(key=lambda r: (r["trial"], r["epsilon"]))
    report["summary"] = summarize(rows)
    write_json(path, report, indent=1)
    print_table(report["summary"])
    (args.output_dir / "table1.tex").write_text(latex_table(report["summary"]))


if __name__ == "__main__":
    main()

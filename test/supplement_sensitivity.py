"""Reproduce both sensitivity figures and the sampling-rule check in the supplement.

    python test/supplement_sensitivity.py
    python test/supplement_sensitivity.py --plot-only

The six-by-six grid uses projected MAD estimates and a capped sampling
budget. Its reference calculation uses the known Gaussian noise and the
uncapped sampling rule (4.4)–(4.5). Both use Algorithm 4.2 for rank selection.
SM1 counts exact final-rank recoveries. SM2 summarizes projector errors
across all trials, including errors of one from rank mismatches.
"""

import argparse
from dataclasses import asdict, replace
import json
from math import ceil, floor, sqrt
from pathlib import Path

from experiment_utils import (
    DEFAULT_WORKERS,
    DELTA,
    ROOT,
    REPRODUCED,
    configure_threads,
    numerical_environment,
    practical_trials,
    run_tasks,
    write_json,
)

if __name__ == "__main__":
    configure_threads()

import numpy as np
from scipy import linalg

from src.ransac_plus import InsufficientSamplesError, RANSAC_PLUS, coarse_stage, sampling_budget
from synthetic import Setting, gaussian_trial, projector_error

MODEL = Setting()
REFERENCE = replace(MODEL, n=2000)
EPSILON, REFERENCE_EPSILON, SIGMA2 = 0.20, 0.01, 0.01
FILTER_RANK, REFERENCE_C, K = 50, 1.0, 1.0
COARSE_CONSTANTS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
BATCH_MULTIPLIERS = (1.0, 1.125, 1.25, 1.5, 5 / 3, 1.875)
GRID_STREAM = 4
REFERENCE_STREAM = 1
REFERENCE_DELTAS = (0.1, 0.01, 0.001)
OUTPUT = ROOT / "supplement"
RANK_FIGURE = "ransac+_2d_sensitivity_fs_rank_.png"
ERROR_FIGURE = "ransac+_2d_sensitivity_error_.png"


def residual_variance(X, U):
    """Apply the same row-wise MAD calculation with a fixed fitted subspace."""
    residual = X - U @ (U.T @ X)
    residual -= np.median(residual, axis=1, keepdims=True)
    scales = 1.4826 * np.median(np.abs(residual), axis=1)
    return float(scales @ scales) / (X.shape[0] - U.shape[1])


def projected_mad(X, filter_rank=FILTER_RANK):
    """Return the sensitivity study's trace estimate and scaled second-stage input."""
    d, n = X.shape
    if not 0 < filter_rank < min(d, n):
        raise ValueError("The filter rank must be between zero and min(d, n), exclusively")
    U = linalg.svd(X, full_matrices=False, check_finite=False)[0][:, :filter_rank]
    variance = residual_variance(X, U)
    return d * variance, (1 + sqrt(d / n)) ** 2 * variance


def components(model, eps, seed, trial, design):
    """Keep additive noise separate for the synthetic MAD diagnostic."""
    # Separate streams for geometry, clean data, replacements, order, noise and estimator.
    streams = np.random.SeedSequence([seed, design, trial]).spawn(6)
    truth, X, outliers, order = gaussian_trial(model, streams[:4])
    replaced = order[: floor(eps * model.n)]
    X[:, replaced] = outliers[:, replaced]
    noise = sqrt(SIGMA2 / model.d) * np.random.default_rng(streams[4]).standard_normal(X.shape)
    fit_seed = int(streams[5].generate_state(1, dtype=np.uint64)[0])
    return X, noise, truth, fit_seed


def observations(model, eps, seed, trial, design):
    X, noise, truth, fit_seed = components(model, eps, seed, trial, design)
    return X + noise, truth, fit_seed


def practical_fit(X, truth, trace, op_norm, fit_seed, C, multiplier, cap):
    record = {"C": C, "batch_multiplier": multiplier}

    def plan(coarse_rank):
        B = ceil(multiplier * coarse_rank)
        # One extra draw distinguishes a binding cap from a budget equal to it.
        target = practical_trials(MODEL.n, floor(EPSILON * MODEL.n), B, cap + 1, delta=DELTA)
        T = min(target, cap)
        record.update(
            coarse_rank=coarse_rank, batch_size=B, draws=T, cap_binding=target > cap, cap_reached=T == cap
        )
        return B, T

    U, rank, _ = RANSAC_PLUS(
        X, EPSILON, trace, op_norm, C=C, delta=DELTA, sampling_plan=plan, seed=fit_seed, stats=record
    )
    record.update(final_rank=rank, projector_error=projector_error(U, truth))
    return record


def reference_fits(seed, trial):
    X, truth, fit_seed = observations(REFERENCE, REFERENCE_EPSILON, seed, trial, REFERENCE_STREAM)
    trace, op_norm = SIGMA2, SIGMA2 / REFERENCE.d
    # Replay Stage 1 once to record the budgets of the unmodified public estimator.
    q = coarse_stage(X, trace, C=REFERENCE_C, seed=fit_seed).shape[1]
    fits = []
    for delta in REFERENCE_DELTAS:
        row = {"delta": delta, "coarse_rank": q}
        try:
            B, T = sampling_budget(REFERENCE.n, q, REFERENCE_EPSILON, delta=delta, K=K)
        except InsufficientSamplesError:
            row.update(
                status="insufficient", batch_size=None, draws=None, final_rank=None, projector_error=None
            )
        else:
            U, rank, _ = RANSAC_PLUS(
                X,
                REFERENCE_EPSILON,
                trace,
                op_norm,
                C=REFERENCE_C,
                delta=delta,
                K=K,
                seed=fit_seed,
                stats=row,
            )
            row.update(
                status="ok", batch_size=B, draws=T, final_rank=rank, projector_error=projector_error(U, truth)
            )
        fits.append(row)
    return {"fit_seed": fit_seed, "fits": fits}


def run_trial(task):
    trial, cfg = task
    seed = cfg["seed"]
    X, truth, fit_seed = observations(MODEL, EPSILON, seed, trial, cfg["random_stream"])
    trace, op_norm = projected_mad(X)
    fits = [
        practical_fit(X, truth, trace, op_norm, fit_seed, C, multiplier, cfg["trial_cap"])
        for C in cfg["coarse_constants"]
        for multiplier in cfg["batch_multipliers"]
    ]
    row = {"trial": trial, "fit_seed": fit_seed, "noise_trace": trace, "noise_op_norm": op_norm, "fits": fits}
    row["reference"] = reference_fits(seed, trial)
    return row


def protocol(trials=21, seed=20261210, cap=2000):
    # The admissible sizes for any positive coarse rank are a subset of those for q=1.
    try:
        sampling_budget(MODEL.n, 1, EPSILON, delta=DELTA, K=K)
    except InsufficientSamplesError:
        feasible_at_one = False
    else:
        feasible_at_one = True
    cfg = {
        "model": asdict(MODEL),
        "sigma2": SIGMA2,
        "epsilon": EPSILON,
        "delta": DELTA,
        "grid": "expanded",
        "coarse_constants": list(COARSE_CONSTANTS),
        "batch_multipliers": list(BATCH_MULTIPLIERS),
        "random_stream": GRID_STREAM,
        "trial_cap": cap,
        "trials_per_cell": trials,
        "seed": seed,
        "data": "Uniform orthogonal inlier and outlier subspaces. Replace floor(epsilon*n) uniform columns, "
        "then add independent N(0, sigma2/d I) noise to every column.",
        "noise_inputs": "Projected row-wise MAD with scale factor 1.4826, correction d-r_s, "
        "and spectral multiplier (1+sqrt(d/n))^2.",
        "filter_rank": FILTER_RANK,
        "batch_rule": "B=ceil(batch_multiplier*coarse_rank). T targets one clean batch at miss "
        "probability delta under uniform finite-population sampling, subject to trial_cap.",
        "rank_selection": "Algorithm 4.2, threshold (4.6), original spectral winner, no held-out candidate scoring.",
        "formal_K": K,
        "formal_feasible_at_coarse_rank_one": feasible_at_one,
        "pairing": "Independent trials. Within each design a trial shares observations and a fit seed across cells.",
    }
    cfg["reference"] = {
        "model": asdict(REFERENCE),
        "epsilon": REFERENCE_EPSILON,
        "sigma2": SIGMA2,
        "C": REFERENCE_C,
        "K": K,
        "deltas": list(REFERENCE_DELTAS),
        "random_stream": REFERENCE_STREAM,
        "noise_inputs": "Known trace sigma2 and operator norm sigma2/d.",
        "batch_rule": "Equations (4.4)-(4.5) via the default RANSAC_PLUS call, without a draw cap.",
    }
    return cfg


def summarize(cfg, trials):
    constants, multipliers = cfg["coarse_constants"], cfg["batch_multipliers"]
    n_trials, truth = cfg["trials_per_cell"], cfg["model"]["rank"]
    if sorted(row["trial"] for row in trials) != list(range(n_trials)):
        raise ValueError("Expected one record for each independent trial")
    grid = {(C, a): [] for C in constants for a in multipliers}
    refs = {delta: [] for delta in cfg["reference"]["deltas"]}
    for trial in trials:
        fits = trial["fits"]
        if len(fits) != len(grid) or {(f["C"], f["batch_multiplier"]) for f in fits} != grid.keys():
            raise ValueError("Incomplete or duplicate sensitivity cells")
        for f in fits:
            grid[f["C"], f["batch_multiplier"]].append(f)
        reference = trial["reference"]["fits"]
        if len(reference) != len(refs) or {r["delta"] for r in reference} != refs.keys():
            raise ValueError("Incomplete or duplicate reference cells")
        for r in reference:
            refs[r["delta"]].append(r)

    cells = []
    for (C, a), fits in grid.items():
        correct = sum(f["final_rank"] == truth for f in fits)
        errors = [f["projector_error"] for f in fits]
        q1, median, q3 = np.quantile(errors, [0.25, 0.50, 0.75], method="linear").tolist()
        cells.append(
            {
                "C": C,
                "batch_multiplier": a,
                "median_coarse_rank": float(np.median([f["coarse_rank"] for f in fits])),
                "correct_rank": correct,
                "rank_recovery_rate": correct / n_trials,
                "median_projector_error": median,
                "projector_error_quartiles": [q1, q3],
                "cap_binding": sum(f["cap_binding"] for f in fits),
            }
        )
    reference = []
    for delta, fits in refs.items():
        ok = [f for f in fits if f["status"] == "ok"]
        row = {
            "delta": delta,
            "returned": len(ok),
            "correct_rank": sum(f["final_rank"] == cfg["reference"]["model"]["rank"] for f in fits),
        }
        for key in ("batch_size", "draws", "projector_error"):
            row["median_" + key] = float(np.median([f[key] for f in ok])) if ok else None
        reference.append(row)
    summary = {
        "cells": cells,
        "median_noise_trace": float(np.median([r["noise_trace"] for r in trials])),
        "median_noise_op_norm": float(np.median([r["noise_op_norm"] for r in trials])),
    }
    summary["reference"] = reference
    return summary


def draw_figures(cfg, summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    constants, multipliers = cfg["coarse_constants"], cfg["batch_multipliers"]
    repeats = cfg["trials_per_cell"]
    cells = {(c["C"], c["batch_multiplier"]): c for c in summary["cells"]}
    folder = output / "Pictures_folder"
    folder.mkdir(parents=True, exist_ok=True)
    figures = (
        (RANK_FIGURE, "cividis", "Final Rank Recovery Rate"),
        (ERROR_FIGURE, "cividis_r", "Median Subspace Recovery Error"),
    )
    for filename, cmap, color_label in figures:
        is_rank = filename == RANK_FIGURE
        field = "rank_recovery_rate" if is_rank else "median_projector_error"
        values = np.array([[cells[C, a][field] for C in constants] for a in multipliers])
        width = 7.5 + max(0, len(constants) - 6)
        fig, ax = plt.subplots(figsize=(width, 4.1), layout="constrained")
        im = ax.imshow(
            values, origin="lower", aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=cmap
        )
        ax.set_xticks(range(len(constants)), [f"{C:g}" for C in constants])
        ax.set_yticks(range(len(multipliers)), [r"$5/3$" if a == 5 / 3 else f"{a:g}" for a in multipliers])
        ax.set_xlabel(r"First-stage Threshold Parameter $C$")
        ax.set_ylabel(r"Second-stage Batch Multiplier $C'$")
        ax.set_xticks(np.arange(len(constants) - 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(multipliers) - 1) + 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.6, alpha=0.4)
        ax.tick_params(which="both", length=0)
        for (i, j), value in np.ndenumerate(values):
            cell = cells[constants[j], multipliers[i]]
            if is_rank:
                top = f"{cell['median_coarse_rank']:g}"
                bottom = f"({cell['correct_rank']}/{repeats})"
            else:
                q1, q3 = cell["projector_error_quartiles"]
                top = f"{value:.3f}"
                bottom = f"[{q1:.3f}, {q3:.3f}]"
            rgb = np.array(im.cmap(im.norm(value))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            color = "black" if linear @ [0.2126, 0.7152, 0.0722] > 0.179 else "white"
            ax.text(j, i + 0.16, top, ha="center", va="center", fontsize=10.5, color=color)
            ax.text(
                j, i - 0.16, bottom, ha="center", va="center", fontsize=10 if is_rank else 8.5, color=color
            )
        bar = fig.colorbar(im, ax=ax, pad=0.025, ticks=[0, 0.25, 0.5, 0.75, 1])
        if is_rank:
            bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        bar.set_label(color_label)
        fig.savefig(folder / filename, dpi=300, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED / "supplement")
    parser.add_argument("--plot-only", action="store_true", help="redraw both figures from saved trials")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    path = args.output_dir / "sensitivity.json"
    if args.plot_only:
        source = path if path.is_file() else OUTPUT / path.name
        report = json.loads(source.read_text())
        cfg = report["protocol"]
        summary = summarize(cfg, report["trials"])
        if summary != report["summary"]:
            raise ValueError("The saved summary disagrees with the raw trials")
    else:
        cfg = protocol()
        tasks = [(i, cfg) for i in range(cfg["trials_per_cell"])]
        rows = []
        for row in run_tasks(run_trial, tasks, args.workers):
            rows.append(row)
            print(f"Completed paired trial {len(rows)}/{len(tasks)}", flush=True)
        summary = summarize(cfg, rows)
        report = {"protocol": cfg, "environment": numerical_environment(), "trials": rows, "summary": summary}
        write_json(path, report)
    draw_figures(cfg, summary, args.output_dir)
    print(f"Saved both sensitivity figures in {args.output_dir / 'Pictures_folder'}", flush=True)


if __name__ == "__main__":
    main()

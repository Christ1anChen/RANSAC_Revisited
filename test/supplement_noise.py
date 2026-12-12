"""Pair the reported synthetic MAD fits with the generating noise inputs.

Run from the project root with python test/supplement_noise.py. The saved
Figure 1 and sensitivity records supply the original paired fits and seeds.
"""

import argparse
import json
from pathlib import Path

from experiment_utils import (
    DEFAULT_WORKERS,
    REPRODUCED,
    RESULTS,
    configure_threads,
    numerical_environment,
    run_tasks,
    write_json,
)

if __name__ == "__main__":
    configure_threads()

import numpy as np
from scipy import linalg

import figure1
import supplement_sensitivity as sm
from synthetic import projector_error


def figure_trial(row):
    """Repeat the Gaussian panel with the population variance per coordinate."""
    cfg = figure1.Experiment()
    trial, sigma2 = row["trial"], row["value"]
    X, truth, seeds = figure1.make_data("noise", sigma2, trial, cfg)
    original = row["fits"]["RANSAC+"]
    estimate = figure1.isotropic_noise_variance(X)
    seed = seeds[figure1.METHODS.index("RANSAC+")]
    if seed != original["seed"] or not np.allclose(
        [X.shape[0] * estimate, estimate],
        [original["noise_trace"], original["noise_op_norm"]],
        rtol=1e-8,
        atol=0,
    ):
        raise ValueError(f"Figure 1 data or fit seed changed at trial {trial}, sigma2={sigma2}")
    known = dict(seed=seed, cap=cfg.cap)
    basis = figure1.fit_plus(X, "noise", cfg, known, sigma2 / X.shape[0])
    known.update(rank=basis.shape[1], error=projector_error(basis, truth))
    return dict(trial=trial, sigma2=sigma2, known=known)


def sensitivity_trial(task):
    """Remove just the sample-edge factor, then replace both inputs by the truth."""
    cfg, row = task
    trial = row["trial"]
    signal, noise, truth, seed = sm.components(sm.MODEL, sm.EPSILON, cfg["seed"], trial, cfg["random_stream"])
    X = signal + noise
    trace, op = sm.projected_mad(X, cfg["filter_rank"])
    reported = [row["noise_trace"], row["noise_op_norm"]]
    if seed != row["fit_seed"] or not np.allclose([trace, op], reported, rtol=1e-8, atol=0):
        raise ValueError(f"Sensitivity data or fit seed changed at trial {trial}")

    # Apply the very same fitted projector to the known additive noise alone.
    # This excludes residual signal and outliers while retaining the fitted directions.
    U = linalg.svd(X, full_matrices=False, check_finite=False)[0][:, : cfg["filter_rank"]]
    d = X.shape[0]
    noise_only_trace = d * sm.residual_variance(noise, U)

    def grid(trace_input, op_input):
        return [
            sm.practical_fit(
                X, truth, trace_input, op_input, seed, f["C"], f["batch_multiplier"], cfg["trial_cap"]
            )
            for f in row["fits"]
        ]

    return dict(
        trial=trial,
        fit_seed=seed,
        noise_only_trace=noise_only_trace,
        unscaled=grid(trace, trace / d),
        known=grid(sm.SIGMA2, sm.SIGMA2 / d),
    )


def median(values):
    return float(np.median(values))


def summarize(fig, grid, figure_checks, grid_checks):
    by_level = []
    original = {
        (r["value"], r["trial"]): r["fits"]["RANSAC+"] for r in fig["trials"] if r["panel"] == "noise"
    }
    for sigma2 in fig["protocol"]["noise_levels"]:
        rows = [r for r in figure_checks if r["sigma2"] == sigma2]
        reported = [original[sigma2, r["trial"]] for r in rows]
        known = [r["known"] for r in rows]
        true_rank = fig["protocol"]["noise_panel_rank"]
        by_level.append(
            dict(
                sigma2=sigma2,
                median_input_ratio=median([r["noise_trace"] / sigma2 for r in reported]),
                correct_rank={
                    k: sum(f["rank"] == true_rank for f in fits)
                    for k, fits in (("mad", reported), ("known", known))
                },
                median_error={
                    k: median([f["error"] for f in fits]) for k, fits in (("mad", reported), ("known", known))
                },
                changed_rank=sum(a["rank"] != b["rank"] for a, b in zip(reported, known, strict=True)),
                max_error_change=max(
                    abs(a["error"] - b["error"]) for a, b in zip(reported, known, strict=True)
                ),
            )
        )

    cfg = grid["protocol"]
    raw = grid["trials"]
    rank = cfg["model"]["rank"]
    reported = [fit for row in raw for fit in row["fits"]]
    comparison = {}
    for name in ("mad", "unscaled", "known"):
        fits = reported if name == "mad" else [fit for row in grid_checks for fit in row[name]]
        comparison[name] = dict(
            correct_rank=sum(f["final_rank"] == rank for f in fits),
            median_error=median([f["projector_error"] for f in fits]),
            changed_rank=sum(a["final_rank"] != b["final_rank"] for a, b in zip(reported, fits, strict=True)),
            changed_coarse_rank=sum(
                a["coarse_rank"] != b["coarse_rank"] for a, b in zip(reported, fits, strict=True)
            ),
            cap_reached=sum(f["cap_reached"] for f in fits),
        )
    return dict(
        figure1=by_level,
        sensitivity=dict(
            median_trace_ratio=median([r["noise_trace"] / cfg["sigma2"] for r in raw]),
            median_op_ratio=median([r["noise_op_norm"] * cfg["model"]["d"] / cfg["sigma2"] for r in raw]),
            median_noise_only_trace=median([r["noise_only_trace"] for r in grid_checks]),
            median_abs_trace_change=median(
                [abs(r["noise_trace"] - s["noise_only_trace"]) for r, s in zip(raw, grid_checks, strict=True)]
            ),
            fits_per_method=len(reported),
            comparison=comparison,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="directory containing figure1.json")
    parser.add_argument(
        "--sensitivity-dir", type=Path, default=sm.OUTPUT, help="directory containing sensitivity.json"
    )
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED / "supplement")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    fig = json.loads((args.results_dir / "figure1.json").read_text())
    grid = json.loads((args.sensitivity_dir / "sensitivity.json").read_text())
    rows = [r for r in fig["trials"] if r["panel"] == "noise"]
    protocol = figure1.protocol(figure1.Experiment())
    # A saved run may have been timed on a system without SIGALRM.
    protocol["runtime_limit_seconds"] = fig["protocol"]["runtime_limit_seconds"]
    if fig["protocol"] != protocol:
        parser.error("Use the Figure 1 records for the current protocol.")
    expected = {(x, i) for x in figure1.NOISE_LEVELS for i in range(figure1.TRIALS)}
    if len(rows) != len(expected) or {(r["value"], r["trial"]) for r in rows} != expected:
        parser.error("The Figure 1 noise trials are incomplete or duplicated.")
    if grid["protocol"] != sm.protocol() or len(grid["trials"]) != grid["protocol"]["trials_per_cell"]:
        parser.error("Use the complete SM1–SM2 grid.")
    print(f"Checking {len(rows)} Gaussian-panel fits.", flush=True)
    figure_checks = list(run_tasks(figure_trial, rows, args.workers))
    tasks = [(grid["protocol"], r) for r in grid["trials"]]
    print(f"Checking the sensitivity grid on {len(tasks)} paired datasets.", flush=True)
    grid_checks = list(run_tasks(sensitivity_trial, tasks, args.workers))
    report = dict(
        protocol=dict(
            figure1="figure1.json, noise panel",
            sensitivity="sensitivity.json, SM1 and SM2",
            figure1_seed=fig["protocol"]["seed"],
            figure1_delta=protocol["clean_batch_miss_target"],
            figure1_cap=protocol["maximum_hypotheses"]["noise"],
            sensitivity_seed=grid["protocol"]["seed"],
            sensitivity_stream=grid["protocol"]["random_stream"],
            filter_rank=grid["protocol"]["filter_rank"],
            pairing="Reuse observations, fit seeds, C and sampling policies. Recompute budgets if the coarse rank changes.",
            known="Use sigma2 and sigma2/d as the trace and operator norm.",
            unscaled="Keep the projected MAD trace and divide it by d for the second-stage operator input.",
            noise_only_trace="Apply the same fitted projector and MAD scaling to the additive noise alone.",
        ),
        environment=numerical_environment(),
        figure1=figure_checks,
        sensitivity=grid_checks,
        summary=summarize(fig, grid, figure_checks, grid_checks),
    )
    write_json(args.output_dir / "noise.json", report, indent=None)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

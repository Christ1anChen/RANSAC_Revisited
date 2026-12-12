"""Reproduce the additional rank-50 timing pairs and Table 1 batch diagnostics."""

import argparse
import json
from pathlib import Path
import platform

from experiment_utils import (
    DEFAULT_WORKERS,
    REPRODUCED,
    RESULTS,
    clean_draw_chance,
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

import figure1
import table1
from src.ransac_plus import coarse_stage
from synthetic import RANK10_MODEL

REPLAY_LEVELS = tuple(eps for eps in table1.EPSILONS if eps >= 0.30)


def rank50(cfg):
    """Extend the timing grid by one rank, keeping Figure 1's settings and trial order."""
    rank = 50
    trials = []
    for trial in range(cfg.runtime_repeats):
        task = ("runtime", rank, trial, cfg)
        row = figure1.run_trial(task, rank_grid=(*figure1.RANKS, rank))
        trials.append(row)
        print(f"Rank {rank}, timing pair {trial + 1}/{cfg.runtime_repeats} completed.", flush=True)
    summary = figure1.summarize(trials, {"runtime": (rank,)})["runtime"][0]
    return dict(rank=rank, trials=trials, summary=summary)


def protocol(cfg, table):
    settings = figure1.protocol(cfg)
    if table["protocol"] != table1.protocol():
        raise ValueError("Use the current Table 1 trials for the sampling replay")
    return dict(
        rank50=dict(
            seed=settings["runtime_seed"],
            d=settings["ambient_dimensions"]["runtime"],
            n=settings["n"],
            epsilon=cfg.epsilon,
            noise=0,
            weakest_clean_variance=settings["weakest_clean_variance"],
            other_clean_variances=settings["other_clean_variances"],
            outlier_rank=settings["outlier_rank"],
            outlier_variance=settings["outlier_variance"],
            C=cfg.coarse_constant,
            batch_multiplier=cfg.runtime_batch_multiplier,
            minimum_batch=cfg.runtime_minimum_batch,
            delta=settings["clean_batch_miss_target"],
            row_block=cfg.runtime_coarse_row_block,
            cap=cfg.cap,
            timing=settings["timing"],
            exact_threshold=settings["exact_threshold"],
        ),
        table1=dict(
            seed=table1.SEED,
            split=table1.STREAM,
            cap=table1.CAP,
            exact_threshold=table["protocol"]["threshold"],
            setting=table["protocol"]["setting"],
            epsilon=list(REPLAY_LEVELS),
            diagnostics="Replay the uniform draws with the original seeds. Replacement labels are used only after fitting.",
        ),
    )


def replay_batches(row):
    """Recreate the sampled batches of a Table 1 fit without changing its estimator."""
    cfg = RANK10_MODEL
    eps, trial = row["epsilon"], row["trial"]
    _, indices, X, truth, seeds = next(table1.observations(trial, [eps]))
    mask = np.zeros(cfg.n, dtype=bool)
    mask[indices] = True
    rng = np.random.default_rng(int(seeds[table1.METHODS.index("RANSAC+")]))
    stats = {}
    V = coarse_stage(X, 0.0, C=table1.COARSE_CONSTANT, seed=rng, stats=stats)
    saved = row["work"]["RANSAC+"]
    if (V.shape[1], stats["coarse_batches"]) != (row["coarse_rank"], saved["coarse_batches"]):
        raise ValueError(f"Stage 1 replay disagrees with Table 1, trial {trial}, epsilon {eps}")

    # Stage 2 consumes exactly one uniform subset per iteration.
    batch, draws = row["batch_size"], row["plus_trials"]
    counts = np.fromiter(
        (np.count_nonzero(mask[rng.choice(cfg.n, batch, replace=False)]) for _ in range(draws)),
        dtype=int,
        count=draws,
    )
    plus = table1.METHODS.index("RANSAC+")
    return dict(
        trial=trial,
        epsilon=eps,
        batch_size=batch,
        draws=draws,
        cap_reached=saved["cap_reached"],
        coarse_batches=stats["coarse_batches"],
        coarse_rank=V.shape[1],
        containment_error=float(np.linalg.norm(truth - V @ (V.T @ truth), ord=2)),
        probability_any_clean=clean_draw_chance(cfg.n, len(indices), batch, draws),
        clean_batches=int(np.count_nonzero(counts == 0)),
        min_inliers=int(batch - counts.max()),
        min_outliers=int(counts.min()),
        final_rank=row["ranks"][plus],
        error=row["errors"][plus],
    )


def replay_rows(report):
    """Check the replay inputs before starting the long rank-50 timing run."""
    rows = [r for r in report["trials"] if r["epsilon"] in REPLAY_LEVELS]
    expected = {(i, e) for i in range(table1.REPEATS) for e in REPLAY_LEVELS}
    index_records(rows, "trial", "epsilon", expected=expected)
    for row in rows:
        batch = table1.batch_size(row["coarse_rank"], row["epsilon"])
        draws = practical_trials(RANK10_MODEL.n, row["replaced"], batch, table1.CAP)
        if (batch, draws) != (row["batch_size"], row["plus_trials"]):
            raise ValueError(f"Invalid Table 1 budget at trial {row['trial']}, epsilon {row['epsilon']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="workers for sampling replay only"
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="directory containing table1.json")
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED / "supplement")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers.")
    table = json.loads((args.results_dir / "table1.json").read_text())
    cfg = figure1.Experiment()
    settings = protocol(cfg, table)
    rows = replay_rows(table)
    # Finish the paired serial timings before starting any parallel work.
    report = dict(
        protocol=settings,
        environment={**numerical_environment(), "platform": platform.platform()},
        rank50=rank50(cfg),
        table1=list(run_tasks(replay_batches, rows, args.workers)),
    )
    write_json(args.output_dir / "accuracy.json", report)


if __name__ == "__main__":
    main()

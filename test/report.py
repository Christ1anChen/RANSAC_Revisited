"""Recompute the main comparisons from saved trials without fitting models or downloading CDnet."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_utils import RESULTS, ROOT, index_records
import figure1
import figure2
import section5
import supplement_accuracy as accuracy
import supplement_noise as noise
import supplement_sensitivity as sensitivity


def cap_counts(table, replay):
    """Count runs with a clean draw, a correct rank and exact recovery separately."""
    rows = index_records(accuracy.replay_rows(table), "trial", "epsilon")
    checks = index_records(replay, "trial", "epsilon", expected=rows)
    cfg = table["protocol"]
    plus = cfg["methods"].index("RANSAC+")
    for key, row in rows.items():
        check = checks[key]
        actual = (row["batch_size"], row["plus_trials"], row["ranks"][plus], row["errors"][plus])
        if actual != (check["batch_size"], check["draws"], check["final_rank"], check["error"]) or (
            check["cap_reached"] != (row["plus_trials"] == cfg["cap"])
        ):
            raise ValueError(f"The sampling replay disagrees with Table 1 at {key}")
    for eps in accuracy.REPLAY_LEVELS:
        group = [r for r in replay if r["epsilon"] == eps]
        yield (
            eps,
            len(group),
            sum(r["cap_reached"] for r in group),
            sum(r["clean_batches"] > 0 for r in group),
            sum(r["final_rank"] == cfg["setting"]["rank"] for r in group),
            sum(r["error"] < cfg["threshold"] for r in group),
        )


def print_timings(fig, extension):
    trials = extension["trials"]
    index_records(trials, "trial", expected=range(fig["protocol"]["repeats"]["runtime"]))
    extra = figure1.summarize(trials, {"runtime": [extension["rank"]]})["runtime"]
    if extra[0] != extension["summary"] or any(row["true_rank"] != extension["rank"] for row in trials):
        raise ValueError("The supplementary runtime summary disagrees with the rank-50 trials.")
    print("\nFigure 1 and rank-50 check | Median seconds [Q1, Q3] and exact recoveries")
    print(" Rank   " + "".join(f"{method:<39}" for method in figure1.METHODS).rstrip())
    for cell in fig["summary"]["runtime"] + extra:
        line = f"{cell['value']:5d}   "
        for method in figure1.METHODS:
            fit = cell[method]
            if not fit["returned"]:
                line += f"{'No completed fits':<39}"
                continue
            lo, hi = fit["seconds_quartiles"]
            timing = f"{fit['median_seconds']:.4f} [{lo:.4f}, {hi:.4f}]"
            line += f"{timing:<29} {fit['exact']:2d}/{cell['repeats']:<6d}"
        print(line.rstrip())


def print_ranks(fig, grid, checks):
    cfg = fig["protocol"]
    i = cfg["sigma2"].index(sensitivity.SIGMA2)
    j = cfg["epsilon"].index(sensitivity.EPSILON)
    C = cfg["coarse_constant"]
    print(f"\nCoarse ranks | C = {C:g}, epsilon = {cfg['epsilon'][j]:g}, sigma^2 = {cfg['sigma2'][i]:g}")

    def show(name, ranks, true_rank):
        ratio = np.mean(ranks) / true_rank
        print(f"{name:<26} {len(ranks)} trials   median = {np.median(ranks):g}   mean ratio = {ratio:.2f}")

    show("Figure 2, known trace", fig["coarse_ranks"][i][j], cfg["setting"]["rank"])
    for label, rows, field in (("projected MAD", grid["trials"], "fits"), ("known trace", checks, "known")):
        ranks = []
        for row in rows:
            # Stage 1 is shared across all six second-stage multipliers on each dataset.
            values = {f["coarse_rank"] for f in row[field] if f["C"] == C}
            if len(values) != 1:
                raise ValueError(f"Inconsistent Stage 1 ranks for SM1 trial {row['trial']}")
            ranks.append(values.pop())
        show(f"SM1, {label}", ranks, grid["protocol"]["model"]["rank"])


def print_video(results):
    report = json.loads((results / "table2.json").read_text())
    with np.load(results / "table2_counts.npz") as data:
        frames = data["frame_ids"]
        calibration = report["protocol"]["calibration"]["frame_ids"]
        overlap = np.isin(frames, calibration).sum()
        if (
            list(data["count_order"]) != ["TP", "FP", "FN", "TN"]
            or tuple(data["methods"]) != section5.METHODS
        ):
            raise ValueError("Unexpected order of methods or pixel counts in Table 2.")
        print(f"\nTable 2 | {len(frames):,} annotated frames including {overlap} calibration frames")
        print(" Method      Rank   Precision   Recall   F-measure   Fit (s)")
        for name, counts in zip(data["methods"], data["counts"].sum(axis=0), strict=True):
            scores = section5.scores(counts)
            fit = report["methods"][name]
            if any(fit[key] != value for key, value in scores.items()):
                raise ValueError(f"Table 2 disagrees with the pixel counts for {name}")
            print(
                f" {name:<10} {fit['rank']:4d}   {scores['precision']:9.4f}   {scores['recall']:.4f}"
                f"   {scores['f_measure']:9.4f}   {fit['fit_seconds']:7.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--supplement-dir", type=Path, default=ROOT / "supplement")
    args = parser.parse_args()
    results, supplement = args.results_dir, args.supplement_dir
    table = json.loads((results / "table1.json").read_text())
    fig = json.loads((results / "figure1.json").read_text())
    coarse = json.loads((results / "figure2.json").read_text())
    grid = json.loads((supplement / "sensitivity.json").read_text())
    extra = json.loads((supplement / "accuracy.json").read_text())
    checks = json.loads((supplement / "noise.json").read_text())

    figure1.validate_report(fig)
    figure2.validate_report(coarse)
    sensitivity.validate_report(grid)
    if extra["protocol"] != accuracy.protocol(figure1.Experiment(), table):
        raise ValueError("The supplementary accuracy settings differ from the current protocol.")
    cap = grid["protocol"]["trial_cap"]
    if checks["protocol"].get("sensitivity_cap") != cap or (
        checks["protocol"].get("sensitivity_delta") != grid["protocol"]["delta"]
    ):
        raise ValueError("Rerun the noise comparison with the same sensitivity cap and miss target.")
    summary = noise.summarize(fig, grid, checks["figure1"], checks["sensitivity"])
    if summary != checks["summary"]:
        raise ValueError("The noise summary disagrees with the paired trials.")

    print(f"Table 1 | RANSAC+ at high corruption, cap = {table['protocol']['cap']:,} draws")
    print(" Epsilon   Trials   At cap   Any clean batch   Correct rank   Exact recovery")
    for eps, count, capped, clean, rank, exact in cap_counts(table, extra["table1"]):
        print(f"{eps:8.0%}   {count:6d}   {capped:6d}   {clean:15d}   {rank:12d}   {exact:14d}")
    print_timings(fig, extra["rank50"])
    print_ranks(coarse, grid, checks["sensitivity"])
    count = summary["sensitivity"]["fits_per_method"]
    print(f"\nTable SM1 | {count} fits per noise input, cap = {cap:,} draws")
    for name, label in (("mad", "Projected MAD"), ("known", "True values")):
        fit = summary["sensitivity"]["comparison"][name]
        correct = fit["correct_rank"]
        print(
            f" {label:<15} capped = {fit['cap_reached']:3d}/{count}"
            f"   correct rank = {correct}/{count} ({correct / count:.1%})"
            f"   median error = {fit['median_error']:.4f}"
        )
    print_video(results)


if __name__ == "__main__":
    main()

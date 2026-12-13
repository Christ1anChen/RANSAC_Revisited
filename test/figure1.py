"""Reproduce all three panels of Figure 1 at 10% corruption.

Use --plot-only to draw the saved measurements or --resume to continue a run.
Each point summarizes 20 paired trials. The timing panel shows both methods'
interquartile ranges and includes every measured rank. Both methods have the
same cap in every panel. RANSAC+ uses one clean-batch miss target throughout.
"""

import argparse
from dataclasses import dataclass, replace
import json
from math import ceil, floor, sqrt
from pathlib import Path
import platform
import signal
from time import perf_counter

from experiment_utils import (
    DEFAULT_DRAW_CAP,
    DEFAULT_WORKERS,
    DELTA,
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
from scipy import linalg
from scipy.stats import median_abs_deviation

from src.competitors import RANSAC
from src.ransac_plus import InsufficientSamplesError, RANSAC_PLUS
from synthetic import EXACT, NOISELESS_ANGLE, RANK10_MODEL, gaussian_trial, projector_error

METHODS = ("RANSAC", "RANSAC+")
RANKS = (2, 10, 20, 30, 40)
NOISE_LEVELS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
GRIDS = {"rank": RANKS, "noise": NOISE_LEVELS, "runtime": RANKS}
PANEL_ID = {"rank": 0, "noise": 1, "runtime": 2}
TRIALS = 20
NOISY_ANGLE = 0.1
WALL_LIMIT = 24 * 60 * 60


@dataclass(frozen=True)
class Experiment:
    seed: int = 731148
    epsilon: float = 0.10
    coarse_constant: float = 1.35
    batch_multiplier: float = 1.4
    minimum_batch: int = 20
    cap: int = DEFAULT_DRAW_CAP
    delta: float = DELTA
    noise_batch_multiplier: float = 1.5
    noise_minimum_batch: int = 20
    runtime_repeats: int = TRIALS
    runtime_batch_multiplier: float = 1.39
    runtime_minimum_batch: int = 16
    runtime_coarse_row_block: int = 256

    def batch_settings(self, panel):
        """Return the panel's batch multiplier and minimum batch size."""
        if panel == "noise":
            return self.noise_batch_multiplier, self.noise_minimum_batch
        if panel == "runtime":
            return self.runtime_batch_multiplier, self.runtime_minimum_batch
        return self.batch_multiplier, self.minimum_batch


def make_data(panel, value, trial, cfg):
    model = RANK10_MODEL
    rank = model.rank if panel == "noise" else int(value)
    d = 10_000 if panel == "runtime" else model.d
    setting = replace(model, d=d, rank=rank)
    root = [cfg.seed, PANEL_ID[panel], trial, rank]
    streams = np.random.SeedSequence([*root, 0]).spawn(4)
    truth, X, outliers, order = gaussian_trial(setting, streams)
    replaced = order[: floor(cfg.epsilon * setting.n)]
    X[:, replaced] = outliers[:, replaced]
    if panel == "noise":
        # Pair the data, noise direction, and method draws across noise levels.
        noise = np.random.default_rng([*root, 1]).standard_normal(X.shape)
        X += sqrt(value / d) * noise
    X.setflags(write=False)
    seeds = [
        int(np.random.SeedSequence([*root, role]).generate_state(1, dtype=np.uint64)[0]) for role in (2, 3)
    ]
    return X, truth, seeds


def isotropic_noise_variance(X):
    """Estimate variance by held-out MAD on the lower half of the fitted left singular vectors."""
    n = X.shape[1]
    directions = linalg.svd(X[:, : n // 2], full_matrices=False, check_finite=False)[0]
    residuals = directions[:, directions.shape[1] // 2 :].T @ X[:, n // 2 :]
    return float(median_abs_deviation(residuals, axis=None, scale="normal") ** 2)


def fit_plus(X, panel, cfg, fit, variance):
    """Use the panel's sampling rule for either estimated or known isotropic variance."""
    d, n = X.shape
    multiplier, minimum = cfg.batch_settings(panel)

    def plan(coarse_rank):
        batch = max(minimum, ceil(multiplier * coarse_rank))
        draws = practical_trials(n, floor(cfg.epsilon * n), batch, cfg.cap, delta=cfg.delta)
        return batch, draws

    trace = d * variance
    row_block = cfg.runtime_coarse_row_block if panel == "runtime" else 0
    U, _, _ = RANSAC_PLUS(
        X,
        cfg.epsilon,
        trace,
        variance,
        C=cfg.coarse_constant,
        delta=cfg.delta,
        sampling_plan=plan,
        seed=fit["seed"],
        coarse_row_block=row_block or None,
        stats=fit,
    )
    draws = fit.pop("draws")
    fit.update(noise_trace=trace, noise_op_norm=variance, hypotheses=draws, cap_reached=draws == cfg.cap)
    return U


def alarm_expired(signum, frame):
    raise TimeoutError("24-hour runtime limit reached")


def run_trial(task, *, rank_grid=RANKS):
    panel, value, trial, cfg = task
    X, truth, seeds = make_data(panel, value, trial, cfg)
    rank = truth.shape[1]
    n = X.shape[1]
    count_bound = floor(cfg.epsilon * n)
    row = dict(panel=panel, value=value, trial=trial, true_rank=rank, fits={})
    # Alternate the order of timed fits across ranks to reduce ordering effects.
    order = METHODS[::-1] if panel == "runtime" and (rank_grid.index(rank) + trial) % 2 else METHODS
    for method in order:
        fit = {"seed": seeds[METHODS.index(method)], "cap": cfg.cap}
        row["fits"][method] = fit
        timed = panel == "runtime" and hasattr(signal, "SIGALRM")
        if timed:
            previous = signal.signal(signal.SIGALRM, alarm_expired)
            signal.alarm(WALL_LIMIT)
        start = perf_counter()
        try:
            if method == "RANSAC":
                supplied_rank = rank + (panel == "rank")
                consensus = None if panel == "noise" else n // 2
                angle = NOISY_ANGLE if panel == "noise" else NOISELESS_ANGLE
                U, count, _ = RANSAC(
                    X,
                    supplied_rank,
                    T_max=cfg.cap,
                    threshold=angle,
                    consensus=consensus,
                    seed=fit["seed"],
                    stats=fit,
                )
                fit.update(supplied_rank=supplied_rank, consensus=count)
            else:
                variance = isotropic_noise_variance(X) if panel == "noise" else 0.0
                U = fit_plus(X, panel, cfg, fit, variance)
        except TimeoutError:
            fit.update(status="timeout", seconds=perf_counter() - start, rank=None, error=None)
            continue
        except InsufficientSamplesError as exc:
            fit.update(
                status="insufficient", reason=str(exc), seconds=perf_counter() - start, rank=None, error=None
            )
            continue
        finally:
            if timed:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
        elapsed = perf_counter() - start
        fit.update(status="ok", seconds=elapsed, rank=U.shape[1], error=projector_error(U, truth))
        if method == "RANSAC+":
            fit["probability_any_clean"] = clean_draw_chance(
                n, count_bound, fit["batch_size"], fit["hypotheses"]
            )
    return row


def summarize(rows, grids=GRIDS):
    out = {}
    for panel, grid in grids.items():
        out[panel] = []
        for value in grid:
            sample = [r for r in rows if (r["panel"], r["value"]) == (panel, value)]
            entry = {"value": value, "repeats": len(sample)}
            for method in METHODS:
                fits = [r["fits"][method] for r in sample]
                errors = [f["error"] for f in fits if f["status"] == "ok"]
                runtimes = [f["seconds"] for f in fits if f["status"] == "ok"]
                entry[method] = dict(
                    min_error=min(errors, default=None),
                    median_error=float(np.median(errors)) if errors else None,
                    median_seconds=float(np.median(runtimes)) if runtimes else None,
                    exact=sum(e < EXACT for e in errors),
                    correct_rank=sum(f["rank"] == r["true_rank"] for r, f in zip(sample, fits)),
                    timeouts=sum(f["status"] == "timeout" for f in fits),
                    returned=len(errors),
                )
                if panel == "runtime" and runtimes:
                    entry[method]["seconds_quartiles"] = np.quantile(runtimes, [0.25, 0.75]).tolist()
            pairs = [r["fits"] for r in sample if all(r["fits"][m]["status"] == "ok" for m in METHODS)]
            if panel == "noise":
                entry["paired_completions"] = len(pairs)
                entry["plus_lower_error"] = sum(p["RANSAC+"]["error"] < p["RANSAC"]["error"] for p in pairs)
                entry["equal_error"] = sum(p["RANSAC+"]["error"] == p["RANSAC"]["error"] for p in pairs)
            if panel == "runtime":
                exact_pairs = [pair for pair in pairs if all(pair[m]["error"] < EXACT for m in METHODS)]
                ratios = [pair["RANSAC"]["seconds"] / pair["RANSAC+"]["seconds"] for pair in exact_pairs]
                entry["both_exact"] = len(exact_pairs)
                entry["median_speedup_both_exact"] = float(np.median(ratios)) if ratios else None
            out[panel].append(entry)
    return out


def protocol(cfg):
    model = RANK10_MODEL
    settings = dict(
        seed=cfg.seed,
        runtime_seed=cfg.seed,
        n=model.n,
        epsilon=cfg.epsilon,
        ranks=list(RANKS),
        noise_levels=list(NOISE_LEVELS),
        data_model="Rank-ten Table 1 stress test, with one weak direction across the rank sweeps.",
        ambient_dimensions={"rank": model.d, "noise": model.d, "runtime": 10_000},
        noise_panel_rank=model.rank,
        other_clean_variances=1,
        weakest_clean_variance=model.weakest_variance,
        outlier_rank=model.outlier_rank,
        outlier_variance=model.outlier_variance,
        noise_model="Add independent N(0, sigma^2/d I) to every column in the noise panel.",
        noise_inputs="Noiseless panels use zero. Noise panel uses the Gaussian-scaled MAD of held-out "
        f"scores on the lower half of the fitted left singular vectors of the first {model.n // 2} observations.",
        repeats={"rank": TRIALS, "noise": TRIALS, "runtime": cfg.runtime_repeats},
        maximum_hypotheses=dict.fromkeys(GRIDS, cfg.cap),
        ransac_angle_radians={"noiseless": NOISELESS_ANGLE, "noisy": NOISY_ANGLE},
        ransac_stopping="Strict majority in noiseless panels. Best consensus over the budget in the noise panel.",
        estimator="manuscript",
        plus_minimum_batch=cfg.minimum_batch,
        plus_noisy_minimum_batch=cfg.noise_minimum_batch,
        clean_batch_miss_target=cfg.delta,
        plus_coarse_constant=cfg.coarse_constant,
        plus_batch_multiplier=cfg.batch_multiplier,
        plus_noisy_batch_multiplier=cfg.noise_batch_multiplier,
        # Preserve the existing trial-file schema with the shared target.
        plus_noisy_miss_target=cfg.delta,
        plus_budget="B=max(panel minimum,ceil(C' * observed coarse rank)). Use Table 1's finite-population "
        "clean-draw budget with the stated cap and the Stage 2 threshold (4.6).",
        aggregation={
            "rank": "median projector error",
            "noise": "median projector error",
            "runtime": "Median wall time over completed fits with 25th and 75th percentiles. "
            "Paired speedup uses trials where both fits achieved exact recovery.",
        },
        runtime_limit_seconds=WALL_LIMIT if hasattr(signal, "SIGALRM") else None,
        timing="The runtime panel uses serial wall time and one BLAS thread. It includes the full fit "
        "and RANSAC+ budget selection. Data generation, error scoring, plotting, and file I/O "
        "are outside the timer. Accuracy trials can run in parallel.",
        exact_threshold=EXACT,
    )
    settings["runtime_batch_multiplier"] = cfg.runtime_batch_multiplier
    settings["runtime_minimum_batch"] = cfg.runtime_minimum_batch
    if cfg.runtime_coarse_row_block:
        settings["runtime_coarse_row_block"] = cfg.runtime_coarse_row_block
        settings["runtime_coarse_evaluation"] = (
            "Accumulate the existing noiseless Stage 1 residuals over ambient rows. A partial norm "
            "lower-bounds its full norm, so rejection can stop once enough residuals are positive. "
            "Borderline roundoff decisions use the direct median evaluation."
        )
    return settings


def panel_grids(settings):
    return {"rank": settings["ranks"], "noise": settings["noise_levels"], "runtime": settings["ranks"]}


def trial_keys(settings):
    """Keep the original trial order when resuming a partially completed sweep."""
    for panel, grid in panel_grids(settings).items():
        for trial in range(settings["repeats"][panel]):
            for value in grid:
                yield panel, value, trial


def validate_report(report, *, panels=GRIDS):
    """Reject stale protocols, duplicate trials and incomplete requested panels."""
    settings = report["protocol"]
    expected = protocol(Experiment())
    # A completed run can be read on a platform without SIGALRM and vice versa.
    if settings.get("runtime_limit_seconds") in (None, WALL_LIMIT):
        expected["runtime_limit_seconds"] = settings.get("runtime_limit_seconds")
    if settings != expected:
        raise ValueError("The saved Figure 1 settings differ from the current protocol.")
    rows = report["trials"]
    done = index_records(rows, "panel", "value", "trial").keys()
    allowed = set(trial_keys(settings))
    if not done <= allowed:
        raise ValueError("The saved Figure 1 trials contain a measurement outside the grid.")
    if any(key[0] in panels for key in allowed - done):
        raise ValueError("Missing Figure 1 measurements. Use --resume to finish the run.")
    if report["summary"] != summarize(rows, panel_grids(settings)):
        raise ValueError("The saved Figure 1 summary disagrees with the raw trials.")
    return done


def save_records(path, report):
    report["summary"] = summarize(report["trials"], panel_grids(report["protocol"]))
    settings, timings = report["protocol"], report["summary"]["runtime"]
    if all(e["repeats"] == settings["repeats"]["runtime"] for e in timings):
        report["runtime_plotted_ranks"] = list(settings["ranks"])
    write_json(path, report, indent=1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="parallel accuracy workers (timings are always serial)",
    )
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue saved trials in the output directory")
    mode.add_argument("--plot-only", action="store_true", help="plot saved measurements without fitting")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    cfg = Experiment()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "figure1.json"
    if args.plot_only:
        source = path if path.is_file() else RESULTS / path.name
        print(f"Reading Figure 1 trials from {source}")
        plot_figure(json.loads(source.read_text()), args.output_dir)
        return
    config = protocol(cfg)
    environment = {**numerical_environment(), "platform": platform.platform()}
    if args.resume and path.exists():
        report = json.loads(path.read_text())
        done = validate_report(report, panels=())
    else:
        report = dict(protocol=config, environment=environment, trials=[])
        done = set()
    pending = [(*key, cfg) for key in trial_keys(config) if key not in done]
    if pending and (report["environment"] != environment or report["protocol"] != config):
        parser.error("The saved timing environment differs. Use the same environment or a new --output-dir.")
    accuracy = [task for task in pending if task[0] != "runtime"]
    if accuracy:
        print(f"Running {len(accuracy)} paired accuracy trials.", flush=True)
        for i, row in enumerate(run_tasks(run_trial, accuracy, args.workers), start=1):
            report["trials"].append(row)
            save_records(path, report)
            if i % 10 == 0:
                print(f"Accuracy: {i}/{len(accuracy)} pairs completed.", flush=True)
    for task in (t for t in pending if t[0] == "runtime"):
        print(f"Serial timing at rank {task[1]}, repetition {task[2] + 1}.", flush=True)
        row = run_trial(task)
        report["trials"].append(row)
        save_records(path, report)
        print([(m, round(f["seconds"], 2), f["rank"]) for m, f in row["fits"].items()], flush=True)
    plot_figure(report, args.output_dir)


def plot_figure(report, folder):
    import matplotlib

    validate_report(report)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullLocator

    settings = report["protocol"]
    repeats = settings["repeats"]
    summary = report["summary"]
    styles = {
        "RANSAC": dict(color="#21659a", linestyle="--", marker="x", zorder=4),
        "RANSAC+": dict(color="#b34226", linestyle="-", marker="o", markerfacecolor="white", zorder=3),
    }
    styles = {
        m: {**s, "linewidth": 1.7, "markersize": 5.7, "markeredgewidth": 1.3} for m, s in styles.items()
    }
    dimension = r"True Subspace Dimension ($r^{\star}$)"
    distance = r"Distance from the True Subspace ($\|\mathrm{P}_{\widehat{S}}-\mathrm{P}_{S^\star}\|$)"
    panels = {
        "rank": (dimension, distance, "median_error", "overparam"),
        "noise": (r"Gaussian Noise Intensity ($\sigma^2$)", distance, "median_error", "noisy"),
        "runtime": (dimension, "Runtime (seconds)", "median_seconds", "runtime"),
    }
    plot_style = {
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }

    def draw_panel(ax, panel):
        xlabel, ylabel, field, _ = panels[panel]
        entries = summary[panel]
        grid = [e["value"] for e in entries]
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.grid(axis="y", which="major", color="#dce1e4", linewidth=0.65)
        ax.tick_params(axis="both", length=3, color="#707579", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#899095")
        if panel == "noise":
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(LogFormatterMathtext())
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(grid)
        ax.margins(x=0.085, y=0.12)
        for method in METHODS:
            cells = [e[method] for e in entries]
            vals = [c[field] if c[field] is not None else np.nan for c in cells]
            if panel == "runtime" and repeats[panel] > 1:
                bounds = [c.get("seconds_quartiles", [np.nan, np.nan]) for c in cells]
                lo, hi = np.asarray(bounds).T
                ax.fill_between(grid, lo, hi, color=styles[method]["color"], alpha=0.18, linewidth=0)
            label = "RANSAC (r = r* + 1)" if panel == "rank" and method == "RANSAC" else method
            ax.plot(grid, vals, label=label, **styles[method])
            if panel == "runtime":
                for x, c in zip(grid, cells):
                    if c["timeouts"]:
                        ax.scatter(x, WALL_LIMIT, marker="^", color=styles[method]["color"])
                        ax.annotate(
                            "24 h limit",
                            (x, WALL_LIMIT),
                            xytext=(-2, -10),
                            textcoords="offset points",
                            ha="right",
                            fontsize=7,
                        )
        if panel == "rank":
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.legend(loc="best", fontsize=8.2, handlelength=2.5)

    estimator_note = (
        "RANSAC+ uses the manuscript spectral selection rule and threshold (4.6) "
        "with practical sampling budgets."
    )
    estimator_note += f" Corruption fraction {settings['epsilon']:g}."
    estimator_note += (
        f" Median projector error over {repeats['rank']} trials per rank"
        f" and {repeats['noise']} trials per noise level."
    )
    runtime_note = estimator_note
    if settings.get("runtime_coarse_row_block"):
        runtime_note += (
            f" Runtime shows medians and interquartile ranges over {repeats['runtime']} paired fits per rank. "
            f"Stage 1 evaluates noiseless residuals in blocks of {settings['runtime_coarse_row_block']} rows."
        )
    save_options = {"bbox_inches": "tight", "pad_inches": 0.07}
    # Keep the original panel filenames available for the manuscript's includes.
    panel_dir = folder / "figure1_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(plot_style):
        for panel in panels:
            suffix = panels[panel][3]
            fig, ax = plt.subplots(figsize=(3.85, 3.3), layout="constrained")
            draw_panel(ax, panel)
            fig.savefig(
                panel_dir / f"intro_RANSAC_{suffix}.png",
                dpi=360,
                metadata={"Description": runtime_note if panel == "runtime" else estimator_note},
                bbox_extra_artists=[ax.yaxis.label],
                **save_options,
            )
            plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), layout="constrained")
        for ax, panel in zip(axes, panels, strict=True):
            draw_panel(ax, panel)
        save_options["bbox_extra_artists"] = [ax.yaxis.label for ax in axes]
        fig.savefig(
            folder / "figure1.pdf",
            metadata={"Title": "Figure 1. RANSAC and RANSAC+ comparisons", "Subject": runtime_note},
            **save_options,
        )
        fig.savefig(folder / "figure1.png", dpi=300, metadata={"Description": runtime_note}, **save_options)
        plt.close(fig)


if __name__ == "__main__":
    main()

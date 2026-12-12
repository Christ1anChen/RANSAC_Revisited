"""Generate the Figure 2 heatmap of the Stage 1 dimension ratio.

    python test/figure2.py
    python test/figure2.py --plot-only

Pair the observations, noise and Stage 1 draws across each trial's grid.
Use the rank-ten Table 1 and Figure 1 model, C=2 and the generating noise trace.
"""

import argparse
from dataclasses import asdict
import json
from math import sqrt
from pathlib import Path

from experiment_utils import REPRODUCED, RESULTS, configure_threads, numerical_environment, write_json

if __name__ == "__main__":
    configure_threads()

import numpy as np

from src.ransac_plus import coarse_stage
from synthetic import RANK10_MODEL, gaussian_trial

TRIALS, SEED, COARSE_CONSTANT = 20, 2025, 2.0
CORRUPTION_PERCENT = (*range(0, 50, 5), 49)
NOISE_LEVELS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 0.0)


def run_experiment(setting=RANK10_MODEL, trials=TRIALS, seed=SEED, coarse_constant=COARSE_CONSTANT):
    counts = [p * setting.n // 100 for p in CORRUPTION_PERCENT]
    ranks = np.empty((len(NOISE_LEVELS), len(counts), trials), dtype=int)
    # The final batch may be rank deficient. Keep its size separate from its rank.
    last_batch = np.zeros_like(ranks)
    for trial in range(trials):
        streams = np.random.SeedSequence([seed, trial]).spawn(6)
        _, clean, outliers, order = gaussian_trial(setting, streams[:4])
        noise = np.random.default_rng(streams[4]).standard_normal(clean.shape)
        # Pair each trial across the grid, including Stage 1's sequence of draws.
        for column, count in enumerate(counts):
            mixture = clean.copy()
            indices = order[:count]
            mixture[:, indices] = outliers[:, indices]
            for row, sigma2 in enumerate(NOISE_LEVELS):
                X = mixture if sigma2 == 0 else mixture + sqrt(sigma2 / setting.d) * noise
                stats = {}
                basis = coarse_stage(X, noise_trace=sigma2, C=coarse_constant, seed=streams[5], stats=stats)
                if not stats["ambient_fallback"]:
                    last_batch[row, column, trial] = stats["coarse_batches"][-1]
                ranks[row, column, trial] = basis.shape[1]

    return {
        "protocol": {
            "algorithm": "Algorithm 4.1 (coarse_stage)",
            "setting": asdict(setting),
            "coarse_constant": coarse_constant,
            "noise_trace": "sigma2, the known trace of (sigma2/d) * I_d",
            "noise_order": "Gaussian noise is added to every observation after outlier replacement.",
            "trials_per_cell": trials,
            "seed": seed,
            "pairing": "Independent trials. Each trial shares data, replacement order, Gaussian draws and estimator draws across cells.",
            "epsilon": [p / 100 for p in CORRUPTION_PERCENT],
            "replaced_columns": counts,
            "sigma2": list(NOISE_LEVELS),
        },
        "environment": numerical_environment(),
        "rank_axes": ["sigma2", "epsilon", "trial"],
        "coarse_ranks": ranks.tolist(),
        "accepted_batch_size": last_batch.tolist(),  # Zero indicates the ambient fallback.
        "mean_rank_ratio": (ranks.mean(axis=2) / setting.rank).tolist(),
    }


def plot_figure(report, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    cfg = report["protocol"]
    epsilons, noise_levels = cfg["epsilon"], cfg["sigma2"]
    ranks = np.asarray(report["coarse_ranks"])
    if ranks.shape != (len(noise_levels), len(epsilons), cfg["trials_per_cell"]):
        raise ValueError("The saved rank array does not match the grid and trial count.")
    ratios = ranks.mean(axis=2) / cfg["setting"]["rank"]
    if not np.array_equal(ratios, report["mean_rank_ratio"]):
        raise ValueError("The saved means disagree with the individual trial ranks.")

    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
        mesh = ax.pcolormesh(ratios, cmap="viridis", edgecolors=(1.0, 1.0, 1.0, 0.18), linewidth=0.4)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(len(epsilons)) + 0.5, [str(e) for e in epsilons])
        ax.set_yticks(np.arange(len(noise_levels)) + 0.5, [str(s) for s in noise_levels])
        ax.tick_params(length=0, pad=5)
        ax.set_xlabel(r"Adversarial Corruption Parameter $\epsilon$", labelpad=7)
        ax.set_ylabel(r"Gaussian Noise Intensity $\sigma^2$", labelpad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (row, column), ratio in np.ndenumerate(ratios):
            rgb = np.array(mesh.cmap(mesh.norm(ratio))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = linear @ [0.2126, 0.7152, 0.0722]
            ax.text(
                column + 0.5,
                row + 0.5,
                f"{ratio:.2f}",
                ha="center",
                va="center",
                color="black" if luminance > 0.179 else "white",
                fontsize=9,
            )
        bar = fig.colorbar(mesh, ax=ax, pad=0.025, aspect=26, ticks=MaxNLocator(nbins=6))
        bar.set_label(
            r"Overestimation Ratio of Subspace Dimension $\hat{r} / r^{\star}$", rotation=270, labelpad=14
        )
        bar.outline.set_visible(False)
        save_options = {
            "bbox_inches": "tight",
            "pad_inches": 0.07,
            "bbox_extra_artists": [bar.ax.yaxis.label],
        }
        fig.savefig(folder / "figure2.pdf", **save_options)
        fig.savefig(folder / "figure2.png", dpi=240, **save_options)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED)
    parser.add_argument("--plot-only", action="store_true", help="redraw using the saved ranks")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "figure2.json"
    if args.plot_only:
        source = path if path.is_file() else RESULTS / path.name
        report = json.loads(source.read_text())
    else:
        report = run_experiment()
        write_json(path, report)
    plot_figure(report, args.output_dir)
    ratios = np.asarray(report["mean_rank_ratio"])
    print(
        f"{ratios.size} cells, {report['protocol']['trials_per_cell']} trials per cell. "
        f"Cell means range from {ratios.min():.3f} to {ratios.max():.3f}."
    )
    print(f"Saved Figure 2 in {args.output_dir}")


if __name__ == "__main__":
    main()

"""Check the manuscript summaries using the saved trials, without fitting any models."""

import json
from math import ceil, comb, floor, log, log1p
import unittest

import numpy as np

from experiment_utils import RESULTS, ROOT, clean_draw_chance, index_records, practical_trials
import figure1
import figure2
from report import cap_counts
import section5
import supplement_accuracy as accuracy
import supplement_noise as noise
import supplement_sensitivity as supplement
from synthetic import RANK10_MODEL, Setting
import table1


class ManuscriptResultsTest(unittest.TestCase):
    def check_sensitivity_budget(self, fit, cfg):
        # Compute the target directly from the binomial coefficients for this grid.
        n, cap = cfg["model"]["n"], cfg["trial_cap"]
        batch = ceil(fit["batch_multiplier"] * fit["coarse_rank"])
        p = comb(n - floor(cfg["epsilon"] * n), batch) / comb(n, batch)
        target = ceil(log(cfg["delta"]) / log1p(-p))
        self.assertEqual(fit["batch_size"], batch)
        self.assertEqual(fit["draws"], min(target, cap))
        self.assertEqual(fit["cap_reached"], target >= cap)
        self.assertEqual(fit["cap_binding"], target > cap)

    def check_coarse(self, stats, rank):
        batches = stats["coarse_batches"]
        self.assertEqual(batches, [2**i for i in range(1, len(batches) + 1)])
        if not stats["ambient_fallback"]:
            self.assertLessEqual(rank, batches[-1])

    def check_iterations(self, stats):
        if "iterations_by_rank" in stats:
            counts = stats["iterations_by_rank"]
            limit = stats["cap_per_rank"]
            self.assertEqual(sum(counts), stats["iterations"])
        else:
            counts = [stats["iterations"]]
            limit = stats["iteration_cap"]
        self.assertTrue(all(0 < count <= limit for count in counts))
        self.assertEqual(stats["cap_reached"], limit in counts)
        if "sample_size_counts" in stats:
            self.assertEqual(sum(stats["sample_size_counts"].values()), stats["iterations"])

    def check_figure1_budget(self, cfg, panel, plus, vanilla=None):
        multiplier, minimum = cfg.batch_settings(panel)
        batch = max(minimum, ceil(multiplier * plus["coarse_rank"]))
        n = RANK10_MODEL.n
        draws = practical_trials(n, floor(cfg.epsilon * n), batch, cfg.cap, delta=cfg.delta)
        self.assertEqual(plus["batch_size"], batch)
        self.assertEqual(plus["hypotheses"], draws)
        self.assertEqual(plus["cap"], cfg.cap)
        self.assertEqual(plus["cap_reached"], draws == cfg.cap)
        if vanilla is not None:
            self.check_iterations(vanilla)
            self.assertEqual(vanilla["cap"], cfg.cap)
            self.assertEqual(vanilla["iteration_cap"], cfg.cap)

    def test_table1_validation(self):
        report = json.loads((RESULTS / "table1.json").read_text())
        cfg, rows = report["protocol"], report["trials"]
        self.assertEqual(cfg, table1.protocol())
        self.assertEqual(cfg["epsilon"], [p / 100 for p in range(0, 41, 5)])
        expected = [(i, eps) for i in range(20) for eps in cfg["epsilon"]]
        self.assertCountEqual([(r["trial"], r["epsilon"]) for r in rows], expected)
        summary = table1.summarize(rows)
        self.assertEqual(summary, report["summary"])
        self.assertEqual(table1.latex_table(summary), (RESULTS / "table1.tex").read_text())
        for row in rows:
            self.assertEqual(row["replaced"], round(row["epsilon"] * RANK10_MODEL.n))
            for method in table1.METHODS[:-1]:
                self.check_iterations(row["work"][method])
            plus = row["work"]["RANSAC+"]
            self.check_coarse(plus, row["coarse_rank"])
            batch = table1.batch_size(row["coarse_rank"], row["epsilon"])
            self.assertEqual(row["batch_size"], batch)
            draws = practical_trials(RANK10_MODEL.n, row["replaced"], batch, cfg["cap"], delta=cfg["delta"])
            self.assertEqual(row["plus_trials"], draws)
            self.assertEqual(plus["cap_reached"], draws == cfg["cap"])

    def test_figure1_paired_trials(self):
        report = json.loads((RESULTS / "figure1.json").read_text())
        figure1.validate_report(report)
        protocol = report["protocol"]
        cfg = figure1.Experiment()
        defaults = figure1.protocol(cfg)
        # SIGALRM availability differs on Windows.
        self.assertEqual(protocol, dict(defaults, runtime_limit_seconds=protocol["runtime_limit_seconds"]))
        self.assertEqual((cfg.delta, cfg.cap), (0.01, 20_000))
        self.assertEqual(protocol["maximum_hypotheses"], dict.fromkeys(figure1.GRIDS, cfg.cap))
        self.assertEqual(protocol["clean_batch_miss_target"], cfg.delta)
        self.assertEqual(protocol["plus_noisy_miss_target"], cfg.delta)
        self.assertEqual(protocol["ranks"], [2, 10, 20, 30, 40])
        self.assertEqual(protocol["noise_levels"], [1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        self.assertEqual(protocol["repeats"], dict(rank=20, noise=20, runtime=20))
        for panel in ("rank", "noise"):
            self.assertEqual(protocol["aggregation"][panel], "median projector error")
        trials = report["trials"]
        keys = [(row["panel"], row["value"], row["trial"]) for row in trials]
        expected = [
            (p, x, i)
            for p, values in figure1.GRIDS.items()
            for x in values
            for i in range(protocol["repeats"][p])
        ]
        self.assertCountEqual(keys, expected)
        for panel, entries in report["summary"].items():
            for cell in entries:
                rows = [r for r in trials if r["panel"] == panel and r["value"] == cell["value"]]
                for method in figure1.METHODS:
                    fits = [r["fits"][method] for r in rows]
                    self.assertEqual(len({f["seed"] for f in fits}), 20)
                    self.assertTrue(all(f["status"] == "ok" for f in fits))
                    if panel == "runtime":
                        times = [f["seconds"] for f in fits]
                        self.assertEqual(cell[method]["median_seconds"], np.median(times))
                        np.testing.assert_allclose(
                            cell[method]["seconds_quartiles"], np.percentile(times, [25, 75])
                        )
                    else:
                        self.assertEqual(cell[method]["median_error"], np.median([f["error"] for f in fits]))
        for row in trials:
            vanilla, plus = (row["fits"][method] for method in figure1.METHODS)
            self.assertEqual(row["true_rank"], 10 if row["panel"] == "noise" else row["value"])
            self.check_figure1_budget(cfg, row["panel"], plus, vanilla)
            self.check_coarse(plus, plus["coarse_rank"])
            self.assertEqual(vanilla["supplied_rank"], row["true_rank"] + (row["panel"] == "rank"))
        summary = figure1.summarize(trials)
        self.assertEqual(summary, report["summary"])
        self.assertEqual(report["runtime_plotted_ranks"], protocol["ranks"])
        for trial in range(20):
            noise = [r for r in trials if r["panel"] == "noise" and r["trial"] == trial]
            for method in figure1.METHODS:
                self.assertEqual(len({r["fits"][method]["seed"] for r in noise}), 1)

    def test_figure1_rejects_stale_or_mislabeled_trials(self):
        report = json.loads((RESULTS / "figure1.json").read_text())
        report["protocol"]["maximum_hypotheses"]["noise"] = 1_000
        with self.assertRaisesRegex(ValueError, "settings"):
            figure1.validate_report(report)
        report["protocol"]["maximum_hypotheses"]["noise"] = figure1.Experiment().cap
        rows = report["trials"]
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            figure1.validate_report(report, panels=())
        rows.pop()
        rows.pop()
        report["summary"] = figure1.summarize(rows)
        self.assertEqual(len(figure1.validate_report(report, panels=())), len(rows))
        with self.assertRaisesRegex(ValueError, "Missing"):
            figure1.validate_report(report)
        rows[0]["trial"] = -1
        with self.assertRaisesRegex(ValueError, "outside"):
            figure1.validate_report(report, panels=())

    def test_figure2_coarse_ranks(self):
        report = json.loads((RESULTS / "figure2.json").read_text())
        figure2.validate_report(report)
        ranks = np.asarray(report["coarse_ranks"])
        protocol = report["protocol"]
        self.assertEqual(
            ranks.shape, (len(protocol["sigma2"]), len(protocol["epsilon"]), protocol["trials_per_cell"])
        )
        np.testing.assert_array_equal(
            ranks.mean(axis=2) / protocol["setting"]["rank"], report["mean_rank_ratio"]
        )
        batches = np.asarray(report["accepted_batch_size"])
        self.assertEqual(batches.shape, ranks.shape)
        self.assertTrue(np.all((batches >= ranks) & (batches & (batches - 1) == 0)))
        report["accepted_batch_size"][0][0][0] = 17
        with self.assertRaisesRegex(ValueError, "batch size"):
            figure2.validate_report(report)

    def test_figure2_protocol(self):
        report = json.loads((RESULTS / "figure2.json").read_text())
        cfg = report["protocol"]
        self.assertEqual(Setting(**cfg["setting"]), RANK10_MODEL)
        self.assertEqual(RANK10_MODEL, Setting(n=500, weakest_variance=0.25, outlier_variance=5))
        self.assertEqual(cfg["epsilon"], [p / 100 for p in figure2.CORRUPTION_PERCENT])
        self.assertEqual(cfg["sigma2"], list(figure2.NOISE_LEVELS))
        self.assertEqual(cfg["seed"], figure2.SEED)
        self.assertEqual(cfg["coarse_constant"], figure2.COARSE_CONSTANT)
        self.assertEqual(cfg["trials_per_cell"], figure2.TRIALS)
        ranks = np.asarray(report["coarse_ranks"])
        batches = np.asarray(report["accepted_batch_size"])
        noisy = np.asarray(cfg["sigma2"]) > 0
        np.testing.assert_array_equal(ranks[noisy], batches[noisy])
        self.assertTrue(np.all(ranks[~noisy] <= RANK10_MODEL.rank + RANK10_MODEL.outlier_rank))

    def test_figure2_matches_rank_ten_data(self):
        table = json.loads((RESULTS / "table1.json").read_text())["protocol"]["setting"]
        figure = json.loads((RESULTS / "figure1.json").read_text())["protocol"]
        cfg = json.loads((RESULTS / "figure2.json").read_text())["protocol"]
        self.assertEqual(cfg["setting"], table)
        self.assertEqual(table["d"], figure["ambient_dimensions"]["noise"])
        self.assertEqual(table["rank"], figure["noise_panel_rank"])
        self.assertEqual(table["weakest_variance"], figure["weakest_clean_variance"])
        self.assertEqual(figure["other_clean_variances"], 1)
        for key in ("n", "outlier_rank", "outlier_variance"):
            self.assertEqual(table[key], figure[key])
        self.assertEqual(cfg["replaced_columns"], [p * table["n"] // 100 for p in figure2.CORRUPTION_PERCENT])

    def test_supplementary_accuracy(self):
        report = json.loads((ROOT / "supplement/accuracy.json").read_text())
        table = json.loads((RESULTS / "table1.json").read_text())
        cfg = figure1.Experiment()
        self.assertEqual(report["protocol"], accuracy.protocol(cfg, table))
        timed = report["rank50"]
        self.assertEqual([r["trial"] for r in timed["trials"]], list(range(cfg.runtime_repeats)))
        expected = figure1.summarize(timed["trials"], {"runtime": (50,)})["runtime"][0]
        self.assertEqual(timed["summary"], expected)
        for row in timed["trials"]:
            self.assertEqual(row["true_rank"], 50)
            self.assertEqual(row["fits"]["RANSAC"]["supplied_rank"], 50)
            fit = row["fits"]["RANSAC+"]
            self.check_coarse(fit, fit["coarse_rank"])
            self.check_figure1_budget(cfg, "runtime", fit, row["fits"]["RANSAC"])

        source = {(r["trial"], r["epsilon"]): r for r in table["trials"] if r["epsilon"] >= 0.30}
        self.assertEqual(len(source), 60)
        plus = table["protocol"]["methods"].index("RANSAC+")
        for replay in report["table1"]:
            row = source.pop((replay["trial"], replay["epsilon"]))
            self.assertAlmostEqual(
                replay["probability_any_clean"],
                clean_draw_chance(RANK10_MODEL.n, row["replaced"], row["batch_size"], row["plus_trials"]),
            )
            self.assertEqual(replay["draws"], row["plus_trials"])
            self.assertEqual(replay["batch_size"], row["batch_size"])
            self.assertEqual(replay["coarse_batches"], row["work"]["RANSAC+"]["coarse_batches"])
            self.assertEqual(replay["cap_reached"], row["work"]["RANSAC+"]["cap_reached"])
            self.assertEqual(replay["error"], row["errors"][plus])
            self.assertEqual(replay["final_rank"], row["ranks"][plus])
            self.assertEqual(replay["clean_batches"] > 0, replay["min_outliers"] == 0)
        self.assertFalse(source)
        self.assertEqual(
            list(cap_counts(table, report["table1"])),
            [(0.30, 20, 20, 18, 17, 17), (0.35, 20, 20, 2, 9, 2), (0.40, 20, 20, 2, 1, 0)],
        )

    def test_noise_input_comparison(self):
        report = json.loads((ROOT / "supplement/noise.json").read_text())
        fig = json.loads((RESULTS / "figure1.json").read_text())
        grid = json.loads((ROOT / "supplement/sensitivity.json").read_text())
        checks, reruns = report["figure1"], report["sensitivity"]
        self.assertEqual(noise.summarize(fig, grid, checks, reruns), report["summary"])
        original = index_records((r for r in fig["trials"] if r["panel"] == "noise"), "value", "trial")
        d = fig["protocol"]["ambient_dimensions"]["noise"]
        figure_cfg = figure1.Experiment()
        self.assertEqual(report["protocol"]["figure1_delta"], figure_cfg.delta)
        self.assertEqual(report["protocol"]["figure1_cap"], figure_cfg.cap)
        for check in checks:
            row = original[check["sigma2"], check["trial"]]
            old, known = row["fits"]["RANSAC+"], check["known"]
            self.assertEqual(known["seed"], old["seed"])
            self.assertAlmostEqual(old["noise_trace"], d * old["noise_op_norm"])
            self.assertAlmostEqual(known["noise_trace"], check["sigma2"])
            self.assertAlmostEqual(known["noise_op_norm"], check["sigma2"] / d)
            self.check_coarse(known, known["coarse_rank"])
            self.check_figure1_budget(figure_cfg, "noise", known)
        cfg = grid["protocol"]
        self.assertEqual(report["protocol"]["sensitivity_cap"], cfg["trial_cap"])
        self.assertEqual(report["protocol"]["sensitivity_delta"], cfg["delta"])
        d, n = cfg["model"]["d"], cfg["model"]["n"]
        pairs = index_records(reruns, "trial")
        for row in grid["trials"]:
            check = pairs[row["trial"]]
            self.assertEqual(row["fit_seed"], check["fit_seed"])
            self.assertAlmostEqual(row["noise_op_norm"], row["noise_trace"] / d * (1 + np.sqrt(d / n)) ** 2)
            unscaled = index_records(check["unscaled"], "C", "batch_multiplier")
            population = index_records(check["known"], "C", "batch_multiplier")
            for original in row["fits"]:
                key = original["C"], original["batch_multiplier"]
                plain, known = unscaled[key], population[key]
                for key in ("coarse_batches", "batch_size", "draws", "final_rank", "projector_error"):
                    self.assertEqual(plain[key], original[key])
                for fit in (plain, known):
                    self.check_coarse(fit, fit["coarse_rank"])
                    self.check_sensitivity_budget(fit, cfg)

    def test_supplementary_noise_table(self):
        report = json.loads((ROOT / "supplement/noise.json").read_text())
        grid = json.loads((ROOT / "supplement/sensitivity.json").read_text())
        fits, _ = noise.paired_grid(grid, report["sensitivity"])
        # Recompute the last three columns of Table SM1 from the paired fits.
        for name, expected in (
            ("mad", (104, 666, 0.1264)),
            ("known", (44, 712, 0.1297)),
        ):
            with self.subTest(inputs=name):
                capped = sum(f["cap_reached"] for f in fits[name])
                correct = sum(f["final_rank"] == 10 for f in fits[name])
                median = np.median([f["projector_error"] for f in fits[name]])
                self.assertEqual((capped, correct, round(median, 4)), expected)

    def test_noise_pairing_is_independent_of_file_order(self):
        report = json.loads((ROOT / "supplement/noise.json").read_text())
        fig = json.loads((RESULTS / "figure1.json").read_text())
        grid = json.loads((ROOT / "supplement/sensitivity.json").read_text())
        checks, reruns = report["figure1"][::-1], report["sensitivity"][::-1]
        for row in reruns:
            row["known"].reverse()
        self.assertEqual(noise.summarize(fig, grid, checks, reruns), report["summary"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            noise.summarize(fig, grid, checks[1:], reruns)
        checks[0]["known"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "seeds"):
            noise.summarize(fig, grid, checks, reruns)
        reruns[0]["unscaled"][0] = reruns[0]["unscaled"][1]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            noise.paired_grid(grid, reruns)

    def test_supplementary_grid_and_reference(self):
        report = json.loads((ROOT / "supplement/sensitivity.json").read_text())
        self.assertEqual(report["protocol"], supplement.protocol())
        self.assertEqual(supplement.summarize(report["protocol"], report["trials"]), report["summary"])
        self.assertEqual(len(report["summary"]["cells"]), 36)
        cfg = report["protocol"]
        figure_cfg = figure1.Experiment()
        self.assertEqual((cfg["trial_cap"], cfg["delta"]), (figure_cfg.cap, figure_cfg.delta))
        for trial in report["trials"]:
            for fit in trial["fits"]:
                self.check_coarse(fit, fit["coarse_rank"])
                self.check_sensitivity_budget(fit, cfg)
            for fit in trial["reference"]["fits"]:
                self.check_coarse(fit, fit["coarse_rank"])
                self.assertNotIn("cap_reached", fit)

    def test_supplementary_delta_experiment(self):
        data = json.loads((ROOT / "supplement/sensitivity.json").read_text())
        expected = {0.1: (120, 46, 0.0286), 0.01: (140, 68, 0.0285), 0.001: (159, 97, 0.0283)}
        self.assertEqual(len(data["trials"]), 21)
        errors = {delta: [] for delta in expected}
        for trial in data["trials"]:
            fits = index_records(trial["reference"]["fits"], "delta", expected=expected)
            for delta, fit in fits.items():
                self.assertEqual((fit["batch_size"], fit["draws"]), expected[delta][:2])
                self.assertEqual(fit["final_rank"], 10)
                errors[delta].append(fit["projector_error"])
        for delta, values in errors.items():
            self.assertEqual(round(np.median(values), 4), expected[delta][2])

    def test_sensitivity_rank_counts_and_error_quartiles(self):
        report = json.loads((ROOT / "supplement/sensitivity.json").read_text())
        rank = report["protocol"]["model"]["rank"]
        for cell in report["summary"]["cells"]:
            C, multiplier = cell["C"], cell["batch_multiplier"]
            with self.subTest(C=C, multiplier=multiplier):
                fits = [
                    f
                    for trial in report["trials"]
                    for f in trial["fits"]
                    if (f["C"], f["batch_multiplier"]) == (C, multiplier)
                ]
                self.assertEqual(len(fits), 21)
                misses = [f for f in fits if f["final_rank"] != rank]
                self.assertTrue(all(f["projector_error"] == 1 for f in misses))
                self.assertEqual(cell["correct_rank"], 21 - len(misses))
                self.assertEqual(cell["rank_recovery_rate"], (21 - len(misses)) / 21)
                errors = sorted(f["projector_error"] for f in fits)
                self.assertEqual(cell["median_projector_error"], errors[10])
                self.assertEqual(cell["projector_error_quartiles"], [errors[5], errors[15]])

    def test_table2_pooled_scores_and_example(self):
        report = json.loads((RESULTS / "table2.json").read_text())
        table = (RESULTS / "table2.tex").read_text()
        self.assertEqual(section5.table2(report["methods"]), table)
        self.assertEqual(report["protocol"]["timing"], section5.TIMING_SCOPE)
        self.assertEqual(report["protocol"]["data"], section5.PREPROCESSING)
        self.assertEqual(
            report["protocol"]["baselines"], section5.baseline_protocol(section5.WIDTH * section5.HEIGHT)
        )
        with np.load(RESULTS / "table2_counts.npz") as data:
            frames = data["frame_ids"]
            calibration = report["protocol"]["calibration"]
            np.testing.assert_array_equal(calibration["frame_ids"], section5.CALIBRATION_FRAMES)
            self.assertEqual(calibration["frames_in_score"], 140)
            self.assertEqual(report["protocol"]["fit_frames_inclusive"], [1, 3600])
            self.assertEqual(report["protocol"]["score_frame_count"], 2801)
            np.testing.assert_array_equal(frames, np.arange(800, 3601))
            self.assertEqual(list(data["methods"]), list(section5.METHODS))
            self.assertEqual(list(data["count_order"]), ["TP", "FP", "FN", "TN"])
            for i, method in enumerate(section5.METHODS):
                counts = data["counts"][:, i]
                row = report["methods"][method]
                line = next(line for line in table.splitlines() if line.startswith(method + " &"))
                self.assertGreater(row["fit_seconds"], 0)
                self.assertTrue(line.endswith(f" & {row['fit_seconds']:.2f}" + r" \\"))
                if method == "RANSAC+":
                    self.check_coarse(row, row["coarse_rank"])
                    self.assertEqual(row["cap_reached"], row["hypotheses"] == row["cap"])
                    self.assertIn(rf"$\hat r={row['coarse_rank']},\ \tilde r={row['rank']}$", line)
                else:
                    self.check_iterations(row)
                    self.assertEqual(row["rank"], report["protocol"]["baselines"]["rank"])
                for key, value in section5.scores(counts.sum(axis=0)).items():
                    self.assertEqual(value, row[key])
                example = counts[frames == section5.EXAMPLE][0]
                self.assertEqual(section5.scores(example), row[f"frame_{section5.EXAMPLE}"])

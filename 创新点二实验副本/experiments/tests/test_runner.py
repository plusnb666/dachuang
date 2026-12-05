import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from experiments.run_quantile_mapping import (
    DomainData,
    _build_parser,
    compute_task_diagnostics,
    prepare_task_data,
    run_experiments,
    run_one,
    _write_or_validate_config,
)


def make_values(rows, offset):
    hour = np.arange(rows, dtype=np.float32)
    return np.column_stack(
        [
            offset + 10.0 + np.sin(hour / 12.0),
            20.0 + np.cos(hour / 24.0),
            40.0 + np.sin(hour / 48.0),
            5.0 + np.cos(hour / 8.0),
        ]
    ).astype(np.float32)


class RunnerPreparationTests(unittest.TestCase):
    def test_resume_allows_only_increasing_run_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            settings = {
                "runs": 3,
                "seed_base": 20261016,
                "source_epochs": 100,
                "target_epochs": 100,
            }
            domain_modes = {
                "task": {"source": "csv_timestamp", "target": "csv_timestamp"}
            }
            data_rows = {"task": {"source": 1000, "target": 894}}
            _write_or_validate_config(
                results_dir, settings, domain_modes, data_rows, resume=False
            )

            extended = {**settings, "runs": 5}
            _write_or_validate_config(
                results_dir, extended, domain_modes, data_rows, resume=True
            )
            saved = json.loads(
                (results_dir / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["settings"]["runs"], 5)

            reduced = {**extended, "runs": 3}
            with self.assertRaisesRegex(
                ValueError, "cannot reduce the configured run count"
            ):
                _write_or_validate_config(
                    results_dir, reduced, domain_modes, data_rows, resume=True
                )

            changed = {**extended, "target_epochs": 99}
            with self.assertRaisesRegex(
                ValueError, "configuration mismatch for settings"
            ):
                _write_or_validate_config(
                    results_dir, changed, domain_modes, data_rows, resume=True
                )

    def test_runner_script_help_works_from_copy_root(self):
        script = Path(__file__).resolve().parents[1] / "run_quantile_mapping.py"
        copy_root = script.parents[1]
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=copy_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--results-dir", result.stdout)

    def test_target_test_rows_are_not_used_to_fit_transforms(self):
        source_values = make_values(2000, 100.0)
        target_values = make_values(894, 1000.0)
        prepared = prepare_task_data(
            source_values=source_values,
            target_values=target_values,
            method="quantile",
            sequence_length=5,
            running_days=7,
            testing_days=30,
        )
        self.assertEqual(prepared.source_fit_rows, 1800)
        self.assertEqual(prepared.target_train_count, 168)
        self.assertEqual(prepared.target_test_count, 720)
        self.assertEqual(prepared.transform.source_fit_rows, prepared.source_fit_rows)
        self.assertEqual(prepared.transform.target_fit_rows, prepared.target_fit_rows)
        self.assertEqual(prepared.transform.target_fit_rows, 173)
        np.testing.assert_allclose(
            prepared.transform.target_scaler.mean_,
            target_values[:173].mean(axis=0),
            rtol=1e-5,
        )

    def test_calendar_marks_follow_the_same_window_indices(self):
        source_values = make_values(2000, 100.0)
        target_values = make_values(894, 1000.0)

        def make_marks(rows):
            hours = np.arange(rows)
            return np.column_stack(
                [
                    np.ones(rows, dtype=np.int64),
                    hours % 28 + 1,
                    hours % 7,
                    hours % 24,
                ]
            )

        target_marks = make_marks(len(target_values))
        prepared = prepare_task_data(
            source_values=source_values,
            target_values=target_values,
            source_time_marks=make_marks(len(source_values)),
            target_time_marks=target_marks,
            method="quantile",
            sequence_length=5,
            running_days=7,
            testing_days=30,
        )
        first_window_marks = prepared.target_train.tensors[2][0].numpy()
        np.testing.assert_array_equal(first_window_marks, target_marks[:5])

    def test_diagnostics_reject_target_shorter_than_requested_window(self):
        def make_domain(name, rows):
            timestamps = pd.date_range("2020-01-01", periods=rows, freq="h")
            marks = np.column_stack(
                [
                    timestamps.month,
                    timestamps.day,
                    timestamps.dayofweek,
                    timestamps.hour,
                ]
            )
            return DomainData(
                name=name,
                values=make_values(rows, 100.0),
                time_marks=marks,
                day_ids=(timestamps.normalize().asi8 // (24 * 60 * 60 * 1_000_000_000)),
                timestamps=timestamps,
                time_mark_source="csv_timestamp",
            )

        with self.assertRaisesRegex(ValueError, "at least 894"):
            compute_task_diagnostics(
                "synthetic",
                make_domain("source", 2000),
                make_domain("target", 100),
            )

    def test_one_run_returns_finite_metrics_losses_and_predictions(self):
        prepared = prepare_task_data(
            source_values=make_values(2000, 100.0),
            target_values=make_values(894, 1000.0),
            method="quantile",
            sequence_length=5,
            running_days=7,
            testing_days=30,
        )
        metric_row, loss_rows, prediction_rows = run_one(
            prepared=prepared,
            task="synthetic",
            model_name="LSTM",
            condition="quantile",
            seed=42,
            source_epochs=1,
            target_epochs=1,
            source_batch_size=32,
            target_batch_size=16,
            learning_rate=0.001,
            device="cpu",
            max_batches_per_epoch=1,
        )
        self.assertEqual(metric_row["seed"], 42)
        self.assertTrue(
            all(np.isfinite(metric_row[name]) for name in ("MAE", "MAPE", "RMSE", "R2"))
        )
        self.assertEqual({row["phase"] for row in loss_rows}, {"source", "target"})
        self.assertEqual(len(prediction_rows), 720)

    def test_one_run_accepts_a_weighted_source_sampler(self):
        prepared = prepare_task_data(
            source_values=make_values(2000, 100.0),
            target_values=make_values(894, 1000.0),
            method="quantile",
            sequence_length=5,
            running_days=7,
            testing_days=30,
        )
        sampler = WeightedRandomSampler(
            torch.ones(len(prepared.source_train), dtype=torch.double),
            num_samples=len(prepared.source_train),
            replacement=True,
        )

        metric_row, loss_rows, prediction_rows = run_one(
            prepared=prepared,
            task="synthetic",
            model_name="LSTM",
            condition="quantile_weighted",
            seed=42,
            source_epochs=1,
            target_epochs=1,
            source_batch_size=32,
            target_batch_size=16,
            learning_rate=0.001,
            device="cpu",
            max_batches_per_epoch=1,
            source_sampler=sampler,
        )

        self.assertTrue(np.isfinite(metric_row["MAE"]))
        self.assertEqual({row["phase"] for row in loss_rows}, {"source", "target"})
        self.assertEqual(len(prediction_rows), 720)

    def test_pilot_persists_metrics_diagnostics_and_plot(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory) / "pilot"
            args = _build_parser().parse_args(
                [
                    "--results-dir",
                    str(results_dir),
                    "--tasks",
                    "panama2tetouan_region1",
                    "--models",
                    "LSTM",
                    "--conditions",
                    "quantile",
                    "--runs",
                    "1",
                    "--source-epochs",
                    "1",
                    "--target-epochs",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
            run_experiments(args)
            metrics = pd.read_csv(results_dir / "raw_metrics.csv")
            diagnostics = pd.read_csv(results_dir / "domain_diagnostics.csv")
            predictions = pd.read_csv(results_dir / "prediction_series.csv")
            transform_metadata = pd.read_csv(
                results_dir / "transform_metadata.csv"
            )
            self.assertEqual(len(metrics), 1)
            self.assertEqual(len(transform_metadata), 1)
            self.assertTrue(
                {"task", "model", "condition", "seed", "MAE", "MAPE", "RMSE", "R2"}
                <= set(metrics.columns)
            )
            self.assertEqual(set(diagnostics["stage"]), {"before", "after"})
            self.assertEqual(len(predictions), 720)
            losses_before_resume = pd.read_csv(
                results_dir / "loss_curves_raw.csv"
            )
            self.assertGreater(len(losses_before_resume), 0)
            self.assertTrue(
                list(results_dir.glob("*quantile_load_distribution.png"))
            )
            (results_dir / "prediction_series.csv").unlink()
            args.resume = True
            run_experiments(args)
            predictions = pd.read_csv(results_dir / "prediction_series.csv")
            self.assertEqual(len(predictions), 720)
            self.assertEqual(len(pd.read_csv(results_dir / "raw_metrics.csv")), 1)
            self.assertEqual(
                len(pd.read_csv(results_dir / "loss_curves_raw.csv")),
                len(losses_before_resume),
            )
            original_seed = int(metrics.iloc[0]["seed"])
            args.runs = 2
            run_experiments(args)
            metrics = pd.read_csv(results_dir / "raw_metrics.csv")
            self.assertEqual(len(metrics), 2)
            self.assertEqual(metrics["seed"].nunique(), 2)
            self.assertEqual(int((metrics["seed"] == original_seed).sum()), 1)
            self.assertEqual(
                set(metrics["seed"]), {args.seed_base, args.seed_base + 1}
            )
            losses = pd.read_csv(results_dir / "loss_curves_raw.csv")
            self.assertEqual(len(losses), 2 * len(losses_before_resume))
            self.assertEqual(
                losses.groupby(["task", "model", "condition", "seed"]).size().nunique(),
                1,
            )
            predictions = pd.read_csv(results_dir / "prediction_series.csv")
            self.assertEqual(len(predictions), 1440)
            saved = json.loads(
                (results_dir / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["settings"]["runs"], 2)


if __name__ == "__main__":
    unittest.main()

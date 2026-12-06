import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from experiments.run_quantile_model_fusion import main as run_model_fusion_cli
from experiments.model_fusion_runner import (
    build_model_fusion_outputs,
    run_model_fusion,
)


SOURCE_TASKS = (
    "panama2tetouan_region1",
    "region2_2_region1",
    "region3_2_region1",
)


class ModelFusionRunnerTests(unittest.TestCase):
    def test_model_fusion_script_help_works_from_copy_root(self):
        script = Path(__file__).resolve().parents[1] / "run_quantile_model_fusion.py"
        copy_root = script.parents[1]
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=copy_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--input-results-dir", result.stdout)
        self.assertIn("--output-dir", result.stdout)

    @patch("experiments.run_quantile_model_fusion.run_model_fusion")
    def test_cli_defaults_to_formal_fusion_directories(self, run_fusion):
        run_fusion.return_value = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        run_model_fusion_cli([])

        input_path, output_path = run_fusion.call_args.args
        copy_root = Path(__file__).resolve().parents[2]
        expected_input_path = (
            copy_root
            / "results"
            / "quantile_fusion_source_inputs_5seeds"
        )
        expected_output_path = (
            copy_root
            / "results"
            / "quantile_model_fusion_formal_5seeds"
        )
        self.assertEqual(input_path, expected_input_path.resolve())
        self.assertEqual(output_path, expected_output_path.resolve())

    def make_predictions(self):
        rows = []
        for task, prediction in zip(SOURCE_TASKS, (10.0, 20.0, 40.0)):
            for test_index, actual in enumerate((12.0, 22.0)):
                rows.append(
                    {
                        "task": task,
                        "model": "LSTM",
                        "condition": "quantile",
                        "seed": 20261016,
                        "test_index": test_index,
                        "timestamp": f"2025-01-01T0{test_index}:00:00",
                        "actual": actual,
                        "prediction": prediction + test_index,
                    }
                )
        return pd.DataFrame(rows)

    def make_diagnostics(self):
        rows = []
        scores = {
            SOURCE_TASKS[0]: (0.2, 0.5, 0.2),
            SOURCE_TASKS[1]: (0.7, 0.4, 0.5),
            SOURCE_TASKS[2]: (0.5, 0.1, 0.3),
        }
        for task, (pearson, mmd, overlap) in scores.items():
            rows.extend(
                [
                    {
                        "task": task,
                        "stage": "before",
                        "pearson": pearson / 2,
                        "mmd_rbf": mmd * 2,
                        "peak_hour_overlap": overlap / 2,
                    },
                    {
                        "task": task,
                        "stage": "after",
                        "pearson": pearson,
                        "mmd_rbf": mmd,
                        "peak_hour_overlap": overlap,
                    },
                ]
            )
        return pd.DataFrame(rows)

    def test_builds_equal_and_metric_weighted_prediction_outputs(self):
        weights, predictions, metrics = build_model_fusion_outputs(
            self.make_predictions(), self.make_diagnostics()
        )

        self.assertEqual(set(weights["condition"]), {
            "quantile_equal",
            "quantile_pearson",
            "quantile_mmd_rbf",
            "quantile_peak_hour_overlap",
        })
        self.assertEqual(set(predictions["condition"]), set(weights["condition"]))
        self.assertEqual(len(metrics), 4)
        self.assertEqual(set(metrics["seed"]), {20261016})
        self.assertEqual(set(metrics["n_samples"]), {2})

        mmd_weights = weights[weights["condition"] == "quantile_mmd_rbf"]
        mmd_weights = mmd_weights.set_index("source_task")["weight"]
        self.assertGreater(
            mmd_weights[SOURCE_TASKS[2]], mmd_weights[SOURCE_TASKS[0]]
        )

    def test_model_fusion_uses_only_after_quantile_diagnostics(self):
        diagnostics = self.make_diagnostics()
        diagnostics.loc[diagnostics["stage"] == "before", "pearson"] = 0.99

        weights, _, _ = build_model_fusion_outputs(
            self.make_predictions(), diagnostics
        )

        pearson_weights = weights[weights["condition"] == "quantile_pearson"]
        pearson_weights = pearson_weights.set_index("source_task")["weight"]
        self.assertGreater(
            pearson_weights[SOURCE_TASKS[1]], pearson_weights[SOURCE_TASKS[0]]
        )

    def test_model_fusion_rejects_missing_after_diagnostic_rows(self):
        diagnostics = self.make_diagnostics()
        diagnostics = diagnostics[
            ~(
                (diagnostics["task"] == SOURCE_TASKS[-1])
                & (diagnostics["stage"] == "after")
            )
        ]

        with self.assertRaisesRegex(ValueError, "exactly one after row"):
            build_model_fusion_outputs(self.make_predictions(), diagnostics)

    def test_model_fusion_cli_writes_outputs_and_rejects_reuse(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_dir = Path(temporary_directory) / "input"
            output_dir = Path(temporary_directory) / "output"
            input_dir.mkdir()
            settings = {
                "tasks": list(SOURCE_TASKS),
                "models": ["LSTM"],
                "conditions": ["quantile"],
                "runs": 1,
                "testing_days": 1,
            }
            (input_dir / "run_config.json").write_text(
                json.dumps({"settings": settings}), encoding="utf-8"
            )
            diagnostics = self.make_diagnostics()
            diagnostics.to_csv(input_dir / "domain_diagnostics.csv", index=False)
            predictions = []
            for task, prediction in zip(SOURCE_TASKS, (10.0, 20.0, 30.0)):
                for test_index in range(24):
                    predictions.append(
                        {
                            "task": task,
                            "model": "LSTM",
                            "condition": "quantile",
                            "seed": 20261016,
                            "test_index": test_index,
                            "timestamp": f"2025-01-01T{test_index:02d}:00:00",
                            "actual": 100.0 + test_index,
                            "prediction": prediction + test_index,
                        }
                    )
            pd.DataFrame(predictions).to_csv(
                input_dir / "prediction_series.csv", index=False
            )

            weights, fused, metrics = run_model_fusion(input_dir, output_dir)

            self.assertEqual(len(weights), 12)
            self.assertEqual(len(fused), 96)
            self.assertEqual(len(metrics), 4)
            self.assertTrue(
                (output_dir / "model_fusion_weights.csv").is_file()
            )
            self.assertTrue(
                (output_dir / "model_fusion_predictions.csv").is_file()
            )
            self.assertTrue((output_dir / "model_fusion_metrics.csv").is_file())
            self.assertTrue((output_dir / "run_config.json").is_file())
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                run_model_fusion(input_dir, output_dir)


if __name__ == "__main__":
    unittest.main()

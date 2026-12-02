import subprocess
import sys
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyze_quantile_mapping import (
    compare_conditions,
    summarize_metrics,
    write_report,
)


def make_metrics():
    return pd.DataFrame(
        [
            {
                "task": "t1",
                "model": "LSTM",
                "condition": "minmax",
                "seed": 1,
                "MAE": 10.0,
                "MAPE": 0.1,
                "RMSE": 12.0,
                "R2": 0.8,
                "runtime_seconds": 2.0,
            },
            {
                "task": "t1",
                "model": "LSTM",
                "condition": "minmax",
                "seed": 2,
                "MAE": 12.0,
                "MAPE": 0.2,
                "RMSE": 14.0,
                "R2": 0.7,
                "runtime_seconds": 4.0,
            },
            {
                "task": "t1",
                "model": "LSTM",
                "condition": "quantile",
                "seed": 1,
                "MAE": 8.0,
                "MAPE": 0.08,
                "RMSE": 10.0,
                "R2": 0.9,
                "runtime_seconds": 3.0,
            },
            {
                "task": "t1",
                "model": "LSTM",
                "condition": "quantile",
                "seed": 2,
                "MAE": 9.0,
                "MAPE": 0.09,
                "RMSE": 11.0,
                "R2": 0.85,
                "runtime_seconds": 5.0,
            },
        ]
    )


class AnalysisTests(unittest.TestCase):
    def test_analyzer_script_help_works_from_copy_root(self):
        script = Path(__file__).resolve().parents[1] / "analyze_quantile_mapping.py"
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

    def test_summary_has_one_row_per_task_model_condition(self):
        summary = summarize_metrics(make_metrics())
        self.assertEqual(len(summary), 2)
        self.assertTrue(
            {"MAE_mean", "MAE_std", "R2_mean", "R2_std"} <= set(summary.columns)
        )
        minmax = summary[summary["condition"] == "minmax"].iloc[0]
        self.assertEqual(minmax["MAE_mean"], 11.0)
        self.assertAlmostEqual(minmax["MAE_std"], np.sqrt(2.0))

    def test_comparisons_pair_by_seed_and_report_missing_pairs(self):
        metrics = make_metrics()
        comparisons = compare_conditions(metrics)
        self.assertEqual(len(comparisons), 4)
        self.assertTrue(
            {"metric", "paired_t_p", "wilcoxon_p", "paired_n"}
            <= set(comparisons.columns)
        )
        self.assertTrue((comparisons["paired_n"] == 2).all())

        partial = metrics.drop(
            metrics[
                (metrics["condition"] == "quantile") & (metrics["seed"] == 2)
            ].index
        )
        partial_comparisons = compare_conditions(partial)
        self.assertTrue((partial_comparisons["paired_n"] == 1).all())
        self.assertTrue(
            (partial_comparisons["missing_pair_seeds"] == "2").all()
        )
        self.assertTrue(partial_comparisons["paired_t_p"].isna().all())

    def test_identical_paired_values_have_wilcoxon_p_value_one(self):
        metrics = make_metrics()
        for seed in (1, 2):
            baseline = metrics[
                (metrics["condition"] == "minmax") & (metrics["seed"] == seed)
            ].iloc[0]
            row_index = metrics[
                (metrics["condition"] == "quantile") & (metrics["seed"] == seed)
            ].index[0]
            metrics.loc[row_index, ["MAE", "MAPE", "RMSE", "R2"]] = baseline[
                ["MAE", "MAPE", "RMSE", "R2"]
            ].to_numpy()
        comparisons = compare_conditions(metrics)
        self.assertTrue((comparisons["wilcoxon_statistic"] == 0.0).all())
        self.assertTrue((comparisons["wilcoxon_p"] == 1.0).all())

    def test_report_lists_missing_runs_and_only_links_existing_files(self):
        metrics = make_metrics().drop(
            make_metrics()[
                (make_metrics()["condition"] == "quantile")
                & (make_metrics()["seed"] == 2)
            ].index
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_dir = root / "results"
            results_dir.mkdir()
            (results_dir / "run_config.json").write_text(
                json.dumps(
                    {
                        "settings": {
                            "tasks": ["t1"],
                            "models": ["LSTM"],
                            "conditions": ["minmax", "quantile"],
                            "runs": 2,
                            "source_epochs": 1,
                            "target_epochs": 1,
                            "seed_base": 1,
                            "running_days": 7,
                            "testing_days": 30,
                            "sequence_length": 5,
                            "device": "cpu",
                            "max_batches_per_epoch": None,
                        },
                        "data_rows": {"t1": {"source": 2000, "target": 894}},
                    }
                ),
                encoding="utf-8",
            )
            metrics.to_csv(results_dir / "raw_metrics.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "task": "t1",
                        "stage": "before",
                        "pearson": 0.1,
                        "mmd_rbf": 0.8,
                        "peak_hour_overlap": 0.2,
                    },
                    {
                        "task": "t1",
                        "stage": "after",
                        "pearson": 0.5,
                        "mmd_rbf": 0.2,
                        "peak_hour_overlap": 0.4,
                    },
                ]
            ).to_csv(results_dir / "domain_diagnostics.csv", index=False)
            prediction_rows = []
            for condition, seeds in (("minmax", (1, 2)), ("quantile", (1,))):
                for seed in seeds:
                    for test_index in range(2):
                        prediction_rows.append(
                            {
                                "task": "t1",
                                "model": "LSTM",
                                "condition": condition,
                                "seed": seed,
                                "test_index": test_index,
                                "actual": 10.0 + test_index,
                                "prediction": 9.0 + seed + test_index,
                            }
                        )
            pd.DataFrame(prediction_rows).to_csv(
                results_dir / "prediction_series.csv", index=False
            )

            report_path = root / "report.md"
            write_report(results_dir, report_path)
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("缺少运行组合数：1", report)
            self.assertIn("## 预测性能", report)
            self.assertIn("每组 2 个随机种子", report)
            self.assertNotIn("单种子 pilot", report)
            self.assertLess(report.index("| t1 | 映射前"), report.index("| t1 | 映射后"))
            self.assertEqual(len(list(results_dir.glob("*_predictions.png"))), 2)
            for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)", report):
                self.assertTrue((report_path.parent / link).exists(), link)


if __name__ == "__main__":
    unittest.main()

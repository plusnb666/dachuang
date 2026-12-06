import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from experiments.analyze_quantile_similarity_fusion import (
    compare_fusion_methods,
    main as analyze_fusion_cli,
    summarize_fusion_metrics,
    write_report,
)


def make_fusion_metrics():
    rows = []
    for model in ("LSTM", "GRU"):
        for condition, offset in (
            ("quantile_equal", 0.0),
            ("quantile_pearson", -1.0),
            ("quantile_mmd_rbf", -2.0),
        ):
            for seed in (1, 2):
                rows.append(
                    {
                        "task": "multisource_to_tetouan_region1",
                        "model": model,
                        "condition": condition,
                        "seed": seed,
                        "MAE": 10.0 + offset + seed,
                        "MAPE": 1.0 + offset + seed,
                        "RMSE": 12.0 + offset + seed,
                        "R2": 0.5 - offset / 100 + seed / 100,
                    }
                )
    return pd.DataFrame(rows)


class SimilarityFusionAnalysisTests(unittest.TestCase):
    @patch("experiments.analyze_quantile_similarity_fusion.write_report")
    def test_cli_defaults_to_formal_fusion_directories(self, write_report_mock):
        output_path = Path(tempfile.gettempdir()) / "fusion_report.md"
        write_report_mock.return_value = output_path

        analyze_fusion_cli(["--output", str(output_path)])

        input_path, model_path, data_path, _ = write_report_mock.call_args.args
        results_dir = Path(__file__).resolve().parents[2] / "results"
        self.assertEqual(
            input_path,
            (results_dir / "quantile_fusion_source_inputs_5seeds").resolve(),
        )
        self.assertEqual(
            model_path,
            (results_dir / "quantile_model_fusion_formal_5seeds").resolve(),
        )
        self.assertEqual(
            data_path,
            (results_dir / "quantile_multisource_formal_5seeds").resolve(),
        )

    def test_summary_has_one_row_per_model_and_fusion_method(self):
        summary = summarize_fusion_metrics(make_fusion_metrics(), "model-level")

        self.assertEqual(len(summary), 6)
        self.assertTrue((summary["fusion_level"] == "model-level").all())
        self.assertTrue((summary["runs"] == 2).all())
        self.assertIn("MAE_std", summary.columns)

    def test_paired_comparisons_use_seeds_against_equal_weight(self):
        metrics = make_fusion_metrics()
        comparisons = compare_fusion_methods(metrics, "data-level")

        self.assertEqual(len(comparisons), 16)
        self.assertTrue((comparisons["paired_n"] == 2).all())
        self.assertEqual(set(comparisons["baseline"]), {"quantile_equal"})
        self.assertEqual(set(comparisons["fusion_level"]), {"data-level"})

    def test_paired_comparisons_report_seeds_missing_from_both_conditions(self):
        metrics = make_fusion_metrics()
        metrics = metrics[metrics["seed"] == 1]

        comparisons = compare_fusion_methods(
            metrics, "model-level", expected_seeds=(1, 2, 3)
        )

        self.assertTrue((comparisons["paired_n"] == 1).all())
        self.assertTrue((comparisons["missing_pair_seeds"] == "2;3").all())

    def test_report_separates_fusion_levels_and_links_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            single_dir = root / "single"
            model_dir = root / "model"
            data_dir = root / "data_pilot"
            for directory in (single_dir, model_dir, data_dir):
                directory.mkdir()

            single_metrics = make_fusion_metrics().iloc[:2].copy()
            single_metrics["task"] = "region2_2_region1"
            single_metrics["condition"] = "quantile"
            single_metrics.to_csv(single_dir / "raw_metrics.csv", index=False)
            (single_dir / "run_config.json").write_text(
                json.dumps({"settings": {"runs": 2, "conditions": ["quantile"]}}),
                encoding="utf-8",
            )

            model_metrics = make_fusion_metrics()
            model_metrics.to_csv(model_dir / "model_fusion_metrics.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "condition": "quantile_pearson",
                        "source_task": "region2_2_region1",
                        "weight": 0.6,
                    }
                ]
            ).to_csv(model_dir / "model_fusion_weights.csv", index=False)

            data_metrics = make_fusion_metrics().iloc[:6].copy()
            data_metrics = data_metrics[data_metrics["condition"] == "quantile_equal"]
            data_metrics.to_csv(data_dir / "raw_metrics.csv", index=False)
            (data_dir / "run_config.json").write_text(
                json.dumps(
                    {
                        "settings": {
                            "runs": 1,
                            "models": ["LSTM"],
                            "conditions": ["quantile_equal"],
                            "max_batches_per_epoch": 1,
                        }
                    }
                ),
                encoding="utf-8",
            )

            report_path = root / "fusion_report.md"
            write_report(single_dir, model_dir, data_dir, report_path)

            report = report_path.read_text(encoding="utf-8")
            self.assertIn("模型级融合", report)
            self.assertIn("数据级融合", report)
            self.assertIn("pilot", report)
            self.assertIn("region2_2_region1", report)
            self.assertTrue((root / "fusion_metrics_summary.csv").is_file())
            self.assertTrue((root / "fusion_paired_tests.csv").is_file())
            for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)", report):
                self.assertTrue((report_path.parent / link).exists(), link)

            formal_config = json.loads(
                (data_dir / "run_config.json").read_text(encoding="utf-8")
            )
            formal_config["settings"].update(
                {
                    "runs": 5,
                    "source_epochs": 100,
                    "target_epochs": 100,
                    "max_batches_per_epoch": None,
                }
            )
            (data_dir / "run_config.json").write_text(
                json.dumps(formal_config), encoding="utf-8"
            )
            formal_report_path = root / "formal_report.md"
            write_report(single_dir, model_dir, data_dir, formal_report_path)

            formal_report = formal_report_path.read_text(encoding="utf-8")
            self.assertIn("当前结果类型：正式训练", formal_report)
            self.assertIn("数据级结果来自正式多种子训练（5 个种子）", formal_report)
            self.assertNotIn("pilot 结果仅用于流程验证", formal_report)


if __name__ == "__main__":
    unittest.main()

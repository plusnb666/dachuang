import unittest

import numpy as np
import pandas as pd

from experiments.similarity_fusion import (
    build_sample_weights,
    compute_equal_weights,
    compute_similarity_weights,
    fuse_prediction_frame,
    forecast_metrics,
)


SOURCE_TASKS = (
    "panama2tetouan_region1",
    "region2_2_region1",
    "region3_2_region1",
)


class SimilarityWeightTests(unittest.TestCase):
    def test_pearson_and_overlap_weights_follow_similarity_direction(self):
        scores = {"source_a": 0.25, "source_b": 0.75}

        pearson = compute_similarity_weights(scores, "pearson")
        overlap = compute_similarity_weights(scores, "peak_hour_overlap")

        self.assertAlmostEqual(pearson["source_a"], 0.25)
        self.assertAlmostEqual(pearson["source_b"], 0.75)
        self.assertEqual(pearson, overlap)

    def test_mmd_weights_follow_inverse_distance(self):
        weights = compute_similarity_weights(
            {"source_a": 1.0, "source_b": 3.0}, "mmd_rbf"
        )

        self.assertAlmostEqual(weights["source_a"], 0.75)
        self.assertAlmostEqual(weights["source_b"], 0.25)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_equal_weights_are_independent_of_source_order(self):
        weights = compute_equal_weights(("source_b", "source_a", "source_c"))

        self.assertEqual(tuple(weights), ("source_b", "source_a", "source_c"))
        for weight in weights.values():
            self.assertAlmostEqual(weight, 1.0 / 3.0)

    def test_similarity_weights_reject_invalid_metric_scores(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            compute_similarity_weights(
                {"source_a": float("nan")}, "pearson"
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            compute_similarity_weights({"source_a": -0.1}, "mmd_rbf")
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            compute_similarity_weights(
                {"source_a": 1.1}, "peak_hour_overlap"
            )
        with self.assertRaisesRegex(ValueError, "positive total"):
            compute_similarity_weights(
                {"source_a": -0.2, "source_b": -0.1}, "pearson"
            )

    def test_sample_weights_assign_configured_mass_to_each_domain(self):
        sample_weights = build_sample_weights(
            {"source_a": 2, "source_b": 6},
            {"source_a": 0.25, "source_b": 0.75},
        )

        self.assertEqual(sample_weights.shape, (8,))
        self.assertAlmostEqual(float(sample_weights[:2].sum()), 0.25)
        self.assertAlmostEqual(float(sample_weights[2:].sum()), 0.75)
        self.assertAlmostEqual(float(sample_weights.sum()), 1.0)

    def test_sample_weights_reject_mismatched_domains(self):
        with self.assertRaisesRegex(ValueError, "same source domains"):
            build_sample_weights(
                {"source_a": 2, "source_b": 6},
                {"source_a": 1.0},
            )


class PredictionFusionTests(unittest.TestCase):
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

    def test_fusion_combines_predictions_and_preserves_target_rows(self):
        weights = {
            SOURCE_TASKS[0]: 0.5,
            SOURCE_TASKS[1]: 0.3,
            SOURCE_TASKS[2]: 0.2,
        }

        fused = fuse_prediction_frame(self.make_predictions(), weights, "pearson")

        self.assertEqual(len(fused), 2)
        self.assertTrue(np.allclose(fused["prediction"], (19.0, 20.0)))
        self.assertEqual(fused["actual"].tolist(), [12.0, 22.0])
        self.assertEqual(fused["condition"].unique().tolist(), ["quantile_pearson"])

    def test_fusion_rejects_misaligned_actual_targets(self):
        predictions = self.make_predictions()
        predictions.loc[
            (predictions["task"] == SOURCE_TASKS[1])
            & (predictions["test_index"] == 0),
            "actual",
        ] = 13.0

        with self.assertRaisesRegex(ValueError, "actual targets do not align"):
            fuse_prediction_frame(
                predictions,
                compute_equal_weights(SOURCE_TASKS),
                "equal",
            )

    def test_fusion_rejects_missing_sources(self):
        predictions = self.make_predictions()
        predictions = predictions[predictions["task"] != SOURCE_TASKS[-1]]

        with self.assertRaisesRegex(ValueError, "source domains do not match"):
            fuse_prediction_frame(
                predictions,
                compute_equal_weights(SOURCE_TASKS),
                "equal",
            )

    def test_forecast_metrics_return_finite_values(self):
        metrics = forecast_metrics(
            np.asarray([10.0, 20.0, 30.0]),
            np.asarray([11.0, 18.0, 33.0]),
        )

        self.assertAlmostEqual(metrics["MAE"], 2.0)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(14.0 / 3.0))
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))


if __name__ == "__main__":
    unittest.main()

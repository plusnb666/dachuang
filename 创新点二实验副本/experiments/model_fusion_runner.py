import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.similarity_fusion import (
    compute_equal_weights,
    compute_similarity_weights,
    forecast_metrics,
    fuse_prediction_frame,
)


DIAGNOSTIC_COLUMNS = (
    "task",
    "stage",
    "pearson",
    "mmd_rbf",
    "peak_hour_overlap",
)
WEIGHT_METHODS = (
    ("pearson", "pearson"),
    ("mmd_rbf", "mmd_rbf"),
    ("peak_hour_overlap", "peak_hour_overlap"),
)


def _after_diagnostic_scores(diagnostics, source_tasks):
    missing_columns = set(DIAGNOSTIC_COLUMNS) - set(diagnostics.columns)
    if missing_columns:
        raise ValueError(
            f"diagnostics are missing columns: {sorted(missing_columns)}"
        )
    after = diagnostics[diagnostics["stage"] == "after"]
    if set(after["task"]) != set(source_tasks) or len(after) != len(source_tasks):
        raise ValueError("diagnostics must contain exactly one after row per source")
    if after["task"].duplicated().any():
        raise ValueError("diagnostics contain duplicate after rows per source")

    scores = {}
    for metric, column in (
        ("pearson", "pearson"),
        ("mmd_rbf", "mmd_rbf"),
        ("peak_hour_overlap", "peak_hour_overlap"),
    ):
        scores[metric] = {
            row.task: row.score
            for row in after[["task", column]]
            .rename(columns={column: "score"})
            .itertuples(index=False)
        }
    return scores


def build_model_fusion_outputs(predictions, diagnostics):
    if "task" not in predictions.columns:
        raise ValueError("prediction rows must contain source task names")
    source_tasks = tuple(sorted(predictions["task"].unique()))
    if len(source_tasks) < 2:
        raise ValueError("model-level fusion requires at least two source domains")
    scores = _after_diagnostic_scores(diagnostics, source_tasks)

    weights_by_method = {"equal": compute_equal_weights(source_tasks)}
    for method, metric in WEIGHT_METHODS:
        weights_by_method[method] = compute_similarity_weights(
            scores[metric], metric
        )

    weight_rows = []
    prediction_frames = []
    for method, weights in weights_by_method.items():
        metric = next(
            (metric_name for method_name, metric_name in WEIGHT_METHODS if method_name == method),
            "equal",
        )
        for source in source_tasks:
            weight_rows.append(
                {
                    "condition": f"quantile_{method}",
                    "metric": metric,
                    "source_task": source,
                    "score": scores[metric][source] if metric != "equal" else np.nan,
                    "weight": weights[source],
                }
            )
        prediction_frames.append(
            fuse_prediction_frame(
                predictions, weights, method=method
            )
        )
    fused_predictions = pd.concat(prediction_frames, ignore_index=True)

    metric_rows = []
    for (condition, model, seed), group in fused_predictions.groupby(
        ["condition", "model", "seed"], sort=True
    ):
        metrics = forecast_metrics(group["actual"], group["prediction"])
        metric_rows.append(
            {
                "task": "multisource_to_tetouan_region1",
                "model": model,
                "condition": condition,
                "seed": seed,
                "n_samples": len(group),
                **metrics,
            }
        )
    return pd.DataFrame(weight_rows), fused_predictions, pd.DataFrame(metric_rows)


def run_model_fusion(input_results_dir, output_dir):
    input_results_dir = Path(input_results_dir).resolve()
    output_dir = Path(output_dir).resolve()
    config_path = input_results_dir / "run_config.json"
    diagnostics_path = input_results_dir / "domain_diagnostics.csv"
    predictions_path = input_results_dir / "prediction_series.csv"
    for path in (config_path, diagnostics_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"required model-fusion input is missing: {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("input run configuration is missing settings")
    tasks = settings.get("tasks")
    models = settings.get("models")
    runs = settings.get("runs")
    conditions = settings.get("conditions")
    testing_days = settings.get("testing_days")
    if (
        not isinstance(tasks, list)
        or len(tasks) < 2
        or not isinstance(models, list)
        or not models
        or isinstance(runs, bool)
        or not isinstance(runs, int)
        or runs < 1
        or not isinstance(conditions, list)
        or "quantile" not in conditions
        or isinstance(testing_days, bool)
        or not isinstance(testing_days, int)
        or testing_days < 1
    ):
        raise ValueError("input run configuration does not describe quantile source runs")

    diagnostics = pd.read_csv(diagnostics_path)
    predictions = pd.read_csv(predictions_path)
    predictions = predictions[predictions["condition"] == "quantile"].copy()
    expected_rows = len(tasks) * len(models) * runs * testing_days * 24
    if len(predictions) != expected_rows:
        raise ValueError(
            f"quantile prediction row count is {len(predictions)}; "
            f"expected {expected_rows}"
        )
    if set(predictions["task"]) != set(tasks):
        raise ValueError("quantile predictions do not contain all configured source tasks")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"model-fusion output directory is not empty: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    weights, fused_predictions, metrics = build_model_fusion_outputs(
        predictions, diagnostics
    )
    weights.to_csv(output_dir / "model_fusion_weights.csv", index=False, encoding="utf-8")
    fused_predictions.to_csv(
        output_dir / "model_fusion_predictions.csv", index=False, encoding="utf-8"
    )
    metrics.to_csv(output_dir / "model_fusion_metrics.csv", index=False, encoding="utf-8")
    fusion_config = {
        "fusion_level": "model",
        "normalization": "quantile",
        "diagnostic_stage": "after",
        "settings": settings,
        "weight_formulas": {
            "pearson": "max(r, 0) normalized to sum to one",
            "mmd_rbf": "1 / (distance + 1e-8) normalized to sum to one",
            "peak_hour_overlap": "overlap normalized to sum to one",
            "equal": "1 / number of sources",
        },
        "source_config": config,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(fusion_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return weights, fused_predictions, metrics

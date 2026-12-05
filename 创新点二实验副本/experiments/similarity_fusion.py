from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PREDICTION_COLUMNS = (
    "task",
    "model",
    "condition",
    "seed",
    "test_index",
    "timestamp",
    "actual",
    "prediction",
)
PREDICTION_KEYS = ("model", "seed", "test_index")


def compute_equal_weights(sources: Sequence[str]) -> dict[str, float]:
    source_names = tuple(sources)
    if not source_names or len(source_names) != len(set(source_names)):
        raise ValueError("sources must contain unique, non-empty names")
    if any(not isinstance(source, str) or not source for source in source_names):
        raise ValueError("sources must contain unique, non-empty names")
    weight = 1.0 / len(source_names)
    return {source: weight for source in source_names}


def compute_similarity_weights(
    scores: Mapping[str, float], metric: str
) -> dict[str, float]:
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a non-empty source-to-score mapping")
    if any(not isinstance(source, str) or not source for source in scores):
        raise ValueError("scores must use non-empty source names")

    values = {}
    for source, value in scores.items():
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"score for {source} must be finite") from exc
        if not np.isfinite(score):
            raise ValueError(f"score for {source} must be finite")
        values[source] = score

    if metric == "pearson":
        if any(score < -1.0 or score > 1.0 for score in values.values()):
            raise ValueError("Pearson scores must be between -1 and 1")
        affinities = {source: max(score, 0.0) for source, score in values.items()}
    elif metric == "peak_hour_overlap":
        if any(score < 0.0 or score > 1.0 for score in values.values()):
            raise ValueError("peak overlap scores must be between 0 and 1")
        affinities = values
    elif metric == "mmd_rbf":
        if any(score < 0.0 for score in values.values()):
            raise ValueError("MMD scores must be non-negative")
        affinities = {
            source: 1.0 / (score + 1e-8)
            for source, score in values.items()
        }
    else:
        raise ValueError(f"unsupported similarity metric: {metric}")

    total = sum(affinities.values())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("similarity scores must have a positive total affinity")
    return {source: affinity / total for source, affinity in affinities.items()}


def build_sample_weights(
    source_lengths: Mapping[str, int],
    source_weights: Mapping[str, float],
) -> np.ndarray:
    if (
        not isinstance(source_lengths, Mapping)
        or not isinstance(source_weights, Mapping)
        or not source_lengths
        or set(source_lengths) != set(source_weights)
    ):
        raise ValueError("lengths and weights must contain the same source domains")

    lengths = {}
    for source, length in source_lengths.items():
        if (
            isinstance(length, bool)
            or not isinstance(length, (int, np.integer))
            or length < 1
        ):
            raise ValueError(f"source length for {source} must be a positive integer")
        lengths[source] = int(length)

    weights = {}
    for source, weight in source_weights.items():
        try:
            value = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"source weight for {source} must be finite") from exc
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"source weight for {source} must be finite and non-negative")
        weights[source] = value
    total = sum(weights.values())
    if total <= 0.0:
        raise ValueError("source weights must have a positive total")
    weights = {source: value / total for source, value in weights.items()}

    return np.concatenate(
        [
            np.full(lengths[source], weights[source] / lengths[source])
            for source in source_lengths
        ]
    )


def fuse_prediction_frame(
    predictions: pd.DataFrame,
    weights: Mapping[str, float],
    method: str,
) -> pd.DataFrame:
    missing_columns = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing_columns:
        raise ValueError(f"prediction rows are missing columns: {sorted(missing_columns)}")
    if predictions.empty:
        raise ValueError("prediction rows must not be empty")
    if not isinstance(method, str) or not method:
        raise ValueError("fusion method must be a non-empty string")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("weights must be a non-empty source-to-weight mapping")

    expected_sources = set(weights)
    if set(predictions["task"]) != expected_sources:
        raise ValueError("prediction source domains do not match the fusion weights")
    conditions = set(predictions["condition"])
    if conditions != {"quantile"}:
        raise ValueError("model-level fusion requires quantile predictions only")

    validated_weights = {}
    for source, weight in weights.items():
        try:
            value = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"weight for {source} must be finite") from exc
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"weight for {source} must be finite and non-negative")
        validated_weights[source] = value
    if not np.isclose(sum(validated_weights.values()), 1.0):
        raise ValueError("fusion weights must sum to one")

    keys = ["task", *PREDICTION_KEYS]
    if predictions.duplicated(keys).any():
        raise ValueError("prediction rows contain duplicate source/model/seed/index keys")
    for column in ("actual", "prediction"):
        numeric = pd.to_numeric(predictions[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(numeric).all():
            raise ValueError(f"{column} values must be finite numeric values")

    output_rows = []
    for key, group in predictions.groupby(list(PREDICTION_KEYS), sort=True):
        if set(group["task"]) != expected_sources or len(group) != len(expected_sources):
            raise ValueError(f"source predictions are incomplete for model/seed/index {key}")
        if group["timestamp"].nunique(dropna=False) != 1:
            raise ValueError(f"timestamps do not align for model/seed/index {key}")
        actuals = pd.to_numeric(group["actual"], errors="raise").to_numpy(dtype=np.float64)
        if not np.allclose(actuals, actuals[0], rtol=0.0, atol=1e-8):
            raise ValueError(f"actual targets do not align for model/seed/index {key}")

        weighted_prediction = sum(
            validated_weights[row.task] * float(row.prediction)
            for row in group.itertuples(index=False)
        )
        row = group.iloc[0]
        output_rows.append(
            {
                "task": "multisource_to_tetouan_region1",
                "model": row["model"],
                "condition": f"quantile_{method}",
                "seed": row["seed"],
                "test_index": row["test_index"],
                "timestamp": row["timestamp"],
                "actual": float(actuals[0]),
                "prediction": float(weighted_prediction),
            }
        )
    return pd.DataFrame(output_rows, columns=PREDICTION_COLUMNS)


def forecast_metrics(actual, prediction) -> dict[str, float]:
    try:
        labels = np.asarray(actual, dtype=np.float64).reshape(-1)
        predictions = np.asarray(prediction, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("actual and prediction must contain numeric values") from exc
    if (
        labels.size < 2
        or predictions.size != labels.size
        or not np.isfinite(labels).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("actual and prediction must be aligned finite arrays of length 2 or more")
    valid_mape = np.abs(labels) > 1e-8
    if not np.any(valid_mape):
        raise ValueError("MAPE is undefined because all target labels are zero")

    return {
        "MAE": float(mean_absolute_error(labels, predictions)),
        "MAPE": float(
            np.mean(
                np.abs(
                    (predictions[valid_mape] - labels[valid_mape])
                    / labels[valid_mape]
                )
            )
            * 100.0
        ),
        "RMSE": float(np.sqrt(mean_squared_error(labels, predictions))),
        "R2": float(r2_score(labels, predictions)),
    }

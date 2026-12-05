import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

COPY_ROOT = Path(__file__).resolve().parents[1]
if str(COPY_ROOT) not in sys.path:
    sys.path.insert(0, str(COPY_ROOT))

from experiments.domain_diagnostics import (
    choose_rbf_bandwidth,
    mmd_rbf,
    peak_hour_overlap,
    pearson_daily_profile,
)
from experiments.model_factory import MODEL_NAMES, build_model, forward_model
from experiments.quantile_mapping import QuantileDomainTransform


DATA_DIR = COPY_ROOT / "实验代码" / "dealt_data"
TASKS = {
    "panama2tetouan_region1": ("panama_power", "tetouan_region1_power"),
    "region2_2_region1": ("tetouan_region2_power", "tetouan_region1_power"),
    "region3_2_region1": ("tetouan_region3_power", "tetouan_region1_power"),
}
CONDITIONS = ("minmax", "quantile")
METRICS = ("MAE", "MAPE", "RMSE", "R2")
DAY_NS = 24 * 60 * 60 * 1_000_000_000


@dataclass(frozen=True)
class DomainData:
    name: str
    values: np.ndarray
    time_marks: np.ndarray
    day_ids: np.ndarray
    timestamps: pd.DatetimeIndex
    time_mark_source: str


@dataclass
class MinMaxDomainTransform:
    source_scaler: MinMaxScaler
    target_scaler: MinMaxScaler
    source_fit_rows: int
    target_fit_rows: int

    def transform_source(self, values):
        return self.source_scaler.transform(values).astype(np.float32)

    def transform_target(self, values):
        return self.target_scaler.transform(values).astype(np.float32)

    def inverse_target(self, values):
        return _inverse_scaled(self.target_scaler, values)

    def metadata(self):
        return {
            "method": "minmax",
            "source_fit_rows": self.source_fit_rows,
            "target_fit_rows": self.target_fit_rows,
            "n_quantiles": None,
            "source_tail_fraction": None,
        }


@dataclass
class PreparedTaskData:
    source_train: TensorDataset
    target_train: TensorDataset
    target_test: TensorDataset
    transform: object
    source_fit_rows: int
    target_fit_rows: int
    target_train_count: int
    target_test_count: int
    target_test_timestamps: pd.DatetimeIndex


def _validate_values(values, name):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 4:
        raise ValueError(f"{name} must be a non-empty 2-D array with four features")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array.astype(np.float32)


def _time_metadata(index):
    timestamps = pd.DatetimeIndex(
        pd.to_datetime(index, format="mixed", errors="coerce")
    )
    reliable = (
        not timestamps.isna().any()
        and timestamps.is_monotonic_increasing
        and timestamps.is_unique
    )
    if not reliable:
        timestamps = pd.date_range(
            start="2000-01-03 00:00", periods=len(index), freq="h"
        )
        source = "synthetic_continuous_hour"
    else:
        source = "csv_timestamp"
    marks = np.column_stack(
        (timestamps.month, timestamps.day, timestamps.dayofweek, timestamps.hour)
    ).astype(np.int64)
    day_ids = (timestamps.normalize().asi8 // DAY_NS).astype(np.int64)
    return marks, day_ids, timestamps, source


def _continuous_time_metadata(rows):
    timestamps = pd.date_range(start="2000-01-03 00:00", periods=rows, freq="h")
    marks, day_ids, timestamps, _ = _time_metadata(timestamps)
    return marks, day_ids, timestamps


def load_domain(name):
    path = DATA_DIR / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"domain data file does not exist: {path}")
    frame = pd.read_csv(path, index_col=0)
    values = _validate_values(frame.to_numpy(), name)
    time_marks, day_ids, timestamps, time_mark_source = _time_metadata(frame.index)
    return DomainData(
        name=name,
        values=values,
        time_marks=time_marks,
        day_ids=day_ids,
        timestamps=timestamps,
        time_mark_source=time_mark_source,
    )


def _validate_time_marks(values, rows, name):
    if values is None:
        marks, _, timestamps = _continuous_time_metadata(rows)
        return marks, timestamps
    try:
        marks = np.asarray(values, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer calendar marks") from exc
    if marks.shape != (rows, 4):
        raise ValueError(f"{name} must have shape [rows, 4]")
    bounds = ((1, 12), (1, 31), (0, 6), (0, 23))
    for column, (minimum, maximum) in enumerate(bounds):
        if np.any(marks[:, column] < minimum) or np.any(
            marks[:, column] > maximum
        ):
            raise ValueError(f"{name} calendar values are outside valid ranges")
    return marks, None


def _validate_timestamps(values, rows):
    if values is None:
        return _continuous_time_metadata(rows)[2]
    timestamps = pd.DatetimeIndex(values)
    if len(timestamps) != rows or timestamps.isna().any():
        raise ValueError("timestamps must provide one valid time per target row")
    return timestamps


def _make_windows(values, time_marks, sequence_length):
    if len(values) <= sequence_length:
        raise ValueError("not enough rows to create a supervised window")
    count = len(values) - sequence_length
    x = np.stack(
        [values[start : start + sequence_length] for start in range(count)]
    ).astype(np.float32)
    y = values[sequence_length:, :1].astype(np.float32)
    marks = np.stack(
        [
            time_marks[start : start + sequence_length]
            for start in range(count)
        ]
    ).astype(np.int64)
    return x, y, marks


def _tensor_dataset(x, y, marks):
    return TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(marks, dtype=np.int64)),
    )


def _inverse_scaled(scaler, values):
    try:
        scaled = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("target values must be numeric") from exc
    if (
        scaled.ndim != 2
        or scaled.shape[0] == 0
        or scaled.shape[1] not in (1, 4)
        or not np.isfinite(scaled).all()
    ):
        raise ValueError("target values must be finite [N, 1] or [N, 4] arrays")
    if scaled.shape[1] == 1:
        padded = np.zeros((len(scaled), 4), dtype=np.float64)
        padded[:, 0] = scaled[:, 0]
        restored = scaler.inverse_transform(padded)[:, :1]
    else:
        restored = scaler.inverse_transform(scaled)
    return restored.astype(np.float32)


def prepare_task_data(
    source_values,
    target_values,
    method,
    sequence_length=5,
    running_days=7,
    testing_days=30,
    source_time_marks=None,
    target_time_marks=None,
    target_timestamps=None,
):
    source = _validate_values(source_values, "source_values")
    target = _validate_values(target_values, "target_values")
    source_marks, _ = _validate_time_marks(
        source_time_marks, len(source), "source_time_marks"
    )
    target_marks, _ = _validate_time_marks(
        target_time_marks, len(target), "target_time_marks"
    )
    target_times = _validate_timestamps(target_timestamps, len(target))

    if sequence_length < 1 or running_days < 1 or testing_days < 1:
        raise ValueError("sequence_length, running_days, and testing_days must be positive")
    target_rows_needed = running_days * 24 + testing_days * 24 + sequence_length + 1
    if len(target) < target_rows_needed:
        raise ValueError(
            f"target has {len(target)} rows; at least {target_rows_needed} are required"
        )

    target = target[-target_rows_needed:]
    target_marks = target_marks[-target_rows_needed:]
    target_times = target_times[-target_rows_needed:]
    source_fit_rows = int(len(source) * 0.9)
    target_fit_rows = running_days * 24 + sequence_length
    target_train_count = running_days * 24
    if source_fit_rows <= sequence_length:
        raise ValueError("source training split is too short for the input window")
    source_train_values = source[:source_fit_rows]
    target_train_values = target[:target_fit_rows]

    if method == "quantile":
        transform = QuantileDomainTransform.fit(
            source_train_values, target_train_values
        )
    elif method == "minmax":
        transform = MinMaxDomainTransform(
            source_scaler=MinMaxScaler().fit(source_train_values),
            target_scaler=MinMaxScaler().fit(target_train_values),
            source_fit_rows=len(source_train_values),
            target_fit_rows=len(target_train_values),
        )
    else:
        raise ValueError(f"unsupported transform method: {method}")

    source_scaled = transform.transform_source(source_train_values)
    target_scaled = transform.transform_target(target)
    source_x, source_y, source_window_marks = _make_windows(
        source_scaled, source_marks[:source_fit_rows], sequence_length
    )
    target_x, target_y, target_window_marks = _make_windows(
        target_scaled, target_marks, sequence_length
    )
    target_test_start = target_train_count + 1
    target_test_timestamps = target_times[
        target_test_start + sequence_length :
    ]
    target_test = _tensor_dataset(
        target_x[target_test_start:],
        target_y[target_test_start:],
        target_window_marks[target_test_start:],
    )
    if len(target_test) != testing_days * 24:
        raise ValueError(
            f"target test split has {len(target_test)} samples; "
            f"expected {testing_days * 24}"
        )
    return PreparedTaskData(
        source_train=_tensor_dataset(source_x, source_y, source_window_marks),
        target_train=_tensor_dataset(
            target_x[:target_train_count],
            target_y[:target_train_count],
            target_window_marks[:target_train_count],
        ),
        target_test=target_test,
        transform=transform,
        source_fit_rows=source_fit_rows,
        target_fit_rows=target_fit_rows,
        target_train_count=target_train_count,
        target_test_count=len(target_test),
        target_test_timestamps=target_test_timestamps,
    )


def compute_task_diagnostics(
    task,
    source_domain,
    target_domain,
    sequence_length=5,
    running_days=7,
    testing_days=30,
):
    source_fit_rows = int(len(source_domain.values) * 0.9)
    target_rows_needed = running_days * 24 + testing_days * 24 + sequence_length + 1
    if len(target_domain.values) < target_rows_needed:
        raise ValueError(
            f"target domain {target_domain.name} has {len(target_domain.values)} rows; "
            f"at least {target_rows_needed} are required"
        )
    target_values = target_domain.values[-target_rows_needed:]
    target_marks = target_domain.time_marks[-target_rows_needed:]
    target_days = target_domain.day_ids[-target_rows_needed:]
    target_times = target_domain.timestamps[-target_rows_needed:]
    target_fit_rows = running_days * 24 + sequence_length
    source_values = source_domain.values[:source_fit_rows]
    source_hours = source_domain.time_marks[:source_fit_rows, 3]
    source_days = source_domain.day_ids[:source_fit_rows]
    target_values = target_values[:target_fit_rows]
    target_hours = target_marks[:target_fit_rows, 3]
    target_days = target_days[:target_fit_rows]

    transform = QuantileDomainTransform.fit(source_values, target_values)
    diagnostic_scaler = StandardScaler().fit(target_values)
    target_scaled = diagnostic_scaler.transform(target_values)
    source_before_scaled = diagnostic_scaler.transform(source_values)
    bandwidth = choose_rbf_bandwidth(
        np.vstack((source_before_scaled, target_scaled)), seed=0
    )
    mapped_source = transform.map_source_raw(source_values)
    source_after_scaled = diagnostic_scaler.transform(mapped_source)

    def stage_row(stage, source_load, source_scaled):
        return {
            "task": task,
            "stage": stage,
            "pearson": pearson_daily_profile(
                source_load,
                target_values[:, 0],
                source_hour=source_hours,
                target_hour=target_hours,
            ),
            "mmd_rbf": mmd_rbf(
                source_scaled, target_scaled, bandwidth=bandwidth, seed=0
            ),
            "peak_hour_overlap": peak_hour_overlap(
                source_load,
                target_values[:, 0],
                source_hour=source_hours,
                target_hour=target_hours,
                source_day=source_days,
                target_day=target_days,
            ),
            "rbf_bandwidth": bandwidth,
            "source_fit_rows": source_fit_rows,
            "target_fit_rows": target_fit_rows,
        }

    return [
        stage_row("before", source_values[:, 0], source_before_scaled),
        stage_row("after", mapped_source[:, 0], source_after_scaled),
    ], transform


def _save_distribution_plot(results_dir, task, source, target, mapped_source):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(source[:, 0], bins=40, alpha=0.6, label="Source before")
    axes[0].hist(target[:, 0], bins=40, alpha=0.6, label="Target")
    axes[0].set_title(f"{task}: load distribution before mapping")
    axes[1].hist(mapped_source[:, 0], bins=40, alpha=0.6, label="Source mapped")
    axes[1].hist(target[:, 0], bins=40, alpha=0.6, label="Target")
    axes[1].set_title(f"{task}: load distribution after mapping")
    for axis in axes:
        axis.set_xlabel("Load (physical units)")
        axis.set_ylabel("Hourly observations")
        axis.legend()
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(results_dir / f"{task}_quantile_load_distribution.png", dpi=180)
    plt.close(figure)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_phase(
    model,
    model_name,
    loader,
    epochs,
    phase,
    optimizer,
    criterion,
    device,
    task,
    condition,
    seed,
    max_batches_per_epoch,
):
    rows = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch_index, (x, y, marks) in enumerate(loader):
            if (
                max_batches_per_epoch is not None
                and batch_index >= max_batches_per_epoch
            ):
                break
            x = x.to(device)
            y = y.to(device)
            marks = marks.to(device)
            prediction = forward_model(
                model, model_name, x, time_marks=marks
            )
            loss = criterion(prediction, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        if not losses:
            raise RuntimeError(f"{phase} training produced no batches")
        epoch_loss = float(np.mean(losses))
        if not np.isfinite(epoch_loss):
            raise FloatingPointError(f"{phase} epoch {epoch + 1} loss is not finite")
        rows.append(
            {
                "task": task,
                "model": model_name,
                "condition": condition,
                "seed": seed,
                "phase": phase,
                "epoch": epoch + 1,
                "loss": epoch_loss,
            }
        )
    return rows


def run_one(
    prepared,
    task,
    model_name,
    condition,
    seed,
    source_epochs,
    target_epochs,
    source_batch_size,
    target_batch_size,
    learning_rate,
    device,
    max_batches_per_epoch=None,
    source_sampler=None,
):
    device = torch.device(device)
    seed_everything(seed)
    started = time.perf_counter()
    model = build_model(model_name).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    source_generator = torch.Generator().manual_seed(seed)
    target_generator = torch.Generator().manual_seed(seed + 1)
    source_loader = DataLoader(
        prepared.source_train,
        batch_size=source_batch_size,
        shuffle=source_sampler is None,
        sampler=source_sampler,
        generator=source_generator,
    )
    target_loader = DataLoader(
        prepared.target_train,
        batch_size=target_batch_size,
        shuffle=True,
        generator=target_generator,
    )
    test_loader = DataLoader(
        prepared.target_test, batch_size=target_batch_size, shuffle=False
    )
    loss_rows = _train_phase(
        model,
        model_name,
        source_loader,
        source_epochs,
        "source",
        optimizer,
        criterion,
        device,
        task,
        condition,
        seed,
        max_batches_per_epoch,
    )
    loss_rows.extend(
        _train_phase(
            model,
            model_name,
            target_loader,
            target_epochs,
            "target",
            optimizer,
            criterion,
            device,
            task,
            condition,
            seed,
            max_batches_per_epoch,
        )
    )

    model.eval()
    scaled_predictions = []
    scaled_labels = []
    with torch.no_grad():
        for x, y, marks in test_loader:
            prediction = forward_model(
                model,
                model_name,
                x.to(device),
                time_marks=marks.to(device),
            )
            scaled_predictions.append(prediction.cpu().numpy())
            scaled_labels.append(y.numpy())
    prediction = prepared.transform.inverse_target(
        np.concatenate(scaled_predictions, axis=0)
    ).reshape(-1)
    labels = prepared.transform.inverse_target(
        np.concatenate(scaled_labels, axis=0)
    ).reshape(-1)
    valid_mape = np.abs(labels) > 1e-8
    if not np.any(valid_mape):
        raise ValueError("MAPE is undefined because all target labels are zero")
    metrics = {
        "MAE": float(mean_absolute_error(labels, prediction)),
        "MAPE": float(
            np.mean(
                np.abs((prediction[valid_mape] - labels[valid_mape]) / labels[valid_mape])
            )
            * 100.0
        ),
        "RMSE": float(np.sqrt(mean_squared_error(labels, prediction))),
        "R2": float(r2_score(labels, prediction)),
    }
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError("forecast metrics contain NaN or infinity")
    runtime_seconds = time.perf_counter() - started
    metric_row = {
        "task": task,
        "model": model_name,
        "condition": condition,
        "seed": seed,
        "runtime_seconds": runtime_seconds,
        **metrics,
    }
    prediction_rows = []
    for index, (timestamp, actual, predicted) in enumerate(
        zip(prepared.target_test_timestamps, labels, prediction)
    ):
        prediction_rows.append(
            {
                "task": task,
                "model": model_name,
                "condition": condition,
                "seed": seed,
                "test_index": index,
                "timestamp": timestamp.isoformat(),
                "actual": float(actual),
                "prediction": float(predicted),
            }
        )
    return metric_row, loss_rows, prediction_rows


def _append_rows(path, rows):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(
        path,
        mode="a",
        header=not path.exists() or path.stat().st_size == 0,
        index=False,
        encoding="utf-8",
    )


def _parse_csv_list(value, option):
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"--{option} must contain unique, non-empty values")
    return values


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Compare source-to-target quantile mapping with Min-Max transfer."
    )
    parser.add_argument("--results-dir", default="results/quantile_mapping_formal")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--source-epochs", type=int, default=100)
    parser.add_argument("--target-epochs", type=int, default=100)
    parser.add_argument("--running-days", type=int, default=7)
    parser.add_argument("--testing-days", type=int, default=30)
    parser.add_argument("--sequence-length", type=int, default=5)
    parser.add_argument("--source-batch-size", type=int, default=32)
    parser.add_argument("--target-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed-base", type=int, default=20261016)
    parser.add_argument("--max-batches-per-epoch", type=int)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true")
    return parser


def _select_device(requested):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _run_settings(args, tasks, models, conditions, device):
    return {
        "tasks": tasks,
        "models": models,
        "conditions": conditions,
        "runs": args.runs,
        "source_epochs": args.source_epochs,
        "target_epochs": args.target_epochs,
        "running_days": args.running_days,
        "testing_days": args.testing_days,
        "sequence_length": args.sequence_length,
        "source_batch_size": args.source_batch_size,
        "target_batch_size": args.target_batch_size,
        "learning_rate": args.learning_rate,
        "seed_base": args.seed_base,
        "max_batches_per_epoch": args.max_batches_per_epoch,
        "device": str(device),
    }


def _write_or_validate_config(results_dir, settings, domain_modes, data_rows, resume):
    config_path = results_dir / "run_config.json"
    config = {
        "settings": settings,
        "time_mark_sources": domain_modes,
        "data_rows": data_rows,
        "quantile_transform": {
            "requested_n_quantiles": 1000,
            "output_distribution": "uniform",
            "random_state": 0,
            "target_standard_scaler": "fit on target training rows only",
        },
        "mape": "percent; labels with absolute value <= 1e-8 are excluded",
    }
    if resume:
        if not config_path.is_file():
            raise FileNotFoundError("--resume requires an existing run_config.json")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        previous_settings = previous.get("settings")
        if not isinstance(previous_settings, dict):
            raise ValueError("resume configuration is missing settings")
        previous_runs = previous_settings.get("runs")
        requested_runs = settings.get("runs")
        if (
            isinstance(previous_runs, bool)
            or not isinstance(previous_runs, int)
            or isinstance(requested_runs, bool)
            or not isinstance(requested_runs, int)
        ):
            raise ValueError("resume run counts must be integers")
        if requested_runs < previous_runs:
            raise ValueError("resume cannot reduce the configured run count")

        old_comparable = {
            key: value for key, value in previous_settings.items() if key != "runs"
        }
        new_comparable = {
            key: value for key, value in settings.items() if key != "runs"
        }
        if old_comparable != new_comparable:
            raise ValueError("--resume configuration mismatch for settings")
        for key in ("time_mark_sources", "data_rows"):
            if previous.get(key) != config[key]:
                raise ValueError(f"--resume configuration mismatch for {key}")
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_existing_metrics(path, expected_keys, resume):
    if not path.exists():
        return set()
    if not resume:
        raise FileExistsError(f"metrics already exist: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        return set()
    key_columns = ["task", "model", "condition", "seed"]
    keys = set(
        frame[key_columns].itertuples(index=False, name=None)
    )
    if len(keys) != len(frame):
        raise ValueError(f"duplicate run keys in {path}")
    unexpected = keys - expected_keys
    if unexpected:
        raise ValueError(f"unexpected completed run keys in {path}: {unexpected}")
    return keys


def _read_run_rows(path, expected_keys):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    frame = pd.read_csv(path)
    key_columns = ["task", "model", "condition", "seed"]
    keys = set(frame[key_columns].itertuples(index=False, name=None))
    unexpected = keys - expected_keys
    if unexpected:
        raise ValueError(f"unexpected run keys in {path}: {unexpected}")
    return frame


def _row_counts_by_run(frame):
    counts = {}
    if frame.empty:
        return counts
    key_columns = ["task", "model", "condition", "seed"]
    for key in frame[key_columns].itertuples(index=False, name=None):
        counts[key] = counts.get(key, 0) + 1
    return counts


def _replace_rows(path, frame):
    if frame.empty:
        if path.exists():
            path.unlink()
        return
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False, encoding="utf-8")
    temporary_path.replace(path)


def _reconcile_resume_outputs(
    results_dir,
    expected_keys,
    completed_keys,
    expected_loss_rows,
    expected_prediction_rows,
):
    paths = {
        "metrics": results_dir / "raw_metrics.csv",
        "losses": results_dir / "loss_curves_raw.csv",
        "predictions": results_dir / "prediction_series.csv",
    }
    frames = {
        name: _read_run_rows(path, expected_keys)
        for name, path in paths.items()
    }
    row_counts = {
        name: _row_counts_by_run(frame) for name, frame in frames.items()
    }
    present_keys = set().union(*(set(counts) for counts in row_counts.values()))
    incomplete = present_keys - completed_keys
    for key in completed_keys:
        if (
            row_counts["losses"].get(key, 0) != expected_loss_rows
            or row_counts["predictions"].get(key, 0) != expected_prediction_rows
        ):
            incomplete.add(key)

    if incomplete:
        key_columns = ["task", "model", "condition", "seed"]
        for name, frame in frames.items():
            if frame.empty:
                continue
            row_keys = list(frame[key_columns].itertuples(index=False, name=None))
            keep = [key not in incomplete for key in row_keys]
            _replace_rows(paths[name], frame.loc[keep])
    return completed_keys - incomplete


def run_experiments(args):
    tasks = _parse_csv_list(args.tasks, "tasks")
    models = _parse_csv_list(args.models, "models")
    conditions = _parse_csv_list(args.conditions, "conditions")
    if set(tasks) - set(TASKS):
        raise ValueError(f"unknown tasks: {sorted(set(tasks) - set(TASKS))}")
    if set(models) - set(MODEL_NAMES):
        raise ValueError(f"unknown models: {sorted(set(models) - set(MODEL_NAMES))}")
    if set(conditions) - set(CONDITIONS):
        raise ValueError(
            f"unknown conditions: {sorted(set(conditions) - set(CONDITIONS))}"
        )
    if args.runs < 1 or args.source_epochs < 1 or args.target_epochs < 1:
        raise ValueError("runs, source epochs, and target epochs must be positive")
    if args.max_batches_per_epoch is not None:
        if args.max_batches_per_epoch < 1:
            raise ValueError("max-batches-per-epoch must be positive")
        if args.runs != 1:
            raise ValueError("max-batches-per-epoch is pilot-only and requires --runs 1")
    if args.source_batch_size < 1 or args.target_batch_size < 1:
        raise ValueError("batch sizes must be positive")
    if args.learning_rate <= 0.0 or not np.isfinite(args.learning_rate):
        raise ValueError("learning-rate must be finite and positive")
    if args.sequence_length != 5:
        raise ValueError("the configured model adapters require sequence-length 5")

    device = _select_device(args.device)
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = COPY_ROOT / results_dir
    results_dir = results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(results_dir.iterdir()):
        raise FileExistsError(
            f"results directory is not empty: {results_dir}; use --resume to continue"
        )

    prepared_data = {}
    diagnostic_rows = []
    transform_rows = []
    plot_rows = []
    domain_modes = {}
    data_rows = {}
    for task in tasks:
        source_name, target_name = TASKS[task]
        source = load_domain(source_name)
        target = load_domain(target_name)
        domain_modes[task] = {
            "source": source.time_mark_source,
            "target": target.time_mark_source,
        }
        data_rows[task] = {
            "source": len(source.values),
            "target": len(target.values),
        }
        rows, diagnostic_transform = compute_task_diagnostics(
            task,
            source,
            target,
            sequence_length=args.sequence_length,
            running_days=args.running_days,
            testing_days=args.testing_days,
        )
        diagnostic_rows.extend(rows)
        target_rows_needed = (
            args.running_days * 24
            + args.testing_days * 24
            + args.sequence_length
            + 1
        )
        target_window = target.values[-target_rows_needed:]
        target_fit_rows = args.running_days * 24 + args.sequence_length
        for condition in conditions:
            prepared = prepare_task_data(
                source_values=source.values,
                target_values=target.values,
                method=condition,
                sequence_length=args.sequence_length,
                running_days=args.running_days,
                testing_days=args.testing_days,
                source_time_marks=source.time_marks,
                target_time_marks=target.time_marks,
                target_timestamps=target.timestamps,
            )
            prepared_data[(task, condition)] = prepared
            transform_rows.append(
                {
                    "task": task,
                    "condition": condition,
                    **prepared.transform.metadata(),
                    "target_time_mark_source": target.time_mark_source,
                    "source_time_mark_source": source.time_mark_source,
                }
            )
        source_fit_rows = int(len(source.values) * 0.9)
        diagnostic_source = source.values[:source_fit_rows]
        diagnostic_target = target_window[:target_fit_rows]
        mapped = diagnostic_transform.map_source_raw(diagnostic_source)
        plot_rows.append((task, diagnostic_source, diagnostic_target, mapped))

    settings = _run_settings(args, tasks, models, conditions, device)
    _write_or_validate_config(
        results_dir, settings, domain_modes, data_rows, args.resume
    )
    for task, diagnostic_source, diagnostic_target, mapped in plot_rows:
        _save_distribution_plot(
            results_dir, task, diagnostic_source, diagnostic_target, mapped
        )
    pd.DataFrame(diagnostic_rows).to_csv(
        results_dir / "domain_diagnostics.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(transform_rows).to_csv(
        results_dir / "transform_metadata.csv", index=False, encoding="utf-8"
    )

    expected_keys = {
        (task, model, condition, args.seed_base + run_index)
        for task in tasks
        for model in models
        for condition in conditions
        for run_index in range(args.runs)
    }
    metrics_path = results_dir / "raw_metrics.csv"
    completed_keys = _load_existing_metrics(metrics_path, expected_keys, args.resume)
    if args.resume:
        completed_keys = _reconcile_resume_outputs(
            results_dir,
            expected_keys,
            completed_keys,
            args.source_epochs + args.target_epochs,
            args.testing_days * 24,
        )
    completed = len(completed_keys)
    total = len(expected_keys)
    for task in tasks:
        for model_name in models:
            for condition in conditions:
                prepared = prepared_data[(task, condition)]
                for run_index in range(args.runs):
                    seed = args.seed_base + run_index
                    key = (task, model_name, condition, seed)
                    if key in completed_keys:
                        continue
                    try:
                        metric_row, loss_rows, prediction_rows = run_one(
                            prepared=prepared,
                            task=task,
                            model_name=model_name,
                            condition=condition,
                            seed=seed,
                            source_epochs=args.source_epochs,
                            target_epochs=args.target_epochs,
                            source_batch_size=args.source_batch_size,
                            target_batch_size=args.target_batch_size,
                            learning_rate=args.learning_rate,
                            device=device,
                            max_batches_per_epoch=args.max_batches_per_epoch,
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            f"run failed: task={task}, model={model_name}, "
                            f"condition={condition}, seed={seed}"
                        ) from exc
                    _append_rows(results_dir / "loss_curves_raw.csv", loss_rows)
                    _append_rows(
                        results_dir / "prediction_series.csv", prediction_rows
                    )
                    _append_rows(metrics_path, [metric_row])
                    completed_keys.add(key)
                    completed += 1
                    print(
                        f"[{completed}/{total}] {task} | {model_name} | "
                        f"{condition} | seed={seed} | "
                        f"MAE={metric_row['MAE']:.3f} "
                        f"RMSE={metric_row['RMSE']:.3f} "
                        f"R2={metric_row['R2']:.3f} "
                        f"time={metric_row['runtime_seconds']:.1f}s",
                        flush=True,
                    )
    print(f"Experiment matrix complete: {completed}/{total} runs in {results_dir}")


def main(argv=None):
    args = _build_parser().parse_args(argv)
    run_experiments(args)


if __name__ == "__main__":
    main()

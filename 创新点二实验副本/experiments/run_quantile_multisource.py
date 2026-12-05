import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, WeightedRandomSampler

COPY_ROOT = Path(__file__).resolve().parents[1]
if str(COPY_ROOT) not in sys.path:
    sys.path.insert(0, str(COPY_ROOT))

from experiments.model_factory import MODEL_NAMES
from experiments.run_quantile_mapping import (
    TASKS,
    _append_rows,
    _parse_csv_list,
    _select_device,
    compute_task_diagnostics,
    load_domain,
    run_one,
    seed_everything,
    prepare_task_data,
)
from experiments.similarity_fusion import (
    build_sample_weights,
    compute_equal_weights,
    compute_similarity_weights,
)


MULTISOURCE_TASK = "multisource_to_tetouan_region1"
SOURCE_TASKS = tuple(TASKS)
FUSION_METHODS = (
    ("equal", None),
    ("pearson", "pearson"),
    ("mmd_rbf", "mmd_rbf"),
    ("peak_hour_overlap", "peak_hour_overlap"),
)
SOURCE_WEIGHT_FORMULAS = {
    "equal": "1 / number of sources",
    "pearson": "max(r, 0) normalized to sum to one",
    "mmd_rbf": "1 / (distance + 1e-8) normalized to sum to one",
    "peak_hour_overlap": "overlap normalized to sum to one",
}


@dataclass
class PreparedMultisourceData:
    source_train: ConcatDataset
    target_train: object
    target_test: object
    transform: object
    target_test_timestamps: pd.DatetimeIndex
    source_lengths: dict[str, int]
    similarity_scores: dict[str, dict[str, float]]
    diagnostic_rows: list[dict]


def _assert_target_splits_align(prepared_by_source):
    first_task = next(iter(prepared_by_source))
    reference = prepared_by_source[first_task]
    for task, prepared in list(prepared_by_source.items())[1:]:
        for split_name in ("target_train", "target_test"):
            reference_tensors = getattr(reference, split_name).tensors
            actual_tensors = getattr(prepared, split_name).tensors
            if len(reference_tensors) != len(actual_tensors) or any(
                not torch.equal(reference_tensor, actual_tensor)
                for reference_tensor, actual_tensor in zip(
                    reference_tensors, actual_tensors
                )
            ):
                raise ValueError(f"{split_name} does not align for source {task}")
        if not reference.target_test_timestamps.equals(
            prepared.target_test_timestamps
        ):
            raise ValueError(f"target test timestamps do not align for source {task}")
        for attribute in ("mean_", "scale_", "var_"):
            if not np.array_equal(
                getattr(reference.transform.target_scaler, attribute),
                getattr(prepared.transform.target_scaler, attribute),
            ):
                raise ValueError(
                    f"inverse target scaler does not align for source {task}"
                )


def prepare_multisource_data(
    source_domains,
    target_domain,
    sequence_length=5,
    running_days=7,
    testing_days=30,
):
    if not isinstance(source_domains, dict) or len(source_domains) < 2:
        raise ValueError("at least two source domains are required")
    if any(not isinstance(name, str) or not name for name in source_domains):
        raise ValueError("source domain names must be non-empty strings")

    prepared_by_source = {}
    diagnostic_rows = []
    for task, source_domain in source_domains.items():
        rows, _ = compute_task_diagnostics(
            task,
            source_domain,
            target_domain,
            sequence_length=sequence_length,
            running_days=running_days,
            testing_days=testing_days,
        )
        diagnostic_rows.extend(rows)
        prepared_by_source[task] = prepare_task_data(
            source_values=source_domain.values,
            target_values=target_domain.values,
            method="quantile",
            sequence_length=sequence_length,
            running_days=running_days,
            testing_days=testing_days,
            source_time_marks=source_domain.time_marks,
            target_time_marks=target_domain.time_marks,
            target_timestamps=target_domain.timestamps,
        )

    _assert_target_splits_align(prepared_by_source)
    after_rows = {
        row["task"]: row
        for row in diagnostic_rows
        if row["stage"] == "after"
    }
    if set(after_rows) != set(source_domains) or len(after_rows) != len(source_domains):
        raise ValueError("training diagnostics must contain one after row per source")
    similarity_scores = {
        metric: {
            task: float(row[metric])
            for task, row in after_rows.items()
        }
        for metric in ("pearson", "mmd_rbf", "peak_hour_overlap")
    }
    ordered_prepared = list(prepared_by_source.items())
    return PreparedMultisourceData(
        source_train=ConcatDataset(
            [prepared.source_train for _, prepared in ordered_prepared]
        ),
        target_train=ordered_prepared[0][1].target_train,
        target_test=ordered_prepared[0][1].target_test,
        transform=ordered_prepared[0][1].transform,
        target_test_timestamps=ordered_prepared[0][1].target_test_timestamps,
        source_lengths={
            task: len(prepared.source_train)
            for task, prepared in ordered_prepared
        },
        similarity_scores=similarity_scores,
        diagnostic_rows=diagnostic_rows,
    )


def build_source_samplers(source_lengths, similarity_scores, seed):
    if set(source_lengths) != set(next(iter(similarity_scores.values()), {})):
        raise ValueError("source lengths and similarity scores must name the same domains")
    samplers = {}
    for method, metric in FUSION_METHODS:
        source_weights = (
            compute_equal_weights(tuple(source_lengths))
            if metric is None
            else compute_similarity_weights(similarity_scores[metric], metric)
        )
        row_weights = build_sample_weights(source_lengths, source_weights)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(row_weights, dtype=torch.double),
            num_samples=sum(source_lengths.values()),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
        samplers[f"quantile_{method}"] = (source_weights, sampler)
    return samplers


def _expected_run_keys(models, runs, seed_base):
    return {
        (MULTISOURCE_TASK, model, f"quantile_{method}", seed_base + run_index)
        for model in models
        for method, _ in FUSION_METHODS
        for run_index in range(runs)
    }


def _build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Train quantile-mapped multisource transfer with similarity-weighted "
            "source sampling."
        )
    )
    parser.add_argument(
        "--results-dir", default="results/quantile_multisource_formal_5seeds"
    )
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--runs", type=int, default=5)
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


def _write_or_validate_config(results_dir, config, resume):
    config_path = results_dir / "run_config.json"
    if resume:
        if not config_path.is_file():
            raise FileNotFoundError("--resume requires an existing run_config.json")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("--resume configuration mismatch")
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _read_rows(path, key_columns, expected_keys):
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if set(key_columns) - set(frame.columns):
        raise ValueError(f"run keys are missing from {path}")
    keys = set(frame[key_columns].itertuples(index=False, name=None))
    unexpected = keys - expected_keys
    if unexpected:
        raise ValueError(f"unexpected run keys in {path}: {unexpected}")
    return frame


def _replace_rows(path, frame):
    if frame.empty:
        if path.exists():
            path.unlink()
        return
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False, encoding="utf-8")
    temporary_path.replace(path)


def _load_completed_runs(
    results_dir,
    expected_keys,
    expected_loss_rows,
    expected_prediction_rows,
    resume,
):
    paths = {
        "metrics": results_dir / "raw_metrics.csv",
        "losses": results_dir / "loss_curves_raw.csv",
        "predictions": results_dir / "prediction_series.csv",
    }
    key_columns = ["task", "model", "condition", "seed"]
    if not resume and any(path.exists() for path in paths.values()):
        raise FileExistsError("run output files already exist; use --resume to continue")
    frames = {
        name: _read_rows(path, key_columns, expected_keys)
        for name, path in paths.items()
    }
    metrics = frames["metrics"]
    if not metrics.empty:
        keys = list(metrics[key_columns].itertuples(index=False, name=None))
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate completed run keys in raw_metrics.csv")
    completed = set(
        metrics[key_columns].itertuples(index=False, name=None)
    ) if not metrics.empty else set()
    row_counts = {}
    present = set()
    for name, frame in frames.items():
        counts = {}
        if not frame.empty:
            for key in frame[key_columns].itertuples(index=False, name=None):
                counts[key] = counts.get(key, 0) + 1
        row_counts[name] = counts
        present.update(counts)
    incomplete = present - completed
    for key in completed:
        if (
            row_counts["losses"].get(key, 0) != expected_loss_rows
            or row_counts["predictions"].get(key, 0) != expected_prediction_rows
        ):
            incomplete.add(key)
    if incomplete:
        for name, frame in frames.items():
            if frame.empty:
                continue
            row_keys = list(frame[key_columns].itertuples(index=False, name=None))
            _replace_rows(
                paths[name],
                frame.loc[[key not in incomplete for key in row_keys]],
            )
    return completed - incomplete


def run_multisource_experiments(args):
    models = _parse_csv_list(args.models, "models")
    if set(models) - set(MODEL_NAMES):
        raise ValueError(f"unknown models: {sorted(set(models) - set(MODEL_NAMES))}")
    if args.runs < 1 or args.source_epochs < 1 or args.target_epochs < 1:
        raise ValueError("runs, source epochs, and target epochs must be positive")
    if args.max_batches_per_epoch is not None and (
        args.max_batches_per_epoch < 1 or args.runs != 1
    ):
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

    source_domains = {
        task: load_domain(TASKS[task][0])
        for task in SOURCE_TASKS
    }
    target_domain = load_domain("tetouan_region1_power")
    prepared = prepare_multisource_data(
        source_domains,
        target_domain,
        sequence_length=args.sequence_length,
        running_days=args.running_days,
        testing_days=args.testing_days,
    )
    settings = {
        "task": MULTISOURCE_TASK,
        "source_tasks": list(SOURCE_TASKS),
        "models": models,
        "conditions": [f"quantile_{method}" for method, _ in FUSION_METHODS],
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
    config = {
        "settings": settings,
        "source_rows": {
            task: len(domain.values) for task, domain in source_domains.items()
        },
        "target_rows": len(target_domain.values),
        "target_test_timestamps": [
            prepared.target_test_timestamps[0].isoformat(),
            prepared.target_test_timestamps[-1].isoformat(),
        ],
        "diagnostic_boundary": (
            "source first 90%; target first running_days*24 + sequence_length "
            "rows in the selected window; target test rows excluded"
        ),
        "weight_formulas": SOURCE_WEIGHT_FORMULAS,
        "source_sample_policy": (
            "replacement sampling; each source contributes its configured total "
            "probability mass; num_samples equals total source windows per epoch"
        ),
    }
    _write_or_validate_config(results_dir, config, args.resume)
    pd.DataFrame(prepared.diagnostic_rows).to_csv(
        results_dir / "domain_diagnostics.csv", index=False, encoding="utf-8"
    )
    weight_rows = []
    for condition, (source_weights, _) in build_source_samplers(
        prepared.source_lengths, prepared.similarity_scores, args.seed_base
    ).items():
        method = condition.removeprefix("quantile_")
        metric = None if method == "equal" else method
        for task, weight in source_weights.items():
            weight_rows.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "source_task": task,
                    "score": (
                        prepared.similarity_scores[metric][task]
                        if metric is not None
                        else np.nan
                    ),
                    "weight": weight,
                    "source_windows": prepared.source_lengths[task],
                }
            )
    pd.DataFrame(weight_rows).to_csv(
        results_dir / "source_weights.csv", index=False, encoding="utf-8"
    )

    expected_keys = _expected_run_keys(models, args.runs, args.seed_base)
    completed_keys = _load_completed_runs(
        results_dir,
        expected_keys,
        args.source_epochs + args.target_epochs,
        args.testing_days * 24,
        args.resume,
    )
    completed = len(completed_keys)
    total = len(expected_keys)
    for model_name in models:
        for method, _ in FUSION_METHODS:
            condition = f"quantile_{method}"
            for run_index in range(args.runs):
                seed = args.seed_base + run_index
                key = (MULTISOURCE_TASK, model_name, condition, seed)
                if key in completed_keys:
                    continue
                sampler = build_source_samplers(
                    prepared.source_lengths, prepared.similarity_scores, seed
                )[condition][1]
                seed_everything(seed)
                try:
                    metric_row, loss_rows, prediction_rows = run_one(
                        prepared=prepared,
                        task=MULTISOURCE_TASK,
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
                        source_sampler=sampler,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"run failed: model={model_name}, condition={condition}, "
                        f"seed={seed}"
                    ) from exc
                _append_rows(results_dir / "loss_curves_raw.csv", loss_rows)
                _append_rows(
                    results_dir / "prediction_series.csv", prediction_rows
                )
                _append_rows(results_dir / "raw_metrics.csv", [metric_row])
                completed_keys.add(key)
                completed += 1
                print(
                    f"[{completed}/{total}] {model_name} | {condition} | "
                    f"seed={seed} | MAE={metric_row['MAE']:.3f} "
                    f"RMSE={metric_row['RMSE']:.3f} "
                    f"R2={metric_row['R2']:.3f} "
                    f"time={metric_row['runtime_seconds']:.1f}s",
                    flush=True,
                )
    print(f"Multisource experiment matrix complete: {completed}/{total} runs in {results_dir}")


def main(argv=None):
    args = _build_parser().parse_args(argv)
    run_multisource_experiments(args)


if __name__ == "__main__":
    main()

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

from experiments.run_quantile_mapping import METRICS, MODEL_NAMES, TASKS


GROUP_COLUMNS = ("task", "model", "condition")
RUN_KEY_COLUMNS = ("task", "model", "condition", "seed")
SUMMARY_METRICS = (*METRICS, "runtime_seconds")


def _validate_metrics(raw_metrics):
    required = set(RUN_KEY_COLUMNS) | set(SUMMARY_METRICS)
    missing_columns = required - set(raw_metrics.columns)
    if missing_columns:
        raise ValueError(f"raw metrics are missing columns: {sorted(missing_columns)}")
    if raw_metrics.empty:
        return raw_metrics.copy()
    frame = raw_metrics.copy()
    if frame[list(RUN_KEY_COLUMNS)].isna().any().any():
        raise ValueError("raw metrics contain empty run keys")
    if frame.duplicated(list(RUN_KEY_COLUMNS)).any():
        raise ValueError("raw metrics contain duplicate task/model/condition/seed rows")
    for metric in SUMMARY_METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="raise")
        if not np.isfinite(frame[metric].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"raw metrics contain non-finite {metric} values")
    return frame


def summarize_metrics(raw_metrics):
    frame = _validate_metrics(raw_metrics)
    columns = [
        *GROUP_COLUMNS,
        "runs",
        *[
            column
            for metric in SUMMARY_METRICS
            for column in (f"{metric}_mean", f"{metric}_std")
        ],
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    grouped = frame.groupby(list(GROUP_COLUMNS), sort=True, dropna=False)
    summary = grouped[list(SUMMARY_METRICS)].agg(["mean", "std"])
    summary.columns = [
        f"{metric}_{statistic}" for metric, statistic in summary.columns
    ]
    summary.insert(0, "runs", grouped.size())
    return summary.reset_index()[columns]


def compare_conditions(
    raw_metrics,
    baseline="minmax",
    candidate="quantile",
    expected_seeds=None,
):
    frame = _validate_metrics(raw_metrics)
    rows = []
    task_models = frame[["task", "model"]].drop_duplicates().sort_values(
        ["task", "model"]
    )
    for task, model in task_models.itertuples(index=False, name=None):
        task_model = frame[(frame["task"] == task) & (frame["model"] == model)]
        baseline_rows = task_model[task_model["condition"] == baseline].set_index(
            "seed"
        )
        candidate_rows = task_model[task_model["condition"] == candidate].set_index(
            "seed"
        )
        available_seeds = set(baseline_rows.index) | set(candidate_rows.index)
        seed_universe = (
            set(expected_seeds) if expected_seeds is not None else available_seeds
        )
        common_seeds = sorted(
            seed_universe & set(baseline_rows.index) & set(candidate_rows.index)
        )
        missing_seeds = sorted(seed_universe - set(common_seeds))

        for metric in METRICS:
            baseline_values = baseline_rows.loc[common_seeds, metric].to_numpy(
                dtype=np.float64
            )
            candidate_values = candidate_rows.loc[common_seeds, metric].to_numpy(
                dtype=np.float64
            )
            t_statistic = t_p_value = wilcoxon_statistic = wilcoxon_p_value = np.nan
            if len(common_seeds) >= 2:
                t_result = ttest_rel(candidate_values, baseline_values)
                t_statistic = float(t_result.statistic)
                t_p_value = float(t_result.pvalue)
                differences = candidate_values - baseline_values
                if np.all(differences == 0.0):
                    wilcoxon_statistic = 0.0
                    wilcoxon_p_value = 1.0
                else:
                    w_result = wilcoxon(
                        candidate_values,
                        baseline_values,
                        zero_method="wilcox",
                    )
                    wilcoxon_statistic = float(w_result.statistic)
                    wilcoxon_p_value = float(w_result.pvalue)
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "baseline": baseline,
                    "candidate": candidate,
                    "metric": metric,
                    "paired_n": len(common_seeds),
                    "missing_pair_seeds": ";".join(
                        str(seed) for seed in missing_seeds
                    ),
                    "baseline_mean": (
                        float(baseline_values.mean())
                        if len(baseline_values)
                        else np.nan
                    ),
                    "candidate_mean": (
                        float(candidate_values.mean())
                        if len(candidate_values)
                        else np.nan
                    ),
                    "paired_t_statistic": t_statistic,
                    "paired_t_p": t_p_value,
                    "wilcoxon_statistic": wilcoxon_statistic,
                    "wilcoxon_p": wilcoxon_p_value,
                }
            )
    return pd.DataFrame(rows)


def _read_optional_csv(path):
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _expected_keys(settings):
    seeds = range(settings["seed_base"], settings["seed_base"] + settings["runs"])
    return {
        (task, model, condition, seed)
        for task in settings["tasks"]
        for model in settings["models"]
        for condition in settings["conditions"]
        for seed in seeds
    }


def _format_number(value, digits=4):
    if pd.isna(value) or not np.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _summary_cell(summary, task, model, condition, metric):
    selected = summary[
        (summary["task"] == task)
        & (summary["model"] == model)
        & (summary["condition"] == condition)
    ]
    if selected.empty:
        return "—"
    row = selected.iloc[0]
    mean = row[f"{metric}_mean"]
    std = row[f"{metric}_std"]
    if pd.isna(mean):
        return "—"
    spread = _format_number(std) if pd.notna(std) else "—"
    return f"{_format_number(mean)} ± {spread} (n={int(row['runs'])})"


def _prediction_plots(results_dir, predictions):
    if predictions.empty:
        return []
    required = set(RUN_KEY_COLUMNS) | {"test_index", "actual", "prediction"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction series are missing columns: {sorted(missing)}")
    paths = []
    group_columns = ["task", "model", "condition"]
    for (task, model, condition), frame in predictions.groupby(
        group_columns, sort=True
    ):
        grouped = frame.groupby("test_index", sort=True).agg(
            actual=("actual", "mean"),
            prediction=("prediction", "mean"),
            prediction_std=("prediction", "std"),
            seeds=("seed", "nunique"),
        )
        x = grouped.index.to_numpy()
        figure, axis = plt.subplots(figsize=(11, 4))
        axis.plot(x, grouped["actual"], color="black", linewidth=1.2, label="Actual")
        axis.plot(
            x,
            grouped["prediction"],
            linewidth=1.2,
            label="Mean prediction across seeds",
        )
        if grouped["seeds"].max() > 1:
            spread = grouped["prediction_std"].fillna(0.0).to_numpy()
            mean = grouped["prediction"].to_numpy()
            axis.fill_between(
                x,
                mean - spread,
                mean + spread,
                alpha=0.2,
                label="Prediction ±1 SD across seeds",
            )
        axis.set_title(f"{task} | {model} | {condition}")
        axis.set_xlabel("Test hour")
        axis.set_ylabel("Load (physical units)")
        axis.grid(alpha=0.2)
        axis.legend()
        figure.tight_layout()
        safe_model = re.sub(r"[^A-Za-z0-9_-]+", "_", model)
        path = results_dir / f"{task}_{safe_model}_{condition}_predictions.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        paths.append(path)
    return paths


def _relative_link(path, output_path, label):
    relative = Path(
        os.path.relpath(path.resolve(), output_path.parent.resolve())
    ).as_posix()
    return f"[{label}]({relative})"


def _render_diagnostics(diagnostics, tasks):
    lines = [
        "| Task | Stage | Pearson daily profile | RBF MMD | Peak-hour overlap |",
        "|---|---|---:|---:|---:|",
    ]
    if diagnostics.empty:
        lines.append("| — | — | — | — | — |")
        return lines
    for task in tasks:
        task_rows = diagnostics[diagnostics["task"] == task]
        for _, row in task_rows.sort_values("stage").iterrows():
            lines.append(
                f"| {task} | {row['stage']} | "
                f"{_format_number(row.get('pearson'))} | "
                f"{_format_number(row.get('mmd_rbf'))} | "
                f"{_format_number(row.get('peak_hour_overlap'))} |"
            )
    return lines


def write_report(results_dir, output_path):
    results_dir = Path(results_dir).resolve()
    output_path = Path(output_path).resolve()
    config_path = results_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"run configuration does not exist: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["settings"]

    raw_metrics = _read_optional_csv(results_dir / "raw_metrics.csv")
    if raw_metrics.empty and not len(raw_metrics.columns):
        raw_metrics = pd.DataFrame(
            columns=[*RUN_KEY_COLUMNS, *SUMMARY_METRICS]
        )
    raw_metrics = _validate_metrics(raw_metrics)
    summary = summarize_metrics(raw_metrics)
    summary_path = results_dir / "metrics_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    expected_seeds = list(
        range(settings["seed_base"], settings["seed_base"] + settings["runs"])
    )
    comparisons = compare_conditions(
        raw_metrics, expected_seeds=expected_seeds
    )
    comparisons_path = results_dir / "paired_tests.csv"
    comparisons.to_csv(comparisons_path, index=False, encoding="utf-8")

    diagnostics = _read_optional_csv(results_dir / "domain_diagnostics.csv")
    predictions = _read_optional_csv(results_dir / "prediction_series.csv")
    prediction_paths = _prediction_plots(results_dir, predictions)
    failed_runs = _read_optional_csv(results_dir / "failed_runs.csv")

    actual_keys = set(
        raw_metrics[list(RUN_KEY_COLUMNS)].itertuples(index=False, name=None)
    )
    expected_keys = _expected_keys(settings)
    unexpected_keys = actual_keys - expected_keys
    if unexpected_keys:
        raise ValueError(f"raw metrics contain runs outside run_config: {unexpected_keys}")
    missing_keys = sorted(expected_keys - actual_keys)

    tasks = settings["tasks"]
    models = settings["models"]
    conditions = settings["conditions"]
    baseline = "minmax"
    candidate = "quantile"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 分位数映射与 Min-Max 对照实验结果",
        "",
        "## 实验设计与数据处理",
        "",
        "- 迁移方向：Panama、Tetouan Region2、Tetouan Region3 → Tetouan Region1。",
        "- 比较方法：源域分布映射到目标域的分位数映射，与独立 Min-Max 基线。",
        "- 预测任务：使用过去 5 小时、4 个输入特征预测下一小时负荷。",
        "- 目标域切分：7 天微调，之后 30 天测试；测试集不参与缩放器或分位数映射拟合。",
        "- 评价指标：MAE、MAPE（百分比）、RMSE、R²；运行时间以秒计。",
        "- 分布诊断：24 小时平均负荷 Pearson 相关、固定带宽 RBF MMD、峰值小时分布重合度。",
        "",
        "## 本次实际运行配置",
        "",
        f"- Tasks: {', '.join(tasks)}",
        f"- Models: {', '.join(models)}",
        f"- Conditions: {', '.join(conditions)}",
        f"- Runs: {settings['runs']}; seeds: {expected_seeds[0]}–{expected_seeds[-1]}",
        f"- Epochs: source={settings['source_epochs']}, target={settings['target_epochs']}",
        f"- Device: {settings['device']}; batch limit: {settings['max_batches_per_epoch']}",
        f"- Data row counts: `{json.dumps(config.get('data_rows', {}), ensure_ascii=False)}`",
        "",
        "## 运行完整性",
        "",
        f"- Expected run combinations: {len(expected_keys)}",
        f"- Completed run combinations: {len(actual_keys)}",
        f"- Missing run combinations: {len(missing_keys)}",
        f"- Failed run records: {len(failed_runs)}"
        + (
            " (details in `failed_runs.csv`)."
            if not failed_runs.empty
            else " (the runner stops and raises on the first failure)."
        ),
    ]
    if missing_keys:
        lines.extend(["", "Missing combinations (up to 30 shown):", ""])
        lines.extend(
            [
                "| Task | Model | Condition | Seed |",
                "|---|---|---|---:|",
            ]
        )
        for task, model, condition, seed in missing_keys[:30]:
            lines.append(f"| {task} | {model} | {condition} | {seed} |")
        if len(missing_keys) > 30:
            lines.append(f"| … | … | … | {len(missing_keys) - 30} more |")

    lines.extend(["", "## 分布诊断", ""])
    lines.extend(_render_diagnostics(diagnostics, tasks))
    lines.extend(
        [
            "",
            "## Forecast performance",
            "",
            "Each cell reports Min-Max and quantile mean ± sample standard deviation. "
            "MAE/RMSE use physical load units; MAPE is percent; R² is dimensionless.",
            "",
        ]
    )
    for task in tasks:
        lines.extend([f"### {task}", ""])
        lines.append("| Metric | " + " | ".join(models) + " |")
        lines.append("|---|" + "---:|" * len(models))
        for metric in METRICS:
            cells = []
            for model in models:
                values = []
                for condition in (baseline, candidate):
                    label = "Min-Max" if condition == baseline else "Quantile"
                    if condition in conditions:
                        value = _summary_cell(
                            summary, task, model, condition, metric
                        )
                    else:
                        value = "—"
                    values.append(f"{label}: {value}")
                cells.append("<br>".join(values))
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## Paired statistical tests",
            "",
            "Tests pair rows by task, model, and seed, never by file order. "
            "P-values are not calculated with fewer than two complete pairs; "
            "interpretation depends on the number of completed seeds.",
            "",
            "| Task | Model | Metric | Paired n | Missing pair seeds | t-test p | Wilcoxon p |",
            "|---|---|---|---:|---|---:|---:|",
        ]
    )
    if comparisons.empty:
        lines.append("| — | — | — | 0 | — | — | — |")
    else:
        for _, row in comparisons.iterrows():
            lines.append(
                f"| {row['task']} | {row['model']} | {row['metric']} | "
                f"{int(row['paired_n'])} | {row['missing_pair_seeds'] or '—'} | "
                f"{_format_number(row['paired_t_p'])} | "
                f"{_format_number(row['wilcoxon_p'])} |"
            )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Results describe only the completed runs listed above; missing combinations are not imputed.",
            "- A one-seed pilot has no meaningful across-seed standard deviation or inferential power.",
            "- Distribution diagnostics describe training-prefix similarity and do not establish forecasting improvement.",
            "- The reported comparisons do not adjust p-values for multiple testing.",
            "",
            "## Artifacts",
            "",
        ]
    )
    artifacts = [
        (config_path, "Run configuration"),
        (results_dir / "raw_metrics.csv", "Raw forecast metrics"),
        (summary_path, "Metric summary"),
        (comparisons_path, "Paired tests CSV"),
        (results_dir / "domain_diagnostics.csv", "Domain diagnostics"),
        (results_dir / "transform_metadata.csv", "Transform metadata"),
        (results_dir / "loss_curves_raw.csv", "Training loss records"),
        (results_dir / "prediction_series.csv", "Per-run predictions"),
        (results_dir / "failed_runs.csv", "Failed run records"),
    ]
    for path, label in artifacts:
        if path.is_file():
            lines.append(f"- {_relative_link(path, output_path, label)}")
    for path in prediction_paths:
        lines.append(
            f"- {_relative_link(path, output_path, path.stem + ' prediction plot')}"
        )
    for path in sorted(results_dir.glob("*_quantile_load_distribution.png")):
        lines.append(
            f"- {_relative_link(path, output_path, path.stem + ' distribution plot')}"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize quantile mapping transfer experiment results."
    )
    parser.add_argument("--results-dir", required=True)
    parser.add_argument(
        "--output",
        default="创新点二分位数映射实验结果.md",
    )
    args = parser.parse_args(argv)
    output_path = write_report(args.results_dir, args.output)
    print(f"wrote report to {output_path}")


if __name__ == "__main__":
    main()

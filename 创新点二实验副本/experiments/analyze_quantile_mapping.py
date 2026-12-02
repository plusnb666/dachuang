import argparse
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

COPY_ROOT = Path(__file__).resolve().parents[1]
if str(COPY_ROOT) not in sys.path:
    sys.path.insert(0, str(COPY_ROOT))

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
        "| 迁移任务 | 阶段 | 24 小时负荷 Pearson 相关 | RBF MMD | 峰值时段重合度 |",
        "|---|---|---:|---:|---:|",
    ]
    if diagnostics.empty:
        lines.append("| — | — | — | — | — |")
        return lines
    for task in tasks:
        task_rows = diagnostics[diagnostics["task"] == task]
        stage_order = task_rows["stage"].map({"before": 0, "after": 1}).fillna(2)
        task_rows = task_rows.assign(_stage_order=stage_order).sort_values(
            ["_stage_order", "stage"]
        )
        for _, row in task_rows.iterrows():
            stage = {"before": "映射前", "after": "映射后"}.get(
                row["stage"], row["stage"]
            )
            lines.append(
                f"| {task} | {stage} | "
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
        f"- 迁移任务：{', '.join(tasks)}",
        f"- 模型：{', '.join(models)}",
        f"- 方法条件：{', '.join(conditions)}（minmax 为 Min-Max 基线，quantile 为分位数映射）",
        f"- 每组 {settings['runs']} 个随机种子：{expected_seeds[0]}–{expected_seeds[-1]}",
        f"- 训练轮数：源域预训练 {settings['source_epochs']} 轮；目标域微调 {settings['target_epochs']} 轮",
        f"- 设备：{settings['device']}；每轮批次数限制：{settings['max_batches_per_epoch']}",
        f"- 数据行数：`{json.dumps(config.get('data_rows', {}), ensure_ascii=False)}`",
        "",
        "## 运行完整性",
        "",
        f"- 预期运行组合数：{len(expected_keys)}",
        f"- 已完成运行组合数：{len(actual_keys)}",
        f"- 缺少运行组合数：{len(missing_keys)}",
        f"- 失败记录数：{len(failed_runs)}"
        + (
            "（详情见 `failed_runs.csv`。）"
            if not failed_runs.empty
            else "（runner 遇到失败会立即停止并报错。）"
        ),
    ]
    if missing_keys:
        lines.extend(["", "缺少的运行组合（最多列出 30 项）：", ""])
        lines.extend(
            [
                "| 迁移任务 | 模型 | 方法 | 种子 |",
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
            "## 预测性能",
            "",
            "每个单元格依次列出 Min-Max 基线和分位数映射的均值 ± 样本标准差。"
            "MAE/RMSE 使用负荷物理单位；MAPE 为百分比；R² 无量纲。",
            "",
        ]
    )
    for task in tasks:
        lines.extend([f"### {task}", ""])
        lines.append("| 指标 | " + " | ".join(models) + " |")
        lines.append("|---|" + "---:|" * len(models))
        for metric in METRICS:
            cells = []
            for model in models:
                values = []
                for condition in (baseline, candidate):
                    label = "Min-Max 基线" if condition == baseline else "分位数映射"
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
            "## 配对统计检验",
            "",
            "按照迁移任务、模型和种子配对，不依赖 CSV 行顺序。"
            "完整配对少于 2 组时不计算 p 值；应结合种子数量谨慎解释统计检验结果。",
            "",
            "| 迁移任务 | 模型 | 指标 | 配对数 | 缺失配对种子 | 配对 t 检验 p 值 | Wilcoxon 检验 p 值 |",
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
            "## 结果解读注意事项",
            "",
            "- 结果仅描述已完成的运行；缺失组合不进行估算或填补。",
            f"- 每组 {settings['runs']} 个随机种子，跨种子标准差和统计检验的把握度有限，应谨慎解释 p 值。",
            "- 分布诊断反映训练前缀的域间相似度，不等同于预测性能提升。",
            "- 本报告未对多重比较进行 p 值校正。",
            "",
            "## 结果文件",
            "",
        ]
    )
    artifacts = [
        (config_path, "运行配置"),
        (results_dir / "raw_metrics.csv", "逐次预测指标"),
        (summary_path, "指标汇总"),
        (comparisons_path, "配对检验结果"),
        (results_dir / "domain_diagnostics.csv", "域分布诊断"),
        (results_dir / "transform_metadata.csv", "转换器拟合信息"),
        (results_dir / "loss_curves_raw.csv", "训练损失记录"),
        (results_dir / "prediction_series.csv", "逐次预测序列"),
        (results_dir / "failed_runs.csv", "失败运行记录"),
    ]
    for path, label in artifacts:
        if path.is_file():
            lines.append(f"- {_relative_link(path, output_path, label)}")
    for path in prediction_paths:
        lines.append(
            f"- {_relative_link(path, output_path, path.stem + ' 预测曲线')}"
        )
    for path in sorted(results_dir.glob("*_quantile_load_distribution.png")):
        lines.append(
            f"- {_relative_link(path, output_path, path.stem + ' 负荷分布图')}"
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

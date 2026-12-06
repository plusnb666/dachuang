import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

COPY_ROOT = Path(__file__).resolve().parents[1]
if str(COPY_ROOT) not in sys.path:
    sys.path.insert(0, str(COPY_ROOT))

METRICS = ("MAE", "MAPE", "RMSE", "R2")
RUN_KEYS = ("task", "model", "condition", "seed")
FUSION_LABELS = {
    "quantile_equal": "等权",
    "quantile_pearson": "Pearson 加权",
    "quantile_mmd_rbf": "MMD 加权",
    "quantile_peak_hour_overlap": "峰值重合度加权",
}


def _validate_fusion_metrics(metrics):
    if metrics.empty and not len(metrics.columns):
        return pd.DataFrame(columns=[*RUN_KEYS, *METRICS])
    required = set(RUN_KEYS) | set(METRICS)
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"fusion metrics are missing columns: {sorted(missing)}")
    frame = metrics.copy()
    if frame.empty:
        return frame
    if frame[list(RUN_KEYS)].isna().any().any():
        raise ValueError("fusion metrics contain empty run keys")
    if frame.duplicated(list(RUN_KEYS)).any():
        raise ValueError("fusion metrics contain duplicate run keys")
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="raise")
        if not np.isfinite(frame[metric].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"fusion metrics contain non-finite {metric} values")
    return frame


def summarize_fusion_metrics(metrics, fusion_level):
    frame = _validate_fusion_metrics(metrics)
    columns = [
        "fusion_level",
        "task",
        "model",
        "condition",
        "runs",
        *[
            column
            for metric in METRICS
            for column in (f"{metric}_mean", f"{metric}_std")
        ],
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    grouped = frame.groupby(["task", "model", "condition"], sort=True, dropna=False)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [
        f"{metric}_{statistic}" for metric, statistic in summary.columns
    ]
    summary.insert(0, "runs", grouped.size())
    summary.insert(0, "fusion_level", fusion_level)
    return summary.reset_index()[columns]


def compare_fusion_methods(
    metrics, fusion_level, baseline="quantile_equal", expected_seeds=None
):
    frame = _validate_fusion_metrics(metrics)
    rows = []
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "fusion_level",
                "task",
                "model",
                "baseline",
                "candidate",
                "metric",
                "paired_n",
                "missing_pair_seeds",
                "baseline_mean",
                "candidate_mean",
                "paired_t_p",
                "wilcoxon_p",
            ]
        )

    for (task, model), group in frame.groupby(["task", "model"], sort=True):
        baseline_rows = group[group["condition"] == baseline].set_index("seed")
        for candidate in sorted(set(group["condition"]) - {baseline}):
            candidate_rows = group[group["condition"] == candidate].set_index("seed")
            available_seeds = set(baseline_rows.index) | set(candidate_rows.index)
            seed_universe = (
                set(expected_seeds)
                if expected_seeds is not None
                else available_seeds
            )
            common_seeds = sorted(
                seed_universe
                & set(baseline_rows.index)
                & set(candidate_rows.index)
            )
            missing_seeds = sorted(seed_universe - set(common_seeds))
            for metric in METRICS:
                baseline_values = baseline_rows.loc[
                    common_seeds, metric
                ].to_numpy(dtype=np.float64)
                candidate_values = candidate_rows.loc[
                    common_seeds, metric
                ].to_numpy(dtype=np.float64)
                t_p_value = wilcoxon_p_value = np.nan
                if len(common_seeds) >= 2:
                    differences = candidate_values - baseline_values
                    if np.all(differences == 0.0):
                        t_p_value = 1.0
                        wilcoxon_p_value = 1.0
                    else:
                        if np.all(differences == differences[0]):
                            t_p_value = 0.0
                        else:
                            t_p_value = float(
                                ttest_rel(candidate_values, baseline_values).pvalue
                            )
                        wilcoxon_p_value = float(
                            wilcoxon(
                                candidate_values,
                                baseline_values,
                                zero_method="wilcox",
                            ).pvalue
                        )
                rows.append(
                    {
                        "fusion_level": fusion_level,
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
                        "paired_t_p": t_p_value,
                        "wilcoxon_p": wilcoxon_p_value,
                    }
                )
    return pd.DataFrame(rows)


def _read_csv(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_config(results_dir):
    path = Path(results_dir) / "run_config.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _format(value, digits=4):
    if pd.isna(value) or not np.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _link(path, output_path, label):
    relative = Path(
        os.path.relpath(Path(path).resolve(), output_path.parent.resolve())
    ).as_posix()
    return f"[{label}]({relative})"


def _summary_cell(row):
    if row is None:
        return "—"
    standard_deviation = row["MAE_std"]
    spread = _format(standard_deviation) if pd.notna(standard_deviation) else "—"
    return (
        f"{_format(row['MAE_mean'])} ± {spread}; "
        f"{_format(row['RMSE_mean'])} ± "
        f"{_format(row['RMSE_std']) if pd.notna(row['RMSE_std']) else '—'}"
    )


def _render_weights(weight_frames):
    lines = [
        "| 融合层级 | 方法 | 源域 | 相似度得分 | 采样/预测权重 |",
        "|---|---|---|---:|---:|",
    ]
    if not weight_frames:
        lines.append("| — | — | — | — | — |")
        return lines
    for level, frame in weight_frames:
        if frame.empty:
            continue
        for _, row in frame.iterrows():
            lines.append(
                f"| {level} | {FUSION_LABELS.get(row['condition'], row['condition'])} | "
                f"{row['source_task']} | {_format(row.get('score'))} | "
                f"{_format(row.get('weight'))} |"
            )
    return lines


def write_report(
    single_source_results_dir,
    model_fusion_results_dir,
    multisource_results_dir,
    output_path,
):
    single_source_results_dir = Path(single_source_results_dir).resolve()
    model_fusion_results_dir = Path(model_fusion_results_dir).resolve()
    multisource_results_dir = Path(multisource_results_dir).resolve()
    output_path = Path(output_path).resolve()

    single_metrics = _read_csv(single_source_results_dir / "raw_metrics.csv")
    if not single_metrics.empty:
        single_metrics = single_metrics[
            single_metrics["condition"] == "quantile"
        ].copy()
    single_summary = summarize_fusion_metrics(single_metrics, "single-source")

    model_config = _read_config(model_fusion_results_dir)
    data_config = _read_config(multisource_results_dir)
    single_config = _read_config(single_source_results_dir)
    single_settings = single_config.get("settings", {})
    model_settings = model_config.get("settings", {})
    data_settings = data_config.get("settings", {})
    metric_inputs = []
    for level, directory, filename in (
        ("model-level", model_fusion_results_dir, "model_fusion_metrics.csv"),
        ("data-level", multisource_results_dir, "raw_metrics.csv"),
    ):
        metrics = _read_csv(directory / filename)
        if not metrics.empty:
            metrics = _validate_fusion_metrics(metrics)
            metrics["fusion_level"] = level
            metric_inputs.append((level, metrics))

    summaries = [
        summarize_fusion_metrics(metrics, level)
        for level, metrics in metric_inputs
    ]
    combined_summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    comparison_frames = []
    for level, metrics in metric_inputs:
        settings = model_settings if level == "model-level" else data_settings
        seed_base = settings.get("seed_base")
        runs = settings.get("runs")
        expected_seeds = (
            range(seed_base, seed_base + runs)
            if isinstance(seed_base, int)
            and not isinstance(seed_base, bool)
            and isinstance(runs, int)
            and not isinstance(runs, bool)
            and runs > 0
            else None
        )
        comparison_frames.append(
            compare_fusion_methods(
                metrics, level, expected_seeds=expected_seeds
            )
        )
    comparisons = (
        pd.concat(comparison_frames, ignore_index=True)
        if comparison_frames
        else pd.DataFrame()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_name("fusion_metrics_summary.csv")
    comparison_path = output_path.with_name("fusion_paired_tests.csv")
    combined_summary.to_csv(summary_path, index=False, encoding="utf-8")
    comparisons.to_csv(comparison_path, index=False, encoding="utf-8")

    model_weights = _read_csv(
        model_fusion_results_dir / "model_fusion_weights.csv"
    )
    data_weights = _read_csv(multisource_results_dir / "source_weights.csv")
    diagnostics = _read_csv(single_source_results_dir / "domain_diagnostics.csv")
    is_pilot = data_settings.get("max_batches_per_epoch") is not None
    if is_pilot:
        data_level_note = "数据级 pilot 结果仅用于流程验证。"
        data_level_boundary = (
            "当前数据级 pilot 仅用于流程验证，不能作为正式性能结论。"
        )
    elif data_settings:
        data_level_note = (
            f"数据级结果来自正式多种子训练（{data_settings.get('runs', '未知')} 个种子）。"
        )
        data_level_boundary = (
            f"当前数据级结果为正式训练，包含 "
            f"{data_settings.get('runs', '未知')} 个随机种子；统计结论仍需谨慎解释。"
        )
    else:
        data_level_note = "尚无正式数据级结果。"
        data_level_boundary = "当前尚无数据级正式结果，不能据此比较联合训练效果。"

    lines = [
        "# 分位数映射 + 多源相似度加权融合实验报告",
        "",
        "## 实验口径",
        "",
        "- 目标任务：Panama、Tetouan Region2、Tetouan Region3 → Tetouan Region1。",
        "- 模型级融合：复用已有分位数映射单源预测，按源域权重合并输出；不重新训练。",
        "- 数据级融合：合并映射后的源域训练窗口，使用加权有放回采样预训练，再用目标域训练集微调。",
        "- Pearson 和峰值重合度越大越相似；RBF MMD 越小越相似。",
        "- 权重公式：Pearson `max(r, 0)` 归一化；MMD `1/(distance+1e-8)` 归一化；峰值重合度直接归一化；等权为 `1/源域数`。",
        "- 源域映射和相似度诊断只使用源域训练前缀及目标域微调训练窗口；30 天目标测试窗口只用于最终评估。",
        "- 指标为 MAE、MAPE（百分比）、RMSE、R²；均值 ± 样本标准差按种子计算。",
        "",
        "## 数据级训练状态",
        "",
    ]
    if not data_settings:
        lines.append("- 尚无数据级训练结果。")
    else:
        status = "pilot（每阶段每轮批次数受限，不能作为正式结果）" if is_pilot else "正式训练"
        lines.extend(
            [
                f"- 当前结果类型：{status}",
                f"- 模型：{', '.join(data_settings.get('models', []))}",
                f"- 配置种子数：{data_settings.get('runs', '未知')}",
                f"- 每阶段轮数：{data_settings.get('source_epochs', '未知')} / {data_settings.get('target_epochs', '未知')}",
                f"- 设备：{data_settings.get('device', '未知')}；每轮批次数限制：{data_settings.get('max_batches_per_epoch')}",
            ]
        )
    lines.extend(["", "## 单源分位数映射对照", ""])
    if single_summary.empty:
        lines.append("无可用单源分位数映射指标。")
    else:
        lines.extend(
            [
                "| 源域任务 | 模型 | 种子数 | MAE 均值±SD | RMSE 均值±SD |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for _, row in single_summary.sort_values(
            ["task", "model"]
        ).iterrows():
            lines.append(
                f"| {row['task']} | {row['model']} | {int(row['runs'])} | "
                f"{_format(row['MAE_mean'])} ± {_format(row['MAE_std'])} | "
                f"{_format(row['RMSE_mean'])} ± {_format(row['RMSE_std'])} |"
            )

    lines.extend(["", "## 分位数映射后的训练集相似度", ""])
    if diagnostics.empty:
        lines.append("无可用域诊断数据。")
    else:
        after = diagnostics[diagnostics["stage"] == "after"]
        lines.extend(
            [
                "| 源域任务 | Pearson | RBF MMD | 峰值时段重合度 |",
                "|---|---:|---:|---:|",
            ]
        )
        for _, row in after.iterrows():
            lines.append(
                f"| {row['task']} | {_format(row['pearson'])} | "
                f"{_format(row['mmd_rbf'])} | "
                f"{_format(row['peak_hour_overlap'])} |"
            )

    lines.extend(["", "## 融合权重", ""])
    lines.extend(
        _render_weights(
            [
                ("模型级（预测融合）", model_weights),
                ("数据级（采样概率质量）", data_weights),
            ]
        )
    )

    lines.extend(
        [
            "",
            "## 融合性能汇总",
            "",
            "每项依次给出 MAE 均值±SD 和 RMSE 均值±SD；" + data_level_note,
            "",
            "| 融合层级 | 模型 | 方法 | 种子数 | MAE 均值±SD | RMSE 均值±SD |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    if combined_summary.empty:
        lines.append("| — | — | — | 0 | — | — |")
    else:
        for _, row in combined_summary.sort_values(
            ["fusion_level", "model", "condition"]
        ).iterrows():
            lines.append(
                f"| {row['fusion_level']} | {row['model']} | "
                f"{FUSION_LABELS.get(row['condition'], row['condition'])} | "
                f"{int(row['runs'])} | {_summary_cell(row)} |"
            )

    lines.extend(
        [
            "",
            "## 等权基线配对比较",
            "",
            "按模型和随机种子配对；候选方法与等权融合比较。配对数少于 2 时不计算 p 值。",
            "",
            "| 融合层级 | 模型 | 候选方法 | 指标 | 配对数 | 等权均值 | 候选均值 | paired t p | Wilcoxon p |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    if comparisons.empty:
        lines.append("| — | — | — | — | 0 | — | — | — | — |")
    else:
        for _, row in comparisons.iterrows():
            lines.append(
                f"| {row['fusion_level']} | {row['model']} | "
                f"{FUSION_LABELS.get(row['candidate'], row['candidate'])} | "
                f"{row['metric']} | {int(row['paired_n'])} | "
                f"{_format(row['baseline_mean'])} | {_format(row['candidate_mean'])} | "
                f"{_format(row['paired_t_p'])} | {_format(row['wilcoxon_p'])} |"
            )
    if model_settings and single_settings:
        lines.extend(
            [
                "",
                "## 解读边界",
                "",
                "- 模型级结果复用既有单源模型和预测，因此反映的是输出融合，不是联合训练增益。",
                "- 数据级融合改变源域训练样本分布。",
                f"- {data_level_boundary}",
                "- 小样本配对检验仅作描述性参考；本报告未进行多重比较校正。",
            ]
        )

    lines.extend(["", "## 结果文件", ""])
    artifacts = (
        (single_source_results_dir / "raw_metrics.csv", "单源指标"),
        (model_fusion_results_dir / "model_fusion_metrics.csv", "模型级融合指标"),
        (model_fusion_results_dir / "model_fusion_predictions.csv", "模型级融合预测"),
        (multisource_results_dir / "raw_metrics.csv", "数据级训练指标"),
        (multisource_results_dir / "prediction_series.csv", "数据级预测序列"),
        (summary_path, "融合指标汇总 CSV"),
        (comparison_path, "等权配对检验 CSV"),
    )
    for path, label in artifacts:
        if path.is_file():
            lines.append(f"- {_link(path, output_path, label)}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Analyze model-level and data-level quantile similarity fusion."
    )
    parser.add_argument(
        "--single-source-results-dir",
        default="results/quantile_fusion_source_inputs_5seeds",
    )
    parser.add_argument(
        "--model-fusion-results-dir",
        default="results/quantile_model_fusion_formal_5seeds",
    )
    parser.add_argument(
        "--multisource-results-dir",
        default="results/quantile_multisource_formal_5seeds",
    )
    parser.add_argument(
        "--output",
        default="results/quantile_similarity_fusion_report.md",
    )
    args = parser.parse_args(argv)

    def resolve(path):
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = COPY_ROOT / candidate
        return candidate.resolve()

    report_path = write_report(
        resolve(args.single_source_results_dir),
        resolve(args.model_fusion_results_dir),
        resolve(args.multisource_results_dir),
        resolve(args.output),
    )
    print(f"Wrote fusion report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

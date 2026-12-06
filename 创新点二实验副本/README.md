# 分位数映射与多源相似度加权融合实验

本目录包含正式融合实验代码、测试和结果。研究任务为 Panama、Tetouan Region2、Tetouan Region3 → Tetouan Region1。

## 融合方法

1. **模型级融合：** 对三个源域分别进行分位数映射，复用其目标域预测，再按源域权重融合预测；无需重新训练。
2. **数据级融合：** 对映射后的源域训练窗口进行加权有放回采样，开展多源预训练，再用目标域训练窗口微调。

四种源域权重条件为：

- **等权：** 每个源域权重为 `1 / 源域数`。
- **Pearson：** 将 `max(r, 0)` 归一化为权重。
- **RBF MMD：** 将 `1 / (distance + 1e-8)` 归一化为权重。
- **峰值时段重合度：** 将重合度直接归一化为权重。

每个源域内各窗口均分该域的采样概率质量；每个预训练 epoch 的抽样窗口数等于三个源域窗口总数。

## 正式实验设置与结果

- 模型：CNN、CNN-LSTM、GRU、Informer、LSTM、TCN、Transformer。
- 随机种子：`20261016`–`20261020`，每种方法共 5 个种子。
- 数据级训练：每种组合源域预训练 100 轮、目标域微调 100 轮，正式运行共 140 组。
- 累计训练耗时：逐组 `runtime_seconds` 合计约 20.33 小时，平均约 522.8 秒/组；这是逐组耗时之和，不等同于实际墙钟时间。
- 模型级融合使用既有单源分位数预测，产生 140 组模型/方法/种子指标。

查看项目根目录的[正式融合结果报告](../创新点二分位数映射实验结果.md)，或本目录内的 [`results/quantile_similarity_fusion_report.md`](results/quantile_similarity_fusion_report.md)。报告说明实验限制、汇总指标与配对检验；配对样本少且未进行多重比较校正，统计结论需谨慎解释。

## 结果目录

- `results/quantile_fusion_source_inputs_5seeds/`：模型级融合所需的输入，仅保留 quantile 条件的 `raw_metrics.csv` 和 `prediction_series.csv`，以及运行配置、域诊断。
- `results/quantile_model_fusion_formal_5seeds/`：模型级融合权重、预测、指标与配置。
- `results/quantile_multisource_formal_5seeds/`：数据级正式运行的权重、训练损失、预测、指标与报告。
- `results/fusion_metrics_summary.csv`、`results/fusion_paired_tests.csv`：两种融合层级的汇总与等权基线配对比较。

原始数据和模型源码位于 `实验代码/`，不会随结果清理删除。

## 复现命令

在 Windows PowerShell 中从本目录运行。建议重跑实验时使用新的输出目录，避免覆盖正式结果。

### 环境与测试

```powershell
conda activate transfer-power
python -m unittest discover -s experiments/tests -v
```

### 生成模型级融合结果

默认输入为 `results/quantile_fusion_source_inputs_5seeds/`。输出目录必须不存在或为空：

```powershell
python experiments\run_quantile_model_fusion.py `
  --output-dir results\quantile_model_fusion_reproduction
```

### 重新运行数据级融合

完整配置为 7 个模型、5 个种子、四种采样权重，每个训练阶段 100 轮。正式运行耗时较长；中断后可在相同目录和配置上添加 `--resume`：

```powershell
python experiments\run_quantile_multisource.py `
  --results-dir results\quantile_multisource_reproduction `
  --device auto
```

### 重新生成综合报告

```powershell
python experiments\analyze_quantile_similarity_fusion.py `
  --single-source-results-dir results\quantile_fusion_source_inputs_5seeds `
  --model-fusion-results-dir results\quantile_model_fusion_formal_5seeds `
  --multisource-results-dir results\quantile_multisource_formal_5seeds `
  --output results\quantile_similarity_fusion_report.md
```

# 分位数映射与多源相似度加权迁移

本实验副本研究把**创新点一的多源域相似度加权**与**创新点二的分位数映射**结合起来，迁移方向为 Panama、Tetouan Region2、Tetouan Region3 → Tetouan Region1。

## 两种融合层级

1. **模型级融合**：读取现有各源域分位数映射预测，按源域权重合并逐时预测。它不重新训练模型，可复用单源结果。
2. **数据级融合**：分别把各源域映射到目标域分布，按相似度权重有放回抽样合并源域训练样本，进行多源预训练，再用目标域训练集微调。它改变了训练数据，必须重新训练。

等权重作为共同基线；三个相似度权重分别为：

- Pearson：`max(r, 0)` 后归一化，相关性越大权重越高。
- RBF MMD：`1 / (distance + 1e-8)` 后归一化，距离越小权重越高。
- 峰值时段重合度：直接归一化，重合度越大权重越高。

每个源域内部各样本均分其域权重；采样使用有放回抽样，每轮抽取的样本数等于三个源域窗口总数。

## 数据边界

- 相似度诊断只使用源域训练前缀和目标域微调训练窗口。
- 分位数映射及目标域逆变换 scaler 不使用目标测试窗口拟合。
- 30 天目标测试窗口仅用于最终评价和保存预测。
- 指标为 MAE、MAPE（百分比）、RMSE、R²；每个正式条件使用 5 个种子（`20261016`–`20261020`）。

## 命令

以下命令从本目录运行，依赖仓库配置的 Python 环境。

### 复用已有预测，生成模型级融合

```powershell
python experiments\run_quantile_model_fusion.py `
  --input-results-dir results\quantile_mapping_formal_3seeds `
  --output-dir results\quantile_model_fusion_formal_3seeds
```

输出 `model_fusion_weights.csv`、`model_fusion_predictions.csv`、`model_fusion_metrics.csv` 和 `run_config.json`。输入目录需要包含已有的 `prediction_series.csv`、`domain_diagnostics.csv` 和 `run_config.json`。

### 先跑数据级 CPU pilot

```powershell
python experiments\run_quantile_multisource.py `
  --results-dir results\quantile_multisource_pilot `
  --models LSTM --runs 1 `
  --source-epochs 1 --target-epochs 1 `
  --max-batches-per-epoch 1 --device cpu
```

pilot 覆盖四种采样权重条件，每种应保存 720 个目标测试预测；它仅验证流程，不能作为正式性能结论。

### 启动完整数据级实验

正式默认配置为 7 个模型、5 个种子、100 轮多源预训练和 100 轮目标微调：

```powershell
python experiments\run_quantile_multisource.py `
  --results-dir results\quantile_multisource_formal_5seeds `
  --device auto
```

中断后使用相同参数追加 `--resume`。恢复时 runner 会比对配置、检查已完成运行及对应损失/预测记录，并清理不完整运行后续跑。基于本机 RTX 4060 与已有单源正式耗时按窗口数折算，全量训练预计约 18 小时；实际时长受设备状态和采样开销影响。

### 生成综合分析报告

```powershell
python experiments\analyze_quantile_similarity_fusion.py `
  --single-source-results-dir results\quantile_mapping_formal_3seeds `
  --model-fusion-results-dir results\quantile_model_fusion_formal_3seeds `
  --multisource-results-dir results\quantile_multisource_formal_5seeds `
  --output results\quantile_similarity_fusion_report.md
```

如果数据级正式实验尚未运行，可将 `--multisource-results-dir` 改为 `results\quantile_multisource_pilot`；报告会明确标注 pilot。

## 主要结果文件

- `results\quantile_model_fusion_formal_3seeds\`：复用已有正式预测生成的模型级融合权重、预测与指标。
- `results\quantile_multisource_pilot\`：数据级 CPU pilot 的配置、诊断、权重、损失、指标与预测。
- `results\quantile_multisource_formal_5seeds\`：完整数据级运行的对应结果目录。
- 综合报告旁生成 `fusion_metrics_summary.csv` 和 `fusion_paired_tests.csv`。

## 验证

从本目录运行：

```powershell
python -m unittest discover -s experiments\tests -v
```

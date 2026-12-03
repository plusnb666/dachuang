# 创新点二实验副本

本目录只用于验证“跨域量纲与分布校正”，原项目的 `实验代码/` 未被修改。

## 实验入口

[innovation2_experiment.py](./innovation2_experiment.py)

统计检验入口：

[analyze_results.py](./analyze_results.py)

支持的实验条件：

| 条件 | 含义 |
|---|---|
| `B2_minmax_no_ft` | 原始 Min-Max，源域预训练后不微调 |
| `B3_minmax_ft` | 原始 Min-Max，源域预训练后全参数微调 |
| `C1_standard_ft` | z-score，全参数微调 |
| `C1_quantile_ft` | 分位数映射，全参数微调 |
| `C1_recalibration_no_ft` | 源域归一化参数冻结，目标域输出重标定，不微调 |

## 先做快速验证

在 `创新点二实验副本` 目录执行：

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\innovation2_experiment.py `
  --results-dir results\pilot `
  --tasks panama2tetouan_region1 `
  --conditions B2_minmax_no_ft,B3_minmax_ft,C1_standard_ft `
  --runs 1 `
  --src-epochs 2 `
  --tar-epochs 2 `
  --device cuda
```

## 按研究计划运行正式实验

正式实验默认 20 次重复、源域 100 轮、目标域 100 轮：

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\innovation2_experiment.py `
  --results-dir results\formal `
  --runs 20 `
  --src-epochs 100 `
  --tar-epochs 100 `
  --device cuda
```

结果目录会生成：

- `metrics_raw.csv`：每次运行的原始指标；
- `metrics_summary.csv`：均值和标准差；
- `loss_curves_raw.csv`、`loss_summary.csv`：训练损失；
- `data_metadata.csv`：数据切分和样本数量；
- `*_distributions.png`：校正前后的分布图；
- `*_metrics.png`：MAE、RMSE、R² 对比图；
- `*_best_prediction.png`：最佳运行的真实值与预测值曲线；
- `run_config.json`：实际运行配置。

完成实验后，可运行配对统计检验：

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\analyze_results.py `
  --results-dir results\validation_5x10
```

该命令会生成 `statistical_tests.csv` 和 `statistical_tests.md`。

## 数据泄漏控制

- 源域缩放器只使用源域前 90% 原始数据拟合；
- 目标域缩放器只使用目标域微调窗口及其历史窗口拟合；
- 目标域测试数据只用于评估，不参与校正器拟合；
- 目标域测试标签不参与模型训练。

## 分位数映射与 Min-Max 对照

新增入口 `experiments/run_quantile_mapping.py`，在复制目录中执行。该矩阵比较
源域到目标域的分位数映射与 Min-Max 基线，覆盖 Panama、Region2、Region3
迁移到 Region1，以及 CNN、GRU、LSTM、TCN、Transformer、Informer、CNN-LSTM。

先运行单模型 pilot：

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\run_quantile_mapping.py `
  --results-dir results\quantile_mapping_pilot `
  --tasks panama2tetouan_region1 `
  --models LSTM `
  --conditions minmax,quantile `
  --runs 1 `
  --source-epochs 1 `
  --target-epochs 1 `
  --max-batches-per-epoch 2 `
  --device cuda
```

完整设置为 20 个配对随机种子、源域和目标域各训练 100 轮。正式运行前，
先用 pilot 实测评估耗时；如耗时不可接受，应明确协商调整次数或轮数，不要
静默减少实验规模。

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\run_quantile_mapping.py `
  --results-dir results\quantile_mapping_formal `
  --runs 20 `
  --source-epochs 100 `
  --target-epochs 100 `
  --device cuda
```

若中断后继续同一配置，添加 `--resume`。恢复时会核验配置和每次运行的
指标、损失、预测记录；不完整记录会被清理并重跑。结果目录包含原始指标、
训练损失、逐时预测、转换器拟合范围、分布诊断、分布图和 `run_config.json`。

若要在已有结果上追加随机种子，保留原来的 `--seed-base` 和所有训练设置，
只增加 `--runs` 并添加 `--resume`。程序只运行新增种子，不会重复已完成的运行；
减少运行次数或更改其他配置仍会报错。例如，将本项目的 3 个种子扩展到 5 个：

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\run_quantile_mapping.py `
  --results-dir results\quantile_mapping_formal_3seeds `
  --runs 5 `
  --source-epochs 100 `
  --target-epochs 100 `
  --device cuda `
  --resume
```

实验完成后生成汇总表、配对检验、跨种子预测图和根目录 Markdown 报告：

```powershell
& "C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe" `
  .\experiments\analyze_quantile_mapping.py `
  --results-dir results\quantile_mapping_formal `
  --output "..\创新点二分位数映射实验结果.md"
```

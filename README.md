# 分位数映射跨域负荷预测实验

本仓库版本仅保留分位数映射与 Min-Max 基线对照实验、可运行代码及正式结果。

## 研究目标

研究负荷预测任务中的跨域迁移：以 Panama、Tetouan Region2 和 Tetouan Region3 为源域，迁移到数据较少的 Tetouan Region1。实验重点是评估分位数映射对跨域输入分布校正的影响。

## 实验设计

- **迁移任务：** 3 个源域到 Tetouan Region1 的迁移方向。
- **对照条件：** 分位数映射（`quantile`）与独立 Min-Max 基线（`minmax`）。
- **模型：** CNN、GRU、LSTM、TCN、Transformer、Informer、CNN-LSTM。
- **正式运行：** 3 个任务 × 7 个模型 × 2 种条件 × 5 个随机种子，共 210 组运行；每组源域预训练 100 轮，目标域微调 100 轮。
- **评价：** MAE、MAPE、RMSE、R²，并记录分布诊断及逐时预测结果。

分位数映射并非在所有任务和模型上都优于 Min-Max；详细指标和配对检验见[正式结果报告](./创新点二分位数映射实验结果.md)。

## 数据处理与防泄漏

- 使用过去 5 小时的 4 个输入特征预测下一小时负荷。
- 源域变换仅使用源域前 90% 的训练数据拟合。
- 目标域使用 7 天数据微调，之后 30 天用于测试。
- 目标域变换仅使用微调窗口及构造输入窗口所需的历史数据拟合；测试数据不参与缩放或分位数映射拟合，也不参与模型训练。

## 正式结果

正式结果保存在 `创新点二实验副本/results/quantile_mapping_formal_3seeds/`。目录名沿用早期的 `3seeds` 标签；实际配置为 5 个种子（20261016–20261020），共完成 210 组运行。

查看[分位数映射与 Min-Max 对照实验结果](./创新点二分位数映射实验结果.md)，其中包含完整性能表、配对统计检验、分布诊断和结果链接。

## 目录结构

```text
README.md
创新点二分位数映射实验结果.md
创新点二实验副本/
├── 实验代码/
│   ├── dealt_data/                 # 区域负荷数据
│   └── promising_models/           # 实验所需模型实现
├── experiments/
│   ├── run_quantile_mapping.py     # 训练入口
│   ├── analyze_quantile_mapping.py # 汇总与报告生成
│   └── tests/                      # 单元及集成测试
└── results/
    └── quantile_mapping_formal_3seeds/ # 已完成的 5 种子正式结果
```

## 环境与运行

已验证环境：

- Python 3.10.16
- PyTorch 2.6.0+cu126
- NumPy 2.2.2
- pandas 2.2.3
- scikit-learn 1.6.1
- matplotlib 3.10.0
- Pillow 11.1.0

以下命令在仓库根目录的 PowerShell 中运行。正式训练使用 CUDA，完整运行耗时较长。

```powershell
conda activate transfer-power
Push-Location '.\创新点二实验副本'
python .\experiments\run_quantile_mapping.py --help
python -m unittest discover -s experiments/tests -v
python .\experiments\run_quantile_mapping.py --results-dir .\results\quantile_mapping_formal --runs 20 --source-epochs 100 --target-epochs 100 --device cuda
Pop-Location
```

正式结果已提交，可直接查看报告；如需重新运行完整实验，请使用新的结果目录，避免覆盖已提交的结果。

## 测试

在仓库根目录运行：

```powershell
conda activate transfer-power
Push-Location '.\创新点二实验副本'
python -m unittest discover -s experiments/tests -v
Pop-Location
```

## 重新生成报告

对已提交的 5 种子结果重新生成报告：

```powershell
conda activate transfer-power
Push-Location '.\创新点二实验副本'
python .\experiments\analyze_quantile_mapping.py --results-dir .\results\quantile_mapping_formal_3seeds --output ..\创新点二分位数映射实验结果.md
Pop-Location
```

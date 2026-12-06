# 分位数映射与多源相似度加权融合负荷预测

本项目聚焦将分位数映射与多源域相似度加权结合，用于跨域电力负荷预测。根目录的[正式融合结果报告](./创新点二分位数映射实验结果.md)包含实验口径、性能汇总、配对比较和结果文件链接。

## 研究设置

- **迁移方向：** Panama、Tetouan Region2、Tetouan Region3 → Tetouan Region1。
- **融合层级：** 模型级预测融合、数据级加权采样联合训练。
- **相似度条件：** 等权、Pearson 相关、RBF MMD、峰值时段重合度。
- **模型：** CNN、CNN-LSTM、GRU、Informer、LSTM、TCN、Transformer。
- **正式运行：** 每个层级 7 个模型 × 4 种条件 × 5 个种子；数据级融合每组源域预训练和目标域微调各 100 轮。
- **随机种子：** 20261016–20261020。

模型级融合复用各源域的分位数映射预测；数据级融合按源域权重进行有放回采样，再以目标域训练数据微调。相似度诊断和映射拟合不使用目标测试窗口。

## 主要结果

在七个模型的五种子结果先按模型求均值、再对模型等权平均的描述性汇总中，数据级 MMD 加权的 MAE/RMSE 最低，约为 992.295 / 1408.490。该汇总不是所有预测点的合并统计；配对检验样本量较小且未做多重比较校正，不据此宣称统计显著。

## 项目结构

```text
README.md
创新点二分位数映射实验结果.md
创新点二实验副本/
├── 实验代码/                                  # 原始数据与模型源码
├── experiments/                               # 融合 runner、分析代码及测试
└── results/
    ├── quantile_fusion_source_inputs_5seeds/  # 模型级融合所需的 quantile 输入
    ├── quantile_model_fusion_formal_5seeds/   # 正式模型级融合结果
    ├── quantile_multisource_formal_5seeds/   # 正式数据级融合结果
    ├── quantile_similarity_fusion_report.md
    ├── fusion_metrics_summary.csv
    └── fusion_paired_tests.csv
```

原始数据与模型源码保留在 `创新点二实验副本/实验代码/`；实验副本 README 说明复现命令和各结果文件。

## 测试

在 Windows PowerShell 中从项目根目录运行：

```powershell
conda activate transfer-power
Push-Location '.\创新点二实验副本'
python -m unittest discover -s experiments/tests -v
Pop-Location
```

# 分位数映射 + 多源相似度加权融合实验报告

## 实验口径

- 目标任务：Panama、Tetouan Region2、Tetouan Region3 → Tetouan Region1。
- 模型级融合：复用已有分位数映射单源预测，按源域权重合并输出；不重新训练。
- 数据级融合：合并映射后的源域训练窗口，使用加权有放回采样预训练，再用目标域训练集微调。
- Pearson 和峰值重合度越大越相似；RBF MMD 越小越相似。
- 权重公式：Pearson `max(r, 0)` 归一化；MMD `1/(distance+1e-8)` 归一化；峰值重合度直接归一化；等权为 `1/源域数`。
- 源域映射和相似度诊断只使用源域训练前缀及目标域微调训练窗口；30 天目标测试窗口只用于最终评估。
- 指标为 MAE、MAPE（百分比）、RMSE、R²；均值 ± 样本标准差按种子计算。

## 数据级训练状态

- 当前结果类型：正式训练
- 模型：CNN, GRU, LSTM, TCN, Transformer, Informer, CNN-LSTM
- 配置种子数：5
- 每阶段轮数：100 / 100
- 设备：cuda；每轮批次数限制：None

## 单源分位数映射对照

| 源域任务 | 模型 | 种子数 | MAE 均值±SD | RMSE 均值±SD |
|---|---|---:|---:|---:|
| panama2tetouan_region1 | CNN | 5 | 1925.9238 ± 113.7192 | 2665.3343 ± 157.9137 |
| panama2tetouan_region1 | CNN-LSTM | 5 | 1234.3308 ± 98.9202 | 1883.3593 ± 168.3795 |
| panama2tetouan_region1 | GRU | 5 | 1191.7052 ± 86.5583 | 1866.5155 ± 137.6487 |
| panama2tetouan_region1 | Informer | 5 | 867.7877 ± 23.0658 | 1193.9847 ± 31.4727 |
| panama2tetouan_region1 | LSTM | 5 | 1261.3540 ± 90.5500 | 1963.3540 ± 158.0502 |
| panama2tetouan_region1 | TCN | 5 | 1355.4730 ± 38.4790 | 1922.8839 ± 51.9202 |
| panama2tetouan_region1 | Transformer | 5 | 1044.7586 ± 21.6063 | 1598.6930 ± 94.6546 |
| region2_2_region1 | CNN | 5 | 1429.2189 ± 60.1140 | 2007.5413 ± 66.2851 |
| region2_2_region1 | CNN-LSTM | 5 | 925.3774 ± 40.4514 | 1311.0222 ± 73.3479 |
| region2_2_region1 | GRU | 5 | 959.9606 ± 56.6384 | 1343.7145 ± 80.6800 |
| region2_2_region1 | Informer | 5 | 794.2172 ± 14.1903 | 1062.8605 ± 20.0220 |
| region2_2_region1 | LSTM | 5 | 887.9573 ± 17.4779 | 1234.0002 ± 13.2267 |
| region2_2_region1 | TCN | 5 | 1130.0941 ± 28.8390 | 1568.6455 ± 49.2703 |
| region2_2_region1 | Transformer | 5 | 880.0335 ± 50.5250 | 1319.4638 ± 73.5957 |
| region3_2_region1 | CNN | 5 | 1457.2043 ± 138.2219 | 2051.3590 ± 176.2218 |
| region3_2_region1 | CNN-LSTM | 5 | 964.2523 ± 35.3855 | 1347.5426 ± 48.9892 |
| region3_2_region1 | GRU | 5 | 915.0079 ± 38.4892 | 1299.9380 ± 67.7292 |
| region3_2_region1 | Informer | 5 | 873.3609 ± 44.0847 | 1194.3320 ± 103.9075 |
| region3_2_region1 | LSTM | 5 | 1021.6132 ± 45.3538 | 1446.9140 ± 45.1317 |
| region3_2_region1 | TCN | 5 | 1173.4928 ± 38.7013 | 1615.4446 ± 33.5252 |
| region3_2_region1 | Transformer | 5 | 881.7881 ± 68.6013 | 1296.3437 ± 109.0196 |

## 分位数映射后的训练集相似度

| 源域任务 | Pearson | RBF MMD | 峰值时段重合度 |
|---|---:|---:|---:|
| panama2tetouan_region1 | 0.5841 | 0.1601 | 0.0776 |
| region2_2_region1 | 0.9485 | 0.0556 | 0.3823 |
| region3_2_region1 | 0.8750 | 0.0526 | 0.2232 |

## 融合权重

| 融合层级 | 方法 | 源域 | 相似度得分 | 采样/预测权重 |
|---|---|---|---:|---:|
| 模型级（预测融合） | 等权 | panama2tetouan_region1 | — | 0.3333 |
| 模型级（预测融合） | 等权 | region2_2_region1 | — | 0.3333 |
| 模型级（预测融合） | 等权 | region3_2_region1 | — | 0.3333 |
| 模型级（预测融合） | Pearson 加权 | panama2tetouan_region1 | 0.5841 | 0.2426 |
| 模型级（预测融合） | Pearson 加权 | region2_2_region1 | 0.9485 | 0.3940 |
| 模型级（预测融合） | Pearson 加权 | region3_2_region1 | 0.8750 | 0.3634 |
| 模型级（预测融合） | MMD 加权 | panama2tetouan_region1 | 0.1601 | 0.1443 |
| 模型级（预测融合） | MMD 加权 | region2_2_region1 | 0.0556 | 0.4160 |
| 模型级（预测融合） | MMD 加权 | region3_2_region1 | 0.0526 | 0.4396 |
| 模型级（预测融合） | 峰值重合度加权 | panama2tetouan_region1 | 0.0776 | 0.1136 |
| 模型级（预测融合） | 峰值重合度加权 | region2_2_region1 | 0.3823 | 0.5596 |
| 模型级（预测融合） | 峰值重合度加权 | region3_2_region1 | 0.2232 | 0.3268 |
| 数据级（采样概率质量） | 等权 | panama2tetouan_region1 | — | 0.3333 |
| 数据级（采样概率质量） | 等权 | region2_2_region1 | — | 0.3333 |
| 数据级（采样概率质量） | 等权 | region3_2_region1 | — | 0.3333 |
| 数据级（采样概率质量） | Pearson 加权 | panama2tetouan_region1 | 0.5841 | 0.2426 |
| 数据级（采样概率质量） | Pearson 加权 | region2_2_region1 | 0.9485 | 0.3940 |
| 数据级（采样概率质量） | Pearson 加权 | region3_2_region1 | 0.8750 | 0.3634 |
| 数据级（采样概率质量） | MMD 加权 | panama2tetouan_region1 | 0.1601 | 0.1443 |
| 数据级（采样概率质量） | MMD 加权 | region2_2_region1 | 0.0556 | 0.4160 |
| 数据级（采样概率质量） | MMD 加权 | region3_2_region1 | 0.0526 | 0.4396 |
| 数据级（采样概率质量） | 峰值重合度加权 | panama2tetouan_region1 | 0.0776 | 0.1136 |
| 数据级（采样概率质量） | 峰值重合度加权 | region2_2_region1 | 0.3823 | 0.5596 |
| 数据级（采样概率质量） | 峰值重合度加权 | region3_2_region1 | 0.2232 | 0.3268 |

## 融合性能汇总

每项依次给出 MAE 均值±SD 和 RMSE 均值±SD；数据级结果来自正式多种子训练（5 个种子）。

| 融合层级 | 模型 | 方法 | 种子数 | MAE 均值±SD | RMSE 均值±SD |
|---|---|---|---:|---:|---:|
| data-level | CNN | 等权 | 5 | 1261.8791 ± 22.2677; 1795.9952 ± 42.2727 |
| data-level | CNN | MMD 加权 | 5 | 1266.8401 ± 48.1513; 1845.1498 ± 68.7159 |
| data-level | CNN | 峰值重合度加权 | 5 | 1353.4483 ± 83.4189; 1963.7210 ± 114.2772 |
| data-level | CNN | Pearson 加权 | 5 | 1255.6803 ± 33.8447; 1816.1027 ± 57.4724 |
| data-level | CNN-LSTM | 等权 | 5 | 1020.7710 ± 43.4519; 1438.5599 ± 74.1876 |
| data-level | CNN-LSTM | MMD 加权 | 5 | 1005.0093 ± 48.4809; 1406.6557 ± 78.4826 |
| data-level | CNN-LSTM | 峰值重合度加权 | 5 | 978.2667 ± 26.6626; 1375.0148 ± 36.3324 |
| data-level | CNN-LSTM | Pearson 加权 | 5 | 1036.0999 ± 20.6702; 1447.2702 ± 34.4349 |
| data-level | GRU | 等权 | 5 | 1057.1838 ± 65.3850; 1462.2712 ± 60.4866 |
| data-level | GRU | MMD 加权 | 5 | 970.8154 ± 44.7132; 1383.3548 ± 73.8695 |
| data-level | GRU | 峰值重合度加权 | 5 | 1008.6835 ± 46.6177; 1431.0172 ± 45.9210 |
| data-level | GRU | Pearson 加权 | 5 | 1009.5728 ± 6.9562; 1421.6032 ± 30.4607 |
| data-level | Informer | 等权 | 5 | 751.1752 ± 30.4284; 1040.2609 ± 56.5106 |
| data-level | Informer | MMD 加权 | 5 | 774.1863 ± 47.5831; 1065.8366 ± 80.2165 |
| data-level | Informer | 峰值重合度加权 | 5 | 740.3716 ± 30.1950; 1014.3189 ± 47.9451 |
| data-level | Informer | Pearson 加权 | 5 | 759.5708 ± 19.4911; 1034.8486 ± 28.3477 |
| data-level | LSTM | 等权 | 5 | 1000.4841 ± 69.0627; 1398.8173 ± 96.5756 |
| data-level | LSTM | MMD 加权 | 5 | 970.4498 ± 59.5142; 1349.5795 ± 77.7217 |
| data-level | LSTM | 峰值重合度加权 | 5 | 971.5119 ± 30.1105; 1373.9295 ± 50.4211 |
| data-level | LSTM | Pearson 加权 | 5 | 957.9456 ± 35.8954; 1371.7194 ± 42.8797 |
| data-level | TCN | 等权 | 5 | 1127.5828 ± 25.1583; 1571.6690 ± 21.6261 |
| data-level | TCN | MMD 加权 | 5 | 1132.4627 ± 82.0387; 1574.6034 ± 95.5826 |
| data-level | TCN | 峰值重合度加权 | 5 | 1158.6948 ± 46.6261; 1643.2069 ± 80.0070 |
| data-level | TCN | Pearson 加权 | 5 | 1133.1618 ± 27.8330; 1574.3404 ± 39.3756 |
| data-level | Transformer | 等权 | 5 | 876.0845 ± 37.6748; 1356.9224 ± 60.8163 |
| data-level | Transformer | MMD 加权 | 5 | 826.3015 ± 47.0209; 1234.2484 ± 92.8985 |
| data-level | Transformer | 峰值重合度加权 | 5 | 807.6450 ± 14.8583; 1219.6636 ± 40.7972 |
| data-level | Transformer | Pearson 加权 | 5 | 851.3988 ± 18.1941; 1279.6240 ± 73.3730 |
| model-level | CNN | 等权 | 5 | 1424.2951 ± 38.8052; 2012.8825 ± 62.1388 |
| model-level | CNN | MMD 加权 | 5 | 1353.8631 ± 60.4514; 1921.8436 ± 94.1485 |
| model-level | CNN | 峰值重合度加权 | 5 | 1351.4966 ± 55.5736; 1915.9405 ± 85.8113 |
| model-level | CNN | Pearson 加权 | 5 | 1384.5882 ± 45.9528; 1962.3196 ± 74.3675 |
| model-level | CNN-LSTM | 等权 | 5 | 917.1866 ± 29.0255; 1314.7419 ± 50.2951 |
| model-level | CNN-LSTM | MMD 加权 | 5 | 879.9231 ± 17.9535; 1237.5049 ± 27.0261 |
| model-level | CNN-LSTM | 峰值重合度加权 | 5 | 875.8166 ± 21.7609; 1232.1166 ± 37.0886 |
| model-level | CNN-LSTM | Pearson 加权 | 5 | 894.4982 ± 23.4436; 1270.9065 ± 39.6413 |
| model-level | GRU | 等权 | 5 | 915.2982 ± 27.3628; 1316.4271 ± 42.9798 |
| model-level | GRU | MMD 加权 | 5 | 884.5665 ± 21.8336; 1243.9181 ± 36.7509 |
| model-level | GRU | 峰值重合度加权 | 5 | 890.2197 ± 28.0423; 1249.4880 ± 43.6922 |
| model-level | GRU | Pearson 加权 | 5 | 898.6102 ± 23.3064; 1276.7263 ± 37.9350 |
| model-level | Informer | 等权 | 5 | 794.5329 ± 22.2954; 1056.6153 ± 40.0218 |
| model-level | Informer | MMD 加权 | 5 | 794.1247 ± 24.0259; 1053.4805 ± 43.6464 |
| model-level | Informer | 峰值重合度加权 | 5 | 785.6462 ± 17.7977; 1040.8219 ± 31.4493 |
| model-level | Informer | Pearson 加权 | 5 | 791.4660 ± 21.7246; 1050.4102 ± 39.5545 |
| model-level | LSTM | 等权 | 5 | 929.2572 ± 28.5732; 1355.3636 ± 51.5103 |
| model-level | LSTM | MMD 加权 | 5 | 891.8520 ± 25.7008; 1266.7365 ± 33.9053 |
| model-level | LSTM | 峰值重合度加权 | 5 | 873.5176 ± 23.9381; 1231.5278 ± 32.7812 |
| model-level | LSTM | Pearson 加权 | 5 | 904.4436 ± 25.6806; 1301.4112 ± 41.8798 |
| model-level | TCN | 等权 | 5 | 1119.2212 ± 14.2098; 1563.3861 ± 12.3407 |
| model-level | TCN | MMD 加权 | 5 | 1095.1337 ± 17.1864; 1525.7265 ± 17.2305 |
| model-level | TCN | 峰值重合度加权 | 5 | 1092.7159 ± 12.5857; 1521.7987 ± 19.8297 |
| model-level | TCN | Pearson 加权 | 5 | 1104.4920 ± 13.5177; 1540.6098 ± 13.6367 |
| model-level | Transformer | 等权 | 5 | 820.5160 ± 37.7886; 1187.0532 ± 31.8792 |
| model-level | Transformer | MMD 加权 | 5 | 800.0766 ± 48.1888; 1159.1764 ± 50.3940 |
| model-level | Transformer | 峰值重合度加权 | 5 | 802.6834 ± 48.1588; 1171.5123 ± 48.6866 |
| model-level | Transformer | Pearson 加权 | 5 | 807.3504 ± 43.4194; 1168.5417 ± 39.2349 |

## 等权基线配对比较

按模型和随机种子配对；候选方法与等权融合比较。配对数少于 2 时不计算 p 值。

| 融合层级 | 模型 | 候选方法 | 指标 | 配对数 | 等权均值 | 候选均值 | paired t p | Wilcoxon p |
|---|---|---|---|---:|---:|---:|---:|---:|
| model-level | CNN | MMD 加权 | MAE | 5 | 1424.2951 | 1353.8631 | 0.0051 | 0.0625 |
| model-level | CNN | MMD 加权 | MAPE | 5 | 4.9034 | 4.6655 | 0.0037 | 0.0625 |
| model-level | CNN | MMD 加权 | RMSE | 5 | 2012.8825 | 1921.8436 | 0.0091 | 0.0625 |
| model-level | CNN | MMD 加权 | R2 | 5 | 0.8921 | 0.9015 | 0.0075 | 0.0625 |
| model-level | CNN | 峰值重合度加权 | MAE | 5 | 1424.2951 | 1351.4966 | 0.0057 | 0.0625 |
| model-level | CNN | 峰值重合度加权 | MAPE | 5 | 4.9034 | 4.6381 | 0.0034 | 0.0625 |
| model-level | CNN | 峰值重合度加权 | RMSE | 5 | 2012.8825 | 1915.9405 | 0.0034 | 0.0625 |
| model-level | CNN | 峰值重合度加权 | R2 | 5 | 0.8921 | 0.9022 | 0.0026 | 0.0625 |
| model-level | CNN | Pearson 加权 | MAE | 5 | 1424.2951 | 1384.5882 | 0.0023 | 0.0625 |
| model-level | CNN | Pearson 加权 | MAPE | 5 | 4.9034 | 4.7648 | 0.0014 | 0.0625 |
| model-level | CNN | Pearson 加权 | RMSE | 5 | 2012.8825 | 1962.3196 | 0.0041 | 0.0625 |
| model-level | CNN | Pearson 加权 | R2 | 5 | 0.8921 | 0.8974 | 0.0034 | 0.0625 |
| model-level | CNN-LSTM | MMD 加权 | MAE | 5 | 917.1866 | 879.9231 | 0.0128 | 0.0625 |
| model-level | CNN-LSTM | MMD 加权 | MAPE | 5 | 3.2171 | 3.1194 | 0.0186 | 0.0625 |
| model-level | CNN-LSTM | MMD 加权 | RMSE | 5 | 1314.7419 | 1237.5049 | 0.0057 | 0.0625 |
| model-level | CNN-LSTM | MMD 加权 | R2 | 5 | 0.9540 | 0.9592 | 0.0066 | 0.0625 |
| model-level | CNN-LSTM | 峰值重合度加权 | MAE | 5 | 917.1866 | 875.8166 | 0.0061 | 0.0625 |
| model-level | CNN-LSTM | 峰值重合度加权 | MAPE | 5 | 3.2171 | 3.0950 | 0.0066 | 0.0625 |
| model-level | CNN-LSTM | 峰值重合度加权 | RMSE | 5 | 1314.7419 | 1232.1166 | 0.0009 | 0.0625 |
| model-level | CNN-LSTM | 峰值重合度加权 | R2 | 5 | 0.9540 | 0.9596 | 0.0013 | 0.0625 |
| model-level | CNN-LSTM | Pearson 加权 | MAE | 5 | 917.1866 | 894.4982 | 0.0027 | 0.0625 |
| model-level | CNN-LSTM | Pearson 加权 | MAPE | 5 | 3.2171 | 3.1515 | 0.0027 | 0.0625 |
| model-level | CNN-LSTM | Pearson 加权 | RMSE | 5 | 1314.7419 | 1270.9065 | 0.0019 | 0.0625 |
| model-level | CNN-LSTM | Pearson 加权 | R2 | 5 | 0.9540 | 0.9570 | 0.0025 | 0.0625 |
| model-level | GRU | MMD 加权 | MAE | 5 | 915.2982 | 884.5665 | 0.0159 | 0.0625 |
| model-level | GRU | MMD 加权 | MAPE | 5 | 3.1962 | 3.1278 | 0.0524 | 0.1250 |
| model-level | GRU | MMD 加权 | RMSE | 5 | 1316.4271 | 1243.9181 | 0.0044 | 0.0625 |
| model-level | GRU | MMD 加权 | R2 | 5 | 0.9538 | 0.9588 | 0.0045 | 0.0625 |
| model-level | GRU | 峰值重合度加权 | MAE | 5 | 915.2982 | 890.2197 | 0.1317 | 0.1250 |
| model-level | GRU | 峰值重合度加权 | MAPE | 5 | 3.1962 | 3.1474 | 0.3306 | 0.4375 |
| model-level | GRU | 峰值重合度加权 | RMSE | 5 | 1316.4271 | 1249.4880 | 0.0242 | 0.0625 |
| model-level | GRU | 峰值重合度加权 | R2 | 5 | 0.9538 | 0.9584 | 0.0231 | 0.0625 |
| model-level | GRU | Pearson 加权 | MAE | 5 | 915.2982 | 898.6102 | 0.0206 | 0.0625 |
| model-level | GRU | Pearson 加权 | MAPE | 5 | 3.1962 | 3.1564 | 0.0569 | 0.1250 |
| model-level | GRU | Pearson 加权 | RMSE | 5 | 1316.4271 | 1276.7263 | 0.0048 | 0.0625 |
| model-level | GRU | Pearson 加权 | R2 | 5 | 0.9538 | 0.9566 | 0.0051 | 0.0625 |
| model-level | Informer | MMD 加权 | MAE | 5 | 794.5329 | 794.1247 | 0.8314 | 0.8125 |
| model-level | Informer | MMD 加权 | MAPE | 5 | 2.8970 | 2.8936 | 0.6355 | 0.6250 |
| model-level | Informer | MMD 加权 | RMSE | 5 | 1056.6153 | 1053.4805 | 0.4711 | 0.6250 |
| model-level | Informer | MMD 加权 | R2 | 5 | 0.9703 | 0.9704 | 0.4774 | 0.6250 |
| model-level | Informer | 峰值重合度加权 | MAE | 5 | 794.5329 | 785.6462 | 0.0719 | 0.1250 |
| model-level | Informer | 峰值重合度加权 | MAPE | 5 | 2.8970 | 2.8750 | 0.2033 | 0.3125 |
| model-level | Informer | 峰值重合度加权 | RMSE | 5 | 1056.6153 | 1040.8219 | 0.0808 | 0.0625 |
| model-level | Informer | 峰值重合度加权 | R2 | 5 | 0.9703 | 0.9712 | 0.0892 | 0.0625 |
| model-level | Informer | Pearson 加权 | MAE | 5 | 794.5329 | 791.4660 | 0.0397 | 0.0625 |
| model-level | Informer | Pearson 加权 | MAPE | 5 | 2.8970 | 2.8874 | 0.0935 | 0.1250 |
| model-level | Informer | Pearson 加权 | RMSE | 5 | 1056.6153 | 1050.4102 | 0.0298 | 0.0625 |
| model-level | Informer | Pearson 加权 | R2 | 5 | 0.9703 | 0.9706 | 0.0309 | 0.0625 |
| model-level | LSTM | MMD 加权 | MAE | 5 | 929.2572 | 891.8520 | 0.0041 | 0.0625 |
| model-level | LSTM | MMD 加权 | MAPE | 5 | 3.2332 | 3.1399 | 0.0069 | 0.0625 |
| model-level | LSTM | MMD 加权 | RMSE | 5 | 1355.3636 | 1266.7365 | 0.0024 | 0.0625 |
| model-level | LSTM | MMD 加权 | R2 | 5 | 0.9511 | 0.9573 | 0.0027 | 0.0625 |
| model-level | LSTM | 峰值重合度加权 | MAE | 5 | 929.2572 | 873.5176 | 0.0003 | 0.0625 |
| model-level | LSTM | 峰值重合度加权 | MAPE | 5 | 3.2332 | 3.0811 | 0.0004 | 0.0625 |
| model-level | LSTM | 峰值重合度加权 | RMSE | 5 | 1355.3636 | 1231.5278 | 0.0006 | 0.0625 |
| model-level | LSTM | 峰值重合度加权 | R2 | 5 | 0.9511 | 0.9596 | 0.0008 | 0.0625 |
| model-level | LSTM | Pearson 加权 | MAE | 5 | 929.2572 | 904.4436 | 0.0013 | 0.0625 |
| model-level | LSTM | Pearson 加权 | MAPE | 5 | 3.2332 | 3.1642 | 0.0016 | 0.0625 |
| model-level | LSTM | Pearson 加权 | RMSE | 5 | 1355.3636 | 1301.4112 | 0.0009 | 0.0625 |
| model-level | LSTM | Pearson 加权 | R2 | 5 | 0.9511 | 0.9549 | 0.0012 | 0.0625 |
| model-level | TCN | MMD 加权 | MAE | 5 | 1119.2212 | 1095.1337 | 0.0010 | 0.0625 |
| model-level | TCN | MMD 加权 | MAPE | 5 | 3.9575 | 3.9181 | 0.0973 | 0.1250 |
| model-level | TCN | MMD 加权 | RMSE | 5 | 1563.3861 | 1525.7265 | 0.0001 | 0.0625 |
| model-level | TCN | MMD 加权 | R2 | 5 | 0.9350 | 0.9381 | 0.0001 | 0.0625 |
| model-level | TCN | 峰值重合度加权 | MAE | 5 | 1119.2212 | 1092.7159 | 0.0055 | 0.0625 |
| model-level | TCN | 峰值重合度加权 | MAPE | 5 | 3.9575 | 3.9070 | 0.0419 | 0.0625 |
| model-level | TCN | 峰值重合度加权 | RMSE | 5 | 1563.3861 | 1521.7987 | 0.0030 | 0.0625 |
| model-level | TCN | 峰值重合度加权 | R2 | 5 | 0.9350 | 0.9384 | 0.0028 | 0.0625 |
| model-level | TCN | Pearson 加权 | MAE | 5 | 1119.2212 | 1104.4920 | 0.0011 | 0.0625 |
| model-level | TCN | Pearson 加权 | MAPE | 5 | 3.9575 | 3.9265 | 0.0155 | 0.0625 |
| model-level | TCN | Pearson 加权 | RMSE | 5 | 1563.3861 | 1540.6098 | 0.0001 | 0.0625 |
| model-level | TCN | Pearson 加权 | R2 | 5 | 0.9350 | 0.9368 | 0.0001 | 0.0625 |
| model-level | Transformer | MMD 加权 | MAE | 5 | 820.5160 | 800.0766 | 0.0150 | 0.0625 |
| model-level | Transformer | MMD 加权 | MAPE | 5 | 2.9036 | 2.8471 | 0.0444 | 0.1250 |
| model-level | Transformer | MMD 加权 | RMSE | 5 | 1187.0532 | 1159.1764 | 0.0611 | 0.0625 |
| model-level | Transformer | MMD 加权 | R2 | 5 | 0.9625 | 0.9642 | 0.0564 | 0.0625 |
| model-level | Transformer | 峰值重合度加权 | MAE | 5 | 820.5160 | 802.6834 | 0.0361 | 0.1250 |
| model-level | Transformer | 峰值重合度加权 | MAPE | 5 | 2.9036 | 2.8559 | 0.0635 | 0.1250 |
| model-level | Transformer | 峰值重合度加权 | RMSE | 5 | 1187.0532 | 1171.5123 | 0.2028 | 0.1875 |
| model-level | Transformer | 峰值重合度加权 | R2 | 5 | 0.9625 | 0.9634 | 0.2020 | 0.1875 |
| model-level | Transformer | Pearson 加权 | MAE | 5 | 820.5160 | 807.3504 | 0.0083 | 0.0625 |
| model-level | Transformer | Pearson 加权 | MAPE | 5 | 2.9036 | 2.8652 | 0.0160 | 0.0625 |
| model-level | Transformer | Pearson 加权 | RMSE | 5 | 1187.0532 | 1168.5417 | 0.0198 | 0.0625 |
| model-level | Transformer | Pearson 加权 | R2 | 5 | 0.9625 | 0.9636 | 0.0173 | 0.0625 |
| data-level | CNN | MMD 加权 | MAE | 5 | 1261.8791 | 1266.8401 | 0.8398 | 1.0000 |
| data-level | CNN | MMD 加权 | MAPE | 5 | 4.4647 | 4.4837 | 0.7488 | 0.6250 |
| data-level | CNN | MMD 加权 | RMSE | 5 | 1795.9952 | 1845.1498 | 0.2756 | 0.3125 |
| data-level | CNN | MMD 加权 | R2 | 5 | 0.9141 | 0.9093 | 0.2716 | 0.3125 |
| data-level | CNN | 峰值重合度加权 | MAE | 5 | 1261.8791 | 1353.4483 | 0.1113 | 0.1250 |
| data-level | CNN | 峰值重合度加权 | MAPE | 5 | 4.4647 | 4.7264 | 0.1699 | 0.3125 |
| data-level | CNN | 峰值重合度加权 | RMSE | 5 | 1795.9952 | 1963.7210 | 0.0534 | 0.0625 |
| data-level | CNN | 峰值重合度加权 | R2 | 5 | 0.9141 | 0.8971 | 0.0556 | 0.0625 |
| data-level | CNN | Pearson 加权 | MAE | 5 | 1261.8791 | 1255.6803 | 0.7381 | 1.0000 |
| data-level | CNN | Pearson 加权 | MAPE | 5 | 4.4647 | 4.3865 | 0.3150 | 0.8125 |
| data-level | CNN | Pearson 加权 | RMSE | 5 | 1795.9952 | 1816.1027 | 0.4645 | 0.4375 |
| data-level | CNN | Pearson 加权 | R2 | 5 | 0.9141 | 0.9122 | 0.4504 | 0.4375 |
| data-level | CNN-LSTM | MMD 加权 | MAE | 5 | 1020.7710 | 1005.0093 | 0.5729 | 0.8125 |
| data-level | CNN-LSTM | MMD 加权 | MAPE | 5 | 3.6299 | 3.5310 | 0.3273 | 0.6250 |
| data-level | CNN-LSTM | MMD 加权 | RMSE | 5 | 1438.5599 | 1406.6557 | 0.4644 | 0.8125 |
| data-level | CNN-LSTM | MMD 加权 | R2 | 5 | 0.9448 | 0.9472 | 0.4751 | 0.8125 |
| data-level | CNN-LSTM | 峰值重合度加权 | MAE | 5 | 1020.7710 | 978.2667 | 0.1022 | 0.1250 |
| data-level | CNN-LSTM | 峰值重合度加权 | MAPE | 5 | 3.6299 | 3.4402 | 0.0878 | 0.1250 |
| data-level | CNN-LSTM | 峰值重合度加权 | RMSE | 5 | 1438.5599 | 1375.0148 | 0.1577 | 0.0625 |
| data-level | CNN-LSTM | 峰值重合度加权 | R2 | 5 | 0.9448 | 0.9497 | 0.1603 | 0.0625 |
| data-level | CNN-LSTM | Pearson 加权 | MAE | 5 | 1020.7710 | 1036.0999 | 0.4990 | 0.6250 |
| data-level | CNN-LSTM | Pearson 加权 | MAPE | 5 | 3.6299 | 3.6490 | 0.8360 | 1.0000 |
| data-level | CNN-LSTM | Pearson 加权 | RMSE | 5 | 1438.5599 | 1447.2702 | 0.7584 | 0.6250 |
| data-level | CNN-LSTM | Pearson 加权 | R2 | 5 | 0.9448 | 0.9442 | 0.7931 | 0.6250 |
| data-level | GRU | MMD 加权 | MAE | 5 | 1057.1838 | 970.8154 | 0.1314 | 0.1875 |
| data-level | GRU | MMD 加权 | MAPE | 5 | 3.7440 | 3.4035 | 0.0771 | 0.1250 |
| data-level | GRU | MMD 加权 | RMSE | 5 | 1462.2712 | 1383.3548 | 0.2123 | 0.1875 |
| data-level | GRU | MMD 加权 | R2 | 5 | 0.9430 | 0.9490 | 0.2205 | 0.1875 |
| data-level | GRU | 峰值重合度加权 | MAE | 5 | 1057.1838 | 1008.6835 | 0.1539 | 0.1250 |
| data-level | GRU | 峰值重合度加权 | MAPE | 5 | 3.7440 | 3.5166 | 0.1243 | 0.1250 |
| data-level | GRU | 峰值重合度加权 | RMSE | 5 | 1462.2712 | 1431.0172 | 0.3980 | 0.4375 |
| data-level | GRU | 峰值重合度加权 | R2 | 5 | 0.9430 | 0.9455 | 0.4037 | 0.4375 |
| data-level | GRU | Pearson 加权 | MAE | 5 | 1057.1838 | 1009.5728 | 0.1904 | 0.1875 |
| data-level | GRU | Pearson 加权 | MAPE | 5 | 3.7440 | 3.5523 | 0.1151 | 0.1250 |
| data-level | GRU | Pearson 加权 | RMSE | 5 | 1462.2712 | 1421.6032 | 0.3476 | 0.4375 |
| data-level | GRU | Pearson 加权 | R2 | 5 | 0.9430 | 0.9462 | 0.3473 | 0.4375 |
| data-level | Informer | MMD 加权 | MAE | 5 | 751.1752 | 774.1863 | 0.3604 | 0.4375 |
| data-level | Informer | MMD 加权 | MAPE | 5 | 2.7470 | 2.8651 | 0.2344 | 0.1875 |
| data-level | Informer | MMD 加权 | RMSE | 5 | 1040.2609 | 1065.8366 | 0.5697 | 0.4375 |
| data-level | Informer | MMD 加权 | R2 | 5 | 0.9711 | 0.9696 | 0.5514 | 0.4375 |
| data-level | Informer | 峰值重合度加权 | MAE | 5 | 751.1752 | 740.3716 | 0.6267 | 0.6250 |
| data-level | Informer | 峰值重合度加权 | MAPE | 5 | 2.7470 | 2.6953 | 0.5548 | 0.6250 |
| data-level | Informer | 峰值重合度加权 | RMSE | 5 | 1040.2609 | 1014.3189 | 0.5222 | 0.6250 |
| data-level | Informer | 峰值重合度加权 | R2 | 5 | 0.9711 | 0.9726 | 0.5091 | 0.6250 |
| data-level | Informer | Pearson 加权 | MAE | 5 | 751.1752 | 759.5708 | 0.6020 | 0.6250 |
| data-level | Informer | Pearson 加权 | MAPE | 5 | 2.7470 | 2.7938 | 0.4204 | 0.4375 |
| data-level | Informer | Pearson 加权 | RMSE | 5 | 1040.2609 | 1034.8486 | 0.8390 | 1.0000 |
| data-level | Informer | Pearson 加权 | R2 | 5 | 0.9711 | 0.9715 | 0.8104 | 1.0000 |
| data-level | LSTM | MMD 加权 | MAE | 5 | 1000.4841 | 970.4498 | 0.3305 | 0.4375 |
| data-level | LSTM | MMD 加权 | MAPE | 5 | 3.5415 | 3.4203 | 0.2471 | 0.3125 |
| data-level | LSTM | MMD 加权 | RMSE | 5 | 1398.8173 | 1349.5795 | 0.3189 | 0.4375 |
| data-level | LSTM | MMD 加权 | R2 | 5 | 0.9477 | 0.9514 | 0.3169 | 0.4375 |
| data-level | LSTM | 峰值重合度加权 | MAE | 5 | 1000.4841 | 971.5119 | 0.4904 | 0.4375 |
| data-level | LSTM | 峰值重合度加权 | MAPE | 5 | 3.5415 | 3.4189 | 0.4359 | 0.4375 |
| data-level | LSTM | 峰值重合度加权 | RMSE | 5 | 1398.8173 | 1373.9295 | 0.6575 | 0.8125 |
| data-level | LSTM | 峰值重合度加权 | R2 | 5 | 0.9477 | 0.9497 | 0.6333 | 0.8125 |
| data-level | LSTM | Pearson 加权 | MAE | 5 | 1000.4841 | 957.9456 | 0.1734 | 0.1875 |
| data-level | LSTM | Pearson 加权 | MAPE | 5 | 3.5415 | 3.3304 | 0.1180 | 0.1250 |
| data-level | LSTM | Pearson 加权 | RMSE | 5 | 1398.8173 | 1371.7194 | 0.5097 | 0.6250 |
| data-level | LSTM | Pearson 加权 | R2 | 5 | 0.9477 | 0.9499 | 0.4777 | 0.6250 |
| data-level | TCN | MMD 加权 | MAE | 5 | 1127.5828 | 1132.4627 | 0.9207 | 1.0000 |
| data-level | TCN | MMD 加权 | MAPE | 5 | 4.0859 | 4.1272 | 0.8322 | 0.8125 |
| data-level | TCN | MMD 加权 | RMSE | 5 | 1571.6690 | 1574.6034 | 0.9534 | 1.0000 |
| data-level | TCN | MMD 加权 | R2 | 5 | 0.9343 | 0.9338 | 0.9192 | 1.0000 |
| data-level | TCN | 峰值重合度加权 | MAE | 5 | 1127.5828 | 1158.6948 | 0.3543 | 0.4375 |
| data-level | TCN | 峰值重合度加权 | MAPE | 5 | 4.0859 | 4.2002 | 0.3449 | 0.6250 |
| data-level | TCN | 峰值重合度加权 | RMSE | 5 | 1571.6690 | 1643.2069 | 0.1600 | 0.1875 |
| data-level | TCN | 峰值重合度加权 | R2 | 5 | 0.9343 | 0.9280 | 0.1621 | 0.1875 |
| data-level | TCN | Pearson 加权 | MAE | 5 | 1127.5828 | 1133.1618 | 0.7590 | 0.8125 |
| data-level | TCN | Pearson 加权 | MAPE | 5 | 4.0859 | 4.0545 | 0.6573 | 0.6250 |
| data-level | TCN | Pearson 加权 | RMSE | 5 | 1571.6690 | 1574.3404 | 0.9037 | 0.6250 |
| data-level | TCN | Pearson 加权 | R2 | 5 | 0.9343 | 0.9340 | 0.8952 | 0.6250 |
| data-level | Transformer | MMD 加权 | MAE | 5 | 876.0845 | 826.3015 | 0.1196 | 0.1875 |
| data-level | Transformer | MMD 加权 | MAPE | 5 | 3.1503 | 2.9258 | 0.0710 | 0.1250 |
| data-level | Transformer | MMD 加权 | RMSE | 5 | 1356.9224 | 1234.2484 | 0.0142 | 0.0625 |
| data-level | Transformer | MMD 加权 | R2 | 5 | 0.9509 | 0.9593 | 0.0131 | 0.0625 |
| data-level | Transformer | 峰值重合度加权 | MAE | 5 | 876.0845 | 807.6450 | 0.0195 | 0.0625 |
| data-level | Transformer | 峰值重合度加权 | MAPE | 5 | 3.1503 | 2.8698 | 0.0179 | 0.0625 |
| data-level | Transformer | 峰值重合度加权 | RMSE | 5 | 1356.9224 | 1219.6636 | 0.0068 | 0.0625 |
| data-level | Transformer | 峰值重合度加权 | R2 | 5 | 0.9509 | 0.9604 | 0.0076 | 0.0625 |
| data-level | Transformer | Pearson 加权 | MAE | 5 | 876.0845 | 851.3988 | 0.2074 | 0.3125 |
| data-level | Transformer | Pearson 加权 | MAPE | 5 | 3.1503 | 3.0443 | 0.1840 | 0.1875 |
| data-level | Transformer | Pearson 加权 | RMSE | 5 | 1356.9224 | 1279.6240 | 0.0752 | 0.1250 |
| data-level | Transformer | Pearson 加权 | R2 | 5 | 0.9509 | 0.9563 | 0.0809 | 0.1250 |

## 解读边界

- 模型级结果复用既有单源模型和预测，因此反映的是输出融合，不是联合训练增益。
- 数据级融合改变源域训练样本分布。
- 当前数据级结果为正式训练，包含 5 个随机种子；统计结论仍需谨慎解释。
- 小样本配对检验仅作描述性参考；本报告未进行多重比较校正。

## 结果文件

- [单源指标](quantile_fusion_source_inputs_5seeds/raw_metrics.csv)
- [模型级融合指标](quantile_model_fusion_formal_5seeds/model_fusion_metrics.csv)
- [模型级融合预测](quantile_model_fusion_formal_5seeds/model_fusion_predictions.csv)
- [数据级训练指标](quantile_multisource_formal_5seeds/raw_metrics.csv)
- [数据级预测序列](quantile_multisource_formal_5seeds/prediction_series.csv)
- [融合指标汇总 CSV](fusion_metrics_summary.csv)
- [等权配对检验 CSV](fusion_paired_tests.csv)

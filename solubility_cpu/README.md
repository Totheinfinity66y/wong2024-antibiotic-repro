# 水溶解度预测的 CPU 复现

[研究报告](report.md) · [统一实验对照](../results/solubility_comparison.csv) · [跨任务分析](../supplement.md) · [原始文件校验值](checksums.csv)

本目录整合组员的 `dmpnn_repro`，保留 A–D 的脚本编号、逐条预测和原始运行编号。实验使用 Chemprop v2.3.1 的 [500 行教学样例](data/regression.csv)。498 个规范结构包含两组重复测量。相同结构的记录始终进入同一集合。这里的误差只代表这份示例数据。

| 实验 | 比较及样本 | 结果入口 |
|---|---|---|
| A | 随机种子 42，399 / 51 / 50 行。5 轮 D-MPNN 和训练均值 | [评分](runs/cpu_20261214_210601/scores.csv) · [曲线](figures/learning.png) |
| B | 复用 A 的权重，反转 50 条测试记录的原子编号 | [报告第 6 节](report.md) · [编号示例](figures/sample.png) |
| C | 与 A 相同的数据。比较训练均值、5 轮和 50 轮的 D-MPNN、500 棵树的 Morgan 森林 | [配对分数](runs/paired_scores.csv) · [模型对照](figures/comparison.png) |
| D | 随机与骨架留出各 3 份，每份 400 / 50 / 50 行。每份训练 1 个图模型和 1 个森林 | [组成](runs/split_study/splits_summary.csv) · [选轮](runs/split_study/audit.csv) · [逐次](runs/split_study/scores.csv) · [汇总](runs/split_study/summary.csv) |

A、C 共训练两个图模型和一个森林。B 不重训。D 新增 12 次拟合。训练集均值为常数基线。共 15 次模型拟合，独立于统一实验的 108 次。

## 同一份数据，两种训练设计

| 模型 | 留出 | 组员 RMSE ± SD | 统一 RMSE ± 划分间 SD | 统一减组员 |
|---|---|---:|---:|---:|
| D-MPNN | 随机 | 0.6915 ± 0.0788 | 0.6926 ± 0.0675 | +0.0011 |
| D-MPNN | 骨架 | 0.8389 ± 0.1180 | 0.8444 ± 0.1032 | +0.0054 |
| Morgan+RF | 随机 | 1.5096 ± 0.1784 | 1.5203 ± 0.1625 | +0.0107 |
| Morgan+RF | 骨架 | 1.6415 ± 0.2531 | 1.6433 ± 0.2617 | +0.0018 |

实验 D 和统一实验的 18 组行号摘要逐一相同。两版都用 7、21、84 做划分，134 条无环与 121 条苯环骨架记录在骨架划分中固定留在训练集。组员将每个划分种子也用于训练。统一实验改用 101、202、303，在每份划分内各训练一次，先在每份划分内平均三次单模型误差，再跨划分计算均值与样本标准差。差值用未舍入的表格值计算。固定种子 42 的 50 轮训练选中第 33 轮，测试 RMSE 为 0.7032，单列在实验 C。

![图 5　六份留出中的逐次误差与模型对照](figures/splits.png)

## 核对结果

以下命令从仓库根目录执行。公开表格的检查只需要 NumPy 和 pandas。

```bash
python -m unittest discover -s tests -p "test_published.py" -v
```

仓库已附全部测试预测、验证和训练日志、分组文件以及八份最佳权重。前三条命令分别核验配对表格、权重输出和图件，第四条使用 Chemprop 重载模型，需要下节的训练环境。

```bash
python -m unified.reconcile
python solubility_cpu/check_weights.py
python solubility_cpu/reproduce.py plots
python solubility_cpu/reproduce.py audit
```

- [逐行核验](../unified/reconcile.py)使用 NumPy 和 pandas，读取 CSV 和 JSON。核对源行号、完整结构键、骨架键、验证选轮、训练均值以及 50 个固定测试位置与 300 个实验 D 测试位置。
- [权重核验](check_weights.py)只依赖 NumPy。程序先对照[原包校验值](checksums.csv)，从八个已知文件中读取指定的浮点张量，无需反序列化模型对象。默认使用[核验用分子图](data/audit_graphs.npz)，也可以在 RDKit 2023.09.6 下加 `--from-smiles` 直接按 [Chemprop v2 原子](https://github.com/chemprop/chemprop/blob/v2.3.1/chemprop/featurizers/atom.py)和[键](https://github.com/chemprop/chemprop/blob/v2.3.1/chemprop/featurizers/bond.py)的特征顺序编码。核验程序只适用于这里的八份权重。8 × 50 个分数均在绝对容差 0.00001 内，独立 NumPy 核验的最大绝对差约为 0.00000111。与原报告的 Chemprop 同环境重载检验分开记录。
- `plots` 从原始记录重画五张图，额外需要 Matplotlib 和中文字体。它不加载权重。`audit` 复算消息传递、原子重编号及最佳模型输出。两种模式都先核对原始文件摘要，再复制到新目录运行。通过 `--source /path/to/dmpnn_repro` 可改读组员原压缩包的解压目录。

## 最佳权重和运行记录

| 实验 | 最佳轮次 | 权重 | 输入与输出 |
|---|---:|---|---|
| A、B · 5 轮 | 5 | [best.pt](runs/cpu_20261214_210601/model_0/best.pt) | [运行记录](runs/cpu_20261214_210601/) · [重编号对照](runs/cpu_20261214_210601/audit/check.csv) |
| C · 50 轮 | 33 | [best.pt](runs/cpu_20261214_215243/model_0/best.pt) | [运行记录](runs/cpu_20261214_215243/) · [四组配对](runs/paired_test.csv) |
| D · random_7 | 50 | [best.pt](runs/split_study/random_7/nn/model_0/best.pt) | [划分](runs/split_study/random_7/input.csv) · [图模型](runs/split_study/random_7/nn/model_0/test_predictions.csv) · [森林](runs/split_study/random_7/rf_predictions.csv) · [日志](runs/split_study/random_7/train.log) |
| D · random_21 | 24 | [best.pt](runs/split_study/random_21/nn/model_0/best.pt) | [划分](runs/split_study/random_21/input.csv) · [图模型](runs/split_study/random_21/nn/model_0/test_predictions.csv) · [森林](runs/split_study/random_21/rf_predictions.csv) · [日志](runs/split_study/random_21/train.log) |
| D · random_84 | 50 | [best.pt](runs/split_study/random_84/nn/model_0/best.pt) | [划分](runs/split_study/random_84/input.csv) · [图模型](runs/split_study/random_84/nn/model_0/test_predictions.csv) · [森林](runs/split_study/random_84/rf_predictions.csv) · [日志](runs/split_study/random_84/train.log) |
| D · scaffold_7 | 48 | [best.pt](runs/split_study/scaffold_7/nn/model_0/best.pt) | [划分](runs/split_study/scaffold_7/input.csv) · [图模型](runs/split_study/scaffold_7/nn/model_0/test_predictions.csv) · [森林](runs/split_study/scaffold_7/rf_predictions.csv) · [日志](runs/split_study/scaffold_7/train.log) |
| D · scaffold_21 | 46 | [best.pt](runs/split_study/scaffold_21/nn/model_0/best.pt) | [划分](runs/split_study/scaffold_21/input.csv) · [图模型](runs/split_study/scaffold_21/nn/model_0/test_predictions.csv) · [森林](runs/split_study/scaffold_21/rf_predictions.csv) · [日志](runs/split_study/scaffold_21/train.log) |
| D · scaffold_84 | 31 | [best.pt](runs/split_study/scaffold_84/nn/model_0/best.pt) | [划分](runs/split_study/scaffold_84/input.csv) · [图模型](runs/split_study/scaffold_84/nn/model_0/test_predictions.csv) · [森林](runs/split_study/scaffold_84/rf_predictions.csv) · [日志](runs/split_study/scaffold_84/train.log) |

[实验 D 逐条预测](runs/split_study/predictions.csv)和[固定划分的森林结果](runs/rf_morgan_r2_2048_seed42/predictions.csv)使用从零起算的原始行号。原始 `dmpnn_repro` 压缩包 SHA-256 为 `bbcc5131fca0c6658407b5766c8a4f650965d40d23c7935d313ebf08137ac261`。清单中的文本以 LF 换行计算摘要，二进制按原字节计。已将训练日志中的本机绝对路径替换为 `<ENV>` 或 `<PROJECT>`。保留八份原始 `best.pt`，同时保留每轮指标和超参数文件。用于恢复优化器状态的 Lightning 检查点和重复展示报告的静态 HTML 预览未纳入仓库。

和[键](https://github.com/chemprop/chemprop/blob/v2.3.1/chemprop/featurizers/bond.py)的特征顺序编码。核验程序只适用于这里的八份权重。8 × 50 个分数均在绝对容差 0.00001 内，独立 NumPy 核验的最大绝对差约为 0.00000111。与原报告的 Chemprop 同环境重载检验分开记录。
- `plots` 从原始记录重画五张图，额外需要 Matplotlib 和中文字体。它不加载权重。`audit` 复算消息传递、原子重编号及最佳模型输出。两种模式都先核对原始文件摘要，再复制到新目录运行。通过 `--source /path/to/dmpnn_repro` 可改读组员原压缩包的解压目录。

## 最佳权重和运行记录

| 实验 | 最佳轮次 | 权重 | 输入与输出 |
|---|---:|---|---|
| A、B · 5 轮 | 5 | [best.pt](runs/cpu_20261214_210601/model_0/best.pt) | [运行记录](runs/cpu_20261214_210601/) · [重编号对照](runs/cpu_20261214_210601/audit/check.csv) |
| C · 50 轮 | 33 | [best.pt](runs/cpu_20261214_215243/model_0/best.pt) | [运行记录](runs/cpu_20261214_215243/) · [四组配对](runs/paired_test.csv) |
| D · random_7 | 50 | [best.pt](runs/split_study/random_7/nn/model_0/best.pt) | [划分](runs/split_study/random_7/input.csv) · [图模型](runs/split_study/random_7/nn/model_0/test_predictions.csv) · [森林](runs/split_study/random_7/rf_predictions.csv) · [日志](runs/split_study/random_7/train.log) |
| D · random_21 | 24 | [best.pt](runs/split_study/random_21/nn/model_0/best.pt) | [划分](runs/split_study/random_21/input.csv) · [图模型](runs/split_study/random_21/nn/model_0/test_predictions.csv) · [森林](runs/split_study/random_21/rf_predictions.csv) · [日志](runs/split_study/random_21/train.log) |
| D · random_84 | 50 | [best.pt](runs/split_study/random_84/nn/model_0/best.pt) | [划分](runs/split_study/random_84/input.csv) · [图模型](runs/split_study/random_84/nn/model_0/test_predictions.csv) · [森林](runs/split_study/random_84/rf_predictions.csv) · [日志](runs/split_study/random_84/train.log) |
| D · scaffold_7 | 48 | [best.pt](runs/split_study/scaffold_7/nn/model_0/best.pt) | [划分](runs/split_study/scaffold_7/input.csv) · [图模型](runs/split_study/scaffold_7/nn/model_0/test_predictions.csv) · [森林](runs/split_study/scaffold_7/rf_predictions.csv) · [日志](runs/split_study/scaffold_7/train.log) |
| D · scaffold_21 | 46 | [best.pt](runs/split_study/scaffold_21/nn/model_0/best.pt) | [划分](runs/split_study/scaffold_21/input.csv) · [图模型](runs/split_study/scaffold_21/nn/model_0/test_predictions.csv) · [森林](runs/split_study/scaffold_21/rf_predictions.csv) · [日志](runs/split_study/scaffold_21/train.log) |
| D · scaffold_84 | 31 | [best.pt](runs/split_study/scaffold_84/nn/model_0/best.pt) | [划分](runs/split_study/scaffold_84/input.csv) · [图模型](runs/split_study/scaffold_84/nn/model_0/test_predictions.csv) · [森林](runs/split_study/scaffold_84/rf_predictions.csv) · [日志](runs/split_study/scaffold_84/train.log) |

# 水溶解度预测的 CPU 复现

[研究报告](report.md) · [统一实验对照](../results/solubility_comparison.csv) · [跨任务分析](../supplement.md) · [原始文件校验值](checksums.csv)

本目录整合组员的 `dmpnn_repro`，保留 A–D 的脚本编号、结果汇总和原始运行编号。实验使用 Chemprop v2.3.1 的 [500 行教学样例](data/regression.csv)。498 个规范结构包含两组重复测量。相同结构的记录始终进入同一集合。这里的误差只代表这份示例数据。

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

取得组员原压缩包后，先解压到仓库外。下列 `/path/to/dmpnn_repro` 指含 `data` 与 `runs` 的目录。第一条命令只读取 CSV 和 JSON，检查固定测试集的预测、编号变化、各次划分、训练均值、验证选轮、模型误差与跨种子结果。第二条命令还需要 Matplotlib 与中文字体，从已存预测和日志重画图，不加载权重。第三条需要完整训练环境和可信来源的原始最佳权重，重新执行消息传递检查和模型推理。

```bash
python -m unified.reconcile --cpu /path/to/dmpnn_repro
python solubility_cpu/reproduce.py plots --source /path/to/dmpnn_repro
python solubility_cpu/reproduce.py audit --source /path/to/dmpnn_repro
```

[校验清单](checksums.csv)记录原包中输入、拟合结果和最佳权重的 SHA-256。文本以 LF 换行计，二进制按原字节计。原包 SHA-256 为 `bbcc5131fca0c6658407b5766c8a4f650965d40d23c7935d313ebf08137ac261`。原包中的个人目录、完整训练日志和重复的最后一轮检查点无需公开。逐条预测和权重保留在组员原包。公开报告中的样本编号均从零起算。

## 从头训练

建议独立的 Python 3.11 环境。以下版本来自组员原训练记录，安装取决于平台提供的发行包。绘图请安装微软雅黑、Noto Sans CJK 或苹方。训练环境需使用 Lightning 的 CSVLogger，脚本从 `model_0/trainer_logs/version_0/metrics.csv` 读取验证曲线。

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r solubility_cpu/requirements.txt
python -m pip check
python solubility_cpu/reproduce.py splits
python solubility_cpu/reproduce.py train --jobs 1
```

`splits` 仅生成划分，依赖 pandas 和 RDKit。`train` 会从原始样例重新生成划分，依次训练、验证并作图，无需已有权重。默认串行，`--jobs 3` 对实验 D 的三个种子并行。每个模式写入根目录下的 `runs/cpu_<模式>`，例如 `runs/cpu_train/`。重复运行用 `--out runs/another_cpu_run` 指向新目录。已有目录会被拒绝。新训练以 `cpu_5` 和 `cpu_50` 命名，两者均独立初始化。数值会受依赖版本和并行环境影响。

| 脚本 | 工作内容 |
|---|---|
| [01](01_prepare.py) · [02](02_train.py) | 固定种子分组，启动 5 轮和 50 轮训练，保存均值基线 |
| [03](03_audit.py) · [04](04_figures.py) | 检验反向边排除、读出、编号与标签还原，绘制图 1–3 |
| [05](05_forest.py) · [06](06_compare.py) | Morgan 森林，同一测试集按源行号配对，绘制图 4 |
| [07](07_splits.py) · [08](08_train_splits.py) | 六份分组留出，训练两类模型 |
| [09](09_summary.py) · [10](10_plot_splits.py) | 重载最优权重，核对标签与误差，汇总并绘制图 5 |
| [统一入口](reproduce.py) · [输出路径](workdir.py) | 路径和参数管理，隔离历史结果与新运行 |

[统一协议](../unified/README.md)沿用实验 D 的分组规则，两个任务共用一个图网络实现。旧版 Wong 复现 E2 的分组和训练设置见[原版报告](../report.md)。

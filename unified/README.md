# 统一协议的重跑与核验

原版 E0–E3 仍使用 [Chemprop v1 环境](../code/README.md)。下列工作流从清洗后的结构和标签开始，复现[补充研究](../supplement.md)。命令默认从仓库根目录执行，示例使用 Bash。

## 1　准备原始输入

建议用 Python 3.12 新建独立环境。CPU 机器执行下列命令。若本地训练需要 CUDA，改用与本机兼容的 PyTorch 2.6 发行包。Kaggle 读取预先编码的图，在平台镜像中调用 PyTorch。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-unified.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m unified.design
python -m unified.pack
python -m unittest discover -s tests -v
```

- 抗菌活性使用仓库中的 [clean_train.csv](../data/clean_train.csv)，39,124 行。283 行未标注名单不参与训练或评价。
- 溶解度使用 Chemprop [v2.3.1 测试数据](https://github.com/chemprop/chemprop/blob/v2.3.1/tests/data/regression.csv)的 500 行样例。默认优先读取 `data/solubility500.csv`，否则直接使用仓库内[同一原文件](../solubility_cpu/data/regression.csv)。两个文件都缺失时才从上游下载，三种来源均校验同一摘要。数据版本与图编码库版本分别固定。
- 两个源文件统一换行后核对 SHA-256。[manifest.json](../results/unified/manifest.json) 记录源文件摘要和本次压缩文件摘要。跨平台比较成员时以 [splits.csv](../results/unified/splits.csv) 的行号摘要为准。行号从 0 起算，按升序排列后转为小端有符号 64 位整数再计算 SHA-256。
- `runs/design/` 保存两个带分组、标签和分配列的 `.csv.gz`、图数组和任务清单。每个划分只生成一次。`full` 为完整训练集，`matched` 中的 `drop` 表示从对应训练集移出的记录。验证和测试样本保留原位。`split_overlap.csv` 检查不同骨架测试集之间的重叠。`shared_keys` 在 `splits.csv` 内指同次训练与测试之间的重叠。
- 单元测试在图编码后运行。测试涵盖重复结构、空键、数据交叉、标签置换、测试行号、AP 重加权、Top-50 并列、等命中数参照、缺失任务和 Chemprop 前向值与梯度对照。新协议的网络执行器为 [network.py](network.py)，对照对象是 Chemprop 2.2.1 同权重的有向键层、归一化聚合和预测头。此项检查不保证不同设备和库版本上的完整训练逐位相等。

## 2　完成 CPU 部分

```bash
python -m unified.run --task esol --model rf --workers 2
python -m unified.run --task esol --model gnn
python -m unified.run --task wong --model rf --workers 2
python -m unified.evaluate --partial --out runs/cpu-summary
```

这三条训练命令共运行 72 次拟合。每个目录为 `runs/unified/<task>/<fold>/<model>/<fit_seed>/`。`fit.json` 保存训练配置、数据摘要、运行版本及验证记录，`test.csv` 保存行号、标签、分数。重跑前核对配置和预测校验值，冲突会停止。更改设置时用 `--out` 另建目录。可用 `--fold scaffold_7 --seed 101` 筛选拟合，或用 `--shard 0 --shards 2` 和 `--shard 1 --shards 2` 分别启动两个进程。短跑不得放入正式目录。

## 3　完成抗菌 D-MPNN

有本地 GPU 时，完整 36 项可用 `python -m unified.run --task wong --model gnn --device cuda:0`。也可使用下面的 Kaggle 私有任务。两个入口共用网络与训练代码，选用其中一种。

### 生成上传目录

```bash
python -m unified.bundle
python -m unified.compact
export OWNER='your-kaggle-username'
export RUN='eval01'
python -m unified.kaggle --account "$OWNER" --suffix "$RUN" --notebook
```

请用具有 GPU 权限的本人账号，并使用尚未占用的项目后缀。`runs/gpu/dataset/` 仅包含私有数据集元数据和 `wong.xz`。压缩包含冻结的原子、键、连接关系、标签、行号和任务清单。图特征仍包含分子结构信息。`runs/gpu/kernel/` 为自动生成的运行器和私有配置。Notebook 关闭网络，校验整个输入包摘要。不要将认证文件或项目根目录上传到 Kaggle。

去掉 `--notebook` 可生成脚本。脚本模式下，以下命令在 CPU 上验证一轮完整数据加载、拟合、验证、预测和导出，结果存放在独立目录。运行后重新生成需要提交的 Notebook 即可。

```bash
python -m unified.kaggle --account "$OWNER" --suffix "$RUN"
python runs/gpu/kernel/train.py --smoke runs/gpu/dataset/wong.xz runs/gpu/check/fits
python -m unified.kaggle --account "$OWNER" --suffix "$RUN" --notebook
```

### 提交私有任务

账号需在运行 Kaggle CLI 的电脑上完成认证。以下命令使用其已有凭据。先创建私有数据集，等待状态为 ready 后再提交计算。

```bash
kaggle datasets create -p runs/gpu/dataset --dir-mode skip
kaggle datasets status "$OWNER/wong-fixed-graphs-$RUN"
```

```bash
KERNEL="$OWNER/wong-split-study-$RUN"
kaggle kernels push -p runs/gpu/kernel --accelerator NvidiaTeslaT4
kaggle kernels status "$KERNEL"
kaggle kernels logs "$KERNEL"
```

以日志中实际设备为准。无 GPU 时程序在拟合前终止。一张卡时串行运行，两张卡时各分配 18 项。状态为 QUEUED 时不重复提交。成功后下载输出，同一输入下逐项校验后合并。

```bash
kaggle kernels output "$KERNEL" -p runs/gpu/export
python -m unified.import_gpu runs/gpu/export/gnn-results.zip
```

## 4　汇总

```bash
python -m unified.evaluate --out runs/verified
```

默认须有 108 个合格拟合。`--partial` 允许中途检查，`--only esol` 可单独核验回归。正式发布前在新目录汇总，检查状态并将表格复制到 `results/unified/`。核对无误后执行 `python -m unified.verify_top50`，它会读取完整的抗菌拟合结果并写出第 50 名并列敏感性表。`python -m unified.plot` 从已发布的逐划分表重画图 6。

| 文件 | 统计单位和解释 |
|---|---|
| [jobs.csv](../results/unified/jobs.csv) · [status.csv](../results/unified/status.csv) | 计划和完成标记。1 表示已校验，0 表示仍缺合格结果 |
| [provenance.csv](../results/unified/provenance.csv) | 每次拟合的环境、行号与预测校验值 |
| [per_run.csv](../results/unified/per_run.csv) | 一行是一项训练或同数据、同模型的三成员预测均值 `mean3`。空格表示不适用 |
| [by_split.csv](../results/unified/by_split.csv) | 每个划分内三个单模型分数的均值与样本 SD，集成分数，集成减单模型均值 |
| [summary.csv](../results/unified/summary.csv) | 先在每份数据内平均，再对三份数据等权汇总。`between_split_sd` 为三份均值的样本 SD，`within_train_sd_rms` 为三份训练方差平均值的平方根 |
| [cutoff_sensitivity.csv](../results/unified/cutoff_sensitivity.csv) | 每次单模型拟合固定所有高于第 50 名分数的样本，分别计算边界同分的所有取舍下，阳性数和活性骨架数的最小值与最大值。参见 [verify_top50.py](verify_top50.py) |
| [共同测试](../results/unified/common_test.csv) · [来源组合](../results/unified/common_blocks.csv) | 同一分子在随机和骨架留出中各取一次真实留出预测。前表列出六种取用次序，后表固定 7、21、84 并按来源组合分别计分 |
| [overlap.csv](../results/unified/overlap.csv) · [划分内均值](../results/unified/overlap_by_split.csv) · [汇总](../results/unified/overlap_summary.csv) | 同一测试集内比较单模型 Top-50。两名单均为空时 Jaccard 未定义。每份划分内先汇总三对同模型或九对跨模型，再跨划分平均 |

`active_scaffolds` 仅统计带阳性标签的 Top-50 成员中不同的非空 Murcko 骨架。`active_acyclic` 单列无环阳性数，`active_keys_incl_empty` 将空键最多算一次。`expected_scaffolds_at_hits` 是同一测试集、同一命中数下从全部阳性等概率无放回抽取的期望覆盖。`excess_scaffolds` 为观察值减该期望。`ap_at_fixed_prevalence` 重加权到 505/39,124。并列按规范 SMILES 升序处理，不借用与阳性标签相关的源表行序。

## 5　复核原版预测

原版 `data/splits/*.csv`、六份 `runs/chemprop_*/args.json` 与 `runs/` 完整预测未随公开仓库分发。若保留初版运行目录，可在原环境中从仓库根目录执行以下命令。原数据用 pandas 2.1.4 和 RDKit 2023.09.6 复核。为复原边界并列的实际顺序，程序先核对旧 AP、命中、骨架数及名单交集，任何不符都会停止。

```bash
python -m unified.legacy --root /path/to/old/project --out runs/rechecked-legacy
```

公开仓库中的四份历史复核表可直接阅览。[训练配置表](../results/legacy_training.csv)只保留九个参数字段及划分标记，不含本机路径。只有六行汇总均值时无法恢复命中分子身份。重训的预测应另存，便于与历史记录核对。

## 6　离线复核公开结果

使用 Python 3.12、NumPy、pandas、scikit-learn。在仓库根目录运行下列命令即可读出发布记录，全程不训练、无需 GPU。原训练环境仍用于从头拟合。

```bash
python -m unified.replay
python -m unified.reconcile
python solubility_cpu/check_weights.py
```

| 文件 | 格式与用途 |
|---|---|
| [wong.csv.gz](../results/unified/wong.csv.gz) · [esol.csv.gz](../results/unified/esol.csv.gz) | 每行含 `row_id`、`smiles`、`y`、规范结构、Murcko 键和各次分配。空字符串是无环键，使用 `keep_default_na=False` 读取。 |
| [predictions.zip](../results/unified/predictions.zip) | 108 组 `<task>/<fold>/<model>/<fit_seed>/{test.csv,fit.json}`。每个 CSV 使用 `row_id,y,score`，JSON 保留拟合参数、运行版本、行号与预测摘要。图模型另有 50 轮验证分数和选中轮次。 |
| [provenance.csv](../results/unified/provenance.csv) · [manifest.json](../results/unified/manifest.json) | 对照每次拟合的预测摘要及两份冻结分配的文件摘要。预测压缩包 SHA-256 为 `9eec3745fd60dc3de8b1603f47147cf86d93df4a56c52bf965d3dba09b1988d4`。 |

[replay.py](replay.py) 先从已保存的键重新生成分组，核对输入、任务清单和各子集摘要。随后核验 108 次拟合的行号、分数文件和验证选轮，重新计算 11 张表，包括 Top-50 并列极值。72 × 3,913 与 36 × 50 分别对应 281,736 个抗菌测试分数和 1,800 个溶解度分数。36 行 `mean3` 由程序从单模型分数取均值，不是新增拟合。

默认使用临时目录。保留复算输出可加 `--out runs/replay`，路径需尚未使用。若使用本地的原始运行目录可传 `--design runs/design --runs runs/unified`。新训练的预测和耗时会变化，请用第 4 节 `unified.evaluate` 单独评分。

[reconcile.py](reconcile.py) 检查[组员溶解度实验](../solubility_cpu/README.md)的划分、预测、误差、选轮及与统一实验的逐份对照。也可传 `--cpu /path/to/dmpnn_repro` 指向组员原始解压目录。`check_weights.py` 从已知格式的八份组员权重读取数值，用 NumPy 验证输出。

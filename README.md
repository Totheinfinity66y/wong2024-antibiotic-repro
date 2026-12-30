# 骨架留出下的抗菌活性预测与候选结构覆盖

蒋卓睿 · 郭佳熹 · 赵一鸿　｜　上海交通大学机器学习课程 · 第 07 组

**[英文研究论文 · 全文](manuscript/paper.md)** · [LaTeX 与制图代码](manuscript/) · [统一实验详报](supplement.md) · [主要结果](results/unified/summary.csv) · [逐划分对照](results/unified/by_split.csv) · [预测与训练记录](results/unified/predictions.zip) · [复现指南](unified/README.md)

## Do Better Rankings Recover More Antibacterial Hits and Distinct Scaffolds?

**如果只能选出 50 个分子，排序更好的模型能否找到更多阳性，覆盖更多种骨架？**

我们在 Wong 等公开的抗金黄色葡萄球菌活性数据集上比较了有向消息传递神经网络（D-MPNN）和 Morgan 指纹随机森林（Morgan+RF）。在训练中未见的骨架上，D-MPNN 的平均精度（Average Precision，AP）高出 **0.0463**，前 50 名却平均只多命中 **0.11** 个阳性。两份名单平均只重合 **19.78 个分子**，其中 [12.48 个为阳性](manuscript/tables/pairs.csv)。

从随机留出换到骨架留出，两种模型的阳性命中数分别减少约 19% 和 15%，命中阳性覆盖的不同骨架数却都减少了约一半。**评估筛选结果时，除了整体排序，还要看固定预算下命中了多少阳性，以及这些阳性来自多少种骨架。**

## 主要结果

| 测试方式 | 模型 | AP ± 划分间标准差 | 前 50 名阳性数 | 阳性覆盖的骨架数 |
|---|---|---:|---:|---:|
| 随机留出 | D-MPNN | 0.4160 ± 0.0500 | 23.44 | 21.67 |
| 随机留出 | Morgan+RF | 0.4054 ± 0.0747 | 22.33 | 21.33 |
| 骨架留出 | D-MPNN | 0.3345 ± 0.0247 | 19.00 | 11.00 |
| 骨架留出 | Morgan+RF | 0.2882 ± 0.0614 | 18.89 | 9.78 |

每份测试集包含 3,913 个分子。AP 概括整份名单的排序表现。命中数统计前 50 名中有实验阳性标签的分子，骨架数统计这些阳性分子中不同的非空 Bemis–Murcko 骨架。无环阳性[单独记录](results/unified/per_run.csv)。

表中使用完整训练集。每种留出方式各有三份划分。先在每份划分内平均三次单模型的指标，再对三份划分等权平均。标准差描述三份均值之间的波动。

### 1. 模型排名反转，D-MPNN 的平均优势主要来自一份划分

在[原版 E2 的固定骨架测试集](results/metrics_summary.csv)上，随机森林的平均 AP 高于 D-MPNN（0.1872 与 0.1571）。统一分组规则并在每份划分上重复训练后，D-MPNN 平均领先 **0.0463**。两版的分组、特征和训练设置均有变化，无法单独确定排名反转的原因。

| 骨架划分种子 | D-MPNN 的 AP | 森林的 AP | AP 差值 | 前 50 名阳性数之差 |
|---|---:|---:|---:|---:|
| 7 | 0.3237 | 0.3506 | −0.0269 | −3.67 |
| 21 | 0.3627 | 0.2279 | +0.1348 | +7.00 |
| 84 | 0.3170 | 0.2860 | +0.0310 | −3.00 |

差值均为 D-MPNN 减去森林。种子 21 上的差距最大。只看种子 7 和 84，平均 AP 差缩小到 **0.0020**。主结果保留全部三份划分。现有结果不足以断言图模型稳定优于森林。[逐划分数据](results/unified/by_split.csv)

### 2. 两份名单各命中约 19 个阳性，却只共同选中约 20 个分子

在种子 84 的测试集上，D-MPNN 的 AP 高出 0.0310，前 50 名却平均少命中 3 个阳性。汇总三份骨架划分，两种模型的平均命中数仅差 0.11。改变森林第 50 名处同分分子的取舍，平均命中数可在 18.56–19.22 之间变化，包含 D-MPNN 的 19.00。[并列分数分析](results/unified/cutoff_sensitivity.csv)

固定测试集后，更换模型带来的名单变化大于重训同一模型带来的变化。下表统计两份前 50 名名单的交集，包含阳性和阴性。

| 比较方式 | 每份划分的配对数 | 平均共同入选数 / 50 | 平均 Jaccard 相似度 |
|---|---:|---:|---:|
| 两次 D-MPNN 训练 | 3 | 36.78 | 0.587 |
| 两次森林训练 | 3 | 45.22 | 0.837 |
| D-MPNN 与森林 | 9 | 19.78 | 0.261 |

先在每份骨架划分内对所有配对取平均，再对三份划分等权平均。配对之间会共用同一次训练的结果。[逐对名单交集](results/unified/overlap.csv) · [汇总](results/unified/overlap_summary.csv)

### 3. 从随机留出换到骨架留出，活性骨架覆盖减少约一半

D-MPNN 的命中数下降约 **19%**，覆盖的活性骨架数下降约 **49%**。森林的降幅分别约为 **15%** 和 **54%**。同时，测试集全部阳性分子所覆盖的非空骨架也从平均 51.33 种减至 35.33 种。

为区分测试集构成和模型选择的影响，我们固定每次实际命中数，从同一测试集的全部阳性中等概率、不放回地抽取相同数量的分子，计算预期覆盖的骨架数。

![随机与骨架留出下，前 50 名阳性的实际骨架覆盖与相同命中数下的随机抽样期望](figures/fig6_active_coverage.svg)

实心点为实际覆盖，空心圈为随机抽样期望。骨架留出下，D-MPNN 平均覆盖 **11.00** 种骨架，低于相同命中数下的期望 **15.44**。森林相应为 **9.78** 和 **15.37**。在三份骨架划分上，两种模型的实际覆盖都低于各自的期望值，说明命中分子更集中在少数骨架上。[计算方法与结果](supplement.md#给定命中数之后结构覆盖还会下降吗)

### 为什么第 21 号划分拉大了差距？

![第 21 号骨架测试集上六份名单，三种颜色对应森林中最常见的三个骨架，黑点标出阳性](manuscript/figures/occupancy.svg)

图中每格对应前 50 名中的一个位置。第 21 号划分上，森林的三个常见骨架在三次训练中分别占了 38、38、42 个名额，却只贡献 1、2、3 个阳性。图模型的三份名单都没有选中这三个骨架的成员。[逐位置记录](manuscript/tables/slots.csv) · [每个阳性的排名](manuscript/tables/positive_ranks.csv)

我们保持预测分数和 50 个名额不变，依次尝试每种骨架最多保留 1、2、3 个分子。以每种最多两个为例，森林平均覆盖的阳性骨架从 9.78 种增至 15.00 种，但命中数在三份划分上分别变化 0、+9.33 和 −4.00。图模型的平均覆盖从 11.00 种增至 12.22 种，同时少命中 3.56 个阳性。这项事后分析说明了覆盖与命中的取舍，尚需在新数据上检验。[全部上限与并列敏感性](manuscript/tables/caps.csv) · [分析脚本](manuscript/analysis.py)

## 实验设计与结论边界

抗菌任务使用 39,124 个有标签的分子，其中 505 个为阳性。随机留出按规范分子结构分组，骨架留出按 Bemis–Murcko 骨架分组。每次用 31,298 个分子训练，3,913 个验证，3,913 个测试。划分种子为 7、21、84，训练种子为 101、202、303。三份骨架测试集[存在部分重叠](results/unified/split_overlap.csv)，结论限于这组重复留出实验。

| 进一步的问题 | 对照结果 |
|---|---|
| 测试阳性率能解释 AP 差距吗？ | 将测试阳性率加权至 505/39,124 后，随机与骨架留出的 AP 差距变化很小。再将各训练集配平到 196 个阳性和 30,885 个阴性，D-MPNN 的差距从 0.0848 缩小到 0.0462，森林从 0.1174 缩小到 0.0651。配平同时改变了训练集的分子组成。[配平结果](results/unified/summary.csv) |
| 固定测试分子后，差距还在吗？ | 在两种方案都留出过的 3,023 个分子上，按种子 7、21、84 的顺序各取首次留出预测。完整训练下，D-MPNN 的随机与骨架 AP 分别为 0.5257 和 0.3697，森林为 0.4115 和 0.2973。合并不同模型的分数可能受尺度差异影响。[共同测试集](results/unified/common_test.csv) · [按来源分组](results/unified/common_blocks.csv) |
| 集成能增加覆盖吗？ | 对同一划分的三个 D-MPNN 逐分子平均预测，骨架留出的 AP 从 0.3345 升至 0.3584，平均命中数从 19.00 升至 19.33，平均活性骨架数仍为 11.00。[集成对照](results/unified/by_split.csv) |

本研究用已有标签回顾性评价候选名单。Wong 等用候选分子与训练集活性分子的指纹相似度及经典结构过滤规则判断新颖性。本组在训练前留出整个骨架组，用于检验模型对未见骨架的泛化。骨架覆盖数不能用于判定发现了多少类新抗生素。

## 原版复现与跨任务对照

### Wong 抗菌活性实验提供了固定测试集上的重训对照

[原版复现报告](report.md)保留 E0–E3 的原始条件。复核 [18 份历史预测](results/legacy_rows.csv)和[划分校验值](results/legacy_checks.json)后，我们确认旧版三个骨架种子共用一份划分，随机组则有三份不同的划分。旧版骨架组只能反映固定测试集上的训练波动。新版在每份划分上重复训练，分别报告[划分间与划分内的波动](results/unified/summary.csv)。

### 水溶解度预测在骨架留出下也出现误差上升

[组员 CPU 复现](solubility_cpu/report.md)和统一实验都使用同一份 [500 行溶解度样例](solubility_cpu/data/regression.csv)。组员实验 D 与统一实验的六份划分逐行相同，18 组训练、验证和测试行号摘要全部匹配。下表报告均方根误差（RMSE），数值越小越好。两个任务独立训练，比较的是各自任务内的变化。

| 模型 | 组员随机 | 统一随机 | 组员骨架 | 统一骨架 |
|---|---:|---:|---:|---:|
| D-MPNN | 0.6915 | 0.6926 | 0.8389 | 0.8444 |
| Morgan+RF | 1.5096 | 1.5203 | 1.6415 | 1.6433 |

[逐划分对照](results/solubility_comparison.csv)保留两版的 RMSE、MAE 及差值。CPU 复现中划分种子也用于训练。统一实验在每份划分上各训练三次。两版溶解度实验都使用 CPU，D-MPNN 的训练实现和软件版本有差异。

[组员实验 A–C](solubility_cpu/runs/paired_scores.csv)单独使用种子 42。在同一批 50 条测试记录上，5 轮 D-MPNN 的 RMSE 为 1.4735，森林为 1.3593。训练预算增加到 50 轮后，验证集选中的第 33 轮为 0.7032。这组对照不进入实验 D 的平均值。

[CPU 运行与核验](solubility_cpu/README.md) · [实验 D 逐次结果](solubility_cpu/runs/split_study/scores.csv) · [跨种子汇总](solubility_cpu/runs/split_study/summary.csv) · [统一实验指南](unified/README.md)

## 数据和复现入口

[统一实验的 108 次拟合](results/unified/status.csv)包括抗菌分类 72 次和溶解度回归 36 次。抗菌任务包含完整训练和样本配平两个条件。原版 Wong 复现与组员早期的 CPU 复现另行统计。

[统一实验详报](supplement.md) · [数据索引](数据与结果说明.md) · [分组和训练方法](unified/README.md) · [划分清单](results/unified/splits.csv) · [运行环境与校验值](results/unified/provenance.csv)

从仓库根目录运行下面的命令即可交叉核对原版 E2、组员 CPU 实验和统一实验的公开表格。只需要 NumPy 和 pandas，不涉及训练。

```bash
python -m unittest discover -s tests -p "test_published.py" -v
```

三个训练环境分别对应 Wong 复现的 Chemprop v1、[组员 CPU 复现](solubility_cpu/README.md)的 Chemprop 2.3.1、[统一协议](unified/README.md)的 Chemprop 2.2.1 特征编码和 PyTorch 实现。建议分开安装。统一实验公开逐条预测、划分和拟合记录。组员 CPU 复现另附 8 份最佳权重。

### 无需重新训练的逐条核验

| 数据 | 文件 | 可复核的内容 |
|---|---|---|
| 统一协议 | [108 份预测与拟合记录](results/unified/predictions.zip) · [抗菌划分](results/unified/wong.csv.gz) · [溶解度划分](results/unified/esol.csv.gz) | 283,536 条测试评分、验证选轮和 11 张结果表 |
| CPU 实验 A–C | [固定划分](solubility_cpu/data/solubility_split.csv) · [同集预测](solubility_cpu/runs/paired_test.csv) · [训练记录](solubility_cpu/runs/) | 两种训练预算、均值基线、森林与重编号检查 |
| CPU 实验 D | [逐条预测](solubility_cpu/runs/split_study/predictions.csv) · [六份划分](solubility_cpu/runs/split_study/) · [八份权重索引](solubility_cpu/README.md) | 300 个测试位置，按原始行号与统一实验配对 |

在 NumPy、pandas、scikit-learn 环境运行下列命令即可复算，无需 PyTorch、RDKit 或 GPU。建议先将 `OPENBLAS_NUM_THREADS` 设为 1。

```bash
python -m unified.replay
python -m unified.reconcile
python solubility_cpu/check_weights.py
```

也可执行 `python -m unittest discover -s tests -p "test_archives.py" -v` 一次运行全部归档核验。

第一条从原始测试预测恢复公开表格。第二条核对组员报告和同集对照，第三条从 8 份权重重算 400 个测试分数。重复评估同一行会产生多个分数，以上数量均按预测位置计。

## 原版 Wong 复现资料

原版复核官方示例、已发布的命中清单与局部解释。未在本地重新推理完整的 1,200 万分子库。新版三成员集成与论文的十模型评价、二十模型筛选规模不同。

<details>
<summary>原版 E0–E3、历史指标与图 1–5</summary>

### 原版复现范围

- **E0**　20 个官方 checkpoint 的示例预测为 0.409162，MCTS 片段得分为 0.138。对已发布的 3,646 条命中应用过滤后保留 1,261 条。另核对官方片段文件有 186 行。
- **E1**　对 283 个无标签分子做集成预测。该文件不参与 E2 有标签测试集的评价。
- **E2**　39,312 条训练记录去重后保留 39,124 行，含 505 个阳性。Chemprop v1 D-MPNN、Morgan+RF、Morgan+RDKit2D+RF 在每次运行中共用数据。原论文基于与已知活性分子的指纹相似度及经典结构过滤判断候选新颖性。按 Bemis–Murcko 骨架留出用于本组新增的模型评价。
- **E3**　前 20 名中选 8 个运行单 checkpoint MCTS，7 个返回片段。模型解释不能验证生物作用机制。

### 原版 E2 结果

分层随机组的种子 42、43、44 对应三份不同的数据，各训练一次。旧骨架算法按组大小确定性分配，无环结构按 SMILES 单独处理。三个训练种子对应的训练、验证、测试文件分别相同，详见[校验值](results/legacy_checks.json)。下表随机组的样本标准差同时包含划分与训练变化，骨架组只包含后者。两个标准差不能用于比较跨骨架稳定性。六份 [Chemprop 训练配置](results/legacy_training.csv)还显示 `pytorch_seed` 始终为 0。旧图模型重训改变了批次顺序，初始化种子保持不变。

| 划分 | 模型 | AP | ROC-AUC | EF@5% | EF@10% | top-50 命中率 |
|---|---|---:|---:|---:|---:|---:|
| random | D-MPNN | 0.335 ± 0.113 | 0.939 ± 0.016 | 13.7 ± 1.2 | 8.24 ± 0.39 | 0.353 ± 0.070 |
| random | Morgan+RF | **0.367 ± 0.058** | 0.928 ± 0.011 | 13.8 ± 1.5 | 8.18 ± 0.60 | 0.393 ± 0.070 |
| random | Morgan+RDKit2D+RF | **0.383 ± 0.079** | 0.946 ± 0.005 | 15.3 ± 0.8 | 8.70 ± 0.23 | 0.433 ± 0.050 |
| scaffold | D-MPNN | 0.157 ± 0.016 | 0.733 ± 0.023 | 4.38 ± 0.56 | 3.49 ± 0.36 | 0.353 ± 0.050 |
| scaffold | Morgan+RF | 0.187 ± 0.006 | 0.750 ± 0.009 | 4.98 ± 0.71 | 3.87 ± 0.19 | 0.447 ± 0.012 |
| scaffold | Morgan+RDKit2D+RF | 0.189 ± 0.004 | 0.782 ± 0.003 | 5.19 ± 0.30 | 3.55 ± 0.13 | 0.407 ± 0.012 |

平均精度（Average Precision，AP）由 `average_precision_score` 计算。原文十模型 AUPRC 为 0.364。旧版 Chemprop 用梯形积分筛选检查点，`random_42` 的同一组测试分数按两种方法得到 AP 0.4230 与梯形积分 AUPRC 0.4176。历史表的 `pr_auc` 字段保存 AP。

旧骨架训练集有 196 个阳性，随机组有 404 个，测试阳性率分别为 3.96% 和 1.30%。原表的差值同时包含正例数量与测试构成变化。固定骨架划分下，D-MPNN 和普通森林各自三次训练之间的名单 Jaccard 分别为 0.495 和 0.899。两模型交叉比较的均值为 0.299。

### 原版图件

![图 1 · 复现与受控实验流程](figures/fig1_pipeline.png)

![图 2 · 数据与划分](figures/fig2_data_and_splits.png)

![图 3 · 随机与骨架划分下的 PR 曲线](figures/fig3_pr_curves.png)

![图 4 · 富集与 top-k 重叠](figures/fig4_enrichment_overlap.png)

![图 5 · rationale 高亮与骨架聚类](figures/fig5_rationales.png)

</details>

<details>
<summary>原版环境、数据准备和执行命令</summary>

以下命令只用于原始 E0–E3。原版代码见 [code](code/README.md)，对应图表见 [figures](figures/) 和 [results](results/)。

### 1. 环境

原版使用 Chemprop v1。下列命令固定原训练环境的 PyTorch 版本，并使用 RDKit 2023.09.6 匹配 `rdkit_2d_normalized`。

```bash
conda create -n wong-repro python=3.10 -y
conda install -n wong-repro -c conda-forge rdkit=2023.09.6 -y
conda activate wong-repro
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
pip install "git+https://github.com/chemprop/chemprop.git@9c8ff4074bd89b93f43a21adc49b458b0cab9e7f" \
  "numpy<2" "pandas<2.2" "scikit-learn<1.5" tensorboardX hyperopt typed-argument-parser
pip install "git+https://github.com/bp-kelley/descriptastorus.git"
python -c "import torch, rdkit, chemprop; print(torch.__version__, torch.cuda.is_available(), rdkit.__version__)"
```

### 2. 数据与 checkpoint

```bash
export CACHE=/path/to/wong2024
mkdir -p "$CACHE"
curl -L -o "$CACHE/working_example.zip" \
  "https://zenodo.org/records/10095879/files/working_example.zip?download=1"
curl -L -o "$CACHE/notebooks.zip" \
  "https://zenodo.org/records/10095879/files/notebooks.zip?download=1"

git clone --filter=blob:none --sparse \
  https://github.com/felixjwong/antibioticsai.git "$CACHE/antibioticsai"
cd "$CACHE/antibioticsai"
git sparse-checkout set final_checkpoints/antibiotic_staph working_example notebooks
```

解压后核对 `train.csv` 的 39,312 行（含 512 个阳性）、`test.csv` 的 283 行、`hits.csv` 的 3,646 行、`rationales.csv` 的 186 行和 `antibiotic_staph/` 的 20 个 checkpoint。运行后续脚本前请返回本仓库根目录。

### 3. 指向本机路径

`code/config.py` 里的 `CACHE` 与 `PYTHON` 是作者本机路径。运行前改为本机的实际路径。

```python
CACHE = Path("/path/to/wong2024")
PYTHON = Path("/path/to/conda/envs/wong-repro/python")
```

`code/README.md`、`code/run_training_all.sh` 中也有同样的解释器路径，按需替换。

### 4. 运行

```bash
python code/01_prepare_data.py
python code/02_make_splits.py
python code/03_train_chemprop.py --splits random_42 random_43 random_44 \
  scaffold_42 scaffold_43 scaffold_44
python code/04_baseline_rf.py --splits random_42 random_43 random_44 \
  scaffold_42 scaffold_43 scaffold_44
python code/05_evaluate.py
python code/06_filter_hits.py
python code/09_split_analysis.py
python code/10_select_rationale_candidates.py --tag random_42 --k 10
python code/07_rationales.py --input results/rationale_selection.csv --name e3 \
  --checkpoint_dir runs/_ckpt_model1 --rollout 50 --timeout 420
python code/11_g8_check.py
python code/08_make_figures.py
```

E0 的官方门槛命令、Chemprop 的两个本地补丁（Windows 下 `num_workers=0`、`--prop_delta 0.1`）以及每个脚本的职责，见 [`code/README.md`](code/README.md)。

</details>

## 原始论文与数据来源

Wong, F., Zheng, E.J., Valeri, J.A. et al. **Discovery of a structural class of antibiotics with explainable deep learning.** *Nature* **626**, 177–185 (2024).

- DOI <https://doi.org/10.1038/s41586-023-06887-8>
- Nature 页面（需订阅） <https://www.nature.com/articles/s41586-023-06887-8>
- PMC 免费全文 <https://pmc.ncbi.nlm.nih.gov/articles/PMC10866013/>
- 仓库内 PDF [`paper/Wong-2024-antibiotics-deep-learning.pdf`](paper/Wong-2024-antibiotics-deep-learning.pdf)（46 页，MIT DSpace 作者稿）

仓库内的 PDF 取自 MIT DSpace（handle `1721.1/153216`，页面标注 CC BY-NC-SA）。它是第三方作品，版权归原作者与出版方。本仓库的 MIT 和 CC BY 许可不适用于该稿。

| 资源 | 地址 | 用途 |
|---|---|---|
| 论文代码 | <https://github.com/felixjwong/antibioticsai>（MIT） | 官方 checkpoint、示例数据、筛选 notebook |
| 数据归档 | <https://doi.org/10.5281/zenodo.10095879> | `working_example`、`notebooks`、12M 预测 |
| Nature Protocols 教程 | <https://github.com/felixjwong/protocol> | 小规模端到端工作示例 |

## 数据、代码与许可

| 内容 | 许可 |
|---|---|
| 本仓库代码（`code/`、`unified/`、`solubility_cpu/`、`tests/` 下的脚本） | MIT，见 [`LICENSE`](LICENSE) |
| 报告、图、结果整理（`report.md`、`supplement.md`、`figures/`、`数据与结果说明.md`） | CC BY 4.0，见 [`LICENSE-REPORT.md`](LICENSE-REPORT.md) |
| [溶解度示例数据](https://github.com/chemprop/chemprop/blob/v2.3.1/tests/data/regression.csv) | Chemprop v2.3.1 示例，沿用上游来源及使用条件 |
| Wong 原始数据、官方 checkpoint、官方 notebook | 归 Wong et al. / Zenodo 原条目所有。代码为 MIT，数据使用请遵循原条目说明 |
| `paper/` 中的 PDF | 第三方作者稿（MIT DSpace，CC BY-NC-SA）；**不在本仓库许可范围内** |

如果复用本仓库的代码或结果，请同时引用相应的原论文与本仓库。溶解度实验以 [Yang 等（2019）](https://doi.org/10.1021/acs.jcim.9b00237)和 [Gilmer 等（2017）](https://proceedings.mlr.press/v70/gilmer17a.html)为方法参考。

## 引用

```bibtex
@article{wong2024antibiotics,
  author  = {Wong, Felix and Zheng, Erica J. and Valeri, Jacqueline A. and others},
  title   = {Discovery of a structural class of antibiotics with explainable deep learning},
  journal = {Nature},
  volume  = {626},
  pages   = {177--185},
  year    = {2024},
  doi     = {10.1038/s41586-023-06887-8}
}
```

本仓库的引用信息见 [CITATION.cff](CITATION.cff)。

```bibtex
@misc{group07wongrepro2026,
  author       = {Jiang, Zhuorui and Guo, Jiaxi and Zhao, Yihong},
  title        = {Reproduction of Wong et al. (2024): explainable deep learning for antibiotic discovery},
  year         = {2026},
  howpublished = {\url{https://github.com/Totheinfinity66y/wong2024-antibiotic-repro}},
  note         = {Machine Learning course, Group 07, Shanghai Jiao Tong University}
}
```

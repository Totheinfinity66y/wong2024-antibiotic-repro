# 分子性质预测中的骨架外推与候选选择

> 机器学习课程第三次作业 · 第 07 组
> 蒋卓睿 · 郭佳熹 · 赵一鸿

[跨任务研究](supplement.md) · [统一实验主表](results/unified/summary.csv) · [Wong 复现](report.md) · [CPU 溶解度复现](solubility_cpu/report.md) · [数据索引](数据与结果说明.md)

**在相同筛选预算下，一份名单能命中多少活性分子，又能覆盖多少种骨架？** 本组用 Wong 等公开的金黄色葡萄球菌活性数据评价排序和名单，用组员的 500 行水溶解度样例检验换成骨架留出后回归误差的变化。

## 三组实验与数据入口

| 研究 | 样本与重复单位 | 可以回答的问题 |
|---|---|---|
| [CPU 溶解度 A–D](solubility_cpu/README.md) | 500 行。固定种子 42 比较训练预算，另做六份留出，每份各训练一次图模型和森林 | 增加训练轮次会怎样改变同集排名？骨架留出是否也会影响回归？ |
| [原版 E0–E3](report.md) | 核验官方计算示例。E2 用三份分层随机划分和一份固定骨架划分 | 在固定测试集上，不同方法会选出相同的分子吗？ |
| [原始预测复核](results/legacy_rows.csv) | 18 份既有预测，逐一对齐测试标签 | 命中的活性分子覆盖多少个非空骨架？名单差异是否超过同一模型重训的变化？ |
| [统一协议](supplement.md) | 每项任务各三份随机、三份骨架留出。每份数据、每种模型各训练三次 | 更换数据划分和重新训练分别引入多大波动？控制阳性数与阳性率后还观察到多少差异？ |

跨任务比较采用下方的**统一协议**。复现原作业时按各自报告读取原版分数。同一份测试数据上的单次训练、三次训练均值和三成员集成分别列出。

## 统一协议结果

[108 次拟合已全部完成](results/unified/status.csv)。抗菌任务 72 次，溶解度任务 36 次。两项任务分别拟合，使用相同的分组算法。下表采用完整训练集，每份留出先平均三次单模型结果，再对三份划分等权平均。

| 抗菌模型 | 随机 AP | 骨架 AP | 随机 / 骨架的前 50 名阳性数 | 随机 / 骨架的活性骨架数 |
|---|---:|---:|---:|---:|
| D-MPNN | 0.4160 | 0.3345 | 23.44 / 19.00 | 21.67 / 11.00 |
| Morgan+RF | 0.4054 | 0.2882 | 22.33 / 18.89 | 21.33 / 9.78 |

**同样的命中数，名单可以很不同。** 骨架留出下，两种模型平均命中约 19 个阳性，前 50 名中平均只有 19.78 个分子重复入选。图模型的平均 AP 更高，但三份骨架测试中只有两份 AP 高于森林。种子 21 对平均差异的贡献最大。森林第 50 名的并列处理足以改变两者按命中数的排名。

**结构覆盖的下降幅度超过命中数。** 从随机留出换到骨架留出，图模型和森林的活性骨架数分别减少约 49% 和 54%。水溶解度任务中，D-MPNN 的 RMSE 从 0.6926 升至 0.8444，森林从 1.5203 升至 1.6433。

[补充研究](supplement.md)还报告了 3,023 个共同测试分子的对照、训练正负例数配平、测试阳性率标准化和三成员集成。三份留出共享同一数据来源，均值与波动用于描述本次实验。

![前 50 名中实际与等命中数下的预期骨架覆盖](figures/fig6_active_coverage.svg)

图中实心点为命中阳性中的不同非空骨架数。空心圈为在同一测试集中随机抽取相同数量阳性时的期望。在三份骨架留出中，两种模型的实际覆盖均低于各自的参照。

## 组员 CPU 复现与统一实验的对照

使用同一份 [500 行溶解度样例](solubility_cpu/data/regression.csv)。组员实验 D 与统一实验的六份划分逐行相同，18 组训练、验证和测试行号摘要全部匹配。下表比较各自的单模型 RMSE，数值越低越好。

| 模型 | CPU 随机 | 统一随机 | CPU 骨架 | 统一骨架 |
|---|---:|---:|---:|---:|
| D-MPNN | 0.6915 | 0.6926 | 0.8389 | 0.8444 |
| Morgan+RF | 1.5096 | 1.5203 | 1.6415 | 1.6433 |

[逐划分对照](results/solubility_comparison.csv)保留两版的 RMSE、MAE 及差值。CPU 复现中划分种子也用于训练。统一实验在每份划分上各训练三次。D-MPNN 的实现和软件版本也有差异，无法将差值单独归因于硬件。

[组员实验 A–C](solubility_cpu/runs/paired_scores.csv)单独使用种子 42。在同一批 50 条测试记录上，5 轮 D-MPNN 的 RMSE 为 1.4735，森林为 1.3593。训练预算增加到 50 轮后，验证集选中的第 33 轮为 0.7032。这组对照不进入实验 D 的平均值。

[CPU 运行与核验](solubility_cpu/README.md) · [实验 D 逐次结果](solubility_cpu/runs/split_study/scores.csv) · [跨种子汇总](solubility_cpu/runs/split_study/summary.csv) · [统一实验指南](unified/README.md)

## 论文

Wong, F., Zheng, E.J., Valeri, J.A. et al. **Discovery of a structural class of antibiotics with explainable deep learning.** *Nature* **626**, 177–185 (2024).

- DOI: <https://doi.org/10.1038/s41586-023-06887-8>
- Nature 页面（需订阅）: <https://www.nature.com/articles/s41586-023-06887-8>
- PMC 免费全文: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10866013/>
- 仓库内 PDF: [`paper/Wong-2024-antibiotics-deep-learning.pdf`](paper/Wong-2024-antibiotics-deep-learning.pdf)（46 页，MIT DSpace 作者稿）

关于 PDF：该文为绿色开放获取，Nature 页面本身需订阅；仓库内的 PDF 取自 MIT DSpace（handle `1721.1/153216`，页面标注 CC BY-NC-SA）。它是第三方作品，**不在本仓库的 MIT / CC BY 许可范围内**，版权归原作者与出版方；这里仅用于学术阅读与复现对照。

原始资源：

| 资源 | 地址 | 用途 |
|---|---|---|
| 论文代码 | <https://github.com/felixjwong/antibioticsai>（MIT） | 官方 checkpoint、示例数据、筛选 notebook |
| 数据归档 | <https://doi.org/10.5281/zenodo.10095879> | `working_example`、`notebooks`、12M 预测 |
| Nature Protocols 教程 | <https://github.com/felixjwong/protocol> | 小规模端到端工作示例 |

## 原版复现范围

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

### 图

![图 1 · 复现与受控实验流程](figures/fig1_pipeline.png)

![图 2 · 数据与划分](figures/fig2_data_and_splits.png)

![图 3 · 随机与骨架划分下的 PR 曲线](figures/fig3_pr_curves.png)

![图 4 · 富集与 top-k 重叠](figures/fig4_enrichment_overlap.png)

![图 5 · rationale 高亮与骨架聚类](figures/fig5_rationales.png)

## 如何复现

从仓库根目录运行下面的命令即可交叉核对原版 E2、组员 CPU 实验和统一实验的公开表格。只需要 NumPy 和 pandas，不涉及训练。

```bash
python -m unittest discover -s tests -p "test_published.py" -v
```

三个训练环境分别对应 Wong 的 Chemprop v1、[组员 CPU 复现](solubility_cpu/README.md)的 Chemprop 2.3.1、[统一协议](unified/README.md)的 Chemprop 2.2.1 特征编码和 PyTorch 实现。建议分开安装。统一实验公开逐条预测、划分和拟合记录。组员 CPU 复现另附 8 份最佳权重。

### 直接核验已保存的计算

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

以下命令只用于原始 E0–E3。原版代码见 [code](code/README.md)，对应图表见 [figures](figures/) 和 [results](results/)。

### 1. 环境

论文的 Chemprop v1 对版本敏感：**torch 必须 ≤ 2.5**（≥2.6 的 `torch.load(weights_only=True)` 会拒绝旧 checkpoint）；RDKit 固定 2023.09.x 以匹配 `rdkit_2d_normalized`。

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

解压后核对：`train.csv` 39,312 行 / 512 active；`test.csv` 283 行；`hits.csv` 3,646 行；`rationales.csv` 186 行；`antibiotic_staph/` 20 个 checkpoint。

### 3. 指向本机路径

`code/config.py` 里的 `CACHE` 与 `PYTHON` 是作者本机路径。运行前改成你的路径：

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

## 外推边界

未在本地重新推理 1,200 万分子的全库。本文复核已发布的候选过滤计数，另在有标签的留出数据上评价排序。三个成员的集成与论文十模型评价及二十模型筛选的规模均不同。溶解度使用 500 行教学样例。水溶解度和抗菌活性的指标量纲不同，仅比较各自任务内部的变化。

## 数据、代码与许可

| 内容 | 许可 |
|---|---|
| 本仓库代码（`code/`、`unified/`、`solubility_cpu/`、`tests/` 下的脚本） | MIT，见 [`LICENSE`](LICENSE) |
| 报告、图、结果整理（`report.md`、`supplement.md`、`figures/`、`数据与结果说明.md`） | CC BY 4.0，见 [`LICENSE-REPORT.md`](LICENSE-REPORT.md) |
| [溶解度示例数据](https://github.com/chemprop/chemprop/blob/v2.3.1/tests/data/regression.csv) | Chemprop v2.3.1 示例，沿用上游来源及使用条件 |
| Wong 原始数据、官方 checkpoint、官方 notebook | 归 Wong et al. / Zenodo 原条目所有；代码为 MIT，数据使用请遵循原条目说明 |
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

本仓库：

```bibtex
@misc{group07wongrepro2026,
  author       = {Jiang, Zhuorui and Guo, Jiaxi and Zhao, Yihong},
  title        = {Reproduction of Wong et al. (2024): explainable deep learning for antibiotic discovery},
  year         = {2026},
  howpublished = {\url{https://github.com/Totheinfinity66y/wong2024-antibiotic-repro}},
  note         = {Machine Learning course, Group 07, Shanghai Jiao Tong University}
}
```

# 可解释深度学习发现结构新颖的抗生素：Wong et al. (2024) 本地复现

> 机器学习课程第三次作业 · 第 07 组
> 蒋卓睿 524731910013 · 郭佳熹 524080910034 · 赵一鸿 525080910045

[论文](https://doi.org/10.1038/s41586-023-06887-8) ·
[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10866013/) ·
[仓库内 PDF](paper/Wong-2024-antibiotics-deep-learning.pdf) ·
[完整报告](report.md) ·
[数据与结果说明](数据与结果说明.md)

---

## 这个仓库是什么

本仓库复现 Wong et al., *Nature* 626, 177–185 (2024) 的 D-MPNN 抗生素发现流程，并回答我们第二次作业综述结尾提出的一个可检验问题：

> 在同一批抗 *S. aureus* 化合物上，随机划分与 Bemis–Murcko 骨架划分会怎样改变 D-MPNN 相对 Morgan 指纹随机森林的 PR-AUC，以及“固定实验预算下入选的分子集合”？

仓库包含：完整中文报告、数据与结果说明、5 张结果图、可复现代码、关键小数据与结果文件，以及论文作者稿 PDF。

**一句话结论**：官方发布物可以逐位复现；但在完全相同的折上，单模型 D-MPNN 的随机划分 PR-AUC（0.335 ± 0.113）**没有超过** Morgan+RF（0.367 ± 0.058）；骨架划分让所有模型大幅下降（0.157 / 0.187 / 0.189）；两个模型 top-50 入选集合的 Jaccard 只有 **0.19**——划分方式改变性能估计，模型选择改变“下一轮测哪些分子”。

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

## 科学问题

第二次作业的英文综述讨论了“基准分数是否能迁移到新骨架”。本复现把它变成一个受控实验：

1. **忠实复现**：官方 20 个 checkpoint 能否复现论文示例的预测分数 **0.409**、MCTS rationale 分数 **0.138**，以及筛选计数 **3,646 → 1,261 → 186**？
2. **受控比较**：在完全相同的数据折上，D-MPNN 与 Morgan 指纹随机森林的 PR-AUC 差距是多少？
3. **划分敏感性**：把随机划分换成 Bemis–Murcko 骨架划分后，这个差距还在吗？
4. **决策后果**：两个模型在 top-k 预算下会选出同一批分子吗？

## 数据与方法

### 数据

| 数据 | 规模 | 说明 |
|---|---:|---|
| 训练集 `train.csv` | 39,312 行，512 active（1.30%） | 抗 *S. aureus* 活性二分类 |
| 清洗后 | 39,124 行，505 active | 去掉 188 个重复结构、2 个标签冲突 |
| 待测集 `test.csv` | 283 行 | 只有 SMILES，**没有随包发布标签** |
| 虚拟筛选库 | 12,076,365 | 本仓库不本地重推理，使用官方逐块预测 |
| 官方筛选结果 | 3,646 hits → 1,261 过滤后 → 186 rationales | 用于 E0 门槛 |

### 模型

- **D-MPNN**：Chemprop v1，commit [`9c8ff407`](https://github.com/chemprop/chemprop/commit/9c8ff4074bd89b93f43a21adc49b458b0cab9e7f)；`depth=5`、`hidden_size=1600`、`ffn_num_layers=3`、`dropout=0.35`；`rdkit_2d_normalized` 特征、`--no_features_scaling`；`--metric prc-auc`；30 epochs、batch 50。
- **基线**：Morgan 指纹（radius 2，2048 bits）+ `RandomForestClassifier(n_estimators=500, class_weight='balanced')`；另加 Morgan + RDKit 2D 描述符的敏感性分析。
- **集成规模**：本复现每个折训练 **1 个** D-MPNN。论文的 AUPRC 对照是 **10 模型集成**；最终 12M 筛选使用 **20 个 checkpoint**。三者不能混为一谈。

### 划分

| 划分 | 做法 | train / val / test active |
|---|---|---|
| 随机 | 按标签分层 80/10/10，种子 42/43/44 | 404 / 50 / 51（test 阳性率 1.30%） |
| 骨架 | Bemis–Murcko scaffold 分组，按组大小贪心分配 80/10/10 | 196 / 154 / 155（test 阳性率 3.96%） |

骨架划分保证 train 与 test 的 scaffold 完全不重叠；本次三个种子都无需启用 active 保护。代价是 train 只剩 196 个 active（0.63%），模型见到的正例约为随机划分的一半——这一点在比较时必须记住。

### 评估

- 主指标：PR-AUC（`average_precision_score`），报告 3 个种子的 mean ± SD；报告中另给 1,000 次 bootstrap 95% CI。
- 辅助：ROC-AUC、EF@5%、EF@10%、top-50 命中率、top-50 唯一骨架数。
- 决策后果：D-MPNN 与 Morgan+RF 的 top-50 Jaccard 重叠。
- 可复现性：固定种子重跑 `random_42`，比较逐行预测、PR-AUC、Spearman 与 top-50 Jaccard（G8）。

### 四个实验

| 实验 | 内容 |
|---|---|
| **E0** | 官方 checkpoint 推理与筛选管线复现（0.409162 / 0.138 / 3,646→2,209→1,346→1,261；186 条 rationales） |
| **E1** | 20 checkpoint 集成对 283 个待测化合物的预测分布、top-20、骨架与已知抗生素药效团分析 |
| **E2** | 随机 vs 骨架 × 3 种子 × {D-MPNN, Morgan+RF, Morgan+RDKit2D+RF} 的受控重训练与评估 |
| **E3** | 对 top-20 中 8 个分子跑 MCTS rationale（单 checkpoint、`rollout=50`、每个 300 s；7 个成功） |

## 主要结果

### E0：官方发布物三关全部通过

| 门槛 | 论文/官方值 | 本机结果 | 判定 |
|---|---|---|---|
| 示例化合物预测 | 0.409 ± 0.005 | **0.409162**（20 checkpoint 集成） | 通过 |
| MCTS rationale | 字符串一致，0.138 ± 0.005 | `O=C(N[CH3:1])c1nnn(-c2ccc(F)=c(Cl)c2)[cH:1]1`，**0.138** | 通过 |
| 筛选计数 | 3,646 → 1,261 → 186 | 3,646 → 2,209 → 1,346 → **1,261**；186 条 rationales | 通过 |

预测分数逐位对上，说明 RDKit/descriptastorus 特征、checkpoint 与推理链路一致；因此后续 E2 的差异不能简单归因于“环境装错了”。

### E2：受控比较（3 个种子，每格 3 个独立训练）

| 划分 | 模型 | PR-AUC | ROC-AUC | EF@5% | EF@10% | top-50 命中率 |
|---|---|---:|---:|---:|---:|---:|
| random | D-MPNN | 0.335 ± 0.113 | 0.939 ± 0.016 | 13.7 ± 1.2 | 8.24 ± 0.39 | 0.353 ± 0.070 |
| random | Morgan+RF | **0.367 ± 0.058** | 0.928 ± 0.011 | 13.8 ± 1.5 | 8.18 ± 0.60 | 0.393 ± 0.070 |
| random | Morgan+RDKit2D+RF | **0.383 ± 0.079** | 0.946 ± 0.005 | 15.3 ± 0.8 | 8.70 ± 0.23 | 0.433 ± 0.050 |
| scaffold | D-MPNN | 0.157 ± 0.016 | 0.733 ± 0.023 | 4.38 ± 0.56 | 3.49 ± 0.36 | 0.353 ± 0.050 |
| scaffold | Morgan+RF | 0.187 ± 0.006 | 0.750 ± 0.009 | 4.98 ± 0.71 | 3.87 ± 0.19 | 0.447 ± 0.012 |
| scaffold | Morgan+RDKit2D+RF | 0.189 ± 0.004 | 0.782 ± 0.003 | 5.19 ± 0.30 | 3.55 ± 0.13 | 0.407 ± 0.012 |

**四点观察**：

1. **随机划分下 D-MPNN 没有超过指纹基线。** 单模型 D-MPNN 0.335，低于 Morgan+RF 0.367 与 Morgan+RDKit2D+RF 0.383；三个种子为 0.423 / 0.207 / 0.375，方差远大于 RF。论文的 0.364 是 10 模型集成，本实验只有 1 个模型，差异方向与“集成降低方差”一致，但不能用本实验直接证明。
2. **骨架划分让所有模型明显变差。** PR-AUC 降到 0.157 / 0.187 / 0.189，相对下降 53% / 49% / 51%；D-MPNN 掉得最多。
3. **模型选择会改变实验清单。** 随机划分下 D-MPNN 与 Morgan+RF 的 top-50 Jaccard 只有 **0.189**（三个种子 0.266 / 0.124 / 0.176）；骨架划分下为 0.299。PR-AUC 接近，不代表会选出同一批分子。
4. **骨架划分下仍有早期富集。** test 阳性率 3.96%，top-50 中仍有 35%–45% 为 active（EF@5% 约 4.4–5.2）。失效的是全局排序，不是“挑出最有希望的少数”。

### E1 与 E3：预测分布与解释

- 283 个待测化合物的集成预测均值 **0.2527**、中位数 0.2325；**3.89%** 的预测 > 0.5。
- top-20 中 **6 个（30%）** 匹配 β-内酰胺或喹诺酮 SMARTS，而全 283 个中只有 **2.12%**；top-20 含 **19 个**不同 Murcko 骨架。
- E3 的 8 个分子中 7 个得到 rationale，中位预测分数 0.7435、中位 rationale 分数 0.178，涉及 4 个不同骨架。

### G8：同折重跑逐位一致

`random_42` 重跑后：3,913 行预测逐位相同，PR-AUC **0.423 → 0.423**，Spearman **1.0**，top-50 Jaccard **1.0**。表中的差异不是运行噪声。

### 图

![图 1 · 复现与受控实验流程](figures/fig1_pipeline.png)

![图 2 · 数据与划分](figures/fig2_data_and_splits.png)

![图 3 · 随机与骨架划分下的 PR 曲线](figures/fig3_pr_curves.png)

![图 4 · 富集与 top-k 重叠](figures/fig4_enrichment_overlap.png)

![图 5 · rationale 高亮与骨架聚类](figures/fig5_rationales.png)

## 仓库结构

```text
.
├── README.md
├── report.md                     # 完整中文报告（作业主体）
├── 数据与结果说明.md              # 每个数字对应的结果文件与核对方法
├── figures/                      # 5 张 300 dpi 结果图
├── code/                         # 19 个脚本 + 运行说明
├── data/                         # 清洗后数据、特征样例、划分统计（小文件）
├── results/                      # 门槛、指标、预测、rationale 等结果
└── paper/                        # 论文作者稿 PDF（第三方，见许可说明）
```

`data/clean_train.csv`（3.1 MB）与 `results/` 足以重算报告中的表；`data/features/`、`data/splits/*.csv`、`runs/` 等大文件未纳入仓库，可用 `code/01_prepare_data.py` 与 `code/02_make_splits.py` 重建。

## 如何复现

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

## 限制（必须与结果一起读）

- **283 个待测化合物没有本地标签**：只能报告预测分布，不能重算论文的总体命中率。论文正文可核对的是 G1–G5 相关 9 个采购命中中 4 个（44%）MIC ≤ 32 µg/mL。
- **12M 库未本地推理**：直接使用官方逐块预测；验证的是下游筛选，不是 12M 推理本身。
- **集成规模缩水**：论文 AUPRC 对照为 10 模型集成，最终筛选为 20 checkpoint；本复现为 1 个模型。绝对数值不能直接横比。
- **只有 3 个种子**：报告 mean ± SD，不做显著性检验。
- **单一数据集、单一靶点**：只针对抗 *S. aureus* 的 39,312 个化合物，不能外推到其他菌株或毒性终点。
- **骨架划分的代价**：train 只剩 196 个 active（0.63%），同时影响 D-MPNN 与 RF；这是划分本身的性质，不是某个模型的缺陷。
- **rationale 不是机制证据**：MCTS 输出依赖模型与搜索参数（单 checkpoint、`rollout=50`），且只覆盖 top-20 中可搜索的 8 个。

## 数据、代码与许可

| 内容 | 许可 |
|---|---|
| 本仓库代码（`code/`） | MIT，见 [`LICENSE`](LICENSE) |
| 报告、图、结果整理（`report.md`、`figures/`、`数据与结果说明.md`） | CC BY 4.0，见 [`LICENSE-REPORT.md`](LICENSE-REPORT.md) |
| 原始数据、官方 checkpoint、官方 notebook | 归 Wong et al. / Zenodo 原条目所有；代码为 MIT，数据使用请遵循原条目说明 |
| `paper/` 中的 PDF | 第三方作者稿（MIT DSpace，CC BY-NC-SA）；**不在本仓库许可范围内** |

如果复用本仓库的代码或结果，请同时引用原论文与本仓库（见下）。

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

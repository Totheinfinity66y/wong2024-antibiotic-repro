# 第三次作业 · 复现 Wong et al. 2024：可解释 GNN 抗生素发现，并检验随机 / 骨架划分

**课程**：机器学习　　**组别**：第 07 组　　**日期**：2026-12-14

**成员与学号**：蒋卓睿 524731910013 · 郭佳熹 524080910034 · 赵一鸿 525080910045

---

## 摘要

第二次作业的综述在结尾提出一个可检验问题：对同一个抗菌活性数据集，D-MPNN 在随机划分与 Bemis–Murcko 骨架划分下的评估结果相差多少？本报告延续该问题，复现 Wong et al. (2024, *Nature*) 的公开数据、代码与 20 个官方 checkpoint，并在此基础上做受控重训练：

1. **官方发布物复现**：20 模型集成对论文示例化合物给出 0.409 的预测；MCTS 给出 0.138 的 rationale 分数；筛选管线复现 3,646 → 1,261 → 186 的计数。
2. **受控对照**：在 39,312 个抗 *S. aureus* 化合物上，用完全相同的训练 / 验证 / 测试折，分别训练 Chemprop D-MPNN 与 Morgan 指纹随机森林；随机划分与骨架划分各 3 个种子。
3. **预算视角**：比较 PR-AUC、EF@5%、EF@10%、top-50 命中率，以及两种模型 top-k 分子集合的重叠。

**主要结论**：官方发布物三关全部复现；在完全相同的折上，单模型 D-MPNN 的随机划分 PR-AUC 为 0.335 ± 0.113，并不优于 Morgan+RF（0.367 ± 0.058）；骨架划分下两者分别降到 0.157 与 0.187，且两个模型的 top-50 入选集合 Jaccard 只有 0.19——**划分方式改变性能，模型选择改变"下一轮做什么"**。固定种子重跑同一折得到逐位相同的 3,913 行预测，说明表中的差异不是运行噪声。所有结论仅针对本报告实际运行的、集成规模小于论文的设置（详见第 6 节）。

---

## 1. 论文与目标

### 1.1 两篇论文及各自的作用

| 编号 | 论文 | 在本复现中的角色 |
| --- | --- | --- |
| [3] | Yang K, Swanson K, Jin W, et al. *Analyzing Learned Molecular Representations for Property Prediction.* J Chem Inf Model. 2019;59(8):3370–3388. | D-MPNN 方法本身：有向消息传递、原子/键特征、`rdkit_2d` 辅助特征 |
| [4] | Wong F, Zheng EJ, Valeri JA, et al. *Discovery of a structural class of antibiotics with explainable deep learning.* Nature. 2024;626:177–185. | 应用案例与全部复现对象：数据、20 个 checkpoint、筛选管线、MCTS rationale |
| [5] | Jin W, Barzilay R, Jaakkola T. *Multi-Objective Molecule Generation using Interpretable Substructures.* ICML 2020. | rationale 的 MCTS 搜索思想来源 |

论文 [4] 研究的问题：从 12,076,365 个市售 / 内部化合物中，用 D-MPNN 预测抗 *S. aureus* 活性，再结合细胞毒性预测、MCTS 子结构解释与湿实验，发现一个新的结构类别（G1–G5）。其计算流程是“预测 → 过滤 → 解释 → 实验”，本报告复现前三步中的可计算部分。

### 1.2 综述提出的问题

综述第 6 节写道：

> “how much do evaluation results differ between random and scaffold splits for D-MPNNs trained on the same antibacterial activity dataset? … compare PR-AUC across the two splitting strategies and report the proportion of active compounds in each test set.”

并且强调：**“Simply repartitioning data already seen by a single trained model would not provide a valid comparison.”** 因此本报告不是把官方模型换一个测试集，而是**对每个划分独立重新训练**，GNN 与 RF 使用同一折。

### 1.3 本报告要回答的三个层次

| 层次 | 问题 | 对应实验 |
| --- | --- | --- |
| 复现门槛 | 官方发布物能否在本地复现到论文示例数值？ | E0（0.409 / 0.138 / 3,646→1,261→186） |
| 忠实复现 | 用官方 20 个 checkpoint 跑 283 个待测化合物，预测分布与 top-20 是什么？ | E1 |
| 综述的后续实验 | 随机 vs 骨架划分下，GNN 相对 Morgan-RF 的优势是否存在、是否改变入选集合？ | E2（核心） |

**明确不做**：湿实验；12M 化合物的本地重推理（直接使用官方已发布的逐块预测）；20 模型全量重训练；G1–G5 的化学合成与机制验证。

报告第 1–5 节依次对应作业的五个问题：论文与目标、数据与输入、模型与输出、实验运行方式、结果与讨论。


---

## 2. 数据从哪里来，怎样变成模型输入

### 2.1 数据来源与规模

全部来自论文 [4] 的公开归档：

- 代码：<https://github.com/felixjwong/antibioticsai>（MIT）
- 数据与 notebook：Zenodo <https://doi.org/10.5281/zenodo.10095879>

| 文件 | 行数 | 标签 | 用途 |
| --- | --- | --- | --- |
| `working_example/train.csv` | 39,312 | `ACTIVITY ∈ {0,1}`，512 个 1（1.30%） | 训练 / 划分 |
| `working_example/test.csv` | 283 | 无标签 | 论文的实验验证集；本报告只做预测分布 |
| `notebooks/hits.csv` | 3,646 | 预测分数（`ANTIBIOTIC_ACTIVITY`） | 筛选管线的入口 |
| `notebooks/rationales.csv` | 186 | rationale SMILES | 论文的结构聚类输入 |
| `final_checkpoints/antibiotic_staph/model_1..20.pt` | 20 × ~44 MB | — | 官方集成 |

**一个样本代表什么**：一个化合物，表示为 SMILES 字符串；标签 1 = 在论文的 *S. aureus* 生长抑制实验中判定为 active，0 = inactive。训练集的正类比例只有 1.30%，所以 PR-AUC 比 ROC-AUC 更能反映实际筛选价值。

### 2.2 清洗

`01_prepare_data.py` 按以下顺序处理：

1. 用 RDKit `MolFromSmiles` 解析每条 SMILES；无法解析的样本记录并排除。
2. 用 `MolToSmiles` 生成规范 SMILES（保留立体化学）。
3. 以规范 SMILES 去重；同一结构标签冲突时保留 active 的一行并记录冲突数（避免“同分子不同标签”污染训练）。
4. 输出 `data/clean_train.csv`、`data/clean_test.csv`、`data/data_stats.json`。

实际统计（`data/data_stats.json`）：

| 项目 | 数值 |
| --- | --- |
| 原始训练行数 | 39,312 |
| active | 512（1.30%） |
| 无法解析 | 0 |
| 重复结构删除 | 188（另发现 2 个结构存在标签冲突） |
| 清洗后训练行数 | 39,124 |
| 清洗后 active | 505（1.29%） |
| 待测化合物 | 283 |

> 去重只删除完全相同的规范结构，不改变分子集合的化学多样性；若不删，随机划分可能把同一分子分到训练与测试两侧，制造虚假的高分。

### 2.3 一个样本怎样变成模型输入

以 `data/sample_features.json` 中记录的一个 active 分子为例：

- **原子特征**（D-MPNN 输入）：原子序数、总度、形式电荷、手性标签、连接氢数、杂化类型（均为 one-hot）、是否芳香、原子质量（×0.01），共 **133 维**。
- **键特征**：键类型（单/双/三/芳香）、是否共轭、是否在环、立体化学，共 14 维；Chemprop 把“入原子特征 + 键特征”拼接成 147 维的边输入。
- **`rdkit_2d_normalized` 辅助特征**：由 descriptastorus 计算的约 200 维 2D 描述符，按 checkpoint 中保存的均值/方差标准化，拼接到分子级表示后送入前馈网络。论文使用了这一辅助特征，因此推理时必须带 `--features_generator rdkit_2d_normalized --no_features_scaling`。

| 项目 | 数值 |
| --- | --- |
| SMILES | `Nc1nnc(-c2ccc([N+](=O)[O-])o2)o1` |
| 原子数 / 键数 | 14 / 15 |
| 原子特征维度 | 133 |
| 边输入维度（原子+键） | 147 |
| `rdkit_2d_normalized` 维度 | 200 |
| 分子量 | 196.12 |

该分子是训练集中的一个 active（`ACTIVITY=1`）。它的 14 个原子各对应一个 133 维向量；15 条化学键各对应两条有向边（`v→w` 与 `w→v`），每条边的输入是 147 维；此外整个分子再附加 200 维 RDKit 2D 描述符。

### 2.4 划分

`02_make_splits.py` 生成两族划分：每折测试集均为 3,913 行；随机折与骨架折的训练及验证大小各相差一行，样本构成也不同：

- **随机划分**：按 `ACTIVITY` 分层，80/10/10，种子 42/43/44。
- **骨架划分**：对每个分子计算 Bemis–Murcko 骨架（`MurckoScaffoldSmiles`，不含手性）；按骨架分组，组内分子数降序贪心分配，先填训练至 80%，再验证至 90%，其余为测试。骨架之间不共享，因此训练与测试的骨架重叠严格为 0。
- **active 保护**：若骨架划分后验证集 active < 10 或测试集 active < 20，则从训练集中移出“最小的、含 active 的骨架组”到对应折，直到满足下限；每次移动记录在 `splits.json` 中，并在报告中披露。移动以整组为单位，不破坏骨架隔离。

`data/splits/splits.json` 记录每一折的：

| 字段 | 含义 |
| --- | --- |
| `train/val/test.rows` | 行数 |
| `train/val/test.actives` | active 数 |
| `train/val/test.active_fraction` | 阳性率（随机基线） |
| `scaffold_overlap_train_test` | 训练–测试划分键的重叠数（骨架划分为 0） |
| `unique_scaffolds` | 全数据的划分键数（无环分子用 SMILES 作键，因此不同于 §5.5 的原始 Murcko 分组数） |
| `moved_scaffold_groups` | 为保护 active 而移动的骨架组 |

---

## 3. 模型如何从输入得到输出

### 3.1 D-MPNN（Yang et al. 2019；Chemprop v1）

分子被表示为有向键图。设原子 $v$ 的初始特征为 $x_v$，键 $v\to w$ 的特征为 $e_{vw}$，隐藏状态 $h_{vw}^t$ 表示“沿 $v\to w$ 方向传递的消息”：

$$
h_{vw}^{0} = \tau\left(W_i [x_v, e_{vw}]\right)
$$

$$
m_{vw}^{t+1} = \sum_{u \in N(v)\setminus\{w\}} h_{uv}^{t}
$$

$$
h_{vw}^{t+1} = \tau\left(h_{vw}^{0} + W_h\, m_{vw}^{t+1}\right)
$$

其中 $\tau$ 为 ReLU。与普通 MPNN 不同，D-MPNN 的消息沿**键**而不是原子更新，避免了“把刚收到的消息原样发回”的虚假循环。经过 $T$ 步（论文 `depth=5`）后聚合到原子：

$$
h_v = \tau\left(W_o \left[x_v, \sum_{u\in N(v)} h_{uv}^{T}\right]\right)
$$

分子级表示对原子表示取平均（Chemprop v1 默认 `aggregation=mean`），再与 `rdkit_2d_normalized` 特征拼接，送入 3 层前馈网络（`ffn_num_layers=3`，`hidden_size=1600`，`dropout=0.35`）。分类输出经过 sigmoid：

$$
\hat{y} = \sigma\left(\mathrm{FFN}([h_{\text{mol}}, f_{\text{rdkit2d}}])\right) \in (0,1)
$$

**集成**：20 个 checkpoint 的 $\hat{y}$ 取算术平均。本报告本地重训练时集成规模为 1，并在结果中注明，不假装等同于论文的 20。

损失函数为二元交叉熵；论文超参数（`hyperparameters.json`）：`depth=5, dropout=0.35, ffn_num_layers=3, hidden_size=1600`。

### 3.2 Morgan 指纹 + 随机森林（基线）

- 特征：Morgan 指纹，半径 2，2048 bit（ECFP4 近似），每个分子得到 2048 维 0/1 向量。
- 模型：`RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed)`。
- 输出：`predict_proba[:,1]`，即 active 概率。
- 敏感性分析：Morgan + `rdkit_2d_normalized` 描述符拼接后再训练同规格 RF。

这一基线的意义是：**如果 D-MPNN 的优势只是“用了更多特征 / 更大模型”，那么在相同折上，固定指纹 + 强树模型应当给出接近的排序**。差别才归因于表示学习。

### 3.3 MCTS rationale（Jin et al. 2020；Chemprop `interpret`）

给定训练好的模型和一个分子，MCTS 在“原子子集”空间中搜索一个子结构，使该子结构单独输入模型时的预测尽量接近原分子的预测：

- 搜索参数：`rollout=200, c_puct=10.0, max_atoms=20, min_atoms=8, prop_delta=0.1`（rollout 取 200 的理由见 §4.2）。
- 输出：一个带原子映射标记的 SMILES 及该子结构的预测分数。
- 解释边界：rationale 是“相对于该模型、该搜索参数”的解释，**不证明**该子结构是真实药效团或作用机制。

### 3.4 评估指标

| 指标 | 定义 | 含义 |
| --- | --- | --- |
| PR-AUC | `average_precision_score` | 主指标；正类稀少时比 ROC-AUC 敏感 |
| ROC-AUC | `roc_auc_score` | 辅助 |
| EF@k% | 取分数最高的 k% 分子，命中率 / 全测试集阳性率 | 固定实验预算下的富集倍数 |
| top-50 hit rate | 前 50 个分子中 active 比例 | 小批量湿实验的直接收益 |
| Jaccard(top-k GNN, top-k RF) | 两个集合的交集 / 并集 | 模型选择是否改变“下一轮做什么” |
| scaffold 数（top-50） | top-50 中不同 Murcko 骨架数 | 结构多样性 |
| 已知抗生素 SMARTS 比例 | β-内酰胺 / 喹诺酮模板匹配比例 | 是否只是重现已知类别 |

PR-AUC 的 95% 置信区间由 1,000 次 bootstrap 重采样得到；种子间只报告 mean ± SD，**不把 n=3 的差异写成显著性结论**。

---

## 4. 本组怎样运行实验

![图 1 · 复现流程](figures/fig1_pipeline.png)

**图 1**　两类实验共用同一套数据与评估口径：上半部分 E2 用同一折重训练 D-MPNN 与 Morgan-FP+RF；下半部分 E0/E1 复现官方发布物（20 个 checkpoint、筛选管线、MCTS rationale）。

### 4.1 环境

独立 Conda 环境 `wong-repro`（Python 3.10），避免污染已有的 `torch` / `local_vina` 环境：

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| PyTorch | 2.0.1+cu118 | 必须 ≤ 2.5；≥2.6 的 `torch.load(weights_only=True)` 默认值会拒绝 Chemprop v1 checkpoint |
| RDKit | 2023.09.6 | 固定小版本以匹配 `rdkit_2d_normalized` 的描述符定义 |
| Chemprop | v1，commit `9c8ff407` | 从 GitHub 源码归档安装（官方 commit） |
| descriptastorus | 2.8.0（PyPI；论文用 GitHub 版） | `rdkit_2d_normalized` 依赖 |
| GPU | RTX 3080 Ti Laptop, 16 GB | 驱动 610.91 |
| CPU / RAM | i7-12800HX / 32 GB | — |

`00_env_check.py` 记录版本并跑一次单模型前向；`logs/env.txt` 保存输出。

### 4.2 E0：官方发布物三关

```bash
chemprop_predict --test_path working_example/hit.csv \
  --checkpoint_dir antibiotic_staph --preds_path results/hit_pred.csv \
  --features_generator rdkit_2d_normalized --no_features_scaling

chemprop_interpret --data_path working_example/hit.csv \
  --checkpoint_dir antibiotic_staph --property_id 1 \
  --features_generator rdkit_2d_normalized --no_features_scaling \
  --rollout 200 --c_puct 10.0 --max_atoms 20 --min_atoms 8 --prop_delta 0.1
```

注意两点。第一，`InterpretArgs.prop_delta` 的 Chemprop 默认值是 0.5，必须在命令行显式传 `--prop_delta 0.1`：`interpret()` 只在 `score > prop_delta` 时启动 MCTS，而 0.409 的分子低于 0.5，否则根本不会搜索。第二，搜索次数经实测确定：`--rollout 10`（计划文档记录的设置）在本机 **13 秒内返回空 rationale**，说明 10 次 rollout 不足以把分子削减到 ≤20 个重原子且子结构分数 ≥0.1 的区域；改为 `--rollout 200` 后 40 秒即返回计划预期的子结构 `O=C(N[CH3:1])c1nnn(-c2ccc(F)c(Cl)c2)[cH:1]1`，集成分数 0.138。E0 使用 rollout=200；E3 的单模型解释使用 rollout=50，详见 §5.4。

计划的 E0.5（Nature Protocols 工作示例冒烟测试）**未执行**：E0 三关已经同时验证了特征生成、checkpoint 写出/加载与推理链路，再用 2,335 个化合物跑一遍属于重复验证，时间上让位给 E2 的 6 次重训练。这一点按计划允许的方式在报告中标明，不声称执行过。

### 4.3 E1：官方 checkpoint 对 283 个待测化合物的推理

用 20 个 `antibiotic_staph` checkpoint 对 `test.csv` 推理，得到集成平均分数；报告分布、top-20 列表。这个名单单独发布，但与官方训练文件共有 4 个 SMILES（均不在 top-20），不能称为严格的训练未见集合。由于 `test.csv` **没有实验标签**，无法本地计算命中率或富集；报告中引用论文的实测结果，并明确这一限制。

### 4.4 E2：两族划分 × 三个种子的受控重训练

- 对每个折独立训练：`random_42/43/44`、`scaffold_42/43/44`，共 6 个训练任务。
- Chemprop 命令（`03_train_chemprop.py` 封装）：

```bash
chemprop_train --data_path data/splits/train_<tag>.csv \
  --separate_val_path data/splits/val_<tag>.csv \
  --separate_test_path data/splits/test_<tag>.csv \
  --dataset_type classification --config_path working_example/hyperparameters.json \
  --save_dir runs/chemprop_<tag> \
  --features_generator rdkit_2d_normalized --no_features_scaling \
  --metric prc-auc --epochs 30 --batch_size 50 --ensemble_size 1 \
  --num_workers 0 --seed <seed>
```

- 使用 `--separate_val_path` / `--separate_test_path` 强制执行与 RF **完全相同的**折。
- 未使用 `--class_balance`，与论文命令保持一致；类别不平衡由 PR-AUC 指标本身处理。
- `rdkit_2d_normalized` 描述符在本机约 72 ms/分子，若每个训练任务都重新计算，39k 分子需要约 47 分钟。故先用 14 个进程预计算一次（`precompute_features.py`，约 10 分钟），训练时用 `--features_path` / `--separate_val_features_path` / `--separate_test_features_path` 加载**数值完全相同**的数组。这只改变特征加载方式，不改变模型输入。
- 每个模型记录训练时长（`runs/train_timings.jsonl`）；训练日志写入 `runs/chemprop_<tag>/train.log`。

### 4.5 评估与作图

`05_evaluate.py` 读取 `runs/chemprop_<tag>/test_preds.csv`、`runs/rf_morgan_<tag>.csv`、`runs/rf_morgan_rdkit2d_<tag>.csv`，输出 `results/metrics.csv`、`metrics_summary.csv`、`topk_overlap.csv`、`pr_curves.csv`。`08_make_figures.py` 生成图 1–5。

---

## 5. 得到了什么结果

### 5.1 复现门槛：官方发布物逐项对上

**表 1 · E0 三关（详细数值见 `results/e0_gates.json`）**

| 门槛 | 期望值 | 本机实际 | 结论 |
| --- | --- | --- | --- |
| G3 示例化合物预测 | 0.409 ± 0.005 | **0.409162**（20 模型集成） | 通过 |
| G4 MCTS rationale | `O=C(N[CH3:1])c1nnn(-c2ccc(F)c(Cl)c2)[cH:1]1`，0.138 ± 0.005 | 字符串**逐字一致**，分数 **0.138** | 通过 |
| G5 筛选管线 | 3,646 → 1,261 → 186 | 3,646 → PAINS+BRENK 2,209 → Tanimoto<0.5 1,346 → β-内酰胺/喹诺酮 MCS 1,261；`rationales.csv` 186 行 | 通过 |

三点说明：

1. **0.409162 与论文一致到小数点后第三位**，说明 RDKit 2023.09.6、descriptastorus 2.8.0 与 `rdkit_2d_normalized` 的定义匹配；若描述符漂移，这一数值会首先偏掉。
2. **rationale 字符串逐字一致**（包括 MCTS 的原子映射标记 `[CH3:1]`、`[cH:1]`），说明 20 个 checkpoint、`property_id`、特征缩放与搜索参数都与官方一致。
3. **筛选计数完全一致**：3,646 个 `hits.csv` 行经 PAINS+BRENK 后 2,209、再经与 512 个训练 active 的 Tanimoto<0.5 过滤后 1,346，最后用 β-内酰胺/喹诺酮最大公共子结构（MCS）规则排除后 1,261；`rationales.csv` 的 186 行是官方给出的"有 rationale 的分子数"，本地按其定义核对行数。

**一个必须写明的实现细节**：计划文档记录的搜索设置是 `rollout=10`，但本机在该设置下 13 秒内返回**空 rationale**；改为 `rollout=200` 后 40 秒得到上表的结果。检查代码后确认原因不在模型或特征：`interpret()` 只有在子结构的集成预测 `P ≥ prop_delta` 且原子数 ≤ `max_atoms` 时才接受 rationale，10 次 rollout 的树还没有收缩到"≤20 个重原子且分数仍 ≥0.1"的区域。E0 因此用 `rollout=200` 对齐官方结果；E3 的取舍见 §5.4（在成本与覆盖率之间做了明确的降级，并逐分子计时）。

### 5.2 E1：官方 20 模型集成对 283 个待测化合物的预测

283 个化合物全部可解析；集成预测的分布为：均值 **0.253**、中位数 **0.233**、标准差 0.128，范围 0.000–0.752；5%/25%/75%/95% 分位分别为 0.010/0.212/0.278/0.468。**3.9%** 的化合物分数 >0.5，87.99% >0.2，89.4% >0.1。分布呈右偏（样本偏度约 +0.987），少数高分化合物把均值拉高。

**表 2 · 集成分数最高的 10 个化合物**（完整 20 行见 `results/e1_top20.csv`）

| # | 分数 | SMILES | Murcko 骨架（截断） | 经典抗生素 SMARTS |
| --- | --- | --- | --- | --- |
| 1 | 0.752 | `CC1Cn2cc(C(=O)O)c(=O)c3cc(F)c(N4CCN(C)CC4)c(c32)O1` | 三环喹诺酮类似物 | 否 |
| 2 | 0.724 | `Cc1nnc(SCC2=C(C(=O)O)N3C(=O)C(NC(=O)c4c(Cl)cnn4C)C3SC2)s1` | 头孢菌素母核 | 是 |
| 3 | 0.723 | `CC(=O)N1C(C)CN(c2c(F)c(F)c3c(=O)c(C(=O)O)cn(C4CC4)c3c2F)CC1C` | 三环喹诺酮类似物 | 否 |
| 4 | 0.716 | `Cc1nnc(SCC2=C(C(=O)O)N3C(=O)C(NC(=O)C(C)Cn4cc(Cl)cn4)C3SC2)s1` | 头孢菌素母核 | 是 |
| 5 | 0.703 | `CON=C(C(=O)NC1C(=O)N2C(C(=O)O)=C(CSc3nnc(C)s3)CSC12)c1csc(N)n1` | 头孢菌素母核 | 是 |
| 6 | 0.684 | `Cc1nnc(SCC2=C(C(=O)O)N3C(=O)C(NC(=O)CCCn4cc([N+](=O)[O-])cn4)C3SC2)s1` | 头孢菌素母核 | 是 |
| 7 | 0.625 | `CC(=O)OCC1=C(C(=O)O)N2C(=O)C(NC(=O)Cn3ncc([N+](=O)[O-])c3C)C2SC1` | 头孢菌素母核 | 是 |
| 8 | 0.606 | `CC(=O)OCC1=C(C(=O)O)N2C(=O)C(NC(=O)c3ccc(COc4ccc(F)cc4F)o3)C2SC1` | 头孢菌素母核 | 是 |
| 9 | 0.571 | `COc1c(N2CCN(C(C)=O)C(C)C2)c(F)cc2c(=O)c(C(=O)O)cn(C3CC3)c12` | 三环喹诺酮类似物 | 否 |
| 10 | 0.531 | `O=C(O)c1csc(CNC(=O)C2CC(=O)N(c3ccc(F)cc3F)C2)n1` | 单环 β-内酰胺类似物 | 否 |

（第 11 名是 `O=c1ssc(Cl)c1Cl`，分数 0.521，骨架只是一个二硫杂环——见 §5.5 的讨论。）

两个可以直接从表里读出的现象：

- **top-20 中 6 个匹配 β-内酰胺或喹诺酮 SMARTS（30%），而全 283 个化合物中只有 2.1% 匹配**：模型把大量经典抗生素类别排在前面。这与论文"模型首先学到的仍是已知药效团，必须依赖过滤与结构新颖性判据才能找到新类别"的叙述一致；本报告没有重跑 12M 筛选，不能据此评价论文的新类别发现。
- **top-20 含 19 个不同 Murcko 骨架**：高分并不集中在单一骨架，说明排序不是由一个模板驱动的。

由于 283 个化合物**没有随包发布实验标签**，这里不能本地计算命中率或 EF。论文正文可核对的外部结果是：G1–G5 相关的 9 个采购命中中，4 个（44%）对 *S. aureus* 有活性且 MIC ≤ 32 µg/mL；283 个化合物的总体命中率没有在正文给出单一百分比，本报告不引用未核实的数字。

### 5.3 E2：随机 vs 骨架划分（核心实验）

两个划分的数据构成先摆在这里——它决定了后面所有指标的读法：

![图 2 · 数据与划分](figures/fig2_data_and_splits.png)

**图 2**　六折的行数、active 数与阳性率。随机划分的三折几乎相同（分层抽样）；骨架划分把 train 的阳性率压到 0.63%，同时把 test 抬到 3.96%，三折完全一致（骨架分组与种子无关）。

**表 3 · 六折主结果（均值 ± 3 个种子的标准差；每格是 3 个独立训练的模型）**

| 划分 | 模型 | PR-AUC | ROC-AUC | EF@5% | EF@10% | top-50 命中率 | top-50 骨架数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | D-MPNN | 0.335 ± 0.113 | 0.939 ± 0.016 | 13.7 ± 1.2 | 8.24 ± 0.39 | 0.353 ± 0.070 | 42.0 ± 1.0 |
| random | Morgan+RF | 0.367 ± 0.058 | 0.928 ± 0.011 | 13.8 ± 1.5 | 8.18 ± 0.60 | 0.393 ± 0.070 | 33.3 ± 2.3 |
| random | Morgan+RDKit2D+RF | 0.383 ± 0.079 | 0.946 ± 0.005 | 15.3 ± 0.8 | 8.70 ± 0.23 | 0.433 ± 0.050 | 35.7 ± 1.5 |
| scaffold | D-MPNN | 0.157 ± 0.016 | 0.733 ± 0.023 | 4.38 ± 0.56 | 3.49 ± 0.36 | 0.353 ± 0.050 | 42.0 ± 1.7 |
| scaffold | Morgan+RF | 0.187 ± 0.006 | 0.750 ± 0.009 | 4.98 ± 0.71 | 3.87 ± 0.19 | 0.447 ± 0.012 | 49.7 ± 0.6 |
| scaffold | Morgan+RDKit2D+RF | 0.189 ± 0.004 | 0.782 ± 0.003 | 5.19 ± 0.30 | 3.55 ± 0.13 | 0.407 ± 0.012 | 50.0 ± 0.0 |

![图 3 · PR 曲线](figures/fig3_pr_curves.png)

**图 3**　随机与骨架划分下的 precision–recall 曲线（线为 3 个种子的均值，带为 ±1 SD）。随机划分下三条线在低召回区都在 0.6–1.0，但 D-MPNN 的带宽明显更大；骨架划分下三条线整体压到 0.1–0.3。

![图 4 · 富集与 top-k 重叠](figures/fig4_enrichment_overlap.png)

**图 4**　左：EF@5%（相对随机基线的富集倍数）；右：每个种子上 D-MPNN 与 Morgan+RF 的 top-50 集合 Jaccard。

**结果解读（按可检验的陈述写，不按预期写）：**

1. **随机划分下 D-MPNN 没有超过指纹基线。** 单模型 D-MPNN 的 PR-AUC 均值 0.335，低于 Morgan+RF 的 0.367 和 Morgan+RDKit2D+RF 的 0.383。论文报告的 0.364 是在 **10 模型集成**下得到的（其 Methods 写的是 "ensemble of ten models"；最终 12M 筛选用 20 个 checkpoint，两者不要混）；本报告每个折只训练 1 个模型，这个差异方向与"集成通常抬高并稳定 PR-AUC"一致，但不能用本实验直接证明。
2. **D-MPNN 的种子间波动远大于 RF。** 随机划分下 D-MPNN 的三个折分别为 0.423 / 0.207 / 0.375（SD 0.113），RF 为 0.420 / 0.374 / 0.306（SD 0.058）。骨架划分下 D-MPNN 反而稳定在 0.140–0.171（SD 0.016）：此时所有模型都接近下限，方差自然缩小。
3. **骨架划分让所有模型明显变差，且 D-MPNN 掉得最多。** PR-AUC 从 0.335/0.367/0.383 降到 0.157/0.187/0.189（相对下降 53%/49%/51%）；ROC-AUC 从 0.93–0.95 降到 0.73–0.78。按阳性率归一化（PR-AUC ÷ 基准率）：随机划分下 D-MPNN 为 25.8×、RF 为 28.2×；骨架划分下为 4.0× 与 4.7×，相对富集能力差约 6 倍。
4. **模型选择会改变"下一轮做什么"。** 即便随机划分下两者 PR-AUC 接近，D-MPNN 与 Morgan+RF 的 top-50 集合 Jaccard 只有 **0.189**（三个种子 0.266/0.124/0.176），意味着大部分入选分子不同；骨架划分下 Jaccard 为 0.299（0.266/0.333/0.299）。若按 EF@5% 或 top-50 命中率选化合物，两个模型会给出不同的湿实验清单。
5. **骨架划分下仍有可利用的早期富集。** 骨架划分 test 的阳性率是 3.96%，但 top-50 中仍有 35%–45% 是 active（EF@5% 约 4.4–5.2），说明模型并非完全失效；失效的是"对整个测试集排序"的全局能力，而不是"把最有希望的少数挑出来"的能力。
6. **结构多样性方向相反。** top-50 的 Murcko 骨架数：随机划分下 D-MPNN 42.0 vs RF 33.3（D-MPNN 更分散）；骨架划分下 D-MPNN 42.0 vs RF 49.7（RF 更分散，因为测试集本身就是 3,352 个新骨架、RF 的选择更分散）。这一点用来说明"命中率"与"多样性"是两个不同目标，不能只看 PR-AUC。

**G8 可复现性**：把 random_42 的训练命令原样重跑一次（独立输出目录 `runs/repro_random_42`，12-11 04:53 完成，耗时 2 小时），两次运行的 3,913 行测试预测**逐一相同**：PR-AUC 0.4230 → 0.4230（Δ=0.0000，门槛 ±0.01），Spearman ρ=1.000，top-50 Jaccard=1.000（`results/g8_repro.json`）。同一组预测的 Chemprop 日志梯形 PR-AUC 为 0.4176，两次也相同，与本报告使用的 sklearn AP 不是同一口径。这次核对排除了该次同折复跑的差异；未验证其他折或环境，也不能把 0.207–0.423 的跨折波动单独归于某一种因素。


### 5.4 E3：top-k 分子的 MCTS rationale

**设置与取舍（先说清楚降级在哪里）。** 计划要求对 top-k 的 5–10 个分子跑 MCTS。本机实际做法是：从 E1 top-20 中取 8 个（第 2、4、5、6、7、8、11、14 名，`results/rationale_selection.csv`），用**单个官方 checkpoint**（`antibiotic_staph/model_1.pt`，而非 20 模型集成）、`rollout=50`、`c_puct=10`、`max_atoms=20`、`min_atoms=8`、`prop_delta=0.1`，每个分子单独起进程并给 **300 秒**上限。

降级的原因是实测的：排名第 1、3、9 的分子是稠合三环喹诺酮，MCTS 在搜索中不断生成无法 kekulize 的子结构。本机先用**单个** checkpoint、`rollout=50` 对 top-10 跑了一次，10 分钟仍未返回（日志中 456 行 `Can't kekulize mol`），集成 + `rollout=200`（E0 对齐官方结果用的设置）只会更慢。因此 E3 改用单 checkpoint、`rollout=50`，并**逐个分子限时**：超时就跳过该分子并记入 summary，而不是丢掉整批结果。8 个分子全部在限时内结束（无一超时），但这也意味着 E3 的覆盖是"top-20 中排除了稠环喹诺酮后的 8 个"，不是完整的 top-20。

**表 4 · 8 个分子的 MCTS rationale**（分数为单 checkpoint 输出，括号内为 E1 集成分数以便对照）

| # | 分子分数（集成） | rationale | rationale 分数 | 高亮的结构 |
| --- | --- | --- | --- | --- |
| 2 | 0.832（0.724） | `O=C1N2C([CH:1]=O)=[CH:1]CSC2[CH2:1]1` | 0.306 | 头孢菌素母核（β-内酰胺 + 二氢噻嗪） |
| 4 | 0.811（0.716） | `O=C1N2C([CH:1]=O)=[CH:1]CSC2[CH2:1]1` | 0.306 | 同上 |
| 5 | 0.837（0.703） | `O[CH2:1]C1=C(CS[CH3:1])CS[CH2:1][NH:1]1` | 0.132 | 二氢噻嗪环及其取代基 |
| 6 | 0.769（0.684） | `O=[N+]([O-])c1cnn([CH3:1])c1` | 0.149 | 侧链硝基吡唑 |
| 7 | 0.718（0.625） | `O=[N+]([O-])c1cnn([CH3:1])[cH:1]1` | 0.149 | 侧链硝基吡唑 |
| 8 | 0.679（0.606） | `O=C1C(N[CH:1]=O)C2SC[CH:1]=[CH:1]N12` | 0.364 | 头孢菌素母核（不同原子映射） |
| 11 | 0.700（0.521） | —（空） | — | — |
| 14 | 0.526（0.477） | `CSc1c(F)c[cH:1]cc1F` | 0.178 | 分子左侧的二氟甲硫基苯环 |

![图 5 · MCTS rationale](figures/fig5_rationales.png)

**图 5**　4 个代表性分子的 MCTS 高亮（蓝色为被判定为驱动预测的子结构）。左上（第 2 名）高亮 β-内酰胺并二氢噻嗪母核；右上（第 5 名）高亮二氢噻嗪环及其取代基；左下（第 6 名）高亮侧链硝基吡唑；右下（第 14 名）高亮左侧二氟甲硫基苯环。

三点解读：

1. **8 个分子中 7 个返回了 rationale，7 个 rationale 的 Murcko 骨架只有 4 种**：`O=C1CC2SCC=CN12`（β-内酰胺并二氢噻嗪）出现 3 次（第 2、4、8 名），硝基吡唑 2 次（第 6、7 名），二氢噻嗪 1 次（第 5 名），苯环 1 次（第 14 名）。高亮集中在 β-内酰胺母核上（3 个分子），这与 E1 的观察一致：模型对这批头孢菌素的高分主要来自经典 β-内酰胺药效团，而不是新骨架；第 6、7 名则把权重放在侧链上，说明同一母核下不同分子的"驱动片段"可以不同。
2. **rationale 分数远低于分子分数**（如 0.306 vs 0.832）。这符合 MCTS 的定义——它找的是"去掉外围取代基后仍保持 ≥`prop_delta` 的最小子结构"，不是"能单独解释全部预测分数的片段"；因此 rationale 分数与分子分数之间没有可加关系，不应把 0.306 读成"β-内酰胺贡献了 37% 的分数"。
3. **第 11 名（`O=c1ssc(Cl)c1Cl`，二硫杂环）返回空 rationale**：其单模型分数 0.700，但 MCTS 在 `min_atoms=8`/`prop_delta=0.1` 下没有找到合格片段。这既可能是"分数由整个小分子共同贡献、没有可分离的子结构"，也可能只是搜索预算（`rollout=50`）不足；本报告不把它当作结论，只作为该分子结构过于简单的一个注记。

**与集成分数的偏差**：单 checkpoint 对同一分子的打分与 20 模型集成可以差 0.1 以上（第 2 名 0.832 vs 0.724，第 11 名 0.700 vs 0.521）。因此 E3 的 rationale **不能直接与 E1 的排序对应**：它说明的是"在 model_1 这个具体模型里，哪些子结构支撑了预测"，这正是 §6 列出的解释性边界。

### 5.5 一个具体现象：为什么骨架划分下所有模型都"变差"

（数据构成见图 2；本节解释骨架划分为什么必然带来这种变化。）

骨架划分不是"换个测试集"，它改变了 active 在数据中的位置。对清洗后的 39,124 行按 Bemis–Murcko 骨架分组（6,838 组）：只有 **317 组含 active**；**370 个 active 位于 <10 行的小组，只有 55 个位于 ≥50 行的大组**。贪心按组大小降序分配时，几乎不含 active 的大组（如 871 行的苯环组、578 行的无环组）整体进入 train，而含 active 的小组被推入 val/test（`results/split_analysis.json`）。结果是：

| 划分 | train active | val active | test active | test 骨架组数 / 平均组大小 | train–test 骨架重叠 |
| --- | --- | --- | --- | --- | --- |
| random_42 | 404（1.29%） | 50（1.28%） | 51（1.30%） | 1,887 / 2.1 | 1,469 |
| scaffold_42 | 196（0.63%） | 154（3.94%） | 155（3.96%） | 3,352 / 1.2 | **0** |

因此骨架划分的 test 集几乎每个分子都是一个没见过的骨架（3,352 组 / 3,913 行），这是它的定义性目标，不是 bug。比较 PR-AUC 时必须同时看基准阳性率，否则会低估差异：

- 随机划分：基准 1.30%，PR-AUC ≈0.37 → 约 **28×** 基准；
- 骨架划分：基准 3.96%，PR-AUC ≈0.19 → 约 **4.8×** 基准。

绝对 PR-AUC 只差约 2 倍，按基准归一化后的"相对富集"差约 6 倍。换句话说，随机划分的高 PR-AUC 里有相当一部分来自**同一骨架在 train 和 test 之间重复出现**；一旦要求外推到新骨架，模型（无论 D-MPNN 还是 RF）保留的排序能力都明显下降。实测与此一致：随机划分下 D-MPNN/Morgan+RF 的 PR-AUC 为 0.335/0.367，骨架划分下降到 0.157/0.187（相对下降 53%/49%）；按阳性率归一化后，相对富集从 25.8×/28.2× 降到 4.0×/4.7×。D-MPNN 降得更多，说明它从"记住骨架相似分子"中获益更大——在随机划分下，训练集与测试集共享约 1,469 个骨架。



---

## 6. 讨论与局限

**必须写明的限制**：

1. **无湿实验**：本报告没有做任何 MIC 或细胞实验，所有“活性”都来自公开标签或模型预测。
2. **283 个待测化合物没有本地标签**：E1 只能报告预测分布，不能重算论文的 283 个总体命中率与 9/4 的 MIC 结果。
3. **集成规模缩小**：论文的 AUPRC 对照为 10 个模型，最终 12M 筛选用 20 个 checkpoint；本报告本地重训练为 1 个；这通常使 PR-AUC 下浮，G6 的通过区间已考虑这一点。
4. **单一数据集、单一靶点**：只针对抗 *S. aureus* 的 39,312 个化合物，不能外推到其他菌株或毒性终点。
5. **12M 库未本地推理**：直接使用官方发布的逐块预测；这只验证了“下游筛选”，没有验证“12M 推理”本身。
6. **骨架划分的 active 分布是"自然结果"，但也带来不平衡**：本次三个种子都无需启用 active 保护（`moved_scaffold_groups` 为空），test 自然得到 155 个 active；代价是 train 只剩 196 个 active（0.63%），模型在训练时见到的正例比随机划分少一半，这会同时影响 D-MPNN 与 RF，比较时需记住这一点。
7. **rationale 依赖模型与搜索参数**：MCTS 结果不是机制证据；改变 `rollout` / `prop_delta` 会改变输出。E3 为控制成本用单 checkpoint、`rollout=50`，并排除了 3 个 MCTS 无法终止的稠环喹诺酮（第 1、3、9 名），因此 E3 的覆盖面是 top-20 中可搜索的 8 个，不能代表全部 top-k。
8. **种子数只有 3**：只报告 mean ± SD，不做显著性检验。

**与论文数值的差异**：论文报告其测试集 PR-AUC 为 **0.364**（10 模型集成）。本报告随机划分下 D-MPNN 的单模型均值为 **0.335 ± 0.113**，落在论文数值附近但方差大；Morgan+RF 为 0.367，Morgan+RDKit2D+RF 为 0.383。差异不能简单归因于"实现不对"，因为 E0 的 0.409162 与 rationale 0.138 已逐位对上，说明特征、checkpoint 与推理链路一致。更可能的原因按影响排序：

1. **集成规模**：论文的 AUPRC 对照每个折 10 个模型，本报告 1 个。集成平均会降低方差并通常抬高 PR-AUC；本报告 D-MPNN 三个种子 0.207–0.423 的波动正说明单模型的方差有多大。
2. **测试集构成不同**：论文的测试集来自其固定划分；本报告的随机折是清洗后 39,124 行的 10%（51 个 active，阳性率 1.30%），骨架划分折是 155 个 active（3.96%）。PR-AUC 对阳性率与 active 的骨架分布都敏感，数值不能直接横比。
3. **训练轮数**：本报告统一 30 epoch（Chemprop 默认），论文的超参数文件只给了架构（depth/hidden/ffn/dropout），未给 epoch 数；若论文训练更久，单模型性能还会变化。
4. **数据清洗**：本报告去掉了 188 个重复结构与 2 个标签冲突（保留 active），论文未报告这一步；这会让测试集小 0.5%，对 PR-AUC 的影响很小但存在。

**与综述问题的关系**：本报告没有复现"GNN 明显优于指纹"的优势。在完全相同的折上，单模型 D-MPNN 不优于 Morgan+RF；骨架划分下两者都大幅下降。这与"随机划分高估泛化"的结论一致，但把优势归因于 D-MPNN 表示学习的说法在本实验规模下得不到支持。

---

## 附录 A · 复现清单

| 门槛 | 期望 | 实际 | 结论 |
| --- | --- | --- | --- |
| G1 训练集 | 39,312 行 / 512 active（1.30%） | 39,312 行 / 512 active；规范化去重后 39,124 行 / 505 active | **通过** |
| G2 待测集 | 283 行 | 283 行，全部可解析 | **通过** |
| G3 示例预测 | 0.409 ± 0.005 | 0.409162（20 模型集成） | **通过** |
| G4 示例 rationale | 字符串一致，0.138 ± 0.005 | `O=C(N[CH3:1])c1nnn(-c2ccc(F)c(Cl)c2)[cH:1]1`，0.138（rollout=200） | **通过** |
| G5 筛选计数 | 3,646 → 1,261 → 186 | 3,646 → PAINS+BRENK 2,209 → Tanimoto<0.5 1,346 → MCS 1,261；rationales.csv 186 行 | **通过** |
| G6 随机划分 AUPRC | 0.25–0.40（论文 0.364） | D-MPNN 0.335 ± 0.113（0.207–0.423）；Morgan+RF 0.367 ± 0.058 | **通过**（区间内，但需注意是单模型） |
| G7 骨架划分 | train/test 骨架重叠 = 0 | 三个种子均为 0（train 196 / val 154 / test 155 active）；作为对照，随机划分的重叠约 1,446–1,494 个骨架 | **通过** |
| G8 可复现性 | 固定种子重跑 ±0.01 | random_42 独立重跑（同日 2 小时训练，单独输出目录）：PR-AUC 0.4230 → 0.4230（Δ=0.0000），Spearman ρ=1.000，top-50 Jaccard=1.000，3,913 行预测逐一相同 | **通过** |

## 附录 B · 文件与复现方式

见 [代码与复现说明](code/README.md)。官方大文件位于提交目录之外的 `_cache/wong2024/`，本地模型与训练产物留在 `runs/`；ZIP 只包含文档、代码、小数据、结果表与图。

各结果回答的问题、字段口径、逐文件入包清单与数值溯源见 [数据与结果说明](数据与结果说明.md)。

# Code · Wong et al. 2024 reproduction

The original E2 records three stratified random partitions and three fits on **one** deterministic scaffold partition. The test metric is average precision (AP). Historical `pr_auc` columns are retained. See [the paired study](../unified/README.md) for the new randomized, group-preserving protocol.

Reproduces the D-MPNN antibiotic-discovery study the group's review cites
(Wong et al., *Nature* 2024) and runs the review's own follow-up question:
**how much does a random vs Bemis-Murcko split change D-MPNN performance and the
set of molecules selected for the next round?**

## Environment

Conda env `wong-repro` (Python 3.10): Chemprop v1 at commit
`9c8ff407` (installed from the GitHub source archive), PyTorch 2.0.1+cu118,
RDKit 2023.09.6, descriptastorus.

```bash
C:/Users/Totheinfinity/.conda/envs/wong-repro/python.exe code/00_env_check.py
```

`torch <= 2.5` is required: newer versions default `torch.load` to
`weights_only=True`, which rejects Chemprop v1 checkpoints.

## Data

Downloaded to `D:/Library/Bachelor3/_cache/wong2024` (outside Git):

| File | Rows | Source |
|---|---|---|
| `working_example/train.csv` | 39,312 (512 active) | Zenodo 10.5281/zenodo.10095879 |
| `working_example/test.csv` | 283, unlabelled | Zenodo |
| `notebooks/hits.csv` | 3,646 | Zenodo |
| `notebooks/rationales.csv` | 186 | Zenodo |
| `antibiotic_staph/model_1..20.pt` | 20 checkpoints (~880 MB) | GitHub `felixjwong/antibioticsai` |

## Scripts

| Script | Purpose |
|---|---|
| `00_env_check.py` | versions + one forward pass through an official checkpoint |
| `01_prepare_data.py` | canonicalise, deduplicate, export a worked feature sample |
| `02_make_splits.py` | random (stratified) and Murcko-scaffold 80/10/10 folds |
| `03_train_chemprop.py` | Chemprop CLI wrapper, one directory per fold |
| `04_baseline_rf.py` | Morgan(2, 2048) + RF(500, balanced); + RDKit 2D variant |
| `05_evaluate.py` | AP (+bootstrap CI), ROC-AUC, EF@5/10, top-k overlap |
| `06_filter_hits.py` | port of the paper's filtering notebook |
| `07_rationales.py` | MCTS rationales via `chemprop_interpret` |
| `08_make_figures.py` | report figures (300 dpi) |
| `09_split_analysis.py` | where the actives sit across scaffold groups (why prevalence shifts) |
| `10_select_rationale_candidates.py` | D-MPNN-only vs shared top-50 picks for E3 |
| `11_g8_check.py` | same-seed rerun of random_42: AP delta, Spearman, top-50 Jaccard |

See [数据与结果说明](../数据与结果说明.md) for the seven result questions, file inventory, and the sources of the reported numbers.

## Run order

```bash
PY=C:/Users/Totheinfinity/.conda/envs/wong-repro/python.exe
$PY code/01_prepare_data.py
$PY code/02_make_splits.py
$PY code/03_train_chemprop.py --splits random_42 random_43 random_44 scaffold_42 scaffold_43 scaffold_44
$PY code/04_baseline_rf.py    --splits random_42 random_43 random_44 scaffold_42 scaffold_43 scaffold_44
$PY code/05_evaluate.py
$PY code/06_filter_hits.py
$PY code/09_split_analysis.py
$PY code/10_select_rationale_candidates.py --tag random_42 --k 10
$PY code/07_rationales.py --input results/rationale_selection.csv --name e3 \
  --checkpoint_dir runs/_ckpt_model1 --rollout 50 --timeout 420
$PY code/11_g8_check.py            # after the G8 repeat finishes
$PY code/08_make_figures.py
```

`07_rationales.py` now runs **one molecule per invocation** with `--timeout`
seconds allowed each (default 600). On fused aromatic systems (the
fluoroquinolone-type top hits) MCTS keeps proposing substructures RDKit cannot
kekulize — hundreds of `Can't kekulize mol` lines — and never returns. A
per-molecule timeout skips that compound and keeps the rest; results are written
incrementally to `results/rationales_<name>.csv` and the summary JSON lists
every failure with its reason.

## E0 gates (official artefacts)

```bash
chemprop_predict --test_path "$CACHE/working_example/hit.csv" \
  --checkpoint_dir "$CACHE/antibiotic_staph" --preds_path "$CACHE/hit_pred.csv" \
  --features_generator rdkit_2d_normalized --no_features_scaling

chemprop_interpret --data_path "$CACHE/working_example/hit.csv" \
  --checkpoint_dir "$CACHE/antibiotic_staph" --property_id 1 \
  --features_generator rdkit_2d_normalized --no_features_scaling \
  --rollout 200 --c_puct 10.0 --max_atoms 20 --min_atoms 8 --prop_delta 0.1
```

`--prop_delta 0.1` is required (the repo README patches the Chemprop default
from 0.5 to 0.1); otherwise the example compound's 0.409 score is below the
threshold and no rationale is searched for.

Two local fixes to the installed Chemprop 1.3.1 are applied and documented here:

1. `chemprop/interpret.py` line 59: `MoleculeDataLoader(..., num_workers=0)`.
   The upstream default (8) spawns fresh worker processes for *every* MCTS
   scoring call; on Windows that deadlocks the interpreter. The patch is
   behaviour-preserving (only the batch construction is sequential).
2. No source change for training: `--save_preds` is passed to `chemprop_train`
   because Chemprop 1.1+ defaults `save_preds` to False.

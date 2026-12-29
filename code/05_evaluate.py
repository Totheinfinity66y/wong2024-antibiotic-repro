"""05 · Evaluate GNN vs fingerprint-RF predictions.

Metrics: average precision (AP, stored as pr_auc), ROC-AUC, EF@5%, EF@10%, top-50 hit rate, plus
top-k overlap, scaffold diversity and known-antibiotic SMARTS matches.
AP gets a 1000-sample bootstrap 95% CI.

Outputs:
    results/metrics.csv            one row per (split, seed, model)
    results/metrics_summary.csv    mean +/- SD over runs (scaffold rows fixed)
    results/pr_curves.csv          PR curve points for figures
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")
RNG = np.random.default_rng(20241209)

BETA_LACTAM = Chem.MolFromSmarts("C1CNC1=O")
QUINOLONE = Chem.MolFromSmarts("C1=CC=C2C(=C1)C(=O)C=CN2")


def find_pred_column(df: pd.DataFrame) -> str:
    for col in ("pred", "pred_0", "0", "score", "Prediction"):
        if col in df.columns:
            return col
    candidates = [c for c in df.columns if str(c).lower().startswith("pred")]
    if candidates:
        return candidates[0]
    raise ValueError(f"no prediction column in {df.columns.tolist()}")


def clean_smiles(value) -> str:
    """Undo Chemprop's list repr: `test_preds.csv` stores `['CCO']`, not `CCO`."""
    text = str(value).strip()
    # Only a list repr wraps quotes around the SMILES; a SMILES that merely
    # starts and ends with a bracket (e.g. [N-]=[N+]=...) must be left alone.
    if (text.startswith("['") and text.endswith("']")) or             (text.startswith('["') and text.endswith('"]')):
        text = text[2:-2]
    # repr() doubles backslashes in SMILES; undo that before matching.
    return text.replace(chr(92) * 2, chr(92))


def load_predictions(path: Path, split_csv: Path | None = None) -> pd.DataFrame:
    # Chemprop's test_preds.csv writes `smiles,ACTIVITY,ACTIVITY`: the label
    # column and the prediction column share the task name, so pandas mangles
    # the header.  Read positionally and always take labels from the split
    # file, which is the canonical source for both GNN and RF predictions.
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "SMILES": df.iloc[:, 0].map(clean_smiles),
        "pred": df.iloc[:, -1].astype(float),
    })
    if split_csv is not None:
        labels = pd.read_csv(split_csv)[["SMILES", "ACTIVITY"]]
        out = out.merge(labels, on="SMILES", how="left")
        if out["ACTIVITY"].isna().any():
            raise ValueError(f"could not match labels for {path}")
        out["ACTIVITY"] = out["ACTIVITY"].astype(int)
    else:
        if "ACTIVITY" not in df.columns:
            raise ValueError(f"no labels in {path} and no split_csv given")
        out["ACTIVITY"] = df["ACTIVITY"].astype(int)
    return out


def bootstrap_pr_auc(y_true, scores, n_boot=1000):
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        if y_true[idx].sum() == 0:
            continue
        values.append(average_precision_score(y_true[idx], scores[idx]))
    values = np.asarray(values)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def enrichment_factor(y_true, scores, frac: float) -> float:
    n = len(y_true)
    k = max(1, int(round(frac * n)))
    order = np.argsort(-scores)
    hits = int(y_true[order[:k]].sum())
    prevalence = float(y_true.mean())
    if prevalence == 0:
        return float("nan")
    return (hits / k) / prevalence


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def smarts_match_rate(smiles_list) -> float:
    hits = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if mol.HasSubstructMatch(BETA_LACTAM) or mol.HasSubstructMatch(QUINOLONE):
            hits += 1
    return hits / max(1, len(smiles_list))


def topk_metrics(df: pd.DataFrame, k: int) -> pd.DataFrame:
    return df.sort_values("pred", ascending=False).head(k)


def evaluate_one(df: pd.DataFrame, model: str, split: str, seed: int) -> dict:
    y = df["ACTIVITY"].to_numpy()
    s = df["pred"].to_numpy()

    ap = average_precision_score(y, s)
    lo, hi = bootstrap_pr_auc(y, s)
    roc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")
    top50 = topk_metrics(df, 50)
    top100 = topk_metrics(df, 100)

    return {
        "split": split,
        "seed": seed,
        "model": model,
        "n_test": int(len(df)),
        "n_active": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "pr_auc": round(float(ap), 4),
        "pr_auc_ci_low": round(lo, 4),
        "pr_auc_ci_high": round(hi, 4),
        "roc_auc": round(float(roc), 4),
        "ef5": round(enrichment_factor(y, s, 0.05), 3),
        "ef10": round(enrichment_factor(y, s, 0.10), 3),
        "top50_hit_rate": round(float(top50["ACTIVITY"].mean()), 4),
        "top50_unique_scaffolds": int(top50["SMILES"].map(scaffold).nunique()),
        "top50_known_antibiotic_smarts": round(smarts_match_rate(top50["SMILES"]), 3),
        "overall_known_antibiotic_smarts": round(smarts_match_rate(df["SMILES"]), 3),
        "_top50": set(top50["SMILES"]),
        "_top100": set(top100["SMILES"]),
        "_labels": y,
        "_scores": s,
    }


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["random_42", "random_43", "random_44",
                                                     "scaffold_42", "scaffold_43", "scaffold_44"])
    args = ap.parse_args()

    rows, curves, sets = [], [], {}
    for tag in args.splits:
        split, seed = tag.rsplit("_", 1)
        seed = int(seed)

        sources = {
            "D-MPNN": config.RUNS / f"chemprop_{tag}" / "test_preds.csv",
            "Morgan+RF": config.RUNS / f"rf_morgan_{tag}.csv",
            "Morgan+RDKit2D+RF": config.RUNS / f"rf_morgan_rdkit2d_{tag}.csv",
        }
        for model, path in sources.items():
            if not path.exists():
                print(f"[warn] missing {path}")
                continue
            df = load_predictions(path, config.SPLITS / f"test_{tag}.csv")
            if "ACTIVITY" not in df.columns:
                raise ValueError(f"{path} has no ACTIVITY column; cannot evaluate")
            res = evaluate_one(df, model, split, seed)
            sets[(tag, model)] = (res["_top50"], res["_top100"])

            y, s = res["_labels"], res["_scores"]
            prec, rec, _ = precision_recall_curve(y, s)
            for p, r in zip(prec, rec):
                curves.append({"split": split, "seed": seed, "model": model,
                               "precision": float(p), "recall": float(r)})

            rows.append({k: v for k, v in res.items() if not k.startswith("_")})
            print(f"{tag:14s} {model:18s} AP={res['pr_auc']:.3f} "
                  f"[{res['pr_auc_ci_low']:.3f},{res['pr_auc_ci_high']:.3f}] "
                  f"ROC={res['roc_auc']:.3f} EF5={res['ef5']:.1f}")

    metrics = pd.DataFrame(rows)
    if metrics.empty:
        raise SystemExit("no predictions found")

    # GNN-vs-RF top-k overlap per fold.
    overlaps = []
    for tag in args.splits:
        split, seed = tag.rsplit("_", 1)
        if (tag, "D-MPNN") in sets and (tag, "Morgan+RF") in sets:
            g50, g100 = sets[(tag, "D-MPNN")]
            r50, r100 = sets[(tag, "Morgan+RF")]
            overlaps.append({
                "split": split, "seed": int(seed),
                "jaccard_top50": round(jaccard(g50, r50), 3),
                "jaccard_top100": round(jaccard(g100, r100), 3),
                "gnn_only_top50": len(g50 - r50),
            })
    overlap_df = pd.DataFrame(overlaps)
    if not overlap_df.empty:
        overlap_df.to_csv(config.RESULTS / "topk_overlap.csv", index=False)

    metrics.to_csv(config.RESULTS / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(config.RESULTS / "pr_curves.csv", index=False)

    summary = (
        metrics.groupby(["split", "model"])[["pr_auc", "roc_auc", "ef5", "ef10",
                                             "top50_hit_rate", "top50_unique_scaffolds"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(config.RESULTS / "metrics_summary.csv", index=False)

    print("\n" + summary.to_string(index=False))
    print(f"\nwrote {config.RESULTS / 'metrics.csv'}")


if __name__ == "__main__":
    main()

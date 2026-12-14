"""E1 · Summarise the official ensemble's predictions on the 283 test compounds.

The 283 compounds have no public labels in the release, so this script reports
the prediction distribution and the top-20 list rather than a hit rate.

Input:  results/e1_test_preds.csv  (from chemprop_predict with all 20 checkpoints)
Output: results/e1_summary.json, results/e1_top20.csv, results/e1_distribution.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")

BETA_LACTAM = Chem.MolFromSmarts("C1CNC1=O")
QUINOLONE = Chem.MolFromSmarts("C1=CC=C2C(=C1)C(=O)C=CN2")


def annotate(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"scaffold": "", "known_antibiotic": False}
    return {
        "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False),
        "known_antibiotic": bool(mol.HasSubstructMatch(BETA_LACTAM)
                                 or mol.HasSubstructMatch(QUINOLONE)),
    }


def main() -> None:
    preds = pd.read_csv(config.RESULTS / "e1_test_preds.csv")
    smi_col = "smiles" if "smiles" in preds.columns else "SMILES"
    # Chemprop names the prediction column after the task; use it or the last one.
    score_col = "pred_0" if "pred_0" in preds.columns else preds.columns[-1]
    df = preds[[smi_col, score_col]].rename(columns={smi_col: "SMILES", score_col: "pred"})
    df = df.sort_values("pred", ascending=False).reset_index(drop=True)
    ann = df["SMILES"].map(annotate)
    df["scaffold"] = [a["scaffold"] for a in ann]
    df["known_antibiotic"] = [a["known_antibiotic"] for a in ann]

    summary = {
        "n": int(len(df)),
        "mean": round(float(df["pred"].mean()), 4),
        "median": round(float(df["pred"].median()), 4),
        "sd": round(float(df["pred"].std()), 4),
        "min": round(float(df["pred"].min()), 4),
        "max": round(float(df["pred"].max()), 4),
        "quantiles": {str(q): round(float(df["pred"].quantile(q)), 4)
                      for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "fraction_above_0_5": round(float((df["pred"] > 0.5).mean()), 4),
        "fraction_above_0_2": round(float((df["pred"] > 0.2).mean()), 4),
        "fraction_above_0_1": round(float((df["pred"] > 0.1).mean()), 4),
        "unique_scaffolds": int(df["scaffold"].nunique()),
        "known_antibiotic_fraction_overall": round(float(df["known_antibiotic"].mean()), 4),
        "known_antibiotic_fraction_top20": round(float(df.head(20)["known_antibiotic"].mean()), 4),
        "unique_scaffolds_top20": int(df.head(20)["scaffold"].nunique()),
    }
    (config.RESULTS / "e1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    df.head(20).to_csv(config.RESULTS / "e1_top20.csv", index=False)
    df.to_csv(config.RESULTS / "e1_distribution.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

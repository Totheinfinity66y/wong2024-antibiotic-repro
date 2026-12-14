"""09 · Why the scaffold split changes the test prevalence.

Groups the cleaned training set by Bemis-Murcko scaffold and measures where the
505 actives sit: large scaffold groups (which the greedy split sends to train)
are almost all inactive, while actives are concentrated in small groups that
the split sends to val/test.  This explains the 1.30% -> 0.63% (train) and
3.96% (test) prevalence shift reported in splits.json.

Output: results/split_analysis.json
"""

import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def group_stats(df: pd.DataFrame) -> dict:
    groups = (df.groupby("scaf")
                .agg(rows=("SMILES", "size"), actives=("ACTIVITY", "sum"))
                .reset_index())
    active_groups = groups[groups["actives"] > 0]
    return {
        "rows": int(len(df)),
        "actives": int(df["ACTIVITY"].sum()),
        "groups": int(len(groups)),
        "groups_with_active": int(len(active_groups)),
        "mean_group_rows": round(float(groups["rows"].mean()), 2),
        "median_rows_of_active_groups": float(active_groups["rows"].median())
        if len(active_groups) else None,
        "actives_in_groups_ge_50_rows": int(groups.loc[groups["rows"] >= 50, "actives"].sum()),
        "rows_in_groups_ge_50": int(groups.loc[groups["rows"] >= 50, "rows"].sum()),
        "actives_in_groups_lt_10_rows": int(groups.loc[groups["rows"] < 10, "actives"].sum()),
        "rows_in_groups_lt_10": int(groups.loc[groups["rows"] < 10, "rows"].sum()),
        "largest_groups": groups.nlargest(5, "rows").to_dict(orient="records"),
    }


def main() -> None:
    train = pd.read_csv(config.DATA / "clean_train.csv")
    train["scaf"] = train["SMILES"].map(scaffold)
    out = {"all": group_stats(train)}

    for tag in ("train_scaffold_42", "val_scaffold_42", "test_scaffold_42",
                "train_random_42", "test_random_42"):
        part, split, seed = tag.split("_")
        df = pd.read_csv(config.SPLITS / f"{part}_{split}_{seed}.csv")
        df["scaf"] = df["SMILES"].map(scaffold)
        out[tag] = group_stats(df)

    (config.RESULTS / "split_analysis.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

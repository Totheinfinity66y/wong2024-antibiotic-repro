"""01 · Clean the official Wong et al. working example and export one worked sample.

Inputs (cache):
    working_example/train.csv   39,312 rows, SMILES + binary ACTIVITY (512 active)
    working_example/test.csv    283 unlabelled SMILES

Outputs (project):
    data/clean_train.csv        canonical SMILES + ACTIVITY (deduplicated)
    data/clean_test.csv         canonical SMILES
    data/data_stats.json        row / label / duplicate statistics
    data/sample_features.json   one molecule turned into D-MPNN atom/bond features
"""

import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def canonicalise(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def atom_bond_feature_example(smiles: str) -> dict:
    """Turn one molecule into the tensors Chemprop's D-MPNN actually consumes."""
    from chemprop.features import MolGraph, get_atom_fdim, get_bond_fdim
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    mol_graph = MolGraph(mol)
    atom_features = mol_graph.f_atoms
    bond_features = mol_graph.f_bonds

    # rdkit_2d_normalized: 200-d descriptor block (descriptastorus)
    from chemprop.features.features_generators import get_features_generator
    generator = get_features_generator("rdkit_2d")
    rdkit_2d = generator(smiles)

    return {
        "smiles": smiles,
        "canonical_smiles": Chem.MolToSmiles(mol),
        "num_atoms": mol.GetNumAtoms(),
        "num_bonds": mol.GetNumBonds(),
        "atom_fdim": get_atom_fdim(),
        "bond_fdim": get_bond_fdim(),
        "atom_features_first5": atom_features[:5],
        "bond_features_first5": bond_features[:5],
        "rdkit_2d_num_features": len(rdkit_2d),
        "rdkit_2d_first10": [round(float(x), 6) for x in rdkit_2d[:10]],
        "mol_weight": round(float(Descriptors.MolWt(mol)), 3),
    }


def main() -> None:
    train = pd.read_csv(config.TRAIN_CSV, encoding="utf-8-sig")
    test = pd.read_csv(config.TEST_CSV, encoding="utf-8-sig")

    assert list(train.columns) == ["SMILES", "ACTIVITY"], train.columns
    assert list(test.columns) == ["SMILES"], test.columns

    train["canonical"] = train["SMILES"].map(canonicalise)
    test["canonical"] = test["SMILES"].map(canonicalise)

    n_bad_train = int(train["canonical"].isna().sum())
    n_bad_test = int(test["canonical"].isna().sum())
    train_valid = train.dropna(subset=["canonical"])
    test_valid = test.dropna(subset=["canonical"])

    # One row per canonical structure avoids identical molecules landing in both
    # train and test during splitting. Conflicting labels are reported.
    conflicts = (
        train_valid.groupby("canonical")["ACTIVITY"].nunique().gt(1).sum()
    )
    train_dedup = (
        train_valid.sort_values("ACTIVITY", ascending=False)
        .drop_duplicates("canonical", keep="first")
        .reset_index(drop=True)
    )
    test_dedup = test_valid.drop_duplicates("canonical").reset_index(drop=True)

    train_dedup["SMILES"] = train_dedup["canonical"]
    train_dedup[["SMILES", "ACTIVITY"]].to_csv(config.DATA / "clean_train.csv", index=False)
    test_dedup[["canonical"]].rename(columns={"canonical": "SMILES"}).to_csv(
        config.DATA / "clean_test.csv", index=False
    )

    stats = {
        "source": {
            "train_rows": int(len(train)),
            "train_active": int(train["ACTIVITY"].sum()),
            "train_active_fraction": round(float(train["ACTIVITY"].mean()), 6),
            "test_rows": int(len(test)),
        },
        "cleaning": {
            "invalid_train": n_bad_train,
            "invalid_test": n_bad_test,
            "duplicate_rows_removed": int(len(train_valid) - len(train_dedup)),
            "label_conflicts_on_same_structure": int(conflicts),
            "clean_train_rows": int(len(train_dedup)),
            "clean_train_active": int(train_dedup["ACTIVITY"].sum()),
            "clean_test_rows": int(len(test_dedup)),
        },
    }
    (config.DATA / "data_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))

    example_smiles = train_dedup.loc[train_dedup["ACTIVITY"] == 1, "canonical"].iloc[0]
    sample = atom_bond_feature_example(example_smiles)
    (config.DATA / "sample_features.json").write_text(
        json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nsample: {sample['canonical_smiles']}")
    print(f"atoms={sample['num_atoms']} bonds={sample['num_bonds']} "
          f"atom_fdim={sample['atom_fdim']} bond_fdim={sample['bond_fdim']} "
          f"rdkit_2d={sample['rdkit_2d_num_features']}")


if __name__ == "__main__":
    main()

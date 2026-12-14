"""04 · Morgan-fingerprint random-forest baseline on exactly the same folds.

Main baseline: Morgan (radius 2, 2048 bits) + RandomForest(500, balanced).
Sensitivity baseline: Morgan + normalised RDKit 2D descriptors.

Outputs runs/rf_<split_tag>.csv with columns SMILES, ACTIVITY, pred.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MORGAN_RADIUS = 2
MORGAN_BITS = 2048


def morgan_matrix(smiles_list) -> np.ndarray:
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(np.zeros(MORGAN_BITS, dtype=np.uint8))
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=MORGAN_BITS)
        arr = np.zeros((MORGAN_BITS,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        rows.append(arr)
    return np.asarray(rows, dtype=np.uint8)


def cached_rdkit2d(tag: str, part: str) -> np.ndarray:
    path = config.DATA / "features" / f"{tag}_{part}.npz"
    return np.load(path)["features"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--n_estimators", type=int, default=500)
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()

    for tag in args.splits:
        train = pd.read_csv(config.SPLITS / f"train_{tag}.csv")
        test = pd.read_csv(config.SPLITS / f"test_{tag}.csv")

        out_main = config.RUNS / f"rf_morgan_{tag}.csv"
        out_plus = config.RUNS / f"rf_morgan_rdkit2d_{tag}.csv"

        t0 = time.time()
        x_train = morgan_matrix(train["SMILES"])
        x_test = morgan_matrix(test["SMILES"])
        clf = RandomForestClassifier(
            n_estimators=args.n_estimators,
            class_weight="balanced",
            random_state=int(tag.split("_")[-1]),
            n_jobs=args.n_jobs,
        )
        clf.fit(x_train, train["ACTIVITY"])
        pred = clf.predict_proba(x_test)[:, 1]
        pd.DataFrame({
            "SMILES": test["SMILES"],
            "ACTIVITY": test["ACTIVITY"],
            "pred": pred,
        }).to_csv(out_main, index=False)
        print(f"[rf] {tag}: {len(x_train)} train / {len(x_test)} test "
              f"in {time.time() - t0:.1f}s -> {out_main.name}")

        # Sensitivity: append RDKit 2D descriptors.
        t0 = time.time()
        x_train2 = np.hstack([x_train, cached_rdkit2d(tag, "train")])
        x_test2 = np.hstack([x_test, cached_rdkit2d(tag, "test")])
        clf2 = RandomForestClassifier(
            n_estimators=args.n_estimators,
            class_weight="balanced",
            random_state=int(tag.split("_")[-1]),
            n_jobs=args.n_jobs,
        )
        clf2.fit(x_train2, train["ACTIVITY"])
        pred2 = clf2.predict_proba(x_test2)[:, 1]
        pd.DataFrame({
            "SMILES": test["SMILES"],
            "ACTIVITY": test["ACTIVITY"],
            "pred": pred2,
        }).to_csv(out_plus, index=False)
        print(f"[rf+2d] {tag}: done in {time.time() - t0:.1f}s -> {out_plus.name}")


if __name__ == "__main__":
    main()

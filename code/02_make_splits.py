"""02 · Build random and Bemis-Murcko scaffold splits.

Historical E2 only. Each model sees the same rows within a run. The three
scaffold filenames represent one fixed partition reused for three fits.
For genuinely varying grouped partitions, see unified/design.py.

Random:   stratified on ACTIVITY, seeds 42/43/44.
Scaffold: Bemis-Murcko scaffolds grouped, greedy descent by group size.
          Scaffold groups containing actives are moved from train to val/test
          when a fold would otherwise leave too few positives to score.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")

SEEDS = [42, 43, 44]
FRACTIONS = (0.8, 0.1, 0.1)
MIN_VAL_ACTIVE = 10
MIN_TEST_ACTIVE = 20


def scaffold_of(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    # Acyclic molecules have an empty Murcko scaffold; keep them as singletons.
    return scaffold if scaffold else smiles


def random_split(df: pd.DataFrame, seed: int):
    train_val, test = train_test_split(
        df, test_size=FRACTIONS[2], stratify=df["ACTIVITY"], random_state=seed
    )
    val_frac = FRACTIONS[1] / (FRACTIONS[0] + FRACTIONS[1])
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val["ACTIVITY"], random_state=seed
    )
    return train, val, test


def scaffold_split(df: pd.DataFrame):
    """Greedy Bemis-Murcko split with active-top-up for val/test."""
    scaffolds = defaultdict(list)
    keys = df["SMILES"].map(scaffold_of).values
    for idx, key in zip(df.index, keys):
        scaffolds[key].append(idx)

    # Largest groups first; ties broken deterministically by scaffold string.
    groups = sorted(scaffolds.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n_total = len(df)
    train_end = FRACTIONS[0] * n_total
    val_end = (FRACTIONS[0] + FRACTIONS[1]) * n_total

    train_idx, val_idx, test_idx = [], [], []
    for _, idxs in groups:
        if len(train_idx) + len(idxs) <= train_end:
            train_idx.extend(idxs)
        elif len(val_idx) + len(idxs) <= val_end - train_end:
            val_idx.extend(idxs)
        else:
            test_idx.extend(idxs)

    # If val/test have too few actives, move the smallest active-containing
    # scaffold groups out of train. Whole groups move, so there is no leakage.
    def active_count(idxs):
        return int(df.loc[idxs, "ACTIVITY"].sum())

    moved = {"to_val": [], "to_test": []}
    train_groups = defaultdict(list)
    for idx in train_idx:
        train_groups[keys[idx]].append(idx)

    def top_up(which: str, target: int):
        nonlocal train_idx, val_idx, test_idx
        while active_count(val_idx if which == "val" else test_idx) < target:
            candidates = [
                (len(g), key, g) for key, g in train_groups.items()
                if active_count(g) > 0
            ]
            if not candidates:
                break
            _, key, group = min(candidates, key=lambda x: (x[0], x[1]))
            train_groups.pop(key)
            train_idx = [i for i in train_idx if i not in set(group)]
            if which == "val":
                val_idx.extend(group)
            else:
                test_idx.extend(group)
            moved[f"to_{which}"].append(
                {"scaffold": key, "n": len(group), "actives": active_count(group)}
            )

    # Give validation priority briefly, then test, then validation again.
    top_up("val", MIN_VAL_ACTIVE)
    top_up("test", MIN_TEST_ACTIVE)
    top_up("val", MIN_VAL_ACTIVE)

    train = df.loc[sorted(train_idx)]
    val = df.loc[sorted(val_idx)]
    test = df.loc[sorted(test_idx)]
    return train, val, test, moved


def split_stats(train, val, test, keys: pd.Series) -> dict:
    def describe(part):
        return {
            "rows": int(len(part)),
            "actives": int(part["ACTIVITY"].sum()),
            "active_fraction": round(float(part["ACTIVITY"].mean()), 4),
        }

    train_scaf = set(keys.loc[train.index])
    test_scaf = set(keys.loc[test.index])
    val_scaf = set(keys.loc[val.index])
    return {
        "train": describe(train),
        "val": describe(val),
        "test": describe(test),
        "scaffold_overlap_train_test": len(train_scaf & test_scaf),
        "scaffold_overlap_train_val": len(train_scaf & val_scaf),
        "unique_scaffolds": int(keys.nunique()),
    }


def main() -> None:
    df = pd.read_csv(config.DATA / "clean_train.csv").reset_index(drop=True)
    keys = df["SMILES"].map(scaffold_of)

    report = {}
    for split_name in ("random", "scaffold"):
        for seed in SEEDS:
            if split_name == "random":
                train, val, test = random_split(df, seed)
                moved = {}
            else:
                train, val, test, moved = scaffold_split(df)
            stats = split_stats(train, val, test, keys)
            stats["moved_scaffold_groups"] = moved
            report[f"{split_name}_{seed}"] = stats

            tag = f"{split_name}_{seed}"
            for part_name, part in (("train", train), ("val", val), ("test", test)):
                out = config.SPLITS / f"{part_name}_{tag}.csv"
                part[["SMILES", "ACTIVITY"]].to_csv(out, index=False)

            print(
                f"{tag}: train {stats['train']['rows']}/{stats['train']['actives']}a  "
                f"val {stats['val']['rows']}/{stats['val']['actives']}a  "
                f"test {stats['test']['rows']}/{stats['test']['actives']}a  "
                f"overlap(train,test)={stats['scaffold_overlap_train_test']}"
            )

    (config.SPLITS / "splits.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nwrote {config.SPLITS / 'splits.json'}")


if __name__ == "__main__":
    main()

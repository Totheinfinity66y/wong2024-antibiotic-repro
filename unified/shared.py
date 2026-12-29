"""Exploratory comparison on rows held out under BOTH split protocols."""

from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .design import FITS, SPLITS, fingerprint


def first_test(df, kind, order):
    """Pick one out-of-sample prediction per row, without consulting scores or labels."""
    fold = pd.Series(-1, index=df.index)
    for seed in order:
        fold.loc[(fold == -1) & (df[f"{kind}_{seed}"] == "test")] = seed
    return fold


def measure(task, y, pred):
    if task == "wong":
        if len(set(y)) != 2:
            raise ValueError("A common block has only one class")
        return float(average_precision_score(y, pred))
    return float(np.mean((pred - y) ** 2) ** 0.5)


def compare_common(task, df, collected):
    """Use only complete sets of 18 fits; never mix scores for the same row twice."""
    kinds = ("random", "scaffold")
    orders = list(permutations(SPLITS))
    choices = {(kind, order): first_test(df, kind, order) for kind in kinds for order in orders}
    ix = df.index[(choices["random", SPLITS] >= 0) & (choices["scaffold", SPLITS] >= 0)]
    if not len(ix) or ix.has_duplicates:
        raise ValueError("Expected distinct shared test row IDs")
    y = df.loc[ix, "y"].to_numpy()
    whole, blocks = [], []
    for (model, arm), scores in sorted(collected.items()):
        if len(scores) != len(kinds) * len(SPLITS) * len(FITS):
            continue
        info = {
            "task": task,
            "model": model,
            "arm": arm,
            "metric": "ap" if task == "wong" else "rmse",
        }
        summary = {}
        for kind in kinds:
            # Membership of all three source Series was checked against the split ledger.
            for seed in SPLITS:
                expected = df.index[df[f"{kind}_{seed}"] == "test"]
                for fit in FITS:
                    if not scores[kind, seed, fit].index.equals(expected):
                        raise ValueError("Shared-row source does not match its test partition")
            for order in orders:
                picked = choices[kind, order].loc[ix].to_numpy()
                mat = np.full((len(ix), len(FITS)), np.nan)
                for seed in SPLITS:
                    keep = picked == seed
                    for j, fit in enumerate(FITS):
                        mat[keep, j] = scores[kind, seed, fit].loc[ix[keep]].to_numpy()
                if not np.isfinite(mat).all():
                    raise ValueError("Unfilled common test scores")
                if order == SPLITS:
                    summary[kind] = mat
                vals = [measure(task, y, p) for p in mat.T]
                whole.append(
                    {
                        **info,
                        "split": kind,
                        "order": "-".join(map(str, order)),
                        "n_rows": len(ix),
                        "n_positive": int(y.sum()) if task == "wong" else None,
                        "test_sha256": fingerprint(ix),
                        "single_mean": np.mean(vals),
                        "ensemble": measure(task, y, mat.mean(axis=1)),
                    }
                )
        # Disjoint cells avoid ranking probabilities from separately trained models together.
        for r in SPLITS:
            for s in SPLITS:
                mask = (
                    (choices["random", SPLITS].loc[ix] == r)
                    & (choices["scaffold", SPLITS].loc[ix] == s)
                ).to_numpy()
                if not mask.any():
                    continue
                row = {
                    **info,
                    "random_seed": r,
                    "scaffold_seed": s,
                    "n_rows": int(mask.sum()),
                    "n_positive": int(y[mask].sum()) if task == "wong" else None,
                    "test_sha256": fingerprint(ix[mask]),
                }
                for kind in kinds:
                    a = summary[kind][mask]
                    row[kind] = np.mean([measure(task, y[mask], p) for p in a.T])
                row["scaffold_minus_random"] = row["scaffold"] - row["random"]
                blocks.append(row)
    return whole, blocks

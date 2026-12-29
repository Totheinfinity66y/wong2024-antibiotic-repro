"""Audit the saved E2 test predictions in the historical environment; never refit."""

import argparse
import ast
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.metrics import average_precision_score


def clean(s):
    if s.startswith(("['", '["')) and s.endswith(("']", '"]')):
        return ast.literal_eval(s)[0]
    return s


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else None


def measure(name, p, run, order, typ, y, keys, smiles, allrows, sets):
    top = order[:50]
    hits = top[y[top] == 1]
    sk = {keys[i] for i in hits}
    result = {
        "split": typ,
        "run": run,
        "model": name,
        "ap": round(float(average_precision_score(y, p)), 7),
        "hits": len(hits),
        "active_scaffolds": len(sk - {""}),
        "active_acyclic": sum(keys[i] == "" for i in hits),
        "active_keys_incl_empty": len(sk),
        "all_keys": len({keys[i] for i in top}),
        "tied_cutoff": int(np.sum(p == p[top[-1]])),
        "crosses_tie": bool(p[order[49]] == p[order[50]]),
    }
    allrows.append(result)
    sets[typ, name, run] = (set(smiles[top]), set(smiles[hits]), sk - {""})
    return result


def audit(base=Path(".")):
    metrics = pd.read_csv(base / "results/metrics.csv")
    lookup = pd.read_csv(base / "results/topk_overlap.csv")
    allrows = []
    sets = {}
    ens = {}
    fingerprints = {}
    configs = []
    for typ, seed in product(["random", "scaffold"], [42, 43, 44]):
        tag = f"{typ}_{seed}"
        # Only public scalar settings. Do not expose machine-specific paths.
        args_file = base / "runs" / f"chemprop_{tag}" / "args.json"
        args = json.loads(args_file.read_text(encoding="utf-8"))
        fields = [
            "seed",
            "pytorch_seed",
            "ensemble_size",
            "metric",
            "epochs",
            "aggregation",
            "batch_size",
            "class_balance",
            "num_folds",
        ]
        if args["seed"] != seed or args["pytorch_seed"] != 0:
            raise ValueError(f"Unexpected legacy seed configuration for {tag}")
        configs.append({"split": typ, **{k: args[k] for k in fields}})
        parts = {}
        for part in ("train", "val", "test"):
            path = base / f"data/splits/{part}_{tag}.csv"
            parts[part] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        fingerprints[tag] = parts
        truth = pd.read_csv(base / f"data/splits/test_{tag}.csv")
        if not truth.SMILES.is_unique:
            raise ValueError("duplicate")
        y = truth.ACTIVITY.to_numpy()
        smiles = truth.SMILES.to_numpy()
        keys = [
            MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False) for s in smiles
        ]

        for model, fmt in [
            ("D-MPNN", "chemprop_{}/test_preds.csv"),
            ("Morgan+RF", "rf_morgan_{}.csv"),
            ("Morgan+RDKit2D+RF", "rf_morgan_rdkit2d_{}.csv"),
        ]:
            src = pd.read_csv(base / "runs" / fmt.format(tag))
            ids = src.iloc[:, 0].map(clean)
            if not np.array_equal(ids.to_numpy(), smiles):
                raise ValueError("test order mismatch: " + tag + " " + model)
            p = src.iloc[:, -1].to_numpy(float)
            if not np.isfinite(p).all():
                raise ValueError("bad score")
            # Replicate original pandas ordering, including ties, then verify exact shortlist counts.
            order = pd.Series(p).sort_values(ascending=False).index.to_numpy()
            row = measure(model, p, seed, order, typ, y, keys, smiles, allrows, sets)
            ref = metrics[
                (metrics.split == typ) & (metrics.seed == seed) & (metrics.model == model)
            ].iloc[0]
            if (
                abs(row["ap"] - ref.pr_auc) > 0.000051
                or row["hits"] != round(ref.top50_hit_rate * 50)
                or row["all_keys"] != ref.top50_unique_scaffolds
            ):
                raise ValueError("published result mismatch: " + tag + " " + model)
            if typ == "scaffold":
                ens.setdefault(model, []).append(p)
        a, b = (sets[typ, m, seed][0] for m in ["D-MPNN", "Morgan+RF"])
        expected = int(lookup.query("split==@typ and seed==@seed").iloc[0].gnn_only_top50)
        if len(a - b) != expected:
            raise ValueError("historical tie policy mismatch")
    if len({tuple(v.values()) for k, v in fingerprints.items() if k.startswith("scaffold")}) != 1:
        raise ValueError("different training folds, cannot pool")
    if len({v["test"] for k, v in fingerprints.items() if k.startswith("random")}) != 3:
        raise ValueError("Repeated random partition")
    pairs = []
    for model, arr in ens.items():
        p = np.mean(arr, axis=0)
        measure(
            model, p, "mean3", np.lexsort((smiles, -p)), "scaffold", y, keys, smiles, allrows, sets
        )
    for (t, a, i), (u, b, j) in combinations(sets, 2):
        if t != u or (t == "random" and i != j) or "mean3" in (i, j):
            continue
        x = sets[t, a, i]
        z = sets[u, b, j]
        pairs.append(
            {
                "split": t,
                "a": a,
                "i": i,
                "b": b,
                "j": j,
                "n_shared": len(x[0] & z[0]),
                "j50": round(jac(x[0], z[0]), 6),
                "active_shared": len(x[1] & z[1]),
                "active_scaffolds_shared": len(x[2] & z[2]),
            }
        )
    return {
        "rows": allrows,
        "pairs": pairs,
        "training": configs,
        "hashes": fingerprints,
        "rdkit": rdBase.rdkitVersion,
        "pandas": pd.__version__,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = audit(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    for key in ("rows", "pairs", "training"):
        pd.DataFrame(result.pop(key)).to_csv(
            args.out / f"legacy_{key}.csv", index=False, lineterminator="\n"
        )
    (args.out / "legacy_checks.json").write_text(json.dumps(result, indent=2) + "\n")

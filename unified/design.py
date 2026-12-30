"""One design for both tasks. Fold membership never depends on test performance."""

import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = (7, 21, 84)
FITS = (101, 202, 303)
FILES = {
    "wong": ("clean_train.csv", "c32d50281b29b574641114ef2e10ed3f1ec50329180c5f3d3f2e527c6c902e42"),
    "esol": (
        "solubility500.csv",
        "4218c6125407370c7bfb6256fdf16191c09caa699e26fccefd945b184aed463c",
    ),
}


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(indices):
    return digest(np.asarray(sorted(indices), dtype="<i8").tobytes())


def read_source(task, base=ROOT / "data"):
    name, expected = FILES[task]
    src = base / name
    bundled = ROOT / "solubility_cpu/data/regression.csv"
    if task == "esol" and base == ROOT / "data" and not src.exists() and bundled.is_file():
        src = bundled
    if task == "esol" and not src.exists():
        url = "https://raw.githubusercontent.com/chemprop/chemprop/v2.3.1/tests/data/regression.csv"
        with urlopen(url, timeout=45) as response:
            content = response.read()
        if digest(content.replace(b"\r\n", b"\n")) != expected:
            raise ValueError("Download does not match the published solubility sample")
        base.mkdir(parents=True, exist_ok=True)
        src.write_bytes(content)
    if digest(src.read_bytes().replace(b"\r\n", b"\n")) != expected:
        raise ValueError(f"Unexpected source: {name}")
    frame = pd.read_csv(src, keep_default_na=False)
    frame.columns = ["smiles", "y"]
    return frame


def scaffold(mol):
    # Empty key = all acyclic structures, preserved even after CSV round-trip.
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

    return MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def annotate(frame):
    from rdkit import Chem

    def one(s):
        m = Chem.MolFromSmiles(s)
        if m is None or not m.GetNumAtoms():
            raise ValueError("Invalid structure")
        return Chem.MolToSmiles(m), scaffold(m)

    df = frame.copy()
    df["canonical"], df["scaffold"] = zip(*(one(x) for x in frame.smiles))
    if not np.isfinite(df.y).all():
        raise ValueError("Non-finite label")
    return df


def partition(keys, seed):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    size = math.ceil(len(keys) / 10)
    choices = sorted(k for k, g in groups.items() if len(g) <= size / 2)
    random.Random(seed).shuffle(choices)
    assignment = np.full(len(keys), "train", dtype="<U5")
    for target in ("test", "val"):
        n = 0
        for key in choices:
            idx = groups[key]
            if assignment[idx[0]] == "train" and n + len(idx) <= size:
                assignment[idx] = target
                n += len(idx)
            if n == size:
                break
        if n != size:
            raise ValueError(f"Cannot fill {target} exactly with intact groups")
    return assignment


def plan_frame(df, task):
    fixed = []
    for kind in ("random", "scaffold"):
        for seed in SPLITS:
            col = f"{kind}_{seed}"
            df[col] = partition(df.canonical if kind == "random" else df.scaffold, seed)
            fixed.append(col)
    if task == "wong":
        # Subsets only of parent training data. No test labels used for sampling.
        common_neg = min(int(((df[c] == "train") & (df.y == 0)).sum()) for c in fixed)
        for c in fixed:
            train = df[c] == "train"
            keep = []
            for label, n in [(1, 196), (0, common_neg)]:
                ids = df.index[train & (df.y == label)].tolist()
                if len(ids) < n:
                    raise ValueError("Too few training records for matched arm")
                keep += random.Random(9137 + int(c.split("_")[1]) + label).sample(ids, n)
            df[c + "_matched"] = df[c].mask(train & ~df.index.isin(keep), "drop")
    return fixed


def check(df, task, col):
    if not set(df[col]).issubset({"train", "val", "test", "drop"}):
        raise ValueError("Unexpected partition")
    kind, seed, *mode = col.split("_")
    parent = f"{kind}_{seed}"
    if mode:
        if not (df.loc[df[parent] != "train", col] == df.loc[df[parent] != "train", parent]).all():
            raise ValueError("Control arm changed held-out rows")
        if not (df.loc[df[col] == "train", parent] == "train").all():
            raise ValueError("Control train leakage")
    elif (df[col] == "drop").any():
        raise ValueError("Unexpected exclusions")
    ids = {p: df.index[df[col] == p].tolist() for p in ("train", "val", "test")}
    if not len(ids["train"]) or any(
        len(ids[p]) != math.ceil(len(df) / 10) for p in ["val", "test"]
    ):
        raise ValueError("Unexpected sizes")
    for a, b in itertools.combinations(ids, 2):
        for key in ("canonical", "scaffold") if kind == "scaffold" else ("canonical",):
            if set(df.loc[ids[a], key]) & set(df.loc[ids[b], key]):
                raise ValueError(f"{key} leaks between {a}, {b}")
    row = {
        "task": task,
        "fold": col,
        "split": kind,
        "split_seed": int(seed),
        "arm": "matched" if mode else "full",
    }
    for k, idx in ids.items():
        row[k + "_n"] = len(idx)
        row[k + "_sha256"] = fingerprint(idx)
        if task == "wong":
            count = int(df.loc[idx, "y"].sum())
            if count == 0 or count == len(idx):
                raise ValueError(f"Only one class in {col}/{k}")
            row[k + "_pos"] = count
    train = set(df.loc[ids["train"], "scaffold"])
    test = df.loc[ids["test"], "scaffold"]
    row.update(
        test_scaffold_keys=test.nunique(),
        shared_keys=len(set(test) & train),
        test_seen_rows=int(test.isin(train).sum()),
        test_acyclic=int((test == "").sum()),
    )
    return row


def prepare(out):
    from rdkit import rdBase

    if rdBase.rdkitVersion != "2023.09.6":
        raise RuntimeError("Use RDKit 2023.09.6 to reproduce the published split keys")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    pairs = []
    jobs = []
    for task in FILES:
        df = annotate(read_source(task))
        fixed = plan_frame(df, task)
        sf = [c for c in fixed if c.startswith("scaffold_")]
        for a, b in itertools.combinations(sf, 2):
            A, B = [set(df.index[df[c] == "test"]) for c in (a, b)]
            if A == B:
                raise ValueError("Repeated scaffold test set")
            pairs.append(
                {
                    "task": task,
                    "left": a,
                    "right": b,
                    "shared_rows": len(A & B),
                    "shared_keys": len(
                        set(df.loc[sorted(A), "scaffold"]) & set(df.loc[sorted(B), "scaffold"])
                    ),
                    "row_jaccard": len(A & B) / len(A | B),
                }
            )
        for c in fixed + ([c + "_matched" for c in fixed] if task == "wong" else []):
            row = check(df, task, c)
            rows.append(row)
            for seed in FITS:
                for model in ["gnn", "rf"]:
                    jobs.append(
                        {
                            "task": task,
                            "fold": c,
                            "fit_seed": seed,
                            "model": model,
                            "test_sha256": row["test_sha256"],
                            "train_sha256": row["train_sha256"],
                        }
                    )
        df.index.name = "row_id"
        df.to_csv(out / f"{task}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(
            task,
            len(df),
            df.canonical.nunique(),
            df.scaffold.nunique(),
            (df.scaffold == "").sum(),
            flush=True,
        )
    for name, records in [("splits", rows), ("jobs", jobs), ("split_overlap", pairs)]:
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False, float_format="%.8g")
    manifest = {task: digest((out / f"{task}.csv.gz").read_bytes()) for task in FILES}
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "rdkit": rdBase.rdkitVersion,
                "files": manifest,
                "source": FILES,
                "split_seeds": SPLITS,
                "fit_seeds": FITS,
            },
            indent=2,
        )
        + "\n"
    )


def load(folder, task):
    if task == "wong" and (folder / "assign.csv").exists():
        return pd.read_csv(folder / "assign.csv", index_col="row_id")
    meta = json.loads((folder / "manifest.json").read_text())
    src = folder / f"{task}.csv.gz"
    if digest(src.read_bytes()) != meta["files"][task]:
        raise ValueError("Design changed")
    frame = pd.read_csv(src, keep_default_na=False, index_col="row_id")
    if not np.array_equal(frame.index, np.arange(len(frame))):
        raise ValueError("Non-sequential row identifiers")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "design")
    prepare(parser.parse_args().out)

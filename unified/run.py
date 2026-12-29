"""Train one model at a time from an immutable assignment. Also supports sharding."""

import argparse
import importlib.metadata as im
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .design import ROOT, digest, fingerprint, load


def fingerprints(df):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    return np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in df.smiles])


def forest(X, y, train, test, seed, cls, ntrees, workers):
    model = (
        RandomForestClassifier(
            n_estimators=ntrees, n_jobs=workers, random_state=seed, class_weight="balanced"
        )
        if cls
        else RandomForestRegressor(n_estimators=ntrees, n_jobs=workers, random_state=seed)
    )
    model.fit(X[train], y[train])
    return model.predict_proba(X[test])[:, 1] if cls else model.predict(X[test])


def select_jobs(folder, task, model, fold, seed, shard, nshards):
    jobs = pd.read_csv(folder / "jobs.csv")
    jobs = jobs.loc[(jobs.task == task) & (jobs.model == model)]
    if fold:
        jobs = jobs[jobs.fold.isin(fold)]
    if seed:
        jobs = jobs[jobs.fit_seed.isin(seed)]
    # Interleave protocols. Complete one member on every partition before repeats.
    jobs = jobs.assign(
        matched=jobs.fold.str.endswith("_matched"),
        order=jobs.fold.str.split("_").str[1].astype(int),
    )
    jobs = jobs.sort_values(["matched", "fit_seed", "order", "fold"])
    if not 0 <= shard < nshards or jobs.empty:
        raise ValueError("Empty/invalid selection")
    return jobs.iloc[shard::nshards]


def store(out, idx, y, pred, meta):
    if len(pred) != len(idx) or not np.all(np.isfinite(pred)):
        raise ValueError("invalid predictions")
    out.mkdir(parents=True, exist_ok=True)
    csv = pd.DataFrame({"row_id": idx, "y": y[idx], "score": pred}).to_csv(
        index=False, lineterminator="\n"
    )
    meta["pred_sha256"] = digest(csv.encode())
    (out / "test.csv.part").write_bytes(csv.encode())
    (out / "test.csv.part").replace(out / "test.csv")
    (out / "fit.json.part").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    (out / "fit.json.part").replace(out / "fit.json")


def run(args):
    jobs = select_jobs(
        args.design, args.task, args.model, args.fold, args.seed, args.shard, args.shards
    )
    if jobs.empty:
        return
    df = load(args.design, args.task)
    cls = args.task == "wong"
    y = df.y.to_numpy(float)
    gnn = args.model == "gnn"
    if not gnn:
        from rdkit import rdBase

        if rdBase.rdkitVersion != "2023.09.6":
            raise RuntimeError("The frozen protocol uses RDKit 2023.09.6")
    data = None
    protocol = "unified-v1"
    for job in jobs.itertuples():
        dest = args.out / args.task / job.fold / args.model / str(job.fit_seed)
        split = df[job.fold].to_numpy()
        tr, va, te = [np.flatnonzero(split == s) for s in ["train", "val", "test"]]
        if fingerprint(tr) != job.train_sha256 or fingerprint(te) != job.test_sha256:
            raise ValueError("Stale manifest")
        meta = {
            "protocol": protocol,
            "task": args.task,
            "fold": job.fold,
            "model": args.model,
            "fit_seed": job.fit_seed,
            "train_sha256": job.train_sha256,
            "test_sha256": job.test_sha256,
            "val_sha256": fingerprint(va),
            "train_n": len(tr),
            "test_n": len(te),
            "epochs": args.epochs if gnn else None,
            "trees": None if gnn else args.trees,
            "batch": args.batch if gnn else None,
            "rdkit": "2023.09.6" if gnn else rdBase.rdkitVersion,
            "python": platform.python_version(),
            "sklearn": im.version("scikit-learn"),
            "numpy": np.__version__,
        }
        if (dest / "fit.json").exists():
            prior = json.loads((dest / "fit.json").read_text())
            if (
                any(prior.get(k) != v for k, v in meta.items())
                or digest((dest / "test.csv").read_bytes()) != prior["pred_sha256"]
            ):
                raise ValueError(f"Cannot reuse {dest} with changed files or settings")
            print("verified", dest, flush=True)
            continue
        if data is None:
            if gnn:
                from .network import graph_store, train_gnn

                data = graph_store(args.design / f"{args.task}.npz", args.device)
                if len(data.vp) != len(df) + 1:
                    raise ValueError("Graph count mismatch")
            else:
                data = fingerprints(df)
        started = time.monotonic()
        if gnn:
            pred, extra = train_gnn(
                data, y, tr, va, te, job.fit_seed, cls, args.epochs, args.batch, args.device
            )
            meta.update(extra)
        else:
            pred = forest(data, y, tr, te, job.fit_seed, cls, args.trees, args.workers)
        meta["seconds"] = round(time.monotonic() - started, 3)
        store(dest, te, y, pred, meta)
        print("complete", dest, meta["seconds"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=Path, default=ROOT / "runs" / "design")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "unified")
    p.add_argument("--task", required=True, choices=["wong", "esol"])
    p.add_argument("--model", required=True, choices=["gnn", "rf"])
    p.add_argument("--fold", nargs="+")
    p.add_argument("--seed", type=int, nargs="+")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--trees", type=int, default=500)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    if not args.batch:
        args.batch = 32 if args.task == "esol" else 256
    run(args)


if __name__ == "__main__":
    main()

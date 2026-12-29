"""Paired evaluation on checked row IDs. Never average across different test sets."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .design import FILES, FITS, ROOT, SPLITS, digest, fingerprint, load
from .shared import compare_common

TARGET = 505 / 39124


def adjusted_ap(y, p, pi=TARGET):
    """Reweight the two classes at fixed conditional score distributions."""
    y = np.asarray(y)
    observed = y.mean()
    if not 0 < pi < 1 or not 0 < observed < 1:
        raise ValueError("Both classes required")
    weights = np.where(y == 1, pi / observed, (1 - pi) / (1 - observed))
    return float(average_precision_score(y, p, sample_weight=weights))


def coverage_reference(positives, hits):
    """Expected distinct non-empty keys for hits drawn uniformly without replacement."""
    n = len(positives)
    if not 0 <= hits <= n:
        raise ValueError("Impossible number of hits")
    counts = positives[positives != ""].value_counts()
    return sum(1 - comb(n - int(m), hits) / comb(n, hits) for m in counts)


def classification(test, p):
    y = test.y.to_numpy(int)
    if len(y) < 50 or not np.isfinite(p).all() or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid test data or class probabilities")
    # Test identities break exact ties without consulting y. Source file order tracks labels.
    order = np.lexsort((test.canonical.to_numpy(), -p))
    short = test.iloc[order[:50]]
    active = short.loc[short.y == 1]
    keys = set(active.scaffold) - {""}
    pool = test.loc[test.y == 1, "scaffold"]
    expected = coverage_reference(pool, len(active))
    scores = {
        "ap": average_precision_score(y, p),
        "ap_at_fixed_prevalence": adjusted_ap(y, p),
        "roc_auc": roc_auc_score(y, p),
        "hits50": len(active),
        "precision50": len(active) / 50,
        "active_scaffolds": len(keys),
        "available_active_scaffolds": len(set(pool) - {""}),
        "expected_scaffolds_at_hits": expected,
        "excess_scaffolds": len(keys) - expected,
        "active_acyclic": int((active.scaffold == "").sum()),
        "active_keys_incl_empty": active.scaffold.nunique(),
        "all_scaffolds": len(set(short.scaffold) - {""}),
        "prevalence": y.mean(),
        "tied_at_50": int(sum(p == p[order[49]])),
        "tie_crosses_50": int(len(y) > 50 and p[order[49]] == p[order[50]]),
    }
    return scores, (set(short.index), set(active.index), keys)


def regression(test, p):
    err = test.y.to_numpy() - p
    return {"rmse": np.sqrt(np.mean(err**2)), "mae": np.mean(np.abs(err))}, None


def jaccard(x, y):
    return len(x & y) / len(x | y) if x | y else np.nan


def read_one(folder, job, df):
    base = folder / job.task / job.fold / job.model / str(job.fit_seed)
    if not (base / "fit.json").is_file():
        return None
    meta = json.loads((base / "fit.json").read_text())
    test = df.loc[df[job.fold] == "test"]
    tr = df.index[df[job.fold] == "train"]
    expected = {
        "protocol": "unified-v1",
        "task": job.task,
        "model": job.model,
        "fold": job.fold,
        "fit_seed": job.fit_seed,
        "train_sha256": fingerprint(tr),
        "val_sha256": fingerprint(df.index[df[job.fold] == "val"]),
        "test_sha256": fingerprint(test.index),
        "train_n": len(tr),
        "test_n": len(test),
        "rdkit": "2023.09.6",
    }
    if job.model == "gnn":
        expected.update(
            epochs=50,
            batch=32 if job.task == "esol" else 256,
            parameters=318301,
            chemprop_features="2.2.1",
            backend="torch-dmpnn",
        )
        history = meta.get("validation_scores", [])
        expected["selected_by"] = "AP" if job.task == "wong" else "negative_RMSE"
        if (
            len(history) != 50
            or not np.isfinite(history).all()
            or meta.get("best_epoch") != 1 + np.argmax(history)
        ):
            raise ValueError(f"{base}: invalid validation history")
    else:
        expected.update(trees=500)
    for k, v in expected.items():
        if meta.get(k) != v:
            raise ValueError(f"{base}: invalid {k}")
    if job.train_sha256 != meta["train_sha256"] or job.test_sha256 != meta["test_sha256"]:
        raise ValueError(f"{base}: invalid design")
    file = base / "test.csv"
    if digest(file.read_bytes()) != meta["pred_sha256"]:
        raise ValueError(f"{base}: checksum")
    frame = pd.read_csv(file, float_precision="round_trip")
    if not np.array_equal(frame.row_id, test.index) or not np.allclose(
        frame.y, test.y, atol=1e-12, rtol=0
    ):
        raise ValueError(f"{base}: row identity/label mismatch")
    p = frame.score.to_numpy(float)
    if not np.isfinite(p).all():
        raise ValueError(f"{base}: invalid prediction")
    return p


def evaluate(design, folder, out, partial=False, only=None):
    jobs = pd.read_csv(design / "jobs.csv")
    if only:
        jobs = jobs[jobs.task.isin(only)]
    if jobs.duplicated(["task", "fold", "model", "fit_seed"]).any():
        raise ValueError("Duplicate task")
    required = {
        (task, f"{split}_{seed}{suffix}", model, fit)
        for task in (only or FILES)
        for split in ["random", "scaffold"]
        for seed in SPLITS
        for suffix in (["", "_matched"] if task == "wong" else [""])
        for model in ["rf", "gnn"]
        for fit in FITS
    }
    if set(zip(jobs.task, jobs.fold, jobs.model, jobs.fit_seed)) != required:
        raise ValueError("Job manifest is incomplete or includes unexpected runs")
    rows = []
    pairs = []
    progress = []
    provenance = []
    common, cells = [], []
    for task, taskjobs in jobs.groupby("task"):
        df = load(design, task)
        collected = defaultdict(dict)
        score = classification if task == "wong" else regression
        for fold, batch in taskjobs.groupby("fold"):
            test = df.loc[df[fold] == "test"]
            labels = fold.split("_")
            ident = {
                "task": task,
                "fold": fold,
                "split": labels[0],
                "split_seed": int(labels[1]),
                "arm": "matched" if len(labels) > 2 else "full",
            }
            sets = {}
            for name, group in batch.groupby("model"):
                runs = {}
                for job in group.itertuples():
                    p = read_one(folder, job, df)
                    progress.append(
                        dict(**ident, model=name, seed=job.fit_seed, done=int(p is not None))
                    )
                    if p is not None:
                        runs[job.fit_seed] = p
                        collected[name, ident["arm"]][labels[0], int(labels[1]), job.fit_seed] = (
                            pd.Series(p, index=test.index)
                        )
                        meta = json.loads(
                            (
                                folder / task / fold / name / str(job.fit_seed) / "fit.json"
                            ).read_text()
                        )
                        provenance.append(
                            {
                                k: meta.get(k)
                                for k in (
                                    "protocol",
                                    "task",
                                    "fold",
                                    "model",
                                    "fit_seed",
                                    "train_sha256",
                                    "val_sha256",
                                    "test_sha256",
                                    "pred_sha256",
                                    "device",
                                    "python",
                                    "numpy",
                                    "sklearn",
                                    "rdkit",
                                    "torch",
                                    "chemprop_features",
                                    "trees",
                                    "batch",
                                    "epochs",
                                    "best_epoch",
                                    "selected_by",
                                    "seconds",
                                )
                            }
                        )
                # Incomplete groups never contribute partial ensembles or pair averages.
                if set(runs) != set(FITS):
                    continue
                for seed, p in [*runs.items(), ("mean3", np.mean(list(runs.values()), axis=0))]:
                    stats, sets[name, seed] = score(test, p)
                    rows.append(dict(**ident, model=name, seed=seed, **stats))
            if task != "wong":
                continue
            for (a, i), (b, j) in combinations(sets, 2):
                if "mean3" in (i, j):
                    continue
                x, z = sets[a, i], sets[b, j]
                pairs.append(
                    dict(
                        **ident,
                        kind=a + "_within" if a == b else "between",
                        model_a=a,
                        seed_a=i,
                        model_b=b,
                        seed_b=j,
                        shared50=len(x[0] & z[0]),
                        jaccard50=jaccard(x[0], z[0]),
                        shared_hits=len(x[1] & z[1]),
                        jaccard_active=jaccard(x[1], z[1]),
                        jaccard_scaffolds=jaccard(x[2], z[2]),
                    )
                )
        rows_common, cells_common = compare_common(task, df, collected)
        common.extend(rows_common)
        cells.extend(cells_common)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, tab):
        tab.to_csv(out / (name + ".csv"), index=False, float_format="%.9g")

    status = pd.DataFrame(progress)
    write("status", status)
    write("provenance", pd.DataFrame(provenance))
    if not partial and not status.done.all():
        raise ValueError(
            f"Incomplete results {int(status.done.sum())}/{len(status)}. See status.csv"
        )
    print("verified", int(status.done.sum()), len(status))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No complete three-seed group")
    write("per_run", frame)
    if common:
        write("common_test", pd.DataFrame(common))
        write("common_blocks", pd.DataFrame(cells))
    fold_rows = []
    summary = []
    keys = ["task", "split", "arm", "model"]
    for key, group in frame.groupby(keys):
        metrics = (
            ["rmse", "mae"]
            if key[0] == "esol"
            else [
                "ap",
                "ap_at_fixed_prevalence",
                "roc_auc",
                "hits50",
                "active_scaffolds",
                "available_active_scaffolds",
                "expected_scaffolds_at_hits",
                "excess_scaffolds",
                "active_acyclic",
                "precision50",
            ]
        )
        per = dict(zip(keys, key))
        for metric in metrics:
            single = group.loc[group.seed != "mean3"].groupby("split_seed")[metric]
            ens = group.loc[group.seed == "mean3"].set_index("split_seed")[metric]
            means = single.mean()
            if not means.index.equals(ens.sort_index().index):
                raise ValueError("Missing pairing")
            for seed in means.index:
                fold_rows.append(
                    dict(
                        **per,
                        split_seed=seed,
                        metric=metric,
                        single_mean=means.loc[seed],
                        train_sd=single.std().loc[seed],
                        ensemble=ens.loc[seed],
                        delta=ens.loc[seed] - means.loc[seed],
                    )
                )
            if len(means) != 3:
                continue
            summary.append(
                dict(
                    **per,
                    metric=metric,
                    n_splits=len(means),
                    single=means.mean(),
                    between_split_sd=means.std(),
                    within_train_sd_rms=np.sqrt(single.var().mean()),
                    ensemble=ens.mean(),
                    ensemble_split_sd=ens.std(),
                    ensemble_minus_single=(ens - means).mean(),
                )
            )
    write("by_split", pd.DataFrame(fold_rows))
    write("summary", pd.DataFrame(summary))
    if pairs:
        p = pd.DataFrame(pairs)
        write("overlap", p)
        g = p.groupby(["split", "arm", "kind", "split_seed"])[
            ["jaccard50", "shared50", "jaccard_active", "jaccard_scaffolds"]
        ].mean()
        h = g.groupby(level=[0, 1, 2])
        write("overlap_by_split", g.reset_index())
        write(
            "overlap_summary",
            h.mean().assign(n_splits=h.size()).reset_index().query("n_splits == 3"),
        )
    return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=Path, default=ROOT / "runs/design")
    p.add_argument("--runs", type=Path, default=ROOT / "runs/unified")
    p.add_argument("--out", type=Path, default=ROOT / "results/unified")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--only", choices=["esol", "wong"], nargs="+")
    a = p.parse_args()
    evaluate(a.design, a.runs, a.out, a.partial, a.only)

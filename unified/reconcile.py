"""Audit saved CPU predictions and match each split to the unified study.

Only CSV and JSON inputs are read. No checkpoint is deserialized.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .design import FILES, ROOT, SPLITS, digest, fingerprint, partition

CPU = ROOT / "solubility_cpu"
RESULTS = ROOT / "results" / "unified"
PARTS = ("train", "val", "test")
Y = "logSolubility"
METRICS = ["RMSE", "MAE"]


def require(condition, note):
    if not condition:
        raise ValueError(str(note))


def csv(path, **options):
    return pd.read_csv(path, keep_default_na=False, **options)


def close(actual, expected, tol=1e-10):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            "Missing or non-finite values")
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def score(y, p):
    error = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    return [np.sqrt(np.mean(error**2)), np.abs(error).mean()]


def align(frame, truth):
    require(frame.source_index.tolist() == truth.index.tolist(), "Source index mismatch")
    require(frame.smiles.tolist() == truth.smiles.tolist(), "SMILES mismatch")
    close(frame[Y], truth[Y])
    if "split" in frame:
        require(frame.split.tolist() == truth.split.tolist(), "Split labels changed")


def graph(folder, df, epochs):
    idx = json.loads((folder / "splits.json").read_text(encoding="utf-8"))
    expected = {part: df.index[df.split == part].tolist() for part in PARTS}
    require(idx == [expected], folder / "splits.json")
    pred = csv(folder / "model_0/test_predictions.csv")
    require(pred.smiles.tolist() == df.loc[expected["test"], "smiles"].tolist(), folder)
    log = pd.read_csv(folder / "model_0/trainer_logs/version_0/metrics.csv").groupby("epoch").first()
    require(log.index.tolist() == list(range(epochs)) and np.isfinite(log.val_loss).all(), folder)
    best = log.val_loss.idxmin()
    scale = df.loc[expected["train"], Y].std(ddof=0)
    return pred[Y].to_numpy(), int(best + 1), log.loc[best, ["val/rmse", "val/mae"]].to_numpy() * scale


def check_demo(base, raw, keys):
    runs = base / "runs"
    df = csv(base / "data/solubility_split.csv")
    pd.testing.assert_frame_equal(df[raw.columns], raw)
    require(df.split.value_counts().to_dict() == {"train": 399, "val": 51, "test": 50},
            "Unexpected seed-42 split")
    require(df.split.groupby(keys).nunique().max() == 1, "Duplicate spans subsets")
    dup = df.assign(canonical=keys)[keys.duplicated(keep=False)].reset_index(drop=True)
    pd.testing.assert_frame_equal(dup, csv(base / "data/repeated_structures.csv"))
    train = df.loc[df.split == "train", Y]
    val, test = (df[df.split == k] for k in ("val", "test"))
    paired = csv(runs / "paired_test.csv")
    align(paired, test)
    scores = csv(runs / "paired_scores.csv", index_col="model")
    close(paired["mean"], np.full(len(test), train.mean()))
    for epochs, name, best in [(5, "cpu_20261214_210601", 5), (50, "cpu_20261214_215243", 33)]:
        folder = runs / name
        p, epoch, valid = graph(folder, df, epochs)
        require(epoch == best, folder)
        close(paired[f"dmpnn{epochs}"], p)
        check = csv(folder / "audit/check.csv")
        align(check, test)
        close(check.prediction, p)
        close(check.original_order, p, 1e-5)
        close(check.original_order, check.reverse_order, 1e-5)
        close(check.order_abs_diff, abs(check.original_order - check.reverse_order))
        validation = csv(folder / "audit/validation.csv")
        align(validation, val)
        close(score(val[Y], validation.prediction), valid, 1e-5)
        saved = csv(folder / "scores.csv", index_col="model")
        close(saved.loc["prediction", METRICS], score(test[Y], p))
        close(saved.loc["train_mean", METRICS], score(test[Y], train.mean()))
        comp = csv(folder / "test_comparison.csv")
        pd.testing.assert_frame_equal(comp[df.columns], test.reset_index(drop=True))
        close(comp.prediction, p)
        close(comp.train_mean, paired["mean"])
    forest = runs / "rf_morgan_r2_2048_seed42"
    rf = csv(forest / "predictions.csv")
    rf_scores = csv(forest / "scores.csv", index_col="split")
    for k, truth in [("val", val), ("test", test)]:
        part = rf[rf.split == k]
        align(part, truth)
        close(rf_scores.loc[k, METRICS], score(truth[Y], part.prediction))
    close(paired.rf, rf.loc[rf.split == "test", "prediction"])
    for name in ("dmpnn5", "dmpnn50", "rf", "mean"):
        p = paired[name]
        close(scores.loc[name], [*score(test[Y], p), p.std(ddof=0)])
        close(paired[name + "_ae"], abs(p - paired[Y]))
    close(paired.gain_vs_rf, paired.rf_ae - paired.dmpnn50_ae)


def compare_cpu(base=CPU, results=RESULTS):
    src = base / "data/regression.csv"
    require(digest(src.read_bytes().replace(b"\r\n", b"\n")) == FILES["esol"][1], src)
    raw = csv(src)
    root = base / "runs/split_study"
    keys = csv(root / "structures.csv")
    require(keys.source_index.tolist() == list(range(500)), "Missing structure rows")
    require((keys.canonical.nunique(), keys.scaffold.nunique(), sum(keys.scaffold == "")) ==
            (498, 148, 134), "Unexpected grouping keys")
    frozen = results / "esol.csv.gz"
    if frozen.exists():
        digest_table = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
        require(digest(frozen.read_bytes()) == digest_table["files"]["esol"], frozen)
        df = csv(frozen)
        require(df.row_id.tolist() == keys.source_index.tolist(), "Unexpected unified source indices")
        pd.testing.assert_frame_equal(df[["canonical", "scaffold"]], keys[["canonical", "scaffold"]])
        require(df.smiles.tolist() == raw.smiles.tolist(), "Unexpected unified smiles")
        close(df.y, raw[Y])
    check_demo(base, raw, keys.canonical)
    ledger = csv(results / "splits.csv").query("task=='esol'").set_index("fold")
    by_split = csv(results / "by_split.csv").query("task=='esol' and arm=='full'")
    by_split = by_split.set_index(["split", "split_seed", "model", "metric"])
    audit = csv(root / "audit.csv").set_index(["method", "seed"])
    composition = csv(root / "splits_summary.csv").set_index(["method", "seed"])
    saved = csv(root / "predictions.csv")
    require(len(saved) == 300 and len(ledger) == 6, "Incomplete split study")
    metrics, comparisons = [], []
    for seed in SPLITS:
        for kind in ("random", "scaffold"):
            fold = f"{kind}_{seed}"
            folder = root / fold
            df = csv(folder / "input.csv")
            pd.testing.assert_frame_equal(df[raw.columns], raw)
            grouped = keys.canonical if kind == "random" else keys.scaffold
            require(np.array_equal(partition(grouped, seed), df.split), f"Assignment mismatch: {fold}")
            for part in PARTS:
                ids = df.index[df.split == part]
                require(fingerprint(ids) == ledger.at[fold, part + "_sha256"], f"{fold} {part}")
            test = df[df.split == "test"]
            train = df[df.split == "train"]
            sk = keys.scaffold.loc[test.index]
            seen = sk.isin(keys.scaffold.loc[train.index])
            close(composition.loc[(kind, seed)], [400, 50, 50, sk.nunique(), seen.sum(),
                                                 (sk == "").sum(), (sk == "c1ccccc1").sum()])
            pred = saved[(saved.method == kind) & (saved.seed == seed)]
            align(pred, test)
            require(pred.scaffold.tolist() == sk.tolist() and pred.in_train.tolist() == seen.tolist(), fold)
            p, epoch, valid = graph(folder / "nn", df, 50)
            close(p, pred.DMPNN)
            rf = csv(folder / "rf_predictions.csv")
            align(rf, df[df.split != "train"])
            close(rf.loc[rf.split == "test", "rf"], pred.RF)
            close(pred["mean"], np.full(len(test), train[Y].mean()))
            a = audit.loc[(kind, seed)]
            close([a.best_epoch, a.test_mean, a.test_sd, a.nn_wins],
                  [epoch, test[Y].mean(), test[Y].std(ddof=0), (pred.DMPNN_ae < pred.RF_ae).sum()])
            close(a.validation_rmse, valid[0], 1e-5)
            require(0 <= a.reload_max_diff < 1e-5, "Archived reload error exceeds tolerance")
            for name in ("DMPNN", "RF", "mean"):
                close(pred[name + "_ae"], abs(pred[name] - pred[Y]))
                rmse, mae = score(test[Y], pred[name])
                metrics.append(dict(method=kind, seed=seed, model=name, RMSE=rmse, MAE=mae))
                if name == "mean":
                    continue
                model = "gnn" if name == "DMPNN" else "rf"
                diff = dict(fold=fold, model=model, cpu_seed=seed, test_n=len(test),
                            test_sha256=ledger.at[fold, "test_sha256"])
                for metric, old in [("rmse", rmse), ("mae", mae)]:
                    new = by_split.at[(kind, seed, model, metric), "single_mean"]
                    diff["cpu_" + metric] = old
                    diff["unified_" + metric] = new
                    diff["delta_" + metric] = new - old
                comparisons.append(diff)
    rows = pd.DataFrame(metrics)
    pd.testing.assert_frame_equal(rows, csv(root / "scores.csv"), rtol=0, atol=1e-10)
    totals = rows.groupby(["method", "model"])[METRICS].agg(["mean", "std"])
    totals.columns = ["_".join(pair) for pair in totals.columns]
    pd.testing.assert_frame_equal(totals.reset_index(), csv(root / "summary.csv"), rtol=0, atol=1e-10)
    return pd.DataFrame(comparisons)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", type=Path, default=CPU)
    ap.add_argument("--out", type=Path, help="Write a new CSV instead of checking the published one")
    args = ap.parse_args()
    if not (args.cpu / "runs/paired_test.csv").exists():
        ap.error("Provide the extracted CPU results directory via --cpu")
    table = compare_cpu(args.cpu)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False, mode="x", float_format="%.10g", lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(table, csv(ROOT / "results/solubility_comparison.csv"),
                                      rtol=0, atol=1e-9)
    print("CPU: 50 seed-42 test rows, 6 x 50 experiment D test rows, 18 partition hashes, 12 comparisons OK")

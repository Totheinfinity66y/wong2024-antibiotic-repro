"""03 · Train Chemprop D-MPNN models on each split with the paper's hyperparameters.

Wraps the Chemprop v1 CLI (`chemprop_train`) so that every (split, seed,
ensemble member) run gets its own directory and log.  Models are trained
independently per split; nothing is reused across folds.

Usage:
    python code/03_train_chemprop.py --splits random_42 scaffold_42 --ensemble_size 1
    python code/03_train_chemprop.py --splits random_42 --ensemble_size 3 --epochs 30
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def find_executable(name: str) -> str:
    for candidate in (config.SCRIPTS_DIR / f"{name}.exe", config.SCRIPTS_DIR / name):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"{name} not found in {config.SCRIPTS_DIR}; is chemprop installed?")


def run_one(split_tag: str, ensemble_size: int, epochs: int, batch_size: int,
            extra_args: list[str], overwrite: bool) -> dict:
    run_dir = config.RUNS / f"chemprop_{split_tag}"
    if (run_dir / "test_preds.csv").exists() and not overwrite:
        print(f"[skip] {run_dir} already finished")
        return {"split": split_tag, "skipped": True}

    train_csv = config.SPLITS / f"train_{split_tag}.csv"
    val_csv = config.SPLITS / f"val_{split_tag}.csv"
    test_csv = config.SPLITS / f"test_{split_tag}.csv"
    for path in (train_csv, val_csv, test_csv):
        if not path.exists():
            raise FileNotFoundError(f"missing split file {path}; run 02_make_splits.py first")

    cmd = [
        find_executable("chemprop_train"),
        "--data_path", str(train_csv),
        "--separate_val_path", str(val_csv),
        "--separate_test_path", str(test_csv),
        "--dataset_type", "classification",
        "--config_path", str(config.HYPERPARAMETERS),
        "--save_dir", str(run_dir),
        "--no_features_scaling",
        "--metric", "prc-auc",
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--ensemble_size", str(ensemble_size),
        "--save_preds",
        "--num_workers", "0",
        # Cache parsed RDKit Mol objects across epochs.  The default cutoff
        # (10k) is below the 31k-row training set, so every epoch re-parsed
        # all SMILES; this keeps them in memory instead (a few hundred MB).
        "--cache_cutoff", "100000",
        "--seed", split_tag.split("_")[-1],
    ] + extra_args

    # Precomputed rdkit_2d_normalized arrays (see precompute_features.py) are
    # numerically identical to --features_generator but load in seconds.
    feat_dir = config.DATA / "features"
    feat_paths = {part: feat_dir / f"{split_tag}_{part}.npz"
                  for part in ("train", "val", "test")}
    if all(p.exists() for p in feat_paths.values()):
        cmd += [
            "--features_path", str(feat_paths["train"]),
            "--separate_val_features_path", str(feat_paths["val"]),
            "--separate_test_features_path", str(feat_paths["test"]),
        ]
    else:
        cmd += ["--features_generator", "rdkit_2d_normalized"]

    env = os.environ.copy()
    env["PATH"] = str(config.SCRIPTS_DIR) + os.pathsep + env.get("PATH", "")
    # Several folds may share the GPU; cap BLAS threads per process.
    env.setdefault("OMP_NUM_THREADS", "8")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    t0 = time.time()
    print(f"[train] {split_tag} ensemble={ensemble_size} epochs={epochs}")
    print("  " + " ".join(cmd))
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=env, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
        proc.wait()
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"chemprop_train failed for {split_tag}; see {log_path}")

    return {
        "split": split_tag,
        "ensemble_size": ensemble_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "seconds": round(elapsed, 1),
        "minutes": round(elapsed / 60, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True,
                    help="e.g. random_42 scaffold_42")
    ap.add_argument("--ensemble_size", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra chemprop flags appended verbatim")
    args = ap.parse_args()

    timings = []
    for split_tag in args.splits:
        timings.append(run_one(split_tag, args.ensemble_size, args.epochs,
                               args.batch_size, args.extra, args.overwrite))

    out = config.RUNS / "train_timings.jsonl"
    with open(out, "a", encoding="utf-8") as fh:
        for row in timings:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

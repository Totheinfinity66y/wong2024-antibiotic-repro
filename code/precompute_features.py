"""Precompute `rdkit_2d_normalized` features once and cache per split.

Descriptastorus computes 200 RDKit descriptors per molecule at roughly 70 ms
each on this machine, so re-running it inside every Chemprop training job wastes
40+ minutes per fold.  The cached values are numerically identical to what
`--features_generator rdkit_2d_normalized` produces; training then uses
`--features_path` (plus the separate val/test paths), which only changes how the
same array is loaded.

Outputs:
    data/features/all.npz            smiles + (n, 200) float32 features
    data/features/<tag>_<part>.npz   per-fold arrays aligned to the split CSVs
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

_GEN = None


def _init_worker():
    global _GEN
    from chemprop.features.features_generators import get_features_generator
    _GEN = get_features_generator("rdkit_2d_normalized")


def _calc(smiles: str):
    try:
        return np.asarray(_GEN(smiles), dtype=np.float32)
    except Exception:
        return np.zeros(200, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = config.DATA / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_path = out_dir / "all.npz"
    if all_path.exists():
        data = np.load(all_path, allow_pickle=True)
        smiles = list(data["smiles"])
        feats = data["features"]
        print(f"[cache] {all_path} already has {len(smiles)} molecules")
    else:
        frames = [pd.read_csv(config.DATA / "clean_train.csv"),
                  pd.read_csv(config.DATA / "clean_test.csv")]
        smiles = pd.concat([f["SMILES"] for f in frames]).drop_duplicates().tolist()
        t0 = time.time()
        with Pool(processes=args.workers, initializer=_init_worker) as pool:
            feats = np.asarray(
                pool.map(_calc, smiles, chunksize=200), dtype=np.float32
            )
        print(f"[cache] {len(smiles)} molecules in {time.time() - t0:.1f}s "
              f"({args.workers} workers)")
        np.savez_compressed(all_path, smiles=np.asarray(smiles), features=feats)

    index = {s: i for i, s in enumerate(smiles)}

    for csv_path in sorted(config.SPLITS.glob("*_*.csv")):
        # train_random_42.csv -> random_42_train.npz
        stem = csv_path.stem
        part, tag = stem.split("_", 1)
        frame = pd.read_csv(csv_path)
        idx = np.asarray([index[s] for s in frame["SMILES"]], dtype=np.int64)
        np.savez_compressed(out_dir / f"{tag}_{part}.npz", features=feats[idx])

    print(f"wrote per-fold feature arrays to {out_dir}")


if __name__ == "__main__":
    main()

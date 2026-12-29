"""Validate the exact Kaggle export and merge without overwriting any earlier fits."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from .design import FITS, ROOT, SPLITS, load
from .evaluate import read_one


def merge(archive, design, out):
    jobs = pd.read_csv(design / "jobs.csv")
    jobs = jobs[(jobs.task == "wong") & (jobs.model == "gnn")]
    planned = {
        (f"{kind}_{seed}{suffix}", fit)
        for kind in ["random", "scaffold"]
        for seed in SPLITS
        for suffix in ["", "_matched"]
        for fit in FITS
    }
    if set(zip(jobs.fold, jobs.fit_seed)) != planned or len(jobs) != len(planned):
        raise ValueError("Unexpected Wong GNN job list")
    files = {
        f"wong/{fold}/gnn/{fit}/{name}"
        for fold, fit in planned
        for name in ["test.csv", "fit.json"]
    }
    df = load(design, "wong")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with ZipFile(archive) as z:
            if set(z.namelist()) != files or len(z.namelist()) != len(files):
                raise ValueError("Expected 36 result pairs and no other entries")
            for name in sorted(files):
                if z.getinfo(name).file_size > 2_000_000:
                    raise ValueError("Unexpected file size")
                data = z.read(name)
                dest = out / name
                if dest.exists() and dest.read_bytes() != data:
                    raise ValueError(f"Conflicting file: {dest}")
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        for job in jobs.itertuples():
            pred = read_one(stage, job, df)
            if pred is None or (pred < 0).any() or (pred > 1).any():
                raise ValueError("Missing run or invalid probability")
        for name in sorted(files, key=lambda n: n.endswith("fit.json")):
            dest = out / name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(stage / name, dest)
    print("Verified and merged", len(planned), "fits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--design", type=Path, default=ROOT / "runs/design")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/unified")
    a = parser.parse_args()
    merge(a.archive, a.design, a.out)

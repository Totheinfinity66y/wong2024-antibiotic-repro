"""Create a portable private GPU input. No source SMILES, documents, credentials or weights."""

import argparse
import io
import lzma
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .design import ROOT, digest, load


def bundle(design, dest):
    task = "wong"
    df = load(design, task)
    jobs = pd.read_csv(design / "jobs.csv")
    jobs = jobs[(jobs.model == "gnn") & (jobs.task == task)]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        with np.load(design / "wong.npz", allow_pickle=False) as g:
            raw = io.BytesIO()
            np.savez(raw, **dict(g))
            z.writestr("wong.npz", raw.getvalue())
        z.writestr("jobs.csv", jobs.to_csv(index=False))
        keep = ["y"] + list(dict.fromkeys(jobs.fold))
        z.writestr("assign.csv", df[keep].to_csv(index=True))
    compressed = lzma.compress(out.getvalue(), preset=4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(compressed)
    print(dest, len(compressed), digest(compressed))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=Path, default=ROOT / "runs" / "design")
    p.add_argument("--dest", type=Path, default=ROOT / "runs" / "gpu" / "wong.xz")
    args = p.parse_args()
    bundle(args.design, args.dest)

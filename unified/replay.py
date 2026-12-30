"""Recompute the unified tables without loading networks or running training."""
import argparse
import json
import tempfile
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .design import ROOT, FILES, FITS, SPLITS, check, load, plan_frame, read_source
from .evaluate import evaluate
from .verify_top50 import compute

PUBLISHED = ROOT / "results/unified"
TABLES = (
    "status", "provenance", "per_run", "by_split", "summary", "common_test", "common_blocks",
    "overlap", "overlap_by_split", "overlap_summary", "cutoff_sensitivity",
)


def same(a, b, title, tol=1e-10):
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=tol, atol=tol, obj=title)


def check_design(design):
    manifest = json.loads((design / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["source"] != {k: list(v) for k, v in FILES.items()}
            or manifest["split_seeds"] != list(SPLITS) or manifest["fit_seeds"] != list(FITS)
            or manifest["rdkit"] != "2023.09.6" or (design / "assign.csv").exists()):
        raise ValueError("Use the complete CPU assignment, not a GPU shard")
    splits, overlaps = [], []
    for task in FILES:
        df = load(design, task)
        source = read_source(task)
        same(df[["smiles", "y"]].reset_index(drop=True), source, task)
        replay = df[["smiles", "y", "canonical", "scaffold"]].copy()
        fixed = plan_frame(replay, task)
        same(df, replay, task)
        for fold in fixed + ([f + "_matched" for f in fixed] if task == "wong" else []):
            splits.append(check(df, task, fold))
        for a, b in combinations((f for f in fixed if f.startswith("scaffold")), 2):
            left, right = [set(df.index[df[c] == "test"]) for c in (a, b)]
            keys = [set(df.loc[sorted(ids), "scaffold"]) for ids in (left, right)]
            overlaps.append(dict(task=task, left=a, right=b, shared_rows=len(left & right),
                                 shared_keys=len(keys[0] & keys[1]),
                                 row_jaccard=len(left & right) / len(left | right)))
    same(pd.DataFrame(splits), pd.read_csv(PUBLISHED / "splits.csv"), "splits")
    same(pd.DataFrame(overlaps), pd.read_csv(PUBLISHED / "split_overlap.csv"),
         "split_overlap", tol=1e-8)
    same(pd.read_csv(design / "jobs.csv"), pd.read_csv(PUBLISHED / "jobs.csv"), "jobs")


def unpack(archive, out):
    """Read only the expected CSV and JSON members. Never extract user-supplied paths."""
    names = {
        f"{task}/{kind}_{seed}{arm}/{model}/{fit}/{file}"
        for task in FILES for kind in ("random", "scaffold") for seed in SPLITS
        for arm in (("", "_matched") if task == "wong" else ("",))
        for model in ("rf", "gnn") for fit in FITS for file in ("fit.json", "test.csv")
    }
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("Expected exactly 108 pairs of predictions and metadata")
        for name in sorted(names):
            if z.getinfo(name).file_size > 1_000_000:
                raise ValueError("Oversize result file")
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))


def verify(design, runs, archive, output=None):
    check_design(design)
    with tempfile.TemporaryDirectory() as tmp:
        generated = Path(tmp) / "summary"
        if runs is None:
            runs = Path(tmp) / "runs"
            unpack(archive, runs)
        evaluate(design, runs, generated)
        compute(design, runs).to_csv(generated / "cutoff_sensitivity.csv", index=False)
        for name in TABLES:
            same(pd.read_csv(generated / f"{name}.csv"),
                 pd.read_csv(PUBLISHED / f"{name}.csv"), name)
        if output:
            output.mkdir(parents=True, exist_ok=False)
            for name in TABLES:
                path = generated / f"{name}.csv"
                (output / path.name).write_bytes(path.read_bytes())
    print("Unified: 108 fits, 18 partitions, 11 evaluation tables match the published results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    bundled = (PUBLISHED / "predictions.zip").is_file()
    parser.add_argument("--design", type=Path, default=PUBLISHED if bundled else ROOT / "runs/design")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--runs", type=Path, help="Existing directory with task/fold/model/seed folders")
    group.add_argument("--archive", type=Path, default=PUBLISHED / "predictions.zip")
    parser.add_argument("--out", type=Path, help="Optional new directory for verified tables")
    args = parser.parse_args()
    if args.runs is None and not args.archive.is_file():
        if args.archive != PUBLISHED / "predictions.zip":
            parser.error("Archive not found")
        args.runs = ROOT / "runs/unified"
    if not (args.design / "manifest.json").is_file():
        parser.error("Provide the original design directory via --design")
    verify(args.design, args.runs, args.archive, args.out)
